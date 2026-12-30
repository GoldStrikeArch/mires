//! Pointer arithmetic/metadata, unscaled scalar-pointer access, atomics, and control intrinsics.

use crate::jir::decline::OpClass;
use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::CastKind;
use mires_object::jir::types::{AdtKind, EnumTagLayout, IntWidth, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::call::Lowered;
use super::super::{decline, shim_call, value, JsCx, Res};
use super::{Intrinsic, Outcome};

/// The memory ordering words older toolchains spelled into an atomic intrinsic's name.
const ORDERINGS: [&str; 5] = ["seqcst", "acquire", "release", "acqrel", "relaxed"];

impl Intrinsic<'_, '_> {
    // -----------------------------------------------------------------------------------------
    // Control and compiler hints
    // -----------------------------------------------------------------------------------------

    pub(super) fn control(&mut self, name: &str) -> Res<Option<Outcome>> {
        Ok(Some(match name {
            "abort" | "abort_immediate" => Outcome::Done(vec![jsast::expr_stmt(shim_call(
                ShimHelper::JsAbort,
                vec![jsast::string("mires: `abort` intrinsic")],
            ))]),
            "unreachable" => {
                Outcome::Done(vec![jsast::throw_abort("mires: entered unreachable code")])
            }
            "breakpoint" => Outcome::Done(vec![jsast::comment("`breakpoint` intrinsic")]),
            "cold_path"
            | "assume"
            | "prefetch_read_data"
            | "prefetch_write_data"
            | "prefetch_read_instruction"
            | "prefetch_write_instruction" => Outcome::Done(Vec::new()),
            "likely" | "unlikely" | "black_box" | "rustc_peek" => {
                if self.result_ty.is_some_and(|ty| self.cx.is_i64_ty(ty)) {
                    let arg = self.args.first().copied().ok_or_else(|| {
                        decline(OpClass::Intrinsic, "intrinsic expected an argument")
                    })?;
                    Outcome::Pair(self.cx.pair_of(arg)?)
                } else {
                    Outcome::Value(self.arg(0)?)
                }
            }
            "select_unpredictable" => {
                if self.result_ty.is_some_and(|ty| self.cx.is_i64_ty(ty)) {
                    let cond_id = *self.args.first().ok_or_else(|| {
                        decline(OpClass::Intrinsic, "intrinsic expected cond argument")
                    })?;
                    let t_id = *self.args.get(1).ok_or_else(|| {
                        decline(OpClass::Intrinsic, "intrinsic expected true argument")
                    })?;
                    let f_id = *self.args.get(2).ok_or_else(|| {
                        decline(OpClass::Intrinsic, "intrinsic expected false argument")
                    })?;
                    let cond_expr = self.cx.expr_of(cond_id)?;
                    let cond = self.temp(cond_expr);
                    let t = self.cx.pair_of(t_id)?;
                    let f = self.cx.pair_of(f_id)?;
                    Outcome::Pair(super::super::i64_pair::I64PairExpr::new(
                        super::super::i64_pair::Int32Expr::cond(cond.clone(), t.lo, f.lo),
                        super::super::i64_pair::Int32Expr::cond(cond, t.hi, f.hi),
                    ))
                } else {
                    Outcome::Value(jsast::cond(self.arg(0)?, self.arg(1)?, self.arg(2)?))
                }
            }
            "is_val_statically_known" | "ub_checks" | "contract_checks" => {
                Outcome::Value(jsast::boolean(false))
            }
            // `backend/src/jir/encode/call.rs` encodes `overflow_checks` as `overflow_checks_on`
            // when the crate was compiled with `-Coverflow-checks=on`.
            "overflow_checks" => Outcome::Value(jsast::boolean(false)),
            "overflow_checks_on" => Outcome::Value(jsast::boolean(true)),
            // Dropping a value without running its destructor is a no-op under a collector.
            "forget" => Outcome::Value(jsast::undefined()),
            // Compile-time / runtime validity guards for `mem::zeroed` and `mem::uninitialized`.
            "assert_inhabited" => {
                let ty = self.type_at(0)?;
                if is_uninhabited(self.cx, ty) {
                    Outcome::Done(vec![jsast::expr_stmt(shim_call(
                        ShimHelper::JsAbort,
                        vec![jsast::string("attempted to instantiate uninhabited type")],
                    ))])
                } else {
                    Outcome::Done(Vec::new())
                }
            }
            "assert_zero_valid" => {
                let ty = self.type_at(0)?;
                if is_zero_invalid(self.cx, ty) {
                    Outcome::Done(vec![jsast::expr_stmt(shim_call(
                        ShimHelper::JsAbort,
                        vec![jsast::string(
                            "attempted to zero-initialize type that does not permit zero-initialization",
                        )],
                    ))])
                } else {
                    Outcome::Done(Vec::new())
                }
            }
            "assert_mem_uninitialized_valid" => {
                let ty = self.type_at(0)?;
                if is_uninit_invalid(self.cx, ty) {
                    Outcome::Done(vec![jsast::expr_stmt(shim_call(
                        ShimHelper::JsAbort,
                        vec![jsast::string(
                            "attempted to leave type uninitialized, which is invalid",
                        )],
                    ))])
                } else {
                    Outcome::Done(Vec::new())
                }
            }
            "caller_location" => Outcome::Value(self.caller_location()?),
            // `const_eval_select(args, in_const, at_runtime)`. This is codegen, so it is always
            // the runtime arm, called with its argument tuple splatted the way `"rust-call"` does.
            "const_eval_select" => self.const_eval_select()?,
            // Under `-Cpanic=abort` nothing can unwind, so this is the call plus a zero code.
            "catch_unwind" => {
                let call = jsast::call(self.arg(0)?, vec![self.arg(1)?]);
                self.prelude.push(jsast::expr_stmt(call));
                Outcome::Value(jsast::num(0))
            }
            "return_address" => self.unsupported(
                "`return_address` is not supported by mires: a JavaScript call stack \
                 has no addresses"
                    .to_owned(),
            ),
            _ => return Ok(None),
        }))
    }

    /// `const_eval_select(args, in_const, at_runtime)`, always the runtime arm.
    fn const_eval_select(&mut self) -> Res<Outcome> {
        let table = self.cx.table;
        let runtime_ty = self.arg_ty(2)?;
        let Some(TypeKind::FnDef {
            instance: Some(instance),
            ..
        }) = value::kind(table, table.peeled(runtime_ty))
        else {
            return Ok(self.unsupported(
                "the runtime argument of `const_eval_select` is not a resolved function item"
                    .to_owned(),
            ));
        };
        let name = self
            .cx
            .interns
            .str(instance.link_name)
            .unwrap_or("")
            .to_owned();
        let pack_ty = self.arg_ty(0)?;
        let Some(TypeKind::Tuple(elements)) = value::kind(table, table.peeled(pack_ty)) else {
            return Ok(self.unsupported(
                "the argument pack of `const_eval_select` is not a tuple".to_owned(),
            ));
        };
        let pack = self.arg(0)?;
        let arguments = elements
            .iter()
            .enumerate()
            .map(|(index, element)| {
                let read = jsast::index(pack.clone(), jsast::num(index as f64));
                if table.needs_clone(*element) {
                    self.cx.clone_value(*element, read)
                } else {
                    read
                }
            })
            .collect();
        Ok(Outcome::Value(jsast::call(jsast::id(name), arguments)))
    }

    /// The caller's `Location`: a concrete MIR-resolved call site when `track_caller` is `Site`,
    /// this body's own `$loc` inside a `#[track_caller]` function otherwise, or the call's own
    /// origin source fact as fallback.
    fn caller_location(&mut self) -> Res<Expr> {
        match self.track_caller {
            CallerLocation::Site(fact_id) => {
                let Some(fact) = self.cx.interns.source_fact(fact_id) else {
                    return Err(decline(
                        OpClass::Intrinsic,
                        "`caller_location` carries a source fact missing from interns",
                    ));
                };
                self.cx.caller_location_value(fact)
            }
            CallerLocation::Forward => {
                if !self.cx.func.sig.abi.caller_location {
                    return Err(decline(
                        OpClass::Intrinsic,
                        "`caller_location` forwarding outside a `#[track_caller]` body",
                    ));
                }
                Ok(jsast::id(super::super::CALLER_LOCATION_PARAM))
            }
            CallerLocation::None | CallerLocation::NotTracked => {
                if self.cx.func.sig.abi.caller_location {
                    return Ok(jsast::id(super::super::CALLER_LOCATION_PARAM));
                }
                let Some(fact) = self.cx.current_fact() else {
                    return Err(decline(
                        OpClass::Intrinsic,
                        "`caller_location` outside a `#[track_caller]` body needs the call's source fact",
                    ));
                };
                self.cx.caller_location_value(fact)
            }
        }
    }

    // -----------------------------------------------------------------------------------------
    // Pointers and slices
    // -----------------------------------------------------------------------------------------

    pub(super) fn pointer(&mut self, name: &str) -> Res<Option<Outcome>> {
        Ok(Some(match name {
            "ptr_metadata" => {
                let arg_ty = self.arg_ty(0)?;
                let arg = self.arg(0)?;
                Outcome::Value(self.cx.ptr_metadata(arg_ty, arg)?)
            }
            "aggregate_raw_ptr" => self.aggregate_raw_ptr()?,
            "slice_get_unchecked" => self.slice_get_unchecked()?,
            "offset" | "arith_offset" => match self.pointee_of(0)? {
                None => self.not_a_pointer(name),
                Some(pointee) => {
                    let ptr_val = self.args.first().copied();
                    let (pointer, count) = (self.arg(0)?, self.arg(1)?);
                    Outcome::Value(if name == "arith_offset" {
                        self.cx
                            .ptr_wrapping_add_val(pointee, pointer, ptr_val, count)
                    } else {
                        self.cx.ptr_add_val(pointee, pointer, ptr_val, count)
                    })
                }
            },
            "ptr_offset_from" | "ptr_offset_from_unsigned" => match self.pointee_of(0)? {
                None => self.not_a_pointer(name),
                Some(pointee) => {
                    let lhs_val = self.args.first().copied();
                    let rhs_val = self.args.get(1).copied();
                    let (lhs, rhs) = (self.arg(0)?, self.arg(1)?);
                    Outcome::Value(
                        self.cx
                            .ptr_offset_from_val(pointee, lhs, rhs, lhs_val, rhs_val),
                    )
                }
            },
            "ptr_mask" => match self.pointee_of(0)? {
                None => self.not_a_pointer(name),
                Some(pointee) => {
                    let stride = self
                        .cx
                        .table
                        .get(pointee)
                        .and_then(|d| d.layout.size())
                        .unwrap_or(1);
                    let mask_const = self.constant_u32(1);
                    let ptr_val = self.args.first().copied();
                    let ptr = self.arg(0)?;
                    if mask_const == Some(u32::MAX) {
                        Outcome::Value(ptr)
                    } else {
                        let mask = self.arg(1)?;
                        Outcome::Value(self.lower_ptr_mask(ptr, ptr_val, mask, mask_const, stride))
                    }
                }
            },
            _ => return Ok(None),
        }))
    }

    /// Lowers `ptr_mask(ptr, mask)` with an inline fast path for numeric (including World-2
    /// linear-address) pointers and aligned World-1 pointers under low-bit untagging masks
    /// (`~1`, `~3`, `~7`, `~15`), avoiding `_addr_mint` / `_live_addrs` when low bits are zero.
    fn lower_ptr_mask(
        &mut self,
        ptr: Expr,
        ptr_val: Option<ValueId>,
        mask: Expr,
        mask_const: Option<u32>,
        stride: u64,
    ) -> Expr {
        if self
            .cx
            .ptr_summary_of_val_or_expr(ptr_val, &ptr)
            .world
            .is_world2_linear()
        {
            return jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::BitAnd, ptr, mask),
                jsast::num(0),
            );
        }
        if !self.cx.opts.is_optimized() {
            return shim_call(
                ShimHelper::PtrMask,
                vec![ptr, mask, jsast::num(stride as f64)],
            );
        }
        let p = self.bind_atom(ptr);
        let m = self.bind_atom(mask);
        let is_num = jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, p.to_expr()),
            jsast::string("number"),
        );
        let fast_num = jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::BitAnd, p.to_expr(), m.to_expr()),
            jsast::num(0),
        );
        let fallback = shim_call(
            ShimHelper::PtrMask,
            vec![p.to_expr(), m.into_expr(), jsast::num(stride as f64)],
        );
        let non_num = if let Some(low) = mask_const
            .map(|mc| !mc)
            .filter(|&l| matches!(l, 1 | 3 | 7 | 15))
        {
            let aligned = jsast::binary(
                BinOp::StrictEq,
                shim_call(
                    ShimHelper::PtrAlignMask,
                    vec![
                        p.to_expr(),
                        jsast::num(stride as f64),
                        jsast::num(f64::from(low)),
                    ],
                ),
                jsast::num(0),
            );
            jsast::cond(aligned, p.into_expr(), fallback)
        } else {
            fallback
        };
        jsast::cond(is_num, fast_num, non_num)
    }

    /// `aggregate_raw_ptr(data, meta)`: a pointer built from its two halves.
    fn aggregate_raw_ptr(&mut self) -> Res<Outcome> {
        let pointer_ty = self.ret_ty()?;
        let Some(pointee) = value::pointee_of(self.cx.table, pointer_ty) else {
            return Ok(self.unsupported("`aggregate_raw_ptr` did not return a pointer".to_owned()));
        };
        if matches!(
            value::kind(self.cx.table, pointee),
            Some(TypeKind::Dynamic { .. })
        ) {
            return Ok(Outcome::Value(shim_call(
                ShimHelper::DynFromRaw,
                vec![self.arg(0)?, self.arg(1)?],
            )));
        }
        let fat_str = self.cx.is_fat_str_ptr(pointer_ty);
        let data_ty = self.arg_ty(0)?;
        let data = self.arg(0)?;
        let meta = self.arg(1)?;
        Ok(Outcome::Value(
            self.cx.build_fat_for_value(
                JsCx::fat_ptr_spec(pointee, fat_str, data, meta)
                    .with_data_ty(Some(data_ty))
                    .with_result_val(self.result)
                    .with_data_val(self.args.first().copied()),
            )?,
        ))
    }

    /// `slice_get_unchecked(slice, index)`: a pointer to one element of a slice.
    fn slice_get_unchecked(&mut self) -> Res<Outcome> {
        let table = self.cx.table;
        let slice_ty = self.arg_ty(0)?;
        let Some(pointee) = value::pointee_of(table, slice_ty) else {
            return Ok(self.unsupported("`slice_get_unchecked` on a non-pointer".to_owned()));
        };
        if !matches!(
            value::kind(table, table.peeled(pointee)),
            Some(TypeKind::Slice(_))
        ) {
            return Ok(self.unsupported(
                "`slice_get_unchecked` on a non-slice is not supported by mires".to_owned(),
            ));
        }
        let slice = self.arg(0)?;
        let index = self.arg(1)?;
        let element = ptr::slot(
            ptr::slot_buf(slice.clone()),
            jsast::binary(BinOp::Add, ptr::slot_off(slice), index),
        );
        let ret_ty = self.ret_ty()?;
        Ok(Outcome::Value(if value::is_slot(table, ret_ty) {
            element
        } else {
            ptr::slot_element(element)
        }))
    }

    // -----------------------------------------------------------------------------------------
    // Atomics
    // -----------------------------------------------------------------------------------------

    /// Atomics, lowered as the plain operations they are on a single threaded runtime.
    pub(super) fn atomic(&mut self, name: &str) -> Res<Option<Outcome>> {
        let Some(mut name) = name.strip_prefix("atomic_") else {
            return Ok(None);
        };
        while let Some(stripped) = ORDERINGS.iter().find_map(|ordering| {
            name.strip_suffix(ordering)
                .and_then(|rest| rest.strip_suffix('_'))
        }) {
            name = stripped;
        }
        if matches!(name, "fence" | "singlethreadfence") {
            return Ok(Some(Outcome::Done(Vec::new())));
        }
        let read_modify_write = matches!(
            name,
            "xadd" | "xsub" | "and" | "nand" | "or" | "xor" | "max" | "min" | "umax" | "umin"
        );
        if !read_modify_write && !matches!(name, "load" | "store" | "xchg" | "cxchg" | "cxchgweak")
        {
            return Ok(None);
        }
        let pointee = self.type_at(0)?;
        let ptr_val = self.args.first().copied();
        let ptr_arg = self.arg(0)?;
        let pointer = self.temp(ptr_arg);

        if read_modify_write {
            let read = self.cx.deref_read_val(pointee, pointer.clone(), ptr_val);
            let old = self.temp(read);
            let updated = match self.atomic_update(name, pointee, old.clone())? {
                Ok(updated) => updated,
                Err(outcome) => return Ok(Some(outcome)),
            };
            let write = self
                .cx
                .deref_write_val(pointee, pointer, ptr_val, updated)?;
            self.prelude.extend(write);
            return Ok(Some(Outcome::Value(old)));
        }

        Ok(Some(match name {
            "load" => Outcome::Value(self.cx.deref_read_val(pointee, pointer, ptr_val)),
            "store" => {
                let val = self.arg(1)?;
                Outcome::Done(self.cx.deref_write_val(pointee, pointer, ptr_val, val)?)
            }
            "xchg" => {
                let read = self.cx.deref_read_val(pointee, pointer.clone(), ptr_val);
                let old = self.temp(read);
                let val = self.arg(1)?;
                let write = self.cx.deref_write_val(pointee, pointer, ptr_val, val)?;
                self.prelude.extend(write);
                Outcome::Value(old)
            }
            // Returns `(old, succeeded)`, which is a two element JS array.
            _ => {
                let read = self.cx.deref_read_val(pointee, pointer.clone(), ptr_val);
                let old = self.temp(read);
                let expected = self.arg(1)?;
                let matched = if value::is_raw(self.cx.table, pointee) {
                    self.cx.ptr_eq(pointee, old.clone(), expected)
                } else if value::compares_by_value(self.cx.table, pointee) {
                    jsast::binary(BinOp::StrictEq, old.clone(), expected)
                } else {
                    return Ok(Some(
                        self.unsupported(
                            "an atomic compare and exchange on this type is not supported by \
                         mires: values of that type have no atomic equality"
                                .to_owned(),
                        ),
                    ));
                };
                let matched = self.temp(matched);
                let new_val = self.arg(2)?;
                let write = self
                    .cx
                    .deref_write_val(pointee, pointer, ptr_val, new_val)?;
                self.prelude.push(jsast::if_(matched.clone(), write));
                Outcome::Value(jsast::array(vec![old, matched]))
            }
        }))
    }

    /// The new value a read-modify-write atomic stores, given the old one.
    fn atomic_update(
        &mut self,
        name: &str,
        pointee: TypeId,
        old: Expr,
    ) -> Res<Result<Expr, Outcome>> {
        let table = self.cx.table;
        let operand = self.arg(1)?;
        if matches!(name, "max" | "min" | "umax" | "umin") {
            if value::is_raw(table, pointee) {
                let elem_size = value::pointee_of(table, pointee)
                    .and_then(|pt| table.get(pt).and_then(|d| d.layout.size()))
                    .unwrap_or(1);
                let cmp = shim_call(
                    ShimHelper::PtrCmp,
                    vec![operand.clone(), old.clone(), jsast::num(elem_size as f64)],
                );
                let take_operand = if name.ends_with("max") {
                    jsast::binary(BinOp::Gt, cmp, jsast::num(0))
                } else {
                    jsast::binary(BinOp::Lt, cmp, jsast::num(0))
                };
                return Ok(Ok(jsast::cond(take_operand, operand, old)));
            }
            if !value::compares_by_value(table, pointee) {
                return Ok(Err(self.unsupported(format!(
                    "an atomic `{name}` on this type is not supported by mires"
                ))));
            }
            let take_operand = if name.ends_with("max") {
                jsast::binary(BinOp::Gt, operand.clone(), old.clone())
            } else {
                jsast::binary(BinOp::Lt, operand.clone(), old.clone())
            };
            return Ok(Ok(jsast::cond(take_operand, operand, old)));
        }
        if value::is_raw(table, pointee) {
            let elem_size = value::pointee_of(table, pointee)
                .and_then(|pt| table.get(pt).and_then(|d| d.layout.size()))
                .unwrap_or(1);
            let operand_const = self.constant_u32(1);
            if (name == "and" && operand_const == Some(u32::MAX))
                || (matches!(name, "or" | "xor" | "xadd" | "xsub") && operand_const == Some(0))
            {
                return Ok(Ok(old));
            }
            let op_code = match name {
                "and" => 0,
                "or" => 1,
                "xor" => 2,
                "nand" => 3,
                "xadd" => 4,
                "xsub" => 5,
                _ => {
                    return Ok(Err(self.unsupported(format!(
                        "an atomic `{name}` on this type is not supported by mires"
                    ))));
                }
            };
            if self.cx.opts.is_optimized() {
                let op_arg = if matches!(operand, Expr::Ident(_) | Expr::Num(_)) {
                    operand
                } else {
                    self.temp(operand)
                };
                let is_num = jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, old.clone()),
                    jsast::string("number"),
                );
                let raw_num = match op_code {
                    0 => jsast::binary(BinOp::BitAnd, old.clone(), op_arg.clone()),
                    1 => jsast::binary(BinOp::BitOr, old.clone(), op_arg.clone()),
                    2 => jsast::binary(BinOp::BitXor, old.clone(), op_arg.clone()),
                    3 => jsast::bit_not(jsast::binary(BinOp::BitAnd, old.clone(), op_arg.clone())),
                    4 => jsast::binary(BinOp::Add, old.clone(), op_arg.clone()),
                    _ => jsast::binary(BinOp::Sub, old.clone(), op_arg.clone()),
                };
                let fast_num = jsast::binary(BinOp::UShr, raw_num, jsast::num(0));
                let slow = shim_call(
                    ShimHelper::PtrBitop,
                    vec![
                        jsast::num(op_code),
                        old,
                        op_arg,
                        jsast::num(elem_size as f64),
                    ],
                );
                return Ok(Ok(jsast::cond(is_num, fast_num, slow)));
            }
            return Ok(Ok(shim_call(
                ShimHelper::PtrBitop,
                vec![
                    jsast::num(op_code),
                    old,
                    operand,
                    jsast::num(elem_size as f64),
                ],
            )));
        }
        let Some((signed, bits)) = table.int_info(pointee) else {
            return Ok(Err(self.unsupported(format!(
                "an atomic `{name}` on this type is not supported by mires"
            ))));
        };
        let repr = table.int_repr(pointee);
        let combined = match name {
            "xadd" => jsast::binary(BinOp::Add, old, operand),
            "xsub" => jsast::binary(BinOp::Sub, old, operand),
            "and" => jsast::binary(BinOp::BitAnd, old, operand),
            "or" => jsast::binary(BinOp::BitOr, old, operand),
            "xor" => jsast::binary(BinOp::BitXor, old, operand),
            _ => jsast::bit_not(jsast::binary(BinOp::BitAnd, old, operand)),
        };
        Ok(Ok(value::mask(repr, signed, bits, combined)))
    }
}

/// Traces an inline raw-pointer expression `ptr_val` back to an inline `Cast(PtrToPtr)` from a
/// non-uninit 1-byte pointer (`*const/mut u8|i8`) to a wide integer scalar pointer matching
/// `pointee`, returning `(byte_ptr_val, from_pointee, to_pointee, from_signed)`.
fn match_inline_unscale_scalar_cast(
    cx: &mut JsCx<'_>,
    ptr_val: ValueId,
    pointee: TypeId,
) -> Option<(ValueId, TypeId, TypeId, bool)> {
    let table = cx.table;
    let target_peeled = table.peeled(pointee);
    let mut cur = ptr_val;
    let mut all_inline = true;
    let mut seen = std::collections::BTreeSet::new();
    while seen.insert(cur) {
        if !cx.is_inline(cur) {
            all_inline = false;
        }
        let op = cx.def_of(cur)?;
        match &op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => cur = *inner,
            OpKind::Aggregate { fields, .. } if fields.len() == 1 => cur = fields[0],
            OpKind::Field { base, field: 0, .. } => cur = *base,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                v,
                from,
                to,
            } => {
                let fp = value::pointee_of(table, table.peeled(*from))?;
                let tp = value::pointee_of(table, table.peeled(*to))?;
                if table.crosses_transparent_union(fp) {
                    return None;
                }
                let fp_peeled = table.peeled(fp);
                let Some(TypeKind::Integer {
                    signed: from_signed,
                    width: IntWidth::W8,
                }) = value::kind(table, fp_peeled)
                else {
                    return None;
                };
                if table.peeled(tp) != target_peeled {
                    return None;
                }
                if !all_inline
                    && (cx.is_inline(*v)
                        || !cx.all_unscale_scalar_casts_are_intrinsic_access(
                            fp_peeled,
                            target_peeled,
                        ))
                {
                    return None;
                }
                return Some((*v, fp, tp, *from_signed));
            }
            _ => return None,
        }
    }
    None
}

/// Emits World-2 linear little-endian 64-bit `(lo, hi)` `Int32` pair load statements from `p`
/// into `res_lo` / `res_hi` (fast aligned `_w2_i32` path + unaligned `_w2_dv.getInt32` fallback).
fn emit_w2_unscale_pair_load(
    cx: &mut JsCx<'_>,
    p: &Expr,
    check_uaf: bool,
    res_lo: &str,
    res_hi: &str,
) -> Vec<Stmt> {
    let w2_view = |h: ShimHelper| jsast::member(jsast::id("__rt"), h.name());
    let mut out = Vec::new();
    if check_uaf {
        out.push(jsast::expr_stmt(shim_call(
            ShimHelper::W2CheckLive,
            vec![p.clone()],
        )));
    }
    let idx_expr = jsast::binary(
        BinOp::UShr,
        jsast::binary(BinOp::Shl, p.clone(), jsast::num(1)),
        jsast::num(3),
    );
    let (bind_idx, idx_id) = cx.temp(idx_expr);
    let aligned = vec![
        bind_idx,
        jsast::assign_stmt(
            jsast::AssignTarget::ident(res_lo.to_owned()),
            jsast::index(w2_view(ShimHelper::W2I32), idx_id.clone()),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(res_hi.to_owned()),
            jsast::index(
                w2_view(ShimHelper::W2I32),
                jsast::binary(BinOp::Add, idx_id, jsast::num(1)),
            ),
        ),
    ];
    let byte_off = jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(0x7fff_ffff_u32));
    let (bind_off, off_id) = cx.temp(byte_off);
    let unaligned = vec![
        bind_off,
        jsast::assign_stmt(
            jsast::AssignTarget::ident(res_lo.to_owned()),
            jsast::method_call(
                w2_view(ShimHelper::W2Dv),
                "getInt32",
                vec![off_id.clone(), Expr::Bool(true)],
            ),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident(res_hi.to_owned()),
            jsast::method_call(
                w2_view(ShimHelper::W2Dv),
                "getInt32",
                vec![
                    jsast::binary(BinOp::Add, off_id, jsast::num(4)),
                    Expr::Bool(true),
                ],
            ),
        ),
    ];
    out.push(jsast::if_else(
        jsast::binary(
            BinOp::StrictEq,
            jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(3)),
            jsast::num(0),
        ),
        aligned,
        unaligned,
    ));
    out
}

/// Emits World-2 linear little-endian 16/32/64-bit scalar load statements from `p` into `res`.
fn emit_w2_unscale_scalar_load(
    cx: &mut JsCx<'_>,
    p: &Expr,
    check_uaf: bool,
    bits: u32,
    signed: bool,
    int32_only: bool,
    res: &str,
) -> Vec<Stmt> {
    let w2_view = |h: ShimHelper| jsast::member(jsast::id("__rt"), h.name());
    if bits == 64 {
        let lo_var = cx.alloc_temp();
        let hi_var = cx.alloc_temp();
        let mut out = emit_w2_unscale_pair_load(cx, p, check_uaf, &lo_var, &hi_var);
        let packed = super::super::i64_pair::I64PairExpr::from_names(lo_var, hi_var)
            .into_bigint(signed)
            .into_expr();
        out.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(res.to_owned()),
            packed,
        ));
        return out;
    }
    let mut out = Vec::new();
    if check_uaf {
        out.push(jsast::expr_stmt(shim_call(
            ShimHelper::W2CheckLive,
            vec![p.clone()],
        )));
    }
    let (align_mask, view, shift, dv_get) = match (bits, signed || int32_only) {
        (16, true) => (1u32, ShimHelper::W2I16, 2u32, "getInt16"),
        (16, false) => (1u32, ShimHelper::W2U16, 2u32, "getUint16"),
        (32, true) => (3u32, ShimHelper::W2I32, 3u32, "getInt32"),
        (32, false) => (3u32, ShimHelper::W2U32, 3u32, "getUint32"),
        _ => unreachable!(),
    };
    let idx_expr = jsast::binary(
        BinOp::UShr,
        jsast::binary(BinOp::Shl, p.clone(), jsast::num(1)),
        jsast::num(shift),
    );
    let byte_off = jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(0x7fff_ffff_u32));
    let val = jsast::cond(
        jsast::binary(
            BinOp::StrictEq,
            jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(align_mask)),
            jsast::num(0),
        ),
        jsast::index(w2_view(view), idx_expr),
        jsast::method_call(
            w2_view(ShimHelper::W2Dv),
            dv_get,
            vec![byte_off, Expr::Bool(true)],
        ),
    );
    out.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(res.to_owned()),
        val,
    ));
    out
}

/// Emits World-2 linear little-endian 16/32/64-bit scalar store statements to `p`.
fn emit_w2_unscale_scalar_store(
    cx: &mut JsCx<'_>,
    p: &Expr,
    check_uaf: bool,
    bits: u32,
    lo_or_val: &Expr,
    hi_opt: Option<&Expr>,
) -> Vec<Stmt> {
    let w2_view = |h: ShimHelper| jsast::member(jsast::id("__rt"), h.name());
    let mut out = Vec::new();
    if check_uaf {
        out.push(jsast::expr_stmt(shim_call(
            ShimHelper::W2CheckLive,
            vec![p.clone()],
        )));
    }
    if bits == 64 {
        let hi = hi_opt.expect("64-bit World-2 store requires hi word");
        let idx_expr = jsast::binary(
            BinOp::UShr,
            jsast::binary(BinOp::Shl, p.clone(), jsast::num(1)),
            jsast::num(3),
        );
        let (bind_idx, idx_id) = cx.temp(idx_expr);
        let aligned = vec![
            bind_idx,
            jsast::assign_stmt(
                jsast::AssignTarget::index(w2_view(ShimHelper::W2I32), idx_id.clone()),
                lo_or_val.clone(),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::index(
                    w2_view(ShimHelper::W2I32),
                    jsast::binary(BinOp::Add, idx_id, jsast::num(1)),
                ),
                hi.clone(),
            ),
        ];
        let byte_off = jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(0x7fff_ffff_u32));
        let (bind_off, off_id) = cx.temp(byte_off);
        let unaligned = vec![
            bind_off,
            jsast::expr_stmt(jsast::method_call(
                w2_view(ShimHelper::W2Dv),
                "setInt32",
                vec![off_id.clone(), lo_or_val.clone(), Expr::Bool(true)],
            )),
            jsast::expr_stmt(jsast::method_call(
                w2_view(ShimHelper::W2Dv),
                "setInt32",
                vec![
                    jsast::binary(BinOp::Add, off_id, jsast::num(4)),
                    hi.clone(),
                    Expr::Bool(true),
                ],
            )),
        ];
        out.push(jsast::if_else(
            jsast::binary(
                BinOp::StrictEq,
                jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(3)),
                jsast::num(0),
            ),
            aligned,
            unaligned,
        ));
        return out;
    }
    let (align_mask, view, shift, dv_set) = match bits {
        16 => (1u32, ShimHelper::W2U16, 2u32, "setUint16"),
        32 => (3u32, ShimHelper::W2U32, 3u32, "setUint32"),
        _ => unreachable!(),
    };
    let idx_expr = jsast::binary(
        BinOp::UShr,
        jsast::binary(BinOp::Shl, p.clone(), jsast::num(1)),
        jsast::num(shift),
    );
    let byte_off = jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(0x7fff_ffff_u32));
    out.push(jsast::if_else(
        jsast::binary(
            BinOp::StrictEq,
            jsast::binary(BinOp::BitAnd, p.clone(), jsast::num(align_mask)),
            jsast::num(0),
        ),
        vec![jsast::assign_stmt(
            jsast::AssignTarget::index(w2_view(view), idx_expr),
            lo_or_val.clone(),
        )],
        vec![jsast::expr_stmt(jsast::method_call(
            w2_view(ShimHelper::W2Dv),
            dv_set,
            vec![byte_off, lo_or_val.clone(), Expr::Bool(true)],
        ))],
    ));
    out
}

/// Cross-track hook for `emit.rs::emit_i64_value_op_stmts` (`OpKind::Deref(ptr)`), and shared
/// 64-bit pair load path for `read_via_copy` / `volatile_load` / `unaligned_volatile_load`:
/// lowers a single-access 64-bit deref through an inline byte-to-`u64`/`i64` `unscale_scalar`
/// cast directly into an `Int32` `(lo, hi)` pair (zero `BigInt`, zero Float64, zero Proxy on
/// flat byte buffers), dispatching `World2Linear` / `MixedStraddling` pointers cleanly to
/// `_w2_i32` / `_w2_dv` and falling back to `__rt.unscale_scalar` for scaled/fresh/Proxy pointers.
pub(in super::super) fn try_lower_unscale_scalar_read_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    pointee: TypeId,
    ptr_val: ValueId,
) -> Res<Option<super::super::i64_pair::I64PairExpr>> {
    if !cx.opts.is_optimized() || !cx.is_i64_ty(pointee) || cx.is_direct_ref_copy_cast(ptr_val) {
        return Ok(None);
    }
    let Some((_signed, 64)) = super::super::ptr::scalar_int_le_spec(cx.table, pointee) else {
        return Ok(None);
    };
    let Some((byte_ptr_val, from_pointee, to_pointee, from_signed)) =
        match_inline_unscale_scalar_cast(cx, ptr_val, pointee)
    else {
        return Ok(None);
    };
    let peeled_to = cx.table.peeled(to_pointee);
    let byte_ptr_expr = cx.expr_of(byte_ptr_val)?;
    let p = cx.bind_atom(stmts, byte_ptr_expr);
    let p_world = cx
        .ptr_summary_of_val_or_expr(Some(byte_ptr_val), p.as_expr())
        .world;
    let ptr_world = cx.ptr_summary_of_val(Some(ptr_val)).world;
    let is_w2 = p_world.is_world2_linear();
    let needs_w2 = !is_w2 && (p_world.needs_w2_guard() || ptr_world.needs_w2_guard());
    let res_lo = cx.alloc_temp();
    let res_hi = cx.alloc_temp();
    if is_w2 {
        let check_uaf = cx.w2_deref_needs_uaf_check(pointee, Some(ptr_val), p.as_expr());
        stmts.extend(emit_w2_unscale_pair_load(
            cx,
            p.as_expr(),
            check_uaf,
            &res_lo,
            &res_hi,
        ));
        return Ok(Some(super::super::i64_pair::I64PairExpr::from_names(
            res_lo, res_hi,
        )));
    }
    let fb_ptr = cx.unscale_byte_ptr_to(from_pointee, to_pointee, peeled_to, 8, p.to_expr());
    let buf_var = cx.alloc_temp();
    let off_var = cx.alloc_temp();
    let buf_id = jsast::id(buf_var.clone());
    let off_id = jsast::id(off_var.clone());
    let guard =
        super::super::ptr::flat_byte_buf_guard(cx, p.as_expr(), &buf_var, &off_var, 8, from_signed);
    let (fast_lo, fast_hi) =
        super::super::ptr::le_byte_load_64_pair(&buf_id, &off_id, true).into_pair();
    let fast = vec![
        jsast::assign_stmt(jsast::AssignTarget::ident(res_lo.clone()), fast_lo),
        jsast::assign_stmt(jsast::AssignTarget::ident(res_hi.clone()), fast_hi),
    ];
    let (bu, u_id) = cx.temp(fb_ptr);
    let (bf, fb_val) = cx.temp(ptr::slot_element(u_id));
    let (slow_lo, slow_hi) = super::super::i64_pair::BigIntExpr::from_bigint(fb_val)
        .unpack_to_pair()
        .into_pair();
    let slow = vec![
        bu,
        bf,
        jsast::assign_stmt(jsast::AssignTarget::ident(res_lo.clone()), slow_lo),
        jsast::assign_stmt(jsast::AssignTarget::ident(res_hi.clone()), slow_hi),
    ];
    let world1_if = jsast::if_else(guard, fast, slow);
    if needs_w2 {
        let check_uaf = cx.w2_deref_needs_uaf_check(pointee, Some(ptr_val), p.as_expr());
        let w2_body = emit_w2_unscale_pair_load(cx, p.as_expr(), check_uaf, &res_lo, &res_hi);
        stmts.push(jsast::if_else(
            JsCx::world2_ptr_guard(p.as_expr()),
            w2_body,
            vec![world1_if],
        ));
    } else {
        stmts.push(world1_if);
    }
    Ok(Some(super::super::i64_pair::I64PairExpr::from_names(
        res_lo, res_hi,
    )))
}

/// Lowers single-access `read_via_copy` / `write_via_move` (and volatile/unaligned siblings)
/// through an inline byte-to-scalar `unscale_scalar` cast directly to guarded bitwise LE byte
/// loads/stores (returning `(lo, hi)` `Lowered::Pair` for 64-bit reads and reading `(lo, hi)`
/// directly via `pair_of` for 64-bit writes — never Float64, and avoiding `BigInt` + Proxy
/// overhead on `hashbrown`, `memchr`, `serde_json`, and `regex`).
#[expect(
    clippy::too_many_lines,
    reason = "handles World-2 linear, MixedStraddling, and World-1 guarded LE read/write paths"
)]
pub(super) fn try_lower_unscale_scalar_access(
    cx: &mut JsCx<'_>,
    name: &str,
    types: &[TypeId],
    args: &[ValueId],
    result_ty: Option<TypeId>,
    int32_only: bool,
) -> Res<Option<Lowered>> {
    let is_read = matches!(
        name,
        "read_via_copy" | "volatile_load" | "unaligned_volatile_load"
    );
    let is_write = matches!(
        name,
        "write_via_move" | "volatile_store" | "unaligned_volatile_store" | "nontemporal_store"
    );
    if !is_read && !is_write {
        return Ok(None);
    }
    let Some(&pointee) = types.first() else {
        return Ok(None);
    };
    let Some((signed, bits)) = super::super::ptr::scalar_int_le_spec(cx.table, pointee) else {
        return Ok(None);
    };
    let Some(&ptr_val) = args.first() else {
        return Ok(None);
    };
    if cx.is_direct_ref_copy_cast(ptr_val) {
        return Ok(None);
    }
    if is_read && bits == 64 && result_ty.is_some_and(|rt| cx.is_i64_ty(rt)) {
        let mut stmts = Vec::new();
        if let Some(pair) = try_lower_unscale_scalar_read_pair(cx, &mut stmts, pointee, ptr_val)? {
            return Ok(Some(Lowered::Pair(stmts, pair)));
        }
    }
    let Some((byte_ptr_val, from_pointee, to_pointee, from_signed)) =
        match_inline_unscale_scalar_cast(cx, ptr_val, pointee)
    else {
        return Ok(None);
    };
    let width = u64::from(bits / 8);
    let peeled_to = cx.table.peeled(to_pointee);

    let mut stmts = Vec::new();
    let byte_ptr_expr = cx.expr_of(byte_ptr_val)?;
    let p = cx.bind_atom(&mut stmts, byte_ptr_expr);
    let p_world = cx
        .ptr_summary_of_val_or_expr(Some(byte_ptr_val), p.as_expr())
        .world;
    let ptr_world = cx.ptr_summary_of_val(Some(ptr_val)).world;
    let is_w2 = p_world.is_world2_linear();
    let needs_w2 = !is_w2 && (p_world.needs_w2_guard() || ptr_world.needs_w2_guard());

    if is_read {
        let res = cx.alloc_temp();
        if is_w2 {
            let check_uaf = cx.w2_deref_needs_uaf_check(pointee, Some(ptr_val), p.as_expr());
            stmts.extend(emit_w2_unscale_scalar_load(
                cx,
                p.as_expr(),
                check_uaf,
                bits,
                signed,
                int32_only,
                &res,
            ));
            return Ok(Some(Lowered::Value(stmts, jsast::id(res))));
        }
        let fb_ptr =
            cx.unscale_byte_ptr_to(from_pointee, to_pointee, peeled_to, width, p.to_expr());
        let buf_var = cx.alloc_temp();
        let off_var = cx.alloc_temp();
        let buf_id = jsast::id(buf_var.clone());
        let off_id = jsast::id(off_var.clone());
        let guard = super::super::ptr::flat_byte_buf_guard(
            cx,
            p.as_expr(),
            &buf_var,
            &off_var,
            width,
            from_signed,
        );
        let fast_val = match bits {
            16 | 32 => super::super::ptr::le_byte_load_32(
                &buf_id, &off_id, 0, bits, signed, true, int32_only,
            ),
            64 => super::super::ptr::le_byte_load_64_pair(&buf_id, &off_id, true)
                .into_bigint(signed)
                .into_expr(),
            _ => unreachable!(),
        };
        let (bu, u_id) = cx.temp(fb_ptr);
        let fast = vec![jsast::assign_stmt(
            jsast::AssignTarget::ident(res.clone()),
            fast_val,
        )];
        let slow = vec![
            bu,
            jsast::assign_stmt(
                jsast::AssignTarget::ident(res.clone()),
                ptr::slot_element(u_id),
            ),
        ];
        let world1_if = jsast::if_else(guard, fast, slow);
        if needs_w2 {
            let check_uaf = cx.w2_deref_needs_uaf_check(pointee, Some(ptr_val), p.as_expr());
            let w2_body = emit_w2_unscale_scalar_load(
                cx,
                p.as_expr(),
                check_uaf,
                bits,
                signed,
                int32_only,
                &res,
            );
            stmts.push(jsast::if_else(
                JsCx::world2_ptr_guard(p.as_expr()),
                w2_body,
                vec![world1_if],
            ));
        } else {
            stmts.push(world1_if);
        }
        return Ok(Some(Lowered::Value(stmts, jsast::id(res))));
    }

    // Write path (`write_via_move` / `volatile_store` / `unaligned_volatile_store` / `nontemporal_store`).
    let Some(&val_arg) = args.get(1) else {
        return Ok(None);
    };
    if bits == 64 && cx.is_i64_value(val_arg) {
        let pair = cx.pair_of(val_arg)?.materialize(cx, &mut stmts);
        if is_w2 {
            let check_uaf = cx.w2_deref_needs_uaf_check(pointee, Some(ptr_val), p.as_expr());
            stmts.extend(emit_w2_unscale_scalar_store(
                cx,
                p.as_expr(),
                check_uaf,
                64,
                pair.lo.as_expr(),
                Some(pair.hi.as_expr()),
            ));
            return Ok(Some(Lowered::Done(stmts)));
        }
        let fb_ptr =
            cx.unscale_byte_ptr_to(from_pointee, to_pointee, peeled_to, width, p.to_expr());
        let buf_var = cx.alloc_temp();
        let off_var = cx.alloc_temp();
        let buf_id = jsast::id(buf_var.clone());
        let off_id = jsast::id(off_var.clone());
        let guard = super::super::ptr::flat_byte_buf_guard(
            cx,
            p.as_expr(),
            &buf_var,
            &off_var,
            width,
            from_signed,
        );
        let fast = super::super::ptr::le_byte_store_stmts(
            &buf_id,
            &off_id,
            pair.lo.as_expr(),
            Some(pair.hi.as_expr()),
            8,
            from_signed,
        );
        let w2_body = if needs_w2 {
            let check_uaf = cx.w2_deref_needs_uaf_check(pointee, Some(ptr_val), p.as_expr());
            Some(emit_w2_unscale_scalar_store(
                cx,
                p.as_expr(),
                check_uaf,
                64,
                pair.lo.as_expr(),
                Some(pair.hi.as_expr()),
            ))
        } else {
            None
        };
        let (bu, u_id) = cx.temp(fb_ptr);
        let slow = vec![
            bu,
            jsast::assign_stmt(
                ptr::slot_element_target(u_id),
                pair.into_bigint(signed).into_expr(),
            ),
        ];
        let world1_if = jsast::if_else(guard, fast, slow);
        if let Some(w2_body) = w2_body {
            stmts.push(jsast::if_else(
                JsCx::world2_ptr_guard(p.as_expr()),
                w2_body,
                vec![world1_if],
            ));
        } else {
            stmts.push(world1_if);
        }
        return Ok(Some(Lowered::Done(stmts)));
    }
    let val_expr = cx.expr_of(val_arg)?;
    let v = cx.bind_atom(&mut stmts, val_expr).into_expr();
    if is_w2 {
        let check_uaf = cx.w2_deref_needs_uaf_check(pointee, Some(ptr_val), p.as_expr());
        if bits == 64 {
            let (lo_e, hi_e) = super::super::i64_pair::BigIntExpr::from_bigint(v)
                .unpack_to_pair()
                .into_pair();
            let (bl, lo_id) = cx.temp(lo_e);
            let (bh, hi_id) = cx.temp(hi_e);
            stmts.push(bl);
            stmts.push(bh);
            stmts.extend(emit_w2_unscale_scalar_store(
                cx,
                p.as_expr(),
                check_uaf,
                64,
                &lo_id,
                Some(&hi_id),
            ));
        } else {
            stmts.extend(emit_w2_unscale_scalar_store(
                cx,
                p.as_expr(),
                check_uaf,
                bits,
                &v,
                None,
            ));
        }
        return Ok(Some(Lowered::Done(stmts)));
    }
    let fb_ptr = cx.unscale_byte_ptr_to(from_pointee, to_pointee, peeled_to, width, p.to_expr());
    let buf_var = cx.alloc_temp();
    let off_var = cx.alloc_temp();
    let buf_id = jsast::id(buf_var.clone());
    let off_id = jsast::id(off_var.clone());
    let guard = super::super::ptr::flat_byte_buf_guard(
        cx,
        p.as_expr(),
        &buf_var,
        &off_var,
        width,
        from_signed,
    );
    let fast = if bits == 64 {
        let (lo_e, hi_e) = super::super::i64_pair::BigIntExpr::from_bigint(v.clone())
            .unpack_to_pair()
            .into_pair();
        let (bl, lo_id) = cx.temp(lo_e);
        let (bh, hi_id) = cx.temp(hi_e);
        let mut body = vec![bl, bh];
        body.extend(super::super::ptr::le_byte_store_stmts(
            &buf_id,
            &off_id,
            &lo_id,
            Some(&hi_id),
            8,
            from_signed,
        ));
        body
    } else {
        super::super::ptr::le_byte_store_stmts(&buf_id, &off_id, &v, None, width, from_signed)
    };
    let (bu, u_id) = cx.temp(fb_ptr);
    let slow = vec![
        bu,
        jsast::assign_stmt(ptr::slot_element_target(u_id), v.clone()),
    ];
    let world1_if = jsast::if_else(guard, fast, slow);
    if needs_w2 {
        let check_uaf = cx.w2_deref_needs_uaf_check(pointee, Some(ptr_val), p.as_expr());
        let w2_body = if bits == 64 {
            let (lo_e, hi_e) = super::super::i64_pair::BigIntExpr::from_bigint(v)
                .unpack_to_pair()
                .into_pair();
            let (bl, lo_id) = cx.temp(lo_e);
            let (bh, hi_id) = cx.temp(hi_e);
            let mut body = vec![bl, bh];
            body.extend(emit_w2_unscale_scalar_store(
                cx,
                p.as_expr(),
                check_uaf,
                64,
                &lo_id,
                Some(&hi_id),
            ));
            body
        } else {
            emit_w2_unscale_scalar_store(cx, p.as_expr(), check_uaf, bits, &v, None)
        };
        stmts.push(jsast::if_else(
            JsCx::world2_ptr_guard(p.as_expr()),
            w2_body,
            vec![world1_if],
        ));
    } else {
        stmts.push(world1_if);
    }
    Ok(Some(Lowered::Done(stmts)))
}

/// Whether a type has no values at all, as far as this schema can tell.
fn is_uninhabited(cx: &JsCx<'_>, ty: TypeId) -> bool {
    value::is_uninhabited(cx.table, ty)
}

/// Whether all-zero bytes are provably invalid for `ty` from the type table facts.
fn is_zero_invalid(cx: &JsCx<'_>, ty: TypeId) -> bool {
    is_zero_invalid_at(cx, ty, 0)
}

fn is_zero_invalid_at(cx: &JsCx<'_>, ty: TypeId, depth: usize) -> bool {
    if depth >= 32 {
        return false;
    }
    if value::is_uninhabited(cx.table, ty) {
        return true;
    }
    let Some(desc) = cx.table.get(ty) else {
        return false;
    };
    if let Some(name) = desc.name.and_then(|s| cx.interns.str(s)) {
        if name.starts_with("core::num::nonzero::NonZero<")
            || name.starts_with("core::ptr::non_null::NonNull<")
        {
            return true;
        }
    }
    match &desc.kind {
        TypeKind::Never | TypeKind::Reference { .. } | TypeKind::FnPtr { .. } => true,
        TypeKind::Tuple(elems) => elems.iter().any(|&e| is_zero_invalid_at(cx, e, depth + 1)),
        TypeKind::Array { element, length } => {
            *length > 0 && is_zero_invalid_at(cx, *element, depth + 1)
        }
        TypeKind::Pattern(base) => is_zero_invalid_at(cx, *base, depth + 1),
        TypeKind::Adt { kind, .. } => match kind {
            AdtKind::Struct { fields, .. } => fields
                .iter()
                .any(|f| is_zero_invalid_at(cx, f.ty, depth + 1)),
            AdtKind::Union { fields, .. } => {
                !fields.is_empty()
                    && fields
                        .iter()
                        .all(|f| is_zero_invalid_at(cx, f.ty, depth + 1))
            }
            AdtKind::Enum {
                variants,
                tag_layout,
                ..
            } => {
                if variants.is_empty() {
                    true
                } else if variants.len() == 1 {
                    variants[mires_object::jir::types::VariantIdx(0)]
                        .fields
                        .iter()
                        .any(|f| is_zero_invalid_at(cx, f.ty, depth + 1))
                } else {
                    match tag_layout {
                        EnumTagLayout::Niche(_) => false,
                        EnumTagLayout::None => !variants.iter().any(|v| {
                            !v.fields
                                .iter()
                                .any(|f| is_zero_invalid_at(cx, f.ty, depth + 1))
                        }),
                        EnumTagLayout::Direct(width) => !variants.iter().any(|v| {
                            width.truncate(v.logical_discr as u128) == 0
                                && !v
                                    .fields
                                    .iter()
                                    .any(|f| is_zero_invalid_at(cx, f.ty, depth + 1))
                        }),
                    }
                }
            }
            AdtKind::Opaque => false,
        },
        _ => false,
    }
}

/// Whether `mem::uninitialized` (0x01-filled / uninit memory) is provably invalid for `ty`.
fn is_uninit_invalid(cx: &JsCx<'_>, ty: TypeId) -> bool {
    is_uninit_invalid_at(cx, ty, 0)
}

fn is_uninit_invalid_at(cx: &JsCx<'_>, ty: TypeId, depth: usize) -> bool {
    if depth >= 32 {
        return false;
    }
    if value::is_uninhabited(cx.table, ty) {
        return true;
    }
    let Some(desc) = cx.table.get(ty) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Never | TypeKind::Reference { .. } | TypeKind::FnPtr { .. } | TypeKind::Char => {
            true
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&e| is_uninit_invalid_at(cx, e, depth + 1)),
        TypeKind::Array { element, length } => {
            *length > 0 && is_uninit_invalid_at(cx, *element, depth + 1)
        }
        TypeKind::Pattern(base) => is_uninit_invalid_at(cx, *base, depth + 1),
        TypeKind::Adt { kind, .. } => match kind {
            AdtKind::Struct { fields, .. } => fields
                .iter()
                .any(|f| is_uninit_invalid_at(cx, f.ty, depth + 1)),
            AdtKind::Union { fields, .. } => {
                !fields.is_empty()
                    && fields
                        .iter()
                        .all(|f| is_uninit_invalid_at(cx, f.ty, depth + 1))
            }
            AdtKind::Enum {
                variants,
                tag_layout,
                ..
            } => {
                if variants.is_empty() {
                    true
                } else if variants.len() == 1 {
                    variants[mires_object::jir::types::VariantIdx(0)]
                        .fields
                        .iter()
                        .any(|f| is_uninit_invalid_at(cx, f.ty, depth + 1))
                } else {
                    match tag_layout {
                        EnumTagLayout::Niche(_) => false,
                        EnumTagLayout::None => !variants.iter().any(|v| {
                            !v.fields
                                .iter()
                                .any(|f| is_uninit_invalid_at(cx, f.ty, depth + 1))
                        }),
                        EnumTagLayout::Direct(width) => {
                            let ones = (0..width.bytes()).fold(0u128, |acc, _| (acc << 8) | 1);
                            !variants.iter().any(|v| {
                                width.truncate(v.logical_discr as u128) == ones
                                    && !v
                                        .fields
                                        .iter()
                                        .any(|f| is_uninit_invalid_at(cx, f.ty, depth + 1))
                            })
                        }
                    }
                }
            }
            AdtKind::Opaque => false,
        },
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{AnyStage, Func, FuncBuilder, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{OriginId, SourceFact};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, ConstTree, DefinitionId, DirectItemRef, FnBody, ItemId,
        Signature,
    };
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor,
        VariantDescriptor,
    };

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{lower_func_probe, LowerInput, StrWireRepr, EMPTY_CALL_RETARGETS};
    use crate::opts::{OptimizerConfig, Opts, Profile};

    const O: OriginId = OriginId(0);
    const UNIT: TypeId = TypeId(1);
    const U8: TypeId = TypeId(2);
    const U16: TypeId = TypeId(3);
    const U32: TypeId = TypeId(4);
    const U64: TypeId = TypeId(5);
    const I64: TypeId = TypeId(6);
    const BOOL: TypeId = TypeId(7);
    const CHAR: TypeId = TypeId(8);
    const NEVER: TypeId = TypeId(9);
    const REF_U32: TypeId = TypeId(10);
    const PTR_CONST_U8: TypeId = TypeId(11);
    const PTR_MUT_U8: TypeId = TypeId(12);
    const PTR_CONST_U16: TypeId = TypeId(13);
    const PTR_MUT_U16: TypeId = TypeId(14);
    const PTR_CONST_U32: TypeId = TypeId(15);
    const PTR_MUT_U32: TypeId = TypeId(16);
    const PTR_CONST_U64: TypeId = TypeId(17);
    const PTR_MUT_U64: TypeId = TypeId(18);
    const PTR_CONST_I64: TypeId = TypeId(19);
    const SLICE_U8: TypeId = TypeId(20);
    const REF_SLICE_U8: TypeId = TypeId(21);
    const PTR_SLICE_U8: TypeId = TypeId(22);
    const THIN_U8: TypeId = TypeId(23);
    const DYN_TRAIT: TypeId = TypeId(24);
    const PTR_DYN: TypeId = TypeId(25);
    const FN_PTR: TypeId = TypeId(26);
    const FN_DEF: TypeId = TypeId(27);
    const CLONE_STRUCT: TypeId = TypeId(28);
    const PTR_CLONE_STRUCT: TypeId = TypeId(29);
    const PACK_TUP: TypeId = TypeId(30);
    const NONZERO_U32: TypeId = TypeId(31);
    const NONNULL_U32: TypeId = TypeId(32);
    const TUP_WITH_REF: TypeId = TypeId(33);
    const ARR_REF_2: TypeId = TypeId(34);
    const ARR_REF_0: TypeId = TypeId(35);
    const ARR_CHAR_2: TypeId = TypeId(36);
    const STRUCT_WITH_REF: TypeId = TypeId(37);
    const UNION_ALL_BAD: TypeId = TypeId(38);
    const UNION_ONE_OK: TypeId = TypeId(39);
    const ENUM_EMPTY: TypeId = TypeId(40);
    const ENUM_SINGLE_BAD: TypeId = TypeId(41);
    const ENUM_NICHE: TypeId = TypeId(42);
    const ENUM_NONE_BAD: TypeId = TypeId(43);
    const ENUM_DIRECT_23: TypeId = TypeId(44);
    const ENUM_DIRECT_01: TypeId = TypeId(45);
    const PTR_PTR_U8: TypeId = TypeId(46);
    const OVF_PTR_U8: TypeId = TypeId(47);
    const OVF_U32: TypeId = TypeId(48);
    const OVF_STRUCT: TypeId = TypeId(49);
    const STR_TY: TypeId = TypeId(50);
    const REF_STR: TypeId = TypeId(51);
    const LOCATION: TypeId = TypeId(52);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        }
    }

    fn def(h: u64) -> DefinitionId {
        DefinitionId {
            crate_id: 3,
            local_hash: h,
        }
    }

    fn intern_base_and_ptr_types(interns: &mut Interns) {
        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();
        let s_rt_fn = interns.intern_str("runtime_arm_fn");

        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(UNIT),
        });
        for (id, signed, width, size) in [
            (U8, false, IntWidth::W8, 1u64),
            (U16, false, IntWidth::W16, 2),
            (U32, false, IntWidth::W32, 4),
            (U64, false, IntWidth::W64, 8),
            (I64, true, IntWidth::W64, 8),
        ] {
            let mut js = base_js(id);
            js.shape = mires_object::jir::types::JsShape::Int(IntFacts { signed, width });
            js.byte_element = width == IntWidth::W8;
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer { signed, width },
                layout: LayoutFacts::sized(size, NonZeroU64::new(size).unwrap()),
                js,
            });
        }
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: base_js(BOOL),
        });
        interns.intern_type(TypeDescriptor {
            id: CHAR,
            name: None,
            kind: TypeKind::Char,
            layout: LayoutFacts::sized(4, align4),
            js: base_js(CHAR),
        });
        interns.intern_type(TypeDescriptor {
            id: NEVER,
            name: None,
            kind: TypeKind::Never,
            layout: LayoutFacts::zst(),
            js: base_js(NEVER),
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_U8,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::default(),
            js: base_js(SLICE_U8),
        });
        interns.intern_type(TypeDescriptor {
            id: DYN_TRAIT,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(def(
                    24,
                ))),
                auto: Vec::new(),
            },
            layout: LayoutFacts::default(),
            js: base_js(DYN_TRAIT),
        });
        for (id, pointee, form, raw, mutable) in [
            (REF_U32, U32, PointerForm::Slot, false, false),
            (PTR_CONST_U8, U8, PointerForm::Slot, true, false),
            (PTR_MUT_U8, U8, PointerForm::Slot, true, true),
            (PTR_CONST_U16, U16, PointerForm::Slot, true, false),
            (PTR_MUT_U16, U16, PointerForm::Slot, true, true),
            (PTR_CONST_U32, U32, PointerForm::Slot, true, false),
            (PTR_MUT_U32, U32, PointerForm::Slot, true, true),
            (PTR_CONST_U64, U64, PointerForm::Slot, true, false),
            (PTR_MUT_U64, U64, PointerForm::Slot, true, true),
            (PTR_CONST_I64, I64, PointerForm::Slot, true, false),
            (REF_SLICE_U8, SLICE_U8, PointerForm::FatSlice, false, false),
            (PTR_SLICE_U8, SLICE_U8, PointerForm::FatSlice, true, false),
            (THIN_U8, U8, PointerForm::Thin, true, false),
            (PTR_DYN, DYN_TRAIT, PointerForm::FatDyn, true, false),
            (
                PTR_CLONE_STRUCT,
                CLONE_STRUCT,
                PointerForm::Thin,
                true,
                true,
            ),
            (PTR_PTR_U8, PTR_CONST_U8, PointerForm::Slot, true, true),
        ] {
            let mut js = base_js(id);
            js.shape = mires_object::jir::types::JsShape::Pointer(form);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: if raw {
                    TypeKind::RawPointer { pointee, mutable }
                } else {
                    TypeKind::Reference { pointee, mutable }
                },
                layout: LayoutFacts::sized(
                    if matches!(form, PointerForm::FatSlice | PointerForm::FatDyn) {
                        16
                    } else {
                        8
                    },
                    align8,
                ),
                js,
            });
        }
        let fn_sig = interns.intern_sig(mires_object::jir::types::SigDescriptor {
            inputs: Vec::new(),
            output: U32,
            abi: mires_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.intern_type(TypeDescriptor {
            id: FN_PTR,
            name: None,
            kind: TypeKind::FnPtr { sig: fn_sig },
            layout: LayoutFacts::sized(8, align8),
            js: base_js(FN_PTR),
        });
        interns.intern_type(TypeDescriptor {
            id: FN_DEF,
            name: None,
            kind: TypeKind::FnDef {
                def: def(27),
                sig: fn_sig,
                instance: Some(DirectItemRef {
                    item: ItemId {
                        definition: def(27),
                        instantiation: 0,
                    },
                    link_name: s_rt_fn,
                }),
            },
            layout: LayoutFacts::zst(),
            js: base_js(FN_DEF),
        });
    }

    fn intern_aggregate_and_union_types(interns: &mut Interns) {
        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();
        let s_f = interns.intern_str("f");
        let s_nz = interns.intern_str("core::num::nonzero::NonZero<u32>");
        let s_nn = interns.intern_str("core::ptr::non_null::NonNull<u32>");
        let s_st = interns.intern_str("S");

        let cs_fields = vec![FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: U32,
            offset: 0,
        }];
        let mut cs_js = base_js(CLONE_STRUCT);
        cs_js.is_indirect = true;
        cs_js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id: CLONE_STRUCT,
            name: None,
            kind: TypeKind::Adt {
                def: def(28),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_st,
                    fields: mires_object::index_vec::IndexVec::from(cs_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: cs_js,
        });
        for (id, elems, size) in [
            (PACK_TUP, vec![U32, CLONE_STRUCT], 8u64),
            (TUP_WITH_REF, vec![U32, REF_U32], 16),
            (OVF_PTR_U8, vec![PTR_CONST_U8, BOOL], 16),
            (OVF_U32, vec![U32, BOOL], 8),
            (OVF_STRUCT, vec![CLONE_STRUCT, BOOL], 8),
        ] {
            let mut js = base_js(id);
            js.is_indirect = true;
            js.needs_clone = true;
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Tuple(elems),
                layout: LayoutFacts::sized(size, align8),
                js,
            });
        }
        for (id, name_sym, h) in [(NONZERO_U32, s_nz, 31), (NONNULL_U32, s_nn, 32)] {
            interns.intern_type(TypeDescriptor {
                id,
                name: Some(name_sym),
                kind: TypeKind::Adt {
                    def: def(h),
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: name_sym,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 0,
                        }]),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, align4),
                js: base_js(id),
            });
        }
        for (id, elem, len) in [
            (ARR_REF_2, REF_U32, 2u64),
            (ARR_REF_0, REF_U32, 0),
            (ARR_CHAR_2, CHAR, 2),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Array {
                    element: elem,
                    length: len,
                },
                layout: if len == 0 {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::sized(len * 8, align8)
                },
                js: base_js(id),
            });
        }
        interns.intern_type(TypeDescriptor {
            id: STRUCT_WITH_REF,
            name: None,
            kind: TypeKind::Adt {
                def: def(37),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_st,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f),
                        ty: REF_U32,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align8),
            js: base_js(STRUCT_WITH_REF),
        });
        for (id, h, tys) in [
            (UNION_ALL_BAD, 38, vec![REF_U32, FN_PTR]),
            (UNION_ONE_OK, 39, vec![REF_U32, U32]),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: def(h),
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Union {
                        name: s_st,
                        fields: mires_object::index_vec::IndexVec::from(
                            tys.into_iter()
                                .enumerate()
                                .map(|(i, ty)| FieldDescriptor {
                                    key: FieldKey::Index(i as u32),
                                    ty,
                                    offset: 0,
                                })
                                .collect::<Vec<_>>(),
                        ),
                        opaque: false,
                    },
                },
                layout: LayoutFacts::sized(8, align8),
                js: base_js(id),
            });
        }
    }

    fn intern_enum_and_location_types(interns: &mut Interns) {
        let align8 = NonZeroU64::new(8).unwrap();
        let s_v0 = interns.intern_str("V0");
        let s_v1 = interns.intern_str("V1");
        let s_loc_path = interns.intern_str("core::panic::location::Location");
        let s_loc_name = interns.intern_str("Location");
        let s_file = interns.intern_str("file");
        let s_line = interns.intern_str("line");
        let s_col = interns.intern_str("col");

        let mk_enum = |id: TypeId,
                       h: u64,
                       variants: Vec<VariantDescriptor>,
                       tag_layout: EnumTagLayout| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: def(h),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(variants),
                    tag_layout,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align8),
            js: base_js(id),
        };
        interns.intern_type(mk_enum(ENUM_EMPTY, 40, Vec::new(), EnumTagLayout::None));
        interns.intern_type(mk_enum(
            ENUM_SINGLE_BAD,
            41,
            vec![VariantDescriptor {
                name: s_v0,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: REF_U32,
                    offset: 0,
                }]),
                logical_discr: 0,
            }],
            EnumTagLayout::None,
        ));
        interns.intern_type(mk_enum(
            ENUM_NICHE,
            42,
            vec![
                VariantDescriptor {
                    name: s_v0,
                    fields: mires_object::index_vec::IndexVec::new(),
                    logical_discr: 0,
                },
                VariantDescriptor {
                    name: s_v1,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: REF_U32,
                        offset: 0,
                    }]),
                    logical_discr: 1,
                },
            ],
            EnumTagLayout::Niche(mires_object::jir::types::Niche {
                untagged_variant: mires_object::jir::types::VariantIdx(1),
                niche_field: vec![mires_object::jir::types::FieldIdx(0)],
                niche_start: 0,
                valid_range: (1, u32::MAX as u128),
            }),
        ));
        interns.intern_type(mk_enum(
            ENUM_NONE_BAD,
            43,
            vec![
                VariantDescriptor {
                    name: s_v0,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: REF_U32,
                        offset: 0,
                    }]),
                    logical_discr: 0,
                },
                VariantDescriptor {
                    name: s_v1,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: FN_PTR,
                        offset: 0,
                    }]),
                    logical_discr: 1,
                },
            ],
            EnumTagLayout::None,
        ));
        interns.intern_type(mk_enum(
            ENUM_DIRECT_23,
            44,
            vec![
                VariantDescriptor {
                    name: s_v0,
                    fields: mires_object::index_vec::IndexVec::new(),
                    logical_discr: 2,
                },
                VariantDescriptor {
                    name: s_v1,
                    fields: mires_object::index_vec::IndexVec::new(),
                    logical_discr: 3,
                },
            ],
            EnumTagLayout::Direct(IntWidth::W8),
        ));
        interns.intern_type(mk_enum(
            ENUM_DIRECT_01,
            45,
            vec![
                VariantDescriptor {
                    name: s_v0,
                    fields: mires_object::index_vec::IndexVec::new(),
                    logical_discr: 0,
                },
                VariantDescriptor {
                    name: s_v1,
                    fields: mires_object::index_vec::IndexVec::new(),
                    logical_discr: 1,
                },
            ],
            EnumTagLayout::Direct(IntWidth::W8),
        ));
        interns.intern_type(TypeDescriptor {
            id: STR_TY,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::default(),
            js: base_js(STR_TY),
        });
        let mut ref_str_js = base_js(REF_STR);
        ref_str_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Str);
        interns.intern_type(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            layout: LayoutFacts::sized(16, align8),
            js: ref_str_js,
        });
        let loc_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_file),
                ty: REF_STR,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_line),
                ty: U32,
                offset: 16,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_col),
                ty: U32,
                offset: 20,
            },
        ];
        let loc_js = base_js(LOCATION);
        interns.intern_type(TypeDescriptor {
            id: LOCATION,
            name: Some(s_loc_path),
            kind: TypeKind::Adt {
                def: def(52),
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_loc_name,
                    fields: mires_object::index_vec::IndexVec::from(loc_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, align8),
            js: loc_js,
        });
    }

    fn ptr_interns() -> Interns {
        let mut interns = Interns::new();
        intern_base_and_ptr_types(&mut interns);
        intern_aggregate_and_union_types(&mut interns);
        intern_enum_and_location_types(&mut interns);
        interns
    }

    fn lower_func_with(
        interns: &Interns,
        func: &Func,
        optimized: bool,
    ) -> Result<(String, usize), crate::jir::decline::Decline> {
        let verified = func
            .clone()
            .into_verified::<AnyStage>(&interns.types)
            .expect("valid test func");
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let js_name = JsName::new("ptr_intr_test".to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), None);
        let opts = if optimized {
            Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed))
        } else {
            Opts::default()
        };
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: EMPTY_CALL_RETARGETS,
            str_repr: StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_1,
            ascii: None,
        };
        let lowered = lower_func_probe(&input, &verified)?;
        Ok((jsast::stmt_to_string(&lowered.decl), lowered.zombies.len()))
    }

    struct IntrSpec<'a> {
        name: &'a str,
        types: Vec<TypeId>,
        arg_tys: Vec<TypeId>,
        ret_ty: Option<TypeId>,
        track_caller: CallerLocation,
        fn_track_caller: bool,
        optimized: bool,
    }

    impl<'a> IntrSpec<'a> {
        fn new(name: &'a str, arg_tys: Vec<TypeId>, ret_ty: Option<TypeId>) -> Self {
            Self {
                name,
                types: Vec::new(),
                arg_tys,
                ret_ty,
                track_caller: CallerLocation::None,
                fn_track_caller: false,
                optimized: false,
            }
        }

        fn types(mut self, types: Vec<TypeId>) -> Self {
            self.types = types;
            self
        }

        fn track_caller(mut self, loc: CallerLocation) -> Self {
            self.track_caller = loc;
            self
        }

        fn fn_track_caller(mut self) -> Self {
            self.fn_track_caller = true;
            self
        }

        fn optimized(mut self) -> Self {
            self.optimized = true;
            self
        }
    }

    fn run_intr(
        interns: &mut Interns,
        spec: IntrSpec<'_>,
    ) -> Result<(String, usize), crate::jir::decline::Decline> {
        let sym = interns.intern_str(spec.name);
        let mut b = FuncBuilder::new(
            ItemId {
                definition: def(500),
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: spec.arg_tys.len() as u16,
                    caller_location: spec.fn_track_caller,
                    ..AbiSignature::default()
                },
                arguments: spec.arg_tys.clone(),
                result: spec.ret_ty.unwrap_or(UNIT),
            },
        );
        let entry = FuncBuilder::ENTRY;
        let args: Vec<_> = spec.arg_tys.iter().map(|&ty| b.param(ty, O)).collect();
        let kind = OpKind::Intrinsic {
            name: sym,
            types: spec.types,
            fallback: None,
            args,
            track_caller: spec.track_caller,
        };
        if let Some(rt) = spec.ret_ty {
            let r = b.op(entry, kind, rt, O);
            b.terminate(entry, RTerm::Return(Some(r)));
        } else {
            b.effect(entry, kind, O);
            b.terminate(entry, RTerm::Return(None));
        }
        let func = b.finish();
        lower_func_with(interns, &func, spec.optimized)
    }

    #[test]
    fn control_validity_caller_location_and_const_eval_intrinsics_lower_and_guard() {
        let mut interns = ptr_interns();

        // 1. Control & hint intrinsics.
        for (name, needle) in [
            ("abort", "__rt.js_abort"),
            ("abort_immediate", "__rt.js_abort"),
            ("unreachable", "entered unreachable code"),
            ("breakpoint", "breakpoint"),
            ("cold_path", "function"),
            ("assume", "function"),
            ("prefetch_read_data", "function"),
            ("prefetch_write_data", "function"),
            ("prefetch_read_instruction", "function"),
            ("prefetch_write_instruction", "function"),
        ] {
            let args = if name == "assume" {
                vec![BOOL]
            } else if name.starts_with("prefetch") {
                vec![PTR_CONST_U8]
            } else {
                Vec::new()
            };
            let (js, z) = run_intr(&mut interns, IntrSpec::new(name, args, None)).expect(name);
            assert_eq!(z, 0, "{name}");
            assert!(js.contains(needle), "{name}:\n{js}");
        }

        // `likely`/`unlikely`/`black_box`/`rustc_peek`/`select_unpredictable` on scalar & i64_pair.
        for name in ["likely", "unlikely", "black_box", "rustc_peek"] {
            let (_, z1) =
                run_intr(&mut interns, IntrSpec::new(name, vec![U32], Some(U32))).expect(name);
            let (_, z2) = run_intr(
                &mut interns,
                IntrSpec::new(name, vec![U64], Some(U64)).optimized(),
            )
            .expect(name);
            assert_eq!((z1, z2), (0, 0));
        }
        let (_, z_sel_u32) = run_intr(
            &mut interns,
            IntrSpec::new("select_unpredictable", vec![BOOL, U32, U32], Some(U32)),
        )
        .expect("select u32");
        let (_, z_sel_u64) = run_intr(
            &mut interns,
            IntrSpec::new("select_unpredictable", vec![BOOL, U64, U64], Some(U64)).optimized(),
        )
        .expect("select u64");
        assert_eq!((z_sel_u32, z_sel_u64), (0, 0));

        for (name, ret, expected) in [
            ("is_val_statically_known", BOOL, "false"),
            ("ub_checks", BOOL, "false"),
            ("contract_checks", BOOL, "false"),
            ("overflow_checks", BOOL, "false"),
            ("overflow_checks_on", BOOL, "true"),
            ("forget", UNIT, "function"),
            ("catch_unwind", U32, "return 0"),
        ] {
            let args = match name {
                "is_val_statically_known" | "forget" => vec![U32],
                "catch_unwind" => vec![FN_PTR, PTR_MUT_U8, FN_PTR],
                _ => Vec::new(),
            };
            let (js, z) = run_intr(&mut interns, IntrSpec::new(name, args, Some(ret))).expect(name);
            assert_eq!(z, 0);
            assert!(js.contains(expected), "{name}:\n{js}");
        }
        let (js_ret_addr, z_ret_addr) = run_intr(
            &mut interns,
            IntrSpec::new("return_address", vec![], Some(PTR_CONST_U8)),
        )
        .expect("return_address");
        assert!(
            z_ret_addr >= 1 && js_ret_addr.contains("return_address"),
            "{js_ret_addr}"
        );

        // 2. `assert_inhabited`, `assert_zero_valid`, `assert_mem_uninitialized_valid`.
        for (ty, expect_abort) in [(U32, false), (NEVER, true), (ENUM_EMPTY, true)] {
            let (js, _) = run_intr(
                &mut interns,
                IntrSpec::new("assert_inhabited", vec![], None).types(vec![ty]),
            )
            .expect("assert_inhabited");
            assert_eq!(js.contains("__rt.js_abort"), expect_abort, "{ty:?}:\n{js}");
        }
        for (ty, expect_abort) in [
            (U32, false),
            (ARR_REF_0, false),
            (UNION_ONE_OK, false),
            (ENUM_NICHE, false),
            (ENUM_DIRECT_01, false),
            (NEVER, true),
            (REF_U32, true),
            (FN_PTR, true),
            (NONZERO_U32, true),
            (NONNULL_U32, true),
            (TUP_WITH_REF, true),
            (ARR_REF_2, true),
            (STRUCT_WITH_REF, true),
            (UNION_ALL_BAD, true),
            (ENUM_EMPTY, true),
            (ENUM_SINGLE_BAD, true),
            (ENUM_NONE_BAD, true),
            (ENUM_DIRECT_23, true),
        ] {
            let (js, _) = run_intr(
                &mut interns,
                IntrSpec::new("assert_zero_valid", vec![], None).types(vec![ty]),
            )
            .expect("assert_zero_valid");
            assert_eq!(
                js.contains("__rt.js_abort"),
                expect_abort,
                "zero {ty:?}:\n{js}"
            );
        }
        for (ty, expect_abort) in [
            (U32, false),
            (ARR_REF_0, false),
            (UNION_ONE_OK, false),
            (ENUM_NICHE, false),
            (ENUM_DIRECT_01, false),
            (NEVER, true),
            (CHAR, true),
            (REF_U32, true),
            (FN_PTR, true),
            (TUP_WITH_REF, true),
            (ARR_CHAR_2, true),
            (STRUCT_WITH_REF, true),
            (UNION_ALL_BAD, true),
            (ENUM_EMPTY, true),
            (ENUM_SINGLE_BAD, true),
            (ENUM_NONE_BAD, true),
            (ENUM_DIRECT_23, true),
        ] {
            let (js, _) = run_intr(
                &mut interns,
                IntrSpec::new("assert_mem_uninitialized_valid", vec![], None).types(vec![ty]),
            )
            .expect("assert_mem_uninitialized_valid");
            assert_eq!(
                js.contains("__rt.js_abort"),
                expect_abort,
                "uninit {ty:?}:\n{js}"
            );
        }

        // 3. `caller_location` variants (Forward ok/decline, Site ok/decline, None in/out of track_caller).
        let file_str = interns.intern_str("test.rs");
        let fact_id = interns.intern_source_fact(SourceFact {
            file: file_str,
            line: 42,
            col: 7,
        });
        let caller_loc = |loc, fn_tc| {
            let spec = IntrSpec::new("caller_location", vec![], Some(REF_U32)).track_caller(loc);
            if fn_tc {
                spec.fn_track_caller()
            } else {
                spec
            }
        };
        let (js_site, _) = run_intr(
            &mut interns,
            caller_loc(CallerLocation::Site(fact_id), false),
        )
        .expect("site");
        assert!(js_site.contains("42"), "{js_site}");
        assert!(run_intr(
            &mut interns,
            caller_loc(
                CallerLocation::Site(mires_object::jir::origin::SourceFactId(999)),
                false,
            ),
        )
        .is_err());
        let (js_fwd, _) = run_intr(&mut interns, caller_loc(CallerLocation::Forward, true))
            .expect("forward in track_caller");
        assert!(js_fwd.contains("$loc"), "{js_fwd}");
        assert!(run_intr(&mut interns, caller_loc(CallerLocation::Forward, false)).is_err());
        let (js_none_tc, _) = run_intr(&mut interns, caller_loc(CallerLocation::None, true))
            .expect("none in track_caller");
        assert!(js_none_tc.contains("$loc"), "{js_none_tc}");
        assert!(run_intr(&mut interns, caller_loc(CallerLocation::None, false)).is_err());

        // 4. `const_eval_select`: valid resolved FnDef + tuple pack, plus bad FnDef / bad pack zombies.
        let (js_ces, z_ces) = run_intr(
            &mut interns,
            IntrSpec::new(
                "const_eval_select",
                vec![PACK_TUP, FN_DEF, FN_DEF],
                Some(U32),
            ),
        )
        .expect("const_eval_select");
        assert_eq!(z_ces, 0);
        assert!(js_ces.contains("runtime_arm_fn("), "{js_ces}");
        let (js_bad_fn, z_bad_fn) = run_intr(
            &mut interns,
            IntrSpec::new("const_eval_select", vec![PACK_TUP, U32, U32], Some(U32)),
        )
        .expect("bad runtime fn");
        assert!(
            z_bad_fn >= 1 && js_bad_fn.contains("const_eval_select"),
            "{js_bad_fn}"
        );
        let (js_bad_pack, z_bad_pack) = run_intr(
            &mut interns,
            IntrSpec::new("const_eval_select", vec![U32, FN_DEF, FN_DEF], Some(U32)),
        )
        .expect("bad pack");
        assert!(
            z_bad_pack >= 1 && js_bad_pack.contains("not a tuple"),
            "{js_bad_pack}"
        );
    }

    #[test]
    fn pointer_and_atomic_intrinsics_lower_all_arms_and_zombies() {
        let mut interns = ptr_interns();

        // Pointer intrinsics: metadata, aggregate_raw_ptr (slice/dyn/bad), slice_get_unchecked
        // (slot/thin/non-ptr/non-slice), offset/arith_offset, ptr_offset_from(_unsigned), ptr_mask.
        let (_, z_meta) = run_intr(
            &mut interns,
            IntrSpec::new("ptr_metadata", vec![REF_SLICE_U8], Some(U32)),
        )
        .expect("ptr_metadata");
        assert_eq!(z_meta, 0);

        let (_, z_agg_slice) = run_intr(
            &mut interns,
            IntrSpec::new(
                "aggregate_raw_ptr",
                vec![PTR_CONST_U8, U32],
                Some(PTR_SLICE_U8),
            ),
        )
        .expect("agg slice");
        let (js_agg_dyn, z_agg_dyn) = run_intr(
            &mut interns,
            IntrSpec::new(
                "aggregate_raw_ptr",
                vec![PTR_CONST_U8, PTR_CONST_U8],
                Some(PTR_DYN),
            ),
        )
        .expect("agg dyn");
        let (js_agg_bad, z_agg_bad) = run_intr(
            &mut interns,
            IntrSpec::new("aggregate_raw_ptr", vec![PTR_CONST_U8, U32], Some(U32)),
        )
        .expect("agg bad");
        assert_eq!((z_agg_slice, z_agg_dyn), (0, 0));
        assert!(
            z_agg_bad >= 1 && js_agg_bad.contains("aggregate_raw_ptr"),
            "{js_agg_bad}"
        );
        assert!(js_agg_dyn.contains("__rt.dyn_from_raw"), "{js_agg_dyn}");

        for (arg0, ret, expect_zombie) in [
            (REF_SLICE_U8, PTR_CONST_U8, false),
            (REF_SLICE_U8, THIN_U8, false),
            (U32, PTR_CONST_U8, true),
            (PTR_CONST_U8, PTR_CONST_U8, true),
        ] {
            let (js, z) = run_intr(
                &mut interns,
                IntrSpec::new("slice_get_unchecked", vec![arg0, U32], Some(ret)),
            )
            .expect("slice_get_unchecked");
            assert_eq!(
                z > 0,
                expect_zombie,
                "slice_get_unchecked({arg0:?} -> {ret:?}):\n{js}"
            );
        }

        for name in ["offset", "arith_offset"] {
            let (_, z_ok) = run_intr(
                &mut interns,
                IntrSpec::new(name, vec![PTR_CONST_U8, U32], Some(PTR_CONST_U8)),
            )
            .expect(name);
            let (_, z_bad) =
                run_intr(&mut interns, IntrSpec::new(name, vec![U32, U32], Some(U32))).expect(name);
            assert_eq!(z_ok, 0);
            assert!(z_bad >= 1);
        }
        for name in ["ptr_offset_from", "ptr_offset_from_unsigned"] {
            let (_, z_ok) = run_intr(
                &mut interns,
                IntrSpec::new(name, vec![PTR_CONST_U8, PTR_CONST_U8], Some(U32)),
            )
            .expect(name);
            let (_, z_bad) =
                run_intr(&mut interns, IntrSpec::new(name, vec![U32, U32], Some(U32))).expect(name);
            assert_eq!(z_ok, 0);
            assert!(z_bad >= 1);
        }
        let (js_mask, z_mask) = run_intr(
            &mut interns,
            IntrSpec::new("ptr_mask", vec![PTR_CONST_U8, U32], Some(PTR_CONST_U8)),
        )
        .expect("ptr_mask");
        assert_eq!(z_mask, 0, "ptr_mask must lower cleanly:\n{js_mask}");
        assert!(js_mask.contains("__rt.ptr_mask("), "{js_mask}");

        // Atomic intrinsics: fences, load/store/xchg, cxchg(weak) on int/ptr/struct, and all RMWs.
        for fence in ["atomic_fence_seqcst", "atomic_singlethreadfence_acquire"] {
            let (_, z) = run_intr(&mut interns, IntrSpec::new(fence, vec![], None)).expect(fence);
            assert_eq!(z, 0);
        }
        let (_, z_load) = run_intr(
            &mut interns,
            IntrSpec::new("atomic_load_relaxed", vec![PTR_CONST_U32], Some(U32)).types(vec![U32]),
        )
        .expect("atomic_load");
        let (_, z_store) = run_intr(
            &mut interns,
            IntrSpec::new("atomic_store_release", vec![PTR_MUT_U32, U32], None).types(vec![U32]),
        )
        .expect("atomic_store");
        let (_, z_xchg) = run_intr(
            &mut interns,
            IntrSpec::new("atomic_xchg_acqrel", vec![PTR_MUT_U32, U32], Some(U32)).types(vec![U32]),
        )
        .expect("atomic_xchg");
        assert_eq!((z_load, z_store, z_xchg), (0, 0, 0));

        // cxchg on u32, raw pointer, and unsupported struct.
        let (_, z_cx_int) = run_intr(
            &mut interns,
            IntrSpec::new(
                "atomic_cxchg_seqcst_acquire",
                vec![PTR_MUT_U32, U32, U32],
                Some(OVF_U32),
            )
            .types(vec![U32]),
        )
        .expect("cxchg int");
        let (_, z_cx_ptr) = run_intr(
            &mut interns,
            IntrSpec::new(
                "atomic_cxchgweak_acqrel_relaxed",
                vec![PTR_PTR_U8, PTR_CONST_U8, PTR_CONST_U8],
                Some(OVF_PTR_U8),
            )
            .types(vec![PTR_CONST_U8]),
        )
        .expect("cxchg ptr");
        let (js_cx_bad, z_cx_bad) = run_intr(
            &mut interns,
            IntrSpec::new(
                "atomic_cxchg_seqcst",
                vec![PTR_CLONE_STRUCT, CLONE_STRUCT, CLONE_STRUCT],
                Some(OVF_STRUCT),
            )
            .types(vec![CLONE_STRUCT]),
        )
        .expect("cxchg bad");
        assert_eq!((z_cx_int, z_cx_ptr), (0, 0));
        assert!(
            z_cx_bad >= 1 && js_cx_bad.contains("atomic equality"),
            "{js_cx_bad}"
        );

        for rmw in [
            "atomic_xadd_seqcst",
            "atomic_xsub_relaxed",
            "atomic_and_acquire",
            "atomic_nand_release",
            "atomic_or_acqrel",
            "atomic_xor_relaxed",
            "atomic_max_seqcst",
            "atomic_min_seqcst",
            "atomic_umax_seqcst",
            "atomic_umin_seqcst",
        ] {
            let (_, z) = run_intr(
                &mut interns,
                IntrSpec::new(rmw, vec![PTR_MUT_U32, U32], Some(U32)).types(vec![U32]),
            )
            .expect(rmw);
            assert_eq!(z, 0, "{rmw}");
        }
        // Raw pointer RMWs (AtomicPtr fetch_ptr_add/sub/and/or/xor/nand/max/min) lower cleanly.
        for ptr_rmw in [
            "atomic_xadd_seqcst",
            "atomic_xsub_relaxed",
            "atomic_and_acquire",
            "atomic_or_acqrel",
            "atomic_xor_relaxed",
            "atomic_nand_release",
            "atomic_max_seqcst",
            "atomic_min_seqcst",
        ] {
            let (js, z) = run_intr(
                &mut interns,
                IntrSpec::new(ptr_rmw, vec![PTR_PTR_U8, U32], Some(PTR_CONST_U8))
                    .types(vec![PTR_CONST_U8]),
            )
            .expect(ptr_rmw);
            assert_eq!(z, 0, "{ptr_rmw} on ptr:\n{js}");
        }
        // RMW on unsupported struct (both min/max and xadd branches) produce zombies.
        for bad_rmw in ["atomic_max_seqcst", "atomic_xadd_seqcst"] {
            let (js, z) = run_intr(
                &mut interns,
                IntrSpec::new(
                    bad_rmw,
                    vec![PTR_CLONE_STRUCT, CLONE_STRUCT],
                    Some(CLONE_STRUCT),
                )
                .types(vec![CLONE_STRUCT]),
            )
            .expect(bad_rmw);
            assert!(
                z >= 1 && js.contains("not supported"),
                "{bad_rmw} on struct:\n{js}"
            );
        }
    }

    #[test]
    fn unscale_scalar_access_lowers_16_32_64_reads_and_writes_and_fails_closed_on_wide_src() {
        let mut interns = ptr_interns();
        let s_read = interns.intern_str("read_via_copy");
        let s_write = interns.intern_str("write_via_move");

        // 1. Reads of u16, u32, u64 (i64_pair), i64 (i64_pair) through `*const u8 -> *const T`.
        for (dst_ptr, dst_ty) in [
            (PTR_CONST_U16, U16),
            (PTR_CONST_U32, U32),
            (PTR_CONST_U64, U64),
            (PTR_CONST_I64, I64),
        ] {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(600),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_CONST_U8],
                    result: dst_ty,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let bp = b.param(PTR_CONST_U8, O);
            let cast_p = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: bp,
                    from: PTR_CONST_U8,
                    to: dst_ptr,
                },
                dst_ptr,
                O,
            );
            let copied_p = b.op(entry, OpKind::Copy(cast_p), dst_ptr, O);
            let val = b.op(
                entry,
                OpKind::Intrinsic {
                    name: s_read,
                    types: vec![dst_ty],
                    fallback: None,
                    args: vec![copied_p],
                    track_caller: CallerLocation::NotTracked,
                },
                dst_ty,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(val)));
            let func = b.finish();
            let (js, z) = lower_func_with(&interns, &func, true).expect("unscale read");
            assert_eq!(z, 0);
            assert!(
                js.contains("Uint8Array") && js.contains("__rt.unscale_scalar"),
                "read {dst_ty:?} must emit guarded LE fast path + unscale_scalar fallback:\n{js}"
            );
        }

        // 2. Writes of u16, u32, u64 (i64_pair) through `*mut u8 -> *mut T`.
        for (dst_ptr, dst_ty) in [(PTR_MUT_U16, U16), (PTR_MUT_U32, U32), (PTR_MUT_U64, U64)] {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(601),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_MUT_U8, dst_ty],
                    result: UNIT,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let bp = b.param(PTR_MUT_U8, O);
            let v = b.param(dst_ty, O);
            let cast_p = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: bp,
                    from: PTR_MUT_U8,
                    to: dst_ptr,
                },
                dst_ptr,
                O,
            );
            b.effect(
                entry,
                OpKind::Intrinsic {
                    name: s_write,
                    types: vec![dst_ty],
                    fallback: None,
                    args: vec![cast_p, v],
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();
            let (js, z) = lower_func_with(&interns, &func, true).expect("unscale write");
            assert_eq!(z, 0);
            assert!(
                js.contains("Uint8Array") && js.contains("__rt.unscale_scalar"),
                "write {dst_ty:?} must emit guarded LE store fast path + fallback:\n{js}"
            );
        }

        // 3. Fail-closed: non-8-bit source (`*const u16 -> *const u32`) must NOT take the
        //    byte-buffer unscale fast path.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(602),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_CONST_U16],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let wp = b.param(PTR_CONST_U16, O);
            let cast_p = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: wp,
                    from: PTR_CONST_U16,
                    to: PTR_CONST_U32,
                },
                PTR_CONST_U32,
                O,
            );
            let val = b.op(
                entry,
                OpKind::Intrinsic {
                    name: s_read,
                    types: vec![U32],
                    fallback: None,
                    args: vec![cast_p],
                    track_caller: CallerLocation::NotTracked,
                },
                U32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(val)));
            let func = b.finish();
            let (js, z) = lower_func_with(&interns, &func, true).expect("wide src read");
            assert_eq!(z, 0);
            assert!(
                !js.contains("instanceof Uint8Array"),
                "u16->u32 cast must not emit byte-buffer unscale guard:\n{js}"
            );
        }
    }

    #[test]
    fn optimized_ptr_mask_and_atomic_ptr_bitop_fold_identities_and_inline_numeric_fast_paths() {
        let mut interns = ptr_interns();
        let s_mask = interns.intern_str("ptr_mask");
        let s_and = interns.intern_str("atomic_and_seqcst");
        let s_or = interns.intern_str("atomic_or_relaxed");

        // 1. ptr_mask with identity mask u32::MAX elides __rt.ptr_mask completely.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(610),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_CONST_U8],
                    result: PTR_CONST_U8,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let p = b.param(PTR_CONST_U8, O);
            let m = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(u32::MAX),
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                U32,
                O,
            );
            let res = b.op(
                entry,
                OpKind::Intrinsic {
                    name: s_mask,
                    types: vec![],
                    fallback: None,
                    args: vec![p, m],
                    track_caller: CallerLocation::NotTracked,
                },
                PTR_CONST_U8,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(res)));
            let func = b.finish();
            let (js, z) = lower_func_with(&interns, &func, true).expect("ptr_mask identity");
            assert_eq!(z, 0);
            assert!(
                !js.contains("__rt.ptr_mask("),
                "identity u32::MAX mask must fold without __rt.ptr_mask:\n{js}"
            );
        }

        // 2. ptr_mask with low-bit untagging mask (!1 = 0xFFFF_FFFE) emits inline numeric fast
        //    path and non-minting ptr_align_mask guard before __rt.ptr_mask fallback.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(611),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_CONST_U32],
                    result: PTR_CONST_U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let p = b.param(PTR_CONST_U32, O);
            let m = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(!1u32),
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                U32,
                O,
            );
            let res = b.op(
                entry,
                OpKind::Intrinsic {
                    name: s_mask,
                    types: vec![],
                    fallback: None,
                    args: vec![p, m],
                    track_caller: CallerLocation::NotTracked,
                },
                PTR_CONST_U32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(res)));
            let func = b.finish();
            let (js, z) = lower_func_with(&interns, &func, true).expect("ptr_mask low-bit");
            assert_eq!(z, 0);
            assert!(
                js.contains("typeof $v0 === \"number\"")
                    && js.contains("__rt.ptr_align_mask($v0, 4, 1) === 0")
                    && js.contains("__rt.ptr_mask($v0,"),
                "expected numeric + ptr_align_mask fast paths for ptr_mask(!1):\n{js}"
            );
        }

        // 3. Optimized raw-pointer atomic_and(u32::MAX) / atomic_or(0) elide __rt.ptr_bitop, while
        //    non-identity atomic_or(1) emits inline numeric fast path + __rt.ptr_bitop fallback.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(612),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_PTR_U8],
                    result: PTR_CONST_U8,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let slot = b.param(PTR_PTR_U8, O);
            let all_ones = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(u32::MAX),
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                U32,
                O,
            );
            let zero = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                U32,
                O,
            );
            let _a = b.op(
                entry,
                OpKind::Intrinsic {
                    name: s_and,
                    types: vec![PTR_CONST_U8],
                    fallback: None,
                    args: vec![slot, all_ones],
                    track_caller: CallerLocation::NotTracked,
                },
                PTR_CONST_U8,
                O,
            );
            let res = b.op(
                entry,
                OpKind::Intrinsic {
                    name: s_or,
                    types: vec![PTR_CONST_U8],
                    fallback: None,
                    args: vec![slot, zero],
                    track_caller: CallerLocation::NotTracked,
                },
                PTR_CONST_U8,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(res)));
            let func = b.finish();
            let (js, z) = lower_func_with(&interns, &func, true).expect("atomic ptr identity");
            assert_eq!(z, 0);
            assert!(
                !js.contains("__rt.ptr_bitop("),
                "identity atomic_and(u32::MAX) and atomic_or(0) must fold out __rt.ptr_bitop:\n{js}"
            );
        }

        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def(613),
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![PTR_PTR_U8, U32],
                    result: PTR_CONST_U8,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let slot = b.param(PTR_PTR_U8, O);
            let bits = b.param(U32, O);
            let res = b.op(
                entry,
                OpKind::Intrinsic {
                    name: s_or,
                    types: vec![PTR_CONST_U8],
                    fallback: None,
                    args: vec![slot, bits],
                    track_caller: CallerLocation::NotTracked,
                },
                PTR_CONST_U8,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(res)));
            let func = b.finish();
            let (js, z) = lower_func_with(&interns, &func, true).expect("atomic ptr fast path");
            assert_eq!(z, 0);
            assert!(
                js.contains("=== \"number\"") && js.contains("__rt.ptr_bitop(1,"),
                "expected inline numeric fast path + __rt.ptr_bitop fallback:\n{js}"
            );
        }
    }
}
