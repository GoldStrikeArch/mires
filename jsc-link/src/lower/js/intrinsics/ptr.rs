//! Pointer arithmetic/metadata, unscaled scalar-pointer access, atomics, and control intrinsics.

use jsc_runtime::rt_helper::ShimHelper;
use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::origin::CallerLocation;
use rcgjs_object::jir::semantic::CastKind;
use rcgjs_object::jir::types::{AdtKind, EnumTagLayout, IntWidth, TypeId, TypeKind};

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
            "abort" => Outcome::Done(vec![jsast::expr_stmt(shim_call(
                ShimHelper::JsAbort,
                vec![jsast::string("rustc_codegen_js: `abort` intrinsic")],
            ))]),
            "unreachable" => Outcome::Done(vec![jsast::throw_abort(
                "rustc_codegen_js: entered unreachable code",
            )]),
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
                    let (tlo, thi) = self.cx.pair_of(t_id)?;
                    let (flo, fhi) = self.cx.pair_of(f_id)?;
                    Outcome::Pair((
                        jsast::cond(cond.clone(), tlo, flo),
                        jsast::cond(cond, thi, fhi),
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
                "`return_address` is not supported by rustc_codegen_js: a JavaScript call stack \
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
                    value::clone_expr_with(
                        table,
                        self.cx.interns,
                        *element,
                        read,
                        self.cx.nested_clone,
                    )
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
                    let (pointer, count) = (self.arg(0)?, self.arg(1)?);
                    Outcome::Value(if name == "arith_offset" {
                        self.cx.ptr_wrapping_add(pointee, pointer, count)
                    } else {
                        self.cx.ptr_add(pointee, pointer, count)
                    })
                }
            },
            "ptr_offset_from" | "ptr_offset_from_unsigned" => match self.pointee_of(0)? {
                None => self.not_a_pointer(name),
                Some(pointee) => {
                    let (lhs, rhs) = (self.arg(0)?, self.arg(1)?);
                    Outcome::Value(self.cx.ptr_offset_from(pointee, lhs, rhs))
                }
            },
            "ptr_mask" => self.unsupported(
                "`ptr_mask` is not supported by rustc_codegen_js: masking the bits of a pointer                  has no meaning in a model where a pointer is a buffer and a key rather than an                  address"
                    .to_owned(),
            ),
            _ => return Ok(None),
        }))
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
        Ok(Outcome::Value(self.cx.build_fat_for_value(
            self.result,
            self.args.first().copied(),
            pointee,
            fat_str,
            Some(data_ty),
            data,
            meta,
        )?))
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
                "`slice_get_unchecked` on a non-slice is not supported by rustc_codegen_js"
                    .to_owned(),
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
        let ptr_arg = self.arg(0)?;
        let pointer = self.temp(ptr_arg);

        if read_modify_write {
            let read = self.cx.deref_read(pointee, pointer.clone());
            let old = self.temp(read);
            let updated = match self.atomic_update(name, pointee, old.clone())? {
                Ok(updated) => updated,
                Err(outcome) => return Ok(Some(outcome)),
            };
            let write = self.cx.deref_write(pointee, pointer, updated)?;
            self.prelude.extend(write);
            return Ok(Some(Outcome::Value(old)));
        }

        Ok(Some(match name {
            "load" => Outcome::Value(self.cx.deref_read(pointee, pointer)),
            "store" => {
                let val = self.arg(1)?;
                Outcome::Done(self.cx.deref_write(pointee, pointer, val)?)
            }
            "xchg" => {
                let read = self.cx.deref_read(pointee, pointer.clone());
                let old = self.temp(read);
                let val = self.arg(1)?;
                let write = self.cx.deref_write(pointee, pointer, val)?;
                self.prelude.extend(write);
                Outcome::Value(old)
            }
            // Returns `(old, succeeded)`, which is a two element JS array.
            _ => {
                let read = self.cx.deref_read(pointee, pointer.clone());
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
                         rustc_codegen_js: values of that type have no atomic equality"
                                .to_owned(),
                        ),
                    ));
                };
                let matched = self.temp(matched);
                let new_val = self.arg(2)?;
                let write = self.cx.deref_write(pointee, pointer, new_val)?;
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
            if !value::compares_by_value(table, pointee) {
                return Ok(Err(self.unsupported(format!(
                    "an atomic `{name}` on this type is not supported by rustc_codegen_js"
                ))));
            }
            let take_operand = if name.ends_with("max") {
                jsast::binary(BinOp::Gt, operand.clone(), old.clone())
            } else {
                jsast::binary(BinOp::Lt, operand.clone(), old.clone())
            };
            return Ok(Ok(jsast::cond(take_operand, operand, old)));
        }
        let Some((signed, bits)) = table.int_info(pointee) else {
            return Ok(Err(self.unsupported(format!(
                "an atomic `{name}` on this type is not supported by rustc_codegen_js"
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

/// Cross-track hook for `emit.rs::emit_i64_value_op_stmts` (`OpKind::Deref(ptr)`), and shared
/// 64-bit pair load path for `read_via_copy` / `volatile_load` / `unaligned_volatile_load`:
/// lowers a single-access 64-bit deref through an inline byte-to-`u64`/`i64` `unscale_scalar`
/// cast directly into an `Int32` `(lo, hi)` pair (zero `BigInt`, zero Float64, zero Proxy on
/// flat byte buffers), falling back to `__rt.unscale_scalar` for scaled/fresh/Proxy pointers.
pub(in super::super) fn try_lower_unscale_scalar_read_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    pointee: TypeId,
    ptr_val: ValueId,
) -> Res<Option<(Expr, Expr)>> {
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
    let p = if matches!(byte_ptr_expr, Expr::Ident(_)) {
        byte_ptr_expr
    } else {
        let (bp, id_p) = cx.temp(byte_ptr_expr);
        stmts.push(bp);
        id_p
    };
    let fb_ptr = cx.unscale_byte_ptr_to(from_pointee, to_pointee, peeled_to, 8, p.clone());
    let buf_var = cx.alloc_temp();
    let off_var = cx.alloc_temp();
    let buf_id = jsast::id(buf_var.clone());
    let off_id = jsast::id(off_var.clone());
    let guard = super::super::ptr::flat_byte_buf_guard(cx, &p, &buf_var, &off_var, 8, from_signed);
    let res_lo = cx.alloc_temp();
    let res_hi = cx.alloc_temp();
    let (fast_lo, fast_hi) = super::super::ptr::le_byte_load_64_pair(&buf_id, &off_id, true);
    let fast = vec![
        jsast::assign_stmt(jsast::AssignTarget::ident(res_lo.clone()), fast_lo),
        jsast::assign_stmt(jsast::AssignTarget::ident(res_hi.clone()), fast_hi),
    ];
    let (bu, u_id) = cx.temp(fb_ptr);
    let (bf, fb_val) = cx.temp(ptr::slot_element(u_id));
    let (slow_lo, slow_hi) = super::super::i64_pair::unpack_bigint_exprs(fb_val);
    let slow = vec![
        bu,
        bf,
        jsast::assign_stmt(jsast::AssignTarget::ident(res_lo.clone()), slow_lo),
        jsast::assign_stmt(jsast::AssignTarget::ident(res_hi.clone()), slow_hi),
    ];
    stmts.push(jsast::if_else(guard, fast, slow));
    Ok(Some((jsast::id(res_lo), jsast::id(res_hi))))
}

/// Lowers single-access `read_via_copy` / `write_via_move` (and volatile/unaligned siblings)
/// through an inline byte-to-scalar `unscale_scalar` cast directly to guarded bitwise LE byte
/// loads/stores (returning `(lo, hi)` `Lowered::Pair` for 64-bit reads and reading `(lo, hi)`
/// directly via `pair_of` for 64-bit writes — never Float64, and avoiding `BigInt` + Proxy
/// overhead on `hashbrown`, `memchr`, `serde_json`, and `regex`).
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
    let p = if matches!(byte_ptr_expr, Expr::Ident(_)) {
        byte_ptr_expr
    } else {
        let (bp, id_p) = cx.temp(byte_ptr_expr);
        stmts.push(bp);
        id_p
    };
    let fb_ptr = cx.unscale_byte_ptr_to(from_pointee, to_pointee, peeled_to, width, p.clone());

    if is_read {
        let buf_var = cx.alloc_temp();
        let off_var = cx.alloc_temp();
        let buf_id = jsast::id(buf_var.clone());
        let off_id = jsast::id(off_var.clone());
        let guard =
            super::super::ptr::flat_byte_buf_guard(cx, &p, &buf_var, &off_var, width, from_signed);
        let res = cx.alloc_temp();
        let fast_val = match bits {
            16 | 32 => super::super::ptr::le_byte_load_32(
                &buf_id, &off_id, 0, bits, signed, true, int32_only,
            ),
            64 => {
                let (lo, hi) = super::super::ptr::le_byte_load_64_pair(&buf_id, &off_id, true);
                super::super::i64_pair::pack_bigint(signed, lo, hi)
            }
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
        stmts.push(jsast::if_else(guard, fast, slow));
        return Ok(Some(Lowered::Value(stmts, jsast::id(res))));
    }

    // Write path (`write_via_move` / `volatile_store` / `unaligned_volatile_store` / `nontemporal_store`).
    let Some(&val_arg) = args.get(1) else {
        return Ok(None);
    };
    let buf_var = cx.alloc_temp();
    let off_var = cx.alloc_temp();
    let buf_id = jsast::id(buf_var.clone());
    let off_id = jsast::id(off_var.clone());
    let guard =
        super::super::ptr::flat_byte_buf_guard(cx, &p, &buf_var, &off_var, width, from_signed);
    if bits == 64 && cx.is_i64_value(val_arg) {
        let (lo_raw, hi_raw) = cx.pair_of(val_arg)?;
        let lo = super::super::i64_pair::materialize(cx, &mut stmts, lo_raw);
        let hi = super::super::i64_pair::materialize(cx, &mut stmts, hi_raw);
        let fast = super::super::ptr::le_byte_store_stmts(
            &buf_id,
            &off_id,
            &lo,
            Some(&hi),
            8,
            from_signed,
        );
        let (bu, u_id) = cx.temp(fb_ptr);
        let slow = vec![
            bu,
            jsast::assign_stmt(
                ptr::slot_element_target(u_id),
                super::super::i64_pair::pack_bigint(signed, lo, hi),
            ),
        ];
        stmts.push(jsast::if_else(guard, fast, slow));
        return Ok(Some(Lowered::Done(stmts)));
    }
    let val_expr = cx.expr_of(val_arg)?;
    let v = if matches!(val_expr, Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_)) {
        val_expr
    } else {
        let (bv, id_v) = cx.temp(val_expr);
        stmts.push(bv);
        id_v
    };
    let fast = if bits == 64 {
        let (lo_e, hi_e) = super::super::i64_pair::unpack_bigint_exprs(v.clone());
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
    let slow = vec![bu, jsast::assign_stmt(ptr::slot_element_target(u_id), v)];
    stmts.push(jsast::if_else(guard, fast, slow));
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
                    variants[0]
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
                    variants[0]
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
