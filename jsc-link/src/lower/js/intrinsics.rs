//! Native intrinsic lowerings: v1 `backend/src/intrinsics.rs`, over the type table instead of
//! `tcx`.
//!
//! [`lower`] is what `call.rs` reaches for an `OpKind::Intrinsic`. It answers in one of three
//! ways, exactly as v1 does:
//!
//! * a native lowering — the whole call, including any statements it needs first;
//! * the intrinsic's own MIR body, when the mono collector emitted one (`fallback`), called like
//!   any other direct callee;
//! * v1's zombie, when neither exists. A zombie is *not* a decline: v1 emits one too, so the two
//!   lanes abort at the same place with the same message and the item still lowers.
//!
//! A construct v1 answers from a `tcx` query the type table does not carry is a [`decline`]
//! instead — the item keeps its baseline text rather than aborting where v1 worked. Those are
//! `type_name` (a type's printed path), `const_eval_select` (the runtime callee's link name) and
//! the `assert_*_valid` validity queries; see the workstream report.
//!
//! # Integer representation
//!
//! Every integer arm dispatches on [`IntRepr`]: up to 32 bits a value is a JavaScript number and
//! the bit twiddling is the usual 32 bit folklore; at 64 and 128 bits it is a `BigInt` and the
//! same operations are small loops.

use rcgjs_object::evaluation::OperandEvaluation;
use rcgjs_object::jir::decline::OpClass;
use rcgjs_object::jir::interns::StrId;
use rcgjs_object::jir::origin::CallerLocation;
use rcgjs_object::jir::repr::{Op, OpKind, ValueId};
use rcgjs_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DirectItemRef};
use rcgjs_object::jir::types::{IntRepr, NominalForm, TypeId, TypeKind};
use rcgjs_object::jsast::{self, BinOp, Expr, Stmt};
use rcgjs_object::ptr;

use super::call::Lowered;
use super::{decline, value, JsCx, Res};

/// The vtable slots the layout intrinsics read: `[drop, size, align, methods...]`.
const VTABLE_SIZE_SLOT: f64 = 1.0;
const VTABLE_ALIGN_SLOT: f64 = 2.0;

/// The memory ordering words older toolchains spelled into an atomic intrinsic's name.
const ORDERINGS: [&str; 5] = ["seqcst", "acquire", "release", "acqrel", "relaxed"];

/// The parameters `raw_eq` binds an array's element and index to.
const RAW_EQ_ELEMENT: &str = "$e";
const RAW_EQ_INDEX: &str = "$i";

/// One lowered intrinsic call.
enum Outcome {
    /// The value to bind to the result.
    Value(Expr),
    /// The 64-bit integer `(lo, hi)` pair to bind to the result.
    Pair((Expr, Expr)),
    /// Statements that are the whole lowering; there is no value.
    Done(Vec<Stmt>),
}

/// Lowers one `OpKind::Intrinsic`.
pub fn lower(
    cx: &mut JsCx<'_>,
    op: &Op,
    name: StrId,
    types: &[TypeId],
    fallback: Option<DirectItemRef>,
    args: &[ValueId],
    track_caller: CallerLocation,
) -> Res<Lowered> {
    let Some(name) = cx.interns.str(name) else {
        return Err(decline(
            OpClass::Intrinsic,
            "an intrinsic whose name is not in the interns",
        ));
    };
    if name == "copy_nonoverlapping" && args.len() == 3 {
        if let Some(stmts) = try_lower_local_scalar_byte_copy(cx, args[0], args[1], args[2])? {
            return Ok(Lowered::Done(stmts));
        }
    }
    let result_ty = op.result.map(|result| cx.ty_of(result)).transpose()?;
    let int32_only = op.result.is_some_and(|result| cx.is_int32_only(result));
    if cx.opts.is_optimized() {
        if let Some(lowered) =
            try_lower_unscale_scalar_access(cx, name, types, args, result_ty, int32_only)?
        {
            return Ok(lowered);
        }
        if matches!(name, "transmute" | "transmute_unchecked") && args.len() == 1 {
            if let Some(ret_ty) = result_ty {
                let from_ty = cx.ty_of(args[0])?;
                let mut stmts = Vec::new();
                if let Some(pair) =
                    cx.try_fold_byte_splat_to_i64_pair(&mut stmts, from_ty, ret_ty, args[0])?
                {
                    return Ok(Lowered::Pair(stmts, pair));
                }
                if let Some(expr) =
                    cx.try_fold_byte_splat_to_int(from_ty, ret_ty, args[0], int32_only)?
                {
                    return Ok(Lowered::Value(stmts, expr));
                }
            }
        }
    }
    let mut prelude = Vec::new();
    let mut captured = None;
    let has_i64 = result_ty.is_some_and(|ty| cx.is_i64_ty(ty))
        || args.iter().any(|arg| cx.is_i64_value(*arg));
    if OperandEvaluation::intrinsic(name) == OperandEvaluation::Materialize && !has_i64 {
        let mut arguments = args
            .iter()
            .map(|arg| cx.expr_of(*arg))
            .collect::<Res<Vec<_>>>()?;
        let is_deref_intrinsic = matches!(
            name,
            "write_via_move"
                | "volatile_store"
                | "unaligned_volatile_store"
                | "nontemporal_store"
                | "read_via_copy"
                | "volatile_load"
                | "unaligned_volatile_load"
        );
        let unwrapped_slot = if is_deref_intrinsic && !arguments.is_empty() {
            let candidate = super::ptr::unwrap_offset_cond(arguments[0].clone());
            if let Expr::Object(ref fields) = candidate {
                let buf = fields
                    .iter()
                    .find(|(k, _)| k == ptr::BUF)
                    .map(|(_, v)| v.clone());
                let off = fields
                    .iter()
                    .find(|(k, _)| k == ptr::OFF)
                    .map(|(_, v)| v.clone());
                match (buf, off) {
                    (Some(b), Some(o)) if fields.len() == 2 => Some((b, o)),
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        };
        let unwrapped_copy_slots = if name == "copy_nonoverlapping" && arguments.len() == 3 {
            let s0 = unwrap_safe_slot(&arguments[0]);
            let s1 = unwrap_safe_slot(&arguments[1]);
            if s0.is_some() || s1.is_some() {
                Some((s0, s1))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((buf, off)) = unwrapped_slot {
            let rest = arguments.split_off(1);
            if rest.iter().all(jsast::is_droppable)
                && jsast::is_droppable(&buf)
                && jsast::is_droppable(&off)
            {
                let mut rebuilt = vec![ptr::slot(buf, off)];
                rebuilt.extend(rest);
                captured = Some(rebuilt);
            } else {
                let mut flat = Vec::with_capacity(2 + rest.len());
                flat.push(buf);
                flat.push(off);
                flat.extend(rest);
                let (setup, mut cap) =
                    OperandEvaluation::Materialize.capture(flat, |value| cx.temp(value));
                prelude.extend(setup);
                let cap_off = cap.remove(1);
                let cap_buf = cap.remove(0);
                let mut rebuilt = vec![ptr::slot(cap_buf, cap_off)];
                rebuilt.extend(cap);
                captured = Some(rebuilt);
            }
        } else if let Some((s0, s1)) = unwrapped_copy_slots {
            let mut flat = Vec::with_capacity(5);
            let s0_unwrapped = if let Some((b, o)) = s0 {
                flat.push(b);
                flat.push(o);
                true
            } else {
                flat.push(arguments[0].clone());
                false
            };
            let s1_unwrapped = if let Some((b, o)) = s1 {
                flat.push(b);
                flat.push(o);
                true
            } else {
                flat.push(arguments[1].clone());
                false
            };
            flat.push(arguments[2].clone());
            let mut cap = if flat.iter().all(jsast::is_droppable) {
                flat
            } else {
                let (setup, cap_args) =
                    OperandEvaluation::Materialize.capture(flat, |value| cx.temp(value));
                prelude.extend(setup);
                cap_args
            };
            let mut idx = 0;
            let a0 = if s0_unwrapped {
                let b = cap[idx].clone();
                let o = cap[idx + 1].clone();
                idx += 2;
                ptr::slot(b, o)
            } else {
                let v = cap[idx].clone();
                idx += 1;
                v
            };
            let a1 = if s1_unwrapped {
                let b = cap[idx].clone();
                let o = cap[idx + 1].clone();
                idx += 2;
                ptr::slot(b, o)
            } else {
                let v = cap[idx].clone();
                idx += 1;
                v
            };
            let a2 = cap.remove(idx);
            captured = Some(vec![a0, a1, a2]);
        } else {
            let (setup, arguments) =
                OperandEvaluation::Materialize.capture(arguments, |value| cx.temp(value));
            prelude.extend(setup);
            captured = Some(arguments);
        }
    }
    let mut intrinsic = Intrinsic {
        cx,
        types,
        args,
        result_ty,
        int32_only,
        track_caller,
        captured,
        prelude,
    };
    let outcome = match intrinsic.lower(name)? {
        Some(outcome) => outcome,
        // No native lowering: the intrinsic's own MIR body, or v1's zombie.
        None => {
            let Intrinsic {
                cx,
                captured,
                prelude,
                ..
            } = intrinsic;
            return match fallback {
                Some(item) => {
                    let name = cx.interns.str(item.link_name).unwrap_or("").to_owned();
                    let arguments = match captured {
                        Some(arguments) => arguments,
                        None => args
                            .iter()
                            .map(|arg| cx.expr_of(*arg))
                            .collect::<Res<_>>()?,
                    };
                    Ok(Lowered::Value(
                        prelude,
                        jsast::call(jsast::id(name), arguments),
                    ))
                }
                None => Ok(Lowered::Value(
                    prelude,
                    cx.zombie(format!(
                        "intrinsic `{name}` is not supported by rustc_codegen_js"
                    )),
                )),
            };
        }
    };
    let prelude = intrinsic.prelude;
    Ok(match outcome {
        Outcome::Value(value) => Lowered::Value(prelude, value),
        Outcome::Pair(pair) => Lowered::Pair(prelude, pair),
        Outcome::Done(stmts) => {
            let mut out = prelude;
            out.extend(stmts);
            Lowered::Done(out)
        }
    })
}

/// The state of one intrinsic call's lowering.
struct Intrinsic<'a, 'b> {
    cx: &'a mut JsCx<'b>,
    types: &'a [TypeId],
    args: &'a [ValueId],
    result_ty: Option<TypeId>,
    int32_only: bool,
    track_caller: CallerLocation,
    captured: Option<Vec<Expr>>,
    prelude: Vec<Stmt>,
}

impl Intrinsic<'_, '_> {
    /// The dispatch table (`intrinsics.rs::lower`). `None` means "no native lowering".
    fn lower(&mut self, name: &str) -> Res<Option<Outcome>> {
        if name.starts_with("simd_") {
            return Ok(Some(self.unsupported(format!(
                "the SIMD intrinsic `{name}` is not supported by rustc_codegen_js"
            ))));
        }
        if name.ends_with("f16") || name.ends_with("f128") {
            return Ok(Some(self.unsupported(format!(
                "`{name}` is not supported by rustc_codegen_js: JavaScript has no `f16` or `f128`"
            ))));
        }
        if let Some(outcome) = self.layout(name)? {
            return Ok(Some(outcome));
        }
        if let Some(outcome) = self.control(name)? {
            return Ok(Some(outcome));
        }
        if let Some(outcome) = self.integer(name)? {
            return Ok(Some(outcome));
        }
        if let Some(outcome) = self.float(name)? {
            return Ok(Some(outcome));
        }
        if let Some(outcome) = self.pointer(name)? {
            return Ok(Some(outcome));
        }
        self.atomic(name)
    }

    // -----------------------------------------------------------------------------------------
    // Types and layout
    // -----------------------------------------------------------------------------------------

    fn layout(&mut self, name: &str) -> Res<Option<Outcome>> {
        let table = self.cx.table;
        Ok(Some(match name {
            "size_of" | "align_of" => {
                let ty = self.type_at(0)?;
                let bytes = if name == "size_of" {
                    value::size_of(table, ty)
                } else {
                    value::align_of(table, ty)
                };
                match bytes {
                    Some(bytes) => Outcome::Value(self.usize_literal(bytes)?),
                    // v1 read the answer off `tcx.layout_of`; a type the encoder recorded no
                    // layout for is the lowerer's gap, not the program's, so the item falls back.
                    None => {
                        return Err(decline(
                            OpClass::Intrinsic,
                            format!("`{name}` of a type the table records no layout for"),
                        ))
                    }
                }
            }
            "size_of_val" | "align_of_val" => self.size_of_val(name == "size_of_val")?,
            "vtable_size" | "vtable_align" => {
                let slot = if name == "vtable_size" {
                    VTABLE_SIZE_SLOT
                } else {
                    VTABLE_ALIGN_SLOT
                };
                Outcome::Value(jsast::index(self.arg(0)?, jsast::num(slot)))
            }
            "variant_count" => {
                let ty = self.type_at(0)?;
                let count = match value::kind(table, table.peeled(ty)) {
                    Some(TypeKind::Adt {
                        form: NominalForm::Enum,
                        variants,
                        ..
                    }) => variants.len(),
                    _ => 1,
                };
                Outcome::Value(self.usize_literal(count as u64)?)
            }
            "needs_drop" => {
                let ty = self.type_at(0)?;
                let needs = table.get(ty).is_some_and(|d| d.layout.needs_drop);
                Outcome::Value(jsast::boolean(needs))
            }
            // Returns a `&'static str`, which is a JavaScript string. The producer records the
            // printed path on the descriptor (`TypeDescriptor::name`).
            "type_name" => {
                let ty = self.type_at(0)?;
                let name = table.get(ty).and_then(|descriptor| descriptor.name);
                match name.and_then(|name| self.cx.interns.str(name)) {
                    Some(name) => Outcome::Value(self.cx.string_literal(name)),
                    None => {
                        return Err(decline(
                            OpClass::Intrinsic,
                            "`type_name` of a type the table records no printed path for",
                        ))
                    }
                }
            }
            // A `TypeId` is the stable 128 bit type hash, as a hexadecimal string — which is
            // exactly what a `TypeId` in this schema is.
            "type_id" => {
                let ty = self.type_at(0)?;
                Outcome::Value(jsast::string(format!("{:032x}", ty.0)))
            }
            "offset_of" | "field_offset" => self.unsupported(format!(
                "`{name}` is not supported by rustc_codegen_js: a struct is a JavaScript object, \
                 which has no byte offsets"
            )),
            // The discriminant **number**, never the tag: the result wraps the raw integer and a
            // caller may hash it as well as compare it.
            "discriminant_value" => {
                let ty = self.type_at(0)?;
                let peeled = table.peeled(ty);
                let is_enum = matches!(
                    value::kind(table, peeled),
                    Some(TypeKind::Adt {
                        form: NominalForm::Enum,
                        ..
                    })
                );
                if !is_enum {
                    Outcome::Value(jsast::num(0))
                } else {
                    // The value is read through the pointer the intrinsic takes.
                    let arg0 = self.arg(0)?;
                    let read = self.cx.deref_read(ty, arg0);
                    let repr = self
                        .result_ty
                        .map_or(IntRepr::Number, |result| table.int_repr(result));
                    match value::discriminant_number(table, self.cx.interns, ty, read, repr) {
                        Some(number) => Outcome::Value(number),
                        None => Outcome::Value(jsast::num(0)),
                    }
                }
            }
            _ => return Ok(None),
        }))
    }

    /// `size_of_val` / `align_of_val`, whose answer depends on a fat pointer's metadata.
    fn size_of_val(&mut self, size: bool) -> Res<Outcome> {
        let table = self.cx.table;
        let ty = self.type_at(0)?;
        let sized = table.get(ty).is_some_and(|d| d.layout.sized);
        if sized {
            let bytes = if size {
                value::size_of(table, ty)
            } else {
                value::align_of(table, ty)
            };
            let Some(bytes) = bytes else {
                return Err(decline(
                    OpClass::Intrinsic,
                    "`size_of_val` of a sized type the table records no layout for",
                ));
            };
            return Ok(Outcome::Value(self.usize_literal(bytes)?));
        }
        match value::kind(table, table.peeled(ty)) {
            Some(TypeKind::Slice(element)) => {
                let element = *element;
                let Some(align) = value::align_of(table, element) else {
                    return Ok(self.unsupported("a slice element with no layout".to_owned()));
                };
                if !size {
                    return Ok(Outcome::Value(self.usize_literal(align)?));
                }
                let Some(stride) = value::size_of(table, element) else {
                    return Ok(self.unsupported("a slice element with no layout".to_owned()));
                };
                let len = ptr::slot_len(self.arg(0)?);
                Ok(Outcome::Value(match stride {
                    1 => len,
                    stride => jsast::binary(BinOp::Mul, len, jsast::num(stride as f64)),
                }))
            }
            // A `&str` / `*const str` is a JavaScript string whose size is its UTF-8 byte length;
            // a mutable `&mut str` / `*mut str` is a `{ buf, off, len }` byte slice whose size is
            // `.len`.
            Some(TypeKind::Str) => Ok(Outcome::Value(if size {
                let is_fat = self.cx.is_fat_str_ptr(self.arg_ty(0)?);
                let arg = self.arg(0)?;
                if is_fat {
                    self.cx.slice_len(arg)
                } else {
                    self.cx.str_len(arg)
                }
            } else {
                self.usize_literal(1)?
            })),
            Some(TypeKind::Dynamic { .. }) => {
                let slot = if size {
                    VTABLE_SIZE_SLOT
                } else {
                    VTABLE_ALIGN_SLOT
                };
                Ok(Outcome::Value(jsast::index(
                    super::ptr::meta(self.arg(0)?),
                    jsast::num(slot),
                )))
            }
            _ => match table.unsized_tail(ty) {
                Some(tail) => self.size_of_tail(ty, tail.ty, size),
                None => Ok(self.unsupported(
                    "the size of this type is not known to rustc_codegen_js".to_owned(),
                )),
            },
        }
    }

    /// `size_of_val` / `align_of_val` of a struct with an unsized tail (`[T]`, `str`, or `dyn`).
    fn size_of_tail(&mut self, ty: TypeId, tail: TypeId, size: bool) -> Res<Outcome> {
        let table = self.cx.table;
        let Some(align) = value::align_of(table, ty) else {
            return Err(decline(
                OpClass::Intrinsic,
                "`align_of_val` of a struct with an unsized tail the table records no layout for",
            ));
        };
        let round_up = |value: Expr, align_expr: Expr| -> Expr {
            jsast::binary(
                BinOp::Mul,
                jsast::method_call(
                    jsast::id("Math"),
                    "ceil",
                    vec![jsast::binary(BinOp::Div, value, align_expr.clone())],
                ),
                align_expr,
            )
        };
        let prefix = || -> Res<u64> {
            table
                .get(ty)
                .and_then(|descriptor| descriptor.layout.unsized_prefix)
                .ok_or_else(|| {
                    decline(
                        OpClass::Intrinsic,
                        "`size_of_val` of a struct with an unsized tail, whose sized prefix the \
                         type table records no size for",
                    )
                })
        };
        match value::kind(table, table.peeled(tail)) {
            Some(TypeKind::Slice(element)) => {
                if !size {
                    return Ok(Outcome::Value(self.usize_literal(align)?));
                }
                let prefix = prefix()?;
                let Some(stride) = value::size_of(table, *element) else {
                    return Err(decline(
                        OpClass::Intrinsic,
                        "`size_of_val` of a struct with a slice tail whose element has no size",
                    ));
                };
                let elem_align = value::align_of(table, *element).unwrap_or(1);
                let prefix_expr = self.usize_literal(prefix)?;
                let meta = super::ptr::meta(self.arg(0)?);
                let tail_bytes = match stride {
                    1 => meta,
                    stride => jsast::binary(BinOp::Mul, meta, jsast::num(stride as f64)),
                };
                let raw_total = jsast::binary(BinOp::Add, prefix_expr, tail_bytes);
                let total = if align > elem_align {
                    round_up(raw_total, self.usize_literal(align)?)
                } else {
                    raw_total
                };
                Ok(Outcome::Value(total))
            }
            Some(TypeKind::Str) => {
                if !size {
                    return Ok(Outcome::Value(self.usize_literal(align)?));
                }
                let prefix = prefix()?;
                let meta = super::ptr::meta(self.arg(0)?);
                let raw_total = if prefix == 0 {
                    meta
                } else {
                    jsast::binary(BinOp::Add, self.usize_literal(prefix)?, meta)
                };
                let total = if align > 1 {
                    round_up(raw_total, self.usize_literal(align)?)
                } else {
                    raw_total
                };
                Ok(Outcome::Value(total))
            }
            Some(TypeKind::Dynamic { .. }) => {
                let arg0 = self.arg(0)?;
                let meta = self.temp(super::ptr::meta(arg0));
                let tail_align = jsast::index(meta.clone(), jsast::num(VTABLE_ALIGN_SLOT));
                if !size {
                    let out = if align <= 1 {
                        tail_align
                    } else {
                        jsast::method_call(
                            jsast::id("Math"),
                            "max",
                            vec![self.usize_literal(align)?, tail_align],
                        )
                    };
                    return Ok(Outcome::Value(out));
                }
                let prefix = prefix()?;
                let tail_size = jsast::index(meta, jsast::num(VTABLE_SIZE_SLOT));
                if prefix == 0 && align <= 1 {
                    return Ok(Outcome::Value(tail_size));
                }
                let ta = self.temp(tail_align);
                let total_align = if align <= 1 {
                    ta.clone()
                } else {
                    let align_lit = self.usize_literal(align)?;
                    self.temp(jsast::method_call(
                        jsast::id("Math"),
                        "max",
                        vec![align_lit, ta.clone()],
                    ))
                };
                let raw_total = if prefix == 0 {
                    tail_size
                } else {
                    let aligned_prefix = round_up(self.usize_literal(prefix)?, ta);
                    jsast::binary(BinOp::Add, aligned_prefix, tail_size)
                };
                Ok(Outcome::Value(round_up(raw_total, total_align)))
            }
            _ => Ok(self.unsupported(
                "the size of a struct whose tail is not a slice, `str`, or `dyn` is not known to \
                 rustc_codegen_js"
                    .to_owned(),
            )),
        }
    }

    // -----------------------------------------------------------------------------------------
    // Control and compiler hints
    // -----------------------------------------------------------------------------------------

    fn control(&mut self, name: &str) -> Res<Option<Outcome>> {
        Ok(Some(match name {
            "abort" => Outcome::Done(vec![jsast::expr_stmt(jsast::rt_call(
                "js_abort",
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
            // The validity queries are `tcx`'s; only the one this schema can answer is answered.
            "assert_inhabited" => {
                let ty = self.type_at(0)?;
                if is_uninhabited(self.cx, ty) {
                    Outcome::Done(vec![jsast::expr_stmt(jsast::rt_call(
                        "js_abort",
                        vec![jsast::string("attempted to instantiate uninhabited type")],
                    ))])
                } else {
                    Outcome::Done(Vec::new())
                }
            }
            "assert_zero_valid" | "assert_mem_uninitialized_valid" => {
                return Err(decline(
                    OpClass::Intrinsic,
                    format!("`{name}` needs rustc's validity query"),
                ))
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
                Ok(jsast::id(super::CALLER_LOCATION_PARAM))
            }
            CallerLocation::None | CallerLocation::NotTracked => {
                if self.cx.func.sig.abi.caller_location {
                    return Ok(jsast::id(super::CALLER_LOCATION_PARAM));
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
    // Integers
    // -----------------------------------------------------------------------------------------

    fn integer(&mut self, name: &str) -> Res<Option<Outcome>> {
        let bit_op = matches!(
            name,
            "ctpop" | "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "bswap" | "bitreverse"
        );
        let arithmetic = matches!(
            name,
            "wrapping_add"
                | "wrapping_sub"
                | "wrapping_mul"
                | "unchecked_add"
                | "unchecked_sub"
                | "unchecked_mul"
                | "unchecked_div"
                | "unchecked_rem"
                | "unchecked_shl"
                | "unchecked_shr"
                | "exact_div"
                | "disjoint_bitor"
                | "saturating_add"
                | "saturating_sub"
                | "add_with_overflow"
                | "sub_with_overflow"
                | "mul_with_overflow"
                | "rotate_left"
                | "rotate_right"
        );
        if !bit_op && !arithmetic && name != "three_way_compare" {
            return Ok(None);
        }
        let table = self.cx.table;
        let operand_ty = self.arg_ty(0)?;
        if super::i64_pair::is_i64(table, operand_ty) {
            return self.integer_i64_pair(name, operand_ty).map(Some);
        }
        if name == "three_way_compare" {
            return self.three_way_compare(operand_ty).map(Some);
        }
        // `disjoint_bitor` is defined on `bool` too, and there it is the ordinary `||`.
        if name == "disjoint_bitor" && value::is_bool(table, operand_ty) {
            return Ok(Some(Outcome::Value(jsast::binary(
                BinOp::Or,
                self.arg(0)?,
                self.arg(1)?,
            ))));
        }
        let Some((signed, bits)) = table.int_info(operand_ty) else {
            return Ok(Some(self.unsupported(format!(
                "`{name}` on a non-integer is not supported by rustc_codegen_js"
            ))));
        };
        let int = Int {
            repr: table.int_repr(operand_ty),
            signed,
            bits,
        };
        Ok(Some(if bit_op {
            self.bit_op(name, int)?
        } else {
            self.arithmetic(name, int)?
        }))
    }

    fn pair_arg(&mut self, index: usize) -> Res<(Expr, Expr)> {
        let arg = *self.args.get(index).ok_or_else(|| {
            decline(
                OpClass::Intrinsic,
                format!("intrinsic expected argument {index}"),
            )
        })?;
        self.cx.pair_of(arg)
    }

    fn shift_amount_i64_pair(&mut self, index: usize) -> Res<Expr> {
        let arg = *self.args.get(index).ok_or_else(|| {
            decline(
                OpClass::Intrinsic,
                format!("intrinsic expected argument {index}"),
            )
        })?;
        let ty = self.cx.ty_of(arg)?;
        if let Some(k) = self.cx.const_scalar_i32(arg) {
            return Ok(jsast::num(f64::from(k)));
        }
        if self.cx.is_i64_ty(ty) {
            return Ok(self.cx.pair_of(arg)?.0);
        }
        let expr = self.arg(index)?;
        if self.cx.table.int_repr(ty) == IntRepr::BigInt {
            Ok(jsast::to_number(jsast::bigint_mask(false, 32, expr)))
        } else {
            Ok(expr)
        }
    }

    fn integer_i64_pair(&mut self, name: &str, operand_ty: TypeId) -> Res<Outcome> {
        let signed = super::i64_pair::i64_signedness(self.cx.table, operand_ty).unwrap_or(false);
        let a = self.pair_arg(0)?;
        Ok(match name {
            "ctpop" | "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" => Outcome::Value(
                super::i64_pair::bit_count_intrinsic(self.cx, &mut self.prelude, name, a),
            ),
            "bswap" | "bitreverse" => Outcome::Pair(super::i64_pair::bit_permute_pair(
                self.cx,
                &mut self.prelude,
                name,
                a,
            )),
            "three_way_compare" => {
                let table = self.cx.table;
                let interns = self.cx.interns;
                let ordering_ty = self.ret_ty()?;
                let variants = value::enum_variants(table, ordering_ty);
                let variant = |wanted: &str| -> Option<Expr> {
                    let index = variants
                        .iter()
                        .position(|variant| value::variant_name(interns, variant) == wanted)?;
                    value::enum_value(table, interns, ordering_ty, index as u32, Vec::new())
                };
                let (Some(less), Some(equal), Some(greater)) =
                    (variant("Less"), variant("Equal"), variant("Greater"))
                else {
                    return Ok(self.unsupported(
                        "`three_way_compare` did not return an `Ordering`".to_owned(),
                    ));
                };
                let b = self.pair_arg(1)?;
                Outcome::Value(super::i64_pair::three_way_ordering(
                    self.cx,
                    &mut self.prelude,
                    signed,
                    a,
                    b,
                    [less, equal, greater],
                ))
            }
            "wrapping_add" | "unchecked_add" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(super::i64_pair::add_pair(self.cx, &mut self.prelude, a, b))
            }
            "wrapping_sub" | "unchecked_sub" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(super::i64_pair::sub_pair(self.cx, &mut self.prelude, a, b))
            }
            "wrapping_mul" | "unchecked_mul" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(super::i64_pair::mul_pair(self.cx, &mut self.prelude, a, b))
            }
            "unchecked_div" | "exact_div" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(super::i64_pair::div_rem_pair(
                    self.cx,
                    &mut self.prelude,
                    signed,
                    false,
                    a,
                    b,
                ))
            }
            "unchecked_rem" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(super::i64_pair::div_rem_pair(
                    self.cx,
                    &mut self.prelude,
                    signed,
                    true,
                    a,
                    b,
                ))
            }
            "disjoint_bitor" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(super::i64_pair::bitwise_pair(BinOp::BitOr, a, b))
            }
            "unchecked_shl" => {
                let amt = self.shift_amount_i64_pair(1)?;
                Outcome::Pair(super::i64_pair::shl_pair(
                    self.cx,
                    &mut self.prelude,
                    a,
                    amt,
                ))
            }
            "unchecked_shr" => {
                let amt = self.shift_amount_i64_pair(1)?;
                Outcome::Pair(super::i64_pair::shr_pair(
                    self.cx,
                    &mut self.prelude,
                    signed,
                    a,
                    amt,
                ))
            }
            "rotate_left" | "rotate_right" => {
                let amt = self.shift_amount_i64_pair(1)?;
                Outcome::Pair(super::i64_pair::rotate_pair(
                    self.cx,
                    &mut self.prelude,
                    name == "rotate_left",
                    a,
                    amt,
                ))
            }
            "saturating_add" | "saturating_sub" => {
                let b = self.pair_arg(1)?;
                Outcome::Pair(super::i64_pair::saturating_pair(
                    self.cx,
                    &mut self.prelude,
                    name == "saturating_add",
                    signed,
                    a,
                    b,
                ))
            }
            "add_with_overflow" | "sub_with_overflow" | "mul_with_overflow" => {
                let b = self.pair_arg(1)?;
                let bin_op = match name {
                    "add_with_overflow" => BinaryOp::AddWithOverflow,
                    "sub_with_overflow" => BinaryOp::SubWithOverflow,
                    _ => BinaryOp::MulWithOverflow,
                };
                let (lo, hi, ovf) = super::i64_pair::with_overflow_pair(
                    self.cx,
                    &mut self.prelude,
                    bin_op,
                    signed,
                    a,
                    b,
                );
                let lo = super::i64_pair::materialize(self.cx, &mut self.prelude, lo);
                let hi = super::i64_pair::materialize(self.cx, &mut self.prelude, hi);
                Outcome::Value(jsast::array(vec![
                    super::i64_pair::pack_bigint(signed, lo, hi),
                    ovf,
                ]))
            }
            _ => self.unsupported(format!("`{name}` is not supported by rustc_codegen_js")),
        })
    }

    fn arithmetic(&mut self, name: &str, int: Int) -> Res<Outcome> {
        let lhs = self.arg(0)?;
        let rhs = self.arg(1)?;
        let int32_only =
            self.int32_only && int.repr == IntRepr::Number && !int.signed && int.bits == 32;
        let truncate = |value: Expr| {
            if int32_only {
                value::simplify_i32_wrap(value)
            } else {
                value::mask(int.repr, int.signed, int.bits, value)
            }
        };
        let strip32 = |e: Expr| {
            if int.repr == IntRepr::Number && int.bits == 32 {
                value::strip_32bit_wrap(e)
            } else {
                e
            }
        };
        Ok(match name {
            "wrapping_add" | "unchecked_add" => {
                Outcome::Value(truncate(jsast::binary(BinOp::Add, lhs, rhs)))
            }
            "wrapping_sub" | "unchecked_sub" => {
                Outcome::Value(truncate(jsast::binary(BinOp::Sub, lhs, rhs)))
            }
            "wrapping_mul" | "unchecked_mul" => {
                Outcome::Value(truncate(int.multiply(strip32(lhs), strip32(rhs))))
            }
            "unchecked_div" | "exact_div" => {
                Outcome::Value(truncate(jsast::binary(BinOp::Div, lhs, rhs)))
            }
            "unchecked_rem" => Outcome::Value(truncate(jsast::binary(BinOp::Rem, lhs, rhs))),
            "disjoint_bitor" => Outcome::Value(truncate(jsast::binary(
                BinOp::BitOr,
                strip32(lhs),
                strip32(rhs),
            ))),
            "unchecked_shl" => {
                let amount = self.shift_amount(int, rhs)?;
                Outcome::Value(truncate(jsast::binary(
                    BinOp::Shl,
                    strip32(lhs),
                    strip32(amount),
                )))
            }
            "unchecked_shr" => {
                let amount = self.shift_amount(int, rhs)?;
                Outcome::Value(truncate(int.shift_right(strip32(lhs), strip32(amount))))
            }
            "saturating_add" | "saturating_sub" => {
                self.saturating(name == "saturating_add", int)?
            }
            "add_with_overflow" | "sub_with_overflow" | "mul_with_overflow" => {
                self.with_overflow(name, int)?
            }
            "rotate_left" | "rotate_right" => self.rotate(name == "rotate_left", int)?,
            _ => self.unsupported(format!("`{name}` is not supported by rustc_codegen_js")),
        })
    }

    /// `saturating_add` / `saturating_sub`: the exact result, clamped to the type's range.
    fn saturating(&mut self, add: bool, int: Int) -> Res<Outcome> {
        let op = if add { BinOp::Add } else { BinOp::Sub };
        let (a0, a1) = (self.arg(0)?, self.arg(1)?);
        let sum = self.temp(jsast::binary(op, a0, a1));
        let (min, max) = int.range();
        Ok(Outcome::Value(jsast::cond(
            jsast::binary(BinOp::Gt, sum.clone(), max.clone()),
            max,
            jsast::cond(jsast::binary(BinOp::Lt, sum.clone(), min.clone()), min, sum),
        )))
    }

    /// `add_with_overflow` and its siblings: the wrapped result paired with whether it wrapped.
    ///
    /// A 32 bit product is not exact in a double, so its wrapped half is `Math.imul` over the
    /// (captured) operands; the flag still compares against the rounded product, which lands
    /// outside the type's range exactly when the true product does.
    fn with_overflow(&mut self, name: &str, int: Int) -> Res<Outcome> {
        let lhs = self.arg(0)?;
        let rhs = self.arg(1)?;
        let product = name == "mul_with_overflow";
        let op = match name {
            "add_with_overflow" => BinOp::Add,
            "sub_with_overflow" => BinOp::Sub,
            _ => BinOp::Mul,
        };
        let exact = self.temp(jsast::binary(op, lhs.clone(), rhs.clone()));
        let wrapping = if product && int.repr == IntRepr::Number && int.bits == 32 {
            int.multiply(lhs, rhs)
        } else {
            exact.clone()
        };
        let wrapped = self.temp(value::mask(int.repr, int.signed, int.bits, wrapping));
        Ok(Outcome::Value(jsast::array(vec![
            wrapped.clone(),
            jsast::binary(BinOp::StrictNe, wrapped, exact),
        ])))
    }

    /// `rotate_left` / `rotate_right`, as the pair of shifts JavaScript spells directly.
    ///
    /// A constant amount of a BigInt rotate is reduced here when the declaration hoists its BigInt
    /// constants: `amount & (bits - 1)` is then a number literal, which needs no temporary and
    /// widens to a BigInt constant (`JsCx::to_bigint`) rather than a `BigInt(..)` call per use.
    fn rotate(&mut self, left: bool, int: Int) -> Res<Outcome> {
        let int32_only =
            self.int32_only && int.repr == IntRepr::Number && !int.signed && int.bits == 32;
        if int.repr == IntRepr::Number && int.bits == 32 {
            let raw = value::strip_32bit_wrap(self.arg(0)?);
            let value = if matches!(raw, Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_)) {
                raw
            } else {
                self.temp(raw)
            };
            let expr = if let Some(shift) = self.constant_u32(1) {
                let k = shift & 31;
                if k == 0 {
                    value
                } else {
                    let (up, down) = if left { (k, 32 - k) } else { (32 - k, k) };
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(BinOp::Shl, value.clone(), jsast::num(up)),
                        jsast::binary(BinOp::UShr, value, jsast::num(down)),
                    )
                }
            } else {
                let shift_arg = value::strip_32bit_wrap(self.arg(1)?);
                let amount = self.temp(jsast::binary(BinOp::BitAnd, shift_arg, jsast::num(31.0)));
                let (up, down) = if left {
                    (
                        amount.clone(),
                        jsast::binary(BinOp::Sub, jsast::num(32.0), amount),
                    )
                } else {
                    (
                        jsast::binary(BinOp::Sub, jsast::num(32.0), amount.clone()),
                        amount,
                    )
                };
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(BinOp::Shl, value.clone(), up),
                    jsast::binary(BinOp::UShr, value, down),
                )
            };
            return Ok(Outcome::Value(if int32_only {
                value::simplify_i32_wrap(expr)
            } else {
                value::mask(int.repr, int.signed, int.bits, expr)
            }));
        }
        let arg0 = self.arg(0)?;
        let value = self.temp(int.zero_extend(arg0));
        let constant = match int.repr {
            IntRepr::BigInt if self.cx.hoists_bigints() => self.constant_u32(1),
            _ => None,
        };
        let amount = match constant {
            Some(shift) => jsast::num(shift & (int.bits - 1)),
            None => {
                let arg1 = self.arg(1)?;
                self.temp(jsast::binary(
                    BinOp::BitAnd,
                    arg1,
                    jsast::num((int.bits - 1) as f64),
                ))
            }
        };
        let amount = match int.repr {
            IntRepr::BigInt => self.cx.to_bigint(amount),
            IntRepr::Number => amount,
        };
        let width = int.literal(i128::from(int.bits));
        let (up, down) = if left {
            (amount.clone(), jsast::binary(BinOp::Sub, width, amount))
        } else {
            (jsast::binary(BinOp::Sub, width, amount.clone()), amount)
        };
        Ok(Outcome::Value(value::mask(
            int.repr,
            int.signed,
            int.bits,
            jsast::binary(
                BinOp::BitOr,
                jsast::binary(BinOp::Shl, value.clone(), up),
                int.unsigned().shift_right(value, down),
            ),
        )))
    }

    /// `three_way_compare`, whose result is a `core::cmp::Ordering`.
    fn three_way_compare(&mut self, operand_ty: TypeId) -> Res<Outcome> {
        let table = self.cx.table;
        let interns = self.cx.interns;
        let ordering_ty = self.ret_ty()?;
        let variants = value::enum_variants(table, ordering_ty);
        let variant = |wanted: &str| -> Option<Expr> {
            let index = variants
                .iter()
                .position(|variant| value::variant_name(interns, variant) == wanted)?;
            value::enum_value(table, interns, ordering_ty, index as u32, Vec::new())
        };
        let (Some(less), Some(equal), Some(greater)) =
            (variant("Less"), variant("Equal"), variant("Greater"))
        else {
            return Ok(
                self.unsupported("`three_way_compare` did not return an `Ordering`".to_owned())
            );
        };
        if table.int_info(operand_ty).is_none()
            && !value::is_bool(table, operand_ty)
            && !value::is_char(table, operand_ty)
        {
            return Ok(self.unsupported(
                "`three_way_compare` on this type is not supported by rustc_codegen_js".to_owned(),
            ));
        }
        Ok(Outcome::Value(jsast::cond(
            jsast::binary(BinOp::Lt, self.arg(0)?, self.arg(1)?),
            less,
            jsast::cond(
                jsast::binary(BinOp::StrictEq, self.arg(0)?, self.arg(1)?),
                equal,
                greater,
            ),
        )))
    }

    fn bit_op(&mut self, name: &str, int: Int) -> Res<Outcome> {
        match int.repr {
            IntRepr::Number => self.bit_op_number(name, int),
            IntRepr::BigInt => self.bit_op_bigint(name, int),
        }
    }

    /// `ctpop`, `ctlz`, `cttz`, `bswap` and `bitreverse` on a number, as the 32 bit folklore.
    fn bit_op_number(&mut self, name: &str, int: Int) -> Res<Outcome> {
        let value = int.zero_extend(self.arg(0)?);
        let truncate = |value: Expr| value::mask(int.repr, int.signed, int.bits, value);
        let and = |lhs: Expr, rhs: u32| jsast::binary(BinOp::BitAnd, lhs, jsast::num(rhs as f64));
        let ushr = |lhs: Expr, rhs: u32| jsast::binary(BinOp::UShr, lhs, jsast::num(rhs as f64));
        let shl = |lhs: Expr, rhs: u32| jsast::binary(BinOp::Shl, lhs, jsast::num(rhs as f64));
        let or = |lhs: Expr, rhs: Expr| jsast::binary(BinOp::BitOr, lhs, rhs);
        let math = |method: &str, arg: Expr| {
            jsast::call(jsast::member(jsast::id("Math"), method), vec![arg])
        };
        Ok(match name {
            "ctlz" | "ctlz_nonzero" => {
                let leading = math("clz32", value);
                Outcome::Value(if int.bits == 32 {
                    leading
                } else {
                    jsast::binary(BinOp::Sub, leading, jsast::num((32 - int.bits) as f64))
                })
            }
            "cttz" | "cttz_nonzero" => {
                let value = self.temp(value);
                let lowest = jsast::binary(BinOp::BitAnd, value.clone(), jsast::neg(value.clone()));
                Outcome::Value(jsast::cond(
                    jsast::binary(BinOp::StrictEq, value, jsast::num(0)),
                    jsast::num(int.bits as f64),
                    jsast::binary(BinOp::Sub, jsast::num(31), math("clz32", lowest)),
                ))
            }
            "ctpop" => {
                let slot = self.temp(value);
                let set = |expr: Expr| jsast::assign_stmt(slot.clone(), expr);
                self.prelude.extend([
                    set(jsast::binary(
                        BinOp::Sub,
                        slot.clone(),
                        and(ushr(slot.clone(), 1), 0x5555_5555),
                    )),
                    set(jsast::binary(
                        BinOp::Add,
                        and(slot.clone(), 0x3333_3333),
                        and(ushr(slot.clone(), 2), 0x3333_3333),
                    )),
                    set(and(
                        jsast::binary(BinOp::Add, slot.clone(), ushr(slot.clone(), 4)),
                        0x0f0f_0f0f,
                    )),
                ]);
                Outcome::Value(ushr(
                    jsast::imul(slot, jsast::num(f64::from(0x0101_0101u32))),
                    24,
                ))
            }
            "bswap" => match int.bits {
                8 => Outcome::Value(self.arg(0)?),
                16 => {
                    let value = self.temp(value);
                    Outcome::Value(truncate(or(ushr(value.clone(), 8), shl(value, 8))))
                }
                _ => {
                    let value = self.temp(value);
                    Outcome::Value(truncate(or(
                        or(
                            ushr(value.clone(), 24),
                            and(ushr(value.clone(), 8), 0x0000_ff00),
                        ),
                        or(and(shl(value.clone(), 8), 0x00ff_0000), shl(value, 24)),
                    )))
                }
            },
            "bitreverse" => {
                let slot = self.temp(value);
                let set = |expr: Expr| jsast::assign_stmt(slot.clone(), expr);
                let swap = |width: u32, pattern: u32| {
                    or(
                        and(ushr(slot.clone(), width), pattern),
                        shl(and(slot.clone(), pattern), width),
                    )
                };
                self.prelude.extend([
                    set(swap(1, 0x5555_5555)),
                    set(swap(2, 0x3333_3333)),
                    set(swap(4, 0x0f0f_0f0f)),
                    set(swap(8, 0x00ff_00ff)),
                    set(or(ushr(slot.clone(), 16), shl(slot.clone(), 16))),
                ]);
                Outcome::Value(truncate(if int.bits == 32 {
                    slot
                } else {
                    ushr(slot, 32 - int.bits)
                }))
            }
            _ => self.unsupported(format!("`{name}` is not supported by rustc_codegen_js")),
        })
    }

    /// The same operations on a `BigInt`, as small loops.
    fn bit_op_bigint(&mut self, name: &str, int: Int) -> Res<Outcome> {
        let zero = jsast::bigint(0u32);
        let one = jsast::bigint(1u32);
        let arg0 = self.arg(0)?;
        let value = self.temp(int.zero_extend(arg0));
        let shift_down = |by: u32| {
            jsast::assign_stmt(
                value.clone(),
                jsast::binary(BinOp::Shr, value.clone(), jsast::bigint(by)),
            )
        };
        let step = |counter: &Expr, by: f64| {
            jsast::assign_stmt(
                counter.clone(),
                jsast::binary(BinOp::Add, counter.clone(), jsast::num(by)),
            )
        };
        Ok(match name {
            "ctpop" => {
                let count = self.temp(jsast::num(0));
                self.prelude.push(jsast::while_(
                    jsast::binary(BinOp::StrictNe, value.clone(), zero),
                    vec![
                        jsast::assign_stmt(
                            count.clone(),
                            jsast::binary(
                                BinOp::Add,
                                count.clone(),
                                jsast::to_number(jsast::binary(BinOp::BitAnd, value.clone(), one)),
                            ),
                        ),
                        shift_down(1),
                    ],
                ));
                Outcome::Value(count)
            }
            "ctlz" | "ctlz_nonzero" => {
                let count = self.temp(jsast::num(int.bits as f64));
                self.prelude.push(jsast::while_(
                    jsast::binary(BinOp::StrictNe, value.clone(), zero),
                    vec![step(&count, -1.0), shift_down(1)],
                ));
                Outcome::Value(count)
            }
            "cttz" | "cttz_nonzero" => {
                let count = self.temp(jsast::num(0));
                self.prelude.push(jsast::if_else(
                    jsast::binary(BinOp::StrictEq, value.clone(), zero.clone()),
                    vec![jsast::assign_stmt(
                        count.clone(),
                        jsast::num(int.bits as f64),
                    )],
                    vec![jsast::while_(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::binary(BinOp::BitAnd, value.clone(), one),
                            zero,
                        ),
                        vec![step(&count, 1.0), shift_down(1)],
                    )],
                ));
                Outcome::Value(count)
            }
            "bswap" | "bitreverse" => {
                let (width, chunk, chunks) = if name == "bswap" {
                    (8u32, jsast::bigint(255u32), int.bits / 8)
                } else {
                    (1u32, one, int.bits)
                };
                let out = self.temp(zero);
                let index = self.temp(jsast::num(0));
                self.prelude.push(jsast::while_(
                    jsast::binary(BinOp::Lt, index.clone(), jsast::num(chunks as f64)),
                    vec![
                        jsast::assign_stmt(
                            out.clone(),
                            jsast::binary(
                                BinOp::BitOr,
                                jsast::binary(BinOp::Shl, out.clone(), jsast::bigint(width)),
                                jsast::binary(BinOp::BitAnd, value.clone(), chunk),
                            ),
                        ),
                        shift_down(width),
                        step(&index, 1.0),
                    ],
                ));
                Outcome::Value(value::mask(int.repr, int.signed, int.bits, out))
            }
            _ => self.unsupported(format!("`{name}` is not supported by rustc_codegen_js")),
        })
    }

    /// A shift amount, converted into the representation the shifted type uses.
    fn shift_amount(&self, int: Int, amount: Expr) -> Res<Expr> {
        let rhs_repr = self.cx.table.int_repr(self.arg_ty(1)?);
        Ok(match (int.repr, rhs_repr) {
            (IntRepr::BigInt, IntRepr::Number) => self.cx.to_bigint(amount),
            (IntRepr::Number, IntRepr::BigInt) => {
                jsast::to_number(jsast::bigint_mask(false, 32, amount))
            }
            _ => amount,
        })
    }

    // -----------------------------------------------------------------------------------------
    // Floats
    // -----------------------------------------------------------------------------------------

    fn float(&mut self, name: &str) -> Res<Option<Outcome>> {
        if name == "float_to_int_unchecked" {
            return self.float_to_int().map(Some);
        }
        let base = name
            .strip_suffix("f32")
            .or_else(|| name.strip_suffix("f64"))
            .unwrap_or(name);
        let math = |this: &mut Self, method: &str, arity: usize| -> Res<Expr> {
            let args = (0..arity).map(|i| this.arg(i)).collect::<Res<Vec<_>>>()?;
            Ok(jsast::call(jsast::member(jsast::id("Math"), method), args))
        };
        let binary = |this: &mut Self, op: BinOp| -> Res<Expr> {
            Ok(jsast::binary(op, this.arg(0)?, this.arg(1)?))
        };
        let value = match base {
            "sqrt" => math(self, "sqrt", 1)?,
            "sin" => math(self, "sin", 1)?,
            "cos" => math(self, "cos", 1)?,
            "exp" => math(self, "exp", 1)?,
            "log" => math(self, "log", 1)?,
            "log2" => math(self, "log2", 1)?,
            "log10" => math(self, "log10", 1)?,
            "floor" => math(self, "floor", 1)?,
            "ceil" => math(self, "ceil", 1)?,
            "trunc" => math(self, "trunc", 1)?,
            "fabs" => math(self, "abs", 1)?,
            "pow" | "powi" => math(self, "pow", 2)?,
            "exp2" => jsast::call(
                jsast::member(jsast::id("Math"), "pow"),
                vec![jsast::num(2), self.arg(0)?],
            ),
            "minimum" => math(self, "min", 2)?,
            "maximum" => math(self, "max", 2)?,
            "minimum_number_nsz_" | "maximum_number_nsz_" => {
                let (x, y) = (self.arg(0)?, self.arg(1)?);
                let take_y = if base.starts_with("minimum") {
                    jsast::binary(BinOp::Le, y.clone(), x.clone())
                } else {
                    jsast::binary(BinOp::Ge, y.clone(), x.clone())
                };
                let x_is_nan = jsast::binary(BinOp::StrictNe, x.clone(), x.clone());
                jsast::cond(jsast::binary(BinOp::Or, x_is_nan, take_y), y, x)
            }
            // Rust rounds a tie away from zero; `Math.round` rounds it toward positive infinity.
            "round" => {
                let arg0 = self.arg(0)?;
                let x = self.temp(arg0);
                let round = |value: Expr| {
                    jsast::call(jsast::member(jsast::id("Math"), "round"), vec![value])
                };
                jsast::cond(
                    jsast::binary(BinOp::Lt, x.clone(), jsast::num(0)),
                    jsast::neg(round(jsast::neg(x.clone()))),
                    round(x),
                )
            }
            "round_ties_even_" => return self.round_ties_even().map(Some),
            "copysign" => {
                let (x, y) = (self.arg(0)?, self.arg(1)?);
                let magnitude = jsast::call(jsast::member(jsast::id("Math"), "abs"), vec![x]);
                let negative = jsast::binary(
                    BinOp::Or,
                    jsast::binary(BinOp::Lt, y.clone(), jsast::num(0)),
                    jsast::call(
                        jsast::member(jsast::id("Object"), "is"),
                        vec![y, jsast::num(-0.0)],
                    ),
                );
                jsast::cond(negative, jsast::neg(magnitude.clone()), magnitude)
            }
            "fma" | "fmuladd" => jsast::binary(
                BinOp::Add,
                jsast::binary(BinOp::Mul, self.arg(0)?, self.arg(1)?),
                self.arg(2)?,
            ),
            "fadd_fast" | "fadd_algebraic" => binary(self, BinOp::Add)?,
            "fsub_fast" | "fsub_algebraic" => binary(self, BinOp::Sub)?,
            "fmul_fast" | "fmul_algebraic" => binary(self, BinOp::Mul)?,
            "fdiv_fast" | "fdiv_algebraic" => binary(self, BinOp::Div)?,
            "frem_fast" | "frem_algebraic" => binary(self, BinOp::Rem)?,
            _ => return Ok(None),
        };
        let exact = matches!(
            base,
            "floor"
                | "ceil"
                | "trunc"
                | "round"
                | "fabs"
                | "copysign"
                | "minimum"
                | "maximum"
                | "minimum_number_nsz_"
                | "maximum_number_nsz_"
        );
        Ok(Some(Outcome::Value(if exact {
            value
        } else {
            self.round_to_f32(value)?
        })))
    }

    /// `float_to_int_unchecked`: the truncation toward zero, at the destination's width.
    fn float_to_int(&mut self) -> Res<Outcome> {
        let table = self.cx.table;
        let to_ty = self.ret_ty()?;
        let Some((signed, bits)) = table.int_info(to_ty) else {
            return Ok(self.unsupported(
                "`float_to_int_unchecked` to a non-integer is not supported by rustc_codegen_js"
                    .to_owned(),
            ));
        };
        let truncated = jsast::call(
            jsast::member(jsast::id("Math"), "trunc"),
            vec![self.arg(0)?],
        );
        if let Some(signed) = super::i64_pair::i64_signedness(table, to_ty) {
            return Ok(Outcome::Pair(super::i64_pair::float_to_i64_pair(
                self.cx,
                &mut self.prelude,
                signed,
                truncated,
            )));
        }
        let repr = table.int_repr(to_ty);
        let value = match repr {
            IntRepr::BigInt => jsast::to_bigint(truncated),
            IntRepr::Number => truncated,
        };
        Ok(Outcome::Value(value::mask(repr, signed, bits, value)))
    }

    /// `round_ties_even`, the rounding a hardware `rint` does in the default mode.
    fn round_ties_even(&mut self) -> Res<Outcome> {
        let arg0 = self.arg(0)?;
        let x = self.temp(arg0);
        let floor = self.temp(jsast::call(
            jsast::member(jsast::id("Math"), "floor"),
            vec![x.clone()],
        ));
        let fraction = jsast::binary(BinOp::Sub, x, floor.clone());
        let up = jsast::binary(BinOp::Add, floor.clone(), jsast::num(1));
        let tie = jsast::cond(
            jsast::binary(
                BinOp::StrictEq,
                jsast::binary(BinOp::Rem, floor.clone(), jsast::num(2)),
                jsast::num(0),
            ),
            floor.clone(),
            up.clone(),
        );
        let value = jsast::cond(
            jsast::binary(BinOp::Lt, fraction.clone(), jsast::num(0.5)),
            floor,
            jsast::cond(jsast::binary(BinOp::Gt, fraction, jsast::num(0.5)), up, tie),
        );
        Ok(Outcome::Value(self.round_to_f32(value)?))
    }

    /// Rounds to `f32` precision when that is what the result holds.
    fn round_to_f32(&self, value: Expr) -> Res<Expr> {
        let Some(result) = self.result_ty else {
            return Ok(value);
        };
        Ok(match value::float_bits(self.cx.table, result) {
            Some(32) => jsast::fround(value),
            _ => value,
        })
    }

    // -----------------------------------------------------------------------------------------
    // Pointers and slices
    // -----------------------------------------------------------------------------------------

    fn pointer(&mut self, name: &str) -> Res<Option<Outcome>> {
        Ok(Some(match name {
            "ptr_metadata" => {
                let arg_ty = self.arg_ty(0)?;
                let arg = self.arg(0)?;
                Outcome::Value(self.cx.ptr_metadata(arg_ty, arg)?)
            }
            "read_via_copy" | "volatile_load" | "unaligned_volatile_load" => {
                Outcome::Value(self.read_via_copy()?)
            }
            "write_via_move"
            | "volatile_store"
            | "unaligned_volatile_store"
            | "nontemporal_store" => {
                let pointee = self.type_at(0)?;
                let pointer = self.arg(0)?;
                let value = self.arg(1)?;
                // `MaybeUninit<Indirect>` has `is_indirect == false` (`crosses_transparent_union`),
                // so a raw store into a heap slot (such as `rcgjs_box_new::<MaybeUninit<T>>`)
                // would otherwise bypass `__rt._put` and omit `_boxes` registration for an
                // initialized indirect payload. Route slot stores through the peeled indirect
                // type while avoiding `unwrap_rt_box` in-place overwrites on uninit values.
                let is_rt_box = matches!(
                    &pointer,
                    Expr::Call(callee, _)
                        if matches!(
                            callee.as_ref(),
                            Expr::Member(obj, name)
                                if name == "box"
                                    && matches!(obj.as_ref(), Expr::Ident(id) if id == "__rt")
                        )
                );
                let store_ty = if !is_rt_box
                    && self.cx.table.crosses_transparent_union(pointee)
                    && self.cx.table.is_indirect(self.cx.table.peeled(pointee))
                {
                    self.cx.table.peeled(pointee)
                } else {
                    pointee
                };
                Outcome::Done(self.cx.deref_write(store_ty, pointer, value)?)
            }
            "typed_swap_nonoverlapping" => self.typed_swap()?,
            "aggregate_raw_ptr" => self.aggregate_raw_ptr()?,
            "slice_get_unchecked" => self.slice_get_unchecked()?,
            "transmute" | "transmute_unchecked" => {
                let (from_ty, ret_ty, arg) = (self.arg_ty(0)?, self.ret_ty()?, self.arg(0)?);
                if self.cx.table.peeled(from_ty) == self.cx.table.peeled(ret_ty)
                    && value::pointee_of(self.cx.table, from_ty).is_none()
                    && value::pointee_of(self.cx.table, ret_ty).is_none()
                {
                    Outcome::Value(arg)
                } else if let Some(converted) =
                    self.cx.try_transmute_byte_struct_ptr(from_ty, ret_ty, &arg)
                {
                    Outcome::Value(converted)
                } else {
                    Outcome::Value(self.cx.transmute(from_ty, ret_ty, arg)?)
                }
            }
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
            "copy" | "copy_nonoverlapping" => self.copy(name, name == "copy", false)?,
            "volatile_copy_memory" | "volatile_copy_nonoverlapping_memory" => {
                self.copy(name, name == "volatile_copy_memory", true)?
            }
            "write_bytes" | "volatile_set_memory" => match self.pointee_of(0)? {
                None => self.not_a_pointer(name),
                Some(pointee) => {
                    let (dst, byte, count) = (self.arg(0)?, self.arg(1)?, self.arg(2)?);
                    Outcome::Done(self.write_bytes(pointee, dst, byte, count))
                }
            },
            "compare_bytes" => self.compare_bytes()?,
            "raw_eq" => self.raw_eq()?,
            "ptr_mask" => self.unsupported(
                "`ptr_mask` is not supported by rustc_codegen_js: masking the bits of a pointer \
                 has no meaning in a model where a pointer is a buffer and a key rather than an \
                 address"
                    .to_owned(),
            ),
            _ => return Ok(None),
        }))
    }

    /// `read_via_copy(p)`: a **copy** of the pointee that shares nothing with it.
    fn read_via_copy(&mut self) -> Res<Expr> {
        let pointee = self.type_at(0)?;
        let is_direct = self
            .args
            .first()
            .is_some_and(|v| self.cx.is_direct_ref_copy_cast(*v));
        let ptr = self.arg(0)?;
        let read = if is_direct {
            ptr
        } else {
            self.cx.deref_read(pointee, ptr)
        };
        Ok(if self.cx.table.needs_clone(pointee) {
            value::clone_expr_with(
                self.cx.table,
                self.cx.interns,
                pointee,
                read,
                self.cx.nested_clone,
            )
        } else {
            read
        })
    }

    /// `typed_swap_nonoverlapping(x, y)`: exchange the two pointees.
    fn typed_swap(&mut self) -> Res<Outcome> {
        let pointee = self.type_at(0)?;
        let x_direct = self
            .args
            .first()
            .is_some_and(|v| self.cx.is_direct_ref_copy_cast(*v));
        let y_direct = self
            .args
            .get(1)
            .is_some_and(|v| self.cx.is_direct_ref_copy_cast(*v));
        let (mut x, mut y) = (self.arg(0)?, self.arg(1)?);
        if x_direct && !matches!(x, Expr::Ident(_)) {
            x = self.temp(x);
        }
        if y_direct && !matches!(y, Expr::Ident(_)) {
            y = self.temp(y);
        }
        let read = if x_direct {
            x.clone()
        } else {
            self.cx.deref_read(pointee, x.clone())
        };
        let copy = if self.cx.table.needs_clone(pointee) {
            value::clone_expr_with(
                self.cx.table,
                self.cx.interns,
                pointee,
                read,
                self.cx.nested_clone,
            )
        } else {
            read
        };
        let saved = self.temp(copy);
        let y_val = if y_direct {
            y.clone()
        } else {
            self.cx.deref_read(pointee, y.clone())
        };
        let mut statements = if x_direct {
            self.cx.write_indirect(pointee, x, y_val)?
        } else {
            self.cx.deref_write(pointee, x, y_val)?
        };
        statements.extend(if y_direct {
            self.cx.write_indirect(pointee, y, saved)?
        } else {
            self.cx.deref_write(pointee, y, saved)?
        });
        Ok(Outcome::Done(statements))
    }

    /// `copy` and `copy_nonoverlapping`, and their volatile spellings.
    fn copy(&mut self, name: &str, overlapping: bool, volatile: bool) -> Res<Outcome> {
        let (source, target) = if volatile { (1, 0) } else { (0, 1) };
        let Some(pointee) = self.pointee_of(source)? else {
            return Ok(self.not_a_pointer(name));
        };
        if !volatile
            && self.cx.bstr_enabled()
            && value::is_u8(self.cx.table, pointee)
            && self
                .args
                .get(source)
                .is_some_and(|v| self.cx.byte_view(*v).is_some())
        {
            let src_val = self.args[source];
            let bv = self.cx.byte_view(src_val).unwrap();
            let base = self.cx.byte_view_base_expr(bv, src_val)?;
            let off = self.cx.byte_view_off_expr(src_val)?;
            let dst = self.arg(target)?;
            let count = self.arg(2)?;
            return Ok(Outcome::Done(vec![jsast::expr_stmt(jsast::rt_call(
                "bstr_copy_to",
                vec![base, off, dst, count],
            ))]));
        }
        let count_is_one = self.args.get(2).is_some_and(|v| {
            self.cx.def_of(*v).is_some_and(|op| {
                matches!(
                    op.kind,
                    OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar { bits: 1, .. })
                )
            })
        });
        if !volatile
            && count_is_one
            && self
                .args
                .get(source)
                .is_some_and(|v| self.cx.is_direct_ref_copy_cast(*v))
        {
            let src_ref = self.arg(source)?;
            let dst = self.arg(target)?;
            return Ok(Outcome::Done(
                self.cx.ptr_copy_one_from_ref(pointee, dst, src_ref)?,
            ));
        }
        let (dst, src) = (self.arg(target)?, self.arg(source)?);
        if !volatile
            && !overlapping
            && !count_is_one
            && self.can_inline_ta_copy_nonoverlapping(source, target, pointee)
        {
            return self.inline_ta_copy_nonoverlapping(dst, src);
        }
        let count = self.arg(2)?;
        Ok(Outcome::Done(self.cx.ptr_copy(
            pointee,
            dst,
            src,
            count,
            overlapping,
            count_is_one,
        )))
    }

    /// Whether a non-overlapping, non-volatile `copy_nonoverlapping` on numeric scalar `pointee`
    /// can emit an inline Tier-A same-type `TypedArray` fast path (avoiding `{ buf, off }` slot
    /// allocations and `$rt_copy_nonoverlapping` dispatch on small copies).
    fn can_inline_ta_copy_nonoverlapping(
        &self,
        source: usize,
        target: usize,
        pointee: TypeId,
    ) -> bool {
        let table = self.cx.table;
        let heap = self.cx.heap();
        if !(heap.typed_heap_enabled
            && !heap.non_rc_raw_alloc_reachable
            && !self.cx.byte_views.raw_byte_derefs
            && self.cx.byte_views.elide_scale_scalar)
        {
            return false;
        }
        if table.is_zst(pointee)
            || table.needs_clone(pointee)
            || !value::is_slot_pointee(table, pointee)
        {
            return false;
        }
        if table
            .get(pointee)
            .and_then(crate::lower::semantic_ops::typed_array_kind)
            .is_none()
        {
            return false;
        }
        let (Ok(src_ty), Ok(dst_ty)) = (self.arg_ty(source), self.arg_ty(target)) else {
            return false;
        };
        table.pointer_form(src_ty) == Some(rcgjs_object::jir::types::PointerForm::Slot)
            && table.pointer_form(dst_ty) == Some(rcgjs_object::jir::types::PointerForm::Slot)
    }

    fn inline_ta_copy_nonoverlapping(&mut self, dst: Expr, src: Expr) -> Res<Outcome> {
        let const_count = self.constant_u32(2);
        if const_count == Some(0) {
            return Ok(Outcome::Done(Vec::new()));
        }
        let count = self.arg(2)?;
        let is_zero = |e: &Expr| {
            matches!(e, Expr::Num(n) if *n == 0.0) || matches!(e, Expr::RawNum(s) if s == "0")
        };
        let is_atom = |e: &Expr| {
            matches!(
                e,
                Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_) | Expr::Bool(_)
            )
        };
        let mut body = Vec::new();
        let extract_slot =
            |cx: &mut JsCx<'_>, expr: Expr, body: &mut Vec<Stmt>| -> (Expr, Expr, Expr) {
                if let Some((b_raw, o_raw)) = unwrap_safe_slot(&expr) {
                    let b = if matches!(b_raw, Expr::Ident(_)) {
                        b_raw
                    } else {
                        let (bind, id) = cx.temp(b_raw);
                        body.push(bind);
                        id
                    };
                    let o = if is_atom(&o_raw) {
                        o_raw
                    } else {
                        let (bind, id) = cx.temp(o_raw);
                        body.push(bind);
                        id
                    };
                    let fallback = ptr::slot(b.clone(), o.clone());
                    (b, o, fallback)
                } else {
                    let slot = if matches!(expr, Expr::Ident(_)) {
                        expr
                    } else {
                        let (bind, id) = cx.temp(expr);
                        body.push(bind);
                        id
                    };
                    let (b_bind, b) = cx.temp(jsast::member(slot.clone(), ptr::BUF));
                    let (o_bind, o) = cx.temp(jsast::member(slot.clone(), ptr::OFF));
                    body.push(b_bind);
                    body.push(o_bind);
                    (b, o, slot)
                }
            };

        let (db, doff, dst_fallback) = extract_slot(self.cx, dst, &mut body);
        let (sb, soff, src_fallback) = extract_slot(self.cx, src, &mut body);
        let n = if is_atom(&count) {
            count
        } else {
            self.temp(count)
        };

        let build_loop = |cx: &mut JsCx<'_>| -> Vec<Stmt> {
            let (bind_i, idx) = cx.temp(jsast::num(0));
            let d_idx = if is_zero(&doff) {
                idx.clone()
            } else {
                jsast::binary(BinOp::Add, doff.clone(), idx.clone())
            };
            let s_idx = if is_zero(&soff) {
                idx.clone()
            } else {
                jsast::binary(BinOp::Add, soff.clone(), idx.clone())
            };
            vec![
                bind_i,
                jsast::while_(
                    jsast::binary(BinOp::Lt, idx.clone(), n.clone()),
                    vec![
                        jsast::assign_stmt(
                            jsast::index(db.clone(), d_idx),
                            jsast::index(sb.clone(), s_idx),
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            idx,
                            jsast::num(1),
                        )),
                    ],
                ),
            ]
        };

        let build_bulk_set = || -> Stmt {
            let end = if is_zero(&soff) {
                n.clone()
            } else {
                jsast::binary(BinOp::Add, soff.clone(), n.clone())
            };
            let sub = jsast::method_call(sb.clone(), "subarray", vec![soff.clone(), end]);
            let src_view = if is_zero(&soff) {
                jsast::cond(
                    jsast::binary(
                        BinOp::StrictEq,
                        n.clone(),
                        jsast::member(sb.clone(), "length"),
                    ),
                    sb.clone(),
                    sub,
                )
            } else {
                sub
            };
            jsast::expr_stmt(jsast::method_call(
                db.clone(),
                "set",
                vec![src_view, doff.clone()],
            ))
        };

        let is_view = |buf: Expr| jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![buf]);
        let same_ta = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::And, is_view(db.clone()), is_view(sb.clone())),
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(db.clone(), "constructor"),
                jsast::member(sb.clone(), "constructor"),
            ),
        );

        let fast_branch = match const_count {
            Some(c) if c <= 32 => build_loop(self.cx),
            Some(_) => vec![build_bulk_set()],
            None => vec![jsast::if_else(
                jsast::binary(BinOp::Le, n.clone(), jsast::num(32)),
                build_loop(self.cx),
                vec![build_bulk_set()],
            )],
        };
        let fallback_branch = vec![jsast::expr_stmt(jsast::rt_call(
            "copy_nonoverlapping",
            vec![dst_fallback, src_fallback, n.clone()],
        ))];
        body.push(jsast::if_else(same_ta, fast_branch, fallback_branch));

        if const_count.is_some() {
            Ok(Outcome::Done(body))
        } else {
            Ok(Outcome::Done(vec![jsast::if_(
                jsast::binary(BinOp::Gt, n, jsast::num(0)),
                body,
            )]))
        }
    }

    /// `compare_bytes(a, b, count)`: lexicographic byte comparison with a Tier-A `Uint8Array`
    /// inline fast path when raw byte views and non-Rc raw allocations are absent.
    fn compare_bytes(&mut self) -> Res<Outcome> {
        let a = self.arg(0)?;
        let b = self.arg(1)?;
        let n = self.arg(2)?;
        if self.constant_u32(2) == Some(0) {
            return Ok(Outcome::Value(jsast::num(0)));
        }
        let heap = self.cx.heap();
        if !(self.cx.opts.is_optimized()
            && heap.typed_heap_enabled
            && !heap.non_rc_raw_alloc_reachable
            && !self.cx.byte_views.raw_byte_derefs)
        {
            return Ok(Outcome::Value(jsast::rt_call(
                "compare_bytes",
                vec![a, b, n],
            )));
        }
        let a = if matches!(a, Expr::Ident(_)) {
            a
        } else {
            self.temp(a)
        };
        let b = if matches!(b, Expr::Ident(_)) {
            b
        } else {
            self.temp(b)
        };
        let n = if matches!(n, Expr::Ident(_) | Expr::Num(_) | Expr::RawNum(_)) {
            n
        } else {
            self.temp(n)
        };
        let res = self.temp(jsast::num(0));
        let fallback = vec![jsast::assign_stmt(
            res.clone(),
            jsast::rt_call("compare_bytes", vec![a.clone(), b.clone(), n.clone()]),
        )];
        let (bind_ab, ab) = self.cx.temp(jsast::member(a.clone(), ptr::BUF));
        let (bind_bb, bb) = self.cx.temp(jsast::member(b.clone(), ptr::BUF));
        let (bind_ao, ao) = self.cx.temp(jsast::member(a.clone(), ptr::OFF));
        let (bind_bo, bo) = self.cx.temp(jsast::member(b.clone(), ptr::OFF));
        let (bind_i, idx) = self.cx.temp(jsast::num(0));
        let (bind_d, d) = self.cx.temp(jsast::binary(
            BinOp::Sub,
            jsast::index(
                ab.clone(),
                jsast::binary(BinOp::Add, ao.clone(), idx.clone()),
            ),
            jsast::index(
                bb.clone(),
                jsast::binary(BinOp::Add, bo.clone(), idx.clone()),
            ),
        ));
        let loop_body = vec![
            bind_d,
            jsast::if_(
                jsast::binary(BinOp::StrictNe, d.clone(), jsast::num(0)),
                vec![jsast::assign_stmt(res.clone(), d), Stmt::Break(None)],
            ),
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                idx.clone(),
                jsast::num(1),
            )),
        ];
        let cmp_loop = jsast::if_(
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictNe, ab.clone(), bb.clone()),
                jsast::binary(BinOp::StrictNe, ao.clone(), bo.clone()),
            ),
            vec![
                bind_i,
                jsast::while_(jsast::binary(BinOp::Lt, idx, n.clone()), loop_body),
            ],
        );
        let is_u8 = |buf: Expr| {
            jsast::binary(
                BinOp::And,
                jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![buf.clone()]),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(buf, "constructor"),
                    jsast::id("Uint8Array"),
                ),
            )
        };
        let bounds_ok = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::Ge, ao.clone(), jsast::num(0)),
                jsast::binary(BinOp::Ge, bo.clone(), jsast::num(0)),
            ),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::Le,
                    jsast::binary(BinOp::Add, ao, n.clone()),
                    jsast::member(ab.clone(), "length"),
                ),
                jsast::binary(
                    BinOp::Le,
                    jsast::binary(BinOp::Add, bo, n.clone()),
                    jsast::member(bb.clone(), "length"),
                ),
            ),
        );
        let fast_u8 = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::And, is_u8(ab), is_u8(bb)),
            bounds_ok,
        );
        let inner = vec![
            bind_ab,
            bind_bb,
            bind_ao,
            bind_bo,
            jsast::if_else(fast_u8, vec![cmp_loop], fallback.clone()),
        ];
        let ptrs_ok = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::And, a.clone(), b.clone()),
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(a, ptr::SCALE),
                    jsast::undefined(),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(b, ptr::SCALE),
                    jsast::undefined(),
                ),
            ),
        );
        let check = jsast::if_else(ptrs_ok, inner, fallback);
        self.prelude.push(jsast::if_(
            jsast::binary(BinOp::StrictNe, n, jsast::num(0)),
            vec![check],
        ));
        Ok(Outcome::Value(res))
    }

    /// `write_bytes` (`ptr.rs::write_bytes`).
    fn write_bytes(&mut self, pointee: TypeId, dst: Expr, byte: Expr, count: Expr) -> Vec<Stmt> {
        let table = self.cx.table;
        if table.is_zst(pointee) {
            return Vec::new();
        }
        let peeled = table.peeled(pointee);
        let one_byte = value::size_of(table, peeled) == Some(1)
            && (table.int_info(peeled).is_some() || value::is_bool(table, peeled));
        let args = if one_byte {
            let value = if value::is_bool(table, peeled) {
                jsast::not(jsast::not(byte))
            } else {
                match table.int_info(peeled) {
                    Some((true, bits)) => value::mask(table.int_repr(peeled), true, bits, byte),
                    _ => byte,
                }
            };
            vec![dst, value, count]
        } else {
            let Some(zero) =
                value::zero_value_for_heap_plan(table, self.cx.interns, peeled, self.cx.heap())
            else {
                return vec![jsast::expr_stmt(self.cx.zombie(
                    "`write_bytes` is not supported by rustc_codegen_js for this pointee: a byte \
                     pattern names a value only for a one byte pointee, and zero for a scalar one"
                        .to_owned(),
                ))];
            };
            vec![dst, byte, count, zero]
        };
        vec![jsast::expr_stmt(jsast::rt_call("write_bytes", args))]
    }

    /// `raw_eq(a, b)`: whether the two pointees have the same bytes.
    fn raw_eq(&mut self) -> Res<Outcome> {
        let table = self.cx.table;
        let pointee = self.type_at(0)?;
        if table.is_zst(pointee) {
            return Ok(Outcome::Value(jsast::boolean(true)));
        }
        // A reference to an array is the array itself, and `every` names each element once.
        if let Some(TypeKind::Array { element, .. }) = value::kind(table, table.peeled(pointee)) {
            if value::compares_by_value(table, *element) {
                let arg1 = self.arg(1)?;
                let rhs = self.temp(arg1);
                let same = jsast::binary(
                    BinOp::StrictEq,
                    jsast::id(RAW_EQ_ELEMENT),
                    jsast::index(rhs, jsast::id(RAW_EQ_INDEX)),
                );
                return Ok(Outcome::Value(jsast::method_call(
                    self.arg(0)?,
                    "every",
                    vec![jsast::arrow(
                        vec![RAW_EQ_ELEMENT.to_owned(), RAW_EQ_INDEX.to_owned()],
                        same,
                    )],
                )));
            }
        }
        if value::compares_by_value(table, pointee) {
            let (a0, a1) = (self.arg(0)?, self.arg(1)?);
            let lhs = self.temp(a0);
            let rhs = self.temp(a1);
            return Ok(Outcome::Value(jsast::binary(
                BinOp::StrictEq,
                ptr::slot_element(lhs),
                ptr::slot_element(rhs),
            )));
        }
        if let Some(node) = super::pod_codec::classify_pod(
            table,
            self.cx.interns,
            pointee,
            super::pod_codec::PodPolicy {
                allow_thin_ptr: true,
                for_unpack: false,
            },
        ) {
            let (lhs_val, rhs_val) = if value::is_slot(table, self.arg_ty(0)?) {
                let (a0, a1) = (self.arg(0)?, self.arg(1)?);
                let lhs = self.temp(a0);
                let rhs = self.temp(a1);
                (ptr::slot_element(lhs), ptr::slot_element(rhs))
            } else {
                let (a0, a1) = (self.arg(0)?, self.arg(1)?);
                let lhs = self.temp(a0);
                let rhs = self.temp(a1);
                (lhs, rhs)
            };
            return Ok(Outcome::Value(super::pod_codec::emit_pod_raw_eq(
                self.cx, &node, lhs_val, rhs_val,
            )));
        }
        Ok(self.unsupported(
            "`raw_eq` is not supported by rustc_codegen_js for this pointee: the bytes of a \
             value are not observable in a model where a value is a JavaScript object"
                .to_owned(),
        ))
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
            return Ok(Outcome::Value(jsast::rt_call(
                "dyn_from_raw",
                vec![self.arg(0)?, self.arg(1)?],
            )));
        }
        let fat_str = self.cx.is_fat_str_ptr(pointer_ty);
        let data_ty = self.arg_ty(0)?;
        let data = self.arg(0)?;
        let meta = self.arg(1)?;
        Ok(Outcome::Value(self.cx.build_fat(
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
    fn atomic(&mut self, name: &str) -> Res<Option<Outcome>> {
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

    // -----------------------------------------------------------------------------------------
    // Plumbing
    // -----------------------------------------------------------------------------------------

    /// One argument.
    fn arg(&mut self, index: usize) -> Res<Expr> {
        if let Some(value) = self.captured.as_ref().and_then(|args| args.get(index)) {
            return Ok(value.clone());
        }
        match self.args.get(index) {
            Some(arg) => self.cx.expr_of(*arg),
            None => Ok(self.cx.zombie(format!(
                "an intrinsic was called with {} arguments, but needs at least {}",
                self.args.len(),
                index + 1
            ))),
        }
    }

    /// The `u32` an argument holds when it is a constant. The plan names every operand of a
    /// materializing intrinsic, a constant included (`fuse.rs`), so the value is read off the
    /// operand's own definition rather than off its spelling.
    fn constant_u32(&self, index: usize) -> Option<u32> {
        let mut cur = *self.args.get(index)?;
        for _ in 0..8 {
            let op = self.cx.def_of(cur)?;
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, bytes: 4 }) => {
                    return u32::try_from(*bits).ok();
                }
                OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                _ => return None,
            }
        }
        None
    }

    /// The type of one argument.
    fn arg_ty(&self, index: usize) -> Res<TypeId> {
        match self.args.get(index) {
            Some(arg) => self.cx.ty_of(*arg),
            None => Err(decline(
                OpClass::Intrinsic,
                "an intrinsic read the type of an argument it was not given",
            )),
        }
    }

    /// One of the intrinsic's generic type arguments.
    fn type_at(&self, index: usize) -> Res<TypeId> {
        self.types.get(index).copied().ok_or_else(|| {
            decline(
                OpClass::Intrinsic,
                "an intrinsic read a type argument it was not instantiated with",
            )
        })
    }

    /// The type the result is bound at.
    fn ret_ty(&self) -> Res<TypeId> {
        self.result_ty.ok_or_else(|| {
            decline(
                OpClass::Intrinsic,
                "an intrinsic whose lowering needs its result type has no result",
            )
        })
    }

    /// The pointee of an argument that is a pointer.
    fn pointee_of(&self, index: usize) -> Res<Option<TypeId>> {
        Ok(value::pointee_of(self.cx.table, self.arg_ty(index)?))
    }

    fn not_a_pointer(&mut self, name: &str) -> Outcome {
        self.unsupported(format!(
            "`{name}` was called on a value that is not a pointer"
        ))
    }

    /// Evaluates `value` into a hoisted temporary, and returns the expression that reads it.
    fn temp(&mut self, value: Expr) -> Expr {
        let (statement, name) = self.cx.temp(value);
        self.prelude.push(statement);
        name
    }

    /// A `usize` literal, in whichever representation `usize` has on this target.
    fn usize_literal(&self, value: u64) -> Res<Expr> {
        let ty = self.ret_ty()?;
        Ok(value::int_literal(self.cx.table, ty, u128::from(value))
            .unwrap_or_else(|| jsast::num(value as f64)))
    }

    /// Records an intrinsic this backend cannot lower, exactly as v1 does: the zombie stands in
    /// for the value, so the call site is still a complete lowering.
    fn unsupported(&mut self, message: String) -> Outcome {
        Outcome::Value(self.cx.zombie(message))
    }
}

/// Extracts `(buf, off)` from a plain `{ buf, off }` slot literal (or a zero-offset guard
/// `c === 0 ? { buf, off: num } : { buf, off: ... }` whose `then` arm is already a numeric slot
/// literal, safe to evaluate even when `count === 0`).
fn unwrap_safe_slot(expr: &Expr) -> Option<(Expr, Expr)> {
    let fields = match expr {
        Expr::Object(fields) => fields,
        Expr::Cond(cond, then_expr, else_expr)
            if matches!(
                cond.as_ref(),
                Expr::Binary(BinOp::StrictEq, _, zero) if **zero == jsast::num(0)
            ) =>
        {
            let Expr::Object(then_fields) = then_expr.as_ref() else {
                return None;
            };
            if then_fields.len() != 2
                || !then_fields
                    .iter()
                    .any(|(k, v)| k == ptr::OFF && matches!(v, Expr::Num(_) | Expr::RawNum(_)))
            {
                return None;
            }
            match else_expr.as_ref() {
                Expr::Object(else_fields) => else_fields,
                _ => return None,
            }
        }
        _ => return None,
    };
    if fields.len() != 2 {
        return None;
    }
    let buf = fields
        .iter()
        .find(|(k, _)| k == ptr::BUF)
        .map(|(_, v)| v.clone())?;
    let off = fields
        .iter()
        .find(|(k, _)| k == ptr::OFF)
        .map(|(_, v)| v.clone())?;
    Some((buf, off))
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
                    bits: 8,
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
pub(super) fn try_lower_unscale_scalar_read_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    pointee: TypeId,
    ptr_val: ValueId,
) -> Res<Option<(Expr, Expr)>> {
    if !cx.opts.is_optimized() || !cx.is_i64_ty(pointee) || cx.is_direct_ref_copy_cast(ptr_val) {
        return Ok(None);
    }
    let Some((_signed, 64)) = super::ptr::scalar_int_le_spec(cx.table, pointee) else {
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
    let (_, buf_id) = cx.temp(jsast::undefined());
    let (_, off_id) = cx.temp(jsast::undefined());
    let guard = super::ptr::flat_byte_buf_guard(cx, &p, &buf_id, &off_id, 8, from_signed);
    let (_, res_lo) = cx.temp(jsast::undefined());
    let (_, res_hi) = cx.temp(jsast::undefined());
    let (fast_lo, fast_hi) = super::ptr::le_byte_load_64_pair(&buf_id, &off_id, true);
    let fast = vec![
        jsast::assign_stmt(res_lo.clone(), fast_lo),
        jsast::assign_stmt(res_hi.clone(), fast_hi),
    ];
    let (bu, u_id) = cx.temp(fb_ptr);
    let (bf, fb_val) = cx.temp(ptr::slot_element(u_id));
    let (slow_lo, slow_hi) = super::i64_pair::unpack_bigint_exprs(fb_val);
    let slow = vec![
        bu,
        bf,
        jsast::assign_stmt(res_lo.clone(), slow_lo),
        jsast::assign_stmt(res_hi.clone(), slow_hi),
    ];
    stmts.push(jsast::if_else(guard, fast, slow));
    Ok(Some((res_lo, res_hi)))
}

/// Lowers single-access `read_via_copy` / `write_via_move` (and volatile/unaligned siblings)
/// through an inline byte-to-scalar `unscale_scalar` cast directly to guarded bitwise LE byte
/// loads/stores (returning `(lo, hi)` `Lowered::Pair` for 64-bit reads and reading `(lo, hi)`
/// directly via `pair_of` for 64-bit writes — never Float64, and avoiding `BigInt` + Proxy
/// overhead on `hashbrown`, `memchr`, `serde_json`, and `regex`).
fn try_lower_unscale_scalar_access(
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
    let Some((signed, bits)) = super::ptr::scalar_int_le_spec(cx.table, pointee) else {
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
        let (_, buf_id) = cx.temp(jsast::undefined());
        let (_, off_id) = cx.temp(jsast::undefined());
        let guard = super::ptr::flat_byte_buf_guard(cx, &p, &buf_id, &off_id, width, from_signed);
        let (_, res) = cx.temp(jsast::undefined());
        let fast_val = match bits {
            16 | 32 => {
                super::ptr::le_byte_load_32(&buf_id, &off_id, 0, bits, signed, true, int32_only)
            }
            64 => {
                let (lo, hi) = super::ptr::le_byte_load_64_pair(&buf_id, &off_id, true);
                super::i64_pair::pack_bigint(signed, lo, hi)
            }
            _ => unreachable!(),
        };
        let (bu, u_id) = cx.temp(fb_ptr);
        let fast = vec![jsast::assign_stmt(res.clone(), fast_val)];
        let slow = vec![bu, jsast::assign_stmt(res.clone(), ptr::slot_element(u_id))];
        stmts.push(jsast::if_else(guard, fast, slow));
        return Ok(Some(Lowered::Value(stmts, res)));
    }

    // Write path (`write_via_move` / `volatile_store` / `unaligned_volatile_store` / `nontemporal_store`).
    let Some(&val_arg) = args.get(1) else {
        return Ok(None);
    };
    let (_, buf_id) = cx.temp(jsast::undefined());
    let (_, off_id) = cx.temp(jsast::undefined());
    let guard = super::ptr::flat_byte_buf_guard(cx, &p, &buf_id, &off_id, width, from_signed);
    if bits == 64 && cx.is_i64_value(val_arg) {
        let (lo_raw, hi_raw) = cx.pair_of(val_arg)?;
        let lo = super::i64_pair::materialize(cx, &mut stmts, lo_raw);
        let hi = super::i64_pair::materialize(cx, &mut stmts, hi_raw);
        let fast =
            super::ptr::le_byte_store_stmts(&buf_id, &off_id, &lo, Some(&hi), 8, from_signed);
        let (bu, u_id) = cx.temp(fb_ptr);
        let slow = vec![
            bu,
            jsast::assign_stmt(
                ptr::slot_element(u_id),
                super::i64_pair::pack_bigint(signed, lo, hi),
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
        let (lo_e, hi_e) = super::i64_pair::unpack_bigint_exprs(v.clone());
        let (bl, lo_id) = cx.temp(lo_e);
        let (bh, hi_id) = cx.temp(hi_e);
        let mut body = vec![bl, bh];
        body.extend(super::ptr::le_byte_store_stmts(
            &buf_id,
            &off_id,
            &lo_id,
            Some(&hi_id),
            8,
            from_signed,
        ));
        body
    } else {
        super::ptr::le_byte_store_stmts(&buf_id, &off_id, &v, None, width, from_signed)
    };
    let (bu, u_id) = cx.temp(fb_ptr);
    let slow = vec![bu, jsast::assign_stmt(ptr::slot_element(u_id), v)];
    stmts.push(jsast::if_else(guard, fast, slow));
    Ok(Some(Lowered::Done(stmts)))
}

/// Resolves `v` through trivial `Copy`/`Move` chains to an integer constant `1..=8`.
fn small_const_copy_count(cx: &JsCx<'_>, mut v: ValueId) -> Option<u64> {
    let mut seen = std::collections::BTreeSet::new();
    while seen.insert(v) {
        let op = cx.def_of(v)?;
        match op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = inner,
            OpKind::Const(ConstTree::Scalar { bits, .. }) if (1..=8).contains(&bits) => {
                return Some(bits as u64);
            }
            _ => return None,
        }
    }
    None
}

fn byte_ptr_signedness(cx: &JsCx<'_>, ty: TypeId) -> Option<bool> {
    let p = value::pointee_of(cx.table, ty)?;
    match value::kind(cx.table, cx.table.peeled(p)) {
        Some(TypeKind::Integer { signed, bits: 8 }) => Some(*signed),
        _ => None,
    }
}

/// Walks `v` backwards through `Copy`/`Move` and same-sign byte-pointer casts looking for `target`.
fn traces_to_byte_cast(cx: &JsCx<'_>, mut v: ValueId, target: ValueId) -> bool {
    let mut seen = std::collections::BTreeSet::new();
    while seen.insert(v) {
        if v == target {
            return true;
        }
        let Some(op) = cx.def_of(v) else {
            return false;
        };
        match op.kind {
            OpKind::Copy(inner) | OpKind::Move(inner) => v = inner,
            OpKind::Cast {
                v: inner, from, to, ..
            } if byte_ptr_signedness(cx, from).is_some()
                && byte_ptr_signedness(cx, from) == byte_ptr_signedness(cx, to) =>
            {
                v = inner;
            }
            _ => return false,
        }
    }
    false
}

/// Lowers verified `LocalScalarByteCopy` `copy_nonoverlapping(src, dst, count)` sites inline to
/// direct little-endian bitwise loads/stores on the byte buffer, avoiding `__rt.scale_scalar` and
/// `__rt.copy_nonoverlapping`.
fn try_lower_local_scalar_byte_copy(
    cx: &mut JsCx<'_>,
    src_val: ValueId,
    dst_val: ValueId,
    count_val: ValueId,
) -> Res<Option<Vec<Stmt>>> {
    let Some(count) = small_const_copy_count(cx, count_val) else {
        return Ok(None);
    };
    let (Ok(src_ty), Ok(dst_ty)) = (cx.ty_of(src_val), cx.ty_of(dst_val)) else {
        return Ok(None);
    };
    let (Some(src_signed), Some(dst_signed)) = (
        byte_ptr_signedness(cx, src_ty),
        byte_ptr_signedness(cx, dst_ty),
    ) else {
        return Ok(None);
    };

    let copies = crate::analysis::byte_views::find_local_scalar_byte_copies(cx.func, cx.interns);
    if copies.is_empty() {
        return Ok(None);
    }

    let matched = copies.into_iter().find_map(|copy| {
        if copy.copy_count != count {
            return None;
        }
        match copy.kind {
            crate::analysis::byte_views::LocalScalarByteCopyKind::LoadFromBytes
                if traces_to_byte_cast(cx, dst_val, copy.cast_val) =>
            {
                Some((copy, src_val, src_signed))
            }
            crate::analysis::byte_views::LocalScalarByteCopyKind::StoreToBytes
                if traces_to_byte_cast(cx, src_val, copy.cast_val) =>
            {
                Some((copy, dst_val, dst_signed))
            }
            _ => None,
        }
    });
    let Some((copy, other_val, other_signed)) = matched else {
        return Ok(None);
    };

    let other_expr = cx.expr_of(other_val)?;
    let cell_expr = cx.cell_expr(copy.cell)?;
    let mut stmts = Vec::new();

    if cx.byte_views.raw_byte_derefs {
        return lower_local_scalar_byte_copy_guarded(cx, copy, other_expr, cell_expr, other_signed);
    }

    // Fast `!raw_byte_derefs` path: `other_expr` is guaranteed to be a flat byte slot `{ $b, $o }`.
    let candidate = super::ptr::unwrap_offset_cond(other_expr);
    let (buf_raw, off_raw) = if let Some((b, o)) = unwrap_safe_slot(&candidate) {
        (b, o)
    } else if matches!(candidate, Expr::Ident(_)) {
        (ptr::slot_buf(candidate.clone()), ptr::slot_off(candidate))
    } else {
        let (bp, p) = cx.temp(candidate);
        stmts.push(bp);
        (ptr::slot_buf(p.clone()), ptr::slot_off(p))
    };
    let reuse = copy.copy_count > 1;
    let buf = if !reuse || matches!(buf_raw, Expr::Ident(_)) {
        buf_raw
    } else {
        let (bb, b) = cx.temp(buf_raw);
        stmts.push(bb);
        b
    };
    let off = if !reuse || matches!(off_raw, Expr::Ident(_) | Expr::Num(_)) {
        off_raw
    } else {
        let (bo, o) = cx.temp(off_raw);
        stmts.push(bo);
        o
    };

    match copy.kind {
        crate::analysis::byte_views::LocalScalarByteCopyKind::LoadFromBytes => {
            let loaded = match copy.bits {
                16 | 32 => super::ptr::le_byte_load_32(
                    &buf,
                    &off,
                    0,
                    copy.bits,
                    copy.signed,
                    other_signed,
                    false,
                ),
                64 => {
                    let (lo, hi) = super::ptr::le_byte_load_64_pair(&buf, &off, other_signed);
                    super::i64_pair::pack_bigint(copy.signed, lo, hi)
                }
                _ => return Ok(None),
            };
            stmts.push(jsast::assign_stmt(cell_expr, loaded));
        }
        crate::analysis::byte_views::LocalScalarByteCopyKind::StoreToBytes => {
            let (lo_id, hi_id) = if copy.bits == 64 {
                let (bv, v) = cx.temp(cell_expr);
                stmts.push(bv);
                let (lo_e, hi_e) = super::i64_pair::unpack_bigint_exprs(v);
                let (bl, l) = cx.temp(lo_e);
                stmts.push(bl);
                let h = if copy.copy_count > 4 {
                    let (bh, h) = cx.temp(hi_e);
                    stmts.push(bh);
                    Some(h)
                } else {
                    None
                };
                (l, h)
            } else if copy.copy_count > 1 {
                let (bv, v) = cx.temp(cell_expr);
                stmts.push(bv);
                (v, None)
            } else {
                (cell_expr, None)
            };
            stmts.extend(super::ptr::le_byte_store_stmts(
                &buf,
                &off,
                &lo_id,
                hi_id.as_ref(),
                copy.copy_count,
                other_signed,
            ));
        }
    }
    Ok(Some(stmts))
}

/// Guarded `raw_byte_derefs == true` lowering for a verified `LocalScalarByteCopy`, using the
/// inline bitwise LE fast path on flat byte buffers and falling back to `__rt.read_byte` /
/// `__rt.write_byte` on byte-view Proxies or scaled pointers.
fn lower_local_scalar_byte_copy_guarded(
    cx: &mut JsCx<'_>,
    copy: crate::analysis::byte_views::LocalScalarByteCopy,
    other_expr: Expr,
    cell_expr: Expr,
    other_signed: bool,
) -> Res<Option<Vec<Stmt>>> {
    let mut stmts = Vec::new();
    let p = if matches!(other_expr, Expr::Ident(_)) {
        other_expr
    } else {
        let (bind_p, id_p) = cx.temp(other_expr);
        stmts.push(bind_p);
        id_p
    };
    let (_, buf_id) = cx.temp(jsast::undefined());
    let (_, off_id) = cx.temp(jsast::undefined());
    let guard =
        super::ptr::flat_byte_buf_guard(cx, &p, &buf_id, &off_id, copy.copy_count, other_signed);
    let (fast_stmts, slow_stmts) = match copy.kind {
        crate::analysis::byte_views::LocalScalarByteCopyKind::LoadFromBytes => {
            let fast_val = match copy.bits {
                16 | 32 => super::ptr::le_byte_load_32(
                    &buf_id,
                    &off_id,
                    0,
                    copy.bits,
                    copy.signed,
                    true,
                    false,
                ),
                64 => {
                    let (lo, hi) = super::ptr::le_byte_load_64_pair(&buf_id, &off_id, true);
                    super::i64_pair::pack_bigint(copy.signed, lo, hi)
                }
                _ => return Ok(None),
            };
            let fast = vec![jsast::assign_stmt(cell_expr.clone(), fast_val)];
            let read_k = |k: u64| {
                let pk = if k == 0 {
                    p.clone()
                } else {
                    jsast::rt_call(
                        "offset",
                        vec![p.clone(), jsast::num(k as f64), jsast::num(1)],
                    )
                };
                jsast::rt_call("read_byte", vec![pk])
            };
            let combine_32 = |base: u64, bits: u32, signed: bool| match bits {
                16 => {
                    let raw = jsast::binary(
                        BinOp::BitOr,
                        read_k(base),
                        jsast::binary(BinOp::Shl, read_k(base + 1), jsast::num(8)),
                    );
                    if signed {
                        jsast::binary(
                            BinOp::Shr,
                            jsast::binary(BinOp::Shl, raw, jsast::num(16)),
                            jsast::num(16),
                        )
                    } else {
                        raw
                    }
                }
                32 => {
                    let lo16 = jsast::binary(
                        BinOp::BitOr,
                        read_k(base),
                        jsast::binary(BinOp::Shl, read_k(base + 1), jsast::num(8)),
                    );
                    let lo24 = jsast::binary(
                        BinOp::BitOr,
                        lo16,
                        jsast::binary(BinOp::Shl, read_k(base + 2), jsast::num(16)),
                    );
                    let raw = jsast::binary(
                        BinOp::BitOr,
                        lo24,
                        jsast::binary(BinOp::Shl, read_k(base + 3), jsast::num(24)),
                    );
                    if signed {
                        raw
                    } else {
                        jsast::u32_wrap(raw)
                    }
                }
                _ => unreachable!(),
            };
            let slow_val = match copy.bits {
                16 | 32 => combine_32(0, copy.bits, copy.signed),
                64 => {
                    let lo = combine_32(0, 32, true);
                    let hi = combine_32(4, 32, true);
                    super::i64_pair::pack_bigint(copy.signed, lo, hi)
                }
                _ => unreachable!(),
            };
            let slow = vec![jsast::assign_stmt(cell_expr, slow_val)];
            (fast, slow)
        }
        crate::analysis::byte_views::LocalScalarByteCopyKind::StoreToBytes => {
            let (bind_v, v_id) = cx.temp(cell_expr);
            stmts.push(bind_v);
            let (lo_id, hi_id) = if copy.bits == 64 {
                let (lo_e, hi_e) = super::i64_pair::unpack_bigint_exprs(v_id);
                let (bl, l) = cx.temp(lo_e);
                stmts.push(bl);
                let h = if copy.copy_count > 4 {
                    let (bh, h) = cx.temp(hi_e);
                    stmts.push(bh);
                    Some(h)
                } else {
                    None
                };
                (l, h)
            } else {
                (v_id, None)
            };
            let fast = super::ptr::le_byte_store_stmts(
                &buf_id,
                &off_id,
                &lo_id,
                hi_id.as_ref(),
                copy.copy_count,
                other_signed,
            );
            let mut slow = Vec::with_capacity(copy.copy_count as usize);
            for k in 0..copy.copy_count {
                let word = if k < 4 {
                    &lo_id
                } else {
                    hi_id.as_ref().expect("hi lane required for k >= 4")
                };
                let shift = (k % 4) * 8;
                let byte_val = if shift == 0 {
                    jsast::binary(BinOp::BitAnd, word.clone(), jsast::num(255))
                } else if shift == 24 {
                    jsast::binary(BinOp::UShr, word.clone(), jsast::num(24))
                } else {
                    jsast::binary(
                        BinOp::BitAnd,
                        jsast::binary(BinOp::UShr, word.clone(), jsast::num(shift as f64)),
                        jsast::num(255),
                    )
                };
                let pk = if k == 0 {
                    p.clone()
                } else {
                    jsast::rt_call(
                        "offset",
                        vec![p.clone(), jsast::num(k as f64), jsast::num(1)],
                    )
                };
                slow.push(jsast::expr_stmt(jsast::rt_call(
                    "write_byte",
                    vec![pk, byte_val],
                )));
            }
            (fast, slow)
        }
    };
    stmts.push(jsast::if_else(guard, fast_stmts, slow_stmts));
    Ok(Some(stmts))
}

/// Whether a type has no values at all, as far as this schema can tell.
fn is_uninhabited(cx: &JsCx<'_>, ty: TypeId) -> bool {
    value::is_uninhabited(cx.table, ty)
}

/// An integer type, reduced to what the arms above need to know about it.
#[derive(Clone, Copy)]
struct Int {
    repr: IntRepr,
    signed: bool,
    bits: u32,
}

impl Int {
    /// The same width, read as unsigned.
    fn unsigned(self) -> Int {
        Int {
            signed: false,
            ..self
        }
    }

    /// A literal in this representation.
    fn literal(self, value: i128) -> Expr {
        match self.repr {
            IntRepr::BigInt => jsast::bigint(value),
            IntRepr::Number => jsast::num(value as f64),
        }
    }

    /// The value's bit pattern, as a non-negative number.
    fn zero_extend(self, value: Expr) -> Expr {
        if !self.signed {
            return value;
        }
        value::mask(self.repr, false, self.bits, value)
    }

    /// `lhs * rhs`, exactly. A 32 bit product needs `Math.imul`.
    fn multiply(self, lhs: Expr, rhs: Expr) -> Expr {
        if self.repr == IntRepr::Number && self.bits == 32 {
            jsast::imul(lhs, rhs)
        } else {
            jsast::binary(BinOp::Mul, lhs, rhs)
        }
    }

    /// A right shift with this type's signedness.
    fn shift_right(self, value: Expr, amount: Expr) -> Expr {
        let op = if self.signed || self.repr == IntRepr::BigInt {
            BinOp::Shr
        } else {
            BinOp::UShr
        };
        jsast::binary(op, value, amount)
    }

    /// The smallest and largest values of the type.
    fn range(self) -> (Expr, Expr) {
        match (self.repr, self.signed, self.bits) {
            (IntRepr::BigInt, false, 128) => (jsast::bigint(0u32), jsast::bigint(u128::MAX)),
            (IntRepr::BigInt, true, 128) => (jsast::bigint(i128::MIN), jsast::bigint(i128::MAX)),
            (repr, signed, bits) => {
                let (min, max) = if signed {
                    let magnitude = 1i128 << (bits - 1);
                    (-magnitude, magnitude - 1)
                } else {
                    (0, ((1u128 << bits) - 1) as i128)
                };
                match repr {
                    IntRepr::BigInt => (jsast::bigint(min), jsast::bigint(max)),
                    IntRepr::Number => (jsast::num(min as f64), jsast::num(max as f64)),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use rcgjs_object::item::{Availability, ItemSummary, JsName, SemanticKey};
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::repr::{
        Carrier, Func, Op, OpKind, RBlock, RBlockId, RTerm, ValueDef, ValueId,
    };
    use rcgjs_object::jir::semantic::{
        AbiSignature, Body, BodyKind, BodySemantic, ConstTree, DefinitionId, ItemId, Signature,
    };
    use rcgjs_object::jir::types::{
        IntFacts, IntRepr, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind,
        TypeMeta,
    };
    use rcgjs_object::jir::ItemClass;
    use rcgjs_object::jsast;
    use rcgjs_object::object::{BlobRef, ItemKind, Linkage};

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{LowerInput, NestedClone};
    use crate::opts::{Opts, Profile};

    fn mk_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, bits } => Some(IntFacts {
                signed,
                bits,
                repr: IntRepr::Number,
            }),
            _ => None,
        };
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(size),
                align: Some(size.max(1)),
                sized: true,
                zst: size == 0,
                ..LayoutFacts::default()
            },
            js: JsFacts {
                int,
                is_indirect: false,
                needs_clone: false,
                peeled: tid,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                is_primitive_enum: false,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
            meta: TypeMeta::default(),
        }
    }

    #[test]
    fn tier_a_inline_copy_nonoverlapping_handles_dynamic_and_const_counts() {
        let mut interns = Interns::new();
        let copy_name = interns.intern_str("copy_nonoverlapping");
        let unit = TypeId(1);
        let u8_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let ptr_const_u8 = TypeId(4);
        let ptr_mut_u8 = TypeId(5);
        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            1,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
        ));
        let mut pc = mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: false,
            },
            4,
        );
        pc.js.pointer_form = Some(PointerForm::Slot);
        interns.types.insert(pc);
        let mut pm = mk_desc(
            5,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: true,
            },
            4,
        );
        pm.js.pointer_form = Some(PointerForm::Slot);
        interns.types.insert(pm);

        let heap = HeapPlan {
            typed_heap_enabled: true,
            native_vec_enabled: true,
            raw_alloc_reachable: false,
            non_rc_raw_alloc_reachable: false,
            any_boxed: false,
            all_non_adt_boxed: false,
            all_adts_boxed: false,
            ..HeapPlan::default()
        };

        let lower = |func: &Func| -> String {
            let body = Body {
                item: func.item,
                kind: BodyKind::Function {
                    locals: rcgjs_object::index_vec::IndexVec::new(),
                    blocks: rcgjs_object::index_vec::IndexVec::new(),
                },
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            };
            let summary = ItemSummary {
                key: SemanticKey {
                    link_name: "copy_test".to_owned(),
                    item: None,
                },
                body_hash: None,
                semantic_hash: None,
                availability: Availability::Available,
                deps: Vec::new(),
                abi: None,
                physical: None,
                kind: ItemKind::Fn,
                linkage: Linkage::internal(),
                order: None,
                dts: false,
                fallback: BlobRef {
                    offset: 0,
                    clen: 0,
                    ulen: 0,
                },
                body: None,
                origin: None,
                estimated_bytes: 0,
                class: ItemClass::default(),
            };
            let js_name = JsName::new("copy_test".to_owned());
            let opts = Opts {
                optimizer: crate::opts::OptimizerMode::On,
                profile: Some(Profile::ReleaseSpeed),
                ..Opts::default()
            };
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                spills: &[],
                abi: None,
                final_lowering: false,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                bigints: None,
                byte_views: ByteViewPlan {
                    raw_byte_derefs: false,
                    elide_scale_scalar: true,
                },
                heap: Some(&heap),
                nested_clone: NestedClone::default(),
                fat_str: false,
            };
            jsast::stmt_to_string(&crate::lower::lower_func(&input, func).expect("lower").decl)
        };

        // 1. Dynamic count: guarded by `> 0`, inline `<= 32` loop, `.set(.subarray())` for `> 32`,
        //    fallback to `__rt.copy_nonoverlapping` for non-TypedArray.
        let f_dyn = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 10,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ptr_const_u8, ptr_mut_u8, usize_ty],
                result: unit,
                abi: AbiSignature::default(),
            },
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            cells: rcgjs_object::index_vec::IndexVec::new(),
            values: rcgjs_object::index_vec::IndexVec::from(vec![
                ValueDef {
                    ty: ptr_const_u8,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: ptr_mut_u8,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: usize_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: rcgjs_object::index_vec::IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: copy_name,
                        types: vec![u8_ty],
                        fallback: None,
                        args: vec![ValueId(0), ValueId(1), ValueId(2)],
                        track_caller: super::CallerLocation::None,
                    },
                }],
                term: RTerm::Return(None),
            }]),
        };
        let js_dyn = lower(&f_dyn);
        assert!(js_dyn.contains("ArrayBuffer.isView("), "{js_dyn}");
        assert!(js_dyn.contains("<= 32"), "{js_dyn}");
        assert!(js_dyn.contains(".subarray("), "{js_dyn}");
        assert!(js_dyn.contains("__rt.copy_nonoverlapping("), "{js_dyn}");

        // 2. Const count 16: inline loop only, no `.subarray(`.
        let f_16 = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 11,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ptr_const_u8, ptr_mut_u8],
                result: unit,
                abi: AbiSignature::default(),
            },
            params: vec![ValueId(0), ValueId(1)],
            cells: rcgjs_object::index_vec::IndexVec::new(),
            values: rcgjs_object::index_vec::IndexVec::from(vec![
                ValueDef {
                    ty: ptr_const_u8,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: ptr_mut_u8,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
                ValueDef {
                    ty: usize_ty,
                    carrier: Carrier::Baseline,
                    origin: OriginId(0),
                },
            ]),
            blocks: rcgjs_object::index_vec::IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 }),
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Intrinsic {
                            name: copy_name,
                            types: vec![u8_ty],
                            fallback: None,
                            args: vec![ValueId(0), ValueId(1), ValueId(2)],
                            track_caller: super::CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };
        let js_16 = lower(&f_16);
        assert!(js_16.contains("ArrayBuffer.isView("), "{js_16}");
        assert!(js_16.contains("while ("), "{js_16}");
        assert!(!js_16.contains(".subarray("), "{js_16}");

        // 3. Const count 0: complete no-op.
        let mut f_0 = f_16;
        f_0.blocks[RBlockId(0)].plain_ops[0].kind =
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 });
        let js_0 = lower(&f_0);
        assert!(!js_0.contains("copy_nonoverlapping"), "{js_0}");
        assert!(!js_0.contains("ArrayBuffer.isView"), "{js_0}");
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "self-contained MIR fixture covering load, partial store, guarded fallback, and Node execution"
    )]
    fn local_scalar_byte_copy_lowers_u16_load_and_partial_u64_store_and_executes_in_node() {
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::jir::repr::{CellDef, CellId, Root};
        use rcgjs_object::jir::semantic::CastKind;

        let mut interns = Interns::new();
        let copy_name = interns.intern_str("copy_nonoverlapping");
        let unit = TypeId(1);
        let u8_ty = TypeId(2);
        let u16_ty = TypeId(3);
        let usize_ty = TypeId(4);
        let u64_ty = TypeId(5);
        let ptr_u8 = TypeId(6);
        let ptr_mut_u8 = TypeId(7);
        let ptr_mut_u16 = TypeId(8);
        let ptr_u64 = TypeId(9);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            1,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                bits: 16,
            },
            2,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
        ));
        let mut u64_desc = mk_desc(
            5,
            TypeKind::Integer {
                signed: false,
                bits: 64,
            },
            8,
        );
        u64_desc.js.int = Some(IntFacts {
            signed: false,
            bits: 64,
            repr: IntRepr::BigInt,
        });
        interns.types.insert(u64_desc);
        for (id, pointee, mutable) in [
            (6, u8_ty, false),
            (7, u8_ty, true),
            (8, u16_ty, true),
            (9, u64_ty, false),
        ] {
            let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
            d.js.pointer_form = Some(PointerForm::Slot);
            interns.types.insert(d);
        }

        let lower_fn = |name: &str, func: &Func, raw_byte_derefs: bool| -> String {
            let body = Body {
                item: func.item,
                kind: BodyKind::Function {
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                },
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            };
            let summary = ItemSummary {
                key: SemanticKey {
                    link_name: name.to_owned(),
                    item: None,
                },
                body_hash: None,
                semantic_hash: None,
                availability: Availability::Available,
                deps: Vec::new(),
                abi: None,
                physical: None,
                kind: ItemKind::Fn,
                linkage: Linkage::internal(),
                order: None,
                dts: false,
                fallback: BlobRef {
                    offset: 0,
                    clen: 0,
                    ulen: 0,
                },
                body: None,
                origin: None,
                estimated_bytes: 0,
                class: ItemClass::default(),
            };
            let js_name = JsName::new(name.to_owned());
            let opts = Opts {
                optimizer: crate::opts::OptimizerMode::On,
                profile: Some(Profile::ReleaseSpeed),
                ..Opts::default()
            };
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                spills: &[],
                abi: None,
                final_lowering: false,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                bigints: None,
                byte_views: ByteViewPlan {
                    raw_byte_derefs,
                    elide_scale_scalar: !raw_byte_derefs,
                },
                heap: None,
                nested_clone: NestedClone::default(),
                fat_str: false,
            };
            jsast::stmt_to_string(&crate::lower::lower_func(&input, func).expect("lower").decl)
        };
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        };

        // 1. Local u16 LoadFromBytes (`copy_nonoverlapping(src_u8, &mut local_u16 as *mut u8, 2)`).
        let f_u16_load = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 20,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ptr_u8],
                result: u16_ty,
                abi: AbiSignature::default(),
            },
            params: vec![ValueId(0)],
            cells: IndexVec::from(vec![CellDef {
                ty: u16_ty,
                origin: OriginId(0),
                boxed: true,
            }]),
            values: IndexVec::from(vec![
                vdef(ptr_u8),
                vdef(u16_ty),
                vdef(ptr_mut_u16),
                vdef(ptr_mut_u8),
                vdef(usize_ty),
                vdef(u16_ty),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(None, OpKind::CellAlloc(CellId(0))),
                    mk_op(
                        Some(1),
                        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 2 }),
                    ),
                    mk_op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(1),
                        },
                    ),
                    mk_op(
                        Some(2),
                        OpKind::RawView {
                            root: Root::Cell(CellId(0)),
                            path: vec![],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: ptr_mut_u16,
                            to: ptr_mut_u8,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: copy_name,
                            types: vec![u8_ty],
                            fallback: None,
                            args: vec![ValueId(0), ValueId(3), ValueId(4)],
                            track_caller: super::CallerLocation::None,
                        },
                    ),
                    mk_op(Some(5), OpKind::CellLoad(CellId(0))),
                ],
                term: RTerm::Return(Some(ValueId(5))),
            }]),
        };
        let js_u16_fast = lower_fn("load_u16_le", &f_u16_load, false);
        assert!(
            !js_u16_fast.contains("scale_scalar") && !js_u16_fast.contains("copy_nonoverlapping"),
            "must lower inline without scale_scalar/copy_nonoverlapping: {js_u16_fast}"
        );
        let js_u16_guarded = lower_fn("load_u16_le_guarded", &f_u16_load, true);
        assert!(
            js_u16_guarded.contains("__rt.read_byte(")
                && !js_u16_guarded.contains("copy_nonoverlapping"),
            "raw_byte_derefs=true must emit guarded read_byte fallback: {js_u16_guarded}"
        );

        // 2. Partial 5-byte u64 StoreToBytes (`zmij` prefix store).
        let f_u64_store5 = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 21,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ptr_mut_u8, u64_ty],
                result: unit,
                abi: AbiSignature::default(),
            },
            params: vec![ValueId(0), ValueId(1)],
            cells: IndexVec::from(vec![CellDef {
                ty: u64_ty,
                origin: OriginId(0),
                boxed: true,
            }]),
            values: IndexVec::from(vec![
                vdef(ptr_mut_u8),
                vdef(u64_ty),
                vdef(ptr_u64),
                vdef(ptr_u8),
                vdef(usize_ty),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(None, OpKind::CellAlloc(CellId(0))),
                    mk_op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(1),
                        },
                    ),
                    mk_op(
                        Some(2),
                        OpKind::RawView {
                            root: Root::Cell(CellId(0)),
                            path: vec![],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: ptr_u64,
                            to: ptr_u8,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Const(ConstTree::Scalar { bits: 5, bytes: 4 }),
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: copy_name,
                            types: vec![u8_ty],
                            fallback: None,
                            args: vec![ValueId(3), ValueId(0), ValueId(4)],
                            track_caller: super::CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        };
        let js_u64_store5 = lower_fn("store_u64_5", &f_u64_store5, false);
        assert!(
            !js_u64_store5.contains("scale_scalar")
                && !js_u64_store5.contains("copy_nonoverlapping"),
            "partial u64 store must lower inline: {js_u64_store5}"
        );

        let script = format!(
            "{shim}\n{js_u16_fast}\n{js_u16_guarded}\n{js_u64_store5}\n\
             const src = new Uint8Array([0x00, 0x34, 0x12, 0xfe]);\n\
             if (load_u16_le({{ $b: src, $o: 1 }}) !== 0x1234) throw new Error('load_u16_le');\n\
             if (load_u16_le_guarded({{ $b: src, $o: 1 }}) !== 0x1234) throw new Error('load_u16_le_guarded');\n\
             const dst = new Uint8Array([0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa]);\n\
             store_u64_5({{ $b: dst, $o: 1 }}, 0x8877665544332211n);\n\
             if (dst[0] !== 0xaa || dst[1] !== 0x11 || dst[2] !== 0x22 || dst[3] !== 0x33 || dst[4] !== 0x44 || dst[5] !== 0x55 || dst[6] !== 0xaa) {{\n\
               throw new Error('store_u64_5: ' + Array.from(dst));\n\
             }}\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }

    #[test]
    fn unscale_scalar_read_via_copy_u64_pair_and_write_via_move_execute_in_node() {
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::jir::semantic::CastKind;

        let mut interns = Interns::new();
        let read_name = interns.intern_str("read_via_copy");
        let write_name = interns.intern_str("write_via_move");
        let unit = TypeId(1);
        let u8_ty = TypeId(2);
        let u64_ty = TypeId(3);
        let ptr_u8 = TypeId(4);
        let ptr_mut_u8 = TypeId(5);
        let ptr_u64 = TypeId(6);
        let ptr_mut_u64 = TypeId(7);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            1,
        ));
        let mut u64_desc = mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                bits: 64,
            },
            8,
        );
        u64_desc.js.int = Some(IntFacts {
            signed: false,
            bits: 64,
            repr: IntRepr::BigInt,
        });
        interns.types.insert(u64_desc);
        for (id, pointee, mutable) in [
            (4, u8_ty, false),
            (5, u8_ty, true),
            (6, u64_ty, false),
            (7, u64_ty, true),
        ] {
            let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
            d.js.pointer_form = Some(PointerForm::Slot);
            interns.types.insert(d);
        }

        let lower_fn = |name: &str, func: &Func| -> String {
            let body = Body {
                item: func.item,
                kind: BodyKind::Function {
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                },
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            };
            let summary = ItemSummary {
                key: SemanticKey {
                    link_name: name.to_owned(),
                    item: None,
                },
                body_hash: None,
                semantic_hash: None,
                availability: Availability::Available,
                deps: Vec::new(),
                abi: None,
                physical: None,
                kind: ItemKind::Fn,
                linkage: Linkage::internal(),
                order: None,
                dts: false,
                fallback: BlobRef {
                    offset: 0,
                    clen: 0,
                    ulen: 0,
                },
                body: None,
                origin: None,
                estimated_bytes: 0,
                class: ItemClass::default(),
            };
            let js_name = JsName::new(name.to_owned());
            let opts = Opts {
                optimizer: crate::opts::OptimizerMode::On,
                profile: Some(Profile::ReleaseSpeed),
                ..Opts::default()
            };
            let items = host::ItemIndex::new();
            let vtables = unsize::VtableIndex::new();
            let input = LowerInput {
                name: &js_name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: host::EMPTY_DROP_GLUE,
                vtables: &vtables,
                spills: &[],
                abi: None,
                final_lowering: false,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                bigints: None,
                byte_views: ByteViewPlan {
                    raw_byte_derefs: false,
                    elide_scale_scalar: true,
                },
                heap: None,
                nested_clone: NestedClone::default(),
                fat_str: false,
            };
            jsast::stmt_to_string(&crate::lower::lower_func(&input, func).expect("lower").decl)
        };
        let vdef = |ty: TypeId| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        };

        let f_read = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 30,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ptr_u8],
                result: u64_ty,
                abi: AbiSignature::default(),
            },
            params: vec![ValueId(0)],
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(ptr_u8), vdef(ptr_u64), vdef(u64_ty)]),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(
                        Some(1),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: ptr_u8,
                            to: ptr_u64,
                        },
                    ),
                    mk_op(
                        Some(2),
                        OpKind::Intrinsic {
                            name: read_name,
                            types: vec![u64_ty],
                            fallback: None,
                            args: vec![ValueId(1)],
                            track_caller: super::CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        };
        let f_write = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 31,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ptr_mut_u8, u64_ty],
                result: unit,
                abi: AbiSignature::default(),
            },
            params: vec![ValueId(0), ValueId(1)],
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(ptr_mut_u8), vdef(u64_ty), vdef(ptr_mut_u64)]),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: ptr_mut_u8,
                            to: ptr_mut_u64,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: write_name,
                            types: vec![u64_ty],
                            fallback: None,
                            args: vec![ValueId(2), ValueId(1)],
                            track_caller: super::CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        };

        let js_read = lower_fn("read_u64_unaligned", &f_read);
        let js_write = lower_fn("write_u64_unaligned", &f_write);
        assert!(
            js_read.contains("<< 24") && js_read.contains("__rt.unscale_scalar("),
            "read_via_copy must emit bitwise LE load with unscale_scalar fallback: {js_read}"
        );
        assert!(
            js_write.contains(">>> 24") && js_write.contains("__rt.unscale_scalar("),
            "write_via_move must emit bitwise LE store with unscale_scalar fallback: {js_write}"
        );

        let script = format!(
            "{shim}\n{js_read}\n{js_write}\n\
             const buf = new Uint8Array(12);\n\
             write_u64_unaligned({{ $b: buf, $o: 3 }}, 0xfedcba9876543210n);\n\
             if (read_u64_unaligned({{ $b: buf, $o: 3 }}) !== 0xfedcba9876543210n) throw new Error('roundtrip ta');\n\
             const arr = [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe];\n\
             if (read_u64_unaligned({{ $b: arr, $o: 0 }}) !== 0xfedcba9876543210n) throw new Error('plain arr');\n\
             const u64src = new BigUint64Array([0x0123456789abcdefn]);\n\
             const scaled = __rt.scale_scalar({{ $b: u64src, $o: 0 }}, 8, 'u64');\n\
             if (read_u64_unaligned(scaled) !== 0x0123456789abcdefn) throw new Error('scaled fallback');\n\
             console.log('OK');\n",
            shim = crate::runtime_shim::SHIM,
        );
        let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
    }
}
