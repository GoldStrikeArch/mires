//! Universal flat `Vec<T, Global>` call-site lowering (`StandardOperation::is_native_vec` and
//! `StandardOperation::VecResize`).

use mires_jir_ssa::repr::{Op, OpKind, ValueId};
use mires_jsast::jsast::{self, Expr};
use mires_jsast::ptr;
use mires_object::jir::semantic::StandardOperation;
use mires_object::jir::types::{AdtKind, PointerForm, TypeId, TypeKind};
use mires_runtime::rt_helper::ShimHelper;

use super::super::ast_util::{call_rt, TypedArrayKind, TypedArrayKindExt};
use super::super::{value, JsCx, Res};
use super::Lowered;

/// Resolves the `Vec<T, Global>` target type of a `NativeVec*` (or `VecAsSlice`) call from either
/// its return type, its by-value first argument, or its `&Vec` / `&mut Vec` receiver pointee.
pub(in super::super) fn resolve_vec_call_target(
    cx: &JsCx<'_>,
    op: &Op,
    operation: StandardOperation,
    args: &[ValueId],
) -> Res<Option<TypeId>> {
    match operation {
        StandardOperation::NativeVecNew
        | StandardOperation::NativeVecWithCapacity
        | StandardOperation::NativeVecFromElemZeroed
        | StandardOperation::NativeVecFromArray
        | StandardOperation::NativeVecFromRawParts => {
            let Some(res) = op.result else {
                return Ok(None);
            };
            cx.ty_of(res).map(Some)
        }
        StandardOperation::NativeVecIntoBoxedSlice => {
            let Some(&v0) = args.first() else {
                return Ok(None);
            };
            cx.ty_of(v0).map(Some)
        }
        _ => {
            let Some(&v0) = args.first() else {
                return Ok(None);
            };
            let arg_ty = cx.ty_of(v0)?;
            Ok(value::pointee_of(cx.table, arg_ty))
        }
    }
}

/// Exhaustive backing storage representation for a universal flat `Vec<T, Global>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NativeVecStorage {
    /// Zero-sized element (`{ buf: undefined, len }`, capacity = `u32::MAX`).
    Zst,
    /// Lossless UTF-16 JS `string` backing (`Utf16StrPlan`: `{ buf: string, len }`, `buf.length === len`).
    Utf16Str,
    /// Numeric ES2018 TypedArray (`{ buf: new <TA>(cap), len }`; never needs drop or tracking).
    TypedArray(TypedArrayKind),
    /// Plain JavaScript `Array` (`{ buf, len }`).
    JsArray {
        /// Packed-array invariant (`buf.length === len`, grows via `.push`, shrinks via `.length`).
        packed: bool,
        /// Whether indirect slot pointees require `__rt.nv_box_track_*` registration.
        tracked: bool,
        /// Whether popped elements require clearing the vacated slot to `undefined` for GC.
        needs_drop: bool,
    },
}

/// Precomputed layout and representation metadata for a native `Vec<T, Global>`.
struct NativeVecInfo {
    vec_ty: TypeId,
    elem_ty: TypeId,
    peeled_elem: TypeId,
    align: u64,
    min_cap: u64,
    max_elems: u64,
    storage: NativeVecStorage,
}

impl NativeVecInfo {
    fn from_vec_ty(cx: &JsCx<'_>, vec_ty: TypeId) -> Option<Self> {
        let table = cx.table;
        let heap = cx.heap();
        if !heap.is_native_vec_ty(table, vec_ty) {
            return None;
        }
        let elem_ty = crate::analysis::heap::global_vec_elem_ty(table, vec_ty)?;
        let elem_desc = table.get(elem_ty)?;
        let is_zst = elem_desc.layout.is_zst();
        let elem_size = elem_desc.layout.size().unwrap_or(0);
        let align = elem_desc.layout.align().unwrap_or(1).max(1);
        let min_cap: u64 = if elem_size == 1 {
            8
        } else if elem_size <= 1024 {
            4
        } else {
            1
        };
        let max_elems: u64 = 2_147_483_647u64
            .checked_div(elem_size)
            .unwrap_or(4_294_967_295);
        let peeled_elem = table.peeled(elem_ty);
        let storage = if is_zst {
            NativeVecStorage::Zst
        } else if cx.utf16_str_enabled() && crate::analysis::utf16_str::is_u16_ty(table, elem_ty) {
            NativeVecStorage::Utf16Str
        } else if let Some(kind) = TypedArrayKind::from_native_vec_elem(table, cx.interns, elem_ty)
        {
            NativeVecStorage::TypedArray(kind)
        } else {
            let packed = heap.is_packed_arr_vec(table, vec_ty);
            let tracked = heap.needs_box_tracking(table, elem_ty)
                && table.is_indirect(peeled_elem)
                && value::is_slot_pointee(table, peeled_elem);
            NativeVecStorage::JsArray {
                packed,
                tracked,
                needs_drop: elem_desc.layout.needs_drop(),
            }
        };
        Some(Self {
            vec_ty,
            elem_ty,
            peeled_elem,
            align,
            min_cap,
            max_elems,
            storage,
        })
    }
}

impl JsCx<'_> {
    /// Lowers `Vec::resize(&mut self, new_len, value)` on `Copy` primitive `Vec<T, Global>`
    /// (TypedArray numerics, `bool`, `char`, `i64`/`u64`, and primitive enums) directly to
    /// grow-once + native `.fill(val, old_len, new_len)` instead of a per-element push loop.
    pub(super) fn lower_native_vec_resize(&mut self, args: &[ValueId]) -> Res<Option<Lowered>> {
        let [v_v, new_len_v, val_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let arg_ty = self.ty_of(*v_v)?;
        let Some(vec_ty) = value::pointee_of(table, arg_ty) else {
            return Ok(None);
        };
        let Some(info) = NativeVecInfo::from_vec_ty(self, vec_ty) else {
            return Ok(None);
        };
        let Some(elem_desc) = table.get(info.elem_ty) else {
            return Ok(None);
        };
        match info.storage {
            NativeVecStorage::Zst => return Ok(None),
            NativeVecStorage::Utf16Str | NativeVecStorage::TypedArray(_) => {}
            NativeVecStorage::JsArray { tracked: true, .. }
            | NativeVecStorage::JsArray {
                needs_drop: true, ..
            } => return Ok(None),
            NativeVecStorage::JsArray {
                tracked: false,
                needs_drop: false,
                ..
            } => {
                if elem_desc.js.is_indirect || elem_desc.js.needs_clone {
                    return Ok(None);
                }
                let Some(pdesc) = table.get(info.peeled_elem) else {
                    return Ok(None);
                };
                let is_copy_prim = table.is_primitive_enum(info.peeled_elem)
                    || matches!(
                        pdesc.kind,
                        TypeKind::Bool
                            | TypeKind::Char
                            | TypeKind::Float(_)
                            | TypeKind::Integer { .. }
                    );
                if !is_copy_prim {
                    return Ok(None);
                }
            }
        }

        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_atom(&mut setup, v_expr).into_expr();
        let nl_expr = self.expr_of(*new_len_v)?;
        let nl = self.bind_atom(&mut setup, nl_expr).into_expr();
        let val_expr = self.expr_of(*val_v)?;
        let val = self.bind_atom(&mut setup, val_expr).into_expr();

        let (b_ol, ol) = self.temp(jsast::member(v.clone(), "len"));
        setup.push(b_ol);

        match info.storage {
            NativeVecStorage::Zst => unreachable!("filtered above"),
            NativeVecStorage::Utf16Str => {
                let grow_body = vec![
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            nl.clone(),
                            jsast::num(info.max_elems as f64),
                        ),
                        vec![jsast::expr_stmt(call_rt(
                            ShimHelper::JsAbort,
                            vec![jsast::string("capacity overflow")],
                        ))],
                    ),
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::member(v.clone(), "buf"),
                        jsast::method_call(
                            jsast::method_call(jsast::id("String"), "fromCharCode", vec![val]),
                            "repeat",
                            vec![jsast::binary(jsast::BinOp::Sub, nl.clone(), ol.clone())],
                        ),
                    )),
                ];
                let shrink_body = vec![jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "buf"),
                    jsast::method_call(
                        jsast::member(v.clone(), "buf"),
                        "slice",
                        vec![jsast::num(0), nl.clone()],
                    ),
                )];
                setup.push(jsast::if_else(
                    jsast::binary(jsast::BinOp::Gt, nl.clone(), ol.clone()),
                    grow_body,
                    vec![jsast::if_(
                        jsast::binary(jsast::BinOp::Lt, nl.clone(), ol),
                        shrink_body,
                    )],
                ));
            }
            NativeVecStorage::TypedArray(kind) => {
                let grow_body = vec![
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            nl.clone(),
                            jsast::member(jsast::member(v.clone(), "buf"), "length"),
                        ),
                        vec![jsast::expr_stmt(call_rt(
                            kind.reserve_helper(),
                            vec![
                                v.clone(),
                                ol.clone(),
                                jsast::binary(jsast::BinOp::Sub, nl.clone(), ol.clone()),
                                jsast::num(info.min_cap as f64),
                                Expr::Bool(false),
                                jsast::num(info.max_elems as f64),
                            ],
                        ))],
                    ),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::member(v.clone(), "buf"),
                        "fill",
                        vec![val, ol.clone(), nl.clone()],
                    )),
                ];
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, nl.clone(), ol),
                    grow_body,
                ));
            }
            NativeVecStorage::JsArray { packed: true, .. } => {
                // Packed-array `NativeVec` maintains `v.buf.length === v.len` on both grow and
                // shrink. Growing pushes elements rather than extending `.length` + `.fill(...)`,
                // which would permanently transition V8's `PACKED_*` elements kind to
                // `HOLEY_ELEMENTS`.
                let (b_buf, b) = self.temp(jsast::member(v.clone(), "buf"));
                let (b_i, i_name) = self.temp_var(ol.clone());
                let i = jsast::id(i_name.clone());
                let grow_body = vec![
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            nl.clone(),
                            jsast::num(info.max_elems as f64),
                        ),
                        vec![jsast::expr_stmt(call_rt(
                            ShimHelper::JsAbort,
                            vec![jsast::string("capacity overflow")],
                        ))],
                    ),
                    b_buf,
                    b_i,
                    jsast::while_(
                        jsast::binary(jsast::BinOp::Lt, i, nl.clone()),
                        vec![
                            jsast::expr_stmt(jsast::method_call(b, "push", vec![val])),
                            jsast::expr_stmt(jsast::compound_assign(
                                jsast::CompoundOp::Add,
                                jsast::AssignTarget::ident(i_name),
                                jsast::num(1),
                            )),
                        ],
                    ),
                ];
                let shrink_body = vec![jsast::assign_stmt(
                    jsast::AssignTarget::member(jsast::member(v.clone(), "buf"), "length"),
                    nl.clone(),
                )];
                setup.push(jsast::if_else(
                    jsast::binary(jsast::BinOp::Gt, nl.clone(), ol.clone()),
                    grow_body,
                    vec![jsast::if_(
                        jsast::binary(jsast::BinOp::Lt, nl.clone(), ol),
                        shrink_body,
                    )],
                ));
            }
            NativeVecStorage::JsArray { packed: false, .. } => {
                let grow_body = vec![
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::Gt,
                            nl.clone(),
                            jsast::member(jsast::member(v.clone(), "buf"), "length"),
                        ),
                        vec![jsast::expr_stmt(call_rt(
                            ShimHelper::NvReserveArr,
                            vec![
                                v.clone(),
                                ol.clone(),
                                jsast::binary(jsast::BinOp::Sub, nl.clone(), ol.clone()),
                                jsast::num(info.min_cap as f64),
                                Expr::Bool(false),
                                jsast::num(info.max_elems as f64),
                            ],
                        ))],
                    ),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::member(v.clone(), "buf"),
                        "fill",
                        vec![val, ol.clone(), nl.clone()],
                    )),
                ];
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, nl.clone(), ol),
                    grow_body,
                ));
            }
        }
        setup.push(jsast::assign_stmt(
            jsast::AssignTarget::member(v, "len"),
            nl,
        ));
        Ok(Some(Lowered::Done(setup)))
    }

    /// Lowers universal flat `Vec<T, Global>` hooks (`StandardOperation::is_native_vec`) directly
    /// at call sites when `self.heap().native_vec_enabled` holds.
    pub(in super::super) fn lower_native_vec_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let Some(vec_ty) = resolve_vec_call_target(self, op, operation, args)? else {
            return Ok(None);
        };
        let Some(info) = NativeVecInfo::from_vec_ty(self, vec_ty) else {
            return Ok(None);
        };
        match operation {
            StandardOperation::NativeVecNew
            | StandardOperation::NativeVecWithCapacity
            | StandardOperation::NativeVecFromElemZeroed
            | StandardOperation::NativeVecFromArray
            | StandardOperation::NativeVecFromRawParts => {
                self.lower_native_vec_construct(&info, operation, args)
            }
            StandardOperation::NativeVecCapacity
            | StandardOperation::NativeVecAsPtr
            | StandardOperation::NativeVecAsMutPtr
            | StandardOperation::NativeVecAsSlice
            | StandardOperation::NativeVecAsMutSlice => {
                self.lower_native_vec_slice_access(&info, operation, args)
            }
            StandardOperation::NativeVecReserve
            | StandardOperation::NativeVecReserveExact
            | StandardOperation::NativeVecTryReserve
            | StandardOperation::NativeVecTryReserveExact
            | StandardOperation::NativeVecShrinkTo
            | StandardOperation::NativeVecTryShrinkTo
            | StandardOperation::NativeVecGrowOne => {
                self.lower_native_vec_capacity(&info, operation, args)
            }
            StandardOperation::NativeVecPush | StandardOperation::NativeVecPushMut => {
                self.lower_native_vec_push(op, &info, operation, args)
            }
            StandardOperation::NativeVecPop => self.lower_native_vec_pop(op, &info, args),
            StandardOperation::NativeVecIntoBoxedSlice => {
                self.lower_native_vec_into_boxed_slice(&info, args)
            }
            _ => Ok(None),
        }
    }

    fn lower_native_vec_construct(
        &mut self,
        info: &NativeVecInfo,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeVecNew => {
                let Some(empty) = value::empty_native_vec_expr_for_heap(
                    self.table,
                    self.interns,
                    info.vec_ty,
                    self.heap(),
                ) else {
                    return Ok(None);
                };
                Ok(Some(Lowered::value(empty)))
            }
            StandardOperation::NativeVecWithCapacity => {
                self.lower_native_vec_with_capacity(info, args)
            }
            StandardOperation::NativeVecFromElemZeroed => {
                self.lower_native_vec_from_elem_zeroed(info, args)
            }
            StandardOperation::NativeVecFromArray => self.lower_native_vec_from_array(info, args),
            StandardOperation::NativeVecFromRawParts => {
                self.lower_native_vec_from_raw_parts(info, args)
            }
            _ => unreachable!("matched in lower_native_vec_call"),
        }
    }

    fn lower_native_vec_with_capacity(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [cap_v] = args else {
            return Ok(None);
        };
        if matches!(info.storage, NativeVecStorage::Zst) {
            let cap_e = self.expr_of(*cap_v)?;
            let mut setup = Vec::new();
            if !jsast::is_droppable(&cap_e) {
                setup.push(jsast::expr_stmt(cap_e));
            }
            return Ok(Some(Lowered::Value(
                setup,
                jsast::object_of(vec![("buf", jsast::undefined()), ("len", jsast::num(0))]),
            )));
        }
        if let Some(c) = self.const_scalar_u128(*cap_v) {
            if c == 0 {
                let Some(empty) = value::empty_native_vec_expr_for_heap(
                    self.table,
                    self.interns,
                    info.vec_ty,
                    self.heap(),
                ) else {
                    return Ok(None);
                };
                return Ok(Some(Lowered::value(empty)));
            }
            if c <= u128::from(info.max_elems) {
                let buf = match info.storage {
                    NativeVecStorage::Zst => unreachable!("handled above"),
                    NativeVecStorage::Utf16Str => jsast::string(""),
                    NativeVecStorage::TypedArray(kind) => kind.new_expr(jsast::num(c as f64)),
                    NativeVecStorage::JsArray { packed: true, .. } => jsast::array(Vec::new()),
                    NativeVecStorage::JsArray { packed: false, .. } => {
                        jsast::new(jsast::id("Array"), vec![jsast::num(c as f64)])
                    }
                };
                return Ok(Some(Lowered::value(jsast::object_of(vec![
                    ("buf", buf),
                    ("len", jsast::num(0)),
                ]))));
            }
        }
        let cap = self.expr_of(*cap_v)?;
        match info.storage {
            NativeVecStorage::Zst => unreachable!("handled above"),
            NativeVecStorage::Utf16Str => {
                let mut setup = Vec::new();
                let cap = self.bind_atom(&mut setup, cap).into_expr();
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, cap, jsast::num(info.max_elems as f64)),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::JsAbort,
                        vec![jsast::string("capacity overflow")],
                    ))],
                ));
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![("buf", jsast::string("")), ("len", jsast::num(0))]),
                )))
            }
            NativeVecStorage::TypedArray(kind) => Ok(Some(Lowered::value(call_rt(
                kind.with_cap_helper(),
                vec![cap, jsast::num(info.max_elems as f64)],
            )))),
            NativeVecStorage::JsArray { packed: true, .. } => {
                let mut setup = Vec::new();
                let cap = self.bind_atom(&mut setup, cap).into_expr();
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, cap, jsast::num(info.max_elems as f64)),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::JsAbort,
                        vec![jsast::string("capacity overflow")],
                    ))],
                ));
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![
                        ("buf", jsast::array(Vec::new())),
                        ("len", jsast::num(0)),
                    ]),
                )))
            }
            NativeVecStorage::JsArray { packed: false, .. } => Ok(Some(Lowered::value(call_rt(
                ShimHelper::NvWithCapArr,
                vec![
                    cap,
                    jsast::num(info.align as f64),
                    jsast::num(info.max_elems as f64),
                ],
            )))),
        }
    }

    fn lower_native_vec_from_elem_zeroed(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [n_v] = args else {
            return Ok(None);
        };
        match info.storage {
            NativeVecStorage::Zst => {
                let n = self.expr_of(*n_v)?;
                Ok(Some(Lowered::value(jsast::object_of(vec![
                    ("buf", jsast::undefined()),
                    ("len", n),
                ]))))
            }
            NativeVecStorage::Utf16Str => {
                if let Some(c) = self.const_scalar_u128(*n_v) {
                    if c == 0 {
                        return Ok(Some(Lowered::value(jsast::object_of(vec![
                            ("buf", jsast::string("")),
                            ("len", jsast::num(0)),
                        ]))));
                    }
                    if c <= u128::from(info.max_elems) {
                        return Ok(Some(Lowered::value(jsast::object_of(vec![
                            (
                                "buf",
                                jsast::method_call(
                                    jsast::string("\0"),
                                    "repeat",
                                    vec![jsast::num(c as f64)],
                                ),
                            ),
                            ("len", jsast::num(c as f64)),
                        ]))));
                    }
                }
                let mut setup = Vec::new();
                let n = self.expr_of(*n_v)?;
                let n_atom = self.bind_atom(&mut setup, n).into_expr();
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        n_atom.clone(),
                        jsast::num(info.max_elems as f64),
                    ),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::JsAbort,
                        vec![jsast::string("capacity overflow")],
                    ))],
                ));
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![
                        (
                            "buf",
                            jsast::method_call(jsast::string("\0"), "repeat", vec![n_atom.clone()]),
                        ),
                        ("len", n_atom),
                    ]),
                )))
            }
            NativeVecStorage::TypedArray(kind) => {
                if crate::analysis::heap::ta_zero_is_numeric_zero(
                    self.table,
                    self.interns,
                    info.elem_ty,
                ) {
                    if let Some(c) = self.const_scalar_u128(*n_v) {
                        if c == 0 {
                            let Some(empty) = value::empty_native_vec_expr_for_heap(
                                self.table,
                                self.interns,
                                info.vec_ty,
                                self.heap(),
                            ) else {
                                return Ok(None);
                            };
                            return Ok(Some(Lowered::value(empty)));
                        }
                        if c <= u128::from(info.max_elems) {
                            return Ok(Some(Lowered::value(jsast::object_of(vec![
                                ("buf", kind.new_expr(jsast::num(c as f64))),
                                ("len", jsast::num(c as f64)),
                            ]))));
                        }
                    }
                    let n = self.expr_of(*n_v)?;
                    return Ok(Some(Lowered::value(call_rt(
                        kind.zeroed_helper(),
                        vec![n, jsast::num(info.max_elems as f64)],
                    ))));
                }
                // Non-zero numeric JS representation for all-zero bytes (e.g. a fieldless `IntTag`
                // enum whose zero-byte variant has index != 0): allocate TypedArray and `.fill(zero)`.
                let Some(zero) = self.zero_value_for_heap_plan(info.elem_ty, self.heap()) else {
                    return Ok(None);
                };
                if let Some(c) = self.const_scalar_u128(*n_v) {
                    if c == 0 {
                        let Some(empty) = value::empty_native_vec_expr_for_heap(
                            self.table,
                            self.interns,
                            info.vec_ty,
                            self.heap(),
                        ) else {
                            return Ok(None);
                        };
                        return Ok(Some(Lowered::value(empty)));
                    }
                    if c <= u128::from(info.max_elems) {
                        let (bind_b, b) = self.temp(kind.new_expr(jsast::num(c as f64)));
                        let setup = vec![
                            bind_b,
                            jsast::expr_stmt(jsast::method_call(b.clone(), "fill", vec![zero])),
                        ];
                        return Ok(Some(Lowered::Value(
                            setup,
                            jsast::object_of(vec![("buf", b), ("len", jsast::num(c as f64))]),
                        )));
                    }
                }
                let n = self.expr_of(*n_v)?;
                let mut setup = Vec::new();
                let n_atom = self.bind_atom(&mut setup, n).into_expr();
                let (bind_v, v) = self.temp(call_rt(
                    kind.zeroed_helper(),
                    vec![n_atom.clone(), jsast::num(info.max_elems as f64)],
                ));
                setup.push(bind_v);
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Gt, n_atom, jsast::num(0)),
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::member(v.clone(), "buf"),
                        "fill",
                        vec![zero],
                    ))],
                ));
                Ok(Some(Lowered::Value(setup, v)))
            }
            NativeVecStorage::JsArray {
                packed, tracked, ..
            } => {
                let Some(zero) = self.zero_value_for_heap_plan(info.elem_ty, self.heap()) else {
                    return Ok(None);
                };
                let n = self.expr_of(*n_v)?;
                if !self.table.is_indirect(info.peeled_elem) {
                    if packed {
                        Ok(Some(Lowered::value(call_rt(
                            ShimHelper::NvZeroedArrP,
                            vec![n, jsast::num(info.max_elems as f64), zero],
                        ))))
                    } else {
                        Ok(Some(Lowered::value(call_rt(
                            ShimHelper::NvZeroedArr,
                            vec![
                                n,
                                jsast::num(info.align as f64),
                                jsast::num(info.max_elems as f64),
                                zero,
                            ],
                        ))))
                    }
                } else if packed {
                    let helper = if tracked {
                        ShimHelper::NvZeroedArrFnTrackedP
                    } else {
                        ShimHelper::NvZeroedArrFnP
                    };
                    Ok(Some(Lowered::value(call_rt(
                        helper,
                        vec![
                            n,
                            jsast::num(info.max_elems as f64),
                            jsast::arrow(Vec::new(), zero),
                        ],
                    ))))
                } else {
                    let helper = if tracked {
                        ShimHelper::NvZeroedArrFnTracked
                    } else {
                        ShimHelper::NvZeroedArrFn
                    };
                    Ok(Some(Lowered::value(call_rt(
                        helper,
                        vec![
                            n,
                            jsast::num(info.align as f64),
                            jsast::num(info.max_elems as f64),
                            jsast::arrow(Vec::new(), zero),
                        ],
                    ))))
                }
            }
        }
    }

    fn lower_native_vec_from_array(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [arr_v] = args else {
            return Ok(None);
        };
        let table = self.table;
        let arr_ty = self.ty_of(*arr_v)?;
        let Some(TypeKind::Array { length, .. }) = table.get(table.peeled(arr_ty)).map(|d| &d.kind)
        else {
            return Ok(None);
        };
        let len = *length;
        if matches!(info.storage, NativeVecStorage::Zst) {
            let arr_e = self.expr_of(*arr_v)?;
            let mut setup = Vec::new();
            if !jsast::is_droppable(&arr_e) {
                setup.push(jsast::expr_stmt(arr_e));
            }
            return Ok(Some(Lowered::Value(
                setup,
                jsast::object_of(vec![
                    ("buf", jsast::undefined()),
                    ("len", jsast::num(len as f64)),
                ]),
            )));
        }
        if len == 0 {
            let arr_e = self.expr_of(*arr_v)?;
            let mut setup = Vec::new();
            if !jsast::is_droppable(&arr_e) {
                setup.push(jsast::expr_stmt(arr_e));
            }
            let Some(empty) = value::empty_native_vec_expr_for_heap(
                table,
                self.interns,
                info.vec_ty,
                self.heap(),
            ) else {
                return Ok(None);
            };
            return Ok(Some(Lowered::Value(setup, empty)));
        }
        let arr_expr = self.expr_of(*arr_v)?;
        match info.storage {
            NativeVecStorage::Zst => unreachable!("handled above"),
            NativeVecStorage::Utf16Str => {
                if let Expr::Array(elems) = arr_expr {
                    if elems.len() <= 32
                        && elems
                            .iter()
                            .all(|e| matches!(e, jsast::ArgOrElem::Value(_)))
                    {
                        let args: Vec<Expr> = elems
                            .into_iter()
                            .map(|e| match e {
                                jsast::ArgOrElem::Value(v) => v,
                                _ => unreachable!("checked above"),
                            })
                            .collect();
                        let s = jsast::method_call(jsast::id("String"), "fromCharCode", args);
                        return Ok(Some(Lowered::value(jsast::object_of(vec![
                            ("buf", s),
                            ("len", jsast::num(len as f64)),
                        ]))));
                    }
                    return Ok(Some(Lowered::value(jsast::object_of(vec![
                        (
                            "buf",
                            call_rt(
                                ShimHelper::U16Key,
                                vec![Expr::Array(elems), jsast::num(0), jsast::num(len as f64)],
                            ),
                        ),
                        ("len", jsast::num(len as f64)),
                    ]))));
                }
                Ok(Some(Lowered::value(jsast::object_of(vec![
                    (
                        "buf",
                        call_rt(
                            ShimHelper::U16Key,
                            vec![arr_expr, jsast::num(0), jsast::num(len as f64)],
                        ),
                    ),
                    ("len", jsast::num(len as f64)),
                ]))))
            }
            NativeVecStorage::TypedArray(kind) => {
                if let Expr::Array(elems) = arr_expr {
                    if elems.len() <= 8
                        && elems
                            .iter()
                            .all(|e| matches!(e, jsast::ArgOrElem::Value(_)))
                    {
                        let mut setup = Vec::with_capacity(elems.len() + 1);
                        let (bind, buf) = self.temp(kind.new_expr(jsast::num(len as f64)));
                        setup.push(bind);
                        for (i, elem) in elems.into_iter().enumerate() {
                            let jsast::ArgOrElem::Value(expr) = elem else {
                                unreachable!("checked above");
                            };
                            setup.push(jsast::assign_stmt(
                                jsast::AssignTarget::index(buf.clone(), jsast::num(i as f64)),
                                expr,
                            ));
                        }
                        return Ok(Some(Lowered::Value(
                            setup,
                            jsast::object_of(vec![("buf", buf), ("len", jsast::num(len as f64))]),
                        )));
                    }
                    return Ok(Some(Lowered::value(jsast::object_of(vec![
                        ("buf", kind.new_expr(Expr::Array(elems))),
                        ("len", jsast::num(len as f64)),
                    ]))));
                }
                Ok(Some(Lowered::value(jsast::object_of(vec![
                    ("buf", kind.new_expr(arr_expr)),
                    ("len", jsast::num(len as f64)),
                ]))))
            }
            NativeVecStorage::JsArray { tracked, .. } => {
                let fresh_owned = {
                    let mut cur = *arr_v;
                    for _ in 0..8 {
                        if let Some(OpKind::Move(inner)) = self.def_of(cur).map(|d| &d.kind) {
                            cur = *inner;
                        } else {
                            break;
                        }
                    }
                    match self.def_of(cur).map(|d| &d.kind) {
                        Some(OpKind::Aggregate { .. } | OpKind::Repeat { .. }) => true,
                        // `OpKind::Copy` already deep-clones `[T; N]` in `emit.rs` when `needs_clone` holds.
                        Some(OpKind::Copy(_)) => table.needs_clone(arr_ty),
                        _ => false,
                    }
                };
                let mut owned_arr = if fresh_owned {
                    arr_expr
                } else {
                    self.clone_value(arr_ty, arr_expr)
                };
                if tracked {
                    owned_arr = call_rt(ShimHelper::NvBoxTrackArr, vec![owned_arr]);
                }
                Ok(Some(Lowered::value(jsast::object_of(vec![
                    ("buf", owned_arr),
                    ("len", jsast::num(len as f64)),
                ]))))
            }
        }
    }

    fn lower_native_vec_from_raw_parts(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [ptr_v, len_v, cap_v] = args else {
            return Ok(None);
        };
        let ptr = self.expr_of(*ptr_v)?;
        let len = self.expr_of(*len_v)?;
        let cap = self.expr_of(*cap_v)?;
        match info.storage {
            NativeVecStorage::Zst => {
                let mut setup = Vec::new();
                if !jsast::is_droppable(&ptr) {
                    setup.push(jsast::expr_stmt(ptr));
                }
                if !jsast::is_droppable(&cap) {
                    setup.push(jsast::expr_stmt(cap));
                }
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![("buf", jsast::undefined()), ("len", len)]),
                )))
            }
            NativeVecStorage::Utf16Str => Err(super::super::decline(
                crate::jir::decline::OpClass::Call,
                "Vec::from_raw_parts on Utf16Str Vec<u16>",
            )),
            NativeVecStorage::TypedArray(kind) => Ok(Some(Lowered::value(call_rt(
                ShimHelper::NvFromRawTa,
                vec![ptr, len, cap, jsast::num(f64::from(kind.raw_tag()))],
            )))),
            NativeVecStorage::JsArray { .. } => Ok(Some(Lowered::value(call_rt(
                ShimHelper::NvFromRawArr,
                vec![ptr, len, cap, jsast::num(info.align as f64)],
            )))),
        }
    }

    fn lower_native_vec_slice_access(
        &mut self,
        info: &NativeVecInfo,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        if matches!(info.storage, NativeVecStorage::Utf16Str) {
            return match operation {
                StandardOperation::NativeVecAsSlice => {
                    let v = self.expr_of(*v_v)?;
                    Ok(Some(Lowered::value(jsast::member(v, "buf"))))
                }
                _ => Err(super::super::decline(
                    crate::jir::decline::OpClass::Call,
                    "forbidden capacity/raw/mut-slice op on Utf16Str Vec<u16>",
                )),
            };
        }
        let is_zst = matches!(info.storage, NativeVecStorage::Zst);
        match operation {
            StandardOperation::NativeVecCapacity => {
                if is_zst {
                    let ve = self.expr_of(*v_v)?;
                    let mut setup = Vec::new();
                    if !jsast::is_droppable(&ve) {
                        setup.push(jsast::expr_stmt(ve));
                    }
                    return Ok(Some(Lowered::Value(setup, jsast::num(4_294_967_295.0))));
                }
                let v = self.expr_of(*v_v)?;
                Ok(Some(Lowered::value(jsast::member(
                    jsast::member(v, "buf"),
                    "length",
                ))))
            }
            StandardOperation::NativeVecAsPtr | StandardOperation::NativeVecAsMutPtr => {
                if is_zst {
                    let ve = self.expr_of(*v_v)?;
                    let mut setup = Vec::new();
                    if !jsast::is_droppable(&ve) {
                        setup.push(jsast::expr_stmt(ve));
                    }
                    return Ok(Some(Lowered::Value(setup, jsast::num(info.align as f64))));
                }
                let v = self.expr_of(*v_v)?;
                Ok(Some(Lowered::value(ptr::slot(
                    jsast::member(v, "buf"),
                    jsast::num(0),
                ))))
            }
            StandardOperation::NativeVecAsSlice | StandardOperation::NativeVecAsMutSlice => {
                let mut setup = Vec::new();
                let v_expr = self.expr_of(*v_v)?;
                let v = self.bind_temp_if_needed(v_expr, &mut setup);
                let buf = if is_zst {
                    jsast::num(info.align as f64)
                } else {
                    jsast::member(v.clone(), "buf")
                };
                let slice = ptr::fat_slice(buf, jsast::num(0), jsast::member(v, "len"));
                Ok(Some(Lowered::Value(setup, slice)))
            }
            _ => unreachable!("matched in lower_native_vec_call"),
        }
    }

    fn lower_native_vec_capacity(
        &mut self,
        info: &NativeVecInfo,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        match operation {
            StandardOperation::NativeVecReserve | StandardOperation::NativeVecReserveExact => self
                .lower_native_vec_reserve(
                    info,
                    operation == StandardOperation::NativeVecReserveExact,
                    args,
                ),
            StandardOperation::NativeVecTryReserve
            | StandardOperation::NativeVecTryReserveExact => self.lower_native_vec_try_reserve(
                info,
                operation == StandardOperation::NativeVecTryReserveExact,
                args,
            ),
            StandardOperation::NativeVecShrinkTo | StandardOperation::NativeVecTryShrinkTo => self
                .lower_native_vec_shrink(
                    info,
                    operation == StandardOperation::NativeVecTryShrinkTo,
                    args,
                ),
            StandardOperation::NativeVecGrowOne => self.lower_native_vec_grow_one(info, args),
            _ => unreachable!("matched in lower_native_vec_call"),
        }
    }

    fn lower_native_vec_reserve(
        &mut self,
        info: &NativeVecInfo,
        exact: bool,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, used_v, add_v] = args else {
            return Ok(None);
        };
        let v = self.expr_of(*v_v)?;
        let used = self.expr_of(*used_v)?;
        let add = self.expr_of(*add_v)?;
        match info.storage {
            NativeVecStorage::Zst
            | NativeVecStorage::Utf16Str
            | NativeVecStorage::JsArray { packed: true, .. } => {
                let limit = if matches!(info.storage, NativeVecStorage::Zst) {
                    4_294_967_295.0
                } else {
                    info.max_elems as f64
                };
                let mut setup = Vec::new();
                if !jsast::is_droppable(&v) {
                    setup.push(jsast::expr_stmt(v));
                }
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        jsast::binary(jsast::BinOp::Add, used, add),
                        jsast::num(limit),
                    ),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::JsAbort,
                        vec![jsast::string("capacity overflow")],
                    ))],
                ));
                Ok(Some(Lowered::Done(setup)))
            }
            NativeVecStorage::TypedArray(kind) => {
                let mut setup = Vec::new();
                let v = self.bind_temp_if_needed(v, &mut setup);
                let used = self.bind_atom(&mut setup, used).into_expr();
                let add = self.bind_atom(&mut setup, add).into_expr();
                let call = call_rt(
                    kind.reserve_helper(),
                    vec![
                        v.clone(),
                        used.clone(),
                        add.clone(),
                        jsast::num(info.min_cap as f64),
                        Expr::Bool(exact),
                        jsast::num(info.max_elems as f64),
                    ],
                );
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        jsast::binary(jsast::BinOp::Add, used, add),
                        jsast::member(jsast::member(v, "buf"), "length"),
                    ),
                    vec![jsast::expr_stmt(call)],
                ));
                Ok(Some(Lowered::Done(setup)))
            }
            NativeVecStorage::JsArray { packed: false, .. } => {
                let mut setup = Vec::new();
                let v = self.bind_temp_if_needed(v, &mut setup);
                let used = self.bind_atom(&mut setup, used).into_expr();
                let add = self.bind_atom(&mut setup, add).into_expr();
                let call = call_rt(
                    ShimHelper::NvReserveArr,
                    vec![
                        v.clone(),
                        used.clone(),
                        add.clone(),
                        jsast::num(info.min_cap as f64),
                        Expr::Bool(exact),
                        jsast::num(info.max_elems as f64),
                    ],
                );
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::Gt,
                        jsast::binary(jsast::BinOp::Add, used, add),
                        jsast::member(jsast::member(v, "buf"), "length"),
                    ),
                    vec![jsast::expr_stmt(call)],
                ));
                Ok(Some(Lowered::Done(setup)))
            }
        }
    }

    fn lower_native_vec_try_reserve(
        &mut self,
        info: &NativeVecInfo,
        exact: bool,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, used_v, add_v] = args else {
            return Ok(None);
        };
        let v = self.expr_of(*v_v)?;
        let used = self.expr_of(*used_v)?;
        let add = self.expr_of(*add_v)?;
        match info.storage {
            NativeVecStorage::Zst
            | NativeVecStorage::Utf16Str
            | NativeVecStorage::JsArray { packed: true, .. } => {
                let limit = if matches!(info.storage, NativeVecStorage::Zst) {
                    4_294_967_295.0
                } else {
                    info.max_elems as f64
                };
                let mut setup = Vec::new();
                if !jsast::is_droppable(&v) {
                    setup.push(jsast::expr_stmt(v));
                }
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::binary(
                        jsast::BinOp::Le,
                        jsast::binary(jsast::BinOp::Add, used, add),
                        jsast::num(limit),
                    ),
                )))
            }
            NativeVecStorage::TypedArray(kind) => Ok(Some(Lowered::value(call_rt(
                ShimHelper::NvTryReserveTa,
                vec![
                    v,
                    used,
                    add,
                    jsast::num(info.min_cap as f64),
                    Expr::Bool(exact),
                    jsast::num(f64::from(kind.raw_tag())),
                    jsast::num(info.max_elems as f64),
                ],
            )))),
            NativeVecStorage::JsArray { packed: false, .. } => Ok(Some(Lowered::value(call_rt(
                ShimHelper::NvTryReserveArr,
                vec![
                    v,
                    used,
                    add,
                    jsast::num(info.min_cap as f64),
                    Expr::Bool(exact),
                    jsast::num(info.max_elems as f64),
                ],
            )))),
        }
    }

    fn lower_native_vec_shrink(
        &mut self,
        info: &NativeVecInfo,
        is_try: bool,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, target_v] = args else {
            return Ok(None);
        };
        let v = self.expr_of(*v_v)?;
        let target = self.expr_of(*target_v)?;
        let mut setup = Vec::new();
        match info.storage {
            NativeVecStorage::Zst
            | NativeVecStorage::Utf16Str
            | NativeVecStorage::JsArray { packed: true, .. } => {
                if !jsast::is_droppable(&v) {
                    setup.push(jsast::expr_stmt(v));
                }
                if !jsast::is_droppable(&target) {
                    setup.push(jsast::expr_stmt(target));
                }
            }
            NativeVecStorage::TypedArray(kind) => {
                setup.push(jsast::expr_stmt(call_rt(
                    ShimHelper::NvShrinkTa,
                    vec![v, target, jsast::num(f64::from(kind.raw_tag()))],
                )));
            }
            NativeVecStorage::JsArray { packed: false, .. } => {
                setup.push(jsast::expr_stmt(call_rt(
                    ShimHelper::NvShrinkArr,
                    vec![v, target, jsast::num(info.align as f64)],
                )));
            }
        }
        if is_try {
            Ok(Some(Lowered::Value(setup, Expr::Bool(true))))
        } else {
            Ok(Some(Lowered::Done(setup)))
        }
    }

    fn lower_native_vec_grow_one(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        let v = self.expr_of(*v_v)?;
        match info.storage {
            NativeVecStorage::Zst
            | NativeVecStorage::Utf16Str
            | NativeVecStorage::JsArray { packed: true, .. } => {
                let limit = if matches!(info.storage, NativeVecStorage::Zst) {
                    4_294_967_295.0
                } else {
                    info.max_elems as f64
                };
                Ok(Some(Lowered::Done(vec![jsast::if_(
                    jsast::binary(jsast::BinOp::Ge, jsast::member(v, "len"), jsast::num(limit)),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::JsAbort,
                        vec![jsast::string("capacity overflow")],
                    ))],
                )])))
            }
            NativeVecStorage::TypedArray(kind) => {
                Ok(Some(Lowered::Done(vec![jsast::expr_stmt(call_rt(
                    kind.grow_helper(),
                    vec![
                        v,
                        jsast::num(info.min_cap as f64),
                        jsast::num(info.max_elems as f64),
                    ],
                ))])))
            }
            NativeVecStorage::JsArray { packed: false, .. } => {
                Ok(Some(Lowered::Done(vec![jsast::expr_stmt(call_rt(
                    ShimHelper::NvGrowOneArr,
                    vec![
                        v,
                        jsast::num(info.min_cap as f64),
                        jsast::num(info.max_elems as f64),
                    ],
                ))])))
            }
        }
    }

    fn lower_native_vec_push(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v, val_v] = args else {
            return Ok(None);
        };
        let is_mut = operation == StandardOperation::NativeVecPushMut;
        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        let modular_ta_bits = if !is_mut {
            match info.storage {
                NativeVecStorage::TypedArray(TypedArrayKind::U8 | TypedArrayKind::I8) => Some(8),
                NativeVecStorage::TypedArray(TypedArrayKind::U16 | TypedArrayKind::I16) => Some(16),
                NativeVecStorage::TypedArray(TypedArrayKind::U32 | TypedArrayKind::I32) => Some(32),
                _ => None,
            }
        } else {
            None
        };
        let val_expr = if let Some(bits) = modular_ta_bits {
            self.expr_for_modular_ta_store(*val_v, bits)?
        } else {
            self.expr_of(*val_v)?
        };
        match info.storage {
            NativeVecStorage::Zst => {
                if !jsast::is_droppable(&val_expr) {
                    setup.push(jsast::expr_stmt(val_expr));
                }
                let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
                setup.push(bl);
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        l.clone(),
                        jsast::num(4_294_967_295.0),
                    ),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::JsAbort,
                        vec![jsast::string("capacity overflow")],
                    ))],
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v, "len"),
                    jsast::binary(jsast::BinOp::Add, l, jsast::num(1)),
                ));
                if is_mut {
                    Ok(Some(Lowered::Value(setup, jsast::num(info.align as f64))))
                } else {
                    Ok(Some(Lowered::Done(setup)))
                }
            }
            NativeVecStorage::Utf16Str => {
                if is_mut {
                    return Err(super::super::decline(
                        crate::jir::decline::OpClass::Call,
                        "Vec::push_mut on Utf16Str Vec<u16>",
                    ));
                }
                setup.push(jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(v.clone(), "buf"),
                    jsast::method_call(jsast::id("String"), "fromCharCode", vec![val_expr]),
                )));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(
                        jsast::BinOp::BitOr,
                        jsast::binary(jsast::BinOp::Add, jsast::member(v, "len"), jsast::num(1)),
                        jsast::num(0),
                    ),
                ));
                Ok(Some(Lowered::Done(setup)))
            }
            NativeVecStorage::JsArray {
                packed: true,
                tracked,
                ..
            } => {
                if !is_mut && !tracked {
                    let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                    setup.push(bb);
                    setup.push(jsast::expr_stmt(jsast::method_call(
                        b.clone(),
                        "push",
                        vec![val_expr],
                    )));
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::member(v, "len"),
                        jsast::member(b, "length"),
                    ));
                    return Ok(Some(Lowered::Done(setup)));
                }
                let val = self.bind_temp_if_needed(val_expr, &mut setup);
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                setup.push(bb);
                let (bl, l) = self.temp(jsast::member(b.clone(), "length"));
                setup.push(bl);
                if tracked {
                    // `nv_box_track_slot(b, l, val)` writes `b[l] = val` (appending at `b.length`
                    // with zero holes, preserving `PACKED_ELEMENTS` and `b.length === l + 1`) and
                    // registers `_boxes`, avoiding a redundant `b.push(val)` double-write.
                    setup.push(jsast::expr_stmt(call_rt(
                        ShimHelper::NvBoxTrackSlot,
                        vec![b.clone(), l.clone(), val.clone()],
                    )));
                } else {
                    setup.push(jsast::expr_stmt(jsast::method_call(
                        b.clone(),
                        "push",
                        vec![val.clone()],
                    )));
                }
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v, "len"),
                    jsast::binary(jsast::BinOp::Add, l.clone(), jsast::num(1)),
                ));
                if !is_mut {
                    return Ok(Some(Lowered::Done(setup)));
                }
                let Some(res) = op.result else {
                    return Ok(None);
                };
                let ret_ty = self.ty_of(res)?;
                let ret_expr = match self.table.pointer_form(ret_ty) {
                    Some(PointerForm::Thin) => val,
                    Some(PointerForm::Slot) => ptr::slot(b, l),
                    _ => return Ok(None),
                };
                Ok(Some(Lowered::Value(setup, ret_expr)))
            }
            NativeVecStorage::TypedArray(kind) => {
                let val = if is_mut {
                    self.bind_temp_if_needed(val_expr, &mut setup)
                } else {
                    val_expr
                };
                let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
                setup.push(bl);
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        l.clone(),
                        jsast::member(jsast::member(v.clone(), "buf"), "length"),
                    ),
                    vec![jsast::expr_stmt(call_rt(
                        kind.grow_helper(),
                        vec![
                            v.clone(),
                            jsast::num(info.min_cap as f64),
                            jsast::num(info.max_elems as f64),
                        ],
                    ))],
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::index(jsast::member(v.clone(), "buf"), l.clone()),
                    val.clone(),
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(jsast::BinOp::Add, l.clone(), jsast::num(1)),
                ));
                if !is_mut {
                    return Ok(Some(Lowered::Done(setup)));
                }
                let Some(res) = op.result else {
                    return Ok(None);
                };
                let ret_ty = self.ty_of(res)?;
                let ret_expr = match self.table.pointer_form(ret_ty) {
                    Some(PointerForm::Thin) => val,
                    Some(PointerForm::Slot) => ptr::slot(jsast::member(v, "buf"), l),
                    _ => return Ok(None),
                };
                Ok(Some(Lowered::Value(setup, ret_expr)))
            }
            NativeVecStorage::JsArray {
                packed: false,
                tracked,
                ..
            } => {
                let val = if is_mut || tracked {
                    self.bind_temp_if_needed(val_expr, &mut setup)
                } else {
                    val_expr
                };
                let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
                setup.push(bl);
                setup.push(jsast::if_(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        l.clone(),
                        jsast::member(jsast::member(v.clone(), "buf"), "length"),
                    ),
                    vec![jsast::expr_stmt(call_rt(
                        ShimHelper::NvGrowOneArr,
                        vec![
                            v.clone(),
                            jsast::num(info.min_cap as f64),
                            jsast::num(info.max_elems as f64),
                        ],
                    ))],
                ));
                if tracked {
                    setup.push(jsast::expr_stmt(call_rt(
                        ShimHelper::NvBoxTrackSlot,
                        vec![jsast::member(v.clone(), "buf"), l.clone(), val.clone()],
                    )));
                } else {
                    setup.push(jsast::assign_stmt(
                        jsast::AssignTarget::index(jsast::member(v.clone(), "buf"), l.clone()),
                        val.clone(),
                    ));
                }
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(jsast::BinOp::Add, l.clone(), jsast::num(1)),
                ));
                if !is_mut {
                    return Ok(Some(Lowered::Done(setup)));
                }
                let Some(res) = op.result else {
                    return Ok(None);
                };
                let ret_ty = self.ty_of(res)?;
                let ret_expr = match self.table.pointer_form(ret_ty) {
                    Some(PointerForm::Thin) => val,
                    Some(PointerForm::Slot) => ptr::slot(jsast::member(v, "buf"), l),
                    _ => return Ok(None),
                };
                Ok(Some(Lowered::Value(setup, ret_expr)))
            }
        }
    }

    fn lower_native_vec_pop(
        &mut self,
        op: &Op,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        let Some(res) = op.result else {
            return Ok(None);
        };
        let table = self.table;
        let ret_ty = self.ty_of(res)?;
        let peeled_ret = table.peeled(ret_ty);
        let Some(TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        }) = table.get(peeled_ret).map(|d| &d.kind)
        else {
            return Ok(None);
        };
        let mut none_idx = None;
        let mut some_info = None;
        for (i, var) in variants.iter().enumerate() {
            if var.fields.is_empty() {
                none_idx = Some(i as u32);
            } else if var.fields.len() == 1 {
                some_info = Some((
                    i as u32,
                    var.fields[mires_object::jir::types::FieldIdx(0)].key,
                ));
            }
        }
        let (Some(none_idx), Some((some_idx, some_key))) = (none_idx, some_info) else {
            return Ok(None);
        };
        let Some(none_expr) = value::enum_value(table, self.interns, ret_ty, none_idx, Vec::new())
        else {
            return Ok(None);
        };

        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        let res_name = self.alloc_temp();
        let res_id = jsast::id(res_name.clone());

        let mut some_body = Vec::new();
        let elem_expr = match info.storage {
            NativeVecStorage::JsArray { packed: true, .. } => {
                let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                some_body.push(bb);
                let (be, e) = self.temp(jsast::method_call(b.clone(), "pop", Vec::new()));
                some_body.push(be);
                some_body.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::member(b, "length"),
                ));
                e
            }
            storage => {
                let (bl, l) = self.temp(jsast::binary(
                    jsast::BinOp::Sub,
                    jsast::member(v.clone(), "len"),
                    jsast::num(1),
                ));
                some_body.push(bl);
                some_body.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    l.clone(),
                ));
                match storage {
                    NativeVecStorage::Zst => jsast::undefined(),
                    NativeVecStorage::Utf16Str => {
                        let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                        some_body.push(bb);
                        let (be, e) =
                            self.temp(jsast::method_call(b.clone(), "charCodeAt", vec![l.clone()]));
                        some_body.push(be);
                        some_body.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "buf"),
                            jsast::method_call(b, "slice", vec![jsast::num(0), l]),
                        ));
                        e
                    }
                    NativeVecStorage::JsArray {
                        needs_drop: true, ..
                    } => {
                        let (bb, b) = self.temp(jsast::member(v.clone(), "buf"));
                        some_body.push(bb);
                        let (be, e) = self.temp(jsast::index(b.clone(), l.clone()));
                        some_body.push(be);
                        some_body.push(jsast::assign_stmt(
                            jsast::AssignTarget::index(b, l),
                            jsast::undefined(),
                        ));
                        e
                    }
                    NativeVecStorage::TypedArray(_)
                    | NativeVecStorage::JsArray {
                        needs_drop: false, ..
                    } => {
                        let (be, e) = self.temp(jsast::index(jsast::member(v.clone(), "buf"), l));
                        some_body.push(be);
                        e
                    }
                }
            }
        };
        let some_fields = match value::key_name(self.interns, some_key) {
            Some(k) => vec![(k, elem_expr)],
            None => Vec::new(),
        };
        let Some(some_expr) = value::enum_value(table, self.interns, ret_ty, some_idx, some_fields)
        else {
            return Ok(None);
        };
        some_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(res_name.clone()),
            some_expr,
        ));

        setup.push(jsast::if_else(
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::member(v, "len"),
                jsast::num(0),
            ),
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(res_name),
                none_expr,
            )],
            some_body,
        ));
        Ok(Some(Lowered::Value(setup, res_id)))
    }

    fn lower_native_vec_into_boxed_slice(
        &mut self,
        info: &NativeVecInfo,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        let [v_v] = args else {
            return Ok(None);
        };
        if let Some(layout) = self.soa_vec_layout(info.vec_ty) {
            let v_expr = self.expr_of(*v_v)?;
            return Ok(Some(self.lower_soa_into_boxed_slice(layout, v_expr)));
        }
        if matches!(info.storage, NativeVecStorage::Utf16Str) {
            let v_expr = self.expr_of(*v_v)?;
            return Ok(Some(Lowered::value(jsast::member(v_expr, "buf"))));
        }
        let mut setup = Vec::new();
        let v_expr = self.expr_of(*v_v)?;
        let v = self.bind_temp_if_needed(v_expr, &mut setup);
        if matches!(info.storage, NativeVecStorage::Zst) {
            return Ok(Some(Lowered::Value(
                setup,
                ptr::fat_slice(
                    jsast::num(info.align as f64),
                    jsast::num(0),
                    jsast::member(v, "len"),
                ),
            )));
        }
        let (bl, l) = self.temp(jsast::member(v.clone(), "len"));
        setup.push(bl);
        let buf = match info.storage {
            NativeVecStorage::Zst | NativeVecStorage::Utf16Str => unreachable!("handled above"),
            NativeVecStorage::TypedArray(kind) => {
                let (bb, b) = self.temp(jsast::member(v, "buf"));
                setup.push(bb);
                let (bo, out) = self.temp(jsast::cond(
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::member(b.clone(), "length"),
                        l.clone(),
                    ),
                    b.clone(),
                    jsast::cond(
                        jsast::binary(jsast::BinOp::StrictEq, l.clone(), jsast::num(0)),
                        call_rt(
                            ShimHelper::NvEt,
                            vec![jsast::num(f64::from(kind.raw_tag()))],
                        ),
                        jsast::method_call(b, "slice", vec![jsast::num(0), l.clone()]),
                    ),
                ));
                setup.push(bo);
                out
            }
            NativeVecStorage::JsArray { packed: true, .. } => jsast::cond(
                jsast::binary(jsast::BinOp::StrictEq, l.clone(), jsast::num(0)),
                call_rt(ShimHelper::NvEa, vec![jsast::num(info.align as f64)]),
                jsast::member(v, "buf"),
            ),
            NativeVecStorage::JsArray { packed: false, .. } => {
                let b_name = self.alloc_temp();
                let b_id = jsast::id(b_name.clone());
                setup.push(jsast::if_else(
                    jsast::binary(jsast::BinOp::StrictEq, l.clone(), jsast::num(0)),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident(b_name.clone()),
                        call_rt(ShimHelper::NvEa, vec![jsast::num(info.align as f64)]),
                    )],
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident(b_name),
                            jsast::member(v, "buf"),
                        ),
                        jsast::if_(
                            jsast::binary(
                                jsast::BinOp::Gt,
                                jsast::member(b_id.clone(), "length"),
                                l.clone(),
                            ),
                            vec![jsast::assign_stmt(
                                jsast::AssignTarget::member(b_id.clone(), "length"),
                                l.clone(),
                            )],
                        ),
                    ],
                ));
                b_id
            }
        };
        Ok(Some(Lowered::Value(
            setup,
            ptr::fat_slice(buf, jsast::num(0), l),
        )))
    }

    /// Lowers lossless UTF-16 JS-string `Vec<u16>` and `&[u16]` standard operations when
    /// `Utf16StrPlan` is active (`self.utf16_str_enabled()`).
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all Utf16Str Vec<u16> and &[u16] standard operations in one place"
    )]
    pub(super) fn lower_utf16_str_vec_or_slice_call(
        &mut self,
        op: &Op,
        operation: StandardOperation,
        args: &[ValueId],
    ) -> Res<Option<Lowered>> {
        use crate::analysis::utf16_str::{
            is_u16_mut_slice_ref, is_u16_shared_slice_ref, is_u16_vec_ty, Utf16ReverseRange,
        };
        let table = self.table;
        let is_u16_vec_ref = |v: ValueId| -> Res<bool> {
            let ty = self.ty_of(v)?;
            Ok(value::pointee_of(table, ty).is_some_and(|p| is_u16_vec_ty(table, p)))
        };
        match operation {
            StandardOperation::VecTruncate => {
                let [v_v, n_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let v_e = self.expr_of(*v_v)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                let n_e = self.expr_of(*n_v)?;
                let n = self.bind_atom(&mut setup, n_e).into_expr();
                setup.push(jsast::if_(
                    jsast::binary(jsast::BinOp::Lt, n.clone(), jsast::member(v.clone(), "len")),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "buf"),
                            jsast::method_call(
                                jsast::member(v.clone(), "buf"),
                                "slice",
                                vec![jsast::num(0), n.clone()],
                            ),
                        ),
                        jsast::assign_stmt(jsast::AssignTarget::member(v, "len"), n),
                    ],
                ));
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::VecClear => {
                let [v_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let v_e = self.expr_of(*v_v)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "buf"),
                    jsast::string(""),
                ));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v, "len"),
                    jsast::num(0),
                ));
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::VecExtendFromSlice => {
                let [v_v, s_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let v_e = self.expr_of(*v_v)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                let s_e = self.expr_of(*s_v)?;
                let s = self.bind_atom(&mut setup, s_e).into_expr();
                setup.push(jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(v.clone(), "buf"),
                    s.clone(),
                )));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(
                        jsast::BinOp::BitOr,
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::member(v, "len"),
                            jsast::member(s, "length"),
                        ),
                        jsast::num(0),
                    ),
                ));
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::VecExtendFromVec => {
                let [v_v, o_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? {
                    return Ok(None);
                }
                let o_ty = self.ty_of(*o_v)?;
                if !is_u16_vec_ty(table, o_ty) {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let v_e = self.expr_of(*v_v)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                let o_e = self.expr_of(*o_v)?;
                let o = self.bind_atom(&mut setup, o_e).into_expr();
                setup.push(jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(v.clone(), "buf"),
                    jsast::member(o.clone(), "buf"),
                )));
                setup.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(v.clone(), "len"),
                    jsast::binary(
                        jsast::BinOp::BitOr,
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::member(v, "len"),
                            jsast::member(o, "len"),
                        ),
                        jsast::num(0),
                    ),
                ));
                Ok(Some(Lowered::Done(setup)))
            }
            StandardOperation::VecClone => {
                let [v_v] = args else {
                    return Ok(None);
                };
                if !is_u16_vec_ref(*v_v)? {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let v_e = self.expr_of(*v_v)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![
                        ("buf", jsast::member(v.clone(), "buf")),
                        ("len", jsast::member(v, "len")),
                    ]),
                )))
            }
            StandardOperation::SliceToVec => {
                let [s_v] = args else {
                    return Ok(None);
                };
                if !is_u16_shared_slice_ref(table, self.ty_of(*s_v)?) {
                    return Ok(None);
                }
                let mut setup = Vec::new();
                let s_e = self.expr_of(*s_v)?;
                let s = self.bind_atom(&mut setup, s_e).into_expr();
                Ok(Some(Lowered::Value(
                    setup,
                    jsast::object_of(vec![
                        ("buf", s.clone()),
                        ("len", jsast::member(s, "length")),
                    ]),
                )))
            }
            StandardOperation::SliceStartsWithU16 => {
                let [a_v, b_v] = args else {
                    return Ok(None);
                };
                let a = self.expr_of(*a_v)?;
                let b = self.expr_of(*b_v)?;
                Ok(Some(Lowered::value(jsast::method_call(
                    a,
                    "startsWith",
                    vec![b],
                ))))
            }
            StandardOperation::SliceEndsWithU16 => {
                let [a_v, b_v] = args else {
                    return Ok(None);
                };
                let a = self.expr_of(*a_v)?;
                let b = self.expr_of(*b_v)?;
                Ok(Some(Lowered::value(jsast::method_call(
                    a,
                    "endsWith",
                    vec![b],
                ))))
            }
            StandardOperation::SliceEqU16 => {
                let [a_v, b_v] = args else {
                    return Ok(None);
                };
                let a = self.expr_of(*a_v)?;
                let b = self.expr_of(*b_v)?;
                Ok(Some(Lowered::value(jsast::binary(
                    jsast::BinOp::StrictEq,
                    a,
                    b,
                ))))
            }
            StandardOperation::SliceCmpU16 => {
                let [a_v, b_v] = args else {
                    return Ok(None);
                };
                let Some(res) = op.result else {
                    return Ok(None);
                };
                let ordering_ty = self.ty_of(res)?;
                let variant = |name: &str| -> Option<Expr> {
                    let index = table
                        .variants(table.peeled(ordering_ty))
                        .iter()
                        .position(|v| value::variant_name(self.interns, v) == name)?;
                    value::enum_value(table, self.interns, ordering_ty, index as u32, Vec::new())
                };
                let (Some(less), Some(equal), Some(greater)) =
                    (variant("Less"), variant("Equal"), variant("Greater"))
                else {
                    return Ok(None);
                };
                let mut setup = Vec::new();
                let a_e = self.expr_of(*a_v)?;
                let a = self.bind_atom(&mut setup, a_e).into_expr();
                let b_e = self.expr_of(*b_v)?;
                let b = self.bind_atom(&mut setup, b_e).into_expr();
                // JS `<` compares UTF-16 code units lexicographically, matching `<[u16] as Ord>::cmp`
                // bit-for-bit (including lone surrogates and supplementary plane code units).
                let cmp = jsast::cond(
                    jsast::binary(jsast::BinOp::Lt, a.clone(), b.clone()),
                    less,
                    jsast::cond(jsast::binary(jsast::BinOp::StrictEq, a, b), equal, greater),
                );
                Ok(Some(Lowered::Value(setup, cmp)))
            }
            StandardOperation::SliceReverse => {
                let [ms_v] = args else {
                    return Ok(None);
                };
                if !is_u16_mut_slice_ref(table, self.ty_of(*ms_v)?) {
                    return Ok(None);
                }
                let Some(chain) = self.utf16_chains.reverse_chains.get(ms_v).copied() else {
                    return Err(super::super::decline(
                        crate::jir::decline::OpClass::Call,
                        "unmatched &[mut u16] SliceReverse under Utf16StrPlan",
                    ));
                };
                let mut setup = Vec::new();
                let v_e = self.expr_of(chain.vec_ref)?;
                let v = self.bind_atom(&mut setup, v_e).into_expr();
                match chain.range {
                    Utf16ReverseRange::Whole => {
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "buf"),
                            call_rt(
                                ShimHelper::UstrReverse,
                                vec![
                                    jsast::member(v.clone(), "buf"),
                                    jsast::num(0),
                                    jsast::member(v, "len"),
                                ],
                            ),
                        ));
                    }
                    Utf16ReverseRange::Dynamic { start, len } => {
                        let len_e = self.expr_of(len)?;
                        let (start_expr, end_expr) = if let Some(s_v) = start {
                            let s_e = self.expr_of(s_v)?;
                            let s = self.bind_atom(&mut setup, s_e).into_expr();
                            let end = jsast::binary(
                                jsast::BinOp::BitOr,
                                jsast::binary(jsast::BinOp::Add, s.clone(), len_e),
                                jsast::num(0),
                            );
                            (s, end)
                        } else {
                            (jsast::num(0), len_e)
                        };
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "buf"),
                            call_rt(
                                ShimHelper::UstrReverse,
                                vec![jsast::member(v, "buf"), start_expr, end_expr],
                            ),
                        ));
                    }
                    Utf16ReverseRange::ConstSubslice { from, to, from_end } => {
                        let end_expr = if from_end {
                            if to == 0 {
                                jsast::member(v.clone(), "len")
                            } else {
                                jsast::binary(
                                    jsast::BinOp::Sub,
                                    jsast::member(v.clone(), "len"),
                                    jsast::num(to as f64),
                                )
                            }
                        } else {
                            jsast::num(to as f64)
                        };
                        setup.push(jsast::assign_stmt(
                            jsast::AssignTarget::member(v.clone(), "buf"),
                            call_rt(
                                ShimHelper::UstrReverse,
                                vec![jsast::member(v, "buf"), jsast::num(from as f64), end_expr],
                            ),
                        ));
                    }
                }
                Ok(Some(Lowered::Done(setup)))
            }
            _ => Ok(None),
        }
    }
}

#[cfg(test)]
mod v6_2d_tests {
    use super::*;
    use crate::analysis::heap::HeapPlan;
    use mires_jir_ssa::repr::{FuncBuilder, RTerm};
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeTable};
    use mires_object::opts::Opts;

    fn run_resize_lowering(
        elem_kind: TypeKind,
        is_indirect: bool,
        packed_arr: bool,
    ) -> Option<String> {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let elem_ty = TypeId(2);
        let vec_ty = TypeId(3);
        let mut_vec_ty = TypeId(4);
        let usize_ty = TypeId(5);

        let base_js = |id: TypeId| JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
        };

        let table: &mut TypeTable = &mut interns.types;
        table.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(unit_ty),
        });
        let mut elem_js = base_js(elem_ty);
        elem_js.is_indirect = is_indirect;
        elem_js.needs_clone = is_indirect;
        table.insert(TypeDescriptor {
            id: elem_ty,
            name: None,
            kind: elem_kind,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: elem_js,
        });
        let vec_meta = mires_object::jir::types::StructMeta {
            candidate: mires_object::jir::types::StructCandidate::Vec(
                mires_object::jir::types::HeapAllocator::Global,
            ),
            ..mires_object::jir::types::StructMeta::default()
        };
        let mut vec_js = base_js(vec_ty);
        vec_js.is_indirect = true;
        table.insert(TypeDescriptor {
            id: vec_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                args: vec![elem_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: vec_meta,
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js: vec_js,
        });
        let mut ref_js = base_js(mut_vec_ty);
        ref_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: mut_vec_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: ref_js,
        });
        let mut usize_js = base_js(usize_ty);
        usize_js.shape =
            mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            });
        table.insert(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: usize_js,
        });

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![mut_vec_ty, usize_ty, elem_ty],
                result: unit_ty,
            },
        );
        let p_v = b.param(mut_vec_ty, OriginId(0));
        let p_nl = b.param(usize_ty, OriginId(0));
        let p_val = b.param(elem_ty, OriginId(0));
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();

        let opts = Opts::default();
        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let mut heap = HeapPlan::default().with_native_vec(true);
        if packed_arr {
            heap = heap.with_packed_arr_vec_types(std::collections::BTreeSet::from([vec_ty]));
        }
        let summary = ItemSummary::synthetic_available(JsName::from("test"), None);
        let _plans_1 = crate::lower::WholeProgramPlans {
            heap: &heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_1,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let lowered = cx
            .lower_native_vec_resize(&[p_v, p_nl, p_val])
            .expect("lowering must succeed")?;
        let Lowered::Done(stmts) = lowered else {
            panic!("expected Lowered::Done");
        };
        Some(jsast::stmt_to_string(&jsast::function(
            "resize_test",
            vec!["v".into(), "nl".into(), "val".into()],
            stmts,
        )))
    }

    #[test]
    fn vec_resize_lowers_copy_primitives_to_bulk_fill_and_skips_indirect_structs() {
        // 1. `Vec<bool>` capacity-Array -> `nv_reserve_arr` + `.buf.fill(val, ol, nl)`.
        let js_bool_cap = run_resize_lowering(TypeKind::Bool, false, false)
            .expect("Vec<bool> must lower to bulk fill");
        assert!(
            js_bool_cap.contains("nv_reserve_arr") && js_bool_cap.contains(".fill("),
            "expected nv_reserve_arr + .fill for Vec<bool>:\n{js_bool_cap}"
        );

        // 2. `Vec<bool>` packed-Array -> packed `.push(val)` loop on grow + shrink truncate!
        let js_bool_packed = run_resize_lowering(TypeKind::Bool, false, true)
            .expect("packed Vec<bool> must lower to packed push loop");
        assert!(
            js_bool_packed.contains(".push(")
                && js_bool_packed.contains(".buf.length =")
                && !js_bool_packed.contains(".fill("),
            "expected packed push loop + shrink length adjust for Vec<bool>:\n{js_bool_packed}"
        );

        // 3. `Vec<Struct>` (indirect) MUST NOT be intercepted (preserves clone/drop semantics).
        let indirect = run_resize_lowering(
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 99,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            true,
            false,
        );
        assert!(
            indirect.is_none(),
            "indirect Vec<Struct> must decline resize bulk fill"
        );
    }

    #[test]
    fn packed_tracked_native_vec_push_avoids_double_write() {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let elem_ty = TypeId(2);
        let vec_ty = TypeId(3);
        let mut_vec_ty = TypeId(4);

        let base_js = |id: TypeId| JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
        };

        let elem_def = DefinitionId {
            crate_id: 0,
            local_hash: 77,
        };
        let table: &mut TypeTable = &mut interns.types;
        table.insert(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(unit_ty),
        });
        let mut elem_js = base_js(elem_ty);
        elem_js.is_indirect = true;
        elem_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: elem_ty,
            name: None,
            kind: TypeKind::Adt {
                def: elem_def,
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: elem_js,
        });
        let mut vec_js = base_js(vec_ty);
        vec_js.is_indirect = true;
        table.insert(TypeDescriptor {
            id: vec_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                args: vec![elem_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: mires_object::index_vec::IndexVec::new(),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js: vec_js,
        });
        let mut ref_js = base_js(mut_vec_ty);
        ref_js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: mut_vec_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: ref_js,
        });

        let sig = Signature {
            arguments: vec![mut_vec_ty, elem_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        };
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 42,
                },
                instantiation: 0,
            },
            sig,
        );
        let entry = b.block();
        let v_arg = b.param(mut_vec_ty, OriginId(0));
        let x_arg = b.param(elem_ty, OriginId(0));
        b.terminate(entry, RTerm::Return(None));
        let func = b.finish();
        let mut plan = crate::lower::plan::Plan::default();
        plan.names.insert(v_arg, "v".to_owned());
        plan.names.insert(x_arg, "x".to_owned());
        let opts = Opts::default();
        let summary = ItemSummary::synthetic_available(JsName::from("test_push_tracked"), None);
        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_packed_arr_vec_types(std::collections::BTreeSet::from([vec_ty]))
            .with_boxed_defs(crate::analysis::heap::TrackedSet::Exact(
                std::collections::BTreeSet::from([elem_def]),
            ));
        let _plans_2 = crate::lower::WholeProgramPlans {
            heap: &heap,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_2,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let dummy_op = Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::Copy(v_arg),
        };
        let lowered = cx
            .lower_native_vec_call(&dummy_op, StandardOperation::NativeVecPush, &[v_arg, x_arg])
            .expect("push lowering")
            .expect("must lower NativeVecPush");
        let Lowered::Done(stmts) = lowered else {
            panic!("expected Lowered::Done");
        };
        let printed = jsast::program_to_string(&stmts);
        assert!(
            printed.contains("__rt.nv_box_track_slot(") && !printed.contains(".push("),
            "tracked packed NativeVec::push must write once via nv_box_track_slot without .push():\n{printed}"
        );
    }
}
