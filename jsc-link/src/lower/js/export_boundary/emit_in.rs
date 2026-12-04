//! JS → Rust value marshaling driven exhaustively by [`MarshalPlan`].

use rcgjs_object::jir::types::{
    AllocatorIdentity, EnumRepr, FieldDescriptor, TypeId, TypeKind, TypeTable, VariantDescriptor,
};
use rcgjs_object::jsast::{self, BinOp, Expr, Stmt, UnOp};

use super::classify::{
    field_key_str, find_map_entry_option, has_export_schema, is_str_ref_ty, is_string_key_ty,
    raw_vec_layout, string_vec_field, variant_wire_name, BoxInfo, Dir, MapEntriesInfo, MarshalPlan,
    MiresJsHashMapInfo, MiresJsHashSetInfo, OptionInfo, SetEntriesInfo,
};
use super::helpers::{is_plain_object_expr, is_uint8_array_expr, throw_type_error, MarshalEmitter};
use crate::lower::js::ast_util::TA_CTORS;
use crate::lower::js::value;

/// Precomputed element layout facts for native `Vec<T, Global>` JS→Rust conversion.
struct NativeVecElem {
    elem_ty: TypeId,
    is_zst: bool,
    elem_needs: bool,
    ta_kind: Option<u8>,
    tracked: bool,
}

impl MarshalEmitter<'_, '_> {
    pub(super) fn js_to_rust_plan(&mut self, expr: Expr, plan: &MarshalPlan<'_>) -> Expr {
        match plan {
            MarshalPlan::Identity | MarshalPlan::StdHashMap(_) | MarshalPlan::StdHashSet(_) => expr,
            MarshalPlan::CodecUnit => self.codec_unit_js_to_rust(expr),
            MarshalPlan::DisposableCallback {
                func_key,
                active_key,
            } => {
                let func_name = self.cx.interns.str(*func_key).unwrap_or("func");
                let active_name = self.cx.interns.str(*active_key).unwrap_or("active");
                if self.is_export_checked() {
                    let f_name = self.fresh("cb");
                    let f_id = jsast::id(f_name.clone());
                    let bad = jsast::binary(
                        BinOp::StrictNe,
                        jsast::unary(UnOp::TypeOf, f_id.clone()),
                        jsast::string("function"),
                    );
                    return jsast::call(
                        jsast::arrow_block(
                            vec![f_name],
                            vec![
                                jsast::if_(
                                    bad,
                                    vec![throw_type_error(jsast::string("expected function"))],
                                ),
                                jsast::ret(jsast::object(vec![
                                    (func_name.to_owned(), f_id),
                                    (active_name.to_owned(), jsast::boolean(true)),
                                ])),
                            ],
                        ),
                        vec![expr],
                    );
                }
                jsast::object(vec![
                    (func_name.to_owned(), expr),
                    (active_name.to_owned(), jsast::boolean(true)),
                ])
            }
            MarshalPlan::CodecBool => self.codec_bool_js_to_rust(expr),
            MarshalPlan::CodecInt {
                signed,
                bits,
                type_label,
            } => self.codec_int_js_to_rust(expr, *signed, *bits, type_label),
            MarshalPlan::CodecBigInt { signed, bits } => {
                if self.is_json_codec() {
                    self.codec_bigint_js_to_rust(expr, *signed, *bits)
                } else {
                    self.export_bigint_js_to_rust(expr, *signed, *bits)
                }
            }
            MarshalPlan::CodecFloat { bits } => self.codec_float_js_to_rust(expr, *bits),
            MarshalPlan::CodecChar => {
                if self.is_json_codec() {
                    self.codec_char_js_to_rust(expr)
                } else {
                    self.export_char_js_to_rust(expr)
                }
            }
            MarshalPlan::CodecHostCheck(kind) => self.codec_host_check_js_to_rust(expr, *kind),
            MarshalPlan::StrRef => self.str_ref_js_to_rust(expr),
            MarshalPlan::String { ty } => self.string_js_to_rust(expr, *ty),
            MarshalPlan::Vec {
                ty,
                elem_ty,
                is_global,
            } => self.vec_js_to_rust(expr, *ty, *elem_ty, *is_global),
            MarshalPlan::Box(info) => self.box_js_to_rust(expr, info),
            MarshalPlan::Option(opt) => self.option_js_to_rust(expr, opt),
            MarshalPlan::Slice { elem_ty } => self.slice_js_to_rust(expr, *elem_ty),
            MarshalPlan::MapEntries(info) => self.map_entries_js_to_rust(expr, info),
            MarshalPlan::SetEntries(info) => self.set_entries_js_to_rust(expr, info),
            MarshalPlan::HostHashMap(info) => {
                if self.is_json_codec() {
                    self.mires_js_hashmap_codec_js_to_rust(expr, info)
                } else {
                    self.mires_js_hashmap_export_js_to_rust(expr, info)
                }
            }
            MarshalPlan::HostHashSet(info) => self.mires_js_hashset_js_to_rust(expr, info),
            MarshalPlan::Tuple(elems) => {
                if self.is_json_codec() {
                    self.tuple_codec_js_to_rust(expr, elems)
                } else if self.is_export_checked() {
                    self.tuple_export_checked_js_to_rust(expr, elems)
                } else {
                    self.tuple_convert(expr, elems, Dir::JsToRust)
                }
            }
            MarshalPlan::Array { elem_ty, length } => {
                if self.is_json_codec() {
                    self.array_codec_js_to_rust(expr, *elem_ty, *length)
                } else if self.is_export_checked() {
                    self.array_export_checked_js_to_rust(expr, *elem_ty, *length)
                } else {
                    self.array_convert(expr, *elem_ty, Dir::JsToRust)
                }
            }
            MarshalPlan::Struct { ty, fields } => self.struct_js_to_rust(expr, *ty, fields),
            MarshalPlan::EnumNiche { repr, payload_ty } => {
                self.enum_niche_convert(expr, *repr, *payload_ty, Dir::JsToRust)
            }
            MarshalPlan::EnumFieldless {
                ty,
                variants,
                js_tag,
                ..
            } => self.enum_fieldless_js_to_rust(expr, *ty, variants, *js_tag),
            MarshalPlan::EnumTagged {
                ty,
                repr,
                variants,
                js_tag,
            } => self.enum_tagged_js_to_rust(expr, *ty, *repr, variants, js_tag),
            MarshalPlan::EnumCodec {
                ty,
                variants,
                tag_key,
                ..
            } => self.enum_codec_js_to_rust(expr, *ty, variants, *tag_key),
        }
    }

    fn str_ref_js_to_rust(&mut self, expr: Expr) -> Expr {
        if !self.is_json_codec() && !self.is_export_checked() {
            return self.cx.str_ref_in(expr);
        }
        let s_name = self.fresh("str");
        let s_id = jsast::id(s_name.clone());
        let bad = jsast::binary(
            BinOp::StrictNe,
            jsast::unary(UnOp::TypeOf, s_id.clone()),
            jsast::string("string"),
        );
        let ret = if self.convert_str_refs {
            self.cx.str_ref_in(s_id)
        } else {
            s_id
        };
        jsast::call(
            jsast::arrow_block(
                vec![s_name],
                vec![
                    jsast::if_(
                        bad,
                        vec![throw_type_error(jsast::string("expected string"))],
                    ),
                    jsast::ret(ret),
                ],
            ),
            vec![expr],
        )
    }

    fn box_js_to_rust(&mut self, expr: Expr, info: &BoxInfo) -> Expr {
        if info.is_zst {
            if self.is_json_codec() {
                let check = self.js_to_rust(expr, info.inner_ty);
                return jsast::seq(vec![check, jsast::num(info.elem_align as f64)]);
            }
            return jsast::num(info.elem_align as f64);
        }
        let val = self.js_to_rust(expr, info.inner_ty);
        let peeled_inner = self.cx.table.peeled(info.inner_ty);
        let is_indirect = self.cx.table.is_indirect(peeled_inner);
        let tracked = self
            .cx
            .heap
            .needs_box_tracking(self.cx.table, info.inner_ty)
            && is_indirect
            && value::is_slot_pointee(self.cx.table, peeled_inner);
        if self.cx.heap.typed_heap_enabled {
            if tracked {
                jsast::rt_call("t_box_new_tracked", vec![val])
            } else {
                rcgjs_object::ptr::slot(jsast::array(vec![val]), jsast::num(0))
            }
        } else {
            let x_name = self.fresh("x");
            let x_id = jsast::id(x_name.clone());
            let b_name = self.fresh("b");
            let b_id = jsast::id(b_name.clone());
            let p_name = self.fresh("p");
            let p_id = jsast::id(p_name.clone());
            let m_name = self.fresh("m");
            let m_id = jsast::id(m_name.clone());
            let mut stmts = vec![
                jsast::const_(b_name, jsast::array(vec![x_id.clone()])),
                jsast::const_(
                    p_name,
                    jsast::rt_call(
                        "_register",
                        vec![
                            b_id.clone(),
                            jsast::num(info.elem_size as f64),
                            jsast::boolean(false),
                        ],
                    ),
                ),
                jsast::const_(
                    m_name,
                    jsast::method_call(
                        jsast::member(jsast::id("__rt"), "_blocks"),
                        "get",
                        vec![b_id],
                    ),
                ),
            ];
            if info.elem_size != 1 {
                stmts.push(jsast::assign_stmt(
                    jsast::member(m_id.clone(), "es"),
                    jsast::num(info.elem_size as f64),
                ));
            } else if is_indirect {
                stmts.push(jsast::assign_stmt(
                    jsast::member(m_id.clone(), "ind1"),
                    jsast::boolean(true),
                ));
            }
            stmts.push(jsast::assign_stmt(
                jsast::member(m_id, "fresh"),
                jsast::boolean(false),
            ));
            if tracked {
                let cond = jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictNe, x_id.clone(), jsast::null()),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, x_id.clone()),
                            jsast::string("object"),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(jsast::id("__rt"), "_boxes"),
                        jsast::null(),
                    ),
                );
                stmts.push(jsast::if_(
                    cond,
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::member(jsast::id("__rt"), "_boxes"),
                        "set",
                        vec![x_id, p_id.clone()],
                    ))],
                ));
            }
            stmts.push(jsast::ret(p_id));
            jsast::call(jsast::arrow_block(vec![x_name], stmts), vec![val])
        }
    }

    fn option_js_to_rust(&mut self, expr: Expr, opt: &OptionInfo) -> Expr {
        let Some(rust_none) = value::enum_value(
            self.cx.table,
            self.cx.interns,
            opt.ty,
            opt.none_idx,
            Vec::new(),
        ) else {
            return expr;
        };
        let json_codec = self.is_json_codec();
        self.bind_once(expr, "o", |this, v| {
            let inner = if !json_codec && this.cx.table.is_zst(opt.inner_ty) {
                jsast::undefined()
            } else {
                this.js_to_rust(v.clone(), opt.inner_ty)
            };
            let field_key = field_key_str(this.cx.interns, opt.some_field_key)
                .unwrap_or_else(|| "_0".to_owned());
            let Some(rust_some) = value::enum_value(
                this.cx.table,
                this.cx.interns,
                opt.ty,
                opt.some_idx,
                vec![(field_key, inner)],
            ) else {
                return v;
            };
            let is_nullish = jsast::binary(BinOp::Eq, v, jsast::null());
            jsast::cond(is_nullish, rust_none, rust_some)
        })
    }

    fn string_js_to_rust(&mut self, expr: Expr, str_ty: TypeId) -> Expr {
        if self.is_json_codec() || self.is_export_checked() {
            let s_name = self.fresh("str");
            let s_id = jsast::id(s_name.clone());
            let bad = jsast::binary(
                BinOp::StrictNe,
                jsast::unary(UnOp::TypeOf, s_id.clone()),
                jsast::string("string"),
            );
            let conv = self.string_js_to_rust_unchecked(s_id, str_ty);
            return jsast::call(
                jsast::arrow_block(
                    vec![s_name],
                    vec![
                        jsast::if_(
                            bad,
                            vec![throw_type_error(jsast::string("expected string"))],
                        ),
                        jsast::ret(conv),
                    ],
                ),
                vec![expr],
            );
        }
        self.string_js_to_rust_unchecked(expr, str_ty)
    }

    fn string_js_to_rust_unchecked(&mut self, expr: Expr, str_ty: TypeId) -> Expr {
        if self.cx.heap.native_string_enabled {
            let v_name = self.fresh("v");
            let s_name = self.fresh("s");
            let s_id = jsast::id(s_name.clone());
            let encoded = jsast::rt_call("bstr_in", vec![jsast::id(v_name.clone())]);
            let obj = jsast::object_of(vec![
                ("s", s_id.clone()),
                ("cap", jsast::member(s_id, "length")),
            ]);
            return jsast::call(
                jsast::arrow_block(
                    vec![v_name],
                    vec![jsast::const_(s_name, encoded), jsast::ret(obj)],
                ),
                vec![expr],
            );
        }

        let (vec_key, vec_ty_opt, str_extras) =
            string_vec_field(self.cx.table, self.cx.interns, str_ty);
        let wrap_string = |vec_expr: Expr| {
            let mut entries = vec![(vec_key.clone(), vec_expr)];
            for key in &str_extras {
                entries.push((key.clone(), jsast::undefined()));
            }
            jsast::object(entries)
        };

        let bytes_call = if self.cx.bstr {
            jsast::rt_call(
                "bstr_bytes_mut",
                vec![jsast::rt_call("bstr_in", vec![expr])],
            )
        } else {
            jsast::rt_call("str_bytes_mut", vec![expr])
        };

        let use_native_vec = self.cx.heap.native_vec_enabled
            && vec_ty_opt.is_none_or(|vt| {
                self.cx
                    .table
                    .get(self.cx.table.peeled(vt))
                    .is_none_or(|d| d.meta.allocator != AllocatorIdentity::Custom)
            });

        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        let vec_expr = if use_native_vec {
            let buf_expr = if self.cx.bstr {
                // `bstr_bytes_mut` already returns a fresh `Uint8Array`.
                jsast::member(b_id.clone(), rcgjs_object::ptr::BUF)
            } else {
                // `str_bytes_mut` returns a fresh plain JS `Array`; native `Vec<u8>` uses `Uint8Array`.
                jsast::new(
                    jsast::id("Uint8Array"),
                    vec![jsast::member(b_id.clone(), rcgjs_object::ptr::BUF)],
                )
            };
            jsast::object_of(vec![
                ("buf", buf_expr),
                ("len", jsast::member(b_id, rcgjs_object::ptr::LEN)),
            ])
        } else {
            let layout = vec_ty_opt.map_or_else(
                || raw_vec_layout(self.cx.table, self.cx.interns, str_ty),
                |vt| raw_vec_layout(self.cx.table, self.cx.interns, vt),
            );
            let len_expr = jsast::member(b_id.clone(), rcgjs_object::ptr::LEN);
            let buf_expr = if self.cx.bstr && !self.cx.heap.typed_heap_enabled {
                // RawVec debug `realloc` sets `active.length`, which requires a plain JS `Array`.
                jsast::method_call(
                    jsast::id("Array"),
                    "from",
                    vec![jsast::member(b_id, rcgjs_object::ptr::BUF)],
                )
            } else {
                jsast::member(b_id, rcgjs_object::ptr::BUF)
            };
            let non_empty_ptr = if self.cx.heap.typed_heap_enabled {
                rcgjs_object::ptr::slot(buf_expr, jsast::num(0))
            } else {
                jsast::rt_call(
                    "_register",
                    vec![buf_expr, len_expr.clone(), jsast::boolean(false)],
                )
            };
            let ptr_expr = jsast::cond(
                jsast::binary(BinOp::StrictEq, len_expr.clone(), jsast::num(0)),
                jsast::num(1),
                non_empty_ptr,
            );
            layout.build_object(ptr_expr, len_expr.clone(), len_expr)
        };
        jsast::call(
            jsast::arrow(vec![b_name], wrap_string(vec_expr)),
            vec![bytes_call],
        )
    }

    fn vec_js_to_rust(
        &mut self,
        expr: Expr,
        vec_ty: TypeId,
        elem_ty: TypeId,
        is_global: bool,
    ) -> Expr {
        let elem_desc = self.cx.table.get(elem_ty);
        let is_zst = elem_desc.is_some_and(|d| d.layout.zst);
        let elem_size = elem_desc.and_then(|d| d.layout.size).unwrap_or(1).max(1);
        let elem_align = elem_desc.and_then(|d| d.layout.align).unwrap_or(1).max(1);
        let elem_needs = !is_zst && self.needs_js_to_rust_value(elem_ty);
        let ta_kind = if is_zst {
            None
        } else {
            crate::analysis::heap::native_vec_ta_kind(self.cx.table, self.cx.interns, elem_ty)
        };
        let peeled_elem = self.cx.table.peeled(elem_ty);
        let tracked = !is_zst
            && ta_kind.is_none()
            && self.cx.heap.needs_box_tracking(self.cx.table, elem_ty)
            && self.cx.table.is_indirect(peeled_elem)
            && value::is_slot_pointee(self.cx.table, peeled_elem);

        let elem_info = NativeVecElem {
            elem_ty,
            is_zst,
            elem_needs,
            ta_kind,
            tracked,
        };
        if self.is_json_codec() {
            return self
                .vec_codec_js_to_rust(expr, vec_ty, is_global, elem_info, elem_size, elem_align);
        }
        if self.is_export_checked() {
            return self.vec_export_checked_js_to_rust(
                expr, vec_ty, is_global, elem_info, elem_size, elem_align,
            );
        }
        if self.cx.heap.native_vec_enabled && is_global {
            return self.native_vec_js_to_rust(expr, elem_info);
        }

        let layout = raw_vec_layout(self.cx.table, self.cx.interns, vec_ty);
        let a_name = self.fresh("a");
        let n_name = self.fresh("n");
        let a_id = jsast::id(a_name.clone());
        let n_id = jsast::id(n_name.clone());
        let mut stmts = vec![jsast::const_(n_name, jsast::member(a_id.clone(), "length"))];
        if is_zst {
            stmts.push(jsast::ret(layout.build_object(
                jsast::num(elem_align as f64),
                jsast::num(0),
                n_id,
            )));
            return jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr]);
        }

        let p_name = self.fresh("p");
        let p_id = jsast::id(p_name.clone());
        stmts.push(jsast::let_(p_name, jsast::num(elem_align as f64)));

        let mut init_stmts = Vec::new();
        let b_id = if elem_needs {
            let ta_ctor = if self.cx.heap.typed_heap_enabled {
                ta_kind.map(|k| TA_CTORS[k as usize])
            } else {
                None
            };
            self.emit_mapped_vec_buf(&mut init_stmts, a_id, n_id.clone(), elem_ty, ta_ctor)
        } else {
            let b_name = self.fresh("b");
            let b_id = jsast::id(b_name.clone());
            let buf_init = if self.cx.heap.typed_heap_enabled {
                if let Some(k) = ta_kind {
                    jsast::new(jsast::id(TA_CTORS[k as usize]), vec![a_id])
                } else {
                    jsast::method_call(a_id, "slice", Vec::new())
                }
            } else {
                jsast::method_call(jsast::id("Array"), "from", vec![a_id])
            };
            init_stmts.push(jsast::const_(b_name, buf_init));
            b_id
        };
        if tracked {
            init_stmts.push(jsast::expr_stmt(jsast::rt_call(
                "nv_box_track_arr",
                vec![b_id.clone()],
            )));
        }
        if self.cx.heap.typed_heap_enabled {
            init_stmts.push(jsast::assign_stmt(
                p_id.clone(),
                rcgjs_object::ptr::slot(b_id, jsast::num(0)),
            ));
        } else {
            let total_bytes = if elem_size == 1 {
                n_id.clone()
            } else {
                jsast::binary(BinOp::Mul, n_id.clone(), jsast::num(elem_size as f64))
            };
            init_stmts.push(jsast::assign_stmt(
                p_id.clone(),
                jsast::rt_call(
                    "_register",
                    vec![b_id.clone(), total_bytes, jsast::boolean(false)],
                ),
            ));
            let m_name = self.fresh("m");
            let m_id = jsast::id(m_name.clone());
            init_stmts.push(jsast::const_(
                m_name,
                jsast::method_call(
                    jsast::member(jsast::id("__rt"), "_blocks"),
                    "get",
                    vec![b_id],
                ),
            ));
            if elem_size != 1 {
                init_stmts.push(jsast::assign_stmt(
                    jsast::member(m_id.clone(), "es"),
                    jsast::num(elem_size as f64),
                ));
            }
            init_stmts.push(jsast::assign_stmt(
                jsast::member(m_id, "fresh"),
                jsast::boolean(false),
            ));
        }
        stmts.push(jsast::if_(
            jsast::binary(BinOp::Gt, n_id.clone(), jsast::num(0)),
            init_stmts,
        ));
        stmts.push(jsast::ret(layout.build_object(p_id, n_id.clone(), n_id)));
        jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr])
    }

    fn vec_codec_js_to_rust(
        &mut self,
        expr: Expr,
        vec_ty: TypeId,
        is_global: bool,
        info: NativeVecElem,
        elem_size: u64,
        elem_align: u64,
    ) -> Expr {
        let a_name = self.fresh("a");
        let a_id = jsast::id(a_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());
        let mut stmts = vec![
            jsast::if_(
                jsast::not(jsast::method_call(
                    jsast::id("Array"),
                    "isArray",
                    vec![a_id.clone()],
                )),
                vec![throw_type_error(jsast::string("expected array"))],
            ),
            jsast::const_(n_name, jsast::member(a_id.clone(), "length")),
        ];

        if self.cx.heap.native_vec_enabled && is_global {
            if info.is_zst {
                let (loop_stmts, _) =
                    self.decode_array_loop_codec(a_id, n_id.clone(), info.elem_ty, false);
                stmts.extend(loop_stmts);
                stmts.push(jsast::ret(jsast::object_of(vec![
                    ("buf", jsast::undefined()),
                    ("len", n_id),
                ])));
                return jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr]);
            }
            let (loop_stmts, out_id) =
                self.decode_array_loop_codec(a_id, n_id.clone(), info.elem_ty, true);
            stmts.extend(loop_stmts);
            let mapped = out_id.expect("collect_out is true");
            let mut buf = match info.ta_kind {
                Some(k) => jsast::new(jsast::id(TA_CTORS[k as usize]), vec![mapped]),
                None => mapped,
            };
            if info.tracked {
                buf = jsast::rt_call("nv_box_track_arr", vec![buf]);
            }
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("buf", buf),
                ("len", n_id),
            ])));
            return jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr]);
        }

        self.raw_vec_codec_js_to_rust(
            expr, a_name, a_id, n_id, stmts, vec_ty, info, elem_size, elem_align,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "continues RawVec codec lowering with pre-bound array/length locals"
    )]
    fn raw_vec_codec_js_to_rust(
        &mut self,
        expr: Expr,
        a_name: String,
        a_id: Expr,
        n_id: Expr,
        mut stmts: Vec<Stmt>,
        vec_ty: TypeId,
        info: NativeVecElem,
        elem_size: u64,
        elem_align: u64,
    ) -> Expr {
        let layout = raw_vec_layout(self.cx.table, self.cx.interns, vec_ty);
        if info.is_zst {
            let (loop_stmts, _) =
                self.decode_array_loop_codec(a_id, n_id.clone(), info.elem_ty, false);
            stmts.extend(loop_stmts);
            stmts.push(jsast::ret(layout.build_object(
                jsast::num(elem_align as f64),
                jsast::num(0),
                n_id,
            )));
            return jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr]);
        }

        let p_name = self.fresh("p");
        let p_id = jsast::id(p_name.clone());
        stmts.push(jsast::let_(p_name, jsast::num(elem_align as f64)));

        let (mut init_stmts, out_id) =
            self.decode_array_loop_codec(a_id, n_id.clone(), info.elem_ty, true);
        let mapped = out_id.expect("collect_out is true");
        let buf_init = if self.cx.heap.typed_heap_enabled {
            match info.ta_kind {
                Some(k) => jsast::new(jsast::id(TA_CTORS[k as usize]), vec![mapped]),
                None => mapped,
            }
        } else {
            mapped
        };
        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        init_stmts.push(jsast::const_(b_name, buf_init));
        if info.tracked {
            init_stmts.push(jsast::expr_stmt(jsast::rt_call(
                "nv_box_track_arr",
                vec![b_id.clone()],
            )));
        }
        if self.cx.heap.typed_heap_enabled {
            init_stmts.push(jsast::assign_stmt(
                p_id.clone(),
                rcgjs_object::ptr::slot(b_id, jsast::num(0)),
            ));
        } else {
            let total_bytes = if elem_size == 1 {
                n_id.clone()
            } else {
                jsast::binary(BinOp::Mul, n_id.clone(), jsast::num(elem_size as f64))
            };
            init_stmts.push(jsast::assign_stmt(
                p_id.clone(),
                jsast::rt_call(
                    "_register",
                    vec![b_id.clone(), total_bytes, jsast::boolean(false)],
                ),
            ));
            let m_name = self.fresh("m");
            let m_id = jsast::id(m_name.clone());
            init_stmts.push(jsast::const_(
                m_name,
                jsast::method_call(
                    jsast::member(jsast::id("__rt"), "_blocks"),
                    "get",
                    vec![b_id],
                ),
            ));
            if elem_size != 1 {
                init_stmts.push(jsast::assign_stmt(
                    jsast::member(m_id.clone(), "es"),
                    jsast::num(elem_size as f64),
                ));
            }
            init_stmts.push(jsast::assign_stmt(
                jsast::member(m_id, "fresh"),
                jsast::boolean(false),
            ));
        }
        stmts.push(jsast::if_(
            jsast::binary(BinOp::Gt, n_id.clone(), jsast::num(0)),
            init_stmts,
        ));
        stmts.push(jsast::ret(layout.build_object(p_id, n_id.clone(), n_id)));
        jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr])
    }

    fn vec_export_checked_js_to_rust(
        &mut self,
        expr: Expr,
        vec_ty: TypeId,
        is_global: bool,
        info: NativeVecElem,
        elem_size: u64,
        elem_align: u64,
    ) -> Expr {
        let allow_u8 = is_u8_ty(self.cx.table, info.elem_ty);
        let a_name = self.fresh("a");
        let a_id = jsast::id(a_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());
        let u8_flag = if allow_u8 {
            Some(self.fresh("u8"))
        } else {
            None
        };
        let mut stmts = Vec::new();
        if let Some(u8_name) = &u8_flag {
            let u8_id = jsast::id(u8_name.clone());
            stmts.push(jsast::const_(
                u8_name.clone(),
                is_uint8_array_expr(a_id.clone()),
            ));
            let invalid = jsast::binary(
                BinOp::And,
                jsast::not(u8_id),
                jsast::not(jsast::method_call(
                    jsast::id("Array"),
                    "isArray",
                    vec![a_id.clone()],
                )),
            );
            stmts.push(jsast::if_(
                invalid,
                vec![throw_type_error(jsast::string(
                    "expected array or Uint8Array",
                ))],
            ));
        } else {
            stmts.push(jsast::if_(
                jsast::not(jsast::method_call(
                    jsast::id("Array"),
                    "isArray",
                    vec![a_id.clone()],
                )),
                vec![throw_type_error(jsast::string("expected array"))],
            ));
        }
        stmts.push(jsast::const_(n_name, jsast::member(a_id.clone(), "length")));

        if self.cx.heap.native_vec_enabled && is_global {
            if info.is_zst {
                stmts.push(jsast::ret(jsast::object_of(vec![
                    ("buf", jsast::undefined()),
                    ("len", n_id),
                ])));
                return jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr]);
            }
            let buf = self.emit_checked_vec_buf(
                &mut stmts,
                a_id,
                n_id.clone(),
                &info,
                u8_flag.as_deref(),
                true,
            );
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("buf", buf),
                ("len", n_id),
            ])));
            return jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr]);
        }

        let layout = raw_vec_layout(self.cx.table, self.cx.interns, vec_ty);
        if info.is_zst {
            stmts.push(jsast::ret(layout.build_object(
                jsast::num(elem_align as f64),
                jsast::num(0),
                n_id,
            )));
            return jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr]);
        }

        let p_name = self.fresh("p");
        let p_id = jsast::id(p_name.clone());
        stmts.push(jsast::let_(p_name, jsast::num(elem_align as f64)));
        let mut init_stmts = Vec::new();
        let b_id = self.emit_checked_vec_buf(
            &mut init_stmts,
            a_id,
            n_id.clone(),
            &info,
            u8_flag.as_deref(),
            self.cx.heap.typed_heap_enabled,
        );
        self.append_raw_vec_buf_register(
            &mut init_stmts,
            b_id,
            p_id.clone(),
            n_id.clone(),
            elem_size,
        );
        stmts.push(jsast::if_(
            jsast::binary(BinOp::Gt, n_id.clone(), jsast::num(0)),
            init_stmts,
        ));
        stmts.push(jsast::ret(layout.build_object(p_id, n_id.clone(), n_id)));
        jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr])
    }

    /// Emits a tight `while` loop converting elements `0..n_id` from `a_id` into either a
    /// pre-sized `TypedArray` (`new TA(n)`) or a `PACKED` JS array literal (`[]` + `.push(...)`),
    /// avoiding closure allocation and intermediate `.map(...)` arrays.
    fn emit_mapped_vec_buf(
        &mut self,
        stmts: &mut Vec<Stmt>,
        a_id: Expr,
        n_id: Expr,
        elem_ty: TypeId,
        ta_ctor: Option<&'static str>,
    ) -> Expr {
        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        let e_name = self.fresh("e");
        let e_id = jsast::id(e_name.clone());
        let converted = self.js_to_rust(e_id, elem_ty);
        let elem_bind = jsast::const_(e_name, jsast::index(a_id, i_id.clone()));
        let inc = jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        ));
        if let Some(ctor) = ta_ctor {
            stmts.push(jsast::const_(
                b_name,
                jsast::new(jsast::id(ctor), vec![n_id.clone()]),
            ));
            stmts.push(jsast::let_(i_name, jsast::num(0)));
            stmts.push(jsast::while_(
                jsast::binary(BinOp::Lt, i_id.clone(), n_id),
                vec![
                    elem_bind,
                    jsast::assign_stmt(jsast::index(b_id.clone(), i_id), converted),
                    inc,
                ],
            ));
        } else {
            stmts.push(jsast::const_(b_name, jsast::array(Vec::new())));
            stmts.push(jsast::let_(i_name, jsast::num(0)));
            stmts.push(jsast::while_(
                jsast::binary(BinOp::Lt, i_id, n_id),
                vec![
                    elem_bind,
                    jsast::expr_stmt(jsast::method_call(b_id.clone(), "push", vec![converted])),
                    inc,
                ],
            ));
        }
        b_id
    }

    fn emit_checked_vec_buf(
        &mut self,
        stmts: &mut Vec<Stmt>,
        a_id: Expr,
        n_id: Expr,
        info: &NativeVecElem,
        u8_flag: Option<&str>,
        allow_typed_array: bool,
    ) -> Expr {
        let ta_ctor = if allow_typed_array {
            info.ta_kind.map(|k| TA_CTORS[k as usize])
        } else {
            None
        };
        let b_id = if let Some(u8_name) = u8_flag {
            let b_name = self.fresh("b");
            let b_id = jsast::id(b_name.clone());
            let from_u8 = if ta_ctor.is_some() {
                jsast::new(jsast::id("Uint8Array"), vec![a_id.clone()])
            } else {
                jsast::method_call(jsast::id("Array"), "from", vec![a_id.clone()])
            };
            let mut else_stmts = Vec::new();
            let tmp_id =
                self.emit_mapped_vec_buf(&mut else_stmts, a_id, n_id, info.elem_ty, ta_ctor);
            else_stmts.push(jsast::assign_stmt(b_id.clone(), tmp_id));
            stmts.push(jsast::let_(b_name, jsast::undefined()));
            stmts.push(jsast::if_else(
                jsast::id(u8_name.to_owned()),
                vec![jsast::assign_stmt(b_id.clone(), from_u8)],
                else_stmts,
            ));
            b_id
        } else if info.elem_needs {
            self.emit_mapped_vec_buf(stmts, a_id, n_id, info.elem_ty, ta_ctor)
        } else {
            let b_name = self.fresh("b");
            let b_id = jsast::id(b_name.clone());
            let buf_init = match ta_ctor {
                Some(ctor) => jsast::new(jsast::id(ctor), vec![a_id]),
                None if allow_typed_array => jsast::method_call(a_id, "slice", Vec::new()),
                None => jsast::method_call(jsast::id("Array"), "from", vec![a_id]),
            };
            stmts.push(jsast::const_(b_name, buf_init));
            b_id
        };
        if info.tracked {
            stmts.push(jsast::expr_stmt(jsast::rt_call(
                "nv_box_track_arr",
                vec![b_id.clone()],
            )));
        }
        b_id
    }

    fn append_raw_vec_buf_register(
        &mut self,
        init_stmts: &mut Vec<Stmt>,
        b_id: Expr,
        p_id: Expr,
        n_id: Expr,
        elem_size: u64,
    ) {
        if self.cx.heap.typed_heap_enabled {
            init_stmts.push(jsast::assign_stmt(
                p_id,
                rcgjs_object::ptr::slot(b_id, jsast::num(0)),
            ));
            return;
        }
        let total_bytes = if elem_size == 1 {
            n_id
        } else {
            jsast::binary(BinOp::Mul, n_id, jsast::num(elem_size as f64))
        };
        init_stmts.push(jsast::assign_stmt(
            p_id,
            jsast::rt_call(
                "_register",
                vec![b_id.clone(), total_bytes, jsast::boolean(false)],
            ),
        ));
        let m_name = self.fresh("m");
        let m_id = jsast::id(m_name.clone());
        init_stmts.push(jsast::const_(
            m_name,
            jsast::method_call(
                jsast::member(jsast::id("__rt"), "_blocks"),
                "get",
                vec![b_id],
            ),
        ));
        if elem_size != 1 {
            init_stmts.push(jsast::assign_stmt(
                jsast::member(m_id.clone(), "es"),
                jsast::num(elem_size as f64),
            ));
        }
        init_stmts.push(jsast::assign_stmt(
            jsast::member(m_id, "fresh"),
            jsast::boolean(false),
        ));
    }

    fn native_vec_elem_info(&self, elem_ty: TypeId) -> NativeVecElem {
        let elem_desc = self.cx.table.get(elem_ty);
        let is_zst = elem_desc.is_some_and(|d| d.layout.zst);
        let elem_needs = !is_zst && self.needs_js_to_rust_value(elem_ty);
        let ta_kind = if is_zst {
            None
        } else {
            crate::analysis::heap::native_vec_ta_kind(self.cx.table, self.cx.interns, elem_ty)
        };
        let peeled_elem = self.cx.table.peeled(elem_ty);
        let tracked = !is_zst
            && ta_kind.is_none()
            && self.cx.heap.needs_box_tracking(self.cx.table, elem_ty)
            && self.cx.table.is_indirect(peeled_elem)
            && value::is_slot_pointee(self.cx.table, peeled_elem);
        NativeVecElem {
            elem_ty,
            is_zst,
            elem_needs,
            ta_kind,
            tracked,
        }
    }

    fn native_vec_empty_buf(ta_kind: Option<u8>) -> Expr {
        match ta_kind {
            Some(k) => jsast::new(jsast::id(TA_CTORS[k as usize]), vec![jsast::num(0)]),
            None => jsast::array(Vec::new()),
        }
    }

    fn native_vec_alloc_buf(ta_kind: Option<u8>, len: Expr) -> Expr {
        match ta_kind {
            Some(k) => jsast::new(jsast::id(TA_CTORS[k as usize]), vec![len]),
            None => jsast::new(jsast::id("Array"), vec![len]),
        }
    }

    fn native_vec_js_to_rust(&mut self, expr: Expr, info: NativeVecElem) -> Expr {
        if !info.is_zst && info.elem_needs {
            let a_name = self.fresh("a");
            let a_id = jsast::id(a_name.clone());
            let n_name = self.fresh("n");
            let n_id = jsast::id(n_name.clone());
            let mut stmts = vec![jsast::const_(n_name, jsast::member(a_id.clone(), "length"))];
            let ta_ctor = info.ta_kind.map(|k| TA_CTORS[k as usize]);
            let b_id =
                self.emit_mapped_vec_buf(&mut stmts, a_id, n_id.clone(), info.elem_ty, ta_ctor);
            if info.tracked {
                stmts.push(jsast::expr_stmt(jsast::rt_call(
                    "nv_box_track_arr",
                    vec![b_id.clone()],
                )));
            }
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("buf", b_id),
                ("len", n_id),
            ])));
            return jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr]);
        }
        self.bind_once(expr, "a", |_this, a| {
            if info.is_zst {
                return jsast::object_of(vec![
                    ("buf", jsast::undefined()),
                    ("len", jsast::member(a, "length")),
                ]);
            }
            let len = jsast::member(a.clone(), "length");
            let mut buf = match info.ta_kind {
                Some(k) => jsast::new(jsast::id(TA_CTORS[k as usize]), vec![a]),
                None => jsast::method_call(a, "slice", Vec::new()),
            };
            if info.tracked {
                buf = jsast::rt_call("nv_box_track_arr", vec![buf]);
            }
            jsast::object_of(vec![("buf", buf), ("len", len)])
        })
    }

    fn map_entries_js_to_rust(&mut self, expr: Expr, info: &MapEntriesInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        let key_is_bstr_str = self.cx.converts_str_refs()
            && !self.convert_str_refs
            && is_str_ref_ty(self.cx.table, info.key_ty);
        let pair_is_plain_tuple = !self.cx.table.is_zst(info.pair_ty)
            && !self.cx.table.is_zst(info.key_ty)
            && !self.cx.table.is_zst(info.val_ty)
            && self
                .cx
                .table
                .get(info.pair_ty)
                .and_then(|d| d.js.transparent)
                .is_none()
            && matches!(
                self.cx
                    .table
                    .get(self.cx.table.peeled(info.pair_ty))
                    .map(|d| &d.kind),
                Some(TypeKind::Tuple(elems)) if elems.len() == 2
            );
        if !self.is_export_checked()
            && !self.is_json_codec()
            && self.cx.heap.native_vec_enabled
            && info.is_global
            && pair_is_plain_tuple
        {
            return self.native_map_entries_js_to_rust(expr, info, string_key, key_is_bstr_str);
        }
        let entries_expr = if self.is_export_checked() {
            let m_name = self.fresh("m");
            let m_id = jsast::id(m_name.clone());
            let guard = map_container_guard_stmt(&m_id, string_key);
            jsast::call(
                jsast::arrow_block(
                    vec![m_name],
                    vec![guard, jsast::ret(map_entries_array_expr(m_id, string_key))],
                ),
                vec![expr],
            )
        } else {
            self.bind_once(expr, "m", |_, v| map_entries_array_expr(v, string_key))
        };
        let entries_expr = if key_is_bstr_str {
            let p_name = self.fresh("p");
            let p_id = jsast::id(p_name.clone());
            let k_conv = self
                .cx
                .str_ref_in(jsast::index(p_id.clone(), jsast::num(0)));
            let pair = jsast::array(vec![k_conv, jsast::index(p_id, jsast::num(1))]);
            jsast::method_call(entries_expr, "map", vec![jsast::arrow(vec![p_name], pair)])
        } else {
            entries_expr
        };
        self.vec_js_to_rust(entries_expr, info.vec_ty, info.pair_ty, info.is_global)
    }

    fn native_map_entries_js_to_rust(
        &mut self,
        expr: Expr,
        info: &MapEntriesInfo,
        string_key: bool,
        key_is_bstr_str: bool,
    ) -> Expr {
        let pair_info = self.native_vec_elem_info(info.pair_ty);
        let wrap_buf = |out: Expr| -> Expr {
            if pair_info.tracked {
                jsast::rt_call("nv_box_track_arr", vec![out])
            } else {
                out
            }
        };
        let empty_ret = || {
            jsast::ret(jsast::object_of(vec![
                ("buf", jsast::array(Vec::new())),
                ("len", jsast::num(0)),
            ]))
        };
        let convert_pair = |this: &mut Self, k_raw: Expr, v_raw: Expr| -> Expr {
            let k_in = if key_is_bstr_str {
                this.cx.str_ref_in(k_raw)
            } else {
                k_raw
            };
            let k_conv = this.js_to_rust(k_in, info.key_ty);
            let v_conv = this.js_to_rust(v_raw, info.val_ty);
            jsast::array(vec![k_conv, v_conv])
        };

        let m_name = self.fresh("m");
        let m_id = jsast::id(m_name.clone());
        let is_map = jsast::method_call(
            jsast::member(jsast::id("Map"), "prototype"),
            "isPrototypeOf",
            vec![m_id.clone()],
        );

        let mn_name = self.fresh("n");
        let mn_id = jsast::id(mn_name.clone());
        let mout_name = self.fresh("out");
        let mout_id = jsast::id(mout_name.clone());
        let mi_name = self.fresh("i");
        let mi_id = jsast::id(mi_name.clone());
        let mk_name = self.fresh("k");
        let mv_name = self.fresh("v");
        let map_pair = convert_pair(self, jsast::id(mk_name.clone()), jsast::id(mv_name.clone()));
        let map_branch = vec![
            jsast::const_(mn_name, jsast::member(m_id.clone(), "size")),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, mn_id.clone(), jsast::num(0)),
                vec![empty_ret()],
            ),
            jsast::const_(
                mout_name,
                jsast::new(jsast::id("Array"), vec![mn_id.clone()]),
            ),
            jsast::let_(mi_name, jsast::num(0)),
            jsast::expr_stmt(jsast::method_call(
                m_id.clone(),
                "forEach",
                vec![jsast::arrow_block(
                    vec![mv_name, mk_name],
                    vec![
                        jsast::assign_stmt(jsast::index(mout_id.clone(), mi_id.clone()), map_pair),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            mi_id,
                            jsast::num(1),
                        )),
                    ],
                )],
            )),
            jsast::ret(jsast::object_of(vec![
                ("buf", wrap_buf(mout_id)),
                ("len", mn_id),
            ])),
        ];

        let mut stmts = vec![
            jsast::if_(
                jsast::binary(BinOp::Eq, m_id.clone(), jsast::null()),
                vec![empty_ret()],
            ),
            jsast::if_(is_map, map_branch),
        ];

        if string_key {
            let ks_name = self.fresh("ks");
            let ks_id = jsast::id(ks_name.clone());
            let kn_name = self.fresh("n");
            let kn_id = jsast::id(kn_name.clone());
            let kout_name = self.fresh("out");
            let kout_id = jsast::id(kout_name.clone());
            let ki_name = self.fresh("i");
            let ki_id = jsast::id(ki_name.clone());
            let k_name = self.fresh("k");
            let k_id = jsast::id(k_name.clone());
            let obj_pair = convert_pair(self, k_id.clone(), jsast::index(m_id.clone(), k_id));
            stmts.push(jsast::const_(
                ks_name,
                jsast::method_call(jsast::id("Object"), "keys", vec![m_id]),
            ));
            stmts.push(jsast::const_(
                kn_name,
                jsast::member(ks_id.clone(), "length"),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, kn_id.clone(), jsast::num(0)),
                vec![empty_ret()],
            ));
            stmts.push(jsast::const_(
                kout_name,
                jsast::new(jsast::id("Array"), vec![kn_id.clone()]),
            ));
            stmts.push(jsast::let_(ki_name, jsast::num(0)));
            stmts.push(jsast::while_(
                jsast::binary(BinOp::Lt, ki_id.clone(), kn_id.clone()),
                vec![
                    jsast::const_(k_name, jsast::index(ks_id, ki_id.clone())),
                    jsast::assign_stmt(jsast::index(kout_id.clone(), ki_id.clone()), obj_pair),
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        ki_id,
                        jsast::num(1),
                    )),
                ],
            ));
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("buf", wrap_buf(kout_id)),
                ("len", kn_id),
            ])));
        } else {
            let arr_name = self.fresh("arr");
            let arr_id = jsast::id(arr_name.clone());
            let an_name = self.fresh("n");
            let an_id = jsast::id(an_name.clone());
            let aout_name = self.fresh("out");
            let aout_id = jsast::id(aout_name.clone());
            let ai_name = self.fresh("i");
            let ai_id = jsast::id(ai_name.clone());
            let p_name = self.fresh("p");
            let p_id = jsast::id(p_name.clone());
            let arr_pair = convert_pair(
                self,
                jsast::index(p_id.clone(), jsast::num(0)),
                jsast::index(p_id, jsast::num(1)),
            );
            stmts.push(jsast::const_(
                arr_name,
                jsast::cond(
                    jsast::method_call(jsast::id("Array"), "isArray", vec![m_id.clone()]),
                    m_id.clone(),
                    jsast::method_call(jsast::id("Array"), "from", vec![m_id]),
                ),
            ));
            stmts.push(jsast::const_(
                an_name,
                jsast::member(arr_id.clone(), "length"),
            ));
            stmts.push(jsast::if_(
                jsast::binary(BinOp::StrictEq, an_id.clone(), jsast::num(0)),
                vec![empty_ret()],
            ));
            stmts.push(jsast::const_(
                aout_name,
                jsast::new(jsast::id("Array"), vec![an_id.clone()]),
            ));
            stmts.push(jsast::let_(ai_name, jsast::num(0)));
            stmts.push(jsast::while_(
                jsast::binary(BinOp::Lt, ai_id.clone(), an_id.clone()),
                vec![
                    jsast::const_(p_name, jsast::index(arr_id, ai_id.clone())),
                    jsast::assign_stmt(jsast::index(aout_id.clone(), ai_id.clone()), arr_pair),
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        ai_id,
                        jsast::num(1),
                    )),
                ],
            ));
            stmts.push(jsast::ret(jsast::object_of(vec![
                ("buf", wrap_buf(aout_id)),
                ("len", an_id),
            ])));
        }

        jsast::call(jsast::arrow_block(vec![m_name], stmts), vec![expr])
    }

    fn set_entries_js_to_rust(&mut self, expr: Expr, info: &SetEntriesInfo) -> Expr {
        let elem_is_bstr_str = self.cx.converts_str_refs()
            && !self.convert_str_refs
            && is_str_ref_ty(self.cx.table, info.elem_ty);
        if !self.is_export_checked()
            && !self.is_json_codec()
            && self.cx.heap.native_vec_enabled
            && info.is_global
            && !self.cx.table.is_zst(info.elem_ty)
        {
            return self.native_set_entries_js_to_rust(expr, info, elem_is_bstr_str);
        }
        let items_expr = if self.is_export_checked() {
            let s_name = self.fresh("s");
            let s_id = jsast::id(s_name.clone());
            let guard = set_container_guard_stmt(&s_id);
            jsast::call(
                jsast::arrow_block(
                    vec![s_name],
                    vec![
                        guard,
                        jsast::ret(jsast::method_call(jsast::id("Array"), "from", vec![s_id])),
                    ],
                ),
                vec![expr],
            )
        } else {
            self.bind_once(expr, "s", |_, v| {
                let is_nullish = jsast::binary(BinOp::Eq, v.clone(), jsast::null());
                jsast::cond(
                    is_nullish,
                    jsast::array(Vec::new()),
                    jsast::method_call(jsast::id("Array"), "from", vec![v]),
                )
            })
        };
        let items_expr = if elem_is_bstr_str {
            let e_name = self.fresh("e");
            let e_id = jsast::id(e_name.clone());
            jsast::method_call(
                items_expr,
                "map",
                vec![jsast::arrow(vec![e_name], self.cx.str_ref_in(e_id))],
            )
        } else {
            items_expr
        };
        self.vec_js_to_rust(items_expr, info.vec_ty, info.elem_ty, info.is_global)
    }

    fn native_set_entries_js_to_rust(
        &mut self,
        expr: Expr,
        info: &SetEntriesInfo,
        elem_is_bstr_str: bool,
    ) -> Expr {
        let elem_info = self.native_vec_elem_info(info.elem_ty);
        let wrap_buf = |out: Expr| -> Expr {
            if elem_info.tracked {
                jsast::rt_call("nv_box_track_arr", vec![out])
            } else {
                out
            }
        };
        let empty_ret = || {
            jsast::ret(jsast::object_of(vec![
                ("buf", Self::native_vec_empty_buf(elem_info.ta_kind)),
                ("len", jsast::num(0)),
            ]))
        };
        let convert_elem = |this: &mut Self, raw: Expr| -> Expr {
            let in_e = if elem_is_bstr_str {
                this.cx.str_ref_in(raw)
            } else {
                raw
            };
            if elem_info.elem_needs {
                this.js_to_rust(in_e, info.elem_ty)
            } else {
                in_e
            }
        };

        let s_name = self.fresh("s");
        let s_id = jsast::id(s_name.clone());
        let is_set = jsast::method_call(
            jsast::member(jsast::id("Set"), "prototype"),
            "isPrototypeOf",
            vec![s_id.clone()],
        );

        let sn_name = self.fresh("n");
        let sn_id = jsast::id(sn_name.clone());
        let sout_name = self.fresh("out");
        let sout_id = jsast::id(sout_name.clone());
        let si_name = self.fresh("i");
        let si_id = jsast::id(si_name.clone());
        let se_name = self.fresh("e");
        let set_elem = convert_elem(self, jsast::id(se_name.clone()));
        let set_branch = vec![
            jsast::const_(sn_name, jsast::member(s_id.clone(), "size")),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, sn_id.clone(), jsast::num(0)),
                vec![empty_ret()],
            ),
            jsast::const_(
                sout_name,
                Self::native_vec_alloc_buf(elem_info.ta_kind, sn_id.clone()),
            ),
            jsast::let_(si_name, jsast::num(0)),
            jsast::expr_stmt(jsast::method_call(
                s_id.clone(),
                "forEach",
                vec![jsast::arrow_block(
                    vec![se_name],
                    vec![
                        jsast::assign_stmt(jsast::index(sout_id.clone(), si_id.clone()), set_elem),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            si_id,
                            jsast::num(1),
                        )),
                    ],
                )],
            )),
            jsast::ret(jsast::object_of(vec![
                ("buf", wrap_buf(sout_id)),
                ("len", sn_id),
            ])),
        ];

        let arr_name = self.fresh("arr");
        let arr_id = jsast::id(arr_name.clone());
        let an_name = self.fresh("n");
        let an_id = jsast::id(an_name.clone());
        let aout_name = self.fresh("out");
        let aout_id = jsast::id(aout_name.clone());
        let ai_name = self.fresh("i");
        let ai_id = jsast::id(ai_name.clone());
        let arr_elem = convert_elem(self, jsast::index(arr_id.clone(), ai_id.clone()));

        let stmts = vec![
            jsast::if_(
                jsast::binary(BinOp::Eq, s_id.clone(), jsast::null()),
                vec![empty_ret()],
            ),
            jsast::if_(is_set, set_branch),
            jsast::const_(
                arr_name,
                jsast::cond(
                    jsast::method_call(jsast::id("Array"), "isArray", vec![s_id.clone()]),
                    s_id.clone(),
                    jsast::method_call(jsast::id("Array"), "from", vec![s_id]),
                ),
            ),
            jsast::const_(an_name, jsast::member(arr_id, "length")),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, an_id.clone(), jsast::num(0)),
                vec![empty_ret()],
            ),
            jsast::const_(
                aout_name,
                Self::native_vec_alloc_buf(elem_info.ta_kind, an_id.clone()),
            ),
            jsast::let_(ai_name, jsast::num(0)),
            jsast::while_(
                jsast::binary(BinOp::Lt, ai_id.clone(), an_id.clone()),
                vec![
                    jsast::assign_stmt(jsast::index(aout_id.clone(), ai_id.clone()), arr_elem),
                    jsast::expr_stmt(jsast::compound_assign(
                        jsast::CompoundOp::Add,
                        ai_id,
                        jsast::num(1),
                    )),
                ],
            ),
            jsast::ret(jsast::object_of(vec![
                ("buf", wrap_buf(aout_id)),
                ("len", an_id),
            ])),
        ];
        jsast::call(jsast::arrow_block(vec![s_name], stmts), vec![expr])
    }

    pub(super) fn mires_js_hashmap_export_js_to_rust(
        &mut self,
        expr: Expr,
        info: &MiresJsHashMapInfo,
    ) -> Expr {
        let checked = self.is_export_checked();
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        let val_is_zst = self.cx.table.is_zst(info.val_ty);
        let opt_info = find_map_entry_option(self.cx.table, self.cx.interns, info.val_ty);

        let m_name = self.fresh("hm");
        let m_id = jsast::id(m_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let es_name = self.fresh("es");
        let es_id = jsast::id(es_name.clone());
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        let p_name = self.fresh("p");
        let p_id = jsast::id(p_name.clone());

        let raw_key = jsast::index(p_id.clone(), jsast::num(0));
        let mut loop_body = vec![jsast::const_(
            p_name,
            jsast::index(es_id.clone(), i_id.clone()),
        )];
        let rust_key = if string_key {
            let key_expr = if checked {
                let k_name = self.fresh("k");
                let k_id = jsast::id(k_name.clone());
                loop_body.push(jsast::const_(k_name, raw_key));
                loop_body.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::unary(UnOp::TypeOf, k_id.clone()),
                        jsast::string("string"),
                    ),
                    vec![throw_type_error(jsast::string("expected string"))],
                ));
                k_id
            } else {
                raw_key
            };
            if self.cx.bstr {
                jsast::rt_call("bstr_in", vec![key_expr])
            } else {
                key_expr
            }
        } else if checked && !self.cx.table.is_zst(info.key_ty) {
            self.js_to_rust(raw_key, info.key_ty)
        } else {
            raw_key
        };
        let rust_val = if val_is_zst {
            jsast::undefined()
        } else {
            self.js_to_rust(jsast::index(p_id, jsast::num(1)), info.val_ty)
        };
        let some_val = opt_info
            .and_then(|opt| {
                let field_key = field_key_str(self.cx.interns, opt.some_field_key)
                    .unwrap_or_else(|| "_0".to_owned());
                value::enum_value(
                    self.cx.table,
                    self.cx.interns,
                    opt.ty,
                    opt.some_idx,
                    vec![(field_key, rust_val.clone())],
                )
            })
            .unwrap_or_else(|| {
                jsast::object_of(vec![(value::TAG, jsast::string("Some")), ("_0", rust_val)])
            });
        let entry_obj = jsast::object_of(vec![("value", some_val)]);
        loop_body.push(jsast::expr_stmt(jsast::method_call(
            out_id.clone(),
            "set",
            vec![rust_key, entry_obj],
        )));
        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        )));

        let mut stmts = Vec::new();
        if checked {
            stmts.push(map_container_guard_stmt(&m_id, string_key));
        }
        stmts.extend([
            jsast::const_(out_name, jsast::new(jsast::id("Map"), Vec::new())),
            jsast::const_(es_name, map_entries_array_expr(m_id, string_key)),
            jsast::let_(i_name, jsast::num(0)),
            jsast::while_(
                jsast::binary(BinOp::Lt, i_id, jsast::member(es_id, "length")),
                loop_body,
            ),
            jsast::ret(out_id),
        ]);
        jsast::call(jsast::arrow_block(vec![m_name], stmts), vec![expr])
    }

    fn mires_js_hashset_js_to_rust(&mut self, expr: Expr, info: &MiresJsHashSetInfo) -> Expr {
        let checked = self.is_export_checked();
        let string_key = is_string_key_ty(self.cx.table, info.elem_ty);

        let hs_name = self.fresh("hs");
        let hs_id = jsast::id(hs_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let ks_name = self.fresh("ks");
        let ks_id = jsast::id(ks_name.clone());
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());

        let items_expr = if checked {
            jsast::method_call(jsast::id("Array"), "from", vec![hs_id.clone()])
        } else {
            let is_nullish = jsast::binary(BinOp::Eq, hs_id.clone(), jsast::null());
            jsast::cond(
                is_nullish,
                jsast::array(Vec::new()),
                jsast::method_call(jsast::id("Array"), "from", vec![hs_id.clone()]),
            )
        };
        let raw_key = jsast::index(ks_id.clone(), i_id.clone());
        let mut loop_body = Vec::new();
        let rust_key = if string_key {
            let key_expr = if checked {
                let k_name = self.fresh("k");
                let k_id = jsast::id(k_name.clone());
                loop_body.push(jsast::const_(k_name, raw_key));
                loop_body.push(jsast::if_(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::unary(UnOp::TypeOf, k_id.clone()),
                        jsast::string("string"),
                    ),
                    vec![throw_type_error(jsast::string("expected string"))],
                ));
                k_id
            } else {
                raw_key
            };
            if self.cx.bstr {
                jsast::rt_call("bstr_in", vec![key_expr])
            } else {
                key_expr
            }
        } else if checked && !self.cx.table.is_zst(info.elem_ty) {
            self.js_to_rust(raw_key, info.elem_ty)
        } else {
            raw_key
        };
        loop_body.push(jsast::expr_stmt(jsast::method_call(
            out_id.clone(),
            "set",
            vec![rust_key, jsast::boolean(true)],
        )));
        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        )));

        let mut stmts = Vec::new();
        if checked {
            stmts.push(set_container_guard_stmt(&hs_id));
        }
        stmts.extend([
            jsast::const_(out_name, jsast::new(jsast::id("Map"), Vec::new())),
            jsast::const_(ks_name, items_expr),
            jsast::let_(i_name, jsast::num(0)),
            jsast::while_(
                jsast::binary(BinOp::Lt, i_id, jsast::member(ks_id, "length")),
                loop_body,
            ),
            jsast::ret(out_id),
        ]);
        jsast::call(jsast::arrow_block(vec![hs_name], stmts), vec![expr])
    }

    fn slice_js_to_rust(&mut self, expr: Expr, elem_ty: TypeId) -> Expr {
        let is_zst = self.cx.table.is_zst(elem_ty);
        let elem_needs = !is_zst && self.needs_js_to_rust_value(elem_ty);
        if self.is_export_checked() {
            let a_name = self.fresh("a");
            let a_id = jsast::id(a_name.clone());
            let mut stmts = Vec::new();
            if is_u8_ty(self.cx.table, elem_ty) {
                stmts.push(jsast::if_(
                    is_uint8_array_expr(a_id.clone()),
                    vec![jsast::ret(rcgjs_object::ptr::fat_slice(
                        a_id.clone(),
                        jsast::num(0),
                        jsast::member(a_id.clone(), "length"),
                    ))],
                ));
                stmts.push(jsast::if_(
                    jsast::not(jsast::method_call(
                        jsast::id("Array"),
                        "isArray",
                        vec![a_id.clone()],
                    )),
                    vec![throw_type_error(jsast::string(
                        "expected array or Uint8Array",
                    ))],
                ));
            } else {
                stmts.push(jsast::if_(
                    jsast::not(jsast::method_call(
                        jsast::id("Array"),
                        "isArray",
                        vec![a_id.clone()],
                    )),
                    vec![throw_type_error(jsast::string("expected array"))],
                ));
            }
            let len = jsast::member(a_id.clone(), "length");
            let buf = if is_zst {
                jsast::undefined()
            } else if elem_needs {
                let e_name = self.fresh("e");
                let converted = self.js_to_rust(jsast::id(e_name.clone()), elem_ty);
                jsast::method_call(a_id, "map", vec![jsast::arrow(vec![e_name], converted)])
            } else {
                a_id
            };
            stmts.push(jsast::ret(rcgjs_object::ptr::fat_slice(
                buf,
                jsast::num(0),
                len,
            )));
            return jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr]);
        }
        self.bind_once(expr, "a", |this, a| {
            let len = jsast::member(a.clone(), "length");
            let buf = if is_zst {
                jsast::undefined()
            } else if elem_needs {
                let e_name = this.fresh("e");
                let converted = this.js_to_rust(jsast::id(e_name.clone()), elem_ty);
                jsast::method_call(a, "map", vec![jsast::arrow(vec![e_name], converted)])
            } else {
                a
            };
            rcgjs_object::ptr::fat_slice(buf, jsast::num(0), len)
        })
    }

    fn tuple_export_checked_js_to_rust(&mut self, expr: Expr, elems: &[TypeId]) -> Expr {
        let v_name = self.fresh("tup");
        let v_id = jsast::id(v_name.clone());
        let n = elems.len();
        let bad = jsast::binary(
            BinOp::Or,
            jsast::not(jsast::method_call(
                jsast::id("Array"),
                "isArray",
                vec![v_id.clone()],
            )),
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(v_id.clone(), "length"),
                jsast::num(n as f64),
            ),
        );
        let items: Vec<Expr> = elems
            .iter()
            .enumerate()
            .map(|(i, &elem_ty)| {
                if self.cx.table.is_zst(elem_ty) {
                    jsast::undefined()
                } else {
                    let raw = jsast::index(v_id.clone(), jsast::num(i as f64));
                    self.js_to_rust(raw, elem_ty)
                }
            })
            .collect();
        let stmts = vec![
            jsast::if_(
                bad,
                vec![throw_type_error(jsast::string(format!(
                    "expected {n}-element tuple array"
                )))],
            ),
            jsast::ret(jsast::array(items)),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    fn array_export_checked_js_to_rust(
        &mut self,
        expr: Expr,
        elem_ty: TypeId,
        length: u64,
    ) -> Expr {
        let a_name = self.fresh("arr");
        let a_id = jsast::id(a_name.clone());
        let bad = jsast::binary(
            BinOp::Or,
            jsast::not(jsast::method_call(
                jsast::id("Array"),
                "isArray",
                vec![a_id.clone()],
            )),
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(a_id.clone(), "length"),
                jsast::num(length as f64),
            ),
        );
        let elem_needs = !self.cx.table.is_zst(elem_ty) && self.needs_js_to_rust_value(elem_ty);
        let out = if elem_needs {
            let e_name = self.fresh("e");
            let converted = self.js_to_rust(jsast::id(e_name.clone()), elem_ty);
            jsast::method_call(a_id, "map", vec![jsast::arrow(vec![e_name], converted)])
        } else {
            a_id
        };
        let stmts = vec![
            jsast::if_(
                bad,
                vec![throw_type_error(jsast::string(format!(
                    "expected {length}-element array"
                )))],
            ),
            jsast::ret(out),
        ];
        jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr])
    }

    fn struct_js_to_rust(&mut self, expr: Expr, ty: TypeId, fields: &[FieldDescriptor]) -> Expr {
        if self.is_json_codec() {
            return self.struct_codec_js_to_rust(expr, ty, fields);
        }
        let in_name = self.fresh("in");
        let in_id = jsast::id(in_name.clone());
        let checked = self.is_export_checked();
        let (mut stmts, v_id) = if checked {
            (
                vec![jsast::if_(
                    jsast::not(is_plain_object_expr(in_id.clone())),
                    vec![throw_type_error(jsast::string("expected object"))],
                )],
                in_id,
            )
        } else {
            let v_name = self.fresh("st");
            let v_id = jsast::id(v_name.clone());
            // Default `null`/`undefined` options objects to `{}` so omitted optional properties
            // become `None` rather than throwing a `TypeError` on property read.
            let safe_obj = jsast::cond(
                jsast::binary(BinOp::Eq, in_id.clone(), jsast::null()),
                jsast::object(Vec::new()),
                in_id,
            );
            (vec![jsast::const_(v_name, safe_obj)], v_id)
        };
        if has_export_schema(self.cx, ty) {
            let (field_stmts, decoded) =
                self.emit_named_fields_js_to_rust_stmts(ty, 0, fields, &v_id);
            stmts.extend(field_stmts);
            stmts.push(jsast::ret(self.build_rust_struct_expr(ty, decoded)));
            return jsast::call(jsast::arrow_block(vec![in_name], stmts), vec![expr]);
        }
        let mut entries = Vec::with_capacity(fields.len());
        for field in fields {
            let Some(key) = field_key_str(self.cx.interns, field.key) else {
                continue;
            };
            let val = if self.cx.table.is_zst(field.ty) {
                jsast::undefined()
            } else {
                let raw = jsast::member(v_id.clone(), key.clone());
                self.js_to_rust(raw, field.ty)
            };
            entries.push((key, val));
        }
        stmts.push(jsast::ret(jsast::object(entries)));
        jsast::call(jsast::arrow_block(vec![in_name], stmts), vec![expr])
    }

    fn enum_tagged_js_to_rust(
        &mut self,
        expr: Expr,
        ty: TypeId,
        repr: EnumRepr,
        variants: &[VariantDescriptor],
        js_tag: &str,
    ) -> Expr {
        let has_schema = has_export_schema(self.cx, ty);
        let checked = self.is_export_checked();
        if js_tag == value::TAG && !has_schema {
            if checked {
                return self.enum_tagged_checked_js_to_rust(expr, ty, repr, variants);
            }
            return self.enum_tagged_convert(expr, ty, repr, variants, Dir::JsToRust);
        }
        let peeled = self.cx.table.peeled(ty);
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());
        let mut cases = Vec::with_capacity(variants.len() + 1);
        for (idx, variant) in variants.iter().enumerate() {
            let v_idx = idx as u32;
            let wire_vname = variant_wire_name(self.cx, peeled, v_idx, variant);
            let (mut body, decoded) =
                self.emit_named_fields_js_to_rust_stmts(peeled, v_idx, &variant.fields, &v_id);
            let fields: Vec<(String, Expr)> = decoded.into_iter().map(|(_, k, v)| (k, v)).collect();
            let Some(constructed) =
                value::enum_value(self.cx.table, self.cx.interns, peeled, v_idx, fields)
            else {
                continue;
            };
            body.push(jsast::ret(constructed));
            let case_body = if body.len() > 1 {
                vec![Stmt::Block(body)]
            } else {
                body
            };
            cases.push(jsast::case(vec![jsast::string(wire_vname)], case_body));
        }
        if cases.is_empty() {
            return expr;
        }
        if !checked {
            cases.push(jsast::default_case(vec![jsast::ret(v_id.clone())]));
            let sw = jsast::switch(jsast::member(v_id, js_tag), cases);
            return jsast::call(jsast::arrow_block(vec![v_name], vec![sw]), vec![expr]);
        }
        let tag_name = self.fresh("tag");
        let tag_id = jsast::id(tag_name.clone());
        let unknown_msg = jsast::binary(
            BinOp::Add,
            jsast::binary(
                BinOp::Add,
                jsast::string("unknown variant `"),
                tag_id.clone(),
            ),
            jsast::string("`"),
        );
        cases.push(jsast::default_case(vec![throw_type_error(unknown_msg)]));
        let stmts = vec![
            jsast::if_(
                jsast::not(is_plain_object_expr(v_id.clone())),
                vec![throw_type_error(jsast::string("expected object"))],
            ),
            jsast::const_(tag_name, jsast::member(v_id, js_tag)),
            jsast::if_(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::unary(UnOp::TypeOf, tag_id.clone()),
                    jsast::string("string"),
                ),
                vec![throw_type_error(jsast::string(format!(
                    "{js_tag}: expected string tag `{js_tag}`"
                )))],
            ),
            jsast::switch(tag_id, cases),
        ];
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    fn enum_tagged_checked_js_to_rust(
        &mut self,
        expr: Expr,
        ty: TypeId,
        repr: EnumRepr,
        variants: &[VariantDescriptor],
    ) -> Expr {
        let peeled = self.cx.table.peeled(ty);
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());
        let tag_name = self.fresh("tag");
        let tag_id = jsast::id(tag_name.clone());
        let string_tags = matches!(repr, EnumRepr::Tag { .. });
        let mut cases = Vec::with_capacity(variants.len() + 1);
        for (idx, variant) in variants.iter().enumerate() {
            let Some(tag) = value::variant_tag(self.cx.table, self.cx.interns, peeled, idx as u32)
            else {
                continue;
            };
            let mut entries = vec![(value::TAG.to_owned(), tag.clone())];
            for field in &variant.fields {
                let Some(key) = field_key_str(self.cx.interns, field.key) else {
                    continue;
                };
                let val = if self.cx.table.is_zst(field.ty) {
                    jsast::undefined()
                } else {
                    let raw = jsast::member(v_id.clone(), key.clone());
                    self.js_to_rust(raw, field.ty)
                };
                entries.push((key, val));
            }
            cases.push(jsast::case(
                vec![tag],
                vec![jsast::ret(jsast::object(entries))],
            ));
        }
        if cases.is_empty() {
            return expr;
        }
        let unknown_msg = jsast::binary(
            BinOp::Add,
            jsast::binary(
                BinOp::Add,
                jsast::string("unknown variant `"),
                jsast::call(jsast::id("String"), vec![tag_id.clone()]),
            ),
            jsast::string("`"),
        );
        cases.push(jsast::default_case(vec![throw_type_error(unknown_msg)]));
        let mut stmts = vec![
            jsast::if_(
                jsast::not(is_plain_object_expr(v_id.clone())),
                vec![throw_type_error(jsast::string("expected object"))],
            ),
            jsast::const_(tag_name, value::tag_expr(repr, v_id)),
        ];
        if string_tags {
            stmts.push(jsast::if_(
                jsast::binary(
                    BinOp::StrictNe,
                    jsast::unary(UnOp::TypeOf, tag_id.clone()),
                    jsast::string("string"),
                ),
                vec![throw_type_error(jsast::string(
                    "TAG: expected string tag `TAG`",
                ))],
            ));
        }
        stmts.push(jsast::switch(tag_id, cases));
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }
}

fn is_u8_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            bits: 8
        })
    )
}

fn map_container_guard_stmt(v_id: &Expr, string_key: bool) -> Stmt {
    if string_key {
        let is_map = jsast::method_call(
            jsast::member(jsast::id("Map"), "prototype"),
            "isPrototypeOf",
            vec![v_id.clone()],
        );
        let invalid = jsast::binary(
            BinOp::And,
            jsast::not(is_map),
            jsast::not(is_plain_object_expr(v_id.clone())),
        );
        jsast::if_(
            invalid,
            vec![throw_type_error(jsast::string("expected object or Map"))],
        )
    } else {
        let invalid = jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Eq, v_id.clone(), jsast::null()),
            jsast::binary(
                BinOp::StrictNe,
                jsast::unary(UnOp::TypeOf, v_id.clone()),
                jsast::string("object"),
            ),
        );
        jsast::if_(
            invalid,
            vec![throw_type_error(jsast::string("expected Map or iterable"))],
        )
    }
}

fn set_container_guard_stmt(v_id: &Expr) -> Stmt {
    let invalid = jsast::binary(
        BinOp::Or,
        jsast::binary(BinOp::Eq, v_id.clone(), jsast::null()),
        jsast::binary(
            BinOp::StrictNe,
            jsast::unary(UnOp::TypeOf, v_id.clone()),
            jsast::string("object"),
        ),
    );
    jsast::if_(
        invalid,
        vec![throw_type_error(jsast::string("expected Set or iterable"))],
    )
}

/// Converts a JS `Map`, plain string-keyed object (when `string_key`), iterable of `[k, v]` pairs,
/// or `null`/`undefined` into an array of `[key, value]` entries.
fn map_entries_array_expr(v: Expr, string_key: bool) -> Expr {
    let is_map = jsast::method_call(
        jsast::member(jsast::id("Map"), "prototype"),
        "isPrototypeOf",
        vec![v.clone()],
    );
    let from_map = jsast::method_call(
        jsast::id("Array"),
        "from",
        vec![jsast::method_call(v.clone(), "entries", Vec::new())],
    );
    let is_nullish = jsast::binary(BinOp::Eq, v.clone(), jsast::null());
    let fallback = if string_key {
        let safe_obj = jsast::cond(is_nullish, jsast::object(Vec::new()), v);
        jsast::method_call(jsast::id("Object"), "entries", vec![safe_obj])
    } else {
        let safe_iter = jsast::cond(is_nullish, jsast::array(Vec::new()), v);
        jsast::method_call(jsast::id("Array"), "from", vec![safe_iter])
    };
    jsast::cond(is_map, from_map, fallback)
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::semantic::{AbiSignature, DefinitionId, Signature};
    use rcgjs_object::jir::types::{
        BoundaryKind, EnumRepr, FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts,
        NominalForm, TypeDescriptor, TypeId, TypeKind, TypeMeta, VariantDescriptor,
    };

    use super::super::classify::{classify, ConvertMode, Dir, MarshalPlan};
    use super::super::{build_js_export_wrapper, needs_js_to_rust, needs_rust_to_js, BoundaryCx};
    use crate::analysis::heap::HeapPlan;

    fn mk_u32(interns: &mut Interns, id: u128) -> TypeId {
        let ty = TypeId(id);
        interns.intern_type(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                size: Some(4),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ty,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        ty
    }

    fn mk_option_u32(interns: &mut Interns, id: u128, inner: TypeId) -> TypeId {
        let ty = TypeId(id);
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_0 = interns.intern_str("_0");
        interns.intern_type(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: vec![inner],
                form: NominalForm::Enum,
                variants: vec![
                    VariantDescriptor {
                        name: s_none,
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: inner,
                            offset: 0,
                        }],
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            layout: LayoutFacts {
                size: Some(8),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta {
                boundary_kind: BoundaryKind::Option,
                ..TypeMeta::default()
            },
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ty,
                unsized_tail: None,
                enum_repr: Some(EnumRepr::Tag { fieldless: false }),
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        ty
    }

    fn mk_tagged_enum(
        interns: &mut Interns,
        id: u128,
        repr: EnumRepr,
        tag_key: Option<&str>,
        variants: &[(&str, &[(&str, TypeId)])],
    ) -> TypeId {
        let ty = TypeId(id);
        let tag_key = tag_key.map(|t| interns.intern_str(t));
        let vds: Vec<VariantDescriptor> = variants
            .iter()
            .enumerate()
            .map(|(idx, (vname, fields))| VariantDescriptor {
                name: interns.intern_str(vname),
                fields: fields
                    .iter()
                    .enumerate()
                    .map(|(fi, (fname, fty))| FieldDescriptor {
                        key: FieldKey::Name(interns.intern_str(fname)),
                        ty: *fty,
                        offset: (fi * 4) as u64,
                    })
                    .collect(),
                logical_discr: idx as i128,
                physical_tag: None,
                result_ok: false,
                saved_local_keys: Vec::new(),
            })
            .collect();
        interns.intern_type(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: Vec::new(),
                form: NominalForm::Enum,
                variants: vds,
                niche: None,
            },
            layout: LayoutFacts {
                size: Some(12),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta {
                tag_key,
                ..TypeMeta::default()
            },
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ty,
                unsized_tail: None,
                enum_repr: Some(repr),
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        ty
    }

    fn mk_struct(interns: &mut Interns, id: u128, name: &str, fields: &[(&str, TypeId)]) -> TypeId {
        let ty = TypeId(id);
        let s_name = interns.intern_str(name);
        let fds: Vec<FieldDescriptor> = fields
            .iter()
            .enumerate()
            .map(|(i, (fname, fty))| FieldDescriptor {
                key: FieldKey::Name(interns.intern_str(fname)),
                ty: *fty,
                offset: (i * 4) as u64,
            })
            .collect();
        interns.intern_type(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: Vec::new(),
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: s_name,
                    fields: fds.clone(),
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            layout: LayoutFacts {
                size: Some(12),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ty,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: fds,
            },
        });
        ty
    }

    fn run_node(script: &str) {
        let out = Command::new("node")
            .arg("-e")
            .arg(format!("const assert = require('assert');\n{script}\n"))
            .output()
            .expect("node executable must be available");
        assert!(
            out.status.success(),
            "node failed:\n{script}\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    fn custom_tag_enum_with_identity_fields_requires_conversion_and_roundtrips() {
        let mut interns = Interns::new();
        let u32_ty = mk_u32(&mut interns, 1);
        let custom_ev = mk_tagged_enum(
            &mut interns,
            2,
            EnumRepr::Tag { fieldless: false },
            Some("kind"),
            &[("Cancelled", &[]), ("Submitted", &[("orderId", u32_ty)])],
        );
        let default_ev = mk_tagged_enum(
            &mut interns,
            3,
            EnumRepr::Tag { fieldless: false },
            None,
            &[("Cancelled", &[]), ("Submitted", &[("orderId", u32_ty)])],
        );
        let explicit_tag_ev = mk_tagged_enum(
            &mut interns,
            4,
            EnumRepr::Tag { fieldless: false },
            Some("TAG"),
            &[("Cancelled", &[]), ("Submitted", &[("orderId", u32_ty)])],
        );
        let envelope = mk_struct(&mut interns, 5, "Envelope", &[("event", custom_ev)]);

        let heap = HeapPlan::default();
        let cx = BoundaryCx {
            table: &interns.types,
            interns: &interns,
            heap: &heap,
            bstr: false,
            fat_str: false,
        };

        assert!(needs_js_to_rust(&cx, custom_ev));
        assert!(needs_rust_to_js(&cx, custom_ev));
        assert!(needs_js_to_rust(&cx, envelope));
        assert!(needs_rust_to_js(&cx, envelope));

        // Default `tag_key: None` and `"TAG"` keep zero wrapper overhead when fields are identity.
        assert!(!needs_js_to_rust(&cx, default_ev));
        assert!(!needs_rust_to_js(&cx, default_ev));
        assert!(!needs_js_to_rust(&cx, explicit_tag_ev));
        assert!(!needs_rust_to_js(&cx, explicit_tag_ev));

        let in_mode = ConvertMode::export(Dir::JsToRust, false);
        assert!(matches!(
            classify(&cx, custom_ev, in_mode).1,
            MarshalPlan::EnumTagged { js_tag: "kind", .. }
        ));

        let sig = Signature {
            arguments: vec![custom_ev],
            result: custom_ev,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let wrapper = build_js_export_wrapper(&cx, "handle_event", "inner_event", &sig, None)
            .expect("custom tag enum must emit wrapper");
        let printed = format!("{wrapper}");
        assert!(printed.contains(".kind"), "{printed}");
        assert!(printed.contains("TAG:"), "{printed}");

        run_node(&format!(
            r#"
            const observed = [];
            function inner_event(ev) {{
              observed.push(ev);
              return ev;
            }}
            {printed}
            assert.deepStrictEqual(handle_event({{ kind: "Cancelled" }}), {{ kind: "Cancelled" }});
            assert.deepStrictEqual(
              handle_event({{ kind: "Submitted", orderId: 42 }}),
              {{ kind: "Submitted", orderId: 42 }}
            );
            assert.deepStrictEqual(observed, [
              {{ TAG: "Cancelled" }},
              {{ TAG: "Submitted", orderId: 42 }},
            ]);
            "#
        ));
    }

    #[test]
    fn custom_tag_enum_handles_int_tag_and_converting_fields_in_node() {
        let mut interns = Interns::new();
        let u32_ty = mk_u32(&mut interns, 10);
        let opt_u32 = mk_option_u32(&mut interns, 11, u32_ty);
        let ev_ty = mk_tagged_enum(
            &mut interns,
            12,
            EnumRepr::IntTag { fieldless: false },
            Some("kind"),
            &[
                ("Idle", &[]),
                ("Count", &[("n", u32_ty)]),
                ("Note", &[("value", opt_u32)]),
            ],
        );
        let heap = HeapPlan::default();
        let cx = BoundaryCx {
            table: &interns.types,
            interns: &interns,
            heap: &heap,
            bstr: false,
            fat_str: false,
        };
        let sig = Signature {
            arguments: vec![ev_ty],
            result: ev_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let wrapper = build_js_export_wrapper(&cx, "roundtrip", "inner_rt", &sig, None)
            .expect("custom IntTag enum must emit wrapper");
        let printed = format!("{wrapper}");

        run_node(&format!(
            r#"
            const observed = [];
            function inner_rt(v) {{
              observed.push(v);
              return v;
            }}
            {printed}
            assert.deepStrictEqual(roundtrip({{ kind: "Idle" }}), {{ kind: "Idle" }});
            assert.deepStrictEqual(roundtrip({{ kind: "Count", n: 7 }}), {{ kind: "Count", n: 7 }});
            assert.deepStrictEqual(
              roundtrip({{ kind: "Note", value: 99 }}),
              {{ kind: "Note", value: 99 }}
            );
            assert.deepStrictEqual(
              roundtrip({{ kind: "Note" }}),
              {{ kind: "Note", value: undefined }}
            );
            assert.deepStrictEqual(observed, [
              {{ TAG: 0 }},
              {{ TAG: 1, n: 7 }},
              {{ TAG: 2, value: {{ TAG: "Some", _0: 99 }} }},
              {{ TAG: 2, value: {{ TAG: "None" }} }},
            ]);
            "#
        ));
    }
}
