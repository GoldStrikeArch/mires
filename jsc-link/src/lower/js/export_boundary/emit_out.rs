//! Rust → JS value marshaling and top-level `Result<T, E>` unwrap/throw lowering driven
//! exhaustively by [`MarshalPlan`].

use rcgjs_object::jir::types::{
    AllocatorIdentity, EnumRepr, FieldDescriptor, TypeId, VariantDescriptor,
};
use rcgjs_object::jsast::{self, BinOp, Expr, Stmt, UnOp};

use super::classify::{
    field_key_str, find_map_entry_option, has_export_schema, is_str_ref_ty, is_string_key_ty,
    raw_vec_layout, string_vec_field, variant_wire_name, BoxInfo, Dir, MapEntriesInfo, MarshalPlan,
    MiresJsHashMapInfo, MiresJsHashSetInfo, OptionInfo, ResultInfo, SetEntriesInfo, StdHashMapInfo,
    StdHashSetInfo,
};
use super::helpers::MarshalEmitter;
use crate::lower::js::value;

impl MarshalEmitter<'_, '_> {
    pub(super) fn rust_to_js_plan(&mut self, expr: Expr, plan: &MarshalPlan<'_>) -> Expr {
        match plan {
            MarshalPlan::Identity
            | MarshalPlan::CodecBool
            | MarshalPlan::CodecInt { .. }
            | MarshalPlan::CodecFloat { .. }
            | MarshalPlan::CodecHostCheck(_) => expr,
            MarshalPlan::CodecUnit => jsast::null(),
            MarshalPlan::DisposableCallback { func_key, .. } => {
                let key = self.cx.interns.str(*func_key).unwrap_or("func");
                jsast::member(expr, key)
            }
            MarshalPlan::CodecBigInt { .. } => jsast::to_number(expr),
            MarshalPlan::CodecChar => self.codec_char_rust_to_js(expr),
            MarshalPlan::StrRef => self.cx.str_ref_out(expr),
            MarshalPlan::String { ty } => self.string_rust_to_js(expr, *ty),
            MarshalPlan::Vec {
                ty,
                elem_ty,
                is_global,
            } => self.vec_rust_to_js(expr, *ty, *elem_ty, *is_global),
            MarshalPlan::Box(info) => self.box_rust_to_js(expr, info),
            MarshalPlan::Option(opt) => self.option_rust_to_js(expr, opt),
            MarshalPlan::Slice { elem_ty } => self.slice_rust_to_js(expr, *elem_ty),
            MarshalPlan::MapEntries(info) => self.map_entries_rust_to_js(expr, info),
            MarshalPlan::SetEntries(info) => self.set_entries_rust_to_js(expr, info),
            MarshalPlan::StdHashMap(info) => self.std_hashmap_rust_to_js(expr, info),
            MarshalPlan::StdHashSet(info) => self.std_hashset_rust_to_js(expr, info),
            MarshalPlan::HostHashMap(info) => self.mires_js_hashmap_rust_to_js(expr, info),
            MarshalPlan::HostHashSet(info) => self.mires_js_hashset_rust_to_js(expr, info),
            MarshalPlan::Tuple(elems) => self.tuple_convert(expr, elems, Dir::RustToJs),
            MarshalPlan::Array { elem_ty, .. } => {
                if self.is_json_codec() && !self.needs_rust_to_js_value(*elem_ty) {
                    jsast::method_call(expr, "slice", Vec::new())
                } else {
                    self.array_convert(expr, *elem_ty, Dir::RustToJs)
                }
            }
            MarshalPlan::Struct { ty, fields } => self.struct_rust_to_js(expr, *ty, fields),
            MarshalPlan::EnumNiche { repr, payload_ty } => {
                self.enum_niche_convert(expr, *repr, *payload_ty, Dir::RustToJs)
            }
            MarshalPlan::EnumFieldless {
                ty,
                repr,
                variants,
                js_tag,
            } => self.enum_fieldless_rust_to_js(expr, *ty, *repr, variants, *js_tag),
            MarshalPlan::EnumTagged {
                ty,
                repr,
                variants,
                js_tag,
            } => self.enum_tagged_rust_to_js(expr, *ty, *repr, variants, js_tag),
            MarshalPlan::EnumCodec {
                ty,
                repr,
                variants,
                tag_key,
            } => self.enum_codec_rust_to_js(expr, *ty, *repr, variants, *tag_key),
        }
    }

    fn box_rust_to_js(&mut self, expr: Expr, info: &BoxInfo) -> Expr {
        if info.is_zst {
            return if self.is_json_codec() {
                jsast::null()
            } else {
                jsast::undefined()
            };
        }
        if let Some(len) = info.array_len {
            let raw = jsast::rt_call("read_array", vec![expr, jsast::num(len as f64)]);
            return self.rust_to_js(raw, info.inner_ty);
        }
        self.bind_once(expr, "bx", |this, p| {
            let raw = jsast::index(
                jsast::member(p.clone(), rcgjs_object::ptr::BUF),
                jsast::member(p, rcgjs_object::ptr::OFF),
            );
            this.rust_to_js(raw, info.inner_ty)
        })
    }

    fn option_rust_to_js(&mut self, expr: Expr, opt: &OptionInfo) -> Expr {
        let json_codec = self.is_json_codec();
        self.bind_once(expr, "o", |this, v| {
            let Some(is_none) = this.enum_variant_test(opt.ty, opt.repr, opt.none_idx, v.clone())
            else {
                return v;
            };
            let payload = this.extract_variant_field(
                opt.repr,
                opt.some_idx,
                opt.some_field_key,
                opt.inner_ty,
                v,
            );
            let converted = if !json_codec && this.cx.table.is_zst(opt.inner_ty) {
                jsast::undefined()
            } else {
                this.rust_to_js(payload, opt.inner_ty)
            };
            let none_val = if json_codec {
                jsast::null()
            } else {
                jsast::undefined()
            };
            jsast::cond(is_none, none_val, converted)
        })
    }

    fn string_rust_to_js(&mut self, expr: Expr, str_ty: TypeId) -> Expr {
        if self.cx.heap.native_string_enabled {
            return jsast::rt_call("bstr_out", vec![jsast::member(expr, "s")]);
        }

        let (vec_key, vec_ty_opt, _) = string_vec_field(self.cx.table, self.cx.interns, str_ty);
        let vec_expr = jsast::member(expr, vec_key);
        let use_native_vec = self.cx.heap.native_vec_enabled
            && vec_ty_opt.is_none_or(|vt| {
                self.cx
                    .table
                    .get(self.cx.table.peeled(vt))
                    .is_none_or(|d| d.meta.allocator != AllocatorIdentity::Custom)
            });

        let decode = |buf: Expr, off: Expr, len: Expr| -> Expr {
            if self.cx.bstr {
                jsast::rt_call(
                    "bstr_out",
                    vec![jsast::rt_call("bstr_of", vec![buf, off, len])],
                )
            } else {
                jsast::rt_call("bytes_str", vec![buf, off, len])
            }
        };

        self.bind_once(vec_expr, "sv", |this, v| {
            if use_native_vec {
                let len = jsast::member(v.clone(), "len");
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, len.clone(), jsast::num(0)),
                    jsast::string(""),
                    decode(jsast::member(v, "buf"), jsast::num(0), len),
                )
            } else {
                let layout = vec_ty_opt.map_or_else(
                    || raw_vec_layout(this.cx.table, this.cx.interns, str_ty),
                    |vt| raw_vec_layout(this.cx.table, this.cx.interns, vt),
                );
                let len = layout.len_expr(v.clone());
                let ptr = layout.ptr_expr(v);
                let p_name = this.fresh("p");
                let p_id = jsast::id(p_name.clone());
                let decoded = jsast::call(
                    jsast::arrow(
                        vec![p_name],
                        decode(
                            jsast::member(p_id.clone(), rcgjs_object::ptr::BUF),
                            jsast::member(p_id, rcgjs_object::ptr::OFF),
                            len.clone(),
                        ),
                    ),
                    vec![ptr],
                );
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, len, jsast::num(0)),
                    jsast::string(""),
                    decoded,
                )
            }
        })
    }

    fn vec_len_and_ptr(&self, v_id: &Expr, vec_ty: TypeId, native: bool) -> (Expr, Option<Expr>) {
        if native {
            (jsast::member(v_id.clone(), "len"), None)
        } else {
            let layout = raw_vec_layout(self.cx.table, self.cx.interns, vec_ty);
            (
                layout.len_expr(v_id.clone()),
                Some(layout.ptr_expr(v_id.clone())),
            )
        }
    }

    fn emit_vec_buf_expr(
        &mut self,
        stmts: &mut Vec<Stmt>,
        v_id: Expr,
        ptr_expr: Option<Expr>,
    ) -> (Expr, Option<Expr>) {
        if let Some(ptr) = ptr_expr {
            let p_name = self.fresh("p");
            let p_id = jsast::id(p_name.clone());
            stmts.push(jsast::const_(p_name, ptr));
            (
                jsast::member(p_id.clone(), rcgjs_object::ptr::BUF),
                Some(jsast::member(p_id, rcgjs_object::ptr::OFF)),
            )
        } else {
            (jsast::member(v_id, "buf"), None)
        }
    }

    fn bind_buf_and_off(
        &mut self,
        stmts: &mut Vec<Stmt>,
        buf_expr: Expr,
        off_expr: Option<Expr>,
    ) -> (Expr, Option<Expr>) {
        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        stmts.push(jsast::const_(b_name, buf_expr));
        let off_id = off_expr.map(|off| {
            let o_name = self.fresh("off");
            stmts.push(jsast::const_(o_name.clone(), off));
            jsast::id(o_name)
        });
        (b_id, off_id)
    }

    fn vec_rust_to_js(
        &mut self,
        expr: Expr,
        vec_ty: TypeId,
        elem_ty: TypeId,
        is_global: bool,
    ) -> Expr {
        let is_zst = self.cx.table.is_zst(elem_ty);
        let elem_needs = !is_zst && self.needs_rust_to_js_value(elem_ty);
        let native = self.cx.heap.native_vec_enabled && is_global;
        let ta_kind = if is_zst {
            None
        } else {
            crate::analysis::heap::native_vec_ta_kind(self.cx.table, elem_ty)
        };

        let v_name = self.fresh("v");
        let v_id = jsast::id(v_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        let (len_expr, ptr_expr) = self.vec_len_and_ptr(&v_id, vec_ty, native);

        if is_zst {
            let arr = jsast::new(jsast::id("Array"), vec![len_expr]);
            let body = if self.is_json_codec() {
                jsast::method_call(arr, "fill", vec![jsast::null()])
            } else {
                arr
            };
            return jsast::call(jsast::arrow(vec![v_name], body), vec![expr]);
        }

        let mut stmts = vec![
            jsast::const_(n_name, len_expr),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(jsast::array(Vec::new()))],
            ),
        ];

        let (buf_expr, off_expr) = self.emit_vec_buf_expr(&mut stmts, v_id, ptr_expr);

        if !elem_needs {
            let sliced =
                self.slice_identity_array(buf_expr, off_expr, n_id, native && ta_kind.is_some());
            stmts.push(jsast::ret(sliced));
            return jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr]);
        }

        let (b_id, off_id) = self.bind_buf_and_off(&mut stmts, buf_expr, off_expr);
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::const_(
            out_name,
            jsast::new(jsast::id("Array"), vec![n_id.clone()]),
        ));
        stmts.push(jsast::let_(i_name, jsast::num(0)));
        let idx_expr = match off_id {
            Some(off) => jsast::binary(BinOp::Add, off, i_id.clone()),
            None => i_id.clone(),
        };
        let converted = self.rust_to_js(jsast::index(b_id, idx_expr), elem_ty);
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id.clone(), n_id),
            vec![
                jsast::assign_stmt(jsast::index(out_id.clone(), i_id.clone()), converted),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    i_id,
                    jsast::num(1),
                )),
            ],
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    fn slice_identity_array(
        &mut self,
        buf_expr: Expr,
        off_expr: Option<Expr>,
        len_expr: Expr,
        known_typed_array: bool,
    ) -> Expr {
        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        let start = off_expr.clone().unwrap_or_else(|| jsast::num(0));
        let end = match off_expr {
            Some(off) => jsast::binary(BinOp::Add, off, len_expr),
            None => len_expr,
        };
        let body = if known_typed_array {
            jsast::method_call(
                jsast::id("Array"),
                "from",
                vec![jsast::method_call(b_id, "subarray", vec![start, end])],
            )
        } else {
            let is_view =
                jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![b_id.clone()]);
            let from_view = jsast::method_call(
                jsast::id("Array"),
                "from",
                vec![jsast::method_call(
                    b_id.clone(),
                    "subarray",
                    vec![start.clone(), end.clone()],
                )],
            );
            let from_arr = jsast::method_call(b_id, "slice", vec![start, end]);
            jsast::cond(is_view, from_view, from_arr)
        };
        jsast::call(jsast::arrow(vec![b_name], body), vec![buf_expr])
    }

    /// Stores `out[key] = val` on a plain JS object while using `Object.defineProperty` for
    /// `"__proto__"` so primitive values are not silently dropped and object values cannot
    /// mutate `out`'s prototype chain.
    fn store_string_map_prop(&mut self, out_id: Expr, js_key: Expr, js_val: Expr) -> Vec<Stmt> {
        let k_name = self.fresh("k");
        let k_id = jsast::id(k_name.clone());
        let v_name = self.fresh("v");
        let v_id = jsast::id(v_name.clone());
        let is_proto = jsast::binary(BinOp::StrictEq, k_id.clone(), jsast::string("__proto__"));
        let define_proto = jsast::expr_stmt(jsast::method_call(
            jsast::id("Object"),
            "defineProperty",
            vec![
                out_id.clone(),
                k_id.clone(),
                jsast::object_of(vec![
                    ("value", v_id.clone()),
                    ("writable", jsast::boolean(true)),
                    ("enumerable", jsast::boolean(true)),
                    ("configurable", jsast::boolean(true)),
                ]),
            ],
        ));
        let normal_assign = jsast::assign_stmt(jsast::index(out_id, k_id), v_id);
        vec![
            jsast::const_(k_name, js_key),
            jsast::const_(v_name, js_val),
            jsast::if_else(is_proto, vec![define_proto], vec![normal_assign]),
        ]
    }

    fn map_entries_rust_to_js(&mut self, expr: Expr, info: &MapEntriesInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        let key_is_bstr_str =
            self.cx.converts_str_refs() && is_str_ref_ty(self.cx.table, info.key_ty);
        let key_is_zst = self.cx.table.is_zst(info.key_ty);
        let val_is_zst = self.cx.table.is_zst(info.val_ty);
        let pair_is_zst = self.cx.table.is_zst(info.pair_ty);
        let pair_transparent = self
            .cx
            .table
            .get(info.pair_ty)
            .and_then(|d| d.js.transparent)
            .is_some();
        let native = self.cx.heap.native_vec_enabled && info.is_global;

        let v_name = self.fresh("me");
        let v_id = jsast::id(v_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        let init_out = if string_key {
            jsast::object(Vec::new())
        } else {
            jsast::new(jsast::id("Map"), Vec::new())
        };
        let (len_expr, ptr_expr) = self.vec_len_and_ptr(&v_id, info.vec_ty, native);

        let mut stmts = vec![
            jsast::const_(out_name, init_out),
            jsast::const_(n_name, len_expr),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(out_id.clone())],
            ),
        ];

        if pair_is_zst {
            stmts.push(jsast::expr_stmt(jsast::method_call(
                out_id.clone(),
                "set",
                vec![jsast::undefined(), jsast::undefined()],
            )));
            stmts.push(jsast::ret(out_id));
            return jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr]);
        }

        let (buf_expr, off_expr) = self.emit_vec_buf_expr(&mut stmts, v_id, ptr_expr);
        let (b_id, off_id) = self.bind_buf_and_off(&mut stmts, buf_expr, off_expr);
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::let_(i_name, jsast::num(0)));

        let idx_expr = match off_id {
            Some(off) => jsast::binary(BinOp::Add, off, i_id.clone()),
            None => i_id.clone(),
        };
        let entry_name = self.fresh("e");
        let entry_id = jsast::id(entry_name.clone());
        let mut loop_body = vec![jsast::const_(entry_name, jsast::index(b_id, idx_expr))];

        let raw_key = if key_is_zst {
            jsast::undefined()
        } else if pair_transparent && val_is_zst {
            entry_id.clone()
        } else {
            jsast::index(entry_id.clone(), jsast::num(0))
        };
        let raw_val = if val_is_zst {
            jsast::undefined()
        } else if pair_transparent && key_is_zst {
            entry_id
        } else {
            jsast::index(entry_id, jsast::num(1))
        };
        let js_key = if key_is_zst {
            jsast::undefined()
        } else if key_is_bstr_str {
            self.cx.str_ref_out(raw_key)
        } else {
            self.rust_to_js(raw_key, info.key_ty)
        };
        let js_val = if val_is_zst {
            jsast::undefined()
        } else {
            self.rust_to_js(raw_val, info.val_ty)
        };
        if string_key {
            loop_body.extend(self.store_string_map_prop(out_id.clone(), js_key, js_val));
        } else {
            loop_body.push(jsast::expr_stmt(jsast::method_call(
                out_id.clone(),
                "set",
                vec![js_key, js_val],
            )));
        }
        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        )));
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id, n_id),
            loop_body,
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    fn set_entries_rust_to_js(&mut self, expr: Expr, info: &SetEntriesInfo) -> Expr {
        let elem_is_bstr_str =
            self.cx.converts_str_refs() && is_str_ref_ty(self.cx.table, info.elem_ty);
        let elem_is_zst = self.cx.table.is_zst(info.elem_ty);
        let native = self.cx.heap.native_vec_enabled && info.is_global;

        let v_name = self.fresh("se");
        let v_id = jsast::id(v_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        let (len_expr, ptr_expr) = self.vec_len_and_ptr(&v_id, info.vec_ty, native);

        let mut stmts = vec![
            jsast::const_(out_name, jsast::new(jsast::id("Set"), Vec::new())),
            jsast::const_(n_name, len_expr),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(out_id.clone())],
            ),
        ];

        if elem_is_zst {
            stmts.push(jsast::expr_stmt(jsast::method_call(
                out_id.clone(),
                "add",
                vec![jsast::undefined()],
            )));
            stmts.push(jsast::ret(out_id));
            return jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr]);
        }

        let (buf_expr, off_expr) = self.emit_vec_buf_expr(&mut stmts, v_id, ptr_expr);
        let (b_id, off_id) = self.bind_buf_and_off(&mut stmts, buf_expr, off_expr);
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::let_(i_name, jsast::num(0)));

        let idx_expr = match off_id {
            Some(off) => jsast::binary(BinOp::Add, off, i_id.clone()),
            None => i_id.clone(),
        };
        let raw_elem = jsast::index(b_id, idx_expr);
        let js_elem = if elem_is_bstr_str {
            self.cx.str_ref_out(raw_elem)
        } else {
            self.rust_to_js(raw_elem, info.elem_ty)
        };
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id.clone(), n_id),
            vec![
                jsast::expr_stmt(jsast::method_call(out_id.clone(), "add", vec![js_elem])),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    i_id,
                    jsast::num(1),
                )),
            ],
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    fn std_hashmap_rust_to_js(&mut self, expr: Expr, info: &StdHashMapInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        let key_is_bstr_str =
            self.cx.converts_str_refs() && is_str_ref_ty(self.cx.table, info.key_ty);
        let native = self.cx.heap.native_vec_enabled && info.slots_is_global;

        let m_name = self.fresh("hm");
        let m_id = jsast::id(m_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let v_name = self.fresh("sv");
        let v_id = jsast::id(v_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        let init_out = if string_key {
            jsast::object(Vec::new())
        } else {
            jsast::new(jsast::id("Map"), Vec::new())
        };
        let slots_expr = value::field_expr(self.cx.interns, m_id, info.slots_field_key);
        let (len_expr, ptr_expr) = self.vec_len_and_ptr(&v_id, info.slots_vec_ty, native);

        let mut stmts = vec![
            jsast::const_(out_name, init_out),
            jsast::const_(v_name, slots_expr),
            jsast::const_(n_name, len_expr),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(out_id.clone())],
            ),
        ];

        let (buf_expr, off_expr) = self.emit_vec_buf_expr(&mut stmts, v_id, ptr_expr);
        let (b_id, off_id) = self.bind_buf_and_off(&mut stmts, buf_expr, off_expr);
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::let_(i_name, jsast::num(0)));

        let idx_expr = match off_id {
            Some(off) => jsast::binary(BinOp::Add, off, i_id.clone()),
            None => i_id.clone(),
        };
        let s_name = self.fresh("sl");
        let s_id = jsast::id(s_name.clone());
        let mut loop_body = vec![jsast::const_(s_name, jsast::index(b_id, idx_expr))];

        if let Some(is_occupied) = self.enum_variant_test(
            info.slot_ty,
            info.slot_repr,
            info.occupied_idx,
            s_id.clone(),
        ) {
            let raw_key = self.extract_variant_field(
                info.slot_repr,
                info.occupied_idx,
                info.key_field_key,
                info.key_ty,
                s_id.clone(),
            );
            let raw_val = self.extract_variant_field(
                info.slot_repr,
                info.occupied_idx,
                info.val_field_key,
                info.val_ty,
                s_id,
            );
            let js_key = if key_is_bstr_str {
                self.cx.str_ref_out(raw_key)
            } else {
                self.rust_to_js(raw_key, info.key_ty)
            };
            let js_val = if self.cx.table.is_zst(info.val_ty) {
                jsast::undefined()
            } else {
                self.rust_to_js(raw_val, info.val_ty)
            };
            let store_stmts = if string_key {
                self.store_string_map_prop(out_id.clone(), js_key, js_val)
            } else {
                vec![jsast::expr_stmt(jsast::method_call(
                    out_id.clone(),
                    "set",
                    vec![js_key, js_val],
                ))]
            };
            loop_body.push(jsast::if_(is_occupied, store_stmts));
        }

        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        )));
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id, n_id),
            loop_body,
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![m_name], stmts), vec![expr])
    }

    fn std_hashset_rust_to_js(&mut self, expr: Expr, info: &StdHashSetInfo) -> Expr {
        let map = &info.map;
        let key_is_zst = self.cx.table.is_zst(map.key_ty);
        let key_is_bstr_str =
            self.cx.converts_str_refs() && is_str_ref_ty(self.cx.table, map.key_ty);
        let native = self.cx.heap.native_vec_enabled && map.slots_is_global;

        let hs_name = self.fresh("hs");
        let hs_id = jsast::id(hs_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let v_name = self.fresh("sv");
        let v_id = jsast::id(v_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        let map_expr = value::field_expr(self.cx.interns, hs_id, info.map_field_key);
        let slots_expr = value::field_expr(self.cx.interns, map_expr, map.slots_field_key);
        let (len_expr, ptr_expr) = self.vec_len_and_ptr(&v_id, map.slots_vec_ty, native);

        let mut stmts = vec![
            jsast::const_(out_name, jsast::new(jsast::id("Set"), Vec::new())),
            jsast::const_(v_name, slots_expr),
            jsast::const_(n_name, len_expr),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(out_id.clone())],
            ),
        ];

        let (buf_expr, off_expr) = self.emit_vec_buf_expr(&mut stmts, v_id, ptr_expr);
        let (b_id, off_id) = self.bind_buf_and_off(&mut stmts, buf_expr, off_expr);
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::let_(i_name, jsast::num(0)));

        let idx_expr = match off_id {
            Some(off) => jsast::binary(BinOp::Add, off, i_id.clone()),
            None => i_id.clone(),
        };
        let s_name = self.fresh("sl");
        let s_id = jsast::id(s_name.clone());
        let mut loop_body = vec![jsast::const_(s_name, jsast::index(b_id, idx_expr))];

        if let Some(is_occupied) =
            self.enum_variant_test(map.slot_ty, map.slot_repr, map.occupied_idx, s_id.clone())
        {
            let raw_key = self.extract_variant_field(
                map.slot_repr,
                map.occupied_idx,
                map.key_field_key,
                map.key_ty,
                s_id,
            );
            let js_key = if key_is_zst {
                jsast::undefined()
            } else if key_is_bstr_str {
                self.cx.str_ref_out(raw_key)
            } else {
                self.rust_to_js(raw_key, map.key_ty)
            };
            loop_body.push(jsast::if_(
                is_occupied,
                vec![jsast::expr_stmt(jsast::method_call(
                    out_id.clone(),
                    "add",
                    vec![js_key],
                ))],
            ));
        }

        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        )));
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id, n_id),
            loop_body,
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![hs_name], stmts), vec![expr])
    }

    fn mires_js_hashmap_rust_to_js(&mut self, expr: Expr, info: &MiresJsHashMapInfo) -> Expr {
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

        let init_out = if string_key {
            jsast::object(Vec::new())
        } else {
            jsast::new(jsast::id("Map"), Vec::new())
        };
        let mut stmts = vec![
            jsast::const_(out_name, init_out),
            jsast::const_(
                es_name,
                jsast::method_call(
                    jsast::id("Array"),
                    "from",
                    vec![jsast::method_call(m_id, "entries", Vec::new())],
                ),
            ),
            jsast::let_(i_name, jsast::num(0)),
        ];

        let raw_key = jsast::index(p_id.clone(), jsast::num(0));
        let js_key = if string_key && self.cx.bstr {
            jsast::rt_call("bstr_out", vec![raw_key])
        } else {
            raw_key
        };

        let raw_entry = jsast::index(p_id, jsast::num(1));
        let mut loop_body = vec![jsast::const_(
            p_name,
            jsast::index(es_id.clone(), i_id.clone()),
        )];

        let opt_name = self.fresh("ev");
        let opt_id = jsast::id(opt_name.clone());
        loop_body.push(jsast::const_(opt_name, jsast::member(raw_entry, "value")));

        let store_stmts = |this: &mut Self, raw_val: Expr| -> Vec<Stmt> {
            let js_val = if val_is_zst {
                if this.is_json_codec() {
                    jsast::null()
                } else {
                    jsast::undefined()
                }
            } else {
                this.rust_to_js(raw_val, info.val_ty)
            };
            if string_key {
                this.store_string_map_prop(out_id.clone(), js_key.clone(), js_val)
            } else {
                vec![jsast::expr_stmt(jsast::method_call(
                    out_id.clone(),
                    "set",
                    vec![js_key.clone(), js_val],
                ))]
            }
        };

        if let Some(opt) = opt_info {
            if let Some(is_none) =
                self.enum_variant_test(opt.ty, opt.repr, opt.none_idx, opt_id.clone())
            {
                let payload = self.extract_variant_field(
                    opt.repr,
                    opt.some_idx,
                    opt.some_field_key,
                    opt.inner_ty,
                    opt_id,
                );
                let body_stmts = store_stmts(self, payload);
                loop_body.push(jsast::if_(jsast::not(is_none), body_stmts));
            } else {
                let body_stmts = store_stmts(self, opt_id);
                loop_body.extend(body_stmts);
            }
        } else {
            let (is_none, unwrapped) = self.dynamic_map_entry_unwrap(opt_id, info.val_ty);
            let body_stmts = store_stmts(self, unwrapped);
            loop_body.push(jsast::if_(jsast::not(is_none), body_stmts));
        }

        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        )));
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id, jsast::member(es_id, "length")),
            loop_body,
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![m_name], stmts), vec![expr])
    }

    fn mires_js_hashset_rust_to_js(&mut self, expr: Expr, info: &MiresJsHashSetInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.elem_ty);
        if string_key && self.cx.bstr {
            let hs_name = self.fresh("hs");
            let hs_id = jsast::id(hs_name.clone());
            let out_name = self.fresh("out");
            let out_id = jsast::id(out_name.clone());
            let ks_name = self.fresh("ks");
            let ks_id = jsast::id(ks_name.clone());
            let i_name = self.fresh("i");
            let i_id = jsast::id(i_name.clone());
            let stmts = vec![
                jsast::const_(out_name, jsast::new(jsast::id("Set"), Vec::new())),
                jsast::const_(
                    ks_name,
                    jsast::method_call(
                        jsast::id("Array"),
                        "from",
                        vec![jsast::method_call(hs_id, "keys", Vec::new())],
                    ),
                ),
                jsast::let_(i_name, jsast::num(0)),
                jsast::while_(
                    jsast::binary(
                        BinOp::Lt,
                        i_id.clone(),
                        jsast::member(ks_id.clone(), "length"),
                    ),
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            out_id.clone(),
                            "add",
                            vec![jsast::rt_call(
                                "bstr_out",
                                vec![jsast::index(ks_id, i_id.clone())],
                            )],
                        )),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            i_id,
                            jsast::num(1),
                        )),
                    ],
                ),
                jsast::ret(out_id),
            ];
            return jsast::call(jsast::arrow_block(vec![hs_name], stmts), vec![expr]);
        }
        jsast::new(
            jsast::id("Set"),
            vec![jsast::method_call(expr, "keys", Vec::new())],
        )
    }

    fn dynamic_map_entry_unwrap(&self, opt_id: Expr, val_ty: TypeId) -> (Expr, Expr) {
        let val_is_zst = self.cx.table.is_zst(val_ty);
        let peeled_val = self.cx.table.peeled(val_ty);
        let val_is_tagged = matches!(
            self.cx.table.enum_repr(peeled_val),
            Some(
                EnumRepr::Tag { fieldless: false }
                    | EnumRepr::IntTag { fieldless: false }
                    | EnumRepr::State
            )
        );
        let is_obj = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, opt_id.clone()),
                jsast::string("object"),
            ),
            jsast::binary(BinOp::StrictNe, opt_id.clone(), jsast::null()),
        );
        let mut is_none = if val_is_zst {
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, opt_id.clone(), jsast::string("None")),
                jsast::binary(BinOp::StrictEq, opt_id.clone(), jsast::num(0)),
            )
        } else {
            jsast::binary(BinOp::StrictEq, opt_id.clone(), jsast::null())
        };
        if let Some(sn) = value::sentinel_none_expr(self.cx.table) {
            is_none = jsast::binary(
                BinOp::Or,
                is_none,
                jsast::binary(BinOp::StrictEq, opt_id.clone(), sn),
            );
        }
        if !val_is_tagged {
            let tag_is_none = jsast::binary(
                BinOp::And,
                is_obj.clone(),
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(opt_id.clone(), value::TAG),
                        jsast::string("None"),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(opt_id.clone(), value::TAG),
                        jsast::num(0),
                    ),
                ),
            );
            is_none = jsast::binary(BinOp::Or, is_none, tag_is_none);
        }
        let unwrapped = if val_is_tagged {
            let has_some_variant = self
                .cx
                .table
                .variants(peeled_val)
                .iter()
                .any(|v| self.cx.interns.str(v.name) == Some("Some"));
            if has_some_variant {
                opt_id
            } else {
                let tag_is_some = jsast::binary(
                    BinOp::And,
                    is_obj,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(opt_id.clone(), value::TAG),
                        jsast::string("Some"),
                    ),
                );
                jsast::cond(tag_is_some, jsast::member(opt_id.clone(), "_0"), opt_id)
            }
        } else {
            let tag_is_some = jsast::binary(
                BinOp::And,
                is_obj,
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(opt_id.clone(), value::TAG),
                        jsast::string("Some"),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(opt_id.clone(), value::TAG),
                        jsast::num(1),
                    ),
                ),
            );
            jsast::cond(tag_is_some, jsast::member(opt_id.clone(), "_0"), opt_id)
        };
        (is_none, unwrapped)
    }

    fn slice_rust_to_js(&mut self, expr: Expr, elem_ty: TypeId) -> Expr {
        let is_zst = self.cx.table.is_zst(elem_ty);
        let elem_needs = !is_zst && self.needs_rust_to_js_value(elem_ty);
        let s_name = self.fresh("sl");
        let s_id = jsast::id(s_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        if is_zst {
            return jsast::call(
                jsast::arrow(
                    vec![s_name],
                    jsast::new(
                        jsast::id("Array"),
                        vec![jsast::member(s_id, rcgjs_object::ptr::LEN)],
                    ),
                ),
                vec![expr],
            );
        }

        let mut stmts = vec![
            jsast::const_(n_name, jsast::member(s_id.clone(), rcgjs_object::ptr::LEN)),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(jsast::array(Vec::new()))],
            ),
        ];

        if !elem_needs {
            let sliced = self.slice_identity_array(
                jsast::member(s_id.clone(), rcgjs_object::ptr::BUF),
                Some(jsast::member(s_id, rcgjs_object::ptr::OFF)),
                n_id,
                false,
            );
            stmts.push(jsast::ret(sliced));
            return jsast::call(jsast::arrow_block(vec![s_name], stmts), vec![expr]);
        }

        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        let off_name = self.fresh("off");
        let off_id = jsast::id(off_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::const_(
            b_name,
            jsast::member(s_id.clone(), rcgjs_object::ptr::BUF),
        ));
        stmts.push(jsast::const_(
            off_name,
            jsast::member(s_id, rcgjs_object::ptr::OFF),
        ));
        stmts.push(jsast::const_(
            out_name,
            jsast::new(jsast::id("Array"), vec![n_id.clone()]),
        ));
        stmts.push(jsast::let_(i_name, jsast::num(0)));
        let converted = self.rust_to_js(
            jsast::index(b_id, jsast::binary(BinOp::Add, off_id, i_id.clone())),
            elem_ty,
        );
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id.clone(), n_id),
            vec![
                jsast::assign_stmt(jsast::index(out_id.clone(), i_id.clone()), converted),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    i_id,
                    jsast::num(1),
                )),
            ],
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![s_name], stmts), vec![expr])
    }

    fn struct_rust_to_js(&mut self, expr: Expr, ty: TypeId, fields: &[FieldDescriptor]) -> Expr {
        if self.is_json_codec() {
            return self.struct_codec_rust_to_js(expr, ty, fields);
        }
        if has_export_schema(self.cx, ty) {
            return self.struct_named_rust_to_js(expr, ty, fields);
        }
        self.bind_once(expr, "st", |this, v| {
            let mut entries = Vec::with_capacity(fields.len());
            for field in fields {
                let Some(key) = field_key_str(this.cx.interns, field.key) else {
                    continue;
                };
                let val = if this.cx.table.is_zst(field.ty) {
                    jsast::undefined()
                } else {
                    let raw = jsast::member(v.clone(), key.clone());
                    this.rust_to_js(raw, field.ty)
                };
                entries.push((key, val));
            }
            jsast::object(entries)
        })
    }

    fn enum_tagged_rust_to_js(
        &mut self,
        expr: Expr,
        ty: TypeId,
        repr: EnumRepr,
        variants: &[VariantDescriptor],
        js_tag: &str,
    ) -> Expr {
        let has_schema = has_export_schema(self.cx, ty);
        if js_tag == value::TAG && !has_schema {
            return self.enum_tagged_convert(expr, ty, repr, variants, Dir::RustToJs);
        }
        let peeled = self.cx.table.peeled(ty);
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());
        let build_variant = |this: &mut Self, idx: u32, variant: &VariantDescriptor| -> Vec<Stmt> {
            let wire_vname = variant_wire_name(this.cx, peeled, idx, variant);
            let (mut stmts, out_expr) = this.emit_named_fields_rust_to_js_stmts(
                peeled,
                idx,
                &variant.fields,
                vec![(js_tag.to_owned(), jsast::string(wire_vname))],
                |inner, _, field| {
                    inner.extract_variant_field(repr, idx, field.key, field.ty, v_id.clone())
                },
            );
            stmts.push(jsast::ret(out_expr));
            stmts
        };
        if let Some((none_v, some_v, _)) = repr.niche_variants() {
            if let Some(none_expr) = value::niche_none_expr(self.cx.table, repr) {
                let none_body = build_variant(self, none_v, &variants[none_v as usize]);
                let some_body = build_variant(self, some_v, &variants[some_v as usize]);
                let stmt = jsast::if_else(
                    jsast::binary(BinOp::StrictEq, v_id, none_expr),
                    none_body,
                    some_body,
                );
                return jsast::call(jsast::arrow_block(vec![v_name], vec![stmt]), vec![expr]);
            }
        }
        let mut cases = Vec::with_capacity(variants.len() + 1);
        for (idx, variant) in variants.iter().enumerate() {
            let Some(rust_tag) =
                value::variant_tag(self.cx.table, self.cx.interns, peeled, idx as u32)
            else {
                continue;
            };
            let body = build_variant(self, idx as u32, variant);
            let case_body = if body.len() > 1 {
                vec![Stmt::Block(body)]
            } else {
                body
            };
            cases.push(jsast::case(vec![rust_tag], case_body));
        }
        if cases.is_empty() {
            return expr;
        }
        cases.push(jsast::default_case(vec![jsast::ret(v_id.clone())]));
        let sw = jsast::switch(value::tag_expr(repr, v_id), cases);
        jsast::call(jsast::arrow_block(vec![v_name], vec![sw]), vec![expr])
    }

    #[cfg(test)]
    pub(super) fn rewrite_returns_value(&mut self, stmts: &mut [Stmt], ret_ty: TypeId) {
        for stmt in stmts.iter_mut() {
            match stmt {
                Stmt::Return(Some(expr)) => {
                    let taken = std::mem::replace(expr, Expr::Undefined);
                    *expr = self.rust_to_js(taken, ret_ty);
                }
                Stmt::Block(inner) | Stmt::LoopForever(_, inner) | Stmt::While(_, inner) => {
                    self.rewrite_returns_value(inner, ret_ty);
                }
                Stmt::If(_, then_body, else_body) => {
                    self.rewrite_returns_value(then_body, ret_ty);
                    if let Some(els) = else_body {
                        self.rewrite_returns_value(els, ret_ty);
                    }
                }
                Stmt::Switch(_, cases) => {
                    for case in cases {
                        self.rewrite_returns_value(&mut case.body, ret_ty);
                    }
                }
                Stmt::Labeled(_, inner) => {
                    self.rewrite_returns_value(std::slice::from_mut(inner.as_mut()), ret_ty);
                }
                Stmt::TryCatch { body, handler, .. } => {
                    self.rewrite_returns_value(body, ret_ty);
                    self.rewrite_returns_value(handler, ret_ty);
                }
                Stmt::FunctionDecl { .. } => {}
                _ => {}
            }
        }
    }

    #[cfg(test)]
    pub(super) fn rewrite_returns_result(&mut self, stmts: &mut Vec<Stmt>, res: &ResultInfo) {
        let mut out = Vec::with_capacity(stmts.len());
        for stmt in std::mem::take(stmts) {
            match stmt {
                Stmt::Return(Some(expr)) => {
                    out.extend(self.result_return_stmts(expr, res));
                }
                Stmt::Block(mut inner) => {
                    self.rewrite_returns_result(&mut inner, res);
                    out.push(Stmt::Block(inner));
                }
                Stmt::LoopForever(label, mut inner) => {
                    self.rewrite_returns_result(&mut inner, res);
                    out.push(Stmt::LoopForever(label, inner));
                }
                Stmt::While(cond, mut inner) => {
                    self.rewrite_returns_result(&mut inner, res);
                    out.push(Stmt::While(cond, inner));
                }
                Stmt::If(cond, mut then_body, else_body) => {
                    self.rewrite_returns_result(&mut then_body, res);
                    let else_body = else_body.map(|mut els| {
                        self.rewrite_returns_result(&mut els, res);
                        els
                    });
                    out.push(Stmt::If(cond, then_body, else_body));
                }
                Stmt::Switch(disc, mut cases) => {
                    for case in &mut cases {
                        self.rewrite_returns_result(&mut case.body, res);
                    }
                    out.push(Stmt::Switch(disc, cases));
                }
                Stmt::Labeled(label, inner) => {
                    let mut single = vec![*inner];
                    self.rewrite_returns_result(&mut single, res);
                    let wrapped = if single.len() == 1 {
                        single.pop().expect("one statement")
                    } else {
                        Stmt::Block(single)
                    };
                    out.push(Stmt::Labeled(label, Box::new(wrapped)));
                }
                Stmt::TryCatch {
                    mut body,
                    binding,
                    mut handler,
                } => {
                    self.rewrite_returns_result(&mut body, res);
                    self.rewrite_returns_result(&mut handler, res);
                    out.push(Stmt::TryCatch {
                        body,
                        binding,
                        handler,
                    });
                }
                Stmt::FunctionDecl { .. } => out.push(stmt),
                other => out.push(other),
            }
        }
        *stmts = out;
    }

    pub(super) fn result_return_stmts(&mut self, expr: Expr, res: &ResultInfo) -> Vec<Stmt> {
        let r_name = self.fresh("r");
        let r_id = jsast::id(r_name.clone());
        let Some(is_ok) = self.enum_variant_test(res.ty, res.repr, res.ok_idx, r_id.clone()) else {
            return vec![jsast::ret(expr)];
        };
        let ok_ret = if self.cx.table.is_zst(res.ok_ty) {
            jsast::ret_void()
        } else {
            let ok_val = self.extract_variant_field(
                res.repr,
                res.ok_idx,
                res.ok_field_key,
                res.ok_ty,
                r_id.clone(),
            );
            jsast::ret(self.rust_to_js(ok_val, res.ok_ty))
        };
        let err_val =
            self.extract_variant_field(res.repr, res.err_idx, res.err_field_key, res.err_ty, r_id);
        let err_js = self.rust_to_js(err_val, res.err_ty);
        let e_name = self.fresh("e");
        let e_id = jsast::id(e_name.clone());
        let thrown = build_throw_error_expr(e_id);
        vec![
            jsast::const_(r_name, expr),
            jsast::if_(is_ok, vec![ok_ret]),
            jsast::const_(e_name, err_js),
            jsast::throw(thrown),
        ]
    }
}

/// Converts a marshaled JavaScript error value `e` into a throwable `Error` instance:
/// - string -> `new Error(e)`
/// - `Error` instance -> `e` unchanged
/// - object with string `.message` -> `Object.assign(new Error(e.message), { cause: e })`
/// - anything else -> `Object.assign(new Error(String(e)), { cause: e })`
fn build_throw_error_expr(e: Expr) -> Expr {
    let is_string = jsast::binary(
        BinOp::StrictEq,
        jsast::unary(UnOp::TypeOf, e.clone()),
        jsast::string("string"),
    );
    let is_error = jsast::method_call(
        jsast::member(jsast::id("Error"), "prototype"),
        "isPrototypeOf",
        vec![e.clone()],
    );
    let has_message = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, e.clone()),
                jsast::string("object"),
            ),
            jsast::binary(BinOp::StrictNe, e.clone(), jsast::null()),
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, jsast::member(e.clone(), "message")),
            jsast::string("string"),
        ),
    );
    let msg = jsast::cond(
        has_message,
        jsast::member(e.clone(), "message"),
        jsast::call(jsast::id("String"), vec![e.clone()]),
    );
    let wrapped = jsast::method_call(
        jsast::id("Object"),
        "assign",
        vec![
            jsast::new(jsast::id("Error"), vec![msg]),
            jsast::object_of(vec![("cause", e.clone())]),
        ],
    );
    jsast::cond(
        is_string,
        jsast::new(jsast::id("Error"), vec![e.clone()]),
        jsast::cond(is_error, e, wrapped),
    )
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::semantic::DefinitionId;
    use rcgjs_object::jir::types::{
        BoundaryKind, EnumRepr, FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts,
        NominalForm, TypeDescriptor, TypeId, TypeKind, TypeMeta, VariantDescriptor,
    };
    use rcgjs_object::jsast;

    use super::super::{lower_export_out_body, BoundaryCx};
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
                    crate_id: 2,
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
                    crate_id: 2,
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
                enum_repr: Some(EnumRepr::Tag { fieldless: false }),
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        ty
    }

    #[test]
    fn custom_tag_rust_to_js_emits_custom_tag_and_preserves_default_tag_behavior() {
        let mut interns = Interns::new();
        let u32_ty = mk_u32(&mut interns, 100);
        let opt_u32 = mk_option_u32(&mut interns, 101, u32_ty);

        let custom_ty = mk_tagged_enum(
            &mut interns,
            102,
            Some("type"),
            &[
                ("Close", &[]),
                ("Resize", &[("width", u32_ty), ("height", u32_ty)]),
                ("Select", &[("index", opt_u32)]),
            ],
        );
        let default_ty = mk_tagged_enum(
            &mut interns,
            103,
            None,
            &[
                ("Resize", &[("width", u32_ty), ("height", u32_ty)]),
                ("Select", &[("index", opt_u32)]),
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

        let custom_fn = jsast::function(
            "out_custom",
            vec!["$p0".to_owned()],
            lower_export_out_body(&cx, "$p0", custom_ty),
        );
        let default_fn = jsast::function(
            "out_default",
            vec!["$p0".to_owned()],
            lower_export_out_body(&cx, "$p0", default_ty),
        );

        let custom_js = format!("{custom_fn}");
        let default_js = format!("{default_fn}");

        // Default `"TAG"` enum skips identity-only variant `Resize` (unchanged behavior).
        assert!(!default_js.contains("\"Resize\""), "{default_js}");
        assert!(default_js.contains("\"Select\""), "{default_js}");

        // Custom `"type"` enum converts every variant (unit, all-identity, and converting).
        assert!(custom_js.contains(".TAG"), "{custom_js}");
        assert!(custom_js.contains("type:"), "{custom_js}");
        assert!(custom_js.contains("\"Close\""), "{custom_js}");
        assert!(custom_js.contains("\"Resize\""), "{custom_js}");
        assert!(custom_js.contains("\"Select\""), "{custom_js}");

        let script = format!(
            r#"
            const assert = require('assert');
            {custom_js}
            {default_js}
            assert.deepStrictEqual(out_custom({{ TAG: "Close" }}), {{ type: "Close" }});
            assert.deepStrictEqual(
              out_custom({{ TAG: "Resize", width: 800, height: 600 }}),
              {{ type: "Resize", width: 800, height: 600 }}
            );
            assert.deepStrictEqual(
              out_custom({{ TAG: "Select", index: {{ TAG: "Some", _0: 3 }} }}),
              {{ type: "Select", index: 3 }}
            );
            assert.deepStrictEqual(
              out_custom({{ TAG: "Select", index: {{ TAG: "None" }} }}),
              {{ type: "Select", index: undefined }}
            );
            const rawResize = {{ TAG: "Resize", width: 10, height: 20 }};
            assert.strictEqual(out_default(rawResize), rawResize);
            assert.deepStrictEqual(
              out_default({{ TAG: "Select", index: {{ TAG: "Some", _0: 5 }} }}),
              {{ TAG: "Select", index: 5 }}
            );
            "#
        );
        let out = Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node executable must be available");
        assert!(
            out.status.success(),
            "node failed:\n{script}\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}
