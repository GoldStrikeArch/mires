//! Rust → JS value marshaling and top-level `Result<T, E>` unwrap/throw lowering driven
//! exhaustively by [`MarshalPlan`].

use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::types::{
    AllocatorIdentity, EnumRepr, FieldDescriptor, TypeId, VariantDescriptor,
};
use mires_runtime::rt_helper::ShimHelper;

use super::classify::{
    has_export_schema, is_str_ref_ty, is_string_key_ty, is_tuple_fields, is_u8_ty, raw_vec_layout,
    string_vec_field, variant_wire_name, BoxInfo, Dir, MapEntriesInfo, MarshalPlan,
    MiresJsHashMapInfo, MiresJsHashSetInfo, OptionInfo, ResultInfo, SetEntriesInfo, StdHashMapInfo,
    StdHashSetInfo,
};
use super::helpers::{
    and_all, is_proto_of, is_uint8_array_expr, or_all, typeof_is, MarshalEmitter,
};
use super::rt_call;
use crate::lower::bstr::ByteStrExpr;
use crate::lower::js::value;

impl MarshalEmitter<'_, '_> {
    pub(super) fn rust_to_js_plan(&mut self, expr: Expr, plan: &MarshalPlan<'_>) -> Expr {
        match plan {
            MarshalPlan::Identity
            | MarshalPlan::CodecBool
            | MarshalPlan::CodecInt { .. }
            | MarshalPlan::CodecFloat { .. }
            | MarshalPlan::F32Narrow
            | MarshalPlan::CodecHostCheck(_) => expr,
            MarshalPlan::CodecUnit => jsast::null(),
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
            MarshalPlan::Array { elem_ty, length } => {
                self.array_rust_to_js(expr, *elem_ty, *length)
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

    fn array_rust_to_js(&mut self, expr: Expr, elem_ty: TypeId, length: u64) -> Expr {
        if length == 0 {
            return if matches!(expr, Expr::Undefined) {
                jsast::array(Vec::new())
            } else {
                self.bind_once_rust(expr, "arr", |_, _| jsast::array(Vec::new()))
            };
        }
        if self.cx.table.is_zst(elem_ty) {
            let fill = if self.is_json_codec() {
                jsast::null()
            } else {
                jsast::undefined()
            };
            let make = || {
                jsast::method_call(
                    jsast::new(jsast::id("Array"), vec![jsast::num(length as f64)]),
                    "fill",
                    vec![fill],
                )
            };
            return if matches!(expr, Expr::Undefined) {
                make()
            } else {
                self.bind_once_rust(expr, "arr", |_, _| make())
            };
        }
        if !self.needs_rust_to_js_value(elem_ty) {
            // Internal fixed-size numeric arrays may be backed by a `TypedArray`; `Array.from`
            // always returns a fresh, detached plain JS `Array` matching the `.d.mts` tuple/array
            // contract (whereas `.slice()` on a `TypedArray` still returns a `TypedArray`).
            return jsast::method_call(jsast::id("Array"), "from", vec![expr]);
        }
        self.array_convert(expr, elem_ty, Dir::RustToJs)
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
            let raw = rt_call(ShimHelper::ReadArray, vec![expr, jsast::num(len as f64)]);
            return self.rust_to_js(raw, info.inner_ty);
        }
        self.bind_once_rust(expr, "bx", |this, p| {
            let raw = ptr::slot_element(p);
            this.rust_to_js(raw, info.inner_ty)
        })
    }

    fn option_rust_to_js(&mut self, expr: Expr, opt: &OptionInfo) -> Expr {
        let json_codec = self.is_json_codec();
        self.bind_once_rust(expr, "o", |this, v| {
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

    pub(super) fn string_rust_to_js(&mut self, expr: Expr, str_ty: TypeId) -> Expr {
        if self.cx.heap.native_string_enabled() {
            if self.cx.str_repr.is_host_utf16() {
                return jsast::member(expr, "s");
            }
            return ByteStrExpr::from_nstr_field(expr)
                .decode_to_host()
                .into_expr();
        }

        let (vec_key, vec_ty_opt, _) = string_vec_field(self.cx.table, self.cx.interns, str_ty);
        let vec_expr = jsast::member(expr, vec_key);
        let use_native_vec = self.cx.heap.native_vec_enabled()
            && vec_ty_opt.is_none_or(|vt| {
                self.cx
                    .table
                    .get(self.cx.table.peeled(vt))
                    .is_none_or(|d| d.allocator() != AllocatorIdentity::Custom)
            });

        let decode = |buf: Expr, off: Expr, len: Expr| -> Expr {
            ByteStrExpr::from_slice_parts(buf, off, len)
                .decode_to_host()
                .into_expr()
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
                let layout =
                    raw_vec_layout(this.cx.table, this.cx.interns, vec_ty_opt.unwrap_or(str_ty));
                let len = layout.len_expr(v.clone());
                let ptr = layout.ptr_expr(v);
                let p_name = this.fresh("p");
                let p_id = jsast::id(p_name.clone());
                let decoded = jsast::call(
                    jsast::arrow(
                        vec![p_name],
                        decode(
                            ptr::slot_buf(p_id.clone()),
                            ptr::slot_off(p_id),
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
            (ptr::slot_buf(p_id.clone()), Some(ptr::slot_off(p_id)))
        } else {
            (jsast::member(v_id, "buf"), None)
        }
    }

    /// Emits `const b = buf_expr; [const off = off_expr;] let i = 0; while (i < n_id) { ...; i += 1; }`
    /// passing `b[off + i]` (or `b[i]`) to `build_body`.
    fn emit_buf_index_loop(
        &mut self,
        stmts: &mut Vec<Stmt>,
        buf_expr: Expr,
        off_expr: Option<Expr>,
        n_id: Expr,
        build_body: impl FnOnce(&mut Self, Expr) -> Vec<Stmt>,
    ) {
        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        stmts.push(jsast::const_(b_name, buf_expr));
        let off_id = off_expr.map(|off| {
            let o_name = self.fresh("off");
            stmts.push(jsast::const_(o_name.clone(), off));
            jsast::id(o_name)
        });
        self.emit_index_loop(stmts, jsast::num(0), n_id, |this, i_id| {
            let idx_expr = match &off_id {
                Some(off) => jsast::binary(BinOp::Add, off.clone(), i_id),
                None => i_id,
            };
            build_body(this, jsast::index(b_id, idx_expr))
        });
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
        let native = self.cx.heap.native_vec_enabled() && is_global;
        let ta_kind = (!is_zst)
            .then(|| {
                crate::analysis::heap::native_vec_ta_kind(self.cx.table, self.cx.interns, elem_ty)
            })
            .flatten();

        if is_zst {
            let v_name = self.fresh("v");
            let v_id = jsast::id(v_name.clone());
            let (len_expr, _) = self.vec_len_and_ptr(&v_id, vec_ty, native);
            let arr = jsast::new(jsast::id("Array"), vec![len_expr]);
            let body = if self.is_json_codec() {
                jsast::method_call(arr, "fill", vec![jsast::null()])
            } else {
                arr
            };
            return jsast::call(jsast::arrow(vec![v_name], body), vec![expr]);
        }

        let emit_u8_typed_array = !self.is_json_codec() && is_u8_ty(self.cx.table, elem_ty);
        self.iife_block("v", expr, |this, v_id| {
            let n_name = this.fresh("n");
            let n_id = jsast::id(n_name.clone());
            let (len_expr, ptr_expr) = this.vec_len_and_ptr(&v_id, vec_ty, native);
            let empty_out = if emit_u8_typed_array {
                jsast::new(jsast::id("Uint8Array"), vec![jsast::num(0)])
            } else {
                jsast::array(Vec::new())
            };
            let mut stmts = vec![
                jsast::const_(n_name, len_expr),
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                    vec![jsast::ret(empty_out)],
                ),
            ];
            let (buf_expr, off_expr) = this.emit_vec_buf_expr(&mut stmts, v_id, ptr_expr);
            if emit_u8_typed_array {
                let sliced =
                    this.slice_u8_array(buf_expr, off_expr, n_id, native && ta_kind.is_some());
                stmts.push(jsast::ret(sliced));
                return stmts;
            }
            if !elem_needs {
                let sliced = this.slice_identity_array(
                    buf_expr,
                    off_expr,
                    n_id,
                    native && ta_kind.is_some(),
                );
                stmts.push(jsast::ret(sliced));
                return stmts;
            }
            let out_name = this.fresh("out");
            let out_id = jsast::id(out_name.clone());
            stmts.push(jsast::const_(
                out_name,
                jsast::new(jsast::id("Array"), vec![n_id.clone()]),
            ));
            let b_name = this.fresh("b");
            let b_id = jsast::id(b_name.clone());
            stmts.push(jsast::const_(b_name, buf_expr));
            let off_id = off_expr.map(|off| {
                let o_name = this.fresh("off");
                stmts.push(jsast::const_(o_name.clone(), off));
                jsast::id(o_name)
            });
            this.emit_index_loop(&mut stmts, jsast::num(0), n_id, |s, i_id| {
                let idx_expr = match &off_id {
                    Some(off) => jsast::binary(BinOp::Add, off.clone(), i_id.clone()),
                    None => i_id.clone(),
                };
                let e_name = s.fresh("e");
                let converted = s.rust_to_js(jsast::id(e_name.clone()), elem_ty);
                vec![
                    jsast::const_(e_name, jsast::index(b_id, idx_expr)),
                    jsast::assign_stmt(jsast::AssignTarget::index(out_id.clone(), i_id), converted),
                ]
            });
            stmts.push(jsast::ret(out_id));
            stmts
        })
    }

    fn slice_u8_array(
        &mut self,
        buf_expr: Expr,
        off_expr: Option<Expr>,
        len_expr: Expr,
        known_u8_typed_array: bool,
    ) -> Expr {
        if known_u8_typed_array && off_expr.is_none() {
            return jsast::method_call(buf_expr, "slice", vec![jsast::num(0), len_expr]);
        }
        self.iife_block("b", buf_expr, |this, b_id| {
            let mut stmts = Vec::new();
            let len_name = this.fresh("len");
            let len_id = jsast::id(len_name.clone());
            stmts.push(jsast::const_(len_name, len_expr));
            let off_id = off_expr.map(|off| {
                let off_name = this.fresh("off");
                stmts.push(jsast::const_(off_name.clone(), off));
                jsast::id(off_name)
            });
            let (start, end) = match &off_id {
                Some(off) => (
                    off.clone(),
                    jsast::binary(BinOp::Add, off.clone(), len_id.clone()),
                ),
                None => (jsast::num(0), len_id.clone()),
            };
            let ta_slice = jsast::method_call(b_id.clone(), "slice", vec![start, end]);
            if known_u8_typed_array {
                stmts.push(jsast::ret(ta_slice));
                return stmts;
            }
            stmts.push(jsast::if_(
                is_uint8_array_expr(b_id.clone()),
                vec![jsast::ret(ta_slice)],
            ));
            let out_name = this.fresh("out");
            let out_id = jsast::id(out_name.clone());
            stmts.push(jsast::const_(
                out_name,
                jsast::new(jsast::id("Uint8Array"), vec![len_id.clone()]),
            ));
            this.emit_index_loop(&mut stmts, jsast::num(0), len_id, |_, i_id| {
                let src_idx = match &off_id {
                    Some(off) => jsast::binary(BinOp::Add, off.clone(), i_id.clone()),
                    None => i_id.clone(),
                };
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::index(out_id.clone(), i_id),
                    jsast::index(b_id, src_idx),
                )]
            });
            stmts.push(jsast::ret(out_id));
            stmts
        })
    }

    fn slice_identity_array(
        &mut self,
        buf_expr: Expr,
        off_expr: Option<Expr>,
        len_expr: Expr,
        known_typed_array: bool,
    ) -> Expr {
        self.iife_block("b", buf_expr, |this, b_id| {
            let mut stmts = Vec::new();
            let len_name = this.fresh("len");
            let len_id = jsast::id(len_name.clone());
            stmts.push(jsast::const_(len_name, len_expr));
            let off_id = off_expr.map(|off| {
                let off_name = this.fresh("off");
                stmts.push(jsast::const_(off_name.clone(), off));
                jsast::id(off_name)
            });
            if !known_typed_array {
                let (start, end) = match &off_id {
                    Some(off) => (
                        off.clone(),
                        jsast::binary(BinOp::Add, off.clone(), len_id.clone()),
                    ),
                    None => (jsast::num(0), len_id.clone()),
                };
                stmts.push(jsast::if_(
                    jsast::not(jsast::method_call(
                        jsast::id("ArrayBuffer"),
                        "isView",
                        vec![b_id.clone()],
                    )),
                    vec![jsast::ret(jsast::method_call(
                        b_id.clone(),
                        "slice",
                        vec![start, end],
                    ))],
                ));
            }
            let out_name = this.fresh("out");
            let out_id = jsast::id(out_name.clone());
            stmts.push(jsast::const_(
                out_name,
                jsast::new(jsast::id("Array"), vec![len_id.clone()]),
            ));
            this.emit_index_loop(&mut stmts, jsast::num(0), len_id, |_, i_id| {
                let src_idx = match &off_id {
                    Some(off) => jsast::binary(BinOp::Add, off.clone(), i_id.clone()),
                    None => i_id.clone(),
                };
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::index(out_id.clone(), i_id),
                    jsast::index(b_id, src_idx),
                )]
            });
            stmts.push(jsast::ret(out_id));
            stmts
        })
    }

    /// Stores `(js_key, js_val)` into either a plain JS object (`__proto__`-safe via
    /// `Object.defineProperty`) or a JS `Map` (`out.set`).
    fn store_map_entry(
        &mut self,
        out_id: Expr,
        js_key: Expr,
        js_val: Expr,
        string_key: bool,
    ) -> Vec<Stmt> {
        if !string_key {
            return vec![jsast::expr_stmt(jsast::method_call(
                out_id,
                "set",
                vec![js_key, js_val],
            ))];
        }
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
        let normal_assign = jsast::assign_stmt(jsast::AssignTarget::index(out_id, k_id), v_id);
        vec![
            jsast::const_(k_name, js_key),
            jsast::const_(v_name, js_val),
            jsast::if_else(is_proto, vec![define_proto], vec![normal_assign]),
        ]
    }

    fn map_entries_rust_to_js(&mut self, expr: Expr, info: &MapEntriesInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        let key_is_bstr_str = is_str_ref_ty(self.cx.table, info.key_ty);
        let key_is_zst = self.cx.table.is_zst(info.key_ty);
        let val_is_zst = self.cx.table.is_zst(info.val_ty);
        let pair_is_zst = self.cx.table.is_zst(info.pair_ty);
        let pair_transparent = self
            .cx
            .table
            .get(info.pair_ty)
            .and_then(|d| d.js.transparent)
            .is_some();
        let native = self.cx.heap.native_vec_enabled() && info.is_global;

        self.iife_block("me", expr, |this, v_id| {
            let out_name = this.fresh("out");
            let out_id = jsast::id(out_name.clone());
            let n_name = this.fresh("n");
            let n_id = jsast::id(n_name.clone());
            let init_out = if string_key {
                jsast::object(Vec::new())
            } else {
                jsast::new(jsast::id("Map"), Vec::new())
            };
            let (len_expr, ptr_expr) = this.vec_len_and_ptr(&v_id, info.vec_ty, native);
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
                return stmts;
            }
            let (buf_expr, off_expr) = this.emit_vec_buf_expr(&mut stmts, v_id, ptr_expr);
            this.emit_buf_index_loop(&mut stmts, buf_expr, off_expr, n_id, |s, elem_expr| {
                let entry_name = s.fresh("e");
                let entry_id = jsast::id(entry_name.clone());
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
                    s.cx.str_ref_out(raw_key)
                } else {
                    s.rust_to_js(raw_key, info.key_ty)
                };
                let js_val = if val_is_zst {
                    jsast::undefined()
                } else {
                    s.rust_to_js(raw_val, info.val_ty)
                };
                let mut body = vec![jsast::const_(entry_name, elem_expr)];
                body.extend(s.store_map_entry(out_id.clone(), js_key, js_val, string_key));
                body
            });
            stmts.push(jsast::ret(out_id));
            stmts
        })
    }

    fn set_entries_rust_to_js(&mut self, expr: Expr, info: &SetEntriesInfo) -> Expr {
        let elem_is_bstr_str = is_str_ref_ty(self.cx.table, info.elem_ty);
        let elem_is_zst = self.cx.table.is_zst(info.elem_ty);
        let native = self.cx.heap.native_vec_enabled() && info.is_global;

        self.iife_block("se", expr, |this, v_id| {
            let out_name = this.fresh("out");
            let out_id = jsast::id(out_name.clone());
            let n_name = this.fresh("n");
            let n_id = jsast::id(n_name.clone());
            let (len_expr, ptr_expr) = this.vec_len_and_ptr(&v_id, info.vec_ty, native);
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
                return stmts;
            }
            let (buf_expr, off_expr) = this.emit_vec_buf_expr(&mut stmts, v_id, ptr_expr);
            this.emit_buf_index_loop(&mut stmts, buf_expr, off_expr, n_id, |s, raw_elem| {
                let js_elem = if elem_is_bstr_str {
                    s.cx.str_ref_out(raw_elem)
                } else {
                    s.rust_to_js(raw_elem, info.elem_ty)
                };
                vec![jsast::expr_stmt(jsast::method_call(
                    out_id.clone(),
                    "add",
                    vec![js_elem],
                ))]
            });
            stmts.push(jsast::ret(out_id));
            stmts
        })
    }

    fn emit_std_dense_rust_to_js(
        &mut self,
        prefix: &str,
        expr: Expr,
        map: &StdHashMapInfo,
        is_set: bool,
        get_map: impl FnOnce(&Self, Expr) -> Expr,
    ) -> Expr {
        let string_key = !is_set && is_string_key_ty(self.cx.table, map.key_ty);
        let key_is_zst = self.cx.table.is_zst(map.key_ty);
        let key_is_bstr_str = is_str_ref_ty(self.cx.table, map.key_ty);
        let val_is_zst = is_set || self.cx.table.is_zst(map.val_ty);
        let keys_native = self.cx.heap.native_vec_enabled() && map.keys_is_global;
        let vals_native = self.cx.heap.native_vec_enabled() && map.vals_is_global;

        self.iife_block(prefix, expr, |this, root_id| {
            let out_name = this.fresh("out");
            let out_id = jsast::id(out_name.clone());
            let map_expr = get_map(this, root_id);
            let kv_name = this.fresh("kv");
            let kv_id = jsast::id(kv_name.clone());
            let n_name = this.fresh("n");
            let n_id = jsast::id(n_name.clone());
            let init_out = if is_set {
                jsast::new(jsast::id("Set"), Vec::new())
            } else if string_key {
                jsast::object(Vec::new())
            } else {
                jsast::new(jsast::id("Map"), Vec::new())
            };
            let keys_expr =
                value::field_expr(this.cx.interns, map_expr.clone(), map.keys_field_key);
            let (len_expr, keys_ptr_expr) =
                this.vec_len_and_ptr(&kv_id, map.keys_vec_ty, keys_native);
            let mut stmts = vec![
                jsast::const_(out_name, init_out),
                jsast::const_(kv_name, keys_expr),
                jsast::const_(n_name, len_expr),
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                    vec![jsast::ret(out_id.clone())],
                ),
            ];
            let key_buf = if key_is_zst {
                None
            } else {
                let (kb_expr, koff_expr) = this.emit_vec_buf_expr(&mut stmts, kv_id, keys_ptr_expr);
                let kb_name = this.fresh("kb");
                stmts.push(jsast::const_(kb_name.clone(), kb_expr));
                let koff_id = koff_expr.map(|off| {
                    let o_name = this.fresh("koff");
                    stmts.push(jsast::const_(o_name.clone(), off));
                    jsast::id(o_name)
                });
                Some((jsast::id(kb_name), koff_id))
            };
            let val_buf = if val_is_zst {
                None
            } else {
                let vv_name = this.fresh("vv");
                let vv_id = jsast::id(vv_name.clone());
                let vals_expr = value::field_expr(this.cx.interns, map_expr, map.vals_field_key);
                stmts.push(jsast::const_(vv_name, vals_expr));
                let (_, vals_ptr_expr) = this.vec_len_and_ptr(&vv_id, map.vals_vec_ty, vals_native);
                let (vb_expr, voff_expr) = this.emit_vec_buf_expr(&mut stmts, vv_id, vals_ptr_expr);
                let vb_name = this.fresh("vb");
                stmts.push(jsast::const_(vb_name.clone(), vb_expr));
                let voff_id = voff_expr.map(|off| {
                    let o_name = this.fresh("voff");
                    stmts.push(jsast::const_(o_name.clone(), off));
                    jsast::id(o_name)
                });
                Some((jsast::id(vb_name), voff_id))
            };
            this.emit_index_loop(&mut stmts, jsast::num(0), n_id, |s, i_id| {
                let mut body = Vec::new();
                let js_key = if let Some((kb_id, koff_id)) = &key_buf {
                    let k_idx = match koff_id {
                        Some(off) => jsast::binary(BinOp::Add, off.clone(), i_id.clone()),
                        None => i_id.clone(),
                    };
                    let rk_name = s.fresh("rk");
                    let rk_id = jsast::id(rk_name.clone());
                    body.push(jsast::const_(rk_name, jsast::index(kb_id.clone(), k_idx)));
                    if key_is_bstr_str {
                        s.cx.str_ref_out(rk_id)
                    } else {
                        s.rust_to_js(rk_id, map.key_ty)
                    }
                } else {
                    jsast::undefined()
                };
                if is_set {
                    body.push(jsast::expr_stmt(jsast::method_call(
                        out_id.clone(),
                        "add",
                        vec![js_key],
                    )));
                } else {
                    let js_val = if let Some((vb_id, voff_id)) = &val_buf {
                        let v_idx = match voff_id {
                            Some(off) => jsast::binary(BinOp::Add, off.clone(), i_id),
                            None => i_id,
                        };
                        let rv_name = s.fresh("rv");
                        let rv_id = jsast::id(rv_name.clone());
                        body.push(jsast::const_(rv_name, jsast::index(vb_id.clone(), v_idx)));
                        s.rust_to_js(rv_id, map.val_ty)
                    } else {
                        jsast::undefined()
                    };
                    body.extend(s.store_map_entry(out_id.clone(), js_key, js_val, string_key));
                }
                body
            });
            stmts.push(jsast::ret(out_id));
            stmts
        })
    }

    fn std_hashmap_rust_to_js(&mut self, expr: Expr, info: &StdHashMapInfo) -> Expr {
        self.emit_std_dense_rust_to_js("hm", expr, info, false, |_, m_id| m_id)
    }

    fn std_hashset_rust_to_js(&mut self, expr: Expr, info: &StdHashSetInfo) -> Expr {
        self.emit_std_dense_rust_to_js("hs", expr, &info.map, true, |this, hs_id| {
            value::field_expr(this.cx.interns, hs_id, info.map_field_key)
        })
    }

    fn mires_js_hashmap_rust_to_js(&mut self, expr: Expr, info: &MiresJsHashMapInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        let val_is_zst = self.cx.table.is_zst(info.val_ty);
        let opt_info = self.find_map_entry_option(info.val_ty);

        self.iife_block("hm", expr, |this, m_id| {
            let out_name = this.fresh("out");
            let out_id = jsast::id(out_name.clone());
            let rk_name = this.fresh("rk");
            let rk_id = jsast::id(rk_name.clone());
            let re_name = this.fresh("re");
            let re_id = jsast::id(re_name.clone());
            let init_out = if string_key {
                jsast::object(Vec::new())
            } else {
                jsast::new(jsast::id("Map"), Vec::new())
            };
            let js_key = if string_key && this.cx.str_repr.is_bytes() {
                ByteStrExpr::from_bytes(rk_id).decode_to_host().into_expr()
            } else {
                rk_id
            };
            let opt_name = this.fresh("ev");
            let opt_id = jsast::id(opt_name.clone());
            let mut cb_body = vec![jsast::const_(opt_name, jsast::member(re_id, "value"))];

            let store = |s: &mut Self, raw_val: Expr| -> Vec<Stmt> {
                let js_val = if val_is_zst {
                    if s.is_json_codec() {
                        jsast::null()
                    } else {
                        jsast::undefined()
                    }
                } else {
                    s.rust_to_js(raw_val, info.val_ty)
                };
                s.store_map_entry(out_id.clone(), js_key.clone(), js_val, string_key)
            };

            if let Some(opt) = opt_info {
                if let Some(is_none) =
                    this.enum_variant_test(opt.ty, opt.repr, opt.none_idx, opt_id.clone())
                {
                    let payload = this.extract_variant_field(
                        opt.repr,
                        opt.some_idx,
                        opt.some_field_key,
                        opt.inner_ty,
                        opt_id,
                    );
                    let body_stmts = store(this, payload);
                    cb_body.push(jsast::if_(jsast::not(is_none), body_stmts));
                } else {
                    let body_stmts = store(this, opt_id);
                    cb_body.extend(body_stmts);
                }
            } else {
                let (is_none, unwrapped) = this.dynamic_map_entry_unwrap(opt_id, info.val_ty);
                let body_stmts = store(this, unwrapped);
                cb_body.push(jsast::if_(jsast::not(is_none), body_stmts));
            }

            vec![
                jsast::const_(out_name, init_out),
                jsast::expr_stmt(jsast::method_call(
                    m_id,
                    "forEach",
                    vec![jsast::arrow_block(vec![re_name, rk_name], cb_body)],
                )),
                jsast::ret(out_id),
            ]
        })
    }

    fn mires_js_hashset_rust_to_js(&mut self, expr: Expr, info: &MiresJsHashSetInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.elem_ty);
        if string_key && self.cx.str_repr.is_bytes() {
            return self.iife_block("hs", expr, |this, hs_id| {
                let out_name = this.fresh("out");
                let out_id = jsast::id(out_name.clone());
                let k_name = this.fresh("k");
                let k_id = jsast::id(k_name.clone());
                let v_name = this.fresh("_v");
                vec![
                    jsast::const_(out_name, jsast::new(jsast::id("Set"), Vec::new())),
                    jsast::expr_stmt(jsast::method_call(
                        hs_id,
                        "forEach",
                        vec![jsast::arrow_block(
                            vec![v_name, k_name],
                            vec![jsast::expr_stmt(jsast::method_call(
                                out_id.clone(),
                                "add",
                                vec![ByteStrExpr::from_bytes(k_id).decode_to_host().into_expr()],
                            ))],
                        )],
                    )),
                    jsast::ret(out_id),
                ]
            });
        }
        jsast::new(
            jsast::id("Set"),
            vec![jsast::method_call(expr, "keys", Vec::new())],
        )
    }

    fn dynamic_map_entry_unwrap(&self, opt_id: Expr, val_ty: TypeId) -> (Expr, Expr) {
        let eq = |lhs, rhs| jsast::binary(BinOp::StrictEq, lhs, rhs);
        let tag_eq = |rhs| eq(jsast::member(opt_id.clone(), value::TAG), rhs);
        let val_is_zst = self.cx.table.is_zst(val_ty);
        let peeled_val = self.cx.table.peeled(val_ty);
        let val_is_tagged = matches!(
            self.cx.table.enum_repr(peeled_val),
            Some(
                EnumRepr::Wire(
                    mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }
                        | mires_object::jir::types::WireEnumRepr::State
                ) | EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
                    fieldless: false
                })
            )
        );
        let is_obj = jsast::binary(
            BinOp::And,
            typeof_is(opt_id.clone(), "object"),
            jsast::binary(BinOp::StrictNe, opt_id.clone(), jsast::null()),
        );
        let mut is_none = if val_is_zst {
            or_all([
                eq(opt_id.clone(), jsast::string("None")),
                eq(opt_id.clone(), jsast::num(0)),
            ])
        } else {
            eq(opt_id.clone(), jsast::null())
        };
        if let Some(sn) = value::sentinel_none_expr(self.cx.table) {
            is_none = or_all([is_none, eq(opt_id.clone(), sn)]);
        }
        if !val_is_tagged {
            let tag_is_none = jsast::binary(
                BinOp::And,
                is_obj.clone(),
                or_all([tag_eq(jsast::string("None")), tag_eq(jsast::num(0))]),
            );
            is_none = or_all([is_none, tag_is_none]);
        }
        let unwrapped = if val_is_tagged
            && self
                .cx
                .table
                .variants(peeled_val)
                .iter()
                .any(|v| self.cx.interns.str(v.name) == Some("Some"))
        {
            opt_id
        } else {
            let some_tag = if val_is_tagged {
                tag_eq(jsast::string("Some"))
            } else {
                or_all([tag_eq(jsast::string("Some")), tag_eq(jsast::num(1))])
            };
            let tag_is_some = jsast::binary(BinOp::And, is_obj, some_tag);
            jsast::cond(tag_is_some, jsast::member(opt_id.clone(), "_0"), opt_id)
        };
        (is_none, unwrapped)
    }

    fn slice_rust_to_js(&mut self, expr: Expr, elem_ty: TypeId) -> Expr {
        let is_zst = self.cx.table.is_zst(elem_ty);
        let elem_needs = !is_zst && self.needs_rust_to_js_value(elem_ty);
        if is_zst {
            let s_name = self.fresh("sl");
            let s_id = jsast::id(s_name.clone());
            return jsast::call(
                jsast::arrow(
                    vec![s_name],
                    jsast::new(jsast::id("Array"), vec![ptr::slot_len(s_id)]),
                ),
                vec![expr],
            );
        }

        let emit_u8_typed_array = !self.is_json_codec() && is_u8_ty(self.cx.table, elem_ty);
        self.iife_block("sl", expr, |this, s_id| {
            let n_name = this.fresh("n");
            let n_id = jsast::id(n_name.clone());
            let empty_out = if emit_u8_typed_array {
                jsast::new(jsast::id("Uint8Array"), vec![jsast::num(0)])
            } else {
                jsast::array(Vec::new())
            };
            let mut stmts = vec![
                jsast::const_(n_name, ptr::slot_len(s_id.clone())),
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                    vec![jsast::ret(empty_out)],
                ),
            ];
            let buf_expr = ptr::slot_buf(s_id.clone());
            let off_expr = Some(ptr::slot_off(s_id));
            if emit_u8_typed_array {
                let sliced = this.slice_u8_array(buf_expr, off_expr, n_id, false);
                stmts.push(jsast::ret(sliced));
                return stmts;
            }
            if !elem_needs {
                let sliced = this.slice_identity_array(buf_expr, off_expr, n_id, false);
                stmts.push(jsast::ret(sliced));
                return stmts;
            }
            let out_name = this.fresh("out");
            let out_id = jsast::id(out_name.clone());
            stmts.push(jsast::const_(
                out_name,
                jsast::new(jsast::id("Array"), vec![n_id.clone()]),
            ));
            let b_name = this.fresh("b");
            let b_id = jsast::id(b_name.clone());
            stmts.push(jsast::const_(b_name, buf_expr));
            let off_id = off_expr.map(|off| {
                let o_name = this.fresh("off");
                stmts.push(jsast::const_(o_name.clone(), off));
                jsast::id(o_name)
            });
            this.emit_index_loop(&mut stmts, jsast::num(0), n_id, |s, i_id| {
                let idx_expr = match &off_id {
                    Some(off) => jsast::binary(BinOp::Add, off.clone(), i_id.clone()),
                    None => i_id.clone(),
                };
                let e_name = s.fresh("e");
                let converted = s.rust_to_js(jsast::id(e_name.clone()), elem_ty);
                vec![
                    jsast::const_(e_name, jsast::index(b_id, idx_expr)),
                    jsast::assign_stmt(jsast::AssignTarget::index(out_id.clone(), i_id), converted),
                ]
            });
            stmts.push(jsast::ret(out_id));
            stmts
        })
    }

    fn struct_rust_to_js(&mut self, expr: Expr, ty: TypeId, fields: &[FieldDescriptor]) -> Expr {
        if fields.is_empty() {
            return if self.is_json_codec() {
                jsast::null()
            } else {
                jsast::undefined()
            };
        }
        if is_tuple_fields(self.cx, ty, 0, fields) {
            return self.tuple_fields_codec_rust_to_js(expr, ty, 0, fields, |this, idx, f, src| {
                this.struct_field_read_expr(ty, idx, f, src)
            });
        }
        self.struct_named_rust_to_js(expr, ty, fields)
    }

    fn enum_tagged_rust_to_js(
        &mut self,
        expr: Expr,
        ty: TypeId,
        repr: EnumRepr,
        variants: &[VariantDescriptor],
        js_tag: &str,
    ) -> Expr {
        if js_tag == value::TAG && !has_export_schema(self.cx, ty) {
            return self.enum_tagged_convert(expr, ty, repr, variants, Dir::RustToJs);
        }
        let peeled = self.cx.table.peeled(ty);
        self.emit_enum_rust_to_js_dispatch(
            expr,
            peeled,
            Some(repr),
            variants,
            true,
            |this, idx, variant, v_id| {
                let wire_vname = variant_wire_name(this.cx, peeled, idx, variant);
                let (mut stmts, out_expr) = this.emit_named_fields_rust_to_js_stmts(
                    peeled,
                    idx,
                    variant.fields.as_slice(),
                    vec![(js_tag.to_owned(), jsast::string(wire_vname))],
                    |inner, _, field| {
                        inner.extract_variant_field(repr, idx, field.key, field.ty, v_id.clone())
                    },
                );
                stmts.push(jsast::ret(out_expr));
                stmts
            },
        )
    }

    #[cfg(test)]
    pub(super) fn rewrite_returns_value(&mut self, stmts: &mut [Stmt], ret_ty: TypeId) {
        for stmt in stmts.iter_mut() {
            match stmt {
                Stmt::Return(Some(expr)) => {
                    let taken = std::mem::replace(expr, Expr::Undefined);
                    *expr = self.rust_to_js(taken, ret_ty);
                }
                Stmt::Block(inner) | Stmt::LoopForever(inner) | Stmt::While(_, inner) => {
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
                        self.rewrite_returns_value(case.body_mut(), ret_ty);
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
                Stmt::LoopForever(mut inner) => {
                    self.rewrite_returns_result(&mut inner, res);
                    out.push(Stmt::LoopForever(inner));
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
                        self.rewrite_returns_result(case.body_mut(), res);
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
    let has_message = and_all([
        typeof_is(e.clone(), "object"),
        jsast::binary(BinOp::StrictNe, e.clone(), jsast::null()),
        typeof_is(jsast::member(e.clone(), "message"), "string"),
    ]);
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
        typeof_is(e.clone(), "string"),
        jsast::new(jsast::id("Error"), vec![e.clone()]),
        jsast::cond(is_proto_of("Error", e.clone()), e, wrapped),
    )
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use mires_jsast::jsast;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, TypeDescriptor, TypeId,
        TypeKind, VariantDescriptor,
    };

    use super::super::{lower_export_out_body, BoundaryCx};
    use crate::analysis::heap::HeapPlan;

    fn mk_u32(interns: &mut Interns, id: u128) -> TypeId {
        let ty = TypeId(id);
        interns.intern_type(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                is_freeze: false,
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
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: mires_object::index_vec::IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_0),
                                    ty: inner,
                                    offset: 0,
                                },
                            ]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta {
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                        ..mires_object::jir::types::EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Enum(
                    mires_object::jir::types::WireEnumRepr::Tag { fieldless: false },
                ),
                is_freeze: false,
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
                fields: mires_object::index_vec::IndexVec::from(
                    fields
                        .iter()
                        .enumerate()
                        .map(|(fi, (fname, fty))| FieldDescriptor {
                            key: FieldKey::Name(interns.intern_str(fname)),
                            ty: *fty,
                            offset: (fi * 4) as u64,
                        })
                        .collect::<Vec<_>>(),
                ),
                logical_discr: idx as i128,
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
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vds),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Enum(
                    mires_object::jir::types::WireEnumRepr::Tag { fieldless: false },
                ),
                is_freeze: false,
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
            str_repr: crate::lower::StrWireRepr::Bytes,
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
