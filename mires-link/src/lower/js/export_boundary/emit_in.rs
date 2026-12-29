//! JS → Rust value marshaling driven exhaustively by [`MarshalPlan`].

use mires_jsast::jsast::{self, BinOp, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::jir::types::{AllocatorIdentity, FieldDescriptor, TypeId, TypeKind, TypeTable};
use mires_runtime::rt_helper::ShimHelper;

use super::classify::{
    classify, field_key_str, has_export_schema, is_string_key_ty, is_tuple_fields, is_u8_ty,
    raw_vec_layout, string_vec_field, BoxInfo, Dir, MapEntriesInfo, MarshalPlan,
    MiresJsHashMapInfo, MiresJsHashSetInfo, OptionInfo, SetEntriesInfo,
};
use super::helpers::{
    and_all, guard_array_len, guard_plain_object, guard_type_error, is_array_expr,
    is_nullish_loose, is_plain_object_expr, is_proto_of, is_uint8_array_expr, or_all, typeof_is,
    typeof_ne, MarshalEmitter,
};
use super::{rt_call, rt_member};
use crate::lower::bstr::HostStrExpr;
use crate::lower::js::ast_util::{TypedArrayKind, TypedArrayKindExt};
use crate::lower::js::value;

/// Exhaustive backing storage representation for native `Vec<T, Global>` elements.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NativeVecStorage {
    Zst,
    TypedArray(TypedArrayKind),
    JsArray { tracked: bool },
}

impl NativeVecStorage {
    const fn is_zst(self) -> bool {
        matches!(self, Self::Zst)
    }

    const fn typed_array(self) -> Option<TypedArrayKind> {
        match self {
            Self::TypedArray(kind) => Some(kind),
            Self::Zst | Self::JsArray { .. } => None,
        }
    }

    const fn is_tracked(self) -> bool {
        matches!(self, Self::JsArray { tracked: true })
    }

    fn empty_buf(self) -> Expr {
        match self {
            Self::TypedArray(kind) => kind.new_expr(jsast::num(0)),
            Self::JsArray { .. } | Self::Zst => jsast::array(Vec::new()),
        }
    }

    fn alloc_buf(self, len: Expr) -> Expr {
        match self {
            Self::TypedArray(kind) => kind.new_expr(len),
            Self::JsArray { .. } | Self::Zst => jsast::new(jsast::id("Array"), vec![len]),
        }
    }
}

/// Precomputed element layout facts for native `Vec<T, Global>` JS→Rust conversion.
struct NativeVecElem {
    elem_ty: TypeId,
    elem_needs: bool,
    storage: NativeVecStorage,
}

impl MarshalEmitter<'_, '_> {
    pub(super) fn js_to_rust_plan(&mut self, expr: Expr, plan: &MarshalPlan<'_>) -> Expr {
        match plan {
            MarshalPlan::Identity | MarshalPlan::StdHashMap(_) | MarshalPlan::StdHashSet(_) => expr,
            MarshalPlan::CodecUnit => self.codec_unit_js_to_rust(expr),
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
            MarshalPlan::F32Narrow => jsast::fround(expr),
            MarshalPlan::CodecChar => self.codec_char_js_to_rust(expr),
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
            MarshalPlan::HostHashMap(info) => self.mires_js_hashmap_js_to_rust(expr, info),
            MarshalPlan::HostHashSet(info) => self.mires_js_hashset_js_to_rust(expr, info),
            MarshalPlan::Tuple(elems) => self.tuple_js_to_rust(expr, elems),
            MarshalPlan::Array { elem_ty, length } => {
                self.array_js_to_rust(expr, *elem_ty, *length)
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
            } => {
                let raw_tags = *js_tag == value::TAG && !has_export_schema(self.cx, *ty);
                if raw_tags && !self.input_policy().check_shape {
                    self.enum_tagged_convert(expr, *ty, *repr, variants, Dir::JsToRust)
                } else {
                    self.enum_tagged_decode_js_to_rust(
                        expr,
                        *ty,
                        Some(*repr),
                        variants,
                        js_tag,
                        raw_tags,
                    )
                }
            }
            MarshalPlan::EnumCodec {
                ty,
                variants,
                tag_key,
                ..
            } => self.enum_codec_js_to_rust(expr, *ty, variants, *tag_key),
        }
    }

    fn str_ref_js_to_rust(&mut self, expr: Expr) -> Expr {
        if !self.input_policy().check_shape {
            return self.cx.str_ref_in(expr);
        }
        self.guarded_iife(
            "str",
            expr,
            |v| typeof_ne(v, "string"),
            "expected string",
            |this, s_id| this.cx.str_ref_in(s_id),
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
        if self.cx.heap.typed_heap_enabled() {
            return if tracked {
                rt_call(ShimHelper::TBoxNewTracked, vec![val])
            } else {
                ptr::slot(jsast::array(vec![val]), jsast::num(0))
            };
        }
        self.iife_block("x", val, |this, x_id| {
            let b_name = this.fresh("b");
            let b_id = jsast::id(b_name.clone());
            let p_name = this.fresh("p");
            let p_id = jsast::id(p_name.clone());
            let m_name = this.fresh("m");
            let m_id = jsast::id(m_name.clone());
            let mut stmts = vec![
                jsast::const_(b_name, jsast::array(vec![x_id.clone()])),
                jsast::const_(
                    p_name,
                    rt_call(
                        ShimHelper::Register,
                        vec![
                            b_id.clone(),
                            jsast::num(info.elem_size as f64),
                            jsast::boolean(false),
                        ],
                    ),
                ),
                jsast::const_(
                    m_name,
                    jsast::method_call(rt_member(ShimHelper::Blocks), "get", vec![b_id]),
                ),
            ];
            if info.elem_size != 1 {
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(m_id.clone(), "es"),
                    jsast::num(info.elem_size as f64),
                ));
            } else if is_indirect {
                stmts.push(jsast::assign_stmt(
                    jsast::AssignTarget::member(m_id.clone(), "ind1"),
                    jsast::boolean(true),
                ));
            }
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(m_id, "fresh"),
                jsast::boolean(false),
            ));
            if tracked {
                let cond = and_all([
                    jsast::binary(BinOp::StrictNe, x_id.clone(), jsast::null()),
                    typeof_is(x_id.clone(), "object"),
                    jsast::binary(BinOp::StrictNe, rt_member(ShimHelper::Boxes), jsast::null()),
                ]);
                stmts.push(jsast::if_(
                    cond,
                    vec![jsast::expr_stmt(jsast::method_call(
                        rt_member(ShimHelper::Boxes),
                        "set",
                        vec![x_id, p_id.clone()],
                    ))],
                ));
            }
            stmts.push(jsast::ret(p_id));
            stmts
        })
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
            jsast::cond(is_nullish_loose(v), rust_none, rust_some)
        })
    }

    fn string_js_to_rust(&mut self, expr: Expr, str_ty: TypeId) -> Expr {
        if self.input_policy().check_shape {
            return self.guarded_iife(
                "str",
                expr,
                |v| typeof_ne(v, "string"),
                "expected string",
                |this, s_id| this.string_js_to_rust_unchecked(s_id, str_ty),
            );
        }
        self.string_js_to_rust_unchecked(expr, str_ty)
    }

    fn string_js_to_rust_unchecked(&mut self, expr: Expr, str_ty: TypeId) -> Expr {
        if self.cx.heap.native_string_enabled() {
            let is_host_utf16 = self.cx.str_repr.is_host_utf16();
            let convert = |v: Expr| {
                if is_host_utf16 {
                    HostStrExpr::from_host(v)
                        .sanitize_for_host_utf16()
                        .into_expr()
                } else {
                    HostStrExpr::from_host(v).encode_to_bytes().into_expr()
                }
            };
            if !self.cx.heap.string_capacity_observed() {
                return jsast::object_of(vec![("s", convert(expr))]);
            }
            return self.iife_block("v", expr, |this, v_id| {
                let s_name = this.fresh("s");
                let s_id = jsast::id(s_name.clone());
                vec![
                    jsast::const_(s_name, convert(v_id)),
                    jsast::ret(jsast::object_of(vec![
                        ("s", s_id.clone()),
                        ("cap", jsast::member(s_id, "length")),
                    ])),
                ]
            });
        }

        let (vec_key, vec_ty_opt, str_extras) =
            string_vec_field(self.cx.table, self.cx.interns, str_ty);
        let bytes_call = rt_call(
            ShimHelper::BstrBytesMut,
            vec![HostStrExpr::from_host(expr).encode_to_bytes().into_expr()],
        );

        let use_native_vec = self.cx.heap.native_vec_enabled()
            && vec_ty_opt.is_none_or(|vt| {
                self.cx
                    .table
                    .get(self.cx.table.peeled(vt))
                    .is_none_or(|d| d.allocator() != AllocatorIdentity::Custom)
            });

        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        let vec_expr = if use_native_vec {
            // `bstr_bytes_mut` already returns a fresh `Uint8Array`.
            let buf_expr = ptr::slot_buf(b_id.clone());
            jsast::object_of(vec![("buf", buf_expr), ("len", ptr::slot_len(b_id))])
        } else {
            let layout =
                raw_vec_layout(self.cx.table, self.cx.interns, vec_ty_opt.unwrap_or(str_ty));
            let len_expr = ptr::slot_len(b_id.clone());
            let buf_expr = if !self.cx.heap.typed_heap_enabled() {
                // RawVec debug `realloc` sets `active.length`, which requires a plain JS `Array`.
                jsast::method_call(jsast::id("Array"), "from", vec![ptr::slot_buf(b_id)])
            } else {
                ptr::slot_buf(b_id)
            };
            let non_empty_ptr = if self.cx.heap.typed_heap_enabled() {
                ptr::slot(buf_expr, jsast::num(0))
            } else {
                rt_call(
                    ShimHelper::Register,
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
        let mut entries = vec![(vec_key, vec_expr)];
        for key in str_extras {
            entries.push((key, jsast::undefined()));
        }
        jsast::call(
            jsast::arrow(vec![b_name], jsast::object(entries)),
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
        let (info, elem_size, elem_align) = self.vec_elem_layout(elem_ty);
        let policy = self.input_policy();
        let native = self.cx.heap.native_vec_enabled() && is_global;
        if !policy.check_shape && native {
            return self.native_vec_js_to_rust(expr, info);
        }

        let allow_u8 =
            policy.check_shape && !policy.strict_codec && is_u8_ty(self.cx.table, elem_ty);
        self.iife_block("a", expr, |this, a_id| {
            let mut stmts = Vec::new();
            let u8_flag = if allow_u8 {
                let u8_name = this.fresh("u8");
                let u8_id = jsast::id(u8_name.clone());
                stmts.push(jsast::const_(
                    u8_name.clone(),
                    is_uint8_array_expr(a_id.clone()),
                ));
                stmts.push(guard_type_error(
                    jsast::binary(
                        BinOp::And,
                        jsast::not(u8_id),
                        jsast::not(is_array_expr(a_id.clone())),
                    ),
                    "expected array or Uint8Array",
                ));
                Some(u8_name)
            } else if policy.check_shape {
                stmts.push(guard_type_error(
                    jsast::not(is_array_expr(a_id.clone())),
                    "expected array",
                ));
                None
            } else {
                None
            };

            let n_name = this.fresh("n");
            let n_id = jsast::id(n_name.clone());
            stmts.push(jsast::const_(n_name, jsast::member(a_id.clone(), "length")));

            if native {
                if info.storage.is_zst() {
                    if policy.wrap_field_errors {
                        let (loop_stmts, _) =
                            this.decode_array_loop_codec(a_id, n_id.clone(), info.elem_ty, false);
                        stmts.extend(loop_stmts);
                    }
                    stmts.push(jsast::ret(jsast::object_of(vec![
                        ("buf", jsast::undefined()),
                        ("len", n_id),
                    ])));
                    return stmts;
                }
                let buf = this.emit_vec_buf(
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
                return stmts;
            }

            let layout = raw_vec_layout(this.cx.table, this.cx.interns, vec_ty);
            if info.storage.is_zst() {
                if policy.wrap_field_errors {
                    let (loop_stmts, _) =
                        this.decode_array_loop_codec(a_id, n_id.clone(), info.elem_ty, false);
                    stmts.extend(loop_stmts);
                }
                stmts.push(jsast::ret(layout.build_object(
                    jsast::num(elem_align as f64),
                    jsast::num(0),
                    n_id,
                )));
                return stmts;
            }

            let p_name = this.fresh("p");
            let p_id = jsast::id(p_name.clone());
            stmts.push(jsast::let_(p_name.clone(), jsast::num(elem_align as f64)));
            let mut init_stmts = Vec::new();
            let b_id = this.emit_vec_buf(
                &mut init_stmts,
                a_id,
                n_id.clone(),
                &info,
                u8_flag.as_deref(),
                this.cx.heap.typed_heap_enabled(),
            );
            this.append_raw_vec_buf_register(
                &mut init_stmts,
                b_id,
                &p_name,
                n_id.clone(),
                elem_size,
            );
            stmts.push(jsast::if_(
                jsast::binary(BinOp::Gt, n_id.clone(), jsast::num(0)),
                init_stmts,
            ));
            stmts.push(jsast::ret(layout.build_object(p_id, n_id.clone(), n_id)));
            stmts
        })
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
        ta_kind: Option<TypedArrayKind>,
    ) -> Expr {
        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        let init = match ta_kind {
            Some(kind) => kind.new_expr(n_id.clone()),
            None => jsast::array(Vec::new()),
        };
        stmts.push(jsast::const_(b_name, init));
        self.emit_index_loop(stmts, jsast::num(0), n_id, |this, i_id| {
            let e_name = this.fresh("e");
            let e_id = jsast::id(e_name.clone());
            let converted = this.js_to_rust(e_id, elem_ty);
            let store = if ta_kind.is_some() {
                jsast::assign_stmt(
                    jsast::AssignTarget::index(b_id.clone(), i_id.clone()),
                    converted,
                )
            } else {
                jsast::expr_stmt(jsast::method_call(b_id.clone(), "push", vec![converted]))
            };
            vec![jsast::const_(e_name, jsast::index(a_id, i_id)), store]
        });
        b_id
    }

    fn emit_vec_buf(
        &mut self,
        stmts: &mut Vec<Stmt>,
        a_id: Expr,
        n_id: Expr,
        info: &NativeVecElem,
        u8_flag: Option<&str>,
        allow_typed_array: bool,
    ) -> Expr {
        let ta_kind = allow_typed_array
            .then(|| info.storage.typed_array())
            .flatten();
        let b_id = if let Some(u8_name) = u8_flag {
            let b_name = self.fresh("b");
            let b_id = jsast::id(b_name.clone());
            let from_u8 = if ta_kind.is_some() {
                TypedArrayKind::U8.new_expr(a_id.clone())
            } else {
                jsast::method_call(jsast::id("Array"), "from", vec![a_id.clone()])
            };
            let mut else_stmts = Vec::new();
            let tmp_id = if self.input_policy().wrap_field_errors {
                let (loop_stmts, out_id) =
                    self.decode_array_loop_codec(a_id, n_id, info.elem_ty, true);
                else_stmts.extend(loop_stmts);
                let mapped = out_id.expect("collect_out is true");
                match ta_kind {
                    Some(kind) => kind.new_expr(mapped),
                    None => mapped,
                }
            } else {
                self.emit_mapped_vec_buf(&mut else_stmts, a_id, n_id, info.elem_ty, ta_kind)
            };
            else_stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(b_name.clone()),
                tmp_id,
            ));
            stmts.push(jsast::let_(b_name.clone(), jsast::undefined()));
            stmts.push(jsast::if_else(
                jsast::id(u8_name.to_owned()),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident(b_name),
                    from_u8,
                )],
                else_stmts,
            ));
            b_id
        } else if self.input_policy().wrap_field_errors {
            let (loop_stmts, out_id) = self.decode_array_loop_codec(a_id, n_id, info.elem_ty, true);
            stmts.extend(loop_stmts);
            let mapped = out_id.expect("collect_out is true");
            match ta_kind {
                Some(kind) => {
                    let b_name = self.fresh("b");
                    stmts.push(jsast::const_(b_name.clone(), kind.new_expr(mapped)));
                    jsast::id(b_name)
                }
                None => mapped,
            }
        } else if info.elem_needs && !self.elem_handled_by_ta_ctor(info.elem_ty, ta_kind) {
            self.emit_mapped_vec_buf(stmts, a_id, n_id, info.elem_ty, ta_kind)
        } else {
            let b_name = self.fresh("b");
            let buf_init = match ta_kind {
                Some(kind) => kind.new_expr(a_id),
                None if allow_typed_array => jsast::method_call(a_id, "slice", Vec::new()),
                None => jsast::method_call(jsast::id("Array"), "from", vec![a_id]),
            };
            stmts.push(jsast::const_(b_name.clone(), buf_init));
            jsast::id(b_name)
        };
        if info.storage.is_tracked() {
            stmts.push(jsast::expr_stmt(rt_call(
                ShimHelper::NvBoxTrackArr,
                vec![b_id.clone()],
            )));
        }
        b_id
    }

    fn append_raw_vec_buf_register(
        &mut self,
        init_stmts: &mut Vec<Stmt>,
        b_id: Expr,
        p_name: &str,
        n_id: Expr,
        elem_size: u64,
    ) {
        if self.cx.heap.typed_heap_enabled() {
            init_stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(p_name),
                ptr::slot(b_id, jsast::num(0)),
            ));
            return;
        }
        let total_bytes = if elem_size == 1 {
            n_id
        } else {
            jsast::binary(BinOp::Mul, n_id, jsast::num(elem_size as f64))
        };
        init_stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(p_name),
            rt_call(
                ShimHelper::Register,
                vec![b_id.clone(), total_bytes, jsast::boolean(false)],
            ),
        ));
        let m_name = self.fresh("m");
        let m_id = jsast::id(m_name.clone());
        init_stmts.push(jsast::const_(
            m_name,
            jsast::method_call(rt_member(ShimHelper::Blocks), "get", vec![b_id]),
        ));
        if elem_size != 1 {
            init_stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::member(m_id.clone(), "es"),
                jsast::num(elem_size as f64),
            ));
        }
        init_stmts.push(jsast::assign_stmt(
            jsast::AssignTarget::member(m_id, "fresh"),
            jsast::boolean(false),
        ));
    }

    fn vec_elem_layout(&self, elem_ty: TypeId) -> (NativeVecElem, u64, u64) {
        let elem_desc = self.cx.table.get(elem_ty);
        let is_zst = elem_desc.is_some_and(|d| d.layout.is_zst());
        let elem_size = elem_desc.and_then(|d| d.layout.size()).unwrap_or(1).max(1);
        let elem_align = elem_desc.and_then(|d| d.layout.align()).unwrap_or(1).max(1);
        let elem_needs = !is_zst && self.needs_js_to_rust_value(elem_ty);
        let storage = if is_zst {
            NativeVecStorage::Zst
        } else if let Some(kind) =
            TypedArrayKind::from_native_vec_elem(self.cx.table, self.cx.interns, elem_ty)
        {
            NativeVecStorage::TypedArray(kind)
        } else {
            let peeled_elem = self.cx.table.peeled(elem_ty);
            let tracked = self.cx.heap.needs_box_tracking(self.cx.table, elem_ty)
                && self.cx.table.is_indirect(peeled_elem)
                && value::is_slot_pointee(self.cx.table, peeled_elem);
            NativeVecStorage::JsArray { tracked }
        };
        (
            NativeVecElem {
                elem_ty,
                elem_needs,
                storage,
            },
            elem_size,
            elem_align,
        )
    }

    /// Whether `new Float32Array(src)` alone performs the exact JS→Rust element conversion for
    /// unchecked `f32` elements (narrowing every JS number to IEEE-754 binary32 without bypassing
    /// any runtime validation or schema transform).
    fn elem_handled_by_ta_ctor(&self, elem_ty: TypeId, ta_kind: Option<TypedArrayKind>) -> bool {
        ta_kind == Some(TypedArrayKind::F32)
            && matches!(
                classify(self.cx, elem_ty, self.style.mode_for(Dir::JsToRust)).1,
                MarshalPlan::F32Narrow
            )
    }

    fn native_vec_js_to_rust(&mut self, expr: Expr, info: NativeVecElem) -> Expr {
        if !info.storage.is_zst()
            && info.elem_needs
            && !self.elem_handled_by_ta_ctor(info.elem_ty, info.storage.typed_array())
        {
            return self.iife_block("a", expr, |this, a_id| {
                let n_name = this.fresh("n");
                let n_id = jsast::id(n_name.clone());
                let mut stmts = vec![jsast::const_(n_name, jsast::member(a_id.clone(), "length"))];
                let b_id = this.emit_mapped_vec_buf(
                    &mut stmts,
                    a_id,
                    n_id.clone(),
                    info.elem_ty,
                    info.storage.typed_array(),
                );
                if info.storage.is_tracked() {
                    stmts.push(jsast::expr_stmt(rt_call(
                        ShimHelper::NvBoxTrackArr,
                        vec![b_id.clone()],
                    )));
                }
                stmts.push(jsast::ret(jsast::object_of(vec![
                    ("buf", b_id),
                    ("len", n_id),
                ])));
                stmts
            });
        }
        self.bind_once(expr, "a", |_this, a| {
            let len = jsast::member(a.clone(), "length");
            let buf = match info.storage {
                NativeVecStorage::Zst => jsast::undefined(),
                NativeVecStorage::TypedArray(kind) => kind.new_expr(a),
                NativeVecStorage::JsArray { tracked } => {
                    let sliced = jsast::method_call(a, "slice", Vec::new());
                    if tracked {
                        rt_call(ShimHelper::NvBoxTrackArr, vec![sliced])
                    } else {
                        sliced
                    }
                }
            };
            jsast::object_of(vec![("buf", buf), ("len", len)])
        })
    }

    /// Emits `const n = len_expr; if (n === 0) return empty; const out = alloc(n); <fill>; return { buf: wrap(out), len: n };`.
    fn emit_native_vec_fill_return(
        &mut self,
        len_expr: Expr,
        storage: NativeVecStorage,
        build_fill: impl FnOnce(&mut Self, Expr, Expr) -> Vec<Stmt>,
    ) -> Vec<Stmt> {
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let empty = jsast::object_of(vec![("buf", storage.empty_buf()), ("len", jsast::num(0))]);
        let mut stmts = vec![
            jsast::const_(n_name, len_expr),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(empty)],
            ),
            jsast::const_(out_name, storage.alloc_buf(n_id.clone())),
        ];
        stmts.extend(build_fill(self, out_id.clone(), n_id.clone()));
        let buf = if storage.is_tracked() {
            rt_call(ShimHelper::NvBoxTrackArr, vec![out_id])
        } else {
            out_id
        };
        stmts.push(jsast::ret(jsast::object_of(vec![
            ("buf", buf),
            ("len", n_id),
        ])));
        stmts
    }

    fn map_entries_js_to_rust(&mut self, expr: Expr, info: &MapEntriesInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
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
        if !self.input_policy().check_shape
            && self.cx.heap.native_vec_enabled()
            && info.is_global
            && pair_is_plain_tuple
        {
            return self.native_map_entries_js_to_rust(expr, info, string_key);
        }
        let entries_expr = if self.is_export_checked() {
            self.iife_block("m", expr, |_, m_id| {
                vec![
                    map_container_guard_stmt(&m_id, string_key),
                    jsast::ret(map_entries_array_expr(m_id, string_key)),
                ]
            })
        } else {
            self.bind_once(expr, "m", |_, v| map_entries_array_expr(v, string_key))
        };
        self.vec_js_to_rust(entries_expr, info.vec_ty, info.pair_ty, info.is_global)
    }

    fn native_map_entries_js_to_rust(
        &mut self,
        expr: Expr,
        info: &MapEntriesInfo,
        string_key: bool,
    ) -> Expr {
        let (pair_info, _, _) = self.vec_elem_layout(info.pair_ty);
        let convert_pair = |this: &mut Self, k_raw: Expr, v_raw: Expr| -> Expr {
            jsast::array(vec![
                this.js_to_rust(k_raw, info.key_ty),
                this.js_to_rust(v_raw, info.val_ty),
            ])
        };

        let pair_storage = NativeVecStorage::JsArray {
            tracked: pair_info.storage.is_tracked(),
        };
        self.iife_block("m", expr, |this, m_id| {
            let map_branch = this.emit_native_vec_fill_return(
                jsast::member(m_id.clone(), "size"),
                pair_storage,
                |inner, out_id, _| {
                    let i_name = inner.fresh("i");
                    let i_id = jsast::id(i_name.clone());
                    let k_name = inner.fresh("k");
                    let v_name = inner.fresh("v");
                    let pair =
                        convert_pair(inner, jsast::id(k_name.clone()), jsast::id(v_name.clone()));
                    vec![
                        jsast::let_(i_name.clone(), jsast::num(0)),
                        jsast::expr_stmt(jsast::method_call(
                            m_id.clone(),
                            "forEach",
                            vec![jsast::arrow_block(
                                vec![v_name, k_name],
                                vec![
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::index(out_id, i_id),
                                        pair,
                                    ),
                                    super::helpers::inc_stmt(&i_name),
                                ],
                            )],
                        )),
                    ]
                },
            );
            let mut stmts = vec![
                jsast::if_(
                    is_nullish_loose(m_id.clone()),
                    vec![jsast::ret(jsast::object_of(vec![
                        ("buf", jsast::array(Vec::new())),
                        ("len", jsast::num(0)),
                    ]))],
                ),
                jsast::if_(is_proto_of("Map", m_id.clone()), map_branch),
            ];
            if string_key {
                let ks_name = this.fresh("ks");
                let ks_id = jsast::id(ks_name.clone());
                stmts.push(jsast::const_(
                    ks_name,
                    jsast::method_call(jsast::id("Object"), "keys", vec![m_id.clone()]),
                ));
                stmts.extend(this.emit_native_vec_fill_return(
                    jsast::member(ks_id.clone(), "length"),
                    pair_storage,
                    |inner, out_id, n_id| {
                        let mut loop_stmts = Vec::new();
                        inner.emit_index_loop(&mut loop_stmts, jsast::num(0), n_id, |s, i_id| {
                            let k_name = s.fresh("k");
                            let k_id = jsast::id(k_name.clone());
                            let pair =
                                convert_pair(s, k_id.clone(), jsast::index(m_id.clone(), k_id));
                            vec![
                                jsast::const_(k_name, jsast::index(ks_id.clone(), i_id.clone())),
                                jsast::assign_stmt(
                                    jsast::AssignTarget::index(out_id.clone(), i_id),
                                    pair,
                                ),
                            ]
                        });
                        loop_stmts
                    },
                ));
            } else {
                let arr_name = this.fresh("arr");
                let arr_id = jsast::id(arr_name.clone());
                stmts.push(jsast::const_(
                    arr_name,
                    jsast::cond(
                        is_array_expr(m_id.clone()),
                        m_id.clone(),
                        jsast::method_call(jsast::id("Array"), "from", vec![m_id]),
                    ),
                ));
                stmts.extend(this.emit_native_vec_fill_return(
                    jsast::member(arr_id.clone(), "length"),
                    pair_storage,
                    |inner, out_id, n_id| {
                        let mut loop_stmts = Vec::new();
                        inner.emit_index_loop(&mut loop_stmts, jsast::num(0), n_id, |s, i_id| {
                            let p_name = s.fresh("p");
                            let p_id = jsast::id(p_name.clone());
                            let pair = convert_pair(
                                s,
                                jsast::index(p_id.clone(), jsast::num(0)),
                                jsast::index(p_id, jsast::num(1)),
                            );
                            vec![
                                jsast::const_(p_name, jsast::index(arr_id.clone(), i_id.clone())),
                                jsast::assign_stmt(
                                    jsast::AssignTarget::index(out_id.clone(), i_id),
                                    pair,
                                ),
                            ]
                        });
                        loop_stmts
                    },
                ));
            }
            stmts
        })
    }

    fn set_entries_js_to_rust(&mut self, expr: Expr, info: &SetEntriesInfo) -> Expr {
        if !self.input_policy().check_shape
            && self.cx.heap.native_vec_enabled()
            && info.is_global
            && !self.cx.table.is_zst(info.elem_ty)
        {
            return self.native_set_entries_js_to_rust(expr, info);
        }
        let items_expr = if self.is_export_checked() {
            self.iife_block("s", expr, |_, s_id| {
                vec![
                    set_container_guard_stmt(&s_id),
                    jsast::ret(jsast::method_call(jsast::id("Array"), "from", vec![s_id])),
                ]
            })
        } else {
            self.bind_once(expr, "s", |_, v| {
                jsast::cond(
                    is_nullish_loose(v.clone()),
                    jsast::array(Vec::new()),
                    jsast::method_call(jsast::id("Array"), "from", vec![v]),
                )
            })
        };
        self.vec_js_to_rust(items_expr, info.vec_ty, info.elem_ty, info.is_global)
    }

    fn native_set_entries_js_to_rust(&mut self, expr: Expr, info: &SetEntriesInfo) -> Expr {
        let (elem_info, _, _) = self.vec_elem_layout(info.elem_ty);
        let convert_elem = |this: &mut Self, raw: Expr| -> Expr {
            if elem_info.elem_needs {
                this.js_to_rust(raw, info.elem_ty)
            } else {
                raw
            }
        };

        self.iife_block("s", expr, |this, s_id| {
            let set_branch = this.emit_native_vec_fill_return(
                jsast::member(s_id.clone(), "size"),
                elem_info.storage,
                |inner, out_id, _| {
                    let i_name = inner.fresh("i");
                    let i_id = jsast::id(i_name.clone());
                    let e_name = inner.fresh("e");
                    let elem = convert_elem(inner, jsast::id(e_name.clone()));
                    vec![
                        jsast::let_(i_name.clone(), jsast::num(0)),
                        jsast::expr_stmt(jsast::method_call(
                            s_id.clone(),
                            "forEach",
                            vec![jsast::arrow_block(
                                vec![e_name],
                                vec![
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::index(out_id, i_id),
                                        elem,
                                    ),
                                    super::helpers::inc_stmt(&i_name),
                                ],
                            )],
                        )),
                    ]
                },
            );
            let arr_name = this.fresh("arr");
            let arr_id = jsast::id(arr_name.clone());
            let mut stmts = vec![
                jsast::if_(
                    is_nullish_loose(s_id.clone()),
                    vec![jsast::ret(jsast::object_of(vec![
                        ("buf", elem_info.storage.empty_buf()),
                        ("len", jsast::num(0)),
                    ]))],
                ),
                jsast::if_(is_proto_of("Set", s_id.clone()), set_branch),
                jsast::const_(
                    arr_name,
                    jsast::cond(
                        is_array_expr(s_id.clone()),
                        s_id.clone(),
                        jsast::method_call(jsast::id("Array"), "from", vec![s_id]),
                    ),
                ),
            ];
            stmts.extend(this.emit_native_vec_fill_return(
                jsast::member(arr_id.clone(), "length"),
                elem_info.storage,
                |inner, out_id, n_id| {
                    let mut loop_stmts = Vec::new();
                    inner.emit_index_loop(&mut loop_stmts, jsast::num(0), n_id, |s, i_id| {
                        let elem = convert_elem(s, jsast::index(arr_id.clone(), i_id.clone()));
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::index(out_id.clone(), i_id),
                            elem,
                        )]
                    });
                    loop_stmts
                },
            ));
            stmts
        })
    }

    fn convert_host_collection_key(
        &mut self,
        loop_body: &mut Vec<Stmt>,
        raw_key: Expr,
        key_ty: TypeId,
        string_key: bool,
        checked: bool,
    ) -> Expr {
        if string_key {
            let key_expr = if checked {
                let k_name = self.fresh("k");
                let k_id = jsast::id(k_name.clone());
                loop_body.push(jsast::const_(k_name, raw_key));
                loop_body.push(guard_type_error(
                    typeof_ne(k_id.clone(), "string"),
                    "expected string",
                ));
                k_id
            } else {
                raw_key
            };
            if self.cx.str_repr.is_bytes() {
                HostStrExpr::from_host(key_expr)
                    .encode_to_bytes()
                    .into_expr()
            } else {
                key_expr
            }
        } else if checked && !self.cx.table.is_zst(key_ty) {
            self.js_to_rust(raw_key, key_ty)
        } else {
            raw_key
        }
    }

    fn mires_js_hashmap_js_to_rust(&mut self, expr: Expr, info: &MiresJsHashMapInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        let val_is_zst = self.cx.table.is_zst(info.val_ty);
        let opt_info = self.find_map_entry_option(info.val_ty);
        let codec_obj_mode = self.is_json_codec() && string_key;
        let checked = self.is_export_checked();

        self.iife_block("hm", expr, |this, m_id| {
            let out_name = this.fresh("out");
            let out_id = jsast::id(out_name.clone());
            let items_name = this.fresh(if codec_obj_mode { "ks" } else { "es" });
            let items_id = jsast::id(items_name.clone());

            let mut stmts = Vec::new();
            if codec_obj_mode {
                stmts.push(guard_plain_object(m_id.clone()));
            } else if checked {
                stmts.push(map_container_guard_stmt(&m_id, string_key));
            }
            stmts.push(jsast::const_(
                out_name,
                jsast::new(jsast::id("Map"), Vec::new()),
            ));
            let items_init = if codec_obj_mode {
                jsast::method_call(jsast::id("Object"), "keys", vec![m_id.clone()])
            } else {
                map_entries_array_expr(m_id.clone(), string_key)
            };
            stmts.push(jsast::const_(items_name, items_init));

            this.emit_index_loop(
                &mut stmts,
                jsast::num(0),
                jsast::member(items_id.clone(), "length"),
                |s, i_id| {
                    let mut loop_body = Vec::new();
                    let (rust_key, rust_val) = if codec_obj_mode {
                        let k_name = s.fresh("k");
                        let k_id = jsast::id(k_name.clone());
                        loop_body.push(jsast::const_(k_name, jsast::index(items_id.clone(), i_id)));
                        let conv =
                            s.js_to_rust(jsast::index(m_id.clone(), k_id.clone()), info.val_ty);
                        let key_prefix =
                            jsast::binary(BinOp::Add, k_id.clone(), jsast::string(": "));
                        let v_id =
                            s.maybe_wrap_field_err(&mut loop_body, "v", key_prefix, conv, true);
                        let rkey = if s.cx.str_repr.is_bytes() {
                            HostStrExpr::from_host(k_id).encode_to_bytes().into_expr()
                        } else {
                            k_id
                        };
                        (rkey, if val_is_zst { jsast::undefined() } else { v_id })
                    } else {
                        let p_name = s.fresh("p");
                        let p_id = jsast::id(p_name.clone());
                        loop_body.push(jsast::const_(p_name, jsast::index(items_id.clone(), i_id)));
                        let rkey = s.convert_host_collection_key(
                            &mut loop_body,
                            jsast::index(p_id.clone(), jsast::num(0)),
                            info.key_ty,
                            string_key,
                            checked,
                        );
                        let rval = if val_is_zst {
                            jsast::undefined()
                        } else {
                            s.js_to_rust(jsast::index(p_id, jsast::num(1)), info.val_ty)
                        };
                        (rkey, rval)
                    };
                    let some_val = s.wrap_map_entry_some(opt_info, rust_val);
                    let entry_obj = jsast::object_of(vec![("value", some_val)]);
                    loop_body.push(jsast::expr_stmt(jsast::method_call(
                        out_id.clone(),
                        "set",
                        vec![rust_key, entry_obj],
                    )));
                    loop_body
                },
            );
            stmts.push(jsast::ret(out_id));
            stmts
        })
    }

    fn mires_js_hashset_js_to_rust(&mut self, expr: Expr, info: &MiresJsHashSetInfo) -> Expr {
        let checked = self.is_export_checked();
        let string_key = is_string_key_ty(self.cx.table, info.elem_ty);

        self.iife_block("hs", expr, |this, hs_id| {
            let out_name = this.fresh("out");
            let out_id = jsast::id(out_name.clone());
            let ks_name = this.fresh("ks");
            let ks_id = jsast::id(ks_name.clone());

            let items_expr = if checked {
                jsast::method_call(jsast::id("Array"), "from", vec![hs_id.clone()])
            } else {
                jsast::cond(
                    is_nullish_loose(hs_id.clone()),
                    jsast::array(Vec::new()),
                    jsast::method_call(jsast::id("Array"), "from", vec![hs_id.clone()]),
                )
            };
            let mut stmts = Vec::new();
            if checked {
                stmts.push(set_container_guard_stmt(&hs_id));
            }
            stmts.push(jsast::const_(
                out_name,
                jsast::new(jsast::id("Map"), Vec::new()),
            ));
            stmts.push(jsast::const_(ks_name, items_expr));

            this.emit_index_loop(
                &mut stmts,
                jsast::num(0),
                jsast::member(ks_id.clone(), "length"),
                |s, i_id| {
                    let mut loop_body = Vec::new();
                    let rust_key = s.convert_host_collection_key(
                        &mut loop_body,
                        jsast::index(ks_id.clone(), i_id),
                        info.elem_ty,
                        string_key,
                        checked,
                    );
                    loop_body.push(jsast::expr_stmt(jsast::method_call(
                        out_id.clone(),
                        "set",
                        vec![rust_key, jsast::boolean(true)],
                    )));
                    loop_body
                },
            );
            stmts.push(jsast::ret(out_id));
            stmts
        })
    }

    fn build_slice_from_array(
        &mut self,
        a: Expr,
        elem_ty: TypeId,
        is_zst: bool,
        elem_needs: bool,
    ) -> Expr {
        let len = jsast::member(a.clone(), "length");
        let buf = if is_zst {
            jsast::undefined()
        } else if elem_needs {
            self.array_convert(a, elem_ty, Dir::JsToRust)
        } else {
            a
        };
        mires_jsast::ptr::fat_slice(buf, jsast::num(0), len)
    }

    fn exact_primitive_ta_kind(table: &TypeTable, elem_ty: TypeId) -> Option<TypedArrayKind> {
        use mires_object::jir::types::{FloatWidth, IntWidth};
        match value::kind(table, table.peeled(elem_ty))? {
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            } => Some(TypedArrayKind::U8),
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            } => Some(TypedArrayKind::I8),
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            } => Some(TypedArrayKind::U16),
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W16,
            } => Some(TypedArrayKind::I16),
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            } => Some(TypedArrayKind::U32),
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            } => Some(TypedArrayKind::I32),
            TypeKind::Float(FloatWidth::F32) => Some(TypedArrayKind::F32),
            TypeKind::Float(FloatWidth::F64) => Some(TypedArrayKind::F64),
            _ => None,
        }
    }

    fn slice_js_to_rust(&mut self, expr: Expr, elem_ty: TypeId) -> Expr {
        let is_zst = self.cx.table.is_zst(elem_ty);
        let elem_needs = !is_zst && self.needs_js_to_rust_value(elem_ty);
        let ta_kind = (!is_zst)
            .then(|| Self::exact_primitive_ta_kind(self.cx.table, elem_ty))
            .flatten();
        if self.is_export_checked() {
            return self.iife_block("a", expr, |this, a_id| {
                let mut stmts = Vec::new();
                if let Some(kind) = ta_kind {
                    let is_ta = if matches!(kind, TypedArrayKind::U8) {
                        is_uint8_array_expr(a_id.clone())
                    } else {
                        jsast::binary(BinOp::Instanceof, a_id.clone(), jsast::id(kind.ctor_name()))
                    };
                    stmts.push(jsast::if_(
                        is_ta,
                        vec![jsast::ret(mires_jsast::ptr::fat_slice(
                            a_id.clone(),
                            jsast::num(0),
                            jsast::member(a_id.clone(), "length"),
                        ))],
                    ));
                    stmts.push(guard_type_error(
                        jsast::not(is_array_expr(a_id.clone())),
                        format!("expected array or {}", kind.ctor_name()),
                    ));
                } else {
                    stmts.push(guard_type_error(
                        jsast::not(is_array_expr(a_id.clone())),
                        "expected array",
                    ));
                }
                let slice = this.build_slice_from_array(a_id, elem_ty, is_zst, elem_needs);
                stmts.push(jsast::ret(slice));
                stmts
            });
        }
        let ta_f32_passthrough =
            !self.input_policy().check_shape && self.elem_handled_by_ta_ctor(elem_ty, ta_kind);
        self.bind_once(expr, "a", |this, a| {
            if ta_f32_passthrough {
                let converted = this.array_convert(a.clone(), elem_ty, Dir::JsToRust);
                let buf = jsast::cond(
                    jsast::binary(
                        BinOp::Instanceof,
                        a.clone(),
                        jsast::id(TypedArrayKind::F32.ctor_name()),
                    ),
                    a.clone(),
                    converted,
                );
                return mires_jsast::ptr::fat_slice(buf, jsast::num(0), jsast::member(a, "length"));
            }
            this.build_slice_from_array(a, elem_ty, is_zst, elem_needs)
        })
    }

    fn tuple_js_to_rust(&mut self, expr: Expr, elems: &[TypeId]) -> Expr {
        let policy = self.input_policy();
        if !policy.check_shape {
            return self.tuple_convert(expr, elems, Dir::JsToRust);
        }
        let n = elems.len();
        self.iife_block("tup", expr, |this, v_id| {
            let mut stmts = vec![guard_array_len(
                v_id.clone(),
                n,
                format!("expected {n}-element tuple array"),
            )];
            let mut items = Vec::with_capacity(n);
            for (idx, &elem_ty) in elems.iter().enumerate() {
                if !policy.strict_codec && this.cx.table.is_zst(elem_ty) {
                    items.push(jsast::undefined());
                    continue;
                }
                let raw = jsast::index(v_id.clone(), jsast::num(idx as f64));
                let conv = this.js_to_rust(raw, elem_ty);
                let item = this.maybe_wrap_field_err(
                    &mut stmts,
                    "t",
                    jsast::string(format!("[{idx}]: ")),
                    conv,
                    policy.wrap_field_errors,
                );
                items.push(item);
            }
            stmts.push(jsast::ret(jsast::array(items)));
            stmts
        })
    }

    fn array_js_to_rust(&mut self, expr: Expr, elem_ty: TypeId, length: u64) -> Expr {
        let policy = self.input_policy();
        if !policy.check_shape {
            if length == 0 {
                return self.bind_once(expr, "arr", |_, _| jsast::array(Vec::new()));
            }
            if self.cx.table.is_zst(elem_ty) {
                return self.bind_once(expr, "arr", |_, _| {
                    jsast::method_call(
                        jsast::new(jsast::id("Array"), vec![jsast::num(length as f64)]),
                        "fill",
                        vec![jsast::undefined()],
                    )
                });
            }
            return self.array_convert(expr, elem_ty, Dir::JsToRust);
        }
        self.iife_block("arr", expr, |this, a_id| {
            let mut stmts = vec![guard_array_len(
                a_id.clone(),
                length as usize,
                format!("expected {length}-element array"),
            )];
            if length == 0 {
                stmts.push(jsast::ret(jsast::array(Vec::new())));
                return stmts;
            }
            if !policy.strict_codec && this.cx.table.is_zst(elem_ty) {
                stmts.push(jsast::ret(jsast::method_call(
                    jsast::new(jsast::id("Array"), vec![jsast::num(length as f64)]),
                    "fill",
                    vec![jsast::undefined()],
                )));
                return stmts;
            }
            if policy.wrap_field_errors {
                let (loop_stmts, out_id) =
                    this.decode_array_loop_codec(a_id, jsast::num(length as f64), elem_ty, true);
                stmts.extend(loop_stmts);
                stmts.push(jsast::ret(out_id.expect("collect_out is true")));
            } else {
                let elem_needs =
                    !this.cx.table.is_zst(elem_ty) && this.needs_js_to_rust_value(elem_ty);
                let out = if elem_needs {
                    this.array_convert(a_id, elem_ty, Dir::JsToRust)
                } else {
                    jsast::method_call(jsast::id("Array"), "from", vec![a_id])
                };
                stmts.push(jsast::ret(out));
            }
            stmts
        })
    }

    fn struct_js_to_rust(&mut self, expr: Expr, ty: TypeId, fields: &[FieldDescriptor]) -> Expr {
        let policy = self.input_policy();
        if fields.is_empty() {
            return if policy.strict_codec {
                self.codec_unit_js_to_rust(expr)
            } else {
                expr
            };
        }
        self.iife_block("in", expr, |this, in_id| {
            let (mut stmts, decoded) = if is_tuple_fields(this.cx, ty, 0, fields) {
                this.emit_tuple_fields_codec_js_to_rust(ty, 0, fields, &in_id)
            } else {
                let (mut body, v_id) = if policy.check_shape {
                    (vec![guard_plain_object(in_id.clone())], in_id)
                } else {
                    let v_name = this.fresh("st");
                    let v_id = jsast::id(v_name.clone());
                    // Default `null`/`undefined` options objects to `{}` so omitted optional
                    // properties become `None` rather than throwing a `TypeError` on property read.
                    let safe_obj = jsast::cond(
                        is_nullish_loose(in_id.clone()),
                        jsast::object(Vec::new()),
                        in_id,
                    );
                    (vec![jsast::const_(v_name, safe_obj)], v_id)
                };
                let (field_stmts, decoded) =
                    this.emit_named_fields_js_to_rust_stmts(ty, 0, fields, &v_id);
                body.extend(field_stmts);
                (body, decoded)
            };
            stmts.push(jsast::ret(this.build_rust_struct_expr(ty, decoded)));
            stmts
        })
    }
}

fn map_container_guard_stmt(v_id: &Expr, string_key: bool) -> Stmt {
    if string_key {
        guard_type_error(
            jsast::binary(
                BinOp::And,
                jsast::not(is_proto_of("Map", v_id.clone())),
                jsast::not(is_plain_object_expr(v_id.clone())),
            ),
            "expected object or Map",
        )
    } else {
        guard_type_error(
            or_all([
                is_nullish_loose(v_id.clone()),
                typeof_ne(v_id.clone(), "object"),
            ]),
            "expected Map or iterable",
        )
    }
}

fn set_container_guard_stmt(v_id: &Expr) -> Stmt {
    guard_type_error(
        or_all([
            is_nullish_loose(v_id.clone()),
            typeof_ne(v_id.clone(), "object"),
        ]),
        "expected Set or iterable",
    )
}

/// Converts a JS `Map`, plain string-keyed object (when `string_key`), iterable of `[k, v]` pairs,
/// or `null`/`undefined` into an array of `[key, value]` entries.
fn map_entries_array_expr(v: Expr, string_key: bool) -> Expr {
    let from_map = jsast::method_call(
        jsast::id("Array"),
        "from",
        vec![jsast::method_call(v.clone(), "entries", Vec::new())],
    );
    let is_nullish = is_nullish_loose(v.clone());
    let fallback = if string_key {
        let safe_obj = jsast::cond(is_nullish, jsast::object(Vec::new()), v.clone());
        jsast::method_call(jsast::id("Object"), "entries", vec![safe_obj])
    } else {
        let safe_iter = jsast::cond(is_nullish, jsast::array(Vec::new()), v.clone());
        jsast::method_call(jsast::id("Array"), "from", vec![safe_iter])
    };
    jsast::cond(is_proto_of("Map", v), from_map, fallback)
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, Signature};
    use mires_object::jir::types::{
        EnumRepr, FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, TypeDescriptor,
        TypeId, TypeKind, VariantDescriptor,
    };

    use super::super::classify::{classify, ConvertMode, MarshalPlan};
    use super::super::{build_js_export_wrapper, needs_js_to_rust, needs_rust_to_js, BoundaryCx};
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
                    crate_id: 1,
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
        let (wire_repr, spec_repr) = match repr {
            EnumRepr::Wire(w) => (w, None),
            EnumRepr::Specialized(s) => (
                mires_object::jir::types::WireEnumRepr::Tag {
                    fieldless: matches!(
                        s,
                        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: true }
                    ),
                },
                Some(s),
            ),
        };
        interns.intern_type(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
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
                shape: mires_object::jir::types::JsShape::Enum(wire_repr),
                is_freeze: false,
            },
        });
        if let Some(spec) = spec_repr {
            interns.types.set_specialized_enum_repr(ty, spec);
        }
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
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_name,
                    fields: mires_object::index_vec::IndexVec::from(fds),
                    meta: mires_object::jir::types::StructMeta::default(),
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
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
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
            EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
            Some("kind"),
            &[("Cancelled", &[]), ("Submitted", &[("orderId", u32_ty)])],
        );
        let default_ev = mk_tagged_enum(
            &mut interns,
            3,
            EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
            None,
            &[("Cancelled", &[]), ("Submitted", &[("orderId", u32_ty)])],
        );
        let explicit_tag_ev = mk_tagged_enum(
            &mut interns,
            4,
            EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
            Some("TAG"),
            &[("Cancelled", &[]), ("Submitted", &[("orderId", u32_ty)])],
        );
        let envelope = mk_struct(&mut interns, 5, "Envelope", &[("event", custom_ev)]);

        let heap = HeapPlan::default();
        let cx = BoundaryCx {
            table: &interns.types,
            interns: &interns,
            heap: &heap,
            str_repr: crate::lower::StrWireRepr::Bytes,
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

        let in_mode = ConvertMode::export_in(false);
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
            EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
                fieldless: false,
            }),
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
            str_repr: crate::lower::StrWireRepr::Bytes,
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

    #[test]
    fn native_string_js_to_rust_omits_cap_when_capacity_unobserved() {
        use mires_object::jir::types::{StructBoundaryKind, StructCandidate, StructMeta};

        let mut interns = Interns::new();
        let u32_ty = mk_u32(&mut interns, 20);
        let str_ty = TypeId(21);
        let s_string = interns.intern_str("String");
        let s_vec = interns.intern_str("vec");
        interns.intern_type(TypeDescriptor {
            id: str_ty,
            name: Some(s_string),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 21,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_string,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_vec),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        boundary_kind: StructBoundaryKind::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: str_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        });
        let sig = Signature {
            arguments: vec![str_ty],
            result: u32_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };

        for str_repr in [
            crate::lower::StrWireRepr::HostUtf16,
            crate::lower::StrWireRepr::Bytes,
        ] {
            let heap_no_cap = HeapPlan::default()
                .with_native_string(true)
                .with_string_capacity_observed(false);
            let cx_no_cap = BoundaryCx {
                table: &interns.types,
                interns: &interns,
                heap: &heap_no_cap,
                str_repr,
            };
            let w_no_cap = build_js_export_wrapper(&cx_no_cap, "take_s", "inner_s", &sig, None)
                .expect("wrapper");
            let js_no_cap = format!("{w_no_cap}");
            assert!(
                js_no_cap.contains("s:") && !js_no_cap.contains("cap:"),
                "{str_repr:?} with !string_capacity_observed must emit {{ s }} without cap:\n{js_no_cap}"
            );

            let heap_cap = HeapPlan::default()
                .with_native_string(true)
                .with_string_capacity_observed(true);
            let cx_cap = BoundaryCx {
                table: &interns.types,
                interns: &interns,
                heap: &heap_cap,
                str_repr,
            };
            let w_cap =
                build_js_export_wrapper(&cx_cap, "take_s", "inner_s", &sig, None).expect("wrapper");
            let js_cap = format!("{w_cap}");
            assert!(
                js_cap.contains("s:") && js_cap.contains("cap:"),
                "{str_repr:?} with string_capacity_observed must emit {{ s, cap }}:\n{js_cap}"
            );
        }
    }
}
