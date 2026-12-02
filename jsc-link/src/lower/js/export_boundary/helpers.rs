//! Cross-export helper hoisting ([`MarshalPool`]), cycle detection, and shared emitter core for
//! JS↔Rust boundary marshaling.

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::jir::semantic::{DirectItemRef, Signature};
use rcgjs_object::jir::types::{EnumRepr, FieldKey, TypeId, VariantDescriptor};
use rcgjs_object::jsast::{self, ArrowBody, BinOp, Expr, Stmt, UnOp};

use super::classify::{
    classify, classify_return, field_key_str, is_nominal_adt, needs_conversion, option_info,
    ConvertMode, Dir, MarshalPlan, ReturnPlan, WireStyle,
};
use super::BoundaryCx;
use crate::lower::js::value;

type PoolKey = (TypeId, Dir, WireStyle);

/// Cross-export pool of deduplicated, named JS↔Rust boundary marshaling helpers
/// (`$m_in_N` / `$m_out_N`).
///
/// Pass 1 ([`MarshalPool::record_signature`] / [`MarshalPool::record_return`]) scans exported
/// signatures to find:
/// - **Cyclic types** (recursive structs/enums through `Box<T>`, `Vec<T>`, `Option<T>`, etc.),
///   which are always hoisted into a named helper whose name is registered *before* lowering its
///   body, eliminating any depth ceiling.
/// - **Shared non-trivial types** reused across multiple fields or exports, which are emitted once
///   and shared across callers (including across multi-chunk ESM outputs via `link.rs`).
#[derive(Default)]
pub struct MarshalPool {
    uses: BTreeMap<PoolKey, u32>,
    expanded: BTreeSet<PoolKey>,
    cyclic: BTreeSet<PoolKey>,
    names: BTreeMap<PoolKey, String>,
    defs: Vec<(String, Stmt)>,
    reserved: BTreeSet<String>,
    next_in: usize,
    next_out: usize,
    boundary_checks: bool,
}

impl MarshalPool {
    /// Creates an empty pool with no pre-reserved identifiers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty pool that avoids colliding with any name in `reserved`.
    pub fn with_reserved(reserved: impl IntoIterator<Item = String>) -> Self {
        Self {
            reserved: reserved.into_iter().collect(),
            ..Self::default()
        }
    }

    /// Enables or disables dev-mode JS→Rust runtime boundary checks for `#[js_export]` wrappers
    /// synthesized with this pool (`opts.boundary_checks`).
    pub fn with_boundary_checks(mut self, enabled: bool) -> Self {
        self.boundary_checks = enabled;
        self
    }

    /// Whether dev-mode JS→Rust runtime boundary checks are enabled for this pool.
    #[inline]
    pub const fn boundary_checks(&self) -> bool {
        self.boundary_checks
    }

    /// Records every marshaled parameter and return type of `sig` for cycle detection and reuse
    /// counting (Pass 1).
    pub fn record_signature(&mut self, cx: &BoundaryCx<'_>, sig: &Signature) {
        if sig.abi.spread.is_some() {
            return;
        }
        let in_mode = ConvertMode::export_with_checks(
            Dir::JsToRust,
            cx.converts_str_refs(),
            self.boundary_checks,
        );
        for &arg_ty in &sig.arguments {
            self.record_type(cx, arg_ty, in_mode);
        }
        self.record_return(cx, sig.result);
    }

    /// Records a return type (unwrapping top-level `Result<T, E>` into `T` and `E`) for Pass 1.
    pub fn record_return(&mut self, cx: &BoundaryCx<'_>, ret_ty: TypeId) {
        let out_mode = ConvertMode::export(Dir::RustToJs, cx.converts_str_refs());
        match classify_return(cx, ret_ty) {
            ReturnPlan::Result(res) => {
                if !cx.table.is_zst(res.ok_ty) {
                    self.record_type(cx, res.ok_ty, out_mode);
                }
                if !cx.table.is_zst(res.err_ty) {
                    self.record_type(cx, res.err_ty, out_mode);
                }
            }
            ReturnPlan::Zst => {}
            ReturnPlan::Value(ty) => self.record_type(cx, ty, out_mode),
        }
    }

    pub(super) fn record_type(&mut self, cx: &BoundaryCx<'_>, ty: TypeId, mode: ConvertMode) {
        let mut stack = Vec::new();
        self.record_type_inner(cx, ty, mode, &mut stack);
    }

    fn record_type_inner(
        &mut self,
        cx: &BoundaryCx<'_>,
        ty: TypeId,
        mode: ConvertMode,
        stack: &mut Vec<PoolKey>,
    ) {
        let (key_ty, plan) = classify(cx, ty, mode);
        if plan.is_identity() {
            return;
        }
        let key = (key_ty, mode.dir, mode.style);
        *self.uses.entry(key).or_insert(0) += 1;
        if let Some(pos) = stack.iter().position(|k| *k == key) {
            let mut marked_nominal = false;
            for &(cyc_ty, cyc_dir, cyc_style) in &stack[pos..] {
                if is_nominal_adt(cx.table, cyc_ty) {
                    self.cyclic.insert((cyc_ty, cyc_dir, cyc_style));
                    marked_nominal = true;
                } else {
                    let cyc_mode = ConvertMode {
                        dir: cyc_dir,
                        convert_str_refs: mode.convert_str_refs,
                        style: cyc_style,
                    };
                    let (_, cyc_plan) = classify(cx, cyc_ty, cyc_mode);
                    if matches!(
                        cyc_plan,
                        MarshalPlan::Vec { .. }
                            | MarshalPlan::MapEntries(_)
                            | MarshalPlan::SetEntries(_)
                            | MarshalPlan::StdHashMap(_)
                            | MarshalPlan::StdHashSet(_)
                    ) {
                        self.cyclic.insert((cyc_ty, cyc_dir, cyc_style));
                    }
                }
            }
            if !marked_nominal {
                self.cyclic.insert(stack[pos]);
            }
            return;
        }
        if !self.expanded.insert(key) {
            return;
        }
        stack.push(key);
        for child in plan.child_types(cx, mode) {
            self.record_type_inner(cx, child, mode, stack);
        }
        stack.pop();
    }

    fn should_hoist(
        &self,
        cx: &BoundaryCx<'_>,
        key_ty: TypeId,
        plan: &MarshalPlan<'_>,
        dir: Dir,
        style: WireStyle,
    ) -> bool {
        let key = (key_ty, dir, style);
        if self.cyclic.contains(&key) {
            return true;
        }
        self.uses.get(&key).copied().unwrap_or(0) >= 2 && plan.is_worth_hoisting(cx, dir)
    }

    fn alloc_name(&mut self, dir: Dir) -> String {
        let (prefix, counter) = match dir {
            Dir::JsToRust => ("$m_in_", &mut self.next_in),
            Dir::RustToJs => ("$m_out_", &mut self.next_out),
        };
        loop {
            let n = *counter;
            *counter += 1;
            let candidate = format!("{prefix}{n}");
            if self.reserved.insert(candidate.clone()) {
                return candidate;
            }
        }
    }

    /// Drains all synthesized helper declarations `(name, function_stmt)` in deterministic order.
    pub fn take_helpers(&mut self) -> Vec<(String, Stmt)> {
        std::mem::take(&mut self.defs)
    }
}

/// Whether `expr` is a shallow, getter-free property chain rooted at an identifier (`a`, `a._0`,
/// `a.next._0`) on a Mires-owned Rust value.
fn is_cheap_pure_rust_read(expr: &Expr, max_depth: usize) -> bool {
    match expr {
        Expr::Ident(_) => true,
        Expr::Member(base, _) if max_depth > 0 => is_cheap_pure_rust_read(base, max_depth - 1),
        _ => false,
    }
}

/// Unwraps an immediately-invoked single-parameter arrow `((p) => { ... })(v)` or `((p) => expr)(v)`
/// directly into `function <name>(p) { ... }` to eliminate redundant IIFE wrappers inside hoisted
/// boundary marshaling helpers.
fn unwrap_iife_to_function(helper_name: String, param_name: &str, body_expr: Expr) -> Stmt {
    match body_expr {
        Expr::Call(callee, mut args)
            if args.len() == 1
                && matches!(args.first(), Some(Expr::Ident(id)) if id == param_name) =>
        {
            match *callee {
                Expr::Arrow(params, ArrowBody::Block(stmts)) if params.len() == 1 => {
                    jsast::function(helper_name, params, stmts)
                }
                Expr::Arrow(params, ArrowBody::Expr(inner)) if params.len() == 1 => {
                    jsast::function(helper_name, params, vec![jsast::ret(*inner)])
                }
                other => {
                    let arg = args.pop().expect("single arg");
                    jsast::function(
                        helper_name,
                        vec![param_name.to_owned()],
                        vec![jsast::ret(jsast::call(other, vec![arg]))],
                    )
                }
            }
        }
        other => jsast::function(
            helper_name,
            vec![param_name.to_owned()],
            vec![jsast::ret(other)],
        ),
    }
}

/// Stateful AST emitter keeping synthetic boundary variable names collision-free and dispatching
/// cyclic or shared conversions through [`MarshalPool`] named helper functions.
pub(super) struct MarshalEmitter<'a, 'p> {
    pub(super) cx: &'a BoundaryCx<'a>,
    pool: &'p mut MarshalPool,
    next_id: usize,
    pub(super) convert_str_refs: bool,
    pub(super) style: WireStyle,
}

impl<'a, 'p> MarshalEmitter<'a, 'p> {
    #[cfg(test)]
    pub(super) fn new_in_place(cx: &'a BoundaryCx<'a>, pool: &'p mut MarshalPool) -> Self {
        Self {
            cx,
            pool,
            next_id: 0,
            convert_str_refs: false,
            style: WireStyle::Export,
        }
    }

    pub(super) fn new_wrapper(cx: &'a BoundaryCx<'a>, pool: &'p mut MarshalPool) -> Self {
        Self::new_wrapper_with_checks(cx, pool, false)
    }

    pub(super) fn new_wrapper_with_checks(
        cx: &'a BoundaryCx<'a>,
        pool: &'p mut MarshalPool,
        boundary_checks: bool,
    ) -> Self {
        Self {
            cx,
            pool,
            next_id: 0,
            convert_str_refs: cx.converts_str_refs(),
            style: if boundary_checks {
                WireStyle::ExportChecked
            } else {
                WireStyle::Export
            },
        }
    }

    pub(super) fn new_export_out(cx: &'a BoundaryCx<'a>, pool: &'p mut MarshalPool) -> Self {
        Self {
            cx,
            pool,
            next_id: 0,
            convert_str_refs: cx.converts_str_refs(),
            style: WireStyle::Export,
        }
    }

    pub(super) fn new_json_codec(cx: &'a BoundaryCx<'a>, pool: &'p mut MarshalPool) -> Self {
        Self {
            cx,
            pool,
            next_id: 0,
            convert_str_refs: cx.converts_str_refs(),
            style: WireStyle::JsonCodec,
        }
    }

    #[inline]
    pub(super) fn is_json_codec(&self) -> bool {
        self.style == WireStyle::JsonCodec
    }

    #[inline]
    pub(super) fn is_export_checked(&self) -> bool {
        self.style == WireStyle::ExportChecked
    }

    pub(super) fn needs_js_to_rust_value(&self, ty: TypeId) -> bool {
        needs_conversion(
            self.cx,
            ty,
            ConvertMode {
                dir: Dir::JsToRust,
                convert_str_refs: self.convert_str_refs,
                style: self.style,
            },
        )
    }

    pub(super) fn needs_rust_to_js_value(&self, ty: TypeId) -> bool {
        let style = match self.style {
            WireStyle::ExportChecked => WireStyle::Export,
            other => other,
        };
        needs_conversion(
            self.cx,
            ty,
            ConvertMode {
                dir: Dir::RustToJs,
                convert_str_refs: self.convert_str_refs,
                style,
            },
        )
    }

    pub(super) fn fresh(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("$eb_{prefix}{id}")
    }

    /// Evaluates `expr` once; if it is already an identifier, passes it straight through without
    /// introducing an IIFE.
    pub(super) fn bind_once(
        &mut self,
        expr: Expr,
        prefix: &str,
        f: impl FnOnce(&mut Self, Expr) -> Expr,
    ) -> Expr {
        if matches!(expr, Expr::Ident(_)) {
            return f(self, expr);
        }
        let name = self.fresh(prefix);
        let body = f(self, jsast::id(name.clone()));
        jsast::call(jsast::arrow(vec![name], body), vec![expr])
    }

    /// Rust→JS variant of [`Self::bind_once`]: Mires-owned Rust structs/enums/slots have no JS
    /// getters, so shallow member chains rooted at an identifier (`a._0`, `a.next`) can be read
    /// directly without introducing a per-node IIFE closure.
    pub(super) fn bind_once_rust(
        &mut self,
        expr: Expr,
        prefix: &str,
        f: impl FnOnce(&mut Self, Expr) -> Expr,
    ) -> Expr {
        if is_cheap_pure_rust_read(&expr, 2) {
            return f(self, expr);
        }
        self.bind_once(expr, prefix, f)
    }

    pub(super) fn js_to_rust(&mut self, expr: Expr, ty: TypeId) -> Expr {
        self.convert(expr, ty, Dir::JsToRust)
    }

    pub(super) fn rust_to_js(&mut self, expr: Expr, ty: TypeId) -> Expr {
        self.convert(expr, ty, Dir::RustToJs)
    }

    pub(super) fn convert(&mut self, expr: Expr, ty: TypeId, dir: Dir) -> Expr {
        let effective_style = match (self.style, dir) {
            (WireStyle::ExportChecked, Dir::RustToJs) => WireStyle::Export,
            (style, _) => style,
        };
        let mode = ConvertMode {
            dir,
            convert_str_refs: self.convert_str_refs,
            style: effective_style,
        };
        let (key_ty, plan) = classify(self.cx, ty, mode);
        if plan.is_identity() {
            return expr;
        }
        let key = (key_ty, dir, effective_style);
        if !self.pool.expanded.contains(&key) {
            self.pool.record_type(self.cx, key_ty, mode);
        }
        if self
            .pool
            .should_hoist(self.cx, key_ty, &plan, dir, effective_style)
        {
            if let Some(existing) = self.pool.names.get(&key).cloned() {
                return jsast::call(jsast::id(existing), vec![expr]);
            }
            let helper_name = self.pool.alloc_name(dir);
            // Register BEFORE lowering body so self- and mutually-recursive references emit
            // direct calls `$m_in_N(field)` / `$m_out_N(field)` with zero depth ceiling.
            self.pool.names.insert(key, helper_name.clone());
            let body_expr = {
                let mut helper_emitter = MarshalEmitter {
                    cx: self.cx,
                    pool: self.pool,
                    next_id: 0,
                    convert_str_refs: self.convert_str_refs,
                    style: effective_style,
                };
                helper_emitter.convert_plan(jsast::id("v"), &plan, dir)
            };
            let decl = unwrap_iife_to_function(helper_name.clone(), "v", body_expr);
            self.pool.defs.push((helper_name.clone(), decl));
            return jsast::call(jsast::id(helper_name), vec![expr]);
        }
        self.convert_plan(expr, &plan, dir)
    }

    fn convert_plan(&mut self, expr: Expr, plan: &MarshalPlan<'_>, dir: Dir) -> Expr {
        match dir {
            Dir::JsToRust => self.js_to_rust_plan(expr, plan),
            Dir::RustToJs => self.rust_to_js_plan(expr, plan),
        }
    }

    pub(super) fn enum_variant_test(
        &self,
        ty: TypeId,
        repr: EnumRepr,
        variant: u32,
        val: Expr,
    ) -> Option<Expr> {
        if let Some((none_variant, _some_variant, _)) = repr.niche_variants() {
            let none_expr = value::niche_none_expr(self.cx.table, repr)?;
            let op = if variant == none_variant {
                BinOp::StrictEq
            } else {
                BinOp::StrictNe
            };
            return Some(jsast::binary(op, val, none_expr));
        }
        let tag = value::tag_expr(repr, val);
        let expected = value::variant_tag(self.cx.table, self.cx.interns, ty, variant)?;
        Some(jsast::binary(BinOp::StrictEq, tag, expected))
    }

    pub(super) fn extract_variant_field(
        &self,
        repr: EnumRepr,
        variant: u32,
        field_key: FieldKey,
        field_ty: TypeId,
        val: Expr,
    ) -> Expr {
        if self.cx.table.is_zst(field_ty) {
            return jsast::undefined();
        }
        if let Some((_, some_variant, _)) = repr.niche_variants() {
            if variant == some_variant {
                return val;
            }
            return jsast::undefined();
        }
        if matches!(
            repr,
            EnumRepr::Number { .. }
                | EnumRepr::Tag { fieldless: true }
                | EnumRepr::IntTag { fieldless: true }
        ) {
            return jsast::undefined();
        }
        value::field_expr(self.cx.interns, val, field_key)
    }

    pub(super) fn tuple_convert(&mut self, expr: Expr, elems: &[TypeId], dir: Dir) -> Expr {
        let json_codec = self.is_json_codec();
        self.bind_once(expr, "tup", |this, v| {
            let items = elems
                .iter()
                .enumerate()
                .map(|(i, &elem_ty)| {
                    if !json_codec && this.cx.table.is_zst(elem_ty) {
                        jsast::undefined()
                    } else {
                        let raw = jsast::index(v.clone(), jsast::num(i as f64));
                        this.convert(raw, elem_ty, dir)
                    }
                })
                .collect();
            jsast::array(items)
        })
    }

    pub(super) fn array_convert(&mut self, expr: Expr, elem_ty: TypeId, dir: Dir) -> Expr {
        let e_name = self.fresh("e");
        let converted = self.convert(jsast::id(e_name.clone()), elem_ty, dir);
        jsast::method_call(expr, "map", vec![jsast::arrow(vec![e_name], converted)])
    }

    pub(super) fn enum_niche_convert(
        &mut self,
        expr: Expr,
        repr: EnumRepr,
        payload_ty: TypeId,
        dir: Dir,
    ) -> Expr {
        let Some(none_expr) = value::niche_none_expr(self.cx.table, repr) else {
            return expr;
        };
        self.bind_once(expr, "en", |this, v| {
            let converted = this.convert(v.clone(), payload_ty, dir);
            jsast::cond(
                jsast::binary(BinOp::StrictEq, v, none_expr.clone()),
                none_expr,
                converted,
            )
        })
    }

    pub(super) fn enum_tagged_convert(
        &mut self,
        expr: Expr,
        ty: TypeId,
        repr: EnumRepr,
        variants: &[VariantDescriptor],
        dir: Dir,
    ) -> Expr {
        let peeled = self.cx.table.peeled(ty);
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());
        let mut cases = Vec::new();
        for (idx, variant) in variants.iter().enumerate() {
            let variant_needs = variant.fields.iter().any(|f| match dir {
                Dir::JsToRust => self.needs_js_to_rust_value(f.ty),
                Dir::RustToJs => self.needs_rust_to_js_value(f.ty),
            });
            if !variant_needs {
                continue;
            }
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
                    self.convert(raw, field.ty, dir)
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
        cases.push(jsast::default_case(vec![jsast::ret(v_id.clone())]));
        let sw = jsast::switch(value::tag_expr(repr, v_id), cases);
        jsast::call(jsast::arrow_block(vec![v_name], vec![sw]), vec![expr])
    }
}

/// `Object.prototype.hasOwnProperty.call(obj, key)` (ES2018-safe own-property check).
pub(super) fn has_own_expr(obj: Expr, key: &str) -> Expr {
    jsast::method_call(
        jsast::member(
            jsast::member(jsast::id("Object"), "prototype"),
            "hasOwnProperty",
        ),
        "call",
        vec![obj, jsast::string(key)],
    )
}

/// `typeof v === "object" && v !== null && !Array.isArray(v)`.
pub(super) fn is_plain_object_expr(v: Expr) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, v.clone()),
                jsast::string("object"),
            ),
            jsast::binary(BinOp::StrictNe, v.clone(), jsast::null()),
        ),
        jsast::not(jsast::method_call(jsast::id("Array"), "isArray", vec![v])),
    )
}

/// `Uint8Array.prototype.isPrototypeOf(v)`.
pub(super) fn is_uint8_array_expr(v: Expr) -> Expr {
    jsast::method_call(
        jsast::member(jsast::id("Uint8Array"), "prototype"),
        "isPrototypeOf",
        vec![v],
    )
}

/// `throw new TypeError(<msg>);`.
pub(super) fn throw_type_error(msg: Expr) -> Stmt {
    jsast::throw(jsast::new(jsast::id("TypeError"), vec![msg]))
}

/// `($e && typeof $e.message === "string") ? $e.message : String($e)`.
pub(super) fn err_message_expr(e: Expr) -> Expr {
    let has_msg = jsast::binary(
        BinOp::And,
        e.clone(),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, jsast::member(e.clone(), "message")),
            jsast::string("string"),
        ),
    );
    jsast::cond(
        has_msg,
        jsast::member(e.clone(), "message"),
        jsast::call(jsast::id("String"), vec![e]),
    )
}

/// Assigns property `key` on object `obj` safely, using `Object.defineProperty` when `key == "__proto__"`.
pub(super) fn assign_obj_prop_stmt(obj: Expr, key: &str, val: Expr) -> Stmt {
    if key == "__proto__" {
        jsast::expr_stmt(value::define_proto_prop(obj, val))
    } else {
        jsast::assign_stmt(jsast::member(obj, key), val)
    }
}

/// Expression constructing a `#[js(skip)]` or `#[js(default)]` Rust field value via its resolved
/// `default_fn`, falling back cleanly to `Option::None` or `undefined` when absent.
pub(super) fn default_field_expr(
    cx: &BoundaryCx<'_>,
    field_ty: TypeId,
    default_fn: Option<DirectItemRef>,
) -> Expr {
    if let Some(item) = default_fn {
        if let Some(name) = cx.interns.str(item.link_name) {
            if !name.is_empty() {
                return jsast::call(jsast::id(name.to_owned()), Vec::new());
            }
        }
    }
    if let Some(opt) = option_info(cx.table, cx.interns, field_ty) {
        if let Some(none_val) =
            value::enum_value(cx.table, cx.interns, opt.ty, opt.none_idx, Vec::new())
        {
            return none_val;
        }
    }
    jsast::undefined()
}
