//! Cross-export helper hoisting ([`MarshalPool`]), cycle detection, and shared emitter core for
//! JS↔Rust boundary marshaling.

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::jir::semantic::Signature;
use rcgjs_object::jir::types::{EnumRepr, FieldKey, TypeId, VariantDescriptor};
use rcgjs_object::jsast::{self, ArrowBody, BinOp, Expr, Stmt};

use super::classify::{
    classify, classify_return, field_key_str, is_nominal_adt, needs_conversion, ConvertMode, Dir,
    MarshalPlan, ReturnPlan,
};
use super::BoundaryCx;
use crate::lower::js::value;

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
    uses: BTreeMap<(TypeId, Dir), u32>,
    expanded: BTreeSet<(TypeId, Dir)>,
    cyclic: BTreeSet<(TypeId, Dir)>,
    names: BTreeMap<(TypeId, Dir), String>,
    defs: Vec<(String, Stmt)>,
    reserved: BTreeSet<String>,
    next_in: usize,
    next_out: usize,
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

    /// Records every marshaled parameter and return type of `sig` for cycle detection and reuse
    /// counting (Pass 1).
    pub fn record_signature(&mut self, cx: &BoundaryCx<'_>, sig: &Signature) {
        if sig.abi.spread.is_some() {
            return;
        }
        let in_mode = ConvertMode {
            dir: Dir::JsToRust,
            convert_str_refs: cx.converts_str_refs(),
        };
        for &arg_ty in &sig.arguments {
            self.record_type(cx, arg_ty, in_mode);
        }
        self.record_return(cx, sig.result);
    }

    /// Records a return type (unwrapping top-level `Result<T, E>` into `T` and `E`) for Pass 1.
    pub fn record_return(&mut self, cx: &BoundaryCx<'_>, ret_ty: TypeId) {
        let out_mode = ConvertMode {
            dir: Dir::RustToJs,
            convert_str_refs: cx.converts_str_refs(),
        };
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
        stack: &mut Vec<(TypeId, Dir)>,
    ) {
        let (key_ty, plan) = classify(cx, ty, mode);
        if plan.is_identity() {
            return;
        }
        let key = (key_ty, mode.dir);
        *self.uses.entry(key).or_insert(0) += 1;
        if let Some(pos) = stack.iter().position(|k| *k == key) {
            let mut marked_nominal = false;
            for &(cyc_ty, cyc_dir) in &stack[pos..] {
                if is_nominal_adt(cx.table, cyc_ty) {
                    self.cyclic.insert((cyc_ty, cyc_dir));
                    marked_nominal = true;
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
    ) -> bool {
        let key = (key_ty, dir);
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
}

impl<'a, 'p> MarshalEmitter<'a, 'p> {
    #[cfg(test)]
    pub(super) fn new_in_place(cx: &'a BoundaryCx<'a>, pool: &'p mut MarshalPool) -> Self {
        Self {
            cx,
            pool,
            next_id: 0,
            convert_str_refs: false,
        }
    }

    pub(super) fn new_wrapper(cx: &'a BoundaryCx<'a>, pool: &'p mut MarshalPool) -> Self {
        Self {
            cx,
            pool,
            next_id: 0,
            convert_str_refs: cx.converts_str_refs(),
        }
    }

    pub(super) fn new_export_out(cx: &'a BoundaryCx<'a>, pool: &'p mut MarshalPool) -> Self {
        Self {
            cx,
            pool,
            next_id: 0,
            convert_str_refs: cx.converts_str_refs(),
        }
    }

    pub(super) fn needs_js_to_rust_value(&self, ty: TypeId) -> bool {
        needs_conversion(
            self.cx,
            ty,
            ConvertMode {
                dir: Dir::JsToRust,
                convert_str_refs: self.convert_str_refs,
            },
        )
    }

    pub(super) fn needs_rust_to_js_value(&self, ty: TypeId) -> bool {
        needs_conversion(
            self.cx,
            ty,
            ConvertMode {
                dir: Dir::RustToJs,
                convert_str_refs: self.convert_str_refs,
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

    pub(super) fn js_to_rust(&mut self, expr: Expr, ty: TypeId) -> Expr {
        self.convert(expr, ty, Dir::JsToRust)
    }

    pub(super) fn rust_to_js(&mut self, expr: Expr, ty: TypeId) -> Expr {
        self.convert(expr, ty, Dir::RustToJs)
    }

    pub(super) fn convert(&mut self, expr: Expr, ty: TypeId, dir: Dir) -> Expr {
        let mode = ConvertMode {
            dir,
            convert_str_refs: self.convert_str_refs,
        };
        let (key_ty, plan) = classify(self.cx, ty, mode);
        if plan.is_identity() {
            return expr;
        }
        let key = (key_ty, dir);
        if !self.pool.expanded.contains(&key) {
            self.pool.record_type(self.cx, key_ty, mode);
        }
        if self.pool.should_hoist(self.cx, key_ty, &plan, dir) {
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
        self.bind_once(expr, "tup", |this, v| {
            let items = elems
                .iter()
                .enumerate()
                .map(|(i, &elem_ty)| {
                    if this.cx.table.is_zst(elem_ty) {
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
