//! Cross-export helper hoisting ([`MarshalRecorder`] -> [`FinalizedMarshalPool`]), cycle
//! detection, and shared emitter core for JS↔Rust boundary marshaling.

use std::collections::{BTreeMap, BTreeSet};

use mires_jsast::jsast::{self, ArrowBody, BinOp, Expr, Stmt, UnOp};
use mires_object::jir::semantic::{DirectItemRef, Signature};
use mires_object::jir::types::{EnumRepr, FieldKey, TypeId, VariantDescriptor};

use super::classify::{
    classify, classify_return, field_key_str, is_nominal_adt, needs_conversion, option_info,
    ConvertMode, Dir, EmitterStyle, InputPolicy, MapEntryOptionIndex, MarshalPlan, OptionInfo,
    ReturnPlan,
};
use super::BoundaryCx;
use crate::lower::js::value;

type PoolKey = (TypeId, ConvertMode);

/// Phase 1 of cross-export boundary marshaling helper hoisting: records exported signatures and
/// types to detect cyclic ADTs and shared non-trivial types.
///
/// Consumed by value via [`MarshalRecorder::finalize`] to produce a [`FinalizedMarshalPool`], so
/// emitting before recording completes or recording after emission starts is a compile error.
#[derive(Default)]
pub struct MarshalRecorder {
    uses: BTreeMap<PoolKey, u32>,
    expanded: BTreeSet<PoolKey>,
    cyclic: BTreeSet<PoolKey>,
    reserved: BTreeSet<String>,
    boundary_checks: bool,
}

impl MarshalRecorder {
    /// Creates an empty recorder with no pre-reserved identifiers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty recorder that avoids colliding with any name in `reserved`.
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

    /// Records every marshaled parameter and return type of `sig` for cycle detection and reuse
    /// counting (Pass 1).
    #[cfg(test)]
    pub fn record_signature(&mut self, cx: &BoundaryCx<'_>, sig: &Signature) {
        self.record_signature_with_checks(cx, sig, self.boundary_checks);
    }

    /// Like [`Self::record_signature`], overriding `boundary_checks` for this export (used by
    /// `#[js_export(unchecked)]`).
    pub fn record_signature_with_checks(
        &mut self,
        cx: &BoundaryCx<'_>,
        sig: &Signature,
        boundary_checks: bool,
    ) {
        if sig.abi.spread.is_some() {
            return;
        }
        let in_mode = ConvertMode::export_in(boundary_checks);
        for &arg_ty in &sig.arguments {
            self.record_type(cx, arg_ty, in_mode);
        }
        self.record_return(cx, sig.result);
    }

    /// Records a return type (unwrapping top-level `Result<T, E>` into `T` and `E`) for Pass 1.
    pub fn record_return(&mut self, cx: &BoundaryCx<'_>, ret_ty: TypeId) {
        let out_mode = ConvertMode::export_out();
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
        let key = (key_ty, mode);
        *self.uses.entry(key).or_insert(0) += 1;
        if let Some(pos) = stack.iter().position(|k| *k == key) {
            let mut marked_nominal = false;
            for &(cyc_ty, cyc_mode) in &stack[pos..] {
                if is_nominal_adt(cx.table, cyc_ty) {
                    self.cyclic.insert((cyc_ty, cyc_mode));
                    marked_nominal = true;
                } else {
                    let (_, cyc_plan) = classify(cx, cyc_ty, cyc_mode);
                    if matches!(
                        cyc_plan,
                        MarshalPlan::Vec { .. }
                            | MarshalPlan::MapEntries(_)
                            | MarshalPlan::SetEntries(_)
                            | MarshalPlan::StdHashMap(_)
                            | MarshalPlan::StdHashSet(_)
                    ) {
                        self.cyclic.insert((cyc_ty, cyc_mode));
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

    /// Freezes the recorded cycle/reuse graph and transitions into Phase 2
    /// ([`FinalizedMarshalPool`]) for helper emission.
    pub fn finalize(self) -> FinalizedMarshalPool {
        FinalizedMarshalPool {
            uses: self.uses,
            cyclic: self.cyclic,
            names: BTreeMap::new(),
            defs: Vec::new(),
            reserved: self.reserved,
            next_in: 0,
            next_out: 0,
            #[cfg(test)]
            boundary_checks: self.boundary_checks,
        }
    }
}

/// Phase 2 of cross-export boundary marshaling helper hoisting: emits deduplicated named helpers
/// (`$m_in_N` / `$m_out_N`) against the frozen Pass-1 cycle/reuse table.
///
/// Consumed by value via [`FinalizedMarshalPool::finish`] to collect all synthesized helper
/// declarations in deterministic order.
pub struct FinalizedMarshalPool {
    uses: BTreeMap<PoolKey, u32>,
    cyclic: BTreeSet<PoolKey>,
    names: BTreeMap<PoolKey, String>,
    defs: Vec<(String, Stmt)>,
    reserved: BTreeSet<String>,
    next_in: usize,
    next_out: usize,
    #[cfg(test)]
    boundary_checks: bool,
}

impl FinalizedMarshalPool {
    /// Whether dev-mode JS→Rust runtime boundary checks are enabled for this pool.
    #[cfg(test)]
    #[inline]
    pub const fn boundary_checks(&self) -> bool {
        self.boundary_checks
    }

    /// Builds a thin external JavaScript wrapper declaration `function <export_name>(...)`
    /// emitting any shared/cyclic marshaling helpers into this finalized pool.
    #[cfg(test)]
    pub fn build_export_wrapper(
        &mut self,
        cx: &BoundaryCx<'_>,
        export_name: &str,
        inner_name: &str,
        sig: &Signature,
        loc_arg: Option<(String, Expr)>,
    ) -> Option<Stmt> {
        self.build_export_wrapper_named(cx, export_name, inner_name, sig, None, loc_arg)
    }

    /// Builds a thin external JavaScript wrapper declaration `function <export_name>(...)`,
    /// attaching real Rust parameter names to dev-mode boundary `TypeError` messages
    /// (`"<fn>(<param>): ..."`).
    #[cfg(test)]
    pub fn build_export_wrapper_named(
        &mut self,
        cx: &BoundaryCx<'_>,
        export_name: &str,
        inner_name: &str,
        sig: &Signature,
        param_names: Option<&[String]>,
        loc_arg: Option<(String, Expr)>,
    ) -> Option<Stmt> {
        super::build_export_wrapper_in_pool(
            cx,
            export_name,
            inner_name,
            sig,
            param_names,
            loc_arg,
            self,
        )
    }

    /// Like [`Self::build_export_wrapper_named`], overriding `boundary_checks` for this export
    /// (used by `#[js_export(unchecked)]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors build_export_wrapper_named with per-export boundary_checks override"
    )]
    pub fn build_export_wrapper_named_with_checks(
        &mut self,
        cx: &BoundaryCx<'_>,
        export_name: &str,
        inner_name: &str,
        sig: &Signature,
        param_names: Option<&[String]>,
        loc_arg: Option<(String, Expr)>,
        boundary_checks: bool,
    ) -> Option<Stmt> {
        super::build_export_wrapper_in_pool_with_checks(
            cx,
            export_name,
            inner_name,
            sig,
            param_names,
            loc_arg,
            self,
            boundary_checks,
        )
    }

    fn should_hoist(
        &self,
        cx: &BoundaryCx<'_>,
        key_ty: TypeId,
        plan: &MarshalPlan<'_>,
        mode: ConvertMode,
    ) -> bool {
        let key = (key_ty, mode);
        if self.cyclic.contains(&key) {
            return true;
        }
        self.uses.get(&key).copied().unwrap_or(0) >= 2 && plan.is_worth_hoisting(cx, mode.dir())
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

    /// Consumes this pool and returns all synthesized helper declarations `(name, function_stmt)`
    /// in deterministic order.
    pub fn finish(self) -> Vec<(String, Stmt)> {
        self.defs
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
                && matches!(
                    args.first(),
                    Some(jsast::ArgOrElem::Value(Expr::Ident(id))) if id == param_name
                ) =>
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
                        vec![jsast::ret(jsast::call_with_args(other, vec![arg]))],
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
/// cyclic or shared conversions through [`FinalizedMarshalPool`] named helper functions.
pub(super) struct MarshalEmitter<'a, 'p> {
    pub(super) cx: &'a BoundaryCx<'a>,
    pool: &'p mut FinalizedMarshalPool,
    next_id: usize,
    pub(super) style: EmitterStyle,
    map_entry_options: Option<MapEntryOptionIndex>,
}

impl<'a, 'p> MarshalEmitter<'a, 'p> {
    fn new_with(
        cx: &'a BoundaryCx<'a>,
        pool: &'p mut FinalizedMarshalPool,
        style: EmitterStyle,
    ) -> Self {
        Self {
            cx,
            pool,
            next_id: 0,
            style,
            map_entry_options: None,
        }
    }

    pub(super) fn new_wrapper(cx: &'a BoundaryCx<'a>, pool: &'p mut FinalizedMarshalPool) -> Self {
        Self::new_wrapper_with_checks(cx, pool, false)
    }

    pub(super) fn new_wrapper_with_checks(
        cx: &'a BoundaryCx<'a>,
        pool: &'p mut FinalizedMarshalPool,
        boundary_checks: bool,
    ) -> Self {
        Self::new_with(cx, pool, EmitterStyle::Export { boundary_checks })
    }

    pub(super) fn new_export_out(
        cx: &'a BoundaryCx<'a>,
        pool: &'p mut FinalizedMarshalPool,
    ) -> Self {
        Self::new_with(
            cx,
            pool,
            EmitterStyle::Export {
                boundary_checks: false,
            },
        )
    }

    pub(super) fn new_json_codec(
        cx: &'a BoundaryCx<'a>,
        pool: &'p mut FinalizedMarshalPool,
    ) -> Self {
        Self::new_with(cx, pool, EmitterStyle::JsonCodec)
    }

    #[inline]
    pub(super) fn input_policy(&self) -> InputPolicy {
        self.style.input_policy()
    }

    #[inline]
    pub(super) fn is_json_codec(&self) -> bool {
        self.style.is_json_codec()
    }

    #[inline]
    pub(super) fn is_export_checked(&self) -> bool {
        self.style.is_export_checked()
    }

    /// Cached lookup of `Option<val_ty>` for `mires_js::collections::map::MapEntry<V>`, indexing
    /// `self.cx.table` at most once per emitter.
    pub(super) fn find_map_entry_option(&mut self, val_ty: TypeId) -> Option<OptionInfo> {
        let cx = self.cx;
        let index = self
            .map_entry_options
            .get_or_insert_with(|| MapEntryOptionIndex::build(cx.table, cx.interns));
        index.get(val_ty)
    }

    pub(super) fn needs_js_to_rust_value(&self, ty: TypeId) -> bool {
        needs_conversion(self.cx, ty, self.style.mode_for(Dir::JsToRust))
    }

    pub(super) fn needs_rust_to_js_value(&self, ty: TypeId) -> bool {
        needs_conversion(self.cx, ty, self.style.mode_for(Dir::RustToJs))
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
        let mode = self.style.mode_for(dir);
        let (key_ty, plan) = classify(self.cx, ty, mode);
        if plan.is_identity() {
            return expr;
        }
        let key = (key_ty, mode);
        if self.pool.should_hoist(self.cx, key_ty, &plan, mode) {
            if let Some(existing) = self.pool.names.get(&key).cloned() {
                return jsast::call(jsast::id(existing), vec![expr]);
            }
            let helper_name = self.pool.alloc_name(dir);
            // Register BEFORE lowering body so self- and mutually-recursive references emit
            // direct calls `$m_in_N(field)` / `$m_out_N(field)` with zero depth ceiling.
            self.pool.names.insert(key, helper_name.clone());
            let saved_next_id = std::mem::replace(&mut self.next_id, 0);
            let helper_style = match mode {
                ConvertMode::RustToJs(_) if self.style.is_export_checked() => {
                    EmitterStyle::Export {
                        boundary_checks: false,
                    }
                }
                _ => self.style,
            };
            let saved_style = std::mem::replace(&mut self.style, helper_style);
            let body_expr = self.convert_plan(jsast::id("v"), &plan, dir);
            self.next_id = saved_next_id;
            self.style = saved_style;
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

    /// Binds `expr` into a fresh local `v`, runs `build(this, v)`, and invokes the arrow IIFE.
    pub(super) fn iife_block(
        &mut self,
        prefix: &str,
        expr: Expr,
        build: impl FnOnce(&mut Self, Expr) -> Vec<Stmt>,
    ) -> Expr {
        let name = self.fresh(prefix);
        let stmts = build(self, jsast::id(name.clone()));
        jsast::call(jsast::arrow_block(vec![name], stmts), vec![expr])
    }

    /// Emits `((v) => { if (invalid(v)) throw new TypeError(msg); return map(v); })(expr)`.
    pub(super) fn guarded_iife(
        &mut self,
        prefix: &str,
        expr: Expr,
        invalid: impl FnOnce(Expr) -> Expr,
        msg: impl Into<String>,
        map: impl FnOnce(&mut Self, Expr) -> Expr,
    ) -> Expr {
        let msg = msg.into();
        self.iife_block(prefix, expr, |this, v| {
            vec![
                guard_type_error(invalid(v.clone()), msg),
                jsast::ret(map(this, v)),
            ]
        })
    }

    /// Emits `let i = start; while (i < end) { <body>; i += 1; }`.
    pub(super) fn emit_index_loop(
        &mut self,
        stmts: &mut Vec<Stmt>,
        start: Expr,
        end: Expr,
        build_body: impl FnOnce(&mut Self, Expr) -> Vec<Stmt>,
    ) {
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::let_(i_name.clone(), start));
        let mut body = build_body(self, i_id.clone());
        body.push(inc_stmt(&i_name));
        stmts.push(jsast::while_(jsast::binary(BinOp::Lt, i_id, end), body));
    }

    /// Wraps `target = decode_expr;` in a `try`/`catch` prefixing thrown errors with `prefix_expr`.
    pub(super) fn wrap_field_try_catch(
        &mut self,
        stmts: &mut Vec<Stmt>,
        target_name: &str,
        prefix_expr: Expr,
        decode_expr: Expr,
    ) {
        let err_name = self.fresh("e");
        let err_id = jsast::id(err_name.clone());
        let prefixed = jsast::binary(BinOp::Add, prefix_expr, err_message_expr(err_id));
        stmts.push(Stmt::TryCatch {
            body: vec![jsast::assign_stmt(
                jsast::AssignTarget::ident(target_name),
                decode_expr,
            )],
            binding: err_name,
            handler: vec![throw_type_error(prefixed)],
        });
    }

    /// Conditionally wraps `decode_expr` in a field-error-prefixing `try`/`catch` binding.
    pub(super) fn maybe_wrap_field_err(
        &mut self,
        stmts: &mut Vec<Stmt>,
        var_prefix: &str,
        prefix_expr: Expr,
        decode_expr: Expr,
        wrap: bool,
    ) -> Expr {
        if !wrap {
            return decode_expr;
        }
        let name = self.fresh(var_prefix);
        stmts.push(jsast::let_uninit(name.clone()));
        self.wrap_field_try_catch(stmts, &name, prefix_expr, decode_expr);
        jsast::id(name)
    }

    /// Emits the standard checked tagged-enum prelude: plain-object guard, `const tag = <tag_expr>`,
    /// and optional `typeof tag !== "string"` guard.
    pub(super) fn emit_tagged_object_prelude(
        &mut self,
        v_id: &Expr,
        tag_expr: Expr,
        require_string_tag: Option<&str>,
    ) -> (Vec<Stmt>, Expr) {
        let tag_name = self.fresh("tag");
        let tag_id = jsast::id(tag_name.clone());
        let mut stmts = vec![
            guard_plain_object(v_id.clone()),
            jsast::const_(tag_name, tag_expr),
        ];
        if let Some(tag_label) = require_string_tag {
            stmts.push(guard_type_error(
                typeof_ne(tag_id.clone(), "string"),
                format!("{tag_label}: expected string tag `{tag_label}`"),
            ));
        }
        (stmts, tag_id)
    }

    /// Wraps `rust_val` in `Some(rust_val)` matching `opt_info` (or `{ TAG: "Some", _0: rust_val }`).
    pub(super) fn wrap_map_entry_some(&self, opt_info: Option<OptionInfo>, rust_val: Expr) -> Expr {
        opt_info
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
            })
    }

    /// Dispatches over every variant of an enum `peeled` (handling single-variant, niche, and
    /// tagged `switch` representations).
    pub(super) fn emit_enum_rust_to_js_dispatch(
        &mut self,
        expr: Expr,
        peeled: TypeId,
        repr: Option<EnumRepr>,
        variants: &[VariantDescriptor],
        default_passthrough: bool,
        mut build_variant: impl FnMut(&mut Self, u32, &VariantDescriptor, &Expr) -> Vec<Stmt>,
    ) -> Expr {
        if !default_passthrough && variants.len() == 1 {
            return self.iife_block("en", expr, |this, v_id| {
                build_variant(this, 0, &variants[0], &v_id)
            });
        }
        let Some(repr) = repr else {
            return expr;
        };
        if let Some((none_v, some_v, _)) = repr.niche_variants() {
            if let Some(none_expr) = value::niche_none_expr(self.cx.table, repr) {
                return self.iife_block("en", expr, |this, v_id| {
                    let none_body = build_variant(this, none_v, &variants[none_v as usize], &v_id);
                    let some_body = build_variant(this, some_v, &variants[some_v as usize], &v_id);
                    vec![jsast::if_else(
                        jsast::binary(BinOp::StrictEq, v_id, none_expr),
                        none_body,
                        some_body,
                    )]
                });
            }
            if !default_passthrough {
                return expr;
            }
        }
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());
        let mut cases = Vec::with_capacity(variants.len() + usize::from(default_passthrough));
        for (idx, variant) in variants.iter().enumerate() {
            let Some(rust_tag) =
                value::variant_tag(self.cx.table, self.cx.interns, peeled, idx as u32)
            else {
                continue;
            };
            let body = build_variant(self, idx as u32, variant, &v_id);
            cases.push(jsast::case(rust_tag, wrap_case_body(body)));
        }
        if default_passthrough {
            if cases.is_empty() {
                return expr;
            }
            cases.push(jsast::default_case(vec![jsast::ret(v_id.clone())]));
        }
        let sw = jsast::switch(value::tag_expr(repr, v_id), cases);
        jsast::call(jsast::arrow_block(vec![v_name], vec![sw]), vec![expr])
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
            cases.push(jsast::case(tag, vec![jsast::ret(jsast::object(entries))]));
        }
        if cases.is_empty() {
            return expr;
        }
        cases.push(jsast::default_case(vec![jsast::ret(v_id.clone())]));
        let sw = jsast::switch(value::tag_expr(repr, v_id), cases);
        jsast::call(jsast::arrow_block(vec![v_name], vec![sw]), vec![expr])
    }
}

/// `typeof v === ty`.
pub(super) fn typeof_is(v: Expr, ty: &str) -> Expr {
    jsast::binary(
        BinOp::StrictEq,
        jsast::unary(UnOp::TypeOf, v),
        jsast::string(ty),
    )
}

/// `typeof v !== ty`.
pub(super) fn typeof_ne(v: Expr, ty: &str) -> Expr {
    jsast::binary(
        BinOp::StrictNe,
        jsast::unary(UnOp::TypeOf, v),
        jsast::string(ty),
    )
}

/// `Array.isArray(v)`.
pub(super) fn is_array_expr(v: Expr) -> Expr {
    jsast::method_call(jsast::id("Array"), "isArray", vec![v])
}

/// `<ctor>.prototype.isPrototypeOf(v)`.
pub(super) fn is_proto_of(ctor: &str, v: Expr) -> Expr {
    jsast::method_call(
        jsast::member(jsast::id(ctor), "prototype"),
        "isPrototypeOf",
        vec![v],
    )
}

/// `v === null || v === undefined`.
pub(super) fn is_nullish_strict(v: Expr) -> Expr {
    jsast::binary(
        BinOp::Or,
        jsast::binary(BinOp::StrictEq, v.clone(), jsast::null()),
        jsast::binary(BinOp::StrictEq, v, jsast::undefined()),
    )
}

/// `v == null`.
pub(super) fn is_nullish_loose(v: Expr) -> Expr {
    jsast::binary(BinOp::Eq, v, jsast::null())
}

/// `v < min || v > max`.
pub(super) fn out_of_range_expr(v: Expr, min: Expr, max: Expr) -> Expr {
    jsast::binary(
        BinOp::Or,
        jsast::binary(BinOp::Lt, v.clone(), min),
        jsast::binary(BinOp::Gt, v, max),
    )
}

/// `v >= 0xD800 && v <= 0xDFFF`.
pub(super) fn is_surrogate_expr(v: Expr) -> Expr {
    jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::Ge, v.clone(), jsast::num(0xD800)),
        jsast::binary(BinOp::Le, v, jsast::num(0xDFFF)),
    )
}

/// `!Number.isFinite(v) || Math.trunc(v) !== v`.
pub(super) fn not_finite_int_expr(v: Expr) -> Expr {
    jsast::binary(
        BinOp::Or,
        jsast::not(jsast::method_call(
            jsast::id("Number"),
            "isFinite",
            vec![v.clone()],
        )),
        jsast::binary(
            BinOp::StrictNe,
            jsast::method_call(jsast::id("Math"), "trunc", vec![v.clone()]),
            v,
        ),
    )
}

/// Left-associated `||` chain over non-empty `exprs`.
pub(super) fn or_all(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    exprs
        .into_iter()
        .reduce(|acc, e| jsast::binary(BinOp::Or, acc, e))
        .expect("or_all requires at least one expression")
}

/// Left-associated `&&` chain over non-empty `exprs`.
pub(super) fn and_all(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    exprs
        .into_iter()
        .reduce(|acc, e| jsast::binary(BinOp::And, acc, e))
        .expect("and_all requires at least one expression")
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
    and_all([
        typeof_is(v.clone(), "object"),
        jsast::binary(BinOp::StrictNe, v.clone(), jsast::null()),
        jsast::not(is_array_expr(v)),
    ])
}

/// `Uint8Array.prototype.isPrototypeOf(v)`.
pub(super) fn is_uint8_array_expr(v: Expr) -> Expr {
    is_proto_of("Uint8Array", v)
}

/// `throw new TypeError(<msg>);`.
pub(super) fn throw_type_error(msg: Expr) -> Stmt {
    jsast::throw(jsast::new(jsast::id("TypeError"), vec![msg]))
}

/// `if (invalid) throw new TypeError(msg);`.
pub(super) fn guard_type_error(invalid: Expr, msg: impl Into<String>) -> Stmt {
    jsast::if_(invalid, vec![throw_type_error(jsast::string(msg.into()))])
}

/// `if (!is_plain_object(v)) throw new TypeError("expected object");`.
pub(super) fn guard_plain_object(v: Expr) -> Stmt {
    guard_type_error(jsast::not(is_plain_object_expr(v)), "expected object")
}

/// `if (!Array.isArray(v) || v.length !== len) throw new TypeError(msg);`.
pub(super) fn guard_array_len(v: Expr, len: usize, msg: impl Into<String>) -> Stmt {
    let bad = jsast::binary(
        BinOp::Or,
        jsast::not(is_array_expr(v.clone())),
        jsast::binary(
            BinOp::StrictNe,
            jsast::member(v, "length"),
            jsast::num(len as f64),
        ),
    );
    guard_type_error(bad, msg)
}

/// `"unknown variant `" + (stringify ? String(tag) : tag) + "`"`.
pub(super) fn unknown_variant_msg(tag: Expr, stringify: bool) -> Expr {
    let shown = if stringify {
        jsast::call(jsast::id("String"), vec![tag])
    } else {
        tag
    };
    jsast::binary(
        BinOp::Add,
        jsast::binary(BinOp::Add, jsast::string("unknown variant `"), shown),
        jsast::string("`"),
    )
}

/// `var += 1;`.
pub(super) fn inc_stmt(var: &str) -> Stmt {
    jsast::expr_stmt(jsast::compound_assign(
        jsast::CompoundOp::Add,
        jsast::AssignTarget::ident(var),
        jsast::num(1),
    ))
}

/// Wraps a multi-statement `switch` case body in a lexical block to scope `const`/`let` locals.
pub(super) fn wrap_case_body(body: Vec<Stmt>) -> Vec<Stmt> {
    if body.len() > 1 {
        vec![Stmt::Block(body)]
    } else {
        body
    }
}

/// `($e && typeof $e.message === "string") ? $e.message : String($e)`.
pub(super) fn err_message_expr(e: Expr) -> Expr {
    let has_msg = jsast::binary(
        BinOp::And,
        e.clone(),
        typeof_is(jsast::member(e.clone(), "message"), "string"),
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
        jsast::assign_stmt(jsast::AssignTarget::member(obj, key), val)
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
