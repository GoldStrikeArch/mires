//! TypeScript-to-Rust type mapping, utility type expansion, and interface flattening.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    ExportKind, MappedOptional, TsInterface, TsInterfaceMember, TsLiteral, TsParam, TsPrimitive,
    TsType, TsTypeAlias, TsTypeParam, TsTypeRef, TypePredicate,
};

use super::ident::sanitize_type_ident;
use super::index::{IndexedProgram, TsCallSig};
use super::render::EmitSink;
use super::rust_type::{
    is_react_namespace_ident, map_mires_react_event_handler, map_mires_react_type,
    map_mires_web_type, DomEventPolicy, MiresBuiltin, RustPrimitive, RustType, TypePos,
};
use super::scope::{InlineAliasTemplate, ScopeId, SymbolEntry, SymbolShape, TypeAliasTarget};
use super::ts_ops::{
    build_type_param_subst, build_type_param_subst_lenient, extract_object_interface_parts,
    extract_string_literal_union, flatten_union, insert_or_override_member, instantiate_type_alias,
    is_string_branded_intersection, is_utility_name, merge_union_object_members, strip_nullish,
    strip_undefined, substitute_iface_member, substitute_param, substitute_type,
    substitute_type_ref, unwrap_parens, StringLiteralUnion,
};

pub(super) struct PromiseExtendsInfo {
    pub(super) is_full_promise: bool,
    pub(super) raw_inner: TsType,
    pub(super) rust_inner: RustType,
}

#[derive(Clone, Copy)]
struct InlineAliasSite<'a> {
    owner_scope: Option<&'a str>,
    ts_name: &'a str,
    raw_args: &'a [TsType],
    pos: TypePos,
}

#[derive(Clone, Copy)]
struct TypeMapCtx<'a> {
    scope_id: ScopeId<'a>,
    type_params: &'a BTreeSet<String>,
    self_name: Option<&'a str>,
    depth: usize,
}

impl<'a> TypeMapCtx<'a> {
    const INITIAL_DEPTH: usize = 32;

    fn new(
        scope_id: ScopeId<'a>,
        type_params: &'a BTreeSet<String>,
        self_name: Option<&'a str>,
    ) -> Self {
        Self {
            scope_id,
            type_params,
            self_name,
            depth: Self::INITIAL_DEPTH,
        }
    }

    fn deeper(self) -> Option<Self> {
        Some(Self {
            depth: self.depth.checked_sub(1)?,
            ..self
        })
    }
}

/// RAII cycle guard for recursive type resolution over a shared `visited` set.
///
/// Guarantees that every inserted key is removed on drop — including on early `?` returns — so
/// failed resolution branches never poison sibling branches with false cycle detections.
pub(super) struct VisitedGuard<'a> {
    visited: &'a mut BTreeSet<String>,
    key: String,
}

impl<'a> VisitedGuard<'a> {
    pub(super) fn enter(visited: &'a mut BTreeSet<String>, key: String) -> Option<Self> {
        if visited.insert(key.clone()) {
            Some(Self { visited, key })
        } else {
            None
        }
    }

    pub(super) fn set_mut(&mut self) -> &mut BTreeSet<String> {
        self.visited
    }
}

impl Drop for VisitedGuard<'_> {
    fn drop(&mut self) {
        self.visited.remove(&self.key);
    }
}

/// Resolved local or namespace-scoped type declaration found by [`IndexedProgram::lookup_interface_or_alias`].
#[derive(Clone, Debug)]
pub(super) enum LocalTypeDef {
    Interface(TsInterface),
    TypeAlias(TsTypeAlias),
}

/// Resolved parameter type referencing a named string-literal union enum.
#[derive(Clone, Debug)]
pub(super) struct StringUnionEnumParam {
    pub(super) rust_path: String,
    pub(super) owner_scope: Option<String>,
    pub(super) ts_name: String,
    pub(super) is_nullable: bool,
}

fn unresolved_reference(reference: &TsTypeRef, sink: Option<&mut EmitSink>) -> RustType {
    if let Some(sink) = sink {
        sink.degraded_types += 1;
        sink.warnings.push(format!(
            "unresolved type `{}` degraded to `JsValue`",
            reference.path.join(".")
        ));
    }
    RustType::js_value()
}

impl IndexedProgram {
    pub(super) fn is_nullable_return(&self, scope_id: ScopeId<'_>, rust_ty: &RustType) -> bool {
        if rust_ty.is_option() {
            return true;
        }
        let RustType::Named { path, .. } = rust_ty else {
            return false;
        };
        self.lookup_symbol_by_rust_path(scope_id, path)
            .is_some_and(|sym| sym.shape.is_nullable_alias())
    }

    /// Returns `true` when `rust_path` refers to a `SymbolShape::TypeAlias` whose resolved Rust
    /// type is `JsValue` (e.g. `type ChildrenOrFunction<T> = ReactNode | ((v: T) => ReactNode)`).
    pub(super) fn is_js_value_type_alias_path(
        &self,
        scope_id: ScopeId<'_>,
        rust_path: &str,
    ) -> bool {
        self.lookup_symbol_by_rust_path(scope_id, rust_path)
            .and_then(|sym| sym.shape.alias_target())
            .is_some_and(|target| {
                matches!(target, TypeAliasTarget::JsValue)
                    || matches!(
                        target,
                        TypeAliasTarget::InlineTemplate(InlineAliasTemplate {
                            rhs: RustType::Option(inner),
                            ..
                        }) if matches!(inner.as_ref(), RustType::Mires(MiresBuiltin::JsValue))
                    )
            })
    }

    pub(super) fn lookup_symbol_by_rust_path_with_meta(
        &self,
        scope_id: ScopeId<'_>,
        rust_path: &str,
    ) -> Option<(Option<String>, String, &SymbolEntry)> {
        if !rust_path.contains("::") {
            for anc in scope_id.ancestor_namespaces() {
                if let Some(((_, ts_name), sym)) = self
                    .ns_symbols
                    .iter()
                    .find(|((s_ns, _), sym)| s_ns == anc && sym.rust_name == rust_path)
                {
                    return Some((Some(anc.to_owned()), ts_name.clone(), sym));
                }
            }
            return self
                .symbols
                .iter()
                .find(|(_, sym)| sym.rust_name == rust_path)
                .map(|(ts_name, sym)| (None, ts_name.clone(), sym));
        }
        let mut segs: Vec<&str> = rust_path.split("::").collect();
        let leaf = segs.pop()?;
        let cur_segs: &[String] = match scope_id {
            ScopeId::Root => &[],
            ScopeId::Namespace(cur) => self
                .ns_rust_paths
                .get(cur)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
        };
        let mut resolved_mod: Vec<String> = cur_segs.to_vec();
        for seg in segs {
            if seg == "super" {
                resolved_mod.pop();
            } else if seg == "crate" {
                resolved_mod.clear();
            } else {
                resolved_mod.push(seg.to_owned());
            }
        }
        let target_ns_key = self
            .ns_rust_paths
            .iter()
            .find(|(_, path)| *path == &resolved_mod)
            .map(|(k, _)| k.as_str())?;
        self.ns_symbols
            .iter()
            .find(|((s_ns, _), sym)| s_ns == target_ns_key && sym.rust_name == leaf)
            .map(|((_, ts_name), sym)| (Some(target_ns_key.to_owned()), ts_name.clone(), sym))
    }

    fn lookup_symbol_by_rust_path(
        &self,
        scope_id: ScopeId<'_>,
        rust_path: &str,
    ) -> Option<&SymbolEntry> {
        self.lookup_symbol_by_rust_path_with_meta(scope_id, rust_path)
            .map(|(_, _, sym)| sym)
    }

    /// Resolves a multi-segment qualified TypeScript path (`a.b.C`, `core.Base`, etc.) starting
    /// from enclosing ancestor namespaces before falling back to root.
    pub(super) fn resolve_qualified_symbol(
        &self,
        scope_id: ScopeId<'_>,
        path: &[String],
    ) -> Option<(String, String, &SymbolEntry)> {
        if path.len() < 2 {
            return None;
        }
        for anc in scope_id.ancestor_namespaces() {
            for split in (1..path.len()).rev() {
                let ns_key = format!("{anc}.{}", path[..split].join("."));
                let item_key = path[split..].join(".");
                if let Some(sym) = self.ns_symbols.get(&(ns_key.clone(), item_key.clone())) {
                    return Some((ns_key, item_key, sym));
                }
            }
        }
        for split in (1..path.len()).rev() {
            let ns_key = path[..split].join(".");
            let item_key = path[split..].join(".");
            if let Some(sym) = self.ns_symbols.get(&(ns_key.clone(), item_key.clone())) {
                return Some((ns_key, item_key, sym));
            }
        }
        None
    }

    pub(super) fn map_primitive_ty(prim: TsPrimitive, pos: TypePos) -> RustType {
        match prim {
            TsPrimitive::String => match pos {
                TypePos::Param => RustType::StrRef,
                TypePos::ReactProp => RustType::OwnedString,
                TypePos::Return
                | TypePos::Field
                | TypePos::GenericArg
                | TypePos::FnArg
                | TypePos::FnReturn => RustType::js_string(),
            },
            TsPrimitive::Number => RustType::Primitive(RustPrimitive::F64),
            TsPrimitive::Boolean => RustType::Primitive(RustPrimitive::Bool),
            TsPrimitive::BigInt => RustType::Primitive(RustPrimitive::I64),
            TsPrimitive::Void | TsPrimitive::Undefined | TsPrimitive::Never => match pos {
                TypePos::Return | TypePos::FnReturn => RustType::Unit,
                TypePos::Param
                | TypePos::Field
                | TypePos::GenericArg
                | TypePos::FnArg
                | TypePos::ReactProp => RustType::js_value(),
            },
            TsPrimitive::Any
            | TsPrimitive::Unknown
            | TsPrimitive::Object
            | TsPrimitive::Symbol
            | TsPrimitive::UniqueSymbol
            | TsPrimitive::Null => RustType::js_value(),
        }
    }

    pub(super) fn map_type(
        &self,
        ty: &TsType,
        pos: TypePos,
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: Option<&str>,
        sink: Option<&mut EmitSink>,
    ) -> RustType {
        let ctx = TypeMapCtx::new(scope_id, type_params, self_name);
        self.map_type_ctx(ty, pos, ctx, sink)
    }

    fn map_type_ctx(
        &self,
        ty: &TsType,
        pos: TypePos,
        ctx: TypeMapCtx<'_>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        let Some(next_ctx) = ctx.deeper() else {
            return RustType::js_value();
        };
        match ty {
            TsType::Parenthesized(inner) => self.map_type_ctx(inner, pos, next_ctx, sink),
            TsType::Primitive(prim) => Self::map_primitive_ty(*prim, pos),
            TsType::Literal(lit) => match lit {
                TsLiteral::String(_) => Self::map_primitive_ty(TsPrimitive::String, pos),
                TsLiteral::Number(_) => RustType::Primitive(RustPrimitive::F64),
                TsLiteral::Boolean(_) => RustType::Primitive(RustPrimitive::Bool),
            },
            TsType::TemplateLiteral => Self::map_primitive_ty(TsPrimitive::String, pos),
            TsType::Array(elem) => {
                let inner = if matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
                    RustType::js_value()
                } else {
                    self.map_type_ctx(elem, TypePos::GenericArg, next_ctx, sink)
                };
                RustType::JsArray(Box::new(inner))
            }
            TsType::Tuple { elems, has_rest } => {
                self.map_tuple_type(elems, *has_rest, pos, next_ctx, sink)
            }
            TsType::Object(_) => RustType::js_object(),
            TsType::This => match ctx.self_name {
                Some(_) => RustType::SelfTy,
                None => RustType::js_value(),
            },
            TsType::TypePredicate(pred) => match pred {
                TypePredicate::Is(_) => RustType::Primitive(RustPrimitive::Bool),
                TypePredicate::Asserts(_) => Self::map_primitive_ty(TsPrimitive::Void, pos),
            },
            TsType::Function {
                type_params,
                params,
                return_type,
            } => {
                if pos == TypePos::ReactProp && type_params.is_empty() {
                    if let Some(cb_ty) = self.try_map_react_callback(
                        params,
                        return_type,
                        next_ctx,
                        sink.as_deref_mut(),
                    ) {
                        return cb_ty;
                    }
                }
                self.map_function_type(type_params, params, return_type, next_ctx, sink)
            }
            TsType::Constructor { .. } => RustType::js_value(),
            TsType::Union(members) => self.map_union_type(members, pos, next_ctx, sink),
            TsType::Intersection(parts) => {
                // In TypeScript 4.8+, `T & {}` is the canonical `NonNullable<T>` identity
                // (produced e.g. by `WithRequired<Opts, 'queryKey'>`). Unwrap empty `{}`
                // arms so `TQueryKey & {}` preserves `TQueryKey` instead of degrading to `JsValue`.
                let non_empty: Vec<&TsType> = parts
                    .iter()
                    .filter(|p| !matches!(unwrap_parens(p), TsType::Object(m) if m.is_empty()))
                    .collect();
                if non_empty.len() == 1 && non_empty.len() < parts.len() {
                    let stripped = strip_nullish(non_empty[0]);
                    return self.map_type_ctx(&stripped, pos, next_ctx, sink);
                }
                if let Some(sink) = sink {
                    sink.degraded_types += 1;
                }
                RustType::js_value()
            }
            TsType::IndexedAccess { .. }
            | TsType::KeyOf(_)
            | TsType::TypeQuery(_)
            | TsType::Conditional { .. }
            | TsType::Mapped { .. } => self.map_evaluated_ts_type(ty, pos, next_ctx, sink),
            TsType::Unknown(raw) => {
                if raw.starts_with('`') && raw.ends_with('`') {
                    Self::map_primitive_ty(TsPrimitive::String, pos)
                } else {
                    RustType::js_value()
                }
            }
            TsType::Reference(type_ref) => self.map_type_ref(type_ref, pos, next_ctx, sink),
        }
    }

    fn map_tuple_type(
        &self,
        elems: &[TsType],
        has_rest: bool,
        pos: TypePos,
        ctx: TypeMapCtx<'_>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        if elems.is_empty() || has_rest || matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
            return RustType::JsArray(Box::new(RustType::js_value()));
        }
        let mapped_elems: Vec<RustType> = elems
            .iter()
            .map(|elem| {
                let mapped = self.map_type_ctx(elem, TypePos::GenericArg, ctx, None);
                if mapped.is_unit() || mapped.is_option() {
                    RustType::js_value()
                } else {
                    mapped
                }
            })
            .collect();
        if let Some(first) = mapped_elems.first() {
            if !matches!(first, RustType::Mires(MiresBuiltin::JsValue))
                && mapped_elems.iter().all(|e| e == first)
            {
                let inner = self.map_type_ctx(&elems[0], TypePos::GenericArg, ctx, sink);
                return RustType::JsArray(Box::new(inner));
            }
        }
        if (2..=4).contains(&elems.len())
            && mapped_elems
                .iter()
                .any(|e| !matches!(e, RustType::Mires(MiresBuiltin::JsValue)))
        {
            let args: Vec<RustType> = elems
                .iter()
                .map(|elem| {
                    let mapped =
                        self.map_type_ctx(elem, TypePos::GenericArg, ctx, sink.as_deref_mut());
                    if mapped.is_unit() || mapped.is_option() {
                        RustType::js_value()
                    } else {
                        mapped
                    }
                })
                .collect();
            if let Some(sink) = sink {
                sink.used_tuple_arities.insert(elems.len());
            }
            return RustType::Named {
                path: format!("JsTuple{}", elems.len()),
                args,
            };
        }
        RustType::JsArray(Box::new(RustType::js_value()))
    }

    fn map_evaluated_ts_type(
        &self,
        ty: &TsType,
        pos: TypePos,
        ctx: TypeMapCtx<'_>,
        sink: Option<&mut EmitSink>,
    ) -> RustType {
        if let Some(evaluated) = self.eval_ts_type(ty, ctx.scope_id, &mut BTreeSet::new(), 20) {
            return self.map_type_ctx(&evaluated, pos, ctx, sink);
        }
        if let Some(sink) = sink {
            let msg = match ty {
                TsType::IndexedAccess { .. } => {
                    "indexed access type `T[K]` degraded to `JsValue`".to_owned()
                }
                TsType::KeyOf(_) => "`keyof` type operator degraded to `JsValue`".to_owned(),
                TsType::TypeQuery(path) => {
                    format!("`typeof {}` degraded to `JsValue`", path.join("."))
                }
                TsType::Conditional { .. } => {
                    "conditional type `T extends U ? X : Y` degraded to `JsValue`".to_owned()
                }
                TsType::Mapped { .. } => {
                    "mapped type `{ [K in ...]: ... }` degraded to `JsValue`".to_owned()
                }
                _ => unreachable!(),
            };
            sink.degraded_types += 1;
            sink.warnings.push(msg);
        }
        RustType::js_value()
    }

    fn map_function_type(
        &self,
        type_params: &[TsTypeParam],
        params: &[TsParam],
        return_type: &TsType,
        ctx: TypeMapCtx<'_>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        if params.len() > 4 || params.iter().any(|p| p.kind.is_rest()) {
            if let Some(sink) = sink {
                sink.degraded_types += 1;
                sink.warnings.push(format!(
                    "function type with {} parameter(s) degraded to `JsValue` (`JsFn` supports arity 0..=4 without rest params)",
                    params.len()
                ));
            }
            return RustType::js_value();
        }
        // Erase higher-rank function-level type parameters to `unknown` (`JsValue`) so generic
        // function types (e.g. `UseFormRegister`, `sortBy`, `<T>(x: T) => T`) stay typed `JsFn`
        // handles without emitting spurious unresolved-type warnings or leaking shadowed outer
        // type parameters.
        let subst: BTreeMap<String, TsType> = type_params
            .iter()
            .map(|tp| (tp.name.clone(), TsType::Primitive(TsPrimitive::Unknown)))
            .collect();
        let mut arg_tys = Vec::with_capacity(params.len());
        for p in params {
            if p.kind.is_optional() {
                arg_tys.push(RustType::js_value());
            } else if subst.is_empty() {
                arg_tys.push(self.map_type_ctx(&p.ty, TypePos::FnArg, ctx, sink.as_deref_mut()));
            } else {
                let erased_p = substitute_param(p, &subst);
                arg_tys.push(self.map_type_ctx(
                    &erased_p.ty,
                    TypePos::FnArg,
                    ctx,
                    sink.as_deref_mut(),
                ));
            }
        }
        let ret = if subst.is_empty() {
            self.map_type_ctx(return_type, TypePos::FnReturn, ctx, sink)
        } else {
            let erased_ret = substitute_type(return_type, &subst);
            self.map_type_ctx(&erased_ret, TypePos::FnReturn, ctx, sink)
        };
        RustType::JsFn {
            args: arg_tys,
            ret: Box::new(ret),
        }
    }

    fn is_unique_symbol_sentinel_arm(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        match unwrap_parens(ty) {
            TsType::Primitive(TsPrimitive::UniqueSymbol) => true,
            TsType::TypeQuery(_) => {
                let Some(evaluated) = self.eval_ts_type(ty, scope_id, visited, 8) else {
                    return false;
                };
                self.is_unique_symbol_sentinel_arm(&evaluated, scope_id, visited, depth + 1)
            }
            TsType::Reference(r) => {
                let Some((key_name, LocalTypeDef::TypeAlias(alias))) =
                    self.lookup_interface_or_alias(scope_id, &r.path)
                else {
                    return false;
                };
                let Some(mut guard) = VisitedGuard::enter(visited, key_name) else {
                    return false;
                };
                let subst = build_type_param_subst_lenient(&alias.type_params, &r.type_args);
                let inst = if subst.is_empty() {
                    alias.ty
                } else {
                    substitute_type(&alias.ty, &subst)
                };
                self.is_unique_symbol_sentinel_arm(&inst, scope_id, guard.set_mut(), depth + 1)
            }
            _ => false,
        }
    }

    fn map_union_type(
        &self,
        members: &[TsType],
        pos: TypePos,
        ctx: TypeMapCtx<'_>,
        sink: Option<&mut EmitSink>,
    ) -> RustType {
        let mut flat = Vec::new();
        flatten_union(members, &mut flat);

        let mut has_nullish = false;
        let mut non_null = Vec::new();
        for m in flat {
            match unwrap_parens(m) {
                TsType::Primitive(TsPrimitive::Null | TsPrimitive::Undefined) => {
                    has_nullish = true;
                }
                TsType::Primitive(TsPrimitive::Never) => {}
                other => non_null.push(other),
            }
        }

        if non_null.is_empty() {
            return RustType::js_value();
        }

        // If a union combines a single callable type with one or more `unique symbol` sentinel
        // tokens (e.g. `QueryFunction<T> | typeof skipToken`), preserve the typed `JsFn<...>`
        // callback so option builders accept ergonomic closures via `IntoJsFn` / `IntoOptionalJsFn`.
        if non_null.len() > 1 {
            let non_sentinel: Vec<&TsType> = non_null
                .iter()
                .copied()
                .filter(|arm| {
                    !self.is_unique_symbol_sentinel_arm(arm, ctx.scope_id, &mut BTreeSet::new(), 0)
                })
                .collect();
            if non_sentinel.len() == 1 && non_sentinel.len() < non_null.len() {
                let probed = self.map_type_ctx(non_sentinel[0], pos, ctx, None);
                if matches!(probed, RustType::JsFn { .. }) {
                    let mapped = if sink.is_some() {
                        self.map_type_ctx(non_sentinel[0], pos, ctx, sink)
                    } else {
                        probed
                    };
                    return if has_nullish
                        && matches!(
                            pos,
                            TypePos::Param
                                | TypePos::Return
                                | TypePos::Field
                                | TypePos::GenericArg
                                | TypePos::ReactProp
                        )
                        && !mapped.is_unit()
                    {
                        mapped.option_wrap()
                    } else if has_nullish && matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
                        RustType::js_value()
                    } else {
                        mapped
                    };
                }
            }
        }

        let allow_option = matches!(
            pos,
            TypePos::Param
                | TypePos::Return
                | TypePos::Field
                | TypePos::GenericArg
                | TypePos::ReactProp
        );

        let base = if non_null.len() == 1 {
            self.map_type_ctx(non_null[0], pos, ctx, sink)
        } else if non_null.iter().all(|t| {
            matches!(
                t,
                TsType::Literal(TsLiteral::String(_))
                    | TsType::Primitive(TsPrimitive::String)
                    | TsType::TemplateLiteral
            ) || is_string_branded_intersection(t)
        }) {
            Self::map_primitive_ty(TsPrimitive::String, pos)
        } else if non_null.iter().all(|t| {
            matches!(
                t,
                TsType::Literal(TsLiteral::Number(_)) | TsType::Primitive(TsPrimitive::Number)
            )
        }) {
            RustType::Primitive(RustPrimitive::F64)
        } else if non_null.iter().all(|t| {
            matches!(
                t,
                TsType::Literal(TsLiteral::Boolean(_)) | TsType::Primitive(TsPrimitive::Boolean)
            )
        }) {
            RustType::Primitive(RustPrimitive::Bool)
        } else if pos == TypePos::ReactProp
            && self.options.use_mires_react
            && non_null.iter().all(|t| {
                matches!(
                    t,
                    TsType::Literal(TsLiteral::String(_) | TsLiteral::Number(_))
                        | TsType::Primitive(TsPrimitive::String | TsPrimitive::Number)
                        | TsType::TemplateLiteral
                ) || is_string_branded_intersection(t)
            })
        {
            RustType::Named {
                path: "mires_react::NumOrStr".to_owned(),
                args: Vec::new(),
            }
        } else {
            // If every non-nullish arm lowers to the exact same Rust type (common when merging
            // overloaded component signatures or redundant TS unions like `T | T | undefined`),
            // preserve that concrete type instead of degrading to `JsValue`.
            let first = self.map_type_ctx(non_null[0], pos, ctx, None);
            if non_null[1..]
                .iter()
                .all(|arm| self.map_type_ctx(arm, pos, ctx, None) == first)
            {
                // Probes must not retain discarded arms. Record dependencies and diagnostics
                // for the selected type once, including when --include prunes helpers.
                if sink.is_some() {
                    self.map_type_ctx(non_null[0], pos, ctx, sink)
                } else {
                    first
                }
            } else {
                if let Some(sink) = sink {
                    sink.degraded_types += 1;
                }
                RustType::js_value()
            }
        };

        if has_nullish {
            if allow_option && !base.is_unit() {
                base.option_wrap()
            } else if matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
                RustType::js_value()
            } else {
                base
            }
        } else {
            base
        }
    }

    fn map_type_ref(
        &self,
        type_ref: &TsTypeRef,
        pos: TypePos,
        ctx: TypeMapCtx<'_>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        if let [name] = type_ref.path.as_slice() {
            // Active generic type parameter in scope.
            let sanitized_tp = sanitize_type_ident(name);
            if ctx.type_params.contains(&sanitized_tp) && type_ref.type_args.is_empty() {
                return RustType::GenericParam(sanitized_tp);
            }

            if let Some(builtin) =
                self.map_builtin_single_type_ref(name, type_ref, pos, ctx, sink.as_deref_mut())
            {
                return builtin;
            }

            if let Some(sym) = self.lookup_visible_symbol(ctx.scope_id, name) {
                return self.map_local_symbol_ref(name, sym, type_ref, pos, ctx, sink);
            }

            if self.options.use_mires_react {
                if let Some(react_ty) =
                    self.map_react_type_ref(&type_ref.path, &type_ref.type_args, pos)
                {
                    return react_ty;
                }
            }

            if self.options.use_mires_web {
                if let Some(web_ty) = map_mires_web_type(name) {
                    // `mires_web::Response` is affine (not `Copy` / `HostValue`), so it cannot
                    // appear in `#[js_interface]` builder fields or `JsFn` signatures.
                    if web_ty == "mires_web::Response"
                        && matches!(pos, TypePos::Field | TypePos::FnArg | TypePos::FnReturn)
                    {
                        return RustType::js_value();
                    }
                    return RustType::Named {
                        path: web_ty.to_owned(),
                        args: Vec::new(),
                    };
                }
            }

            return unresolved_reference(type_ref, sink);
        }

        if let Some(qualified) =
            self.map_qualified_symbol_ref(type_ref, pos, ctx, sink.as_deref_mut())
        {
            return qualified;
        }

        if self.options.use_mires_react {
            if let Some(react_ty) =
                self.map_react_type_ref(&type_ref.path, &type_ref.type_args, pos)
            {
                return react_ty;
            }
        }

        unresolved_reference(type_ref, sink)
    }

    fn map_builtin_single_type_ref(
        &self,
        name: &str,
        type_ref: &TsTypeRef,
        pos: TypePos,
        ctx: TypeMapCtx<'_>,
        sink: Option<&mut EmitSink>,
    ) -> Option<RustType> {
        let mapped = match name {
            "Uint8Array" | "Uint8ClampedArray" | "Uint16Array" | "Int32Array" | "Uint32Array"
            | "Float32Array" | "Float64Array" | "ArrayBuffer" | "DataView" => {
                let builtin = match name {
                    "Uint8Array" => MiresBuiltin::JsUint8Array,
                    "Uint8ClampedArray" => MiresBuiltin::JsUint8ClampedArray,
                    "Uint16Array" => MiresBuiltin::JsUint16Array,
                    "Int32Array" => MiresBuiltin::JsInt32Array,
                    "Uint32Array" => MiresBuiltin::JsUint32Array,
                    "Float32Array" => MiresBuiltin::JsFloat32Array,
                    "Float64Array" => MiresBuiltin::JsFloat64Array,
                    "ArrayBuffer" => MiresBuiltin::JsArrayBuffer,
                    "DataView" => MiresBuiltin::JsDataView,
                    _ => unreachable!(),
                };
                if let Some(sink) = sink {
                    sink.used_mires_imports.insert(builtin);
                }
                RustType::Mires(builtin)
            }
            "Array" | "ReadonlyArray" => {
                if matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
                    RustType::JsArray(Box::new(RustType::js_value()))
                } else {
                    let elem = type_ref
                        .type_args
                        .first()
                        .map(|t| self.map_type_ctx(t, TypePos::GenericArg, ctx, sink))
                        .unwrap_or_else(RustType::js_value);
                    RustType::JsArray(Box::new(elem))
                }
            }
            "Promise" | "PromiseLike" => {
                if matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
                    RustType::promise()
                } else {
                    match type_ref.type_args.first().map(unwrap_parens) {
                        None
                        | Some(TsType::Primitive(
                            TsPrimitive::Void
                            | TsPrimitive::Any
                            | TsPrimitive::Unknown
                            | TsPrimitive::Undefined,
                        )) => RustType::promise(),
                        Some(inner) => {
                            let mapped = self.map_type_ctx(inner, TypePos::GenericArg, ctx, sink);
                            RustType::TypedPromise(Box::new(mapped))
                        }
                    }
                }
            }
            "Record" | "Object" | "Partial" | "Pick" | "Omit" => RustType::js_object(),
            "NonNullable" => match type_ref.type_args.first() {
                Some(inner) => {
                    let non_null = strip_nullish(inner);
                    self.map_type_ctx(&non_null, pos, ctx, sink)
                }
                None => RustType::js_value(),
            },
            "Readonly" | "Required" => match type_ref.type_args.first() {
                Some(inner) => self.map_type_ctx(inner, pos, ctx, sink),
                None => RustType::js_object(),
            },
            "String" => Self::map_primitive_ty(TsPrimitive::String, pos),
            "Number" => RustType::Primitive(RustPrimitive::F64),
            "Boolean" => RustType::Primitive(RustPrimitive::Bool),
            "BigInt" => RustType::Primitive(RustPrimitive::I64),
            "Function"
            | "Date"
            | "RegExp"
            | "Error"
            | "TypeError"
            | "RangeError"
            | "SyntaxError"
            | "ReferenceError"
            | "URIError"
            | "EvalError"
            | "AggregateError"
            | "DOMException"
            | "Blob"
            | "File"
            | "FileList"
            | "FormData"
            | "URL"
            | "URLSearchParams"
            | "AbortSignal"
            | "AbortController"
            | "Request"
            | "ReadableStream"
            | "WritableStream"
            | "TransformStream"
            | "EventTarget"
            | "MutationObserver"
            | "ResizeObserver"
            | "IntersectionObserver"
            | "Performance"
            | "Crypto"
            | "SubtleCrypto"
            | "Worker"
            | "MessagePort"
            | "WebSocket"
            | "BroadcastChannel"
            | "BufferSource"
            | "Transferable"
            | "BodyInit"
            | "HeadersInit"
            | "RequestInit"
            | "ResponseInit"
            | "Map"
            | "ReadonlyMap"
            | "Set"
            | "ReadonlySet"
            | "WeakMap"
            | "WeakSet"
            | "SharedArrayBuffer"
            | "ArrayBufferView"
            | "Int8Array"
            | "Int16Array"
            | "BigInt64Array"
            | "BigUint64Array"
            | "Iterable"
            | "IterableIterator"
            | "Iterator"
            | "AsyncIterable"
            | "AsyncIterator"
            | "Generator"
            | "AsyncGenerator"
            | "Symbol"
            | "PropertyKey"
            | "ThisParameterType"
            | "OmitThisParameter"
            | "Parameters"
            | "ConstructorParameters"
            | "InstanceType"
            | "Awaited"
            | "Uppercase"
            | "Lowercase"
            | "Capitalize"
            | "Uncapitalize" => RustType::js_value(),
            "ReturnType" | "Exclude" | "Extract" => {
                if let Some(evaluated) = self.eval_ts_type(
                    &TsType::Reference(type_ref.clone()),
                    ctx.scope_id,
                    &mut BTreeSet::new(),
                    20,
                ) {
                    self.map_type_ctx(&evaluated, pos, ctx, sink)
                } else {
                    RustType::js_value()
                }
            }
            _ => return None,
        };
        Some(mapped)
    }

    fn owner_scope_for_local_symbol(&self, scope_id: ScopeId<'_>, name: &str) -> Option<String> {
        for anc in scope_id.ancestor_namespaces() {
            if self
                .ns_symbols
                .contains_key(&(anc.to_owned(), name.to_owned()))
            {
                return Some(anc.to_owned());
            }
        }
        None
    }

    fn instantiate_inline_alias(
        &self,
        site: InlineAliasSite<'_>,
        template: &InlineAliasTemplate,
        ctx: TypeMapCtx<'_>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        if template.params.is_empty() {
            return template.rhs.clone();
        }
        let alias_defaults: Option<&[TsTypeParam]> = match site.owner_scope {
            Some(ns) => self
                .ns_aliases
                .get(&(ns.to_owned(), site.ts_name.to_owned()))
                .map(|a| a.type_params.as_slice())
                .or_else(|| {
                    self.ns_interfaces
                        .get(&(ns.to_owned(), site.ts_name.to_owned()))
                        .map(|i| i.type_params.as_slice())
                }),
            None => self
                .local_aliases
                .get(site.ts_name)
                .map(|a| a.type_params.as_slice())
                .or_else(|| {
                    self.local_interfaces
                        .get(site.ts_name)
                        .map(|i| i.type_params.as_slice())
                }),
        };
        let arg_pos = if template.rhs.is_option() && site.pos == TypePos::ReactProp {
            TypePos::ReactProp
        } else {
            TypePos::GenericArg
        };
        let mut subst = BTreeMap::new();
        for &(orig_idx, ref param_name) in &template.params {
            let mapped_arg = if let Some(arg) = site.raw_args.get(orig_idx) {
                self.map_type_ctx(arg, arg_pos, ctx, sink.as_deref_mut())
            } else if let Some(def_ty) = alias_defaults
                .and_then(|tps| tps.get(orig_idx))
                .and_then(|tp| tp.default.as_ref())
            {
                self.map_type_ctx(def_ty, arg_pos, ctx, sink.as_deref_mut())
            } else {
                RustType::js_value()
            };
            subst.insert(param_name.clone(), mapped_arg);
        }
        template.rhs.substitute_params(&subst)
    }

    fn try_inline_alias_for_field(
        &self,
        site: InlineAliasSite<'_>,
        shape: &SymbolShape,
        ctx: TypeMapCtx<'_>,
        sink: Option<&mut EmitSink>,
    ) -> Option<RustType> {
        if !matches!(site.pos, TypePos::Field | TypePos::ReactProp) {
            return None;
        }
        match shape.alias_target()? {
            TypeAliasTarget::InlineTemplate(template) => {
                Some(self.instantiate_inline_alias(site, template, ctx, sink))
            }
            TypeAliasTarget::JsValue => Some(RustType::js_value()),
            TypeAliasTarget::Other | TypeAliasTarget::JsObject => None,
        }
    }

    fn map_string_union_sym_ref(
        rust_path: String,
        owner_scope: Option<String>,
        ts_name: &str,
        is_nullable: bool,
        pos: TypePos,
        sink: Option<&mut EmitSink>,
    ) -> RustType {
        if pos == TypePos::ReactProp {
            if let Some(sink) = sink {
                sink.referenced_types
                    .insert((owner_scope, ts_name.to_owned()));
            }
            let base = RustType::Named {
                path: rust_path,
                args: Vec::new(),
            };
            if is_nullable {
                base.option_wrap()
            } else {
                base
            }
        } else {
            Self::map_string_union_enum_ref(is_nullable, pos)
        }
    }

    fn map_local_symbol_ref(
        &self,
        name: &str,
        sym: &SymbolEntry,
        type_ref: &TsTypeRef,
        pos: TypePos,
        ctx: TypeMapCtx<'_>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        if matches!(sym.shape, SymbolShape::Namespace) {
            if let Some(sink) = sink {
                sink.degraded_types += 1;
                sink.warnings.push(format!(
                    "namespace `{}` used in type position degraded to `JsObject`",
                    type_ref.path.join(".")
                ));
            }
            return RustType::js_object();
        }
        let owner_scope = self.owner_scope_for_local_symbol(ctx.scope_id, name);
        if let Some(is_nullable) = sym.shape.string_union_nullable() {
            return Self::map_string_union_sym_ref(
                sym.rust_name.clone(),
                owner_scope,
                name,
                is_nullable,
                pos,
                sink,
            );
        }
        if pos == TypePos::ReactProp {
            if let Some(mapped) =
                self.try_map_react_prop_alias(name, type_ref, ctx, sink.as_deref_mut())
            {
                return mapped;
            }
        }
        // Inside `impl Foo<T>`, a self-reference matching `Foo` (with matching arity or
        // empty type args when non-generic) maps ergonomically to `Self`.
        if ctx.self_name == Some(sym.rust_name.as_str())
            && sym.shape.has_no_kept_params()
            && type_ref.type_args.is_empty()
        {
            return RustType::SelfTy;
        }
        if matches!(pos, TypePos::Field | TypePos::ReactProp)
            && matches!(sym.shape.alias_target(), Some(TypeAliasTarget::JsValue))
        {
            return RustType::js_value();
        }
        if let Some(sink) = sink.as_deref_mut() {
            sink.referenced_types
                .insert((owner_scope.clone(), name.to_owned()));
        }
        if let Some(inlined) = self.try_inline_alias_for_field(
            InlineAliasSite {
                owner_scope: owner_scope.as_deref(),
                ts_name: name,
                raw_args: &type_ref.type_args,
                pos,
            },
            &sym.shape,
            ctx,
            sink.as_deref_mut(),
        ) {
            return inlined;
        }
        self.build_symbol_ref(
            &sym.rust_name,
            owner_scope.as_deref(),
            name,
            &sym.shape,
            &type_ref.type_args,
            ctx,
            sink,
        )
    }

    fn map_qualified_symbol_ref(
        &self,
        type_ref: &TsTypeRef,
        pos: TypePos,
        ctx: TypeMapCtx<'_>,
        mut sink: Option<&mut EmitSink>,
    ) -> Option<RustType> {
        let (ns_key, item_key, sym) =
            self.resolve_qualified_symbol(ctx.scope_id, &type_ref.path)?;
        if matches!(sym.shape, SymbolShape::Namespace) {
            if let Some(sink) = sink {
                sink.degraded_types += 1;
                sink.warnings.push(format!(
                    "namespace `{}` used in type position degraded to `JsObject`",
                    type_ref.path.join(".")
                ));
            }
            return Some(RustType::js_object());
        }
        let qualified = self.qualify_ns_item(ctx.scope_id, &ns_key, &sym.rust_name);
        if let Some(is_nullable) = sym.shape.string_union_nullable() {
            return Some(Self::map_string_union_sym_ref(
                qualified,
                Some(ns_key),
                &item_key,
                is_nullable,
                pos,
                sink,
            ));
        }
        if matches!(pos, TypePos::Field | TypePos::ReactProp)
            && matches!(sym.shape.alias_target(), Some(TypeAliasTarget::JsValue))
        {
            return Some(RustType::js_value());
        }
        if let Some(sink) = sink.as_deref_mut() {
            sink.referenced_types
                .insert((Some(ns_key.clone()), item_key.clone()));
        }
        if let Some(inlined) = self.try_inline_alias_for_field(
            InlineAliasSite {
                owner_scope: Some(&ns_key),
                ts_name: &item_key,
                raw_args: &type_ref.type_args,
                pos,
            },
            &sym.shape,
            ctx,
            sink.as_deref_mut(),
        ) {
            return Some(inlined);
        }
        Some(self.build_symbol_ref(
            &qualified,
            Some(&ns_key),
            &item_key,
            &sym.shape,
            &type_ref.type_args,
            ctx,
            sink,
        ))
    }

    pub(super) fn map_react_type_ref(
        &self,
        path: &[String],
        type_args: &[TsType],
        pos: TypePos,
    ) -> Option<RustType> {
        // A React state setter accepts either a value or an updater function.
        let react_type = |path: &[String], name: &str| match path {
            [leaf] => leaf == name,
            [ns, leaf] => leaf == name && is_react_namespace_ident(ns, &self.react_namespaces),
            _ => false,
        };
        if react_type(path, "Dispatch")
            && matches!(type_args, [TsType::Reference(action)] if react_type(&action.path, "SetStateAction"))
        {
            return Some(RustType::JsFn {
                args: vec![RustType::js_value()],
                ret: Box::new(RustType::Unit),
            });
        }
        if let Some(event_ty) = map_mires_react_event_handler(path, &self.react_namespaces) {
            let ev = RustType::Named {
                path: event_ty.to_owned(),
                args: Vec::new(),
            };
            return Some(if pos == TypePos::ReactProp {
                RustType::Named {
                    path: "mires_react::Callback".to_owned(),
                    args: vec![ev],
                }
            } else {
                RustType::JsFn {
                    args: vec![ev],
                    ret: Box::new(RustType::Unit),
                }
            });
        }
        let dom_events = if pos == TypePos::ReactProp || !self.options.use_mires_web {
            DomEventPolicy::AllowUnqualified
        } else {
            DomEventPolicy::ReactQualifiedOnly
        };
        map_mires_react_type(path, dom_events, &self.react_namespaces).map(|react_path| {
            let mut args = Vec::new();
            if react_path == "mires_react::NodeRef" && self.options.use_mires_web {
                if let Some(TsType::Reference(arg_ref)) = type_args.first().map(unwrap_parens) {
                    if arg_ref.path.len() == 1 {
                        if let Some(web_ty) = map_mires_web_type(&arg_ref.path[0]) {
                            args.push(RustType::Named {
                                path: web_ty.to_owned(),
                                args: Vec::new(),
                            });
                        }
                    }
                }
            }
            RustType::Named {
                path: react_path.to_owned(),
                args,
            }
        })
    }

    fn try_map_react_callback(
        &self,
        params: &[TsParam],
        return_type: &TsType,
        ctx: TypeMapCtx<'_>,
        sink: Option<&mut EmitSink>,
    ) -> Option<RustType> {
        // Only void/undefined/any-returning 0-or-1-arg functions map to `mires_react::Callback<T>`.
        // Value-returning selectors (`(s: T) => U` where `U` defaults to `unknown`) and render
        // props (`(item: T) => ReactNode`) remain `JsFn<...>`.
        let is_void_like = matches!(
            unwrap_parens(return_type),
            TsType::Primitive(TsPrimitive::Void | TsPrimitive::Undefined | TsPrimitive::Any)
        );
        if !is_void_like || params.len() > 1 || params.iter().any(|p| p.kind.is_rest()) {
            return None;
        }
        let payload = match params {
            [] => RustType::Unit,
            [p] => {
                let mapped = self
                    .map_type_ctx(&p.ty, TypePos::ReactProp, ctx, sink)
                    .non_unit_or_js_value();
                if p.kind.is_optional() {
                    mapped.option_wrap()
                } else {
                    mapped
                }
            }
            _ => unreachable!("checked params.len() <= 1"),
        };
        Some(RustType::Named {
            path: "mires_react::Callback".to_owned(),
            args: vec![payload],
        })
    }

    fn try_map_react_prop_alias(
        &self,
        name: &str,
        type_ref: &TsTypeRef,
        ctx: TypeMapCtx<'_>,
        sink: Option<&mut EmitSink>,
    ) -> Option<RustType> {
        if let Some(cb_ty) = self.try_inline_react_callback_alias(name, ctx, &type_ref.type_args) {
            return Some(cb_ty);
        }
        if !type_ref.type_args.is_empty() {
            let evaluated = self.eval_ts_type(
                &TsType::Reference(type_ref.clone()),
                ctx.scope_id,
                &mut BTreeSet::new(),
                20,
            )?;
            let mapped = self.map_type_ctx(&evaluated, TypePos::ReactProp, ctx, sink);
            if mapped != RustType::js_value() {
                return Some(mapped);
            }
        }
        None
    }

    fn try_inline_react_callback_alias(
        &self,
        name: &str,
        ctx: TypeMapCtx<'_>,
        type_args: &[TsType],
    ) -> Option<RustType> {
        let (_, LocalTypeDef::TypeAlias(alias)) =
            self.lookup_interface_or_alias(ctx.scope_id, &[name.to_owned()])?
        else {
            return None;
        };
        if self
            .cyclic_aliases
            .contains(&(ctx.scope_id.to_owned_key(), alias.name.clone()))
        {
            return None;
        }
        let instantiated = instantiate_type_alias(&alias, type_args)?;
        let unwrapped = unwrap_parens(&instantiated);
        let empty = BTreeSet::new();
        let cb_ctx = TypeMapCtx {
            scope_id: ctx.scope_id,
            type_params: &empty,
            self_name: None,
            depth: ctx.depth,
        };
        match unwrapped {
            TsType::Function {
                params,
                return_type,
                ..
            } => self.try_map_react_callback(params, return_type, cb_ctx, None),
            TsType::Reference(r)
                if map_mires_react_event_handler(&r.path, &self.react_namespaces).is_some() =>
            {
                self.map_react_type_ref(&r.path, &r.type_args, TypePos::ReactProp)
            }
            _ => None,
        }
    }

    /// Resolves a parameter type that directly references a named string-literal union enum
    /// (`Mode` or `Mode | null | undefined`) into a [`StringUnionEnumParam`].
    pub(super) fn lookup_string_union_enum_param(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
    ) -> Option<StringUnionEnumParam> {
        let (target_ty, union_nullish) = match unwrap_parens(ty) {
            TsType::Union(members) => {
                let mut flat = Vec::new();
                flatten_union(members, &mut flat);
                let mut nullish = false;
                let mut non_null = Vec::new();
                for m in flat {
                    match unwrap_parens(m) {
                        TsType::Primitive(TsPrimitive::Null | TsPrimitive::Undefined) => {
                            nullish = true;
                        }
                        other => non_null.push(other),
                    }
                }
                if non_null.len() != 1 {
                    return None;
                }
                (non_null[0], nullish)
            }
            other => (other, false),
        };
        let TsType::Reference(r) = unwrap_parens(target_ty) else {
            return None;
        };
        if !r.type_args.is_empty() {
            return None;
        }
        if r.path.len() == 1 {
            let name = &r.path[0];
            let sym = self.lookup_visible_symbol(scope_id, name)?;
            let sym_null = sym.shape.string_union_nullable()?;
            let owner_scope = self.owner_scope_for_local_symbol(scope_id, name);
            return Some(StringUnionEnumParam {
                rust_path: sym.rust_name.clone(),
                owner_scope,
                ts_name: name.clone(),
                is_nullable: sym_null || union_nullish,
            });
        }
        if let Some((ns_key, item_key, sym)) = self.resolve_qualified_symbol(scope_id, &r.path) {
            if let Some(sym_null) = sym.shape.string_union_nullable() {
                let qualified = self.qualify_ns_item(scope_id, &ns_key, &sym.rust_name);
                return Some(StringUnionEnumParam {
                    rust_path: qualified,
                    owner_scope: Some(ns_key),
                    ts_name: item_key,
                    is_nullable: sym_null || union_nullish,
                });
            }
        }
        None
    }

    pub(super) fn map_string_union_enum_ref(is_nullable: bool, pos: TypePos) -> RustType {
        // String-literal union enums implement `ToJs`/`FromJs` (for Rust & `#[js_export]`),
        // whereas raw `js_bindings!` and `#[js_interface]` cross the JS boundary as host strings.
        let base = Self::map_primitive_ty(TsPrimitive::String, pos);
        if is_nullable {
            if matches!(
                pos,
                TypePos::Param
                    | TypePos::Return
                    | TypePos::Field
                    | TypePos::GenericArg
                    | TypePos::ReactProp
            ) {
                base.option_wrap()
            } else {
                RustType::js_value()
            }
        } else {
            base
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "resolves omitted defaulted generic args against the target symbol's declaration"
    )]
    fn build_symbol_ref(
        &self,
        rust_path: &str,
        owner_scope: Option<&str>,
        ts_name: &str,
        shape: &SymbolShape,
        raw_args: &[TsType],
        ctx: TypeMapCtx<'_>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        let kept = shape.kept_param_indices();
        if kept.is_empty() {
            return RustType::Named {
                path: rust_path.to_owned(),
                args: Vec::new(),
            };
        }
        let target_params = self.lookup_decl_type_params(owner_scope, ts_name);
        let default_subst: Option<BTreeMap<String, TsType>> = target_params.and_then(|tps| {
            let needs_default = kept.iter().any(|&idx| {
                idx >= raw_args.len() && tps.get(idx).and_then(|tp| tp.default.as_ref()).is_some()
            });
            needs_default.then(|| build_type_param_subst_lenient(tps, raw_args))
        });

        let mut args = Vec::with_capacity(kept.len());
        for &idx in kept {
            let mapped = if let Some(arg) = raw_args.get(idx) {
                self.map_type_ctx(arg, TypePos::GenericArg, ctx, sink.as_deref_mut())
            } else if let Some((tps, subst)) = target_params.zip(default_subst.as_ref()) {
                if let Some(tp) = tps.get(idx) {
                    if tp.default.is_some() {
                        if let Some(resolved_def) = subst.get(&tp.name) {
                            // Guard against direct self-referential defaults like `SelfNode<T = SelfNode>`.
                            let is_self_ref = matches!(
                                unwrap_parens(resolved_def),
                                TsType::Reference(r) if r.path.last().map(String::as_str) == Some(ts_name)
                            );
                            if is_self_ref {
                                RustType::js_value()
                            } else if let Some(next_ctx) = ctx.deeper() {
                                let def_ctx = TypeMapCtx {
                                    scope_id: match owner_scope {
                                        Some(ns) => ScopeId::Namespace(ns),
                                        None => ScopeId::Root,
                                    },
                                    ..next_ctx
                                };
                                let raw_mapped = self.map_type_ctx(
                                    resolved_def,
                                    TypePos::GenericArg,
                                    def_ctx,
                                    sink.as_deref_mut(),
                                );
                                self.rebase_rust_type_scope(
                                    raw_mapped,
                                    def_ctx.scope_id,
                                    ctx.scope_id,
                                )
                            } else {
                                RustType::js_value()
                            }
                        } else {
                            RustType::js_value()
                        }
                    } else {
                        RustType::js_value()
                    }
                } else {
                    RustType::js_value()
                }
            } else {
                RustType::js_value()
            };
            args.push(mapped);
        }
        RustType::Named {
            path: rust_path.to_owned(),
            args,
        }
    }

    /// Extracts `Promise<T>` / `PromiseLike<T>` heritage from an interface's `extends` list so
    /// the emitter can keep it awaitable (`IntoFuture` + `TypedPromise<T>`) and `.then`-able.
    pub(super) fn extract_promise_extends(
        &self,
        refs: &[TsTypeRef],
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        sink: Option<&mut EmitSink>,
    ) -> Option<PromiseExtendsInfo> {
        let ctx = TypeMapCtx::new(scope_id, type_params, None);
        for type_ref in refs {
            let [name] = type_ref.path.as_slice() else {
                continue;
            };
            if name != "Promise" && name != "PromiseLike" {
                continue;
            }
            if self.lookup_visible_symbol(scope_id, name).is_some() {
                continue;
            }
            let is_full_promise = name == "Promise";
            let (raw_inner, rust_inner) = match type_ref.type_args.first().map(unwrap_parens) {
                None => (TsType::Primitive(TsPrimitive::Any), RustType::js_value()),
                Some(TsType::Primitive(TsPrimitive::Void | TsPrimitive::Undefined)) => {
                    (TsType::Primitive(TsPrimitive::Void), RustType::Unit)
                }
                Some(TsType::Primitive(TsPrimitive::Any | TsPrimitive::Unknown)) => {
                    (TsType::Primitive(TsPrimitive::Any), RustType::js_value())
                }
                Some(inner) => {
                    let mapped = self.map_type_ctx(inner, TypePos::GenericArg, ctx, sink);
                    if mapped.is_option() {
                        (TsType::Primitive(TsPrimitive::Any), RustType::js_value())
                    } else {
                        (inner.clone(), mapped)
                    }
                }
            };
            return Some(PromiseExtendsInfo {
                is_full_promise,
                raw_inner,
                rust_inner,
            });
        }
        None
    }

    /// Resolves `extends` type references into structured [`RustType`] values (shared by
    /// whole-graph phantom generic pruning and rendered `#[js_interface(extends = ...)]` emission).
    pub(super) fn resolve_extends_rust_types(
        &self,
        refs: &[TsTypeRef],
        scope_id: ScopeId<'_>,
        self_rust_name: &str,
        type_params: &BTreeSet<String>,
        mut sink: Option<&mut EmitSink>,
    ) -> Vec<RustType> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        let ctx = TypeMapCtx::new(scope_id, type_params, None);

        for type_ref in refs {
            let mut visited = BTreeSet::new();
            if let Some(ty) = self.resolve_one_extends_rust_type(
                type_ref,
                scope_id,
                scope_id,
                self_rust_name,
                ctx,
                sink.as_deref_mut(),
                &mut visited,
            ) {
                let rendered = self.render_type(scope_id, &ty);
                if seen.insert(rendered) {
                    out.push(ty);
                }
            }
        }
        out
    }

    /// Resolves `extends` type references to valid Rust host-handle paths (`Class`, `Interface`,
    /// object `TypeAlias`, `JsObject`, `mires_react::Style`, or `mires_web::*`). Supports
    /// arbitrary multi-segment namespace paths (`a.b.C`), resolves type aliases pointing to
    /// `JsObject` directly to `JsObject` (avoiding duplicate `From<T> for JsObject`), and skips
    /// self-extension, duplicates, and unresolved types.
    pub(super) fn resolve_extends(
        &self,
        refs: &[TsTypeRef],
        scope_id: ScopeId<'_>,
        self_rust_name: &str,
        type_params: &BTreeSet<String>,
        sink: Option<&mut EmitSink>,
    ) -> Vec<String> {
        self.resolve_extends_rust_types(refs, scope_id, self_rust_name, type_params, sink)
            .into_iter()
            .map(|ty| self.render_type(scope_id, &ty))
            .collect()
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "separates lookup scope from caller emission scope when chasing cross-namespace aliases"
    )]
    fn resolve_one_extends_rust_type(
        &self,
        type_ref: &TsTypeRef,
        lookup_scope: ScopeId<'_>,
        caller_scope: ScopeId<'_>,
        self_rust_name: &str,
        ctx: TypeMapCtx<'_>,
        mut sink: Option<&mut EmitSink>,
        visited: &mut BTreeSet<String>,
    ) -> Option<RustType> {
        if let [name] = type_ref.path.as_slice() {
            if let Some((owner_scope, sym)) =
                self.lookup_visible_symbol_with_scope(lookup_scope, name)
            {
                if sym.shape.is_extendable() {
                    let rendered_path = match owner_scope.as_deref() {
                        Some(ns) if caller_scope.as_option() != Some(ns) => {
                            self.qualify_ns_item(caller_scope, ns, &sym.rust_name)
                        }
                        _ => sym.rust_name.clone(),
                    };
                    if rendered_path == self_rust_name {
                        return None;
                    }
                    if let Some(sink) = sink.as_deref_mut() {
                        sink.referenced_types
                            .insert((owner_scope.clone(), name.clone()));
                    }
                    let ty = self.build_symbol_ref(
                        &rendered_path,
                        owner_scope.as_deref(),
                        name,
                        &sym.shape,
                        &type_ref.type_args,
                        ctx,
                        sink,
                    );
                    return Some(ty);
                }
                if let Some(target) = sym.shape.alias_target() {
                    return self.resolve_extends_type_alias(
                        owner_scope.as_deref(),
                        name,
                        target,
                        &type_ref.type_args,
                        caller_scope,
                        self_rust_name,
                        ctx,
                        sink,
                        visited,
                    );
                }
                return None;
            }
            if name == "JsObject" {
                return Some(RustType::js_object());
            }
            if self.options.use_mires_react
                && map_mires_react_type(
                    &type_ref.path,
                    DomEventPolicy::ReactQualifiedOnly,
                    &self.react_namespaces,
                ) == Some("mires_react::Style")
            {
                return Some(RustType::Named {
                    path: "mires_react::Style".to_owned(),
                    args: Vec::new(),
                });
            }
            if self.options.use_mires_web {
                // `mires_web::Response` is affine and has no `from_value_unchecked`, so it
                // cannot appear in `#[js_interface(extends = ...)]` or `#[js(extends = ...)]`.
                return map_mires_web_type(name)
                    .filter(|p| *p != "mires_web::Response")
                    .map(|p| RustType::Named {
                        path: p.to_owned(),
                        args: Vec::new(),
                    });
            }
            return None;
        }

        if let Some((ns_key, item_key, sym)) =
            self.resolve_qualified_symbol(lookup_scope, &type_ref.path)
        {
            let qualified = self.qualify_ns_item(caller_scope, &ns_key, &sym.rust_name);
            if qualified == self_rust_name {
                return None;
            }
            if sym.shape.is_extendable() {
                if let Some(sink) = sink.as_deref_mut() {
                    sink.referenced_types
                        .insert((Some(ns_key.clone()), item_key.clone()));
                }
                let ty = self.build_symbol_ref(
                    &qualified,
                    Some(&ns_key),
                    &item_key,
                    &sym.shape,
                    &type_ref.type_args,
                    ctx,
                    sink,
                );
                return Some(ty);
            }
            if let Some(target) = sym.shape.alias_target() {
                return self.resolve_extends_type_alias(
                    Some(&ns_key),
                    &item_key,
                    target,
                    &type_ref.type_args,
                    caller_scope,
                    self_rust_name,
                    ctx,
                    sink,
                    visited,
                );
            }
            return None;
        }

        if self.options.use_mires_react
            && map_mires_react_type(
                &type_ref.path,
                DomEventPolicy::ReactQualifiedOnly,
                &self.react_namespaces,
            ) == Some("mires_react::Style")
        {
            return Some(RustType::Named {
                path: "mires_react::Style".to_owned(),
                args: Vec::new(),
            });
        }
        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "recursive helper for resolving type aliases in `extends` clauses"
    )]
    fn resolve_extends_type_alias(
        &self,
        owner_scope: Option<&str>,
        ts_name: &str,
        target: &TypeAliasTarget,
        type_args: &[TsType],
        caller_scope: ScopeId<'_>,
        self_rust_name: &str,
        ctx: TypeMapCtx<'_>,
        sink: Option<&mut EmitSink>,
        visited: &mut BTreeSet<String>,
    ) -> Option<RustType> {
        match target {
            TypeAliasTarget::JsObject => Some(RustType::js_object()),
            TypeAliasTarget::JsValue | TypeAliasTarget::InlineTemplate(_) => None,
            TypeAliasTarget::Other => {
                let alias_key = match owner_scope {
                    Some(ns) => format!("{ns}.{ts_name}"),
                    None => ts_name.to_owned(),
                };
                let mut guard = VisitedGuard::enter(visited, alias_key)?;
                let alias = match owner_scope {
                    Some(ns) => self.ns_aliases.get(&(ns.to_owned(), ts_name.to_owned()))?,
                    None => self.local_aliases.get(ts_name)?,
                };
                let instantiated = instantiate_type_alias(alias, type_args)?;
                let TsType::Reference(inner_ref) = unwrap_parens(&instantiated) else {
                    return None;
                };
                let alias_scope = match owner_scope {
                    Some(ns) => ScopeId::Namespace(ns),
                    None => ScopeId::Root,
                };
                self.resolve_one_extends_rust_type(
                    inner_ref,
                    alias_scope,
                    caller_scope,
                    self_rust_name,
                    ctx,
                    sink,
                    guard.set_mut(),
                )
            }
        }
    }

    // ========================================================================
    // Local Utility Type Expansion (`Partial`, `Required`, `Readonly`, `Pick`, `Omit`)
    // ========================================================================

    /// Expands a named type alias using local TS utility types (`Partial<I>`, `Required<I>`,
    /// `Readonly<I>`, `Pick<I, K>`, `Omit<I, K>`, including compositions and intersections like
    /// `Omit<I, 'a'> & { extra: number }`) into a concrete `TsInterface` when resolvable.
    pub(super) fn expand_utility_alias(
        &self,
        alias: &TsTypeAlias,
        scope_id: ScopeId<'_>,
    ) -> Option<TsInterface> {
        let mut visited = BTreeSet::new();
        visited.insert(alias.name.clone());
        if let TsType::Intersection(parts) = unwrap_parens(&alias.ty) {
            let mut promise_refs: Vec<TsTypeRef> = Vec::new();
            let mut other_parts: Vec<TsType> = Vec::new();
            for part in parts {
                if let TsType::Reference(r) = unwrap_parens(part) {
                    if let [name] = r.path.as_slice() {
                        if (name == "Promise" || name == "PromiseLike")
                            && self.lookup_visible_symbol(scope_id, name).is_none()
                        {
                            promise_refs.push(r.clone());
                            continue;
                        }
                    }
                }
                other_parts.push(part.clone());
            }
            if !promise_refs.is_empty() && !other_parts.is_empty() {
                let members = if other_parts.len() == 1 {
                    let single = &other_parts[0];
                    if !self.is_plain_extendable_part(single, scope_id) {
                        self.expand_utility_type_members(single, scope_id, &mut visited)?
                    } else {
                        return None;
                    }
                } else {
                    self.expand_intersection_members(&other_parts, scope_id, &mut visited)?
                };
                return Some(TsInterface {
                    doc: alias.doc.clone(),
                    name: alias.name.clone(),
                    export: alias.export.clone(),
                    type_params: alias.type_params.clone(),
                    extends: promise_refs,
                    members,
                });
            }
        }
        let members = self.expand_utility_type_members(&alias.ty, scope_id, &mut visited)?;
        Some(TsInterface {
            doc: alias.doc.clone(),
            name: alias.name.clone(),
            export: alias.export.clone(),
            type_params: alias.type_params.clone(),
            extends: Vec::new(),
            members,
        })
    }

    pub(super) fn expand_utility_type_members(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> Option<Vec<TsInterfaceMember>> {
        match unwrap_parens(ty) {
            TsType::Reference(r) if r.path.len() == 1 => {
                self.expand_utility_ref_members(&r.path[0], &r.type_args, scope_id, visited)
            }
            TsType::Intersection(parts) => {
                self.expand_intersection_members(parts, scope_id, visited)
            }
            TsType::Union(arms) => self.expand_union_object_members(arms, scope_id, visited),
            TsType::Mapped { .. } => {
                let evaluated = self.eval_ts_type(ty, scope_id, visited, 16)?;
                if let TsType::Object(members) = unwrap_parens(&evaluated) {
                    (!members.is_empty()).then(|| members.clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn expand_utility_ref_members(
        &self,
        name: &str,
        type_args: &[TsType],
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> Option<Vec<TsInterfaceMember>> {
        match name {
            "Partial" => {
                let target = type_args.first()?;
                let mut members = self.resolve_interface_members(target, scope_id, visited)?;
                for m in &mut members {
                    match m {
                        TsInterfaceMember::Property { optional, .. }
                        | TsInterfaceMember::Method { optional, .. } => {
                            *optional = true;
                        }
                        _ => {}
                    }
                }
                Some(members)
            }
            "Required" => {
                let target = type_args.first()?;
                let mut members = self.resolve_interface_members(target, scope_id, visited)?;
                for m in &mut members {
                    match m {
                        TsInterfaceMember::Property { optional, ty, .. } => {
                            *optional = false;
                            *ty = strip_undefined(ty);
                        }
                        TsInterfaceMember::Method { optional, .. } => {
                            *optional = false;
                        }
                        _ => {}
                    }
                }
                Some(members)
            }
            "Readonly" => {
                let target = type_args.first()?;
                let mut members = self.resolve_interface_members(target, scope_id, visited)?;
                for m in &mut members {
                    match m {
                        TsInterfaceMember::Property { readonly, .. }
                        | TsInterfaceMember::IndexSignature { readonly, .. } => {
                            *readonly = true;
                        }
                        TsInterfaceMember::Method {
                            doc,
                            name,
                            type_params,
                            params,
                            return_type,
                            optional: true,
                        } => {
                            *m = TsInterfaceMember::Property {
                                doc: doc.clone(),
                                name: name.clone(),
                                ty: TsType::Function {
                                    type_params: type_params.clone(),
                                    params: params.clone(),
                                    return_type: Box::new(
                                        return_type
                                            .clone()
                                            .unwrap_or(TsType::Primitive(TsPrimitive::Void)),
                                    ),
                                },
                                optional: true,
                                readonly: true,
                            };
                        }
                        _ => {}
                    }
                }
                Some(members)
            }
            "Pick" => {
                let target = type_args.first()?;
                let key_ty = type_args.get(1)?;
                let keys =
                    self.extract_string_literal_keys(key_ty, scope_id, &mut BTreeSet::new())?;
                let members = self.resolve_interface_members(target, scope_id, visited)?;
                let filtered = members
                    .into_iter()
                    .filter(|m| match m {
                        TsInterfaceMember::Property { name, .. }
                        | TsInterfaceMember::Method { name, .. } => keys.contains(name),
                        _ => false,
                    })
                    .collect();
                Some(filtered)
            }
            "Omit" | "DistributiveOmit" => {
                let target = type_args.first()?;
                let key_ty = type_args.get(1)?;
                let keys =
                    self.extract_string_literal_keys(key_ty, scope_id, &mut BTreeSet::new())?;
                let members = self.resolve_interface_members(target, scope_id, visited)?;
                let filtered = members
                    .into_iter()
                    .filter(|m| match m {
                        TsInterfaceMember::Property { name, .. }
                        | TsInterfaceMember::Method { name, .. } => !keys.contains(name),
                        TsInterfaceMember::IndexSignature { .. } => true,
                        _ => false,
                    })
                    .collect();
                Some(filtered)
            }
            _ => None,
        }
    }

    fn expand_intersection_members(
        &self,
        parts: &[TsType],
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> Option<Vec<TsInterfaceMember>> {
        // Trigger utility/flattened intersection expansion when at least one branch is not a
        // plain object literal or directly extendable local interface/object alias (e.g.
        // `OmitKeyof<Base, 'x'> & { extra: bool }`, `Base & Partial<Extra>`, or `A & B`
        // pure reference intersections).
        let has_object = parts
            .iter()
            .any(|p| matches!(unwrap_parens(p), TsType::Object(_)));
        let has_non_extendable = parts
            .iter()
            .any(|p| !self.is_plain_extendable_part(p, scope_id));
        if has_object && !has_non_extendable {
            return None;
        }
        let mut combined = Vec::new();
        let mut seen_idx: BTreeMap<String, usize> = BTreeMap::new();
        for part in parts {
            let part_members = self.resolve_interface_members(part, scope_id, visited)?;
            for m in part_members {
                insert_or_override_member(&mut combined, &mut seen_idx, m);
            }
        }
        (!combined.is_empty()).then_some(combined)
    }

    fn expand_union_object_members(
        &self,
        arms: &[TsType],
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> Option<Vec<TsInterfaceMember>> {
        // Expand discriminated/tagged unions of object/interface types (e.g. TanStack
        // `UseQueryResult = SuccessResult | ErrorResult`) into a single flattened interface
        // instead of degrading the entire union alias to `JsValue`.
        let mut flat = Vec::new();
        flatten_union(arms, &mut flat);
        let mut resolved_arms: Vec<Vec<TsInterfaceMember>> = Vec::new();
        for arm in flat {
            if matches!(
                unwrap_parens(arm),
                TsType::Primitive(TsPrimitive::Null | TsPrimitive::Undefined | TsPrimitive::Never)
            ) {
                continue;
            }
            let members = self.resolve_interface_members(arm, scope_id, visited)?;
            if members.is_empty() {
                return None;
            }
            resolved_arms.push(members);
        }
        if resolved_arms.len() >= 2 {
            Some(merge_union_object_members(&resolved_arms))
        } else {
            None
        }
    }

    fn is_plain_extendable_part(&self, part: &TsType, scope_id: ScopeId<'_>) -> bool {
        match unwrap_parens(part) {
            TsType::Object(_) => true,
            TsType::Reference(r) => {
                if r.path.len() == 1 && is_utility_name(&r.path[0]) {
                    return false;
                }
                match self.lookup_interface_or_alias(scope_id, &r.path) {
                    Some((_, LocalTypeDef::Interface(_))) => true,
                    Some((_, LocalTypeDef::TypeAlias(alias))) => {
                        matches!(unwrap_parens(&alias.ty), TsType::Object(_))
                    }
                    // Unknown reference (could be a class or external type); don't force flattening.
                    None => true,
                }
            }
            _ => false,
        }
    }

    pub(super) fn resolve_interface_members(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> Option<Vec<TsInterfaceMember>> {
        match unwrap_parens(ty) {
            TsType::Object(members) => Some(members.clone()),
            TsType::Function {
                type_params,
                params,
                return_type,
            } => Some(vec![TsInterfaceMember::CallSignature {
                type_params: type_params.clone(),
                params: params.clone(),
                return_type: Some((**return_type).clone()),
            }]),
            TsType::Mapped { .. } => self.expand_utility_type_members(ty, scope_id, visited),
            TsType::Union(_) => self.expand_utility_type_members(ty, scope_id, visited),
            TsType::Reference(r) => {
                if r.path.len() == 1 && is_utility_name(&r.path[0]) {
                    return self.expand_utility_type_members(ty, scope_id, visited);
                }
                let (key_name, def) = self.lookup_interface_or_alias(scope_id, &r.path)?;
                let mut guard = VisitedGuard::enter(visited, key_name)?;
                match def {
                    LocalTypeDef::Interface(iface) => self.flatten_interface_with_args(
                        &iface,
                        &r.type_args,
                        scope_id,
                        guard.set_mut(),
                    ),
                    LocalTypeDef::TypeAlias(alias) => {
                        let instantiated = instantiate_type_alias(&alias, &r.type_args)?;
                        if let Some(m) = self.expand_utility_type_members(
                            &instantiated,
                            scope_id,
                            guard.set_mut(),
                        ) {
                            Some(m)
                        } else if let Some((bases, own)) =
                            extract_object_interface_parts(&instantiated)
                        {
                            let synth = TsInterface {
                                doc: alias.doc.clone(),
                                name: alias.name.clone(),
                                export: alias.export,
                                type_params: Vec::new(),
                                extends: bases,
                                members: own,
                            };
                            self.flatten_interface_with_args(&synth, &[], scope_id, guard.set_mut())
                        } else {
                            self.resolve_interface_members(&instantiated, scope_id, guard.set_mut())
                        }
                    }
                }
            }
            TsType::Intersection(_) => {
                if let Some(m) = self.expand_utility_type_members(ty, scope_id, visited) {
                    return Some(m);
                }
                let (bases, own) = extract_object_interface_parts(ty)?;
                let synth = TsInterface {
                    doc: None,
                    name: String::new(),
                    export: ExportKind::Local,
                    type_params: Vec::new(),
                    extends: bases,
                    members: own,
                };
                self.flatten_interface_with_args(&synth, &[], scope_id, visited)
            }
            _ => None,
        }
    }

    pub(super) fn lookup_interface_or_alias(
        &self,
        scope_id: ScopeId<'_>,
        path: &[String],
    ) -> Option<(String, LocalTypeDef)> {
        if let [name] = path {
            for anc in scope_id.ancestor_namespaces() {
                if let Some(iface) = self.ns_interfaces.get(&(anc.to_owned(), name.clone())) {
                    return Some((
                        format!("{anc}.{name}"),
                        LocalTypeDef::Interface(iface.clone()),
                    ));
                }
                if let Some(alias) = self.ns_aliases.get(&(anc.to_owned(), name.clone())) {
                    return Some((
                        format!("{anc}.{name}"),
                        LocalTypeDef::TypeAlias(alias.clone()),
                    ));
                }
            }
            if let Some(iface) = self.local_interfaces.get(name) {
                return Some((name.clone(), LocalTypeDef::Interface(iface.clone())));
            }
            if let Some(alias) = self.local_aliases.get(name) {
                return Some((name.clone(), LocalTypeDef::TypeAlias(alias.clone())));
            }
            return None;
        }
        for anc in scope_id.ancestor_namespaces() {
            for split in (1..path.len()).rev() {
                let ns_key = format!("{anc}.{}", path[..split].join("."));
                let item_key = path[split..].join(".");
                let full = format!("{ns_key}.{item_key}");
                if let Some(iface) = self.ns_interfaces.get(&(ns_key.clone(), item_key.clone())) {
                    return Some((full, LocalTypeDef::Interface(iface.clone())));
                }
                if let Some(alias) = self.ns_aliases.get(&(ns_key, item_key)) {
                    return Some((full, LocalTypeDef::TypeAlias(alias.clone())));
                }
            }
        }
        let full = path.join(".");
        for split in (1..path.len()).rev() {
            let ns_key = path[..split].join(".");
            let item_key = path[split..].join(".");
            if let Some(iface) = self.ns_interfaces.get(&(ns_key.clone(), item_key.clone())) {
                return Some((full, LocalTypeDef::Interface(iface.clone())));
            }
            if let Some(alias) = self.ns_aliases.get(&(ns_key, item_key)) {
                return Some((full, LocalTypeDef::TypeAlias(alias.clone())));
            }
        }
        None
    }

    pub(super) fn flatten_interface_with_args(
        &self,
        iface: &TsInterface,
        type_args: &[TsType],
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> Option<Vec<TsInterfaceMember>> {
        let subst = build_type_param_subst(&iface.type_params, type_args)?;
        let mut combined: Vec<TsInterfaceMember> = Vec::new();
        let mut seen_idx: BTreeMap<String, usize> = BTreeMap::new();

        for base_ref in &iface.extends {
            let inst_base = if subst.is_empty() {
                base_ref.clone()
            } else {
                substitute_type_ref(base_ref, &subst)
            };
            if let Some(base_members) =
                self.resolve_interface_members(&TsType::Reference(inst_base), scope_id, visited)
            {
                for m in base_members {
                    insert_or_override_member(&mut combined, &mut seen_idx, m);
                }
            }
        }

        for member in &iface.members {
            let inst_member = if subst.is_empty() {
                member.clone()
            } else {
                substitute_iface_member(member, &subst)
            };
            insert_or_override_member(&mut combined, &mut seen_idx, inst_member);
        }
        Some(combined)
    }

    /// Extracts all call signatures from a pure callable type (`(...) => R`, `{ (...): R }`, or
    /// a reference to a pure callable interface / function type alias). Returns `None` if the type
    /// also carries properties/methods/constructors (hybrid or plain object) or is non-callable.
    pub(super) fn extract_callable_property_signatures(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
    ) -> Option<Vec<TsCallSig>> {
        self.extract_callable_property_signatures_rec(ty, scope_id, &mut BTreeSet::new(), 0)
    }

    fn extract_callable_property_signatures_rec(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<Vec<TsCallSig>> {
        if depth > 8 {
            return None;
        }
        match unwrap_parens(ty) {
            TsType::Function {
                type_params,
                params,
                return_type,
            } => Some(vec![TsCallSig {
                type_params: type_params.clone(),
                params: params.clone(),
                return_type: Some((**return_type).clone()),
            }]),
            TsType::Object(members) if !members.is_empty() => {
                let mut sigs = Vec::new();
                for m in members {
                    match m {
                        TsInterfaceMember::CallSignature {
                            type_params,
                            params,
                            return_type,
                        } => sigs.push(TsCallSig {
                            type_params: type_params.clone(),
                            params: params.clone(),
                            return_type: return_type.clone(),
                        }),
                        _ => return None,
                    }
                }
                (!sigs.is_empty()).then_some(sigs)
            }
            TsType::Reference(r) => {
                let (key_name, def) = self.lookup_interface_or_alias(scope_id, &r.path)?;
                let mut guard = VisitedGuard::enter(visited, key_name)?;
                match def {
                    LocalTypeDef::Interface(iface) => {
                        if !iface.extends.is_empty() || iface.members.is_empty() {
                            return None;
                        }
                        let subst =
                            build_type_param_subst_lenient(&iface.type_params, &r.type_args);
                        let mut sigs = Vec::new();
                        for m in &iface.members {
                            match m {
                                TsInterfaceMember::CallSignature {
                                    type_params,
                                    params,
                                    return_type,
                                } => {
                                    let inst_m = if subst.is_empty() {
                                        m.clone()
                                    } else {
                                        substitute_iface_member(m, &subst)
                                    };
                                    if let TsInterfaceMember::CallSignature {
                                        type_params: tp,
                                        params: ps,
                                        return_type: rt,
                                    } = inst_m
                                    {
                                        sigs.push(TsCallSig {
                                            type_params: tp,
                                            params: ps,
                                            return_type: rt,
                                        });
                                    } else {
                                        let _ = (type_params, params, return_type);
                                    }
                                }
                                _ => return None,
                            }
                        }
                        (!sigs.is_empty()).then_some(sigs)
                    }
                    LocalTypeDef::TypeAlias(alias) => {
                        let subst =
                            build_type_param_subst_lenient(&alias.type_params, &r.type_args);
                        let inst = if subst.is_empty() {
                            alias.ty
                        } else {
                            substitute_type(&alias.ty, &subst)
                        };
                        self.extract_callable_property_signatures_rec(
                            &inst,
                            scope_id,
                            guard.set_mut(),
                            depth + 1,
                        )
                    }
                }
            }
            _ => None,
        }
    }

    /// Extracts `(call_signatures, own_object_members)` from a hybrid callable type
    /// (`Fn & { methods/props }` or interface/object with both call signatures and members).
    /// Returns `None` if it has constructors, zero call signatures, or zero non-call members.
    pub(super) fn extract_hybrid_callable_parts(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
    ) -> Option<(Vec<TsCallSig>, Vec<TsInterfaceMember>)> {
        let mut calls = Vec::new();
        let mut members = Vec::new();
        let mut visited = BTreeSet::new();
        if !self.collect_hybrid_callable_parts_rec(
            ty,
            scope_id,
            &mut visited,
            0,
            &mut calls,
            &mut members,
        ) {
            return None;
        }
        if calls.is_empty() || members.is_empty() {
            return None;
        }
        Some((calls, members))
    }

    fn collect_hybrid_callable_parts_rec(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        depth: usize,
        calls: &mut Vec<TsCallSig>,
        members: &mut Vec<TsInterfaceMember>,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        match unwrap_parens(ty) {
            TsType::Function {
                type_params,
                params,
                return_type,
            } => {
                calls.push(TsCallSig {
                    type_params: type_params.clone(),
                    params: params.clone(),
                    return_type: Some((**return_type).clone()),
                });
                true
            }
            TsType::Object(ms) => {
                for m in ms {
                    match m {
                        TsInterfaceMember::ConstructSignature { .. } => return false,
                        TsInterfaceMember::CallSignature {
                            type_params,
                            params,
                            return_type,
                        } => calls.push(TsCallSig {
                            type_params: type_params.clone(),
                            params: params.clone(),
                            return_type: return_type.clone(),
                        }),
                        other => members.push(other.clone()),
                    }
                }
                true
            }
            TsType::Intersection(parts) => {
                for part in parts {
                    if !self.collect_hybrid_callable_parts_rec(
                        part,
                        scope_id,
                        visited,
                        depth + 1,
                        calls,
                        members,
                    ) {
                        return false;
                    }
                }
                true
            }
            TsType::Reference(r) => {
                let Some((key_name, def)) = self.lookup_interface_or_alias(scope_id, &r.path)
                else {
                    return false;
                };
                let Some(mut guard) = VisitedGuard::enter(visited, key_name) else {
                    return false;
                };
                match def {
                    LocalTypeDef::Interface(iface) => {
                        let subst =
                            build_type_param_subst_lenient(&iface.type_params, &r.type_args);
                        for ext in &iface.extends {
                            let inst_ext = if subst.is_empty() {
                                ext.clone()
                            } else {
                                substitute_type_ref(ext, &subst)
                            };
                            if !self.collect_hybrid_callable_parts_rec(
                                &TsType::Reference(inst_ext),
                                scope_id,
                                guard.set_mut(),
                                depth + 1,
                                calls,
                                members,
                            ) {
                                return false;
                            }
                        }
                        for m in &iface.members {
                            let inst_m = if subst.is_empty() {
                                m.clone()
                            } else {
                                substitute_iface_member(m, &subst)
                            };
                            match inst_m {
                                TsInterfaceMember::ConstructSignature { .. } => return false,
                                TsInterfaceMember::CallSignature {
                                    type_params,
                                    params,
                                    return_type,
                                } => calls.push(TsCallSig {
                                    type_params,
                                    params,
                                    return_type,
                                }),
                                other => members.push(other),
                            }
                        }
                        true
                    }
                    LocalTypeDef::TypeAlias(alias) => {
                        let subst =
                            build_type_param_subst_lenient(&alias.type_params, &r.type_args);
                        let inst = if subst.is_empty() {
                            alias.ty
                        } else {
                            substitute_type(&alias.ty, &subst)
                        };
                        self.collect_hybrid_callable_parts_rec(
                            &inst,
                            scope_id,
                            guard.set_mut(),
                            depth + 1,
                            calls,
                            members,
                        )
                    }
                }
            }
            _ => false,
        }
    }

    /// Collects inherited members from local `extends` bases for a hybrid callable handle so
    /// methods like `StoreApi<S>::getState` are directly callable on `UseBoundStore<S>`.
    pub(super) fn flatten_hybrid_extends_members(
        &self,
        extends: &[TsTypeRef],
        own_members: &[TsInterfaceMember],
        scope_id: ScopeId<'_>,
    ) -> Vec<TsInterfaceMember> {
        let mut combined: Vec<TsInterfaceMember> = Vec::new();
        let mut seen_idx: BTreeMap<String, usize> = BTreeMap::new();
        let own_names: BTreeSet<String> = own_members
            .iter()
            .filter_map(|m| match m {
                TsInterfaceMember::Property { name, .. }
                | TsInterfaceMember::Method { name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect();
        for base_ref in extends {
            let mut visited = BTreeSet::new();
            if let Some(base_members) = self.resolve_interface_members(
                &TsType::Reference(base_ref.clone()),
                scope_id,
                &mut visited,
            ) {
                for m in base_members {
                    let shadowed = match &m {
                        TsInterfaceMember::Property { name, .. }
                        | TsInterfaceMember::Method { name, .. } => own_names.contains(name),
                        TsInterfaceMember::CallSignature { .. }
                        | TsInterfaceMember::ConstructSignature { .. } => true,
                        TsInterfaceMember::IndexSignature { .. } => false,
                    };
                    if !shadowed {
                        insert_or_override_member(&mut combined, &mut seen_idx, m);
                    }
                }
            }
        }
        for m in own_members {
            insert_or_override_member(&mut combined, &mut seen_idx, m.clone());
        }
        combined
    }

    /// Returns the indices (in `kept_param_indices` order, i.e., Rust generic arg positions) of
    /// generic parameters on a `#[js_interface]` / `TypeAliasObject` that appear in at least one
    /// **required** (non-optional) field or required method parameter.
    pub(super) fn struct_required_field_arg_positions(
        &self,
        scope_id: ScopeId<'_>,
        rust_path: &str,
    ) -> Option<BTreeSet<usize>> {
        let (owner_scope, ts_name, sym) =
            self.lookup_symbol_by_rust_path_with_meta(scope_id, rust_path)?;
        if !matches!(
            sym.shape,
            SymbolShape::Interface { .. } | SymbolShape::TypeAliasObject { .. }
        ) {
            return None;
        }
        let kept = sym.shape.kept_param_indices();
        if kept.is_empty() {
            return Some(BTreeSet::new());
        }
        let def_scope = match owner_scope.as_deref() {
            Some(ns) => ScopeId::Namespace(ns),
            None => ScopeId::Root,
        };
        let iface =
            self.resolve_struct_interface_def(owner_scope.as_deref(), &ts_name, def_scope)?;
        let (all_tps, renames) =
            super::ident::sanitize_type_params_with_renames(&iface.type_params);
        let kept_names: Vec<String> = kept
            .iter()
            .filter_map(|&idx| all_tps.get(idx).cloned())
            .collect();
        let tp_set: BTreeSet<String> = kept_names.iter().cloned().collect();
        let mut required_positions = BTreeSet::new();
        for m in &iface.members {
            let inst_m = if renames.is_empty() {
                m.clone()
            } else {
                substitute_iface_member(m, &renames)
            };
            if let TsInterfaceMember::Property {
                ty,
                optional: false,
                ..
            } = inst_m
            {
                let mapped = self.map_type(&ty, TypePos::Field, def_scope, &tp_set, None, None);
                for (pos, tp_name) in kept_names.iter().enumerate() {
                    if mapped.mentions_param(tp_name) {
                        required_positions.insert(pos);
                    }
                }
            }
        }
        Some(required_positions)
    }

    /// Counts the number of required (non-optional) properties on a referenced interface or
    /// object-like type alias, including inherited `extends` bases (with derived properties
    /// overriding parent optionality). Returns `None` if `rust_path` does not refer to an
    /// interface or object-like type alias.
    pub(super) fn count_required_options_fields(
        &self,
        scope_id: ScopeId<'_>,
        rust_path: &str,
    ) -> Option<usize> {
        let (owner_scope, ts_name, sym) =
            self.lookup_symbol_by_rust_path_with_meta(scope_id, rust_path)?;
        if !matches!(
            sym.shape,
            SymbolShape::Interface { .. } | SymbolShape::TypeAliasObject { .. }
        ) {
            return None;
        }
        let def_scope = match owner_scope.as_deref() {
            Some(ns) => ScopeId::Namespace(ns),
            None => ScopeId::Root,
        };
        let iface =
            self.resolve_struct_interface_def(owner_scope.as_deref(), &ts_name, def_scope)?;
        let members =
            self.flatten_hybrid_extends_members(&iface.extends, &iface.members, def_scope);
        let mut prop_required: BTreeMap<String, bool> = BTreeMap::new();
        for m in members {
            if let TsInterfaceMember::Property { name, optional, .. } = m {
                if !name.is_empty() {
                    prop_required.insert(name, !optional);
                }
            }
        }
        Some(prop_required.values().filter(|&&req| req).count())
    }

    pub(super) fn extract_string_literal_keys(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> Option<BTreeSet<String>> {
        let mut out = BTreeSet::new();
        self.collect_string_keys_rec(ty, scope_id, &mut out, visited)?;
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    pub(super) fn collect_string_keys_rec(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        out: &mut BTreeSet<String>,
        visited: &mut BTreeSet<String>,
    ) -> Option<()> {
        match unwrap_parens(ty) {
            TsType::Literal(TsLiteral::String(s)) => {
                out.insert(s.clone());
                Some(())
            }
            TsType::Union(members) => {
                for m in members {
                    self.collect_string_keys_rec(m, scope_id, out, visited)?;
                }
                Some(())
            }
            TsType::Reference(r) if r.type_args.is_empty() => {
                let (key_name, LocalTypeDef::TypeAlias(alias)) =
                    self.lookup_interface_or_alias(scope_id, &r.path)?
                else {
                    return None;
                };
                if !alias.type_params.is_empty() {
                    return None;
                }
                let mut guard = VisitedGuard::enter(visited, key_name)?;
                self.collect_string_keys_rec(&alias.ty, scope_id, out, guard.set_mut())
            }
            TsType::KeyOf(inner) => {
                let keys = self.extract_object_keys(inner, scope_id, visited, 16)?;
                out.extend(keys);
                Some(())
            }
            TsType::IndexedAccess { .. }
            | TsType::TypeQuery(_)
            | TsType::Conditional { .. }
            | TsType::Reference(_) => {
                let evaluated = self.eval_ts_type(ty, scope_id, visited, 16)?;
                self.collect_string_keys_rec(&evaluated, scope_id, out, visited)
            }
            _ => None,
        }
    }

    // ========================================================================
    // General TypeScript Type-Level Evaluation (`T[K]`, `keyof`, `typeof`,
    // conditional/mapped types, `Extract`, `Exclude`, `ReturnType`, `Record`)
    // ========================================================================

    pub(super) fn extract_resolved_string_literal_union(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
    ) -> Option<StringLiteralUnion> {
        if let Some(direct) = extract_string_literal_union(ty) {
            return Some(direct);
        }
        let evaluated = self.eval_ts_type(ty, scope_id, &mut BTreeSet::new(), 20)?;
        extract_string_literal_union(&evaluated)
    }

    pub(super) fn lookup_const_type(
        &self,
        scope_id: ScopeId<'_>,
        path: &[String],
    ) -> Option<TsType> {
        if path.is_empty() {
            return None;
        }
        if path.len() == 1 {
            let name = &path[0];
            for anc in scope_id.ancestor_namespaces() {
                if let Some(ty) = self.ns_consts.get(&(anc.to_owned(), name.clone())) {
                    return Some(ty.clone());
                }
            }
            return self.local_consts.get(name).cloned();
        }
        for anc in scope_id.ancestor_namespaces() {
            for split in (1..path.len()).rev() {
                let ns_key = format!("{anc}.{}", path[..split].join("."));
                let item_key = path[split..].join(".");
                if let Some(ty) = self.ns_consts.get(&(ns_key, item_key)) {
                    return Some(ty.clone());
                }
            }
        }
        for split in (1..path.len()).rev() {
            let ns_key = path[..split].join(".");
            let item_key = path[split..].join(".");
            if let Some(ty) = self.ns_consts.get(&(ns_key, item_key)) {
                return Some(ty.clone());
            }
        }
        let mut cur = self.lookup_const_type(scope_id, &path[..1])?;
        for seg in &path[1..] {
            cur = self.eval_ts_type(
                &TsType::IndexedAccess {
                    object: Box::new(cur),
                    index: Box::new(TsType::Literal(TsLiteral::String(seg.clone()))),
                },
                scope_id,
                &mut BTreeSet::new(),
                12,
            )?;
        }
        Some(cur)
    }

    pub(super) fn extract_object_keys(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<BTreeSet<String>> {
        if depth == 0 {
            return None;
        }
        match unwrap_parens(ty) {
            TsType::Object(members) => Some(member_names(members)),
            TsType::Reference(r) if r.path.len() == 1 && r.path[0] == "Record" => {
                let key_arg = r.type_args.first()?;
                self.extract_string_literal_keys(key_arg, scope_id, visited)
            }
            TsType::Mapped { constraint, .. } => {
                self.extract_string_literal_keys(constraint, scope_id, visited)
            }
            TsType::TypeQuery(_) | TsType::IndexedAccess { .. } | TsType::Conditional { .. } => {
                let evaluated = self.eval_ts_type(ty, scope_id, visited, depth - 1)?;
                self.extract_object_keys(&evaluated, scope_id, visited, depth - 1)
            }
            TsType::Intersection(parts) => {
                let mut keys = BTreeSet::new();
                for p in parts {
                    if let Some(sub) = self.extract_object_keys(p, scope_id, visited, depth - 1) {
                        keys.extend(sub);
                    }
                }
                (!keys.is_empty()).then_some(keys)
            }
            _ => {
                let members = self.resolve_react_props_members(ty, scope_id, visited);
                let keys = member_names(&members);
                (!keys.is_empty()).then_some(keys)
            }
        }
    }

    pub(super) fn eval_ts_type(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<TsType> {
        if depth == 0 {
            return None;
        }
        match unwrap_parens(ty) {
            TsType::TypeQuery(segments) => {
                let key = format!("typeof:{}", segments.join("."));
                let mut guard = VisitedGuard::enter(visited, key)?;
                self.lookup_const_type(scope_id, segments).and_then(|ty| {
                    if matches!(unwrap_parens(&ty), TsType::TypeQuery(_)) {
                        self.eval_ts_type(&ty, scope_id, guard.set_mut(), depth - 1)
                    } else {
                        Some(ty)
                    }
                })
            }
            TsType::KeyOf(inner) => {
                let keys = self.extract_object_keys(inner, scope_id, visited, depth - 1)?;
                let lits: Vec<TsType> = keys
                    .into_iter()
                    .map(|k| TsType::Literal(TsLiteral::String(k)))
                    .collect();
                Some(union_or_single(lits))
            }
            TsType::Conditional {
                check,
                extends,
                true_ty,
                false_ty,
            } => {
                let eval_check = self
                    .eval_ts_type(check, scope_id, visited, depth - 1)
                    .unwrap_or_else(|| (**check).clone());
                let eval_extends = self
                    .eval_ts_type(extends, scope_id, visited, depth - 1)
                    .unwrap_or_else(|| (**extends).clone());
                if matches!(
                    unwrap_parens(&eval_check),
                    TsType::Primitive(TsPrimitive::Never)
                ) {
                    return Some(TsType::Primitive(TsPrimitive::Never));
                }
                // Distribute conditional evaluation across union arms (e.g.
                // `("outlined" | "filled" | "standard") extends "filled" ? ... : ...`).
                if let TsType::Union(arms) = unwrap_parens(&eval_check) {
                    let mut flat = Vec::new();
                    flatten_union(arms, &mut flat);
                    if flat.len() >= 2 && flat.len() <= 32 {
                        let mut distributed = Vec::with_capacity(flat.len());
                        for arm in flat {
                            if matches!(unwrap_parens(arm), TsType::Primitive(TsPrimitive::Never)) {
                                continue;
                            }
                            let branch = match self.is_assignable_simple(
                                arm,
                                &eval_extends,
                                scope_id,
                                visited,
                                depth - 1,
                            )? {
                                true => true_ty.as_ref(),
                                false => false_ty.as_ref(),
                            };
                            let resolved = self
                                .eval_ts_type(branch, scope_id, visited, depth - 1)
                                .unwrap_or_else(|| branch.clone());
                            distributed.push(resolved);
                        }
                        return Some(union_or_single(distributed));
                    }
                }
                let branch = match self.is_assignable_simple(
                    &eval_check,
                    &eval_extends,
                    scope_id,
                    visited,
                    depth - 1,
                )? {
                    true => true_ty.as_ref(),
                    false => false_ty.as_ref(),
                };
                Some(
                    self.eval_ts_type(branch, scope_id, visited, depth - 1)
                        .unwrap_or_else(|| branch.clone()),
                )
            }
            TsType::IndexedAccess { object, index } => {
                self.eval_indexed_access(object, index, scope_id, visited, depth - 1)
            }
            TsType::Mapped {
                param,
                constraint,
                value,
                optional,
            } => {
                let keys = self.extract_string_literal_keys(constraint, scope_id, visited)?;
                let source_optional: BTreeMap<String, bool> =
                    if matches!(optional, MappedOptional::Preserve) {
                        self.extract_mapped_source_optionality(constraint, scope_id, visited)
                    } else {
                        BTreeMap::new()
                    };
                let mut members = Vec::with_capacity(keys.len());
                for k in keys {
                    let mut subst = BTreeMap::new();
                    subst.insert(param.clone(), TsType::Literal(TsLiteral::String(k.clone())));
                    let inst = substitute_type(value, &subst);
                    let mut evaluated = self
                        .eval_ts_type(&inst, scope_id, visited, depth - 1)
                        .unwrap_or(inst);
                    let prop_optional = match optional {
                        MappedOptional::Add => true,
                        MappedOptional::Remove => {
                            evaluated = strip_undefined(&evaluated);
                            false
                        }
                        MappedOptional::Preserve => {
                            source_optional.get(&k).copied().unwrap_or(false)
                        }
                    };
                    members.push(TsInterfaceMember::Property {
                        doc: None,
                        name: k,
                        ty: evaluated,
                        optional: prop_optional,
                        readonly: false,
                    });
                }
                Some(TsType::Object(members))
            }
            TsType::Reference(r) => self.eval_type_ref(r, scope_id, visited, depth - 1),
            TsType::Union(parts) => {
                let mut changed = false;
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    if let Some(ev) = self.eval_ts_type(p, scope_id, visited, depth - 1) {
                        changed = true;
                        out.push(ev);
                    } else {
                        out.push(p.clone());
                    }
                }
                changed.then(|| union_or_single(out))
            }
            _ => None,
        }
    }

    fn eval_indexed_access(
        &self,
        object: &TsType,
        index: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<TsType> {
        if let TsType::Reference(r) = unwrap_parens(object) {
            let segs: Vec<&str> = r.path.iter().map(String::as_str).collect();
            if matches!(
                segs.as_slice(),
                ["JSX", "IntrinsicElements"] | ["React", "JSX", "IntrinsicElements"]
            ) {
                let eval_idx = self
                    .eval_ts_type(index, scope_id, visited, depth)
                    .unwrap_or_else(|| index.clone());
                return Some(TsType::Reference(TsTypeRef {
                    path: vec!["React".to_owned(), "ComponentPropsWithoutRef".to_owned()],
                    type_args: vec![eval_idx],
                }));
            }
        }

        let eval_obj = self
            .eval_ts_type(object, scope_id, visited, depth)
            .unwrap_or_else(|| object.clone());
        let eval_idx = self
            .eval_ts_type(index, scope_id, visited, depth)
            .unwrap_or_else(|| index.clone());

        if let TsType::Mapped {
            param,
            constraint,
            value,
            ..
        } = unwrap_parens(&eval_obj)
        {
            let keys = self
                .extract_string_literal_keys(&eval_idx, scope_id, visited)
                .or_else(|| self.extract_string_literal_keys(constraint, scope_id, visited))?;
            let mut results = Vec::new();
            for k in keys {
                let mut subst = BTreeMap::new();
                subst.insert(param.clone(), TsType::Literal(TsLiteral::String(k)));
                let inst = substitute_type(value, &subst);
                let res = self
                    .eval_ts_type(&inst, scope_id, visited, depth)
                    .unwrap_or(inst);
                if !matches!(unwrap_parens(&res), TsType::Primitive(TsPrimitive::Never)) {
                    results.push(res);
                }
            }
            return (!results.is_empty()).then(|| union_or_single(results));
        }

        let keys = self.extract_string_literal_keys(&eval_idx, scope_id, visited)?;
        if let TsType::Reference(r) = unwrap_parens(&eval_obj) {
            if r.path.len() == 1 && r.path[0] == "Record" {
                if let Some(val_ty) = r.type_args.get(1) {
                    return Some(val_ty.clone());
                }
            }
        }
        let members = self.resolve_react_props_members(&eval_obj, scope_id, visited);
        let mut found = Vec::new();
        for member in members {
            match member {
                TsInterfaceMember::Property { name, ty, .. } if keys.contains(&name) => {
                    found.push(ty);
                }
                TsInterfaceMember::Method {
                    name,
                    type_params,
                    params,
                    return_type,
                    ..
                } if keys.contains(&name) => {
                    found.push(TsType::Function {
                        type_params,
                        params,
                        return_type: Box::new(
                            return_type.unwrap_or(TsType::Primitive(TsPrimitive::Void)),
                        ),
                    });
                }
                _ => {}
            }
        }
        (!found.is_empty()).then(|| union_or_single(found))
    }

    fn eval_type_ref(
        &self,
        r: &TsTypeRef,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<TsType> {
        if r.path.len() == 1 {
            match r.path[0].as_str() {
                "NonNullable" => {
                    let inner = r.type_args.first()?;
                    let eval = self
                        .eval_ts_type(inner, scope_id, visited, depth)
                        .unwrap_or_else(|| inner.clone());
                    return Some(strip_nullish(&eval));
                }
                "ReturnType" => {
                    let arg = r.type_args.first()?;
                    let eval = self
                        .eval_ts_type(arg, scope_id, visited, depth)
                        .unwrap_or_else(|| arg.clone());
                    match unwrap_parens(&eval) {
                        TsType::Function { return_type, .. } => {
                            return Some((**return_type).clone());
                        }
                        TsType::Reference(inner_r) => {
                            let segs: Vec<&str> = inner_r.path.iter().map(String::as_str).collect();
                            if matches!(
                                segs.as_slice(),
                                ["FC"]
                                    | ["FunctionComponent"]
                                    | ["React", "FC"]
                                    | ["React", "FunctionComponent"]
                            ) {
                                return Some(TsType::Reference(TsTypeRef {
                                    path: vec!["React".to_owned(), "ReactNode".to_owned()],
                                    type_args: Vec::new(),
                                }));
                            }
                        }
                        _ => {}
                    }
                    return None;
                }
                "Extract" | "Exclude" => {
                    let keep_matching = r.path[0] == "Extract";
                    let source = r.type_args.first()?;
                    let filter = r.type_args.get(1)?;
                    let eval_src = self
                        .eval_ts_type(source, scope_id, visited, depth)
                        .unwrap_or_else(|| source.clone());
                    let eval_flt = self
                        .eval_ts_type(filter, scope_id, visited, depth)
                        .unwrap_or_else(|| filter.clone());
                    let mut flat = Vec::new();
                    flatten_union(std::slice::from_ref(&eval_src), &mut flat);
                    let mut kept = Vec::new();
                    for item in flat {
                        let matches = self
                            .is_assignable_simple(item, &eval_flt, scope_id, visited, depth)
                            == Some(true);
                        if matches == keep_matching {
                            kept.push(item.clone());
                        }
                    }
                    return (!kept.is_empty()).then(|| union_or_single(kept));
                }
                "Record" => {
                    let key_arg = r.type_args.first()?;
                    let val_arg = r.type_args.get(1)?;
                    let keys = self.extract_string_literal_keys(key_arg, scope_id, visited)?;
                    let members = keys
                        .into_iter()
                        .map(|k| TsInterfaceMember::Property {
                            doc: None,
                            name: k,
                            ty: val_arg.clone(),
                            optional: false,
                            readonly: false,
                        })
                        .collect();
                    return Some(TsType::Object(members));
                }
                _ => {}
            }
        }

        let (key_name, LocalTypeDef::TypeAlias(alias)) =
            self.lookup_interface_or_alias(scope_id, &r.path)?
        else {
            return None;
        };
        let mut guard = VisitedGuard::enter(visited, key_name)?;

        // Distributive conditional type alias (`type F<V> = V extends "a" ? A : V extends "b" ? B : C`):
        // when `V` is instantiated with a union of concrete arms, evaluate per arm so chained
        // conditionals narrow `V` accurately in every branch.
        if let TsType::Conditional { check, .. } = unwrap_parens(&alias.ty) {
            if let TsType::Reference(check_ref) = unwrap_parens(check) {
                if check_ref.path.len() == 1 && check_ref.type_args.is_empty() {
                    if let Some(tp_idx) = alias
                        .type_params
                        .iter()
                        .position(|tp| tp.name == check_ref.path[0])
                    {
                        let raw_arg = r
                            .type_args
                            .get(tp_idx)
                            .or_else(|| alias.type_params[tp_idx].default.as_ref());
                        if let Some(arg_ty) = raw_arg {
                            let eval_arg = self
                                .eval_ts_type(arg_ty, scope_id, guard.set_mut(), depth)
                                .unwrap_or_else(|| arg_ty.clone());
                            if let TsType::Union(arms) = unwrap_parens(&eval_arg) {
                                let mut flat = Vec::new();
                                flatten_union(arms, &mut flat);
                                if flat.len() >= 2 && flat.len() <= 32 {
                                    let mut distributed = Vec::with_capacity(flat.len());
                                    for arm in flat {
                                        let mut arm_args = r.type_args.clone();
                                        while arm_args.len() <= tp_idx {
                                            let def = alias
                                                .type_params
                                                .get(arm_args.len())
                                                .and_then(|tp| tp.default.clone())
                                                .unwrap_or(TsType::Primitive(TsPrimitive::Unknown));
                                            arm_args.push(def);
                                        }
                                        arm_args[tp_idx] = arm.clone();
                                        let inst = instantiate_type_alias(&alias, &arm_args)
                                            .unwrap_or_else(|| {
                                                let mut subst = BTreeMap::new();
                                                for (i, tp) in alias.type_params.iter().enumerate()
                                                {
                                                    let a = arm_args
                                                        .get(i)
                                                        .cloned()
                                                        .or_else(|| tp.default.clone())
                                                        .unwrap_or(TsType::Primitive(
                                                            TsPrimitive::Unknown,
                                                        ));
                                                    subst.insert(tp.name.clone(), a);
                                                }
                                                substitute_type(&alias.ty, &subst)
                                            });
                                        let resolved = self
                                            .eval_ts_type(&inst, scope_id, guard.set_mut(), depth)
                                            .unwrap_or(inst);
                                        distributed.push(resolved);
                                    }
                                    return Some(union_or_single(distributed));
                                }
                            }
                        }
                    }
                }
            }
        }

        instantiate_type_alias(&alias, &r.type_args)
            .or_else(|| {
                let mut subst = BTreeMap::new();
                for (idx, tp) in alias.type_params.iter().enumerate() {
                    let arg = r
                        .type_args
                        .get(idx)
                        .cloned()
                        .or_else(|| tp.default.clone())
                        .unwrap_or(TsType::Primitive(TsPrimitive::Unknown));
                    subst.insert(tp.name.clone(), arg);
                }
                Some(substitute_type(&alias.ty, &subst))
            })
            .map(|inst| {
                self.eval_ts_type(&inst, scope_id, guard.set_mut(), depth)
                    .unwrap_or(inst)
            })
    }

    fn is_assignable_simple(
        &self,
        check: &TsType,
        extends: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<bool> {
        if depth == 0 {
            return None;
        }
        let c = unwrap_parens(check);
        let e = unwrap_parens(extends);
        match e {
            TsType::Primitive(TsPrimitive::Any | TsPrimitive::Unknown) => Some(true),
            TsType::Primitive(
                target @ (TsPrimitive::String | TsPrimitive::Number | TsPrimitive::Boolean),
            ) => is_assignable_to_scalar(c, *target),
            TsType::Literal(lit_e) => match c {
                TsType::Literal(lit_c) => Some(lit_c == lit_e),
                other if is_concrete_non_literal_value(other) => Some(false),
                _ => None,
            },
            TsType::Union(arms) => {
                let mut any_indeterminate = false;
                for arm in arms {
                    match self.is_assignable_simple(c, arm, scope_id, visited, depth - 1) {
                        Some(true) => return Some(true),
                        None => any_indeterminate = true,
                        Some(false) => {}
                    }
                }
                (!any_indeterminate).then_some(false)
            }
            TsType::Reference(r) if r.path.len() == 1 && r.path[0] == "Function" => match c {
                TsType::Function { .. } => Some(true),
                TsType::Object(_)
                | TsType::Primitive(_)
                | TsType::Literal(_)
                | TsType::Array(_)
                | TsType::Tuple { .. } => Some(false),
                _ => None,
            },
            TsType::Object(req_members) => {
                let c_members = self.resolve_react_props_members(c, scope_id, visited);
                if c_members.is_empty() && !req_members.is_empty() {
                    return None;
                }
                let c_names = member_names(&c_members);
                let all_req_present = req_members.iter().all(|m| match m {
                    TsInterfaceMember::Property { name, optional, .. }
                    | TsInterfaceMember::Method { name, optional, .. } => {
                        *optional || c_names.contains(name)
                    }
                    _ => true,
                });
                if all_req_present
                    && req_members
                        .iter()
                        .all(|m| matches!(m, TsInterfaceMember::Property { optional: true, .. }))
                {
                    return Some(req_members.iter().any(|m| match m {
                        TsInterfaceMember::Property { name, .. } => c_names.contains(name),
                        _ => false,
                    }));
                }
                Some(all_req_present)
            }
            _ => None,
        }
    }

    fn extract_mapped_source_optionality(
        &self,
        constraint: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> BTreeMap<String, bool> {
        let mut out = BTreeMap::new();
        let source = match unwrap_parens(constraint) {
            TsType::KeyOf(inner) => inner.as_ref(),
            _ => return out,
        };
        let members = self
            .resolve_interface_members(source, scope_id, visited)
            .unwrap_or_else(|| self.resolve_react_props_members(source, scope_id, visited));
        for m in members {
            match m {
                TsInterfaceMember::Property { name, optional, .. }
                | TsInterfaceMember::Method { name, optional, .. } => {
                    out.insert(name, optional);
                }
                _ => {}
            }
        }
        out
    }
}

fn is_concrete_non_literal_value(ty: &TsType) -> bool {
    matches!(
        ty,
        TsType::Primitive(
            TsPrimitive::String
                | TsPrimitive::Number
                | TsPrimitive::Boolean
                | TsPrimitive::BigInt
                | TsPrimitive::Void
                | TsPrimitive::Undefined
                | TsPrimitive::Null
                | TsPrimitive::Symbol
                | TsPrimitive::UniqueSymbol
                | TsPrimitive::Object,
        ) | TsType::Object(_)
            | TsType::Array(_)
            | TsType::Tuple { .. }
            | TsType::Function { .. }
    )
}

fn is_assignable_to_scalar(check: &TsType, target: TsPrimitive) -> Option<bool> {
    let matches_target = match target {
        TsPrimitive::String => matches!(
            check,
            TsType::Primitive(TsPrimitive::String)
                | TsType::Literal(TsLiteral::String(_))
                | TsType::TemplateLiteral
        ),
        TsPrimitive::Number => matches!(
            check,
            TsType::Primitive(TsPrimitive::Number) | TsType::Literal(TsLiteral::Number(_))
        ),
        TsPrimitive::Boolean => matches!(
            check,
            TsType::Primitive(TsPrimitive::Boolean) | TsType::Literal(TsLiteral::Boolean(_))
        ),
        _ => return None,
    };
    if matches_target {
        Some(true)
    } else if is_concrete_non_literal_value(check)
        || matches!(check, TsType::Literal(_) | TsType::TemplateLiteral)
    {
        Some(false)
    } else {
        None
    }
}

fn member_names(members: &[TsInterfaceMember]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for m in members {
        match m {
            TsInterfaceMember::Property { name, .. } | TsInterfaceMember::Method { name, .. } => {
                out.insert(name.clone());
            }
            _ => {}
        }
    }
    out
}

fn union_or_single(mut items: Vec<TsType>) -> TsType {
    match items.len() {
        0 => TsType::Primitive(TsPrimitive::Never),
        1 => items.pop().expect("checked len == 1"),
        _ => TsType::Union(items),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::ParsedDtsFile;
    use crate::BindgenOptions;

    #[test]
    fn resolve_interface_members_cleans_visited_on_early_return() {
        let dts = r#"
            export type Boxed<T> = { value: T };
            export type BadRef = Boxed;
            export type GoodRef = Boxed<string>;
        "#;
        let program = ParsedDtsFile::parse_str(dts)
            .unwrap()
            .resolve_single()
            .index(&BindgenOptions::default());

        let mut visited = BTreeSet::new();
        // Missing required type argument triggers early `?` return in `instantiate_type_alias`.
        let missing_arg_ref = TsType::Reference(TsTypeRef {
            path: vec!["Boxed".to_owned()],
            type_args: Vec::new(),
        });
        assert!(program
            .resolve_interface_members(&missing_arg_ref, ScopeId::Root, &mut visited)
            .is_none());
        assert!(
            visited.is_empty(),
            "VisitedGuard must remove `Boxed` even after early `?` return: {visited:?}"
        );

        // A subsequent valid instantiation using the same `visited` set must still resolve.
        let valid_ref = TsType::Reference(TsTypeRef {
            path: vec!["Boxed".to_owned()],
            type_args: vec![TsType::Primitive(TsPrimitive::String)],
        });
        let members = program
            .resolve_interface_members(&valid_ref, ScopeId::Root, &mut visited)
            .expect("Boxed<string> must resolve after earlier failed instantiation");
        assert_eq!(members.len(), 1);
        assert!(visited.is_empty());
    }

    #[test]
    fn collect_string_keys_rec_allows_repeated_alias_and_breaks_cycles() {
        let dts = r#"
            export type KeyAlias = "alpha" | "beta";
            export type Repeated = KeyAlias | KeyAlias;
            export type Loop = Loop;
        "#;
        let program = ParsedDtsFile::parse_str(dts)
            .unwrap()
            .resolve_single()
            .index(&BindgenOptions::default());

        let repeated_ty = &program.local_aliases["Repeated"].ty;
        let mut visited = BTreeSet::new();
        let keys = program
            .extract_string_literal_keys(repeated_ty, ScopeId::Root, &mut visited)
            .expect("repeated alias union must not trigger false cycle");
        assert_eq!(
            keys,
            BTreeSet::from(["alpha".to_owned(), "beta".to_owned()])
        );
        assert!(visited.is_empty());

        let loop_ty = &program.local_aliases["Loop"].ty;
        assert!(program
            .extract_string_literal_keys(loop_ty, ScopeId::Root, &mut visited)
            .is_none());
        assert!(visited.is_empty());
    }
}
