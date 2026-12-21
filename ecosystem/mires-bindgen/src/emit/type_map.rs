//! TypeScript-to-Rust type mapping, utility type expansion, and interface flattening.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    ExportKind, MappedOptional, TsInterface, TsInterfaceMember, TsLiteral, TsParam, TsPrimitive,
    TsType, TsTypeAlias, TsTypeRef, TypePredicate,
};

use super::ident::{sanitize_snake_ident, sanitize_type_ident};
use super::index::IndexedProgram;
use super::render::EmitSink;
use super::rust_type::{
    is_react_namespace_ident, map_mires_react_event_handler, map_mires_react_type,
    map_mires_web_type, DomEventPolicy, MiresBuiltin, RustPrimitive, RustType, TypePos,
};
use super::scope::{ScopeId, SymbolEntry, SymbolShape};
use super::ts_ops::{
    build_type_param_subst, extract_object_interface_parts, extract_string_literal_union,
    flatten_union, insert_or_override_member, instantiate_type_alias,
    is_string_branded_intersection, is_utility_name, merge_union_object_members, strip_nullish,
    strip_undefined, substitute_iface_member, substitute_type, substitute_type_ref, unwrap_parens,
    StringLiteralUnion,
};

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
        let RustType::Named { path, args } = rust_ty else {
            return false;
        };
        if !args.is_empty() {
            return false;
        }
        if let ScopeId::Namespace(ns) = scope_id {
            if self.ns_symbols.iter().any(|((s_ns, _), sym)| {
                s_ns == ns && sym.rust_name == *path && sym.shape.is_nullable_alias()
            }) {
                return true;
            }
        }
        self.symbols
            .values()
            .any(|sym| sym.rust_name == *path && sym.shape.is_nullable_alias())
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
                params,
                return_type,
                ..
            } => {
                if pos == TypePos::ReactProp {
                    if let Some(cb_ty) = self.try_map_react_callback(
                        params,
                        return_type,
                        next_ctx,
                        sink.as_deref_mut(),
                    ) {
                        return cb_ty;
                    }
                }
                self.map_function_type(params, return_type, next_ctx, sink)
            }
            TsType::Constructor { .. } => RustType::js_value(),
            TsType::Union(members) => self.map_union_type(members, pos, next_ctx, sink),
            TsType::Intersection(_) => {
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
        let mut arg_tys = Vec::with_capacity(params.len());
        for p in params {
            if p.kind.is_optional() {
                arg_tys.push(RustType::js_value());
            } else {
                arg_tys.push(self.map_type_ctx(&p.ty, TypePos::FnArg, ctx, sink.as_deref_mut()));
            }
        }
        let ret = self.map_type_ctx(return_type, TypePos::FnReturn, ctx, sink);
        RustType::JsFn {
            args: arg_tys,
            ret: Box::new(ret),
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
            match m {
                TsType::Primitive(TsPrimitive::Null | TsPrimitive::Undefined) => {
                    has_nullish = true;
                }
                other => non_null.push(other),
            }
        }

        if non_null.is_empty() {
            return RustType::js_value();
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
        match scope_id {
            ScopeId::Namespace(ns)
                if self
                    .ns_symbols
                    .contains_key(&(ns.to_owned(), name.to_owned())) =>
            {
                Some(ns.to_owned())
            }
            _ => None,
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
        if let Some(sink) = sink.as_deref_mut() {
            sink.referenced_types.insert((owner_scope, name.to_owned()));
        }
        if matches!(pos, TypePos::Field | TypePos::ReactProp) {
            if let Some(inlined) = sym.shape.inline_for_field() {
                return inlined.clone();
            }
        }
        self.build_symbol_ref(&sym.rust_name, &sym.shape, &type_ref.type_args, ctx, sink)
    }

    fn map_qualified_symbol_ref(
        &self,
        type_ref: &TsTypeRef,
        pos: TypePos,
        ctx: TypeMapCtx<'_>,
        mut sink: Option<&mut EmitSink>,
    ) -> Option<RustType> {
        for split in 1..type_ref.path.len() {
            let ns_key = type_ref.path[..split].join(".");
            let item_key = type_ref.path[split..].join(".");
            let Some(sym) = self.ns_symbols.get(&(ns_key.clone(), item_key.clone())) else {
                continue;
            };
            let mod_name = self
                .ns_mod_names
                .get(&ns_key)
                .cloned()
                .unwrap_or_else(|| sanitize_snake_ident(&ns_key.replace('.', "_")));
            let qualified = format!("{mod_name}::{}", sym.rust_name);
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
            if let Some(sink) = sink.as_deref_mut() {
                sink.referenced_types.insert((Some(ns_key), item_key));
            }
            if matches!(pos, TypePos::Field | TypePos::ReactProp) {
                if let Some(inlined) = sym.shape.inline_for_field() {
                    return Some(inlined.clone());
                }
            }
            return Some(self.build_symbol_ref(
                &qualified,
                &sym.shape,
                &type_ref.type_args,
                ctx,
                sink,
            ));
        }
        None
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
        for split in 1..r.path.len() {
            let ns_key = r.path[..split].join(".");
            let item_key = r.path[split..].join(".");
            if let Some(sym) = self.ns_symbols.get(&(ns_key.clone(), item_key.clone())) {
                if let Some(sym_null) = sym.shape.string_union_nullable() {
                    let mod_name = self
                        .ns_mod_names
                        .get(&ns_key)
                        .cloned()
                        .unwrap_or_else(|| sanitize_snake_ident(&ns_key.replace('.', "_")));
                    let qualified = format!("{mod_name}::{}", sym.rust_name);
                    return Some(StringUnionEnumParam {
                        rust_path: qualified,
                        owner_scope: Some(ns_key),
                        ts_name: item_key,
                        is_nullable: sym_null || union_nullish,
                    });
                }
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

    fn build_symbol_ref(
        &self,
        rust_path: &str,
        shape: &SymbolShape,
        raw_args: &[TsType],
        ctx: TypeMapCtx<'_>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        let map_arg = |idx: usize| -> RustType {
            if let Some(arg) = raw_args.get(idx) {
                self.map_type_ctx(arg, TypePos::GenericArg, ctx, sink.as_deref_mut())
            } else {
                RustType::js_value()
            }
        };
        let args = match shape {
            SymbolShape::Class { param_arity }
            | SymbolShape::Interface { param_arity }
            | SymbolShape::TypeAliasObject { param_arity } => {
                (0..*param_arity).map(map_arg).collect()
            }
            SymbolShape::TypeAlias {
                kept_param_indices, ..
            } => kept_param_indices.iter().copied().map(map_arg).collect(),
            SymbolShape::StringUnionEnum { .. } | SymbolShape::Enum | SymbolShape::Namespace => {
                Vec::new()
            }
        };
        RustType::Named {
            path: rust_path.to_owned(),
            args,
        }
    }

    /// Resolves `extends` type references to valid Rust host-handle paths (`Class`, `Interface`,
    /// object `TypeAlias`, or `mires_web::*`). Skips self-extension, duplicates, and unresolved
    /// types so generated `extends` clauses always compile.
    pub(super) fn resolve_extends(
        &self,
        refs: &[TsTypeRef],
        scope_id: ScopeId<'_>,
        self_rust_name: &str,
        type_params: &BTreeSet<String>,
        mut sink: Option<&mut EmitSink>,
    ) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        let ctx = TypeMapCtx::new(scope_id, type_params, None);

        for type_ref in refs {
            let resolved = if type_ref.path.len() == 1 {
                let name = &type_ref.path[0];
                if let Some(sym) = self.lookup_visible_symbol(scope_id, name) {
                    if sym.shape.is_extendable() && sym.rust_name != self_rust_name {
                        if let Some(sink) = sink.as_deref_mut() {
                            let owner_scope = match scope_id {
                                ScopeId::Namespace(ns)
                                    if self
                                        .ns_symbols
                                        .contains_key(&(ns.to_owned(), name.clone())) =>
                                {
                                    Some(ns.to_owned())
                                }
                                _ => None,
                            };
                            sink.referenced_types.insert((owner_scope, name.clone()));
                        }
                        let ty = self.build_symbol_ref(
                            &sym.rust_name,
                            &sym.shape,
                            &type_ref.type_args,
                            ctx,
                            sink.as_deref_mut(),
                        );
                        Some(self.render_type(scope_id, &ty))
                    } else {
                        None
                    }
                } else if self.options.use_mires_web {
                    map_mires_web_type(name).map(str::to_owned)
                } else {
                    None
                }
            } else {
                let head = &type_ref.path[0];
                let tail = type_ref.path[1..].join(".");
                self.ns_symbols
                    .get(&(head.clone(), tail.clone()))
                    .and_then(|sym| {
                        if sym.shape.is_extendable() {
                            if let Some(sink) = sink.as_deref_mut() {
                                sink.referenced_types
                                    .insert((Some(head.clone()), tail.clone()));
                            }
                            let mod_name = self
                                .ns_mod_names
                                .get(head)
                                .cloned()
                                .unwrap_or_else(|| sanitize_snake_ident(head));
                            let qualified = format!("{mod_name}::{}", sym.rust_name);
                            let ty = self.build_symbol_ref(
                                &qualified,
                                &sym.shape,
                                &type_ref.type_args,
                                ctx,
                                sink.as_deref_mut(),
                            );
                            Some(self.render_type(scope_id, &ty))
                        } else {
                            None
                        }
                    })
            };

            if let Some(path) = resolved {
                if seen.insert(path.clone()) {
                    out.push(path);
                }
            }
        }
        out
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
            if let ScopeId::Namespace(ns) = scope_id {
                if let Some(iface) = self.ns_interfaces.get(&(ns.to_owned(), name.clone())) {
                    return Some((
                        format!("{ns}.{name}"),
                        LocalTypeDef::Interface(iface.clone()),
                    ));
                }
                if let Some(alias) = self.ns_aliases.get(&(ns.to_owned(), name.clone())) {
                    return Some((
                        format!("{ns}.{name}"),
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
        let full = path.join(".");
        for split in 1..path.len() {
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
            if let ScopeId::Namespace(ns) = scope_id {
                if let Some(ty) = self.ns_consts.get(&(ns.to_owned(), name.clone())) {
                    return Some(ty.clone());
                }
            }
            return self.local_consts.get(name).cloned();
        }
        for split in 1..path.len() {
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
