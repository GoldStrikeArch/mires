//! TypeScript-to-Rust type mapping, utility type expansion, and interface flattening.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    ExportKind, TsInterface, TsInterfaceMember, TsLiteral, TsParam, TsPrimitive, TsType,
    TsTypeAlias, TsTypeRef, TypePredicate,
};

use super::ident::{sanitize_snake_ident, sanitize_type_ident};
use super::index::IndexedProgram;
use super::render::EmitSink;
use super::rust_type::{
    map_mires_react_event_handler, map_mires_react_type, map_mires_web_type, RustPrimitive,
    RustType, TypePos,
};
use super::scope::{ScopeId, SymbolShape};
use super::ts_ops::{
    build_type_param_subst, extract_object_interface_parts, flatten_union,
    insert_or_override_member, instantiate_type_alias, is_string_branded_intersection,
    is_utility_name, is_utility_type_ref, strip_nullish, strip_undefined, substitute_iface_member,
    substitute_type_ref, unwrap_parens,
};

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
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        match ty {
            TsType::Parenthesized(inner) => {
                self.map_type(inner, pos, scope_id, type_params, self_name, sink)
            }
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
                    self.map_type(
                        elem,
                        TypePos::GenericArg,
                        scope_id,
                        type_params,
                        self_name,
                        sink,
                    )
                };
                RustType::JsArray(Box::new(inner))
            }
            TsType::Tuple(_) => RustType::JsArray(Box::new(RustType::js_value())),
            TsType::Object(_) => RustType::js_object(),
            TsType::This => match self_name {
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
                        scope_id,
                        type_params,
                        self_name,
                        sink.as_deref_mut(),
                    ) {
                        return cb_ty;
                    }
                }
                self.map_function_type(params, return_type, scope_id, type_params, self_name, sink)
            }
            TsType::Constructor { .. } => RustType::js_value(),
            TsType::Union(members) => {
                self.map_union_type(members, pos, scope_id, type_params, self_name, sink)
            }
            TsType::Intersection(_) => RustType::js_value(),
            TsType::Unknown(raw) => {
                if raw.starts_with('`') && raw.ends_with('`') {
                    Self::map_primitive_ty(TsPrimitive::String, pos)
                } else {
                    RustType::js_value()
                }
            }
            TsType::Reference(type_ref) => {
                self.map_type_ref(type_ref, pos, scope_id, type_params, self_name, sink)
            }
        }
    }

    pub(super) fn map_function_type(
        &self,
        params: &[TsParam],
        return_type: &TsType,
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: Option<&str>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        if params.len() > 4 || params.iter().any(|p| p.kind.is_rest()) {
            if let Some(sink) = sink {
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
                arg_tys.push(self.map_type(
                    &p.ty,
                    TypePos::FnArg,
                    scope_id,
                    type_params,
                    self_name,
                    sink.as_deref_mut(),
                ));
            }
        }
        let ret = self.map_type(
            return_type,
            TypePos::FnReturn,
            scope_id,
            type_params,
            self_name,
            sink,
        );
        RustType::JsFn {
            args: arg_tys,
            ret: Box::new(ret),
        }
    }

    pub(super) fn map_union_type(
        &self,
        members: &[TsType],
        pos: TypePos,
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: Option<&str>,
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
            self.map_type(non_null[0], pos, scope_id, type_params, self_name, sink)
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
        } else {
            RustType::js_value()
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

    pub(super) fn map_type_ref(
        &self,
        type_ref: &TsTypeRef,
        pos: TypePos,
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: Option<&str>,
        sink: Option<&mut EmitSink>,
    ) -> RustType {
        if type_ref.path.len() == 1 {
            let name = &type_ref.path[0];

            // Active generic type parameter in scope.
            let sanitized_tp = sanitize_type_ident(name);
            if type_params.contains(&sanitized_tp) && type_ref.type_args.is_empty() {
                return RustType::GenericParam(sanitized_tp);
            }

            // Built-in JS/TS generic & utility types.
            match name.as_str() {
                "Uint8Array" => {
                    if let Some(sink) = sink {
                        sink.uses_uint8_array = true;
                    }
                    return RustType::js_uint8_array();
                }
                "Array" | "ReadonlyArray" => {
                    if matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
                        return RustType::JsArray(Box::new(RustType::js_value()));
                    }
                    let elem = type_ref
                        .type_args
                        .first()
                        .map(|t| {
                            self.map_type(
                                t,
                                TypePos::GenericArg,
                                scope_id,
                                type_params,
                                self_name,
                                sink,
                            )
                        })
                        .unwrap_or_else(RustType::js_value);
                    return RustType::JsArray(Box::new(elem));
                }
                "Promise" | "PromiseLike" => {
                    if matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
                        return RustType::promise();
                    }
                    return match type_ref.type_args.first().map(unwrap_parens) {
                        None
                        | Some(TsType::Primitive(
                            TsPrimitive::Void
                            | TsPrimitive::Any
                            | TsPrimitive::Unknown
                            | TsPrimitive::Undefined,
                        )) => RustType::promise(),
                        Some(inner) => {
                            let mapped = self.map_type(
                                inner,
                                TypePos::GenericArg,
                                scope_id,
                                type_params,
                                self_name,
                                sink,
                            );
                            RustType::TypedPromise(Box::new(mapped))
                        }
                    };
                }
                "Record" | "Object" => return RustType::js_object(),
                "NonNullable" => {
                    if let Some(inner) = type_ref.type_args.first() {
                        let non_null = strip_nullish(inner);
                        return self.map_type(
                            &non_null,
                            pos,
                            scope_id,
                            type_params,
                            self_name,
                            sink,
                        );
                    }
                    return RustType::js_value();
                }
                "Readonly" | "Required" => {
                    if let Some(inner) = type_ref.type_args.first() {
                        return self.map_type(inner, pos, scope_id, type_params, self_name, sink);
                    }
                    return RustType::js_object();
                }
                "Partial" | "Pick" | "Omit" => return RustType::js_object(),
                "String" => return Self::map_primitive_ty(TsPrimitive::String, pos),
                "Number" => return RustType::Primitive(RustPrimitive::F64),
                "Boolean" => return RustType::Primitive(RustPrimitive::Bool),
                "BigInt" => return RustType::Primitive(RustPrimitive::I64),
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
                | "ArrayBuffer"
                | "SharedArrayBuffer"
                | "ArrayBufferView"
                | "DataView"
                | "Int8Array"
                | "Uint8ClampedArray"
                | "Int16Array"
                | "Uint16Array"
                | "Int32Array"
                | "Uint32Array"
                | "Float32Array"
                | "Float64Array"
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
                | "ReturnType"
                | "Parameters"
                | "ConstructorParameters"
                | "InstanceType"
                | "Awaited"
                | "Exclude"
                | "Extract"
                | "Uppercase"
                | "Lowercase"
                | "Capitalize"
                | "Uncapitalize" => {
                    return RustType::js_value();
                }
                _ => {}
            }

            // Local declared type in the current namespace or top-level scope.
            if let Some(sym) = self.lookup_visible_symbol(scope_id, name) {
                if let Some(is_nullable) = sym.shape.string_union_nullable() {
                    return Self::map_string_union_enum_ref(is_nullable, pos);
                }
                if pos == TypePos::ReactProp {
                    if let Some(cb_ty) =
                        self.try_inline_react_callback_alias(name, scope_id, &type_ref.type_args)
                    {
                        return cb_ty;
                    }
                }
                if matches!(pos, TypePos::Field | TypePos::ReactProp) {
                    if let Some(inlined) = sym.shape.inline_for_field() {
                        return inlined.clone();
                    }
                }
                // Inside `impl Foo<T>`, a self-reference matching `Foo` (with matching arity or
                // empty type args when non-generic) maps ergonomically to `Self`.
                if self_name == Some(sym.rust_name.as_str())
                    && sym.shape.has_no_kept_params()
                    && type_ref.type_args.is_empty()
                {
                    return RustType::SelfTy;
                }
                return self.build_symbol_ref(
                    &sym.rust_name,
                    &sym.shape,
                    &type_ref.type_args,
                    scope_id,
                    type_params,
                    self_name,
                    sink,
                );
            }

            // React / JSX built-in types & event handlers mapped to `mires_react::*` when `--react` is enabled.
            if self.options.use_mires_react {
                if let Some(react_ty) = self.map_react_type_ref(&type_ref.path, pos) {
                    return react_ty;
                }
            }

            // Standard DOM / Web API type mapped to `mires_web::*` when enabled.
            if self.options.use_mires_web {
                if let Some(web_ty) = map_mires_web_type(name) {
                    return RustType::Named {
                        path: web_ty.to_owned(),
                        args: Vec::new(),
                    };
                }
            }

            return RustType::js_value();
        }

        // Namespace-qualified type reference like `Chart.ChartOptions` or `A.B.Config`.
        for split in 1..type_ref.path.len() {
            let ns_key = type_ref.path[..split].join(".");
            let item_key = type_ref.path[split..].join(".");
            if let Some(sym) = self.ns_symbols.get(&(ns_key.clone(), item_key)) {
                if let Some(is_nullable) = sym.shape.string_union_nullable() {
                    return Self::map_string_union_enum_ref(is_nullable, pos);
                }
                if matches!(pos, TypePos::Field | TypePos::ReactProp) {
                    if let Some(inlined) = sym.shape.inline_for_field() {
                        return inlined.clone();
                    }
                }
                let mod_name = self
                    .ns_mod_names
                    .get(&ns_key)
                    .cloned()
                    .unwrap_or_else(|| sanitize_snake_ident(&ns_key.replace('.', "_")));
                let qualified = format!("{mod_name}::{}", sym.rust_name);
                return self.build_symbol_ref(
                    &qualified,
                    &sym.shape,
                    &type_ref.type_args,
                    scope_id,
                    type_params,
                    self_name,
                    sink,
                );
            }
        }

        // Qualified React / JSX type references (`React.ReactNode`, `React.MouseEvent`, `JSX.Element`, ...).
        if self.options.use_mires_react {
            if let Some(react_ty) = self.map_react_type_ref(&type_ref.path, pos) {
                return react_ty;
            }
        }

        RustType::js_value()
    }

    pub(super) fn map_react_type_ref(&self, path: &[String], pos: TypePos) -> Option<RustType> {
        if let Some(event_ty) = map_mires_react_event_handler(path) {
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
        let allow_unqualified_dom_events = pos == TypePos::ReactProp || !self.options.use_mires_web;
        map_mires_react_type(path, allow_unqualified_dom_events).map(|react_path| RustType::Named {
            path: react_path.to_owned(),
            args: Vec::new(),
        })
    }

    pub(super) fn try_map_react_callback(
        &self,
        params: &[TsParam],
        return_type: &TsType,
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: Option<&str>,
        sink: Option<&mut EmitSink>,
    ) -> Option<RustType> {
        // Only void/any/unknown-returning 0-or-1-arg functions map to `mires_react::Callback<T>`.
        // Render props (`(item: T) => ReactNode`) and multi-arg functions remain `JsFn<...>`.
        let is_void_like = matches!(
            unwrap_parens(return_type),
            TsType::Primitive(
                TsPrimitive::Void
                    | TsPrimitive::Undefined
                    | TsPrimitive::Any
                    | TsPrimitive::Unknown
            )
        );
        if !is_void_like || params.len() > 1 || params.iter().any(|p| p.kind.is_rest()) {
            return None;
        }
        let payload = match params {
            [] => RustType::Unit,
            [p] => {
                let mapped = self
                    .map_type(
                        &p.ty,
                        TypePos::ReactProp,
                        scope_id,
                        type_params,
                        self_name,
                        sink,
                    )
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

    fn try_inline_react_callback_alias(
        &self,
        name: &str,
        scope_id: ScopeId<'_>,
        type_args: &[TsType],
    ) -> Option<RustType> {
        let (_, _, alias_opt) = self.lookup_interface_or_alias(scope_id, &[name.to_owned()]);
        let alias = alias_opt?;
        if self
            .cyclic_aliases
            .contains(&(scope_id.to_owned_key(), alias.name.clone()))
        {
            return None;
        }
        let instantiated = instantiate_type_alias(&alias, type_args)?;
        let unwrapped = unwrap_parens(&instantiated);
        let empty = BTreeSet::new();
        match unwrapped {
            TsType::Function {
                params,
                return_type,
                ..
            } => self.try_map_react_callback(params, return_type, scope_id, &empty, None, None),
            TsType::Reference(r) if map_mires_react_event_handler(&r.path).is_some() => {
                self.map_react_type_ref(&r.path, TypePos::ReactProp)
            }
            _ => None,
        }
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
        reason = "generic symbol reference lowering requires explicit scope and sink context"
    )]
    pub(super) fn build_symbol_ref(
        &self,
        rust_path: &str,
        shape: &SymbolShape,
        raw_args: &[TsType],
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: Option<&str>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        let map_arg = |idx: usize| -> RustType {
            if let Some(arg) = raw_args.get(idx) {
                self.map_type(
                    arg,
                    TypePos::GenericArg,
                    scope_id,
                    type_params,
                    self_name,
                    sink.as_deref_mut(),
                )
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

        for type_ref in refs {
            let resolved = if type_ref.path.len() == 1 {
                let name = &type_ref.path[0];
                if let Some(sym) = self.lookup_visible_symbol(scope_id, name) {
                    if sym.shape.is_extendable() && sym.rust_name != self_rust_name {
                        let ty = self.build_symbol_ref(
                            &sym.rust_name,
                            &sym.shape,
                            &type_ref.type_args,
                            scope_id,
                            type_params,
                            None,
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
                self.ns_symbols.get(&(head.clone(), tail)).and_then(|sym| {
                    if sym.shape.is_extendable() {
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
                            scope_id,
                            type_params,
                            None,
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
            TsType::Reference(r) if r.path.len() == 1 => match r.path[0].as_str() {
                "Partial" => {
                    let target = r.type_args.first()?;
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
                    let target = r.type_args.first()?;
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
                    let target = r.type_args.first()?;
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
                    let target = r.type_args.first()?;
                    let key_ty = r.type_args.get(1)?;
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
                "Omit" => {
                    let target = r.type_args.first()?;
                    let key_ty = r.type_args.get(1)?;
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
            },
            TsType::Intersection(parts) => {
                // Only trigger utility intersection expansion when at least one branch is a
                // utility type (`Omit<I, 'k'> & { k: number }`, `Base & Partial<Extra>`).
                let has_utility = parts.iter().any(is_utility_type_ref);
                if !has_utility {
                    return None;
                }
                let mut combined = Vec::new();
                let mut seen_idx: BTreeMap<String, usize> = BTreeMap::new();
                for part in parts {
                    let part_members = self.resolve_interface_members(part, scope_id, visited)?;
                    for m in part_members {
                        let key = match &m {
                            TsInterfaceMember::Property { name, .. }
                            | TsInterfaceMember::Method { name, .. } => Some(name.clone()),
                            _ => None,
                        };
                        if let Some(k) = key {
                            if let Some(&prev) = seen_idx.get(&k) {
                                // Later intersection members refine earlier ones (e.g. `Omit<A, 'x'> & { x: T }`).
                                combined[prev] = m;
                            } else {
                                seen_idx.insert(k, combined.len());
                                combined.push(m);
                            }
                        } else {
                            combined.push(m);
                        }
                    }
                }
                Some(combined)
            }
            _ => None,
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
            TsType::Reference(r) => {
                if r.path.len() == 1 && is_utility_name(&r.path[0]) {
                    return self.expand_utility_type_members(ty, scope_id, visited);
                }
                let (key_name, iface_opt, alias_opt) =
                    self.lookup_interface_or_alias(scope_id, &r.path);
                if !visited.insert(key_name.clone()) {
                    return None;
                }
                let result = if let Some(iface) = iface_opt {
                    self.flatten_interface_with_args(&iface, &r.type_args, scope_id, visited)
                } else if let Some(alias) = alias_opt {
                    let instantiated = instantiate_type_alias(&alias, &r.type_args)?;
                    if let Some((bases, own)) = extract_object_interface_parts(&instantiated) {
                        let synth = TsInterface {
                            doc: alias.doc.clone(),
                            name: alias.name.clone(),
                            export: alias.export,
                            type_params: Vec::new(),
                            extends: bases,
                            members: own,
                        };
                        self.flatten_interface_with_args(&synth, &[], scope_id, visited)
                    } else {
                        self.resolve_interface_members(&instantiated, scope_id, visited)
                    }
                } else {
                    None
                };
                visited.remove(&key_name);
                result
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
    ) -> (String, Option<TsInterface>, Option<TsTypeAlias>) {
        if path.len() == 1 {
            let name = &path[0];
            if let ScopeId::Namespace(ns) = scope_id {
                if let Some(iface) = self.ns_interfaces.get(&(ns.to_owned(), name.clone())) {
                    return (format!("{ns}.{name}"), Some(iface.clone()), None);
                }
                if let Some(alias) = self.ns_aliases.get(&(ns.to_owned(), name.clone())) {
                    return (format!("{ns}.{name}"), None, Some(alias.clone()));
                }
            }
            if let Some(iface) = self.local_interfaces.get(name) {
                return (name.clone(), Some(iface.clone()), None);
            }
            if let Some(alias) = self.local_aliases.get(name) {
                return (name.clone(), None, Some(alias.clone()));
            }
            return (name.clone(), None, None);
        }
        let full = path.join(".");
        for split in 1..path.len() {
            let ns_key = path[..split].join(".");
            let item_key = path[split..].join(".");
            if let Some(iface) = self.ns_interfaces.get(&(ns_key.clone(), item_key.clone())) {
                return (full, Some(iface.clone()), None);
            }
            if let Some(alias) = self.ns_aliases.get(&(ns_key, item_key)) {
                return (full, None, Some(alias.clone()));
            }
        }
        (full, None, None)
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
                let (key_name, _, alias_opt) = self.lookup_interface_or_alias(scope_id, &r.path);
                let alias = alias_opt?;
                if !alias.type_params.is_empty() || !visited.insert(key_name) {
                    return None;
                }
                self.collect_string_keys_rec(&alias.ty, scope_id, out, visited)
            }
            _ => None,
        }
    }
}
