//! React component detection and `mires_react::extern_components!` code emission for `--react`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ast::{
    TsClass, TsConst, TsFunction, TsInterface, TsInterfaceMember, TsLiteral, TsParam, TsPrimitive,
    TsType, TsTypeParam, TsTypeRef,
};

use super::ident::{
    allocate_unique_field_ident, emit_doc_comment, escape_rust_str, is_js_name, qualify_js_name,
    sanitize_type_ident, snake_to_camel, strip_raw_prefix,
};
use super::index::IndexedProgram;
use super::render::EmitContext;
use super::rust_type::{is_react_namespace_ident, MiresBuiltin, RustType, TypePos};
use super::scope::ScopeId;
use super::ts_ops::{
    build_type_param_subst, flatten_union, insert_or_override_member, instantiate_type_alias,
    strip_undefined, substitute_iface_member, substitute_type, substitute_type_ref, unwrap_parens,
};

struct CompoundSubcomponent {
    doc: Option<String>,
    js_name: String,
    props_ty: Option<TsType>,
}

struct ComponentShape {
    props_ty: Option<TsType>,
    compounds: Vec<CompoundSubcomponent>,
}

/// A detected TypeScript React component ready to emit inside `mires_react::extern_components!`.
#[derive(Clone, Debug)]
pub(super) struct DetectedReactComponent {
    pub(super) doc: Option<String>,
    /// Rust-facing base name (before collision disambiguation).
    pub(super) rust_base_name: String,
    /// JavaScript export/property path relative to the current scope's `js_prefix`.
    pub(super) js_name: String,
    pub(super) is_default_export: bool,
    pub(super) props_ty: Option<TsType>,
}

/// Returns `true` when `cls` explicitly extends `React.Component`, `React.PureComponent`, or
/// `PureComponent` (including aliased React namespaces such as `React$1`).
pub(super) fn is_react_class_component(cls: &TsClass, react_namespaces: &BTreeSet<String>) -> bool {
    let Some(ext) = &cls.extends else {
        return false;
    };
    let segs: Vec<&str> = ext.path.iter().map(String::as_str).collect();
    match segs.as_slice() {
        ["PureComponent"] => true,
        [ns, "Component" | "PureComponent"] => is_react_namespace_ident(ns, react_namespaces),
        _ => false,
    }
}

fn is_pascal_case_ident(name: &str) -> bool {
    name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
}

fn strip_react_prefix<'a>(
    path: &'a [String],
    react_namespaces: &BTreeSet<String>,
) -> Option<&'a str> {
    match path {
        [single] => Some(single.as_str()),
        [ns, name] if is_react_namespace_ident(ns, react_namespaces) => Some(name.as_str()),
        _ => None,
    }
}

/// Returns `true` if `ty` is a React element/node return type (`JSX.Element`, `React.ReactElement`,
/// `React.ReactNode`, `React.ReactPortal`, `ReturnType<FunctionComponent>`, or an expanded
/// `ReactNode` union containing a React element/node/portal alongside standard `ReactNode` primitives).
pub(super) fn is_react_element_return_type(
    ty: &TsType,
    react_namespaces: &BTreeSet<String>,
) -> bool {
    let unwrapped = unwrap_parens(ty);
    match unwrapped {
        TsType::Reference(r) => {
            is_react_element_type_ref(r, react_namespaces)
                || is_react_return_type_helper(r, react_namespaces)
        }
        TsType::Array(inner) => is_react_element_return_type(inner, react_namespaces),
        TsType::Union(members) => {
            let mut flat = Vec::new();
            flatten_union(members, &mut flat);
            let mut saw_element = false;
            for m in flat {
                match unwrap_parens(m) {
                    TsType::Reference(r)
                        if is_react_element_type_ref(r, react_namespaces)
                            || is_react_return_type_helper(r, react_namespaces) =>
                    {
                        saw_element = true;
                    }
                    TsType::Reference(r) if is_react_node_container_ref(r, react_namespaces) => {
                        saw_element = true;
                    }
                    TsType::Array(inner)
                        if is_react_element_return_type(inner, react_namespaces) =>
                    {
                        saw_element = true;
                    }
                    TsType::Primitive(
                        TsPrimitive::Null
                        | TsPrimitive::Undefined
                        | TsPrimitive::String
                        | TsPrimitive::Number
                        | TsPrimitive::BigInt
                        | TsPrimitive::Boolean,
                    ) => {}
                    TsType::Literal(TsLiteral::Boolean(false)) => {}
                    _ => return false,
                }
            }
            saw_element
        }
        _ => false,
    }
}

fn is_react_return_type_helper(r: &TsTypeRef, react_namespaces: &BTreeSet<String>) -> bool {
    if r.path.len() == 1 && r.path[0] == "ReturnType" {
        if let Some(TsType::Reference(inner)) = r.type_args.first().map(unwrap_parens) {
            if let Some(name) = strip_react_prefix(&inner.path, react_namespaces) {
                return matches!(
                    name,
                    "FC" | "FunctionComponent" | "VFC" | "VoidFunctionComponent" | "SFC"
                );
            }
        }
    }
    false
}

fn is_react_node_container_ref(r: &TsTypeRef, react_namespaces: &BTreeSet<String>) -> bool {
    if r.path.len() == 1 && matches!(r.path[0].as_str(), "Iterable" | "Promise" | "PromiseLike") {
        if let Some(inner) = r.type_args.first() {
            return is_react_element_return_type(inner, react_namespaces);
        }
    }
    false
}

fn is_react_element_type_ref(r: &TsTypeRef, react_namespaces: &BTreeSet<String>) -> bool {
    let segs: Vec<&str> = r.path.iter().map(String::as_str).collect();
    match segs.as_slice() {
        ["JSX", "Element"] | ["ReactElement"] | ["ReactNode"] | ["ReactPortal"] => true,
        [ns, "JSX", "Element"] => is_react_namespace_ident(ns, react_namespaces),
        [ns, "ReactElement" | "ReactNode" | "ReactPortal"] => {
            is_react_namespace_ident(ns, react_namespaces)
        }
        _ => false,
    }
}

fn default_type_param_subst(params: &[TsTypeParam]) -> BTreeMap<String, TsType> {
    let mut subst = BTreeMap::new();
    for tp in params {
        let replacement = tp
            .default
            .clone()
            .unwrap_or(TsType::Primitive(TsPrimitive::Unknown));
        subst.insert(tp.name.clone(), replacement);
    }
    subst
}

impl IndexedProgram {
    /// Detects a React component (plus any compound sub-components like `Dialog.Trigger`) on a
    /// `const` declaration.
    pub(super) fn detect_const_components(
        &self,
        c: &TsConst,
        scope_id: ScopeId<'_>,
    ) -> Vec<DetectedReactComponent> {
        let allow_fn_shape = is_pascal_case_ident(&c.name) || c.export.is_default();
        let mut visited = BTreeSet::new();
        let Some(shape) =
            self.extract_component_shape(&c.ty, scope_id, allow_fn_shape, &mut visited)
        else {
            return Vec::new();
        };

        let is_default = c.export.is_default();
        let js_target = c.export.js_name(&c.name).to_owned();
        let base_rust = if c.name == "default" {
            "DefaultComponent".to_owned()
        } else {
            sanitize_type_ident(&c.name)
        };

        let mut out = vec![DetectedReactComponent {
            doc: c.doc.clone(),
            rust_base_name: base_rust.clone(),
            js_name: js_target.clone(),
            is_default_export: is_default,
            props_ty: shape.props_ty,
        }];

        // Compound sub-components (e.g. `Dialog.Trigger`) require a named parent export path.
        if !is_default {
            for sub in shape.compounds {
                let compound_js = format!("{js_target}.{}", sub.js_name);
                let sub_rust = format!("{base_rust}{}", sanitize_type_ident(&sub.js_name));
                out.push(DetectedReactComponent {
                    doc: sub.doc,
                    rust_base_name: sub_rust,
                    js_name: compound_js,
                    is_default_export: false,
                    props_ty: sub.props_ty,
                });
            }
        }

        out
    }

    /// Detects a function-declared React component (`export function Card(props: CardProps): JSX.Element`).
    pub(super) fn detect_fn_component(&self, f: &TsFunction) -> Option<DetectedReactComponent> {
        if !(is_pascal_case_ident(&f.name) || f.export.is_default()) {
            return None;
        }
        let ret = f.return_type.as_ref()?;
        if !is_react_element_return_type(ret, &self.react_namespaces) {
            return None;
        }
        let non_this: Vec<&TsParam> = f.params.iter().filter(|p| p.name != "this").collect();
        if non_this.len() > 1 || non_this.iter().any(|p| p.kind.is_rest()) {
            return None;
        }
        let subst = default_type_param_subst(&f.type_params);
        let props_ty = non_this.first().map(|p| {
            if subst.is_empty() {
                p.ty.clone()
            } else {
                substitute_type(&p.ty, &subst)
            }
        });
        let rust_base_name = if f.name == "default" {
            "DefaultComponent".to_owned()
        } else {
            sanitize_type_ident(&f.name)
        };
        Some(DetectedReactComponent {
            doc: f.doc.clone(),
            rust_base_name,
            js_name: f.export.js_name(&f.name).to_owned(),
            is_default_export: f.export.is_default(),
            props_ty,
        })
    }

    /// Detects a class-based React component (`export class Widget extends React.Component<Props>`).
    pub(super) fn detect_class_component(&self, cls: &TsClass) -> Option<DetectedReactComponent> {
        if !is_react_class_component(cls, &self.react_namespaces) {
            return None;
        }
        let ext = cls.extends.as_ref()?;
        let subst = default_type_param_subst(&cls.type_params);
        let props_ty = ext.type_args.first().map(|ty| {
            if subst.is_empty() {
                ty.clone()
            } else {
                substitute_type(ty, &subst)
            }
        });
        let rust_base_name = if cls.name == "default" {
            "DefaultComponent".to_owned()
        } else {
            sanitize_type_ident(&cls.name)
        };
        Some(DetectedReactComponent {
            doc: cls.doc.clone(),
            rust_base_name,
            js_name: cls.export.js_name(&cls.name).to_owned(),
            is_default_export: cls.export.is_default(),
            props_ty,
        })
    }

    fn extract_component_shape(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        allow_fn_shape: bool,
        visited: &mut BTreeSet<String>,
    ) -> Option<ComponentShape> {
        match unwrap_parens(ty) {
            TsType::Reference(r) => {
                if let Some(name) = strip_react_prefix(&r.path, &self.react_namespaces) {
                    match name {
                        "FC"
                        | "FunctionComponent"
                        | "VFC"
                        | "VoidFunctionComponent"
                        | "ComponentType"
                        | "StatelessComponent"
                        | "SFC"
                        | "NamedExoticComponent"
                        | "ExoticComponent"
                        | "ForwardRefExoticComponent"
                        | "JSXElementConstructor" => {
                            return Some(ComponentShape {
                                props_ty: r.type_args.first().cloned(),
                                compounds: Vec::new(),
                            });
                        }
                        "ForwardRefRenderFunction" => {
                            return Some(ComponentShape {
                                props_ty: r.type_args.get(1).cloned(),
                                compounds: Vec::new(),
                            });
                        }
                        "MemoExoticComponent" | "LazyExoticComponent" => {
                            if let Some(inner) = r.type_args.first() {
                                if let Some(found) =
                                    self.extract_component_shape(inner, scope_id, true, visited)
                                {
                                    return Some(found);
                                }
                            }
                            return Some(ComponentShape {
                                props_ty: None,
                                compounds: Vec::new(),
                            });
                        }
                        _ => {}
                    }
                }

                // Follow local type aliases (e.g. `type IconComp = React.ForwardRefExoticComponent<IconProps>`).
                let (key_name, iface_opt, alias_opt) =
                    self.lookup_interface_or_alias(scope_id, &r.path);
                if !visited.insert(key_name.clone()) {
                    return None;
                }
                let result = if let Some(alias) = alias_opt {
                    let subst = build_type_param_subst(&alias.type_params, &r.type_args)
                        .unwrap_or_else(|| default_type_param_subst(&alias.type_params));
                    let instantiated = if subst.is_empty() {
                        alias.ty
                    } else {
                        substitute_type(&alias.ty, &subst)
                    };
                    self.extract_component_shape(&instantiated, scope_id, allow_fn_shape, visited)
                } else if let Some(iface) = iface_opt {
                    let subst = build_type_param_subst(&iface.type_params, &r.type_args)
                        .unwrap_or_else(|| default_type_param_subst(&iface.type_params));
                    let members: Vec<TsInterfaceMember> = if subst.is_empty() {
                        iface.members
                    } else {
                        iface
                            .members
                            .iter()
                            .map(|m| substitute_iface_member(m, &subst))
                            .collect()
                    };
                    let direct = self.extract_component_from_members(
                        &members,
                        scope_id,
                        allow_fn_shape,
                        visited,
                    );
                    if let Some(mut shape) = direct {
                        for ext in &iface.extends {
                            let ext_ref = if subst.is_empty() {
                                ext.clone()
                            } else {
                                substitute_type_ref(ext, &subst)
                            };
                            if let Some(mut base) = self.extract_component_shape(
                                &TsType::Reference(ext_ref),
                                scope_id,
                                allow_fn_shape,
                                visited,
                            ) {
                                shape.compounds.append(&mut base.compounds);
                            }
                        }
                        Some(shape)
                    } else {
                        let mut inherited: Option<ComponentShape> = None;
                        for ext in &iface.extends {
                            let ext_ref = if subst.is_empty() {
                                ext.clone()
                            } else {
                                substitute_type_ref(ext, &subst)
                            };
                            if let Some(mut base) = self.extract_component_shape(
                                &TsType::Reference(ext_ref),
                                scope_id,
                                allow_fn_shape,
                                visited,
                            ) {
                                self.collect_compound_subcomponents(
                                    &members,
                                    scope_id,
                                    visited,
                                    &mut base.compounds,
                                );
                                inherited = Some(base);
                                break;
                            }
                        }
                        inherited
                    }
                } else {
                    None
                };
                visited.remove(&key_name);
                result
            }
            TsType::Function {
                type_params,
                params,
                return_type,
            } if allow_fn_shape => {
                if !is_react_element_return_type(return_type, &self.react_namespaces) {
                    return None;
                }
                let non_this: Vec<&TsParam> = params.iter().filter(|p| p.name != "this").collect();
                if non_this.len() > 1 || non_this.iter().any(|p| p.kind.is_rest()) {
                    return None;
                }
                let subst = default_type_param_subst(type_params);
                let props_ty = non_this.first().map(|p| {
                    if subst.is_empty() {
                        p.ty.clone()
                    } else {
                        substitute_type(&p.ty, &subst)
                    }
                });
                Some(ComponentShape {
                    props_ty,
                    compounds: Vec::new(),
                })
            }
            TsType::Object(members) => {
                self.extract_component_from_members(members, scope_id, allow_fn_shape, visited)
            }
            TsType::Intersection(parts) => {
                let mut overload_props: Vec<TsType> = Vec::new();
                let mut saw_primary = false;
                let mut compounds = Vec::new();
                for part in parts {
                    if let Some(mut shape) =
                        self.extract_component_shape(part, scope_id, allow_fn_shape, visited)
                    {
                        saw_primary = true;
                        if let Some(p) = shape.props_ty {
                            overload_props.push(p);
                        }
                        compounds.append(&mut shape.compounds);
                        continue;
                    }
                    if let TsType::Object(members) = unwrap_parens(part) {
                        self.collect_compound_subcomponents(
                            members,
                            scope_id,
                            visited,
                            &mut compounds,
                        );
                    }
                }
                if !saw_primary {
                    return None;
                }
                let props_ty = match overload_props.len() {
                    0 => None,
                    1 => overload_props.pop(),
                    _ => Some(TsType::Union(overload_props)),
                };
                Some(ComponentShape {
                    props_ty,
                    compounds,
                })
            }
            _ => None,
        }
    }

    fn extract_component_from_members(
        &self,
        members: &[TsInterfaceMember],
        scope_id: ScopeId<'_>,
        allow_fn_shape: bool,
        visited: &mut BTreeSet<String>,
    ) -> Option<ComponentShape> {
        if !allow_fn_shape {
            return None;
        }
        let mut overload_props: Vec<TsType> = Vec::new();
        let mut saw_call = false;
        for m in members {
            if let TsInterfaceMember::CallSignature {
                type_params,
                params,
                return_type,
            } = m
            {
                let Some(ret) = return_type else {
                    continue;
                };
                if !is_react_element_return_type(ret, &self.react_namespaces) {
                    continue;
                }
                let non_this: Vec<&TsParam> = params.iter().filter(|p| p.name != "this").collect();
                if non_this.len() > 1 || non_this.iter().any(|p| p.kind.is_rest()) {
                    continue;
                }
                saw_call = true;
                let subst = default_type_param_subst(type_params);
                if let Some(p) = non_this.first() {
                    let instantiated = if subst.is_empty() {
                        p.ty.clone()
                    } else {
                        substitute_type(&p.ty, &subst)
                    };
                    overload_props.push(instantiated);
                }
            }
        }
        if !saw_call {
            return None;
        }
        let props_ty = match overload_props.len() {
            0 => None,
            1 => overload_props.pop(),
            _ => Some(TsType::Union(overload_props)),
        };
        let mut compounds = Vec::new();
        self.collect_compound_subcomponents(members, scope_id, visited, &mut compounds);
        Some(ComponentShape {
            props_ty,
            compounds,
        })
    }

    fn collect_compound_subcomponents(
        &self,
        members: &[TsInterfaceMember],
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        out: &mut Vec<CompoundSubcomponent>,
    ) {
        for m in members {
            if let TsInterfaceMember::Property { doc, name, ty, .. } = m {
                if !is_pascal_case_ident(name) {
                    continue;
                }
                if let Some(sub_shape) = self.extract_component_shape(ty, scope_id, true, visited) {
                    out.push(CompoundSubcomponent {
                        doc: doc.clone(),
                        js_name: name.clone(),
                        props_ty: sub_shape.props_ty,
                    });
                }
            }
        }
    }

    /// Flattens a React component's props type expression into concrete interface members,
    /// gracefully unwrapping `PropsWithChildren`, `PropsWithoutRef`, `ComponentPropsWithoutRef<T>`,
    /// `Partial`/`Pick`/`Omit`, `T[K]`, conditional/mapped utilities, discriminated unions,
    /// local interfaces/aliases, and `Props & React.RefAttributes<...>` intersections.
    pub(super) fn resolve_react_props_members(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> Vec<TsInterfaceMember> {
        match unwrap_parens(ty) {
            TsType::Object(members) => members.clone(),
            TsType::Intersection(parts) => {
                let mut combined = Vec::new();
                let mut seen_idx = BTreeMap::new();
                for part in parts {
                    for m in self.resolve_react_props_members(part, scope_id, visited) {
                        insert_or_override_member(&mut combined, &mut seen_idx, m);
                    }
                }
                combined
            }
            TsType::Union(arms) => {
                let mut flat = Vec::new();
                flatten_union(arms, &mut flat);
                let mut resolved_arms: Vec<Vec<TsInterfaceMember>> = Vec::new();
                for arm in flat {
                    if matches!(
                        unwrap_parens(arm),
                        TsType::Primitive(
                            TsPrimitive::Null | TsPrimitive::Undefined | TsPrimitive::Never
                        )
                    ) {
                        continue;
                    }
                    let members = self.resolve_react_props_members(arm, scope_id, visited);
                    if !members.is_empty() {
                        resolved_arms.push(members);
                    }
                }
                merge_union_props_members(&resolved_arms)
            }
            TsType::IndexedAccess { .. }
            | TsType::Conditional { .. }
            | TsType::TypeQuery(_)
            | TsType::Mapped { .. } => {
                if let Some(evaluated) = self.eval_ts_type(ty, scope_id, visited, 20) {
                    return self.resolve_react_props_members(&evaluated, scope_id, visited);
                }
                Vec::new()
            }
            TsType::Reference(r) => {
                if let Some(react_name) = strip_react_prefix(&r.path, &self.react_namespaces) {
                    match react_name {
                        "PropsWithChildren" => {
                            let mut members = r
                                .type_args
                                .first()
                                .map(|inner| {
                                    self.resolve_react_props_members(inner, scope_id, visited)
                                })
                                .unwrap_or_default();
                            ensure_prop(
                                &mut members,
                                "children",
                                react_type_ref(&["React", "ReactNode"]),
                                true,
                            );
                            return members;
                        }
                        "PropsWithoutRef" => {
                            return r
                                .type_args
                                .first()
                                .map(|inner| {
                                    self.resolve_react_props_members(inner, scope_id, visited)
                                })
                                .unwrap_or_default();
                        }
                        "PropsWithRef" => {
                            let mut members = r
                                .type_args
                                .first()
                                .map(|inner| {
                                    self.resolve_react_props_members(inner, scope_id, visited)
                                })
                                .unwrap_or_default();
                            ensure_prop(
                                &mut members,
                                "ref",
                                react_type_ref(&["React", "Ref"]),
                                true,
                            );
                            return members;
                        }
                        "RefAttributes" | "ClassAttributes" => {
                            let ref_ty = TsType::Reference(TsTypeRef {
                                path: vec!["React".to_owned(), "Ref".to_owned()],
                                type_args: r.type_args.clone(),
                            });
                            return vec![opt_prop("ref", ref_ty)];
                        }
                        "Attributes" => {
                            return Vec::new();
                        }
                        "ComponentProps" | "ComponentPropsWithRef" => {
                            let mut members = self.resolve_component_props_arg(
                                r.type_args.first(),
                                scope_id,
                                visited,
                            );
                            ensure_prop(
                                &mut members,
                                "ref",
                                react_type_ref(&["React", "Ref"]),
                                true,
                            );
                            return members;
                        }
                        "ComponentPropsWithoutRef" => {
                            return self.resolve_component_props_arg(
                                r.type_args.first(),
                                scope_id,
                                visited,
                            );
                        }
                        name if is_react_html_attributes_name(name) => {
                            return synthesize_react_html_attr_members(name);
                        }
                        _ => {}
                    }
                }

                if r.path.len() == 1 && r.path[0] == "Record" {
                    if let Some(evaluated) = self.eval_ts_type(ty, scope_id, visited, 12) {
                        return self.resolve_react_props_members(&evaluated, scope_id, visited);
                    }
                }

                if r.path.len() == 1 {
                    match r.path[0].as_str() {
                        "Partial" => {
                            let Some(target) = r.type_args.first() else {
                                return Vec::new();
                            };
                            let mut members =
                                self.resolve_react_props_members(target, scope_id, visited);
                            for m in &mut members {
                                match m {
                                    TsInterfaceMember::Property { optional, .. }
                                    | TsInterfaceMember::Method { optional, .. } => {
                                        *optional = true;
                                    }
                                    _ => {}
                                }
                            }
                            return members;
                        }
                        "Required" => {
                            let Some(target) = r.type_args.first() else {
                                return Vec::new();
                            };
                            let mut members =
                                self.resolve_react_props_members(target, scope_id, visited);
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
                            return members;
                        }
                        "Readonly" => {
                            return r
                                .type_args
                                .first()
                                .map(|inner| {
                                    self.resolve_react_props_members(inner, scope_id, visited)
                                })
                                .unwrap_or_default();
                        }
                        "Pick" => {
                            let (Some(target), Some(key_ty)) =
                                (r.type_args.first(), r.type_args.get(1))
                            else {
                                return Vec::new();
                            };
                            let Some(keys) = self.extract_string_literal_keys(
                                key_ty,
                                scope_id,
                                &mut BTreeSet::new(),
                            ) else {
                                return Vec::new();
                            };
                            return self
                                .resolve_react_props_members(target, scope_id, visited)
                                .into_iter()
                                .filter(|m| match m {
                                    TsInterfaceMember::Property { name, .. }
                                    | TsInterfaceMember::Method { name, .. } => keys.contains(name),
                                    _ => false,
                                })
                                .collect();
                        }
                        "Omit" | "DistributiveOmit" => {
                            let (Some(target), Some(key_ty)) =
                                (r.type_args.first(), r.type_args.get(1))
                            else {
                                return Vec::new();
                            };
                            let Some(keys) = self.extract_string_literal_keys(
                                key_ty,
                                scope_id,
                                &mut BTreeSet::new(),
                            ) else {
                                return self.resolve_react_props_members(target, scope_id, visited);
                            };
                            return self
                                .resolve_react_props_members(target, scope_id, visited)
                                .into_iter()
                                .filter(|m| match m {
                                    TsInterfaceMember::Property { name, .. }
                                    | TsInterfaceMember::Method { name, .. } => {
                                        !keys.contains(name)
                                    }
                                    _ => false,
                                })
                                .collect();
                        }
                        _ => {}
                    }
                }

                let (key_name, iface_opt, alias_opt) =
                    self.lookup_interface_or_alias(scope_id, &r.path);
                if !visited.insert(key_name.clone()) {
                    return Vec::new();
                }
                let result = if let Some(iface) = iface_opt {
                    self.flatten_react_props_interface(&iface, &r.type_args, scope_id, visited)
                } else if let Some(alias) = alias_opt {
                    let instantiated =
                        instantiate_type_alias(&alias, &r.type_args).unwrap_or_else(|| {
                            let subst = default_type_param_subst(&alias.type_params);
                            substitute_type(&alias.ty, &subst)
                        });
                    self.resolve_react_props_members(&instantiated, scope_id, visited)
                } else {
                    Vec::new()
                };
                visited.remove(&key_name);
                result
            }
            _ => Vec::new(),
        }
    }

    fn resolve_component_props_arg(
        &self,
        arg: Option<&TsType>,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> Vec<TsInterfaceMember> {
        let Some(raw_arg) = arg else {
            return synthesize_html_tag_attr_members("div");
        };
        let evaluated = self
            .eval_ts_type(raw_arg, scope_id, visited, 16)
            .unwrap_or_else(|| raw_arg.clone());
        match unwrap_parens(&evaluated) {
            TsType::Literal(TsLiteral::String(tag)) => {
                return synthesize_html_tag_attr_members(tag);
            }
            TsType::TypeQuery(segments) => {
                if let Some(const_ty) = self.lookup_const_type(scope_id, segments) {
                    if let Some(shape) =
                        self.extract_component_shape(&const_ty, scope_id, true, visited)
                    {
                        if let Some(props_ty) = shape.props_ty {
                            return self.resolve_react_props_members(&props_ty, scope_id, visited);
                        }
                    }
                }
                if let Some(last) = segments.last() {
                    if is_known_html_or_svg_tag(last) {
                        return synthesize_html_tag_attr_members(last);
                    }
                }
                return synthesize_html_tag_attr_members("div");
            }
            other => {
                if let Some(shape) = self.extract_component_shape(other, scope_id, true, visited) {
                    if let Some(props_ty) = shape.props_ty {
                        return self.resolve_react_props_members(&props_ty, scope_id, visited);
                    }
                }
            }
        }
        synthesize_html_tag_attr_members("div")
    }

    fn flatten_react_props_interface(
        &self,
        iface: &TsInterface,
        type_args: &[TsType],
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> Vec<TsInterfaceMember> {
        let subst = build_type_param_subst(&iface.type_params, type_args)
            .unwrap_or_else(|| default_type_param_subst(&iface.type_params));
        let mut combined = Vec::new();
        let mut seen_idx = BTreeMap::new();

        for base_ref in &iface.extends {
            let inst_base = if subst.is_empty() {
                base_ref.clone()
            } else {
                substitute_type_ref(base_ref, &subst)
            };
            for m in
                self.resolve_react_props_members(&TsType::Reference(inst_base), scope_id, visited)
            {
                insert_or_override_member(&mut combined, &mut seen_idx, m);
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
        combined
    }
}

fn is_react_html_attributes_name(name: &str) -> bool {
    matches!(
        name,
        "HTMLAttributes"
            | "AllHTMLAttributes"
            | "AnchorHTMLAttributes"
            | "ButtonHTMLAttributes"
            | "FormHTMLAttributes"
            | "InputHTMLAttributes"
            | "LabelHTMLAttributes"
            | "SelectHTMLAttributes"
            | "TextareaHTMLAttributes"
            | "ImgHTMLAttributes"
            | "SVGAttributes"
            | "SVGProps"
            | "DetailedHTMLProps"
    )
}

fn is_known_html_or_svg_tag(tag: &str) -> bool {
    matches!(
        tag,
        "a" | "article"
            | "aside"
            | "button"
            | "canvas"
            | "code"
            | "div"
            | "fieldset"
            | "footer"
            | "form"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "header"
            | "hr"
            | "iframe"
            | "img"
            | "input"
            | "label"
            | "li"
            | "main"
            | "nav"
            | "ol"
            | "option"
            | "p"
            | "pre"
            | "section"
            | "select"
            | "span"
            | "svg"
            | "table"
            | "tbody"
            | "td"
            | "textarea"
            | "tfoot"
            | "th"
            | "thead"
            | "tr"
            | "ul"
    )
}

fn opt_prop(name: &str, ty: TsType) -> TsInterfaceMember {
    TsInterfaceMember::Property {
        doc: None,
        name: name.to_owned(),
        ty,
        optional: true,
        readonly: false,
    }
}

fn synthesize_html_tag_attr_members(tag: &str) -> Vec<TsInterfaceMember> {
    let attr_kind = match tag {
        "button" => "ButtonHTMLAttributes",
        "a" => "AnchorHTMLAttributes",
        "input" => "InputHTMLAttributes",
        "textarea" => "TextareaHTMLAttributes",
        "select" => "SelectHTMLAttributes",
        "form" => "FormHTMLAttributes",
        "label" => "LabelHTMLAttributes",
        "img" => "ImgHTMLAttributes",
        "svg" => "SVGAttributes",
        _ => "HTMLAttributes",
    };
    synthesize_react_html_attr_members(attr_kind)
}

fn merge_union_props_members(arms: &[Vec<TsInterfaceMember>]) -> Vec<TsInterfaceMember> {
    if arms.is_empty() {
        return Vec::new();
    }
    if arms.len() == 1 {
        return arms[0].clone();
    }

    struct Acc {
        doc: Option<String>,
        types: Vec<TsType>,
        required_count: usize,
    }

    let mut order: Vec<String> = Vec::new();
    let mut map: BTreeMap<String, Acc> = BTreeMap::new();
    let total_arms = arms.len();

    for arm in arms {
        let mut seen_in_arm = BTreeSet::new();
        for member in arm {
            let (doc, name, ty, optional) = match member {
                TsInterfaceMember::Property {
                    doc,
                    name,
                    ty,
                    optional,
                    ..
                } => (doc.clone(), name.clone(), ty.clone(), *optional),
                TsInterfaceMember::Method {
                    doc,
                    name,
                    type_params,
                    params,
                    return_type,
                    optional,
                } => (
                    doc.clone(),
                    name.clone(),
                    TsType::Function {
                        type_params: type_params.clone(),
                        params: params.clone(),
                        return_type: Box::new(
                            return_type
                                .clone()
                                .unwrap_or(TsType::Primitive(TsPrimitive::Void)),
                        ),
                    },
                    *optional,
                ),
                _ => continue,
            };
            if !seen_in_arm.insert(name.clone()) {
                continue;
            }
            let stripped = strip_undefined(&ty);
            let is_never = matches!(
                unwrap_parens(&stripped),
                TsType::Primitive(TsPrimitive::Never | TsPrimitive::Undefined)
            );
            let entry = map.entry(name.clone()).or_insert_with(|| {
                order.push(name);
                Acc {
                    doc: None,
                    types: Vec::new(),
                    required_count: 0,
                }
            });
            if entry.doc.is_none() && doc.is_some() {
                entry.doc = doc;
            }
            if !is_never {
                entry.types.push(ty);
                if !optional {
                    entry.required_count += 1;
                }
            }
        }
    }

    let mut out = Vec::new();
    for name in order {
        let Some(acc) = map.remove(&name) else {
            continue;
        };
        if acc.types.is_empty() {
            continue;
        }
        let ty = if acc.types.len() == 1 {
            acc.types.into_iter().next().expect("checked len == 1")
        } else {
            TsType::Union(acc.types)
        };
        let optional = acc.required_count < total_arms;
        out.push(TsInterfaceMember::Property {
            doc: acc.doc,
            name,
            ty,
            optional,
            readonly: false,
        });
    }
    out
}

fn react_type_ref(path: &[&str]) -> TsType {
    TsType::Reference(TsTypeRef {
        path: path.iter().map(|s| (*s).to_owned()).collect(),
        type_args: Vec::new(),
    })
}

fn ensure_prop(members: &mut Vec<TsInterfaceMember>, prop_name: &str, ty: TsType, optional: bool) {
    let exists = members.iter().any(|m| {
        matches!(
            m,
            TsInterfaceMember::Property { name, .. } | TsInterfaceMember::Method { name, .. }
                if name == prop_name
        )
    });
    if !exists {
        members.push(TsInterfaceMember::Property {
            doc: None,
            name: prop_name.to_owned(),
            ty,
            optional,
            readonly: false,
        });
    }
}

fn synthesize_react_html_attr_members(name: &str) -> Vec<TsInterfaceMember> {
    let mut out = vec![
        opt_prop("id", TsType::Primitive(TsPrimitive::String)),
        opt_prop("className", TsType::Primitive(TsPrimitive::String)),
        opt_prop("style", react_type_ref(&["React", "CSSProperties"])),
        opt_prop("role", TsType::Primitive(TsPrimitive::String)),
        opt_prop("tabIndex", TsType::Primitive(TsPrimitive::Number)),
        opt_prop("aria-label", TsType::Primitive(TsPrimitive::String)),
        opt_prop("onClick", react_type_ref(&["React", "MouseEventHandler"])),
    ];

    match name {
        "ButtonHTMLAttributes" => {
            out.push(opt_prop(
                "disabled",
                TsType::Primitive(TsPrimitive::Boolean),
            ));
            out.push(opt_prop("type", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("name", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("value", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop(
                "onFocus",
                react_type_ref(&["React", "FocusEventHandler"]),
            ));
            out.push(opt_prop(
                "onBlur",
                react_type_ref(&["React", "FocusEventHandler"]),
            ));
            out.push(opt_prop(
                "onKeyDown",
                react_type_ref(&["React", "KeyboardEventHandler"]),
            ));
        }
        "AnchorHTMLAttributes" => {
            out.push(opt_prop("href", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("target", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("rel", TsType::Primitive(TsPrimitive::String)));
        }
        "InputHTMLAttributes" => {
            out.push(opt_prop("type", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("name", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("value", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop(
                "defaultValue",
                TsType::Primitive(TsPrimitive::String),
            ));
            out.push(opt_prop(
                "placeholder",
                TsType::Primitive(TsPrimitive::String),
            ));
            out.push(opt_prop("checked", TsType::Primitive(TsPrimitive::Boolean)));
            out.push(opt_prop(
                "disabled",
                TsType::Primitive(TsPrimitive::Boolean),
            ));
            out.push(opt_prop(
                "readOnly",
                TsType::Primitive(TsPrimitive::Boolean),
            ));
            out.push(opt_prop(
                "required",
                TsType::Primitive(TsPrimitive::Boolean),
            ));
            out.push(opt_prop(
                "onChange",
                react_type_ref(&["React", "ChangeEventHandler"]),
            ));
            out.push(opt_prop(
                "onFocus",
                react_type_ref(&["React", "FocusEventHandler"]),
            ));
            out.push(opt_prop(
                "onBlur",
                react_type_ref(&["React", "FocusEventHandler"]),
            ));
            out.push(opt_prop(
                "onKeyDown",
                react_type_ref(&["React", "KeyboardEventHandler"]),
            ));
        }
        "TextareaHTMLAttributes" | "SelectHTMLAttributes" => {
            out.push(opt_prop("name", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("value", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop(
                "defaultValue",
                TsType::Primitive(TsPrimitive::String),
            ));
            out.push(opt_prop(
                "disabled",
                TsType::Primitive(TsPrimitive::Boolean),
            ));
            out.push(opt_prop(
                "required",
                TsType::Primitive(TsPrimitive::Boolean),
            ));
            out.push(opt_prop(
                "onChange",
                react_type_ref(&["React", "ChangeEventHandler"]),
            ));
        }
        "FormHTMLAttributes" => {
            out.push(opt_prop("action", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("method", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop(
                "onSubmit",
                react_type_ref(&["React", "FormEventHandler"]),
            ));
        }
        "LabelHTMLAttributes" => {
            out.push(opt_prop("htmlFor", TsType::Primitive(TsPrimitive::String)));
        }
        "ImgHTMLAttributes" => {
            out.push(opt_prop("src", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("alt", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("width", TsType::Primitive(TsPrimitive::Number)));
            out.push(opt_prop("height", TsType::Primitive(TsPrimitive::Number)));
        }
        "SVGAttributes" | "SVGProps" => {
            out.push(opt_prop("width", TsType::Primitive(TsPrimitive::Number)));
            out.push(opt_prop("height", TsType::Primitive(TsPrimitive::Number)));
            out.push(opt_prop("viewBox", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("color", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("fill", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop("stroke", TsType::Primitive(TsPrimitive::String)));
            out.push(opt_prop(
                "strokeWidth",
                TsType::Primitive(TsPrimitive::Number),
            ));
        }
        _ => {}
    }

    if !matches!(name, "InputHTMLAttributes" | "ImgHTMLAttributes") {
        out.push(opt_prop(
            "children",
            react_type_ref(&["React", "ReactNode"]),
        ));
    }
    out
}

impl<'a> EmitContext<'a> {
    /// Emits one detected React component declaration into `mires_react::extern_components!`.
    #[expect(
        clippy::too_many_arguments,
        reason = "component emission requires explicit scope, module, prefix, and name tracking"
    )]
    pub(super) fn emit_react_component(
        &mut self,
        out: &mut String,
        comp: &DetectedReactComponent,
        scope_id: ScopeId<'_>,
        scope_module: Option<&str>,
        js_prefix: Option<&str>,
        indent: usize,
        used_type_ns: &mut BTreeSet<String>,
    ) -> bool {
        let use_default_attr =
            comp.is_default_export && scope_module.is_some() && js_prefix.is_none();
        let js_path = qualify_js_name(js_prefix, &comp.js_name);
        if !use_default_attr && !is_js_name(&js_path) {
            self.sink.warnings.push(format!(
                "skipped React component `{js_path}`: not a valid JS identifier path"
            ));
            return false;
        }

        let rust_ident = allocate_component_ident(&comp.rust_base_name, used_type_ns);
        let pad = " ".repeat(indent);

        let raw_members = comp
            .props_ty
            .as_ref()
            .map(|ty| {
                self.program
                    .resolve_react_props_members(ty, scope_id, &mut BTreeSet::new())
            })
            .unwrap_or_default();

        let empty_params = BTreeSet::new();
        let mut seen_js_keys = BTreeSet::new();
        let mut used_prop_idents: BTreeSet<String> = ["build", "__mires_spread"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut props: Vec<(Option<String>, Option<String>, String, String)> = Vec::new();

        for member in &raw_members {
            let (name, ty, optional) = match member {
                TsInterfaceMember::Property {
                    name, ty, optional, ..
                } => (name.as_str(), ty.clone(), *optional),
                TsInterfaceMember::Method {
                    name,
                    type_params,
                    params,
                    return_type,
                    optional,
                    ..
                } => (
                    name.as_str(),
                    TsType::Function {
                        type_params: type_params.clone(),
                        params: params.clone(),
                        return_type: Box::new(
                            return_type
                                .clone()
                                .unwrap_or(TsType::Primitive(TsPrimitive::Void)),
                        ),
                    },
                    *optional,
                ),
                TsInterfaceMember::IndexSignature { .. }
                | TsInterfaceMember::CallSignature { .. }
                | TsInterfaceMember::ConstructSignature { .. } => continue,
            };

            // `key` is reserved by React & handled automatically by `rsx!`.
            if name == "key" || !seen_js_keys.insert(name.to_owned()) {
                continue;
            }

            let rust_param = allocate_unique_field_ident(name, &mut used_prop_idents);
            let allowed_values_doc = self
                .program
                .extract_resolved_string_literal_union(&ty, scope_id)
                .map(|(lits, _)| {
                    let formatted: Vec<String> =
                        lits.into_iter().map(|s| format!("`\"{s}\"`")).collect();
                    format!("Allowed values: {}", formatted.join(" | "))
                });
            let mut mapped_ty = self
                .program
                .map_type(
                    &ty,
                    TypePos::ReactProp,
                    scope_id,
                    &empty_params,
                    None,
                    Some(&mut self.sink),
                )
                .non_unit_or_js_value();
            // React `children` props commonly use render-prop unions (`ReactNode | ((bag) => ReactNode)`)
            // or `any`/`unknown`; mapping degraded `JsValue` children to `mires_react::ReactNode` keeps
            // `<Comp>...</Comp>` ergonomic in `rsx!` while still allowing `JsValue` via `IntoReactNode`.
            if name == "children" {
                mapped_ty = promote_degraded_children_to_react_node(mapped_ty);
            }
            if optional {
                mapped_ty = mapped_ty.option_wrap();
            }
            let raw = strip_raw_prefix(&rust_param);
            let rename_attr = if snake_to_camel(raw) != name {
                Some(format!("rename = \"{}\"", escape_rust_str(name)))
            } else {
                None
            };
            let rendered_ty = self.program.render_type(scope_id, &mapped_ty);
            props.push((allowed_values_doc, rename_attr, rust_param, rendered_ty));
        }

        emit_doc_comment(out, comp.doc.as_deref(), indent);
        if use_default_attr {
            let _ = writeln!(out, "{pad}#[js(default)]");
        } else if js_path != rust_ident {
            let _ = writeln!(out, "{pad}#[js(name = \"{}\")]", escape_rust_str(&js_path));
        }

        if props.is_empty() {
            let _ = writeln!(out, "{pad}pub fn {rust_ident}();\n");
        } else {
            let _ = writeln!(out, "{pad}pub fn {rust_ident}(");
            for (allowed_doc, rename_attr, param_ident, ty_str) in props {
                if let Some(doc) = allowed_doc {
                    let _ = writeln!(out, "{pad}    /// {doc}");
                }
                if let Some(rename) = rename_attr {
                    let _ = writeln!(out, "{pad}    #[js({rename})]");
                }
                let _ = writeln!(out, "{pad}    {param_ident}: {ty_str},");
            }
            let _ = writeln!(out, "{pad});\n");
        }
        true
    }
}

fn promote_degraded_children_to_react_node(ty: RustType) -> RustType {
    let react_node = || RustType::Named {
        path: "mires_react::ReactNode".to_owned(),
        args: Vec::new(),
    };
    match ty {
        RustType::Mires(MiresBuiltin::JsValue) => react_node(),
        RustType::Option(inner)
            if matches!(inner.as_ref(), RustType::Mires(MiresBuiltin::JsValue)) =>
        {
            RustType::Option(Box::new(react_node()))
        }
        other => other,
    }
}

fn allocate_component_ident(base: &str, used: &mut BTreeSet<String>) -> String {
    if used.insert(base.to_owned()) {
        return base.to_owned();
    }
    let comp_candidate = format!("{base}Component");
    if used.insert(comp_candidate.clone()) {
        return comp_candidate;
    }
    let mut n = 2usize;
    loop {
        let candidate = format!("{base}{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}
