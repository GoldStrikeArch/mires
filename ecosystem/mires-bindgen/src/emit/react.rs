//! React component detection and `mires_react::extern_components!` code emission for `--react`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ast::{
    TsClass, TsConst, TsFunction, TsInterface, TsInterfaceMember, TsLiteral, TsParam, TsPrimitive,
    TsType, TsTypeParam, TsTypeRef,
};

use super::ident::{
    allocate_unique_field_ident, emit_doc_comment, escape_rust_str, format_generics, is_js_name,
    qualify_js_name, sanitize_type_ident, sanitize_type_params_with_renames, snake_to_camel,
    strip_raw_prefix,
};
use super::index::IndexedProgram;
use super::render::{EmitContext, ScopeEmitCtx};
use super::rust_type::{is_react_namespace_ident, MiresBuiltin, RustType, TypePos};
use super::scope::ScopeId;
use super::ts_ops::{
    build_type_param_subst, flatten_union, insert_or_override_member, instantiate_type_alias,
    is_string_branded_intersection, merge_union_object_members, strip_undefined,
    substitute_iface_member, substitute_type, substitute_type_ref, unwrap_parens,
};
use super::type_map::{LocalTypeDef, VisitedGuard};

const MAX_COMPOUND_DEPTH: usize = 6;

/// Resolved props representation for a detected React component.
///
/// Makes the illegal combination of a concrete props type alongside an untyped wrapper
/// diagnostic unrepresentable.
#[derive(Clone, Debug)]
pub(super) enum PropsSpec {
    /// Component explicitly accepts no props parameter (e.g. `() => JSX.Element`).
    None,
    /// Component arrived via a bare React wrapper (`FC`, `ForwardRefExoticComponent`, ...) without
    /// props type arguments; emits a zero-prop binding with a diagnostic warning.
    UntypedWrapper(&'static str),
    /// Component takes props described by the given TypeScript type expression.
    Typed(TsType),
}

impl PropsSpec {
    pub(super) fn from_option(props: Option<TsType>) -> Self {
        match props {
            Some(ty) => Self::Typed(ty),
            None => Self::None,
        }
    }

    pub(super) fn from_wrapper_arg(props: Option<TsType>, wrapper: &'static str) -> Self {
        match props {
            Some(ty) => Self::Typed(ty),
            None => Self::UntypedWrapper(wrapper),
        }
    }

    pub(super) fn as_typed(&self) -> Option<&TsType> {
        match self {
            Self::Typed(ty) => Some(ty),
            Self::None | Self::UntypedWrapper(_) => None,
        }
    }

    pub(super) fn substitute(self, subst: &BTreeMap<String, TsType>) -> Self {
        if subst.is_empty() {
            return self;
        }
        match self {
            Self::Typed(ty) => Self::Typed(substitute_type(&ty, subst)),
            other @ (Self::None | Self::UntypedWrapper(_)) => other,
        }
    }

    /// Merges two overloaded call signatures' props specifications.
    pub(super) fn merge_overload(self, other: Self) -> Self {
        match (self, other) {
            (Self::Typed(a), Self::Typed(b)) => Self::Typed(TsType::Union(vec![a, b])),
            (Self::Typed(a), _) | (_, Self::Typed(a)) => Self::Typed(a),
            (Self::UntypedWrapper(w), _) | (Self::None, Self::UntypedWrapper(w)) => {
                Self::UntypedWrapper(w)
            }
            (Self::None, Self::None) => Self::None,
        }
    }
}

/// Generic parameters and props specification of a single renderable React component.
#[derive(Clone, Debug)]
pub(super) struct ComponentSig {
    pub(super) type_params: Vec<TsTypeParam>,
    pub(super) props: PropsSpec,
    /// Literal-value sets from defaulted finite-literal-union generic parameters (e.g.
    /// `<Variant extends 'outlined' | 'filled' | 'standard' = 'outlined'>`). Any discriminated
    /// union prop whose values are covered by one of these sets is emitted optional so callers
    /// need not supply the defaulted discriminant explicitly.
    pub(super) defaulted_discriminants: Vec<BTreeSet<String>>,
}

impl ComponentSig {
    pub(super) fn new(type_params: Vec<TsTypeParam>, props: PropsSpec) -> Self {
        Self {
            type_params,
            props,
            defaulted_discriminants: Vec::new(),
        }
    }

    pub(super) fn with_discriminants(
        type_params: Vec<TsTypeParam>,
        props: PropsSpec,
        defaulted_discriminants: Vec<BTreeSet<String>>,
    ) -> Self {
        Self {
            type_params,
            props,
            defaulted_discriminants,
        }
    }

    fn untyped(wrapper: &'static str) -> Self {
        Self {
            type_params: Vec::new(),
            props: PropsSpec::UntypedWrapper(wrapper),
            defaulted_discriminants: Vec::new(),
        }
    }
}

/// Whether an exported React symbol is directly renderable or a namespace-only compound bundle
/// (`Dialog = { Root, Trigger }`, `motion = { div, button }`).
#[derive(Clone, Debug)]
pub(super) enum ComponentRoot {
    /// Non-callable container object exposing renderable compound sub-components.
    BundleOnly,
    /// Directly renderable component with its generic parameters and props specification.
    Callable(ComponentSig),
}

impl ComponentRoot {
    pub(super) fn is_callable(&self) -> bool {
        matches!(self, Self::Callable(_))
    }

    pub(super) fn as_callable(&self) -> Option<&ComponentSig> {
        match self {
            Self::Callable(sig) => Some(sig),
            Self::BundleOnly => None,
        }
    }
}

/// Whether bare JSX-returning call signatures/functions should be treated as components.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FnShapePolicy {
    /// Only explicit React wrappers (`React.FC`, `ForwardRefExoticComponent`, ...) and compound bundles.
    WrappersOnly,
    /// Also recognize bare JSX-returning functions and callable interfaces.
    AllowCallables,
}

/// JavaScript export binding of a detected React component relative to the active scope.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum ComponentExport {
    /// Named export or dotted compound member relative to the current scope's `js_prefix`.
    Named(String),
    /// Default export of the current module (falls back to `"default"` if global or namespaced).
    Default,
}

impl ComponentExport {
    pub(super) fn from_export_kind(export: &crate::ast::ExportKind, declared_name: &str) -> Self {
        if export.is_default() {
            Self::Default
        } else {
            Self::Named(export.js_name(declared_name).to_owned())
        }
    }

    pub(super) fn is_default(&self) -> bool {
        matches!(self, Self::Default)
    }

    pub(super) fn js_name(&self) -> &str {
        match self {
            Self::Named(name) => name.as_str(),
            Self::Default => "default",
        }
    }
}

struct CompoundSubcomponent {
    doc: Option<String>,
    /// Dotted JS property segments relative to the parent export (e.g. `["Field", "Label"]`).
    js_segments: Vec<String>,
    sig: ComponentSig,
}

struct ComponentShape {
    root: ComponentRoot,
    compounds: Vec<CompoundSubcomponent>,
}

impl ComponentShape {
    fn callable(sig: ComponentSig) -> Self {
        Self {
            root: ComponentRoot::Callable(sig),
            compounds: Vec::new(),
        }
    }
}

/// Accumulator for merging callable signatures across `TsType::Intersection` branches.
enum IntersectionRootAcc {
    None,
    Single(ComponentSig),
    Overloaded {
        overload_props: Vec<TsType>,
        untyped_wrapper: Option<&'static str>,
    },
}

impl IntersectionRootAcc {
    fn push_callable(&mut self, sig: ComponentSig) {
        let instantiate_props = |s: ComponentSig| -> (Option<TsType>, Option<&'static str>) {
            let subst = default_type_param_subst(&s.type_params);
            match s.props.substitute(&subst) {
                PropsSpec::Typed(ty) => (Some(ty), None),
                PropsSpec::UntypedWrapper(w) => (None, Some(w)),
                PropsSpec::None => (None, None),
            }
        };

        let prev = std::mem::replace(self, Self::None);
        *self = match prev {
            Self::None => Self::Single(sig),
            Self::Single(first) => {
                let (first_prop, first_wrapper) = instantiate_props(first);
                let (next_prop, next_wrapper) = instantiate_props(sig);
                let mut overload_props = Vec::new();
                if let Some(p) = first_prop {
                    overload_props.push(p);
                }
                if let Some(p) = next_prop {
                    overload_props.push(p);
                }
                Self::Overloaded {
                    overload_props,
                    untyped_wrapper: first_wrapper.or(next_wrapper),
                }
            }
            Self::Overloaded {
                mut overload_props,
                mut untyped_wrapper,
            } => {
                let (next_prop, next_wrapper) = instantiate_props(sig);
                if untyped_wrapper.is_none() {
                    untyped_wrapper = next_wrapper;
                }
                if let Some(p) = next_prop {
                    overload_props.push(p);
                }
                Self::Overloaded {
                    overload_props,
                    untyped_wrapper,
                }
            }
        };
    }

    fn finish(self) -> ComponentRoot {
        match self {
            Self::None => ComponentRoot::BundleOnly,
            Self::Single(sig) => ComponentRoot::Callable(sig),
            Self::Overloaded {
                mut overload_props,
                untyped_wrapper,
            } => {
                let props = match overload_props.len() {
                    0 => match untyped_wrapper {
                        Some(w) => PropsSpec::UntypedWrapper(w),
                        None => PropsSpec::None,
                    },
                    1 => PropsSpec::Typed(overload_props.pop().expect("checked len == 1")),
                    _ => PropsSpec::Typed(TsType::Union(overload_props)),
                };
                ComponentRoot::Callable(ComponentSig::new(Vec::new(), props))
            }
        }
    }
}

/// HTML/SVG prop mixin inferred from `React.*HTMLAttributes` / `SVGProps` / `ComponentProps*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DetectedPropsMixin {
    Html,
    HtmlTag(&'static str),
    Svg,
}

impl DetectedPropsMixin {
    fn render_arg(self) -> String {
        match self {
            Self::Html => "html".to_owned(),
            Self::HtmlTag(tag) => format!("html = \"{tag}\""),
            Self::Svg => "svg".to_owned(),
        }
    }
}

/// A detected TypeScript React component ready to emit inside `mires_react::extern_components!`.
#[derive(Clone, Debug)]
pub(super) struct DetectedReactComponent {
    pub(super) doc: Option<String>,
    /// Rust-facing base name (before collision disambiguation).
    pub(super) rust_base_name: String,
    pub(super) export: ComponentExport,
    /// Relative dotted compound path under the root export (e.g. `Some("div")` for `motion.div`,
    /// `Some("Field.Label")` for `Form.Field.Label`), or `None` for the root component itself.
    pub(super) compound_path: Option<String>,
    pub(super) sig: ComponentSig,
}

struct EmittedReactProp {
    allowed_values_doc: Option<String>,
    rename_attr: Option<String>,
    param_ident: String,
    mapped_ty: RustType,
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

fn to_pascal_component_segment(raw: &str) -> String {
    let cleaned = sanitize_type_ident(raw);
    let stripped = strip_raw_prefix(&cleaned);
    let mut chars = stripped.chars();
    match chars.next() {
        Some(first) if first.is_ascii_lowercase() => {
            let mut out = String::with_capacity(stripped.len());
            out.push(first.to_ascii_uppercase());
            out.push_str(chars.as_str());
            out
        }
        _ => cleaned,
    }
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
                || is_react_node_container_ref(r, react_namespaces)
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
        ["JSX", "Element"]
        | ["ReactElement"]
        | ["ReactNode"]
        | ["AwaitedReactNode"]
        | ["ReactPortal"]
        | ["ReactFragment"] => true,
        [ns, "JSX", "Element"] => is_react_namespace_ident(ns, react_namespaces),
        [ns, "ReactElement" | "ReactNode" | "AwaitedReactNode" | "ReactPortal" | "ReactFragment"] => {
            is_react_namespace_ident(ns, react_namespaces)
        }
        _ => false,
    }
}

pub(super) fn default_type_param_subst(params: &[TsTypeParam]) -> BTreeMap<String, TsType> {
    let mut subst = BTreeMap::new();
    for tp in params {
        let replacement = tp
            .default
            .as_ref()
            .map(|d| {
                if subst.is_empty() {
                    d.clone()
                } else {
                    substitute_type(d, &subst)
                }
            })
            .unwrap_or(TsType::Primitive(TsPrimitive::Unknown));
        subst.insert(tp.name.clone(), replacement);
    }
    subst
}

fn is_react_element_type_constraint(
    constraint: Option<&TsType>,
    react_namespaces: &BTreeSet<String>,
) -> bool {
    let Some(ty) = constraint.map(unwrap_parens) else {
        return false;
    };
    match ty {
        TsType::Reference(r) => strip_react_prefix(&r.path, react_namespaces)
            .is_some_and(|n| matches!(n, "ElementType" | "JSXElementConstructor")),
        TsType::KeyOf(inner) => match unwrap_parens(inner) {
            TsType::Reference(r) => {
                let segs: Vec<&str> = r.path.iter().map(String::as_str).collect();
                matches!(segs.as_slice(), ["JSX", "IntrinsicElements"])
                    || matches!(
                        segs.as_slice(),
                        [ns, "JSX", "IntrinsicElements"]
                            if is_react_namespace_ident(ns, react_namespaces)
                    )
            }
            _ => false,
        },
        TsType::Union(arms) => arms
            .iter()
            .any(|a| is_react_element_type_constraint(Some(a), react_namespaces)),
        _ => false,
    }
}

impl IndexedProgram {
    /// Detects a React component (plus any compound sub-components like `Dialog.Trigger`,
    /// `Form.Field.Label`, default-export compounds `Form.Item`, and non-callable namespace-object
    /// component bundles like `Dialog = { Root, Trigger }` or `motion = { div, button }`).
    pub(super) fn detect_const_components(
        &self,
        c: &TsConst,
        scope_id: ScopeId<'_>,
    ) -> Vec<DetectedReactComponent> {
        let fn_policy = if is_pascal_case_ident(&c.name) || c.export.is_default() {
            FnShapePolicy::AllowCallables
        } else {
            FnShapePolicy::WrappersOnly
        };
        let mut visited = BTreeSet::new();
        let Some(shape) = self.extract_component_shape(&c.ty, scope_id, fn_policy, &mut visited, 0)
        else {
            return Vec::new();
        };

        let export = ComponentExport::from_export_kind(&c.export, &c.name);
        let js_target = export.js_name().to_owned();
        let base_rust = if c.name == "default" {
            "DefaultComponent".to_owned()
        } else {
            to_pascal_component_segment(&c.name)
        };

        let mut out = Vec::new();
        if let ComponentRoot::Callable(sig) = shape.root {
            out.push(DetectedReactComponent {
                doc: c.doc.clone(),
                rust_base_name: base_rust.clone(),
                export,
                compound_path: None,
                sig,
            });
        }

        // Emit compound sub-components for both named (`Dialog.Trigger`, `motion.div`,
        // `Form.Field.Label`) and default (`default.Item`, `default.Field.Label`) exports.
        for sub in shape.compounds {
            let rel_path = sub.js_segments.join(".");
            let compound_js = format!("{js_target}.{rel_path}");
            let mut sub_rust = base_rust.clone();
            for seg in &sub.js_segments {
                sub_rust.push_str(&to_pascal_component_segment(seg));
            }
            out.push(DetectedReactComponent {
                doc: sub.doc,
                rust_base_name: sub_rust,
                export: ComponentExport::Named(compound_js),
                compound_path: Some(rel_path),
                sig: sub.sig,
            });
        }

        out
    }

    /// Detects a function-declared React component (`export function Card(props: CardProps): JSX.Element`).
    pub(super) fn detect_fn_component(
        &self,
        f: &TsFunction,
        scope_id: ScopeId<'_>,
    ) -> Option<DetectedReactComponent> {
        if !(is_pascal_case_ident(&f.name) || f.export.is_default()) {
            return None;
        }
        let ret = f.return_type.as_ref()?;
        let sig = self.extract_fn_component_sig(&f.type_params, &f.params, ret, scope_id)?;
        let rust_base_name = if f.name == "default" {
            "DefaultComponent".to_owned()
        } else {
            sanitize_type_ident(&f.name)
        };
        Some(DetectedReactComponent {
            doc: f.doc.clone(),
            rust_base_name,
            export: ComponentExport::from_export_kind(&f.export, &f.name),
            compound_path: None,
            sig,
        })
    }

    /// Detects a class-based React component (`export class Widget extends React.Component<Props>`).
    pub(super) fn detect_class_component(
        &self,
        cls: &TsClass,
        scope_id: ScopeId<'_>,
    ) -> Option<DetectedReactComponent> {
        if !is_react_class_component(cls, &self.react_namespaces) {
            return None;
        }
        let ext = cls.extends.as_ref()?;
        let (kept_params, subst, discriminants) =
            self.split_component_type_params(&cls.type_params, scope_id);
        let props = PropsSpec::from_option(ext.type_args.first().cloned()).substitute(&subst);
        let rust_base_name = if cls.name == "default" {
            "DefaultComponent".to_owned()
        } else {
            sanitize_type_ident(&cls.name)
        };
        Some(DetectedReactComponent {
            doc: cls.doc.clone(),
            rust_base_name,
            export: ComponentExport::from_export_kind(&cls.export, &cls.name),
            compound_path: None,
            sig: ComponentSig::with_discriminants(kept_params, props, discriminants),
        })
    }

    /// Splits component type parameters into non-defaulted data generics to preserve on
    /// `extern_components!` and defaulted or polymorphic (`React.ElementType` /
    /// `keyof JSX.IntrinsicElements`) parameters to substitute. When a defaulted parameter has a
    /// finite union of literals as its constraint (`<V extends 'outlined' | 'filled' = 'outlined'>`),
    /// substitutes the full constraint union so props from every arm remain available, and records
    /// the discriminant literal set so the discriminant prop becomes optional.
    fn split_component_type_params(
        &self,
        params: &[TsTypeParam],
        scope_id: ScopeId<'_>,
    ) -> (
        Vec<TsTypeParam>,
        BTreeMap<String, TsType>,
        Vec<BTreeSet<String>>,
    ) {
        let mut kept = Vec::new();
        let mut subst = BTreeMap::new();
        let mut defaulted_discriminants = Vec::new();
        for tp in params {
            if tp.default.is_some()
                || is_react_element_type_constraint(tp.constraint.as_ref(), &self.react_namespaces)
            {
                if tp.default.is_some() {
                    if let Some(constraint) = &tp.constraint {
                        let resolved_constraint = if subst.is_empty() {
                            constraint.clone()
                        } else {
                            substitute_type(constraint, &subst)
                        };
                        if let Some((union_ty, lit_keys)) =
                            self.extract_finite_literal_union(&resolved_constraint, scope_id)
                        {
                            subst.insert(tp.name.clone(), union_ty);
                            defaulted_discriminants.push(lit_keys);
                            continue;
                        }
                    }
                }
                let replacement = tp
                    .default
                    .as_ref()
                    .map(|d| {
                        if subst.is_empty() {
                            d.clone()
                        } else {
                            substitute_type(d, &subst)
                        }
                    })
                    .unwrap_or(TsType::Primitive(TsPrimitive::Unknown));
                subst.insert(tp.name.clone(), replacement);
            } else {
                kept.push(tp.clone());
            }
        }
        (kept, subst, defaulted_discriminants)
    }

    /// Extracts a finite union of `>= 2` string/number/boolean literals (resolving aliases such as
    /// `type TextFieldVariants = 'outlined' | 'filled' | 'standard'`), returning the normalized
    /// union `TsType` and the set of canonical literal labels.
    fn extract_finite_literal_union(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
    ) -> Option<(TsType, BTreeSet<String>)> {
        let resolved = self
            .eval_ts_type(ty, scope_id, &mut BTreeSet::new(), 16)
            .unwrap_or_else(|| ty.clone());
        let TsType::Union(members) = unwrap_parens(&resolved) else {
            return None;
        };
        let mut flat = Vec::new();
        flatten_union(members, &mut flat);
        let mut keys = BTreeSet::new();
        let mut arms = Vec::new();
        for m in flat {
            match unwrap_parens(m) {
                TsType::Primitive(
                    TsPrimitive::Null | TsPrimitive::Undefined | TsPrimitive::Never,
                ) => continue,
                lit_ty @ TsType::Literal(lit) => {
                    let key = match lit {
                        TsLiteral::String(s) => format!("s:{s}"),
                        TsLiteral::Number(n) => format!("n:{n}"),
                        TsLiteral::Boolean(b) => format!("b:{b}"),
                    };
                    if keys.insert(key) {
                        arms.push(lit_ty.clone());
                    }
                }
                _ => return None,
            }
        }
        if (2..=32).contains(&arms.len()) {
            Some((TsType::Union(arms), keys))
        } else {
            None
        }
    }

    fn extract_fn_component_sig(
        &self,
        type_params: &[TsTypeParam],
        params: &[TsParam],
        return_type: &TsType,
        scope_id: ScopeId<'_>,
    ) -> Option<ComponentSig> {
        if !is_react_element_return_type(return_type, &self.react_namespaces) {
            return None;
        }
        let non_this: Vec<&TsParam> = params.iter().filter(|p| p.name != "this").collect();
        if non_this.len() > 1 || non_this.iter().any(|p| p.kind.is_rest()) {
            return None;
        }
        let (kept_params, subst, discriminants) =
            self.split_component_type_params(type_params, scope_id);
        let props =
            PropsSpec::from_option(non_this.first().map(|p| p.ty.clone())).substitute(&subst);
        Some(ComponentSig::with_discriminants(
            kept_params,
            props,
            discriminants,
        ))
    }

    fn extract_component_shape(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        fn_policy: FnShapePolicy,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<ComponentShape> {
        if depth > MAX_COMPOUND_DEPTH {
            return None;
        }
        match unwrap_parens(ty) {
            TsType::Reference(r) => {
                if let Some(shape) =
                    self.extract_react_wrapper_component_shape(r, scope_id, visited, depth)
                {
                    return Some(shape);
                }
                self.extract_local_type_component_shape(r, scope_id, fn_policy, visited, depth)
            }
            TsType::Function {
                type_params,
                params,
                return_type,
            } if fn_policy == FnShapePolicy::AllowCallables => self
                .extract_fn_component_sig(type_params, params, return_type, scope_id)
                .map(ComponentShape::callable),
            TsType::Object(members) => {
                self.extract_component_from_members(members, scope_id, fn_policy, visited, depth)
            }
            TsType::Mapped { .. } => {
                let evaluated = self.eval_ts_type(ty, scope_id, visited, 12)?;
                self.extract_component_shape(&evaluated, scope_id, fn_policy, visited, depth)
            }
            TsType::Intersection(parts) => self
                .extract_intersection_component_shape(parts, scope_id, fn_policy, visited, depth),
            _ => None,
        }
    }

    fn extract_react_wrapper_component_shape(
        &self,
        r: &TsTypeRef,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<ComponentShape> {
        let name = strip_react_prefix(&r.path, &self.react_namespaces)?;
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
                let props = PropsSpec::from_wrapper_arg(
                    r.type_args.first().cloned(),
                    static_react_wrapper_name(name),
                );
                Some(ComponentShape::callable(ComponentSig::new(
                    Vec::new(),
                    props,
                )))
            }
            "ForwardRefRenderFunction" => {
                let props = PropsSpec::from_wrapper_arg(
                    r.type_args.get(1).cloned(),
                    "ForwardRefRenderFunction",
                );
                Some(ComponentShape::callable(ComponentSig::new(
                    Vec::new(),
                    props,
                )))
            }
            "MemoExoticComponent" | "LazyExoticComponent" => {
                if let Some(inner) = r.type_args.first() {
                    if let Some(found) = self.extract_component_shape(
                        inner,
                        scope_id,
                        FnShapePolicy::AllowCallables,
                        visited,
                        depth,
                    ) {
                        return Some(found);
                    }
                }
                Some(ComponentShape::callable(ComponentSig::untyped(
                    static_react_wrapper_name(name),
                )))
            }
            _ => None,
        }
    }

    /// Follows local type aliases & interfaces (e.g. `type IconComp = ForwardRefExoticComponent<...>`
    /// or `interface DialogBundle { Root: FC<...>; Trigger: FC<...> }`).
    fn extract_local_type_component_shape(
        &self,
        r: &TsTypeRef,
        scope_id: ScopeId<'_>,
        fn_policy: FnShapePolicy,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<ComponentShape> {
        let (key_name, def) = self.lookup_interface_or_alias(scope_id, &r.path)?;
        let mut guard = VisitedGuard::enter(visited, key_name)?;
        match def {
            LocalTypeDef::TypeAlias(alias) => {
                let subst = build_type_param_subst(&alias.type_params, &r.type_args)
                    .unwrap_or_else(|| default_type_param_subst(&alias.type_params));
                let instantiated = if subst.is_empty() {
                    alias.ty
                } else {
                    substitute_type(&alias.ty, &subst)
                };
                self.extract_component_shape(
                    &instantiated,
                    scope_id,
                    fn_policy,
                    guard.set_mut(),
                    depth,
                )
            }
            LocalTypeDef::Interface(iface) => {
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
                    fn_policy,
                    guard.set_mut(),
                    depth,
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
                            fn_policy,
                            guard.set_mut(),
                            depth,
                        ) {
                            if !shape.root.is_callable() && base.root.is_callable() {
                                shape.root = base.root;
                            }
                            shape.compounds.append(&mut base.compounds);
                        }
                    }
                    Some(shape)
                } else {
                    for ext in &iface.extends {
                        let ext_ref = if subst.is_empty() {
                            ext.clone()
                        } else {
                            substitute_type_ref(ext, &subst)
                        };
                        if let Some(mut base) = self.extract_component_shape(
                            &TsType::Reference(ext_ref),
                            scope_id,
                            fn_policy,
                            guard.set_mut(),
                            depth,
                        ) {
                            self.collect_compound_subcomponents(
                                &members,
                                scope_id,
                                guard.set_mut(),
                                depth,
                                &mut base.compounds,
                            );
                            return Some(base);
                        }
                    }
                    None
                }
            }
        }
    }

    fn extract_intersection_component_shape(
        &self,
        parts: &[TsType],
        scope_id: ScopeId<'_>,
        fn_policy: FnShapePolicy,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<ComponentShape> {
        let mut root_acc = IntersectionRootAcc::None;
        let mut compounds = Vec::new();
        for part in parts {
            if let Some(mut shape) =
                self.extract_component_shape(part, scope_id, fn_policy, visited, depth)
            {
                if let ComponentRoot::Callable(sig) = shape.root {
                    root_acc.push_callable(sig);
                }
                compounds.append(&mut shape.compounds);
                continue;
            }
            if let TsType::Object(members) = unwrap_parens(part) {
                self.collect_compound_subcomponents(
                    members,
                    scope_id,
                    visited,
                    depth,
                    &mut compounds,
                );
            }
        }
        let root = root_acc.finish();
        if !root.is_callable() && compounds.is_empty() {
            return None;
        }
        Some(ComponentShape { root, compounds })
    }

    fn extract_component_from_members(
        &self,
        members: &[TsInterfaceMember],
        scope_id: ScopeId<'_>,
        fn_policy: FnShapePolicy,
        visited: &mut BTreeSet<String>,
        depth: usize,
    ) -> Option<ComponentShape> {
        let mut raw_calls: Vec<(&[TsTypeParam], Option<&TsType>)> = Vec::new();
        if fn_policy == FnShapePolicy::AllowCallables {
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
                    let non_this: Vec<&TsParam> =
                        params.iter().filter(|p| p.name != "this").collect();
                    if non_this.len() > 1 || non_this.iter().any(|p| p.kind.is_rest()) {
                        continue;
                    }
                    raw_calls.push((type_params.as_slice(), non_this.first().map(|p| &p.ty)));
                }
            }
        }

        let root = match raw_calls.as_slice() {
            [] => ComponentRoot::BundleOnly,
            [(tps, prop_opt)] => {
                let (kept, subst, discriminants) = self.split_component_type_params(tps, scope_id);
                let props = PropsSpec::from_option(prop_opt.cloned()).substitute(&subst);
                ComponentRoot::Callable(ComponentSig::with_discriminants(
                    kept,
                    props,
                    discriminants,
                ))
            }
            many => {
                let mut overload_props = Vec::new();
                for &(tps, prop_opt) in many {
                    let subst = default_type_param_subst(tps);
                    if let Some(p) = prop_opt {
                        let inst = if subst.is_empty() {
                            p.clone()
                        } else {
                            substitute_type(p, &subst)
                        };
                        overload_props.push(inst);
                    }
                }
                let props = match overload_props.len() {
                    0 => PropsSpec::None,
                    1 => PropsSpec::Typed(overload_props.pop().expect("checked len == 1")),
                    _ => PropsSpec::Typed(TsType::Union(overload_props)),
                };
                ComponentRoot::Callable(ComponentSig::new(Vec::new(), props))
            }
        };

        let mut compounds = Vec::new();
        self.collect_compound_subcomponents(members, scope_id, visited, depth, &mut compounds);
        if !root.is_callable() && compounds.is_empty() {
            return None;
        }
        Some(ComponentShape { root, compounds })
    }

    fn collect_compound_subcomponents(
        &self,
        members: &[TsInterfaceMember],
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        depth: usize,
        out: &mut Vec<CompoundSubcomponent>,
    ) {
        if depth >= MAX_COMPOUND_DEPTH {
            return;
        }
        for m in members {
            if let TsInterfaceMember::Property { doc, name, ty, .. } = m {
                if !is_pascal_case_ident(name) && !is_known_html_or_svg_tag(name) {
                    continue;
                }
                if let Some(sub_shape) = self.extract_component_shape(
                    ty,
                    scope_id,
                    FnShapePolicy::AllowCallables,
                    visited,
                    depth + 1,
                ) {
                    if let ComponentRoot::Callable(sig) = sub_shape.root {
                        out.push(CompoundSubcomponent {
                            doc: doc.clone(),
                            js_segments: vec![name.clone()],
                            sig,
                        });
                    }
                    for mut nested in sub_shape.compounds {
                        nested.js_segments.insert(0, name.clone());
                        out.push(nested);
                    }
                }
            }
        }
    }

    /// Flattens a React component's props type expression into concrete interface members.
    pub(super) fn resolve_react_props_members(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
    ) -> Vec<TsInterfaceMember> {
        self.resolve_react_props_with_mixins(ty, scope_id, visited, None)
    }

    /// Flattens a React component's props type expression into concrete interface members while
    /// optionally recording `#[props(html = "...")]` / `#[props(svg)]` mixins instead of dumping
    /// boilerplate HTML/SVG attribute lists.
    fn resolve_react_props_with_mixins(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        mut mixins: Option<&mut BTreeSet<DetectedPropsMixin>>,
    ) -> Vec<TsInterfaceMember> {
        match unwrap_parens(ty) {
            TsType::Object(members) => members.clone(),
            TsType::Intersection(parts) => {
                let mut combined = Vec::new();
                let mut seen_idx = BTreeMap::new();
                for part in parts {
                    for m in self.resolve_react_props_with_mixins(
                        part,
                        scope_id,
                        visited,
                        mixins.as_deref_mut(),
                    ) {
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
                    let members = self.resolve_react_props_with_mixins(
                        arm,
                        scope_id,
                        visited,
                        mixins.as_deref_mut(),
                    );
                    if !members.is_empty() {
                        resolved_arms.push(members);
                    }
                }
                merge_union_object_members(&resolved_arms)
            }
            TsType::IndexedAccess { .. }
            | TsType::Conditional { .. }
            | TsType::TypeQuery(_)
            | TsType::Mapped { .. } => {
                if let Some(evaluated) = self.eval_ts_type(ty, scope_id, visited, 20) {
                    return self
                        .resolve_react_props_with_mixins(&evaluated, scope_id, visited, mixins);
                }
                Vec::new()
            }
            TsType::Reference(r) => {
                if let Some(members) = self.resolve_react_builtin_props_ref(
                    r,
                    scope_id,
                    visited,
                    mixins.as_deref_mut(),
                ) {
                    return members;
                }
                if let Some(members) = self.resolve_ts_utility_props_ref(
                    ty,
                    r,
                    scope_id,
                    visited,
                    mixins.as_deref_mut(),
                ) {
                    return members;
                }
                self.resolve_local_props_ref(r, scope_id, visited, mixins)
            }
            _ => Vec::new(),
        }
    }

    fn resolve_react_builtin_props_ref(
        &self,
        r: &TsTypeRef,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        mut mixins: Option<&mut BTreeSet<DetectedPropsMixin>>,
    ) -> Option<Vec<TsInterfaceMember>> {
        let react_name = strip_react_prefix(&r.path, &self.react_namespaces)?;
        match react_name {
            "PropsWithChildren" => {
                let mut members = r
                    .type_args
                    .first()
                    .map(|inner| {
                        self.resolve_react_props_with_mixins(inner, scope_id, visited, mixins)
                    })
                    .unwrap_or_default();
                ensure_prop(
                    &mut members,
                    "children",
                    react_type_ref(&["React", "ReactNode"]),
                    true,
                );
                Some(members)
            }
            "PropsWithoutRef" => Some(
                r.type_args
                    .first()
                    .map(|inner| {
                        self.resolve_react_props_with_mixins(inner, scope_id, visited, mixins)
                    })
                    .unwrap_or_default(),
            ),
            "PropsWithRef" => {
                let mut members = r
                    .type_args
                    .first()
                    .map(|inner| {
                        self.resolve_react_props_with_mixins(
                            inner,
                            scope_id,
                            visited,
                            mixins.as_deref_mut(),
                        )
                    })
                    .unwrap_or_default();
                if mixins.as_ref().is_none_or(|m| m.is_empty()) {
                    ensure_prop(&mut members, "ref", react_type_ref(&["React", "Ref"]), true);
                }
                Some(members)
            }
            "RefAttributes" | "ClassAttributes" => {
                let ref_ty = TsType::Reference(TsTypeRef {
                    path: vec!["React".to_owned(), "Ref".to_owned()],
                    type_args: r.type_args.clone(),
                });
                Some(vec![opt_prop("ref", ref_ty)])
            }
            "Attributes" => Some(Vec::new()),
            "ComponentProps" | "ComponentPropsWithRef" => {
                let before = mixins.as_ref().map_or(0, |m| m.len());
                let mut members = self.resolve_component_props_arg(
                    r.type_args.first(),
                    scope_id,
                    visited,
                    mixins.as_deref_mut(),
                );
                let added_mixin = mixins.as_ref().is_some_and(|m| m.len() > before);
                if !added_mixin {
                    ensure_prop(&mut members, "ref", react_type_ref(&["React", "Ref"]), true);
                }
                Some(members)
            }
            "ComponentPropsWithoutRef" => Some(self.resolve_component_props_arg(
                r.type_args.first(),
                scope_id,
                visited,
                mixins,
            )),
            name if is_react_html_attributes_name(name) => {
                if let Some(mixin_set) = mixins {
                    mixin_set.insert(react_html_attributes_to_mixin(name));
                    return Some(Vec::new());
                }
                Some(synthesize_react_html_attr_members(name))
            }
            _ => None,
        }
    }

    fn resolve_ts_utility_props_ref(
        &self,
        ty: &TsType,
        r: &TsTypeRef,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        mixins: Option<&mut BTreeSet<DetectedPropsMixin>>,
    ) -> Option<Vec<TsInterfaceMember>> {
        let [name] = r.path.as_slice() else {
            return None;
        };
        match name.as_str() {
            "Record" => {
                let evaluated = self.eval_ts_type(ty, scope_id, visited, 12)?;
                Some(self.resolve_react_props_with_mixins(&evaluated, scope_id, visited, mixins))
            }
            "Partial" => {
                let Some(target) = r.type_args.first() else {
                    return Some(Vec::new());
                };
                let mut members =
                    self.resolve_react_props_with_mixins(target, scope_id, visited, mixins);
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
                let Some(target) = r.type_args.first() else {
                    return Some(Vec::new());
                };
                let mut members =
                    self.resolve_react_props_with_mixins(target, scope_id, visited, mixins);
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
            "Readonly" => Some(
                r.type_args
                    .first()
                    .map(|inner| {
                        self.resolve_react_props_with_mixins(inner, scope_id, visited, mixins)
                    })
                    .unwrap_or_default(),
            ),
            "Pick" => {
                let (Some(target), Some(key_ty)) = (r.type_args.first(), r.type_args.get(1)) else {
                    return Some(Vec::new());
                };
                let Some(keys) =
                    self.extract_string_literal_keys(key_ty, scope_id, &mut BTreeSet::new())
                else {
                    return Some(Vec::new());
                };
                // Pass `None` for mixins so `Pick<HTMLAttributes, "id">` keeps ONLY the
                // picked fields rather than emitting the full HTML mixin.
                Some(
                    self.resolve_react_props_with_mixins(target, scope_id, visited, None)
                        .into_iter()
                        .filter(|m| match m {
                            TsInterfaceMember::Property { name, .. }
                            | TsInterfaceMember::Method { name, .. } => keys.contains(name),
                            _ => false,
                        })
                        .collect(),
                )
            }
            "Omit" | "DistributiveOmit" => {
                let (Some(target), Some(key_ty)) = (r.type_args.first(), r.type_args.get(1)) else {
                    return Some(Vec::new());
                };
                let Some(keys) =
                    self.extract_string_literal_keys(key_ty, scope_id, &mut BTreeSet::new())
                else {
                    return Some(
                        self.resolve_react_props_with_mixins(target, scope_id, visited, mixins),
                    );
                };
                Some(
                    self.resolve_react_props_with_mixins(target, scope_id, visited, mixins)
                        .into_iter()
                        .filter(|m| match m {
                            TsInterfaceMember::Property { name, .. }
                            | TsInterfaceMember::Method { name, .. } => !keys.contains(name),
                            _ => false,
                        })
                        .collect(),
                )
            }
            _ => None,
        }
    }

    fn resolve_local_props_ref(
        &self,
        r: &TsTypeRef,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        mixins: Option<&mut BTreeSet<DetectedPropsMixin>>,
    ) -> Vec<TsInterfaceMember> {
        let Some((key_name, def)) = self.lookup_interface_or_alias(scope_id, &r.path) else {
            return Vec::new();
        };
        let Some(mut guard) = VisitedGuard::enter(visited, key_name) else {
            return Vec::new();
        };
        match def {
            LocalTypeDef::Interface(iface) => self.flatten_react_props_interface(
                &iface,
                &r.type_args,
                scope_id,
                guard.set_mut(),
                mixins,
            ),
            LocalTypeDef::TypeAlias(alias) => {
                let instantiated =
                    instantiate_type_alias(&alias, &r.type_args).unwrap_or_else(|| {
                        let subst = default_type_param_subst(&alias.type_params);
                        substitute_type(&alias.ty, &subst)
                    });
                self.resolve_react_props_with_mixins(
                    &instantiated,
                    scope_id,
                    guard.set_mut(),
                    mixins,
                )
            }
        }
    }

    fn resolve_component_props_arg(
        &self,
        arg: Option<&TsType>,
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        mut mixins: Option<&mut BTreeSet<DetectedPropsMixin>>,
    ) -> Vec<TsInterfaceMember> {
        let Some(raw_arg) = arg else {
            if let Some(mixin_set) = mixins {
                mixin_set.insert(DetectedPropsMixin::Html);
                return Vec::new();
            }
            return synthesize_html_tag_attr_members("div");
        };
        let evaluated = self
            .eval_ts_type(raw_arg, scope_id, visited, 16)
            .unwrap_or_else(|| raw_arg.clone());
        match unwrap_parens(&evaluated) {
            TsType::Literal(TsLiteral::String(tag)) => {
                if let Some(mixin_set) = mixins {
                    mixin_set.insert(html_tag_to_mixin(tag));
                    return Vec::new();
                }
                return synthesize_html_tag_attr_members(tag);
            }
            TsType::TypeQuery(segments) => {
                if let Some(const_ty) = self.lookup_const_type(scope_id, segments) {
                    if let Some(shape) = self.extract_component_shape(
                        &const_ty,
                        scope_id,
                        FnShapePolicy::AllowCallables,
                        visited,
                        0,
                    ) {
                        if let Some(props_ty) = shape
                            .root
                            .as_callable()
                            .and_then(|sig| sig.props.as_typed())
                        {
                            return self.resolve_react_props_with_mixins(
                                props_ty, scope_id, visited, mixins,
                            );
                        }
                    }
                }
                if let Some(last) = segments.last() {
                    if is_known_html_or_svg_tag(last) {
                        if let Some(mixin_set) = mixins {
                            mixin_set.insert(html_tag_to_mixin(last));
                            return Vec::new();
                        }
                        return synthesize_html_tag_attr_members(last);
                    }
                }
                if let Some(mixin_set) = mixins {
                    mixin_set.insert(DetectedPropsMixin::Html);
                    return Vec::new();
                }
                return synthesize_html_tag_attr_members("div");
            }
            other => {
                if let Some(shape) = self.extract_component_shape(
                    other,
                    scope_id,
                    FnShapePolicy::AllowCallables,
                    visited,
                    0,
                ) {
                    if let Some(props_ty) = shape
                        .root
                        .as_callable()
                        .and_then(|sig| sig.props.as_typed())
                    {
                        return self.resolve_react_props_with_mixins(
                            props_ty,
                            scope_id,
                            visited,
                            mixins.as_deref_mut(),
                        );
                    }
                }
            }
        }
        if let Some(mixin_set) = mixins {
            mixin_set.insert(DetectedPropsMixin::Html);
            return Vec::new();
        }
        synthesize_html_tag_attr_members("div")
    }

    fn flatten_react_props_interface(
        &self,
        iface: &TsInterface,
        type_args: &[TsType],
        scope_id: ScopeId<'_>,
        visited: &mut BTreeSet<String>,
        mut mixins: Option<&mut BTreeSet<DetectedPropsMixin>>,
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
            for m in self.resolve_react_props_with_mixins(
                &TsType::Reference(inst_base),
                scope_id,
                visited,
                mixins.as_deref_mut(),
            ) {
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

fn react_html_attributes_to_mixin(name: &str) -> DetectedPropsMixin {
    match name {
        "ButtonHTMLAttributes" => DetectedPropsMixin::HtmlTag("button"),
        "AnchorHTMLAttributes" => DetectedPropsMixin::HtmlTag("a"),
        "InputHTMLAttributes" => DetectedPropsMixin::HtmlTag("input"),
        "TextareaHTMLAttributes" => DetectedPropsMixin::HtmlTag("textarea"),
        "SelectHTMLAttributes" => DetectedPropsMixin::HtmlTag("select"),
        "FormHTMLAttributes" => DetectedPropsMixin::HtmlTag("form"),
        "LabelHTMLAttributes" => DetectedPropsMixin::HtmlTag("label"),
        "ImgHTMLAttributes" => DetectedPropsMixin::HtmlTag("img"),
        "SVGAttributes" | "SVGProps" => DetectedPropsMixin::Svg,
        _ => DetectedPropsMixin::Html,
    }
}

fn html_tag_to_mixin(tag: &str) -> DetectedPropsMixin {
    match tag {
        "button" => DetectedPropsMixin::HtmlTag("button"),
        "a" => DetectedPropsMixin::HtmlTag("a"),
        "input" => DetectedPropsMixin::HtmlTag("input"),
        "textarea" => DetectedPropsMixin::HtmlTag("textarea"),
        "select" => DetectedPropsMixin::HtmlTag("select"),
        "form" => DetectedPropsMixin::HtmlTag("form"),
        "label" => DetectedPropsMixin::HtmlTag("label"),
        "img" => DetectedPropsMixin::HtmlTag("img"),
        "svg" | "path" | "circle" | "rect" | "line" | "g" | "polygon" | "polyline" => {
            DetectedPropsMixin::Svg
        }
        _ => DetectedPropsMixin::Html,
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
            | "circle"
            | "code"
            | "div"
            | "fieldset"
            | "footer"
            | "form"
            | "g"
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
            | "line"
            | "main"
            | "nav"
            | "ol"
            | "option"
            | "p"
            | "path"
            | "polygon"
            | "polyline"
            | "pre"
            | "rect"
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
    /// Emits one detected React component declaration into `mires_react::extern_components!`,
    /// returning the allocated Rust component identifier on success.
    pub(super) fn emit_react_component(
        &mut self,
        out: &mut String,
        comp: &DetectedReactComponent,
        scope: ScopeEmitCtx<'_>,
        used_type_ns: &mut BTreeSet<String>,
    ) -> Option<String> {
        let use_default_attr =
            comp.export.is_default() && scope.import_mode.is_module() && scope.js_prefix.is_none();
        let js_path = qualify_js_name(scope.js_prefix, comp.export.js_name());
        if !use_default_attr && !is_js_name(&js_path) {
            self.sink.warnings.push(format!(
                "skipped React component `{js_path}`: not a valid JS identifier path"
            ));
            return None;
        }

        if let PropsSpec::UntypedWrapper(wrapper) = &comp.sig.props {
            self.sink.warnings.push(format!(
                "React component `{js_path}` arrived as bare `{wrapper}` without props type arguments; emitting zero-prop binding"
            ));
        }

        let rust_ident = allocate_component_ident(&comp.rust_base_name, used_type_ns);
        let (all_tp_list, tp_renames) = sanitize_type_params_with_renames(&comp.sig.type_params);
        let active_tp_set: BTreeSet<String> = all_tp_list.iter().cloned().collect();
        let renamed_props_ty = comp.sig.props.as_typed().map(|ty| {
            if tp_renames.is_empty() {
                ty.clone()
            } else {
                substitute_type(ty, &tp_renames)
            }
        });

        let mut mixins = BTreeSet::new();
        let mut raw_members = renamed_props_ty
            .as_ref()
            .map(|ty| {
                self.program.resolve_react_props_with_mixins(
                    ty,
                    scope.scope_id,
                    &mut BTreeSet::new(),
                    Some(&mut mixins),
                )
            })
            .unwrap_or_default();

        // When a component has a defaulted generic discriminant (`<V extends U = D>`), mark the
        // corresponding finite-literal-union discriminant prop optional so callers need not pass
        // the defaulted variant explicitly (e.g. `<TextField label="Email" />`).
        if !comp.sig.defaulted_discriminants.is_empty() {
            for member in &mut raw_members {
                if let TsInterfaceMember::Property { ty, optional, .. } = member {
                    if !*optional {
                        if let Some((_, prop_lits)) = self
                            .program
                            .extract_finite_literal_union(ty, scope.scope_id)
                        {
                            let covered = comp
                                .sig
                                .defaulted_discriminants
                                .iter()
                                .any(|disc| prop_lits.is_subset(disc));
                            if covered {
                                *optional = true;
                            }
                        }
                    }
                }
            }
        }

        // When a specific tag mixin (`html = "button"`, `html = "a"`, ...) is already present,
        // drop redundant generic `html` since every tag mixin already includes common HTML props.
        if mixins
            .iter()
            .any(|m| matches!(m, DetectedPropsMixin::HtmlTag(_)))
        {
            mixins.remove(&DetectedPropsMixin::Html);
        }

        let props = self.collect_emitted_react_props(
            &raw_members,
            &js_path,
            scope.scope_id,
            &active_tp_set,
            !mixins.is_empty(),
        );

        // Prune generic parameters that do not appear in any emitted prop type.
        let kept_tps: Vec<String> = all_tp_list
            .into_iter()
            .filter(|tp| props.iter().any(|prop| prop.mapped_ty.mentions_param(tp)))
            .collect();
        let generics_decl = format_generics(&kept_tps);

        let pad = " ".repeat(scope.indent);
        emit_doc_comment(out, comp.doc.as_deref(), scope.indent);
        if use_default_attr {
            let _ = writeln!(out, "{pad}#[js(default)]");
        } else if js_path != rust_ident {
            let _ = writeln!(out, "{pad}#[js(name = \"{}\")]", escape_rust_str(&js_path));
        }
        if !mixins.is_empty() {
            let mixin_args: Vec<String> = mixins
                .into_iter()
                .map(DetectedPropsMixin::render_arg)
                .collect();
            let _ = writeln!(out, "{pad}#[props({})]", mixin_args.join(", "));
        }

        if props.is_empty() {
            let _ = writeln!(out, "{pad}pub fn {rust_ident}{generics_decl}();\n");
        } else {
            let _ = writeln!(out, "{pad}pub fn {rust_ident}{generics_decl}(");
            for prop in props {
                let ty_str = self.program.render_type(scope.scope_id, &prop.mapped_ty);
                if let Some(doc) = prop.allowed_values_doc {
                    let _ = writeln!(out, "{pad}    /// {doc}");
                }
                if let Some(rename) = prop.rename_attr {
                    let _ = writeln!(out, "{pad}    #[js({rename})]");
                }
                let _ = writeln!(out, "{pad}    {}: {ty_str},", prop.param_ident);
            }
            let _ = writeln!(out, "{pad});\n");
        }
        Some(rust_ident)
    }

    fn collect_emitted_react_props(
        &mut self,
        raw_members: &[TsInterfaceMember],
        js_path: &str,
        scope_id: ScopeId<'_>,
        active_tp_set: &BTreeSet<String>,
        has_mixins: bool,
    ) -> Vec<EmittedReactProp> {
        let mut seen_js_keys = BTreeSet::new();
        let mut used_prop_idents: BTreeSet<String> = ["build", "__mires_spread", "__mires_attr"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut props = Vec::new();

        for member in raw_members {
            let (doc, name, ty, optional) = match member {
                TsInterfaceMember::Property {
                    doc,
                    name,
                    ty,
                    optional,
                    ..
                } => (doc.as_deref(), name.as_str(), ty.clone(), *optional),
                TsInterfaceMember::Method {
                    doc,
                    name,
                    type_params,
                    params,
                    return_type,
                    optional,
                    ..
                } => (
                    doc.as_deref(),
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

            if name.is_empty() {
                self.sink.warnings.push(format!(
                    "skipped React prop with empty JS key on `{js_path}`"
                ));
                continue;
            }
            // `key` is reserved by React & handled automatically by `rsx!`.
            if name == "key" || !seen_js_keys.insert(name.to_owned()) {
                continue;
            }

            let rust_param = allocate_unique_field_ident(name, &mut used_prop_idents);
            let before = self.sink.warnings.len();
            let mut mapped_ty = self
                .program
                .map_type(
                    &ty,
                    TypePos::ReactProp,
                    scope_id,
                    active_tp_set,
                    None,
                    Some(&mut self.sink),
                )
                .non_unit_or_js_value();
            for warning in &mut self.sink.warnings[before..] {
                *warning = format!("`{js_path}.{name}`: {warning}");
            }
            // Only attach an `Allowed values:` / `Known values:` doc comment when the prop did not
            // already resolve to a named Rust string-literal enum (which documents its variants).
            let mapped_is_string = matches!(mapped_ty, RustType::OwnedString)
                || matches!(
                    &mapped_ty,
                    RustType::Option(inner) if matches!(inner.as_ref(), RustType::OwnedString)
                );
            let allowed_values_doc = if mapped_is_string {
                self.program
                    .extract_resolved_string_literal_union(&ty, scope_id)
                    .map(|su| {
                        let formatted: Vec<String> = su
                            .literals
                            .into_iter()
                            .map(|s| format!("`\"{s}\"`"))
                            .collect();
                        format!("Allowed values: {}", formatted.join(" | "))
                    })
                    .or_else(|| extract_open_string_union_doc(&ty))
                    .or_else(|| extract_known_values_from_doc(doc))
            } else {
                None
            };
            // React `children` props commonly use render-prop unions (`ReactNode | ((bag) => ReactNode)`)
            // or aliases resolving to `JsValue` (e.g. `ChildrenOrFunction<T>`); promoting them to
            // `mires_react::ReactNode` keeps `<Comp>...</Comp>` ergonomic in `rsx!`.
            if name == "children" {
                mapped_ty =
                    promote_degraded_children_to_react_node(self.program, scope_id, mapped_ty);
            }
            if optional {
                mapped_ty = mapped_ty.option_wrap();
            }
            // Skip redundant bare `r#ref: Option<mires_react::NodeRef>` when an HTML/SVG mixin
            // already provides `r#ref`, while preserving typed `NodeRef<mires_web::...>` refs.
            if name == "ref"
                && has_mixins
                && matches!(
                    &mapped_ty,
                    RustType::Option(inner)
                        if matches!(
                            inner.as_ref(),
                            RustType::Named { path, args }
                                if path == "mires_react::NodeRef" && args.is_empty()
                        )
                )
            {
                continue;
            }
            let raw = strip_raw_prefix(&rust_param);
            let rename_attr = if snake_to_camel(raw) != name {
                Some(format!("rename = \"{}\"", escape_rust_str(name)))
            } else {
                None
            };
            props.push(EmittedReactProp {
                allowed_values_doc,
                rename_attr,
                param_ident: rust_param,
                mapped_ty,
            });
        }
        props
    }
}

fn extract_open_string_union_doc(ty: &TsType) -> Option<String> {
    let TsType::Union(members) = unwrap_parens(ty) else {
        return None;
    };
    let mut flat = Vec::new();
    flatten_union(members, &mut flat);
    let mut has_open_string = false;
    let mut seen = BTreeSet::new();
    let mut lits = Vec::new();
    for m in flat {
        match unwrap_parens(m) {
            TsType::Primitive(TsPrimitive::Null | TsPrimitive::Undefined | TsPrimitive::Never) => {}
            TsType::Primitive(TsPrimitive::String) => has_open_string = true,
            other if is_string_branded_intersection(other) => has_open_string = true,
            TsType::Literal(TsLiteral::String(s)) => {
                if seen.insert(s.clone()) {
                    lits.push(format!("`\"{s}\"`"));
                }
            }
            _ => return None,
        }
    }
    if has_open_string && !lits.is_empty() {
        Some(format!(
            "Known values: {} (or any string)",
            lits.join(" | ")
        ))
    } else {
        None
    }
}

fn extract_known_values_from_doc(doc: Option<&str>) -> Option<String> {
    let doc = doc?;
    doc.lines()
        .map(str::trim)
        .find(|line| line.starts_with("Known values:"))
        .map(str::to_owned)
}

fn promote_degraded_children_to_react_node(
    program: &IndexedProgram,
    scope_id: ScopeId<'_>,
    ty: RustType,
) -> RustType {
    let react_node = || RustType::Named {
        path: "mires_react::ReactNode".to_owned(),
        args: Vec::new(),
    };
    match ty {
        RustType::Mires(MiresBuiltin::JsValue) => react_node(),
        RustType::Named { ref path, .. } if program.is_js_value_type_alias_path(scope_id, path) => {
            if program.is_nullable_return(scope_id, &ty) {
                RustType::Option(Box::new(react_node()))
            } else {
                react_node()
            }
        }
        RustType::Option(inner) => match *inner {
            RustType::Mires(MiresBuiltin::JsValue) => RustType::Option(Box::new(react_node())),
            RustType::Named { ref path, .. }
                if program.is_js_value_type_alias_path(scope_id, path) =>
            {
                RustType::Option(Box::new(react_node()))
            }
            other => RustType::Option(Box::new(other)),
        },
        other => other,
    }
}

fn static_react_wrapper_name(name: &str) -> &'static str {
    match name {
        "FC" => "FC",
        "FunctionComponent" => "FunctionComponent",
        "VFC" => "VFC",
        "VoidFunctionComponent" => "VoidFunctionComponent",
        "ComponentType" => "ComponentType",
        "StatelessComponent" => "StatelessComponent",
        "SFC" => "SFC",
        "NamedExoticComponent" => "NamedExoticComponent",
        "ExoticComponent" => "ExoticComponent",
        "ForwardRefExoticComponent" => "ForwardRefExoticComponent",
        "JSXElementConstructor" => "JSXElementConstructor",
        "ForwardRefRenderFunction" => "ForwardRefRenderFunction",
        "MemoExoticComponent" => "MemoExoticComponent",
        "LazyExoticComponent" => "LazyExoticComponent",
        _ => "ComponentType",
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
