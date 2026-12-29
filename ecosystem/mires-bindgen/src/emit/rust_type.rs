//! Intermediate Rust type representation and `mires-web` DOM type mappings.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Syntactic context in which a TypeScript type is being mapped to a Rust type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TypePos {
    /// Function, method, or setter parameter (`&str` allowed).
    Param,
    /// Function, method, or getter return (`JsString`, `()` for void, `Option<T>` sets `nullable`).
    Return,
    /// `#[js_interface]` struct field (`JsString`, no `&str`, no `()`).
    Field,
    /// Type argument inside `JsArray<T>`, `TypedPromise<T>`, or user generics (`JsString`, no `&str`).
    GenericArg,
    /// Argument inside `JsFn<(Args...), Ret>` (must be a `HostValue`; nullable degrades to `JsValue`).
    FnArg,
    /// Return type inside `JsFn<(Args...), Ret>` (`()` for void; nullable degrades to `JsValue`).
    FnReturn,
    /// Prop parameter inside `mires_react::extern_components!` (`String` for strings, `Callback<T>` for callbacks).
    ReactProp,
}

/// Built-in non-generic host types imported from `mires::prelude` or `mires::*`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum MiresBuiltin {
    JsValue,
    JsString,
    JsObject,
    JsArrayBuffer,
    JsDataView,
    JsFloat32Array,
    JsFloat64Array,
    JsInt32Array,
    JsUint16Array,
    JsUint32Array,
    JsUint8Array,
    JsUint8ClampedArray,
    Promise,
}

impl MiresBuiltin {
    pub(super) fn ident(self) -> &'static str {
        match self {
            Self::JsValue => "JsValue",
            Self::JsString => "JsString",
            Self::JsObject => "JsObject",
            Self::JsArrayBuffer => "JsArrayBuffer",
            Self::JsDataView => "JsDataView",
            Self::JsFloat32Array => "JsFloat32Array",
            Self::JsFloat64Array => "JsFloat64Array",
            Self::JsInt32Array => "JsInt32Array",
            Self::JsUint16Array => "JsUint16Array",
            Self::JsUint32Array => "JsUint32Array",
            Self::JsUint8Array => "JsUint8Array",
            Self::JsUint8ClampedArray => "JsUint8ClampedArray",
            Self::Promise => "Promise",
        }
    }

    pub(super) fn needs_explicit_import(self) -> bool {
        !matches!(
            self,
            Self::JsValue | Self::JsString | Self::JsObject | Self::Promise
        )
    }
}

/// Rust primitive scalar types produced by `.d.ts` lowering.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum RustPrimitive {
    F64,
    Bool,
    I64,
}

impl RustPrimitive {
    const fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::Bool => "bool",
            Self::I64 => "i64",
        }
    }
}

/// Typed Rust type IR constructed during `.d.ts` → Rust lowering and rendered at emission time.
///
/// Replaces stringly-typed prefix/suffix matching (`Option<`, `JsArray<`, `TypedPromise<`, `()`)
/// and raw byte-scanning identifier checks with exact structural queries.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum RustType {
    /// `()`
    Unit,
    /// `Self`
    SelfTy,
    /// `&str`
    StrRef,
    /// Owned `String` (used for ergonomic `extern_components!` props and `Callback<String>`).
    OwnedString,
    /// `&[T]` (variadic rest parameter)
    SliceRef(Box<RustType>),
    /// Rust primitive scalar (`f64`, `bool`, `i64`).
    Primitive(RustPrimitive),
    /// Non-generic `mires` host type (`JsValue`, `JsString`, `JsObject`, `JsUint8Array`, `Promise`).
    Mires(MiresBuiltin),
    /// `Option<T>` (or `::core::option::Option<T>` when `Option` is shadowed).
    Option(Box<RustType>),
    /// `JsArray<T>` (or `::mires::JsArray<T>` when `JsArray` is shadowed).
    JsArray(Box<RustType>),
    /// `TypedPromise<T>` (or `::mires::TypedPromise<T>` when `TypedPromise` is shadowed).
    TypedPromise(Box<RustType>),
    /// `JsFn<(Args...), Ret>` (or `::mires::JsFn<...>` when `JsFn` is shadowed).
    JsFn {
        args: Vec<RustType>,
        ret: Box<RustType>,
    },
    /// User-defined or `mires_web::*` named type path with optional generic arguments.
    Named { path: String, args: Vec<RustType> },
    /// Active generic type parameter in scope (e.g. `T`, `TData`).
    GenericParam(String),
}

impl RustType {
    pub(super) fn js_value() -> Self {
        Self::Mires(MiresBuiltin::JsValue)
    }

    pub(super) fn js_string() -> Self {
        Self::Mires(MiresBuiltin::JsString)
    }

    pub(super) fn js_object() -> Self {
        Self::Mires(MiresBuiltin::JsObject)
    }

    pub(super) fn promise() -> Self {
        Self::Mires(MiresBuiltin::Promise)
    }

    pub(super) fn is_unit(&self) -> bool {
        matches!(self, Self::Unit)
    }

    pub(super) fn is_option(&self) -> bool {
        matches!(self, Self::Option(_))
    }

    pub(super) fn is_js_array(&self) -> bool {
        matches!(self, Self::JsArray(_))
    }

    pub(super) fn is_typed_promise(&self) -> bool {
        matches!(self, Self::TypedPromise(_))
    }

    pub(super) fn is_js_fn(&self) -> bool {
        matches!(self, Self::JsFn { .. })
    }

    /// Substitutes generic type parameters inside this [`RustType`] using `subst`, normalizing
    /// nested `Option<Option<T>>` and invalid `()` / `Option<...>` slots inside `JsArray` / `JsFn`.
    pub(super) fn substitute_params(&self, subst: &BTreeMap<String, Self>) -> Self {
        if subst.is_empty() {
            return self.clone();
        }
        match self {
            Self::GenericParam(name) => subst.get(name).cloned().unwrap_or_else(|| self.clone()),
            Self::Option(inner) => inner.substitute_params(subst).option_wrap(),
            Self::JsArray(inner) => Self::JsArray(Box::new(
                inner.substitute_params(subst).non_unit_or_js_value(),
            )),
            Self::TypedPromise(inner) => {
                Self::TypedPromise(Box::new(inner.substitute_params(subst)))
            }
            Self::SliceRef(inner) => Self::SliceRef(Box::new(inner.substitute_params(subst))),
            Self::JsFn { args, ret } => Self::JsFn {
                args: args
                    .iter()
                    .map(|a| {
                        let replaced = a.substitute_params(subst).non_unit_or_js_value();
                        if replaced.is_option() {
                            Self::js_value()
                        } else {
                            replaced
                        }
                    })
                    .collect(),
                ret: Box::new({
                    let replaced = ret.substitute_params(subst);
                    if replaced.is_option() {
                        Self::js_value()
                    } else {
                        replaced
                    }
                }),
            },
            Self::Named { path, args } => Self::Named {
                path: path.clone(),
                args: args.iter().map(|a| a.substitute_params(subst)).collect(),
            },
            Self::Unit
            | Self::SelfTy
            | Self::StrRef
            | Self::OwnedString
            | Self::Primitive(_)
            | Self::Mires(_) => self.clone(),
        }
    }

    pub(super) fn is_named(&self, expected: &str) -> bool {
        matches!(self, Self::Named { path, .. } if path == expected)
    }

    /// Exact structural check for whether generic type parameter `param` appears anywhere inside
    /// this type (never falsely matching type names or path segments).
    pub(super) fn mentions_param(&self, param: &str) -> bool {
        match self {
            Self::Unit
            | Self::SelfTy
            | Self::StrRef
            | Self::OwnedString
            | Self::Primitive(_)
            | Self::Mires(_) => false,
            Self::GenericParam(name) => name == param,
            Self::SliceRef(inner)
            | Self::Option(inner)
            | Self::JsArray(inner)
            | Self::TypedPromise(inner) => inner.mentions_param(param),
            Self::JsFn { args, ret } => {
                args.iter().any(|a| a.mentions_param(param)) || ret.mentions_param(param)
            }
            Self::Named { args, .. } => args.iter().any(|a| a.mentions_param(param)),
        }
    }

    /// Returns `true` if `self` references a named type whose final path segment equals `ident`.
    pub(super) fn mentions_named(&self, ident: &str) -> bool {
        match self {
            Self::Unit
            | Self::SelfTy
            | Self::StrRef
            | Self::OwnedString
            | Self::Primitive(_)
            | Self::Mires(_)
            | Self::GenericParam(_) => false,
            Self::SliceRef(inner)
            | Self::Option(inner)
            | Self::JsArray(inner)
            | Self::TypedPromise(inner) => inner.mentions_named(ident),
            Self::JsFn { args, ret } => {
                args.iter().any(|a| a.mentions_named(ident)) || ret.mentions_named(ident)
            }
            Self::Named { path, args } => {
                path.rsplit("::").next() == Some(ident)
                    || args.iter().any(|a| a.mentions_named(ident))
            }
        }
    }

    /// Returns `true` if this type cannot appear verbatim as a Rust struct/type generic default
    /// (contains borrowed references, `Self`, or `()`).
    pub(super) fn is_invalid_generic_default(&self) -> bool {
        match self {
            Self::Unit | Self::SelfTy | Self::StrRef | Self::SliceRef(_) => true,
            Self::OwnedString | Self::Primitive(_) | Self::Mires(_) | Self::GenericParam(_) => {
                false
            }
            Self::Option(inner) | Self::JsArray(inner) | Self::TypedPromise(inner) => {
                inner.is_invalid_generic_default()
            }
            Self::JsFn { args, ret } => {
                args.iter().any(Self::is_invalid_generic_default)
                    || (!ret.is_unit() && ret.is_invalid_generic_default())
            }
            Self::Named { args, .. } => args.iter().any(Self::is_invalid_generic_default),
        }
    }

    pub(super) fn non_unit_or_js_value(self) -> Self {
        if self.is_unit() {
            Self::js_value()
        } else {
            self
        }
    }

    pub(super) fn option_wrap(self) -> Self {
        if self.is_option() {
            return self;
        }
        Self::Option(Box::new(self.non_unit_or_js_value()))
    }

    /// Renders this Rust type into valid Rust source, qualifying prelude / `mires` types when
    /// `is_shadowed(ident)` reports a colliding local type name in the active scope.
    pub(super) fn render(&self, is_shadowed: &impl Fn(&str) -> bool) -> String {
        let mut out = String::new();
        self.write_rendered(&mut out, is_shadowed);
        out
    }

    pub(super) fn write_rendered(&self, out: &mut String, is_shadowed: &impl Fn(&str) -> bool) {
        match self {
            Self::Unit => out.push_str("()"),
            Self::SelfTy => out.push_str("Self"),
            Self::StrRef => out.push_str("&str"),
            Self::OwnedString => {
                if is_shadowed("String") {
                    out.push_str("::std::string::String");
                } else {
                    out.push_str("String");
                }
            }
            Self::SliceRef(elem) => {
                out.push_str("&[");
                elem.write_rendered(out, is_shadowed);
                out.push(']');
            }
            Self::Primitive(prim) => out.push_str(prim.as_str()),
            Self::Mires(builtin) => {
                let ident = builtin.ident();
                if is_shadowed(ident) {
                    out.push_str("::mires::");
                }
                out.push_str(ident);
            }
            Self::Option(inner) => {
                if is_shadowed("Option") {
                    out.push_str("::core::option::Option<");
                } else {
                    out.push_str("Option<");
                }
                inner.write_rendered(out, is_shadowed);
                out.push('>');
            }
            Self::JsArray(elem) => {
                if is_shadowed("JsArray") {
                    out.push_str("::mires::JsArray<");
                } else {
                    out.push_str("JsArray<");
                }
                elem.write_rendered(out, is_shadowed);
                out.push('>');
            }
            Self::TypedPromise(inner) => {
                if is_shadowed("TypedPromise") {
                    out.push_str("::mires::TypedPromise<");
                } else {
                    out.push_str("TypedPromise<");
                }
                inner.write_rendered(out, is_shadowed);
                out.push('>');
            }
            Self::JsFn { args, ret } => {
                if is_shadowed("JsFn") {
                    out.push_str("::mires::JsFn<(");
                } else {
                    out.push_str("JsFn<(");
                }
                match args.as_slice() {
                    [] => {}
                    [single] => {
                        single.write_rendered(out, is_shadowed);
                        out.push(',');
                    }
                    many => {
                        for (i, arg) in many.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            arg.write_rendered(out, is_shadowed);
                        }
                    }
                }
                out.push_str("), ");
                ret.write_rendered(out, is_shadowed);
                out.push('>');
            }
            Self::Named { path, args } => {
                out.push_str(path);
                if !args.is_empty() {
                    out.push('<');
                    for (i, arg) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        arg.write_rendered(out, is_shadowed);
                    }
                    out.push('>');
                }
            }
            Self::GenericParam(name) => out.push_str(name),
        }
    }
}

impl fmt::Display for RustType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render(&|_| false))
    }
}

/// Explicit active lexical scope (top-level or inside a TypeScript namespace).
pub(super) fn map_mires_web_type(ts_name: &str) -> Option<&'static str> {
    Some(match ts_name {
        "Window" => "mires_web::Window",
        "Location" => "mires_web::Location",
        "Document" => "mires_web::Document",
        "Node" => "mires_web::Node",
        "Text" => "mires_web::Text",
        "Comment" => "mires_web::Comment",
        "Element" | "HTMLElement" | "SVGElement" => "mires_web::Element",
        "HTMLInputElement" | "HtmlInputElement" => "mires_web::HtmlInputElement",
        "HTMLTextAreaElement" | "HtmlTextAreaElement" => "mires_web::HtmlTextAreaElement",
        "HTMLSelectElement" | "HtmlSelectElement" => "mires_web::HtmlSelectElement",
        "HTMLFormElement" | "HtmlFormElement" => "mires_web::HtmlFormElement",
        "HTMLCanvasElement" | "HtmlCanvasElement" => "mires_web::HtmlCanvasElement",
        "CanvasRenderingContext2D" => "mires_web::CanvasRenderingContext2D",
        "ImageData" => "mires_web::ImageData",
        "DOMTokenList" | "DomTokenList" => "mires_web::DomTokenList",
        "CSSStyleDeclaration" | "CssStyleDeclaration" => "mires_web::CssStyleDeclaration",
        "DOMRect" | "DOMRectReadOnly" | "DomRect" => "mires_web::DomRect",
        "NodeList" | "NodeListOf" => "mires_web::NodeList",
        "HTMLCollection" | "HTMLCollectionOf" | "HtmlCollection" => "mires_web::HtmlCollection",
        "Event" => "mires_web::Event",
        "MouseEvent" => "mires_web::MouseEvent",
        "PointerEvent" => "mires_web::PointerEvent",
        "KeyboardEvent" => "mires_web::KeyboardEvent",
        "InputEvent" => "mires_web::InputEvent",
        "Response" => "mires_web::Response",
        "Headers" => "mires_web::Headers",
        "Storage" => "mires_web::Storage",
        "History" => "mires_web::History",
        _ => return None,
    })
}

/// Returns `true` when `ns` refers to the `react` module namespace (literal `React`, bundler-mangled
/// aliases such as `React$1` / `React_2`, or any identifier imported from `"react"`).
pub(super) fn is_react_namespace_ident(ns: &str, react_namespaces: &BTreeSet<String>) -> bool {
    ns == "React"
        || ns.starts_with("React$")
        || ns.starts_with("React_")
        || react_namespaces.contains(ns)
}

/// Whether unqualified DOM event names (`MouseEvent`, `KeyboardEvent`) map to `mires_react::*`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DomEventPolicy {
    /// Only `React.MouseEvent` / `React.KeyboardEvent` map to `mires_react::*`.
    ReactQualifiedOnly,
    /// Bare `MouseEvent` / `KeyboardEvent` also map to `mires_react::*` synthetic events.
    AllowUnqualified,
}

/// Maps React / JSX TypeScript type paths to `mires_react::*` opaque handles when `--react` is enabled.
pub(super) fn map_mires_react_type(
    path: &[String],
    dom_events: DomEventPolicy,
    react_namespaces: &BTreeSet<String>,
) -> Option<&'static str> {
    let allow_unqualified_dom_events = dom_events == DomEventPolicy::AllowUnqualified;
    let segs: Vec<&str> = path.iter().map(String::as_str).collect();
    let (qualified_react, leaf) = match segs.as_slice() {
        [single] => (false, *single),
        [ns, name] if is_react_namespace_ident(ns, react_namespaces) => (true, *name),
        ["JSX", "Element"] => return Some("mires_react::Element"),
        [ns, "JSX", "Element"] if is_react_namespace_ident(ns, react_namespaces) => {
            return Some("mires_react::Element");
        }
        _ => return None,
    };
    match leaf {
        "ReactNode" => Some("mires_react::ReactNode"),
        "ReactElement" | "ReactPortal" => Some("mires_react::Element"),
        "CSSProperties" => Some("mires_react::Style"),
        "MouseEvent" | "PointerEvent" if qualified_react || allow_unqualified_dom_events => {
            Some("mires_react::MouseEvent")
        }
        "ChangeEvent" => Some("mires_react::ChangeEvent"),
        "FormEvent" => Some("mires_react::FormEvent"),
        "KeyboardEvent" if qualified_react || allow_unqualified_dom_events => {
            Some("mires_react::KeyboardEvent")
        }
        "FocusEvent" => Some("mires_react::FocusEvent"),
        "SyntheticEvent" => Some("mires_react::SyntheticEvent"),
        "UIEvent" | "WheelEvent" | "TouchEvent" | "DragEvent" | "ClipboardEvent"
        | "AnimationEvent" | "TransitionEvent"
            if qualified_react =>
        {
            Some("mires_react::SyntheticEvent")
        }
        "RefObject" | "MutableRefObject" | "ForwardedRef" => Some("mires_react::NodeRef"),
        "Ref" | "LegacyRef" if qualified_react => Some("mires_react::NodeRef"),
        "ComponentType"
        | "FC"
        | "FunctionComponent"
        | "VFC"
        | "VoidFunctionComponent"
        | "ElementType"
        | "ForwardRefExoticComponent"
        | "MemoExoticComponent"
        | "NamedExoticComponent"
        | "ExoticComponent"
        | "JSXElementConstructor" => Some("mires_react::Component"),
        _ => None,
    }
}

/// Maps React `*EventHandler` aliases (`React.MouseEventHandler<...>`, etc.) to their corresponding
/// `mires_react::*Event` payload type path.
pub(super) fn map_mires_react_event_handler(
    path: &[String],
    react_namespaces: &BTreeSet<String>,
) -> Option<&'static str> {
    let name = match path {
        [single] => single.as_str(),
        [ns, name] if is_react_namespace_ident(ns, react_namespaces) => name.as_str(),
        _ => return None,
    };
    Some(match name {
        "MouseEventHandler" | "PointerEventHandler" => "mires_react::MouseEvent",
        "ChangeEventHandler" => "mires_react::ChangeEvent",
        "FormEventHandler" => "mires_react::FormEvent",
        "KeyboardEventHandler" => "mires_react::KeyboardEvent",
        "FocusEventHandler" => "mires_react::FocusEvent",
        "ReactEventHandler"
        | "EventHandler"
        | "UIEventHandler"
        | "WheelEventHandler"
        | "TouchEventHandler"
        | "DragEventHandler"
        | "ClipboardEventHandler"
        | "AnimationEventHandler"
        | "TransitionEventHandler" => "mires_react::SyntheticEvent",
        _ => return None,
    })
}
