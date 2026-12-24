//! Structured AST types produced by parsing `rsx!` and consumed by both VDOM and SSR codegen.

use proc_macro2::Span;
use quote::format_ident;
use syn::{Expr, Ident, LitStr, Path};

/// One JSX-like node: HTML element, custom Rust component, or fragment.
pub(crate) enum RsxNode {
    Html(HtmlElement),
    Component(ComponentElement),
    Fragment(Fragment),
}

pub(crate) struct HtmlElement {
    pub(crate) tag: String,
    pub(crate) attrs: Vec<HtmlAttr>,
    pub(crate) key: Option<KeyValue>,
    pub(crate) children: Vec<RsxChild>,
}

pub(crate) struct ComponentElement {
    pub(crate) path: Path,
    pub(crate) turbofish: Option<syn::AngleBracketedGenericArguments>,
    pub(crate) attrs: Vec<ComponentAttr>,
    pub(crate) key: Option<KeyValue>,
    pub(crate) children: Vec<RsxChild>,
}

pub(crate) struct Fragment {
    pub(crate) children: Vec<RsxChild>,
}

pub(crate) enum RsxChild {
    Node(RsxNode),
    Expr(Expr),
    Text(LitStr),
    InterpolatedText(Vec<TextSegment>),
    If(RsxIf),
    For(RsxFor),
    Match(RsxMatch),
}

pub(crate) enum TextSegment {
    Static(String),
    Expr(Expr),
}

pub(crate) struct RsxMatch {
    pub(crate) expr: Expr,
    pub(crate) arms: Vec<RsxMatchArm>,
}

pub(crate) struct RsxMatchArm {
    pub(crate) pat: syn::Pat,
    pub(crate) guard: Option<Expr>,
    pub(crate) body: Vec<RsxChild>,
}

pub(crate) struct RsxIf {
    pub(crate) cond: Expr,
    pub(crate) then_children: Vec<RsxChild>,
    pub(crate) else_branch: Option<RsxElse>,
}

pub(crate) enum RsxElse {
    ElseIf(Box<RsxIf>),
    Else(Vec<RsxChild>),
}

pub(crate) struct RsxFor {
    pub(crate) pat: syn::Pat,
    pub(crate) iter: Expr,
    pub(crate) body: Vec<RsxChild>,
}

pub(crate) enum KeyValue {
    Lit(LitStr),
    Expr(Expr),
}

pub(crate) enum AttrValue {
    Lit(LitStr),
    Expr(Expr),
    BoolTrue(Span),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReactEventKind {
    Mouse,
    Change,
    TextAreaChange,
    SelectChange,
    Form,
    Keyboard,
    Focus,
    Synthetic,
}

impl ReactEventKind {
    pub(super) fn from_js_event_name_for_tag(tag: &str, js_event_name: &str) -> Self {
        match js_event_name {
            "onClick" | "onDoubleClick" | "onMouseDown" | "onMouseUp" | "onMouseEnter"
            | "onMouseLeave" | "onMouseMove" => Self::Mouse,
            "onChange" | "onInput" => match tag {
                "input" => Self::Change,
                "textarea" => Self::TextAreaChange,
                "select" => Self::SelectChange,
                _ => Self::Form,
            },
            "onSubmit" => Self::Form,
            "onKeyDown" | "onKeyUp" | "onKeyPress" => Self::Keyboard,
            "onFocus" | "onBlur" => Self::Focus,
            _ => Self::Synthetic,
        }
    }

    const fn type_name(self) -> &'static str {
        match self {
            Self::Mouse => "MouseEvent",
            Self::Change => "ChangeEvent",
            Self::TextAreaChange => "TextAreaChangeEvent",
            Self::SelectChange => "SelectChangeEvent",
            Self::Form => "FormEvent",
            Self::Keyboard => "KeyboardEvent",
            Self::Focus => "FocusEvent",
            Self::Synthetic => "SyntheticEvent",
        }
    }

    pub(super) fn type_ident(self) -> Ident {
        format_ident!("{}", self.type_name())
    }
}

pub(crate) enum HtmlAttr {
    Prop {
        js_name: String,
        value: AttrValue,
    },
    Event {
        js_name: String,
        event_kind: ReactEventKind,
        handler: Expr,
    },
    Spread(Expr),
}

pub(crate) enum ComponentAttr {
    Prop(ComponentProp),
    DataOrAria { js_name: String, value: AttrValue },
    Spread(Expr),
}

pub(crate) struct ComponentProp {
    pub(crate) ident: Ident,
    pub(crate) value: AttrValue,
}
