//! HTML and SVG attribute mixin tables and setter codegen for `extern_components!`.

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::Ident;

use crate::props_common::PropsMixin;

use super::setters::{
    emit_optional_setter, OptionalSetterKind, OptionalSetterQuad, OptionalStoreTarget,
};

pub(crate) struct MixinPropMethods {
    pub(crate) main: Vec<TokenStream>,
    pub(crate) lit: Vec<TokenStream>,
    pub(crate) closure: Vec<TokenStream>,
    pub(crate) closure0: Vec<TokenStream>,
}

#[derive(Clone, Copy)]
enum MixinPropKind {
    Str,
    Bool,
    Num,
    NumOrStr,
    Style,
    ReactNode,
    Ref,
    MouseEvent,
    FocusEvent,
    KeyboardEvent,
    ChangeEvent,
    TextAreaChangeEvent,
    SelectChangeEvent,
    FormEvent,
}

struct MixinPropSpec {
    rust_name: &'static str,
    js_key: &'static str,
    kind: MixinPropKind,
}

const COMMON_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "id",
        js_key: "id",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "class_name",
        js_key: "className",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "class",
        js_key: "className",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "style",
        js_key: "style",
        kind: MixinPropKind::Style,
    },
    MixinPropSpec {
        rust_name: "title",
        js_key: "title",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "role",
        js_key: "role",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "hidden",
        js_key: "hidden",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "tab_index",
        js_key: "tabIndex",
        kind: MixinPropKind::Num,
    },
    MixinPropSpec {
        rust_name: "dir",
        js_key: "dir",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "lang",
        js_key: "lang",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "draggable",
        js_key: "draggable",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_label",
        js_key: "aria-label",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_labelledby",
        js_key: "aria-labelledby",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_describedby",
        js_key: "aria-describedby",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_expanded",
        js_key: "aria-expanded",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_controls",
        js_key: "aria-controls",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_hidden",
        js_key: "aria-hidden",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_disabled",
        js_key: "aria-disabled",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_selected",
        js_key: "aria-selected",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_checked",
        js_key: "aria-checked",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "aria_current",
        js_key: "aria-current",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_live",
        js_key: "aria-live",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "aria_haspopup",
        js_key: "aria-haspopup",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "as_child",
        js_key: "asChild",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "ref",
        js_key: "ref",
        kind: MixinPropKind::Ref,
    },
    MixinPropSpec {
        rust_name: "node_ref",
        js_key: "ref",
        kind: MixinPropKind::Ref,
    },
    MixinPropSpec {
        rust_name: "on_click",
        js_key: "onClick",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_double_click",
        js_key: "onDoubleClick",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_mouse_down",
        js_key: "onMouseDown",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_mouse_up",
        js_key: "onMouseUp",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_mouse_enter",
        js_key: "onMouseEnter",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_mouse_leave",
        js_key: "onMouseLeave",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_pointer_down",
        js_key: "onPointerDown",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_pointer_up",
        js_key: "onPointerUp",
        kind: MixinPropKind::MouseEvent,
    },
    MixinPropSpec {
        rust_name: "on_focus",
        js_key: "onFocus",
        kind: MixinPropKind::FocusEvent,
    },
    MixinPropSpec {
        rust_name: "on_blur",
        js_key: "onBlur",
        kind: MixinPropKind::FocusEvent,
    },
    MixinPropSpec {
        rust_name: "on_key_down",
        js_key: "onKeyDown",
        kind: MixinPropKind::KeyboardEvent,
    },
    MixinPropSpec {
        rust_name: "on_key_up",
        js_key: "onKeyUp",
        kind: MixinPropKind::KeyboardEvent,
    },
];

const BUTTON_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "disabled",
        js_key: "disabled",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "type",
        js_key: "type",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "name",
        js_key: "name",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "value",
        js_key: "value",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "auto_focus",
        js_key: "autoFocus",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "form",
        js_key: "form",
        kind: MixinPropKind::Str,
    },
];

const INPUT_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "type",
        js_key: "type",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "name",
        js_key: "name",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "value",
        js_key: "value",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "default_value",
        js_key: "defaultValue",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "placeholder",
        js_key: "placeholder",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "checked",
        js_key: "checked",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "default_checked",
        js_key: "defaultChecked",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "disabled",
        js_key: "disabled",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "read_only",
        js_key: "readOnly",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "required",
        js_key: "required",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "auto_focus",
        js_key: "autoFocus",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "auto_complete",
        js_key: "autoComplete",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "min",
        js_key: "min",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "max",
        js_key: "max",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "step",
        js_key: "step",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "on_change",
        js_key: "onChange",
        kind: MixinPropKind::ChangeEvent,
    },
    MixinPropSpec {
        rust_name: "on_input",
        js_key: "onInput",
        kind: MixinPropKind::ChangeEvent,
    },
];

const TEXTAREA_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "name",
        js_key: "name",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "value",
        js_key: "value",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "default_value",
        js_key: "defaultValue",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "placeholder",
        js_key: "placeholder",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "disabled",
        js_key: "disabled",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "read_only",
        js_key: "readOnly",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "required",
        js_key: "required",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "rows",
        js_key: "rows",
        kind: MixinPropKind::Num,
    },
    MixinPropSpec {
        rust_name: "cols",
        js_key: "cols",
        kind: MixinPropKind::Num,
    },
    MixinPropSpec {
        rust_name: "on_change",
        js_key: "onChange",
        kind: MixinPropKind::TextAreaChangeEvent,
    },
    MixinPropSpec {
        rust_name: "on_input",
        js_key: "onInput",
        kind: MixinPropKind::TextAreaChangeEvent,
    },
];

const SELECT_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "name",
        js_key: "name",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "value",
        js_key: "value",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "default_value",
        js_key: "defaultValue",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "disabled",
        js_key: "disabled",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "required",
        js_key: "required",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "multiple",
        js_key: "multiple",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "on_change",
        js_key: "onChange",
        kind: MixinPropKind::SelectChangeEvent,
    },
    MixinPropSpec {
        rust_name: "on_input",
        js_key: "onInput",
        kind: MixinPropKind::SelectChangeEvent,
    },
];

const ANCHOR_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "href",
        js_key: "href",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "target",
        js_key: "target",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "rel",
        js_key: "rel",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "download",
        js_key: "download",
        kind: MixinPropKind::Str,
    },
];

const FORM_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "action",
        js_key: "action",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "method",
        js_key: "method",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "no_validate",
        js_key: "noValidate",
        kind: MixinPropKind::Bool,
    },
    MixinPropSpec {
        rust_name: "on_submit",
        js_key: "onSubmit",
        kind: MixinPropKind::FormEvent,
    },
];

const LABEL_MIXIN_PROPS: &[MixinPropSpec] = &[MixinPropSpec {
    rust_name: "html_for",
    js_key: "htmlFor",
    kind: MixinPropKind::Str,
}];

const IMG_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "src",
        js_key: "src",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "alt",
        js_key: "alt",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "width",
        js_key: "width",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "height",
        js_key: "height",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "loading",
        js_key: "loading",
        kind: MixinPropKind::Str,
    },
];

const SVG_MIXIN_PROPS: &[MixinPropSpec] = &[
    MixinPropSpec {
        rust_name: "width",
        js_key: "width",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "height",
        js_key: "height",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "view_box",
        js_key: "viewBox",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "color",
        js_key: "color",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "fill",
        js_key: "fill",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "stroke",
        js_key: "stroke",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "stroke_width",
        js_key: "strokeWidth",
        kind: MixinPropKind::NumOrStr,
    },
    MixinPropSpec {
        rust_name: "stroke_linecap",
        js_key: "strokeLinecap",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "stroke_linejoin",
        js_key: "strokeLinejoin",
        kind: MixinPropKind::Str,
    },
    MixinPropSpec {
        rust_name: "xmlns",
        js_key: "xmlns",
        kind: MixinPropKind::Str,
    },
];

const CHILDREN_MIXIN_PROP: MixinPropSpec = MixinPropSpec {
    rust_name: "children",
    js_key: "children",
    kind: MixinPropKind::ReactNode,
};

pub(crate) fn emit_mixin_prop_methods(
    mixins: &[PropsMixin],
    seen_rust_names: &mut BTreeSet<String>,
    seen_js_keys: &mut BTreeSet<String>,
    builder_ty: &TokenStream,
) -> MixinPropMethods {
    if mixins.is_empty() {
        return MixinPropMethods {
            main: Vec::new(),
            lit: Vec::new(),
            closure: Vec::new(),
            closure0: Vec::new(),
        };
    }
    let mut specs: Vec<&MixinPropSpec> = Vec::new();
    let mut include_children = false;
    for mixin in mixins {
        specs.extend(COMMON_MIXIN_PROPS.iter());
        match mixin {
            PropsMixin::Html(None) => {
                include_children = true;
            }
            PropsMixin::Html(Some(tag)) => match tag.as_str() {
                "button" => {
                    specs.extend(BUTTON_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "input" => {
                    specs.extend(INPUT_MIXIN_PROPS.iter());
                }
                "textarea" => {
                    specs.extend(TEXTAREA_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "select" => {
                    specs.extend(SELECT_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "a" => {
                    specs.extend(ANCHOR_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "form" => {
                    specs.extend(FORM_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "label" => {
                    specs.extend(LABEL_MIXIN_PROPS.iter());
                    include_children = true;
                }
                "img" => {
                    specs.extend(IMG_MIXIN_PROPS.iter());
                }
                _ => {
                    include_children = true;
                }
            },
            PropsMixin::Svg => {
                specs.extend(SVG_MIXIN_PROPS.iter());
                include_children = true;
            }
        }
    }
    if include_children {
        specs.push(&CHILDREN_MIXIN_PROP);
    }

    let mut main = Vec::new();
    let mut lit = Vec::new();
    let mut closure = Vec::new();
    let mut closure0 = Vec::new();
    for spec in specs {
        let is_alias = matches!(spec.rust_name, "class" | "node_ref");
        if seen_rust_names.contains(spec.rust_name) {
            continue;
        }
        if !is_alias && seen_js_keys.contains(spec.js_key) {
            continue;
        }
        seen_rust_names.insert(spec.rust_name.to_owned());
        if !is_alias {
            seen_js_keys.insert(spec.js_key.to_owned());
        }
        let quad = emit_single_mixin_setter(spec, builder_ty);
        main.push(quad.main);
        lit.push(quad.lit);
        closure.push(quad.closure);
        closure0.push(quad.closure0);
    }
    MixinPropMethods {
        main,
        lit,
        closure,
        closure0,
    }
}

fn mixin_rust_ident(name: &str) -> Ident {
    match name {
        "type" | "ref" => Ident::new_raw(name, Span::call_site()),
        other => Ident::new(other, Span::call_site()),
    }
}

fn emit_single_mixin_setter(spec: &MixinPropSpec, builder_ty: &TokenStream) -> OptionalSetterQuad {
    let field_ident = mixin_rust_ident(spec.rust_name);
    let target = OptionalStoreTarget::MixinAttr {
        js_key: spec.js_key,
    };
    let kind = match spec.kind {
        MixinPropKind::Str => OptionalSetterKind::OwnedString,
        MixinPropKind::Bool => OptionalSetterKind::Bool,
        MixinPropKind::Num => OptionalSetterKind::JsNum,
        MixinPropKind::NumOrStr => OptionalSetterKind::NumOrStr,
        MixinPropKind::Style => OptionalSetterKind::Style,
        MixinPropKind::ReactNode => OptionalSetterKind::ReactNode,
        MixinPropKind::Ref => OptionalSetterKind::Ref,
        MixinPropKind::MouseEvent
        | MixinPropKind::FocusEvent
        | MixinPropKind::KeyboardEvent
        | MixinPropKind::ChangeEvent
        | MixinPropKind::TextAreaChangeEvent
        | MixinPropKind::SelectChangeEvent
        | MixinPropKind::FormEvent => {
            let ev_ty = match spec.kind {
                MixinPropKind::MouseEvent => quote! { ::mires_react::__private::MouseEvent },
                MixinPropKind::FocusEvent => quote! { ::mires_react::__private::FocusEvent },
                MixinPropKind::KeyboardEvent => quote! { ::mires_react::__private::KeyboardEvent },
                MixinPropKind::ChangeEvent => quote! { ::mires_react::__private::ChangeEvent },
                MixinPropKind::TextAreaChangeEvent => {
                    quote! { ::mires_react::__private::TextAreaChangeEvent }
                }
                MixinPropKind::SelectChangeEvent => {
                    quote! { ::mires_react::__private::SelectChangeEvent }
                }
                MixinPropKind::FormEvent => quote! { ::mires_react::__private::FormEvent },
                _ => unreachable!(),
            };
            OptionalSetterKind::Callback {
                cb_ty: quote! { ::mires_react::__private::Callback<#ev_ty> },
                payload_ty: ev_ty,
                where_clause: quote! {},
            }
        }
    };
    emit_optional_setter(&field_ident, &target, &kind, builder_ty)
}
