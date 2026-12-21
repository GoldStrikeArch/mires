use std::collections::BTreeMap;

use crate::ast::{ExportKind, ParamKind, TsParam, TsPrimitive, TsType, TsTypeParam};

use super::react::{ComponentExport, ComponentRoot, ComponentSig, PropsSpec};
use super::rust_type::{RustPrimitive, RustType};
use super::ts_ops::{substitute_type, type_param_ref};

#[test]
fn rust_type_structural_predicates_and_rendering() {
    let opt = RustType::js_string().option_wrap();
    assert!(opt.is_option());
    assert_eq!(opt.to_string(), "Option<JsString>");
    // Idempotent option wrapping and Unit -> Option<JsValue> fallback.
    assert_eq!(opt.clone().option_wrap(), opt);
    assert_eq!(RustType::Unit.option_wrap().to_string(), "Option<JsValue>");

    // Shadow-aware rendering qualifies prelude and mires types cleanly.
    assert_eq!(
        opt.render(&|id| matches!(id, "Option" | "JsString")),
        "::core::option::Option<::mires::JsString>"
    );

    let arr = RustType::JsArray(Box::new(RustType::GenericParam("T".to_owned())));
    assert!(arr.is_js_array());
    assert!(arr.mentions_param("T"));
    assert!(!arr.mentions_param("U"));
    assert_eq!(arr.to_string(), "JsArray<T>");

    let prom = RustType::TypedPromise(Box::new(RustType::Primitive(RustPrimitive::F64)));
    assert!(prom.is_typed_promise());
    assert_eq!(prom.to_string(), "TypedPromise<f64>");

    // `mentions_param` never falsely matches type/module path segments like `ns::T`.
    let qualified = RustType::Named {
        path: "ns::T".to_owned(),
        args: vec![RustType::GenericParam("U".to_owned())],
    };
    assert!(!qualified.mentions_param("T"));
    assert!(qualified.mentions_param("U"));

    // `JsFn` renders 0-, 1-, and multi-arg tuple signatures accurately.
    let fn0 = RustType::JsFn {
        args: vec![],
        ret: Box::new(RustType::Unit),
    };
    let fn1 = RustType::JsFn {
        args: vec![RustType::Primitive(RustPrimitive::F64)],
        ret: Box::new(RustType::Primitive(RustPrimitive::Bool)),
    };
    let fn2 = RustType::JsFn {
        args: vec![
            RustType::GenericParam("A".to_owned()),
            RustType::js_string(),
        ],
        ret: Box::new(RustType::GenericParam("B".to_owned())),
    };
    assert_eq!(fn0.to_string(), "JsFn<(), ()>");
    assert_eq!(fn1.to_string(), "JsFn<(f64,), bool>");
    assert_eq!(fn2.to_string(), "JsFn<(A, JsString), B>");
    assert!(fn2.mentions_param("A") && fn2.mentions_param("B"));
}

#[test]
fn substitute_type_respects_function_type_param_shadowing() {
    let mut subst = BTreeMap::new();
    subst.insert("T".to_owned(), type_param_ref("TReplaced".to_owned()));
    subst.insert("U".to_owned(), type_param_ref("UReplaced".to_owned()));

    let fn_ty = TsType::Function {
        type_params: vec![TsTypeParam {
            name: "T".to_owned(),
            constraint: None,
            default: None,
        }],
        params: vec![
            TsParam {
                name: "a".to_owned(),
                ty: type_param_ref("T".to_owned()),
                kind: ParamKind::Required,
            },
            TsParam {
                name: "b".to_owned(),
                ty: type_param_ref("U".to_owned()),
                kind: ParamKind::Required,
            },
        ],
        return_type: Box::new(type_param_ref("T".to_owned())),
    };

    let TsType::Function {
        params,
        return_type,
        ..
    } = substitute_type(&fn_ty, &subst)
    else {
        panic!("expected TsType::Function");
    };
    // Shadowed `T` stays `T`; outer `U` is substituted to `UReplaced`.
    assert!(matches!(&params[0].ty, TsType::Reference(r) if r.path == ["T"]));
    assert!(matches!(&params[1].ty, TsType::Reference(r) if r.path == ["UReplaced"]));
    assert!(matches!(return_type.as_ref(), TsType::Reference(r) if r.path == ["T"]));
}

#[test]
fn react_props_spec_and_component_root_enforce_invariants() {
    let bare = PropsSpec::from_wrapper_arg(None, "FC");
    assert!(matches!(bare, PropsSpec::UntypedWrapper("FC")));
    assert!(bare.as_typed().is_none());

    let typed = PropsSpec::from_wrapper_arg(Some(TsType::Primitive(TsPrimitive::String)), "FC");
    assert!(typed.as_typed().is_some());

    // Concrete props take precedence over bare wrapper diagnostics when merging overloads.
    let merged_typed = bare.clone().merge_overload(typed.clone());
    assert!(matches!(
        merged_typed,
        PropsSpec::Typed(TsType::Primitive(TsPrimitive::String))
    ));

    let merged_both =
        typed.merge_overload(PropsSpec::Typed(TsType::Primitive(TsPrimitive::Number)));
    assert!(matches!(merged_both, PropsSpec::Typed(TsType::Union(arms)) if arms.len() == 2));

    let merged_wrapper = PropsSpec::None.merge_overload(bare);
    assert!(matches!(merged_wrapper, PropsSpec::UntypedWrapper("FC")));

    // BundleOnly roots carry no callable signature; Callable roots carry ComponentSig.
    let bundle = ComponentRoot::BundleOnly;
    assert!(!bundle.is_callable());
    assert!(bundle.as_callable().is_none());

    let callable = ComponentRoot::Callable(ComponentSig::new(Vec::new(), PropsSpec::None));
    assert!(callable.is_callable());
    assert!(callable.as_callable().is_some());

    // ComponentExport distinguishes `export default` from a named `"default"` export.
    let def = ComponentExport::from_export_kind(&ExportKind::Default, "Foo");
    let named_default =
        ComponentExport::from_export_kind(&ExportKind::Named { alias: None }, "default");
    assert!(def.is_default());
    assert_eq!(def.js_name(), "default");
    assert!(!named_default.is_default());
    assert_ne!(def, named_default);
}
