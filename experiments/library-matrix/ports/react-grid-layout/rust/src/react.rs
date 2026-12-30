//! The parts of React that `mires-react` has no binding for.

use std::marker::PhantomData;

use mires::{js_bindings, HostBox, JsArray, JsFn, JsObject, JsValue};
use mires_react::prelude::*;
use mires_web::dom::Element as DomElement;

type Render = JsFn<(RestProps,), Element>;

js_bindings! {
    module = "react";

    #[js(call = "Children.forEach")]
    fn react_for_each(children: ReactNode, visit: JsFn<(JsValue,), ()>);

    #[js(call = "Children.map")]
    fn react_map(children: ReactNode, render: JsFn<(JsValue,), ReactNode>) -> ReactNode;

    #[js(call = "Children.only")]
    pub fn only_child(children: Element) -> Element;

    #[js(call = "Children.toArray")]
    pub fn children_to_array(children: ReactNode) -> JsArray<JsValue>;

    #[js(call = "cloneElement")]
    pub fn clone_element(element: Element, props: RestProps) -> Element;

    #[js(call = "createRef")]
    pub fn create_dom_ref() -> NodeRef<DomElement>;

    #[js(call = "isValidElement")]
    fn is_valid_element(value: JsValue) -> bool;

    #[js(call = "memo")]
    fn react_memo(component: Render, is_same: JsFn<(RestProps, RestProps), bool>) -> JsValue;
}

js_bindings! {
    #[js(get = "key", nullable)]
    fn raw_key(element: Element) -> Option<&'static str>;

    #[js(get = "props")]
    pub fn props_of(element: Element) -> RestProps;
}

pub fn key_of(element: Element) -> Option<&'static str> {
    raw_key(element)
}

/// A child that is an element. React allows other children, which the grid leaves out.
fn as_element(child: JsValue) -> Option<Element> {
    is_valid_element(child).then(|| child.read())
}

pub fn for_each_element(children: ReactNode, mut visit: impl FnMut(Element)) {
    let visit = |child| {
        if let Some(element) = as_element(child) {
            visit(element);
        }
    };
    JsFn::with_scoped_mut(visit, |visit| react_for_each(children, visit));
}

pub fn map_elements(
    children: ReactNode,
    mut render: impl FnMut(Element) -> Option<Element>,
) -> ReactNode {
    let render = |child| as_element(child).and_then(&mut render).into_react_node();
    JsFn::with_scoped_mut(render, |render| react_map(children, render))
}

/// The class of an element.
pub fn class_of(props: RestProps) -> Option<&'static str> {
    let class_name = props.get("className");
    (!class_name.is_undefined()).then(|| class_name.read())
}

/// A component with its Rust props in one JS prop. Unlike a `#[component]`, it can compare its props
/// itself and sees the props that `cloneElement` adds.
pub struct BoxedComponent<P>(JsValue, PhantomData<fn(P)>);

const PROPS: &str = "value";

fn with_props<P: 'static, R>(props: RestProps, read: impl FnOnce(&P) -> R) -> R {
    HostBox::<P>::from_value_unchecked(props.get(PROPS)).with_ref(read)
}

fn boxed_props<P: 'static>(props: P) -> JsObject {
    let boxed = HostBox::new(props).as_value();
    RestProps::new().with(PROPS, boxed).into_object()
}

fn render_with<P: Clone + 'static>(render: fn(P, RestProps) -> Element) -> Render {
    JsFn::new(move |props: RestProps| render(with_props(props, P::clone), props))
}

impl<P: Clone + 'static> BoxedComponent<P> {
    pub fn new(render: fn(P, RestProps) -> Element) -> Self {
        Self(render_with(render).as_value(), PhantomData)
    }

    /// `React.memo` with a comparison.
    pub fn memo(render: fn(P, RestProps) -> Element, is_same: fn(&P, &P) -> bool) -> Self {
        let is_same = JsFn::new(move |previous: RestProps, next: RestProps| {
            with_props(previous, |previous| {
                with_props(next, |next| is_same(previous, next))
            })
        });
        Self(react_memo(render_with(render), is_same), PhantomData)
    }

    pub fn element(&self, props: P) -> Element {
        create_element_raw(self.0, boxed_props(props))
    }

    pub fn keyed_element(&self, key: &str, props: P) -> Element {
        create_element_raw_keyed(self.0, boxed_props(props), key)
    }
}

/// A ref that holds the value of the latest render.
pub fn use_latest<T: Clone + 'static>(value: &T) -> Ref<T> {
    let latest = use_ref(|| value.clone());
    latest.set(value.clone());
    latest
}
