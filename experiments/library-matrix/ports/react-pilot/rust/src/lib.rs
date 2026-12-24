//! The React pilot (libraries/react-pilot/reference.mjs) on `mires-react`.

#![forbid(unsafe_code)]

use std::cell::Cell;
use std::rc::Rc;

use mires::{js_bindings, js_export, JsArray, JsFn, JsValue};
use mires_react::prelude::*;
use mires_web::dom::{document, Element as DomElement};

js_bindings! {
    #[js(get = "count")]
    fn input_count(input: JsValue) -> i32;

    #[js(get = "clicks")]
    fn input_clicks(input: JsValue) -> i32;
}

js_bindings! {
    module = "react-dom";

    #[js(call = "flushSync")]
    fn react_flush_sync(callback: JsFn<(), ()>);
}

fn flush_sync(callback: impl Fn() + 'static) {
    react_flush_sync(JsFn::new(callback));
}

thread_local! {
    static EFFECTS: Cell<i32> = const { Cell::new(0) };
}

#[component]
fn Item(id: i32, active: bool, select: Callback<i32>) -> Element {
    let class = if active { "active" } else { "" };
    rsx! { <li class={class} on_click={move |_: MouseEvent| select.emit(id)}>"item "{id}</li> }
}

#[component]
fn App(count: i32) -> Element {
    let (clicks, set_clicks) = use_state(|| 0_i32);
    let (selected, set_selected) = use_state(|| -1_i32);
    let select = use_callback(move |id: i32| set_selected.set(id), ());
    let button = use_typed_dom_ref::<DomElement>();
    let clicks = clicks.get();
    let selected = selected.get();
    use_effect(
        move || {
            EFFECTS.with(|effects| effects.set(effects.get() + 1));
            if let Some(element) = button.current() {
                element.set_attribute("title", &format!("clicked {clicks}"));
            }
        },
        clicks,
    );
    let items: Vec<Element> = (0..count + clicks)
        .map(|id| rsx! { <Item key={id} id={id} active={id == selected} select={select} /> })
        .collect();
    rsx! {
        <div>
            <button ref={button} on_click={move |_: MouseEvent| set_clicks.update(|n| n + 1)}>{clicks}</button>
            <ul style={Style::new().height(format!("{count}px"))}>{items}</ul>
        </div>
    }
}

fn query(host: DomElement, selector: &str) -> DomElement {
    host.query_selector(selector)
        .expect("the pilot renders this element")
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    EFFECTS.with(|effects| effects.set(0));
    let page = document();
    let host = page.create_element("div");
    page.body()
        .expect("a page has a body")
        .append_child(host.into());
    let root = create_root(host);
    let count = input_count(input);
    let root = {
        let slot = Rc::new(Cell::new(Some(root)));
        let shared = slot.clone();
        flush_sync(move || {
            let root = shared.take().expect("flushSync runs its callback once");
            root.render(rsx! { <App count={count} /> });
            shared.set(Some(root));
        });
        slot.take().expect("the callback returned the root")
    };
    let mut out = JsArray::<JsValue>::new();
    out.push(JsValue::erase(host.inner_html().as_str()));
    for i in 0..input_clicks(input) {
        flush_sync(move || query(host, "button").click());
        let items = host.query_selector_all("li");
        let len = items.len();
        let index = (i as usize * 7) % len;
        flush_sync(move || items.get(index).expect("index is in range").click());
        let mut row = JsArray::<JsValue>::new();
        row.push(JsValue::erase(len));
        row.push(JsValue::erase(
            query(host, ".active").text_content().as_str(),
        ));
        out.push(row.as_value());
    }
    out.push(JsValue::erase(host.inner_html().as_str()));
    out.push(JsValue::erase(EFFECTS.with(Cell::get)));
    let root = Cell::new(Some(root));
    flush_sync(move || {
        if let Some(root) = root.take() {
            root.unmount();
        }
    });
    host.remove();
    out.as_value()
}
