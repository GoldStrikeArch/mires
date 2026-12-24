//! The keyed `react-hooks` entry of js-framework-benchmark on `mires-react`: the four components
//! and the driver of libraries/js-framework/reference.mjs.

#![forbid(unsafe_code)]

mod store;

use std::cell::RefCell;
use std::rc::Rc;

use mires::{js_bindings, js_export, JsArray, JsFn, JsString, JsValue};
use mires_react::prelude::*;
use mires_web::dom::{document, Element as DomElement};

use store::{initial_state, reducer, reset, Action, Mulberry32, RowData};

js_bindings! {
    #[js(get = "seed")]
    fn input_seed(input: JsValue) -> i32;

    #[js(get = "salt")]
    fn input_salt(input: JsValue) -> i32;

    #[js(get = "rows")]
    fn input_rows(input: JsValue) -> usize;

    #[js(get = "repeat")]
    fn input_repeat(input: JsValue) -> i32;

    #[js(get = "script")]
    fn input_script(input: JsValue) -> JsArray<JsString>;

    #[js(get = "detail")]
    fn input_detail(input: JsValue) -> bool;

    #[js(get = "childElementCount")]
    fn child_element_count(element: DomElement) -> usize;
}

js_bindings! {
    module = "react-dom";

    #[js(call = "flushSync")]
    fn react_flush_sync(callback: JsFn<(), ()>);
}

fn flush_sync(callback: impl Fn() + 'static) {
    react_flush_sync(JsFn::new(callback));
}

// `render = "react"` keeps each of these a React component of its own, as in the reference; the
// default would compile a component without hooks into its caller.

#[component(render = "react", no_memo)]
fn Row(selected: bool, item: Rc<RowData>, dispatch: Dispatch<Action>) -> Element {
    let id = item.id;
    let class = if selected { "danger" } else { "" };
    rsx! {
        <tr class={class}>
            <td class="col-md-1">{id}</td>
            <td class="col-md-4">
                <a on_click={move |_: MouseEvent| dispatch.dispatch(Action::Select(id))}>{item.label.as_str()}</a>
            </td>
            <td class="col-md-1">
                <a on_click={move |_: MouseEvent| dispatch.dispatch(Action::Remove(id))}>
                    <span class="glyphicon glyphicon-remove" aria-hidden="true" />
                </a>
            </td>
            <td class="col-md-6" />
        </tr>
    }
}

#[component(render = "react", no_memo)]
fn Button(id: &'static str, title: &'static str, cb: Callback<MouseEvent>) -> Element {
    rsx! {
        <div class="col-sm-6 smallpad">
            <button type="button" class="btn btn-primary btn-block" id={id} on_click={cb}>{title}</button>
        </div>
    }
}

#[component(render = "react", no_memo)]
fn Jumbotron(dispatch: Dispatch<Action>) -> Element {
    rsx! {
        <div class="jumbotron">
            <div class="row">
                <div class="col-md-6"><h1>"React Hooks keyed"</h1></div>
                <div class="col-md-6">
                    <div class="row">
                        <Button id="run" title="Create 1,000 rows" cb={Callback::new(move |_| dispatch.dispatch(Action::Run))} />
                        <Button id="runlots" title="Create 10,000 rows" cb={Callback::new(move |_| dispatch.dispatch(Action::RunLots))} />
                        <Button id="add" title="Append 1,000 rows" cb={Callback::new(move |_| dispatch.dispatch(Action::Add))} />
                        <Button id="update" title="Update every 10th row" cb={Callback::new(move |_| dispatch.dispatch(Action::Update))} />
                        <Button id="clear" title="Clear" cb={Callback::new(move |_| dispatch.dispatch(Action::Clear))} />
                        <Button id="swaprows" title="Swap Rows" cb={Callback::new(move |_| dispatch.dispatch(Action::SwapRows))} />
                    </div>
                </div>
            </div>
        </div>
    }
}

#[component(render = "react")]
fn Main() -> Element {
    let (state, dispatch) = use_reducer(reducer, initial_state);
    let rows: Vec<Element> = state.with(|state| {
        let selected = state.selected;
        state
            .data
            .iter()
            .map(|item| {
                rsx! { <Row key={item.id} item={Rc::clone(item)} selected={selected == item.id} dispatch={dispatch} /> }
            })
            .collect()
    });
    rsx! {
        <div class="container">
            <Jumbotron dispatch={dispatch} />
            <table class="table table-hover table-striped test-data">
                <tbody>{rows}</tbody>
            </table>
            <span class="preloadicon glyphicon glyphicon-remove" aria-hidden="true" />
        </div>
    }
}

fn query(host: DomElement, selector: &str) -> DomElement {
    host.query_selector(selector)
        .expect("the application renders this element")
}

fn click(node: DomElement) {
    flush_sync(move || node.click());
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let (seed, salt) = (input_seed(input), input_salt(input));
    let detail = input_detail(input);
    reset(seed + salt, 1 + salt, input_rows(input));
    let mut pick = Mulberry32::new(seed);
    let page = document();
    let host = page.create_element("div");
    page.body()
        .expect("a page has a body")
        .append_child(host.into());
    let root = Rc::new(RefCell::new(Some(create_root(host))));
    {
        let root = Rc::clone(&root);
        flush_sync(move || {
            if let Some(root) = root.borrow().as_ref() {
                root.render(rsx! { <Main /> });
            }
        });
    }
    let mut out = JsArray::<JsValue>::new();
    if detail {
        out.push(JsValue::erase(host.inner_html().as_str()));
    }
    let body = query(host, "tbody");
    let child = move |index: usize| body.children().get(index).expect("the table has this row");
    let script = input_script(input);
    for _ in 0..input_repeat(input) {
        for step in 0..script.len() {
            let op = script.get(step).to_rust_string();
            if op == "select" || op == "remove" {
                let count = child_element_count(body);
                if count > 0 {
                    let row = child((pick.next() * count as f64) as usize);
                    let link = row.query_selector_all("a").get(usize::from(op != "select"));
                    click(link.expect("a row has two links"));
                }
            } else {
                click(query(host, &format!("#{op}")));
            }
            let count = child_element_count(body);
            let mut cells = JsArray::<JsValue>::new();
            cells.push(JsValue::erase(count));
            if count > 0 {
                for index in [0, count / 2, count - 1] {
                    cells.push(JsValue::erase(child(index).text_content().as_str()));
                }
                cells.push(JsValue::erase(body.query_selector_all(".danger").len()));
            }
            out.push(cells.as_value());
            if detail {
                out.push(JsValue::erase(host.inner_html().as_str()));
            }
        }
    }
    flush_sync(move || {
        if let Some(root) = root.take() {
            root.unmount();
        }
    });
    host.remove();
    out.as_value()
}
