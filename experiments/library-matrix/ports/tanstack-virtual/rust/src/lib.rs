//! The "variable" list of the TanStack Virtual documentation and its seeded user, after
//! libraries/tanstack-virtual/reference.mjs, on `mires-react`.

#![forbid(unsafe_code)]

mod measurements;
mod memo;
mod options;
mod page;
mod use_virtualizer;
mod virtualizer;

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use mires::{js_bindings, js_export, JsArray, JsValue};
use mires_react::prelude::*;
use mires_web::dom::{document, Element as DomElement};
use mires_web::events::Event;

use options::{Config, VirtualItem};
use use_virtualizer::{flush_sync, use_virtualizer, HookOptions};
use virtualizer::{Align, Virtualizer};

js_bindings! {
    #[js(get = "seed")]
    fn input_seed(input: JsValue) -> i32;

    #[js(get = "salt")]
    fn input_salt(input: JsValue) -> i32;

    #[js(get = "count")]
    fn input_count(input: JsValue) -> usize;

    #[js(get = "chunk")]
    fn input_chunk(input: JsValue) -> usize;

    #[js(get = "grows")]
    fn input_grows(input: JsValue) -> usize;

    #[js(get = "height")]
    fn input_height(input: JsValue) -> f64;

    #[js(get = "overscan")]
    fn input_overscan(input: JsValue) -> usize;

    #[js(get = "steps")]
    fn input_steps(input: JsValue) -> usize;

    #[js(get = "detail")]
    fn input_detail(input: JsValue) -> bool;
}

struct Mulberry32 {
    state: Cell<u32>,
}

impl Mulberry32 {
    const fn new(seed: i32) -> Self {
        Self {
            state: Cell::new(seed as u32),
        }
    }

    fn next(&self) -> f64 {
        let s = self.state.get().wrapping_add(0x6d2b_79f5);
        self.state.set(s);
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    fn int(&self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }
}

/// `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional.
fn mix(hash: i32, value: f64) -> i32 {
    let sum = (f64::from(hash.wrapping_mul(31)) + value).trunc();
    (sum - 4_294_967_296.0 * ((sum + 2_147_483_648.0) / 4_294_967_296.0).floor()) as i32
}

type Handle = Rc<RefCell<Option<Rc<Virtualizer>>>>;

fn row(item: &VirtualItem) -> Element {
    let style = Style::new()
        .set("position", "absolute")
        .set("top", 0)
        .set("left", 0)
        .set("width", "100%")
        .set("height", format!("{}px", item.size))
        .set("transform", format!("translateY({}px)", item.start));
    let class = if item.index % 2 == 0 { "even" } else { "odd" };
    rsx! { <div key={item.index} class={class} style={style}>{format!("Row {}", item.index)}</div> }
}

#[component(render = "react", no_memo)]
fn List(
    sizes: Rc<Vec<f64>>,
    initial_count: usize,
    chunk: usize,
    height: f64,
    overscan: usize,
    handle: Handle,
) -> Element {
    let parent_ref = use_typed_dom_ref::<DomElement>();
    let (count, set_count) = use_state(move || initial_count);
    let virtualizer = use_virtualizer(
        Config {
            count: count.get(),
            get_scroll_element: Rc::new(move || parent_ref.current()),
            estimate_size: Rc::new(move |index| sizes[index]),
            overscan: Some(overscan),
            initial_offset: None,
            on_change: None,
        },
        HookOptions {
            use_flush_sync: true,
            direct_dom_updates: false,
        },
    );
    virtualizer.set_should_adjust_scroll_position_on_item_size_change(Rc::new(|_, _, _| false));
    handle.replace(Some(Rc::clone(&virtualizer)));
    let list_style = Style::new()
        .set("height", format!("{height}px"))
        .set("width", "400px")
        .set("overflow", "auto");
    let sizer_style = Style::new()
        .set("height", format!("{}px", virtualizer.get_total_size()))
        .set("width", "100%")
        .set("position", "relative");
    let rows: Vec<Element> = virtualizer
        .get_virtual_items()
        .iter()
        .map(|item| row(item))
        .collect();
    rsx! {
        <div class="app">
            <button type="button" on_click={move |_: MouseEvent| set_count.update(move |value| value + chunk)}>"Load more"</button>
            <div ref={parent_ref} class="list" style={list_style}>
                <div style={sizer_style}>{rows}</div>
            </div>
        </div>
    }
}

fn query(host: DomElement, selector: &str) -> DomElement {
    host.query_selector(selector)
        .expect("the application renders this element")
}

struct User {
    list: DomElement,
    virtualizer: Rc<Virtualizer>,
    hash: i32,
    rendered: usize,
}

impl User {
    fn look(&mut self) {
        let items = self.virtualizer.get_virtual_items();
        self.rendered += items.len();
        for item in items.iter() {
            self.hash = mix(
                mix(mix(self.hash, item.index as f64), item.start),
                item.size,
            );
        }
    }

    fn scroll_to(&mut self, top: f64) {
        self.list.set_scroll_top(top);
        self.list.dispatch_event(Event::new("scroll"));
        self.look();
    }
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let (seed, count, chunk) = (input_seed(input), input_count(input), input_chunk(input));
    let (height, overscan, detail) = (
        input_height(input),
        input_overscan(input),
        input_detail(input),
    );
    let random = Rc::new(Mulberry32::new(seed));
    let content = Mulberry32::new(seed + input_salt(input));
    let sizes: Rc<Vec<f64>> = Rc::new(
        (0..count + chunk * input_grows(input))
            .map(|_| 24.0 + (content.next() * 57.0).floor())
            .collect(),
    );
    let handle = Handle::default();
    let page = document();
    let host = page.create_element("div");
    page.body()
        .expect("a page has a body")
        .append_child(host.into());
    let root = Rc::new(RefCell::new(Some(create_root(host))));
    {
        let (root, sizes, handle) = (Rc::clone(&root), Rc::clone(&sizes), Rc::clone(&handle));
        flush_sync(move || {
            if let Some(root) = root.borrow().as_ref() {
                let (sizes, handle) = (Rc::clone(&sizes), Rc::clone(&handle));
                root.render(rsx! {
                    <List sizes={sizes} initial_count={count} chunk={chunk} height={height} overscan={overscan} handle={handle} />
                });
            }
        });
    }
    let mut out = JsArray::<JsValue>::new();
    let (button, list) = (query(host, "button"), query(host, ".list"));
    let virtualizer = handle.take().expect("the list rendered");
    let mut user = User {
        list,
        virtualizer: Rc::clone(&virtualizer),
        hash: 0,
        rendered: 0,
    };
    let mut rows = count;
    user.look();
    if detail {
        out.push(JsValue::erase(host.inner_html().as_str()));
    }
    for step in 0..input_steps(input) {
        let op = random.int(100);
        if op < 35 {
            let reach = virtualizer.get_total_size() - height - 8.0;
            user.scroll_to(8.0 + (random.next() * reach).floor());
        } else if op < 65 {
            let direction = if random.int(2) == 0 { 1.0 } else { -1.0 };
            for _ in 0..4 + random.int(8) {
                let top = list.scroll_top();
                user.scroll_to(top + direction * (8 + random.int(120)) as f64);
            }
        } else if op < 85 {
            let items = virtualizer.get_virtual_items();
            let changes = 1 + random.int(6);
            let (random, virtualizer) = (Rc::clone(&random), Rc::clone(&virtualizer));
            flush_sync(move || {
                for _ in 0..changes {
                    let index = items[random.int(items.len())].index;
                    virtualizer.resize_item(index, (24 + random.int(120)) as f64);
                }
            });
            user.look();
        } else if op < 95 {
            let index = random.int(rows);
            let align = [Align::Start, Align::Center, Align::End, Align::Auto][random.int(4)];
            let (offset, align) = virtualizer
                .get_offset_for_index(index, align)
                .expect("the list has rows");
            user.hash = mix(user.hash, align.name().len() as f64);
            user.scroll_to(offset.floor());
        } else if op < 98 {
            if rows < sizes.len() {
                rows += chunk;
                flush_sync(move || button.click());
                user.look();
            }
        } else {
            let virtualizer = Rc::clone(&virtualizer);
            flush_sync(move || virtualizer.measure());
            user.look();
        }
        if detail || step % 50 == 49 {
            let items = virtualizer.get_virtual_items();
            let mut state = JsArray::<JsValue>::new();
            state.push(JsValue::erase(op));
            state.push(JsValue::erase(rows));
            state.push(JsValue::erase(items[0].index));
            state.push(JsValue::erase(items[items.len() - 1].index));
            state.push(JsValue::erase(virtualizer.get_total_size()));
            state.push(
                virtualizer
                    .scroll_offset()
                    .map_or_else(JsValue::null, JsValue::erase),
            );
            state.push(JsValue::erase(list.scroll_top()));
            state.push(JsValue::erase(user.hash));
            out.push(state.as_value());
        }
        if detail {
            out.push(JsValue::erase(host.inner_html().as_str()));
        }
    }
    let mut last = JsArray::<JsValue>::new();
    last.push(JsValue::erase(user.rendered));
    last.push(JsValue::erase(user.hash));
    out.push(last.as_value());
    flush_sync(move || {
        if let Some(root) = root.take() {
            root.unmount();
        }
    });
    host.remove();
    out.as_value()
}
