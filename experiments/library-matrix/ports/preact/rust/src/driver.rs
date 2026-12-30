//! The driver of libraries/preact/app.mjs.

use std::cell::Cell;

use mires::{js_bindings, JsArray, JsObject, JsString, JsValue};
use mires_web::{
    dispatch_event, document, Element, Event, HtmlCollection, MutationObserver,
    MutationObserverInit, MutationRecord, Node,
};

use crate::app::{AppProps, APP};
use crate::component::Create;
use crate::dom::Dom;
use crate::options::Flush;
use crate::random::{hash_string, Mulberry32};
use crate::render::Root;
use crate::vnode::{Child, Done, Error};
use crate::{hooks, journal, options, store};

js_bindings! {
    #[js(get = "isConnected")]
    fn is_connected(node: Element) -> bool;

    #[js(get = "innerHTML")]
    fn inner_html(node: Element) -> JsString;

    #[js(get = "nodeName")]
    fn node_name(node: Node) -> JsString;

    #[js(get = "data")]
    fn node_data(node: Node) -> JsString;

    #[js(new = "Event")]
    fn new_event(kind: &str, init: JsObject) -> Event;
}

pub struct Input {
    pub seed: i32,
    pub salt: i32,
    pub rows: i32,
    pub depth: i32,
    pub breadth: i32,
    pub text: JsString,
    pub repeat: i32,
    pub script: Vec<String>,
    pub detail: bool,
}

const SAMPLED: usize = 8;

thread_local! {
    static RERENDER: Cell<Option<Flush>> = const { Cell::new(None) };
    static EFFECTS: Cell<Option<Flush>> = const { Cell::new(None) };
}

/// Preact hands over its flushes; the driver runs them once the event has been dispatched.
fn settle() -> Done {
    while let Some(flush) = RERENDER.take().or_else(|| EFFECTS.take()) {
        flush()?;
    }
    Ok(())
}

fn describe(record: MutationRecord) -> String {
    let target = record.target();
    let name = node_name(target).to_rust_string();
    match &*record.record_type() {
        "childList" => format!(
            "{name}+{}-{}",
            record.added_nodes().len(),
            record.removed_nodes().len()
        ),
        "attributes" => format!("{name}@{}", record.attribute_name().unwrap_or_default()),
        _ => format!("~{}", node_data(target).to_rust_string()),
    }
}

fn id_of(row: Element) -> JsString {
    row.children()
        .get(0)
        .map_or_else(|| JsString::from(""), Element::js_text_content)
}

struct Driver<'a> {
    input: &'a Input,
    pick: Mulberry32,
    host: Element,
    root: Root,
    mounts: u32,
    observer: MutationObserver,
    out: JsArray<JsValue>,
}

impl Driver<'_> {
    fn mount(&mut self) -> Done {
        self.mounts += 1;
        self.root.render(APP.with(AppProps {
            size: self.input.rows as usize,
            depth: self.input.depth,
            breadth: self.input.breadth as u32,
            hint: format!("mount {}", self.mounts).into(),
        }))
    }

    fn click_any(&mut self, selector: &str) {
        let nodes = self.host.query_selector_all(selector);
        if !nodes.is_empty() {
            nodes
                .get(self.pick.below(nodes.len()))
                .into_iter()
                .for_each(Element::click);
        }
    }

    fn perform(&mut self, step: &str) -> Done {
        match step {
            "select" => self.click_any(".col-md-4 a"),
            "remove" => self.click_any(".col-md-1 a"),
            "bump" => self.click_any(".bump"),
            "toggle" => self.click_any(".toggle"),
            "fuse" => self.click_any(".fuse"),
            "retry" => self.click_any(".retry"),
            "type" => self.type_text(),
            "render" => self.mount()?,
            "remount" => {
                self.root.render(Child::Empty)?;
                self.mount()?;
            }
            id => {
                if let Some(button) = self.host.query_selector(&format!("#{id}")) {
                    button.click();
                }
            }
        }
        Ok(())
    }

    fn type_text(&self) {
        if let Some(field) = self
            .host
            .query_selector("#text")
            .and_then(Element::try_as_input)
        {
            field.set_js_value(field.js_value().concat(self.input.text));
            let init = JsObject::new();
            init.set("bubbles", JsValue::erase(true));
            dispatch_event(field, new_event("input", init));
        }
    }

    fn rows(&self) -> HtmlCollection {
        self.host
            .query_selector("tbody")
            .expect("the app renders a table")
            .children()
    }

    fn sample_rows(&self) -> Vec<(Element, JsString)> {
        let rows = self.rows();
        let count = rows.len();
        (0..SAMPLED.min(count))
            .filter_map(|index| rows.get(index * count / SAMPLED))
            .map(|row| (row, id_of(row)))
            .collect()
    }

    fn report(&mut self, before: &[(Element, JsString)]) {
        let rows = self.rows();
        let count = rows.len();
        let is_kept = |(node, id): &&(Element, JsString)| {
            is_connected(*node) && id_of(*node).as_value().strictly_equals(id.as_value())
        };
        let counts = [
            count,
            before.iter().filter(is_kept).count(),
            self.host.query_selector_all(".danger").len(),
            journal::length(),
        ];
        let mut line = JsArray::new();
        for value in counts {
            line.push(JsValue::erase(value as u32));
        }
        if count > 0 {
            for row in [0, count / 2, count - 1]
                .into_iter()
                .filter_map(|index| rows.get(index))
            {
                line.push(row.js_text_content().as_value());
            }
        }
        self.out.push(line.as_value());
        if self.input.detail {
            self.out.push(inner_html(self.host).as_value());
            let records: Vec<_> = self
                .observer
                .take_records()
                .into_iter()
                .map(describe)
                .collect();
            self.out.push(JsString::from(records.join(" ")).as_value());
        }
    }

    fn play(&mut self) -> Done {
        self.mount()?;
        settle()?;
        self.report(&[]);
        for _ in 0..self.input.repeat {
            for step in &self.input.script {
                let before = self.sample_rows();
                self.perform(step)?;
                settle()?;
                self.report(&before);
            }
        }
        self.out
            .push(JsValue::erase(hash_string(0, inner_html(self.host))));
        Ok(())
    }

    fn clean_up(&mut self) -> Done {
        self.root.render(Child::Empty)?;
        settle()?;
        self.observer.disconnect();
        self.host.remove();
        Ok(())
    }
}

pub fn run(input: &Input) -> Result<JsArray<JsValue>, Error> {
    hooks::install();
    options::update(|options| {
        options.debounce_rendering = Some(|flush| RERENDER.set(Some(flush)));
        options.request_animation_frame = Some(|flush| EFFECTS.set(Some(flush)));
    });
    store::seed(input.seed + input.salt, 1 + input.salt as u32);
    journal::take();

    let host = document().create_element("div");
    if let Some(body) = document().body() {
        body.append_element(host);
    }
    let observer = MutationObserver::new(|_| {});
    if input.detail {
        let init = MutationObserverInit::new()
            .attributes(true)
            .character_data(true)
            .child_list(true)
            .subtree(true);
        observer
            .observe(host, &init)
            .expect("the options select at least one kind of record");
    }
    let mut driver = Driver {
        input,
        pick: Mulberry32::new(input.seed),
        host,
        root: Root::new(Dom(host.into())),
        mounts: 0,
        observer,
        out: JsArray::new(),
    };
    let played = driver.play();
    driver.clean_up()?;
    played?;

    let mut out = driver.out;
    let journal: Vec<_> = journal::take().into_iter().map(JsString::from).collect();
    let mut line = JsArray::new();
    let left = Node::from(host).first_child().map_or(0, |_| 1);
    line.push(JsValue::erase(left));
    line.push(JsValue::erase(journal.len() as u32));
    line.push(JsValue::erase(
        journal
            .iter()
            .fold(0, |hash, entry| hash_string(hash, *entry)),
    ));
    out.push(line.as_value());
    if input.detail {
        let mut entries = JsArray::new();
        for entry in journal {
            entries.push(entry.as_value());
        }
        out.push(entries.as_value());
    }
    Ok(out)
}
