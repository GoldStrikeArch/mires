//! What the user sees: the mounted palette and the rows that describe it.

use std::collections::HashMap;

use mires::{JsArray, JsValue};
use mires_web::dom::{Element, HtmlInputElement};

use crate::dom::elements;
use crate::palette::Log;

/// React's ids count up for the lifetime of the page: number them by first appearance.
fn normalise_ids(html: &str) -> String {
    let mut seen = HashMap::new();
    let mut parts = html.split("radix-_r_");
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        let (id, rest) = part.split_once('_').expect("an id ends with an underscore");
        let next = seen.len();
        let number = *seen.entry(id).or_insert(next);
        out.push_str(&format!("#{number}{rest}"));
    }
    out
}

fn value_of(element: Element) -> String {
    element.get_attribute("data-value").unwrap_or_default()
}

#[derive(Clone, Copy)]
pub struct Page {
    host: Element,
    pub input: HtmlInputElement,
    list: Element,
}

impl Page {
    pub fn new(host: Element) -> Self {
        let find = |selector| {
            host.query_selector(selector)
                .expect("the palette renders this element")
        };
        Self {
            host,
            input: find("[cmdk-input]").as_value().read(),
            list: find("[cmdk-list]"),
        }
    }

    pub fn items(self) -> Vec<Element> {
        elements(self.list.query_selector_all("[cmdk-item]"))
    }

    pub fn html(self) -> String {
        normalise_ids(&self.host.inner_html())
    }

    pub fn row(self, op: &str, log: &Log, stride: usize) -> JsArray<JsValue> {
        let hash = &log.hash;
        let items = self.items();
        for (n, item) in items.iter().enumerate().step_by(stride) {
            hash.add(n as i32);
            hash.add_text(&value_of(*item));
        }
        for group in elements(self.list.query_selector_all("[cmdk-group]")) {
            hash.add_text(&value_of(group));
            hash.add(group.hidden().into());
        }
        let selected = self
            .list
            .query_selector(r#"[cmdk-item][aria-selected="true"]"#);
        let active = self
            .input
            .as_element()
            .get_attribute("aria-activedescendant");
        let footer = self
            .host
            .query_selector("footer")
            .expect("the palette renders a footer");
        let mut row = JsArray::<JsValue>::new();
        row.push(op.into());
        row.push(self.input.value().as_str().into());
        row.push(items.len().into());
        row.push(footer.text_content().as_str().into());
        row.push(selected.map_or_else(JsValue::null, |item| value_of(item).as_str().into()));
        row.push(
            selected
                .is_some_and(|item| active == Some(item.id()))
                .into(),
        );
        row.push(self.list.query_selector("[cmdk-empty]").is_some().into());
        row.push((self.list.scroll_top() + 0.5).floor().into());
        for counter in [&log.rendered, &log.selects, &log.changes] {
            row.push(counter.get().into());
        }
        row.push(hash.value().into());
        row
    }
}
