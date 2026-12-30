//! diff/props.js

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use mires::JsFn;
use mires_web::Event;

use crate::dom::{event_time, set_event_time, state_of, Dom, Namespace};
use crate::options;
use crate::vnode::{Handler, Value};

/// The handlers of an element by prop name, with the logical time they were attached at.
#[derive(Default)]
pub struct Listeners(Vec<Listener>);

struct Listener {
    name: &'static str,
    handler: Option<Handler>,
    attached: u32,
}

impl Listeners {
    fn set(&mut self, name: &'static str, handler: Option<Handler>) {
        match self.0.iter_mut().find(|listener| listener.name == name) {
            Some(listener) => listener.handler = handler,
            None => self.0.push(Listener {
                name,
                handler,
                attached: 0,
            }),
        }
    }

    fn set_attached(&mut self, name: &'static str, time: u32) {
        if let Some(listener) = self.0.iter_mut().find(|listener| listener.name == name) {
            listener.attached = time;
        }
    }

    /// The handler for an event that was first dispatched at `time`, unless it was attached later.
    fn active(&self, name: &'static str, time: Option<u32>) -> Option<Handler> {
        let listener = self.0.iter().find(|listener| listener.name == name)?;
        if time.is_some_and(|time| time < listener.attached) {
            return None;
        }
        listener.handler.clone()
    }
}

type Proxy = JsFn<(Event,), ()>;

thread_local! {
    static EVENT_CLOCK: Cell<u32> = const { Cell::new(0) };
    static EVENT_PROXIES: RefCell<HashMap<&'static str, Proxy>> = RefCell::new(HashMap::new());
}

/// One listener per prop name serves every element, so that replacing a handler is a single store.
fn event_proxy(name: &'static str) -> Proxy {
    EVENT_PROXIES.with_borrow_mut(|proxies| {
        *proxies
            .entry(name)
            .or_insert_with(|| JsFn::new(move |event| dispatch(name, event)))
    })
}

fn dispatch(name: &'static str, event: Event) {
    let Some(state) = event.current_target_raw().and_then(state_of) else {
        return;
    };
    let time = event_time(event);
    if time.is_none() {
        set_event_time(event, EVENT_CLOCK.get());
        EVENT_CLOCK.set(EVENT_CLOCK.get() + 1);
    }
    if let Some(handler) = state.with_ref(|state| state.listeners.active(name, time)) {
        handler(options::get().event.map_or(event, |hook| hook(event)));
    }
}

fn strip_suffix_ignore_case<'a>(name: &'a str, suffix: &str) -> Option<&'a str> {
    let start = name.len().checked_sub(suffix.len())?;
    let (stem, end) = (name.get(..start)?, name.get(start..)?);
    end.eq_ignore_ascii_case(suffix).then_some(stem)
}

/// `/(PointerCapture)$|Capture$/i` replaced by `$1`, then the casing of built-in events.
fn event_name(name: &str) -> (String, bool) {
    let (stem, capture) = if strip_suffix_ignore_case(name, "PointerCapture").is_some() {
        (name, false)
    } else {
        strip_suffix_ignore_case(name, "Capture").map_or((name, false), |stem| (stem, true))
    };
    let event = &stem[2..];
    if event.starts_with(|first| first < 'a') {
        (event.to_lowercase(), capture)
    } else {
        (event.to_owned(), capture)
    }
}

fn set_handler(dom: Dom, name: &'static str, value: &Value, old: Option<&Value>) {
    let handler = match value {
        Value::Handler(handler) => Some(handler.clone()),
        _ => None,
    };
    let is_removal = handler.is_none();
    let state = dom.state_or_default();
    state.with_mut(|state| state.listeners.set(name, handler));

    if is_removal || !matches!(old, Some(Value::Handler(_))) {
        let proxy = event_proxy(name);
        state.with_mut(|state| state.listeners.set_attached(name, EVENT_CLOCK.get()));
        let (event, capture) = event_name(name);
        if is_removal {
            dom.unlisten(&event, proxy, capture);
        } else {
            dom.listen(&event, proxy, capture);
        }
    }
}

fn set_styles(dom: Dom, value: &Value, old: Option<&Value>) {
    if let Value::Text(css) = value {
        dom.set_css_text(css);
        return;
    }
    let old = match old {
        Some(Value::Text(_)) => {
            dom.set_css_text("");
            None
        }
        Some(Value::Style(old)) => Some(old),
        _ => None,
    };
    let new = match value {
        Value::Style(new) => Some(new),
        _ => None,
    };
    for (name, _) in old.into_iter().flat_map(|old| old.iter()) {
        if !new.is_some_and(|new| new.iter().any(|(kept, _)| kept == name)) {
            dom.set_style(name, "");
        }
    }
    for (name, value) in new.into_iter().flat_map(|new| new.iter()) {
        let previous = old.and_then(|old| old.iter().find(|(known, _)| known == name));
        if previous.is_none_or(|(_, previous)| previous != value) {
            dom.set_style(name, value.as_deref().unwrap_or_default());
        }
    }
}

fn is_attribute_only(name: &str) -> bool {
    matches!(
        name,
        "width"
            | "height"
            | "href"
            | "list"
            | "form"
            | "tabIndex"
            | "download"
            | "rowSpan"
            | "colSpan"
            | "role"
            | "popover"
    )
}

fn set_attribute(dom: Dom, name: &str, value: &Value) {
    match value {
        Value::Handler(_) | Value::Style(_) => {}
        Value::Null => dom.remove_attribute(name),
        Value::Bool(false) if name.as_bytes().get(4) != Some(&b'-') => dom.remove_attribute(name),
        Value::Bool(true) if name == "popover" => dom.set_attribute(name, &"".into()),
        value => dom.set_attribute(name, value),
    }
}

/// `xlink:href` and `xlinkHref` to `href`, `className` to `class`.
fn svg_name(name: &str) -> String {
    let name = name.replacen("xlinkH", "h", 1).replacen("xlink:h", "h", 1);
    match name.strip_suffix("sName") {
        Some(stem) => format!("{stem}s"),
        None => name,
    }
}

pub fn set_property(
    dom: Dom,
    name: &'static str,
    value: &Value,
    old: Option<&Value>,
    namespace: Namespace,
) {
    if name == "style" {
        set_styles(dom, value, old);
    } else if name.starts_with("on") {
        set_handler(dom, name, value, old);
    } else if namespace == Namespace::Svg {
        set_attribute(dom, &svg_name(name), value);
    } else {
        let empty = Value::from("");
        let assigned = if matches!(value, Value::Null) {
            &empty
        } else {
            value
        };
        if is_attribute_only(name) || !dom.has_property(name) || !dom.assign(name, assigned) {
            set_attribute(dom, name, value);
        }
    }
}
