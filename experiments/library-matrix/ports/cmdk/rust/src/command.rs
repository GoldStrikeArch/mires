//! The root component and the hooks of its parts.

use std::rc::Rc;

use mires::{HostBox, JsFn, JsValue};
use mires_react::prelude::*;
use mires_web::dom::Element as DomElement;

use crate::react::{marker, use_radix_id, use_store_snapshot, Listener, PrimitiveDiv, Subscribe};
use crate::score::trim;
use crate::state::StateValue;
use crate::store::{Filter, Ids, Menu, Options, State, VALUE_ATTRIBUTE};

struct MenuEntry {
    menu: Menu,
    subscribe: Subscribe,
}

/// A handle of the menu that closures can copy. Mires registers a JS function whose closure owns an
/// `Rc` with a `FinalizationRegistry`, and every item makes several functions per render.
#[derive(Clone, Copy)]
pub struct MenuRef(JsValue);

impl MenuRef {
    fn new(menu: Menu) -> Self {
        let subscribe =
            JsFn::new(|_: Listener| -> Listener { unreachable!("the entry is not complete") });
        let entry = HostBox::new(MenuEntry { menu, subscribe });
        let menu = Self(entry.as_value());
        entry.with_mut(|entry| {
            entry.subscribe = JsFn::new(move |listener: Listener| -> Listener {
                let key = menu.with(|menu| menu.subscribe(listener));
                JsFn::new(move || menu.with(|menu| menu.unsubscribe(key)))
            });
        });
        menu
    }

    fn entry<R>(self, read: impl FnOnce(&MenuEntry) -> R) -> R {
        HostBox::<MenuEntry>::from_value_unchecked(self.0).with_ref(read)
    }

    pub fn with<R>(self, read: impl FnOnce(&Menu) -> R) -> R {
        self.entry(|entry| read(&entry.menu))
    }
}

// The value of a typed `Context` is boxed again in every render of the provider, so that every item
// would render with the root. A context of JS values keeps the identity of the handle.
thread_local! {
    static MENU: JsContext<JsValue> = create_js_context(JsValue::undefined());
}

pub fn use_menu() -> MenuRef {
    MenuRef(use_js_context(&MENU.with(|context| *context)))
}

/// Runs a selector against the state of the menu.
pub fn use_command_state<S: StateValue>(select: impl Fn(&State) -> S + 'static) -> S {
    let menu = use_menu();
    let subscribe = menu.entry(|entry| entry.subscribe);
    use_store_snapshot(subscribe, move || {
        menu.with(|menu| select(&menu.state.borrow()))
    })
}

/// Tells the menu the value of an item or a group: `text`, else the rendered text of `source`.
pub fn use_value(
    id: &str,
    element: NodeRef<DomElement>,
    text: Option<String>,
    source: NodeRef<DomElement>,
    aliases: Rc<Vec<String>>,
) -> Ref<Option<String>> {
    let current = use_ref(|| None::<String>);
    let menu = use_menu();
    let id = id.to_owned();
    use_layout_effect(
        move || {
            let value = match (&text, source.current()) {
                (Some(text), _) => Some(trim(text).to_owned()),
                (None, Some(source)) => Some(trim(&source.text_content()).to_owned()),
                (None, None) => current.get(),
            };
            let keywords = aliases.iter().map(|alias| trim(alias).to_owned()).collect();
            menu.with(|menu| menu.set_text(&id, value.as_deref(), keywords));
            if let Some(element) = element.current() {
                // A group without a heading has no value, which upstream writes as "undefined".
                element.set_attribute(VALUE_ATTRIBUTE, value.as_deref().unwrap_or("undefined"));
            }
            current.set(value);
        },
        EveryRender,
    );
    current
}

fn hidden_label_style() -> Style {
    Style::new()
        .set("position", "absolute")
        .set("width", "1px")
        .set("height", "1px")
        .set("padding", "0")
        .set("margin", "-1px")
        .set("overflow", "hidden")
        .set("clip", "rect(0, 0, 0, 0)")
        .set("whiteSpace", "nowrap")
        .set("borderWidth", "0")
}

#[component(render = "react", no_memo)]
pub fn CommandRoot(
    label: &'static str,
    class: &'static str,
    #[prop(default)] value: Option<String>,
    on_value_change: Callback<String>,
    #[prop(default)] filter: Option<Filter>,
    should_filter: bool,
    looped: bool,
    vim_bindings: bool,
    disable_pointer_selection: bool,
    children: ReactNode,
) -> Element {
    let options = Options {
        value: value.clone(),
        on_value_change,
        filter,
        should_filter,
        looped,
        disable_pointer_selection,
        vim_bindings,
    };
    let ids = Ids {
        list: use_radix_id(),
        label: use_radix_id(),
        input: use_radix_id(),
    };
    let list = use_typed_dom_ref::<DomElement>();
    let (scheduled, reschedule) = use_state(|| ());
    let initial = options.clone();
    let menu_ids = ids.clone();
    let menu = use_ref(move || MenuRef::new(Menu::new(initial, menu_ids, list, reschedule))).get();

    use_layout_effect(
        move || {
            menu.with(|menu| menu.options.replace(options.clone()));
        },
        EveryRender,
    );
    use_layout_effect(move || menu.with(Menu::run_tasks), scheduled);
    use_layout_effect(
        {
            let value = value.clone();
            move || {
                if let Some(value) = &value {
                    menu.with(|menu| menu.accept_value(trim(value)));
                }
            }
        },
        value,
    );
    use_layout_effect(move || menu.with(Menu::schedule_first_scroll), ());

    let context = MENU.with(|context| *context);
    rsx! {
        <PrimitiveDiv
            tab_index={-1}
            class={class}
            {...marker("cmdk-root")}
            on_key_down={move |event: KeyboardEvent| menu.with(|menu| menu.handle_key(event))}
        >
            <label attr:cmdk-label="" html_for={ids.input} id={ids.label} style={hidden_label_style()}>{label}</label>
            {context.provider(menu.0, children)}
        </PrimitiveDiv>
    }
}
