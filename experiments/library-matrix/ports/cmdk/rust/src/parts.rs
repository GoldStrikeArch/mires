//! The parts of a command menu: input, list, items, groups, separator and the empty message.

use std::cell::RefCell;
use std::rc::Rc;

use mires::{JsFn, JsString, JsValue};
use mires_react::prelude::*;
use mires_web::dom::Element as DomElement;
use mires_web::events::Event;
use mires_web::timers::{request_animation_frame, AnimationFrameHandle};
use mires_web::ResizeObserver;

use crate::command::{use_command_state, use_menu, use_value};
use crate::dom::offset_height;
use crate::react::{marker, prop, set_ref, use_as_ref, use_radix_id, PrimitiveDiv, PrimitiveInput};
use crate::shared::Shared;

struct Group {
    id: String,
    force_mount: bool,
}

thread_local! {
    static GROUP: JsContext<JsValue> = create_js_context(JsValue::undefined());
}

fn use_group() -> Option<Shared<Group>> {
    let group = use_js_context(&GROUP.with(|context| *context));
    (!group.is_undefined()).then(|| Shared::from_object(group))
}

/// The text of a child that is text.
fn text_of(children: ReactNode) -> Option<String> {
    let children = children.as_value();
    children
        .is_string()
        .then(|| children.read::<JsString>().to_rust_string())
}

#[component(render = "react", no_memo)]
pub fn CommandItem(
    #[prop(default)] value: Option<String>,
    #[prop(default)] keywords: Rc<Vec<String>>,
    #[prop(default)] force_mount: Option<bool>,
    disabled: bool,
    on_select: Callback<String>,
    children: ReactNode,
) -> Element {
    let id = use_radix_id();
    let element = use_typed_dom_ref::<DomElement>();
    let group = use_group();
    let menu = use_menu();
    let latest_on_select = use_as_ref(on_select);
    let force_mount = force_mount
        .or(group.as_ref().map(|group| group.force_mount))
        .unwrap_or(false);

    let item_id = id.clone();
    use_layout_effect_with_cleanup(
        move || {
            if force_mount {
                return None;
            }
            menu.with(|menu| {
                menu.add_item(&item_id, group.as_ref().map(|group| group.id.as_str()))
            });
            let id = item_id.clone();
            Some(Box::new(move || menu.with(|menu| menu.remove_item(id))))
        },
        force_mount,
    );

    let current = use_value(
        &id,
        element,
        value.or_else(|| text_of(children)),
        element,
        keywords,
    );
    // Absent while nothing is selected, so that every item renders when the selection comes back.
    let selected = use_command_state(move |state| {
        let selected = state.value.as_ref().filter(|value| !value.is_empty())?;
        Some(current.with_ref(|value| value.as_ref() == Some(selected)))
    });
    let item_id = id.clone();
    let render = use_command_state(move |state| {
        force_mount
            || !menu.with(|menu| menu.is_filtering())
            || state.search.is_empty()
            || state
                .filtered
                .items
                .get(&item_id)
                .is_some_and(|score| *score > 0.0)
    });

    let select = move || menu.with(|menu| menu.select(current.get()));
    let choose = move || {
        select();
        latest_on_select
            .get()
            .emit(current.get().unwrap_or_default());
    };
    use_effect_with_cleanup(
        move || {
            let target = element.current().filter(|_| !disabled)?;
            let listener = target.on("cmdk-item-select", move |_: Event| choose());
            Some(Box::new(move || listener.remove()))
        },
        (render, on_select, disabled),
    );

    if !render {
        return rsx! { <></> };
    }
    let ignores_pointer =
        disabled || menu.with(|menu| menu.options.borrow().disable_pointer_selection);
    let selected = selected.unwrap_or(false);
    rsx! {
        <PrimitiveDiv
            r#ref={element}
            id={id}
            {...marker("cmdk-item")}
            role="option"
            aria-disabled={disabled}
            aria-selected={selected}
            data-disabled={disabled}
            data-selected={selected}
            {...prop("onPointerMove", (!ignores_pointer).then(|| JsFn::new(move |_: JsValue| select())))}
            on_click={(!disabled).then(|| Callback::new(move |_: MouseEvent| choose()))}
        >
            {children}
        </PrimitiveDiv>
    }
}

/// A heading of a group: text, or an element whose text is the value of the group.
#[component(render = "react", no_memo)]
pub fn CommandGroup(
    #[prop(default)] heading: Option<ReactNode>,
    force_mount: bool,
    class: &'static str,
    children: ReactNode,
) -> Element {
    let id = use_radix_id();
    let element = use_typed_dom_ref::<DomElement>();
    let heading_element = use_typed_dom_ref::<DomElement>();
    let heading_id = use_radix_id();
    let menu = use_menu();
    let group_id = id.clone();
    let render = use_command_state(move |state| {
        force_mount
            || !menu.with(|menu| menu.is_filtering())
            || state.search.is_empty()
            || state.filtered.groups.contains(&group_id)
    });

    let group_id = id.clone();
    use_layout_effect_with_cleanup(
        move || {
            menu.with(|menu| menu.add_group(&group_id));
            let id = group_id.clone();
            Some(Box::new(move || menu.with(|menu| menu.remove_group(&id))))
        },
        (),
    );
    use_value(
        &id,
        element,
        heading.and_then(text_of),
        heading_element,
        Rc::default(),
    );
    let group = use_memo(
        move || {
            Shared::new(Group {
                id: id.clone(),
                force_mount,
            })
        },
        force_mount,
    );

    let context = GROUP.with(|context| *context);
    let labelled_by = heading.map(|_| heading_id.clone());
    rsx! {
        <PrimitiveDiv r#ref={element} class={class} {...marker("cmdk-group")} role="presentation" hidden={(!render).then_some(true)}>
            {heading.map(|heading| rsx! {
                <div ref={heading_element} attr:cmdk-group-heading="" aria-hidden={true} id={heading_id}>{heading}</div>
            })}
            <div attr:cmdk-group-items="" role="group" aria-labelledby={labelled_by}>
                {context.provider(group.with(Shared::object), children)}
            </div>
        </PrimitiveDiv>
    }
}

#[component(render = "react", no_memo)]
pub fn CommandSeparator(always_render: bool) -> Element {
    let render = use_command_state(|state| state.search.is_empty());
    if !always_render && !render {
        return rsx! { <></> };
    }
    rsx! { <PrimitiveDiv {...marker("cmdk-separator")} role="separator" /> }
}

#[component(render = "react", no_memo)]
pub fn CommandInput(
    #[prop(default)] value: Option<String>,
    on_value_change: Callback<String>,
    placeholder: &'static str,
    auto_focus: bool,
) -> Element {
    let menu = use_menu();
    let search = use_command_state(|state| state.search.to_string());
    let selected_item_id = use_command_state(|state| state.selected_item_id.clone());
    let is_controlled = value.is_some();
    use_effect(
        {
            let value = value.clone();
            move || {
                if let Some(value) = &value {
                    menu.with(|menu| menu.set_search(value.clone()));
                }
            }
        },
        (value.as_ref().map(String::as_str),),
    );
    let on_change = move |event: ChangeEvent| {
        if !is_controlled {
            menu.with(|menu| menu.set_search(event.target_value()));
        }
        on_value_change.emit(event.target_value());
    };
    let ids = menu.with(|menu| menu.ids.clone());
    rsx! {
        <PrimitiveInput
            auto_focus={auto_focus}
            placeholder={placeholder}
            {...marker("cmdk-input")}
            auto_complete="off"
            {...prop("autoCorrect", "off")}
            {...prop("spellCheck", false)}
            aria-autocomplete="list"
            role="combobox"
            aria-expanded={true}
            aria-controls={ids.list}
            aria-labelledby={ids.label}
            aria-activedescendant={selected_item_id}
            id={ids.input}
            r#type="text"
            value={value.unwrap_or(search)}
            on_change={on_change}
        />
    }
}

/// Publishes the height of `content` as a style property of `wrapper`.
fn observe_height(content: DomElement, wrapper: DomElement) -> Box<dyn FnOnce()> {
    let frame = Rc::new(RefCell::new(None::<AnimationFrameHandle>));
    let pending = Rc::clone(&frame);
    let observer = ResizeObserver::new(move |_| {
        pending.replace(Some(request_animation_frame(move |_| {
            let height = f64::from(offset_height(content));
            wrapper
                .style()
                .set_property("--cmdk-list-height", &format!("{height:.1}px"));
        })));
    });
    observer.observe(content);
    Box::new(move || {
        frame.take();
        observer.unobserve(content);
    })
}

#[component(render = "react", no_memo)]
pub fn CommandList(style: Style, children: ReactNode) -> Element {
    let wrapper = use_typed_dom_ref::<DomElement>();
    let height = use_typed_dom_ref::<DomElement>();
    let selected_item_id = use_command_state(|state| state.selected_item_id.clone());
    let menu = use_menu();
    use_effect_with_cleanup(
        move || Some(observe_height(height.current()?, wrapper.current()?)),
        (),
    );
    let (list_id, list) = menu.with(|menu| (menu.ids.list.clone(), menu.list));
    let sizer = JsFn::new(move |element: JsValue| {
        set_ref(height, element);
        set_ref(list, element);
    });
    rsx! {
        <PrimitiveDiv
            r#ref={wrapper}
            style={style}
            {...marker("cmdk-list")}
            role="listbox"
            tab_index={-1}
            aria-activedescendant={selected_item_id}
            aria-label="Suggestions"
            id={list_id}
        >
            <div ref={sizer} attr:cmdk-list-sizer="">{children}</div>
        </PrimitiveDiv>
    }
}

#[component(render = "react", no_memo)]
pub fn CommandEmpty(class: &'static str, children: ReactNode) -> Element {
    let render = use_command_state(|state| state.filtered.count == 0);
    if !render {
        return rsx! { <></> };
    }
    rsx! { <PrimitiveDiv class={class} {...marker("cmdk-empty")} role="presentation">{children}</PrimitiveDiv> }
}
