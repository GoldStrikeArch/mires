//! The application of program.mjs: a command palette over a catalogue in state.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use mires_react::prelude::*;

use crate::catalog::{Catalog, Command, CommandKind, Group, HeadingStyle};
use crate::command::{use_command_state, CommandRoot};
use crate::parts::{
    CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList, CommandSeparator,
};
use crate::random::Hash;
use crate::shared::Shared;
use crate::state::{use_state, SetState};
use crate::store::Filter;

/// What the rows report: renders of item contents, selections and value changes.
#[derive(Default)]
pub struct Log {
    pub rendered: Cell<i32>,
    pub selects: Cell<i32>,
    pub changes: Cell<i32>,
    pub hash: Hash,
}

fn count(counter: &Cell<i32>) {
    counter.set(counter.get() + 1);
}

pub struct Setup {
    pub catalog: Shared<Catalog>,
    pub log: Rc<Log>,
    pub filter: Option<Filter>,
    pub filtering: bool,
    pub looped: bool,
    pub vim: bool,
    pub keyboard_only: bool,
    pub pinned: bool,
    pub controlled: bool,
    pub controlled_search: bool,
}

/// The state of the latest render, for the user that the program plays.
#[derive(Clone)]
pub struct AppState {
    pub catalog: Shared<Catalog>,
    pub set_catalog: SetState<Shared<Catalog>>,
    pub set_filtering: SetState<bool>,
}

pub type AppHandle = Rc<RefCell<Option<AppState>>>;

/// A filter an application might pass instead of command-score: every typed word must occur.
pub fn word_filter(value: &str, search: &str, keywords: &[String]) -> f64 {
    let search = search.to_lowercase();
    let words: Vec<_> = search.split(' ').filter(|word| !word.is_empty()).collect();
    let matches = |text: &str| words.iter().all(|word| text.to_lowercase().contains(word));
    if matches(value) {
        1.0
    } else if keywords.iter().any(|keyword| matches(keyword)) {
        0.5
    } else {
        0.0
    }
}

#[component(render = "react", no_memo)]
fn CommandLabel(command: Rc<Command>, log: Rc<Log>) -> Element {
    count(&log.rendered);
    rsx! {
        <>
            <span>{command.name.as_str()}</span>
            <kbd>{command.shortcut.as_str()}</kbd>
        </>
    }
}

#[component(render = "react", no_memo)]
fn NoResults() -> Element {
    let search = use_command_state(|state| state.search.to_string());
    rsx! { <>{format!("No command matches “{search}”")}</> }
}

#[component(render = "react", no_memo)]
fn Count() -> Element {
    let count = use_command_state(|state| state.filtered.count);
    rsx! { <footer>{format!("{count} commands")}</footer> }
}

fn item(command: &Rc<Command>, on_select: Callback<String>, log: &Rc<Log>) -> Element {
    let Command {
        id, name, disabled, ..
    } = &**command;
    let keywords = Rc::clone(&command.keywords);
    let content = || rsx! { <CommandLabel command={Rc::clone(command)} log={Rc::clone(log)} /> };
    match command.kind {
        CommandKind::Text => rsx! {
            <CommandItem key={id} disabled={*disabled} on_select={on_select}>{name.as_str()}</CommandItem>
        },
        CommandKind::Value => rsx! {
            <CommandItem
                key={id}
                value={Some(format!("{name} "))}
                keywords={keywords}
                disabled={*disabled}
                on_select={on_select}
            >
                {content()}
            </CommandItem>
        },
        CommandKind::Content => rsx! {
            <CommandItem key={id} keywords={keywords} disabled={*disabled} on_select={on_select}>
                {content()}
            </CommandItem>
        },
    }
}

fn heading(group: &Group) -> Option<ReactNode> {
    let title = group.title.as_str();
    match group.style {
        HeadingStyle::Missing => None,
        HeadingStyle::Text => Some(title.into_react_node()),
        HeadingStyle::Element => Some(rsx! { <strong>{title}</strong> }.into_react_node()),
    }
}

fn list_children(catalog: &Catalog, setup: &Setup, on_select: Callback<String>) -> ReactNode {
    let items = |commands: &[Rc<Command>]| -> Vec<Element> {
        commands
            .iter()
            .map(|command| item(command, on_select, &setup.log))
            .collect()
    };
    let mut children =
        vec![rsx! { <CommandEmpty key="empty" class="empty"><NoResults /></CommandEmpty> }];
    children.extend(items(&catalog.loose));
    children.push(rsx! { <CommandSeparator key="separator" always_render={setup.pinned} /> });
    for group in &catalog.groups {
        children.push(rsx! {
            <CommandGroup key={&group.id} class="group" heading={heading(group)} force_mount={group.pinned}>
                {items(&group.commands)}
            </CommandGroup>
        });
    }
    children.into_react_node()
}

#[component(render = "react", no_memo)]
pub fn Palette(setup: Shared<Setup>, app: AppHandle) -> Element {
    let initial = setup.clone();
    let (catalog, set_catalog) = use_state(move || initial.catalog.clone());
    let initial = setup.clone();
    let (filtering, set_filtering) = use_state(move || initial.filtering);
    let (value, set_value) = use_state(String::new);
    let (search, set_search) = use_state(String::new);
    app.replace(Some(AppState {
        catalog: catalog.clone(),
        set_catalog,
        set_filtering,
    }));
    let log = Rc::clone(&setup.log);
    let on_value_change = use_callback(
        move |next: String| {
            count(&log.changes);
            set_value.set(next);
        },
        (&setup,),
    );
    let on_search_change = use_callback(move |next: String| set_search.set(next), ());
    let log = Rc::clone(&setup.log);
    let on_select = use_callback(
        move |selected: String| {
            count(&log.selects);
            log.hash.add_text(&selected);
        },
        (&setup,),
    );
    let (shown, shown_setup) = (catalog.clone(), setup.clone());
    let list = use_memo(
        move || list_children(&shown, &shown_setup, on_select),
        (&catalog, &setup, on_select),
    );
    rsx! {
        <CommandRoot
            label="Command palette"
            class="palette"
            value={setup.controlled.then_some(value)}
            on_value_change={on_value_change}
            filter={setup.filter.clone()}
            should_filter={filtering}
            looped={setup.looped}
            vim_bindings={setup.vim}
            disable_pointer_selection={setup.keyboard_only}
        >
            <CommandInput
                auto_focus={true}
                placeholder="Type a command"
                value={setup.controlled_search.then_some(search)}
                on_value_change={on_search_change}
            />
            <CommandList style={Style::new().set("maxHeight", "400px").set("overflow", "auto")}>{list.get()}</CommandList>
            <Count />
        </CommandRoot>
    }
}

pub type PulseHandle = Rc<Cell<Option<SetState<i32>>>>;

/// An update that takes the ones waiting from passive effects along.
#[component(render = "react", no_memo)]
pub fn Pulse(pulse: PulseHandle) -> Element {
    let (_, set_count) = use_state(|| 0);
    pulse.set(Some(set_count));
    rsx! { <></> }
}
