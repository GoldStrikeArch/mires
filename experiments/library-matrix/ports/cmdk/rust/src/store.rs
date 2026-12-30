//! The state of a command menu, its scheduled work and the selection in the DOM.

use std::cell::{Cell, RefCell};
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::mem::{discriminant, Discriminant};
use std::rc::Rc;

use mires_react::prelude::*;
use mires_web::dom::{document, Element as DomElement};

use crate::dom::{
    elements, encode_uri_component, is_composing, is_default_prevented, is_same_element,
    next_element_sibling, parent_of, previous_element_sibling, scroll_to_nearest, select_event,
};
use crate::react::Listener;
use crate::score::command_score;

const GROUP: &str = r#"[cmdk-group=""]"#;
const GROUP_ITEMS: &str = r#"[cmdk-group-items=""]"#;
const GROUP_ITEMS_CHILD: &str = r#"[cmdk-group-items=""] > *"#;
const GROUP_HEADING: &str = r#"[cmdk-group-heading=""]"#;
const VALID_ITEM: &str = r#"[cmdk-item=""]:not([aria-disabled="true"])"#;
const SELECTED_ITEM: &str = r#"[cmdk-item=""][aria-selected="true"]"#;
pub const VALUE_ATTRIBUTE: &str = "data-value";

/// Rates a value and its keywords for a search. Zero hides the item.
pub type Filter = Rc<dyn Fn(&str, &str, &[String]) -> f64>;

#[derive(Clone)]
pub struct Options {
    /// The selected value, if the application controls it.
    pub value: Option<String>,
    pub on_value_change: Callback<String>,
    pub filter: Option<Filter>,
    pub should_filter: bool,
    pub looped: bool,
    pub disable_pointer_selection: bool,
    pub vim_bindings: bool,
}

#[derive(Default)]
pub struct Filtered {
    pub count: usize,
    /// Scores by item.
    pub items: HashMap<String, f64>,
    /// The groups with a visible item.
    pub groups: HashSet<String>,
}

#[derive(Default)]
pub struct State {
    pub search: Box<str>,
    pub value: Option<String>,
    pub selected_item_id: Option<String>,
    pub filtered: Filtered,
}

struct ItemText {
    value: String,
    keywords: Vec<String>,
}

/// Work for the next layout effect. There is one task of each kind at most.
#[derive(Clone)]
enum Task {
    SelectFirst,
    SortRescored,
    AddItems,
    RemoveItem {
        id: String,
        selected: Option<DomElement>,
    },
    ScrollToSelected,
    ScrollOnMount,
    ReportSelected,
}

/// Tasks by kind, in the order in which the kinds came. A `HashMap` has no such order, so it holds
/// the places of the tasks.
#[derive(Default)]
struct TaskTable {
    places: HashMap<Discriminant<Task>, usize>,
    tasks: Vec<Task>,
}

impl TaskTable {
    /// A task of a known kind takes the place of the earlier one.
    fn insert(&mut self, task: Task) {
        match self.places.entry(discriminant(&task)) {
            Entry::Occupied(place) => self.tasks[*place.get()] = task,
            Entry::Vacant(place) => {
                place.insert(self.tasks.len());
                self.tasks.push(task);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Direction {
    Next,
    Previous,
}

#[derive(Clone)]
pub struct Ids {
    pub list: String,
    pub label: String,
    pub input: String,
}

pub struct Menu {
    pub state: RefCell<State>,
    pub options: RefCell<Options>,
    pub ids: Ids,
    pub list: NodeRef<DomElement>,
    items: RefCell<HashSet<String>>,
    groups: RefCell<HashMap<String, HashSet<String>>>,
    texts: RefCell<HashMap<String, ItemText>>,
    listeners: RefCell<BTreeMap<u32, Listener>>,
    next_listener: Cell<u32>,
    tasks: RefCell<TaskTable>,
    reschedule: StateSetter<()>,
}

fn rate(options: &Options, value: &str, search: &str, keywords: &[String]) -> f64 {
    match &options.filter {
        _ if value.is_empty() => 0.0,
        Some(filter) => filter(value, search, keywords),
        None => command_score(value, search, keywords),
    }
}

fn is_shown(scores: &HashMap<String, f64>, id: &str) -> bool {
    scores.get(id).is_some_and(|score| *score > 0.0)
}

fn score_of(scores: &HashMap<String, f64>, item: DomElement) -> f64 {
    let id = item.get_attribute("id");
    id.and_then(|id| scores.get(&id).copied()).unwrap_or(0.0)
}

/// Moves an item, or the child of a group that contains it, to the end of `parent`.
fn move_to_end(parent: DomElement, item: DomElement) {
    let is_child = parent_of(item).is_some_and(|element| is_same_element(element, parent));
    let moved = if is_child {
        Some(item)
    } else {
        item.closest(GROUP_ITEMS_CHILD)
    };
    if let Some(moved) = moved {
        parent.append_element(moved);
    }
}

fn find_sibling(group: DomElement, direction: Direction) -> Option<DomElement> {
    let step = match direction {
        Direction::Next => next_element_sibling,
        Direction::Previous => previous_element_sibling,
    };
    std::iter::successors(step(group), |sibling| step(*sibling))
        .find(|sibling| sibling.matches(GROUP))
}

impl Menu {
    pub fn new(
        options: Options,
        ids: Ids,
        list: NodeRef<DomElement>,
        reschedule: StateSetter<()>,
    ) -> Self {
        let state = State {
            value: Some(options.value.clone().unwrap_or_default()),
            ..State::default()
        };
        Self {
            state: RefCell::new(state),
            options: RefCell::new(options),
            ids,
            list,
            items: RefCell::default(),
            groups: RefCell::default(),
            texts: RefCell::default(),
            listeners: RefCell::default(),
            next_listener: Cell::new(0),
            tasks: RefCell::default(),
            reschedule,
        }
    }

    // The store

    /// Returns the key for `unsubscribe`. The keys count up, so the listeners run in their order.
    pub fn subscribe(&self, listener: Listener) -> u32 {
        let key = self.next_listener.replace(self.next_listener.get() + 1);
        self.listeners.borrow_mut().insert(key, listener);
        key
    }

    pub fn unsubscribe(&self, key: u32) {
        self.listeners.borrow_mut().remove(&key);
    }

    fn emit(&self) {
        for listener in self.listeners.borrow().values() {
            listener.call0();
        }
    }

    pub fn set_search(&self, search: String) {
        if self.state.borrow().search.as_ref() == search {
            return;
        }
        self.state.borrow_mut().search = search.into();
        self.filter_items();
        self.sort();
        self.schedule(Task::SelectFirst);
        self.emit();
    }

    /// Selects a value and scrolls to it.
    fn set_value(&self, value: Option<String>) {
        self.change_value(value, true);
    }

    /// Selects the item under the pointer.
    pub fn select(&self, value: Option<String>) {
        self.change_value(value, false);
    }

    fn change_value(&self, value: Option<String>, scroll: bool) {
        if self.state.borrow().value == value {
            return;
        }
        self.state.borrow_mut().value.clone_from(&value);
        self.focus_input();
        self.schedule(Task::ReportSelected);
        if scroll {
            self.schedule(Task::ScrollToSelected);
        }
        let (is_controlled, on_value_change) = {
            let options = self.options.borrow();
            (options.value.is_some(), options.on_value_change)
        };
        if is_controlled {
            on_value_change.emit(value.unwrap_or_default());
        } else {
            self.emit();
        }
    }

    /// The application has set the value.
    pub fn accept_value(&self, value: &str) {
        self.state.borrow_mut().value = Some(value.to_owned());
        self.emit();
    }

    fn focus_input(&self) {
        let has_focus = document().active_element().is_some_and(|element| {
            element.has_attribute("cmdk-input") || element.has_attribute("cmdk-root")
        });
        if !has_focus {
            return;
        }
        let input = document().get_element_by_id(&self.ids.input);
        if let Some(element) = input.or_else(|| document().get_element_by_id(&self.ids.list)) {
            element.focus();
        }
    }

    // Scheduled work

    fn schedule(&self, task: Task) {
        self.tasks.borrow_mut().insert(task);
        self.reschedule.set(());
    }

    pub fn schedule_first_scroll(&self) {
        self.schedule(Task::ScrollOnMount);
    }

    /// Runs the tasks in order. A task that is scheduled meanwhile runs too if its kind is new; one
    /// that takes the place of a finished task is lost.
    pub fn run_tasks(&self) {
        for index in 0.. {
            let task = self.tasks.borrow().tasks.get(index).cloned();
            match task {
                Some(task) => self.run_task(task),
                None => break,
            }
        }
        self.tasks.take();
    }

    fn run_task(&self, task: Task) {
        match task {
            Task::SelectFirst => self.select_first_item(),
            Task::SortRescored => {
                self.sort();
                self.emit();
            }
            Task::AddItems => {
                self.filter_items();
                self.sort();
                let is_selected = self
                    .state
                    .borrow()
                    .value
                    .as_ref()
                    .is_some_and(|value| !value.is_empty());
                if !is_selected {
                    self.select_first_item();
                }
                self.emit();
            }
            Task::RemoveItem { id, selected } => {
                self.filter_items();
                if selected.and_then(|item| item.get_attribute("id")) == Some(id) {
                    self.select_first_item();
                }
                self.emit();
            }
            Task::ScrollToSelected | Task::ScrollOnMount => self.scroll_to_selected(),
            Task::ReportSelected => {
                let id = self.selected_item().map(DomElement::id);
                self.state.borrow_mut().selected_item_id = id;
                self.emit();
            }
        }
    }

    // Items and groups

    pub fn set_text(&self, id: &str, value: Option<&str>, keywords: Vec<String>) {
        let Some(value) = value else { return };
        if self
            .texts
            .borrow()
            .get(id)
            .is_some_and(|text| text.value == value)
        {
            return;
        }
        let rank = {
            let state = self.state.borrow();
            rate(&self.options.borrow(), value, &state.search, &keywords)
        };
        let value = value.to_owned();
        self.texts
            .borrow_mut()
            .insert(id.to_owned(), ItemText { value, keywords });
        self.state
            .borrow_mut()
            .filtered
            .items
            .insert(id.to_owned(), rank);
        self.schedule(Task::SortRescored);
    }

    pub fn add_item(&self, id: &str, group: Option<&str>) {
        self.items.borrow_mut().insert(id.to_owned());
        if let Some(group) = group {
            let mut groups = self.groups.borrow_mut();
            groups
                .entry(group.to_owned())
                .or_default()
                .insert(id.to_owned());
        }
        self.schedule(Task::AddItems);
    }

    pub fn remove_item(&self, id: String) {
        self.texts.borrow_mut().remove(&id);
        self.items.borrow_mut().remove(&id);
        self.state.borrow_mut().filtered.items.remove(&id);
        let selected = self.selected_item();
        self.schedule(Task::RemoveItem { id, selected });
    }

    pub fn add_group(&self, id: &str) {
        self.groups.borrow_mut().entry(id.to_owned()).or_default();
    }

    pub fn remove_group(&self, id: &str) {
        self.texts.borrow_mut().remove(id);
        self.groups.borrow_mut().remove(id);
    }

    pub fn is_filtering(&self) -> bool {
        self.options.borrow().should_filter
    }

    fn filter_items(&self) {
        let state = &mut *self.state.borrow_mut();
        let options = self.options.borrow();
        let items = self.items.borrow();
        if state.search.is_empty() || !options.should_filter {
            state.filtered.count = items.len();
            return;
        }
        let texts = self.texts.borrow();
        let scores = &mut state.filtered.items;
        let mut count = 0;
        for id in items.iter() {
            let value = texts.get(id).map_or("", |text| &text.value);
            let keywords = texts.get(id).map_or(&[][..], |text| &text.keywords);
            let rank = rate(&options, value, &state.search, keywords);
            scores.insert(id.clone(), rank);
            if rank > 0.0 {
                count += 1;
            }
        }
        let groups = self.groups.borrow();
        let shown = groups
            .iter()
            .filter(|(_, items)| items.iter().any(|item| is_shown(scores, item)));
        state.filtered.groups = shown.map(|(id, _)| id.clone()).collect();
        state.filtered.count = count;
    }

    /// Moves the items into the order of their scores, and the groups into that of their best items.
    fn sort(&self) {
        let state = self.state.borrow();
        if state.search.is_empty() || !self.is_filtering() {
            return;
        }
        let scores = &state.filtered.items;
        let all_groups = self.groups.borrow();
        let best_score = |id: &String| {
            let items = all_groups.get(id).into_iter().flatten();
            items.fold(0.0, |max: f64, item| {
                max.max(scores.get(item).copied().unwrap_or(0.0))
            })
        };
        let mut groups: Vec<_> = state
            .filtered
            .groups
            .iter()
            .map(|id| (id, best_score(id)))
            .collect();

        let Some(list) = self.list.current() else {
            return;
        };
        let mut items = self.valid_items();
        items.sort_by(|a, b| score_of(scores, *b).total_cmp(&score_of(scores, *a)));
        for item in items {
            move_to_end(item.closest(GROUP_ITEMS).unwrap_or(list), item);
        }

        groups.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        for (id, _) in groups {
            let selector = format!(
                r#"{GROUP}[{VALUE_ATTRIBUTE}="{}"]"#,
                encode_uri_component(id)
            );
            if let Some(group) = list.query_selector(&selector) {
                if let Some(parent) = parent_of(group) {
                    parent.append_element(group);
                }
            }
        }
    }

    // The selection

    fn selected_item(&self) -> Option<DomElement> {
        self.list.current()?.query_selector(SELECTED_ITEM)
    }

    fn valid_items(&self) -> Vec<DomElement> {
        let list = self.list.current();
        list.map_or_else(Vec::new, |list| {
            elements(list.query_selector_all(VALID_ITEM))
        })
    }

    fn select_first_item(&self) {
        let items = self.valid_items();
        let first = items
            .iter()
            .find(|item| item.get_attribute("aria-disabled").as_deref() != Some("true"));
        let value = first.and_then(|item| item.get_attribute(VALUE_ATTRIBUTE));
        self.set_value(value.filter(|value| !value.is_empty()));
    }

    fn scroll_to_selected(&self) {
        let Some(item) = self.selected_item() else {
            return;
        };
        let first = parent_of(item).and_then(|parent| parent.as_node().first_child());
        if first.is_some_and(|first| first.as_value().strictly_equals(item.as_value())) {
            // The first item of a group: the heading should be in view too.
            let heading = item
                .closest(GROUP)
                .and_then(|group| group.query_selector(GROUP_HEADING));
            if let Some(heading) = heading {
                scroll_to_nearest(heading);
            }
        }
        scroll_to_nearest(item);
    }

    fn select_item(&self, item: Option<&DomElement>) {
        if let Some(item) = item {
            self.set_value(item.get_attribute(VALUE_ATTRIBUTE));
        }
    }

    fn select_beside(&self, direction: Direction) {
        let selected = self.selected_item();
        let items = self.valid_items();
        let index = items
            .iter()
            .position(|item| selected.is_some_and(|selected| is_same_element(*item, selected)));
        let beside = match (direction, index) {
            (Direction::Next, index) => index.map_or(0, |index| index + 1).into(),
            (Direction::Previous, index) => index.and_then(|index| index.checked_sub(1)),
        };
        let item = beside.and_then(|index: usize| items.get(index));
        let is_past_end = item.is_none() && self.options.borrow().looped;
        self.select_item(match direction {
            Direction::Next if is_past_end => items.first(),
            Direction::Previous if is_past_end => items.last(),
            _ => item,
        });
    }

    fn select_in_next_group(&self, direction: Direction) {
        let mut group = self.selected_item().and_then(|item| item.closest(GROUP));
        let mut item = None;
        while let (Some(current), None) = (group, item) {
            group = find_sibling(current, direction);
            item = group.and_then(|group| group.query_selector(VALID_ITEM));
        }
        match item {
            Some(item) => self.select_item(Some(&item)),
            None => self.select_beside(direction),
        }
    }

    fn move_selection(&self, event: KeyboardEvent, direction: Direction) {
        event.prevent_default();
        if event.meta_key() {
            self.select_end(direction);
        } else if event.alt_key() {
            self.select_in_next_group(direction);
        } else {
            self.select_beside(direction);
        }
    }

    /// Counts the items and then queries them again, as cmdk does.
    fn select_end(&self, direction: Direction) {
        let index = match direction {
            Direction::Next => self.valid_items().len().checked_sub(1),
            Direction::Previous => Some(0),
        };
        let items = self.valid_items();
        self.select_item(index.and_then(|index| items.get(index)));
    }

    pub fn handle_key(&self, event: KeyboardEvent) {
        if is_default_prevented(event) || is_composing(event) {
            return;
        }
        let is_vim_key = self.options.borrow().vim_bindings && event.ctrl_key();
        match event.key().as_str() {
            "ArrowDown" => self.move_selection(event, Direction::Next),
            "ArrowUp" => self.move_selection(event, Direction::Previous),
            "n" | "j" if is_vim_key => self.move_selection(event, Direction::Next),
            "p" | "k" if is_vim_key => self.move_selection(event, Direction::Previous),
            "Home" => {
                event.prevent_default();
                self.select_end(Direction::Previous);
            }
            "End" => {
                event.prevent_default();
                self.select_end(Direction::Next);
            }
            "Enter" => {
                event.prevent_default();
                if let Some(item) = self.selected_item() {
                    item.dispatch_event(select_event());
                }
            }
            _ => {}
        }
    }
}
