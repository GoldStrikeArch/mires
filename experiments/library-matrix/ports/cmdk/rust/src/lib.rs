//! cmdk and the program of libraries/cmdk/program.mjs: a command palette and its user, who types,
//! presses keys, clicks and edits the commands through DOM events.

#![forbid(unsafe_code)]

mod catalog;
mod command;
mod dom;
mod page;
mod palette;
mod parts;
mod random;
mod react;
mod score;
mod shared;
mod state;
mod store;

use std::collections::VecDeque;
use std::rc::Rc;

use mires::{js_export, FromJs, JsArray, JsValue};
use mires_react::prelude::*;
use mires_web::dom::document;
use mires_web::events::Event;

use catalog::{Catalog, Command, Generator};
use dom::{click_event, input_event, key_event, pointer_move_event, replace_end};
use page::Page;
use palette::{word_filter, AppHandle, AppState, Log, Palette, Pulse, PulseHandle, Setup};
use random::Mulberry32;
use react::flush_sync;
use shared::Shared;

#[derive(Clone, FromJs)]
#[js(rename_all = "camelCase")]
pub struct Input {
    seed: i32,
    salt: i32,
    commands: usize,
    groups: usize,
    distinct: usize,
    disabled: usize,
    blank: bool,
    pinned: bool,
    filter: String,
    filtering: bool,
    #[js(rename = "loop")]
    looped: bool,
    vim: bool,
    keyboard_only: bool,
    controlled: bool,
    controlled_search: bool,
    recall: usize,
    length: usize,
    steps: usize,
    script: Vec<String>,
    stride: usize,
    detail: bool,
}

const TYPOS: [char; 17] = [
    'e', 't', 'a', 'o', 'i', 'n', 's', 'h', 'r', 'd', 'l', 'u', '-', '_', ' ', '.', 'é',
];

fn text_length(text: &str) -> usize {
    text.encode_utf16().count()
}

struct Session {
    input: Input,
    random: Mulberry32,
    generator: Generator,
    log: Rc<Log>,
    app: AppHandle,
    pulse: PulseHandle,
    filtering: bool,
    /// The characters the user is still going to type.
    target: VecDeque<char>,
}

impl Session {
    fn new(input: Input) -> Self {
        Self {
            random: Mulberry32::new(input.seed),
            generator: Generator::new(&input),
            log: Rc::default(),
            app: Rc::default(),
            pulse: Rc::default(),
            filtering: input.filtering,
            target: VecDeque::new(),
            input,
        }
    }

    fn setup(&mut self) -> Setup {
        let input = &self.input;
        Setup {
            catalog: Shared::new(self.generator.catalog(input.commands, input.groups)),
            log: Rc::clone(&self.log),
            filter: (input.filter == "words").then(|| Rc::new(word_filter) as _),
            filtering: input.filtering,
            looped: input.looped,
            vim: input.vim,
            keyboard_only: input.keyboard_only,
            pinned: input.pinned,
            controlled: input.controlled,
            controlled_search: input.controlled_search,
        }
    }

    fn run(mut self) -> JsArray<JsValue> {
        let host = document().create_element("div");
        host.style().set_css_text(
            "position: absolute; left: 0px; top: 0px; width: 640px; font: 14px/20px sans-serif",
        );
        document()
            .body()
            .expect("a page has a body")
            .append_element(host);
        let setup = Shared::new(self.setup());
        let root = create_root(host);
        self.act(|| {
            root.render(rsx! {
                <>
                    <Palette setup={setup} app={Rc::clone(&self.app)} />
                    <Pulse pulse={Rc::clone(&self.pulse)} />
                </>
            });
        });
        let page = Page::new(host);
        let mut out = JsArray::new();
        self.look(page, "mount", &mut out);
        for n in 0..self.input.steps {
            let op = self.input.script[n % self.input.script.len()].clone();
            self.step(page, &op);
            self.look(page, &op, &mut out);
        }
        flush_sync(|| root.unmount());
        host.remove();
        out
    }

    fn app(&self) -> AppState {
        self.app.borrow().clone().expect("the palette has rendered")
    }

    fn act(&self, action: impl FnOnce()) {
        flush_sync(action);
        for _ in 0..2 {
            let pulse = self.pulse.get().expect("the pulse has rendered");
            flush_sync(|| pulse.update(|count| count + 1));
        }
    }

    fn look(&self, page: Page, op: &str, out: &mut JsArray<JsValue>) {
        out.push(page.row(op, &self.log, self.input.stride).as_value());
        if self.input.detail {
            out.push(page.html().as_str().into());
        }
    }

    /// Replaces the end of the text, as typing, pasting and deleting do, and tells the page.
    fn edit(&self, page: Page, start: usize, text: &str) {
        self.act(|| {
            replace_end(page.input, start, text_length(&page.input.value()), text);
            page.input.as_element().dispatch_event(input_event());
        });
    }

    fn append(&self, page: Page, char: char) {
        self.edit(page, text_length(&page.input.value()), &char.to_string());
    }

    fn press(&self, page: Page, key: &str, flag: Option<&str>) {
        self.act(|| {
            page.input.as_element().dispatch_event(key_event(key, flag));
        });
    }

    /// Some of the characters of a command's name, in order: what a user remembers of it.
    fn choose_target(&mut self) -> VecDeque<char> {
        let commands = self.app().catalog.commands();
        if commands.is_empty() {
            return VecDeque::from(['?']);
        }
        let (random, recall) = (&mut self.generator.random, self.input.recall);
        let name = &random.pick(&commands).name;
        let text = if random.below(4) == 0 {
            name.clone()
        } else {
            name.to_lowercase()
        };
        // Every character takes a random number, so the text is cut afterwards.
        let mut characters: VecDeque<_> = text
            .chars()
            .filter(|_| random.below(100) < recall)
            .collect();
        if characters.is_empty() {
            return VecDeque::from(['e']);
        }
        characters.truncate(self.input.length);
        characters
    }

    fn point(&mut self, page: Page, event: Event) {
        let items = page.items();
        if !items.is_empty() {
            let item = items[self.random.below(items.len().min(40))];
            self.act(|| {
                item.dispatch_event(event);
            });
        }
    }

    fn change(&self, update: impl Fn(&Catalog) -> Catalog + 'static) {
        let set_catalog = self.app().set_catalog;
        self.act(|| set_catalog.update(move |catalog| Shared::new(update(&catalog))));
    }

    fn random_command(&mut self) -> Option<Rc<Command>> {
        let commands = self.app().catalog.commands();
        (!commands.is_empty()).then(|| Rc::clone(self.random.pick(&commands)))
    }

    fn random_place(&mut self) -> usize {
        let groups = self.app().catalog.groups.len();
        self.random.below(groups + 1)
    }

    fn step(&mut self, page: Page, op: &str) {
        match op {
            "type" => {
                if self.target.is_empty() {
                    self.target = self.choose_target();
                }
                if let Some(char) = self.target.pop_front() {
                    self.append(page, char);
                }
            }
            "typo" => {
                let char = *self.generator.random.pick(&TYPOS);
                self.append(page, char);
            }
            "back" => {
                let text = page.input.value();
                let last = text.chars().next_back().map_or(0, char::len_utf16);
                self.edit(page, text_length(&text) - last, "");
            }
            "clear" => {
                self.target.clear();
                self.edit(page, 0, "");
            }
            "paste" => {
                let text: String = self.choose_target().into_iter().collect();
                self.target.clear();
                self.edit(page, 0, &text);
            }
            "down" => self.press(page, "ArrowDown", None),
            "up" => self.press(page, "ArrowUp", None),
            "ctrl-n" => self.press(page, "n", Some("ctrlKey")),
            "ctrl-p" => self.press(page, "p", Some("ctrlKey")),
            "ctrl-j" => self.press(page, "j", Some("ctrlKey")),
            "ctrl-k" => self.press(page, "k", Some("ctrlKey")),
            "alt-down" => self.press(page, "ArrowDown", Some("altKey")),
            "alt-up" => self.press(page, "ArrowUp", Some("altKey")),
            "meta-down" => self.press(page, "ArrowDown", Some("metaKey")),
            "meta-up" => self.press(page, "ArrowUp", Some("metaKey")),
            "home" => self.press(page, "Home", None),
            "end" => self.press(page, "End", None),
            "enter" => self.press(page, "Enter", None),
            "compose" => self.press(page, "Enter", Some("isComposing")),
            "letter" => self.press(page, "n", None),
            "hover" => self.point(page, pointer_move_event()),
            "click" => self.point(page, click_event()),
            "filtering" => {
                self.filtering = !self.filtering;
                let (set_filtering, filtering) = (self.app().set_filtering, self.filtering);
                self.act(|| set_filtering.set(filtering));
            }
            _ => self.edit_catalog(op),
        }
    }

    fn edit_catalog(&mut self, op: &str) {
        match op {
            "add" => {
                let command = self.generator.command();
                let place = self.random_place();
                self.change(move |catalog| {
                    catalog.clone().with_command(place, Rc::clone(&command))
                });
            }
            "remove" => {
                if let Some(command) = self.random_command() {
                    self.change(move |catalog| catalog.without_command(&command.id));
                }
            }
            "regroup" => {
                if let Some(command) = self.random_command() {
                    let place = self.random_place();
                    self.change(move |catalog| {
                        catalog
                            .without_command(&command.id)
                            .with_command(place, Rc::clone(&command))
                    });
                }
            }
            "rename" => {
                if let Some(command) = self.random_command() {
                    let renamed = Rc::new(Command {
                        name: self.generator.new_name(),
                        ..Command::clone(&command)
                    });
                    self.change(move |catalog| catalog.replace_command(&renamed));
                }
            }
            "disable" => {
                if let Some(command) = self.random_command() {
                    let changed = Rc::new(Command {
                        disabled: !command.disabled,
                        ..Command::clone(&command)
                    });
                    self.change(move |catalog| catalog.replace_command(&changed));
                }
            }
            "add-group" => {
                let group = self.generator.group(2);
                self.change(move |catalog| catalog.clone().with_group(Rc::clone(&group)));
            }
            "drop-group" => {
                let catalog = self.app().catalog;
                if !catalog.groups.is_empty() {
                    let id = self.random.pick(&catalog.groups).id.clone();
                    self.change(move |catalog| catalog.clone().without_group(&id));
                }
            }
            _ => unreachable!("the script has no operation {op}"),
        }
    }
}

#[js_export]
pub fn matrix_run(input: Input) -> JsValue {
    Session::new(input).run().as_value()
}
