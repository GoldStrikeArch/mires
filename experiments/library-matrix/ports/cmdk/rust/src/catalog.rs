//! The commands of the palette and their generator.

use std::rc::Rc;

use crate::random::Mulberry32;
use crate::Input;

const VERBS: [&str; 12] = [
    "Open",
    "Close",
    "Toggle",
    "New",
    "Copy",
    "Find in",
    "Go to",
    "Öffnen",
    "切り替え",
    "Créer",
    "Re-run",
    "Показать",
];
const NOUNS: [&str; 16] = [
    "File",
    "Folder",
    "Terminal",
    "Settings",
    "Color Theme",
    "Größe",
    "設定",
    "Emoji 😀 Picker",
    "Git: Commit",
    "user_name",
    "C++ Snippet",
    "İstanbul Office",
    "src/lib.rs",
    "Keyboard (All)",
    "Café \"Menu\"",
    "Split & Join",
];
const KEYWORDS: [&str; 10] = [
    "edit",
    "view",
    "window",
    "version control",
    "New File",
    "größe",
    "設定",
    "search_all",
    "two-way",
    " padded ",
];
const HEADINGS: [&str; 5] = ["Files", "Ansicht", "ヘルプ", "Git & More", "Settings"];

/// How a command gives its value to the menu.
#[derive(Clone, Copy)]
pub enum CommandKind {
    /// A child that is text.
    Text,
    /// An explicit value.
    Value,
    /// The text of a rendered child.
    Content,
}

#[derive(Clone)]
pub struct Command {
    pub id: String,
    pub name: String,
    pub kind: CommandKind,
    pub keywords: Rc<Vec<String>>,
    pub shortcut: String,
    pub disabled: bool,
}

#[derive(Clone, Copy)]
pub enum HeadingStyle {
    Missing,
    Element,
    Text,
}

#[derive(Clone)]
pub struct Group {
    pub id: String,
    pub title: String,
    pub style: HeadingStyle,
    pub pinned: bool,
    pub commands: Vec<Rc<Command>>,
}

#[derive(Clone)]
pub struct Catalog {
    pub loose: Vec<Rc<Command>>,
    pub groups: Vec<Rc<Group>>,
}

fn has(commands: &[Rc<Command>], id: &str) -> bool {
    commands.iter().any(|command| command.id == id)
}

impl Catalog {
    pub fn commands(&self) -> Vec<Rc<Command>> {
        let grouped = self.groups.iter().flat_map(|group| &group.commands);
        self.loose.iter().chain(grouped).cloned().collect()
    }

    pub fn without_command(&self, id: &str) -> Self {
        self.change_commands(id, |commands| {
            commands
                .iter()
                .filter(|command| command.id != id)
                .cloned()
                .collect()
        })
    }

    pub fn replace_command(&self, new: &Rc<Command>) -> Self {
        self.change_commands(&new.id, |commands| {
            let swap = |old: &Rc<Command>| Rc::clone(if old.id == new.id { new } else { old });
            commands.iter().map(swap).collect()
        })
    }

    /// Changes the list that has the command. The other groups stay the same records.
    fn change_commands(
        &self,
        id: &str,
        change: impl Fn(&[Rc<Command>]) -> Vec<Rc<Command>>,
    ) -> Self {
        let change_group = |group: &Rc<Group>| {
            if !has(&group.commands, id) {
                return Rc::clone(group);
            }
            Rc::new(Group {
                commands: change(&group.commands),
                ..Group::clone(group)
            })
        };
        Self {
            loose: change(&self.loose),
            groups: self.groups.iter().map(change_group).collect(),
        }
    }

    /// Adds a command at the end of the `place`-th group, or outside the groups if `place` is 0.
    pub fn with_command(mut self, place: usize, command: Rc<Command>) -> Self {
        match place.checked_sub(1) {
            None => self.loose.push(command),
            Some(index) => Rc::make_mut(&mut self.groups[index]).commands.push(command),
        }
        self
    }

    pub fn with_group(mut self, group: Rc<Group>) -> Self {
        self.groups.push(group);
        self
    }

    pub fn without_group(mut self, id: &str) -> Self {
        self.groups.retain(|group| group.id != id);
        self
    }
}

pub struct Generator {
    pub random: Mulberry32,
    distinct: usize,
    disabled: usize,
    blank: bool,
    pinned: bool,
    next_command: usize,
    next_group: usize,
}

impl Generator {
    pub fn new(input: &Input) -> Self {
        Self {
            random: Mulberry32::new(input.seed.wrapping_add(input.salt)),
            distinct: input.distinct,
            disabled: input.disabled,
            blank: input.blank,
            pinned: input.pinned,
            next_command: 0,
            next_group: 0,
        }
    }

    fn name(&mut self, n: usize) -> String {
        let (verb, noun) = (self.random.pick(&VERBS), self.random.pick(&NOUNS));
        format!("{verb} {noun} {}", n % self.distinct)
    }

    pub fn new_name(&mut self) -> String {
        let n = self.next_command;
        self.next_command += 1;
        self.name(n)
    }

    pub fn command(&mut self) -> Rc<Command> {
        let n = self.next_command;
        self.next_command += 1;
        let kind =
            *self
                .random
                .pick(&[CommandKind::Text, CommandKind::Value, CommandKind::Content]);
        let name = if self.blank && n == 0 {
            String::new()
        } else {
            self.name(n)
        };
        let keywords = (0..self.random.below(4))
            .map(|_| (*self.random.pick(&KEYWORDS)).to_owned())
            .collect();
        let letter = char::from(b'A' + self.random.below(26) as u8);
        Rc::new(Command {
            id: format!("c{n}"),
            name,
            kind,
            keywords: Rc::new(keywords),
            shortcut: format!("Ctrl+{letter}"),
            disabled: self.random.below(100) < self.disabled,
        })
    }

    fn commands(&mut self, count: usize) -> Vec<Rc<Command>> {
        (0..count).map(|_| self.command()).collect()
    }

    pub fn group(&mut self, size: usize) -> Rc<Group> {
        let n = self.next_group;
        self.next_group += 1;
        Rc::new(Group {
            id: format!("g{n}"),
            title: format!("{} {n}", self.random.pick(&HEADINGS)),
            style: match n % 4 {
                3 => HeadingStyle::Missing,
                1 => HeadingStyle::Element,
                _ => HeadingStyle::Text,
            },
            pinned: self.pinned && n == 0,
            commands: self.commands(size),
        })
    }

    pub fn catalog(&mut self, commands: usize, groups: usize) -> Catalog {
        let share = commands / (groups + 1);
        Catalog {
            loose: self.commands(commands - share * groups),
            groups: (0..groups).map(|_| self.group(share)).collect(),
        }
    }
}
