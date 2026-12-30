//! OSC 8 links and the markers that follow their rows through the scrollback.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use super::circular_list::Observer;

pub type LinkId = u32;

/// A row that is tracked while the list around it changes. Shared by its buffer, which moves it,
/// and by its link.
pub struct Marker {
    line: Cell<i32>,
    link: LinkId,
}

impl Marker {
    pub fn line(&self) -> i32 {
        self.line.get()
    }
}

pub struct Link {
    /// `id;;uri`, for links that name an id.
    key: Option<String>,
    pub uri: String,
    pub lines: Vec<Rc<Marker>>,
}

#[derive(Default)]
pub struct LinkTable {
    ids_by_key: HashMap<String, LinkId>,
    pub links: BTreeMap<LinkId, Link>,
    last_id: LinkId,
}

impl LinkTable {
    fn remove_marker(&mut self, marker: &Rc<Marker>) {
        let Some(link) = self.links.get_mut(&marker.link) else {
            return;
        };
        let Some(index) = link.lines.iter().position(|line| Rc::ptr_eq(line, marker)) else {
            return;
        };
        link.lines.remove(index);
        if link.lines.is_empty() {
            if let Some(key) = &link.key {
                self.ids_by_key.remove(key);
            }
            self.links.remove(&marker.link);
        }
    }
}

pub type SharedLinks = Rc<RefCell<LinkTable>>;

/// The markers of one buffer.
pub struct Markers {
    markers: Vec<Rc<Marker>>,
    links: SharedLinks,
}

impl Markers {
    pub fn new(links: SharedLinks) -> Self {
        Self {
            markers: Vec::new(),
            links,
        }
    }

    pub fn len(&self) -> usize {
        self.markers.len()
    }

    fn add(&mut self, line: i32, link: LinkId) -> Rc<Marker> {
        let marker = Rc::new(Marker {
            line: Cell::new(line),
            link,
        });
        self.markers.push(Rc::clone(&marker));
        marker
    }

    fn dispose(&mut self, index: usize) {
        let marker = self.markers.remove(index);
        marker.line.set(-1);
        self.links.borrow_mut().remove_marker(&marker);
    }

    pub fn clear_line(&mut self, line: i32) {
        for index in (0..self.markers.len()).rev() {
            if self.markers[index].line() == line {
                self.dispose(index);
            }
        }
    }

    pub fn clear(&mut self) {
        for index in (0..self.markers.len()).rev() {
            self.dispose(index);
        }
    }
}

/// Disposing removes a marker from the list, so the loops run backwards.
impl Observer for Markers {
    fn on_trim(&mut self, amount: usize) {
        for index in (0..self.markers.len()).rev() {
            let line = self.markers[index].line() - amount as i32;
            self.markers[index].line.set(line);
            if line < 0 {
                self.dispose(index);
            }
        }
    }

    fn on_insert(&mut self, index: usize, amount: usize) {
        for marker in &self.markers {
            if marker.line() >= index as i32 {
                marker.line.set(marker.line() + amount as i32);
            }
        }
    }

    fn on_delete(&mut self, start: usize, amount: usize) {
        let (start, amount) = (start as i32, amount as i32);
        for index in (0..self.markers.len()).rev() {
            let line = self.markers[index].line();
            if (start..start + amount).contains(&line) {
                self.dispose(index);
            } else if line > start {
                self.markers[index].line.set(line - amount);
            }
        }
    }
}

/// Registers a link on a row and returns its id; a link with a known id and URI is reused.
pub fn register(
    links: &SharedLinks,
    markers: &mut Markers,
    id: Option<&str>,
    uri: &str,
    row: i32,
) -> LinkId {
    let key = id.map(|id| format!("{id};;{uri}"));
    let known = key
        .as_ref()
        .and_then(|key| links.borrow().ids_by_key.get(key).copied());
    if let Some(known) = known {
        add_line(links, markers, known, row);
        return known;
    }
    let mut table = links.borrow_mut();
    table.last_id += 1;
    let link_id = table.last_id;
    if let Some(key) = &key {
        table.ids_by_key.insert(key.clone(), link_id);
    }
    let lines = vec![markers.add(row, link_id)];
    table.links.insert(
        link_id,
        Link {
            key,
            uri: uri.to_owned(),
            lines,
        },
    );
    link_id
}

/// Marks a row as part of a link unless it already is.
pub fn add_line(links: &SharedLinks, markers: &mut Markers, link_id: LinkId, row: i32) {
    let mut table = links.borrow_mut();
    let Some(link) = table.links.get_mut(&link_id) else {
        return;
    };
    if link.lines.iter().all(|marker| marker.line() != row) {
        link.lines.push(markers.add(row, link_id));
    }
}
