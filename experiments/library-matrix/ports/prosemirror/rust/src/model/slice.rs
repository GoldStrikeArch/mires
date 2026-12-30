use std::fmt;
use std::rc::Rc;

use super::{Error, Fields, Fragment, Json, Node, Result, Schema};

/// A piece cut out of a document. The nodes on its edges are open to the given depths.
#[derive(Clone, Default, PartialEq)]
pub struct Slice {
    pub content: Fragment,
    pub open_start: usize,
    pub open_end: usize,
}

impl Slice {
    pub fn new(content: Fragment, open_start: usize, open_end: usize) -> Self {
        Slice {
            content,
            open_start,
            open_end,
        }
    }

    /// A slice of whole nodes.
    pub fn closed(content: Fragment) -> Self {
        Slice::new(content, 0, 0)
    }

    pub fn size(&self) -> usize {
        self.content.size() - self.open_start - self.open_end
    }

    pub fn insert_at(&self, pos: usize, fragment: &Fragment) -> Result<Option<Slice>> {
        let (open_start, open_end) = (self.open_start as isize + 1, self.open_end as isize + 1);
        let pos = pos + self.open_start;
        let content = insert_into(&self.content, pos, fragment, open_start, open_end, None)?;
        Ok(content.map(|content| Slice::new(content, self.open_start, self.open_end)))
    }

    pub fn remove_between(&self, from: usize, to: usize) -> Result<Slice> {
        let content = remove_range(&self.content, from + self.open_start, to + self.open_start)?;
        Ok(Slice::new(content, self.open_start, self.open_end))
    }

    /// The slice of `content` that is as open as possible on both sides.
    pub fn max_open(content: Fragment) -> Slice {
        let depth = |side: fn(&Fragment) -> Option<&Node>| {
            let mut depth = 0;
            let mut node = side(&content);
            while let Some(open) = node.filter(|node| !node.is_leaf()) {
                depth += 1;
                node = side(open.content());
            }
            depth
        };
        let (open_start, open_end) = (depth(Fragment::first_child), depth(Fragment::last_child));
        Slice::new(content, open_start, open_end)
    }

    pub fn to_json(&self) -> Json {
        if self.content.size() == 0 {
            return Json::Null;
        }
        let mut fields = Fields::default();
        fields.insert("content".to_owned(), self.content.to_json());
        if self.open_start > 0 {
            fields.insert("openStart".to_owned(), Json::size(self.open_start));
        }
        if self.open_end > 0 {
            fields.insert("openEnd".to_owned(), Json::size(self.open_end));
        }
        Json::Object(fields)
    }

    pub fn from_json(schema: &Rc<Schema>, json: Option<&Json>) -> Result<Slice> {
        let Some(json) = json.filter(|json| **json != Json::Null) else {
            return Ok(Slice::default());
        };
        let open = |name: &str| match json.get(name) {
            None => Ok(0),
            Some(_) => json
                .get_size(name)
                .ok_or_else(|| Error::range("Invalid input for Slice.fromJSON")),
        };
        let (open_start, open_end) = (open("openStart")?, open("openEnd")?);
        let content = Fragment::from_json(schema, json.get("content"))?;
        Ok(Slice::new(content, open_start, open_end))
    }
}

impl fmt::Display for Slice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}({},{})", self.content, self.open_start, self.open_end)
    }
}

fn remove_range(content: &Fragment, from: usize, to: usize) -> Result<Fragment> {
    let start = content.find_index(from)?;
    let end = content.find_index(to)?;
    let child = content.nodes().get(start.index);
    match child.filter(|child| start.offset != from && !child.is_text()) {
        None => {
            if end.offset != to && !content.nodes()[end.index].is_text() {
                return Err(Error::range("Removing non-flat range"));
            }
            Ok(content
                .cut(0, from)
                .append(&content.cut(to, content.size())))
        }
        Some(_) if start.index != end.index => Err(Error::range("Removing non-flat range")),
        Some(child) => {
            let offset = start.offset + 1;
            let inner = remove_range(child.content(), from - offset, to - offset)?;
            Ok(content.replace_child(start.index, child.copy(inner)))
        }
    }
}

/// Inserts a fragment, or returns `None` if it does not fit in a node that is not open.
fn insert_into(
    content: &Fragment,
    distance: usize,
    insert: &Fragment,
    open_start: isize,
    open_end: isize,
    parent: Option<&Node>,
) -> Result<Option<Fragment>> {
    let found = content.find_index(distance)?;
    let index = found.index;
    let child = content.nodes().get(index);
    let Some(child) = child.filter(|child| found.offset != distance && !child.is_text()) else {
        let closed = parent.filter(|_| open_start <= 0 && open_end <= 0);
        if closed.is_some_and(|parent| !parent.can_replace(index, index, insert)) {
            return Ok(None);
        }
        let before = content.cut(0, distance).append(insert);
        return Ok(Some(before.append(&content.cut(distance, content.size()))));
    };
    let inner = insert_into(
        child.content(),
        distance - found.offset - 1,
        insert,
        if index == 0 { open_start - 1 } else { 0 },
        if index == content.child_count() - 1 {
            open_end - 1
        } else {
            0
        },
        Some(child),
    )?;
    Ok(inner.map(|inner| content.replace_child(index, child.copy(inner))))
}
