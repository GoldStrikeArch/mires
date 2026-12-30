use std::fmt;
use std::rc::Rc;

use super::{Error, Marks, Node, Result};

/// A position with the nodes around it.
#[derive(Clone)]
pub struct ResolvedPos {
    doc: Node,
    path: Rc<Path>,
}

/// Where a position is in a document. The document caches it, so it must not own the document.
struct Path {
    pos: usize,
    parent_offset: usize,
    levels: Vec<Level>,
}

/// The document or an ancestor, with the child that the position points at.
struct Level {
    /// `None` for the document itself.
    node: Option<Node>,
    index: usize,
    /// Where the child starts.
    start: usize,
}

const CACHE_SIZE: usize = 12;

/// The last positions that were resolved in a document.
#[derive(Default)]
pub struct ResolveCache {
    paths: Vec<Rc<Path>>,
    oldest: usize,
}

impl ResolvedPos {
    /// Resolves a position without looking at the cache.
    pub fn resolve(doc: &Node, pos: usize) -> Result<ResolvedPos> {
        if pos > doc.content().size() {
            return Err(Error::range(format!("Position {pos} out of range")));
        }
        let mut path = Path {
            pos,
            parent_offset: pos,
            levels: Vec::new(),
        };
        let mut start = 0;
        let mut ancestor = None;
        loop {
            let node = ancestor.as_ref().unwrap_or(doc);
            let found = node.content().find_index(path.parent_offset)?;
            let rest = path.parent_offset - found.offset;
            let child = (rest > 0).then(|| node.child(found.index).clone());
            path.levels.push(Level {
                node: ancestor,
                index: found.index,
                start: start + found.offset,
            });
            ancestor = child.filter(|child| !child.is_text());
            if ancestor.is_none() {
                break;
            }
            path.parent_offset = rest - 1;
            start += found.offset + 1;
        }
        Ok(ResolvedPos {
            doc: doc.clone(),
            path: Rc::new(path),
        })
    }

    pub fn resolve_cached(doc: &Node, pos: usize) -> Result<ResolvedPos> {
        let cache = doc.resolve_cache();
        if let Some(path) = cache.borrow().paths.iter().find(|path| path.pos == pos) {
            return Ok(ResolvedPos {
                doc: doc.clone(),
                path: path.clone(),
            });
        }
        let resolved = ResolvedPos::resolve(doc, pos)?;
        let cache = &mut *cache.borrow_mut();
        if cache.paths.len() < CACHE_SIZE {
            cache.paths.push(resolved.path.clone());
        } else {
            cache.paths[cache.oldest] = resolved.path.clone();
        }
        cache.oldest = (cache.oldest + 1) % CACHE_SIZE;
        Ok(resolved)
    }

    pub fn pos(&self) -> usize {
        self.path.pos
    }

    pub fn parent_offset(&self) -> usize {
        self.path.parent_offset
    }

    pub fn doc(&self) -> &Node {
        &self.doc
    }

    pub fn depth(&self) -> usize {
        self.path.levels.len() - 1
    }

    pub fn parent(&self) -> &Node {
        self.node(self.depth())
    }

    pub fn node(&self, depth: usize) -> &Node {
        self.path.levels[depth].node.as_ref().unwrap_or(&self.doc)
    }

    pub fn index(&self, depth: usize) -> usize {
        self.path.levels[depth].index
    }

    /// The index in the parent.
    pub fn parent_index(&self) -> usize {
        self.index(self.depth())
    }

    pub fn index_after(&self, depth: usize) -> usize {
        let between = depth == self.depth() && self.text_offset() == 0;
        self.index(depth) + usize::from(!between)
    }

    pub fn start(&self, depth: usize) -> usize {
        match depth {
            0 => 0,
            _ => self.path.levels[depth - 1].start + 1,
        }
    }

    pub fn end(&self, depth: usize) -> usize {
        self.start(depth) + self.node(depth).content().size()
    }

    pub fn before(&self, depth: usize) -> Result<usize> {
        if depth == 0 {
            return Err(Error::range(
                "There is no position before the top-level node",
            ));
        }
        Ok(if depth == self.depth() + 1 {
            self.path.pos
        } else {
            self.path.levels[depth - 1].start
        })
    }

    pub fn after(&self, depth: usize) -> Result<usize> {
        if depth == 0 {
            return Err(Error::range(
                "There is no position after the top-level node",
            ));
        }
        Ok(if depth == self.depth() + 1 {
            self.path.pos
        } else {
            self.path.levels[depth - 1].start + self.node(depth).node_size()
        })
    }

    pub fn text_offset(&self) -> usize {
        self.path.pos - self.path.levels[self.depth()].start
    }

    pub fn node_after(&self) -> Option<Node> {
        let child = self.parent().maybe_child(self.parent_index())?;
        Some(match self.text_offset() {
            0 => child.clone(),
            offset => child.cut(offset, child.node_size()),
        })
    }

    pub fn node_before(&self) -> Option<Node> {
        let index = self.parent_index();
        match self.text_offset() {
            0 if index == 0 => None,
            0 => Some(self.parent().child(index - 1).clone()),
            offset => Some(self.parent().child(index).cut(0, offset)),
        }
    }

    /// The marks that text typed here gets.
    pub fn marks(&self) -> Marks {
        let parent = self.parent();
        let index = self.parent_index();
        if parent.content().size() == 0 {
            return Marks::default();
        }
        if self.text_offset() > 0 {
            return parent.child(index).marks().clone();
        }
        let before = index.checked_sub(1).map(|index| parent.child(index));
        let after = parent.maybe_child(index);
        let (main, other) = match (before, after) {
            (Some(before), after) => (before, after),
            (None, Some(after)) => (after, None),
            (None, None) => return Marks::default(),
        };
        let mut marks = main.marks().clone();
        for mark in main.marks().iter() {
            let continues = other.is_some_and(|other| mark.is_in_set(other.marks()));
            if mark.ty.spec.non_inclusive && !continues {
                marks = mark.remove_from_set(&marks);
            }
        }
        marks
    }

    pub fn shared_depth(&self, pos: usize) -> usize {
        (1..=self.depth())
            .rev()
            .find(|&depth| self.start(depth) <= pos && self.end(depth) >= pos)
            .unwrap_or(0)
    }

    /// The range of whole blocks around two positions, at the deepest level whose parent is accepted.
    /// As upstream, `accept` is ignored when `other` comes first.
    pub fn block_range(
        &self,
        other: &ResolvedPos,
        accept: Option<&dyn Fn(&Node) -> bool>,
    ) -> Option<NodeRange> {
        if other.pos() < self.pos() {
            return other.block_range(self, None);
        }
        let skip = self.parent().ty().inline_content() || self.pos() == other.pos();
        let depth = (0..self.depth() + usize::from(!skip))
            .rev()
            .find(|&depth| {
                other.pos() <= self.end(depth)
                    && accept.is_none_or(|accept| accept(self.node(depth)))
            })?;
        Some(NodeRange {
            from: self.clone(),
            to: other.clone(),
            depth,
        })
    }
}

impl fmt::Display for ResolvedPos {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for depth in 1..=self.depth() {
            let separator = if depth > 1 { "/" } else { "" };
            let name = &self.node(depth).ty().name;
            write!(f, "{separator}{name}_{}", self.index(depth - 1))?;
        }
        write!(f, ":{}", self.parent_offset())
    }
}

/// A flat range of siblings between two positions, at a depth that both share.
pub struct NodeRange {
    pub from: ResolvedPos,
    pub to: ResolvedPos,
    pub depth: usize,
}

impl NodeRange {
    pub fn start(&self) -> Result<usize> {
        self.from.before(self.depth + 1)
    }

    pub fn end(&self) -> Result<usize> {
        self.to.after(self.depth + 1)
    }

    pub fn parent(&self) -> &Node {
        self.from.node(self.depth)
    }

    pub fn start_index(&self) -> usize {
        self.from.index(self.depth)
    }

    pub fn end_index(&self) -> usize {
        self.to.index_after(self.depth)
    }
}
