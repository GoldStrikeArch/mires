use std::fmt;
use std::rc::Rc;

use super::{Error, Json, Node, Result, Schema};

/// The persistent list of a node's children. Clones share it.
#[derive(Clone, Default)]
pub struct Fragment {
    // Not `Rc<[Node]>`: children are collected in a `Vec`, which would have to be copied once more.
    nodes: Rc<Vec<Node>>,
    size: usize,
}

/// A child's index and the offset it starts at.
#[derive(Clone, Copy)]
pub struct ChildPosition {
    pub index: usize,
    pub offset: usize,
}

/// Called with a node, its position and its parent; `false` skips the node's children.
pub type Visitor<'a> = dyn FnMut(&Node, usize, Option<&Node>) -> bool + 'a;

impl Fragment {
    pub fn new(nodes: Vec<Node>) -> Self {
        let size = nodes.iter().map(Node::node_size).sum();
        Fragment::with_size(nodes, size)
    }

    fn with_size(nodes: Vec<Node>, size: usize) -> Self {
        Fragment {
            nodes: Rc::new(nodes),
            size,
        }
    }

    pub fn from_node(node: Node) -> Self {
        Fragment::new(vec![node])
    }

    /// Joins adjacent text nodes with the same marks.
    pub fn from_nodes(nodes: Vec<Node>) -> Self {
        let size = nodes.iter().map(Node::node_size).sum();
        let joins = |pair: &[Node]| pair[1].is_text() && pair[0].same_markup(&pair[1]);
        if !nodes.windows(2).any(joins) {
            return Fragment::with_size(nodes, size);
        }
        let mut joined: Vec<Node> = Vec::with_capacity(nodes.len());
        for node in nodes {
            match joined.last_mut().and_then(|last| last.join_text(&node)) {
                Some(text) => *joined.last_mut().expect("it was joined") = text,
                None => joined.push(node),
            }
        }
        Fragment::with_size(joined, size)
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn child_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn first_child(&self) -> Option<&Node> {
        self.nodes.first()
    }

    pub fn last_child(&self) -> Option<&Node> {
        self.nodes.last()
    }

    pub fn ptr_eq(&self, other: &Fragment) -> bool {
        Rc::ptr_eq(&self.nodes, &other.nodes)
    }

    pub fn nodes_between(
        &self,
        from: usize,
        to: usize,
        node_start: usize,
        parent: Option<&Node>,
        visit: &mut Visitor<'_>,
    ) {
        let mut pos = 0;
        for child in self.nodes.iter() {
            if pos >= to {
                break;
            }
            let end = pos + child.node_size();
            if end > from && visit(child, node_start + pos, parent) && child.content().size > 0 {
                let start = pos + 1;
                child.content().nodes_between(
                    from.saturating_sub(start),
                    child.content().size.min(to - start),
                    node_start + start,
                    Some(child),
                    visit,
                );
            }
            pos = end;
        }
    }

    pub fn text_between(&self, from: usize, to: usize, separator: &str, leaf_text: &str) -> String {
        let mut text = String::new();
        let mut first = true;
        self.nodes_between(from, to, 0, None, &mut |node, pos, _| {
            let cut;
            let node_text = if let Some(text) = node.text() {
                cut = text.cut(from.saturating_sub(pos), text.len().min(to - pos));
                cut.as_str()
            } else if node.is_leaf() {
                leaf_text
            } else {
                ""
            };
            let starts_block =
                node.ty().is_textblock() || (node.is_leaf() && !node_text.is_empty());
            if node.ty().is_block() && starts_block && !separator.is_empty() {
                if !first {
                    text.push_str(separator);
                }
                first = false;
            }
            text.push_str(node_text);
            true
        });
        text
    }

    pub fn append(&self, other: &Fragment) -> Fragment {
        if other.size == 0 {
            return self.clone();
        }
        if self.size == 0 {
            return other.clone();
        }
        let mut nodes = Vec::with_capacity(self.nodes.len() + other.nodes.len());
        nodes.extend_from_slice(&self.nodes);
        let mut rest = other.nodes();
        let joined = nodes.last().and_then(|last| last.join_text(&rest[0]));
        if let (Some(joined), Some(last)) = (joined, nodes.last_mut()) {
            *last = joined;
            rest = &rest[1..];
        }
        nodes.extend_from_slice(rest);
        Fragment::with_size(nodes, self.size + other.size)
    }

    pub fn cut(&self, from: usize, to: usize) -> Fragment {
        if from == 0 && to == self.size {
            return self.clone();
        }
        let mut result = Vec::new();
        let mut size = 0;
        let mut pos = 0;
        for child in self.nodes.iter() {
            if pos >= to || to <= from {
                break;
            }
            let end = pos + child.node_size();
            if end > from {
                let child = if pos >= from && end <= to {
                    child.clone()
                } else if let Some(text) = child.text() {
                    child.cut(from.saturating_sub(pos), text.len().min(to - pos))
                } else {
                    let inner_end = child.content().size.min((to - pos).saturating_sub(1));
                    child.cut(from.saturating_sub(pos + 1), inner_end)
                };
                size += child.node_size();
                result.push(child);
            }
            pos = end;
        }
        Fragment::with_size(result, size)
    }

    pub fn cut_by_index(&self, from: usize, to: usize) -> Fragment {
        if from == to {
            Fragment::default()
        } else if from == 0 && to == self.nodes.len() {
            self.clone()
        } else {
            Fragment::new(self.nodes[from..to].to_vec())
        }
    }

    pub fn replace_child(&self, index: usize, node: Node) -> Fragment {
        let current = &self.nodes[index];
        if current.ptr_eq(&node) {
            return self.clone();
        }
        let size = self.size + node.node_size() - current.node_size();
        let mut nodes = (*self.nodes).clone();
        nodes[index] = node;
        Fragment::with_size(nodes, size)
    }

    /// The child at or after `pos`, and where it starts.
    pub fn find_index(&self, pos: usize) -> Result<ChildPosition> {
        if pos == 0 {
            return Ok(ChildPosition {
                index: 0,
                offset: 0,
            });
        }
        if pos == self.size {
            let index = self.nodes.len();
            return Ok(ChildPosition { index, offset: pos });
        }
        let mut offset = 0;
        if pos < self.size {
            for (index, child) in self.nodes.iter().enumerate() {
                let end = offset + child.node_size();
                if end == pos {
                    return Ok(ChildPosition {
                        index: index + 1,
                        offset: end,
                    });
                }
                if end > pos {
                    return Ok(ChildPosition { index, offset });
                }
                offset = end;
            }
        }
        Err(Error::range(format!(
            "Position {pos} outside of fragment ({self})"
        )))
    }

    pub fn to_json(&self) -> Json {
        if self.nodes.is_empty() {
            Json::Null
        } else {
            Json::Array(self.nodes.iter().map(Node::to_json).collect())
        }
    }

    pub fn from_json(schema: &Rc<Schema>, value: Option<&Json>) -> Result<Fragment> {
        match value {
            None | Some(Json::Null) => Ok(Fragment::default()),
            Some(Json::Array(items)) => {
                let nodes = items.iter().map(|item| Node::from_json(schema, item));
                Ok(Fragment::from_nodes(nodes.collect::<Result<_>>()?))
            }
            Some(_) => Err(Error::range("Invalid input for Fragment.fromJSON")),
        }
    }

    /// Writes the children without the brackets around them.
    pub fn fmt_nodes(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, node) in self.nodes.iter().enumerate() {
            if index > 0 {
                f.write_str(", ")?;
            }
            fmt::Display::fmt(node, f)?;
        }
        Ok(())
    }
}

impl PartialEq for Fragment {
    fn eq(&self, other: &Self) -> bool {
        self.nodes == other.nodes
    }
}

impl fmt::Display for Fragment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<")?;
        self.fmt_nodes(f)?;
        f.write_str(">")
    }
}
