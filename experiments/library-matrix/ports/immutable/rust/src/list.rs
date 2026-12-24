//! List.js of Immutable.js 5.2.1 for `i32` values: a 32-way trie of fixed depth plus a tail node
//! with the last one to 32 values. `origin` and `capacity` are the raw indices of the first value
//! and of the end, so shifting and unshifting move the origin.
//!
//! As in the map, a node that only one handle holds is a node of the current session, which edits
//! it in place, and an operation on a list starts from a second handle on its nodes.

use std::rc::Rc;

const SHIFT: i32 = 5;
const SIZE: i32 = 32;
const MASK: i32 = 31;
const MAX_LIST_SIZE: i32 = 1 << 30;

/// The value of a leaf slot outside the list's bounds, which nothing reads.
const HOLE: i32 = 0;

/// `VNode`: nodes on inner levels, values on level 0. A node may have fewer than 32 slots.
#[derive(Clone)]
enum VNode {
    Branch(Vec<Option<Rc<VNode>>>),
    Leaf(Vec<i32>),
}

/// `undefined` in a region without nodes.
type Link = Option<Rc<VNode>>;

impl VNode {
    fn len(&self) -> usize {
        match self {
            VNode::Branch(children) => children.len(),
            VNode::Leaf(values) => values.len(),
        }
    }

    fn child(&self, idx: usize) -> Option<&Rc<VNode>> {
        match self {
            VNode::Branch(children) => children.get(idx)?.as_ref(),
            VNode::Leaf(_) => None,
        }
    }
}

/// The slot of a raw index in a node at the level.
fn slot(index: i32, level: i32) -> usize {
    (index as u32 >> level & MASK as u32) as usize
}

fn tail_offset(size: i32) -> i32 {
    if size < SIZE {
        0
    } else {
        ((size - 1) as u32 >> SHIFT << SHIFT) as i32
    }
}

/// `editableVNode`: copies a shared node. This is `Rc::make_mut` for a type without weak handles;
/// Mires compiles the general one to raw memory writes.
fn editable(node: &mut Rc<VNode>) -> &mut VNode {
    if Rc::get_mut(node).is_none() {
        *node = Rc::new((**node).clone());
    }
    Rc::get_mut(node).expect("a new node has one handle")
}

/// `editableVNode` on an inner level.
fn editable_children(node: &mut Rc<VNode>) -> &mut Vec<Option<Rc<VNode>>> {
    match editable(node) {
        VNode::Branch(children) => children,
        VNode::Leaf(_) => unreachable!("a leaf on an inner level"),
    }
}

/// `editableVNode` on level 0.
fn editable_values(node: &mut Rc<VNode>) -> &mut Vec<i32> {
    match editable(node) {
        VNode::Leaf(values) => values,
        VNode::Branch(_) => unreachable!("a branch on level 0"),
    }
}

/// Writes one slot of a branch, which a region without nodes gets first.
fn set_child(link: &mut Link, idx: usize, child: Link) {
    let children =
        editable_children(link.get_or_insert_with(|| Rc::new(VNode::Branch(Vec::new()))));
    if idx >= children.len() {
        children.resize(idx + 1, None);
    }
    children[idx] = child;
}

fn set_value(link: &mut Link, idx: usize, value: i32) {
    let values = editable_values(link.get_or_insert_with(|| Rc::new(VNode::Leaf(Vec::new()))));
    if idx >= values.len() {
        values.resize(idx + 1, HOLE);
    }
    values[idx] = value;
}

/// Runs an edit on a child and reports whether it changed something. In a shared node the edit
/// starts from a second handle on the child, so it copies, and so does the node.
fn edit_child(node: &mut Rc<VNode>, idx: usize, edit: impl FnOnce(&mut Rc<VNode>) -> bool) -> bool {
    if let Some(VNode::Branch(children)) = Rc::get_mut(node) {
        return children[idx].as_mut().is_some_and(edit);
    }
    let Some(mut child) = node.child(idx).cloned() else {
        return false;
    };
    let edited = edit(&mut child);
    if edited {
        editable_children(node)[idx] = Some(child);
    }
    edited
}

/// Reports whether the node changed.
fn remove_before(node: &mut Rc<VNode>, level: i32, index: i32) -> bool {
    if index & ((1 << (level + SHIFT)) - 1) == 0 || node.len() == 0 {
        return false;
    }
    let origin_index = slot(index, level);
    if origin_index >= node.len() {
        *node = Rc::new(match &**node {
            VNode::Branch(_) => VNode::Branch(Vec::new()),
            VNode::Leaf(_) => VNode::Leaf(Vec::new()),
        });
        return true;
    }
    if level > 0 {
        let edited = edit_child(node, origin_index, |child| {
            remove_before(child, level - SHIFT, index)
        });
        if origin_index > 0 {
            editable_children(node)[..origin_index].fill(None);
        }
        edited || origin_index > 0
    } else {
        editable_values(node)[..origin_index].fill(HOLE);
        true
    }
}

/// Reports whether the node changed.
fn remove_after(node: &mut Rc<VNode>, level: i32, index: i32) -> bool {
    if index == 1 << (level + SHIFT) || node.len() == 0 {
        return false;
    }
    let size_index = slot(index - 1, level);
    if size_index >= node.len() {
        return false;
    }
    if level > 0 {
        let edited = edit_child(node, size_index, |child| {
            remove_after(child, level - SHIFT, index)
        });
        if !edited && size_index == node.len() - 1 {
            return false;
        }
        editable_children(node).truncate(size_index + 1);
    } else {
        editable_values(node).truncate(size_index + 1);
    }
    true
}

/// Reports whether the value is new.
fn update_vnode(link: &mut Link, level: i32, index: i32, value: i32) -> bool {
    let idx = slot(index, level);
    if level == 0 {
        if let Some(VNode::Leaf(values)) = link.as_deref() {
            if values.get(idx) == Some(&value) {
                return false;
            }
        }
        set_value(link, idx, value);
        return true;
    }
    if let Some(VNode::Branch(children)) = link.as_mut().and_then(Rc::get_mut) {
        if let Some(child) = children.get_mut(idx) {
            return update_vnode(child, level - SHIFT, index, value);
        }
    }
    let mut child = child_of(link, idx);
    let altered = update_vnode(&mut child, level - SHIFT, index, value);
    if altered {
        set_child(link, idx, child);
    }
    altered
}

fn child_of(link: &Link, idx: usize) -> Link {
    link.as_ref()?.child(idx).cloned()
}

/// Puts the old tail at its place in the trie.
fn merge_tail(link: &mut Link, level: i32, tail_offset: i32, tail: Rc<VNode>) {
    let idx = slot(tail_offset, level);
    if level == SHIFT {
        set_child(link, idx, Some(tail));
        return;
    }
    if let Some(VNode::Branch(children)) = link.as_mut().and_then(Rc::get_mut) {
        if let Some(child) = children.get_mut(idx) {
            merge_tail(child, level - SHIFT, tail_offset, tail);
            return;
        }
    }
    let mut child = child_of(link, idx);
    merge_tail(&mut child, level - SHIFT, tail_offset, tail);
    set_child(link, idx, child);
}

fn resolve_index(index: i32, size: i32) -> i32 {
    if index < 0 {
        (size + index).max(0)
    } else {
        index.min(size)
    }
}

/// Cloning makes a second handle on the same nodes.
#[derive(Clone)]
pub struct List {
    size: i32,
    origin: i32,
    capacity: i32,
    level: i32,
    root: Link,
    tail: Link,
}

impl List {
    pub fn new() -> Self {
        List {
            size: 0,
            origin: 0,
            capacity: 0,
            level: SHIFT,
            root: None,
            tail: None,
        }
    }

    pub fn len(&self) -> i32 {
        self.size
    }

    /// `wrapIndex`: a negative index counts from the end.
    fn wrap_index(&self, index: i32) -> i32 {
        if index < 0 {
            self.size + index
        } else {
            index
        }
    }

    pub fn get(&self, index: i32) -> Option<i32> {
        let index = self.wrap_index(index);
        if index < 0 || index >= self.size {
            return None;
        }
        let index = index + self.origin;
        match &**self.node_for(index)? {
            VNode::Leaf(values) => values.get(slot(index, 0)).copied(),
            VNode::Branch(_) => None,
        }
    }

    /// `listNodeFor`: the leaf that holds the raw index.
    fn node_for(&self, raw_index: i32) -> Option<&Rc<VNode>> {
        if raw_index >= tail_offset(self.capacity) {
            return self.tail.as_ref();
        }
        if raw_index >= 1 << (self.level + SHIFT) {
            return None;
        }
        let mut node = self.root.as_ref()?;
        let mut level = self.level;
        while level > 0 {
            node = node.child(slot(raw_index, level))?;
            level -= SHIFT;
        }
        Some(node)
    }

    /// Runs a session that may change its draft in place. This list does not change.
    pub fn with_mutations(&self, session: impl FnOnce(&mut Self)) -> Self {
        let mut draft = self.clone();
        session(&mut draft);
        draft
    }

    pub fn set(&self, index: i32, value: i32) -> Self {
        self.with_mutations(|draft| draft.assign(index, value))
    }

    pub fn push(&self, value: i32) -> Self {
        self.with_mutations(|draft| draft.append(value))
    }

    pub fn pop(&self) -> Self {
        self.with_mutations(|draft| draft.set_bounds(0, Some(-1)))
    }

    pub fn unshift(&self, value: i32) -> Self {
        self.with_mutations(|draft| {
            draft.set_bounds(-1, None);
            draft.assign(0, value);
        })
    }

    pub fn shift(&self) -> Self {
        self.with_mutations(|draft| draft.set_bounds(1, None))
    }

    pub fn slice(&self, begin: i32, end: i32) -> Self {
        let size = self.size;
        if (begin == 0 || begin <= -size) && end >= size {
            return self.clone();
        }
        let (begin, end) = (resolve_index(begin, size), resolve_index(end, size));
        self.with_mutations(|draft| draft.set_bounds(begin, Some(end)))
    }

    /// `push` on a draft.
    pub fn append(&mut self, value: i32) {
        let old_size = self.size;
        self.set_bounds(0, Some(old_size + 1));
        self.assign(old_size, value);
    }

    /// `set` on a draft.
    fn assign(&mut self, index: i32, value: i32) {
        let mut index = self.wrap_index(index);
        if index < 0 {
            self.set_bounds(index, None);
            index = 0;
        } else if index >= self.size {
            self.set_bounds(0, Some(index + 1));
        }
        index += self.origin;
        if index >= tail_offset(self.capacity) {
            update_vnode(&mut self.tail, 0, index, value);
        } else {
            update_vnode(&mut self.root, self.level, index, value);
        }
    }

    /// `setListBounds` on a draft: moves the start by `begin` and sets the end, relative to the old
    /// end when it is negative and unchanged when there is none.
    fn set_bounds(&mut self, begin: i32, end: Option<i32>) {
        let mut old_origin = self.origin;
        let mut old_capacity = self.capacity;
        let mut new_origin = old_origin + begin;
        let mut new_capacity = match end {
            None => old_capacity,
            Some(end) if end < 0 => old_capacity + end,
            Some(end) => old_origin + end,
        };
        // `validateListBoundsRequest`: keep the bounds in the trie's 32-bit range.
        assert!(
            new_capacity <= MAX_LIST_SIZE
                && new_origin >= -MAX_LIST_SIZE
                && new_capacity - new_origin <= MAX_LIST_SIZE,
            "Invalid List size: a List cannot hold more than 1073741824 (2 ** 30) values."
        );
        if new_origin == old_origin && new_capacity == old_capacity {
            return;
        }

        // If it's going to end after it starts, it's empty.
        if new_origin >= new_capacity {
            *self = List::new();
            return;
        }

        let mut new_level = self.level;
        let mut new_root = self.root.take();

        // A new origin below zero needs a higher root, which shifts every raw index.
        let mut offset_shift = 0;
        while new_origin + offset_shift < 0 {
            let root = new_root.filter(|root| root.len() > 0);
            let children = if root.is_some() {
                vec![None, root]
            } else {
                Vec::new()
            };
            new_root = Some(Rc::new(VNode::Branch(children)));
            new_level += SHIFT;
            offset_shift += 1 << new_level;
        }
        new_origin += offset_shift;
        old_origin += offset_shift;
        new_capacity += offset_shift;
        old_capacity += offset_shift;

        let old_tail_offset = tail_offset(old_capacity);
        let new_tail_offset = tail_offset(new_capacity);

        // A new size might need a higher root. From 2 ** 31 on, a level holds every size.
        while new_level + SHIFT < 31 && new_tail_offset >= 1 << (new_level + SHIFT) {
            let root = new_root.filter(|root| root.len() > 0);
            let children = if root.is_some() {
                vec![root]
            } else {
                Vec::new()
            };
            new_root = Some(Rc::new(VNode::Branch(children)));
            new_level += SHIFT;
        }

        // Locate or create the new tail, and merge the old one into the trie.
        let mut new_tail = self.tail.take();
        if new_tail_offset < old_tail_offset {
            new_tail = leaf_at(&new_root, new_level, new_capacity - 1);
        } else if new_tail_offset > old_tail_offset {
            if let Some(tail) = new_tail.filter(|tail| new_origin < old_capacity && tail.len() > 0)
            {
                merge_tail(&mut new_root, new_level, old_tail_offset, tail);
            }
            new_tail = Some(Rc::new(VNode::Leaf(Vec::new())));
        }

        // If the size has been reduced, the tail may need a trim.
        if let Some(tail) = new_tail.as_mut().filter(|_| new_capacity < old_capacity) {
            remove_after(tail, 0, new_capacity);
        }

        if new_origin >= new_tail_offset {
            // The new origin is within the tail: no root is needed.
            new_origin -= new_tail_offset;
            new_capacity -= new_tail_offset;
            new_level = SHIFT;
            new_root = None;
            if let Some(tail) = &mut new_tail {
                remove_before(tail, 0, new_origin);
            }
        } else if new_origin > old_origin || new_tail_offset < old_tail_offset {
            // The root has been trimmed: find the top node of what is left.
            offset_shift = 0;
            while new_root.is_some() {
                let begin_index = slot(new_origin, new_level);
                if begin_index != (new_tail_offset as u32 >> new_level) as usize {
                    break;
                }
                offset_shift += (begin_index as i32) << new_level;
                new_level -= SHIFT;
                new_root = child_of(&new_root, begin_index);
            }

            // Trim the new sides of the new root.
            if let Some(root) = &mut new_root {
                if new_origin > old_origin {
                    remove_before(root, new_level, new_origin - offset_shift);
                }
                if new_tail_offset < old_tail_offset {
                    remove_after(root, new_level, new_tail_offset - offset_shift);
                }
            }
            new_origin -= offset_shift;
            new_capacity -= offset_shift;
        }

        *self = List {
            size: new_capacity - new_origin,
            origin: new_origin,
            capacity: new_capacity,
            level: new_level,
            root: new_root,
            tail: new_tail,
        };
    }

    /// `iterateList`
    pub fn iter(&self) -> Iter<'_> {
        self.iterate_node(self.root.as_deref(), self.level, 0)
    }

    fn iterate_node<'a>(&'a self, node: Option<&'a VNode>, level: i32, offset: i32) -> Iter<'a> {
        let from = (self.origin - offset).max(0) >> level;
        if level > 0 {
            let to = (((self.capacity - offset) >> level) + 1).min(SIZE);
            return Iter::Branch {
                list: self,
                node,
                level,
                offset,
                from,
                to,
                values: None,
            };
        }
        let to = (self.capacity - offset).min(SIZE);
        let in_tail = offset == tail_offset(self.capacity);
        let values = match if in_tail { self.tail.as_deref() } else { node } {
            Some(VNode::Leaf(values)) => &values[from as usize..to as usize],
            _ => &[],
        };
        Iter::Leaf(values.iter())
    }
}

/// `listNodeFor` in a trie whose raw indices were shifted with its root.
fn leaf_at(root: &Link, level: i32, raw_index: i32) -> Link {
    let mut node = root.as_ref()?;
    let mut level = level;
    while level > 0 {
        node = node.child(slot(raw_index, level))?;
        level -= SHIFT;
    }
    Some(Rc::clone(node))
}

/// The state of the iteration at one node.
pub enum Iter<'a> {
    Leaf(std::slice::Iter<'a, i32>),
    Branch {
        list: &'a List,
        node: Option<&'a VNode>,
        level: i32,
        offset: i32,
        from: i32,
        to: i32,
        values: Option<Box<Iter<'a>>>,
    },
}

impl Iterator for Iter<'_> {
    type Item = i32;

    fn next(&mut self) -> Option<i32> {
        match self {
            Iter::Leaf(values) => values.next().copied(),
            Iter::Branch {
                list,
                node,
                level,
                offset,
                from,
                to,
                values,
            } => loop {
                if let Some(value) = values.as_mut().and_then(|values| values.next()) {
                    return Some(value);
                }
                if from == to {
                    return None;
                }
                let idx = *from;
                *from += 1;
                let child = node
                    .and_then(|node| node.child(idx as usize))
                    .map(|child| &**child);
                let offset = *offset + (idx << *level);
                *values = Some(Box::new(list.iterate_node(child, *level - SHIFT, offset)));
            },
        }
    }
}
