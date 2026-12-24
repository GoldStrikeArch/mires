//! rbush 4.0.1. Nodes live in an arena and name their children by index, so that an insertion or
//! removal path is a plain list of node ids, as it is a list of node references in the original.

use alloc::rc::Rc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::mem;

use crate::quickselect::multi_select;

#[derive(Clone, Copy)]
pub struct BBox {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

pub struct Item {
    pub bbox: BBox,
    pub id: i32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct NodeId(usize);

/// The children of a leaf are items, those of an inner node are nodes.
pub enum Children {
    Items(Vec<Rc<Item>>),
    Nodes(Vec<NodeId>),
}

pub struct Node {
    pub bbox: BBox,
    pub height: usize,
    pub children: Children,
}

pub struct RBush {
    max_entries: usize,
    min_entries: usize,
    nodes: Vec<Node>,
    /// The slots of `nodes` that removed nodes left behind.
    free: Vec<NodeId>,
    root: NodeId,
}

impl BBox {
    const EMPTY: Self = Self {
        min_x: f64::INFINITY,
        min_y: f64::INFINITY,
        max_x: f64::NEG_INFINITY,
        max_y: f64::NEG_INFINITY,
    };

    fn extend(&mut self, b: &BBox) {
        self.min_x = min(self.min_x, b.min_x);
        self.min_y = min(self.min_y, b.min_y);
        self.max_x = max(self.max_x, b.max_x);
        self.max_y = max(self.max_y, b.max_y);
    }

    fn area(&self) -> f64 {
        (self.max_x - self.min_x) * (self.max_y - self.min_y)
    }

    fn margin(&self) -> f64 {
        (self.max_x - self.min_x) + (self.max_y - self.min_y)
    }

    fn enlarged_area(&self, b: &BBox) -> f64 {
        (max(b.max_x, self.max_x) - min(b.min_x, self.min_x))
            * (max(b.max_y, self.max_y) - min(b.min_y, self.min_y))
    }

    fn intersection_area(&self, b: &BBox) -> f64 {
        let min_x = max(self.min_x, b.min_x);
        let min_y = max(self.min_y, b.min_y);
        let max_x = min(self.max_x, b.max_x);
        let max_y = min(self.max_y, b.max_y);
        max(0.0, max_x - min_x) * max(0.0, max_y - min_y)
    }

    fn contains(&self, b: &BBox) -> bool {
        self.min_x <= b.min_x
            && self.min_y <= b.min_y
            && b.max_x <= self.max_x
            && b.max_y <= self.max_y
    }

    fn intersects(&self, b: &BBox) -> bool {
        b.min_x <= self.max_x
            && b.min_y <= self.max_y
            && b.max_x >= self.min_x
            && b.max_y >= self.min_y
    }
}

// Coordinates are never NaN, for which `f64::min` and `f64::max` have a rule of their own.
fn min(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

fn max(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

fn compare_min_x(a: &BBox, b: &BBox) -> f64 {
    a.min_x - b.min_x
}

fn compare_min_y(a: &BBox, b: &BBox) -> f64 {
    a.min_y - b.min_y
}

/// The ordering that a JS comparator's result stands for.
fn ordering(difference: f64) -> Ordering {
    difference.partial_cmp(&0.0).unwrap_or(Ordering::Equal)
}

impl Children {
    fn len(&self) -> usize {
        match self {
            Self::Items(items) => items.len(),
            Self::Nodes(ids) => ids.len(),
        }
    }

    fn bbox<'a>(&'a self, nodes: &'a [Node], index: usize) -> &'a BBox {
        match self {
            Self::Items(items) => &items[index].bbox,
            Self::Nodes(ids) => &nodes[ids[index].0].bbox,
        }
    }

    /// Min bounding rectangle of the children from `k` to `p - 1`.
    fn dist_bbox(&self, nodes: &[Node], k: usize, p: usize) -> BBox {
        let mut dest = BBox::EMPTY;
        match self {
            Self::Items(items) => {
                for item in &items[k..p] {
                    dest.extend(&item.bbox);
                }
            }
            Self::Nodes(ids) => {
                for id in &ids[k..p] {
                    dest.extend(&nodes[id.0].bbox);
                }
            }
        }
        dest
    }

    fn sort_by(&mut self, nodes: &[Node], compare: impl Fn(&BBox, &BBox) -> f64) {
        match self {
            Self::Items(items) => items.sort_by(|a, b| ordering(compare(&a.bbox, &b.bbox))),
            Self::Nodes(ids) => {
                ids.sort_by(|a, b| ordering(compare(&nodes[a.0].bbox, &nodes[b.0].bbox)));
            }
        }
    }

    /// Sorts the children by the best axis for a split.
    fn choose_split_axis(&mut self, nodes: &[Node], m: usize) {
        let x_margin = self.all_dist_margin(nodes, m, compare_min_x);
        let y_margin = self.all_dist_margin(nodes, m, compare_min_y);

        // if total distributions margin value is minimal for x, sort by min_x,
        // otherwise it's already sorted by min_y
        if x_margin < y_margin {
            self.sort_by(nodes, compare_min_x);
        }
    }

    /// Total margin of all possible split distributions where each node is at least `m` full.
    fn all_dist_margin(
        &mut self,
        nodes: &[Node],
        m: usize,
        compare: impl Fn(&BBox, &BBox) -> f64,
    ) -> f64 {
        self.sort_by(nodes, compare);

        let count = self.len();
        let mut left_bbox = self.dist_bbox(nodes, 0, m);
        let mut right_bbox = self.dist_bbox(nodes, count - m, count);
        let mut margin = left_bbox.margin() + right_bbox.margin();

        for i in m..count - m {
            left_bbox.extend(self.bbox(nodes, i));
            margin += left_bbox.margin();
        }

        for i in (m..count - m).rev() {
            right_bbox.extend(self.bbox(nodes, i));
            margin += right_bbox.margin();
        }

        margin
    }

    fn choose_split_index(&self, nodes: &[Node], m: usize) -> usize {
        let count = self.len();
        let mut index = None;
        let mut min_overlap = f64::INFINITY;
        let mut min_area = f64::INFINITY;

        for i in m..=count - m {
            let bbox1 = self.dist_bbox(nodes, 0, i);
            let bbox2 = self.dist_bbox(nodes, i, count);

            let overlap = bbox1.intersection_area(&bbox2);
            let area = bbox1.area() + bbox2.area();

            if overlap < min_overlap {
                // choose distribution with minimum overlap
                min_overlap = overlap;
                index = Some(i);
                min_area = min(area, min_area);
            } else if overlap == min_overlap && area < min_area {
                // otherwise choose distribution with minimum area
                min_area = area;
                index = Some(i);
            }
        }

        index.unwrap_or(count - m)
    }

    fn split_off(&mut self, at: usize) -> Self {
        match self {
            Self::Items(items) => Self::Items(items.split_off(at)),
            Self::Nodes(ids) => Self::Nodes(ids.split_off(at)),
        }
    }
}

impl Node {
    /// A node without its bounding box, which the caller has yet to calculate.
    fn new(children: Children, height: usize) -> Self {
        Self {
            bbox: BBox::EMPTY,
            height,
            children,
        }
    }

    fn empty_leaf() -> Self {
        Self::new(Children::Items(Vec::new()), 1)
    }
}

impl RBush {
    pub fn new(max_entries: usize) -> Self {
        // max entries in a node is 9 by default; min node fill is 40% for best performance
        let max_entries = max_entries.max(4);
        Self {
            max_entries,
            min_entries: ((max_entries as f64 * 0.4).ceil() as usize).max(2),
            nodes: vec![Node::empty_leaf()],
            free: Vec::new(),
            root: NodeId(0),
        }
    }

    pub fn root(&self) -> &Node {
        self.node(self.root)
    }

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0]
    }

    /// Stores a node and calculates its bounding box.
    fn add(&mut self, node: Node) -> NodeId {
        let id = match self.free.pop() {
            Some(id) => {
                self.nodes[id.0] = node;
                id
            }
            None => {
                self.nodes.push(node);
                NodeId(self.nodes.len() - 1)
            }
        };
        self.calc_bbox(id);
        id
    }

    /// Calculates a node's bbox from bboxes of its children.
    fn calc_bbox(&mut self, id: NodeId) {
        let children = &self.nodes[id.0].children;
        let bbox = children.dist_bbox(&self.nodes, 0, children.len());
        self.nodes[id.0].bbox = bbox;
    }

    /// The children of an inner node.
    fn child_ids(&self, id: NodeId) -> &[NodeId] {
        match &self.nodes[id.0].children {
            Children::Nodes(ids) => ids,
            Children::Items(_) => unreachable!("a leaf has no child nodes"),
        }
    }

    fn child_ids_mut(&mut self, id: NodeId) -> &mut Vec<NodeId> {
        match &mut self.nodes[id.0].children {
            Children::Nodes(ids) => ids,
            Children::Items(_) => unreachable!("a leaf has no child nodes"),
        }
    }

    pub fn all(&self) -> Vec<&Item> {
        let mut result = Vec::new();
        self.collect(self.root, &mut result);
        result
    }

    /// Appends all items under a node to `result`.
    fn collect<'a>(&'a self, id: NodeId, result: &mut Vec<&'a Item>) {
        let mut nodes_to_search = vec![id];
        while let Some(id) = nodes_to_search.pop() {
            match &self.nodes[id.0].children {
                Children::Items(items) => result.extend(items.iter().map(|item| &**item)),
                Children::Nodes(ids) => nodes_to_search.extend_from_slice(ids),
            }
        }
    }

    pub fn search(&self, bbox: &BBox) -> Vec<&Item> {
        let mut result = Vec::new();

        if !bbox.intersects(&self.root().bbox) {
            return result;
        }

        let mut nodes_to_search = vec![self.root];
        while let Some(id) = nodes_to_search.pop() {
            match &self.nodes[id.0].children {
                Children::Items(items) => {
                    for item in items {
                        if bbox.intersects(&item.bbox) {
                            result.push(&**item);
                        }
                    }
                }
                Children::Nodes(ids) => {
                    for &child in ids {
                        let child_bbox = &self.nodes[child.0].bbox;
                        if bbox.intersects(child_bbox) {
                            if bbox.contains(child_bbox) {
                                self.collect(child, &mut result);
                            } else {
                                nodes_to_search.push(child);
                            }
                        }
                    }
                }
            }
        }

        result
    }

    pub fn collides(&self, bbox: &BBox) -> bool {
        if !bbox.intersects(&self.root().bbox) {
            return false;
        }

        let mut nodes_to_search = vec![self.root];
        while let Some(id) = nodes_to_search.pop() {
            match &self.nodes[id.0].children {
                Children::Items(items) => {
                    for item in items {
                        if bbox.intersects(&item.bbox) {
                            return true;
                        }
                    }
                }
                Children::Nodes(ids) => {
                    for &child in ids {
                        let child_bbox = &self.nodes[child.0].bbox;
                        if bbox.intersects(child_bbox) {
                            if bbox.contains(child_bbox) {
                                return true;
                            }
                            nodes_to_search.push(child);
                        }
                    }
                }
            }
        }

        false
    }

    pub fn load(&mut self, data: &[Rc<Item>]) {
        if data.is_empty() {
            return;
        }

        if data.len() < self.min_entries {
            for item in data {
                self.insert(Rc::clone(item));
            }
            return;
        }

        // recursively build the tree with the given data from scratch using OMT algorithm
        let mut items = data.to_vec();
        let right = items.len() - 1;
        let node = self.build(&mut items, 0, right, None);

        let root = self.root;
        let root_height = self.root().height;
        let node_height = self.nodes[node.0].height;
        if self.root().children.len() == 0 {
            // save as is if tree is empty
            self.free.push(root);
            self.root = node;
        } else if root_height == node_height {
            // split root if trees have the same height
            self.split_root(root, node);
        } else if root_height < node_height {
            // swap trees if inserted one is bigger
            self.root = node;
            self.insert_node(root, node_height - root_height - 1);
        } else {
            // insert the small tree into the large tree at appropriate level
            self.insert_node(node, root_height - node_height - 1);
        }
    }

    pub fn insert(&mut self, item: Rc<Item>) {
        let bbox = item.bbox;
        let level = self.root().height - 1;

        // find the best node for accommodating the item, saving all nodes along the path too
        let (node, insert_path) = self.choose_subtree(&bbox, level);

        // put the item into the node
        match &mut self.nodes[node.0].children {
            Children::Items(items) => items.push(item),
            Children::Nodes(_) => unreachable!("an inner node holds no items"),
        }
        self.settle(&bbox, &insert_path, node);
    }

    fn insert_node(&mut self, inserted: NodeId, level: usize) {
        let bbox = self.nodes[inserted.0].bbox;
        let (node, insert_path) = self.choose_subtree(&bbox, level);
        self.child_ids_mut(node).push(inserted);
        self.settle(&bbox, &insert_path, node);
    }

    /// Finishes an insertion into `node`, the last one of the path.
    fn settle(&mut self, bbox: &BBox, insert_path: &[NodeId], node: NodeId) {
        self.nodes[node.0].bbox.extend(bbox);

        // split on node overflow; propagate upwards if necessary
        let mut unsplit = insert_path.len();
        while let Some(level) = unsplit.checked_sub(1) {
            if self.nodes[insert_path[level].0].children.len() <= self.max_entries {
                break;
            }
            self.split(insert_path, level);
            unsplit = level;
        }

        // adjust bboxes along the insertion path
        for id in insert_path[..unsplit].iter().rev() {
            self.nodes[id.0].bbox.extend(bbox);
        }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free.clear();
        self.root = self.add(Node::empty_leaf());
    }

    /// Removes an item, found by identity.
    pub fn remove(&mut self, item: &Rc<Item>) {
        let mut node = self.root;
        let mut path: Vec<NodeId> = Vec::new();
        let mut indexes = Vec::new();
        let mut i = 0;
        let mut going_up = false;

        // depth-first iterative tree traversal
        loop {
            let current = &mut self.nodes[node.0];
            match &mut current.children {
                Children::Items(items) => {
                    // check current node
                    if let Some(index) = items.iter().position(|other| Rc::ptr_eq(other, item)) {
                        // item found, remove the item and condense tree upwards
                        items.remove(index);
                        path.push(node);
                        self.condense(&path);
                        return;
                    }
                }
                Children::Nodes(ids) => {
                    if !going_up && current.bbox.contains(&item.bbox) {
                        // go down
                        path.push(node);
                        indexes.push(i);
                        i = 0;
                        node = ids[0];
                        continue;
                    }
                }
            }

            // the last node of the path is the parent
            let Some(&parent) = path.last() else {
                return; // nothing found
            };
            i += 1;
            if let Some(&sibling) = self.child_ids(parent).get(i) {
                // go right
                node = sibling;
                going_up = false;
            } else {
                // go up
                node = parent;
                path.pop();
                i = indexes.pop().unwrap_or(0);
                going_up = true;
            }
        }
    }

    /// Builds a subtree of `items[left..=right]`. The root call leaves the height open.
    fn build(
        &mut self,
        items: &mut [Rc<Item>],
        left: usize,
        right: usize,
        height: Option<usize>,
    ) -> NodeId {
        let n = right - left + 1;

        if n <= self.max_entries {
            // reached leaf level; return leaf
            return self.add(Node::new(Children::Items(items[left..=right].to_vec()), 1));
        }

        let count = n as f64;
        let mut m = self.max_entries as f64;
        let height = match height {
            Some(height) if height != 0 => height,
            _ => {
                // target height of the bulk-loaded tree
                let height = (count.ln() / m.ln()).ceil();

                // target number of root entries to maximize storage utilization
                m = (count / m.powf(height - 1.0)).ceil();
                height as usize
            }
        };

        // split the items into M mostly square tiles

        let n2 = (count / m).ceil() as usize;
        let n1 = n2 * m.sqrt().ceil() as usize;
        let mut children = Vec::new();

        multi_select(items, left, right, n1, |a, b| {
            compare_min_x(&a.bbox, &b.bbox)
        });

        for i in (left..=right).step_by(n1) {
            let right2 = (i + n1 - 1).min(right);

            multi_select(items, i, right2, n2, |a, b| compare_min_y(&a.bbox, &b.bbox));

            for j in (i..=right2).step_by(n2) {
                let right3 = (j + n2 - 1).min(right2);

                // pack each entry recursively
                children.push(self.build(items, j, right3, Some(height - 1)));
            }
        }

        self.add(Node::new(Children::Nodes(children), height))
    }

    /// Descends to `level` (or a leaf); returns the node there and all nodes along the path, that
    /// one included.
    fn choose_subtree(&self, bbox: &BBox, level: usize) -> (NodeId, Vec<NodeId>) {
        let mut node = self.root;
        let mut path = Vec::new();
        loop {
            path.push(node);

            let ids = match &self.nodes[node.0].children {
                Children::Nodes(ids) if path.len() - 1 != level => ids,
                _ => return (node, path),
            };

            let mut min_area = f64::INFINITY;
            let mut min_enlargement = f64::INFINITY;
            let mut target_node = ids[0];

            for &id in ids {
                let child = &self.nodes[id.0].bbox;
                let area = child.area();
                let enlargement = bbox.enlarged_area(child) - area;

                if enlargement < min_enlargement {
                    // choose entry with the least area enlargement
                    min_enlargement = enlargement;
                    min_area = min(area, min_area);
                    target_node = id;
                } else if enlargement == min_enlargement && area < min_area {
                    // otherwise choose one with the smallest area
                    min_area = area;
                    target_node = id;
                }
            }

            node = target_node;
        }
    }

    /// Splits an overflowed node into two.
    fn split(&mut self, insert_path: &[NodeId], level: usize) {
        let id = insert_path[level];
        let m = self.min_entries;

        // The children are taken out while their order depends on the other nodes of the arena.
        let node = &mut self.nodes[id.0];
        let height = node.height;
        let mut children = mem::replace(&mut node.children, Children::Items(Vec::new()));
        children.choose_split_axis(&self.nodes, m);
        let split_index = children.choose_split_index(&self.nodes, m);
        let tail = children.split_off(split_index);
        self.nodes[id.0].children = children;

        self.calc_bbox(id);
        let new_node = self.add(Node::new(tail, height));

        if level > 0 {
            self.child_ids_mut(insert_path[level - 1]).push(new_node);
        } else {
            self.split_root(id, new_node);
        }
    }

    fn split_root(&mut self, node: NodeId, new_node: NodeId) {
        // split root node
        let height = self.nodes[node.0].height + 1;
        self.root = self.add(Node::new(Children::Nodes(vec![node, new_node]), height));
    }

    /// Goes through the path, removing empty nodes and updating bboxes.
    fn condense(&mut self, path: &[NodeId]) {
        for (i, &id) in path.iter().enumerate().rev() {
            if self.nodes[id.0].children.len() != 0 {
                self.calc_bbox(id);
            } else if i > 0 {
                let siblings = self.child_ids_mut(path[i - 1]);
                if let Some(index) = siblings.iter().position(|&sibling| sibling == id) {
                    siblings.remove(index);
                }
                self.free.push(id);
            } else {
                self.clear();
            }
        }
    }
}
