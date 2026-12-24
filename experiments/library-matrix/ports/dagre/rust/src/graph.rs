//! Graph of `@dagrejs/graphlib` 4: a directed or undirected (multi)graph keyed by string ids.

use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use std::collections::{HashMap, HashSet};

use crate::ordered_map::OrderedMap;

pub struct Edge {
    pub v: String,
    pub w: String,
    pub name: Option<String>,
}

/// The name under which `children` lists the nodes without a parent.
pub const ROOT: &str = "\u{0}";
const DELIMITER: &str = "\u{1}";
const DEFAULT_EDGE_NAME: &str = "\u{0}";

#[derive(Default)]
pub struct GraphOptions {
    pub undirected: bool,
    pub multigraph: bool,
    pub compound: bool,
}

/// A graph with a label of type `G`, node labels `N` and edge labels `E`.
///
/// The methods that list nodes or edges return a new vector, as in the original, of references into
/// the graph. A caller that changes the structure while it goes through a list takes owned ids or
/// edges ([`owned`], [`Graph::owned_edges`]).
pub struct Graph<'a, G, N, E> {
    pub label: G,
    pub options: GraphOptions,
    /// Gives the label of a node that is created without one.
    defaults: Option<&'a OrderedMap<String, N>>,
    node_labels: OrderedMap<String, N>,
    ins: HashMap<String, OrderedMap<String, Rc<Edge>>>,
    outs: HashMap<String, OrderedMap<String, Rc<Edge>>>,
    preds: HashMap<String, OrderedMap<String, i32>>,
    sucs: HashMap<String, OrderedMap<String, i32>>,
    edge_objs: OrderedMap<String, Rc<Edge>>,
    edge_labels: HashMap<String, E>,
    parents: HashMap<String, String>,
    child_sets: HashMap<String, OrderedMap<String, ()>>,
    node_count: usize,
    edge_count: usize,
}

pub fn owned(ids: Vec<&str>) -> Vec<String> {
    ids.into_iter().map(str::to_string).collect()
}

fn increment(counts: &mut OrderedMap<String, i32>, key: &str) {
    if let Some(count) = counts.get_mut(key) {
        *count += 1;
    } else {
        counts.insert(key.to_string(), 1);
    }
}

fn decrement(counts: &mut OrderedMap<String, i32>, key: &str) {
    let Some(count) = counts.get_mut(key) else {
        return;
    };
    *count -= 1;
    if *count == 0 {
        counts.remove(key);
    }
}

impl<'a, G, N: Clone + Default, E> Graph<'a, G, N, E> {
    pub fn new(label: G, options: GraphOptions) -> Self {
        let mut child_sets = HashMap::new();
        if options.compound {
            child_sets.insert(ROOT.to_string(), OrderedMap::new());
        }
        Self {
            label,
            options,
            defaults: None,
            node_labels: OrderedMap::new(),
            ins: HashMap::new(),
            outs: HashMap::new(),
            preds: HashMap::new(),
            sucs: HashMap::new(),
            edge_objs: OrderedMap::new(),
            edge_labels: HashMap::new(),
            parents: HashMap::new(),
            child_sets,
            node_count: 0,
            edge_count: 0,
        }
    }

    /// Takes the label of a node that is created without one from another graph.
    pub fn with_defaults<H, F>(mut self, other: &'a Graph<'_, H, N, F>) -> Self {
        self.defaults = Some(&other.node_labels);
        self
    }

    pub fn node_count(&self) -> usize {
        self.node_count
    }

    pub fn edge_count(&self) -> usize {
        self.edge_count
    }

    // --- nodes

    pub fn nodes(&self) -> Vec<&str> {
        self.node_labels.keys()
    }

    pub fn sources(&self) -> Vec<&str> {
        let mut nodes = self.nodes();
        nodes.retain(|v| self.in_edges(v).is_empty());
        nodes
    }

    pub fn set_node(&mut self, v: &str, label: N) {
        if let Some(present) = self.node_labels.get_mut(v) {
            *present = label;
        } else {
            self.add_node(v, label);
        }
    }

    /// Adds the node with the default label unless it exists.
    pub fn ensure_node(&mut self, v: &str) {
        if !self.node_labels.contains(v) {
            let label = self.defaults.and_then(|labels| labels.get(v));
            self.add_node(v, label.cloned().unwrap_or_default());
        }
    }

    fn add_node(&mut self, v: &str, label: N) {
        self.node_labels.insert(v.to_string(), label);
        if self.options.compound {
            self.parents.insert(v.to_string(), ROOT.to_string());
            self.child_sets.insert(v.to_string(), OrderedMap::new());
            self.add_child(ROOT, v);
        }
        self.ins.insert(v.to_string(), OrderedMap::new());
        self.preds.insert(v.to_string(), OrderedMap::new());
        self.outs.insert(v.to_string(), OrderedMap::new());
        self.sucs.insert(v.to_string(), OrderedMap::new());
        self.node_count += 1;
    }

    /// The label of a node of the graph.
    pub fn node(&self, v: &str) -> &N {
        self.node_labels.get(v).expect("the node is in the graph")
    }

    pub fn has_node(&self, v: &str) -> bool {
        self.node_labels.contains(v)
    }

    pub fn remove_node(&mut self, v: &str) {
        if !self.node_labels.contains(v) {
            return;
        }
        self.node_labels.remove(v);
        if self.options.compound {
            self.remove_from_parents_child_list(v);
            self.parents.remove(v);
            for child in owned(self.children(v)) {
                self.set_parent(&child, ROOT);
            }
            self.child_sets.remove(v);
        }
        for id in owned(self.ins[v].keys()) {
            self.remove_edge_by_id(&id);
        }
        self.ins.remove(v);
        self.preds.remove(v);
        for id in owned(self.outs[v].keys()) {
            self.remove_edge_by_id(&id);
        }
        self.outs.remove(v);
        self.sucs.remove(v);
        self.node_count -= 1;
    }

    // --- hierarchy

    pub fn set_parent(&mut self, v: &str, parent: &str) {
        assert!(
            self.options.compound,
            "Cannot set parent in a non-compound graph"
        );
        if parent != ROOT {
            let mut ancestor = Some(parent);
            while let Some(p) = ancestor {
                assert!(p != v, "Setting {p} as parent of {v} would create a cycle");
                ancestor = self.parent(p);
            }
            self.ensure_node(parent);
        }
        self.ensure_node(v);
        self.remove_from_parents_child_list(v);
        self.parents.insert(v.to_string(), parent.to_string());
        self.add_child(parent, v);
    }

    fn add_child(&mut self, parent: &str, v: &str) {
        if let Some(children) = self.child_sets.get_mut(parent) {
            children.insert(v.to_string(), ());
        }
    }

    fn remove_from_parents_child_list(&mut self, v: &str) {
        if let Some(children) = self.child_sets.get_mut(&self.parents[v]) {
            children.remove(v);
        }
    }

    /// The parent of a node, or `None` at the top level.
    pub fn parent(&self, v: &str) -> Option<&str> {
        if !self.options.compound {
            return None;
        }
        let parent = self.parents.get(v)?.as_str();
        (parent != ROOT).then_some(parent)
    }

    pub fn children(&self, v: &str) -> Vec<&str> {
        if self.options.compound {
            self.child_sets
                .get(v)
                .map_or_else(Vec::new, OrderedMap::keys)
        } else if v == ROOT {
            self.nodes()
        } else {
            Vec::new()
        }
    }

    // --- neighbours

    pub fn predecessors(&self, v: &str) -> Vec<&str> {
        self.preds[v].keys()
    }

    pub fn successors(&self, v: &str) -> Vec<&str> {
        self.sucs[v].keys()
    }

    pub fn neighbors(&self, v: &str) -> Vec<&str> {
        let mut all = OrderedMap::<&str, ()>::new();
        for u in self.predecessors(v) {
            all.insert(u, ());
        }
        for w in self.successors(v) {
            all.insert(w, ());
        }
        all.iter().map(|(&u, ())| u).collect()
    }

    /// The nodes that a traversal goes to from `v`.
    fn next(&self, v: &str) -> Vec<&str> {
        if self.options.undirected {
            self.neighbors(v)
        } else {
            self.successors(v)
        }
    }

    // --- edges

    fn edge_id(&self, v: &str, w: &str, name: Option<&str>) -> String {
        let (v, w) = self.orient(v, w);
        let mut id = v.to_string();
        id.push_str(DELIMITER);
        id.push_str(w);
        id.push_str(DELIMITER);
        id.push_str(name.unwrap_or(DEFAULT_EDGE_NAME));
        id
    }

    /// The end points in the order in which the graph keeps them.
    fn orient<'s>(&self, v: &'s str, w: &'s str) -> (&'s str, &'s str) {
        if self.options.undirected && v > w {
            (w, v)
        } else {
            (v, w)
        }
    }

    pub fn edges(&self) -> Vec<&Rc<Edge>> {
        self.edge_objs.values()
    }

    pub fn owned_edges(&self) -> Vec<Rc<Edge>> {
        self.edges().into_iter().cloned().collect()
    }

    pub fn set_edge(&mut self, v: &str, w: &str, label: E, name: Option<&str>) {
        let id = self.edge_id(v, w, name);
        if let Some(present) = self.edge_labels.get_mut(&id) {
            *present = label;
            return;
        }
        assert!(
            name.is_none() || self.options.multigraph,
            "Cannot set a named edge when isMultigraph = false"
        );
        self.ensure_node(v);
        self.ensure_node(w);
        self.edge_labels.insert(id.clone(), label);
        let (v, w) = self.orient(v, w);
        let edge = Rc::new(Edge {
            v: v.to_string(),
            w: w.to_string(),
            name: name.map(str::to_string),
        });
        self.edge_objs.insert(id.clone(), Rc::clone(&edge));
        if let Some(preds) = self.preds.get_mut(w) {
            increment(preds, v);
        }
        if let Some(sucs) = self.sucs.get_mut(v) {
            increment(sucs, w);
        }
        if let Some(ins) = self.ins.get_mut(w) {
            ins.insert(id.clone(), Rc::clone(&edge));
        }
        if let Some(outs) = self.outs.get_mut(v) {
            outs.insert(id, edge);
        }
        self.edge_count += 1;
    }

    /// The label of an edge of the graph.
    pub fn edge(&self, e: &Edge) -> &E {
        &self.edge_labels[&self.edge_id(&e.v, &e.w, e.name.as_deref())]
    }

    /// The label of the unnamed edge from `v` to `w`.
    pub fn edge_between(&self, v: &str, w: &str) -> Option<&E> {
        self.edge_labels.get(&self.edge_id(v, w, None))
    }

    pub fn has_edge(&self, v: &str, w: &str) -> bool {
        self.edge_labels.contains_key(&self.edge_id(v, w, None))
    }

    pub fn remove_edge(&mut self, e: &Edge) {
        self.remove_edge_by_id(&self.edge_id(&e.v, &e.w, e.name.as_deref()));
    }

    fn remove_edge_by_id(&mut self, id: &str) {
        let Some(edge) = self.edge_objs.get(id).map(Rc::clone) else {
            return;
        };
        self.edge_labels.remove(id);
        self.edge_objs.remove(id);
        if let Some(preds) = self.preds.get_mut(&edge.w) {
            decrement(preds, &edge.v);
        }
        if let Some(sucs) = self.sucs.get_mut(&edge.v) {
            decrement(sucs, &edge.w);
        }
        if let Some(ins) = self.ins.get_mut(&edge.w) {
            ins.remove(id);
        }
        if let Some(outs) = self.outs.get_mut(&edge.v) {
            outs.remove(id);
        }
        self.edge_count -= 1;
    }

    pub fn in_edges(&self, v: &str) -> Vec<&Rc<Edge>> {
        if self.options.undirected {
            self.node_edges(v)
        } else {
            self.ins[v].values()
        }
    }

    pub fn out_edges(&self, v: &str) -> Vec<&Rc<Edge>> {
        if self.options.undirected {
            self.node_edges(v)
        } else {
            self.outs[v].values()
        }
    }

    pub fn node_edges(&self, v: &str) -> Vec<&Rc<Edge>> {
        let mut all = OrderedMap::<&str, &Rc<Edge>>::new();
        for (id, edge) in self.ins[v].iter() {
            all.insert(id, edge);
        }
        for (id, edge) in self.outs[v].iter() {
            all.insert(id, edge);
        }
        all.iter().map(|(_, &edge)| edge).collect()
    }

    // --- traversal

    pub fn preorder<'g>(&'g self, starts: &[&'g str]) -> Vec<&'g str> {
        self.traverse(starts, false)
    }

    pub fn postorder<'g>(&'g self, starts: &[&'g str]) -> Vec<&'g str> {
        self.traverse(starts, true)
    }

    /// A depth-first walk with an explicit stack.
    fn traverse<'g>(&'g self, starts: &[&'g str], post: bool) -> Vec<&'g str> {
        let mut visited = HashSet::new();
        let mut result = Vec::new();
        for &start in starts {
            assert!(self.has_node(start), "Graph does not have node: {start}");
            if !visited.insert(start) {
                continue;
            }
            if !post {
                result.push(start);
            }
            let mut stack = Vec::new();
            stack.push(Frame::new(start, self.next(start)));
            while let Some(frame) = stack.last_mut() {
                if let Some(&w) = frame.neighbors.get(frame.next) {
                    frame.next += 1;
                    if visited.insert(w) {
                        if !post {
                            result.push(w);
                        }
                        stack.push(Frame::new(w, self.next(w)));
                    }
                } else {
                    if post {
                        result.push(frame.node);
                    }
                    stack.pop();
                }
            }
        }
        result
    }
}

struct Frame<'g> {
    node: &'g str,
    neighbors: Vec<&'g str>,
    next: usize,
}

impl<'g> Frame<'g> {
    fn new(node: &'g str, neighbors: Vec<&'g str>) -> Self {
        Self {
            node,
            neighbors,
            next: 0,
        }
    }
}
