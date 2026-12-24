use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use std::collections::HashSet;

use crate::graph::Edge;
use crate::labels::LayoutGraph;
use crate::util::Ids;

/// Reverses the back edges of a depth-first walk.
pub fn run(g: &mut LayoutGraph, ids: &mut Ids) {
    for e in dfs_fas(g) {
        let label = Rc::clone(g.edge(&e));
        g.remove_edge(&e);
        label.forward_name.replace(e.name.clone());
        label.reversed.set(true);
        g.set_edge(&e.w, &e.v, label, Some(&ids.unique("rev")));
    }
}

struct Walk<'g> {
    g: &'g LayoutGraph,
    fas: Vec<Rc<Edge>>,
    stack: HashSet<&'g str>,
    visited: HashSet<&'g str>,
}

impl<'g> Walk<'g> {
    fn dfs(&mut self, v: &'g str) {
        if self.visited.contains(v) {
            return;
        }
        self.visited.insert(v);
        self.stack.insert(v);
        for e in self.g.out_edges(v) {
            if self.stack.contains(e.w.as_str()) {
                self.fas.push(Rc::clone(e));
            } else {
                self.dfs(&e.w);
            }
        }
        self.stack.remove(v);
    }
}

fn dfs_fas(g: &LayoutGraph) -> Vec<Rc<Edge>> {
    let mut walk = Walk {
        g,
        fas: Vec::new(),
        stack: HashSet::new(),
        visited: HashSet::new(),
    };
    for v in g.sources() {
        walk.dfs(v);
    }
    for v in g.nodes() {
        walk.dfs(v);
    }
    walk.fas
}

pub fn undo(g: &mut LayoutGraph) {
    for e in g.owned_edges() {
        if !g.edge(&e).reversed.get() {
            continue;
        }
        let label = Rc::clone(g.edge(&e));
        g.remove_edge(&e);
        let forward_name: Option<String> = label.forward_name.take();
        label.reversed.set(false);
        g.set_edge(&e.w, &e.v, label, forward_name.as_deref());
    }
}
