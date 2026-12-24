use alloc::rc::Rc;
use alloc::string::ToString;
use alloc::vec::Vec;

use crate::graph::Edge;
use crate::labels::{Dummy, EdgeLabel, LayoutGraph, NodeLabel};
use crate::util::{add_dummy_node, Ids};

/// Breaks every long edge into segments of one rank, joined by dummy nodes.
pub fn run(g: &mut LayoutGraph, ids: &mut Ids) {
    g.label.dummy_chains.replace(Vec::new());
    for e in g.owned_edges() {
        normalize_edge(g, ids, &e);
    }
}

fn normalize_edge(g: &mut LayoutGraph, ids: &mut Ids, e: &Rc<Edge>) {
    let v_rank = g.node(&e.v).ranked();
    let w_rank = g.node(&e.w).ranked();
    let edge_label = Rc::clone(g.edge(e));
    if w_rank == v_rank + 1 {
        return;
    }

    let name = e.name.as_deref();
    g.remove_edge(e);
    let mut v = e.v.clone();
    for rank in v_rank + 1..w_rank {
        edge_label.points.replace(Some(Vec::new()));
        let attrs = Rc::new(NodeLabel {
            edge_label: Some(Rc::clone(&edge_label)),
            edge_obj: Some(Rc::clone(e)),
            ..NodeLabel::new(0.0, 0.0, Some(rank))
        });
        let dummy = add_dummy_node(g, ids, Dummy::Edge, Rc::clone(&attrs), "_d");
        if edge_label.label_rank.get() == Some(rank) {
            attrs.width.set(edge_label.width.get());
            attrs.height.set(edge_label.height.get());
            attrs.dummy.set(Some(Dummy::EdgeLabel));
            attrs.labelpos.set(Some(edge_label.labelpos));
        }
        let segment = Rc::new(EdgeLabel::new(edge_label.weight, 1));
        g.set_edge(&v, &dummy, segment, name);
        if rank == v_rank + 1 {
            g.label.dummy_chains.borrow_mut().push(dummy.clone());
        }
        v = dummy;
    }
    let segment = Rc::new(EdgeLabel::new(edge_label.weight, 1));
    g.set_edge(&v, &e.w, segment, name);
}

pub fn undo(g: &mut LayoutGraph) {
    let graph_label = Rc::clone(&g.label);
    for chain in graph_label.dummy_chains.borrow().iter() {
        let mut v = chain.clone();
        let mut node = Rc::clone(g.node(&v));
        let (Some(orig_label), Some(e)) = (node.edge_label.clone(), node.edge_obj.clone()) else {
            continue;
        };
        g.set_edge(&e.v, &e.w, Rc::clone(&orig_label), e.name.as_deref());
        while let Some(dummy) = node.dummy.get() {
            let w = g.successors(&v)[0].to_string();
            g.remove_node(&v);
            if let Some(points) = orig_label.points.borrow_mut().as_mut() {
                points.push(node.center());
            }
            if dummy == Dummy::EdgeLabel {
                orig_label.x.set(node.x.get());
                orig_label.y.set(node.y.get());
                orig_label.width.set(node.width.get());
                orig_label.height.set(node.height.get());
            }
            v = w;
            node = Rc::clone(g.node(&v));
        }
    }
}
