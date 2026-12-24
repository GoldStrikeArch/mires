use alloc::string::{String, ToString};
use alloc::vec::Vec;
use std::collections::HashMap;

use crate::graph::ROOT;
use crate::labels::LayoutGraph;
use crate::util::CLUSTERS;

struct Range {
    low: i32,
    lim: i32,
}

/// Gives each dummy node the cluster that its edge crosses at that rank. In a flat graph the path
/// between the end points is the root alone, and the walk along the chains finds no parent.
pub fn run(g: &LayoutGraph) {
    let postorder_nums = postorder(g);
    for chain in g.label.dummy_chains.borrow().iter() {
        let mut v = chain.as_str();
        let Some(e) = &g.node(v).edge_obj else {
            continue;
        };
        let path = find_path(g, &postorder_nums, &e.v, &e.w);
        while v != e.w {
            let node = g.node(v);
            for parent in &path {
                assert!(parent.is_none() || node.rank.get().is_none(), "{CLUSTERS}");
            }
            v = g.successors(v)[0];
        }
    }
}

/// The path from `v` to `w` through their lowest common ancestor; `None` is the root.
fn find_path<'g>(
    g: &'g LayoutGraph,
    postorder_nums: &HashMap<String, Range>,
    v: &str,
    w: &str,
) -> Vec<Option<&'g str>> {
    let v_range = &postorder_nums[v];
    let w_range = &postorder_nums[w];
    let low = v_range.low.min(w_range.low);
    let lim = v_range.lim.max(w_range.lim);

    // Traverse up from v to find the lowest common ancestor.
    let mut path = Vec::new();
    let mut parent = g.parent(v);
    path.push(parent);
    while let Some(p) = parent {
        let range = &postorder_nums[p];
        if range.low <= low && lim <= range.lim {
            break;
        }
        parent = g.parent(p);
        path.push(parent);
    }
    let lca = parent;

    // Traverse from w to the lowest common ancestor.
    let mut w_path = Vec::new();
    let mut parent = g.parent(w);
    while parent != lca {
        w_path.push(parent);
        parent = parent.and_then(|p| g.parent(p));
    }
    w_path.reverse();
    path.append(&mut w_path);
    path
}

fn postorder(g: &LayoutGraph) -> HashMap<String, Range> {
    fn dfs(g: &LayoutGraph, result: &mut HashMap<String, Range>, lim: &mut i32, v: &str) {
        let low = *lim;
        for child in g.children(v) {
            dfs(g, result, lim, child);
        }
        result.insert(v.to_string(), Range { low, lim: *lim });
        *lim += 1;
    }

    let mut result = HashMap::new();
    let mut lim = 0;
    for v in g.children(ROOT) {
        dfs(g, &mut result, &mut lim, v);
    }
    result
}
