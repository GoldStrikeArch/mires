use petgraph::algo::{dijkstra, toposort};
use petgraph::graph::DiGraph;

#[test]
fn dijkstra_and_toposort() {
    let mut g = DiGraph::<&str, u32>::new();
    let a = g.add_node("a");
    let b = g.add_node("b");
    let c = g.add_node("c");
    let d = g.add_node("d");
    g.extend_with_edges([(a, b, 2), (a, c, 5), (b, c, 1), (b, d, 7), (c, d, 2)]);

    let dist = dijkstra(&g, a, Some(d), |e| *e.weight());
    assert_eq!(dist[&a], 0);
    assert_eq!(dist[&b], 2);
    assert_eq!(dist[&c], 3);
    assert_eq!(dist[&d], 5);

    let order = toposort(&g, None).unwrap();
    assert_eq!(order, vec![a, b, c, d]);
}
