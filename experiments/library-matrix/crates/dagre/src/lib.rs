struct Rng(u32);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let s = self.0;
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }
    fn int(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }
}

fn mix(hash: u32, value: u32) -> u32 {
    hash.wrapping_mul(31).wrapping_add(value)
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench(size: u32) -> u32 {
    run(size)
}

use dagre_dgl_rs::{layout, EdgeLabel, Graph, GraphLabel, NodeLabel};

pub fn run(size: u32) -> u32 {
    let size = size as usize;
    let mut random = Rng(5);
    let mut graph = Graph::with_options(false, true, false);
    graph.set_graph(GraphLabel::default());
    for i in 0..size {
        let width = (50.0 + random.next() * 100.0).floor();
        graph.set_node(
            &format!("n{i}"),
            NodeLabel {
                width,
                height: 30.0,
                ..Default::default()
            },
        );
    }
    for i in 1..size {
        graph.set_edge(
            &format!("n{}", random.int(i)),
            &format!("n{i}"),
            EdgeLabel::default(),
            None,
        );
        if random.next() < 0.4 {
            graph.set_edge(
                &format!("n{}", random.int(i)),
                &format!("n{i}"),
                EdgeLabel::default(),
                None,
            );
        }
    }
    layout(&mut graph);
    let mut hash = 0;
    for i in 0..size {
        let node = graph.node(&format!("n{i}"));
        for value in [node.x, node.y] {
            hash = mix(hash, (value.expect("laid out") * 8.0).round() as i32 as u32);
        }
    }
    hash
}
