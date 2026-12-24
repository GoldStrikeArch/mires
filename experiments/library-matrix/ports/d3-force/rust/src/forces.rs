//! The forces of d3-force 3.0.1: manyBody.js, link.js, collide.js, x.js, y.js and center.js.
//!
//! d3's forces capture the nodes and the random source in `initialize`. Here the simulation owns
//! both and lends them to `apply`.

use alloc::vec;
use alloc::vec::Vec;

use mires::collections::HashMap;

use crate::quadtree::{Node, Quad, Quadtree};
use crate::random::Lcg;

/// d3's force function and its `initialize` method.
pub trait Force {
    fn initialize(&mut self, nodes: &[Node]);
    fn apply(&mut self, alpha: f64, nodes: &mut [Node], random: &mut Lcg);
}

/// `values[node.index] = value` for every node.
fn per_node(nodes: &[Node], value: f64) -> Vec<f64> {
    let mut values = vec![0.0; nodes.len()];
    for node in nodes {
        values[node.index] = value;
    }
    values
}

pub struct ManyBody {
    strength: f64,
    strengths: Vec<f64>,
    distance_min2: f64,
    distance_max2: f64,
    theta2: f64,
}

impl ManyBody {
    pub fn new(strength: f64, theta: f64, distance_max: f64) -> Self {
        Self {
            strength,
            strengths: Vec::new(),
            distance_min2: 1.0,
            distance_max2: distance_max * distance_max,
            theta2: theta * theta,
        }
    }

    fn accumulate(&self, quad: &Quad, nodes: &[Node]) {
        let mut strength = 0.0;
        match quad {
            // For internal nodes, accumulate forces from child quadrants.
            Quad::Internal {
                x,
                y,
                value,
                children,
                ..
            } => {
                let (mut weight, mut sx, mut sy) = (0.0, 0.0, 0.0);
                for child in children {
                    let Some(q) = child else { continue };
                    let c = q.value().abs();
                    if c != 0.0 {
                        strength += q.value();
                        weight += c;
                        sx += c * q.x();
                        sy += c * q.y();
                    }
                }
                x.set(sx / weight);
                y.set(sy / weight);
                value.set(strength);
            }
            // For leaf nodes, accumulate forces from coincident quadrants.
            Quad::Leaf {
                x, y, value, data, ..
            } => {
                x.set(nodes[*data].x);
                y.set(nodes[*data].y);
                for data in quad.chain() {
                    strength += self.strengths[data];
                }
                value.set(strength);
            }
        }
    }

    /// The visitor of `force`: d3's inner `apply`, for the node of index `i`.
    fn attract(
        &self,
        quad: &Quad,
        x1: f64,
        x2: f64,
        i: usize,
        node: &mut Node,
        alpha: f64,
        random: &mut Lcg,
    ) -> bool {
        let value = quad.value();
        if value == 0.0 {
            return true;
        }

        let mut x = quad.x() - node.x;
        let mut y = quad.y() - node.y;
        let w = x2 - x1;
        let mut l = x * x + y * y;

        // Apply the Barnes-Hut approximation if possible.
        // Limit forces for very close nodes; randomize direction if coincident.
        if w * w / self.theta2 < l {
            if l < self.distance_max2 {
                if x == 0.0 {
                    x = random.jiggle();
                    l += x * x;
                }
                if y == 0.0 {
                    y = random.jiggle();
                    l += y * y;
                }
                if l < self.distance_min2 {
                    l = (self.distance_min2 * l).sqrt();
                }
                node.vx += x * value * alpha / l;
                node.vy += y * value * alpha / l;
            }
            return true;
        }

        // Otherwise, process points directly.
        let Quad::Leaf { data, next, .. } = quad else {
            return false;
        };
        if l >= self.distance_max2 {
            return false;
        }

        // Limit forces for very close nodes; randomize direction if coincident.
        if *data != i || next.is_some() {
            if x == 0.0 {
                x = random.jiggle();
                l += x * x;
            }
            if y == 0.0 {
                y = random.jiggle();
                l += y * y;
            }
            if l < self.distance_min2 {
                l = (self.distance_min2 * l).sqrt();
            }
        }

        for data in quad.chain() {
            if data != i {
                let w = self.strengths[data] * alpha / l;
                node.vx += x * w;
                node.vy += y * w;
            }
        }
        false
    }
}

impl Force for ManyBody {
    fn initialize(&mut self, nodes: &[Node]) {
        self.strengths = per_node(nodes, self.strength);
    }

    fn apply(&mut self, alpha: f64, nodes: &mut [Node], random: &mut Lcg) {
        let tree = Quadtree::new(nodes, |d| d.x, |d| d.y);
        tree.visit_after(|quad, _, _, _, _| self.accumulate(quad, nodes));
        for (i, node) in nodes.iter_mut().enumerate() {
            tree.visit(|quad, x1, _, x2, _| self.attract(quad, x1, x2, i, node, alpha, random));
        }
    }
}

/// A link by node ids, as the caller gives it.
pub struct LinkIds {
    pub source: usize,
    pub target: usize,
}

/// A link whose ends are resolved to positions in the node array, where d3 stores the nodes.
struct ResolvedLink {
    #[expect(
        dead_code,
        reason = "d3 numbers the links; the default strength and distance ignore it"
    )]
    index: usize,
    source: usize,
    target: usize,
}

pub struct Link {
    ids: Vec<LinkIds>,
    links: Vec<ResolvedLink>,
    distance: f64,
    iterations: usize,
    strengths: Vec<f64>,
    distances: Vec<f64>,
    bias: Vec<f64>,
}

impl Link {
    pub fn new(ids: Vec<LinkIds>, distance: f64, iterations: usize) -> Self {
        Self {
            ids,
            links: Vec::new(),
            distance,
            iterations,
            strengths: Vec::new(),
            distances: Vec::new(),
            bias: Vec::new(),
        }
    }
}

impl Force for Link {
    fn initialize(&mut self, nodes: &[Node]) {
        let mut node_by_id = HashMap::new();
        for (position, node) in nodes.iter().enumerate() {
            node_by_id.insert(node.index, position);
        }
        let find = |id: usize| match node_by_id.get(&id) {
            Some(&position) => position,
            None => panic!("node not found: {id}"),
        };
        let mut count = vec![0_usize; nodes.len()];
        self.links = Vec::with_capacity(self.ids.len());
        for (index, ids) in self.ids.iter().enumerate() {
            let link = ResolvedLink {
                index,
                source: find(ids.source),
                target: find(ids.target),
            };
            count[nodes[link.source].index] += 1;
            count[nodes[link.target].index] += 1;
            self.links.push(link);
        }
        let ends = |link: &ResolvedLink| {
            (
                count[nodes[link.source].index],
                count[nodes[link.target].index],
            )
        };
        self.bias = self
            .links
            .iter()
            .map(|link| {
                let (source, target) = ends(link);
                source as f64 / (source + target) as f64
            })
            .collect();
        self.strengths = self
            .links
            .iter()
            .map(|link| {
                let (source, target) = ends(link);
                1.0 / source.min(target) as f64
            })
            .collect();
        self.distances = self.links.iter().map(|_| self.distance).collect();
    }

    fn apply(&mut self, alpha: f64, nodes: &mut [Node], random: &mut Lcg) {
        for _ in 0..self.iterations {
            for (i, link) in self.links.iter().enumerate() {
                let (source, target) = (&nodes[link.source], &nodes[link.target]);
                let mut x = target.x + target.vx - source.x - source.vx;
                if x == 0.0 || x.is_nan() {
                    x = random.jiggle();
                }
                let mut y = target.y + target.vy - source.y - source.vy;
                if y == 0.0 || y.is_nan() {
                    y = random.jiggle();
                }
                let mut l = (x * x + y * y).sqrt();
                l = (l - self.distances[i]) / l * alpha * self.strengths[i];
                x *= l;
                y *= l;
                let b = self.bias[i];
                let target = &mut nodes[link.target];
                target.vx -= x * b;
                target.vy -= y * b;
                let b = 1.0 - b;
                let source = &mut nodes[link.source];
                source.vx += x * b;
                source.vy += y * b;
            }
        }
    }
}

pub struct Collide {
    radius: f64,
    radii: Vec<f64>,
    strength: f64,
    iterations: usize,
}

impl Collide {
    pub fn new(radius: f64, iterations: usize) -> Self {
        Self {
            radius,
            radii: Vec::new(),
            strength: 1.0,
            iterations,
        }
    }

    fn prepare(&self, quad: &Quad) {
        match quad {
            Quad::Leaf { r, data, .. } => r.set(self.radii[*data]),
            Quad::Internal { r, children, .. } => {
                r.set(0.0);
                for child in children {
                    let Some(q) = child else { continue };
                    if q.r() > r.get() {
                        r.set(q.r());
                    }
                }
            }
        }
    }
}

impl Force for Collide {
    fn initialize(&mut self, nodes: &[Node]) {
        self.radii = per_node(nodes, self.radius);
    }

    fn apply(&mut self, _: f64, nodes: &mut [Node], random: &mut Lcg) {
        for _ in 0..self.iterations {
            let tree = Quadtree::new(nodes, |d| d.x + d.vx, |d| d.y + d.vy);
            tree.visit_after(|quad, _, _, _, _| self.prepare(quad));
            for i in 0..nodes.len() {
                let node = &nodes[i];
                let index = node.index;
                let ri = self.radii[index];
                let ri2 = ri * ri;
                let xi = node.x + node.vx;
                let yi = node.y + node.vy;
                tree.visit(|quad, x0, y0, x1, y1| {
                    let mut rj = quad.r();
                    let mut r = ri + rj;
                    let Quad::Leaf { data, .. } = *quad else {
                        return x0 > xi + r || x1 < xi - r || y0 > yi + r || y1 < yi - r;
                    };
                    let other = &nodes[data];
                    if other.index > index {
                        let mut x = xi - other.x - other.vx;
                        let mut y = yi - other.y - other.vy;
                        let mut l = x * x + y * y;
                        if l < r * r {
                            if x == 0.0 {
                                x = random.jiggle();
                                l += x * x;
                            }
                            if y == 0.0 {
                                y = random.jiggle();
                                l += y * y;
                            }
                            l = l.sqrt();
                            l = (r - l) / l * self.strength;
                            x *= l;
                            y *= l;
                            rj *= rj;
                            r = rj / (ri2 + rj);
                            let node = &mut nodes[i];
                            node.vx += x * r;
                            node.vy += y * r;
                            r = 1.0 - r;
                            let other = &mut nodes[data];
                            other.vx -= x * r;
                            other.vy -= y * r;
                        }
                    }
                    false
                });
            }
        }
    }
}

pub struct PositionX {
    x: f64,
    strength: f64,
    xz: Vec<f64>,
    strengths: Vec<f64>,
}

impl PositionX {
    pub fn new(x: f64, strength: f64) -> Self {
        Self {
            x,
            strength,
            xz: Vec::new(),
            strengths: Vec::new(),
        }
    }
}

impl Force for PositionX {
    fn initialize(&mut self, nodes: &[Node]) {
        self.xz = vec![self.x; nodes.len()];
        self.strengths = self
            .xz
            .iter()
            .map(|x| if x.is_nan() { 0.0 } else { self.strength })
            .collect();
    }

    fn apply(&mut self, alpha: f64, nodes: &mut [Node], _: &mut Lcg) {
        for (i, node) in nodes.iter_mut().enumerate() {
            node.vx += (self.xz[i] - node.x) * self.strengths[i] * alpha;
        }
    }
}

pub struct PositionY {
    y: f64,
    strength: f64,
    yz: Vec<f64>,
    strengths: Vec<f64>,
}

impl PositionY {
    pub fn new(y: f64, strength: f64) -> Self {
        Self {
            y,
            strength,
            yz: Vec::new(),
            strengths: Vec::new(),
        }
    }
}

impl Force for PositionY {
    fn initialize(&mut self, nodes: &[Node]) {
        self.yz = vec![self.y; nodes.len()];
        self.strengths = self
            .yz
            .iter()
            .map(|y| if y.is_nan() { 0.0 } else { self.strength })
            .collect();
    }

    fn apply(&mut self, alpha: f64, nodes: &mut [Node], _: &mut Lcg) {
        for (i, node) in nodes.iter_mut().enumerate() {
            node.vy += (self.yz[i] - node.y) * self.strengths[i] * alpha;
        }
    }
}

pub struct Center {
    x: f64,
    y: f64,
    strength: f64,
}

impl Center {
    pub fn new(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            strength: 1.0,
        }
    }
}

impl Force for Center {
    fn initialize(&mut self, _: &[Node]) {}

    fn apply(&mut self, _: f64, nodes: &mut [Node], _: &mut Lcg) {
        let n = nodes.len() as f64;
        let (mut sx, mut sy) = (0.0, 0.0);
        for node in nodes.iter() {
            sx += node.x;
            sy += node.y;
        }
        sx = (sx / n - self.x) * self.strength;
        sy = (sy / n - self.y) * self.strength;
        for node in nodes {
            node.x -= sx;
            node.y -= sy;
        }
    }
}
