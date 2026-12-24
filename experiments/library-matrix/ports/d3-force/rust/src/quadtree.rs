//! The parts of d3-quadtree 3.0.1 that d3-force uses: quadtree.js, add.js (`addAll`, `add`),
//! cover.js, quad.js, visit.js and visitAfter.js.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

/// A simulation node. The simulation sets `index`, `vx` and `vy` when it takes the node.
pub struct Node {
    pub index: usize,
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
}

type Child = Option<Box<Quad>>;

/// A node of the tree. The forces annotate it in `visit_after`: many-body writes `x`, `y` and
/// `value`, collide writes `r`. The traversals hold shared references, so these are cells.
pub enum Quad {
    /// A simulation node, by its index, and the leaf of a coincident one.
    Leaf {
        x: Cell<f64>,
        y: Cell<f64>,
        value: Cell<f64>,
        r: Cell<f64>,
        data: usize,
        next: Child,
    },
    Internal {
        x: Cell<f64>,
        y: Cell<f64>,
        value: Cell<f64>,
        r: Cell<f64>,
        children: [Child; 4],
    },
}

impl Quad {
    fn leaf(data: usize, next: Child) -> Box<Self> {
        let zero = || Cell::new(0.0);
        Box::new(Self::Leaf {
            x: zero(),
            y: zero(),
            value: zero(),
            r: zero(),
            data,
            next,
        })
    }

    fn internal(children: [Child; 4]) -> Box<Self> {
        let zero = || Cell::new(0.0);
        Box::new(Self::Internal {
            x: zero(),
            y: zero(),
            value: zero(),
            r: zero(),
            children,
        })
    }

    // These accessors have an arm per variant because Mires compiles a binding shared by an
    // or-pattern to a property read with a computed name.
    pub fn x(&self) -> f64 {
        match self {
            Self::Leaf { x, .. } => x.get(),
            Self::Internal { x, .. } => x.get(),
        }
    }

    pub fn y(&self) -> f64 {
        match self {
            Self::Leaf { y, .. } => y.get(),
            Self::Internal { y, .. } => y.get(),
        }
    }

    pub fn value(&self) -> f64 {
        match self {
            Self::Leaf { value, .. } => value.get(),
            Self::Internal { value, .. } => value.get(),
        }
    }

    pub fn r(&self) -> f64 {
        match self {
            Self::Leaf { r, .. } => r.get(),
            Self::Internal { r, .. } => r.get(),
        }
    }

    fn is_internal(&self) -> bool {
        matches!(self, Self::Internal { .. })
    }

    /// The leaves of the coincident points of a leaf, itself first: d3's `quad = quad.next`.
    pub fn chain(&self) -> Chain<'_> {
        Chain(Some(self))
    }
}

/// The node indices of a chain of leaves.
pub struct Chain<'a>(Option<&'a Quad>);

impl Iterator for Chain<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        match self.0? {
            Quad::Leaf { data, next, .. } => {
                self.0 = next.as_deref();
                Some(*data)
            }
            Quad::Internal { .. } => None,
        }
    }
}

/// quad.js: a tree node and its bounds, on the stack of a traversal.
struct Frame<'a> {
    node: &'a Quad,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

fn push<'a>(quads: &mut Vec<Frame<'a>>, child: &'a Child, x0: f64, y0: f64, x1: f64, y1: f64) {
    if let Some(node) = child {
        quads.push(Frame {
            node,
            x0,
            y0,
            x1,
            y1,
        });
    }
}

/// `bottom << 1 | right`
fn quadrant(right: bool, bottom: bool) -> usize {
    usize::from(bottom) << 1 | usize::from(right)
}

pub struct Quadtree {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    root: Child,
}

impl Quadtree {
    /// `quadtree(nodes, x, y)`
    pub fn new(nodes: &[Node], x: impl Fn(&Node) -> f64, y: impl Fn(&Node) -> f64) -> Self {
        let mut tree = Self {
            x0: f64::NAN,
            y0: f64::NAN,
            x1: f64::NAN,
            y1: f64::NAN,
            root: None,
        };
        tree.add_all(nodes, x, y);
        tree
    }

    fn cover(&mut self, x: f64, y: f64) {
        if x.is_nan() || y.is_nan() {
            return;
        }
        let Self {
            mut x0,
            mut y0,
            mut x1,
            mut y1,
            ..
        } = *self;
        if x0.is_nan() {
            // Integer extents, so that doubling them later is exact.
            x0 = x.floor();
            x1 = x0 + 1.0;
            y0 = y.floor();
            y1 = y0 + 1.0;
        } else {
            let mut z = x1 - x0;
            if z == 0.0 {
                z = 1.0;
            }
            // d3 wraps a leaf or an empty root too, and then drops the wrappers.
            let internal = self.root.as_ref().is_some_and(|root| root.is_internal());
            let mut node = if internal { self.root.take() } else { None };
            while x0 > x || x >= x1 || y0 > y || y >= y1 {
                let i = quadrant(x < x0, y < y0);
                let mut children = [None, None, None, None];
                children[i] = node;
                node = Some(Quad::internal(children));
                z *= 2.0;
                match i {
                    0 => (x1, y1) = (x0 + z, y0 + z),
                    1 => (x0, y1) = (x1 - z, y0 + z),
                    2 => (x1, y0) = (x0 + z, y1 - z),
                    _ => (x0, y0) = (x1 - z, y1 - z),
                }
            }
            if internal {
                self.root = node;
            }
        }
        self.x0 = x0;
        self.y0 = y0;
        self.x1 = x1;
        self.y1 = y1;
    }

    /// Adds the node `data` at (`x`, `y`). `position` reads the coordinates of a node in the tree.
    fn add(&mut self, x: f64, y: f64, data: usize, position: impl Fn(usize) -> (f64, f64)) {
        if x.is_nan() || y.is_nan() {
            return;
        }
        let Self {
            mut x0,
            mut y0,
            mut x1,
            mut y1,
            ..
        } = *self;
        let mut slot = &mut self.root;

        // Find the existing leaf for the new point, or its empty place.
        while slot.as_ref().is_some_and(|node| node.is_internal()) {
            let Some(Quad::Internal { children, .. }) = slot.as_deref_mut() else {
                unreachable!()
            };
            let xm = (x0 + x1) / 2.0;
            let right = x >= xm;
            if right {
                x0 = xm;
            } else {
                x1 = xm;
            }
            let ym = (y0 + y1) / 2.0;
            let bottom = y >= ym;
            if bottom {
                y0 = ym;
            } else {
                y1 = ym;
            }
            slot = &mut children[quadrant(right, bottom)];
        }

        let old = slot.take();
        let Some(Quad::Leaf { data: existing, .. }) = old.as_deref() else {
            *slot = Some(Quad::leaf(data, None));
            return;
        };

        // Is the new point exactly coincident with the existing point?
        let (xp, yp) = position(*existing);
        if x == xp && y == yp {
            *slot = Some(Quad::leaf(data, old));
            return;
        }

        // Otherwise, split the leaf node until the old and new point are separated.
        loop {
            let split = slot.insert(Quad::internal([None, None, None, None]));
            let Quad::Internal { children, .. } = &mut **split else {
                unreachable!()
            };
            let xm = (x0 + x1) / 2.0;
            let right = x >= xm;
            if right {
                x0 = xm;
            } else {
                x1 = xm;
            }
            let ym = (y0 + y1) / 2.0;
            let bottom = y >= ym;
            if bottom {
                y0 = ym;
            } else {
                y1 = ym;
            }
            let i = quadrant(right, bottom);
            let j = quadrant(xp >= xm, yp >= ym);
            if i != j {
                children[j] = old;
                children[i] = Some(Quad::leaf(data, None));
                return;
            }
            slot = &mut children[i];
        }
    }

    fn add_all(&mut self, nodes: &[Node], x: impl Fn(&Node) -> f64, y: impl Fn(&Node) -> f64) {
        let mut xz = vec![0.0; nodes.len()];
        let mut yz = vec![0.0; nodes.len()];
        let (mut x0, mut y0) = (f64::INFINITY, f64::INFINITY);
        let (mut x1, mut y1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);

        // Compute the points and their extent.
        for (i, node) in nodes.iter().enumerate() {
            let (x, y) = (x(node), y(node));
            if x.is_nan() || y.is_nan() {
                xz[i] = f64::NAN;
                continue;
            }
            xz[i] = x;
            yz[i] = y;
            if x < x0 {
                x0 = x;
            }
            if x > x1 {
                x1 = x;
            }
            if y < y0 {
                y0 = y;
            }
            if y > y1 {
                y1 = y;
            }
        }

        // If there were no (valid) points, abort.
        if x0 > x1 || y0 > y1 {
            return;
        }

        // Expand the tree to cover the new points, then add them.
        self.cover(x0, y0);
        self.cover(x1, y1);
        for i in 0..nodes.len() {
            self.add(xz[i], yz[i], i, |data| (x(&nodes[data]), y(&nodes[data])));
        }
    }

    /// Pre-order on an explicit stack; `callback` returns true to skip the children.
    pub fn visit(&self, mut callback: impl FnMut(&Quad, f64, f64, f64, f64) -> bool) {
        let mut quads = Vec::new();
        push(&mut quads, &self.root, self.x0, self.y0, self.x1, self.y1);
        while let Some(Frame {
            node,
            x0,
            y0,
            x1,
            y1,
        }) = quads.pop()
        {
            if callback(node, x0, y0, x1, y1) {
                continue;
            }
            if let Quad::Internal { children, .. } = node {
                let xm = (x0 + x1) / 2.0;
                let ym = (y0 + y1) / 2.0;
                push(&mut quads, &children[3], xm, ym, x1, y1);
                push(&mut quads, &children[2], x0, ym, xm, y1);
                push(&mut quads, &children[1], xm, y0, x1, ym);
                push(&mut quads, &children[0], x0, y0, xm, ym);
            }
        }
    }

    /// Post-order: the reverse of the order in which a stack walk meets the nodes.
    pub fn visit_after(&self, callback: impl Fn(&Quad, f64, f64, f64, f64)) {
        let mut quads = Vec::new();
        let mut next = Vec::new();
        push(&mut quads, &self.root, self.x0, self.y0, self.x1, self.y1);
        while let Some(quad) = quads.pop() {
            if let Quad::Internal { children, .. } = quad.node {
                let Frame { x0, y0, x1, y1, .. } = quad;
                let xm = (x0 + x1) / 2.0;
                let ym = (y0 + y1) / 2.0;
                push(&mut quads, &children[0], x0, y0, xm, ym);
                push(&mut quads, &children[1], xm, y0, x1, ym);
                push(&mut quads, &children[2], x0, ym, xm, y1);
                push(&mut quads, &children[3], xm, ym, x1, y1);
            }
            next.push(quad);
        }
        while let Some(Frame {
            node,
            x0,
            y0,
            x1,
            y1,
        }) = next.pop()
        {
            callback(node, x0, y0, x1, y1);
        }
    }
}
