//! simulation.js of d3-force 3.0.1, without its timer and events: `alpha`, the named forces in
//! insertion order, and `tick`.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::forces::Force;
use crate::quadtree::Node;
use crate::random::Lcg;

pub struct Simulation {
    pub nodes: Vec<Node>,
    pub alpha: f64,
    alpha_target: f64,
    alpha_decay: f64,
    velocity_decay: f64,
    forces: Vec<(&'static str, Box<dyn Force>)>,
    random: Lcg,
}

impl Simulation {
    /// `forceSimulation(nodes).alphaDecay(alpha_decay).velocityDecay(velocity_decay)`
    pub fn new(mut nodes: Vec<Node>, alpha_decay: f64, velocity_decay: f64) -> Self {
        for (i, node) in nodes.iter_mut().enumerate() {
            node.index = i;
            if node.vx.is_nan() || node.vy.is_nan() {
                node.vx = 0.0;
                node.vy = 0.0;
            }
        }
        Self {
            nodes,
            alpha: 1.0,
            alpha_target: 0.0,
            alpha_decay,
            velocity_decay: 1.0 - velocity_decay,
            forces: Vec::new(),
            random: Lcg::new(),
        }
    }

    pub fn force(&mut self, name: &'static str, mut force: impl Force + 'static) {
        force.initialize(&self.nodes);
        self.forces.push((name, Box::new(force)));
    }

    pub fn tick(&mut self, iterations: usize) {
        for _ in 0..iterations {
            self.alpha += (self.alpha_target - self.alpha) * self.alpha_decay;
            for (_, force) in &mut self.forces {
                force.apply(self.alpha, &mut self.nodes, &mut self.random);
            }
            for node in &mut self.nodes {
                node.vx *= self.velocity_decay;
                node.x += node.vx;
                node.vy *= self.velocity_decay;
                node.y += node.vy;
            }
        }
    }
}
