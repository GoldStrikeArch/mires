//! Entry of the Rust port: the seeded program of libraries/d3-force/reference.mjs. The parameters
//! are read from the corpus object as numbers; the result is a JS array of numbers.

#![forbid(unsafe_code)]

extern crate alloc;

mod forces;
mod quadtree;
mod random;
mod simulation;

use alloc::vec::Vec;

use mires::{js_bindings, js_export, JsArray, JsValue};

use crate::forces::{Center, Collide, Link, LinkIds, ManyBody, PositionX, PositionY};
use crate::quadtree::Node;
use crate::random::Mulberry32;
use crate::simulation::Simulation;

js_bindings! {
    #[js(call = "Reflect.get")]
    fn property(target: JsValue, key: JsValue) -> JsValue;
}

fn number(input: JsValue, key: &str) -> f64 {
    property(input, JsValue::erase(key)).read::<f64>()
}

fn count(input: JsValue, key: &str) -> usize {
    number(input, key) as usize
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let mut next = Mulberry32::new(number(input, "seed") as i64 as u32);
    let node_count = count(input, "nodes");
    let coincident = count(input, "coincident");
    let world = number(input, "world");
    let salt = number(input, "salt");
    let mut nodes: Vec<Node> = Vec::new();
    for i in 0..node_count {
        let mut x = next.next() * world + salt;
        let mut y = next.next() * world + salt;
        if coincident > 0 && i % coincident == 1 {
            x = nodes[i - 1].x;
            y = nodes[i - 1].y;
        }
        nodes.push(Node {
            index: 0,
            x,
            y,
            vx: f64::NAN,
            vy: f64::NAN,
        });
    }
    let link_count = count(input, "links");
    let mut links = Vec::new();
    if node_count > 0 {
        for _ in 0..link_count {
            let source = next.int(node_count);
            let target = next.int(node_count);
            links.push(LinkIds { source, target });
        }
    }

    let mut simulation = Simulation::new(
        nodes,
        number(input, "alphaDecay"),
        number(input, "velocityDecay"),
    );
    let distance_max = number(input, "distanceMax");
    let distance_max = if distance_max > 0.0 {
        distance_max
    } else {
        f64::INFINITY
    };
    simulation.force(
        "charge",
        ManyBody::new(
            number(input, "charge"),
            number(input, "theta"),
            distance_max,
        ),
    );
    if link_count > 0 {
        simulation.force(
            "link",
            Link::new(
                links,
                number(input, "distance"),
                count(input, "linkIterations"),
            ),
        );
    }
    let radius = number(input, "radius");
    if radius > 0.0 {
        simulation.force(
            "collide",
            Collide::new(radius, count(input, "collideIterations")),
        );
    }
    let gravity = number(input, "gravity");
    if gravity > 0.0 {
        simulation.force("x", PositionX::new(salt, gravity));
        simulation.force("y", PositionY::new(salt, gravity));
    }
    if property(input, JsValue::erase("center")).is_truthy() {
        simulation.force("center", Center::new(salt, salt));
    }
    simulation.tick(count(input, "ticks"));

    let mut out: JsArray<f64> = JsArray::new();
    out.push(simulation.alpha);
    for node in &simulation.nodes {
        out.push(node.x);
        out.push(node.y);
        out.push(node.vx);
        out.push(node.vy);
    }
    out.as_value()
}
