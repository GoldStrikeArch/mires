//! Entry of the Rust port: the seeded program of libraries/rbush/reference.mjs. The parameters are
//! read from the corpus object as numbers; the result is a JS array of rows of numbers and
//! booleans.

#![forbid(unsafe_code)]

extern crate alloc;

mod quickselect;
mod random;
mod rbush;

use alloc::rc::Rc;
use alloc::vec::Vec;

use mires::{js_bindings, js_export, JsArray, JsValue};

use crate::random::Mulberry32;
use crate::rbush::{BBox, Children, Item, Node, RBush};

js_bindings! {
    #[js(call = "Reflect.get")]
    fn property(target: JsValue, key: JsValue) -> JsValue;
    #[js(get = "length")]
    fn length(array: JsValue) -> usize;
    #[js(index)]
    fn element(array: JsValue, index: usize) -> f64;
}

fn number(input: JsValue, key: &str) -> f64 {
    property(input, JsValue::erase(key)).read::<f64>()
}

fn count(input: JsValue, key: &str) -> usize {
    number(input, key) as usize
}

/// Draws the items of the program.
struct Generator {
    random: Mulberry32,
    world: f64,
    salt: f64,
    id: i32,
}

impl Generator {
    fn item(&mut self, size: f64) -> Item {
        let min_x = self.random.next() * self.world + self.salt;
        let min_y = self.random.next() * self.world + self.salt;
        let max_x = min_x + self.random.next() * size;
        let max_y = min_y + self.random.next() * size;
        let id = self.id;
        self.id += 1;
        Item {
            bbox: BBox {
                min_x,
                min_y,
                max_x,
                max_y,
            },
            id,
        }
    }
}

fn mix(hash: i32, value: i32) -> i32 {
    hash.wrapping_mul(31).wrapping_add(value)
}

fn push_row(out: &mut JsArray<JsValue>, row: &[JsValue]) {
    let mut cells = JsArray::new();
    for &cell in row {
        cells.push(cell);
    }
    out.push(cells.as_value());
}

fn push_nodes(out: &mut JsArray<JsValue>, tree: &RBush, node: &Node) {
    let BBox {
        min_x,
        min_y,
        max_x,
        max_y,
    } = node.bbox;
    let (leaf, children) = match &node.children {
        Children::Items(items) => (true, items.len()),
        Children::Nodes(ids) => (false, ids.len()),
    };
    push_row(
        out,
        &[
            JsValue::erase(node.height as f64),
            JsValue::erase(leaf),
            JsValue::erase(children as f64),
            JsValue::erase(min_x),
            JsValue::erase(min_y),
            JsValue::erase(max_x),
            JsValue::erase(max_y),
        ],
    );
    if let Children::Nodes(ids) = &node.children {
        for &id in ids {
            push_nodes(out, tree, tree.node(id));
        }
    }
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let size = number(input, "size");
    let query = number(input, "query");
    let rounds = count(input, "rounds");
    let inserts = count(input, "inserts");
    let removes = count(input, "removes");
    let searches = count(input, "searches");
    let collides = count(input, "collides");
    let detail = property(input, JsValue::erase("detail")).read::<bool>();
    let mut generator = Generator {
        random: Mulberry32::new(number(input, "seed") as i64 as u32),
        world: number(input, "world"),
        salt: number(input, "salt"),
        id: 0,
    };

    let mut tree = RBush::new(count(input, "maxEntries"));
    let mut live: Vec<Rc<Item>> = Vec::new();
    let mut out = JsArray::new();

    let loads = property(input, JsValue::erase("loads"));
    for i in 0..length(loads) {
        let mut items = Vec::new();
        for _ in 0..element(loads, i) as usize {
            items.push(Rc::new(generator.item(size)));
        }
        live.extend(items.iter().map(Rc::clone));
        tree.load(&items);
    }

    let mut hits = 0;
    let mut hash = 0;
    let mut collisions = 0;
    for _ in 0..rounds {
        for _ in 0..inserts {
            let item = Rc::new(generator.item(size));
            live.push(Rc::clone(&item));
            tree.insert(item);
        }
        for _ in 0..removes {
            if live.is_empty() {
                break;
            }
            let index = (generator.random.next() * live.len() as f64) as usize;
            let item = live.swap_remove(index);
            tree.remove(&item);
        }
        for _ in 0..searches {
            let found = tree.search(&generator.item(query).bbox);
            hits += found.len();
            for item in found {
                hash = mix(hash, item.id);
            }
        }
        for _ in 0..collides {
            if tree.collides(&generator.item(query).bbox) {
                collisions += 1;
            }
        }
        if detail {
            push_row(
                &mut out,
                &[
                    JsValue::erase(hits as f64),
                    JsValue::erase(f64::from(hash)),
                    JsValue::erase(f64::from(collisions)),
                ],
            );
        }
    }

    let all = tree.all();
    let order = all.iter().fold(0, |order, item| mix(order, item.id));
    let root = tree.root();
    push_row(
        &mut out,
        &[
            JsValue::erase(hits as f64),
            JsValue::erase(f64::from(hash)),
            JsValue::erase(f64::from(collisions)),
            JsValue::erase(all.len() as f64),
            JsValue::erase(f64::from(order)),
            JsValue::erase(root.height as f64),
            JsValue::erase(root.bbox.min_x),
            JsValue::erase(root.bbox.min_y),
            JsValue::erase(root.bbox.max_x),
            JsValue::erase(root.bbox.max_y),
        ],
    );
    if detail {
        push_nodes(&mut out, &tree, root);
    }
    out.as_value()
}
