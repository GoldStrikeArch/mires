//! Entry of the Rust port: the seeded program of libraries/immutable/reference.mjs. The input
//! fields are read once, and the result is a JS array of rows of numbers.

#![forbid(unsafe_code)]

mod hash;
mod list;
mod map;

use mires::{js_bindings, js_export, JsArray, JsValue};

use crate::hash::Key;
use crate::list::List;
use crate::map::Map;

js_bindings! {
    #[js(call = "Reflect.get")]
    fn property(target: JsValue, key: JsValue) -> JsValue;
}

struct Input {
    salt: i32,
    keys: i32,
    map_ops: i32,
    list_ops: i32,
    keep: i32,
    detail: bool,
}

/// mulberry32
struct Random(i32);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let state = self.0 as u32;
        let t = (state ^ (state >> 15)).wrapping_mul(1 | state);
        let t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    fn int(&mut self, n: i32) -> i32 {
        (self.next() * f64::from(n)) as i32
    }
}

fn mix(hash: i32, value: i32) -> i32 {
    hash.wrapping_mul(31).wrapping_add(value)
}

fn text_hash(text: &str) -> i32 {
    text.bytes()
        .fold(0, |hash, byte| mix(hash, i32::from(byte)))
}

type Rows = Vec<Vec<i32>>;

fn run_map<K: Key>(
    input: &Input,
    key: impl Fn(i32) -> K,
    key_hash: impl Fn(&K) -> i32,
    random: &mut Random,
    out: &mut Rows,
) {
    let mut map = Map::new();
    let mut versions = Vec::new();
    let mut found = 0;
    for i in 0..input.map_ops {
        let r = random.next();
        if r < 0.6 {
            map = map.set(key(random.int(input.keys)), i);
        } else if r < 0.8 {
            map = map.delete(key(random.int(input.keys)));
        } else if r < 0.95 {
            found = mix(found, map.get(&key(random.int(input.keys))).unwrap_or(-1));
        } else if r < 0.99 {
            map = map.update(key(random.int(input.keys)), 0, |value| {
                value.wrapping_add(1)
            });
        } else {
            map = map.with_mutations(|draft| {
                for j in 0..32 {
                    let key = key(random.int(input.keys));
                    if j % 4 == 3 {
                        draft.remove(key);
                    } else {
                        draft.insert(key, i + j);
                    }
                }
            });
        }
        if input.keep > 0 && i % input.keep == 0 {
            versions.push(map.clone());
        }
        if input.detail {
            out.push(vec![map.len(), found]);
        }
    }
    versions.push(map.clone());
    for version in &versions {
        let hits = (0..16)
            .filter(|_| version.contains_key(&key(random.int(input.keys))))
            .count();
        out.push(vec![version.len(), hits as i32]);
    }
    let mut order = 0;
    map.for_each(|key, value| order = mix(mix(order, key_hash(key)), value));
    out.push(vec![map.len(), found, order]);
}

fn random_value(list: &List, random: &mut Random) -> i32 {
    if list.len() == 0 {
        return -1;
    }
    list.get(random.int(list.len())).unwrap_or(-1)
}

fn run_list(input: &Input, random: &mut Random, out: &mut Rows) {
    let salt = input.salt;
    let mut list = List::new();
    let mut versions = Vec::new();
    let mut found = 0;
    for i in 0..input.list_ops {
        let r = random.next();
        if r < 0.5 {
            list = list.push(i.wrapping_add(salt));
        } else if r < 0.75 {
            if list.len() > 0 {
                list = list.set(random.int(list.len()), i.wrapping_sub(salt));
            }
        } else if r < 0.9 {
            found = mix(found, random_value(&list, random));
        } else if r < 0.94 {
            list = list.pop();
        } else if r < 0.97 {
            list = list.unshift((-i).wrapping_sub(salt));
        } else if r < 0.99 {
            list = list.shift();
        } else if r < 0.995 {
            let begin = random.int(3);
            let end = list.len() - random.int(3);
            list = list.slice(begin, end);
        } else {
            list = list.with_mutations(|draft| {
                for j in 0..32 {
                    draft.append(i + j);
                }
            });
        }
        if input.keep > 0 && i % input.keep == 0 {
            versions.push(list.clone());
        }
        if input.detail {
            out.push(vec![list.len(), found]);
        }
    }
    versions.push(list.clone());
    for version in &versions {
        let sample = (0..16).fold(0, |sample, _| mix(sample, random_value(version, random)));
        out.push(vec![version.len(), sample]);
    }
    let order = list.iter().fold(0, mix);
    out.push(vec![list.len(), found, order]);
}

/// Every key has the same length and the same hash: "Aa" and "BB" hash alike.
fn colliding_key(salt: i32, n: i32) -> String {
    let mut text = format!("s{salt}-");
    for bit in 0..8 {
        text.push_str(if n >> bit & 1 != 0 { "BB" } else { "Aa" });
    }
    text
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let field = |name: &str| property(input, JsValue::erase(name));
    let number = |name: &str| field(name).read::<f64>() as i32;
    let salt = number("salt");
    let stride = number("stride");
    let settings = Input {
        salt,
        keys: number("keys"),
        map_ops: number("mapOps"),
        list_ops: number("listOps"),
        keep: number("keep"),
        detail: field("detail").is_truthy(),
    };
    let mut random = Random(number("seed"));
    let mut out = Rows::new();
    match field("keyStyle").read::<&str>() {
        "int" => {
            let key = |n: i32| n.wrapping_mul(stride).wrapping_add(salt);
            run_map(&settings, key, |&key| key, &mut random, &mut out);
        }
        "collide" => {
            let key = |n| colliding_key(salt, n);
            run_map(&settings, key, |key| text_hash(key), &mut random, &mut out);
        }
        _ => {
            let key = |n: i32| format!("k{}", i64::from(n) + i64::from(salt));
            run_map(&settings, key, |key| text_hash(key), &mut random, &mut out);
        }
    }
    run_list(&settings, &mut random, &mut out);

    let mut rows = JsArray::<JsValue>::new();
    for row in out {
        let mut cells = JsArray::<JsValue>::new();
        for number in row {
            cells.push(JsValue::erase(f64::from(number)));
        }
        rows.push(cells.as_value());
    }
    rows.as_value()
}
