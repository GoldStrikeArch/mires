#![forbid(unsafe_code)]

use mires::{collections::HashMap, js_export};

#[js_export]
pub fn collect_num(input: i32) -> i32 {
    let mut map = HashMap::new();
    map.insert(String::from("a"), input);
    let out: Vec<_> = map.values().cloned().collect();
    out[0]
}
