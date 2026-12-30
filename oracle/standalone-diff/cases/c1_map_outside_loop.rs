#![allow(dead_code, unused_assignments)]
use std::collections::HashMap;
struct Group {
    key: u32,
    members: HashMap<u32, u32>,
}
pub fn show() {
    let mut cur: HashMap<u32, u32>;
    let mut groups = Vec::new();
    for i in 0..3u32 {
        cur = HashMap::new();
        cur.insert(i, i * 10);
        groups.push(Group {
            key: i,
            members: cur,
        });
    }
    for g in &groups {
        println!("{} {} {:?}", g.key, g.members.len(), g.members.get(&g.key));
    }
}
