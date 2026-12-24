//! Array elements can be live views of flat storage or whole slots in a partially
//! initialized buffer. Both representations must survive a permutation.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::hint::black_box;
use prelude::print_bool;

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // Include keys with equal sort prefixes, and check every byte after writeback.
    for n in [2u8, 8, 17, 60] {
        let mut bytes: Vec<_> = (0..black_box(n))
            .rev()
            .flat_map(|i| [i / 2, i, !i])
            .collect();
        let (rows, _) = bytes.as_chunks_mut::<3>();
        rows.sort_by_key(|row| row[0]);
        print_bool(rows.iter().enumerate().all(|(j, row)| {
            let i = j as u8;
            let id = if i ^ 1 < n { i ^ 1 } else { i };
            *row == [i / 2, id, !id]
        }));
        rows.sort_unstable();
        print_bool((0..n).all(|i| bytes[3 * i as usize..][..3] == [i / 2, i, !i]));
    }

    // Node splits copy whole keys into previously empty slots.
    let mut map = BTreeMap::new();
    for i in 0..black_box(150u32) {
        map.insert((i * 77).to_le_bytes(), i);
    }
    print_bool((0..150u32).all(|i| map.remove(&(i * 77).to_le_bytes()) == Some(i)));
    print_bool(map.is_empty());
}
