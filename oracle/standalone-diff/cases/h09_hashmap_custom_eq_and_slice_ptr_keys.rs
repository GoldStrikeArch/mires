use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::hint::black_box;
use std::ptr;

thread_local! {
    static KEY_DROPS: RefCell<Vec<(u32, u8)>> = const { RefCell::new(Vec::new()) };
}

#[derive(Clone)]
struct TagKey {
    id: u32,
    meta: u8,
}

impl PartialEq for TagKey {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl Eq for TagKey {}

impl Hash for TagKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl Drop for TagKey {
    fn drop(&mut self) {
        KEY_DROPS.with(|d| d.borrow_mut().push((self.id, self.meta)));
    }
}

#[inline(never)]
fn mutate_btree(m: &mut BTreeMap<u32, u32>, k: u32, v: u32) {
    m.insert(k, v);
}

pub fn show() {
    KEY_DROPS.with(|d| d.borrow_mut().clear());

    let mut map: HashMap<TagKey, &str> = HashMap::new();
    map.insert(TagKey { id: 7, meta: 1 }, "first");
    // Re-inserting an equal key replaces value, keeps original key metadata (1), and drops new key (2).
    let prev = map.insert(TagKey { id: 7, meta: 2 }, "second");
    let (kept_id, kept_meta, kept_val) =
        map.iter().next().map(|(k, &v)| (k.id, k.meta, v)).unwrap();
    let drops_after_overwrite = KEY_DROPS.with(|d| d.borrow().clone());

    map.insert(TagKey { id: 8, meta: 3 }, "dropme");
    map.retain(|k, _| k.id == 7);
    let len_after_retain = map.len();
    drop(map);
    let mut total_drops = KEY_DROPS.with(|d| d.borrow().clone());
    total_drops.sort();

    // Two slice pointers with identical data addresses but different lengths as HashMap keys.
    let buf = black_box([10u8, 20, 30, 40]);
    let p1: *const [u8] = &buf[0..1];
    let p2: *const [u8] = &buf[0..2];
    let addr_same = ptr::addr_eq(p1, p2);
    let fat_same = ptr::eq(p1, p2);
    let mut ptr_map: HashMap<*const [u8], u32> = HashMap::new();
    ptr_map.insert(p1, 10);
    ptr_map.insert(p2, 20);
    let ptr_res = (ptr_map.len(), ptr_map[&p1], ptr_map[&p2]);

    // BTreeMap across node-split threshold (33+ entries) with write-between-two-reads.
    let mut bt = BTreeMap::new();
    for i in 0u32..36 {
        bt.insert(i, i * 2);
    }
    let before = bt[&17];
    mutate_btree(&mut bt, 17, 999);
    let after = bt[&17];

    println!(
        "{:?} {kept_id} {kept_meta} {kept_val} {drops_after_overwrite:?} {len_after_retain} {total_drops:?} {addr_same} {fat_same} {} {} {} {before} {after}",
        prev, ptr_res.0, ptr_res.1, ptr_res.2
    );
}
