struct Rng(u32);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let s = self.0;
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }
    fn int(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }
}

fn mix(hash: u32, value: u32) -> u32 {
    hash.wrapping_mul(31).wrapping_add(value)
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench(size: u32) -> u32 {
    run(size)
}

use yrs::{updates::decoder::Decode, Doc, GetString, ReadTxn, Text, Transact, Update};

pub fn run(size: u32) -> u32 {
    let mut random = Rng(1);
    let docs: Vec<Doc> = (0..3).map(|i| Doc::with_client_id(i + 1)).collect();
    let texts: Vec<_> = docs.iter().map(|doc| doc.get_or_insert_text("t")).collect();
    for _ in 0..10 {
        for (doc, text) in docs.iter().zip(&texts) {
            for _ in 0..size / 30 {
                let mut txn = doc.transact_mut();
                let len = text.len(&txn) as usize;
                if len > 20 && random.next() < 0.25 {
                    let at = random.int(len - 5) as u32;
                    text.remove_range(&mut txn, at, 1 + random.int(4) as u32);
                } else {
                    let at = random.int(len + 1) as u32;
                    let letter = char::from(97 + random.int(26) as u8);
                    text.insert(&mut txn, at, letter.encode_utf8(&mut [0; 4]));
                }
            }
        }
        for (a, from) in docs.iter().enumerate() {
            for (b, to) in docs.iter().enumerate() {
                if a != b {
                    let vector = to.transact().state_vector();
                    let update = from.transact().encode_state_as_update_v1(&vector);
                    let update = Update::decode_v1(&update).expect("valid update");
                    to.transact_mut().apply_update(update).expect("applies");
                }
            }
        }
    }
    let text = texts[0].get_string(&docs[0].transact());
    text.bytes().fold(0, |hash, byte| mix(hash, byte.into()))
}
