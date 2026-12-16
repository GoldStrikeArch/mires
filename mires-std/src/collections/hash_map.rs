//! Pure-Rust open-addressing `HashMap<K, V, S = RandomState>`, `RandomState`,
//! `DefaultHasher` (SipHash-1-3), and the full `Entry` / iterator API.
//!
//! Implemented entirely in safe Rust without raw-pointer byte punning or SIMD
//! control-byte tricks so it lowers cleanly through `mires`'s JIR value model.

use crate::borrow::Borrow;
use crate::cell::Cell;
use crate::fmt;
use crate::hash::{BuildHasher, Hash, Hasher};
use crate::iter::FusedIterator;
use crate::mem;
use crate::ops::Index;
use crate::vec::Vec;

const MIN_CAPACITY: usize = 8;

type Lane = (u32, u32);

#[inline(always)]
fn add64((al, ah): Lane, (bl, bh): Lane) -> Lane {
    let lo = al.wrapping_add(bl);
    let hi = ah.wrapping_add(bh).wrapping_add(u32::from(lo < al));
    (lo, hi)
}

#[inline(always)]
fn xor64((al, ah): Lane, (bl, bh): Lane) -> Lane {
    (al ^ bl, ah ^ bh)
}

#[inline(always)]
fn rotl64((lo, hi): Lane, n: u32) -> Lane {
    let inv = 32 - n;
    ((lo << n) | (hi >> inv), (hi << n) | (lo >> inv))
}

#[inline(always)]
fn rotl32((lo, hi): Lane) -> Lane {
    (hi, lo)
}

#[inline(always)]
fn read_le_u32(bytes: &[u8], i: usize) -> u32 {
    u32::from(bytes[i])
        | (u32::from(bytes[i + 1]) << 8)
        | (u32::from(bytes[i + 2]) << 16)
        | (u32::from(bytes[i + 3]) << 24)
}

#[inline(always)]
fn sip_round(mut v0: Lane, mut v1: Lane, mut v2: Lane, mut v3: Lane) -> (Lane, Lane, Lane, Lane) {
    v0 = add64(v0, v1);
    v1 = xor64(rotl64(v1, 13), v0);
    v0 = rotl32(v0);
    v2 = add64(v2, v3);
    v3 = xor64(rotl64(v3, 16), v2);
    v0 = add64(v0, v3);
    v3 = xor64(rotl64(v3, 21), v0);
    v2 = add64(v2, v1);
    v1 = xor64(rotl64(v1, 17), v2);
    v2 = rotl32(v2);
    (v0, v1, v2, v3)
}

/// SipHash-1-3 hasher — pure safe Rust `Hasher` implementation backed by
/// `(u32, u32)` lanes to avoid `BigInt` allocations on JS targets.
#[derive(Clone, Debug)]
pub struct DefaultHasher {
    v0_lo: u32,
    v0_hi: u32,
    v1_lo: u32,
    v1_hi: u32,
    v2_lo: u32,
    v2_hi: u32,
    v3_lo: u32,
    v3_hi: u32,
    tail_lo: u32,
    tail_hi: u32,
    ntail: usize,
    length: usize,
}

impl DefaultHasher {
    /// Creates a new `DefaultHasher` initialized with zero keys.
    #[must_use]
    #[inline]
    pub fn new() -> DefaultHasher {
        Self::new_with_key_halves(0, 0, 0, 0)
    }

    #[must_use]
    #[inline]
    pub(crate) fn new_with_keys(k0: u64, k1: u64) -> DefaultHasher {
        Self::new_with_key_halves(k0 as u32, (k0 >> 32) as u32, k1 as u32, (k1 >> 32) as u32)
    }

    #[must_use]
    #[inline(always)]
    fn new_with_key_halves(k0_lo: u32, k0_hi: u32, k1_lo: u32, k1_hi: u32) -> DefaultHasher {
        DefaultHasher {
            v0_lo: 0x7073_6575 ^ k0_lo,
            v0_hi: 0x736f_6d65 ^ k0_hi,
            v1_lo: 0x6e64_6f6d ^ k1_lo,
            v1_hi: 0x646f_7261 ^ k1_hi,
            v2_lo: 0x6e65_7261 ^ k0_lo,
            v2_hi: 0x6c79_6765 ^ k0_hi,
            v3_lo: 0x7974_6573 ^ k1_lo,
            v3_hi: 0x7465_6462 ^ k1_hi,
            tail_lo: 0,
            tail_hi: 0,
            ntail: 0,
            length: 0,
        }
    }

    #[inline]
    fn compress(&mut self, m_lo: u32, m_hi: u32) {
        let (v0, v1, v2, v3) = sip_round(
            (self.v0_lo, self.v0_hi),
            (self.v1_lo, self.v1_hi),
            (self.v2_lo, self.v2_hi),
            (self.v3_lo ^ m_lo, self.v3_hi ^ m_hi),
        );
        self.v0_lo = v0.0 ^ m_lo;
        self.v0_hi = v0.1 ^ m_hi;
        self.v1_lo = v1.0;
        self.v1_hi = v1.1;
        self.v2_lo = v2.0;
        self.v2_hi = v2.1;
        self.v3_lo = v3.0;
        self.v3_hi = v3.1;
    }

    #[inline]
    fn write_u32_le(&mut self, v: u32) {
        self.length = self.length.wrapping_add(4);
        let n = self.ntail;
        if n == 0 {
            self.tail_lo = v;
            self.ntail = 4;
        } else if n == 4 {
            let m_lo = self.tail_lo;
            self.tail_lo = 0;
            self.ntail = 0;
            self.compress(m_lo, v);
        } else if n < 4 {
            let s = (n * 8) as u32;
            self.tail_lo |= v << s;
            self.tail_hi = v >> (32 - s);
            self.ntail = n + 4;
        } else {
            let s = ((n & 3) * 8) as u32;
            let m_lo = self.tail_lo;
            let m_hi = self.tail_hi | (v << s);
            self.tail_lo = v >> (32 - s);
            self.tail_hi = 0;
            self.ntail = n & 3;
            self.compress(m_lo, m_hi);
        }
    }

    #[inline]
    fn finish_pair(&self) -> (u32, u32) {
        let b_lo = self.tail_lo;
        let b_hi = self.tail_hi | (((self.length as u32) & 0xff) << 24);
        let mut v0 = (self.v0_lo, self.v0_hi);
        let mut v1 = (self.v1_lo, self.v1_hi);
        let mut v2 = (self.v2_lo, self.v2_hi);
        let mut v3 = (self.v3_lo ^ b_lo, self.v3_hi ^ b_hi);
        (v0, v1, v2, v3) = sip_round(v0, v1, v2, v3);
        v0 = (v0.0 ^ b_lo, v0.1 ^ b_hi);
        v2 = (v2.0 ^ 0xff, v2.1);
        (v0, v1, v2, v3) = sip_round(v0, v1, v2, v3);
        (v0, v1, v2, v3) = sip_round(v0, v1, v2, v3);
        (v0, v1, v2, v3) = sip_round(v0, v1, v2, v3);
        let lo = v0.0 ^ v1.0 ^ v2.0 ^ v3.0;
        let hi = v0.1 ^ v1.1 ^ v2.1 ^ v3.1;
        (lo, hi)
    }
}

impl Default for DefaultHasher {
    #[inline]
    fn default() -> DefaultHasher {
        DefaultHasher::new()
    }
}

impl Hasher for DefaultHasher {
    fn write(&mut self, bytes: &[u8]) {
        let len = bytes.len();
        self.length = self.length.wrapping_add(len);
        let mut i = 0;

        let mut ntail = self.ntail;
        if ntail > 0 {
            let mut tail_lo = self.tail_lo;
            let mut tail_hi = self.tail_hi;
            while i < len && ntail < 4 {
                tail_lo |= u32::from(bytes[i]) << ((ntail * 8) as u32);
                ntail += 1;
                i += 1;
            }
            while i < len && ntail < 8 {
                tail_hi |= u32::from(bytes[i]) << (((ntail & 3) * 8) as u32);
                ntail += 1;
                i += 1;
            }
            if ntail == 8 {
                self.tail_lo = 0;
                self.tail_hi = 0;
                self.ntail = 0;
                self.compress(tail_lo, tail_hi);
            } else {
                self.tail_lo = tail_lo;
                self.tail_hi = tail_hi;
                self.ntail = ntail;
                return;
            }
        }

        if i + 8 <= len {
            let mut v0 = (self.v0_lo, self.v0_hi);
            let mut v1 = (self.v1_lo, self.v1_hi);
            let mut v2 = (self.v2_lo, self.v2_hi);
            let mut v3 = (self.v3_lo, self.v3_hi);
            while i + 8 <= len {
                let m_lo = read_le_u32(bytes, i);
                let m_hi = read_le_u32(bytes, i + 4);
                v3 = (v3.0 ^ m_lo, v3.1 ^ m_hi);
                (v0, v1, v2, v3) = sip_round(v0, v1, v2, v3);
                v0 = (v0.0 ^ m_lo, v0.1 ^ m_hi);
                i += 8;
            }
            self.v0_lo = v0.0;
            self.v0_hi = v0.1;
            self.v1_lo = v1.0;
            self.v1_hi = v1.1;
            self.v2_lo = v2.0;
            self.v2_hi = v2.1;
            self.v3_lo = v3.0;
            self.v3_hi = v3.1;
        }

        if i < len {
            let mut tail_lo = 0u32;
            let mut tail_hi = 0u32;
            let mut n = 0usize;
            while i < len && n < 4 {
                tail_lo |= u32::from(bytes[i]) << ((n * 8) as u32);
                n += 1;
                i += 1;
            }
            while i < len {
                tail_hi |= u32::from(bytes[i]) << (((n & 3) * 8) as u32);
                n += 1;
                i += 1;
            }
            self.tail_lo = tail_lo;
            self.tail_hi = tail_hi;
            self.ntail = n;
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.length = self.length.wrapping_add(1);
        let b = u32::from(i);
        let n = self.ntail;
        if n < 4 {
            self.tail_lo |= b << ((n * 8) as u32);
            self.ntail = n + 1;
        } else if n < 7 {
            self.tail_hi |= b << (((n & 3) * 8) as u32);
            self.ntail = n + 1;
        } else {
            let m_lo = self.tail_lo;
            let m_hi = self.tail_hi | (b << 24);
            self.tail_lo = 0;
            self.tail_hi = 0;
            self.ntail = 0;
            self.compress(m_lo, m_hi);
        }
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        let v = u32::from(i.to_le());
        self.length = self.length.wrapping_add(2);
        let n = self.ntail;
        if n <= 2 {
            self.tail_lo |= v << ((n * 8) as u32);
            self.ntail = n + 2;
        } else if n == 3 {
            self.tail_lo |= v << 24;
            self.tail_hi = v >> 8;
            self.ntail = 5;
        } else if n <= 5 {
            self.tail_hi |= v << (((n & 3) * 8) as u32);
            self.ntail = n + 2;
        } else if n == 6 {
            let m_lo = self.tail_lo;
            let m_hi = self.tail_hi | (v << 16);
            self.tail_lo = 0;
            self.tail_hi = 0;
            self.ntail = 0;
            self.compress(m_lo, m_hi);
        } else {
            let m_lo = self.tail_lo;
            let m_hi = self.tail_hi | (v << 24);
            self.tail_lo = v >> 8;
            self.tail_hi = 0;
            self.ntail = 1;
            self.compress(m_lo, m_hi);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u32_le(i.to_le());
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let v = i.to_le();
        let lo = v as u32;
        let hi = (v >> 32) as u32;
        if self.ntail == 0 {
            self.length = self.length.wrapping_add(8);
            self.compress(lo, hi);
        } else {
            self.write_u32_le(lo);
            self.write_u32_le(hi);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        #[cfg(target_pointer_width = "32")]
        {
            self.write_u32(i as u32);
        }
        #[cfg(target_pointer_width = "64")]
        {
            self.write_u64(i as u64);
        }
        #[cfg(not(any(target_pointer_width = "32", target_pointer_width = "64")))]
        {
            self.write(&i.to_ne_bytes());
        }
    }

    #[inline(always)]
    fn finish(&self) -> u64 {
        let (lo, hi) = self.finish_pair();
        u64::from(lo) | (u64::from(hi) << 32)
    }
}

struct SeedState {
    initialized: Cell<bool>,
    lo: Cell<u32>,
    hi: Cell<u32>,
}

// SAFETY: `mires` targets single-threaded JS (`singlethread = true`).
unsafe impl Sync for SeedState {}

static SEED_STATE: SeedState = SeedState {
    initialized: Cell::new(false),
    lo: Cell::new(1),
    hi: Cell::new(0x9e37_79b1),
};

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The default [`BuildHasher`] used by [`HashMap`] and [`crate::collections::HashSet`].
#[derive(Clone, Debug)]
pub struct RandomState {
    k0_lo: u32,
    k0_hi: u32,
    k1_lo: u32,
    k1_hi: u32,
}

impl RandomState {
    /// Constructs a new `RandomState` seeded with distinct keys.
    ///
    /// Lazily seeds the process-wide state once from the host WebCrypto CSPRNG
    /// (`__rt.js_getrandom_bytes`) and falls back cleanly to a deterministic
    /// counter when WebCrypto is unavailable, avoiding per-map CSPRNG overhead.
    #[must_use]
    pub fn new() -> RandomState {
        if !SEED_STATE.initialized.get() {
            SEED_STATE.initialized.set(true);
            let mut entropy = [0u8; 8];
            if crate::sys::fill_random_bytes(&mut entropy) {
                let lo = u32::from_le_bytes([entropy[0], entropy[1], entropy[2], entropy[3]]);
                let hi = u32::from_le_bytes([entropy[4], entropy[5], entropy[6], entropy[7]]);
                SEED_STATE.lo.set(lo);
                SEED_STATE.hi.set(hi);
            }
        }
        let lo = SEED_STATE.lo.get();
        SEED_STATE.lo.set(lo.wrapping_add(1));
        let hi = SEED_STATE.hi.get();
        let seed = u64::from(lo) | (u64::from(hi.wrapping_add(lo.wrapping_mul(0x9e37_79b1))) << 32);
        let k0 = splitmix64(seed);
        let k1 = splitmix64(k0);
        RandomState {
            k0_lo: k0 as u32,
            k0_hi: (k0 >> 32) as u32,
            k1_lo: k1 as u32,
            k1_hi: (k1 >> 32) as u32,
        }
    }
}

impl Default for RandomState {
    #[inline]
    fn default() -> RandomState {
        RandomState::new()
    }
}

impl BuildHasher for RandomState {
    type Hasher = DefaultHasher;

    #[inline]
    fn build_hasher(&self) -> DefaultHasher {
        DefaultHasher::new_with_key_halves(self.k0_lo, self.k0_hi, self.k1_lo, self.k1_hi)
    }
}

#[derive(Clone)]
enum Slot<K, V> {
    Empty,
    Tombstone,
    Occupied {
        hash_lo: u32,
        hash_hi: u32,
        key: K,
        value: V,
    },
}

/// A hash map implemented with safe open addressing and linear probing.
pub struct HashMap<K, V, S = RandomState> {
    slots: Vec<Slot<K, V>>,
    len: usize,
    tombstones: usize,
    hash_builder: S,
}

#[inline]
fn make_hash_pair<Q: Hash + ?Sized, S: BuildHasher>(hash_builder: &S, val: &Q) -> (u32, u32) {
    let mut state = hash_builder.build_hasher();
    val.hash(&mut state);
    let h = state.finish();
    (h as u32, (h >> 32) as u32)
}

#[inline]
const fn max_load(cap: usize) -> usize {
    cap - (cap >> 2)
}

#[inline]
fn try_capacity_for_items(items: usize) -> Option<usize> {
    if items == 0 {
        return Some(0);
    }
    let extra = (items / 3) + usize::from(items % 3 != 0);
    let needed = items.checked_add(extra)?;
    needed.max(MIN_CAPACITY).checked_next_power_of_two()
}

#[inline]
fn capacity_for_items(items: usize) -> usize {
    try_capacity_for_items(items).expect("HashMap capacity overflow")
}

fn try_rehash_slots<K, V>(
    slots: &mut Vec<Slot<K, V>>,
    tombstones: &mut usize,
    new_cap: usize,
) -> Result<(), crate::collections::TryReserveError> {
    if new_cap == 0 {
        slots.clear();
        slots.shrink_to_fit();
        *tombstones = 0;
        return Ok(());
    }
    // Allocate `new_slots` before taking `slots` so allocation failure leaves `self` consistent.
    let mut new_slots = Vec::new();
    new_slots.try_reserve_exact(new_cap)?;
    for _ in 0..new_cap {
        new_slots.push(Slot::Empty);
    }
    let old_slots = mem::take(slots);
    let mask = new_cap - 1;
    for slot in old_slots {
        if let Slot::Occupied {
            hash_lo,
            hash_hi,
            key,
            value,
        } = slot
        {
            let mut idx = (hash_lo as usize) & mask;
            while matches!(new_slots[idx], Slot::Occupied { .. }) {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = Slot::Occupied {
                hash_lo,
                hash_hi,
                key,
                value,
            };
        }
    }
    *slots = new_slots;
    *tombstones = 0;
    Ok(())
}

fn rehash_slots<K, V>(slots: &mut Vec<Slot<K, V>>, tombstones: &mut usize, new_cap: usize) {
    if new_cap == 0 {
        slots.clear();
        slots.shrink_to_fit();
        *tombstones = 0;
        return;
    }
    // Allocate `new_slots` before taking `slots` so allocation panics leave `self` consistent.
    let mut new_slots = Vec::with_capacity(new_cap);
    for _ in 0..new_cap {
        new_slots.push(Slot::Empty);
    }
    let old_slots = mem::take(slots);
    let mask = new_cap - 1;
    for slot in old_slots {
        if let Slot::Occupied {
            hash_lo,
            hash_hi,
            key,
            value,
        } = slot
        {
            let mut idx = (hash_lo as usize) & mask;
            while matches!(new_slots[idx], Slot::Occupied { .. }) {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = Slot::Occupied {
                hash_lo,
                hash_hi,
                key,
                value,
            };
        }
    }
    *slots = new_slots;
    *tombstones = 0;
}

fn ensure_capacity_for_one_parts<K, V>(
    slots: &mut Vec<Slot<K, V>>,
    len: usize,
    tombstones: &mut usize,
) {
    let cap = slots.len();
    if cap == 0 {
        rehash_slots(slots, tombstones, MIN_CAPACITY);
        return;
    }
    let used = len.saturating_add(*tombstones);
    if used >= max_load(cap) {
        let new_cap = if len < (cap >> 1) {
            cap
        } else {
            cap.checked_mul(2).expect("HashMap capacity overflow")
        };
        rehash_slots(slots, tombstones, new_cap);
    }
}

fn find_vacant_slot<K, V>(slots: &[Slot<K, V>], hash_lo: u32) -> usize {
    let cap = slots.len();
    let mask = cap - 1;
    let mut idx = (hash_lo as usize) & mask;
    for _ in 0..cap {
        if !matches!(slots[idx], Slot::Occupied { .. }) {
            return idx;
        }
        idx = (idx + 1) & mask;
    }
    unreachable!("rehash guarantees at least one non-occupied slot")
}

impl<K, V> HashMap<K, V, RandomState> {
    /// Creates an empty `HashMap`.
    #[must_use]
    #[inline]
    pub fn new() -> HashMap<K, V, RandomState> {
        HashMap::with_hasher(RandomState::new())
    }

    /// Creates an empty `HashMap` with at least the specified capacity.
    #[must_use]
    #[inline]
    pub fn with_capacity(capacity: usize) -> HashMap<K, V, RandomState> {
        HashMap::with_capacity_and_hasher(capacity, RandomState::new())
    }
}

impl<K, V, S> HashMap<K, V, S> {
    /// Creates an empty `HashMap` which will use the given hash builder.
    #[must_use]
    #[inline]
    pub const fn with_hasher(hash_builder: S) -> HashMap<K, V, S> {
        HashMap {
            slots: Vec::new(),
            len: 0,
            tombstones: 0,
            hash_builder,
        }
    }

    /// Creates an empty `HashMap` with at least the specified capacity and hash builder.
    #[must_use]
    pub fn with_capacity_and_hasher(capacity: usize, hash_builder: S) -> HashMap<K, V, S> {
        let cap = capacity_for_items(capacity);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(Slot::Empty);
        }
        HashMap {
            slots,
            len: 0,
            tombstones: 0,
            hash_builder,
        }
    }

    /// Returns the number of elements the map can hold without reallocating.
    #[must_use]
    #[inline]
    pub fn capacity(&self) -> usize {
        max_load(self.slots.len())
    }

    /// Returns the number of elements in the map.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the map contains no elements.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns a reference to the map's [`BuildHasher`].
    #[must_use]
    #[inline]
    pub fn hasher(&self) -> &S {
        &self.hash_builder
    }

    /// Clears the map, removing all key-value pairs while keeping allocated storage.
    pub fn clear(&mut self) {
        if self.len == 0 && self.tombstones == 0 {
            return;
        }
        for slot in &mut self.slots {
            *slot = Slot::Empty;
        }
        self.len = 0;
        self.tombstones = 0;
    }

    /// An iterator visiting all key-value pairs in arbitrary order.
    #[inline]
    pub fn iter(&self) -> Iter<'_, K, V> {
        Iter {
            inner: self.slots.iter(),
            remaining: self.len,
        }
    }

    /// An iterator visiting all key-value pairs in arbitrary order, with mutable references to values.
    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        IterMut {
            inner: self.slots.iter_mut(),
            remaining: self.len,
        }
    }

    /// An iterator visiting all keys in arbitrary order.
    #[inline]
    pub fn keys(&self) -> Keys<'_, K, V> {
        Keys { inner: self.iter() }
    }

    /// Creates a consuming iterator visiting all the keys in arbitrary order.
    #[inline]
    pub fn into_keys(self) -> IntoKeys<K, V> {
        IntoKeys {
            inner: self.into_iter(),
        }
    }

    /// An iterator visiting all values in arbitrary order.
    #[inline]
    pub fn values(&self) -> Values<'_, K, V> {
        Values { inner: self.iter() }
    }

    /// An iterator visiting all values mutably in arbitrary order.
    #[inline]
    pub fn values_mut(&mut self) -> ValuesMut<'_, K, V> {
        ValuesMut {
            inner: self.iter_mut(),
        }
    }

    /// Creates a consuming iterator visiting all the values in arbitrary order.
    #[inline]
    pub fn into_values(self) -> IntoValues<K, V> {
        IntoValues {
            inner: self.into_iter(),
        }
    }

    /// Clears the map, returning all key-value pairs as an iterator while keeping the allocated
    /// backing storage for reuse.
    #[inline]
    pub fn drain(&mut self) -> Drain<'_, K, V> {
        let remaining = self.len;
        let old_slots = if remaining == 0 {
            if self.tombstones > 0 {
                for slot in &mut self.slots {
                    *slot = Slot::Empty;
                }
                self.tombstones = 0;
            }
            Vec::new()
        } else {
            let cap = self.slots.len();
            let mut empty = Vec::with_capacity(cap);
            empty.resize_with(cap, || Slot::Empty);
            self.len = 0;
            self.tombstones = 0;
            mem::replace(&mut self.slots, empty)
        };
        Drain {
            inner: old_slots.into_iter(),
            remaining,
            _marker: core_crate::marker::PhantomData,
        }
    }

    /// Retains only the elements specified by the predicate.
    pub fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        for slot in &mut self.slots {
            let keep = match slot {
                Slot::Occupied { key, value, .. } => f(key, value),
                _ => true,
            };
            if !keep {
                *slot = Slot::Tombstone;
                self.len -= 1;
                self.tombstones += 1;
            }
        }
    }

    #[inline]
    pub(crate) fn extract_if_raw(&mut self) -> ExtractIfRaw<'_, K, V> {
        ExtractIfRaw {
            slots: self.slots.as_mut_slice(),
            len: &mut self.len,
            tombstones: &mut self.tombstones,
            index: 0,
        }
    }

    /// Creates an iterator which uses a closure to determine if an element should be removed.
    #[inline]
    pub fn extract_if<F>(&mut self, pred: F) -> ExtractIf<'_, K, V, F>
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        ExtractIf {
            raw: self.extract_if_raw(),
            pred,
        }
    }
}

impl<K, V, S> HashMap<K, V, S>
where
    K: Eq + Hash,
    S: BuildHasher,
{
    #[inline]
    fn hash_pair<Q: Hash + ?Sized>(&self, key: &Q) -> (u32, u32) {
        make_hash_pair(&self.hash_builder, key)
    }

    fn rehash(&mut self, new_cap: usize) {
        rehash_slots(&mut self.slots, &mut self.tombstones, new_cap);
        if new_cap == 0 {
            self.len = 0;
        }
    }

    fn ensure_capacity_for_one(&mut self) {
        ensure_capacity_for_one_parts(&mut self.slots, self.len, &mut self.tombstones);
    }

    /// Reserves capacity for at least `additional` more elements.
    pub fn reserve(&mut self, additional: usize) {
        let total = self
            .len
            .checked_add(additional)
            .expect("HashMap capacity overflow");
        let needed_cap = capacity_for_items(total);
        let cap = self.slots.len();
        if needed_cap > cap {
            self.rehash(needed_cap);
        } else if self.tombstones > 0
            && self
                .len
                .saturating_add(self.tombstones)
                .saturating_add(additional)
                > max_load(cap)
        {
            self.rehash(cap);
        }
    }

    /// Tries to reserve capacity for at least `additional` more elements.
    pub fn try_reserve(
        &mut self,
        additional: usize,
    ) -> Result<(), crate::collections::TryReserveError> {
        let overflow = || {
            crate::collections::TryReserveError::from(
                crate::collections::TryReserveErrorKind::CapacityOverflow,
            )
        };
        let total = self.len.checked_add(additional).ok_or_else(overflow)?;
        let needed_cap = try_capacity_for_items(total).ok_or_else(overflow)?;
        let cap = self.slots.len();
        if needed_cap > cap {
            try_rehash_slots(&mut self.slots, &mut self.tombstones, needed_cap)?;
        } else if self.tombstones > 0
            && self
                .len
                .saturating_add(self.tombstones)
                .saturating_add(additional)
                > max_load(cap)
        {
            try_rehash_slots(&mut self.slots, &mut self.tombstones, cap)?;
        }
        Ok(())
    }

    /// Shrinks the capacity of the map as much as possible.
    pub fn shrink_to_fit(&mut self) {
        self.shrink_to(0);
    }

    /// Shrinks the capacity of the map with a lower limit.
    pub fn shrink_to(&mut self, min_capacity: usize) {
        let target = capacity_for_items(self.len.max(min_capacity));
        if target < self.slots.len() {
            self.rehash(target);
        }
    }

    fn find_slot<Q>(&self, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let (hash_lo, hash_hi) = self.hash_pair(key);
        let mask = cap - 1;
        let mut idx = (hash_lo as usize) & mask;
        for _ in 0..cap {
            match &self.slots[idx] {
                Slot::Empty => return None,
                Slot::Tombstone => {}
                Slot::Occupied {
                    hash_lo: slot_lo,
                    hash_hi: slot_hi,
                    key: slot_key,
                    ..
                } => {
                    if *slot_lo == hash_lo && *slot_hi == hash_hi && slot_key.borrow() == key {
                        return Some(idx);
                    }
                }
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    fn find_or_insert_slot(&self, hash_lo: u32, hash_hi: u32, key: &K) -> Result<usize, usize> {
        let cap = self.slots.len();
        let mask = cap - 1;
        let mut idx = (hash_lo as usize) & mask;
        let mut first_tombstone: Option<usize> = None;
        for _ in 0..cap {
            match &self.slots[idx] {
                Slot::Empty => return Err(first_tombstone.unwrap_or(idx)),
                Slot::Tombstone => {
                    if first_tombstone.is_none() {
                        first_tombstone = Some(idx);
                    }
                }
                Slot::Occupied {
                    hash_lo: slot_lo,
                    hash_hi: slot_hi,
                    key: slot_key,
                    ..
                } => {
                    if *slot_lo == hash_lo && *slot_hi == hash_hi && slot_key == key {
                        return Ok(idx);
                    }
                }
            }
            idx = (idx + 1) & mask;
        }
        Err(first_tombstone.expect("rehash guarantees at least one non-occupied slot"))
    }

    /// Returns a reference to the value corresponding to the key.
    #[inline]
    pub fn get<Q>(&self, k: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.find_slot(k)?;
        match &self.slots[idx] {
            Slot::Occupied { value, .. } => Some(value),
            _ => None,
        }
    }

    /// Returns the key-value pair corresponding to the supplied key.
    #[inline]
    pub fn get_key_value<Q>(&self, k: &Q) -> Option<(&K, &V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.find_slot(k)?;
        match &self.slots[idx] {
            Slot::Occupied { key, value, .. } => Some((key, value)),
            _ => None,
        }
    }

    /// Returns `true` if the map contains a value for the specified key.
    #[inline]
    pub fn contains_key<Q>(&self, k: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.find_slot(k).is_some()
    }

    /// Returns a mutable reference to the value corresponding to the key.
    #[inline]
    pub fn get_mut<Q>(&mut self, k: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.find_slot(k)?;
        match &mut self.slots[idx] {
            Slot::Occupied { value, .. } => Some(value),
            _ => None,
        }
    }

    /// Inserts a key-value pair into the map, returning the previous value if present.
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        self.ensure_capacity_for_one();
        let (hash_lo, hash_hi) = self.hash_pair(&k);
        match self.find_or_insert_slot(hash_lo, hash_hi, &k) {
            Ok(idx) => match &mut self.slots[idx] {
                Slot::Occupied { value, .. } => Some(mem::replace(value, v)),
                _ => unreachable!(),
            },
            Err(idx) => {
                if matches!(self.slots[idx], Slot::Tombstone) {
                    self.tombstones -= 1;
                }
                self.slots[idx] = Slot::Occupied {
                    hash_lo,
                    hash_hi,
                    key: k,
                    value: v,
                };
                self.len += 1;
                None
            }
        }
    }

    /// Removes a key from the map, returning the value at the key if it was present.
    #[inline]
    pub fn remove<Q>(&mut self, k: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.remove_entry(k).map(|(_, v)| v)
    }

    /// Removes a key from the map, returning the stored key and value if present.
    pub fn remove_entry<Q>(&mut self, k: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.find_slot(k)?;
        let prev = mem::replace(&mut self.slots[idx], Slot::Tombstone);
        self.len -= 1;
        self.tombstones += 1;
        match prev {
            Slot::Occupied { key, value, .. } => Some((key, value)),
            _ => unreachable!(),
        }
    }

    /// Gets the given key's corresponding entry in the map for in-place manipulation.
    ///
    /// Does not eagerly allocate storage for an empty or full map until a value
    /// is actually inserted through the returned [`VacantEntry`].
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V> {
        let (hash_lo, hash_hi) = self.hash_pair(&key);
        let cap = self.slots.len();
        if cap == 0 {
            return Entry::Vacant(VacantEntry {
                slots: &mut self.slots,
                len: &mut self.len,
                tombstones: &mut self.tombstones,
                index: None,
                hash_lo,
                hash_hi,
                key,
            });
        }
        match self.find_or_insert_slot(hash_lo, hash_hi, &key) {
            Ok(index) => Entry::Occupied(OccupiedEntry {
                slots: &mut self.slots,
                len: &mut self.len,
                tombstones: &mut self.tombstones,
                index,
            }),
            Err(idx) => {
                let has_room = self.len.saturating_add(self.tombstones) < max_load(cap);
                Entry::Vacant(VacantEntry {
                    slots: &mut self.slots,
                    len: &mut self.len,
                    tombstones: &mut self.tombstones,
                    index: if has_room { Some(idx) } else { None },
                    hash_lo,
                    hash_hi,
                    key,
                })
            }
        }
    }
}

/// A view into a single entry in a map, which may either be vacant or occupied.
pub enum Entry<'a, K: 'a, V: 'a> {
    /// An occupied entry.
    Occupied(OccupiedEntry<'a, K, V>),
    /// A vacant entry.
    Vacant(VacantEntry<'a, K, V>),
}

/// A view into an occupied entry in a [`HashMap`].
pub struct OccupiedEntry<'a, K: 'a, V: 'a> {
    slots: &'a mut [Slot<K, V>],
    len: &'a mut usize,
    tombstones: &'a mut usize,
    index: usize,
}

/// A view into a vacant entry in a [`HashMap`].
pub struct VacantEntry<'a, K: 'a, V: 'a> {
    slots: &'a mut Vec<Slot<K, V>>,
    len: &'a mut usize,
    tombstones: &'a mut usize,
    index: Option<usize>,
    hash_lo: u32,
    hash_hi: u32,
    key: K,
}

impl<'a, K, V> Entry<'a, K, V> {
    /// Ensures a value is in the entry by inserting the default if empty.
    #[inline]
    pub fn or_insert(self, default: V) -> &'a mut V {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(default),
        }
    }

    /// Ensures a value is in the entry by inserting the result of `default` if empty.
    #[inline]
    pub fn or_insert_with<F: FnOnce() -> V>(self, default: F) -> &'a mut V {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(default()),
        }
    }

    /// Ensures a value is in the entry by inserting the result of `default(&key)` if empty.
    #[inline]
    pub fn or_insert_with_key<F: FnOnce(&K) -> V>(self, default: F) -> &'a mut V {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let value = default(entry.key());
                entry.insert(value)
            }
        }
    }

    /// Returns a reference to this entry's key.
    #[inline]
    pub fn key(&self) -> &K {
        match self {
            Entry::Occupied(entry) => entry.key(),
            Entry::Vacant(entry) => entry.key(),
        }
    }

    /// Provides in-place mutable access to an occupied entry before any potential inserts.
    #[inline]
    pub fn and_modify<F>(mut self, f: F) -> Self
    where
        F: FnOnce(&mut V),
    {
        if let Entry::Occupied(ref mut entry) = self {
            f(entry.get_mut());
        }
        self
    }

    /// Sets the value of the entry, returning an [`OccupiedEntry`].
    #[inline]
    pub fn insert_entry(self, value: V) -> OccupiedEntry<'a, K, V> {
        match self {
            Entry::Occupied(mut entry) => {
                entry.insert(value);
                entry
            }
            Entry::Vacant(entry) => entry.insert_entry(value),
        }
    }
}

impl<'a, K, V: Default> Entry<'a, K, V> {
    /// Ensures a value is in the entry by inserting `V::default()` if empty.
    #[inline]
    pub fn or_default(self) -> &'a mut V {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(Default::default()),
        }
    }
}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for Entry<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Entry::Vacant(v) => f.debug_tuple("Entry").field(v).finish(),
            Entry::Occupied(o) => f.debug_tuple("Entry").field(o).finish(),
        }
    }
}

impl<'a, K, V> OccupiedEntry<'a, K, V> {
    /// Gets a reference to the key in the entry.
    #[inline]
    pub fn key(&self) -> &K {
        match &self.slots[self.index] {
            Slot::Occupied { key, .. } => key,
            _ => unreachable!(),
        }
    }

    /// Gets a reference to the value in the entry.
    #[inline]
    pub fn get(&self) -> &V {
        match &self.slots[self.index] {
            Slot::Occupied { value, .. } => value,
            _ => unreachable!(),
        }
    }

    /// Gets a mutable reference to the value in the entry.
    #[inline]
    pub fn get_mut(&mut self) -> &mut V {
        match &mut self.slots[self.index] {
            Slot::Occupied { value, .. } => value,
            _ => unreachable!(),
        }
    }

    /// Converts the `OccupiedEntry` into a mutable reference to the value in the entry.
    #[inline]
    pub fn into_mut(self) -> &'a mut V {
        match &mut self.slots[self.index] {
            Slot::Occupied { value, .. } => value,
            _ => unreachable!(),
        }
    }

    /// Sets the value of the entry and returns the entry's old value.
    #[inline]
    pub fn insert(&mut self, value: V) -> V {
        mem::replace(self.get_mut(), value)
    }

    /// Removes the key-value pair from the map and returns it.
    #[inline]
    pub fn remove_entry(self) -> (K, V) {
        let prev = mem::replace(&mut self.slots[self.index], Slot::Tombstone);
        *self.len -= 1;
        *self.tombstones += 1;
        match prev {
            Slot::Occupied { key, value, .. } => (key, value),
            _ => unreachable!(),
        }
    }

    /// Takes the value out of the entry and returns it.
    #[inline]
    pub fn remove(self) -> V {
        self.remove_entry().1
    }
}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for OccupiedEntry<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OccupiedEntry")
            .field("key", self.key())
            .field("value", self.get())
            .finish()
    }
}

impl<'a, K, V> VacantEntry<'a, K, V> {
    /// Gets a reference to the key that would be used when inserting a value.
    #[inline]
    pub fn key(&self) -> &K {
        &self.key
    }

    /// Takes ownership of the key.
    #[inline]
    pub fn into_key(self) -> K {
        self.key
    }

    /// Sets the value of the entry with the `VacantEntry`'s key, returning a mutable reference.
    #[inline]
    pub fn insert(self, value: V) -> &'a mut V {
        self.insert_entry(value).into_mut()
    }

    /// Sets the value of the entry with the `VacantEntry`'s key, returning an [`OccupiedEntry`].
    #[inline]
    pub fn insert_entry(self, value: V) -> OccupiedEntry<'a, K, V> {
        let index = match self.index {
            Some(idx) => idx,
            None => {
                ensure_capacity_for_one_parts(self.slots, *self.len, self.tombstones);
                find_vacant_slot(self.slots, self.hash_lo)
            }
        };
        if matches!(self.slots[index], Slot::Tombstone) {
            *self.tombstones -= 1;
        }
        self.slots[index] = Slot::Occupied {
            hash_lo: self.hash_lo,
            hash_hi: self.hash_hi,
            key: self.key,
            value,
        };
        *self.len += 1;
        OccupiedEntry {
            slots: self.slots.as_mut_slice(),
            len: self.len,
            tombstones: self.tombstones,
            index,
        }
    }
}

impl<K: fmt::Debug, V> fmt::Debug for VacantEntry<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("VacantEntry").field(self.key()).finish()
    }
}

/// An iterator over the entries of a [`HashMap`].
pub struct Iter<'a, K: 'a, V: 'a> {
    inner: crate::slice::Iter<'a, Slot<K, V>>,
    remaining: usize,
}

impl<K, V> Clone for Iter<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Iter {
            inner: self.inner.clone(),
            remaining: self.remaining,
        }
    }
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);

    #[inline]
    fn next(&mut self) -> Option<(&'a K, &'a V)> {
        for slot in self.inner.by_ref() {
            if let Slot::Occupied { key, value, .. } = slot {
                self.remaining -= 1;
                return Some((key, value));
            }
        }
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<K, V> ExactSizeIterator for Iter<'_, K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.remaining
    }
}

impl<K, V> FusedIterator for Iter<'_, K, V> {}

impl<K, V> Default for Iter<'_, K, V> {
    #[inline]
    fn default() -> Self {
        Iter {
            inner: [].iter(),
            remaining: 0,
        }
    }
}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for Iter<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

/// A mutable iterator over the entries of a [`HashMap`].
pub struct IterMut<'a, K: 'a, V: 'a> {
    inner: crate::slice::IterMut<'a, Slot<K, V>>,
    remaining: usize,
}

impl<'a, K, V> Iterator for IterMut<'a, K, V> {
    type Item = (&'a K, &'a mut V);

    #[inline]
    fn next(&mut self) -> Option<(&'a K, &'a mut V)> {
        for slot in self.inner.by_ref() {
            if let Slot::Occupied { key, value, .. } = slot {
                self.remaining -= 1;
                return Some((key, value));
            }
        }
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<K, V> ExactSizeIterator for IterMut<'_, K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.remaining
    }
}

impl<K, V> FusedIterator for IterMut<'_, K, V> {}

impl<K, V> Default for IterMut<'_, K, V> {
    #[inline]
    fn default() -> Self {
        IterMut {
            inner: [].iter_mut(),
            remaining: 0,
        }
    }
}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for IterMut<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.inner.as_slice().iter().filter_map(|slot| match slot {
                Slot::Occupied { key, value, .. } => Some((key, value)),
                _ => None,
            }))
            .finish()
    }
}

/// An owning iterator over the entries of a [`HashMap`].
pub struct IntoIter<K, V> {
    inner: crate::vec::IntoIter<Slot<K, V>>,
    remaining: usize,
}

impl<K, V> Iterator for IntoIter<K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        for slot in self.inner.by_ref() {
            if let Slot::Occupied { key, value, .. } = slot {
                self.remaining -= 1;
                return Some((key, value));
            }
        }
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<K, V> ExactSizeIterator for IntoIter<K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.remaining
    }
}

impl<K, V> FusedIterator for IntoIter<K, V> {}

impl<K, V> Default for IntoIter<K, V> {
    #[inline]
    fn default() -> Self {
        IntoIter {
            inner: Vec::new().into_iter(),
            remaining: 0,
        }
    }
}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for IntoIter<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.inner.as_slice().iter().filter_map(|slot| match slot {
                Slot::Occupied { key, value, .. } => Some((key, value)),
                _ => None,
            }))
            .finish()
    }
}

/// An iterator over the keys of a [`HashMap`].
pub struct Keys<'a, K: 'a, V: 'a> {
    inner: Iter<'a, K, V>,
}

impl<K, V> Clone for Keys<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Keys {
            inner: self.inner.clone(),
        }
    }
}

impl<'a, K, V> Iterator for Keys<'a, K, V> {
    type Item = &'a K;

    #[inline]
    fn next(&mut self) -> Option<&'a K> {
        self.inner.next().map(|(k, _)| k)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V> ExactSizeIterator for Keys<'_, K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<K, V> FusedIterator for Keys<'_, K, V> {}

impl<K, V> Default for Keys<'_, K, V> {
    #[inline]
    fn default() -> Self {
        Keys {
            inner: Iter::default(),
        }
    }
}

impl<K: fmt::Debug, V> fmt::Debug for Keys<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

/// An owning iterator over the keys of a [`HashMap`].
pub struct IntoKeys<K, V> {
    inner: IntoIter<K, V>,
}

impl<K, V> Iterator for IntoKeys<K, V> {
    type Item = K;

    #[inline]
    fn next(&mut self) -> Option<K> {
        self.inner.next().map(|(k, _)| k)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V> ExactSizeIterator for IntoKeys<K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<K, V> FusedIterator for IntoKeys<K, V> {}

impl<K, V> Default for IntoKeys<K, V> {
    #[inline]
    fn default() -> Self {
        IntoKeys {
            inner: IntoIter::default(),
        }
    }
}

impl<K: fmt::Debug, V> fmt::Debug for IntoKeys<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(
                self.inner
                    .inner
                    .as_slice()
                    .iter()
                    .filter_map(|slot| match slot {
                        Slot::Occupied { key, .. } => Some(key),
                        _ => None,
                    }),
            )
            .finish()
    }
}

/// An iterator over the values of a [`HashMap`].
pub struct Values<'a, K: 'a, V: 'a> {
    inner: Iter<'a, K, V>,
}

impl<K, V> Clone for Values<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Values {
            inner: self.inner.clone(),
        }
    }
}

impl<'a, K, V> Iterator for Values<'a, K, V> {
    type Item = &'a V;

    #[inline]
    fn next(&mut self) -> Option<&'a V> {
        self.inner.next().map(|(_, v)| v)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V> ExactSizeIterator for Values<'_, K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<K, V> FusedIterator for Values<'_, K, V> {}

impl<K, V> Default for Values<'_, K, V> {
    #[inline]
    fn default() -> Self {
        Values {
            inner: Iter::default(),
        }
    }
}

impl<K, V: fmt::Debug> fmt::Debug for Values<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

/// A mutable iterator over the values of a [`HashMap`].
pub struct ValuesMut<'a, K: 'a, V: 'a> {
    inner: IterMut<'a, K, V>,
}

impl<'a, K, V> Iterator for ValuesMut<'a, K, V> {
    type Item = &'a mut V;

    #[inline]
    fn next(&mut self) -> Option<&'a mut V> {
        self.inner.next().map(|(_, v)| v)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V> ExactSizeIterator for ValuesMut<'_, K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<K, V> FusedIterator for ValuesMut<'_, K, V> {}

impl<K, V> Default for ValuesMut<'_, K, V> {
    #[inline]
    fn default() -> Self {
        ValuesMut {
            inner: IterMut::default(),
        }
    }
}

impl<K, V: fmt::Debug> fmt::Debug for ValuesMut<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(
                self.inner
                    .inner
                    .as_slice()
                    .iter()
                    .filter_map(|slot| match slot {
                        Slot::Occupied { value, .. } => Some(value),
                        _ => None,
                    }),
            )
            .finish()
    }
}

/// An owning iterator over the values of a [`HashMap`].
pub struct IntoValues<K, V> {
    inner: IntoIter<K, V>,
}

impl<K, V> Iterator for IntoValues<K, V> {
    type Item = V;

    #[inline]
    fn next(&mut self) -> Option<V> {
        self.inner.next().map(|(_, v)| v)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V> ExactSizeIterator for IntoValues<K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<K, V> FusedIterator for IntoValues<K, V> {}

impl<K, V> Default for IntoValues<K, V> {
    #[inline]
    fn default() -> Self {
        IntoValues {
            inner: IntoIter::default(),
        }
    }
}

impl<K, V: fmt::Debug> fmt::Debug for IntoValues<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(
                self.inner
                    .inner
                    .as_slice()
                    .iter()
                    .filter_map(|slot| match slot {
                        Slot::Occupied { value, .. } => Some(value),
                        _ => None,
                    }),
            )
            .finish()
    }
}

/// A draining iterator over the entries of a [`HashMap`].
///
/// Swaps the map's backing slots with a same-capacity empty slot table up front so the map is
/// immediately empty (safe even if `Drain` is leaked via `mem::forget` or a destructor panics)
/// while preserving its allocated capacity.
pub struct Drain<'a, K: 'a, V: 'a> {
    inner: alloc_crate::vec::IntoIter<Slot<K, V>>,
    remaining: usize,
    _marker: core_crate::marker::PhantomData<&'a mut Slot<K, V>>,
}

impl<K, V> Drain<'_, K, V> {
    pub(crate) fn keys_iter(&self) -> impl Iterator<Item = &K> {
        self.inner.as_slice().iter().filter_map(|slot| match slot {
            Slot::Occupied { key, .. } => Some(key),
            _ => None,
        })
    }
}

impl<K, V> Iterator for Drain<'_, K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        if self.remaining == 0 {
            return None;
        }
        for slot in self.inner.by_ref() {
            if let Slot::Occupied { key, value, .. } = slot {
                self.remaining -= 1;
                return Some((key, value));
            }
        }
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<K, V> ExactSizeIterator for Drain<'_, K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.remaining
    }
}

impl<K, V> FusedIterator for Drain<'_, K, V> {}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for Drain<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.inner.as_slice().iter().filter_map(|slot| match slot {
                Slot::Occupied { key, value, .. } => Some((key, value)),
                _ => None,
            }))
            .finish()
    }
}

pub(crate) struct ExtractIfRaw<'a, K, V> {
    slots: &'a mut [Slot<K, V>],
    len: &'a mut usize,
    tombstones: &'a mut usize,
    index: usize,
}

impl<K, V> ExtractIfRaw<'_, K, V> {
    #[inline]
    pub(crate) fn next<F>(&mut self, mut pred: F) -> Option<(K, V)>
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        while self.index < self.slots.len() {
            let i = self.index;
            self.index += 1;
            let should_extract = match &mut self.slots[i] {
                Slot::Occupied { key, value, .. } => pred(key, value),
                Slot::Empty | Slot::Tombstone => false,
            };
            if should_extract {
                let prev = mem::replace(&mut self.slots[i], Slot::Tombstone);
                *self.len -= 1;
                *self.tombstones += 1;
                if let Slot::Occupied { key, value, .. } = prev {
                    return Some((key, value));
                }
            }
        }
        None
    }

    #[inline]
    pub(crate) fn remaining(&self) -> usize {
        *self.len
    }
}

/// A draining, filtering iterator over the entries of a [`HashMap`].
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct ExtractIf<'a, K, V, F> {
    raw: ExtractIfRaw<'a, K, V>,
    pred: F,
}

impl<K, V, F> Iterator for ExtractIf<'_, K, V, F>
where
    F: FnMut(&K, &mut V) -> bool,
{
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        self.raw.next(&mut self.pred)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.raw.remaining()))
    }
}

impl<K, V, F> FusedIterator for ExtractIf<'_, K, V, F> where F: FnMut(&K, &mut V) -> bool {}

impl<K, V, F> fmt::Debug for ExtractIf<'_, K, V, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtractIf").finish_non_exhaustive()
    }
}

impl<K: Clone, V: Clone, S: Clone> Clone for HashMap<K, V, S> {
    fn clone(&self) -> HashMap<K, V, S> {
        HashMap {
            slots: self.slots.clone(),
            len: self.len,
            tombstones: self.tombstones,
            hash_builder: self.hash_builder.clone(),
        }
    }
}

const impl<K, V, S: [const] Default> Default for HashMap<K, V, S> {
    #[inline]
    fn default() -> HashMap<K, V, S> {
        HashMap::with_hasher(S::default())
    }
}

impl<K, V, S> fmt::Debug for HashMap<K, V, S>
where
    K: fmt::Debug,
    V: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<K, V, S> PartialEq for HashMap<K, V, S>
where
    K: Eq + Hash,
    V: PartialEq,
    S: BuildHasher,
{
    fn eq(&self, other: &HashMap<K, V, S>) -> bool {
        if self.len != other.len {
            return false;
        }
        self.iter()
            .all(|(key, value)| other.get(key).is_some_and(|v| *value == *v))
    }
}

impl<K, V, S> Eq for HashMap<K, V, S>
where
    K: Eq + Hash,
    V: Eq,
    S: BuildHasher,
{
}

impl<K, Q, V, S> Index<&Q> for HashMap<K, V, S>
where
    K: Eq + Hash + Borrow<Q>,
    Q: Eq + Hash + ?Sized,
    S: BuildHasher,
{
    type Output = V;

    #[inline]
    fn index(&self, key: &Q) -> &V {
        self.get(key).expect("no entry found for key")
    }
}

impl<K, V, S> IntoIterator for HashMap<K, V, S> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V>;

    #[inline]
    fn into_iter(self) -> IntoIter<K, V> {
        IntoIter {
            inner: self.slots.into_iter(),
            remaining: self.len,
        }
    }
}

impl<'a, K, V, S> IntoIterator for &'a HashMap<K, V, S> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;

    #[inline]
    fn into_iter(self) -> Iter<'a, K, V> {
        self.iter()
    }
}

impl<'a, K, V, S> IntoIterator for &'a mut HashMap<K, V, S> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;

    #[inline]
    fn into_iter(self) -> IterMut<'a, K, V> {
        self.iter_mut()
    }
}

impl<K, V, S> FromIterator<(K, V)> for HashMap<K, V, S>
where
    K: Eq + Hash,
    S: BuildHasher + Default,
{
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> HashMap<K, V, S> {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        let mut map = HashMap::with_capacity_and_hasher(lower, S::default());
        for (k, v) in iter {
            map.insert(k, v);
        }
        map
    }
}

impl<K, V, const N: usize> From<[(K, V); N]> for HashMap<K, V, RandomState>
where
    K: Eq + Hash,
{
    fn from(arr: [(K, V); N]) -> Self {
        Self::from_iter(arr)
    }
}

impl<K, V, S> Extend<(K, V)> for HashMap<K, V, S>
where
    K: Eq + Hash,
    S: BuildHasher,
{
    fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        self.reserve(lower);
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

impl<'a, K, V, S> Extend<(&'a K, &'a V)> for HashMap<K, V, S>
where
    K: Eq + Hash + Copy,
    V: Copy,
    S: BuildHasher,
{
    fn extend<T: IntoIterator<Item = (&'a K, &'a V)>>(&mut self, iter: T) {
        for (&k, &v) in iter {
            self.insert(k, v);
        }
    }
}
