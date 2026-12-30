//! Pure-Rust dense SoA open-addressing `HashMap<K, V, S = RandomState>`, `RandomState`,
//! `DefaultHasher`, and the full `Entry` / iterator API.
//!
//! Stores probe control bytes (`Vec<u8>`), slot-to-entry indices (`Vec<u32>`), cached 32-bit
//! hashes (`Vec<u32>`), dense keys (`Vec<K>`), and dense values (`Vec<V>`) in parallel arrays
//! without `unsafe` or boxed `Slot<K, V>` enum objects, so `mires` lowers the table to flat
//! `TypedArray` / SoA columns with O(len) dense iteration and zero key/value movement on rehash.

use crate::borrow::Borrow;
use crate::cell::Cell;
use crate::fmt;
use crate::hash::{BuildHasher, Hash, Hasher};
use crate::iter::FusedIterator;
use crate::mem;
use crate::ops::Index;
use crate::vec::Vec;

const MIN_CAPACITY: usize = 8;
const MAX_TABLE_CAP: usize = 1 << 30;
const CTRL_EMPTY: u8 = 0;
const CTRL_TOMBSTONE: u8 = 1;
const CTRL_OCCUPIED_BIT: u8 = 0x80;

#[inline(always)]
const fn ctrl_tag(hash: u32) -> u8 {
    CTRL_OCCUPIED_BIT | ((hash >> 25) as u8)
}

#[inline(always)]
fn read_le_u32(bytes: &[u8], i: usize) -> u32 {
    u32::from(bytes[i])
        | (u32::from(bytes[i + 1]) << 8)
        | (u32::from(bytes[i + 2]) << 16)
        | (u32::from(bytes[i + 3]) << 24)
}

#[inline(always)]
const fn mix32(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
    x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

#[inline(always)]
const fn mix_pair(h0: u32, h1: u32, word: u32) -> (u32, u32) {
    let x = (h0 ^ word).wrapping_mul(0x9e37_79b1);
    let next_h0 = x.rotate_left(13).wrapping_mul(0x85eb_ca6b);
    let y = (h1.rotate_left(11) ^ word).wrapping_mul(0xc2b2_ae35);
    let next_h1 = y ^ (y >> 15);
    (next_h0, next_h1)
}

#[inline(always)]
fn hash_bytes_state(mut h0: u32, mut h1: u32, bytes: &[u8]) -> (u32, u32) {
    let len = bytes.len();
    let mut i = 0usize;
    while i + 4 <= len {
        let word = read_le_u32(bytes, i);
        (h0, h1) = mix_pair(h0, h1, word);
        i += 4;
    }
    let rem = len - i;
    if rem > 0 {
        let mut tail = u32::from(bytes[i]);
        if rem > 1 {
            tail |= u32::from(bytes[i + 1]) << 8;
        }
        if rem > 2 {
            tail |= u32::from(bytes[i + 2]) << 16;
        }
        tail |= (rem as u32) << 24;
        (h0, h1) = mix_pair(h0, h1, tail);
    }
    let len_word = (len as u32).wrapping_add(0x27d4_eb2d);
    mix_pair(h0, h1, len_word)
}

/// Fast 32-bit Smi-native keyed hasher backed by two `u32` accumulators so
/// `mires` scalarizes it into two JS locals with zero `BigInt` or heap allocations.
#[derive(Clone, Debug)]
pub struct DefaultHasher {
    h0: u32,
    h1: u32,
}

impl DefaultHasher {
    /// Creates a new `DefaultHasher` initialized with zero keys.
    #[must_use]
    #[inline]
    pub fn new() -> DefaultHasher {
        Self::new_with_key_words(0, 0)
    }

    #[must_use]
    #[inline]
    pub(crate) fn new_with_keys(k0: u64, k1: u64) -> DefaultHasher {
        let w0 = (k0 as u32) ^ ((k0 >> 32) as u32).rotate_left(13);
        let w1 = (k1 as u32) ^ ((k1 >> 32) as u32).rotate_left(17);
        Self::new_with_key_words(w0, w1)
    }

    #[must_use]
    #[inline(always)]
    fn new_with_key_words(k0: u32, k1: u32) -> DefaultHasher {
        DefaultHasher {
            h0: k0 ^ 0x9e37_79b9,
            h1: k1 ^ 0x85eb_ca6b,
        }
    }

    #[inline(always)]
    fn mix_word(&mut self, word: u32) {
        let (h0, h1) = mix_pair(self.h0, self.h1, word);
        self.h0 = h0;
        self.h1 = h1;
    }

    #[inline(always)]
    fn finish_pair(&self) -> (u32, u32) {
        let lo = mix32(self.h0 ^ self.h1.rotate_left(17));
        let hi = mix32(self.h1 ^ lo.rotate_left(11));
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
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (h0, h1) = hash_bytes_state(self.h0, self.h1, bytes);
        self.h0 = h0;
        self.h1 = h1;
    }

    #[inline]
    fn write_str(&mut self, s: &str) {
        // Matches `self.write(s.as_bytes()); self.write_u8(0xff);` bit-for-bit in a single
        // fused accumulator pass without extra `self.h0`/`self.h1` reloads.
        let (h0, h1) = hash_bytes_state(self.h0, self.h1, s.as_bytes());
        let (h0, h1) = mix_pair(h0, h1, u32::from(0xffu8).wrapping_add(0x100));
        self.h0 = h0;
        self.h1 = h1;
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.mix_word(u32::from(i).wrapping_add(0x100));
    }

    #[inline(always)]
    fn write_u16(&mut self, i: u16) {
        self.mix_word(u32::from(i).wrapping_add(0x1_0000));
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.mix_word(i);
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.mix_word(i as u32);
        self.mix_word((i >> 32) as u32);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        #[cfg(target_pointer_width = "32")]
        {
            self.mix_word(i as u32);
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

/// The default [`BuildHasher`] used by [`HashMap`] and [`crate::collections::HashSet`].
#[derive(Clone, Debug)]
pub struct RandomState {
    k0: u32,
    k1: u32,
}

impl RandomState {
    /// Constructs a new `RandomState` seeded with distinct keys.
    ///
    /// Lazily seeds the process-wide state once from the host WebCrypto CSPRNG
    /// (`__rt.js_getrandom_bytes`) and falls back cleanly to a deterministic
    /// counter when WebCrypto is unavailable, avoiding per-map CSPRNG overhead.
    #[must_use]
    #[inline]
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
        let lo = SEED_STATE.lo.get().wrapping_add(0x9e37_79b9);
        SEED_STATE.lo.set(lo);
        let hi = SEED_STATE.hi.get();
        let k0 = mix32(lo ^ hi);
        let k1 = mix32(hi.wrapping_add(lo.wrapping_mul(0x85eb_ca6b)));
        RandomState { k0, k1 }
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

    #[inline(always)]
    fn build_hasher(&self) -> DefaultHasher {
        DefaultHasher::new_with_key_words(self.k0, self.k1)
    }
}

/// A hash map implemented with safe dense-SoA open addressing and linear probing.
pub struct HashMap<K, V, S = RandomState> {
    ctrl: Vec<u8>,
    slots: Vec<u32>,
    hashes: Vec<u32>,
    pub(crate) keys: Vec<K>,
    vals: Vec<V>,
    tombstones: usize,
    hash_builder: S,
}

#[inline(always)]
fn make_hash<Q: Hash + ?Sized, S: BuildHasher>(hash_builder: &S, val: &Q) -> u32 {
    let mut state = hash_builder.build_hasher();
    val.hash(&mut state);
    let h = state.finish();
    (h as u32) ^ ((h >> 32) as u32)
}

#[inline(always)]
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
    let cap = needed.max(MIN_CAPACITY).checked_next_power_of_two()?;
    (cap <= MAX_TABLE_CAP).then_some(cap)
}

#[inline]
fn capacity_for_items(items: usize) -> usize {
    try_capacity_for_items(items).expect("HashMap capacity overflow")
}

fn try_rehash_table(
    ctrl: &mut Vec<u8>,
    slots: &mut Vec<u32>,
    hashes: &[u32],
    tombstones: &mut usize,
    new_cap: usize,
) -> Result<(), crate::collections::TryReserveError> {
    if new_cap == 0 {
        ctrl.clear();
        ctrl.shrink_to_fit();
        slots.clear();
        slots.shrink_to_fit();
        *tombstones = 0;
        return Ok(());
    }
    let mut new_ctrl = Vec::new();
    new_ctrl.try_reserve_exact(new_cap)?;
    new_ctrl.resize(new_cap, CTRL_EMPTY);
    let mut new_slots = Vec::new();
    new_slots.try_reserve_exact(new_cap)?;
    new_slots.resize(new_cap, 0u32);

    let mask = new_cap - 1;
    let ctrl_slice = &mut new_ctrl[..new_cap];
    let slots_slice = &mut new_slots[..new_cap];
    for (entry_idx, &h) in hashes.iter().enumerate() {
        let mut idx = (h as usize) & mask;
        while ctrl_slice[idx] != CTRL_EMPTY {
            idx = (idx + 1) & mask;
        }
        ctrl_slice[idx] = ctrl_tag(h);
        slots_slice[idx] = entry_idx as u32;
    }
    *ctrl = new_ctrl;
    *slots = new_slots;
    *tombstones = 0;
    Ok(())
}

fn rehash_table(
    ctrl: &mut Vec<u8>,
    slots: &mut Vec<u32>,
    hashes: &[u32],
    tombstones: &mut usize,
    new_cap: usize,
) {
    if new_cap == 0 {
        ctrl.clear();
        ctrl.shrink_to_fit();
        slots.clear();
        slots.shrink_to_fit();
        *tombstones = 0;
        return;
    }
    let mut new_ctrl = alloc_crate::vec![CTRL_EMPTY; new_cap];
    let mut new_slots = alloc_crate::vec![0u32; new_cap];
    let mask = new_cap - 1;
    let ctrl_slice = &mut new_ctrl[..new_cap];
    let slots_slice = &mut new_slots[..new_cap];
    for (entry_idx, &h) in hashes.iter().enumerate() {
        let mut idx = (h as usize) & mask;
        while ctrl_slice[idx] != CTRL_EMPTY {
            idx = (idx + 1) & mask;
        }
        ctrl_slice[idx] = ctrl_tag(h);
        slots_slice[idx] = entry_idx as u32;
    }
    *ctrl = new_ctrl;
    *slots = new_slots;
    *tombstones = 0;
}

#[inline]
fn ensure_capacity_for_one_parts(
    ctrl: &mut Vec<u8>,
    slots: &mut Vec<u32>,
    hashes: &[u32],
    tombstones: &mut usize,
) {
    let cap = ctrl.len();
    if cap == 0 {
        rehash_table(ctrl, slots, hashes, tombstones, MIN_CAPACITY);
        return;
    }
    let len = hashes.len();
    let used = len.saturating_add(*tombstones);
    if used >= max_load(cap) {
        let new_cap = if len < (cap >> 1) {
            cap
        } else {
            let next = cap.checked_mul(2).expect("HashMap capacity overflow");
            if next > MAX_TABLE_CAP {
                panic!("HashMap capacity overflow");
            }
            next
        };
        rehash_table(ctrl, slots, hashes, tombstones, new_cap);
    }
}

#[inline]
fn find_vacant_slot(ctrl: &[u8], hash: u32) -> usize {
    let cap = ctrl.len();
    if cap == 0 {
        unreachable!("rehash guarantees a non-empty table");
    }
    let mask = cap - 1;
    let mut idx = (hash as usize) & mask;
    for _ in 0..cap {
        if ctrl[idx] < CTRL_OCCUPIED_BIT {
            return idx;
        }
        idx = (idx + 1) & mask;
    }
    unreachable!("rehash guarantees at least one non-occupied slot")
}

#[inline]
fn find_slot_for_entry(ctrl: &[u8], slots: &[u32], hash: u32, entry_idx: usize) -> usize {
    let cap = ctrl.len();
    if cap == 0 {
        unreachable!("every dense entry lives in a non-empty table");
    }
    let slots = &slots[..cap];
    let mask = cap - 1;
    let tag = ctrl_tag(hash);
    let target = entry_idx as u32;
    let mut idx = (hash as usize) & mask;
    for _ in 0..cap {
        if ctrl[idx] == tag && slots[idx] == target {
            return idx;
        }
        idx = (idx + 1) & mask;
    }
    unreachable!("every dense entry has a matching occupied slot")
}

#[expect(
    clippy::too_many_arguments,
    reason = "split-borrow dense SoA removal keeps Entry and ExtractIfRaw 100% safe without unsafe"
)]
#[inline]
fn remove_at<K, V>(
    ctrl: &mut [u8],
    slots: &mut [u32],
    hashes: &mut Vec<u32>,
    keys: &mut Vec<K>,
    vals: &mut Vec<V>,
    tombstones: &mut usize,
    slot_idx: usize,
    entry_idx: usize,
) -> (K, V) {
    ctrl[slot_idx] = CTRL_TOMBSTONE;
    *tombstones += 1;
    let last = keys.len() - 1;
    let _ = hashes.swap_remove(entry_idx);
    let old_k = keys.swap_remove(entry_idx);
    let old_v = vals.swap_remove(entry_idx);
    if entry_idx != last {
        let moved_hash = hashes[entry_idx];
        let moved_slot = find_slot_for_entry(ctrl, slots, moved_hash, last);
        slots[moved_slot] = entry_idx as u32;
    }
    (old_k, old_v)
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
            ctrl: Vec::new(),
            slots: Vec::new(),
            hashes: Vec::new(),
            keys: Vec::new(),
            vals: Vec::new(),
            tombstones: 0,
            hash_builder,
        }
    }

    /// Creates an empty `HashMap` with at least the specified capacity and hash builder.
    #[must_use]
    pub fn with_capacity_and_hasher(capacity: usize, hash_builder: S) -> HashMap<K, V, S> {
        let cap = capacity_for_items(capacity);
        if cap == 0 {
            return HashMap::with_hasher(hash_builder);
        }
        HashMap {
            ctrl: alloc_crate::vec![CTRL_EMPTY; cap],
            slots: alloc_crate::vec![0u32; cap],
            hashes: Vec::with_capacity(capacity),
            keys: Vec::with_capacity(capacity),
            vals: Vec::with_capacity(capacity),
            tombstones: 0,
            hash_builder,
        }
    }

    /// Returns the number of elements the map can hold without reallocating.
    #[must_use]
    #[inline]
    pub fn capacity(&self) -> usize {
        max_load(self.ctrl.len())
    }

    /// Returns the number of elements in the map.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Returns `true` if the map contains no elements.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Returns a reference to the map's [`BuildHasher`].
    #[must_use]
    #[inline]
    pub fn hasher(&self) -> &S {
        &self.hash_builder
    }

    /// Clears the map, removing all key-value pairs while keeping allocated storage.
    pub fn clear(&mut self) {
        if self.keys.is_empty() && self.tombstones == 0 {
            return;
        }
        self.ctrl.fill(CTRL_EMPTY);
        self.hashes.clear();
        self.keys.clear();
        self.vals.clear();
        self.tombstones = 0;
    }

    /// An iterator visiting all key-value pairs in arbitrary order.
    #[inline]
    pub fn iter(&self) -> Iter<'_, K, V> {
        let len = self.keys.len().min(self.vals.len());
        Iter {
            keys: &self.keys[..len],
            vals: &self.vals[..len],
            index: 0,
        }
    }

    /// An iterator visiting all key-value pairs in arbitrary order, with mutable references to values.
    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        let len = self.keys.len().min(self.vals.len());
        IterMut {
            keys: &self.keys[..len],
            vals: self.vals[..len].iter_mut(),
            index: 0,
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
        if !self.keys.is_empty() || self.tombstones > 0 {
            self.ctrl.fill(CTRL_EMPTY);
            self.tombstones = 0;
            self.hashes.clear();
        }
        let keys = mem::take(&mut self.keys);
        let vals = mem::take(&mut self.vals);
        Drain {
            keys: keys.into_iter(),
            vals: vals.into_iter(),
            _marker: core_crate::marker::PhantomData,
        }
    }

    #[inline]
    pub(crate) fn remove_dense_entry_at(&mut self, entry_idx: usize) {
        let slot_idx =
            find_slot_for_entry(&self.ctrl, &self.slots, self.hashes[entry_idx], entry_idx);
        drop(remove_at(
            &mut self.ctrl,
            &mut self.slots,
            &mut self.hashes,
            &mut self.keys,
            &mut self.vals,
            &mut self.tombstones,
            slot_idx,
            entry_idx,
        ));
    }

    /// Retains only the elements specified by the predicate.
    #[inline(never)]
    pub fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        let mut i = 0;
        while i < self.keys.len() {
            if f(&self.keys[i], &mut self.vals[i]) {
                i += 1;
            } else {
                self.remove_dense_entry_at(i);
            }
        }
    }

    #[inline]
    pub(crate) fn extract_if_raw(&mut self) -> ExtractIfRaw<'_, K, V> {
        ExtractIfRaw {
            ctrl: self.ctrl.as_mut_slice(),
            slots: self.slots.as_mut_slice(),
            hashes: &mut self.hashes,
            keys: &mut self.keys,
            vals: &mut self.vals,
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
    #[inline(always)]
    fn hash_key<Q: Hash + ?Sized>(&self, key: &Q) -> u32 {
        make_hash(&self.hash_builder, key)
    }

    fn rehash(&mut self, new_cap: usize) {
        rehash_table(
            &mut self.ctrl,
            &mut self.slots,
            &self.hashes,
            &mut self.tombstones,
            new_cap,
        );
    }

    #[inline]
    fn ensure_capacity_for_one(&mut self) {
        ensure_capacity_for_one_parts(
            &mut self.ctrl,
            &mut self.slots,
            &self.hashes,
            &mut self.tombstones,
        );
    }

    /// Reserves capacity for at least `additional` more elements.
    pub fn reserve(&mut self, additional: usize) {
        let len = self.keys.len();
        let total = len
            .checked_add(additional)
            .expect("HashMap capacity overflow");
        let needed_cap = capacity_for_items(total);
        let cap = self.ctrl.len();
        if needed_cap > cap {
            self.rehash(needed_cap);
        } else if self.tombstones > 0
            && len
                .saturating_add(self.tombstones)
                .saturating_add(additional)
                > max_load(cap)
        {
            self.rehash(cap);
        }
        self.hashes.reserve(additional);
        self.keys.reserve(additional);
        self.vals.reserve(additional);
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
        let len = self.keys.len();
        let total = len.checked_add(additional).ok_or_else(overflow)?;
        let needed_cap = try_capacity_for_items(total).ok_or_else(overflow)?;
        let cap = self.ctrl.len();
        if needed_cap > cap {
            try_rehash_table(
                &mut self.ctrl,
                &mut self.slots,
                &self.hashes,
                &mut self.tombstones,
                needed_cap,
            )?;
        } else if self.tombstones > 0
            && len
                .saturating_add(self.tombstones)
                .saturating_add(additional)
                > max_load(cap)
        {
            try_rehash_table(
                &mut self.ctrl,
                &mut self.slots,
                &self.hashes,
                &mut self.tombstones,
                cap,
            )?;
        }
        self.hashes.try_reserve(additional)?;
        self.keys.try_reserve(additional)?;
        self.vals.try_reserve(additional)?;
        Ok(())
    }

    /// Shrinks the capacity of the map as much as possible.
    pub fn shrink_to_fit(&mut self) {
        self.shrink_to(0);
    }

    /// Shrinks the capacity of the map with a lower limit.
    pub fn shrink_to(&mut self, min_capacity: usize) {
        let min_items = self.keys.len().max(min_capacity);
        let target = capacity_for_items(min_items);
        if target < self.ctrl.len() {
            self.rehash(target);
        }
        self.hashes.shrink_to(min_items);
        self.keys.shrink_to(min_items);
        self.vals.shrink_to(min_items);
    }

    #[inline]
    fn find_slot_and_entry<Q>(&self, key: &Q) -> Option<(usize, usize)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let ctrl = self.ctrl.as_slice();
        let cap = ctrl.len();
        if cap == 0 {
            return None;
        }
        let slots = &self.slots[..cap];
        let hashes = self.hashes.as_slice();
        let keys = &self.keys[..hashes.len()];
        let hash = self.hash_key(key);
        let tag = ctrl_tag(hash);
        let mask = cap - 1;
        let mut idx = (hash as usize) & mask;
        for _ in 0..cap {
            let c = ctrl[idx];
            if c == CTRL_EMPTY {
                return None;
            }
            if c == tag {
                let entry_idx = slots[idx] as usize;
                if hashes[entry_idx] == hash && keys[entry_idx].borrow() == key {
                    return Some((idx, entry_idx));
                }
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    #[inline]
    fn find_or_insert_slot(&self, hash: u32, key: &K) -> Result<(usize, usize), usize> {
        let ctrl = self.ctrl.as_slice();
        let cap = ctrl.len();
        if cap == 0 {
            unreachable!("find_or_insert_slot requires a non-empty table");
        }
        let slots = &self.slots[..cap];
        let hashes = self.hashes.as_slice();
        let keys = &self.keys[..hashes.len()];
        let tag = ctrl_tag(hash);
        let mask = cap - 1;
        let mut idx = (hash as usize) & mask;
        let mut first_tombstone: Option<usize> = None;
        for _ in 0..cap {
            let c = ctrl[idx];
            if c == CTRL_EMPTY {
                return Err(first_tombstone.unwrap_or(idx));
            }
            if c == CTRL_TOMBSTONE {
                if first_tombstone.is_none() {
                    first_tombstone = Some(idx);
                }
            } else if c == tag {
                let entry_idx = slots[idx] as usize;
                if hashes[entry_idx] == hash && &keys[entry_idx] == key {
                    return Ok((idx, entry_idx));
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
        let (_, entry_idx) = self.find_slot_and_entry(k)?;
        Some(&self.vals[entry_idx])
    }

    /// Returns the key-value pair corresponding to the supplied key.
    #[inline]
    pub fn get_key_value<Q>(&self, k: &Q) -> Option<(&K, &V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let (_, entry_idx) = self.find_slot_and_entry(k)?;
        Some((&self.keys[entry_idx], &self.vals[entry_idx]))
    }

    /// Returns `true` if the map contains a value for the specified key.
    #[inline]
    pub fn contains_key<Q>(&self, k: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.find_slot_and_entry(k).is_some()
    }

    /// Returns a mutable reference to the value corresponding to the key.
    #[inline]
    pub fn get_mut<Q>(&mut self, k: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let (_, entry_idx) = self.find_slot_and_entry(k)?;
        Some(&mut self.vals[entry_idx])
    }

    /// Inserts a key-value pair into the map, returning the previous value if present.
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        self.ensure_capacity_for_one();
        let hash = self.hash_key(&k);
        match self.find_or_insert_slot(hash, &k) {
            Ok((_, entry_idx)) => Some(mem::replace(&mut self.vals[entry_idx], v)),
            Err(slot_idx) => {
                if self.ctrl[slot_idx] == CTRL_TOMBSTONE {
                    self.tombstones -= 1;
                }
                let entry_idx = self.keys.len();
                self.hashes.push(hash);
                self.keys.push(k);
                self.vals.push(v);
                self.ctrl[slot_idx] = ctrl_tag(hash);
                self.slots[slot_idx] = entry_idx as u32;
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
        let (slot_idx, entry_idx) = self.find_slot_and_entry(k)?;
        Some(remove_at(
            &mut self.ctrl,
            &mut self.slots,
            &mut self.hashes,
            &mut self.keys,
            &mut self.vals,
            &mut self.tombstones,
            slot_idx,
            entry_idx,
        ))
    }

    /// Gets the given key's corresponding entry in the map for in-place manipulation.
    ///
    /// Does not eagerly allocate storage for an empty or full map until a value
    /// is actually inserted through the returned [`VacantEntry`].
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V> {
        let hash = self.hash_key(&key);
        let cap = self.ctrl.len();
        if cap == 0 {
            return Entry::Vacant(VacantEntry {
                ctrl: &mut self.ctrl,
                slots: &mut self.slots,
                hashes: &mut self.hashes,
                keys: &mut self.keys,
                vals: &mut self.vals,
                tombstones: &mut self.tombstones,
                slot_idx: None,
                hash,
                key,
            });
        }
        match self.find_or_insert_slot(hash, &key) {
            Ok((slot_idx, entry_idx)) => Entry::Occupied(OccupiedEntry {
                ctrl: &mut self.ctrl,
                slots: &mut self.slots,
                hashes: &mut self.hashes,
                keys: &mut self.keys,
                vals: &mut self.vals,
                tombstones: &mut self.tombstones,
                slot_idx,
                entry_idx,
            }),
            Err(slot_idx) => {
                let has_room = self.keys.len().saturating_add(self.tombstones) < max_load(cap);
                Entry::Vacant(VacantEntry {
                    ctrl: &mut self.ctrl,
                    slots: &mut self.slots,
                    hashes: &mut self.hashes,
                    keys: &mut self.keys,
                    vals: &mut self.vals,
                    tombstones: &mut self.tombstones,
                    slot_idx: if has_room { Some(slot_idx) } else { None },
                    hash,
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
    ctrl: &'a mut [u8],
    slots: &'a mut [u32],
    hashes: &'a mut Vec<u32>,
    keys: &'a mut Vec<K>,
    vals: &'a mut Vec<V>,
    tombstones: &'a mut usize,
    slot_idx: usize,
    entry_idx: usize,
}

/// A view into a vacant entry in a [`HashMap`].
pub struct VacantEntry<'a, K: 'a, V: 'a> {
    ctrl: &'a mut Vec<u8>,
    slots: &'a mut Vec<u32>,
    hashes: &'a mut Vec<u32>,
    keys: &'a mut Vec<K>,
    vals: &'a mut Vec<V>,
    tombstones: &'a mut usize,
    slot_idx: Option<usize>,
    hash: u32,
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
        &self.keys[self.entry_idx]
    }

    /// Gets a reference to the value in the entry.
    #[inline]
    pub fn get(&self) -> &V {
        &self.vals[self.entry_idx]
    }

    /// Gets a mutable reference to the value in the entry.
    #[inline]
    pub fn get_mut(&mut self) -> &mut V {
        &mut self.vals[self.entry_idx]
    }

    /// Converts the `OccupiedEntry` into a mutable reference to the value in the entry.
    #[inline]
    pub fn into_mut(self) -> &'a mut V {
        &mut self.vals[self.entry_idx]
    }

    /// Sets the value of the entry and returns the entry's old value.
    #[inline]
    pub fn insert(&mut self, value: V) -> V {
        mem::replace(&mut self.vals[self.entry_idx], value)
    }

    /// Removes the key-value pair from the map and returns it.
    #[inline]
    pub fn remove_entry(self) -> (K, V) {
        remove_at(
            self.ctrl,
            self.slots,
            self.hashes,
            self.keys,
            self.vals,
            self.tombstones,
            self.slot_idx,
            self.entry_idx,
        )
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
        let slot_idx = match self.slot_idx {
            Some(idx) => idx,
            None => {
                ensure_capacity_for_one_parts(self.ctrl, self.slots, self.hashes, self.tombstones);
                find_vacant_slot(self.ctrl, self.hash)
            }
        };
        if self.ctrl[slot_idx] == CTRL_TOMBSTONE {
            *self.tombstones -= 1;
        }
        let entry_idx = self.keys.len();
        self.hashes.push(self.hash);
        self.keys.push(self.key);
        self.vals.push(value);
        self.ctrl[slot_idx] = ctrl_tag(self.hash);
        self.slots[slot_idx] = entry_idx as u32;
        OccupiedEntry {
            ctrl: self.ctrl.as_mut_slice(),
            slots: self.slots.as_mut_slice(),
            hashes: self.hashes,
            keys: self.keys,
            vals: self.vals,
            tombstones: self.tombstones,
            slot_idx,
            entry_idx,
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
    keys: &'a [K],
    vals: &'a [V],
    index: usize,
}

impl<K, V> Clone for Iter<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Iter {
            keys: self.keys,
            vals: self.vals,
            index: self.index,
        }
    }
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);

    #[inline]
    fn next(&mut self) -> Option<(&'a K, &'a V)> {
        let i = self.index;
        if i < self.keys.len() && i < self.vals.len() {
            self.index = i + 1;
            Some((&self.keys[i], &self.vals[i]))
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.keys.len().saturating_sub(self.index);
        (len, Some(len))
    }
}

impl<K, V> ExactSizeIterator for Iter<'_, K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.keys.len().saturating_sub(self.index)
    }
}

impl<K, V> FusedIterator for Iter<'_, K, V> {}

impl<K, V> Default for Iter<'_, K, V> {
    #[inline]
    fn default() -> Self {
        Iter {
            keys: &[],
            vals: &[],
            index: 0,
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
    keys: &'a [K],
    vals: crate::slice::IterMut<'a, V>,
    index: usize,
}

impl<'a, K, V> Iterator for IterMut<'a, K, V> {
    type Item = (&'a K, &'a mut V);

    #[inline]
    fn next(&mut self) -> Option<(&'a K, &'a mut V)> {
        let v = self.vals.next()?;
        let i = self.index;
        self.index = i + 1;
        Some((&self.keys[i], v))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.vals.size_hint()
    }
}

impl<K, V> ExactSizeIterator for IterMut<'_, K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.vals.len()
    }
}

impl<K, V> FusedIterator for IterMut<'_, K, V> {}

impl<K, V> Default for IterMut<'_, K, V> {
    #[inline]
    fn default() -> Self {
        IterMut {
            keys: &[],
            vals: [].iter_mut(),
            index: 0,
        }
    }
}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for IterMut<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(
                self.keys[self.index..]
                    .iter()
                    .zip(self.vals.as_slice().iter()),
            )
            .finish()
    }
}

/// An owning iterator over the entries of a [`HashMap`].
pub struct IntoIter<K, V> {
    keys: crate::vec::IntoIter<K>,
    vals: crate::vec::IntoIter<V>,
}

impl<K, V> Iterator for IntoIter<K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        let k = self.keys.next()?;
        let v = self.vals.next()?;
        Some((k, v))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.keys.size_hint()
    }
}

impl<K, V> ExactSizeIterator for IntoIter<K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.keys.len()
    }
}

impl<K, V> FusedIterator for IntoIter<K, V> {}

impl<K, V> Default for IntoIter<K, V> {
    #[inline]
    fn default() -> Self {
        IntoIter {
            keys: Vec::new().into_iter(),
            vals: Vec::new().into_iter(),
        }
    }
}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for IntoIter<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.keys.as_slice().iter().zip(self.vals.as_slice().iter()))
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
        let i = self.inner.index;
        if i < self.inner.keys.len() {
            self.inner.index = i + 1;
            Some(&self.inner.keys[i])
        } else {
            None
        }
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
        if mem::needs_drop::<V>() {
            self.inner.next().map(|(k, _)| k)
        } else {
            self.inner.keys.next()
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.keys.size_hint()
    }
}

impl<K, V> ExactSizeIterator for IntoKeys<K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.keys.len()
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
        f.debug_list().entries(self.inner.keys.as_slice()).finish()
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
        let i = self.inner.index;
        if i < self.inner.vals.len() {
            self.inner.index = i + 1;
            Some(&self.inner.vals[i])
        } else {
            None
        }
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
        self.inner.vals.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.vals.size_hint()
    }
}

impl<K, V> ExactSizeIterator for ValuesMut<'_, K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.vals.len()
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
        f.debug_list().entries(self.inner.vals.as_slice()).finish()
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
        if mem::needs_drop::<K>() {
            self.inner.next().map(|(_, v)| v)
        } else {
            self.inner.vals.next()
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.vals.size_hint()
    }
}

impl<K, V> ExactSizeIterator for IntoValues<K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.vals.len()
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
        f.debug_list().entries(self.inner.vals.as_slice()).finish()
    }
}

/// A draining iterator over the entries of a [`HashMap`].
///
/// Clears the probe table and moves the dense entry vectors out up front so the map is
/// immediately empty (safe even if `Drain` is leaked via `mem::forget` or a destructor panics)
/// while preserving its probe-table capacity.
pub struct Drain<'a, K: 'a, V: 'a> {
    keys: alloc_crate::vec::IntoIter<K>,
    vals: alloc_crate::vec::IntoIter<V>,
    _marker: core_crate::marker::PhantomData<&'a mut (K, V)>,
}

impl<K, V> Drain<'_, K, V> {
    pub(crate) fn keys_iter(&self) -> impl Iterator<Item = &K> {
        self.keys.as_slice().iter()
    }
}

impl<K> Drain<'_, K, ()> {
    #[inline]
    pub(crate) fn next_key(&mut self) -> Option<K> {
        self.keys.next()
    }
}

impl<K, V> Iterator for Drain<'_, K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        let k = self.keys.next()?;
        let v = self.vals.next()?;
        Some((k, v))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.keys.size_hint()
    }
}

impl<K, V> ExactSizeIterator for Drain<'_, K, V> {
    #[inline]
    fn len(&self) -> usize {
        self.keys.len()
    }
}

impl<K, V> FusedIterator for Drain<'_, K, V> {}

impl<K: fmt::Debug, V: fmt::Debug> fmt::Debug for Drain<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.keys.as_slice().iter().zip(self.vals.as_slice().iter()))
            .finish()
    }
}

pub(crate) struct ExtractIfRaw<'a, K, V> {
    ctrl: &'a mut [u8],
    slots: &'a mut [u32],
    hashes: &'a mut Vec<u32>,
    keys: &'a mut Vec<K>,
    vals: &'a mut Vec<V>,
    tombstones: &'a mut usize,
    index: usize,
}

impl<K, V> ExtractIfRaw<'_, K, V> {
    #[inline]
    pub(crate) fn next<F>(&mut self, mut pred: F) -> Option<(K, V)>
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        while self.index < self.keys.len() {
            let i = self.index;
            if pred(&self.keys[i], &mut self.vals[i]) {
                let slot_idx = find_slot_for_entry(self.ctrl, self.slots, self.hashes[i], i);
                return Some(remove_at(
                    self.ctrl,
                    self.slots,
                    self.hashes,
                    self.keys,
                    self.vals,
                    self.tombstones,
                    slot_idx,
                    i,
                ));
            }
            self.index += 1;
        }
        None
    }

    #[inline]
    pub(crate) fn remaining(&self) -> usize {
        self.keys.len().saturating_sub(self.index)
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
            ctrl: self.ctrl.clone(),
            slots: self.slots.clone(),
            hashes: self.hashes.clone(),
            keys: self.keys.clone(),
            vals: self.vals.clone(),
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
        if self.len() != other.len() {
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
            keys: self.keys.into_iter(),
            vals: self.vals.into_iter(),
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
