//! Epoch-stamped function table (`FuncTable<S>`) and freshness guards (`IrEpoch`, `AtEpoch<T>`).
//!
//! Whole-program analyses (`Callgraph`, `EffectsSummaries`, heap/escape plans, etc.) become stale
//! whenever any function body in the lane changes. [`FuncTable`] pairs the deterministic
//! `BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>` with a monotonic [`IrEpoch`] and a dirty
//! [`BTreeSet<JsName>`] of touched functions, advancing both automatically on every mutation.
//!
//! Keeping [`FuncTable`] strictly separate from the immutable/item-level `LinkTable` lets passes
//! split-borrow `&LinkTable` while mutating `&mut FuncTable<S>`, and lets cached analyses tagged
//! with [`AtEpoch`] fail loudly if read past an IR mutation unless the caller explicitly opts into
//! [`AtEpoch::as_conservative_stale`].

use std::collections::btree_map::{Iter, Keys};
use std::collections::{BTreeMap, BTreeSet};

use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::repr::{AnyStage, VerifiedFunc};

/// Monotonic revision counter incremented on every mutation to a [`FuncTable`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct IrEpoch(u64);

impl IrEpoch {
    /// Epoch of a freshly constructed [`FuncTable`] before any mutation.
    pub const INITIAL: Self = Self(0);

    /// Advances to the next strictly greater epoch, panicking on `u64::MAX` overflow so epochs
    /// can never wrap back to an already-observed revision.
    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        assert!(self.0 < u64::MAX, "IrEpoch overflow");
        Self(self.0 + 1)
    }

    /// Raw numeric epoch value, for diagnostics and deterministic logging.
    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Analysis result stamped with the [`IrEpoch`] at which it was computed.
///
/// Fields are private so callers cannot read the inner value without either proving freshness
/// against the current [`FuncTable::epoch`] ([`Self::get_fresh`] / [`Self::expect_fresh`]) or
/// explicitly acknowledging conservative staleness ([`Self::as_conservative_stale`]).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AtEpoch<T> {
    epoch: IrEpoch,
    value: T,
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "Wave B2 driver/o_group FuncTable adoption")
)]
impl<T> AtEpoch<T> {
    /// Stamps `value` with the [`IrEpoch`] of the IR it was computed from.
    #[inline]
    pub const fn new(epoch: IrEpoch, value: T) -> Self {
        Self { epoch, value }
    }

    /// The [`IrEpoch`] at which this value was computed.
    #[inline]
    pub const fn epoch(&self) -> IrEpoch {
        self.epoch
    }

    /// Returns `true` iff this value matches `current`.
    #[inline]
    pub const fn is_fresh(&self, current: IrEpoch) -> bool {
        self.epoch.as_u64() == current.as_u64()
    }

    /// Borrows the inner value iff its stamped epoch matches `current`.
    #[inline]
    pub fn get_fresh(&self, current: IrEpoch) -> Option<&T> {
        self.is_fresh(current).then_some(&self.value)
    }

    /// Borrows the inner value, panicking loudly with `label` if `current` has advanced past the
    /// stamped epoch.
    #[inline]
    pub fn expect_fresh(&self, current: IrEpoch, label: &str) -> &T {
        assert!(
            self.is_fresh(current),
            "stale analysis `{label}`: computed at epoch {}, current IR epoch is {}",
            self.epoch.as_u64(),
            current.as_u64(),
        );
        &self.value
    }

    /// Explicit opt-in for analyses whose sound over-approximation remains valid even after
    /// subsequent IR mutations (e.g. monotone escape/effect upper bounds).
    #[inline]
    pub const fn as_conservative_stale(&self) -> &T {
        &self.value
    }

    /// Transforms the inner value while preserving its stamped [`IrEpoch`].
    #[inline]
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> AtEpoch<U> {
        AtEpoch {
            epoch: self.epoch,
            value: f(self.value),
        }
    }

    /// Unwraps the inner value, dropping the epoch stamp.
    #[inline]
    pub fn into_inner(self) -> T {
        self.value
    }
}

/// Deterministic function body table with automatic [`IrEpoch`] bumping and touched-function
/// tracking on every mutation.
///
/// Stored separately from the linker's item table (`LinkTable`) so optimization and planning
/// passes can split-borrow `&LinkTable` alongside `&mut FuncTable<S>`.
#[derive(Debug)]
pub struct FuncTable<S = AnyStage> {
    entries: BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    epoch: IrEpoch,
    touched: BTreeSet<JsName>,
}

impl<S> Clone for FuncTable<S> {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            epoch: self.epoch,
            touched: self.touched.clone(),
        }
    }
}

impl<S> Default for FuncTable<S> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "Wave B2 driver/o_group FuncTable adoption")
)]
impl<S> FuncTable<S> {
    /// Creates an empty function table at [`IrEpoch::INITIAL`].
    #[inline]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            epoch: IrEpoch::INITIAL,
            touched: BTreeSet::new(),
        }
    }

    /// Wraps an existing function map at [`IrEpoch::INITIAL`] with an empty touched set.
    #[inline]
    pub fn from_map(entries: BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>) -> Self {
        Self {
            entries,
            epoch: IrEpoch::INITIAL,
            touched: BTreeSet::new(),
        }
    }

    /// Consumes the table and returns the underlying map.
    #[inline]
    pub fn into_map(self) -> BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>> {
        self.entries
    }

    /// Current monotonic [`IrEpoch`] of this table (read-only; does not advance the epoch).
    #[inline]
    pub const fn epoch(&self) -> IrEpoch {
        self.epoch
    }

    /// Number of entries (both verified functions and declines).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the table holds no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up an entry by link name without advancing the epoch.
    #[inline]
    pub fn get(&self, name: &JsName) -> Option<&Result<VerifiedFunc<S>, Decline>> {
        self.entries.get(name)
    }

    /// Looks up a verified function by link name, ignoring declined entries.
    #[inline]
    pub fn get_ok(&self, name: &JsName) -> Option<&VerifiedFunc<S>> {
        self.entries.get(name).and_then(|res| res.as_ref().ok())
    }

    /// Borrows the underlying map read-only without advancing the epoch.
    #[inline]
    pub fn as_map(&self) -> &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>> {
        &self.entries
    }

    /// Iterates over all `(JsName, Result<VerifiedFunc<S>, Decline>)` pairs in deterministic order.
    #[inline]
    pub fn iter(&self) -> Iter<'_, JsName, Result<VerifiedFunc<S>, Decline>> {
        self.entries.iter()
    }

    /// Iterates over all function link names in deterministic order.
    #[inline]
    pub fn keys(&self) -> Keys<'_, JsName, Result<VerifiedFunc<S>, Decline>> {
        self.entries.keys()
    }

    /// Names mutated since the last [`Self::take_touched`].
    #[inline]
    pub fn touched(&self) -> &BTreeSet<JsName> {
        &self.touched
    }

    /// Inserts or replaces an entry, recording `name` in [`Self::touched`] and advancing
    /// [`Self::epoch`].
    pub fn insert(
        &mut self,
        name: JsName,
        entry: Result<VerifiedFunc<S>, Decline>,
    ) -> Option<Result<VerifiedFunc<S>, Decline>> {
        self.touched.insert(name.clone());
        self.epoch = self.epoch.next();
        self.entries.insert(name, entry)
    }

    /// Replaces (or inserts) a verified function entry, recording `name` in [`Self::touched`] and
    /// advancing [`Self::epoch`].
    pub fn replace_ok(&mut self, name: JsName, func: VerifiedFunc<S>) {
        self.touched.insert(name.clone());
        self.epoch = self.epoch.next();
        self.entries.insert(name, Ok(func));
    }

    /// Removes an entry by link name. When an entry was present, records `name` in
    /// [`Self::touched`] and advances [`Self::epoch`].
    pub fn remove(&mut self, name: &JsName) -> Option<Result<VerifiedFunc<S>, Decline>> {
        let removed = self.entries.remove(name);
        if removed.is_some() {
            self.touched.insert(name.clone());
            self.epoch = self.epoch.next();
        }
        removed
    }

    /// Runs a batch mutation over the underlying map with a fresh per-batch dirty set.
    ///
    /// Advances [`Self::epoch`] and merges newly touched names into [`Self::touched`] iff `f`
    /// returns `true` or inserts at least one name into its `batch_touched` set (even if that
    /// name was already present in `self.touched` from an earlier mutation). Passing a fresh
    /// `batch_touched` set also prevents `f` from accidentally clearing previously accumulated
    /// dirty names.
    pub fn mutate_batch(
        &mut self,
        f: impl FnOnce(
            &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
            &mut BTreeSet<JsName>,
        ) -> bool,
    ) -> bool {
        let mut batch_touched = BTreeSet::new();
        let reported_changed = f(&mut self.entries, &mut batch_touched);
        let changed = reported_changed || !batch_touched.is_empty();
        if changed {
            self.touched.extend(batch_touched);
            self.epoch = self.epoch.next();
        }
        changed
    }

    /// Drains and returns the set of mutated function names without changing [`Self::epoch`].
    #[inline]
    pub fn take_touched(&mut self) -> BTreeSet<JsName> {
        std::mem::take(&mut self.touched)
    }

    /// Explicitly advances [`Self::epoch`] without modifying entries (e.g. when external side
    /// tables such as interns or representation plans changed in a way that invalidates cached
    /// analyses).
    #[inline]
    pub fn mark_epoch_bumped(&mut self) {
        self.epoch = self.epoch.next();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::decline::BoundaryDecline;
    use crate::jir::repr::{FuncBuilder, PreAbi, RTerm};
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature, TypeId};
    use crate::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
    use crate::jir::TypeTable;

    fn make_verified_func(local_hash: u64) -> VerifiedFunc<PreAbi> {
        const UNIT: TypeId = TypeId(1);
        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(UNIT),
        });
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: UNIT,
                abi: AbiSignature::default(),
            },
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        b.finish()
            .into_verified::<PreAbi>(&table)
            .expect("empty unit function verifies")
    }

    fn js_name(s: &str) -> JsName {
        JsName::new(s.to_owned())
    }

    #[test]
    fn ir_epoch_monotonicity_and_ordering() {
        let e0 = IrEpoch::INITIAL;
        assert_eq!(e0, IrEpoch::default());
        assert_eq!(e0.as_u64(), 0);
        let e1 = e0.next();
        let e2 = e1.next();
        assert_eq!(e1.as_u64(), 1);
        assert_eq!(e2.as_u64(), 2);
        assert!(e0 < e1 && e1 < e2);
    }

    #[test]
    #[should_panic(expected = "IrEpoch overflow")]
    fn ir_epoch_overflow_panics_loudly() {
        let _ = IrEpoch(u64::MAX).next();
    }

    #[test]
    fn at_epoch_fresh_stale_conservative_map_and_into_inner() {
        let e0 = IrEpoch::INITIAL;
        let e1 = e0.next();

        let stamped = AtEpoch::new(e0, 42u32);
        assert_eq!(stamped.epoch(), e0);
        assert!(stamped.is_fresh(e0));
        assert!(!stamped.is_fresh(e1));
        assert_eq!(stamped.get_fresh(e0), Some(&42));
        assert_eq!(stamped.get_fresh(e1), None);
        assert_eq!(*stamped.expect_fresh(e0, "effects"), 42);
        // Explicit opt-in still permits reading conservative stale data.
        assert_eq!(*stamped.as_conservative_stale(), 42);

        let mapped = stamped.map(|v| v + 1);
        assert_eq!(mapped.epoch(), e0);
        assert_eq!(mapped.get_fresh(e0), Some(&43));
        assert_eq!(mapped.get_fresh(e1), None);
        assert_eq!(mapped.into_inner(), 43);
    }

    #[test]
    #[should_panic(
        expected = "stale analysis `callgraph`: computed at epoch 0, current IR epoch is 1"
    )]
    fn at_epoch_expect_fresh_panics_loudly_on_stale() {
        let e0 = IrEpoch::INITIAL;
        let e1 = e0.next();
        let stamped = AtEpoch::new(e0, "graph");
        let _ = stamped.expect_fresh(e1, "callgraph");
    }

    #[test]
    fn func_table_reads_do_not_bump_epoch_and_mutations_track_touched() {
        let mut initial = BTreeMap::new();
        let f_a = js_name("a");
        let f_b = js_name("b");
        let f_c = js_name("c");
        initial.insert(f_a.clone(), Ok(make_verified_func(1)));
        initial.insert(
            f_b.clone(),
            Err(Decline::Boundary(BoundaryDecline::Exported)),
        );

        let mut table: FuncTable<PreAbi> = FuncTable::from_map(initial);
        assert_eq!(table.epoch(), IrEpoch::INITIAL);
        assert_eq!(table.len(), 2);
        assert!(!table.is_empty());
        assert!(table.touched().is_empty());

        // Read-only accessors must never bump epoch or dirty `touched`.
        let analysis = AtEpoch::new(table.epoch(), "callgraph");
        assert!(table.get(&f_a).is_some());
        assert!(table.get_ok(&f_a).is_some());
        assert!(table.get_ok(&f_b).is_none());
        assert_eq!(table.as_map().len(), 2);
        assert_eq!(table.iter().count(), 2);
        assert_eq!(
            table.keys().cloned().collect::<Vec<_>>(),
            vec![f_a.clone(), f_b.clone()]
        );
        assert_eq!(table.epoch(), IrEpoch::INITIAL);
        assert!(analysis.is_fresh(table.epoch()));

        // `insert` bumps epoch and records into `touched`.
        let prev = table.insert(f_c.clone(), Ok(make_verified_func(3)));
        assert!(prev.is_none());
        assert_eq!(table.epoch().as_u64(), 1);
        assert!(!analysis.is_fresh(table.epoch()));
        assert_eq!(table.touched(), &BTreeSet::from([f_c.clone()]));

        // `replace_ok` bumps epoch and records into `touched`.
        table.replace_ok(f_a.clone(), make_verified_func(10));
        assert_eq!(table.epoch().as_u64(), 2);
        assert_eq!(table.touched(), &BTreeSet::from([f_a.clone(), f_c.clone()]));

        // `remove` of a missing key leaves epoch and `touched` unchanged.
        assert!(table.remove(&js_name("missing")).is_none());
        assert_eq!(table.epoch().as_u64(), 2);
        assert_eq!(table.touched().len(), 2);

        // `remove` of an existing key bumps epoch and records into `touched`.
        assert!(table.remove(&f_b).is_some());
        assert_eq!(table.epoch().as_u64(), 3);
        assert_eq!(
            table.touched(),
            &BTreeSet::from([f_a.clone(), f_b.clone(), f_c.clone()])
        );

        // `take_touched` drains dirty set without advancing epoch.
        let drained = table.take_touched();
        assert_eq!(
            drained,
            BTreeSet::from([f_a.clone(), f_b.clone(), f_c.clone()])
        );
        assert!(table.touched().is_empty());
        assert_eq!(table.epoch().as_u64(), 3);

        // `mark_epoch_bumped` advances epoch explicitly without mutating entries or touched.
        table.mark_epoch_bumped();
        assert_eq!(table.epoch().as_u64(), 4);
        assert!(table.touched().is_empty());

        // `into_map` round-trips entries.
        let map = table.into_map();
        assert_eq!(map.len(), 2);
        assert!(map.contains_key(&f_a));
        assert!(map.contains_key(&f_c));
    }

    #[test]
    fn func_table_mutate_batch_bumps_epoch_iff_changed_or_touched() {
        let mut table: FuncTable<PreAbi> = FuncTable::new();
        assert!(table.is_empty());
        let f_x = js_name("x");
        let f_y = js_name("y");

        // 1. No-op batch: returns `false` and touches nothing -> epoch unchanged.
        let changed = table.mutate_batch(|_entries, _touched| false);
        assert!(!changed);
        assert_eq!(table.epoch(), IrEpoch::INITIAL);
        assert!(table.touched().is_empty());

        // 2. Batch returns `true` with empty touched -> epoch bumps.
        let changed = table.mutate_batch(|entries, _touched| {
            entries.insert(f_x.clone(), Ok(make_verified_func(1)));
            true
        });
        assert!(changed);
        assert_eq!(table.epoch().as_u64(), 1);
        assert!(table.touched().is_empty());

        // 3. Batch returns `false` BUT inserts into `touched` -> epoch STILL bumps!
        let changed = table.mutate_batch(|entries, touched| {
            entries.insert(f_y.clone(), Ok(make_verified_func(2)));
            touched.insert(f_y.clone());
            false
        });
        assert!(changed);
        assert_eq!(table.epoch().as_u64(), 2);
        assert_eq!(table.touched(), &BTreeSet::from([f_y.clone()]));

        // 4. Re-touching an already-touched key while returning `false` STILL bumps epoch and
        //    preserves prior `touched` entries!
        let changed = table.mutate_batch(|entries, touched| {
            entries.insert(f_y.clone(), Ok(make_verified_func(22)));
            touched.insert(f_y.clone());
            false
        });
        assert!(changed);
        assert_eq!(table.epoch().as_u64(), 3);
        assert_eq!(table.touched(), &BTreeSet::from([f_y.clone()]));

        // 5. `mutate_batch` preserves prior `touched` entries when adding a new touched key.
        let changed = table.mutate_batch(|entries, touched| {
            entries.insert(f_x.clone(), Ok(make_verified_func(11)));
            touched.insert(f_x.clone());
            true
        });
        assert!(changed);
        assert_eq!(table.epoch().as_u64(), 4);
        assert_eq!(table.touched(), &BTreeSet::from([f_x.clone(), f_y.clone()]));

        // `Clone` and `Default` preserve epoch and entries cleanly.
        let cloned = table.clone();
        assert_eq!(cloned.epoch(), table.epoch());
        assert_eq!(cloned.touched(), table.touched());
        assert_eq!(cloned.len(), 2);

        let empty = FuncTable::<PreAbi>::default();
        assert!(empty.is_empty());
        assert_eq!(empty.epoch(), IrEpoch::INITIAL);
    }
}
