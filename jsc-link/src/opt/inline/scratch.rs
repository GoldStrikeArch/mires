//! Bounded LRU scratch pool of per-universe [`Interns`] copies with RAII rollback guards.
//!
//! Parallel inliner workers check out a scratch copy of a caller's base [`Interns`] lazily on the
//! first cross-universe (or non-empty-delta) import. Dropping [`CheckedOutUniverse`] rolls the
//! copy back in O(delta) time and returns it to [`UniverseScratchPool`], capping live scratch
//! copies to the worker count instead of retaining one multi-MB `Interns` per modified caller.

use std::sync::Mutex;

use rcgjs_object::jir::interns::FullInternsCheckpoint;

use crate::jir::interns::Interns;
use crate::jir::semantic::TypeId;

use super::remap::{InternsDelta, UniverseKey};

struct ScratchPoolInner {
    /// Idle pristine copies of base [`Interns`], ordered least-recently-used at index 0 and
    /// most-recently-used at the back. Bounded to `capacity` entries across all universes.
    idle: Vec<(UniverseKey, Interns)>,
    capacity: usize,
}

/// Thread-safe, LRU-bounded pool of pristine per-universe [`Interns`] scratch tables shared
/// across all workers of one DAG or wave execution.
pub(super) struct UniverseScratchPool {
    inner: Mutex<ScratchPoolInner>,
}

impl UniverseScratchPool {
    pub(super) fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            inner: Mutex::new(ScratchPoolInner {
                idle: Vec::with_capacity(cap),
                capacity: cap,
            }),
        }
    }

    /// Checks out a pristine scratch copy of `base` keyed by `uk`, reusing an idle pooled copy
    /// when available and cloning `base` outside the lock otherwise.
    pub(super) fn checkout(&self, uk: UniverseKey, base: &Interns) -> CheckedOutUniverse<'_> {
        let interns = {
            let mut guard = self.inner.lock().expect("universe scratch pool poisoned");
            if let Some(pos) = guard.idle.iter().rposition(|(k, _)| *k == uk) {
                guard.idle.remove(pos).1
            } else {
                drop(guard);
                base.clone()
            }
        };
        let base_mark = interns.checkpoint_full();
        CheckedOutUniverse {
            pool: self,
            uk,
            interns: Some(interns),
            base_mark,
            added_export_schemas: Vec::new(),
        }
    }

    fn checkin(&self, uk: UniverseKey, interns: Interns) {
        let evicted = {
            let mut guard = self.inner.lock().expect("universe scratch pool poisoned");
            if guard.capacity == 0 {
                Some(interns)
            } else {
                let evicted = if guard.idle.len() >= guard.capacity {
                    Some(guard.idle.remove(0).1)
                } else {
                    None
                };
                guard.idle.push((uk, interns));
                evicted
            }
        };
        drop(evicted);
    }

    #[cfg(test)]
    fn idle_keys(&self) -> Vec<UniverseKey> {
        self.inner
            .lock()
            .expect("universe scratch pool poisoned")
            .idle
            .iter()
            .map(|(k, _)| *k)
            .collect()
    }
}

/// RAII checkout guard for one mutable scratch [`Interns`].
///
/// Dropping the guard always rolls back all appended strings, bytes, signatures, source facts,
/// type descriptors, specialized enum repr overlays, `sentinel_none`, and `export_schemas` in
/// O(delta) time before returning the pristine table to [`UniverseScratchPool`].
pub(super) struct CheckedOutUniverse<'a> {
    pool: &'a UniverseScratchPool,
    uk: UniverseKey,
    interns: Option<Interns>,
    base_mark: FullInternsCheckpoint,
    added_export_schemas: Vec<TypeId>,
}

impl CheckedOutUniverse<'_> {
    pub(super) fn interns(&self) -> &Interns {
        self.interns
            .as_ref()
            .expect("invariant: CheckedOutUniverse holds Interns until Drop")
    }

    pub(super) fn interns_mut(&mut self) -> &mut Interns {
        self.interns
            .as_mut()
            .expect("invariant: CheckedOutUniverse holds Interns until Drop")
    }

    pub(super) fn record_added_export_schema(&mut self, id: TypeId) {
        self.added_export_schemas.push(id);
    }

    pub(super) fn extract_delta(&self) -> InternsDelta {
        InternsDelta::extract_delta(self.interns(), self.base_mark, &self.added_export_schemas)
    }
}

impl Drop for CheckedOutUniverse<'_> {
    fn drop(&mut self) {
        if let Some(mut interns) = self.interns.take() {
            interns.rollback_full(self.base_mark, &self.added_export_schemas);
            self.pool.checkin(self.uk, interns);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::types::{
        ExportSchema, JsFacts, LayoutFacts, SpecializedEnumRepr, TypeDescriptor, TypeKind,
    };

    fn scalar_ty(id: u128, kind: TypeKind) -> TypeDescriptor {
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    fn scratch_pool_rolls_back_on_drop_and_enforces_lru_capacity() {
        let mut base_a = Interns::new();
        base_a.intern_str("base_a");
        base_a.intern_type(scalar_ty(1, TypeKind::Bool));
        let mut base_b = Interns::new();
        base_b.intern_str("base_b");
        let mut base_c = Interns::new();
        base_c.intern_str("base_c");

        let uk_a = UniverseKey::of_interns(&base_a);
        let uk_b = UniverseKey::of_interns(&base_b);
        let uk_c = UniverseKey::of_interns(&base_c);

        let pool = UniverseScratchPool::new(2);

        // Mutate `a` and drop without calling anything else: Drop must roll back bit-for-bit.
        {
            let mut co = pool.checkout(uk_a, &base_a);
            let s = co.interns_mut().intern_str("transient");
            co.interns_mut().intern_type(scalar_ty(99, TypeKind::Char));
            co.interns_mut().types.set_specialized_enum_repr(
                TypeId(99),
                SpecializedEnumRepr::SentinelNiche {
                    none_variant: 0,
                    some_variant: 1,
                    some_field: 0,
                },
            );
            co.interns_mut()
                .types
                .set_sentinel_none(Some("$sn".to_owned()));
            co.interns_mut().intern_export_schema(
                TypeId(1),
                ExportSchema {
                    variant_names: vec![(0, s)],
                    fields: Vec::new(),
                },
            );
            co.record_added_export_schema(TypeId(1));
            let delta = co.extract_delta();
            assert!(!delta.is_empty());
            assert_eq!(delta.extra_strings, vec!["transient".to_owned()]);
            assert_eq!(delta.extra_types.len(), 1);
            assert_eq!(delta.extra_sentinel_none.as_deref(), Some("$sn"));
            assert_eq!(delta.extra_export_schemas.len(), 1);
        }
        assert_eq!(pool.idle_keys(), vec![uk_a]);

        // Re-checkout `a`: must be pristine (`== base_a`) and empty delta if untouched.
        {
            let co = pool.checkout(uk_a, &base_a);
            assert_eq!(co.interns(), &base_a);
            assert!(co.extract_delta().is_empty());
        }

        // Fill capacity with `b`, then touch `a` so `b` becomes LRU, then insert `c` evicting `b`.
        {
            let _b = pool.checkout(uk_b, &base_b);
        }
        assert_eq!(pool.idle_keys(), vec![uk_a, uk_b]);
        {
            let _a = pool.checkout(uk_a, &base_a);
        }
        assert_eq!(pool.idle_keys(), vec![uk_b, uk_a]);
        {
            let _c = pool.checkout(uk_c, &base_c);
        }
        assert_eq!(pool.idle_keys(), vec![uk_a, uk_c]);
    }
}
