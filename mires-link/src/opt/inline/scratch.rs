//! Bounded LRU scratch pool of per-universe [`Interns`] copies with RAII rollback guards.
//!
//! Parallel inliner workers check out a scratch copy of a caller's base [`Interns`] lazily on the
//! first cross-universe (or non-empty-delta) import. Dropping [`CheckedOutUniverse`] rolls the
//! copy back in O(delta) time and returns it to [`UniverseScratchPool`], capping live scratch
//! copies to the worker count instead of retaining one multi-MB `Interns` per modified caller.

use std::sync::Mutex;

use mires_object::jir::interns::FullInternsCheckpoint;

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
    /// (tail-synced in O(|delta|) if `base` grew across waves) when available and cloning `base`
    /// outside the lock otherwise.
    ///
    /// When `uk` is `None` (a non-pooled owned caller `Interns`), returns an unpooled clone so
    /// transient addresses never enter the pool.
    pub(super) fn checkout(
        &self,
        uk: Option<UniverseKey>,
        base: &Interns,
    ) -> CheckedOutUniverse<'_> {
        let Some(uk) = uk else {
            let interns = base.clone();
            let base_mark = interns.checkpoint_full();
            return CheckedOutUniverse {
                pool: None,
                uk: UniverseKey::of_interns(base),
                interns: Some(interns),
                base_mark,
                added_export_schemas: Vec::new(),
            };
        };
        let (mut interns, from_pool) = {
            let mut guard = self.inner.lock().expect("universe scratch pool poisoned");
            if let Some(pos) = guard.idle.iter().rposition(|(k, _)| *k == uk) {
                (guard.idle.remove(pos).1, true)
            } else {
                drop(guard);
                (base.clone(), false)
            }
        };
        if from_pool {
            sync_interns_tail(&mut interns, base);
        }
        let base_mark = interns.checkpoint_full();
        CheckedOutUniverse {
            pool: Some(self),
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

/// Synchronizes an append-only pooled scratch [`Interns`] forward to match `base` in O(|delta|)
/// time by appending only tail entries added since the scratch copy was last synced.
///
/// Falls back to `base.clone()` if any table shrank or exhibited duplicate-entry length drift,
/// guaranteeing `scratch == base` upon return.
pub(super) fn sync_interns_tail(scratch: &mut Interns, base: &Interns) {
    let old_strings = scratch.strings.len();
    let old_bytes = scratch.bytes.len();
    let old_sigs = scratch.sigs.len();
    let old_facts = scratch.source_facts.len();
    let old_types = scratch.types.len();
    let old_schemas = scratch.export_schemas.len();

    let new_strings = base.strings.len();
    let new_bytes = base.bytes.len();
    let new_sigs = base.sigs.len();
    let new_facts = base.source_facts.len();
    let new_types = base.types.len();
    let new_schemas = base.export_schemas.len();

    if old_strings > new_strings
        || old_bytes > new_bytes
        || old_sigs > new_sigs
        || old_facts > new_facts
        || old_types > new_types
        || old_schemas > new_schemas
    {
        *scratch = base.clone();
        return;
    }

    if old_strings < new_strings {
        for s in base.strings.iter_from(old_strings) {
            scratch.intern_str(s);
        }
        if scratch.strings.len() != new_strings {
            *scratch = base.clone();
            return;
        }
    }

    if old_bytes < new_bytes {
        for b in base.bytes.iter_from(old_bytes) {
            scratch.intern_bytes(b);
        }
        if scratch.bytes.len() != new_bytes {
            *scratch = base.clone();
            return;
        }
    }

    if old_sigs < new_sigs {
        for sig in base.sigs.iter_from(old_sigs) {
            scratch.intern_sig(sig.clone());
        }
        if scratch.sigs.len() != new_sigs {
            *scratch = base.clone();
            return;
        }
    }

    if old_facts < new_facts {
        for fact in base.source_facts.iter_from(old_facts) {
            scratch.intern_source_fact(fact.clone());
        }
        if scratch.source_facts.len() != new_facts {
            *scratch = base.clone();
            return;
        }
    }

    if old_types < new_types {
        for desc in base.types.iter_from(old_types) {
            scratch.intern_type(desc.clone());
            if let Some(spec) = base.types.specialized_enum_repr(desc.id) {
                scratch.types.set_specialized_enum_repr(desc.id, spec);
            }
        }
        if scratch.types.len() != new_types {
            *scratch = base.clone();
            return;
        }
    }

    if scratch.types.sentinel_none() != base.types.sentinel_none() {
        scratch
            .types
            .set_sentinel_none(base.types.sentinel_none().map(str::to_owned));
    }
    if scratch.types.err_box_ctor() != base.types.err_box_ctor() {
        scratch
            .types
            .set_err_box_ctor(base.types.err_box_ctor().map(str::to_owned));
    }

    if old_schemas < new_schemas {
        for (&id, schema) in &base.export_schemas {
            if !scratch.export_schemas.contains_key(&id) {
                scratch.intern_export_schema(id, schema.clone());
            }
        }
        if scratch.export_schemas.len() != new_schemas {
            *scratch = base.clone();
        }
    }
}

/// RAII checkout guard for one mutable scratch [`Interns`].
///
/// Dropping the guard always rolls back all appended strings, bytes, signatures, source facts,
/// type descriptors, specialized enum repr overlays, `sentinel_none`, and `export_schemas` in
/// O(delta) time before returning the pristine table to [`UniverseScratchPool`].
pub(super) struct CheckedOutUniverse<'a> {
    pool: Option<&'a UniverseScratchPool>,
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
            if let Some(pool) = self.pool {
                interns.rollback_full(self.base_mark, &self.added_export_schemas);
                pool.checkin(self.uk, interns);
            }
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
            let mut co = pool.checkout(Some(uk_a), &base_a);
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
            let co = pool.checkout(Some(uk_a), &base_a);
            assert_eq!(co.interns(), &base_a);
            assert!(co.extract_delta().is_empty());
        }

        // Fill capacity with `b`, then touch `a` so `b` becomes LRU, then insert `c` evicting `b`.
        {
            let _b = pool.checkout(Some(uk_b), &base_b);
        }
        assert_eq!(pool.idle_keys(), vec![uk_a, uk_b]);
        {
            let _a = pool.checkout(Some(uk_a), &base_a);
        }
        assert_eq!(pool.idle_keys(), vec![uk_b, uk_a]);
        {
            let _c = pool.checkout(Some(uk_c), &base_c);
        }
        assert_eq!(pool.idle_keys(), vec![uk_a, uk_c]);
    }

    #[test]
    fn sync_interns_tail_matches_base_clone_across_all_tables_and_overlays() {
        use crate::jir::origin::SourceFact;
        use crate::jir::types::{SigAbi, SigDescriptor};

        let mut wave1_base = Interns::new();
        let f0 = wave1_base.intern_str("file0.rs");
        let _b0 = wave1_base.intern_bytes(b"blob0");
        wave1_base.intern_type(scalar_ty(1, TypeKind::Bool));
        wave1_base.intern_sig(SigDescriptor {
            inputs: vec![TypeId(1)],
            output: TypeId(1),
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        wave1_base.intern_source_fact(SourceFact {
            file: f0,
            line: 1,
            col: 0,
        });
        wave1_base.intern_export_schema(
            TypeId(1),
            ExportSchema {
                variant_names: vec![(0, f0)],
                fields: Vec::new(),
            },
        );

        let uk = UniverseKey::of_interns(&wave1_base);
        let pool = UniverseScratchPool::new(2);

        // Wave 1: populate the scratch pool with `wave1_base`.
        {
            let mut co = pool.checkout(Some(uk), &wave1_base);
            co.interns_mut().intern_str("wave1_ephemeral");
        }
        assert_eq!(pool.idle_keys(), vec![uk]);

        // Wave 2: `base` grew across EVERY table, including specialized enum reprs on new types,
        // `sentinel_none`, and `export_schemas` on both a pre-existing type and a new type.
        let mut wave2_base = wave1_base.clone();
        let f1 = wave2_base.intern_str("file1.rs");
        let abi_str = wave2_base.intern_str("extern-js");
        let _b1 = wave2_base.intern_bytes(b"blob1");
        wave2_base.intern_type(scalar_ty(2, TypeKind::Char));
        wave2_base.intern_type(scalar_ty(3, TypeKind::Str));
        wave2_base.types.set_specialized_enum_repr(
            TypeId(3),
            SpecializedEnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 0,
            },
        );
        wave2_base.types.set_sentinel_none(Some("$sn".to_owned()));
        wave2_base.intern_sig(SigDescriptor {
            inputs: vec![TypeId(2)],
            output: TypeId(3),
            abi: SigAbi::Other(abi_str),
            track_caller: true,
            unwind: false,
        });
        wave2_base.intern_source_fact(SourceFact {
            file: f1,
            line: 42,
            col: 7,
        });
        // Add an export schema for a pre-existing type (not previously present) AND a new type.
        wave2_base.intern_type(scalar_ty(4, TypeKind::Bool));
        wave2_base.intern_export_schema(
            TypeId(2),
            ExportSchema {
                variant_names: vec![(0, f1)],
                fields: Vec::new(),
            },
        );
        wave2_base.intern_export_schema(
            TypeId(4),
            ExportSchema {
                variant_names: vec![(1, abi_str)],
                fields: Vec::new(),
            },
        );

        // Checkout in Wave 2 must reuse the pooled scratch, sync all 6 tables + overlays,
        // verify hash lookups match `wave2_base`, and roll back speculative Wave 2 edits to
        // `wave2_base` bit-for-bit on drop.
        {
            let mut co = pool.checkout(Some(uk), &wave2_base);
            assert_eq!(co.interns(), &wave2_base);
            assert_eq!(co.interns().str_id("file1.rs"), Some(f1));
            assert_eq!(co.interns().str_id("extern-js"), Some(abi_str));
            assert_eq!(co.interns().bytes.find(b"blob1".as_slice()), Some(_b1));
            assert_eq!(
                co.interns().types.specialized_enum_repr(TypeId(3)),
                wave2_base.types.specialized_enum_repr(TypeId(3))
            );
            assert_eq!(co.interns().types.sentinel_none(), Some("$sn"));
            assert_eq!(
                co.interns().export_schema(TypeId(2)),
                wave2_base.export_schema(TypeId(2))
            );
            assert_eq!(
                co.interns().export_schema(TypeId(4)),
                wave2_base.export_schema(TypeId(4))
            );
            assert!(co.extract_delta().is_empty());

            // Speculative Wave 2 edit must extract only the Wave 2 delta and roll back to `wave2_base`.
            co.interns_mut().intern_str("wave2_ephemeral");
            let delta = co.extract_delta();
            assert_eq!(delta.base_strings, wave2_base.strings.len());
            assert_eq!(delta.extra_strings, vec!["wave2_ephemeral".to_owned()]);
        }

        // Subsequent checkout in Wave 2 sees `wave2_base` bit-for-bit (including lookup indices).
        {
            let co = pool.checkout(Some(uk), &wave2_base);
            assert_eq!(co.interns(), &wave2_base);
            assert_eq!(co.interns().str_id("wave2_ephemeral"), None);
            assert!(co.extract_delta().is_empty());
        }

        // Defensive shrinkage fallback: syncing against a smaller `wave1_base` falls back cleanly.
        {
            let co = pool.checkout(Some(uk), &wave1_base);
            assert_eq!(co.interns(), &wave1_base);
        }
    }
}
