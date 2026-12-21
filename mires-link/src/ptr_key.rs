//! Lifetime-branded pointer identity keys for borrowed [`Interns`] and [`TypeTable`] allocations.
//!
//! Keying a map or set on `Arc::as_ptr(&arc) as usize` across `Arc` drops is unsound on Linux
//! glibc, whose LIFO tcache immediately reuses freed addresses (an ABA bug that does not
//! reproduce on macOS). Binding each key to the borrow lifetime `'a` of the underlying
//! [`Interns`] or [`TypeTable`] lets the Rust borrow checker reject mutating or dropping the
//! owning allocation while any key remains live.

use std::marker::PhantomData;

use mires_object::jir::interns::Interns;
use mires_object::jir::types::TypeTable;

/// Lifetime-branded identity key for a borrowed [`TypeTable`] allocation.
///
/// The lifetime `'a` binds this key to an immutable borrow of the backing [`TypeTable`], so the
/// allocation cannot be dropped or replaced while the key is stored in a cache or set.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct TypeTableKey<'a>(usize, PhantomData<&'a TypeTable>);

impl<'a> TypeTableKey<'a> {
    /// Returns the lifetime-branded identity key for `table`.
    #[inline]
    pub(crate) fn new(table: &'a TypeTable) -> Self {
        Self(std::ptr::from_ref(table) as usize, PhantomData)
    }

    /// Alias for [`Self::new`].
    #[inline]
    pub(crate) fn of(table: &'a TypeTable) -> Self {
        Self::new(table)
    }

    /// Raw address value for bridging legacy unbranded tables.
    #[inline]
    pub(crate) const fn as_usize(self) -> usize {
        self.0
    }
}

/// Lifetime-branded identity key for a borrowed [`Interns`] allocation.
///
/// The lifetime `'a` binds this key to an immutable borrow of the backing [`Interns`], so the
/// allocation cannot be dropped or replaced while the key is stored in a cache or map.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct InternsKey<'a>(usize, PhantomData<&'a Interns>);

impl<'a> InternsKey<'a> {
    /// Returns the lifetime-branded identity key for `interns`.
    #[inline]
    pub(crate) fn new(interns: &'a Interns) -> Self {
        Self(std::ptr::from_ref(interns) as usize, PhantomData)
    }

    /// Alias for [`Self::new`].
    #[inline]
    pub(crate) fn of(interns: &'a Interns) -> Self {
        Self::new(interns)
    }

    /// Raw address value for bridging legacy unbranded tables.
    #[inline]
    pub(crate) const fn as_usize(self) -> usize {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn keys_are_send_sync_and_distinguish_allocations() {
        assert_send_sync::<InternsKey<'static>>();
        assert_send_sync::<TypeTableKey<'static>>();

        let a = Interns::new();
        let b = Interns::new();
        assert_eq!(InternsKey::new(&a), InternsKey::of(&a));
        assert_ne!(InternsKey::new(&a), InternsKey::new(&b));
        assert_eq!(TypeTableKey::new(&a.types), TypeTableKey::of(&a.types));
        assert_ne!(TypeTableKey::new(&a.types), TypeTableKey::new(&b.types));

        let mut seen = BTreeSet::new();
        assert!(seen.insert(InternsKey::new(&a)));
        assert!(!seen.insert(InternsKey::of(&a)));
        assert!(seen.insert(InternsKey::new(&b)));

        let mut by_table = BTreeMap::new();
        by_table.insert(TypeTableKey::new(&a.types), 1u32);
        by_table.insert(TypeTableKey::new(&b.types), 2u32);
        assert_eq!(by_table.get(&TypeTableKey::of(&a.types)), Some(&1));
        assert_eq!(by_table.get(&TypeTableKey::of(&b.types)), Some(&2));
    }
}
