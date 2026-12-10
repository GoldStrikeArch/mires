//! Transparent map- and set-entry carriers used by `#[js_export]` wrappers for `HashMap`,
//! `BTreeMap`, `HashSet`, and `BTreeSet` boundaries.
//!
//! At run time these wrappers are `#[repr(transparent)]` over [`alloc::vec::Vec`], while keeping
//! distinct nominal types so the compiler's boundary marshaler and `.d.ts` generator treat them as
//! JavaScript objects / `Map`s / `Set`s rather than plain arrays.

use alloc::vec::Vec;

/// Transparent entry-list carrier for `HashMap<K, V>` parameters on `#[js_export]` functions.
#[repr(transparent)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsMapEntries<K, V>(pub Vec<(K, V)>);

impl<K, V> JsMapEntries<K, V> {
    /// Consumes this carrier and returns the underlying `(K, V)` entry vector.
    #[must_use]
    pub fn into_vec(self) -> Vec<(K, V)> {
        self.0
    }
}

impl<K, V> Default for JsMapEntries<K, V> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<K, V> From<Vec<(K, V)>> for JsMapEntries<K, V> {
    fn from(entries: Vec<(K, V)>) -> Self {
        Self(entries)
    }
}

impl<K, V> From<JsMapEntries<K, V>> for Vec<(K, V)> {
    fn from(entries: JsMapEntries<K, V>) -> Self {
        entries.0
    }
}

/// Transparent entry-list carrier for `BTreeMap<K, V>` parameters on `#[js_export]` functions.
#[repr(transparent)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsBTreeMapEntries<K, V>(pub Vec<(K, V)>);

impl<K, V> JsBTreeMapEntries<K, V> {
    /// Consumes this carrier and returns the underlying `(K, V)` entry vector.
    #[must_use]
    pub fn into_vec(self) -> Vec<(K, V)> {
        self.0
    }
}

impl<K, V> Default for JsBTreeMapEntries<K, V> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<K, V> From<Vec<(K, V)>> for JsBTreeMapEntries<K, V> {
    fn from(entries: Vec<(K, V)>) -> Self {
        Self(entries)
    }
}

impl<K, V> From<JsBTreeMapEntries<K, V>> for Vec<(K, V)> {
    fn from(entries: JsBTreeMapEntries<K, V>) -> Self {
        entries.0
    }
}

/// Transparent element-list carrier for `HashSet<T>` parameters on `#[js_export]` functions.
#[repr(transparent)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsSetEntries<T>(pub Vec<T>);

impl<T> JsSetEntries<T> {
    /// Consumes this carrier and returns the underlying element vector.
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.0
    }
}

impl<T> Default for JsSetEntries<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> From<Vec<T>> for JsSetEntries<T> {
    fn from(entries: Vec<T>) -> Self {
        Self(entries)
    }
}

impl<T> From<JsSetEntries<T>> for Vec<T> {
    fn from(entries: JsSetEntries<T>) -> Self {
        entries.0
    }
}

/// Transparent element-list carrier for `BTreeSet<T>` parameters and returns on `#[js_export]`
/// functions.
#[repr(transparent)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsBTreeSetEntries<T>(pub Vec<T>);

impl<T> JsBTreeSetEntries<T> {
    /// Consumes this carrier and returns the underlying element vector.
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.0
    }
}

impl<T> Default for JsBTreeSetEntries<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> From<Vec<T>> for JsBTreeSetEntries<T> {
    fn from(entries: Vec<T>) -> Self {
        Self(entries)
    }
}

impl<T> From<JsBTreeSetEntries<T>> for Vec<T> {
    fn from(entries: JsBTreeSetEntries<T>) -> Self {
        entries.0
    }
}

#[cfg(test)]
mod tests {
    use alloc::collections::{BTreeMap, BTreeSet};
    use alloc::string::String;
    use alloc::vec;

    use super::*;

    #[test]
    fn map_entries_have_transparent_vec_layout() {
        assert_eq!(
            core::mem::size_of::<JsMapEntries<String, i32>>(),
            core::mem::size_of::<Vec<(String, i32)>>()
        );
        assert_eq!(
            core::mem::align_of::<JsMapEntries<String, i32>>(),
            core::mem::align_of::<Vec<(String, i32)>>()
        );
        assert_eq!(
            core::mem::size_of::<JsBTreeMapEntries<String, i32>>(),
            core::mem::size_of::<Vec<(String, i32)>>()
        );
        assert_eq!(
            core::mem::align_of::<JsBTreeMapEntries<String, i32>>(),
            core::mem::align_of::<Vec<(String, i32)>>()
        );
        assert_eq!(
            core::mem::size_of::<JsSetEntries<String>>(),
            core::mem::size_of::<Vec<String>>()
        );
        assert_eq!(
            core::mem::align_of::<JsSetEntries<String>>(),
            core::mem::align_of::<Vec<String>>()
        );
        assert_eq!(
            core::mem::size_of::<JsBTreeSetEntries<String>>(),
            core::mem::size_of::<Vec<String>>()
        );
        assert_eq!(
            core::mem::align_of::<JsBTreeSetEntries<String>>(),
            core::mem::align_of::<Vec<String>>()
        );
    }

    #[test]
    fn map_entries_round_trip_and_collect_into_btree_map() {
        let entries = JsMapEntries::from(vec![(String::from("a"), 1), (String::from("b"), 2)]);
        assert_eq!(entries.0.len(), 2);
        let raw_vec: Vec<_> = entries.into();
        assert_eq!(
            raw_vec,
            vec![(String::from("a"), 1), (String::from("b"), 2)]
        );

        let btree_entries =
            JsBTreeMapEntries::from(vec![(String::from("z"), 9), (String::from("a"), 3)]);
        let map: BTreeMap<String, i32> = btree_entries.into_vec().into_iter().collect();
        assert_eq!(map.get("a"), Some(&3));
        assert_eq!(map.get("z"), Some(&9));
        assert_eq!(JsMapEntries::<u32, u32>::default().into_vec().len(), 0);
        assert_eq!(JsBTreeMapEntries::<u32, u32>::default().into_vec().len(), 0);

        let set_entries = JsSetEntries::from(vec![String::from("x"), String::from("y")]);
        assert_eq!(set_entries.0.len(), 2);
        let raw_set: Vec<_> = set_entries.into();
        assert_eq!(raw_set, vec![String::from("x"), String::from("y")]);

        let btree_set_entries = JsBTreeSetEntries::from(vec![String::from("z"), String::from("a")]);
        let set: BTreeSet<String> = btree_set_entries.into_vec().into_iter().collect();
        assert!(set.contains("a"));
        assert!(set.contains("z"));
        assert_eq!(JsSetEntries::<u32>::default().into_vec().len(), 0);
        assert_eq!(JsBTreeSetEntries::<u32>::default().into_vec().len(), 0);
    }
}
