//! What may be a key, and what a key compares as.

use alloc::string::String;

/// Sealed because JavaScript compares object keys by identity. A fresh
/// aggregate equal to the original Rust key would miss its entry.
///
/// ```compile_fail
/// use mires::collections::HashMap;
/// let _map = HashMap::<(u32, u32), bool>::new();
/// ```
pub trait MapKey: sealed::Sealed {
    /// Shared lookup type, e.g. `str` for both `String` and `&str`.
    type Class: ?Sized;

    /// A snapshot of a string key holds a host string independent of the
    /// original Rust allocation.
    type Snapshot: Copy + 'static;

    /// This key, as the class it compares in.
    fn as_class(&self) -> &Self::Class;

    /// One snapshotted key, as the class it compares in.
    fn class_of(snapshot: &Self::Snapshot) -> &Self::Class;

    /// Reconstructs an owned key from its snapshotted host representation.
    fn from_snapshot(_snapshot: Self::Snapshot) -> Self
    where
        Self: Sized,
    {
        unreachable!("implemented for all sized MapKey types")
    }
}

/// The integers, `bool` and `char`: each compares as itself and snapshots as itself.
macro_rules! value_keys {
    ($($ty:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}

            impl MapKey for $ty {
                type Class = $ty;
                type Snapshot = $ty;

                fn as_class(&self) -> &$ty {
                    self
                }

                fn class_of(snapshot: &$ty) -> &$ty {
                    snapshot
                }

                fn from_snapshot(snapshot: $ty) -> $ty {
                    snapshot
                }
            }
        )*
    };
}

value_keys!(i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, bool, char);

impl sealed::Sealed for str {}

impl MapKey for str {
    type Class = str;
    type Snapshot = &'static str;

    fn as_class(&self) -> &str {
        self
    }

    fn class_of<'a>(snapshot: &'a &'static str) -> &'a str {
        snapshot
    }
}

impl sealed::Sealed for &str {}

impl MapKey for &str {
    type Class = str;
    type Snapshot = &'static str;

    fn as_class(&self) -> &str {
        self
    }

    fn class_of<'a>(snapshot: &'a &'static str) -> &'a str {
        snapshot
    }

    fn from_snapshot(snapshot: &'static str) -> Self {
        snapshot
    }
}

impl sealed::Sealed for String {}

impl MapKey for String {
    type Class = str;
    type Snapshot = &'static str;

    /// The host map stores the key as an independent JS string value (converting via
    /// `__rt.bstr_of` when fat-slice `&str` is active), so dropping the `String` frees
    /// its heap block without invalidating the map entry.
    fn as_class(&self) -> &str {
        self.as_str()
    }

    fn class_of<'a>(snapshot: &'a &'static str) -> &'a str {
        snapshot
    }

    fn from_snapshot(snapshot: &'static str) -> Self {
        String::from(snapshot)
    }
}

mod sealed {
    /// Closes [`super::MapKey`]. Implementing it outside this crate is impossible, which is what
    /// makes an unsupported key a type error rather than a lookup that never matches.
    pub trait Sealed {}
}
