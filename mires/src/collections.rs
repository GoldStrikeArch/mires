//! Host-backed [`HashMap`] and [`HashSet`] use JavaScript `Map` equality.
//! [`MapKey`] restricts keys so a lookup by value cannot silently turn into an
//! object identity comparison. An owned string key supports borrowed lookup.
//!
//! ```no_run
//! use mires::collections::HashMap;
//!
//! let mut counts: HashMap<String, u32> = HashMap::new();
//! counts.insert(String::from("apples"), 3);
//! *counts.get_mut("apples").unwrap() += 1;
//! assert_eq!(counts.get("apples"), Some(&4));
//! ```
//!
//! [`HashMap::iter`] snapshots keys and stored entry references in insertion order,
//! allocating two host arrays so iteration performs zero per-entry `Map` lookups.

mod key;
mod map;
mod raw;
mod set;

pub use key::*;
pub use map::*;
pub use set::*;
