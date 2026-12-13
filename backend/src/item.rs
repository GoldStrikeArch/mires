//! The compiler-facing half of `item.rs`.
//!
//! Everything an item *is* — [`JsItem`], [`LinkItem`], the object reader and writer, the name and
//! linkage types — lives in [`mires_object::item`], because `mires-link` reads and writes the very
//! same objects without rustc. What is left here is reading this session's object identity off
//! the `Session`.

use rustc_session::Session;

pub(crate) use mires_object::item::*;

/// The identity of the objects this session writes.
pub(crate) fn object_identity(sess: &Session) -> ObjectIdentity {
    ObjectIdentity {
        rustc_version_hash: Hash128::of(sess.cfg_version.as_bytes()).fold(),
        data_layout: sess.target.data_layout.to_string(),
    }
}
