//! Pointer dereference read/write, slot-struct/array inline overwrite fast paths,
//! deferred-unscale analysis, and little-endian bitwise byte load/store lowering.
//!
//! Decomposed into cohesive submodules:
//! - [`read`]: raw pointer dereference reads, World-2 scalar reads, byte/u16/array/PodFlat reads;
//! - [`write`]: raw pointer dereference writes and World-2 scalar writes;
//! - [`overwrite`]: indirect overwrite/put fast paths and scalar/PodFlat array copy helpers;
//! - [`unscale`]: inline `unscale_scalar` offset-chain peeling and bitwise LE read/write lowering;
//! - [`deferred_unscale`]: [`DeferredUnscaleClosure`](deferred_unscale) and byte-pointer origin
//!   analysis;
//! - [`le_bytes`]: little-endian bitwise load/store emission and flat byte/TypedArray buffer
//!   guards.

mod deferred_unscale;
mod le_bytes;
mod overwrite;
mod read;
#[cfg(test)]
mod tests;
mod unscale;
mod write;

pub(super) use le_bytes::is_typed_array_of;
pub(in super::super) use le_bytes::{
    flat_byte_buf_guard, le_byte_load_32, le_byte_load_64_pair, le_byte_store_stmts, offset_plus,
    scalar_int_le_spec,
};
