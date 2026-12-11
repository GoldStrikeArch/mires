//! Idiomatic `mires` Rust code generator targeting type-attached `js_bindings!` and `#[js_interface]`.

mod deps;
mod ident;
mod index;
mod react;
mod render;
mod render_class;
mod rust_type;
mod scope;
#[cfg(test)]
mod tests;
mod ts_ops;
mod type_map;

pub(crate) use deps::collect_item_type_refs;
pub use index::IndexedProgram;
