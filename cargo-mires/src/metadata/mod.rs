//! Cargo metadata discovery and `[package.metadata.mires]` resolution.

mod cache;
mod config;
mod deps;
mod js_root;
mod resolve;

#[cfg(test)]
mod tests;

pub(crate) use cache::{default_cargo_home_dir, scan_src_auto_targets};
pub use config::*;
pub use deps::collect_dep_files;
pub(crate) use deps::collect_dep_files_cached;
pub use js_root::{
    discover_js_project_root, resolve_dir_against_base, resolve_js_root, JsRootDiscovery,
    JsRootQuery, ResolvedJsRoot,
};
pub(crate) use resolve::merge_cfgs;
pub use resolve::{
    load_bindgen_metadata, load_check_context, load_package_context, try_load_bindgen_metadata,
    try_load_sysroot_metadata, try_load_target_directory, try_load_workspace_member_metadata,
    workspace_member_dirs,
};
