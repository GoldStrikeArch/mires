//! Build & check orchestration, Cargo invocation, and artifact publishing.

mod compile;
mod fingerprint;
mod local_assets;
mod manifest;
mod plan;
mod publish;
mod source_map;
mod verify;

#[cfg(test)]
mod tests;

pub(crate) use fingerprint::{
    apply_default_cargo_env, build_target_rustflags, collect_link_env_overrides, effective_cfgs,
    resolve_codegen_units, DEFAULT_GETRANDOM_BACKEND_CFG, ENV_CACHE_DIR, ENV_CACHE_DISABLE,
};
pub(crate) use plan::{
    build_artifacts_for_doctor, build_artifacts_for_types, run_build_returning_local_assets,
};
pub use plan::{run_build, run_check, run_pack};
pub(crate) use publish::{emit_external_runtime, external_shim_relative_path_str};
