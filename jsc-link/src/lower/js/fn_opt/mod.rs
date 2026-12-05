//! Lean post-lowering JavaScript AST cleanup passes invoked from [`super::function`].
//!
//! Organizes post-lowering JS AST cleanup into two small modules:
//! - [`slot_fold`]: zero-offset simplification (`fold_zero_offset_arith`), offset-slot deref
//!   folding (`fold_offset_slot_derefs`), and deref-only `__rt.sfp` elimination
//!   (`fold_sfp_deref_only`).
//! - [`misc`]: dead local write elimination, ephemeral `__rt.box` collapse, single-slot array
//!   unboxing, and `bytes_str` / `bstr_in` round-trip folding.

mod misc;
mod slot_fold;

use std::collections::HashSet;

use mires_jsast::jsast::{Expr, Stmt};

#[cfg(test)]
pub(super) use misc::fuse_local_bytes_str;
pub(crate) use misc::{fold_bstr_in_bytes_decl, fold_bstr_in_bytes_stmts};

/// Configuration flags controlling which local post-lowering AST passes run in
/// [`super::function::lower_with_ascii`].
pub(super) struct LocalOptConfig {
    pub ast_dce: bool,
    pub needs_byte_slice_ref: bool,
    pub bstr_enabled: bool,
}

/// Runs the pre-`finish` local post-lowering passes on a lowered function body.
pub(super) fn run_local_passes(
    body: &mut Vec<Stmt>,
    declarations: &mut [(String, Option<Expr>)],
    local_names: &mut HashSet<String>,
    cfg: LocalOptConfig,
) {
    let _scope = crate::profile::scope("fn_opt.local_total");
    if cfg.ast_dce {
        let uninit_locals: HashSet<String> = declarations
            .iter()
            .filter(|(_, init)| init.is_none())
            .map(|(name, _)| name.clone())
            .collect();
        crate::profile::time("fn_opt.ephemeral_box", || {
            misc::collapse_ephemeral_rt_box_deref(body, &uninit_locals);
        });
        crate::profile::time("fn_opt.fuse_bytes_str", || {
            misc::fuse_local_bytes_str_with(body, &uninit_locals, cfg.needs_byte_slice_ref);
        });
        crate::profile::time("fn_opt.zero_offset", || {
            slot_fold::fold_zero_offset_arith(body);
        });
        crate::profile::time("fn_opt.slot_derefs", || {
            slot_fold::fold_offset_slot_derefs(body, &uninit_locals);
        });
        crate::profile::time("fn_opt.sfp_deref", || {
            slot_fold::fold_sfp_deref_only(body, &uninit_locals);
        });
        crate::profile::time("fn_opt.dead_writes", || {
            misc::eliminate_dead_local_writes(body, local_names);
        });
        crate::profile::time("fn_opt.unbox_slot_arr", || {
            misc::unbox_single_slot_array_locals(body, declarations);
        });
    }
    if cfg.bstr_enabled {
        crate::profile::time("fn_opt.fold_bstr_in", || {
            misc::fold_bstr_in_bytes_stmts(body);
        });
    }
}

/// Runs post-SROA slot/offset/dead-write/single-slot cleanup passes inside
/// [`super::function::finish`].
pub(super) fn run_post_sroa_passes(params: &[String], body: &mut Vec<Stmt>) {
    let _scope = crate::profile::scope("fn_opt.post_sroa_total");
    let (local_names, uninit_locals) = super::ast_util::collect_fn_locals(params, body);
    crate::profile::time("fn_opt.zero_offset", || {
        slot_fold::fold_zero_offset_arith(body);
    });
    crate::profile::time("fn_opt.slot_derefs", || {
        slot_fold::fold_offset_slot_derefs(body, &uninit_locals);
    });
    crate::profile::time("fn_opt.sfp_deref", || {
        slot_fold::fold_sfp_deref_only(body, &uninit_locals);
    });
    crate::profile::time("fn_opt.dead_writes", || {
        misc::eliminate_dead_local_writes(body, &local_names);
    });
    crate::profile::time("fn_opt.unbox_slot_arr", || {
        misc::unbox_single_slot_array_locals_in_body(body, params);
    });
}

/// Runs final post-speed cleanup inside [`super::function::finish`].
pub(super) fn run_post_speed_cleanup(params: &[String], body: &mut Vec<Stmt>) {
    run_post_sroa_passes(params, body);
}
