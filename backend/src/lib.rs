//! `rustc_codegen_js` — an out-of-tree rustc codegen backend that lowers monomorphized MIR to
//! JavaScript.
//!
//! Plug-in mechanics are modeled on `rustc_codegen_cranelift` (`src/lib.rs`): the crate is a
//! `dylib` exposing `__rustc_codegen_backend`, and `codegen_crate` delegates to
//! `rustc_codegen_ssa::base::codegen_crate` so rustc drives monomorphization, partitioning and
//! output-file bookkeeping for us. The "object file" we write is the JavaScript text.

#![feature(rustc_private)]

extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_errors;
extern crate rustc_hashes;
extern crate rustc_hir;
extern crate rustc_index;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_mir_dataflow;
extern crate rustc_serialize;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_symbol_mangling;
extern crate rustc_target;
extern crate rustc_type_ir;

// Linking against rustc_driver prevents duplicating functions and statics that are already part of
// the host rustc process (cg_clif src/lib.rs:29-31).
#[allow(
    unused_extern_crates,
    reason = "links against rustc_driver in the host rustc process"
)]
extern crate rustc_driver;

use std::any::Any;
use std::sync::OnceLock;

use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModules, CrateInfo, TargetConfig};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_hir::Mutability;
use rustc_metadata::EncodedMetadata;
use rustc_middle::dep_graph::WorkProductMap;
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrs;
use rustc_middle::ty::{self, TyCtxt};
use rustc_middle::util::Providers;
use rustc_session::config::OutputFilenames;
use rustc_session::Session;
use rustc_span::{sym, Symbol};
use rustc_target::spec::{Arch, Os};

mod alloc_support;
mod cgu;
mod const_raw;
pub(crate) use mires_marker_abi::descriptor;
mod driver;
mod dts;
mod identity;
mod item;
mod jir;
pub(crate) use rcgjs_object::jsast;
mod link;
mod naming;
mod opts;
mod unwind_check;
mod value;
mod vtable;

static DEFAULT_LOCAL_CODEGEN_FN_ATTRS: OnceLock<
    for<'tcx> fn(TyCtxt<'tcx>, LocalDefId) -> CodegenFnAttrs,
> = OnceLock::new();
static DEFAULT_EXTERN_CODEGEN_FN_ATTRS: OnceLock<
    for<'tcx> fn(TyCtxt<'tcx>, DefId) -> CodegenFnAttrs,
> = OnceLock::new();

/// Whether `def_id` is a targeted candidate map/iterator method whose rustc MIR inlining is
/// suppressed via `codegen_fn_attrs` (`InlineAttr::Never`) so `jsc-link`'s native collection
/// planner sees intact method call boundaries without patching external crates.
pub(crate) fn should_prevent_mir_inline(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    let crate_sym = tcx.crate_name(def_id.krate);
    let crate_name = crate_sym.as_str();
    if !matches!(crate_name, "hashlink" | "indexmap" | "mires_std" | "std") {
        return false;
    }
    if tcx.def_kind(def_id) != DefKind::AssocFn {
        return false;
    }
    let Some(method_sym) = tcx.opt_item_name(def_id) else {
        return false;
    };
    let method = method_sym.as_str();
    let Some(parent) = tcx.opt_parent(def_id) else {
        return false;
    };
    if !matches!(tcx.def_kind(parent), DefKind::Impl { .. }) {
        return false;
    }
    let self_ty = tcx.type_of(parent).skip_binder();
    let owner_ty = match *self_ty.kind() {
        ty::Ref(_, inner, Mutability::Not) => inner,
        _ => self_ty,
    };
    let ty::Adt(adt_def, _) = *owner_ty.kind() else {
        return false;
    };
    let adt_did = adt_def.did();
    if adt_did.krate != def_id.krate {
        return false;
    }
    let type_sym = tcx.item_name(adt_did);
    let type_name = type_sym.as_str();
    let mod_sym = tcx.opt_parent(adt_did).and_then(|p| tcx.opt_item_name(p));
    let mod_name = mod_sym.as_ref().map(Symbol::as_str);
    let grand_mod_sym = tcx
        .opt_parent(adt_did)
        .and_then(|p| tcx.opt_parent(p))
        .and_then(|gp| tcx.opt_item_name(gp));
    let grand_mod_name = grand_mod_sym.as_ref().map(Symbol::as_str);

    match (crate_name, grand_mod_name, mod_name, type_name) {
        ("hashlink", _, Some("linked_hash_map"), "LinkedHashMap") => matches!(
            method,
            "new"
                | "with_capacity"
                | "default"
                | "len"
                | "is_empty"
                | "clear"
                | "insert"
                | "replace"
                | "get"
                | "get_mut"
                | "get_key_value"
                | "contains_key"
                | "remove"
                | "remove_entry"
                | "front"
                | "back"
                | "pop_front"
                | "pop_back"
                | "to_back"
                | "iter"
                | "keys"
                | "values"
                | "into_iter"
                | "clone"
                | "drop"
                | "reserve"
                | "shrink_to_fit"
        ),
        ("hashlink", _, Some("linked_hash_map"), "Iter" | "Keys" | "Values" | "IntoIter") => {
            matches!(
                method,
                "next" | "next_back" | "size_hint" | "len" | "clone" | "default" | "drop"
            )
        }
        ("indexmap", _, Some("map"), "IndexMap") => matches!(
            method,
            "new"
                | "with_capacity"
                | "default"
                | "len"
                | "is_empty"
                | "clear"
                | "insert"
                | "insert_full"
                | "get"
                | "get_mut"
                | "get_key_value"
                | "get_key_value_mut"
                | "get_full"
                | "get_full_mut"
                | "get_index"
                | "get_index_mut"
                | "get_index_of"
                | "contains_key"
                | "remove"
                | "remove_entry"
                | "swap_remove"
                | "swap_remove_entry"
                | "swap_remove_full"
                | "swap_remove_index"
                | "shift_remove"
                | "shift_remove_entry"
                | "shift_remove_full"
                | "shift_remove_index"
                | "pop"
                | "first"
                | "first_mut"
                | "last"
                | "last_mut"
                | "iter"
                | "keys"
                | "values"
                | "into_iter"
                | "clone"
                | "reserve"
                | "reserve_exact"
                | "shrink_to_fit"
                | "shrink_to"
        ),
        ("indexmap", Some("map"), Some("iter"), "Iter" | "Keys" | "Values" | "IntoIter") => {
            matches!(
                method,
                "next"
                    | "next_back"
                    | "size_hint"
                    | "len"
                    | "count"
                    | "nth"
                    | "nth_back"
                    | "clone"
                    | "default"
                    | "drop"
            )
        }
        ("indexmap", _, Some("set"), "IndexSet") => matches!(
            method,
            "new"
                | "with_capacity"
                | "default"
                | "len"
                | "is_empty"
                | "clear"
                | "insert"
                | "insert_full"
                | "contains"
                | "get"
                | "get_full"
                | "get_index"
                | "get_index_of"
                | "remove"
                | "swap_remove"
                | "swap_remove_full"
                | "swap_remove_index"
                | "shift_remove"
                | "shift_remove_full"
                | "shift_remove_index"
                | "take"
                | "swap_take"
                | "shift_take"
                | "pop"
                | "first"
                | "last"
                | "iter"
                | "into_iter"
                | "clone"
                | "reserve"
                | "reserve_exact"
                | "shrink_to_fit"
                | "shrink_to"
        ),
        ("indexmap", Some("set"), Some("iter"), "Iter" | "IntoIter") => matches!(
            method,
            "next"
                | "next_back"
                | "size_hint"
                | "len"
                | "count"
                | "nth"
                | "nth_back"
                | "clone"
                | "default"
                | "drop"
        ),
        ("mires_std" | "std", _, Some("hash_map" | "map"), "HashMap") => matches!(
            method,
            "new"
                | "with_capacity"
                | "default"
                | "len"
                | "is_empty"
                | "clear"
                | "contains_key"
                | "get"
                | "get_mut"
                | "insert"
                | "remove"
                | "reserve"
                | "shrink_to_fit"
                | "shrink_to"
                | "drop"
        ),
        ("mires_std" | "std", _, Some("hash_set" | "set"), "HashSet") => matches!(
            method,
            "new"
                | "with_capacity"
                | "default"
                | "len"
                | "is_empty"
                | "clear"
                | "contains"
                | "insert"
                | "remove"
                | "reserve"
                | "shrink_to_fit"
                | "shrink_to"
                | "drop"
        ),
        _ => false,
    }
}

fn provide_local_codegen_fn_attrs(tcx: TyCtxt<'_>, def_id: LocalDefId) -> CodegenFnAttrs {
    let orig = DEFAULT_LOCAL_CODEGEN_FN_ATTRS
        .get()
        .expect("default local codegen_fn_attrs provider initialized");
    let mut attrs = orig(tcx, def_id);
    if should_prevent_mir_inline(tcx, def_id.to_def_id()) {
        attrs.inline = rustc_hir::attrs::InlineAttr::Never;
    }
    attrs
}

fn provide_extern_codegen_fn_attrs(tcx: TyCtxt<'_>, def_id: DefId) -> CodegenFnAttrs {
    let orig = DEFAULT_EXTERN_CODEGEN_FN_ATTRS
        .get()
        .expect("default extern codegen_fn_attrs provider initialized");
    let mut attrs = orig(tcx, def_id);
    if should_prevent_mir_inline(tcx, def_id) {
        attrs.inline = rustc_hir::attrs::InlineAttr::Never;
    }
    attrs
}

pub struct JsCodegenBackend;

impl CodegenBackend for JsCodegenBackend {
    fn name(&self) -> &'static str {
        "js"
    }

    fn provide(&self, providers: &mut Providers) {
        let _ = DEFAULT_LOCAL_CODEGEN_FN_ATTRS.set(providers.queries.codegen_fn_attrs);
        providers.queries.codegen_fn_attrs = provide_local_codegen_fn_attrs;
        let _ = DEFAULT_EXTERN_CODEGEN_FN_ATTRS.set(providers.extern_queries.codegen_fn_attrs);
        providers.extern_queries.codegen_fn_attrs = provide_extern_codegen_fn_attrs;
    }

    fn init(&self, sess: &Session) {
        use rustc_session::config::Lto;

        opts::init(sess);
        identity::init(sess);

        match sess.lto() {
            Lto::No | Lto::ThinLocal => {}
            Lto::Thin | Lto::Fat => {
                sess.dcx().fatal("LTO is not supported by rustc_codegen_js");
            }
        }
    }

    fn thin_lto_supported(&self) -> bool {
        false
    }

    fn target_config(&self, sess: &Session) -> TargetConfig {
        // We never emit machine code, but rustc still checks that the target's ABI-required
        // features are enabled and warns otherwise, so report the mandated ones (cg_clif
        // src/lib.rs:156-172).
        let target_features = match sess.target.arch {
            Arch::X86_64 if sess.target.os != Os::None => {
                vec![sym::fxsr, sym::sse, sym::sse2, Symbol::intern("x87")]
            }
            Arch::AArch64 => match &sess.target.os {
                Os::None => vec![],
                Os::MacOs => vec![sym::neon, sym::aes, sym::sha2, sym::sha3],
                _ => vec![sym::neon],
            },
            // The backend's own target (scripts/compile.sh). WebAssembly has no ABI-required
            // features — `Target::abi_required_features` returns nothing for it — and every wasm
            // feature is a pure code generation choice we never make, so the set is empty.
            Arch::Wasm32 | Arch::Wasm64 => vec![],
            _ => vec![],
        };

        // `f16`/`f128` are out of scope for the spike.
        TargetConfig {
            unstable_target_features: target_features.clone(),
            target_features,
            has_reliable_f16: false,
            has_reliable_f16_math: false,
            has_reliable_f128: false,
            has_reliable_f128_math: false,
        }
    }

    fn target_cpu(&self, sess: &Session) -> String {
        match sess.opts.cg.target_cpu {
            Some(ref name) => name,
            None => sess.target.cpu.as_ref(),
        }
        .to_owned()
    }

    fn print_version(&self) {
        println!("rustc_codegen_js version {}", env!("CARGO_PKG_VERSION"));
    }

    fn codegen_crate(&self, tcx: TyCtxt<'_>) -> Box<dyn Any> {
        if tcx.sess.codegen_units().as_usize() > 1 {
            // More than one CGU still codegens fine, but rustc refuses to copy several object
            // files onto a single `-o` path, so the .js output would go missing.
            tcx.dcx().warn(
                "rustc_codegen_js expects `-Ccodegen-units=1`; with more than one codegen unit \
                 rustc will not copy the emitted JavaScript to the `-o` path",
            );
        }
        Box::new(rustc_codegen_ssa::base::codegen_crate(
            driver::JsDriver,
            tcx,
        ))
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        outputs: &OutputFilenames,
        crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        let (modules, work_products) = ongoing_codegen
            .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<driver::JsDriver>>()
            .unwrap()
            .join(sess, crate_info);

        // `--emit=obj` with no link step never reaches `CodegenBackend::link`, but the object it
        // leaves behind *is* the program `scripts/compile.sh` runs. Prune it here, so the one
        // crate case gets the same dead-code elimination and zombie reporting as a real link.
        if link::is_standalone_object(sess) {
            link::prune_objects(sess, outputs, &modules);
        }

        (modules, work_products)
    }

    fn link(
        &self,
        sess: &Session,
        compiled_modules: CompiledModules,
        crate_info: CrateInfo,
        metadata: EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
        link::link(sess, compiled_modules, crate_info, metadata, outputs);
    }
}

/// Entry point for the hot-plugged backend (`-Zcodegen-backend=<this dylib>`).
// The single exported symbol rustc loads; the attribute is the only unsafe in the crate.
#[allow(
    unsafe_code,
    reason = "rustc loads this unmangled entry point via dlsym"
)]
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    Box::new(JsCodegenBackend)
}
