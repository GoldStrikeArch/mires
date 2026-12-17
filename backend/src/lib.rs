//! `rustc_codegen_mires` — an out-of-tree rustc codegen backend that encodes monomorphized MIR
//! into JIR-S binary objects (`mires-object`) for whole-program linking and JavaScript emission
//! by `mires-link`.
//!
//! Plug-in mechanics are modeled on `rustc_codegen_cranelift`: the crate is a `dylib` exposing
//! `__rustc_codegen_backend`, and `codegen_crate` delegates to
//! `rustc_codegen_ssa::base::codegen_crate` so rustc drives monomorphization, partitioning, and
//! output-file bookkeeping.

#![feature(rustc_private)]

extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_errors;
extern crate rustc_hashes;
extern crate rustc_hir;
extern crate rustc_index;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_mir_dataflow;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_structures;
extern crate rustc_symbol_mangling;
extern crate rustc_target;

// Linking against rustc_driver prevents duplicating functions and statics that are already part of
// the host rustc process (cg_clif src/lib.rs:29-31).
#[expect(
    unused_extern_crates,
    reason = "links against rustc_driver in the host rustc process"
)]
extern crate rustc_driver;

use std::any::Any;
use std::sync::OnceLock;

use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModules, CrateInfo, TargetConfig};
use rustc_data_structures::unord::UnordSet;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_hir::Mutability;
use rustc_metadata::EncodedMetadata;
use rustc_middle::dep_graph::IncrCompSession;
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrs;
use rustc_middle::ty::{self, TyCtxt};
use rustc_middle::util::Providers;
use rustc_session::config::OutputFilenames;
use rustc_session::{CodegenBackendInit, EarlySession, Session};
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

/// Whether `def_id` is a standard library `HashMap` / `HashSet` / `BTreeMap` (or `btree_map`
/// iterator) method whose rustc MIR inlining is suppressed via `codegen_fn_attrs`
/// (`InlineAttr::Never`) so `mires-link`'s native collection planner sees intact method call
/// boundaries.
pub(crate) fn should_prevent_mir_inline(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    let crate_sym = tcx.crate_name(def_id.krate);
    let crate_name = crate_sym.as_str();
    if !matches!(crate_name, "core" | "alloc" | "mires_std" | "std") {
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
    let owner_ty = match self_ty.kind() {
        ty::Ref(_, inner, Mutability::Not) => inner,
        _ => self_ty,
    };
    let ty::Adt(adt_def, _) = owner_ty.kind() else {
        return false;
    };
    let adt_did = adt_def.did();
    if adt_did.krate != def_id.krate {
        return false;
    }
    if let Some(known) = jir::classify::classify_known_path(tcx, adt_did) {
        return match known {
            jir::classify::KnownType::StdHashMap => matches!(
                method,
                "new"
                    | "with_capacity"
                    | "with_hasher"
                    | "with_capacity_and_hasher"
                    | "default"
                    | "clone"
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
            jir::classify::KnownType::StdHashSet => matches!(
                method,
                "new"
                    | "with_capacity"
                    | "with_hasher"
                    | "with_capacity_and_hasher"
                    | "default"
                    | "clone"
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
            jir::classify::KnownType::BTreeMap => matches!(
                method,
                "new"
                    | "default"
                    | "clone"
                    | "clear"
                    | "get"
                    | "contains_key"
                    | "get_mut"
                    | "insert"
                    | "remove"
                    | "into_iter"
                    | "iter"
                    | "keys"
                    | "values"
                    | "len"
                    | "is_empty"
            ),
            jir::classify::KnownType::Rc | jir::classify::KnownType::Arc => {
                matches!(
                    method,
                    "new" | "clone" | "deref" | "as_ref" | "borrow" | "drop"
                )
            }
            jir::classify::KnownType::RefCell => matches!(
                method,
                "new" | "borrow" | "borrow_mut" | "into_inner" | "get_mut" | "replace"
            ),
            jir::classify::KnownType::RefCellRef => method == "deref",
            jir::classify::KnownType::RefCellRefMut => matches!(method, "deref" | "deref_mut"),
            _ => false,
        };
    }

    if crate_name == "alloc" {
        let item_sym = tcx.item_name(adt_did);
        if matches!(item_sym.as_str(), "Iter" | "Keys" | "Values" | "IntoIter")
            && tcx
                .opt_parent(adt_did)
                .filter(|&m| tcx.opt_item_name(m).is_some_and(|s| s.as_str() == "map"))
                .and_then(|m| tcx.opt_parent(m))
                .and_then(|gp| tcx.opt_item_name(gp))
                .is_some_and(|s| s.as_str() == "btree")
        {
            return matches!(
                method,
                "default" | "next" | "size_hint" | "next_back" | "len" | "clone"
            );
        }
    }

    false
}

fn provide_local_codegen_fn_attrs(tcx: TyCtxt<'_>, def_id: LocalDefId) -> CodegenFnAttrs {
    let orig = DEFAULT_LOCAL_CODEGEN_FN_ATTRS
        .get()
        .expect("default local codegen_fn_attrs provider initialized");
    let mut attrs = orig(tcx, def_id);
    if should_prevent_mir_inline(tcx, def_id.to_def_id()) {
        attrs.inline = rustc_attr_ir::InlineAttr::Never;
    }
    attrs
}

fn provide_extern_codegen_fn_attrs(tcx: TyCtxt<'_>, def_id: DefId) -> CodegenFnAttrs {
    let orig = DEFAULT_EXTERN_CODEGEN_FN_ATTRS
        .get()
        .expect("default extern codegen_fn_attrs provider initialized");
    let mut attrs = orig(tcx, def_id);
    if should_prevent_mir_inline(tcx, def_id) {
        attrs.inline = rustc_attr_ir::InlineAttr::Never;
    }
    attrs
}

pub struct JsCodegenBackend {
    identity_verified: bool,
}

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

    fn init(&mut self, sess: &EarlySession) -> (CodegenBackendInit, TargetConfig) {
        use rustc_session::config::LtoCli;

        opts::init(sess);
        self.identity_verified = identity::init_early(sess);

        match (sess.target.requires_lto, sess.early_lto()) {
            (true, _) | (false, LtoCli::Yes | LtoCli::Fat | LtoCli::NoParam | LtoCli::Thin) => {
                sess.dcx().fatal("LTO is not supported by mires");
            }
            (false, LtoCli::Unspecified | LtoCli::No) => {}
        }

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
            // The backend's default target (`wasm32-unknown-unknown`). WebAssembly has no
            // ABI-required features — `Target::abi_required_features` returns nothing for it —
            // and every wasm feature is a pure code generation choice we never make, so the set
            // is empty.
            Arch::Wasm32 | Arch::Wasm64 => vec![],
            _ => vec![],
        };

        // Intrinsics lowered natively by `mires-link` whose `core` fallback bodies (notably `libm`
        // wrappers for float math and branch bodies for `integer_min`/`integer_max`) are never
        // needed. Leave `fallback_rustc_intrinsics` empty so MIR inlining never bypasses native
        // `type_id_eq` optimization and lowering.
        let init = CodegenBackendInit {
            backend_target_features: vec![],
            replaced_rustc_intrinsics: vec![
                sym::sqrt,
                sym::powi,
                sym::sin,
                sym::cos,
                sym::powf,
                sym::exp,
                sym::exp2,
                sym::log,
                sym::log10,
                sym::log2,
                sym::fma,
                sym::fmuladd,
                sym::floor,
                sym::ceil,
                sym::trunc,
                sym::round,
                sym::round_ties_even,
                sym::minimum,
                sym::maximum,
                sym::minimum_number_nsz,
                sym::maximum_number_nsz,
                sym::fabs,
                sym::copysign,
                sym::integer_min,
                sym::integer_max,
            ],
            fallback_rustc_intrinsics: vec![],
            thin_lto_supported: false,
        };

        // `f16`/`f16b`/`f128` are out of scope for JS lowering.
        let config = TargetConfig {
            rust_target_features: UnordSet::from_iter(target_features),
            has_reliable_f16: false,
            has_reliable_f16_math: false,
            has_reliable_f16b: false,
            has_reliable_f128: false,
            has_reliable_f128_math: false,
        };

        (init, config)
    }

    fn target_cpu(&self, sess: &Session) -> String {
        match sess.opts.cg.target_cpu {
            Some(ref name) => name,
            None => sess.target.cpu.as_ref(),
        }
        .to_owned()
    }

    fn print_version(&self) {
        println!("mires version {}", env!("CARGO_PKG_VERSION"));
    }

    fn codegen_crate(&self, tcx: TyCtxt<'_>) -> Box<dyn Any> {
        if !self.identity_verified {
            identity::init(tcx.sess);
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
        incr_comp_session: Option<&mut IncrCompSession>,
    ) -> Box<dyn Any> {
        ongoing_codegen
            .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<driver::JsDriver>>()
            .unwrap()
            .join(sess, incr_comp_session)
    }

    fn perform_lto(
        &self,
        pending_lto: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&mut IncrCompSession>,
        crate_info: &CrateInfo,
    ) -> CompiledModules {
        pending_lto
            .downcast::<rustc_codegen_ssa::back::write::PendingLto<driver::JsDriver>>()
            .unwrap()
            .perform_lto(sess, incr_comp_session, crate_info)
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
#[expect(
    unsafe_code,
    reason = "rustc loads this unmangled entry point via dlsym"
)]
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    Box::new(JsCodegenBackend {
        identity_verified: false,
    })
}
