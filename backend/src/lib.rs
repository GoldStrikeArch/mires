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
fn known_type_prevents_mir_inline(known: jir::classify::KnownType, method: &str) -> bool {
    match known {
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
                | "get_key_value"
                | "get_mut"
                | "insert"
                | "remove"
                | "remove_entry"
                | "entry"
                | "iter"
                | "iter_mut"
                | "keys"
                | "values"
                | "values_mut"
                | "into_iter"
                | "into_keys"
                | "into_values"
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
                | "iter"
                | "into_iter"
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
        jir::classify::KnownType::Rc | jir::classify::KnownType::Arc => matches!(
            method,
            "new"
                | "new_in"
                | "new_cyclic"
                | "new_cyclic_in"
                | "clone"
                | "deref"
                | "as_ref"
                | "borrow"
                | "drop"
                | "from"
                | "default"
                | "copy_from_slice"
                | "from_slice"
                | "from_box_in"
                | "eq"
                | "ne"
                | "strong_count"
                | "weak_count"
                | "downgrade"
                | "is_unique"
                | "get_mut"
                | "get_mut_unchecked"
                | "make_mut"
                | "try_unwrap"
                | "as_ptr"
                | "into_raw"
                | "into_raw_with_allocator"
                | "from_raw"
                | "from_raw_in"
                | "increment_strong_count"
                | "increment_strong_count_in"
                | "decrement_strong_count"
                | "decrement_strong_count_in"
        ),
        jir::classify::KnownType::Weak => matches!(
            method,
            "new"
                | "new_in"
                | "default"
                | "clone"
                | "drop"
                | "upgrade"
                | "strong_count"
                | "weak_count"
                | "ptr_eq"
                | "as_ptr"
                | "into_raw"
                | "into_raw_with_allocator"
                | "from_raw"
                | "from_raw_in"
        ),
        jir::classify::KnownType::StdRandomState => matches!(method, "new" | "default"),
        jir::classify::KnownType::RefCell => matches!(
            method,
            "new" | "borrow" | "borrow_mut" | "into_inner" | "get_mut" | "replace"
        ),
        jir::classify::KnownType::RefCellRef => method == "deref",
        jir::classify::KnownType::RefCellRefMut => matches!(method, "deref" | "deref_mut"),
        jir::classify::KnownType::Mutex => matches!(
            method,
            "new" | "lock" | "try_lock" | "into_inner" | "get_mut" | "is_poisoned" | "clear_poison"
        ),
        jir::classify::KnownType::MutexGuard => matches!(method, "deref" | "deref_mut" | "drop"),
        jir::classify::KnownType::RwLock => matches!(
            method,
            "new"
                | "read"
                | "try_read"
                | "write"
                | "try_write"
                | "into_inner"
                | "get_mut"
                | "is_poisoned"
                | "clear_poison"
        ),
        jir::classify::KnownType::RwLockReadGuard => matches!(method, "deref" | "drop"),
        jir::classify::KnownType::RwLockWriteGuard => {
            matches!(method, "deref" | "deref_mut" | "drop")
        }
        jir::classify::KnownType::Vec => matches!(
            method,
            "truncate"
                | "clear"
                | "remove"
                | "swap_remove"
                | "insert"
                | "split_off"
                | "resize"
                | "extend_from_slice"
                | "clone"
                | "extend"
                | "repeat"
                | "append"
        ),
        _ => false,
    }
}

fn is_primitive_to_string_impl(tcx: TyCtxt<'_>, def_id: DefId, self_ty: ty::Ty<'_>) -> bool {
    // Blanket `impl<T: Display + ?Sized> SpecToString for T` handles `f64` (and `optimize_for_size`
    // integer impls), which have no concrete `impl SpecToString` of their own.
    if tcx
        .get_diagnostic_name(def_id)
        .is_some_and(|diag| diag.as_str() == "mires_spec_to_string")
    {
        return true;
    }
    if !matches!(
        self_ty.kind(),
        ty::Int(_) | ty::Uint(_) | ty::Bool | ty::Char | ty::Float(ty::FloatTy::F64)
    ) {
        return false;
    }
    let Some(assoc) = tcx.opt_associated_item(def_id) else {
        return false;
    };
    let ty::AssocContainer::TraitImpl(Ok(trait_item)) = assoc.container else {
        return false;
    };
    if tcx
        .get_diagnostic_name(trait_item)
        .is_some_and(|diag| diag.as_str() == "to_string_method")
    {
        return true;
    }
    let trait_id = tcx.parent(trait_item);
    tcx.crate_name(trait_id.krate).as_str() == "alloc"
        && tcx.item_name(trait_id).as_str() == "SpecToString"
        && tcx
            .opt_parent(trait_id)
            .and_then(|m| tcx.opt_item_name(m))
            .is_some_and(|s| s.as_str() == "string")
}

pub(crate) fn should_prevent_mir_inline(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    let crate_sym = tcx.crate_name(def_id.krate);
    let crate_name = crate_sym.as_str();
    if !matches!(
        crate_name,
        "core" | "alloc" | "mires_std" | "std" | "mires" | "mires_js"
    ) {
        return false;
    }
    if tcx.def_kind(def_id) == DefKind::Fn {
        if crate_name == "alloc" {
            let is_from_elem_diag = tcx
                .get_diagnostic_name(def_id)
                .is_some_and(|d| d.as_str() == "vec_from_elem");
            let is_from_elem_fn = tcx
                .opt_item_name(def_id)
                .is_some_and(|s| s.as_str() == "from_elem")
                && tcx
                    .opt_parent(def_id)
                    .and_then(|m| tcx.opt_item_name(m))
                    .is_some_and(|s| s.as_str() == "vec");
            return is_from_elem_diag || is_from_elem_fn;
        }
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
    if crate_name == "alloc"
        && method == "from_elem_global"
        && tcx
            .opt_associated_item(def_id)
            .and_then(|assoc| assoc.trait_item_def_id())
            .and_then(|tid| tcx.opt_parent(tid))
            .and_then(|tr| tcx.opt_item_name(tr))
            .is_some_and(|s| s.as_str() == "SpecFromElemGlobal")
    {
        return true;
    }
    let self_ty = tcx.type_of(parent).skip_binder();
    if crate_name == "alloc"
        && matches!(method, "spec_to_string" | "to_string")
        && is_primitive_to_string_impl(tcx, def_id, self_ty)
    {
        return true;
    }
    let owner_ty = match self_ty.kind() {
        ty::Ref(_, inner, _) => inner,
        _ => self_ty,
    };
    if matches!(owner_ty.kind(), ty::Str) {
        return crate_name == "core" && method == "encode_utf16";
    }
    if matches!(owner_ty.kind(), ty::Slice(_)) {
        return (crate_name == "alloc" && method == "to_vec")
            || (crate_name == "core"
                && matches!(
                    method,
                    "reverse" | "starts_with" | "ends_with" | "eq" | "cmp" | "copy_from_slice"
                ));
    }
    let ty::Adt(adt_def, _) = owner_ty.kind() else {
        return false;
    };
    let adt_did = adt_def.did();
    if adt_did.krate != def_id.krate {
        return false;
    }
    if let Some(known) = jir::classify::classify_known_path(tcx, adt_did) {
        return known_type_prevents_mir_inline(known, method);
    }

    if crate_name == "alloc" {
        if tcx.lang_items().string() == Some(adt_did)
            && matches!(method, "from_utf16" | "from_utf16_lossy" | "pop")
        {
            return true;
        }
        if tcx.is_diagnostic_item(sym::Vec, adt_did)
            && known_type_prevents_mir_inline(jir::classify::KnownType::Vec, method)
        {
            return true;
        }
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

    if crate_name == "core"
        && tcx.item_name(adt_did).as_str() == "Cell"
        && tcx.opt_parent(adt_did).is_some_and(|m| {
            tcx.opt_item_name(m).is_some_and(|s| s.as_str() == "cell")
                && tcx.opt_parent(m).is_some_and(DefId::is_crate_root)
        })
        && method == "swap"
    {
        return true;
    }

    if crate_name == "core"
        && tcx.item_name(adt_did).as_str() == "EncodeUtf16"
        && tcx
            .opt_parent(adt_did)
            .filter(|&m| tcx.opt_item_name(m).is_some_and(|s| s.as_str() == "iter"))
            .and_then(|m| tcx.opt_parent(m))
            .and_then(|gp| tcx.opt_item_name(gp))
            .is_some_and(|s| s.as_str() == "str")
    {
        return matches!(method, "next" | "size_hint" | "count");
    }

    if matches!(crate_name, "mires_std" | "std") {
        let item_sym = tcx.item_name(adt_did);
        let parent_mod = tcx
            .opt_parent(adt_did)
            .and_then(|m| tcx.opt_item_name(m))
            .map(|s| s.as_str().to_owned());
        if parent_mod.as_deref() == Some("hash_map") {
            return match item_sym.as_str() {
                "OccupiedEntry" => matches!(
                    method,
                    "key" | "get" | "get_mut" | "into_mut" | "insert" | "remove" | "remove_entry"
                ),
                "VacantEntry" => matches!(method, "key" | "into_key" | "insert" | "insert_entry"),
                "Iter" | "IterMut" | "Keys" | "Values" | "ValuesMut" | "IntoIter" | "IntoKeys"
                | "IntoValues" => {
                    matches!(method, "next" | "size_hint" | "len" | "clone" | "default")
                }
                _ => false,
            };
        }
        if parent_mod.as_deref() == Some("hash_set") {
            return match item_sym.as_str() {
                "Iter" | "IntoIter" => {
                    matches!(method, "next" | "size_hint" | "len" | "clone" | "default")
                }
                _ => false,
            };
        }
    }

    if matches!(crate_name, "mires" | "mires_js") {
        let item_sym = tcx.item_name(adt_did);
        let parent_mod = tcx
            .opt_parent(adt_did)
            .and_then(|m| tcx.opt_item_name(m))
            .map(|s| s.as_str().to_owned());
        if parent_mod.as_deref() == Some("map") {
            return match item_sym.as_str() {
                "HashMap" => matches!(
                    method,
                    "new"
                        | "default"
                        | "len"
                        | "is_empty"
                        | "clear"
                        | "insert"
                        | "get"
                        | "get_mut"
                        | "remove"
                        | "contains_key"
                        | "entry"
                        | "iter"
                        | "iter_mut"
                        | "keys"
                        | "values"
                        | "values_mut"
                        | "into_iter"
                        | "drop"
                ),
                "OccupiedEntry" => matches!(
                    method,
                    "key" | "get" | "get_mut" | "into_mut" | "insert" | "remove" | "remove_entry"
                ),
                "VacantEntry" => matches!(method, "key" | "into_key" | "insert"),
                "Iter" | "IterMut" => matches!(method, "next" | "size_hint"),
                _ => false,
            };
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
            driver::JsDriver::new(tcx),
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
