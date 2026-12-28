//! The AOT driver: the `rustc_codegen_ssa` half that turns codegen units into binary JIR object
//! files.
//!
//! Modeled on cg_clif's `src/driver/aot.rs`. Each CGU is encoded into a pure binary object file
//! (`mires_object::object`) that `mires-link` reads directly or out of `.rlib` archives.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::convert::Infallible;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use rustc_ast::expand::allocator::AllocatorMethod;
use rustc_codegen_ssa::back::lto::ThinModule;
use rustc_codegen_ssa::back::write::{
    CodegenContext, FatLtoInput, ModuleConfig, SharedEmitter, TargetMachineFactoryFn, ThinLtoInput,
};
use rustc_codegen_ssa::traits::{ExtraBackendMethods, WriteBackendMethods};
use rustc_codegen_ssa::{CachedModuleCodegen, CompiledModule, ModuleCodegen, ModuleKind};
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_data_structures::sync::IntoDynSyncSend;
use rustc_errors::DiagCtxt;
use rustc_middle::dep_graph::IncrCompSession;
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::print::with_no_trimmed_paths;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::OutputFilenames;
use rustc_session::output::OutputType;
use rustc_session::Session;
use rustc_span::Symbol;
use rustc_structures::CrateType;

use mires_object::jir::codec::Codec;

use crate::cgu::{CguCx, CrateCaches};
use crate::item::{
    object_identity, Interns, ItemKind, JsItem, JsItemPayload, JsName, Linkage, ObjectIdentity,
    SynthesizedItem, Zombie,
};

/// A codegen unit's worth of JIR items ready for pure-binary object serialization.
pub(crate) struct JsModule {
    pub(crate) crate_name: String,
    pub(crate) items: Vec<JsItem>,
    /// What the object header records about this compilation.
    pub(crate) identity: ObjectIdentity,
    /// Byte codec for this CGU's sections (`Codec::None` for ephemeral leaf `dev` objects;
    /// `Codec::Lz4` for `.rlib` archives and optimized builds, unless overridden via
    /// `MIRES_OBJECT_CODEC`).
    pub(crate) codec: Codec,
    /// The crate-scope tables every JIR body in `items` refers into.
    pub(crate) interns: Interns,
}

impl JsModule {
    fn new(crate_name: &str, identity: ObjectIdentity, codec: Codec) -> JsModule {
        JsModule {
            crate_name: crate_name.to_owned(),
            items: Vec::new(),
            identity,
            codec,
            interns: Interns::new(),
        }
    }
}

/// Selects the byte codec for CGU `.rcgu.o` objects produced in this crate compilation.
///
/// Honors an explicit non-empty `MIRES_OBJECT_CODEC` override (`"deflate"`, `"none"`, `"lz4"`).
/// Otherwise, ephemeral leaf `dev` program crates (unoptimized and emitting only program crate
/// types such as `bin`, `cdylib`, or `dylib`, with no `.rlib` output) use [`Codec::None`] to
/// skip LZ4 compress/decompress on every edit-compile-link cycle. All `.rlib` crates (including
/// combined `["cdylib", "rlib"]` builds) and all optimized builds keep [`Codec::Lz4`] so cached
/// archives stay compact on disk.
fn select_object_codec(
    crate_types: &[CrateType],
    is_optimized: bool,
    env_override: Option<&str>,
) -> Codec {
    if let Some(raw) = env_override.filter(|val| !val.is_empty()) {
        return match raw {
            "deflate" => Codec::Deflate,
            "none" => Codec::None,
            _ => Codec::Lz4,
        };
    }
    if !is_optimized && !crate_types.is_empty() && crate_types.iter().all(crate::link::is_program) {
        Codec::None
    } else {
        Codec::Lz4
    }
}

fn codegen_cgu(
    tcx: TyCtxt<'_>,
    cgu_name: Symbol,
    shared_caches: Option<Arc<CrateCaches>>,
    codec: Codec,
) -> JsModule {
    let _timer = tcx
        .prof
        .generic_activity_with_arg("codegen cgu", cgu_name.as_str());

    // Every zombie message names a type or a def path, and rendering one of those *trimmed* runs
    // the `trimmed_def_paths` query, which asserts that a diagnostic was emitted before the session
    // ends. A zombie is not a diagnostic: it is recorded now and only reported if the link step
    // finds it reachable, which for an rlib never happens. Rendering untrimmed keeps the assertion
    // out of it — the paths in a zombie message should be unambiguous anyway.
    with_no_trimmed_paths!(codegen_cgu_inner(tcx, cgu_name, shared_caches, codec))
}

fn codegen_cgu_inner(
    tcx: TyCtxt<'_>,
    cgu_name: Symbol,
    shared_caches: Option<Arc<CrateCaches>>,
    codec: Codec,
) -> JsModule {
    let cgu = tcx.codegen_unit(cgu_name);
    let mono_items = cgu.items_in_deterministic_order(tcx);

    let crate_name = tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE);
    let mut cx = CguCx::new(tcx, shared_caches);

    for (mono_item, _) in mono_items {
        match mono_item {
            MonoItem::Fn(instance) => {
                let item = codegen_jir_fn(&mut cx, instance);
                if tcx.sess.panic_strategy() == rustc_target::spec::PanicStrategy::Unwind {
                    crate::unwind_check::reject_unwind_crossing_calls(tcx, instance);
                }
                cx.push_claimed(item);
            }
            MonoItem::Static(def_id) => {
                let item = codegen_jir_static(&mut cx, def_id);
                cx.push_claimed(item);
            }
            MonoItem::GlobalAsm(item_id) => {
                let def_id = item_id.owner_id.to_def_id();
                let span = tcx.def_span(def_id);
                let message = "`global_asm!` is not supported by mires".to_string();
                let zombies = vec![Zombie {
                    loc: tcx.sess.source_map().span_to_diagnostic_string(span),
                    message: message.clone(),
                }];
                let name = cx.namer.synthetic_name(
                    "global_asm",
                    &format!("{:?}\u{1}{span:?}", item_id.owner_id),
                );
                let debug_path = with_no_trimmed_paths!(tcx.def_path_str(def_id));
                // Global assembly is emitted whether or not anything names it, so it is its own
                // root: the zombie in it is always reported.
                let refs = BTreeSet::from([JsName::new("__rt".to_owned())]);
                cx.push_item(JsItem::new_synthesized(
                    name.clone(),
                    ItemKind::Static,
                    SynthesizedItem::GlobalAsmPoison { message },
                    refs,
                    zombies,
                    Linkage::rooted(name),
                    debug_path,
                ));
            }
        }
    }

    cx.finish(
        crate_name.as_str(),
        object_identity(tcx.sess),
        codec,
        |cx, inst| {
            let item = codegen_jir_fn(cx, inst);
            if tcx.sess.panic_strategy() == rustc_target::spec::PanicStrategy::Unwind {
                crate::unwind_check::reject_unwind_crossing_calls(tcx, inst);
            }
            item
        },
    )
}

/// Whether the body carries unwind cleanup that only the JIR lane can keep.
fn requires_cleanup_lowering<'tcx>(
    cx: &CguCx<'tcx>,
    instance: rustc_middle::ty::Instance<'tcx>,
) -> bool {
    let tcx = cx.tcx;
    tcx.sess.panic_strategy() == rustc_target::spec::PanicStrategy::Unwind
        && tcx
            .instance_mir(instance.def)
            .basic_blocks
            .iter()
            .any(|block| block.is_cleanup)
}

/// Resolves the most specific MIR statement or terminator source span for an encoding decline,
/// falling back to the item's `def_span` when no MIR body is available or the span is dummy.
fn decline_span<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: rustc_hir::def_id::DefId,
    mir: Option<&rustc_middle::mir::Body<'tcx>>,
    decline: &mires_object::jir::decline::EncodeDecline,
) -> rustc_span::Span {
    use mires_object::jir::decline::EncodeDecline;
    if let Some(body) = mir {
        let candidate = match decline {
            EncodeDecline::AtStatement { block, index, .. } => {
                let bb = rustc_middle::mir::BasicBlock::from_u32(*block);
                body.basic_blocks
                    .get(bb)
                    .and_then(|bb_data| bb_data.statements.get(*index as usize))
                    .map(|stmt| stmt.source_info.span)
            }
            EncodeDecline::AtTerminator { block, .. } => {
                let bb = rustc_middle::mir::BasicBlock::from_u32(*block);
                body.basic_blocks
                    .get(bb)
                    .map(|bb_data| bb_data.terminator.source_info.span)
            }
            _ => None,
        };
        if let Some(span) = candidate.filter(|span| !span.is_dummy()) {
            return span;
        }
    }
    tcx.def_span(def_id)
}

/// Collects link-level dependencies from a JIR encoding result, or records the decline as an
/// `Unsupported` zombie when encoding failed.
fn collect_jir_outcome<'tcx>(
    cx: &CguCx<'tcx>,
    name: &JsName,
    def_id: rustc_hir::def_id::DefId,
    mir: Option<&rustc_middle::mir::Body<'tcx>>,
    encoded: Result<crate::jir::encode::EncodedJir, mires_object::jir::decline::EncodeDecline>,
    on_decline: impl FnOnce(
        &mires_object::jir::decline::EncodeDecline,
    ) -> (Option<mires_object::jir::semantic::ItemId>, String),
) -> (JsItemPayload, BTreeSet<JsName>, Vec<Zombie>) {
    match encoded {
        Ok(encoded) => {
            let mut refs = encoded.extra_refs;
            {
                let interns = cx.interns();
                for dep in encoded.item.body.link_dependencies() {
                    if let Some(dep_name) = interns.str(dep) {
                        refs.insert(JsName::new(dep_name.to_owned()));
                    }
                }
            }
            // Keep any self-reference out of `refs` so dependency ordering stays acyclic.
            refs.remove(name);
            (JsItemPayload::encoded(encoded.item), refs, Vec::new())
        }
        Err(decline) => {
            let span = decline_span(cx.tcx, def_id, mir, &decline);
            let loc = cx.tcx.sess.source_map().span_to_diagnostic_string(span);
            let (item, message) = on_decline(&decline);
            let zombies = vec![Zombie { loc, message }];
            (
                JsItemPayload::declined(item, decline),
                BTreeSet::new(),
                zombies,
            )
        }
    }
}

/// Builds a JIR-only function item: encodes MIR to JIR-S and populates `refs` from the JIR
/// body's dependencies plus auxiliary refs for link-time reachability.
fn codegen_jir_fn<'tcx>(
    cx: &mut CguCx<'tcx>,
    instance: rustc_middle::ty::Instance<'tcx>,
) -> JsItem {
    let tcx = cx.tcx;
    let mir = tcx.instance_mir(instance.def);
    let name = cx.namer.fn_name(instance);
    let linkage = cx.namer.linkage_of(instance);
    let debug_path = with_no_trimmed_paths!(tcx.def_path_str(instance.def_id()));
    let dts = if linkage.is_exported() {
        let params = crate::jir::encode::dts_params(tcx, instance, mir);
        let mode = if crate::jir::encode::is_js_export_fn(tcx, instance) {
            crate::dts::DtsRenderMode::JsExport
        } else {
            crate::dts::DtsRenderMode::Raw
        };
        crate::dts::signature(tcx, instance, &params, mode)
    } else {
        None
    };

    let encoded = crate::jir::encode::function(cx, instance, mir);
    let (jir, refs, zombies) = collect_jir_outcome(
        cx,
        &name,
        instance.def_id(),
        Some(mir),
        encoded,
        |decline| {
            let message = if requires_cleanup_lowering(cx, instance) {
                format!(
                    "{} (encoding: {decline})",
                    mires_object::item::CLEANUP_LOWERING_REQUIRED
                )
            } else {
                format!("JIR encoding declined: {decline}")
            };
            (Some(crate::jir::encode::item_id(tcx, instance)), message)
        },
    );
    JsItem::new_jir(name, ItemKind::Fn, refs, zombies, linkage, debug_path, jir).with_dts(dts)
}

/// Builds a JIR-only static item. See [`codegen_jir_fn`].
fn codegen_jir_static<'tcx>(cx: &mut CguCx<'tcx>, def_id: rustc_hir::def_id::DefId) -> JsItem {
    let tcx = cx.tcx;
    let name = cx.namer.static_name(def_id);
    let linkage = cx
        .namer
        .linkage_of(rustc_middle::ty::Instance::mono(tcx, def_id));
    let debug_path = with_no_trimmed_paths!(tcx.def_path_str(def_id));

    let encoded = crate::jir::encode::static_item(cx, def_id);
    let (jir, refs, zombies) = collect_jir_outcome(cx, &name, def_id, None, encoded, |decline| {
        (None, format!("JIR encoding declined: {decline}"))
    });
    JsItem::new_jir(
        name,
        ItemKind::Static,
        refs,
        zombies,
        linkage,
        debug_path,
        jir,
    )
}

/// Write a codegen unit out as a binary JIR object file and describe it to rustc.
fn emit_module(
    output_filenames: &OutputFilenames,
    prof: &SelfProfilerRef,
    module: JsModule,
    kind: ModuleKind,
    name: String,
) -> Result<CompiledModule, String> {
    let tmp_file = output_filenames.temp_path_for_cgu(OutputType::Object, &name);

    let bytes = crate::item::write_object_with_codec(
        &module.items,
        &module.crate_name,
        &module.identity,
        module.interns,
        &Default::default(),
        module.codec,
    );

    if let Err(err) = fs::write(&tmp_file, &bytes) {
        return Err(format!(
            "error writing object file `{}`: {err}",
            tmp_file.display()
        ));
    }

    if prof.enabled() {
        let artifact_name = tmp_file
            .file_name()
            .map_or(Cow::Borrowed(name.as_str()), |file| file.to_string_lossy());
        prof.artifact_size("object_file", artifact_name, bytes.len() as u64);
    }

    Ok(CompiledModule {
        name,
        kind,
        object: Some(tmp_file),
        global_asm_object: None,
        dwarf_object: None,
        bytecode: None,
        assembly: None,
        llvm_ir: None,
    })
}

#[derive(Clone)]
pub(crate) struct JsDriver {
    caches: IntoDynSyncSend<Option<Arc<CrateCaches>>>,
    object_codec: Codec,
}

impl JsDriver {
    pub(crate) fn new(tcx: TyCtxt<'_>) -> Self {
        // Share cross-CGU query caches only when incremental dep-graph tracking is off so every
        // CGU records its own query dependencies faithfully under `-C incremental`.
        let caches = (!tcx.dep_graph.is_fully_enabled()).then(|| Arc::new(CrateCaches::default()));
        let env_override = std::env::var("MIRES_OBJECT_CODEC").ok();
        let object_codec = select_object_codec(
            tcx.crate_types(),
            crate::opts::get().is_optimized(),
            env_override.as_deref(),
        );
        Self {
            caches: IntoDynSyncSend(caches),
            object_codec,
        }
    }
}

impl ExtraBackendMethods for JsDriver {
    type Module = JsModule;

    fn codegen_allocator<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        _module_name: &str,
        methods: &[AllocatorMethod],
    ) -> Self::Module {
        // The bodies live in `alloc_support.rs`, which is also where the heap they call into is
        // described. Nothing here is a dead code elimination root: a program that never allocates
        // drops the whole module.
        let mut module = JsModule::new(
            tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).as_str(),
            object_identity(tcx.sess),
            self.object_codec,
        );
        module.items = crate::alloc_support::shim_items(tcx, methods);
        module
    }

    fn compile_codegen_unit(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
        _bitcode_needed: bool,
    ) -> (ModuleCodegen<Self::Module>, u64) {
        let start_time = Instant::now();
        let caches = self.caches.0.clone();
        let codec = self.object_codec;

        let dep_node = tcx.codegen_unit(cgu_name).codegen_dep_node(tcx);
        let (module, _) = tcx.dep_graph.with_task(
            dep_node,
            tcx,
            || {
                let js_module = codegen_cgu(tcx, cgu_name, caches, codec);
                ModuleCodegen::new_regular(cgu_name.as_str().to_owned(), js_module)
            },
            Some(rustc_middle::dep_graph::hash_result),
        );

        (module, start_time.elapsed().as_nanos() as u64)
    }
}

impl WriteBackendMethods for JsDriver {
    type Module = JsModule;
    type ModuleBuffer = Infallible;
    type TargetMachine = ();
    type ThinData = Infallible;

    fn target_machine_factory(&self, _sess: &Session) -> TargetMachineFactoryFn<Self> {
        Arc::new(|_, _| ())
    }

    fn optimize_and_codegen_fat_lto(
        _sess: &Session,
        _cgcx: &CodegenContext,
        _shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        _modules: Vec<FatLtoInput<Self>>,
    ) -> CompiledModule {
        unreachable!("LTO is rejected in CodegenBackend::init")
    }

    fn run_thin_lto(
        _sess: &Session,
        _cgcx: &CodegenContext,
        _incr_comp_session: Option<&IncrCompSession>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        _modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<CachedModuleCodegen>) {
        unreachable!("LTO is rejected in CodegenBackend::init")
    }

    fn optimize(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        _module: &mut ModuleCodegen<Self::Module>,
        _config: &ModuleConfig,
    ) {
    }

    fn optimize_and_codegen_thin(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        _thin: ThinModule<Self>,
    ) -> CompiledModule {
        unreachable!("LTO is rejected in CodegenBackend::init")
    }

    fn codegen(
        cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        shared_emitter: &SharedEmitter,
        module: ModuleCodegen<Self::Module>,
        _config: &ModuleConfig,
    ) -> CompiledModule {
        let dcx = DiagCtxt::new(Box::new(shared_emitter.clone()));
        emit_module(
            &cgcx.output_filenames,
            prof,
            module.module_llvm,
            module.kind,
            module.name,
        )
        .unwrap_or_else(|err| dcx.handle().fatal(err))
    }

    fn serialize_module(_module: Self::Module, _is_thin: bool) -> Self::ModuleBuffer {
        unreachable!("LTO is rejected in CodegenBackend::init")
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use mires_object::item::{read_object_shared_lazy, AllocShimBody, AllocatorProvider};

    use super::*;

    #[test]
    fn select_object_codec_uses_none_only_for_ephemeral_leaf_dev_programs() {
        // Unoptimized leaf program crates use `Codec::None`.
        for ct in [CrateType::Executable, CrateType::Cdylib, CrateType::Dylib] {
            assert_eq!(select_object_codec(&[ct], false, None), Codec::None);
            assert_eq!(select_object_codec(&[ct], false, Some("")), Codec::None);
        }
        assert_eq!(
            select_object_codec(&[CrateType::Cdylib, CrateType::Executable], false, None),
            Codec::None
        );

        // `.rlib` crates (alone or combined with a program crate) and optimized builds stay LZ4.
        assert_eq!(
            select_object_codec(&[CrateType::Rlib], false, None),
            Codec::Lz4
        );
        assert_eq!(
            select_object_codec(&[CrateType::Cdylib, CrateType::Rlib], false, None),
            Codec::Lz4
        );
        assert_eq!(
            select_object_codec(&[CrateType::StaticLib], false, None),
            Codec::Lz4
        );
        assert_eq!(select_object_codec(&[], false, None), Codec::Lz4);
        assert_eq!(
            select_object_codec(&[CrateType::Executable], true, None),
            Codec::Lz4
        );
        assert_eq!(
            select_object_codec(&[CrateType::Cdylib], true, None),
            Codec::Lz4
        );

        // Explicit `MIRES_OBJECT_CODEC` overrides always win.
        assert_eq!(
            select_object_codec(&[CrateType::Cdylib], false, Some("lz4")),
            Codec::Lz4
        );
        assert_eq!(
            select_object_codec(&[CrateType::Cdylib], false, Some("deflate")),
            Codec::Deflate
        );
        assert_eq!(
            select_object_codec(&[CrateType::Rlib], true, Some("none")),
            Codec::None
        );
    }

    #[test]
    fn write_object_with_codec_none_round_trips_through_lazy_reader() {
        let item = JsItem::new_synthesized(
            JsName::new("alloc_marker".to_owned()),
            ItemKind::Alloc,
            SynthesizedItem::AllocShim {
                params: Vec::new(),
                body: AllocShimBody::Empty,
            },
            BTreeSet::new(),
            Vec::new(),
            Linkage::fixed(JsName::new("alloc_marker".to_owned())),
            "demo::alloc_marker".to_owned(),
        )
        .with_allocator_provider(AllocatorProvider::Default);
        let sources = BTreeMap::from([("src/lib.rs".to_owned(), "pub fn main() {}\n".to_owned())]);
        let bytes = crate::item::write_object_with_codec(
            &[item],
            "leaf_dev",
            &ObjectIdentity::default(),
            Interns::new(),
            &sources,
            Codec::None,
        );
        let backing: Arc<[u8]> = Arc::from(bytes);
        let len = backing.len();
        let read = read_object_shared_lazy(backing, 0..len)
            .expect("lazy read succeeds")
            .expect("valid mires object");
        assert_eq!(read.header.codec, Codec::None);
        assert_eq!(read.header.crate_name, "leaf_dev");
        assert_eq!(read.items.len(), 1);
        assert_eq!(read.items[0].name.as_str(), "alloc_marker");
        assert_eq!(read.sources().expect("lazy sources decode"), sources);
        read.verify_all_sections().expect("all checksums match");
    }
}
