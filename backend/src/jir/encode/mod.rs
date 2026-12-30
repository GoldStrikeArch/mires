//! MIR -> JIR-S: the tcx side of the schema in `mires-object`.
//!
//! [`EncodeCore`] holds the shared encoding state used by functions, statics, and vtables, while
//! [`FnEncoder`] wraps it with the concrete [`Instance`] and [`mir::Body`] needed for function
//! encoding so static and vtable encoders can never accidentally touch MIR.
//!
//! Every produced [`Body`] is verified against the codegen unit's crate-scope [`Interns`] before
//! being returned; a verification failure produces [`EncodeDecline::Invalid`], never a panic.

mod call;
mod constant;
mod mir;
mod origins;

use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::sync::OnceLock;

use rustc_abi::Size;
use rustc_hir::def_id::DefId;
use rustc_middle::mir as rustc_mir;
use rustc_middle::ty::print::with_no_trimmed_paths;
use rustc_middle::ty::{self, ExistentialTraitRef, Instance, Ty, TyCtxt, TypeFoldable, VtblEntry};

use mires_object::jir::decline::EncodeDecline;
use mires_object::jir::interns::StrId;
use mires_object::jir::origin::{OriginId, OriginKind, OriginTable, SourceFactId};
use mires_object::jir::semantic::{
    Body, BodySemantic, ConstTree, DefinitionId, DirectItemRef, ItemId, StaticBody, TypeId,
    VtableBody, VtableMethod,
};

use super::types::{definition_id, trait_ref_key, type_name, TypeCx};
use super::JirItem;
use crate::cgu::CguCx;
use crate::item::JsName;
use crate::value::typing_env;

use self::call::PendingExternImport;
use self::constant::MAX_CONST_MEMORY_BYTES;
use self::origins::{local_names, OriginRecorder};

/// The encoded JIR item together with any auxiliary link-level item references (vtables,
/// `#[js_extern]` imports, panic lang items, reified function items, host closure callbacks)
/// discovered while walking MIR.
pub(crate) struct EncodedJir {
    pub(crate) item: JirItem,
    pub(crate) extra_refs: BTreeSet<JsName>,
}

type PendingVtable<'tcx> = (Ty<'tcx>, Option<ExistentialTraitRef<'tcx>>);

struct FinishedEncoded<'tcx> {
    encoded: EncodedJir,
    pending_defaults: Vec<Instance<'tcx>>,
    pending_imports: Vec<PendingExternImport>,
    pending_vtables: Vec<PendingVtable<'tcx>>,
}

/// Whether the debug-only self checks (postcard round trip of every body) run.
fn self_check() -> bool {
    if cfg!(debug_assertions) {
        return true;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var_os("MIRES_JIR_SELFCHECK").is_some_and(|value| value == "1"))
}

fn flush_finished<'tcx>(cgu: &mut CguCx<'tcx>, finished: FinishedEncoded<'tcx>) -> EncodedJir {
    cgu.queue_pending_defaults(finished.pending_defaults);
    for import in finished.pending_imports {
        import.intern_into(cgu);
    }
    for (ty, principal) in finished.pending_vtables {
        crate::vtable::intern_vtable(cgu, ty, principal);
    }
    finished.encoded
}

/// Encodes a monomorphic function body.
pub(crate) fn function<'tcx>(
    cgu: &mut CguCx<'tcx>,
    instance: Instance<'tcx>,
    mir: &rustc_mir::Body<'tcx>,
) -> Result<EncodedJir, EncodeDecline> {
    let finished = {
        let mut encoder = FnEncoder::new(cgu.type_cx(), instance, mir);
        let body = encoder.function_body();
        encoder.finish_encoded(body)
    }?;
    Ok(flush_finished(cgu, finished))
}

/// Encodes a `static`: its identity, type, and decoded initializer.
pub(crate) fn static_item<'tcx>(
    cgu: &mut CguCx<'tcx>,
    def_id: DefId,
) -> Result<EncodedJir, EncodeDecline> {
    let finished = {
        let mut types = cgu.type_cx();
        let tcx = types.tcx;
        let path_str = with_no_trimmed_paths!(tcx.def_path_str(def_id));
        let path = types.str(&path_str);
        let root = origins::source_fact(&mut types, tcx.def_span(def_id), None);
        let mut encoder = EncodeCore::new(types, path, root);
        let body = encoder.static_body(def_id, path_str);
        encoder.finish_encoded(body)
    }?;
    Ok(flush_finished(cgu, finished))
}

/// Encodes the vtable of `ty as dyn trait_ref` (`vtable.rs` builds the JavaScript array).
pub(crate) fn vtable<'tcx>(
    cgu: &mut CguCx<'tcx>,
    ty: Ty<'tcx>,
    trait_ref: Option<ExistentialTraitRef<'tcx>>,
) -> Result<JirItem, EncodeDecline> {
    let (item, pending_defaults) = {
        let mut types = cgu.type_cx();
        let tcx = types.tcx;
        let path = types.str(&with_no_trimmed_paths!(match trait_ref {
            Some(trait_ref) => format!("<{ty} as {trait_ref}> vtable"),
            None => format!("<{ty}> vtable"),
        }));
        let root = trait_ref.and_then(|trait_ref| {
            origins::source_fact(&mut types, tcx.def_span(trait_ref.def_id), None)
        });
        let mut encoder = EncodeCore::new(types, path, root);
        let result = encoder.vtable_body(ty, trait_ref);
        encoder.finish(result)
    }?;
    cgu.queue_pending_defaults(pending_defaults);
    Ok(item)
}

/// Encoding state shared by functions, statics, and vtables.
struct EncodeCore<'a, 'tcx> {
    types: TypeCx<'a, 'tcx>,
    /// Extra item references discovered during encoding (panic lang items, runtime `Unsize`
    /// vtables, `#[js_extern]` imports, reified function items, host closure bodies).
    extra_refs: BTreeSet<JsName>,
    /// `#[js_extern]` module imports discovered during encoding, interned into `CguCx` on commit.
    pending_imports: Vec<PendingExternImport>,
    /// Vtables to intern into `CguCx` after releasing the encoder's exclusive borrow on `interns`.
    pending_vtables: Vec<PendingVtable<'tcx>>,
    origins: OriginRecorder,
}

impl<'a, 'tcx> EncodeCore<'a, 'tcx> {
    fn new(types: TypeCx<'a, 'tcx>, item_path: StrId, root: Option<SourceFactId>) -> Self {
        Self {
            types,
            extra_refs: BTreeSet::new(),
            pending_imports: Vec::new(),
            pending_vtables: Vec::new(),
            origins: OriginRecorder::new(item_path, root),
        }
    }

    fn tcx(&self) -> TyCtxt<'tcx> {
        self.types.tcx
    }

    fn direct_item(&mut self, instance: Instance<'tcx>) -> DirectItemRef {
        self.types.direct_item(instance)
    }

    /// Normalizes an already-monomorphized type and interns its descriptor.
    fn type_id(&mut self, ty: Ty<'tcx>) -> Result<TypeId, EncodeDecline> {
        let ty = self
            .tcx()
            .normalize_erasing_regions(typing_env(), ty::Unnormalized::new_wip(ty));
        self.types.type_id(ty)
    }

    fn finish_encoded(
        mut self,
        result: Result<Body, EncodeDecline>,
    ) -> Result<FinishedEncoded<'tcx>, EncodeDecline> {
        if let Ok(Body::Function(func)) = &result {
            if matches!(
                func.semantic,
                BodySemantic::JsExport
                    | BodySemantic::JsExportUnchecked
                    | BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
                    | BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs
            ) {
                let default_fns = self.types.interns().reachable_export_default_fns(
                    func.signature
                        .arguments
                        .iter()
                        .copied()
                        .chain([func.signature.result]),
                );
                for name_id in default_fns {
                    if let Some(name) = self.types.interns().str(name_id) {
                        self.extra_refs.insert(JsName::new(name.to_owned()));
                    }
                }
            }
        }
        let extra_refs = std::mem::take(&mut self.extra_refs);
        let pending_imports = std::mem::take(&mut self.pending_imports);
        let pending_vtables = std::mem::take(&mut self.pending_vtables);
        let (item, pending_defaults) = self.finish(result)?;
        Ok(FinishedEncoded {
            encoded: EncodedJir { item, extra_refs },
            pending_defaults,
            pending_imports,
            pending_vtables,
        })
    }

    /// Verifies the body and its origins, runs the debug-only postcard round trip, and commits the
    /// RAII type transaction. Any `?` early return drops `self.types` without committing, rolling
    /// back inserted placeholders and export schemas automatically.
    fn finish(
        self,
        result: Result<Body, EncodeDecline>,
    ) -> Result<(JirItem, Vec<Instance<'tcx>>), EncodeDecline> {
        let body = result?;
        let origins = self.origins.finish();
        {
            let interns = self.types.interns();
            body.verify(&interns.types, interns)
                .and_then(|()| body.verify_origins(&origins))
                .map_err(|error| EncodeDecline::Invalid {
                    message: error.message,
                })?;
        }
        if self_check() {
            round_trip(&body, &origins).map_err(|message| EncodeDecline::Codec { message })?;
        }
        let pending_defaults = self.types.commit();
        Ok((JirItem { body, origins }, pending_defaults))
    }

    fn static_body(&mut self, def_id: DefId, path_str: String) -> Result<Body, EncodeDecline> {
        let tcx = self.tcx();
        // Compiler-synthesized nested statics (`DefKind::Static { nested: true, .. }`, e.g. the
        // backing allocation of `static S: &[T] = &[...]`) have no HIR node, so `tcx.type_of`
        // panics (ICEs). References to immutable nested statics are decoded directly as constant
        // memory in `constant.rs`; decline the standalone synthetic item cleanly here.
        if !matches!(
            tcx.def_kind(def_id),
            rustc_hir::def::DefKind::Static { nested: false, .. }
        ) || tcx.is_foreign_item(def_id)
        {
            return Err(EncodeDecline::ConstantEvaluation { ty: path_str });
        }
        let ty =
            tcx.normalize_erasing_regions(typing_env(), tcx.type_of(def_id).instantiate_identity());
        let type_id = self.type_id(ty)?;
        let init = self.static_initializer(def_id, ty)?;
        Ok(Body::Static(StaticBody {
            item: ItemId {
                definition: definition_id(tcx, def_id),
                instantiation: type_id.0,
            },
            ty: type_id,
            init,
            mutable: tcx.is_mutable_static(def_id),
        }))
    }

    /// The evaluated initializer of a `static`, decoded at the static's type.
    ///
    /// The static's own allocation may be mutable (a `static mut`, interior mutability); that is
    /// the value it starts with, not memory the program cannot write, so only the size limit
    /// applies to it. Memory it points into is checked as any constant memory is.
    fn static_initializer(
        &mut self,
        def_id: DefId,
        ty: Ty<'tcx>,
    ) -> Result<ConstTree, EncodeDecline> {
        let tcx = self.tcx();
        let allocation = tcx
            .eval_static_initializer(def_id)
            .map_err(|_| EncodeDecline::ConstantEvaluation { ty: type_name(ty) })?;
        let allocation = allocation.inner();
        if allocation.len() as u64 > MAX_CONST_MEMORY_BYTES {
            return Err(EncodeDecline::ConstantMemoryTooLarge);
        }
        self.const_tree(allocation, Size::ZERO, ty, 0)
    }

    fn vtable_body(
        &mut self,
        ty: Ty<'tcx>,
        trait_ref: Option<ExistentialTraitRef<'tcx>>,
    ) -> Result<Body, EncodeDecline> {
        let tcx = self.tcx();
        let concrete = self.type_id(ty)?;
        let entries: &[VtblEntry<'tcx>] = match trait_ref {
            Some(trait_ref) => {
                let trait_ref = trait_ref.with_self_ty(tcx, ty);
                tcx.vtable_entries(tcx.erase_and_anonymize_regions(trait_ref))
            }
            None => TyCtxt::COMMON_VTABLE_ENTRIES,
        };
        let [VtblEntry::MetadataDropInPlace, VtblEntry::MetadataSize, VtblEntry::MetadataAlign, trailing @ ..] =
            entries
        else {
            return Err(EncodeDecline::Invalid {
                message: "vtable does not begin with rustc's 3-slot (drop, size, align) header"
                    .to_owned(),
            });
        };
        let (size, align) = match tcx.layout_of(typing_env().as_query_input(ty)) {
            Ok(layout) => (
                layout.size.bytes(),
                NonZeroU64::new(layout.align.bytes()).unwrap_or(NonZeroU64::MIN),
            ),
            Err(_) => (0, NonZeroU64::MIN),
        };
        let drop_in_place = if !ty.needs_drop(tcx, typing_env()) {
            None
        } else {
            let glue = Instance::resolve_drop_glue(tcx, ty);
            match glue.def {
                ty::InstanceKind::Shim(ty::ShimKind::DropGlue(_, None)) => None,
                _ => Some(self.direct_item(glue)),
            }
        };
        let mut methods = Vec::with_capacity(trailing.len());
        for entry in trailing {
            methods.push(match *entry {
                VtblEntry::Vacant => VtableMethod::Vacant,
                VtblEntry::Method(instance) => VtableMethod::Method(self.direct_item(instance)),
                VtblEntry::TraitVPtr(super_trait_ref) => {
                    let principal = ty::ExistentialTraitRef::erase_self_ty(tcx, super_trait_ref);
                    let name = self.types.namer.vtable_name(ty, Some(principal));
                    VtableMethod::TraitVPtr(self.types.str(name.as_str()))
                }
                VtblEntry::MetadataDropInPlace
                | VtblEntry::MetadataSize
                | VtblEntry::MetadataAlign => {
                    return Err(EncodeDecline::Invalid {
                        message: "unexpected vtable metadata entry after 3-slot header".to_owned(),
                    });
                }
            });
        }
        let trait_key = trait_ref.map(|trait_ref| trait_ref_key(tcx, trait_ref));
        let instantiation = match trait_key {
            Some(key) if key.args_hash != 0 => {
                let mut hasher = mires_object::jir::hash::Hasher128::new();
                hasher.write(b"mires.vtable.inst.v1\0");
                hasher.write(&concrete.0.to_le_bytes());
                hasher.write(&key.args_hash.to_le_bytes());
                let digest = hasher.finish();
                (u128::from(digest.hi) << 64) | u128::from(digest.lo)
            }
            _ => concrete.0,
        };
        Ok(Body::Vtable(VtableBody {
            item: ItemId {
                definition: trait_key
                    .map(mires_object::jir::semantic::TraitRefKey::def)
                    .unwrap_or(DefinitionId {
                        crate_id: 0,
                        local_hash: 0,
                    }),
                instantiation,
            },
            concrete,
            trait_ref: trait_key,
            drop_in_place,
            size,
            align,
            methods,
        }))
    }
}

/// Function-specific encoder wrapping [`EncodeCore`] with the concrete [`Instance`] and MIR body.
struct FnEncoder<'a, 'tcx> {
    core: EncodeCore<'a, 'tcx>,
    instance: Instance<'tcx>,
    mir: &'a rustc_mir::Body<'tcx>,
    /// Pre-interned [`TypeId`] for each MIR local in `0..local_count`, avoiding repeated
    /// monomorphization + `type_id_hash` queries on unprojected `Place`s and `Copy`/`Move`
    /// `Operand`s.
    local_tys: Vec<TypeId>,
}

impl<'a, 'tcx> FnEncoder<'a, 'tcx> {
    fn new(
        mut types: TypeCx<'a, 'tcx>,
        instance: Instance<'tcx>,
        mir: &'a rustc_mir::Body<'tcx>,
    ) -> Self {
        let tcx = types.tcx;
        let path = types.str(&with_no_trimmed_paths!(tcx.def_path_str(instance.def_id())));
        let root = origins::source_fact(&mut types, mir.span, Some(mir.span)).or_else(|| {
            origins::source_fact(&mut types, tcx.def_span(instance.def_id()), Some(mir.span))
        });
        Self {
            core: EncodeCore::new(types, path, root),
            instance,
            mir,
            local_tys: Vec::new(),
        }
    }

    fn tcx(&self) -> TyCtxt<'tcx> {
        self.core.tcx()
    }

    /// Instantiates and normalizes `value` for the function being encoded.
    fn monomorphize<T>(&self, value: T) -> T
    where
        T: TypeFoldable<TyCtxt<'tcx>> + Copy,
    {
        self.instance.instantiate_mir_and_normalize_erasing_regions(
            self.tcx(),
            typing_env(),
            ty::EarlyBinder::bind(self.tcx(), value),
        )
    }

    fn type_id(&mut self, ty: Ty<'tcx>) -> Result<TypeId, EncodeDecline> {
        let ty = self.monomorphize(ty);
        self.core.types.type_id(ty)
    }

    fn origin(
        &mut self,
        kind: OriginKind,
        info: rustc_mir::SourceInfo,
        local_name: Option<StrId>,
    ) -> OriginId {
        self.core
            .origins
            .record(&mut self.core.types, self.mir, kind, info, local_name)
    }

    fn finish_encoded(
        self,
        result: Result<Body, EncodeDecline>,
    ) -> Result<FinishedEncoded<'tcx>, EncodeDecline> {
        self.core.finish_encoded(result)
    }
}

/// Postcard round trip of a body and its origins: the debug-only self check.
fn round_trip(body: &Body, origins: &OriginTable) -> Result<(), String> {
    let bytes = postcard::to_allocvec(body).map_err(|error| error.to_string())?;
    let decoded: Body = postcard::from_bytes(&bytes).map_err(|error| error.to_string())?;
    if decoded != *body {
        return Err("late-IR body does not survive a postcard round trip".to_owned());
    }
    let bytes = postcard::to_allocvec(origins).map_err(|error| error.to_string())?;
    let decoded: OriginTable = postcard::from_bytes(&bytes).map_err(|error| error.to_string())?;
    if decoded != *origins {
        return Err("late-IR origin table does not survive a postcard round trip".to_owned());
    }
    Ok(())
}

pub(crate) fn item_id<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> ItemId {
    ItemId {
        definition: definition_id(tcx, instance.def_id()),
        instantiation: tcx.type_id_hash(instance.ty(tcx, typing_env())).as_u128(),
    }
}

/// Decodes the `#[js_export]` `link_section` of a function item, if present.
pub(crate) fn fn_export_section<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: Instance<'tcx>,
) -> Option<mires_marker_abi::export::ExportSection> {
    let ty::InstanceKind::Item(def_id) = instance.def else {
        return None;
    };
    if !matches!(
        tcx.def_kind(def_id),
        rustc_hir::def::DefKind::Fn | rustc_hir::def::DefKind::AssocFn
    ) {
        return None;
    }
    let section = tcx.codegen_fn_attrs(def_id).link_section?;
    mires_marker_abi::export::parse_export_section(section.as_str())
}

/// Whether `instance` is a function tagged with marshaled `#[js_export]`.
pub(crate) fn is_js_export_fn<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> bool {
    fn_export_section(tcx, instance).is_some_and(|section| section.is_marshaled())
}

/// Whether `instance` is an internal return-marshaling helper for `#[js_export] async fn`.
pub(crate) fn is_js_export_out_fn<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> bool {
    let ty::InstanceKind::Item(def_id) = instance.def else {
        return false;
    };
    if !matches!(
        tcx.def_kind(def_id),
        rustc_hir::def::DefKind::Fn | rustc_hir::def::DefKind::AssocFn
    ) {
        return false;
    }
    tcx.codegen_fn_attrs(def_id)
        .link_section
        .is_some_and(|section| section.as_str() == mires_marker_abi::export::EXPORT_OUT_SECTION)
}

/// Emitted parameter names of `instance` for `.d.ts` signature synthesis.
pub(crate) fn dts_params<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: Instance<'tcx>,
    mir: &rustc_mir::Body<'tcx>,
) -> Vec<String> {
    let debug = local_names(mir);
    let mut params = Vec::new();
    for local in mir.args_iter() {
        if mir.spread_arg == Some(local) {
            let ty = instance.instantiate_mir_and_normalize_erasing_regions(
                tcx,
                typing_env(),
                ty::EarlyBinder::bind(tcx, mir.local_decls[local].ty),
            );
            if let ty::Tuple(tys) = ty.kind() {
                for i in 0..tys.len() {
                    params.push(format!("_{}$e{i}", local.as_usize()));
                }
                continue;
            }
        }
        let name = debug
            .get(local.as_usize())
            .and_then(|n| n.clone())
            .unwrap_or_else(|| format!("_{}", local.as_usize()));
        params.push(name);
    }
    if instance.def.requires_caller_location(tcx) {
        params.push("$loc".to_owned());
    }
    params
}
