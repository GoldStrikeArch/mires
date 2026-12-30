//! `TypeDescriptor::of(tcx, ty)`: every tcx-derived fact the JavaScript lowering asks of a type,
//! evaluated once per type per codegen unit and stored in the unit's crate-scope
//! [`TypeTable`](mires_object::jir::types::TypeTable).
//!
//! The answers come from [`crate::value`], [`crate::naming`], `coroutine_layout`, and `fn_sig`,
//! evaluated once per type so link-time lowering in `mires-link` never needs a `TyCtxt`.
//!
//! A descriptor is inserted as a [`TypeKind::Opaque`] placeholder before its components are
//! walked, so a recursive nominal type (`struct Node { next: Option<Box<Node>> }`) terminates, and
//! replaced by the finished descriptor afterwards. Every id inserted on behalf of one item is
//! tracked by an RAII [`TypeTxn`] guard that rolls them back automatically on [`Drop`] unless
//! explicitly committed; a placeholder can never survive a failed item or `?` early return.

use std::num::NonZeroU64;

use rustc_abi::{FieldIdx, FieldsShape, Size, TagEncoding, VariantIdx, Variants};
use rustc_hir::def_id::DefId;
use rustc_middle::ty::layout::{LayoutCx, TyAndLayout};
use rustc_middle::ty::{self, Instance, Ty, TyCtxt, TypeVisitableExt};

use mires_object::index_vec::IndexVec;
use mires_object::jir::decline::EncodeDecline;
use mires_object::jir::interns::{Interns, SigId, StrId};
use mires_object::jir::semantic::{DefinitionId, DirectItemRef, TraitRefKey};
use mires_object::jir::types::{
    AdtKind, CoroutineDesc, DropKind, EnumTagLayout, ExportFieldDefault, ExportFieldPolicy,
    ExportSchema, FieldDescriptor, FieldIdx as JirFieldIdx, FieldKey, FloatWidth, IntFacts,
    IntWidth, JsFacts, JsShape, LayoutFacts, LayoutShape, Niche, PointerForm, SavedLocal,
    SavedLocalId, SigAbi, SigDescriptor, TransparentField, TypeDescriptor, TypeId, TypeKind,
    VariantDescriptor, VariantIdx as JirVariantIdx, WireEnumRepr,
};

use crate::cgu::{BoundaryCache, CguEncodeCaches, CrateCaches};
use crate::naming::{ExportSchemaSource, Namer};
use crate::value::{self, typing_env};

/// RAII transaction guard over a shared [`Interns`] table.
///
/// Tracks every [`TypeId`] inserted during an encoding session and rolls back those type
/// descriptors and any associated `export_schemas` automatically on [`Drop`] unless
/// [`Self::commit`] is called.
pub(crate) struct TypeTxn<'a> {
    interns: &'a mut Interns,
    inserted: Vec<TypeId>,
    committed: bool,
}

impl<'a> TypeTxn<'a> {
    pub(crate) fn new(interns: &'a mut Interns) -> Self {
        Self {
            interns,
            inserted: Vec::new(),
            committed: false,
        }
    }

    pub(crate) fn interns(&self) -> &Interns {
        self.interns
    }

    pub(crate) fn interns_mut(&mut self) -> &mut Interns {
        self.interns
    }

    /// Inserts an [`TypeKind::Opaque`] placeholder for `id` if absent and records it for rollback.
    pub(crate) fn insert_placeholder(&mut self, id: TypeId) -> bool {
        if self.interns.has_type(id) {
            return false;
        }
        self.interns.intern_type(placeholder(id));
        self.inserted.push(id);
        true
    }

    /// Snapshot of inserted type count, used to roll back a single failed nested [`TypeCx::type_id`]
    /// call without disturbing earlier types in the same session.
    pub(crate) fn mark(&self) -> usize {
        self.inserted.len()
    }

    /// Rolls back every type descriptor and export schema inserted since `mark`.
    pub(crate) fn rollback_to(&mut self, mark: usize) {
        for id in self.inserted.drain(mark..) {
            self.interns.types.remove(id);
            self.interns.export_schemas.remove(&id);
        }
    }

    /// Disarms automatic rollback so all inserted types and export schemas remain committed.
    pub(crate) fn commit(mut self) {
        self.committed = true;
        self.inserted.clear();
    }
}

impl Drop for TypeTxn<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.rollback_to(0);
        }
    }
}

/// Whether a pointer type originates from a Rust reference or a raw pointer.
#[derive(Clone, Copy)]
enum PointerOrigin {
    Ref(rustc_hir::Mutability),
    Raw,
}

/// The state one type-encoding session shares with the body encoder.
pub(crate) struct TypeCx<'a, 'tcx> {
    pub(crate) tcx: TyCtxt<'tcx>,
    /// The codegen unit's namer: a `FnDef` type carries the JavaScript name of the item it
    /// resolves to.
    pub(crate) namer: &'a Namer<'tcx>,
    /// Per-CGU encoding caches borrowed from [`crate::cgu::CguCx`].
    pub(crate) caches: &'a mut CguEncodeCaches<'tcx>,
    /// Optional crate-wide L2 caches (present when incremental dep-graph tracking is off).
    pub(crate) shared_caches: Option<&'a CrateCaches>,
    /// RAII rollback guard over the unit's shared [`Interns`].
    txn: TypeTxn<'a>,
    /// Monomorphic `Default::default` instances referenced by export schemas created in this
    /// session, returned from [`Self::commit`] once the enclosing item verifies cleanly.
    pending_defaults: Vec<Instance<'tcx>>,
}

impl<'a, 'tcx> TypeCx<'a, 'tcx> {
    pub(crate) fn new(
        tcx: TyCtxt<'tcx>,
        namer: &'a Namer<'tcx>,
        interns: &'a mut Interns,
        caches: &'a mut CguEncodeCaches<'tcx>,
        shared_caches: Option<&'a CrateCaches>,
    ) -> Self {
        Self {
            tcx,
            namer,
            caches,
            shared_caches,
            txn: TypeTxn::new(interns),
            pending_defaults: Vec::new(),
        }
    }

    pub(crate) fn boundary_cache(&mut self) -> BoundaryCache<'_> {
        BoundaryCache::new(
            &mut self.caches.boundary_kinds,
            self.shared_caches.map(|shared| &shared.boundary_kinds),
        )
    }

    /// Resolves and caches a [`DirectItemRef`] (`ItemId` + interned link name) for `instance`.
    pub(crate) fn direct_item(&mut self, instance: Instance<'tcx>) -> DirectItemRef {
        if let Some(&cached) = self.caches.direct_items.get(&instance) {
            return cached;
        }
        let name = self.namer.fn_name(instance);
        let target = DirectItemRef {
            item: super::encode::item_id(self.tcx, instance),
            link_name: self.str(name.as_str()),
        };
        self.caches.direct_items.insert(instance, target);
        target
    }

    pub(crate) fn interns(&self) -> &Interns {
        self.txn.interns()
    }

    pub(crate) fn interns_mut(&mut self) -> &mut Interns {
        self.txn.interns_mut()
    }

    pub(crate) fn queue_pending_instance(&mut self, inst: Instance<'tcx>) {
        self.pending_defaults.push(inst);
    }

    /// Commits the type transaction permanently and returns any monomorphic on-demand instances
    /// discovered while encoding this item (`Default::default`, async future pollers).
    pub(crate) fn commit(self) -> Vec<Instance<'tcx>> {
        let Self {
            txn,
            pending_defaults,
            ..
        } = self;
        txn.commit();
        pending_defaults
    }

    /// Records the type's printed Rust path on its descriptor, which is what
    /// `core::any::type_name` returns (`with_no_trimmed_paths!(format!("{ty}"))`).
    ///
    /// Called only where a body asks for one — the `type_name` intrinsic — so the strings are
    /// paid for by the programs that read them.
    pub(crate) fn record_type_name(&mut self, ty: Ty<'tcx>) -> Result<(), EncodeDecline> {
        let id = self.type_id(ty)?;
        if self
            .txn
            .interns()
            .types
            .get(id)
            .is_none_or(|descriptor| descriptor.name.is_some())
        {
            return Ok(());
        }
        let name = self.str(&type_name(ty));
        if let Some(descriptor) = self.txn.interns_mut().types.get_mut(id) {
            descriptor.name = Some(name);
        }
        Ok(())
    }

    /// The `FnOnce::call_once` shim a `ClosureFnPointer` coercion of this closure names
    /// (`Instance::resolve_closure(.., ClosureKind::FnOnce)`).
    ///
    /// Only a non-capturing closure coerces, but the shim is cheap to resolve and the coercion is
    /// not visible from the type, so it is recorded for every closure.
    fn closure_fn_pointer_shim(
        &mut self,
        definition: DefId,
        arguments: ty::GenericArgs<'tcx>,
    ) -> Option<DirectItemRef> {
        let instance =
            ty::Instance::resolve_closure(self.tcx, definition, arguments, ty::ClosureKind::FnOnce);
        Some(self.direct_item(instance))
    }

    /// The item a `FnDef` type resolves to, with its emitted JavaScript name (used by
    /// `ReifyFnPointer` coercions and `const_eval_select`).
    fn fn_def_instance(
        &mut self,
        definition: DefId,
        arguments: ty::Binder<'tcx, ty::GenericArgs<'tcx>>,
    ) -> Option<DirectItemRef> {
        let arguments = arguments.no_bound_vars()?;
        let instance = ty::Instance::try_resolve(self.tcx, typing_env(), definition, arguments)
            .ok()
            .flatten()?;
        Some(self.direct_item(instance))
    }

    pub(crate) fn str(&mut self, value: &str) -> StrId {
        self.txn.interns_mut().intern_str(value)
    }

    /// The id of `ty`, describing it (and everything it mentions) on first use.
    ///
    /// `ty` must already be monomorphic and normalized.
    pub(crate) fn type_id(&mut self, ty: Ty<'tcx>) -> Result<TypeId, EncodeDecline> {
        let id = *self
            .caches
            .ty_ids
            .entry(ty)
            .or_insert_with(|| TypeId(self.tcx.type_id_hash(ty).as_u128()));
        if self.txn.interns().has_type(id) {
            return Ok(id);
        }
        let txn_mark = self.txn.mark();
        let defaults_mark = self.pending_defaults.len();
        // Insert first so recursive nominal arguments cannot recurse forever.
        self.txn.insert_placeholder(id);
        match self.describe_type(id, ty) {
            Ok(descriptor) => {
                self.txn.interns_mut().types.replace(descriptor);
                Ok(id)
            }
            Err(decline) => {
                self.txn.rollback_to(txn_mark);
                self.pending_defaults.truncate(defaults_mark);
                Err(decline)
            }
        }
    }

    fn describe_type(&mut self, id: TypeId, ty: Ty<'tcx>) -> Result<TypeDescriptor, EncodeDecline> {
        let layout_opt = self.tcx.layout_of(typing_env().as_query_input(ty)).ok();
        let kind = self.kind(ty, layout_opt)?;
        let layout = self.layout_facts(ty, layout_opt);
        let js = self.js_facts(ty, &kind, layout_opt)?;
        if let ty::Adt(definition, arguments) = ty.kind() {
            if let TypeKind::Adt { kind: adt_kind, .. } = &kind {
                self.record_export_schema(id, definition, arguments, adt_kind)?;
            }
        }
        Ok(TypeDescriptor {
            id,
            // Filled on demand by `record_type_name`: a printed path is a large string and only
            // the `type_name` intrinsic ever reads one, so paying for every type would put ~18 %
            // on section S1 for a fact almost nothing asks (see the workstream report).
            name: None,
            kind,
            layout,
            js,
        })
    }

    /// Populates `Interns::export_schemas` for an ADT when it carries `#[js_export]` or
    /// `#[derive(ToJs, FromJs)]` schema metadata (variant renames, wire field renames that differ
    /// from internal JS property keys, or `skip`/`default`/`skip_if_none` flags).
    fn record_export_schema(
        &mut self,
        id: TypeId,
        definition: ty::AdtDef<'tcx>,
        arguments: ty::GenericArgs<'tcx>,
        adt_kind: &AdtKind,
    ) -> Result<(), EncodeDecline> {
        let Some(loaded) = self.namer.export_schema_loaded(definition.did()) else {
            return Ok(());
        };
        let wire = &loaded.schema;
        if wire.is_empty() && loaded.source == ExportSchemaSource::JsExport {
            return Ok(());
        }
        let is_enum = definition.is_enum();
        let mut variant_names = Vec::new();
        let mut fields = Vec::new();
        let mut record_variant_fields =
            |this: &mut Self,
             v_idx: usize,
             variant_def: &ty::VariantDef,
             variant_fields: &[FieldDescriptor]| {
                let rust_variant = variant_def.name.as_str();
                if is_enum {
                    if let Some(js_var) = wire.variant_js_name(rust_variant) {
                        if js_var != rust_variant {
                            variant_names.push((JirVariantIdx(v_idx as u32), this.str(js_var)));
                        }
                    }
                }
                let variant_opt = is_enum.then_some(rust_variant);
                for (f_idx, (field_def, field_desc)) in variant_def
                    .fields
                    .iter()
                    .zip(variant_fields.iter())
                    .enumerate()
                {
                    let rust_field = field_def.name.as_str();
                    let wire_js_name = wire.field_js_name(variant_opt, rust_field);
                    let flags = wire.field_flags(variant_opt, rust_field);
                    let default_fn = if flags.needs_default() {
                        let field_ty = this.tcx.normalize_erasing_regions(
                            typing_env(),
                            field_def.ty(this.tcx, arguments),
                        );
                        resolve_default_instance(this.tcx, field_ty).map(|inst| {
                            this.pending_defaults.push(inst);
                            this.direct_item(inst)
                        })
                    } else {
                        None
                    };
                    let policy = if flags.is_skip() {
                        ExportFieldPolicy::Omit { default_fn }
                    } else {
                        let rename = this.export_field_js_name(
                            loaded.source,
                            rust_field,
                            wire_js_name,
                            field_desc.key,
                        );
                        let default = if flags.is_default() {
                            ExportFieldDefault::Default(default_fn)
                        } else {
                            ExportFieldDefault::Required
                        };
                        ExportFieldPolicy::Wire {
                            rename,
                            default,
                            skip_if_none: flags.skip_if_none(),
                        }
                    };
                    if !policy.is_default_policy() {
                        fields.push((
                            JirVariantIdx(v_idx as u32),
                            JirFieldIdx(f_idx as u32),
                            policy,
                        ));
                    }
                }
            };
        match adt_kind {
            AdtKind::Struct {
                fields: adt_fields, ..
            }
            | AdtKind::Union {
                fields: adt_fields, ..
            } => {
                if let Some(variant_def) = definition.variants().iter().next() {
                    record_variant_fields(self, 0, variant_def, adt_fields.as_slice());
                }
            }
            AdtKind::Enum { variants, .. } => {
                for (v_idx, (variant_def, variant_desc)) in definition
                    .variants()
                    .iter()
                    .zip(variants.iter())
                    .enumerate()
                {
                    record_variant_fields(self, v_idx, variant_def, variant_desc.fields.as_slice());
                }
            }
            AdtKind::Opaque => {}
        }
        let schema = ExportSchema::try_new(variant_names, fields).map_err(|error| {
            EncodeDecline::Invalid {
                message: error.message,
            }
        })?;
        self.txn.interns_mut().intern_export_schema(id, schema);
        Ok(())
    }

    fn export_field_js_name(
        &mut self,
        source: ExportSchemaSource,
        rust_field: &str,
        wire_js_name: Option<&str>,
        internal_key: FieldKey,
    ) -> Option<StrId> {
        let internal_str = match internal_key {
            FieldKey::Name(internal_id) => self.txn.interns().str(internal_id),
            FieldKey::Index(_) | FieldKey::Transparent => None,
        };
        if let Some(wn) = wire_js_name {
            return (internal_str != Some(wn)).then(|| self.str(wn));
        }
        // For derived `ToJs`/`FromJs` structs/variants, unrenamed named fields whose Rust name was
        // escaped internally (JS reserved words such as `r#class` -> `_class`, or literal `TAG` ->
        // `TAG_`) still use their exact Rust spelling on the JSON/JS wire.
        if source == ExportSchemaSource::DeriveCodec
            && !rust_field.starts_with(|c: char| c.is_ascii_digit())
            && matches!(internal_key, FieldKey::Name(_))
            && internal_str != Some(rust_field)
        {
            return Some(self.str(rust_field));
        }
        None
    }

    fn kind(
        &mut self,
        ty: Ty<'tcx>,
        layout: Option<TyAndLayout<'tcx>>,
    ) -> Result<TypeKind, EncodeDecline> {
        let tcx = self.tcx;
        Ok(match ty.kind() {
            ty::Bool => TypeKind::Bool,
            ty::Char => TypeKind::Char,
            ty::Int(_) | ty::Uint(_) => {
                let (signed, width) = value::int_info(tcx, ty)
                    .ok_or_else(|| EncodeDecline::IntegerWidth { ty: type_name(ty) })?;
                TypeKind::Integer { signed, width }
            }
            ty::Float(ty::FloatTy::F16) => TypeKind::Float(FloatWidth::F16),
            ty::Float(ty::FloatTy::F32) => TypeKind::Float(FloatWidth::F32),
            ty::Float(ty::FloatTy::F64) => TypeKind::Float(FloatWidth::F64),
            ty::Float(ty::FloatTy::F128) => TypeKind::Float(FloatWidth::F128),
            ty::Str => TypeKind::Str,
            ty::Never => TypeKind::Never,
            ty::Tuple(elements) => TypeKind::Tuple(
                elements
                    .iter()
                    .map(|element| self.type_id(element))
                    .collect::<Result<_, _>>()?,
            ),
            ty::Array(element, length) => TypeKind::Array {
                element: self.type_id(element)?,
                length: length
                    .try_to_target_usize(tcx)
                    .ok_or_else(|| EncodeDecline::ArrayLength { ty: type_name(ty) })?,
            },
            ty::Slice(element) => TypeKind::Slice(self.type_id(element)?),
            ty::Ref(_, pointee, mutable) => TypeKind::Reference {
                pointee: self.type_id(pointee)?,
                mutable: mutable.is_mut(),
            },
            ty::RawPtr(pointee, mutable) => TypeKind::RawPointer {
                pointee: self.type_id(pointee)?,
                mutable: mutable.is_mut(),
            },
            ty::Adt(definition, arguments) => self.adt_kind(ty, definition, arguments, layout)?,
            ty::Foreign(definition) => TypeKind::Foreign(definition_id(tcx, definition)),
            ty::FnDef(definition, arguments) => {
                let sig = self.sig(ty.fn_sig(tcx), Some(definition))?;
                let instance = self.fn_def_instance(definition, arguments);
                TypeKind::FnDef {
                    def: definition_id(tcx, definition),
                    sig,
                    instance,
                }
            }
            ty::FnPtr(..) => {
                let sig = self.sig(ty.fn_sig(tcx), None)?;
                TypeKind::FnPtr { sig }
            }
            ty::Dynamic(predicates, _) => TypeKind::Dynamic {
                principal: predicates.principal().map(|principal| {
                    let erased = tcx.instantiate_bound_regions_with_erased(principal);
                    trait_ref_key(tcx, erased)
                }),
                auto: predicates
                    .auto_traits()
                    .map(|auto| definition_id(tcx, auto))
                    .collect(),
            },
            ty::Closure(definition, arguments) => TypeKind::Closure {
                def: definition_id(tcx, definition),
                upvars: self.upvars(arguments.as_closure().upvar_tys())?,
                fn_pointer_shim: self.closure_fn_pointer_shim(definition, arguments),
            },
            ty::CoroutineClosure(definition, arguments) => TypeKind::CoroutineClosure {
                def: definition_id(tcx, definition),
                upvars: self.upvars(arguments.as_coroutine_closure().upvar_tys())?,
            },
            ty::Coroutine(definition, arguments) => self.coroutine_kind(definition, arguments)?,
            ty::Pat(base, _) => TypeKind::Pattern(self.type_id(base)?),
            ty::View(..)
            | ty::Alias(..)
            | ty::Param(_)
            | ty::Bound(..)
            | ty::Placeholder(_)
            | ty::Infer(_)
            | ty::Error(_)
            | ty::CoroutineWitness(..)
            | ty::UnsafeBinder(_) => TypeKind::Opaque,
        })
    }

    fn upvars(&mut self, upvars: &'tcx ty::List<Ty<'tcx>>) -> Result<Vec<TypeId>, EncodeDecline> {
        upvars.iter().map(|upvar| self.type_id(upvar)).collect()
    }

    /// The signature descriptor of `sig`, interned. `definition` is the `FnDef` the signature
    /// belongs to, when it has one, for its `#[track_caller]` and unwind facts.
    fn sig(
        &mut self,
        sig: ty::PolyFnSig<'tcx>,
        definition: Option<DefId>,
    ) -> Result<SigId, EncodeDecline> {
        let tcx = self.tcx;
        let sig = tcx.normalize_erasing_late_bound_regions(typing_env(), sig);
        let inputs = sig
            .inputs()
            .iter()
            .map(|input| self.type_id(*input))
            .collect::<Result<Vec<_>, _>>()?;
        let output = self.type_id(sig.output())?;
        let abi = match sig.abi() {
            rustc_abi::ExternAbi::Rust => SigAbi::Rust,
            rustc_abi::ExternAbi::RustCall => {
                let spread_arity = match sig.inputs().last() {
                    Some(last) => match last.kind() {
                        ty::Tuple(elements) => Some(
                            u16::try_from(elements.len())
                                .map_err(|_| EncodeDecline::SpreadTooLarge)?,
                        ),
                        _ => None,
                    },
                    None => None,
                };
                SigAbi::RustCall { spread_arity }
            }
            rustc_abi::ExternAbi::C { .. } => SigAbi::C,
            other => SigAbi::Other(self.str(other.as_str())),
        };
        let track_caller = definition.is_some_and(|definition| {
            tcx.codegen_fn_attrs(definition)
                .flags
                .contains(rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags::TRACK_CALLER)
        });
        let unwind = rustc_middle::ty::layout::fn_can_unwind(tcx, definition, sig.abi());
        Ok(self.txn.interns_mut().intern_sig(SigDescriptor {
            inputs,
            output,
            abi,
            track_caller,
            unwind,
        }))
    }

    fn adt_kind(
        &mut self,
        ty: Ty<'tcx>,
        definition: ty::AdtDef<'tcx>,
        arguments: ty::GenericArgs<'tcx>,
        layout: Option<TyAndLayout<'tcx>>,
    ) -> Result<TypeKind, EncodeDecline> {
        let tcx = self.tcx;
        let args = arguments
            .iter()
            .filter_map(|argument| argument.as_type())
            .map(|argument| self.type_id(argument))
            .collect::<Result<_, _>>()?;
        let abi = crate::jir::classify::nominal_abi(definition);
        let boundary = crate::jir::classify::pinned_boundary(tcx, ty);
        let kind = if definition.is_enum() {
            let tag_layout = match layout.map(|l| &l.variants) {
                Some(Variants::Multiple {
                    tag,
                    tag_encoding: TagEncoding::Direct,
                    ..
                }) => {
                    let bytes = u8::try_from(tag.size(&tcx).bytes())
                        .ok()
                        .and_then(IntWidth::from_bytes)
                        .ok_or_else(|| EncodeDecline::EnumTagWidth { ty: type_name(ty) })?;
                    EnumTagLayout::Direct(bytes)
                }
                _ => layout
                    .and_then(|layout| niche_facts(tcx, layout))
                    .map_or(EnumTagLayout::None, EnumTagLayout::Niche),
            };
            let layout_cx = LayoutCx::new(tcx, typing_env());
            let mut variants = IndexVec::with_capacity(definition.variants().len());
            let mut result_ok_variant = None;
            let result_ok_did = tcx.lang_items().result_ok_variant();
            for (variant_index, variant) in definition.variants().iter_enumerated() {
                let variant_layout =
                    layout.map(|layout| layout.for_variant(&layout_cx, variant_index));
                let mut fields = IndexVec::with_capacity(variant.fields.len());
                for (field_index, field) in variant.fields.iter_enumerated() {
                    let field_ty =
                        tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, arguments));
                    let key = self.field_key(ty, Some(variant_index), field_index);
                    fields.push(FieldDescriptor {
                        key,
                        ty: self.type_id(field_ty)?,
                        offset: field_offset(variant_layout, field_index),
                    });
                }
                let discriminant =
                    ty.discriminant_for_variant(tcx, variant_index)
                        .ok_or_else(|| EncodeDecline::VariantDiscriminant {
                            variant: variant_index.as_u32(),
                            ty: type_name(ty),
                        })?;
                let logical_discr = match value::int_info(tcx, discriminant.ty) {
                    Some((signed, width)) => value::resign(signed, width, discriminant.val),
                    None => discriminant.val as i128,
                };
                if result_ok_did == Some(variant.def_id) {
                    result_ok_variant = Some(JirVariantIdx(variant_index.as_u32()));
                }
                variants.push(VariantDescriptor {
                    name: self.str(variant.name.as_str()),
                    fields,
                    logical_discr,
                });
            }
            let tag_key = self
                .namer
                .export_enum_tag(definition.did())
                .map(|tag| self.str(&tag));
            let mut boundary_cache = self.boundary_cache();
            let meta = crate::jir::classify::enum_meta(tcx, ty, definition, &mut boundary_cache);
            AdtKind::Enum {
                variants,
                tag_layout,
                result_ok_variant,
                tag_key,
                meta,
            }
        } else if definition.is_struct() || definition.is_union() {
            let variant = definition.non_enum_variant();
            let mut fields = IndexVec::with_capacity(variant.fields.len());
            for (field_index, field) in variant.fields.iter_enumerated() {
                let field_ty =
                    tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, arguments));
                let key = self.field_key(ty, None, field_index);
                fields.push(FieldDescriptor {
                    key,
                    ty: self.type_id(field_ty)?,
                    offset: field_offset(layout, field_index),
                });
            }
            let name = self.str(variant.name.as_str());
            if definition.is_struct() {
                let mut boundary_cache = self.boundary_cache();
                let meta = crate::jir::classify::struct_meta(
                    tcx,
                    ty,
                    definition,
                    arguments,
                    &mut boundary_cache,
                );
                AdtKind::Struct { name, fields, meta }
            } else {
                let mut boundary_cache = self.boundary_cache();
                let opaque =
                    crate::jir::classify::union_is_opaque(tcx, definition, &mut boundary_cache);
                AdtKind::Union {
                    name,
                    fields,
                    opaque,
                }
            }
        } else {
            AdtKind::Opaque
        };
        Ok(TypeKind::Adt {
            def: definition_id(tcx, definition.did()),
            args,
            abi,
            boundary,
            kind,
        })
    }

    fn coroutine_kind(
        &mut self,
        definition: DefId,
        arguments: ty::GenericArgs<'tcx>,
    ) -> Result<TypeKind, EncodeDecline> {
        let tcx = self.tcx;
        let upvars = self.upvars(arguments.as_coroutine().upvar_tys())?;
        let (saved_locals, states) = match tcx.coroutine_layout(definition, arguments) {
            Ok(layout) => {
                let mut saved_locals = IndexVec::with_capacity(layout.field_tys.len());
                for (index, saved) in layout.field_tys.iter_enumerated() {
                    let saved_ty = tcx.normalize_erasing_regions(
                        typing_env(),
                        ty::EarlyBinder::bind(tcx, saved.ty).instantiate(tcx, arguments),
                    );
                    let key = self.str(&format!("$s{}", index.as_u32()));
                    let ty = self.type_id(saved_ty)?;
                    saved_locals.push(SavedLocal { key, ty });
                }
                let mut states = Vec::with_capacity(layout.variant_fields.len());
                for state_fields in layout.variant_fields.iter() {
                    let state = state_fields
                        .iter()
                        .map(|saved| SavedLocalId(saved.as_u32()))
                        .collect();
                    states.push(state);
                }
                (saved_locals, states)
            }
            // A coroutine tainted by errors has no layout; it still describes as one with no
            // saved locals so the body that mentions it encodes.
            Err(_) => (IndexVec::new(), Vec::new()),
        };
        Ok(TypeKind::Coroutine(CoroutineDesc {
            def: definition_id(tcx, definition),
            upvars,
            saved_locals,
            states,
        }))
    }

    /// Field key of `field` on `base` (already downcast to `variant`), interned directly into
    /// this session's [`Interns`].
    fn field_key(
        &mut self,
        base: Ty<'tcx>,
        variant: Option<VariantIdx>,
        field: FieldIdx,
    ) -> FieldKey {
        value::field_key(
            self.tcx,
            self.namer,
            self.txn.interns_mut(),
            base,
            variant,
            field,
        )
        // `field_key` answers `None` for a type with no fields to name; a descriptor field
        // never reaches this arm, and the answer that keeps the value model total is the
        // one a zero-sized aggregate gets.
        .unwrap_or(FieldKey::Transparent)
    }

    fn layout_facts(&self, ty: Ty<'tcx>, layout: Option<TyAndLayout<'tcx>>) -> LayoutFacts {
        let tcx = self.tcx;
        let shape = match layout {
            Some(layout) if layout.is_sized() => LayoutShape::Sized {
                size: layout.size.bytes(),
                align: NonZeroU64::new(layout.align.bytes()).unwrap_or(NonZeroU64::MIN),
            },
            Some(layout) => {
                // For an unsized struct, record the actual unpadded byte offset of its unsized tail
                // field (`layout.fields.offset(tail_idx)`), NOT `layout.size` (which rustc rounds
                // up to `layout.align` and would double-count trailing prefix padding in
                // `size_of_val`).
                let peeled = value::peel_transparent(tcx, ty);
                let prefix_size =
                    if let Some((tail_idx, _)) = value::unsized_tail_indexed_peeled(tcx, peeled) {
                        let peeled_layout = if peeled == ty {
                            Some(layout)
                        } else {
                            tcx.layout_of(typing_env().as_query_input(peeled)).ok()
                        };
                        field_offset(peeled_layout.or(Some(layout)), tail_idx)
                    } else {
                        layout.size.bytes()
                    };
                LayoutShape::Unsized {
                    prefix_size,
                    align: NonZeroU64::new(layout.align.bytes()).unwrap_or(NonZeroU64::MIN),
                }
            }
            None => LayoutShape::Unknown {
                sized: ty.is_sized(tcx, typing_env()),
            },
        };
        let has_own_drop = matches!(
            ty.kind(),
            ty::Adt(definition, _)
                if definition.has_dtor(tcx) || definition.async_destructor(tcx).is_some()
        );
        let drop = if has_own_drop {
            DropKind::Own
        } else if ty.needs_drop(tcx, typing_env()) {
            DropKind::Structural
        } else {
            DropKind::None
        };
        LayoutFacts { shape, drop }
    }

    fn js_facts(
        &mut self,
        ty: Ty<'tcx>,
        kind: &TypeKind,
        layout: Option<TyAndLayout<'tcx>>,
    ) -> Result<JsFacts, EncodeDecline> {
        let tcx = self.tcx;
        let peel = value::peel_transparent_summary(tcx, ty);
        let peeled_ty = peel.peeled;
        let peeled = self.type_id(peeled_ty)?;
        let transparent = match peel.first {
            Some((field, field_ty)) => Some(TransparentField {
                field: JirFieldIdx(field.as_u32()),
                ty: self.type_id(field_ty)?,
            }),
            None => None,
        };
        let is_zst = layout.is_some_and(|l| l.is_zst());
        let enum_repr = value::jir_enum_repr_peeled(tcx, peeled_ty);
        let is_primitive_enum = enum_repr.is_some_and(WireEnumRepr::is_primitive) && !is_zst;
        let is_indirect = !peel.crosses_union
            && !is_primitive_enum
            && !matches!(
                peeled_ty.kind(),
                ty::Int(_)
                    | ty::Uint(_)
                    | ty::Float(_)
                    | ty::Bool
                    | ty::Char
                    | ty::FnPtr(..)
                    | ty::Ref(..)
                    | ty::RawPtr(..)
            );
        let needs_clone = if is_zst {
            false
        } else {
            match peeled_ty.kind() {
                ty::Adt(def, _) if def.is_enum() => {
                    let peeled_primitive = enum_repr.is_some_and(WireEnumRepr::is_primitive)
                        && (peeled_ty == ty || !value::is_zst(tcx, peeled_ty));
                    !peeled_primitive
                }
                ty::Adt(def, _) => !def.is_box(),
                ty::Tuple(tys) => !tys.is_empty(),
                ty::Array(..) | ty::Closure(..) | ty::CoroutineClosure(..) => true,
                _ => false,
            }
        };
        let byte_element = matches!(
            peeled_ty.kind(),
            ty::Uint(ty::UintTy::U8) | ty::Int(ty::IntTy::I8)
        ) || matches!(
            enum_repr,
            Some(WireEnumRepr::Number {
                width: IntWidth::W8,
                ..
            })
        );
        let shape = match kind {
            TypeKind::Coroutine(coro) => JsShape::Coroutine {
                upvar_fields: self.positional_fields(ty, &coro.upvars, layout, is_zst),
            },
            TypeKind::Tuple(elements) => {
                if elements.is_empty() {
                    JsShape::Plain
                } else {
                    JsShape::PositionalFields(self.positional_fields(ty, elements, layout, is_zst))
                }
            }
            TypeKind::Array { element, .. } => {
                JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: *element,
                    offset: 0,
                }]))
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                if upvars.is_empty() {
                    JsShape::Plain
                } else {
                    JsShape::PositionalFields(self.positional_fields(ty, upvars, layout, is_zst))
                }
            }
            TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => {
                let pointer_form = match ty.kind() {
                    ty::Ref(_, pointee, mutbl) => {
                        self.pointer_form(pointee, PointerOrigin::Ref(mutbl))
                    }
                    ty::RawPtr(pointee, _) => self.pointer_form(pointee, PointerOrigin::Raw),
                    _ => unreachable!("Reference/RawPointer kind comes from ty::Ref/ty::RawPtr"),
                };
                JsShape::Pointer(pointer_form)
            }
            _ => {
                if let Some((signed, width)) = value::int_info(tcx, peeled_ty) {
                    JsShape::Int(IntFacts { signed, width })
                } else if let Some(repr) = enum_repr {
                    JsShape::Enum(repr)
                } else if let Some((field, tail_ty)) =
                    value::unsized_tail_indexed_peeled(tcx, peeled_ty)
                {
                    JsShape::UnsizedTail(TransparentField {
                        field: JirFieldIdx(field.as_u32()),
                        ty: self.type_id(tail_ty)?,
                    })
                } else {
                    JsShape::Plain
                }
            }
        };
        Ok(JsFacts {
            is_indirect,
            needs_clone,
            crosses_transparent_union: peel.crosses_union,
            transparent,
            peeled,
            byte_element,
            shape,
            is_freeze: ty.is_freeze(tcx, typing_env()),
        })
    }

    /// The JavaScript shape of a pointer to `pointee`.
    ///
    /// Shared references `&str` are JavaScript strings (`PointerForm::Str`), while `&mut str` and
    /// every raw `str` pointer (`*const str`, `*mut str`, and transparent wrappers over them such
    /// as `NonNull<str>`, `Unique<str>`, `Box<str>`) are live `{ buf, off, len }` UTF-8 byte
    /// slices (`PointerForm::FatSlice`) aliasing their backing buffer.
    fn pointer_form(&self, pointee: Ty<'tcx>, origin: PointerOrigin) -> PointerForm {
        let tcx = self.tcx;
        // A transparent wrapper over an unsized type (`CStr` over `[c_char]`) is that type.
        let peeled = value::peel_transparent(tcx, pointee);
        match peeled.kind() {
            ty::Str => {
                return match origin {
                    PointerOrigin::Ref(rustc_hir::Mutability::Not) => PointerForm::Str,
                    PointerOrigin::Ref(rustc_hir::Mutability::Mut) | PointerOrigin::Raw => {
                        PointerForm::FatSlice
                    }
                };
            }
            ty::Slice(_) => return PointerForm::FatSlice,
            ty::Dynamic(..) => return PointerForm::FatDyn,
            _ => {}
        }
        if value::unsized_tail(tcx, pointee).is_some() {
            return PointerForm::FatTail;
        }
        match origin {
            PointerOrigin::Raw => {
                if value::is_slot_pointee(tcx, pointee) {
                    PointerForm::Slot
                } else {
                    PointerForm::Thin
                }
            }
            PointerOrigin::Ref(_) => {
                if value::is_indirect(tcx, pointee) {
                    PointerForm::Thin
                } else {
                    PointerForm::Slot
                }
            }
        }
    }

    /// Positional field descriptors for tuples, closures, coroutine closures, and coroutine
    /// upvars. Struct and union fields live exclusively on `AdtKind::{Struct, Union}::fields`.
    fn positional_fields(
        &self,
        _ty: Ty<'tcx>,
        element_tys: &[TypeId],
        layout: Option<TyAndLayout<'tcx>>,
        is_zst: bool,
    ) -> IndexVec<JirFieldIdx, FieldDescriptor> {
        element_tys
            .iter()
            .enumerate()
            .map(|(index, element)| FieldDescriptor {
                key: if is_zst {
                    FieldKey::Transparent
                } else {
                    FieldKey::Index(index as u32)
                },
                ty: *element,
                offset: field_offset(layout, FieldIdx::from_usize(index)),
            })
            .collect()
    }
}

/// The placeholder inserted before a type's components are walked.
fn placeholder(id: TypeId) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Opaque,
        layout: LayoutFacts::default(),
        js: JsFacts::plain(id),
    }
}

/// The offset of field `index` in `layout`, or `0` when there is no layout to ask.
fn field_offset(layout: Option<TyAndLayout<'_>>, index: FieldIdx) -> u64 {
    let Some(layout) = layout else {
        return 0;
    };
    match &layout.fields {
        FieldsShape::Arbitrary { offsets, .. } => {
            offsets.get(index).map_or(0, |offset| offset.bytes())
        }
        FieldsShape::Array { stride, count } if (index.as_u32() as u64) < *count => {
            stride.bytes() * index.as_u32() as u64
        }
        FieldsShape::Primitive | FieldsShape::Union(_) | FieldsShape::Array { .. } => 0,
    }
}

/// The niche facts of a `Variants::Multiple` layout with a niche tag encoding.
fn niche_facts<'tcx>(tcx: TyCtxt<'tcx>, layout: TyAndLayout<'tcx>) -> Option<Niche> {
    let Variants::Multiple {
        tag,
        tag_encoding:
            TagEncoding::Niche {
                untagged_variant,
                niche_variants: _,
                niche_start,
            },
        tag_field,
        ..
    } = &layout.variants
    else {
        return None;
    };
    let tag_offset = layout.fields.offset(tag_field.as_usize());
    let layout_cx = LayoutCx::new(tcx, typing_env());
    let untagged = layout.for_variant(&layout_cx, *untagged_variant);
    let mut path = Vec::new();
    let mut current = untagged;
    let mut current_offset = Size::ZERO;
    // Walk down the untagged variant's fields to the scalar holding the niche. Bounded: a type
    // cannot nest deeper than its size in bytes, but a malformed layout must not spin.
    for _ in 0..64 {
        // A scalar is the end of the walk. For a nested niche-encoded enum, descend into its
        // untagged variant so multi-niche layouts record the exact path to the niche scalar. A
        // direct-tagged multi-variant enum's niche lives in its own tag, so the path stops there.
        if matches!(current.fields, FieldsShape::Primitive) {
            break;
        }
        if let Variants::Multiple { tag_encoding, .. } = &current.variants {
            match tag_encoding {
                TagEncoding::Niche {
                    untagged_variant: inner_untagged,
                    ..
                } => {
                    current = current.for_variant(&layout_cx, *inner_untagged);
                    if matches!(current.fields, FieldsShape::Primitive) {
                        break;
                    }
                }
                TagEncoding::Direct => break,
            }
        }
        let count = current.fields.count();
        let mut next = None;
        for index in 0..count {
            let offset = current_offset + current.fields.offset(index);
            let field = current.field(&layout_cx, index);
            let size = field.size;
            if size.bytes() > 0 && offset <= tag_offset && tag_offset < offset + size {
                next = Some((index, offset, field));
                break;
            }
        }
        let Some((index, offset, field)) = next else {
            break;
        };
        path.push(JirFieldIdx(index as u32));
        current_offset = offset;
        current = field;
    }
    let range = tag.valid_range(&tcx);
    Some(Niche {
        untagged_variant: JirVariantIdx(untagged_variant.as_u32()),
        niche_field: path,
        niche_start: *niche_start,
        valid_range: (range.start, range.end),
    })
}

/// Resolves `<field_ty as core::default::Default>::default` when `field_ty` is monomorphic and
/// implements `Default`.
pub(crate) fn resolve_default_instance<'tcx>(
    tcx: TyCtxt<'tcx>,
    field_ty: Ty<'tcx>,
) -> Option<Instance<'tcx>> {
    if field_ty.has_non_region_param()
        || field_ty.has_infer()
        || field_ty.has_placeholders()
        || field_ty.references_error()
    {
        return None;
    }
    let field_ty = tcx.normalize_erasing_regions(typing_env(), ty::Unnormalized::new_wip(field_ty));
    if field_ty.has_non_region_param()
        || field_ty.has_infer()
        || field_ty.has_placeholders()
        || field_ty.references_error()
    {
        return None;
    }
    let default_trait = tcx.get_diagnostic_item(rustc_span::sym::Default)?;
    let default_fn_def = tcx
        .associated_items(default_trait)
        .in_definition_order()
        .find(|item| {
            matches!(item.kind, ty::AssocKind::Fn { .. })
                && item
                    .opt_name()
                    .is_some_and(|name| name.as_str() == "default")
        })?
        .def_id;
    let args = tcx.mk_args(&[field_ty.into()]);
    Instance::try_resolve(tcx, typing_env(), default_fn_def, args)
        .ok()
        .flatten()
}

pub(crate) fn definition_id(tcx: TyCtxt<'_>, definition: DefId) -> DefinitionId {
    let hash = tcx.def_path_hash(definition);
    DefinitionId {
        crate_id: hash.stable_crate_id().as_u64(),
        local_hash: hash.local_hash().as_u64(),
    }
}

/// Computes the stable [`TraitRefKey`] for a region-erased existential principal trait reference.
///
/// Non-generic traits (or traits whose only generic parameters are lifetimes) hash to `args_hash = 0`.
/// Generic traits hash their normalized, region-erased type and const arguments so multiple
/// instantiations of one trait on the same concrete type (`impl Tag<u8> for X` and
/// `impl Tag<u16> for X`, or `String: AsRef<str>` and `String: AsRef<[u8]>`) get distinct keys.
pub(crate) fn trait_ref_key<'tcx>(
    tcx: TyCtxt<'tcx>,
    trait_ref: ty::ExistentialTraitRef<'tcx>,
) -> TraitRefKey {
    let normalized =
        tcx.normalize_erasing_regions(typing_env(), ty::Unnormalized::new_wip(trait_ref));
    let def = definition_id(tcx, normalized.def_id);
    let has_non_region_args = normalized
        .args
        .iter()
        .any(|arg| !matches!(arg.kind(), ty::GenericArgKind::Lifetime(_)));
    let args_hash = if !has_non_region_args {
        0
    } else {
        let mut hasher = mires_object::jir::hash::Hasher128::new();
        hasher.write(b"mires.trait_ref.args.v1\0");
        for arg in normalized.args.iter() {
            match arg.kind() {
                ty::GenericArgKind::Lifetime(_) => {
                    hasher.write(&[0]);
                }
                ty::GenericArgKind::Type(t) => {
                    hasher.write(&[1]);
                    hasher.write(&tcx.type_id_hash(t).as_u128().to_le_bytes());
                }
                ty::GenericArgKind::Const(c) => {
                    hasher.write(&[2]);
                    if let Some(n) = c.try_to_target_usize(tcx) {
                        hasher.write(&[1]);
                        hasher.write(&n.to_le_bytes());
                    } else {
                        let s = rustc_middle::ty::print::with_no_trimmed_paths!(format!("{c}"));
                        hasher.write(&[2]);
                        hasher.write(&(s.len() as u64).to_le_bytes());
                        hasher.write(s.as_bytes());
                    }
                }
            }
        }
        let digest = hasher.finish();
        (u128::from(digest.hi) << 64) | u128::from(digest.lo)
    };
    TraitRefKey::new(def, args_hash)
}

/// The name of a type for a decline message, spelled with untrimmed paths.
pub(crate) fn type_name(ty: Ty<'_>) -> String {
    rustc_middle::ty::print::with_no_trimmed_paths!(ty.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_schema(interns: &mut Interns, name: &str) -> ExportSchema {
        let js_name = interns.intern_str(name);
        ExportSchema::try_new(vec![(JirVariantIdx(0), js_name)], Vec::new())
            .expect("valid sample export schema")
    }

    #[test]
    fn type_txn_rolls_back_placeholders_and_export_schemas_on_drop() {
        let mut interns = Interns::new();
        let existing_id = TypeId(1);
        let mut existing = placeholder(existing_id);
        existing.kind = TypeKind::Bool;
        interns.intern_type(existing);
        let existing_schema = sample_schema(&mut interns, "Existing");
        interns.intern_export_schema(existing_id, existing_schema);

        let failed_id = TypeId(2);
        let result: Result<(), &str> = (|| {
            let mut txn = TypeTxn::new(&mut interns);
            assert!(txn.insert_placeholder(failed_id));
            // Existing types are never re-inserted or marked for rollback.
            assert!(!txn.insert_placeholder(existing_id));
            let failed_schema = sample_schema(txn.interns_mut(), "Failed");
            txn.interns_mut()
                .intern_export_schema(failed_id, failed_schema);
            assert!(txn.interns().has_type(failed_id));
            assert!(txn.interns().export_schema(failed_id).is_some());
            // Early return via `?` drops `txn` without calling `.commit()`.
            Err("simulated encode decline")?;
            txn.commit();
            Ok(())
        })();
        assert!(result.is_err());

        // Pre-existing committed state stays intact, while uncommitted placeholder and schema
        // were rolled back automatically by `Drop`.
        assert!(interns.has_type(existing_id));
        assert!(interns.export_schema(existing_id).is_some());
        assert!(!interns.has_type(failed_id));
        assert!(interns.export_schema(failed_id).is_none());
    }

    #[test]
    fn type_txn_commit_retains_inserted_types_and_export_schemas() {
        let mut interns = Interns::new();
        let id = TypeId(10);
        {
            let mut txn = TypeTxn::new(&mut interns);
            assert!(txn.insert_placeholder(id));
            let mut desc = placeholder(id);
            desc.kind = TypeKind::Char;
            txn.interns_mut().types.replace(desc);
            let schema = sample_schema(txn.interns_mut(), "Committed");
            txn.interns_mut().intern_export_schema(id, schema);
            txn.commit();
        }

        assert_eq!(interns.ty(id).map(|desc| &desc.kind), Some(&TypeKind::Char));
        assert!(interns.export_schema(id).is_some());
    }

    #[test]
    fn type_txn_rollback_to_reverts_only_nested_slice() {
        let mut interns = Interns::new();
        let kept_id = TypeId(20);
        let reverted_id = TypeId(21);
        {
            let mut txn = TypeTxn::new(&mut interns);
            assert!(txn.insert_placeholder(kept_id));
            let mut kept = placeholder(kept_id);
            kept.kind = TypeKind::Bool;
            txn.interns_mut().types.replace(kept);

            let mark = txn.mark();
            assert!(txn.insert_placeholder(reverted_id));
            let schema = sample_schema(txn.interns_mut(), "Transient");
            txn.interns_mut().intern_export_schema(reverted_id, schema);
            txn.rollback_to(mark);

            assert!(txn.interns().has_type(kept_id));
            assert!(!txn.interns().has_type(reverted_id));
            assert!(txn.interns().export_schema(reverted_id).is_none());
            txn.commit();
        }

        assert!(interns.has_type(kept_id));
        assert!(!interns.has_type(reverted_id));
    }
}
