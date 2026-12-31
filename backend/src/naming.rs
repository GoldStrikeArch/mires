//! Generate item names unconditionally from the item's stable identity (not a
//! per-CGU collision table) so cross-crate builds agree on every symbol.
//! Keep item names disjoint from compiler namespaces (`$` temporaries, `^_[0-9]`
//! MIR locals, `bb` trampoline variable, and JS reserved words) so link-time
//! identifier scans cannot mistake a local use for an item reference.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use mires_marker_abi::export::{
    parse_export_schema, ExportSchemaWire, EXPORT_SCHEMA_CONST_NAME, FROM_JS_SCHEMA_CONST_NAME,
    TO_JS_SCHEMA_CONST_NAME,
};
use mires_object::ident::{self, extern_import_name, readable_ident};
use rustc_abi::{FieldIdx, Size};
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_data_structures::stable_hash::{StableHash, StableHasher};
use rustc_hashes::Hash64;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mir::interpret::GlobalAlloc;
use rustc_middle::mir::ConstValue;
use rustc_middle::ty::print::with_no_trimmed_paths;
use rustc_middle::ty::{self, ExistentialTraitRef, Instance, Ty, TyCtxt};

use crate::cgu::CrateCaches;
use crate::item::{JsName, Linkage};

/// Where an ADT's unified export/codec schema originated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ExportSchemaSource {
    /// Loaded from `#[js_export]` metadata (`__MIRES_EXPORT_SCHEMA`).
    JsExport,
    /// Loaded from derive-only `__MIRES_TO_JS_SCHEMA` / `__MIRES_FROM_JS_SCHEMA`.
    DeriveCodec,
}

/// Evaluated unified export/codec schema for one ADT together with its provenance.
#[derive(Clone, Debug)]
pub(crate) struct LoadedExportSchema {
    pub(crate) schema: ExportSchemaWire,
    pub(crate) source: ExportSchemaSource,
}

pub(crate) struct Namer<'tcx> {
    tcx: TyCtxt<'tcx>,
    /// Per-ADT cache of evaluated unified export/codec schemas so `tcx.const_eval_poly` runs at
    /// most once per ADT across the codegen unit instead of once per field.
    export_schemas: RefCell<FxHashMap<DefId, Option<Arc<LoadedExportSchema>>>>,
    /// Per-CGU cache of `fn_name(instance)` avoiding repeated `symbol_name`, `def_path`, and
    /// `StableHasher` runs across repeated call sites, vtable entries, and `FnDef` descriptors.
    fn_names: RefCell<FxHashMap<Instance<'tcx>, JsName>>,
    /// Per-CGU cache of `vtable_name(ty, trait_ref)`.
    vtable_names: RefCell<FxHashMap<(Ty<'tcx>, Option<ExistentialTraitRef<'tcx>>), JsName>>,
    /// Per-CGU L1 cache of crate-qualified `DefPath` stems.
    stems: RefCell<FxHashMap<DefId, Arc<str>>>,
    /// Optional cross-CGU L2 cache shared across codegen units in non-incremental builds.
    shared_caches: Option<Arc<CrateCaches>>,
}

impl<'tcx> Namer<'tcx> {
    pub(crate) fn new(tcx: TyCtxt<'tcx>, shared_caches: Option<Arc<CrateCaches>>) -> Namer<'tcx> {
        Namer {
            tcx,
            export_schemas: RefCell::new(FxHashMap::default()),
            fn_names: RefCell::new(FxHashMap::default()),
            vtable_names: RefCell::new(FxHashMap::default()),
            stems: RefCell::new(FxHashMap::default()),
            shared_caches,
        }
    }

    /// The name of a monomorphized function.
    pub(crate) fn fn_name(&self, instance: Instance<'tcx>) -> JsName {
        if let Some(cached) = self.fn_names.borrow().get(&instance) {
            return cached.clone();
        }
        let def_id = instance.def_id();
        let symbol = self.tcx.symbol_name(instance).name;
        let name = if let Some(exact) = self.exact_name(def_id, symbol) {
            exact
        } else {
            let stem = self.stem(def_id);
            JsName::new(readable_ident(&stem, &self.hash_key(instance)))
        };
        self.fn_names.borrow_mut().insert(instance, name.clone());
        name
    }

    // rustc's symbol can include the instantiating crate. The linker needs the
    // same name when multiple crates instantiate a shared inline function.
    fn hash_key(&self, instance: Instance<'tcx>) -> String {
        let hash = self.tcx.with_stable_hashing_context(|mut hcx| {
            let mut hasher = StableHasher::new();
            instance.stable_hash(&mut hcx, &mut hasher);
            hasher.finish::<Hash64>()
        });
        format!("{:016x}", hash.as_u64())
    }

    /// The name of a `static` item.
    pub(crate) fn static_name(&self, def_id: DefId) -> JsName {
        let symbol = self.tcx.symbol_name(Instance::mono(self.tcx, def_id)).name;
        if let Some(exact) = self.exact_name(def_id, symbol) {
            return exact;
        }
        self.derived(def_id, symbol)
    }

    /// The name of the interned vtable for `ty as dyn Trait`.
    ///
    /// Vtables have no `DefId` of their own, so the name is built out of the two types it is for.
    /// They are spelled by [`Namer::stable_ty`] rather than printed, because a printed path is
    /// relative to the crate printing it and two crates that intern one vtable have to name it
    /// identically -- see [`Namer::hash_key`] for the same rule on functions. The hash covers both
    /// types, which is what makes the name unique; the readable half is a hint.
    pub(crate) fn vtable_name(
        &self,
        ty: Ty<'tcx>,
        trait_ref: Option<ExistentialTraitRef<'tcx>>,
    ) -> JsName {
        let normalized = self
            .tcx
            .normalize_erasing_regions(crate::value::typing_env(), ty::Unnormalized::new_wip(ty));
        let normalized_trait = trait_ref.map(|tr| {
            self.tcx.normalize_erasing_regions(
                crate::value::typing_env(),
                ty::Unnormalized::new_wip(tr),
            )
        });
        let cache_key = (normalized, normalized_trait);
        if let Some(cached) = self.vtable_names.borrow().get(&cache_key) {
            return cached.clone();
        }
        let type_hash = self.tcx.type_id_hash(normalized).as_u128();
        let ty = self.stable_ty(normalized);
        let (path, key) = match normalized_trait {
            Some(trait_ref) => {
                let trait_ = self.stable_trait(trait_ref);
                let args_hash = crate::jir::types::trait_ref_key(self.tcx, trait_ref).args_hash;
                (
                    format!("vtable::{ty}::{trait_}"),
                    format!(
                        "vtable\u{1}{type_hash:032x}\u{1}{args_hash:032x}\u{1}{ty}\u{1}{trait_}"
                    ),
                )
            }
            None => (
                format!("vtable::{ty}"),
                format!("vtable\u{1}{type_hash:032x}\u{1}{ty}"),
            ),
        };
        let name = JsName::new(readable_ident(&path, &key));
        self.vtable_names
            .borrow_mut()
            .insert(cache_key, name.clone());
        name
    }

    fn stable_const(&self, c: ty::Const<'tcx>) -> String {
        if let Some(n) = c.try_to_target_usize(self.tcx) {
            return n.to_string();
        }
        with_no_trimmed_paths!(format!("{c}"))
    }

    fn stable_generic_args(&self, args: ty::GenericArgs<'tcx>) -> String {
        let parts: Vec<String> = args
            .iter()
            .filter_map(|arg| match arg.kind() {
                ty::GenericArgKind::Type(t) => Some(self.stable_ty(t)),
                ty::GenericArgKind::Const(c) => Some(self.stable_const(c)),
                ty::GenericArgKind::Lifetime(_) => None,
            })
            .collect();
        if parts.is_empty() {
            String::new()
        } else {
            format!("<{}>", parts.join(","))
        }
    }

    /// A spelling of `ty` that every crate in a program agrees on.
    ///
    /// `format!("{ty}")` will not do. rustc prints a path relative to the crate printing it, and it
    /// prefers a *re-export* path for a foreign item: `core` calls its own type
    /// `num::error::IntErrorKind` and everybody else calls it `core::num::IntErrorKind`. Neither is
    /// wrong, and they are not the same string, so a name built out of one would make the two
    /// crates disagree about which item they are talking about.
    ///
    /// So a type that has a `DefId` is spelled by its def path, exactly as [`Namer::stem`] spells
    /// an item, and everything else is spelled structurally out of parts that are themselves
    /// spelled this way. What is left over -- the primitives, `str`, `!`, a function pointer -- has
    /// no def path in it at all and prints the same from anywhere.
    fn stable_ty(&self, ty: Ty<'tcx>) -> String {
        match ty.kind() {
            ty::Adt(def, generics) => {
                format!(
                    "{}{}",
                    self.stem(def.did()),
                    self.stable_generic_args(generics)
                )
            }
            ty::Foreign(def_id) => self.stem(def_id).to_string(),
            ty::Closure(def_id, generics) => {
                format!(
                    "{}{}",
                    self.stem(def_id),
                    self.stable_generic_args(generics)
                )
            }
            ty::FnDef(def_id, generics) => format!(
                "{}{}",
                self.stem(def_id),
                self.stable_generic_args(generics.skip_binder())
            ),
            ty::Coroutine(def_id, generics) => {
                format!(
                    "{}{}",
                    self.stem(def_id),
                    self.stable_generic_args(generics)
                )
            }
            ty::CoroutineClosure(def_id, generics) => {
                format!(
                    "{}{}",
                    self.stem(def_id),
                    self.stable_generic_args(generics)
                )
            }
            ty::Ref(_, inner, mutability) => {
                format!("&{}{}", mutability.prefix_str(), self.stable_ty(inner))
            }
            ty::RawPtr(inner, mutability) => {
                format!("*{} {}", mutability.ptr_str(), self.stable_ty(inner))
            }
            ty::Slice(element) => format!("[{}]", self.stable_ty(element)),
            ty::Array(element, len) => {
                format!("[{};{}]", self.stable_ty(element), self.stable_const(len))
            }
            ty::Pat(base, _) => self.stable_ty(base),
            ty::Tuple(elements) => {
                let parts: Vec<String> = elements
                    .iter()
                    .map(|element| self.stable_ty(element))
                    .collect();
                format!("({})", parts.join(","))
            }
            ty::Dynamic(predicates, ..) => {
                let mut parts: Vec<String> = Vec::new();
                if let Some(principal) = predicates.principal() {
                    let erased = self.tcx.instantiate_bound_regions_with_erased(principal);
                    parts.push(self.stable_trait(erased));
                }
                for proj in predicates.projection_bounds() {
                    let erased = self.tcx.instantiate_bound_regions_with_erased(proj);
                    let term = match erased.term.kind() {
                        ty::TermKind::Ty(t) => self.stable_ty(t),
                        ty::TermKind::Const(c) => self.stable_const(c),
                    };
                    parts.push(format!(
                        "{}{}={}",
                        self.stem(erased.def_id),
                        self.stable_generic_args(erased.args),
                        term
                    ));
                }
                for auto_def in predicates.auto_traits() {
                    parts.push(self.stem(auto_def).to_string());
                }
                if parts.is_empty() {
                    "dyn".to_string()
                } else {
                    format!("dyn {}", parts.join("+"))
                }
            }
            ty::FnPtr(sig_tys, hdr) => {
                let sig = self
                    .tcx
                    .instantiate_bound_regions_with_erased(sig_tys.with(hdr));
                let inputs: Vec<String> = sig.inputs().iter().map(|&t| self.stable_ty(t)).collect();
                let output = self.stable_ty(sig.output());
                format!(
                    "{:?}:{:?}:fn({})->{}",
                    sig.safety(),
                    sig.abi(),
                    inputs.join(","),
                    output
                )
            }
            // No def path anywhere in it: the primitives, `str`, `!`.
            _ => with_no_trimmed_paths!(format!("{ty}")),
        }
    }

    /// The [stable spelling](Namer::stable_ty) of the trait half of a vtable.
    fn stable_trait(&self, trait_ref: ExistentialTraitRef<'tcx>) -> String {
        format!(
            "{}{}",
            self.stem(trait_ref.def_id),
            self.stable_generic_args(trait_ref.args)
        )
    }

    /// The name of a synthetic item that has no `DefId` and no type to describe it.
    pub(crate) fn synthetic_name(&self, prefix: &str, key: &str) -> JsName {
        JsName::new(readable_ident(prefix, key))
    }

    /// The property name of one field of a struct or enum variant.
    ///
    /// Numeric field names (tuple structs, tuple variants) become `_0`, `_1`, ... so that they
    /// print as plain identifiers and match the contract's enum shape.
    ///
    /// A field literally named `TAG` gets a trailing underscore, because that is the key an enum
    /// object carries its variant name under (`value::TAG`). A struct variant with such a field
    /// would otherwise overwrite the tag with its own value, which is a silent wrong answer rather
    /// than a rejection. Structs are escaped the same way so that one field name has one spelling
    /// wherever it appears.
    ///
    /// When escaping or sanitization causes two fields within the same variant to map to the same
    /// raw JavaScript identifier (for example `α` and `β`, `TAG` and `TAG_`, or `class` and
    /// `_class`), colliding fields are deterministically disambiguated with `$f<field_idx>` while
    /// leaving unique raw names and unique unmodified literal names untouched.
    pub(crate) fn field_name(variant: &ty::VariantDef, field: FieldIdx) -> String {
        let target_raw = raw_field_name(variant.fields[field].name.as_str());
        if variant.fields.len() <= 1 {
            return target_raw.into_owned();
        }
        if !target_raw.contains('$')
            && variant.fields.iter_enumerated().all(|(idx, other)| {
                idx == field || raw_field_name(other.name.as_str()) != target_raw
            })
        {
            return target_raw.into_owned();
        }
        let names: Vec<&str> = variant
            .fields
            .iter()
            .map(|field_def| field_def.name.as_str())
            .collect();
        resolve_field_name(&names, field.as_usize())
    }

    /// Returns the cached unified export/codec schema for `def_id`, evaluating the inherent consts
    /// at most once per ADT (shared across CGUs when incremental dep-graph tracking is off).
    pub(crate) fn export_schema_loaded(&self, def_id: DefId) -> Option<Arc<LoadedExportSchema>> {
        if let Some(cached) = self.export_schemas.borrow().get(&def_id) {
            return cached.clone();
        }
        let loaded = if let Some(shared) = &self.shared_caches {
            let hit = shared
                .export_schemas
                .read()
                .expect("CrateCaches export_schemas RwLock poisoned")
                .get(&def_id)
                .cloned();
            if let Some(hit) = hit {
                hit
            } else {
                let computed = load_export_schema(self.tcx, def_id).map(Arc::new);
                shared
                    .export_schemas
                    .write()
                    .expect("CrateCaches export_schemas RwLock poisoned")
                    .insert(def_id, computed.clone());
                computed
            }
        } else {
            load_export_schema(self.tcx, def_id).map(Arc::new)
        };
        self.export_schemas
            .borrow_mut()
            .insert(def_id, loaded.clone());
        loaded
    }

    /// Cached lookup of an explicit JS discriminant property name for enum `def_id`, returning
    /// `None` when absent, empty, or equal to the default internal discriminant key `"TAG"`.
    pub(crate) fn export_enum_tag(&self, def_id: DefId) -> Option<String> {
        let loaded = self.export_schema_loaded(def_id)?;
        let tag = loaded.schema.tag()?.to_owned();
        normalize_export_enum_tag(tag)
    }

    /// Looks up a safe internal JS property rename for `field` of `def_id`, memoizing the
    /// underlying `tcx.const_eval_poly` query per `DefId`.
    ///
    /// Only applies renames originating from `#[js_export]` metadata (`__MIRES_EXPORT_SCHEMA`)
    /// whose target is a plain unquoted JS identifier distinct from [`crate::value::TAG`] and
    /// collision-free within the variant. Unsafe or derive-only wire renames stay out of internal
    /// property names and are carried in `ExportFieldSchema::js_name` for boundary/codec
    /// marshaling instead.
    pub(crate) fn export_field_rename(
        &self,
        def_id: DefId,
        is_enum: bool,
        variant: &ty::VariantDef,
        field: FieldIdx,
    ) -> Option<String> {
        let loaded = self.export_schema_loaded(def_id)?;
        if loaded.source != ExportSchemaSource::JsExport {
            return None;
        }
        safe_internal_field_rename(&loaded.schema, is_enum, variant, field)
    }

    /// Property name of one field of an ADT (`struct` or `enum`), honoring safe plain-identifier
    /// `#[js_export(rename_all = "..")]` / `#[js_export(rename = "..")]` renames on `def_id` and
    /// falling back to [`Self::field_name`].
    pub(crate) fn adt_field_name(
        &self,
        def_id: DefId,
        is_enum: bool,
        variant: &ty::VariantDef,
        field: FieldIdx,
    ) -> String {
        if let Some(renamed) = self.export_field_rename(def_id, is_enum, variant, field) {
            return renamed;
        }
        Self::field_name(variant, field)
    }

    /// How an item joins the program: exported under its exact name, or internal.
    ///
    /// An exported item is also a DCE root, and is reachable by definition: something outside this
    /// program may call it. When its `link_section` declares a code-split chunk via
    /// `#[js_export(chunk = "...")]`, that target rides along in the linkage metadata.
    pub(crate) fn linkage_of(&self, instance: Instance<'tcx>) -> Linkage {
        if !self.is_exported(instance.def_id()) {
            return Linkage::internal();
        }
        let mut linkage =
            Linkage::exported(JsName::new(self.tcx.symbol_name(instance).name.to_owned()));
        if let ty::InstanceKind::Item(def_id) = instance.def {
            if let Some(target) = self.export_linkage_target(def_id) {
                linkage = linkage.with_chunk(target);
            }
        }
        linkage
    }

    fn export_linkage_target(&self, def_id: DefId) -> Option<String> {
        let section = self.tcx.codegen_fn_attrs(def_id).link_section?;
        mires_marker_abi::export::parse_export_section(section.as_str())?.encode_linkage_target()
    }

    /// Whether the item's JavaScript name is its symbol name, spelled exactly.
    ///
    /// Two shapes qualify, and only the first is part of the program's interface.
    ///
    /// * an **exported** item, which external JavaScript calls by that name;
    /// * a **`#[rustc_std_internal_symbol]`** item, whose symbol rustc builds out of the compiler
    ///   version alone (`mangle_internal_symbol`) rather than out of a def path. Such an item is
    ///   declared in one crate and defined in another — or, for the allocator shims, defined by the
    ///   backend with no `DefId` to derive a name from — so the symbol is the only spelling both
    ///   sides can arrive at. `rust_begin_unwind` is the case that already worked, because
    ///   `#[panic_handler]` sets an explicit symbol name; `__rust_alloc` is the case that needs
    ///   this arm.
    fn has_fixed_name(&self, def_id: DefId) -> bool {
        if !matches!(
            self.tcx.def_kind(def_id),
            DefKind::Fn | DefKind::AssocFn | DefKind::Static { .. }
        ) {
            return false;
        }
        let attrs = self.tcx.codegen_fn_attrs(def_id);
        attrs.symbol_name.is_some()
            || attrs.flags.intersects(
                CodegenFnAttrFlags::USED_COMPILER
                    | CodegenFnAttrFlags::USED_LINKER
                    | CodegenFnAttrFlags::RUSTC_STD_INTERNAL_SYMBOL,
            )
    }

    /// Whether the item is visible from outside the program.
    fn is_exported(&self, def_id: DefId) -> bool {
        if !matches!(
            self.tcx.def_kind(def_id),
            DefKind::Fn | DefKind::AssocFn | DefKind::Static { .. }
        ) {
            return false;
        }
        let attrs = self.tcx.codegen_fn_attrs(def_id);
        attrs.symbol_name.is_some()
            || attrs
                .flags
                .intersects(CodegenFnAttrFlags::USED_COMPILER | CodegenFnAttrFlags::USED_LINKER)
    }

    /// The exact name of an item that [keeps its symbol](Namer::has_fixed_name), validated as a
    /// JavaScript identifier.
    fn exact_name(&self, def_id: DefId, symbol: &str) -> Option<JsName> {
        if !self.has_fixed_name(def_id) {
            return None;
        }
        if !ident::is_plain_ident(symbol) {
            self.tcx.dcx().span_err(
                self.tcx.def_span(def_id),
                format!(
                    "`{symbol}` is not a valid JavaScript identifier, so it cannot be used as an \
                     exported name by mires"
                ),
            );
            return Some(JsName::new(ident::sanitize_ident(symbol)));
        }
        Some(JsName::new(symbol.to_owned()))
    }

    /// The name of a non-exported item.
    fn derived(&self, def_id: DefId, symbol: &str) -> JsName {
        JsName::new(readable_ident(&self.stem(def_id), symbol))
    }
}

/// Finds an inherent associated `const` named `const_name` on `def_id`, without evaluating it.
pub(crate) fn find_inherent_const(
    tcx: TyCtxt<'_>,
    def_id: DefId,
    const_name: &str,
) -> Option<DefId> {
    for &impl_id in tcx.inherent_impls(def_id) {
        for item in tcx.associated_items(impl_id).in_definition_order() {
            if matches!(item.kind, ty::AssocKind::Const { .. })
                && item
                    .opt_name()
                    .is_some_and(|name| name.as_str() == const_name)
            {
                return Some(item.def_id);
            }
        }
    }
    None
}

/// Evaluates an already-located associated `&'static str` constant item `item_def_id`.
pub(crate) fn eval_str_const_item(tcx: TyCtxt<'_>, item_def_id: DefId) -> Option<String> {
    let value = tcx.const_eval_poly(item_def_id).ok()?;
    const_value_str(tcx, value)
}

/// Evaluates a hidden inherent associated `&'static str` constant named `const_name` on `def_id`.
///
/// Used across crate boundaries to read `#[js_opaque]` (`__MIRES_TS_TYPE`) and `#[js_export]` /
/// codec schema tables (`__MIRES_EXPORT_SCHEMA`, `__MIRES_TO_JS_SCHEMA`, `__MIRES_FROM_JS_SCHEMA`)
/// without requiring custom rustc attributes.
pub(crate) fn eval_str_const(tcx: TyCtxt<'_>, def_id: DefId, const_name: &str) -> Option<String> {
    let item_def_id = find_inherent_const(tcx, def_id, const_name)?;
    eval_str_const_item(tcx, item_def_id)
}

/// Loads the unified JS export/codec schema for `def_id`, checking in order:
/// 1. `__MIRES_EXPORT_SCHEMA` (`#[js_export]`)
/// 2. `__MIRES_TO_JS_SCHEMA` (`#[derive(ToJs)]`)
/// 3. `__MIRES_FROM_JS_SCHEMA` (`#[derive(FromJs)]`)
fn load_export_schema(tcx: TyCtxt<'_>, def_id: DefId) -> Option<LoadedExportSchema> {
    if let Some(raw) = eval_str_const(tcx, def_id, EXPORT_SCHEMA_CONST_NAME) {
        if let Some(schema) = parse_export_schema(&raw) {
            return Some(LoadedExportSchema {
                schema,
                source: ExportSchemaSource::JsExport,
            });
        }
    }
    if let Some(raw) = eval_str_const(tcx, def_id, TO_JS_SCHEMA_CONST_NAME) {
        if let Some(schema) = parse_export_schema(&raw) {
            return Some(LoadedExportSchema {
                schema,
                source: ExportSchemaSource::DeriveCodec,
            });
        }
    }
    if let Some(raw) = eval_str_const(tcx, def_id, FROM_JS_SCHEMA_CONST_NAME) {
        if let Some(schema) = parse_export_schema(&raw) {
            return Some(LoadedExportSchema {
                schema,
                source: ExportSchemaSource::DeriveCodec,
            });
        }
    }
    None
}

/// Loads the unified JS export/codec schema for `def_id` across crate boundaries.
pub(crate) fn export_schema(tcx: TyCtxt<'_>, def_id: DefId) -> Option<ExportSchemaWire> {
    load_export_schema(tcx, def_id).map(|loaded| loaded.schema)
}

/// Whether `def_id` carries `#[derive(ToJs)]`'s hidden `__MIRES_TO_JS_SCHEMA` marker const.
pub(crate) fn has_derived_to_js(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    find_inherent_const(tcx, def_id, TO_JS_SCHEMA_CONST_NAME).is_some()
}

/// Whether `def_id` carries `#[derive(FromJs)]`'s hidden `__MIRES_FROM_JS_SCHEMA` marker const.
pub(crate) fn has_derived_from_js(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    find_inherent_const(tcx, def_id, FROM_JS_SCHEMA_CONST_NAME).is_some()
}

/// Raw unsuffixed JS property candidate for one Rust field name.
fn raw_field_name(name: &str) -> Cow<'_, str> {
    if name.starts_with(|c: char| c.is_ascii_digit()) {
        Cow::Owned(format!("_{name}"))
    } else if name == crate::value::TAG {
        Cow::Owned(format!("{name}_"))
    } else if ident::is_plain_ident(name) {
        Cow::Borrowed(name)
    } else {
        Cow::Owned(ident::sanitize_ident(name))
    }
}

/// Resolves every field in a struct or enum variant to a unique, valid, deterministic JS
/// identifier distinct from [`crate::value::TAG`].
fn resolve_variant_field_names(names: &[&str]) -> Vec<String> {
    let bases: Vec<Cow<'_, str>> = names.iter().map(|name| raw_field_name(name)).collect();
    let mut base_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut literal_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for (name, base) in names.iter().zip(bases.iter()) {
        *base_counts.entry(base.as_ref()).or_insert(0) += 1;
        if base.as_ref() == *name {
            *literal_counts.entry(base.as_ref()).or_insert(0) += 1;
        }
    }

    let mut assigned: Vec<Option<String>> = vec![None; names.len()];
    let mut claimed: BTreeSet<String> = BTreeSet::new();
    claimed.insert(crate::value::TAG.to_owned());

    for (idx, (name, base)) in names.iter().zip(bases.iter()).enumerate() {
        let keep_base = base_counts[base.as_ref()] == 1
            || (base.as_ref() == *name && literal_counts.get(base.as_ref()) == Some(&1));
        if keep_base && claimed.insert(base.as_ref().to_owned()) {
            assigned[idx] = Some(base.as_ref().to_owned());
        }
    }

    for (idx, slot) in assigned.iter_mut().enumerate() {
        if slot.is_some() {
            continue;
        }
        let base = bases[idx].as_ref();
        let mut candidate = format!("{base}$f{idx}");
        if claimed.contains(&candidate) {
            let mut suffix = 0usize;
            loop {
                candidate = format!("{base}$f{idx}_{suffix}");
                if !claimed.contains(&candidate) {
                    break;
                }
                suffix += 1;
            }
        }
        claimed.insert(candidate.clone());
        *slot = Some(candidate);
    }

    assigned
        .into_iter()
        .map(|name| name.expect("invariant: every field assigned a unique JS name"))
        .collect()
}

/// Resolves the field name at `field_idx` within `names`, matching [`Namer::field_name`]'s fast
/// path and full disambiguator.
fn resolve_field_name(names: &[&str], field_idx: usize) -> String {
    let target_raw = raw_field_name(names[field_idx]);
    if names.len() <= 1 {
        return target_raw.into_owned();
    }
    if !target_raw.contains('$')
        && names
            .iter()
            .enumerate()
            .all(|(idx, other)| idx == field_idx || raw_field_name(other) != target_raw)
    {
        return target_raw.into_owned();
    }
    resolve_variant_field_names(names).swap_remove(field_idx)
}

/// Whether `name` is safe to use as an unquoted internal JS property identifier on a Rust struct
/// or enum object without risking syntax errors or clobbering the enum discriminant key `"TAG"`.
fn is_safe_internal_field_name(name: &str) -> bool {
    ident::is_plain_ident(name) && name != crate::value::TAG
}

/// Resolves an internal JS property rename from `schema` for `(variant, field)`, returning `None`
/// if the rename is unsafe (not a plain JS identifier or equal to `"TAG"`) or would collide with
/// another field's internal property name in the same variant.
fn safe_internal_field_rename(
    schema: &ExportSchemaWire,
    is_enum: bool,
    variant: &ty::VariantDef,
    field: FieldIdx,
) -> Option<String> {
    let variant_name = is_enum.then(|| variant.name.as_str());
    let rust_field = variant.fields[field].name.as_str();
    let renamed = schema.field_js_name(variant_name, rust_field)?;
    if !is_safe_internal_field_name(renamed) {
        return None;
    }
    let mut seen = FxHashSet::default();
    for (idx, other) in variant.fields.iter_enumerated() {
        let candidate = schema
            .field_js_name(variant_name, other.name.as_str())
            .filter(|name| is_safe_internal_field_name(name))
            .map_or_else(|| Namer::field_name(variant, idx), str::to_owned);
        if !seen.insert(candidate) {
            return None;
        }
    }
    Some(renamed.to_owned())
}

/// Looks up a safe internal JS property rename applied to raw Rust objects for `field` of
/// `def_id` (used by raw non-marshaled `.d.ts` synthesis).
pub(crate) fn raw_internal_field_rename(
    tcx: TyCtxt<'_>,
    def_id: DefId,
    is_enum: bool,
    variant: &ty::VariantDef,
    field: FieldIdx,
) -> Option<String> {
    let loaded = load_export_schema(tcx, def_id)?;
    if loaded.source != ExportSchemaSource::JsExport {
        return None;
    }
    safe_internal_field_rename(&loaded.schema, is_enum, variant, field)
}

fn normalize_export_enum_tag(tag: String) -> Option<String> {
    if tag.is_empty() || tag == crate::value::TAG {
        None
    } else {
        Some(tag)
    }
}

fn const_value_str(tcx: TyCtxt<'_>, value: ConstValue) -> Option<String> {
    let ConstValue::Slice { alloc_id, meta } = value else {
        return None;
    };
    if meta == 0 {
        return Some(String::new());
    }
    let GlobalAlloc::Memory(allocation) = tcx.global_alloc(alloc_id) else {
        return None;
    };
    crate::const_raw::read_str(allocation.inner(), Size::ZERO, meta)
        .ok()
        .map(str::to_owned)
}

/// The readable half of a name: the item's path, spelled the same from every crate.
///
/// `def_path_str` is deliberately *not* used here. It renders a path relative to where it is
/// being printed from — `print_i32` inside `mini_core`, `mini_core::print_i32` from a crate that
/// depends on it — so two crates would name the same item differently and the reference from one
/// would not resolve to the definition in the other. `DefPath` is structural and crate-relative,
/// so prefixing it with the crate name gives a spelling that only depends on the item.
impl<'tcx> Namer<'tcx> {
    fn stem(&self, def_id: DefId) -> Arc<str> {
        if let Some(cached) = self.stems.borrow().get(&def_id) {
            return Arc::clone(cached);
        }
        let stem = if let Some(shared) = &self.shared_caches {
            let hit = shared
                .stems
                .read()
                .expect("CrateCaches stems RwLock poisoned")
                .get(&def_id)
                .cloned();
            if let Some(hit) = hit {
                hit
            } else {
                let mut out = self.tcx.crate_name(def_id.krate).to_string();
                out.push_str(&self.tcx.def_path(def_id).to_string_no_crate_verbose());
                let arc: Arc<str> = Arc::from(out);
                shared
                    .stems
                    .write()
                    .expect("CrateCaches stems RwLock poisoned")
                    .insert(def_id, Arc::clone(&arc));
                arc
            }
        } else {
            let mut out = self.tcx.crate_name(def_id.krate).to_string();
            out.push_str(&self.tcx.def_path(def_id).to_string_no_crate_verbose());
            Arc::from(out)
        };
        self.stems.borrow_mut().insert(def_id, Arc::clone(&stem));
        stem
    }
}

/// The local a `#[js_extern]` import binds, stable across crates and unique per (module, name).
///
/// Shared with `mires-link` through [`mires_object::ident::extern_import_name`].
pub(crate) fn extern_import(module: &str, name: &str) -> String {
    extern_import_name(module, name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_object::ident::fnv1a64;

    #[test]
    fn readable_names_satisfy_the_link_invariants() {
        for path in [
            "mini_core::print_i32",
            "<i32 as mini_core::Add>::add",
            "0weird",
            "_0",
            "bb",
            "",
            "::",
            "a::::b",
            "let",
        ] {
            let name = readable_ident(path, path);
            assert!(ident::is_plain_ident(&name), "{path} -> {name}");
            assert!(!name.starts_with('$'), "{path} -> {name}");
            assert_ne!(name, "bb");
            assert!(
                !(name.starts_with('_') && name[1..].starts_with(|c: char| c.is_ascii_digit()))
            );
        }
    }

    #[test]
    fn readable_names_are_deterministic_and_distinct() {
        assert_eq!(readable_ident("a::b", "sym"), readable_ident("a::b", "sym"));
        assert_ne!(
            readable_ident("a::b", "sym1"),
            readable_ident("a::b", "sym2")
        );
        assert_eq!(
            readable_ident("a::b", "k"),
            format!("a$b$h{:016x}", fnv1a64("k"))
        );
    }

    #[test]
    fn normalize_export_enum_tag_rejects_empty_and_default_tag() {
        assert_eq!(normalize_export_enum_tag(String::new()), None);
        assert_eq!(normalize_export_enum_tag("TAG".to_owned()), None);
        assert_eq!(
            normalize_export_enum_tag("kind".to_owned()),
            Some("kind".to_owned())
        );
        assert_eq!(
            normalize_export_enum_tag("type".to_owned()),
            Some("type".to_owned())
        );
    }

    #[test]
    fn safe_internal_field_name_rejects_non_idents_reserved_words_and_tag() {
        assert!(is_safe_internal_field_name("userName"));
        assert!(is_safe_internal_field_name("$id"));
        assert!(is_safe_internal_field_name("_value0"));
        assert!(is_safe_internal_field_name("type"));

        assert!(!is_safe_internal_field_name(""));
        assert!(!is_safe_internal_field_name("TAG"));
        assert!(!is_safe_internal_field_name("content-type"));
        assert!(!is_safe_internal_field_name("first name"));
        assert!(!is_safe_internal_field_name("0leading"));
        assert!(!is_safe_internal_field_name("class"));
        assert!(!is_safe_internal_field_name("default"));
    }

    #[test]
    fn field_names_preserve_unique_defaults_and_disambiguate_collisions() {
        let resolve_all = |names: &[&str]| -> Vec<String> {
            let full = resolve_variant_field_names(names);
            let fast: Vec<String> = (0..names.len())
                .map(|idx| resolve_field_name(names, idx))
                .collect();
            assert_eq!(
                fast, full,
                "fast path and full resolver disagreed for {names:?}"
            );
            let unique: BTreeSet<&str> = full.iter().map(String::as_str).collect();
            assert_eq!(
                unique.len(),
                names.len(),
                "collision in {names:?} -> {full:?}"
            );
            for ident in &full {
                assert!(
                    ident::is_plain_ident(ident),
                    "invalid ident `{ident}` for {names:?}"
                );
                assert_ne!(ident, crate::value::TAG, "clobbered TAG for {names:?}");
            }
            full
        };

        // Non-colliding fields retain their exact existing names.
        assert_eq!(resolve_all(&["x", "y"]), vec!["x", "y"]);
        assert_eq!(resolve_all(&["0", "1"]), vec!["_0", "_1"]);
        assert_eq!(resolve_all(&["TAG"]), vec!["TAG_"]);
        assert_eq!(resolve_all(&["class"]), vec!["_class"]);
        assert_eq!(resolve_all(&["α"]), vec!["_"]);

        // Colliding Unicode fields become distinct valid JS identifiers.
        assert_eq!(resolve_all(&["α", "β"]), vec!["_$f0", "_$f1"]);
        assert_eq!(resolve_all(&["α", "β", "γ"]), vec!["_$f0", "_$f1", "_$f2"]);

        // `TAG` vs `TAG_` keeps literal `TAG_` intact and disambiguates `TAG`.
        assert_eq!(resolve_all(&["TAG", "TAG_"]), vec!["TAG_$f0", "TAG_"]);
        assert_eq!(resolve_all(&["TAG_", "TAG"]), vec!["TAG_", "TAG_$f1"]);

        // Reserved words colliding with `_<word>` keep literal `_<word>` and disambiguate the keyword.
        assert_eq!(
            resolve_all(&["class", "_class"]),
            vec!["_class$f0", "_class"]
        );
        assert_eq!(
            resolve_all(&["_class", "class"]),
            vec!["_class", "_class$f1"]
        );
        assert_eq!(
            resolve_all(&["default", "_default", "typeof", "_typeof"]),
            vec!["_default$f0", "_default", "_typeof$f2", "_typeof"]
        );

        // Mixed ASCII/Unicode collision keeps literal `a_b`.
        assert_eq!(
            resolve_all(&["aαb", "a_b", "aβb"]),
            vec!["a_b$f0", "a_b", "a_b$f2"]
        );

        // Adversarial inputs with `$` or duplicate strings still produce unique valid identifiers.
        let adv = resolve_all(&["α", "_$f0", "β"]);
        assert_eq!(adv[1], "_$f0");
        assert_eq!(resolve_all(&["foo", "foo"]), vec!["foo$f0", "foo$f1"]);
    }
}
