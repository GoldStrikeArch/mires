//! The one place that invents JavaScript identifiers.
//!
//! Every top level name the backend emits comes from a [`Namer`] method. Nothing else in the
//! backend builds an identifier out of a `DefId`, an `Instance` or a symbol name, because the
//! reachability pass in `link.rs` depends on a handful of invariants that only hold if names are
//! produced in exactly one place:
//!
//! * an item name never starts with `$` — that namespace belongs to compiler temporaries (`$v`,
//!   `$t0`, `$sel`), so a temporary can never be mistaken for a reference to an item;
//! * an item name never matches `^_[0-9]` — that is the shape of a MIR local (`_0`, `_1`);
//! * an item name is never `bb` — the trampoline's block variable;
//! * an item name is always a plain JavaScript identifier, never a reserved word.
//!
//! `refs` sets are collected mechanically from the emitted AST, so an item name that could collide
//! with a local would make a function look like it referenced something it does not.
//!
//! # Readable names
//!
//! The default ([`NameStyle::Readable`]) is a sanitized `def_path_str` plus `$h` and 16 hex digits
//! of a hash of the item's crate-independent identity ([`Namer::hash_key`]). The hash is not a
//! collision *repair* — it is unconditional, so a name depends on nothing but the item itself. A
//! per-codegen-unit disambiguation table would make the same item come out differently depending on
//! what else landed in its unit, which would break reproducible builds and cross-crate linking
//! alike.
//!
//! `#[no_mangle]` and `#[export_name]` items keep their exact name: `scripts/entry.js` calls
//! `rust_entry()`, and the demo's button calls `counter_clicked(n)`. So do
//! `#[rustc_std_internal_symbol]` items, whose symbol is the only spelling the crate that declares
//! one and the crate that defines it can both arrive at — see [`Namer::has_fixed_name`].
//!
//! [`NameStyle::Mangled`] (`-Cllvm-args=js-names=mangled`) restores the spike's raw v0 symbols,
//! which is useful for telling a naming bug apart from a lowering bug.

use std::cell::RefCell;

use mires_marker_abi::export::{
    parse_export_schema, ExportFieldFlags, ExportFieldWire, ExportSchemaWire,
    EXPORT_FIELDS_CONST_NAME, EXPORT_SCHEMA_CONST_NAME, EXPORT_TAG_CONST_NAME,
    FROM_JS_SCHEMA_CONST_NAME, TO_JS_SCHEMA_CONST_NAME,
};
use rcgjs_object::host::{extern_import_name, readable_ident};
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

use crate::item::{JsName, Linkage};
use crate::jsast;
use crate::opts::NameStyle;

/// Evaluated unified export/codec schema for one ADT together with its provenance.
#[derive(Clone, Debug)]
pub(crate) struct LoadedExportSchema {
    pub(crate) schema: ExportSchemaWire,
    /// `true` when loaded from `#[js_export]` metadata (`__MIRES_EXPORT_SCHEMA` or legacy
    /// `__MIRES_EXPORT_FIELDS`/`__MIRES_EXPORT_TAG`), `false` when loaded from derive-only
    /// `__MIRES_TO_JS_SCHEMA` / `__MIRES_FROM_JS_SCHEMA`.
    pub(crate) from_js_export: bool,
}

pub(crate) struct Namer<'tcx> {
    tcx: TyCtxt<'tcx>,
    style: NameStyle,
    /// Per-ADT cache of evaluated unified export/codec schemas so `tcx.const_eval_poly` runs at
    /// most once per ADT across the codegen unit instead of once per field.
    export_schemas: RefCell<FxHashMap<DefId, Option<LoadedExportSchema>>>,
}

impl<'tcx> Namer<'tcx> {
    pub(crate) fn new(tcx: TyCtxt<'tcx>, style: NameStyle) -> Namer<'tcx> {
        Namer {
            tcx,
            style,
            export_schemas: RefCell::new(FxHashMap::default()),
        }
    }

    /// The name of a monomorphized function.
    pub(crate) fn fn_name(&self, instance: Instance<'tcx>) -> JsName {
        let def_id = instance.def_id();
        let symbol = self.tcx.symbol_name(instance).name;
        if let Some(exact) = self.exact_name(def_id, symbol) {
            return exact;
        }
        match self.style {
            NameStyle::Mangled => {
                debug_assert!(
                    jsast::is_plain_ident(symbol),
                    "`{symbol}` is not a JS identifier"
                );
                JsName::new(symbol.to_owned())
            }
            NameStyle::Readable => {
                JsName::new(readable_ident(&self.stem(def_id), &self.hash_key(instance)))
            }
        }
    }

    /// The key a readable function name's hash is taken over: the instance's **stable hash**.
    ///
    /// Deliberately not `tcx.symbol_name`, and the difference is the whole point. rustc appends the
    /// *instantiating crate* to the symbol of an instance it considers cross-crate, so that two
    /// crates which both codegen `next_code_point::<slice::Iter<u8>>` do not collide at the linker.
    /// Here that is exactly backwards: two crates codegenning one instantiation have to spell it
    /// *identically*, or `link.rs` sees two different definitions of one item. Worse, whether the
    /// suffix is there at all depends on the instantiation mode, so the crate the item is defined
    /// in spells it one way and every other crate spells it another.
    ///
    /// A stable hash has neither problem. It is the identity rustc's own cross-crate machinery uses
    /// -- a `DefId` hashes as its crate-independent `DefPathHash`, and a type hashes structurally
    /// through those -- so it is the same number in every crate and in every compilation.
    ///
    /// It matters once a program has two dependencies that instantiate the same `#[inline]` item.
    /// `core` and `alloc` are that pair.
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
        let type_hash = self.tcx.type_id_hash(normalized).as_u128();
        let ty = self.stable_ty(normalized);
        let (path, key) = match trait_ref {
            Some(trait_ref) => {
                let trait_ = self.stable_trait(trait_ref);
                (
                    format!("vtable::{ty}::{trait_}"),
                    format!("vtable\u{1}{type_hash:032x}\u{1}{ty}\u{1}{trait_}"),
                )
            }
            None => (
                format!("vtable::{ty}"),
                format!("vtable\u{1}{type_hash:032x}\u{1}{ty}"),
            ),
        };
        match self.style {
            // Even in mangled mode a vtable has no symbol to fall back on.
            NameStyle::Readable | NameStyle::Mangled => JsName::new(readable_ident(&path, &key)),
        }
    }

    fn stable_const(&self, c: ty::Const<'tcx>) -> String {
        if let Some(n) = c.try_to_target_usize(self.tcx) {
            return n.to_string();
        }
        with_no_trimmed_paths!(format!("{c}"))
    }

    fn stable_generic_args(&self, args: &[ty::GenericArg<'tcx>]) -> String {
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
            ty::Foreign(def_id) => self.stem(*def_id),
            ty::Closure(def_id, generics) => {
                format!(
                    "{}{}",
                    self.stem(*def_id),
                    self.stable_generic_args(generics)
                )
            }
            ty::FnDef(def_id, generics) => format!(
                "{}{}",
                self.stem(*def_id),
                self.stable_generic_args(generics.skip_binder())
            ),
            ty::Coroutine(def_id, generics) => {
                format!(
                    "{}{}",
                    self.stem(*def_id),
                    self.stable_generic_args(generics)
                )
            }
            ty::CoroutineClosure(def_id, generics) => {
                format!(
                    "{}{}",
                    self.stem(*def_id),
                    self.stable_generic_args(generics)
                )
            }
            ty::Ref(_, inner, mutability) => {
                format!("&{}{}", mutability.prefix_str(), self.stable_ty(*inner))
            }
            ty::RawPtr(inner, mutability) => {
                format!("*{} {}", mutability.ptr_str(), self.stable_ty(*inner))
            }
            ty::Slice(element) => format!("[{}]", self.stable_ty(*element)),
            ty::Array(element, len) => {
                format!("[{};{}]", self.stable_ty(*element), self.stable_const(*len))
            }
            ty::Pat(base, _) => self.stable_ty(*base),
            ty::Tuple(elements) => {
                let parts: Vec<String> = elements
                    .iter()
                    .map(|element| self.stable_ty(element))
                    .collect();
                format!("({})", parts.join(","))
            }
            ty::Dynamic(predicates, ..) => match predicates.principal() {
                Some(principal) => format!("dyn {}", self.stem(principal.skip_binder().def_id)),
                None => "dyn".to_string(),
            },
            // No def path anywhere in it: the primitives, `str`, `!`, a function pointer.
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
    pub(crate) fn field_name(variant: &ty::VariantDef, field: FieldIdx) -> String {
        let name = variant.fields[field].name;
        let name = name.as_str();
        if name.starts_with(|c: char| c.is_ascii_digit()) {
            format!("_{name}")
        } else if name == crate::value::TAG {
            format!("{name}_")
        } else {
            jsast::sanitize_ident(name)
        }
    }

    /// Returns the cached unified export/codec schema for `def_id`, evaluating the inherent consts
    /// at most once per ADT per codegen unit.
    pub(crate) fn export_schema_loaded(&self, def_id: DefId) -> Option<LoadedExportSchema> {
        let mut cache = self.export_schemas.borrow_mut();
        cache
            .entry(def_id)
            .or_insert_with(|| load_export_schema(self.tcx, def_id))
            .clone()
    }

    /// Looks up a safe internal JS property rename for `field` of `def_id`, memoizing the
    /// underlying `tcx.const_eval_poly` query per `DefId`.
    ///
    /// Only applies renames originating from `#[js_export]` metadata (`__MIRES_EXPORT_SCHEMA` /
    /// legacy `__MIRES_EXPORT_FIELDS`) whose target is a plain unquoted JS identifier distinct
    /// from [`crate::value::TAG`] and collision-free within the variant. Unsafe or derive-only
    /// wire renames stay out of internal property names and are carried in
    /// `ExportFieldSchema::js_name` for boundary/codec marshaling instead.
    pub(crate) fn export_field_rename(
        &self,
        def_id: DefId,
        is_enum: bool,
        variant: &ty::VariantDef,
        field: FieldIdx,
    ) -> Option<String> {
        let mut cache = self.export_schemas.borrow_mut();
        let loaded = cache
            .entry(def_id)
            .or_insert_with(|| load_export_schema(self.tcx, def_id))
            .as_ref()?;
        if !loaded.from_js_export {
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
        let mut linkage = Linkage::exported(self.tcx.symbol_name(instance).name.to_owned());
        if let ty::InstanceKind::Item(def_id) = instance.def {
            if let Some(chunk) = self.export_chunk(def_id) {
                linkage = linkage.with_chunk(chunk.name, map_chunk_role(chunk.role));
            }
        }
        linkage
    }

    fn export_chunk(&self, def_id: DefId) -> Option<mires_marker_abi::export::ChunkSpec> {
        let section = self.tcx.codegen_fn_attrs(def_id).link_section?;
        mires_marker_abi::export::parse_export_section(section.as_str())?.chunk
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
        self.is_exported(def_id) || self.is_std_internal_symbol(def_id)
    }

    /// Whether the item carries `#[rustc_std_internal_symbol]`.
    fn is_std_internal_symbol(&self, def_id: DefId) -> bool {
        if !matches!(
            self.tcx.def_kind(def_id),
            DefKind::Fn | DefKind::AssocFn | DefKind::Static { .. }
        ) {
            return false;
        }
        self.tcx
            .codegen_fn_attrs(def_id)
            .flags
            .contains(CodegenFnAttrFlags::RUSTC_STD_INTERNAL_SYMBOL)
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
            || attrs.flags.intersects(
                CodegenFnAttrFlags::NO_MANGLE
                    | CodegenFnAttrFlags::USED_COMPILER
                    | CodegenFnAttrFlags::USED_LINKER,
            )
    }

    /// The exact name of an item that [keeps its symbol](Namer::has_fixed_name), validated as a
    /// JavaScript identifier.
    fn exact_name(&self, def_id: DefId, symbol: &str) -> Option<JsName> {
        if !self.has_fixed_name(def_id) {
            return None;
        }
        if !jsast::is_plain_ident(symbol) {
            self.tcx.dcx().span_err(
                self.tcx.def_span(def_id),
                format!(
                    "`{symbol}` is not a valid JavaScript identifier, so it cannot be used as an \
                     exported name by rustc_codegen_js"
                ),
            );
            return Some(JsName::new(jsast::sanitize_ident(symbol)));
        }
        Some(JsName::new(symbol.to_owned()))
    }

    /// The name of a non-exported item, in whichever style this compilation asked for.
    fn derived(&self, def_id: DefId, symbol: &str) -> JsName {
        match self.style {
            NameStyle::Mangled => {
                // v0 and legacy symbols are already plain identifiers, and already unique.
                debug_assert!(
                    jsast::is_plain_ident(symbol),
                    "`{symbol}` is not a JS identifier"
                );
                JsName::new(symbol.to_owned())
            }
            NameStyle::Readable => JsName::new(readable_ident(&self.stem(def_id), symbol)),
        }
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
/// Used across crate boundaries to read `#[js_opaque]` (`__MIRES_TS_TYPE`) and `#[js_export]`
/// struct/enum field rename tables (`__MIRES_EXPORT_FIELDS`) without requiring custom rustc
/// attributes.
pub(crate) fn eval_str_const(tcx: TyCtxt<'_>, def_id: DefId, const_name: &str) -> Option<String> {
    let item_def_id = find_inherent_const(tcx, def_id, const_name)?;
    eval_str_const_item(tcx, item_def_id)
}

/// Loads the unified JS export/codec schema for `def_id`, checking in order:
/// 1. `__MIRES_EXPORT_SCHEMA` (`#[js_export]`)
/// 2. `__MIRES_TO_JS_SCHEMA` (`#[derive(ToJs)]`)
/// 3. `__MIRES_FROM_JS_SCHEMA` (`#[derive(FromJs)]`)
/// 4. Legacy `__MIRES_EXPORT_FIELDS` + `__MIRES_EXPORT_TAG`
fn load_export_schema(tcx: TyCtxt<'_>, def_id: DefId) -> Option<LoadedExportSchema> {
    if let Some(raw) = eval_str_const(tcx, def_id, EXPORT_SCHEMA_CONST_NAME) {
        if let Some(schema) = parse_export_schema(&raw) {
            return Some(LoadedExportSchema {
                schema,
                from_js_export: true,
            });
        }
    }
    if let Some(raw) = eval_str_const(tcx, def_id, TO_JS_SCHEMA_CONST_NAME) {
        if let Some(schema) = parse_export_schema(&raw) {
            return Some(LoadedExportSchema {
                schema,
                from_js_export: false,
            });
        }
    }
    if let Some(raw) = eval_str_const(tcx, def_id, FROM_JS_SCHEMA_CONST_NAME) {
        if let Some(schema) = parse_export_schema(&raw) {
            return Some(LoadedExportSchema {
                schema,
                from_js_export: false,
            });
        }
    }
    let legacy_fields = eval_str_const(tcx, def_id, EXPORT_FIELDS_CONST_NAME);
    let legacy_tag = eval_str_const(tcx, def_id, EXPORT_TAG_CONST_NAME);
    parse_legacy_export_schema(legacy_fields, legacy_tag).map(|schema| LoadedExportSchema {
        schema,
        from_js_export: true,
    })
}

fn parse_legacy_export_schema(
    legacy_fields: Option<String>,
    legacy_tag: Option<String>,
) -> Option<ExportSchemaWire> {
    if legacy_fields.is_none() && legacy_tag.is_none() {
        return None;
    }
    let tag = legacy_tag.filter(|t| !t.is_empty());
    let mut fields = Vec::new();
    if let Some(encoded) = legacy_fields {
        for line in encoded.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            if key.is_empty() || value.is_empty() || value.contains('=') {
                continue;
            }
            let (variant, rust_field) = match key.split_once('.') {
                Some((v, f)) if !v.is_empty() && !f.is_empty() => {
                    (Some(v.to_owned()), f.to_owned())
                }
                Some(_) => continue,
                None => (None, key.to_owned()),
            };
            fields.push(ExportFieldWire {
                variant,
                rust_field,
                js_name: Some(value.to_owned()),
                flags: ExportFieldFlags::default(),
            });
        }
    }
    Some(ExportSchemaWire {
        tag,
        variants: Vec::new(),
        fields,
    })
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

/// Whether `name` is safe to use as an unquoted internal JS property identifier on a Rust struct
/// or enum object without risking syntax errors or clobbering the enum discriminant key `"TAG"`.
fn is_safe_internal_field_name(name: &str) -> bool {
    jsast::is_plain_ident(name) && name != crate::value::TAG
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
    if !loaded.from_js_export {
        return None;
    }
    safe_internal_field_rename(&loaded.schema, is_enum, variant, field)
}

/// Looks up an explicit JS discriminant property name for an enum `def_id` from its unified export
/// or codec schema (`#[js_export(tag = "..")]` / `#[js(tag = "..")]`).
///
/// Returns `None` when absent, empty, or equal to the default internal discriminant key `"TAG"`.
pub(crate) fn export_enum_tag(tcx: TyCtxt<'_>, def_id: DefId) -> Option<String> {
    let tag = export_schema(tcx, def_id)?.tag?;
    normalize_export_enum_tag(tag)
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

fn map_chunk_role(role: mires_marker_abi::export::ChunkRole) -> rcgjs_object::artifact::EntryRole {
    use mires_marker_abi::export::ChunkRole;
    use rcgjs_object::artifact::EntryRole;
    match role {
        ChunkRole::Main => EntryRole::Main,
        ChunkRole::Island => EntryRole::Island,
        ChunkRole::Worker => EntryRole::Worker,
        ChunkRole::Procedure => EntryRole::Procedure,
    }
}

/// The readable half of a name: the item's path, spelled the same from every crate.
///
/// `def_path_str` is deliberately *not* used here. It renders a path relative to where it is
/// being printed from — `print_i32` inside `mini_core`, `mini_core::print_i32` from a crate that
/// depends on it — so two crates would name the same item differently and the reference from one
/// would not resolve to the definition in the other. `DefPath` is structural and crate-relative,
/// so prefixing it with the crate name gives a spelling that only depends on the item.
impl<'tcx> Namer<'tcx> {
    fn stem(&self, def_id: DefId) -> String {
        let mut out = self.tcx.crate_name(def_id.krate).to_string();
        out.push_str(&self.tcx.def_path(def_id).to_string_no_crate_verbose());
        out
    }
}

/// The local a `#[js_extern]` import binds, stable across crates and unique per (module, name).
///
/// Shared with `jsc-link` through [`rcgjs_object::host::extern_import_name`].
pub(crate) fn extern_import(module: &str, name: &str) -> String {
    extern_import_name(module, name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::host::fnv1a64;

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
            assert!(jsast::is_plain_ident(&name), "{path} -> {name}");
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
    fn legacy_export_schema_reconstruction_handles_fields_tags_and_enums() {
        assert_eq!(parse_legacy_export_schema(None, None), None);

        let tag_only = parse_legacy_export_schema(None, Some("kind".to_owned()))
            .expect("tag-only legacy schema parses");
        assert_eq!(tag_only.tag.as_deref(), Some("kind"));
        assert!(tag_only.fields.is_empty());

        let combined = parse_legacy_export_schema(
            Some("user_name=userName\nClick.client_x=clientX\n=bad\nbad=a=b\n".to_owned()),
            Some("type".to_owned()),
        )
        .expect("combined legacy schema parses");
        assert_eq!(combined.tag.as_deref(), Some("type"));
        assert_eq!(combined.field_js_name(None, "user_name"), Some("userName"));
        assert_eq!(
            combined.field_js_name(Some("Click"), "client_x"),
            Some("clientX")
        );
        assert_eq!(combined.field_js_name(None, "bad"), None);
    }
}
