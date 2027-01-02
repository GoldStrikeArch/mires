//! Inline/shared runtime preparation, `BoxSymMode` selection, lexical `__rt.*` member call
//! rewriting, window/signed-byte lexical scans, `wasm-bindgen` diagnostics, and `shim_import`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use mires_jsast::artifact::{Artifact, ArtifactKind};
use mires_object::jir::hash::{Hash128, Hasher128};

use crate::diag::Sink;
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::jir::semantic::{BodySemantic, CallSemantic, Callee, HostPayload};
use crate::jir::types::{BoundaryKind, TypeId, TypeKind, TypeTable};
use crate::jsast;
use crate::jslex::TokenKind;
use crate::opts::Opts;
use crate::runtime_emit::{
    BoxSymMode, DirectInlinePrelude, RuntimeBundleOptions, RuntimeEmitError, RuntimeFormat,
};

use super::super::classes::ExportWireName;
use super::super::partition::CguPartitionMap;
use super::super::SHIM_NAMESPACE;
use super::emitted::{
    byte_balanced_indexed_item_chunks, byte_balanced_item_chunks, EmittedItem, PreparedItem,
    PreparedItems,
};
use super::print::export_name_of_link;

const MINIMAL_SHIM_CACHE_MAX: usize = 32;
const DIRECT_PRELUDE_CACHE_MAX: usize = 16;

struct CachedMinimalShim {
    hash: Hash128,
    format: RuntimeFormat,
    options: RuntimeBundleOptions,
    direct: BTreeSet<String>,
    source: String,
}

struct CachedDirectPrelude {
    hash: Hash128,
    options: RuntimeBundleOptions,
    direct: BTreeSet<String>,
    forbidden_idents: BTreeSet<String>,
    prelude: DirectInlinePrelude,
}

fn hash_runtime_bundle_options(hasher: &mut Hasher128, options: RuntimeBundleOptions) {
    let box_sym_tag = match options.box_sym_mode {
        BoxSymMode::NonEnumerable => 0u8,
        BoxSymMode::FastDirect => 1u8,
    };
    hasher.write(&[
        u8::from(options.minify),
        box_sym_tag,
        u8::from(options.elide_window_slots),
        u8::from(options.elide_signed_byte_views),
        u8::from(options.elide_box_child_proxy_guard),
        u8::from(options.elide_write_bytes_agg),
        u8::from(options.elide_write_array_indirect),
        u8::from(options.include_devtools_formatters),
    ]);
}

fn hash_str_btree_set(hasher: &mut Hasher128, set: &BTreeSet<String>) {
    hasher.write(&(set.len() as u64).to_le_bytes());
    for entry in set {
        hasher.write(&(entry.len() as u64).to_le_bytes());
        hasher.write(entry.as_bytes());
    }
}

fn emit_minimal_shim_cached(
    direct: &BTreeSet<String>,
    format: RuntimeFormat,
    options: RuntimeBundleOptions,
) -> Result<String, RuntimeEmitError> {
    static CACHE: OnceLock<Mutex<Vec<CachedMinimalShim>>> = OnceLock::new();
    let format_tag = match format {
        RuntimeFormat::Script => 0u8,
        RuntimeFormat::EsmModule => 1u8,
        RuntimeFormat::SharedModule => 2u8,
        RuntimeFormat::InlinePrelude => 3u8,
    };
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.emit.minimal_shim.v1\0");
    hasher.write(&[format_tag]);
    hash_runtime_bundle_options(&mut hasher, options);
    hash_str_btree_set(&mut hasher, direct);
    let hash = hasher.finish();

    let lock = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let cache = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = cache.iter().find(|entry| {
            entry.hash == hash
                && entry.format == format
                && entry.options == options
                && entry.direct == *direct
        }) {
            return Ok(entry.source.clone());
        }
    }

    let source = crate::runtime_emit::emit_minimal_shim_with_options(direct, format, options)?;
    let mut cache = lock.lock().unwrap_or_else(PoisonError::into_inner);
    if !cache.iter().any(|entry| {
        entry.hash == hash
            && entry.format == format
            && entry.options == options
            && entry.direct == *direct
    }) {
        if cache.len() >= MINIMAL_SHIM_CACHE_MAX {
            cache.remove(0);
        }
        cache.push(CachedMinimalShim {
            hash,
            format,
            options,
            direct: direct.clone(),
            source: source.clone(),
        });
    }
    Ok(source)
}

fn emit_inline_direct_prelude_cached(
    direct: &BTreeSet<String>,
    forbidden_idents: &BTreeSet<String>,
    options: RuntimeBundleOptions,
) -> Result<DirectInlinePrelude, RuntimeEmitError> {
    static CACHE: OnceLock<Mutex<Vec<CachedDirectPrelude>>> = OnceLock::new();
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.emit.direct_prelude.v1\0");
    hash_runtime_bundle_options(&mut hasher, options);
    hash_str_btree_set(&mut hasher, direct);
    hash_str_btree_set(&mut hasher, forbidden_idents);
    let hash = hasher.finish();

    let lock = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let cache = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = cache.iter().find(|entry| {
            entry.hash == hash
                && entry.options == options
                && entry.direct == *direct
                && entry.forbidden_idents == *forbidden_idents
        }) {
            return Ok(entry.prelude.clone());
        }
    }

    let prelude = crate::runtime_emit::emit_inline_direct_prelude_with_options(
        direct,
        forbidden_idents,
        options,
    )?;
    let mut cache = lock.lock().unwrap_or_else(PoisonError::into_inner);
    if !cache.iter().any(|entry| {
        entry.hash == hash
            && entry.options == options
            && entry.direct == *direct
            && entry.forbidden_idents == *forbidden_idents
    }) {
        if cache.len() >= DIRECT_PRELUDE_CACHE_MAX {
            cache.remove(0);
        }
        cache.push(CachedDirectPrelude {
            hash,
            options,
            direct: direct.clone(),
            forbidden_idents: forbidden_idents.clone(),
            prelude: prelude.clone(),
        });
    }
    Ok(prelude)
}

pub(super) struct InlineRuntimeTails<'a> {
    pub(super) wide_bv_js: &'a mut String,
    pub(super) classes_js: &'a mut String,
    pub(super) exports_js: &'a str,
    pub(super) test_main_js: Option<&'a str>,
}

/// Whole-program local-runtime specialization facts derived from JIR items before `EmittedItem`
/// drops JIR payloads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in super::super) struct LocalRuntimeSpecialization {
    /// Symbol property definition mode for `_boxes` and `_offset0_of`.
    pub(in super::super) box_sym_mode: BoxSymMode,
    /// `true` iff whole-program analysis proves no external host JS object or user `Proxy` can
    /// enter Rust storage, allowing `_boxes.peek_child` / `_box_set_obj` to elide the
    /// `_box_tracked` `WeakSet` guard.
    pub(in super::super) elide_box_child_proxy_guard: bool,
}

impl LocalRuntimeSpecialization {
    pub(in super::super) const CONSERVATIVE: Self = Self {
        box_sym_mode: BoxSymMode::NonEnumerable,
        elide_box_child_proxy_guard: false,
    };

    #[cfg(test)]
    pub(in super::super) const fn from_box_sym(box_sym_mode: BoxSymMode) -> Self {
        Self {
            box_sym_mode,
            elide_box_child_proxy_guard: false,
        }
    }
}

/// A local prelude can specialize box symbols. Modules exchanging pointers or allocations
/// need the same symbols and heap tables, even with the runtime bundled into the output.
pub(in super::super) enum InlineRuntime<'a> {
    Local(LocalRuntimeSpecialization),
    Shared(&'a mut SharedRuntime),
}

pub(in super::super) struct SharedRuntime {
    import: EmittedItem,
    direct: BTreeSet<String>,
    options: RuntimeBundleOptions,
}

impl SharedRuntime {
    pub(in super::super) fn new(opts: &Opts, program: &str) -> Self {
        Self {
            import: EmittedItem::from_link_item(
                shim_import(opts, &format!("./{program}")),
                &CguPartitionMap::default(),
            ),
            direct: BTreeSet::new(),
            options: RuntimeBundleOptions {
                minify: opts.minify().is_enabled(),
                elide_window_slots: true,
                elide_signed_byte_views: true,
                elide_write_bytes_agg: true,
                elide_write_array_indirect: true,
                include_devtools_formatters: should_include_devtools_formatters(opts),
                ..RuntimeBundleOptions::default()
            },
        }
    }

    pub(super) fn import_debug_path(&self) -> &str {
        &self.import.debug_path
    }

    pub(super) fn collect(
        &mut self,
        dcx: &Sink,
        members: BTreeSet<String>,
        items: &[&EmittedItem],
        tails: &[&str],
    ) -> Option<String> {
        // Even a unit without helper calls may construct a value used in another unit.
        self.options.elide_window_slots &= !unit_may_construct_window_slots(items, tails, &members);
        self.options.elide_signed_byte_views &=
            !unit_may_use_signed_byte_views(items, tails, &members);
        self.options.elide_write_bytes_agg &= !unit_may_use_write_bytes_agg(items, tails);
        self.options.elide_write_array_indirect &= !unit_may_use_write_array_indirect(items, tails);
        self.direct.extend(inline_members(dcx, members, false)?);
        Some(self.import.js.clone())
    }

    pub(in super::super) fn finish(self, dcx: &Sink) -> Option<(String, Artifact)> {
        if self.direct.is_empty() {
            return None;
        }
        match emit_minimal_shim_cached(&self.direct, RuntimeFormat::SharedModule, self.options) {
            Ok(js) => {
                let mut program = Artifact::new(ArtifactKind::Program, js.as_bytes());
                program.exports = self.direct;
                Some((js, program))
            }
            Err(err) => {
                dcx.err(format!("mires: {err}"));
                None
            }
        }
    }
}

/// Returns `true` when `sym` looks like a `wasm-bindgen` / `js-sys` FFI symbol (`__wbg_*`,
/// `__wbindgen_*`, `wbg_*`, or containing `wasm_bindgen`, including v0-mangled forms such as
/// `_RNv..._6js_sys...___wbg_new_0_...`).
pub(crate) fn is_wasm_bindgen_symbol(sym: &str) -> bool {
    sym.contains("__wbg_")
        || sym.contains("__wbindgen_")
        || sym.starts_with("wbg_")
        || sym.contains("wasm_bindgen")
}

pub(super) fn format_wasm_bindgen_error(symbols: &BTreeSet<String>) -> String {
    let list: Vec<&str> = symbols.iter().map(String::as_str).collect();
    format!(
        "mires: detected wasm-bindgen symbol(s) ({}). Mires compiles Rust directly to JS without \
         wasm-bindgen/js-sys/web-sys (even though Cargo targets wasm32). Disable wasm-bindgen \
         crate features (e.g. `default-features = false`, such as \
         `chrono = {{ version = \"0.4\", default-features = false, features = [\"clock\", \"std\"] }}` \
         or `getrandom = {{ version = \"0.2\", features = [\"custom\"] }}` without `\"js\"`) or \
         use `mires-web` (`mires_web`) / `mires::js_bindings!` instead.",
        list.join(", ")
    )
}

pub(crate) fn emit_wasm_bindgen_error(dcx: &Sink, symbols: &BTreeSet<String>) {
    if !symbols.is_empty() {
        dcx.err(format_wasm_bindgen_error(symbols));
    }
}

pub(super) fn check_non_inline_wasm_bindgen_members(dcx: &Sink, members: &BTreeSet<String>) {
    if members.is_empty() {
        return;
    }
    let helpers = crate::plan::cost::helper_bytes();
    let wbg: BTreeSet<String> = members
        .iter()
        .filter(|member| !helpers.contains_key(*member) && is_wasm_bindgen_symbol(member))
        .cloned()
        .collect();
    emit_wasm_bindgen_error(dcx, &wbg);
}

fn is_primitive_or_zst(table: &TypeTable, ty: TypeId) -> bool {
    if table.is_zst(ty) {
        return true;
    }
    if is_opaque_host_handle(table, ty) {
        return false;
    }
    let peeled = table.peeled(ty);
    if table
        .get(peeled)
        .is_some_and(|d| d.boundary() == mires_object::jir::types::PinnedBoundary::Host)
    {
        return false;
    }
    matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never
        )
    )
}

fn is_byte_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. })
            if table.byte_element(table.peeled(*pointee))
                || matches!(
                    table.get(table.peeled(*pointee)).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        signed: false,
                        width: mires_object::jir::types::IntWidth::W8,
                    })
                )
    )
}

/// Whether `call` invokes the runtime CSPRNG primitive `js_getrandom_bytes(ptr: *mut u8, len) -> u32`,
/// which only writes raw bytes into `ptr` and returns a `u32` status code without ever observing
/// `Symbol("mires.box")` on any Rust aggregate.
fn is_js_getrandom_bytes_call(
    interns: &crate::jir::Interns,
    call: &mires_object::jir::semantic::Call,
) -> bool {
    let is_named = match &call.callee {
        Callee::Runtime { member, .. } => interns.str(*member) == Some("js_getrandom_bytes"),
        Callee::Foreign { symbol, .. } => interns.str(*symbol) == Some("js_getrandom_bytes"),
        Callee::Direct(target) => interns.str(target.link_name) == Some("js_getrandom_bytes"),
        Callee::Indirect { .. }
        | Callee::Virtual { .. }
        | Callee::Intrinsic { .. }
        | Callee::Nop => false,
    };
    if !is_named || call.arguments.len() != 2 {
        return false;
    }
    let types = &interns.types;
    is_primitive_or_zst(types, call.destination.ty)
        && is_byte_ptr(types, call.arguments[0].ty)
        && is_primitive_or_zst(types, call.arguments[1].ty)
}

fn is_opaque_host_handle_desc(desc: &mires_object::jir::types::TypeDescriptor) -> bool {
    !desc.js.is_indirect
        && matches!(
            desc.boundary_kind(),
            BoundaryKind::HostAny
                | BoundaryKind::JsString
                | BoundaryKind::JsObject
                | BoundaryKind::JsArray
                | BoundaryKind::JsUint8Array
                | BoundaryKind::JsFn
                | BoundaryKind::Promise
                | BoundaryKind::TypedPromise
                | BoundaryKind::Opaque
                | BoundaryKind::DisposableCallback
                | BoundaryKind::JsCallback
        )
}

/// Walks transparent wrappers step-by-step and returns `true` iff `ty` resolves to an opaque
/// host handle (either one of the known opaque host `BoundaryKind`s or a direct non-indirect,
/// non-transparent `PinnedBoundary::Host` handle) without crossing `is_indirect`, a transparent
/// union, or a non-opaque boundary kind such as `HostBox`, `HostHashMap`, or `HostHashSet` (whose
/// `js.peeled` points to `HostHandle`).
fn is_opaque_host_handle(table: &TypeTable, mut ty: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    while seen.insert(ty) {
        let Some(desc) = table.get(ty) else {
            return false;
        };
        if desc.js.is_indirect || desc.js.crosses_transparent_union {
            return false;
        }
        if is_opaque_host_handle_desc(desc) {
            return true;
        }
        if desc.boundary_kind() != BoundaryKind::None {
            return false;
        }
        if desc.boundary() == mires_object::jir::types::PinnedBoundary::Host
            && desc.js.transparent.is_none()
        {
            return true;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            ty = inner;
            continue;
        }
        if let Some(transparent) = desc.js.transparent {
            ty = transparent.ty;
            continue;
        }
        if desc.js.peeled != ty {
            ty = desc.js.peeled;
            continue;
        }
        return false;
    }
    false
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HostTyPosition {
    /// Argument to `#[js_extern]` or `js!{}`: `host_argument` unwraps `Option<T>` regardless of
    /// `is_indirect`.
    Arg,
    /// Plain return of `#[js_extern]` or `js!{}`: `boundary_value` passes non-`&str` values
    /// directly without wrapping into a fresh Rust aggregate.
    PlainReturn,
}

fn is_box_sym_safe_scalar(table: &TypeTable, ty: TypeId) -> bool {
    if is_opaque_host_handle(table, ty) {
        return false;
    }
    is_primitive_or_zst(table, ty) || table.is_primitive_enum(table.peeled(ty))
}

fn is_pinned_host_error(table: &TypeTable, ty: TypeId) -> bool {
    is_opaque_host_handle(table, ty)
}

fn option_non_zst_payload(table: &TypeTable, ty: TypeId) -> Option<Option<TypeId>> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.boundary_kind() != BoundaryKind::Option {
        return None;
    }
    let TypeKind::Adt {
        kind: mires_object::jir::types::AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let mut non_zst: Option<TypeId> = None;
    for variant in variants {
        for field in &variant.fields {
            if !table.is_zst(field.ty) {
                if non_zst.is_some() {
                    return None;
                }
                non_zst = Some(field.ty);
            }
        }
    }
    Some(non_zst)
}

fn result_variant_payloads(
    table: &TypeTable,
    interns: &crate::jir::Interns,
    ty: TypeId,
) -> Option<(Option<TypeId>, TypeId)> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.boundary_kind() != BoundaryKind::Result {
        return None;
    }
    let TypeKind::Adt {
        kind: mires_object::jir::types::AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    let variants = variants.as_slice();
    if variants.len() != 2 {
        return None;
    }
    let (ok_idx, err_idx) = match desc.result_ok_variant() {
        Some(mires_object::jir::types::VariantIdx(0)) => (0usize, 1usize),
        Some(mires_object::jir::types::VariantIdx(1)) => (1usize, 0usize),
        _ => match (interns.str(variants[0].name), interns.str(variants[1].name)) {
            (Some("Ok"), Some("Err")) => (0usize, 1usize),
            (Some("Err"), Some("Ok")) => (1usize, 0usize),
            _ => return None,
        },
    };
    if variants[ok_idx].fields.len() > 1 || variants[err_idx].fields.len() != 1 {
        return None;
    }
    let ok_ty = variants[ok_idx].fields.first().map(|f| f.ty);
    let err_ty = variants[err_idx].fields.first()?.ty;
    Some((ok_ty, err_ty))
}

fn variadic_slice_elem_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let TypeKind::Reference { pointee, .. } = table.get(peeled)?.kind else {
        return None;
    };
    let TypeKind::Slice(elem) = table.get(table.peeled(pointee))?.kind else {
        return None;
    };
    Some(elem)
}

fn box_sym_debug_enabled() -> bool {
    #[expect(
        clippy::disallowed_methods,
        reason = "opt-in MIRES_BOX_SYM_DEBUG diagnostic trace"
    )]
    std::env::var_os("MIRES_BOX_SYM_DEBUG").is_some()
}

fn box_sym_trace(reason: &str, detail: impl std::fmt::Display) {
    if box_sym_debug_enabled() {
        eprintln!("[box_sym] fallback ({reason}): {detail}");
    }
}

fn describe_ty_for_box_sym_debug(interns: &crate::jir::Interns, ty: TypeId) -> String {
    let Some(desc) = interns.types.get(ty) else {
        return format!("{ty:?}(<missing>)");
    };
    let name = desc.name.and_then(|id| interns.str(id)).unwrap_or("<anon>");
    format!(
        "{ty:?}({name} bk={:?} b={:?} ind={} kind={:?})",
        desc.boundary_kind(),
        desc.boundary(),
        desc.js.is_indirect,
        desc.kind,
    )
}

fn is_shared_str_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if matches!(
            table.get(table.peeled(*pointee)).map(|d| &d.kind),
            Some(TypeKind::Str)
        )
    )
}

fn is_box_sym_safe_host_ty(table: &TypeTable, ty: TypeId, pos: HostTyPosition, depth: u8) -> bool {
    if is_box_sym_safe_scalar(table, ty) || is_opaque_host_handle(table, ty) {
        return true;
    }
    if depth >= 3 {
        return false;
    }
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => {
            matches!(
                table.get(table.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Str)
            ) || is_opaque_host_handle(table, *pointee)
        }
        TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Enum { .. },
            ..
        } if desc.boundary_kind() == BoundaryKind::Option
            && (pos == HostTyPosition::Arg || !desc.js.is_indirect) =>
        {
            option_non_zst_payload(table, peeled).is_some_and(|payload| {
                payload.is_none_or(|fty| is_box_sym_safe_host_ty(table, fty, pos, depth + 1))
            })
        }
        _ => false,
    }
}

/// Whether a JIR call is a host crossing (`Host(Block | Extern | Marker)`) whose arguments or
/// return value could pass or receive a non-primitive Rust aggregate by identity (allowing
/// external JS to observe an enumerable `Symbol("mires.box")` property via `{ ...obj }` or
/// `assert.deepStrictEqual`).
///
/// Pure scalar/ZST/opaque-host-handle calls (such as `RandomState` entropy, `js_getrandom_bytes`,
/// `performance.now()`, React/DOM `#[js_extern]` handle calls, `#[js(nullable)]` `Option<safe>`,
/// `#[js(fallible)]` `Result<safe, JsValue>`, `#[js(variadic)]` `&[safe]`, and representation-
/// opaque `opaque_into_js` prop envelopes) cannot expose any boxed Rust aggregate.
pub(crate) fn host_call_may_expose_box_sym(
    interns: Option<&crate::jir::Interns>,
    call: &mires_object::jir::semantic::Call,
) -> bool {
    let exposes = host_call_may_expose_box_sym_inner(interns, call);
    if exposes && box_sym_debug_enabled() {
        let label = match &call.semantic {
            CallSemantic::Host(HostPayload::Marker { section, .. }) => format!(
                "marker={}",
                interns.and_then(|i| i.str(*section)).unwrap_or("<unknown>")
            ),
            CallSemantic::Host(HostPayload::Block(_)) => "host_block".to_owned(),
            CallSemantic::Host(HostPayload::Extern(bytes)) => format!(
                "extern={}",
                interns
                    .and_then(|i| i.bytes(*bytes))
                    .and_then(|b| std::str::from_utf8(b).ok())
                    .unwrap_or("<unknown>")
            ),
            other => format!("{other:?}"),
        };
        let dest_kind = interns
            .and_then(|i| i.types.get(i.types.peeled(call.destination.ty)))
            .map(|d| format!("{:?}/{:?}", d.boundary_kind(), d.kind));
        let arg_kinds: Vec<String> = call
            .arguments
            .iter()
            .map(|a| {
                interns
                    .and_then(|i| i.types.get(i.types.peeled(a.ty)))
                    .map_or_else(
                        || format!("{:?}", a.ty),
                        |d| format!("{:?}/{:?}", d.boundary_kind(), d.kind),
                    )
            })
            .collect();
        box_sym_trace(
            "host_call",
            format_args!("{label} ret={dest_kind:?} args={arg_kinds:?}"),
        );
    }
    exposes
}

fn host_call_may_expose_box_sym_inner(
    interns: Option<&crate::jir::Interns>,
    call: &mires_object::jir::semantic::Call,
) -> bool {
    match &call.semantic {
        CallSemantic::Host(HostPayload::Marker { section, .. }) => {
            let Some(interns) = interns else {
                return true;
            };
            let types = &interns.types;
            match interns.str(*section) {
                Some("mires.host.rawtojs") => !call.arguments.first().is_some_and(|arg| {
                    is_box_sym_safe_scalar(types, arg.ty) || is_opaque_host_handle(types, arg.ty)
                }),
                Some("mires.host.rawfromjs") => {
                    !(is_box_sym_safe_scalar(types, call.destination.ty)
                        || is_opaque_host_handle(types, call.destination.ty))
                }
                // `nv_to_arr` returns `v.buf` by identity; opaque host handles cannot carry
                // `_pbv_sym`/`_box_sym`/`_offset0_of`/`_fvs_sym`, while POD `Vec<T>` fails closed.
                Some("mires.host.vecarr") => !call
                    .arguments
                    .first()
                    .and_then(|arg| crate::analysis::heap::global_vec_elem_ty(types, arg.ty))
                    .is_some_and(|elem| is_opaque_host_handle(types, elem)),
                Some("mires.host.erase") => !call.arguments.first().is_some_and(|arg| {
                    is_box_sym_safe_host_ty(types, arg.ty, HostTyPosition::Arg, 0)
                }),
                Some("mires.host.read") => !is_box_sym_safe_host_ty(
                    types,
                    call.destination.ty,
                    HostTyPosition::PlainReturn,
                    0,
                ),
                Some(
                    "mires.host.objlit" | "mires.host.arrlit" | "mires.host.propset"
                    | "mires.host.slotset",
                ) => call
                    .arguments
                    .iter()
                    .any(|arg| !is_box_sym_safe_host_ty(types, arg.ty, HostTyPosition::Arg, 0)),
                _ => false,
            }
        }
        CallSemantic::Host(HostPayload::Block(_)) => {
            let Some(interns) = interns else {
                return true;
            };
            let types = &interns.types;
            !is_box_sym_safe_host_ty(types, call.destination.ty, HostTyPosition::PlainReturn, 0)
                || call
                    .arguments
                    .iter()
                    .any(|arg| !is_box_sym_safe_host_ty(types, arg.ty, HostTyPosition::Arg, 0))
        }
        CallSemantic::Host(HostPayload::Extern(bytes)) => {
            let Some(interns) = interns else {
                return true;
            };
            if is_js_getrandom_bytes_call(interns, call) {
                return false;
            }
            let descriptor = interns
                .bytes(*bytes)
                .and_then(|raw| std::str::from_utf8(raw).ok())
                .and_then(|text| crate::descriptor::Descriptor::decode(text).ok());
            let types = &interns.types;
            let ret_safe = match descriptor
                .as_ref()
                .map(crate::descriptor::Descriptor::return_kind)
            {
                Some(crate::descriptor::ReturnKind::Nullable) => {
                    is_box_sym_safe_host_ty(
                        types,
                        call.destination.ty,
                        HostTyPosition::PlainReturn,
                        0,
                    ) || option_non_zst_payload(types, call.destination.ty).is_some_and(|payload| {
                        payload.is_none_or(|inner| {
                            is_box_sym_safe_host_ty(types, inner, HostTyPosition::PlainReturn, 1)
                        })
                    })
                }
                Some(crate::descriptor::ReturnKind::Fallible) => {
                    is_box_sym_safe_host_ty(
                        types,
                        call.destination.ty,
                        HostTyPosition::PlainReturn,
                        0,
                    ) || result_variant_payloads(types, interns, call.destination.ty).is_some_and(
                        |(ok_ty, err_ty)| {
                            ok_ty.is_none_or(|ok| {
                                is_box_sym_safe_host_ty(types, ok, HostTyPosition::PlainReturn, 1)
                            }) && is_pinned_host_error(types, err_ty)
                        },
                    )
                }
                Some(crate::descriptor::ReturnKind::Plain) | None => is_box_sym_safe_host_ty(
                    types,
                    call.destination.ty,
                    HostTyPosition::PlainReturn,
                    0,
                ),
            };
            if !ret_safe {
                return true;
            }
            let is_variadic = descriptor
                .as_ref()
                .is_some_and(crate::descriptor::Descriptor::is_variadic);
            let last_idx = call.arguments.len().saturating_sub(1);
            call.arguments.iter().enumerate().any(|(idx, arg)| {
                if is_variadic && idx == last_idx {
                    if let Some(elem_ty) = variadic_slice_elem_ty(types, arg.ty) {
                        return !is_box_sym_safe_host_ty(types, elem_ty, HostTyPosition::Arg, 1);
                    }
                }
                !is_box_sym_safe_host_ty(types, arg.ty, HostTyPosition::Arg, 0)
            })
        }
        _ => false,
    }
}

fn marshal_semantic_needs_box_sym_non_enum(
    semantic: BodySemantic,
    sig: &mires_object::jir::semantic::Signature,
    interns: Option<&crate::jir::Interns>,
) -> bool {
    if !matches!(
        semantic,
        BodySemantic::JsExportOut
            | BodySemantic::JsMarshalToJs
            | BodySemantic::JsMarshalFromJs
            | BodySemantic::JsCodecToJs
            | BodySemantic::JsCodecFromJs
    ) {
        return false;
    }
    let body = crate::jir::Body::Function(mires_object::jir::semantic::FnBody {
        item: mires_object::jir::semantic::ItemId {
            definition: mires_object::jir::semantic::DefinitionId {
                crate_id: 0,
                local_hash: 0,
            },
            instantiation: 0,
        },
        signature: sig.clone(),
        locals: Default::default(),
        blocks: Default::default(),
        semantic,
    });
    crate::link::partition::body_needs_box_sym_non_enum(Some(&body), interns)
}

fn is_json_marshal_owned_struct(interns: &crate::jir::Interns, ty: TypeId) -> bool {
    let Some(desc) = interns.types.get(ty) else {
        return false;
    };
    matches!(
        &desc.kind,
        TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Struct { name, fields, .. },
            ..
        } if interns.str(*name) == Some("__MiresJsonOwned") && fields.len() == 1
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EntryBoundaryKind {
    /// Direct (unwrapped) exported, root, or `test_main` function whose arguments and return cross
    /// the boundary without marshaling.
    Direct,
    /// Wrapped `#[js_export]` facade whose JS→Rust arguments are decoded under
    /// `InputStyle::ExportChecked` (`boundary_checks: true`) or `InputStyle::Export`
    /// (`boundary_checks: false`), and whose return is marshaled under `OutputStyle::Export`.
    WrappedJsExport { boundary_checks: bool },
    /// Synthesized `(bstr facade)` / `(fat-str facade)` export wrapper converting `&str` across
    /// the JS boundary while forwarding scalar / opaque-host-handle parameters and returns.
    StrFacade,
}

fn canonical_key_for_checked_export_in(interns: &crate::jir::Interns, mut ty: TypeId) -> TypeId {
    use mires_object::jir::types::{PinnedBoundary, PointerForm};

    let table = &interns.types;
    let mut seen = BTreeSet::new();
    while seen.insert(ty) {
        let Some(desc) = table.get(ty) else {
            break;
        };
        if desc.boundary_kind() != BoundaryKind::None
            || desc.boundary() == PinnedBoundary::Host
            || desc.js.crosses_transparent_union
        {
            break;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            ty = inner;
            continue;
        }
        if let Some(transparent) = desc.js.transparent {
            if !interns.export_schema(ty).is_some_and(|s| !s.is_empty()) {
                ty = transparent.ty;
                continue;
            }
        }
        if let TypeKind::Reference {
            pointee,
            mutable: false,
        } = desc.kind
        {
            if table.pointer_form(ty) == Some(PointerForm::Thin) {
                ty = pointee;
                continue;
            }
        }
        break;
    }
    ty
}

fn push_non_omitted_export_fields(
    interns: &crate::jir::Interns,
    ty: TypeId,
    v_idx: u32,
    fields: &[mires_object::jir::types::FieldDescriptor],
    worklist: &mut Vec<TypeId>,
) {
    use mires_object::jir::types::{FieldIdx, VariantIdx};

    for (f_idx, field) in fields.iter().enumerate() {
        let is_omit = interns
            .export_schema(ty)
            .and_then(|s| s.field(VariantIdx(v_idx), FieldIdx(f_idx as u32)))
            .copied()
            .unwrap_or_default()
            .is_omit();
        if !is_omit {
            worklist.push(field.ty);
        }
    }
}

fn checked_export_in_boundary_kind(
    interns: &crate::jir::Interns,
    key_ty: TypeId,
    desc: &mires_object::jir::types::TypeDescriptor,
    worklist: &mut Vec<TypeId>,
) -> Option<bool> {
    use mires_object::jir::types::{AdtKind, AllocatorIdentity, FieldIdx};

    let table = &interns.types;
    let non_custom_vec_elem = |vec_ty: TypeId| -> Option<TypeId> {
        let vdesc = table.get(vec_ty)?;
        if vdesc.boundary_kind() != BoundaryKind::Vec
            || vdesc.allocator() == AllocatorIdentity::Custom
        {
            return None;
        }
        let TypeKind::Adt { args, .. } = &vdesc.kind else {
            return None;
        };
        args.first().copied()
    };
    let struct_args = |expected: usize| -> Option<&[TypeId]> {
        let TypeKind::Adt {
            args,
            kind: AdtKind::Struct { .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        (args.len() == expected).then_some(args.as_slice())
    };

    match desc.boundary_kind() {
        BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries => {
            let Some(args) = struct_args(2) else {
                return Some(false);
            };
            let Some(transparent) = desc.js.transparent else {
                return Some(false);
            };
            let Some(pair_ty) = non_custom_vec_elem(transparent.ty) else {
                return Some(false);
            };
            worklist.push(pair_ty);
            worklist.push(args[0]);
            worklist.push(args[1]);
            Some(true)
        }
        BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries => {
            if struct_args(1).is_none() {
                return Some(false);
            }
            let Some(transparent) = desc.js.transparent else {
                return Some(false);
            };
            let Some(elem) = non_custom_vec_elem(transparent.ty) else {
                return Some(false);
            };
            worklist.push(elem);
            Some(true)
        }
        BoundaryKind::HostHashMap => {
            let Some(args) = struct_args(2) else {
                return Some(false);
            };
            worklist.push(args[0]);
            worklist.push(args[1]);
            Some(true)
        }
        BoundaryKind::HostHashSet => {
            let Some(args) = struct_args(1) else {
                return Some(false);
            };
            worklist.push(args[0]);
            Some(true)
        }
        BoundaryKind::String => Some(true),
        BoundaryKind::Vec => {
            let Some(elem) = non_custom_vec_elem(key_ty) else {
                return Some(false);
            };
            worklist.push(elem);
            Some(true)
        }
        BoundaryKind::Box => {
            if desc.allocator() == AllocatorIdentity::Custom {
                return Some(false);
            }
            let TypeKind::Adt { args, .. } = &desc.kind else {
                return Some(false);
            };
            let Some(&inner_ty) = args.first() else {
                return Some(false);
            };
            if !table.get(inner_ty).is_some_and(|d| d.layout.is_sized()) {
                return Some(false);
            }
            worklist.push(inner_ty);
            Some(true)
        }
        BoundaryKind::Option => {
            let peeled = table.peeled(key_ty);
            let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &desc.kind
            else {
                return Some(false);
            };
            if variants.len() != 2 || table.enum_repr(peeled).is_none() {
                return Some(false);
            }
            let mut saw_none = false;
            let mut saw_some = false;
            let mut some_ty = None;
            for variant in variants {
                match interns.str(variant.name) {
                    Some("None") if variant.fields.is_empty() => saw_none = true,
                    Some("Some") if variant.fields.is_empty() => saw_some = true,
                    Some("Some") if variant.fields.len() == 1 => {
                        saw_some = true;
                        some_ty = Some(variant.fields[FieldIdx(0)].ty);
                    }
                    _ => return Some(false),
                }
            }
            if !saw_none || !saw_some {
                return Some(false);
            }
            if let Some(inner) = some_ty {
                worklist.push(inner);
            }
            Some(true)
        }
        BoundaryKind::HostAny
        | BoundaryKind::JsString
        | BoundaryKind::JsObject
        | BoundaryKind::JsArray
        | BoundaryKind::JsUint8Array
        | BoundaryKind::JsFn
        | BoundaryKind::Promise
        | BoundaryKind::TypedPromise
        | BoundaryKind::Opaque
        | BoundaryKind::DisposableCallback
        | BoundaryKind::JsCallback => Some(!desc.js.is_indirect),
        BoundaryKind::StdHashMap
        | BoundaryKind::StdHashSet
        | BoundaryKind::HostBox
        | BoundaryKind::BTreeMap
        | BoundaryKind::BTreeSet => Some(false),
        BoundaryKind::None | BoundaryKind::Result => None,
    }
}

fn check_checked_export_in_enum(
    interns: &crate::jir::Interns,
    key_ty: TypeId,
    desc: &mires_object::jir::types::TypeDescriptor,
    variants: &[mires_object::jir::types::VariantDescriptor],
    worklist: &mut Vec<TypeId>,
) -> bool {
    use mires_object::jir::types::{EnumRepr, SpecializedEnumRepr, WireEnumRepr};

    let Some(repr) = interns.types.enum_repr(key_ty) else {
        return false;
    };
    match repr {
        EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }) => true,
        EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { .. }
            | SpecializedEnumRepr::SentinelNiche { .. }
            | SpecializedEnumRepr::ZeroNicheU32 { .. },
        ) => {
            let has_schema_or_tag = interns.export_schema(key_ty).is_some_and(|s| !s.is_empty())
                || desc
                    .tag_key()
                    .and_then(|id| interns.str(id))
                    .is_some_and(|tag| !tag.is_empty());
            if has_schema_or_tag {
                if variants.is_empty() {
                    return false;
                }
                for (v_idx, variant) in variants.iter().enumerate() {
                    push_non_omitted_export_fields(
                        interns,
                        key_ty,
                        v_idx as u32,
                        variant.fields.as_slice(),
                        worklist,
                    );
                }
            } else {
                let Some((_, some_variant, some_field)) = repr.niche_variants() else {
                    return false;
                };
                let Some(payload) = variants
                    .get(some_variant.as_usize())
                    .and_then(|v| v.fields.get(some_field))
                    .map(|f| f.ty)
                else {
                    return false;
                };
                worklist.push(payload);
            }
            true
        }
        EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
        | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }) => {
            if variants.is_empty() {
                return false;
            }
            // Under `InputStyle::ExportChecked`, `enum_tagged_decode_js_to_rust` validates every
            // variant and constructs a fresh enum object (throwing `TypeError` on unknown tags).
            for (v_idx, variant) in variants.iter().enumerate() {
                push_non_omitted_export_fields(
                    interns,
                    key_ty,
                    v_idx as u32,
                    variant.fields.as_slice(),
                    worklist,
                );
            }
            true
        }
        EnumRepr::Wire(WireEnumRepr::State)
        | EnumRepr::Specialized(
            SpecializedEnumRepr::ErrBox { .. }
            | SpecializedEnumRepr::TypeofUnion(_)
            | SpecializedEnumRepr::TaggedInt(_),
        ) => false,
    }
}

/// Iterative worklist proof that decoding `root_ty` under `InputStyle::ExportChecked`
/// (`opts.boundary_checks() && !semantic.is_js_export_unchecked()`) never retains an external JS
/// object, array, or `TypedArray` by identity in Rust storage.
///
/// Unlike unchecked `InputStyle::Export`, `ExportChecked` validates and allocates fresh JS→Rust
/// containers for tuples, fixed-length arrays, non-empty structs, and tagged enums. Zero-copy
/// `&[T]` inputs, fieldless non-ZST structs, `HostBox`, `BTree*`/`StdHash*`, and unsupported enum
/// representations still fail closed.
fn is_box_sym_safe_checked_export_arg(interns: &crate::jir::Interns, root_ty: TypeId) -> bool {
    use mires_object::jir::types::{AdtKind, PinnedBoundary, PointerForm};

    let table = &interns.types;
    let trace_fail = |reason: &str, ty: TypeId| {
        if box_sym_debug_enabled() {
            box_sym_trace(
                "unsafe_checked_export_arg",
                format_args!("{reason} ty={}", describe_ty_for_box_sym_debug(interns, ty)),
            );
        }
    };
    let mut visited = BTreeSet::new();
    let mut worklist = vec![root_ty];

    while let Some(ty) = worklist.pop() {
        if table.is_zst(ty) {
            continue;
        }
        let key_ty = canonical_key_for_checked_export_in(interns, ty);
        if table.is_zst(key_ty) || !visited.insert(key_ty) {
            continue;
        }
        let Some(desc) = table.get(key_ty) else {
            trace_fail("missing_desc", key_ty);
            return false;
        };

        if let Some(handled) = checked_export_in_boundary_kind(interns, key_ty, desc, &mut worklist)
        {
            if !handled {
                trace_fail("unsafe_boundary_kind", key_ty);
                return false;
            }
            continue;
        }

        if desc.js.crosses_transparent_union {
            trace_fail("crosses_transparent_union", key_ty);
            return false;
        }
        if desc.boundary() == PinnedBoundary::Host {
            if is_opaque_host_handle(table, key_ty) {
                continue;
            }
            trace_fail("pinned_host", key_ty);
            return false;
        }

        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Never => {}
            TypeKind::Reference { mutable: false, .. } => {
                // `&str` decodes to a fresh string/byte buffer; `&[T]` (`PointerForm::FatSlice`)
                // remains zero-copy over caller `TypedArray`/arrays even under `ExportChecked`.
                if table.pointer_form(key_ty) != Some(PointerForm::Str) {
                    trace_fail("unsafe_ref", key_ty);
                    return false;
                }
            }
            TypeKind::Tuple(elems) => {
                if elems.is_empty() {
                    trace_fail("empty_tuple", key_ty);
                    return false;
                }
                worklist.extend(elems.iter().copied());
            }
            TypeKind::Array { element, length } => {
                if *length != 0 && !table.is_zst(*element) {
                    worklist.push(*element);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                // Non-ZST fieldless struct returns `expr` unchanged under `ExportChecked`.
                if fields.is_empty() {
                    trace_fail("identity_empty_struct", key_ty);
                    return false;
                }
                push_non_omitted_export_fields(
                    interns,
                    key_ty,
                    0,
                    fields.as_slice(),
                    &mut worklist,
                );
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if !check_checked_export_in_enum(
                    interns,
                    key_ty,
                    desc,
                    variants.as_slice(),
                    &mut worklist,
                ) {
                    trace_fail("unsafe_enum", key_ty);
                    return false;
                }
            }
            _ => {
                trace_fail("unsupported_kind", key_ty);
                return false;
            }
        }
    }

    true
}

/// Whether `arg_ty` crossing an external `#[js_export]` wrapper parameter is guaranteed to be a
/// primitive, opaque host handle, or freshly decoded Rust value (never an external JS object or
/// zero-copy `TypedArray`/slice retained by identity in Rust storage).
fn is_box_sym_safe_wrapped_export_arg(
    interns: &crate::jir::Interns,
    arg_ty: TypeId,
    boundary_checks: bool,
) -> bool {
    if is_json_marshal_owned_struct(interns, arg_ty) {
        return false;
    }
    if boundary_checks {
        return is_box_sym_safe_checked_export_arg(interns, arg_ty);
    }
    let sig = mires_object::jir::semantic::Signature {
        arguments: vec![arg_ty],
        result: arg_ty,
        abi: mires_object::jir::semantic::AbiSignature::default(),
    };
    !marshal_semantic_needs_box_sym_non_enum(BodySemantic::JsMarshalFromJs, &sig, Some(interns))
}

/// Whether `ret_ty` crossing an external `#[js_export]` wrapper return is guaranteed to be a
/// primitive, opaque host handle, unwrapped `Result<safe, safe>`, or freshly marshaled JS value
/// (never an internal Rust aggregate returned by identity).
fn is_box_sym_safe_wrapped_export_return(interns: &crate::jir::Interns, ret_ty: TypeId) -> bool {
    if is_box_sym_safe_scalar(&interns.types, ret_ty)
        || is_opaque_host_handle(&interns.types, ret_ty)
    {
        return true;
    }
    let sig = mires_object::jir::semantic::Signature {
        arguments: vec![ret_ty],
        result: ret_ty,
        abi: mires_object::jir::semantic::AbiSignature::default(),
    };
    !marshal_semantic_needs_box_sym_non_enum(BodySemantic::JsExportOut, &sig, Some(interns))
}

/// Selects [`BoxSymMode::FastDirect`] iff the unit is an optimized single-unit bundle whose
/// externally visible entry points and marshal/host crossings cannot pass or return any Rust
/// aggregate/reference/zero-copy slice by identity. Falls back conservatively to
/// [`BoxSymMode::NonEnumerable`] whenever any uncertainty exists.
#[cfg(test)]
pub(in super::super) fn select_box_sym_mode(
    opts: &Opts,
    total_units: usize,
    items: &[&LinkItem],
    has_extra_exports: bool,
    test_main: Option<&str>,
) -> BoxSymMode {
    select_box_sym_mode_with_prescan(
        opts,
        total_units,
        items,
        has_extra_exports,
        test_main,
        super::super::BoxSymPrescan::NotScanned,
    )
}

fn resolve_entry_boundary<'a>(
    opts: &Opts,
    items: &[&'a LinkItem],
    item: &'a LinkItem,
    by_name: &mut Option<BTreeMap<&'a str, &'a LinkItem>>,
) -> Option<(
    &'a mires_object::jir::semantic::Signature,
    &'a crate::jir::Interns,
    EntryBoundaryKind,
)> {
    if let (Some(fn_sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) {
        return Some((fn_sig, interns, EntryBoundaryKind::Direct));
    }
    if item.debug_path.ends_with("(js_export wrapper)") {
        let lookup = by_name.get_or_insert_with(|| {
            items
                .iter()
                .map(|cand| (cand.name.as_str(), *cand))
                .collect()
        });
        let prefix = format!("{}$rs", item.name.as_str());
        let mut inner_matches = item
            .refs
            .iter()
            .filter(|r| {
                r.as_str()
                    .strip_prefix(&prefix)
                    .is_some_and(|rest| rest.is_empty() || rest.bytes().all(|b| b.is_ascii_digit()))
            })
            .filter_map(|r| lookup.get(r.as_str()).copied());
        let Some(inner) = inner_matches.next() else {
            box_sym_trace("missing_js_export_inner", item.name.as_str());
            return None;
        };
        if inner_matches.next().is_some() {
            box_sym_trace("ambiguous_js_export_inner", item.name.as_str());
            return None;
        }
        let (Some(inner_semantic), Some(inner_sig), Some(interns)) = (
            inner.jir.semantic(),
            inner.jir.fn_signature(),
            inner.jir.interns(),
        ) else {
            box_sym_trace("missing_js_export_inner_jir", inner.name.as_str());
            return None;
        };
        if !inner_semantic.is_js_export() {
            box_sym_trace("non_js_export_inner_semantic", inner.name.as_str());
            return None;
        }
        let boundary_checks = opts.boundary_checks() && !inner_semantic.is_js_export_unchecked();
        return Some((
            inner_sig,
            interns,
            EntryBoundaryKind::WrappedJsExport { boundary_checks },
        ));
    }
    if item.debug_path.ends_with("(bstr facade)") || item.debug_path.ends_with("(fat-str facade)") {
        let lookup = by_name.get_or_insert_with(|| {
            items
                .iter()
                .map(|cand| (cand.name.as_str(), *cand))
                .collect()
        });
        let prefix = format!("{}$", item.name.as_str());
        let mut inner_matches = item
            .refs
            .iter()
            .filter(|r| {
                r.as_str()
                    .strip_prefix(&prefix)
                    .is_some_and(|suffix| matches!(suffix, "bstr" | "fstr" | "hstr"))
            })
            .filter_map(|r| lookup.get(r.as_str()).copied())
            .filter(|cand| cand.kind == ItemKind::Fn);
        let Some(inner) = inner_matches.next() else {
            box_sym_trace("missing_str_facade_inner", item.name.as_str());
            return None;
        };
        if inner_matches.next().is_some() {
            box_sym_trace("ambiguous_str_facade_inner", item.name.as_str());
            return None;
        }
        let (Some(inner_sig), Some(interns)) = (inner.jir.fn_signature(), inner.jir.interns())
        else {
            box_sym_trace("missing_str_facade_inner_jir", inner.name.as_str());
            return None;
        };
        return Some((inner_sig, interns, EntryBoundaryKind::StrFacade));
    }
    box_sym_trace(
        "entry_without_jir",
        format_args!("{} ({})", item.name.as_str(), item.debug_path),
    );
    None
}

fn ty_may_carry_host_object(interns: &crate::jir::Interns, root_ty: TypeId) -> bool {
    use mires_object::jir::types::{AdtKind, BoundaryKind, PinnedBoundary};

    let table = &interns.types;
    let mut visited = BTreeSet::new();
    let mut worklist = vec![root_ty];
    while let Some(ty) = worklist.pop() {
        if table.is_zst(ty) || !visited.insert(ty) {
            continue;
        }
        let Some(desc) = table.get(ty) else {
            return true;
        };
        if desc.boundary() == PinnedBoundary::Host {
            return true;
        }
        match desc.boundary_kind() {
            BoundaryKind::HostAny
            | BoundaryKind::JsString
            | BoundaryKind::JsObject
            | BoundaryKind::JsArray
            | BoundaryKind::JsUint8Array
            | BoundaryKind::JsFn
            | BoundaryKind::Promise
            | BoundaryKind::TypedPromise
            | BoundaryKind::Opaque
            | BoundaryKind::DisposableCallback
            | BoundaryKind::JsCallback
            | BoundaryKind::HostBox
            | BoundaryKind::HostHashMap
            | BoundaryKind::HostHashSet
            | BoundaryKind::JsMapEntries
            | BoundaryKind::JsBTreeMapEntries
            | BoundaryKind::JsSetEntries
            | BoundaryKind::JsBTreeSetEntries => return true,
            BoundaryKind::None
            | BoundaryKind::String
            | BoundaryKind::Vec
            | BoundaryKind::Option
            | BoundaryKind::Result
            | BoundaryKind::Box
            | BoundaryKind::StdHashMap
            | BoundaryKind::BTreeMap
            | BoundaryKind::StdHashSet
            | BoundaryKind::BTreeSet => {}
        }
        if let Some(transparent) = desc.js.transparent {
            worklist.push(transparent.ty);
        }
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. } => {}
            TypeKind::Opaque | TypeKind::Foreign(_) => return true,
            TypeKind::Pattern(inner)
            | TypeKind::Slice(inner)
            | TypeKind::Reference { pointee: inner, .. }
            | TypeKind::RawPointer { pointee: inner, .. } => {
                worklist.push(*inner);
            }
            TypeKind::Tuple(elems) => {
                worklist.extend(elems.iter().copied());
            }
            TypeKind::Array { element, length } => {
                if *length != 0 {
                    worklist.push(*element);
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                worklist.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                worklist.extend(coro.upvars.iter().copied());
                for saved in &coro.saved_locals {
                    worklist.push(saved.ty);
                }
            }
            TypeKind::Adt { args, kind, .. } => {
                worklist.extend(args.iter().copied());
                match kind {
                    AdtKind::Opaque => return true,
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for field in fields {
                            worklist.push(field.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for variant in variants {
                            for field in &variant.fields {
                                worklist.push(field.ty);
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

fn evicted_fn_may_introduce_host_proxy(
    summary: &crate::jir::ItemSummary,
    header: &crate::item::FnBodyHeader,
    interns: Option<&crate::jir::Interns>,
) -> bool {
    use crate::jir::summary::{ItemClass, ThinFlags};

    if header.has_host_block_or_extern || !header.boundary_host_helpers.is_empty() {
        return true;
    }
    // `FnBodyHeader::has_host_block_or_extern` only records host calls that may expose `_box_sym`,
    // which permits scalar-only `HostPayload::Block`/`Extern`. Fail closed whenever the summary
    // flags a host block/extern/boundary (`ThinFlags::HAS_HOST_BLOCK` / `HAS_HOST_OR_ZOMBIE`), or
    // lacks a thin summary while carrying `ItemClass::HOST`.
    let summary_may_have_host_block_or_extern = match summary.thin() {
        Some(thin) => {
            thin.flags.contains(ThinFlags::HAS_HOST_BLOCK)
                || thin.flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE)
        }
        None => summary.class().contains(ItemClass::HOST),
    };
    if summary_may_have_host_block_or_extern {
        return true;
    }
    if header.boundary_call_tys.is_empty() {
        return false;
    }
    let Some(interns) = interns else {
        return true;
    };
    header
        .boundary_call_tys
        .iter()
        .any(|&ty| ty_may_carry_host_object(interns, ty))
}

fn decoded_body_may_introduce_host_proxy(
    body: &crate::jir::Body,
    interns: Option<&crate::jir::Interns>,
) -> bool {
    let Some(fn_body) = body.as_fn() else {
        return false;
    };
    for block in &fn_body.blocks {
        let mires_object::jir::semantic::Terminator::Call(call) = &block.terminator else {
            continue;
        };
        let is_host_or_foreign = matches!(call.semantic, CallSemantic::Host(_))
            || matches!(
                call.callee,
                mires_object::jir::semantic::Callee::Foreign { .. }
            );
        if !is_host_or_foreign {
            continue;
        }
        let Some(interns) = interns else {
            return true;
        };
        if is_js_getrandom_bytes_call(interns, call) {
            continue;
        }
        if matches!(
            call.semantic,
            CallSemantic::Host(HostPayload::Block(_) | HostPayload::Extern(_))
        ) {
            return true;
        }
        if ty_may_carry_host_object(interns, call.destination.ty)
            || call
                .arguments
                .iter()
                .any(|arg| ty_may_carry_host_object(interns, arg.ty))
        {
            return true;
        }
    }
    false
}

/// ThinLTO-aware counterpart to `select_box_sym_mode`, evaluated during `LoweredProgram::finalize`
/// before `LinkItem -> EmittedItem` drops JIR bodies and type tables.
///
/// When `prescan` is [`super::super::BoxSymPrescan::NeedsNonEnumerable`], fails closed to
/// [`BoxSymMode::NonEnumerable`]. When [`super::super::BoxSymPrescan::BodiesSafe`], skips per-item
/// JIR body scanning (already aggregated across cache-hit and cache-miss partitions) while still
/// checking non-shim `Import` items and verifying every exported, root, or `test_main` entry
/// point's boundary signature (failing closed if any entry lacks `fn_signature` or `interns`).
#[cfg(test)]
pub(in super::super) fn select_box_sym_mode_with_prescan(
    opts: &Opts,
    total_units: usize,
    items: &[&LinkItem],
    has_extra_exports: bool,
    test_main: Option<&str>,
    prescan: super::super::BoxSymPrescan,
) -> BoxSymMode {
    select_local_runtime_specialization_with_prescan(
        opts,
        total_units,
        items,
        has_extra_exports,
        test_main,
        prescan,
    )
    .box_sym_mode
}

/// Selects both [`BoxSymMode`] and `elide_box_child_proxy_guard` in a single pass over live
/// [`LinkItem`]s before `LoweredProgram::finalize` drops JIR payloads.
pub(in super::super) fn select_local_runtime_specialization_with_prescan(
    opts: &Opts,
    total_units: usize,
    items: &[&LinkItem],
    has_extra_exports: bool,
    test_main: Option<&str>,
    prescan: super::super::BoxSymPrescan,
) -> LocalRuntimeSpecialization {
    if !opts.is_optimized()
        || total_units != 1
        || has_extra_exports
        || prescan == super::super::BoxSymPrescan::NeedsNonEnumerable
    {
        box_sym_trace(
            "preconditions",
            format_args!(
                "opt={} units={} extra_exports={} prescan={prescan:?}",
                opts.is_optimized(),
                total_units,
                has_extra_exports
            ),
        );
        return LocalRuntimeSpecialization::CONSERVATIVE;
    }
    let skip_body_scan = matches!(
        prescan,
        super::super::BoxSymPrescan::BodiesSafe | super::super::BoxSymPrescan::BodiesAndProxySafe
    );
    let prescan_proves_no_host_proxy = prescan == super::super::BoxSymPrescan::BodiesAndProxySafe;
    let mut by_name: Option<BTreeMap<&str, &LinkItem>> = None;
    let mut saw_verified_entry = false;
    let mut no_host_proxy = true;
    for &item in items {
        if item.kind == ItemKind::Import && item.name.as_str() != SHIM_NAMESPACE {
            no_host_proxy = false;
            if !matches!(
                item.synthesized,
                Some(mires_object::item::SynthesizedItem::ExternImport { .. })
            ) {
                box_sym_trace("non_shim_import", item.name.as_str());
                return LocalRuntimeSpecialization::CONSERVATIVE;
            }
        }
        if item.kind == ItemKind::Fn {
            match &item.jir {
                crate::item::LinkJir::Decoded { body, .. } => {
                    let interns = item.jir.interns();
                    if no_host_proxy && decoded_body_may_introduce_host_proxy(body, interns) {
                        no_host_proxy = false;
                    }
                    if !skip_body_scan
                        && crate::link::partition::body_needs_box_sym_non_enum(Some(body), interns)
                    {
                        box_sym_trace("body_needs_box_sym_non_enum", item.name.as_str());
                        return LocalRuntimeSpecialization::CONSERVATIVE;
                    }
                }
                crate::item::LinkJir::EvictedFn {
                    summary, header, ..
                } => {
                    let interns = item.jir.interns();
                    if no_host_proxy
                        && evicted_fn_may_introduce_host_proxy(summary, header, interns)
                    {
                        no_host_proxy = false;
                    }
                    if !skip_body_scan {
                        let marshal_bad = marshal_semantic_needs_box_sym_non_enum(
                            header.semantic,
                            &header.signature,
                            interns,
                        );
                        if header.has_host_block_or_extern || marshal_bad {
                            box_sym_trace(
                                "evicted_body_needs_non_enum",
                                format_args!(
                                    "{} has_host_or_extern={} marshal_bad={} semantic={:?}",
                                    item.name.as_str(),
                                    header.has_host_block_or_extern,
                                    marshal_bad,
                                    header.semantic,
                                ),
                            );
                            return LocalRuntimeSpecialization::CONSERVATIVE;
                        }
                    }
                }
                crate::item::LinkJir::Encoded { .. } | crate::item::LinkJir::SummaryOnly { .. } => {
                    if !skip_body_scan {
                        box_sym_trace("unscanned_non_decoded_fn", item.name.as_str());
                        return LocalRuntimeSpecialization::CONSERVATIVE;
                    }
                    if !prescan_proves_no_host_proxy {
                        no_host_proxy = false;
                    }
                }
                crate::item::LinkJir::Synthesized => {}
            }
        }
        let is_entry = item.linkage.is_exported()
            || item.linkage.is_root()
            || opts.roots().iter().any(|r| r == item.name.as_str())
            || test_main == Some(item.name.as_str());
        if !is_entry {
            continue;
        }
        if item.kind != ItemKind::Fn {
            box_sym_trace("non_fn_entry", item.name.as_str());
            return LocalRuntimeSpecialization::CONSERVATIVE;
        }
        if item.linkage.is_exported()
            && matches!(
                ExportWireName::parse(export_name_of_link(item)),
                ExportWireName::Class { .. }
            )
        {
            box_sym_trace("class_export", item.name.as_str());
            return LocalRuntimeSpecialization::CONSERVATIVE;
        }
        let Some((fn_sig, interns, entry_kind)) =
            resolve_entry_boundary(opts, items, item, &mut by_name)
        else {
            return LocalRuntimeSpecialization::CONSERVATIVE;
        };
        if fn_sig.abi.spread.is_some() {
            box_sym_trace("spread_abi_entry", item.name.as_str());
            return LocalRuntimeSpecialization::CONSERVATIVE;
        }
        let all_safe = match entry_kind {
            EntryBoundaryKind::WrappedJsExport { boundary_checks } => {
                let args_ok = fn_sig.arguments.iter().all(|&arg_ty| {
                    is_box_sym_safe_wrapped_export_arg(interns, arg_ty, boundary_checks)
                });
                let ret_ok = is_box_sym_safe_wrapped_export_return(interns, fn_sig.result);
                if !(args_ok && ret_ok) {
                    box_sym_trace(
                        "unsafe_wrapped_export",
                        format_args!(
                            "{} boundary_checks={boundary_checks} args_ok={args_ok} ret_ok={ret_ok}",
                            item.name.as_str()
                        ),
                    );
                }
                if no_host_proxy {
                    let args_no_host_proxy = if boundary_checks {
                        fn_sig
                            .arguments
                            .iter()
                            .all(|&arg_ty| !ty_may_carry_host_object(interns, arg_ty))
                    } else {
                        fn_sig
                            .arguments
                            .iter()
                            .all(|&arg_ty| is_box_sym_safe_scalar(&interns.types, arg_ty))
                    };
                    if !args_no_host_proxy {
                        no_host_proxy = false;
                    }
                }
                args_ok && ret_ok
            }
            EntryBoundaryKind::StrFacade => {
                let types = &interns.types;
                if no_host_proxy
                    && !fn_sig.arguments.iter().all(|&ty| {
                        is_box_sym_safe_scalar(types, ty) || is_shared_str_ref_ty(types, ty)
                    })
                {
                    no_host_proxy = false;
                }
                fn_sig
                    .arguments
                    .iter()
                    .copied()
                    .chain(std::iter::once(fn_sig.result))
                    .all(|ty| {
                        is_box_sym_safe_scalar(types, ty)
                            || is_opaque_host_handle(types, ty)
                            || is_shared_str_ref_ty(types, ty)
                            || is_box_sym_safe_host_ty(types, ty, HostTyPosition::PlainReturn, 0)
                    })
            }
            EntryBoundaryKind::Direct => {
                let types = &interns.types;
                if no_host_proxy
                    && !fn_sig
                        .arguments
                        .iter()
                        .all(|&ty| is_box_sym_safe_scalar(types, ty))
                {
                    no_host_proxy = false;
                }
                fn_sig
                    .arguments
                    .iter()
                    .copied()
                    .chain(std::iter::once(fn_sig.result))
                    .all(|ty| is_box_sym_safe_scalar(types, ty) || is_opaque_host_handle(types, ty))
            }
        };
        if !all_safe {
            if !matches!(entry_kind, EntryBoundaryKind::WrappedJsExport { .. })
                && box_sym_debug_enabled()
            {
                let args: Vec<String> = fn_sig
                    .arguments
                    .iter()
                    .map(|&ty| describe_ty_for_box_sym_debug(interns, ty))
                    .collect();
                let ret = describe_ty_for_box_sym_debug(interns, fn_sig.result);
                box_sym_trace(
                    "unsafe_direct_or_facade_entry",
                    format_args!(
                        "{} ({entry_kind:?}) args=[{}] ret={ret}",
                        item.name.as_str(),
                        args.join(", "),
                    ),
                );
            }
            return LocalRuntimeSpecialization::CONSERVATIVE;
        }
        saw_verified_entry = true;
    }
    if saw_verified_entry {
        LocalRuntimeSpecialization {
            box_sym_mode: BoxSymMode::FastDirect,
            elide_box_child_proxy_guard: no_host_proxy,
        }
    } else {
        box_sym_trace("no_verified_entry", "0 entries");
        LocalRuntimeSpecialization::CONSERVATIVE
    }
}

pub(super) const fn should_include_devtools_formatters(opts: &Opts) -> bool {
    matches!(opts.profile(), Some(crate::opts::Profile::Dev)) && !opts.is_optimized()
}

fn inline_members(
    dcx: &Sink,
    members: BTreeSet<String>,
    include_devtools_formatters: bool,
) -> Option<BTreeSet<String>> {
    if members.is_empty() && !include_devtools_formatters {
        return None;
    }

    let helpers = crate::plan::cost::helper_bytes();
    let (direct, external): (BTreeSet<_>, BTreeSet<_>) = members
        .into_iter()
        .partition(|member| helpers.contains_key(member));
    let has_external = !external.is_empty();
    if has_external {
        let (wbg, other): (BTreeSet<_>, BTreeSet<_>) = external
            .into_iter()
            .partition(|member| is_wasm_bindgen_symbol(member));
        emit_wasm_bindgen_error(dcx, &wbg);
        if !other.is_empty() {
            let missing: Vec<&str> = other.iter().map(String::as_str).collect();
            dcx.err(format!(
                "mires: `js-runtime=inline` cannot supply external runtime members ({}); \
                 use `js-runtime=external` or `js-runtime=none`",
                missing.join(", ")
            ));
        }
    }
    if direct.is_empty() && (!include_devtools_formatters || has_external) {
        return None;
    }

    Some(direct)
}

#[expect(
    clippy::too_many_arguments,
    reason = "inline runtime preparation threads unit options, precollected idents, prepared items, and mutable tail buffers"
)]
pub(super) fn prepare_inline_runtime(
    dcx: &Sink,
    opts: &Opts,
    local_spec: LocalRuntimeSpecialization,
    whole_program: bool,
    members: BTreeSet<String>,
    precollected_item_idents: Option<BTreeSet<String>>,
    prepared: &mut PreparedItems<'_>,
    tails: &mut InlineRuntimeTails<'_>,
) -> Option<String> {
    let include_devtools_formatters = should_include_devtools_formatters(opts);
    let direct = inline_members(dcx, members, include_devtools_formatters)?;
    let extra_tails = [
        tails.wide_bv_js.as_str(),
        tails.classes_js.as_str(),
        tails.exports_js,
        tails.test_main_js.unwrap_or(""),
    ];
    let elide_window_slots = whole_program && {
        let refs = prepared.as_refs();
        !unit_may_construct_window_slots(&refs, &extra_tails, &direct)
    };
    let elide_signed_byte_views = whole_program && {
        let refs = prepared.as_refs();
        !unit_may_use_signed_byte_views(&refs, &extra_tails, &direct)
    };
    let elide_write_bytes_agg = whole_program
        && (!direct.contains("write_bytes") || {
            let refs = prepared.as_refs();
            !unit_may_use_write_bytes_agg(&refs, &extra_tails)
        });
    let elide_write_array_indirect = whole_program
        && (!direct.contains("write_array") || {
            let refs = prepared.as_refs();
            !unit_may_use_write_array_indirect(&refs, &extra_tails)
        });
    let minify_runtime = opts.minify() != crate::opts::MinifyMode::Off;
    let bundle_options = RuntimeBundleOptions {
        minify: minify_runtime,
        box_sym_mode: local_spec.box_sym_mode,
        elide_window_slots,
        elide_signed_byte_views,
        elide_box_child_proxy_guard: whole_program && local_spec.elide_box_child_proxy_guard,
        elide_write_bytes_agg,
        elide_write_array_indirect,
        include_devtools_formatters,
    };
    if minify_runtime {
        let direct_lookup: HashSet<&str> = direct.iter().map(String::as_str).collect();
        let program_idents = {
            let refs = prepared.as_refs();
            let has_bare = items_have_bare_rt_ref(&refs, &direct_lookup)
                || extra_tails
                    .iter()
                    .any(|tail| has_bare_rt_ref(tail, &direct_lookup));
            if has_bare {
                None
            } else if let Some(mut idents) = precollected_item_idents {
                let mut extra = LookupSet::new();
                for &slice in &extra_tails {
                    collect_idents_borrowed_fast(slice, &mut extra);
                }
                for ident in extra.into_sorted_vec() {
                    if !idents.contains(ident) {
                        idents.insert(ident.to_owned());
                    }
                }
                Some(idents)
            } else {
                Some(collect_program_idents(&refs, &extra_tails))
            }
        };
        if let Some(program_idents) = program_idents {
            return match emit_inline_direct_prelude_cached(&direct, &program_idents, bundle_options)
            {
                Ok(prelude) if !prelude.source.is_empty() => {
                    let member_idents: LookupMap<&str, &str> = prelude
                        .member_idents
                        .iter()
                        .map(|(k, v)| (k.as_str(), v.as_str()))
                        .collect();
                    rewrite_rt_member_calls_prepared(prepared, &member_idents);
                    *tails.wide_bv_js =
                        rewrite_rt_member_calls_str(tails.wide_bv_js, &member_idents);
                    *tails.classes_js =
                        rewrite_rt_member_calls_str(tails.classes_js, &member_idents);
                    Some(prelude.source)
                }
                Ok(_) => None,
                Err(err) => {
                    dcx.err(format!("mires: {err}"));
                    None
                }
            };
        }
    }

    match emit_minimal_shim_cached(&direct, RuntimeFormat::InlinePrelude, bundle_options) {
        Ok(prelude) if !prelude.is_empty() => Some(prelude),
        Ok(_) => None,
        Err(err) => {
            dcx.err(format!("mires: {err}"));
            None
        }
    }
}

pub(crate) fn source_may_construct_window_slot(source: &str) -> bool {
    if !source.contains("$w") {
        return false;
    }
    let mut delims: Vec<u8> = Vec::new();
    let mut iter = crate::jslex::Lexer::new(source).filter(|tok| !tok.is_trivia());
    let mut prev1: Option<crate::jslex::Token> = None;
    let mut curr = iter.next();
    let mut next1 = iter.next();
    while let Some(tok) = curr {
        let text = tok.text(source);
        match tok.kind {
            TokenKind::String
            | TokenKind::TemplateNoSub
            | TokenKind::TemplateHead
            | TokenKind::TemplateMiddle
            | TokenKind::TemplateTail => {
                if text.contains("$w") {
                    return true;
                }
            }
            TokenKind::Punct => match text {
                "{" => delims.push(b'{'),
                "(" => delims.push(b'('),
                "[" => delims.push(b'['),
                "}" | ")" | "]" => {
                    delims.pop();
                }
                _ => {}
            },
            TokenKind::Ident if text == "$w" => {
                let prev_text = prev1.map(|p| p.text(source));
                let next_text = next1.map(|n| n.text(source));
                let is_member_write = matches!(prev_text, Some("." | "?."))
                    && next_text.is_some_and(is_mutation_punct);
                let is_obj_key = matches!(prev_text, Some("{" | ","))
                    && (next_text == Some(":")
                        || (delims.last() == Some(&b'{') && matches!(next_text, Some("," | "}"))));
                if is_member_write || is_obj_key {
                    return true;
                }
            }
            _ => {}
        }
        prev1 = Some(tok);
        curr = next1;
        next1 = iter.next();
    }
    false
}

fn unit_may_construct_window_slots(
    items: &[&EmittedItem],
    extra_slices: &[&str],
    direct: &BTreeSet<String>,
) -> bool {
    if direct.contains("pod_window_slot") {
        return true;
    }
    if extra_slices
        .iter()
        .any(|slice| source_may_construct_window_slot(slice))
    {
        return true;
    }
    let mut uncached: Vec<&EmittedItem> = Vec::new();
    for &item in items {
        if let Some(facts) = item.lex_facts.as_ref() {
            if facts.may_construct_window_slots() {
                return true;
            }
        } else {
            uncached.push(item);
        }
    }
    if uncached.is_empty() {
        return false;
    }
    let workers = crate::par::num_threads();
    if workers <= 1 || uncached.len() <= 64 {
        return uncached
            .iter()
            .any(|item| source_may_construct_window_slot(&item.js));
    }
    let chunks = byte_balanced_item_chunks(&uncached, workers);
    let found = AtomicBool::new(false);
    crate::par::map(&chunks, |chunk| {
        for &item in *chunk {
            if found.load(Ordering::Relaxed) {
                return;
            }
            if source_may_construct_window_slot(&item.js) {
                found.store(true, Ordering::Relaxed);
                return;
            }
        }
    });
    found.load(Ordering::Relaxed)
}

/// Fail-closed lexical scan over `__rt.<member>(...)` calls for `target_members`.
///
/// Returns `true` whenever bare `__rt`, computed `__rt[...]`, an escaping helper value, a spread
/// argument, an unclosed call, or any call failing `is_safe_call` is observed.
fn source_has_unsafe_rt_call(
    source: &str,
    target_members: &[&str],
    is_safe_call: impl Fn(&str, &[crate::jslex::Token], &str, &[(usize, usize)]) -> bool,
) -> bool {
    if !source.contains(SHIM_NAMESPACE) {
        return false;
    }
    // Streaming 3-token lookahead avoids allocating a full `Vec<Token>` for ~99% of items that
    // only call unrelated `__rt.*` helpers, while still failing closed on bare `__rt`,
    // `__rt[...]`, or `__rt?.foo` and falling through to exact argument parsing whenever one of
    // `target_members` is actually referenced.
    let mut found_candidate_helper = false;
    {
        let mut iter = crate::jslex::Lexer::new(source).filter(|tok| !tok.is_trivia());
        let mut curr = iter.next();
        let mut next1 = iter.next();
        let mut next2 = iter.next();
        while let Some(tok) = curr {
            if tok.kind == TokenKind::Ident && tok.text(source) == SHIM_NAMESPACE {
                if !next1.is_some_and(|t| t.kind == TokenKind::Punct && t.text(source) == ".") {
                    return true;
                }
                let Some(member_tok) = next2 else {
                    return true;
                };
                if member_tok.kind != TokenKind::Ident {
                    return true;
                }
                if target_members.contains(&member_tok.text(source)) {
                    found_candidate_helper = true;
                    break;
                }
            }
            curr = next1;
            next1 = next2;
            next2 = iter.next();
        }
    }
    if !found_candidate_helper {
        return false;
    }

    let tokens: Vec<crate::jslex::Token> = crate::jslex::Lexer::new(source)
        .filter(|tok| !tok.is_trivia())
        .collect();
    let len = tokens.len();
    for i in 0..len {
        let tok = tokens[i];
        if tok.kind != TokenKind::Ident || tok.text(source) != SHIM_NAMESPACE {
            continue;
        }
        let next_dot = tokens.get(i + 1).map(|t| (t.kind, t.text(source)));
        if !matches!(next_dot, Some((TokenKind::Punct, "."))) {
            return true;
        }
        let Some(member_tok) = tokens.get(i + 2) else {
            return true;
        };
        if member_tok.kind != TokenKind::Ident {
            return true;
        }
        let member = member_tok.text(source);
        if !target_members.contains(&member) {
            continue;
        }
        let Some(open_tok) = tokens.get(i + 3) else {
            return true;
        };
        if open_tok.kind != TokenKind::Punct || open_tok.text(source) != "(" {
            return true;
        }
        let mut depth = 1usize;
        let mut arg_ranges: Vec<(usize, usize)> = Vec::new();
        let mut arg_start = i + 4;
        let mut j = i + 4;
        let mut closed = false;
        while j < len {
            let t = tokens[j];
            let txt = t.text(source);
            if t.kind == TokenKind::Punct {
                match txt {
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => {
                        depth -= 1;
                        if depth == 0 {
                            if j > arg_start || !arg_ranges.is_empty() {
                                arg_ranges.push((arg_start, j));
                            }
                            closed = true;
                            break;
                        }
                    }
                    "," if depth == 1 => {
                        arg_ranges.push((arg_start, j));
                        arg_start = j + 1;
                    }
                    "..." if depth == 1 => return true,
                    _ => {}
                }
            }
            j += 1;
        }
        if !closed || !is_safe_call(source, &tokens, member, &arg_ranges) {
            return true;
        }
    }
    false
}

fn rt_arg_is_literal(
    source: &str,
    tokens: &[crate::jslex::Token],
    arg_ranges: &[(usize, usize)],
    idx: usize,
    kind: TokenKind,
    expected: &str,
) -> bool {
    let Some(&(s, e)) = arg_ranges.get(idx) else {
        return false;
    };
    e == s + 1 && tokens[s].kind == kind && tokens[s].text(source) == expected
}

/// Fail-closed lexical scan proving whether a closed whole-program unit can ever request a
/// signed byte view (`byte_sign`, `pod_byte_*`, `byte_slice_ref(p, truthy)`,
/// `slice_from_parts(p, len, -1 | non-{0,1})`, `thin(p, size, true | non-{false,2})`, or
/// `scale_scalar(p, size, kind, truthy)`).
pub(crate) fn source_may_use_signed_byte_views(source: &str) -> bool {
    source_has_unsafe_rt_call(
        source,
        &["byte_slice_ref", "slice_from_parts", "thin", "scale_scalar"],
        |src, tokens, member, arg_ranges| match member {
            "byte_slice_ref" => {
                arg_ranges.len() <= 1
                    || (arg_ranges.len() == 2
                        && rt_arg_is_literal(src, tokens, arg_ranges, 1, TokenKind::Ident, "false"))
            }
            "slice_from_parts" => {
                arg_ranges.len() <= 2
                    || (arg_ranges.len() == 3
                        && (rt_arg_is_literal(src, tokens, arg_ranges, 2, TokenKind::Number, "1")
                            || rt_arg_is_literal(
                                src,
                                tokens,
                                arg_ranges,
                                2,
                                TokenKind::Number,
                                "0",
                            )))
            }
            "thin" => {
                arg_ranges.len() <= 2
                    || (arg_ranges.len() == 3
                        && (rt_arg_is_literal(
                            src,
                            tokens,
                            arg_ranges,
                            2,
                            TokenKind::Ident,
                            "false",
                        ) || rt_arg_is_literal(
                            src,
                            tokens,
                            arg_ranges,
                            2,
                            TokenKind::Number,
                            "2",
                        )))
            }
            "scale_scalar" => {
                arg_ranges.len() <= 3
                    || (arg_ranges.len() == 4
                        && rt_arg_is_literal(src, tokens, arg_ranges, 3, TokenKind::Ident, "false"))
            }
            _ => false,
        },
    )
}

/// Fail-closed lexical scan proving whether a closed whole-program unit can call
/// `__rt.write_bytes` with a 4th (`zero`) argument for multi-byte/aggregate pointees.
pub(crate) fn source_may_use_write_bytes_agg(source: &str) -> bool {
    source_has_unsafe_rt_call(source, &["write_bytes"], |_src, _tokens, _member, args| {
        args.len() <= 3
    })
}

/// Fail-closed lexical scan proving whether a closed whole-program unit can call
/// `__rt.write_array` with a truthy `indirect` argument and non-`true` `plain` flag.
pub(crate) fn source_may_use_write_array_indirect(source: &str) -> bool {
    source_has_unsafe_rt_call(source, &["write_array"], |src, tokens, _member, args| {
        args.len() <= 2
            || (args.len() == 3
                && rt_arg_is_literal(src, tokens, args, 2, TokenKind::Ident, "false"))
            || (args.len() == 4
                && (rt_arg_is_literal(src, tokens, args, 2, TokenKind::Ident, "false")
                    || rt_arg_is_literal(src, tokens, args, 3, TokenKind::Ident, "true")))
    })
}

fn scan_items_parallel(
    items: &[&EmittedItem],
    extra_slices: &[&str],
    pred: impl Fn(&str) -> bool + Sync,
) -> bool {
    if extra_slices.iter().any(|slice| pred(slice)) {
        return true;
    }
    if items.is_empty() {
        return false;
    }
    let workers = crate::par::num_threads();
    if workers <= 1 || items.len() <= 64 {
        return items.iter().any(|item| pred(&item.js));
    }
    let chunks = byte_balanced_item_chunks(items, workers);
    let found = AtomicBool::new(false);
    crate::par::map(&chunks, |chunk| {
        for &item in *chunk {
            if found.load(Ordering::Relaxed) {
                return;
            }
            if pred(&item.js) {
                found.store(true, Ordering::Relaxed);
                return;
            }
        }
    });
    found.load(Ordering::Relaxed)
}

fn unit_may_use_write_bytes_agg(items: &[&EmittedItem], extra_slices: &[&str]) -> bool {
    scan_items_parallel(items, extra_slices, source_may_use_write_bytes_agg)
}

fn unit_may_use_write_array_indirect(items: &[&EmittedItem], extra_slices: &[&str]) -> bool {
    scan_items_parallel(items, extra_slices, source_may_use_write_array_indirect)
}

fn unit_may_use_signed_byte_views(
    items: &[&EmittedItem],
    extra_slices: &[&str],
    direct: &BTreeSet<String>,
) -> bool {
    if direct.contains("byte_sign")
        || direct.contains("pod_byte_view")
        || direct.contains("pod_unbyte_view")
        || direct.contains("pod_byte_array_view")
    {
        return true;
    }
    if extra_slices
        .iter()
        .any(|slice| source_may_use_signed_byte_views(slice))
    {
        return true;
    }
    let mut uncached: Vec<&EmittedItem> = Vec::new();
    for &item in items {
        if let Some(facts) = item.lex_facts.as_ref() {
            if facts.may_use_signed_byte_views() {
                return true;
            }
        } else {
            uncached.push(item);
        }
    }
    if uncached.is_empty() {
        return false;
    }
    let workers = crate::par::num_threads();
    if workers <= 1 || uncached.len() <= 64 {
        return uncached
            .iter()
            .any(|item| source_may_use_signed_byte_views(&item.js));
    }
    let chunks = byte_balanced_item_chunks(&uncached, workers);
    let found = AtomicBool::new(false);
    crate::par::map(&chunks, |chunk| {
        for &item in *chunk {
            if found.load(Ordering::Relaxed) {
                return;
            }
            if source_may_use_signed_byte_views(&item.js) {
                found.store(true, Ordering::Relaxed);
                return;
            }
        }
    });
    found.load(Ordering::Relaxed)
}

pub(super) fn items_have_bare_rt_ref(items: &[&EmittedItem], direct: &HashSet<&str>) -> bool {
    let mut uncached: Vec<&EmittedItem> = Vec::new();
    for &item in items {
        if let Some(facts) = item.lex_facts.as_ref() {
            if facts.has_bare_rt_ref(direct) {
                return true;
            }
        } else {
            uncached.push(item);
        }
    }
    if uncached.is_empty() {
        return false;
    }
    let workers = crate::par::num_threads();
    if workers <= 1 || uncached.len() <= 64 {
        return uncached
            .iter()
            .any(|item| has_bare_rt_ref(&item.js, direct));
    }
    let chunks = byte_balanced_item_chunks(&uncached, workers);
    let found = AtomicBool::new(false);
    crate::par::map(&chunks, |chunk| {
        for &item in *chunk {
            if found.load(Ordering::Relaxed) {
                return;
            }
            if has_bare_rt_ref(&item.js, direct) {
                found.store(true, Ordering::Relaxed);
                return;
            }
        }
    });
    found.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn collect_idents_borrowed<'a>(source: &'a str, out: &mut HashSet<&'a str>) {
    crate::jslex::for_each_non_trivia_token(source, |tok, text| {
        if tok.kind == TokenKind::Ident {
            out.insert(text);
        }
    });
}

fn collect_idents_borrowed_fast<'a>(source: &'a str, out: &mut LookupSet<&'a str>) {
    crate::jslex::for_each_non_trivia_token(source, |tok, text| {
        if tok.kind == TokenKind::Ident {
            out.insert(text);
        }
    });
}

pub(super) fn collect_program_idents(
    items: &[&EmittedItem],
    extra_slices: &[&str],
) -> BTreeSet<String> {
    let workers = crate::par::num_threads();
    let merged: LookupSet<&str> = if workers <= 1 || items.len() <= 32 {
        let mut borrowed = LookupSet::new();
        for item in items {
            collect_idents_borrowed_fast(&item.js, &mut borrowed);
        }
        for &slice in extra_slices {
            collect_idents_borrowed_fast(slice, &mut borrowed);
        }
        borrowed
    } else {
        let chunks = byte_balanced_item_chunks(items, workers);
        let partials: Vec<LookupSet<&str>> = crate::par::map(&chunks, |chunk| {
            let mut local = LookupSet::new();
            for &item in *chunk {
                collect_idents_borrowed_fast(&item.js, &mut local);
            }
            local
        });
        let mut merged = LookupSet::new();
        for partial in partials {
            merged.extend_from_set(partial);
        }
        for &slice in extra_slices {
            collect_idents_borrowed_fast(slice, &mut merged);
        }
        merged
    };
    merged
        .into_sorted_vec()
        .into_iter()
        .map(str::to_owned)
        .collect()
}

fn is_mutation_punct(punct: &str) -> bool {
    matches!(
        punct,
        "=" | "+="
            | "-="
            | "*="
            | "/="
            | "%="
            | "**="
            | "|="
            | "&="
            | "^="
            | "<<="
            | ">>="
            | ">>>="
            | "&&="
            | "||="
            | "??="
            | "++"
            | "--"
    )
}

fn is_prop_or_key_window(
    source: &str,
    prev: Option<crate::jslex::Token>,
    next: Option<crate::jslex::Token>,
) -> bool {
    if prev.is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "." | "?.")) {
        return true;
    }
    prev.is_some_and(|p| p.kind == TokenKind::Punct && matches!(p.text(source), "{" | ","))
        && next.is_some_and(|n| n.kind == TokenKind::Punct && n.text(source) == ":")
}

/// Returns `true` if `source` contains any lexical `__rt` identifier that cannot be safely
/// rewritten as a direct `__rt.<known_direct_member>` read (for example, bare `__rt`, `__rt[k]`,
/// `__rt?.foo`, `__rt.unknown`, `__rt.foo = ...`, `delete __rt.foo`, or multi-line `__rt\n.foo`).
pub(crate) fn has_bare_rt_ref(source: &str, direct: &HashSet<&str>) -> bool {
    if !source.contains("__rt") {
        return false;
    }
    let mut iter = crate::jslex::Lexer::new(source).filter(|tok| !tok.is_trivia());
    let mut prev3: Option<crate::jslex::Token> = None;
    let mut prev2: Option<crate::jslex::Token> = None;
    let mut prev1: Option<crate::jslex::Token> = None;
    let mut curr = iter.next();
    let mut next1 = iter.next();
    let mut next2 = iter.next();
    let mut next3 = iter.next();

    while let Some(tok) = curr {
        if tok.kind == TokenKind::Ident && tok.text(source) == "__rt" {
            if is_prop_or_key_window(source, prev1, next1) {
                // `globalThis.__rt` / `globalThis?.__rt` is scanned by `runtime_shim` as a runtime
                // reference; fall back rather than omitting `const __rt` / leaving it unrewritten.
                let is_global_this_rt = prev1.is_some_and(|p1| {
                    p1.kind == TokenKind::Punct && matches!(p1.text(source), "." | "?.")
                }) && prev2.is_some_and(|p2| {
                    p2.kind == TokenKind::Ident && p2.text(source) == "globalThis"
                }) && !is_prop_or_key_window(source, prev3, prev1);
                if is_global_this_rt {
                    return true;
                }
            } else {
                let prev_mutates = prev1.is_some_and(|p| {
                    (p.kind == TokenKind::Ident && p.text(source) == "delete")
                        || (p.kind == TokenKind::Punct && matches!(p.text(source), "++" | "--"))
                });
                if prev_mutates {
                    return true;
                }
                let (Some(dot), Some(member)) = (next1, next2) else {
                    return true;
                };
                if dot.kind != TokenKind::Punct
                    || dot.text(source) != "."
                    || member.kind != TokenKind::Ident
                    || !direct.contains(member.text(source))
                {
                    return true;
                }
                if crate::jslex::contains_line_terminator(&source[tok.start..member.end]) {
                    return true;
                }
                let next_mutates = next3.is_some_and(|n| {
                    n.kind == TokenKind::Punct && is_mutation_punct(n.text(source))
                });
                if next_mutates {
                    return true;
                }
            }
        }
        prev3 = prev2;
        prev2 = prev1;
        prev1 = Some(tok);
        curr = next1;
        next1 = next2;
        next2 = next3;
        next3 = iter.next();
    }
    false
}

#[derive(Clone, Copy)]
struct ColReplacement {
    line: u32,
    start: u32,
    end: u32,
    replacement_len: u32,
}

fn collect_rt_member_spans<'a>(
    source: &str,
    member_idents: &LookupMap<&str, &'a str>,
) -> Vec<(usize, usize, &'a str)> {
    if !source.contains("__rt") || member_idents.is_empty() {
        return Vec::new();
    }
    let mut iter = crate::jslex::Lexer::new(source).filter(|tok| !tok.is_trivia());
    let mut prev1: Option<crate::jslex::Token> = None;
    let mut curr = iter.next();
    let mut next1 = iter.next();
    let mut next2 = iter.next();
    let mut spans = Vec::new();
    while let Some(tok) = curr {
        if tok.kind == TokenKind::Ident
            && tok.text(source) == "__rt"
            && !is_prop_or_key_window(source, prev1, next1)
        {
            if let (Some(dot), Some(member)) = (next1, next2) {
                if dot.kind == TokenKind::Punct
                    && dot.text(source) == "."
                    && member.kind == TokenKind::Ident
                    && !crate::jslex::contains_line_terminator(&source[tok.start..member.end])
                {
                    if let Some(&mangled) = member_idents.get(member.text(source)) {
                        spans.push((tok.start, member.end, mangled));
                        prev1 = Some(member);
                        curr = iter.next();
                        next1 = iter.next();
                        next2 = iter.next();
                        continue;
                    }
                }
            }
        }
        prev1 = Some(tok);
        curr = next1;
        next1 = next2;
        next2 = iter.next();
    }
    spans
}

fn rewrite_rt_member_calls_prepared<'a>(
    prepared: &mut PreparedItems<'a>,
    member_idents: &LookupMap<&str, &str>,
) {
    match prepared {
        PreparedItems::Borrowed(items) => {
            let slice = *items;
            let rewrite_one = |orig: &'a EmittedItem| -> PreparedItem<'a> {
                match rewrite_rt_member_calls_from_ref(orig, member_idents) {
                    Some((js, map)) => {
                        PreparedItem::Owned(Box::new(orig.with_rewritten_rt_member_calls(js, map)))
                    }
                    None => PreparedItem::Borrowed(orig),
                }
            };
            let workers = crate::par::num_threads();
            let mixed: Vec<PreparedItem<'a>> = if slice.len() > 64 && workers > 1 {
                let chunks = byte_balanced_indexed_item_chunks(slice, workers);
                let chunk_count = chunks.len();
                let rewritten = crate::par::map(&chunks, |&(pos, chunk)| {
                    let out: Vec<PreparedItem<'a>> =
                        chunk.iter().map(|&orig| rewrite_one(orig)).collect();
                    (pos, out)
                });
                let mut ordered: Vec<Option<Vec<PreparedItem<'a>>>> =
                    (0..chunk_count).map(|_| None).collect();
                for (pos, chunk_items) in rewritten {
                    ordered[pos] = Some(chunk_items);
                }
                let mut flat = Vec::with_capacity(slice.len());
                for slot in ordered {
                    flat.extend(slot.expect("invariant: every rt-rewrite chunk completed"));
                }
                flat
            } else {
                slice.iter().map(|&orig| rewrite_one(orig)).collect()
            };
            *prepared = PreparedItems::Mixed(mixed);
        }
        PreparedItems::Owned(owned_items) => {
            if owned_items.len() > 1 && crate::par::num_threads() > 1 {
                crate::par::for_each_mut(owned_items, |item| {
                    rewrite_rt_member_calls_in_item(item, member_idents);
                });
            } else {
                for item in owned_items.iter_mut() {
                    rewrite_rt_member_calls_in_item(item, member_idents);
                }
            }
        }
        PreparedItems::Mixed(mixed_items) => {
            let rewrite_slot = |slot: &mut PreparedItem<'a>| match slot {
                PreparedItem::Borrowed(orig) => {
                    let orig = *orig;
                    if let Some((js, map)) = rewrite_rt_member_calls_from_ref(orig, member_idents) {
                        *slot = PreparedItem::Owned(Box::new(
                            orig.with_rewritten_rt_member_calls(js, map),
                        ));
                    }
                }
                PreparedItem::Owned(item) => {
                    rewrite_rt_member_calls_in_item(item, member_idents);
                }
            };
            if mixed_items.len() > 1 && crate::par::num_threads() > 1 {
                crate::par::for_each_mut(mixed_items, rewrite_slot);
            } else {
                for slot in mixed_items.iter_mut() {
                    rewrite_slot(slot);
                }
            }
        }
    }
}

fn rewrite_rt_member_calls_from_ref(
    orig: &EmittedItem,
    member_idents: &LookupMap<&str, &str>,
) -> Option<(String, ItemMap)> {
    if orig
        .lex_facts
        .as_ref()
        .is_some_and(|f| !f.uses_rt() && f.rt_members.is_empty())
    {
        return None;
    }
    let spans = collect_rt_member_spans(&orig.js, member_idents);
    if spans.is_empty() {
        return None;
    }
    let source = &orig.js;
    let mut out = String::with_capacity(source.len());
    let mut output_cursor = 0usize;
    let mut scan_cursor = 0usize;
    let mut line = 0u32;
    let mut col = 0u32;
    let track_map = !orig.map.segments.is_empty();
    let mut replacements = if track_map {
        Vec::with_capacity(spans.len())
    } else {
        Vec::new()
    };

    for (start_byte, end_byte, mangled) in spans {
        if track_map {
            advance_utf16_pos(&source[scan_cursor..start_byte], &mut line, &mut col);
            let start_col = col;
            advance_utf16_pos(&source[start_byte..end_byte], &mut line, &mut col);
            scan_cursor = end_byte;
            let replacement_len = if mangled.is_ascii() {
                mangled.len() as u32
            } else {
                mangled.encode_utf16().count() as u32
            };
            replacements.push(ColReplacement {
                line,
                start: start_col,
                end: col,
                replacement_len,
            });
        }
        out.push_str(&source[output_cursor..start_byte]);
        out.push_str(mangled);
        output_cursor = end_byte;
    }
    out.push_str(&source[output_cursor..]);

    let mut map = orig.map.clone();
    if track_map {
        let mut rep_cursor = 0usize;
        let mut prev_line = 0u32;
        for segment in &mut map.segments {
            let first = if segment.line >= prev_line {
                while rep_cursor < replacements.len()
                    && replacements[rep_cursor].line < segment.line
                {
                    rep_cursor += 1;
                }
                prev_line = segment.line;
                rep_cursor
            } else {
                let idx = replacements.partition_point(|r| r.line < segment.line);
                rep_cursor = idx;
                prev_line = segment.line;
                idx
            };
            segment.col = adjust_column_from(segment.line, segment.col, &replacements[first..]);
        }
    }
    Some((out, map))
}

fn rewrite_rt_member_calls_str(source: &str, member_idents: &LookupMap<&str, &str>) -> String {
    let spans = collect_rt_member_spans(source, member_idents);
    if spans.is_empty() {
        return source.to_owned();
    }
    let mut out = String::with_capacity(source.len());
    let mut cursor = 0usize;
    for (start, end, mangled) in spans {
        out.push_str(&source[cursor..start]);
        out.push_str(mangled);
        cursor = end;
    }
    out.push_str(&source[cursor..]);
    out
}

fn rewrite_rt_member_calls_in_item(item: &mut EmittedItem, member_idents: &LookupMap<&str, &str>) {
    if let Some((js, map)) = rewrite_rt_member_calls_from_ref(item, member_idents) {
        item.js = js;
        item.map = map;
        item.lex_facts = item
            .lex_facts
            .as_ref()
            .map(EmittedItem::lex_facts_after_rt_member_rewrite);
    }
}

fn advance_utf16_pos(text: &str, line: &mut u32, col: &mut u32) {
    if text.is_ascii() {
        let bytes = text.as_bytes();
        if let Some(last_nl) = bytes.iter().rposition(|&b| b == b'\n') {
            *line += crate::sourcemap::count_newlines(text);
            *col = (bytes.len() - last_nl - 1) as u32;
        } else {
            *col += bytes.len() as u32;
        }
        return;
    }
    for ch in text.chars() {
        if ch == '\n' {
            *line += 1;
            *col = 0;
        } else {
            *col += ch.len_utf16() as u32;
        }
    }
}

fn adjust_column_from(line: u32, original: u32, replacements: &[ColReplacement]) -> u32 {
    let mut delta = 0i64;
    for replacement in replacements {
        if replacement.line != line {
            break;
        }
        let start = i64::from(replacement.start);
        let end = i64::from(replacement.end);
        let replacement_len = i64::from(replacement.replacement_len);
        let orig = i64::from(original);
        if orig < start {
            break;
        }
        if orig >= end {
            delta += replacement_len - (end - start);
            continue;
        }
        let within = (orig - start).min(replacement_len);
        return u32::try_from(start + delta + within)
            .expect("a generated column stays nonnegative");
    }
    u32::try_from(i64::from(original) + delta).expect("a generated column stays nonnegative")
}

/// The `import * as __rt from "..."` an ES module program calls the runtime shim through.
///
/// Synthesized here rather than by codegen, because it belongs to the program and not to any one
/// item: an item's own JavaScript is byte for byte the same in both module modes, which is what
/// keeps `js-modules` out of the options every object in a program must agree on.
///
/// It is deliberately not a root. `refs` already reports `__rt` for every `__rt.foo(...)` call in
/// the program — [`crate::jsast::visit_idents`] walks the object of a member expression — so the
/// reachability pass keeps this item exactly when something uses the shim, and drops it when
/// nothing does.
pub(in super::super) fn shim_import(opts: &Opts, shim_module: &str) -> LinkItem {
    let source = shim_module.to_owned();
    let decl = jsast::import_namespace(SHIM_NAMESPACE, source.clone());
    let style = match opts.minify().is_enabled() {
        true => jsast::Style::compact(),
        false => jsast::Style::Readable,
    };
    let name = JsName::new(SHIM_NAMESPACE.to_owned());
    LinkItem {
        name: name.clone(),
        kind: ItemKind::Import,
        js: jsast::program_to_string_styled_for_target(
            std::slice::from_ref(&decl),
            style,
            opts.ecma_target(),
        ),
        refs: Default::default(),
        zombies: Vec::new(),
        linkage: Linkage::fixed(name),
        debug_path: source,
        crate_name: "generated".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

#[cfg(test)]
mod box_sym_import_tests {
    use super::*;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::SynthesizedItem;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, HostPayload, ItemId,
        Signature,
    };
    use mires_object::jir::types::{
        AdtKind, IntWidth, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary, StructBoundaryKind,
        StructMeta, TypeDescriptor, TypeId, TypeKind,
    };

    #[test]
    fn extern_import_with_opaque_host_handles_allows_fast_direct_and_agg_fails_closed() {
        let mut interns = Interns::new();
        let t_u32 = TypeId(1);
        let t_host_any = TypeId(2);
        let t_js_obj = TypeId(3);
        let t_agg = TypeId(4);
        let t_ref_agg = TypeId(5);
        let t_ref_js_obj = TypeId(6);
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let host_name = interns.intern_str("HostAny");
        let obj_name = interns.intern_str("JsObject");
        let agg_name = interns.intern_str("RustAgg");

        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_u32),
        });
        for (tid, local_hash, name, boundary_kind, is_indirect) in [
            (t_host_any, 1, host_name, StructBoundaryKind::HostAny, false),
            (t_js_obj, 2, obj_name, StructBoundaryKind::JsObject, false),
            (t_agg, 3, agg_name, StructBoundaryKind::None, true),
        ] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    is_indirect,
                    ..JsFacts::plain(tid)
                },
            });
        }
        for (tid, pointee) in [(t_ref_agg, t_agg), (t_ref_js_obj, t_js_obj)] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Reference {
                    pointee,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts::plain(tid),
            });
        }

        let ext_sym = interns.intern_str("react_createElement");
        let mk_extern_call = |arg_ty: TypeId, ret_ty: TypeId| mires_object::jir::semantic::Call {
            callee: mires_object::jir::semantic::Callee::Runtime {
                member: ext_sym,
                sysroot: false,
            },
            arguments: vec![mires_object::jir::semantic::Operand {
                kind: mires_object::jir::semantic::OperandKind::Copy(
                    mires_object::jir::semantic::Place {
                        local: mires_object::jir::semantic::LocalId(1),
                        projection: Vec::new(),
                        ty: arg_ty,
                    },
                ),
                ty: arg_ty,
            }],
            destination: mires_object::jir::semantic::Place {
                local: mires_object::jir::semantic::LocalId(0),
                projection: Vec::new(),
                ty: ret_ty,
            },
            target: None,
            unwind: mires_object::jir::semantic::Unwind::Continue,
            semantic: CallSemantic::Host(HostPayload::Extern(mires_object::jir::interns::BytesId(
                0,
            ))),
            track_caller: mires_object::jir::origin::CallerLocation::None,
        };

        // Opaque host handle (&JsObject -> HostAny) does not expose `_box_sym`.
        assert!(!host_call_may_expose_box_sym(
            Some(&interns),
            &mk_extern_call(t_ref_js_obj, t_host_any)
        ));
        // Unmarshaled Rust aggregate (&RustAgg -> HostAny) MUST fail closed.
        assert!(host_call_may_expose_box_sym(
            Some(&interns),
            &mk_extern_call(t_ref_agg, t_host_any)
        ));

        let interns_arc = std::sync::Arc::new(interns);
        let mk_entry = |arg_ty: TypeId, ret_ty: TypeId| {
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 99,
                    },
                    instantiation: 0,
                },
                signature: Signature {
                    arguments: vec![arg_ty],
                    result: ret_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let mut item = LinkItem {
                name: JsName::new("App".to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::exported(JsName::new("App".to_owned())),
                debug_path: String::new(),
                crate_name: "app".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: crate::item::LinkJir::Synthesized,
            };
            item.jir = crate::item::LinkJir::from_decoded(
                crate::jir::ItemSummary::synthetic_available(JsName::new("App".to_owned()), None),
                body,
                crate::jir::OriginTable::empty(agg_name),
                std::sync::Arc::clone(&interns_arc),
            );
            item
        };
        let react_import = LinkItem {
            name: JsName::new("react_ext".to_owned()),
            kind: ItemKind::Import,
            js: "import { createElement as react_ext } from \"react\";".to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::fixed(JsName::new("react_ext".to_owned())),
            debug_path: "react".to_owned(),
            crate_name: "generated".to_owned(),
            synthesized: Some(SynthesizedItem::ExternImport {
                exported_name: "createElement".to_owned(),
                module: "react".to_owned(),
            }),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let raw_import = LinkItem {
            synthesized: None,
            ..react_import.clone()
        };

        let opts = Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
        let ok_entry = mk_entry(t_js_obj, t_host_any);
        let bad_entry = mk_entry(t_agg, t_u32);

        assert_eq!(
            select_box_sym_mode_with_prescan(
                &opts,
                1,
                &[&ok_entry, &react_import],
                false,
                None,
                crate::link::BoxSymPrescan::BodiesSafe,
            ),
            BoxSymMode::FastDirect,
            "typed ExternImport + opaque host handle entry must allow FastDirect"
        );
        assert_eq!(
            select_box_sym_mode_with_prescan(
                &opts,
                1,
                &[&bad_entry, &react_import],
                false,
                None,
                crate::link::BoxSymPrescan::BodiesSafe,
            ),
            BoxSymMode::NonEnumerable,
            "Rust aggregate entry with ExternImport must fail closed to NonEnumerable"
        );
        assert_eq!(
            select_box_sym_mode_with_prescan(
                &opts,
                1,
                &[&ok_entry, &raw_import],
                false,
                None,
                crate::link::BoxSymPrescan::BodiesSafe,
            ),
            BoxSymMode::NonEnumerable,
            "unsynthesized opaque JS import must stay fail-closed to NonEnumerable"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers pinned host handles, Option<()>, StrFacade, and wrapper prefix disambiguation in one unit test"
    )]
    fn direct_pinned_host_handle_and_wrapper_prefix_disambiguation_allow_fast_direct() {
        let mut interns = Interns::new();
        let t_u32 = TypeId(1);
        let t_pinned_handle = TypeId(2);
        let t_host_box = TypeId(3);
        let t_opt_unit = TypeId(4);
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let handle_name = interns.intern_str("DomHandle");
        let hb_name = interns.intern_str("HostBox");
        let none_name = interns.intern_str("None");
        let some_name = interns.intern_str("Some");

        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_pinned_handle,
            name: Some(handle_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: handle_name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_pinned_handle),
        });
        interns.types.insert(TypeDescriptor {
            id: t_host_box,
            name: Some(hb_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: vec![t_u32],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: hb_name,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostBox,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_host_box),
        });
        interns.types.insert(TypeDescriptor {
            id: t_opt_unit,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 13,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        mires_object::jir::types::VariantDescriptor {
                            name: none_name,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        mires_object::jir::types::VariantDescriptor {
                            name: some_name,
                            fields: IndexVec::new(),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta {
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                        ..mires_object::jir::types::EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Enum(
                    mires_object::jir::types::WireEnumRepr::Tag { fieldless: true },
                ),
                ..JsFacts::plain(t_opt_unit)
            },
        });

        let ext_sym = interns.intern_str("dom_op");
        let mk_block_call = |arg_ty: TypeId, ret_ty: TypeId| mires_object::jir::semantic::Call {
            callee: mires_object::jir::semantic::Callee::Runtime {
                member: ext_sym,
                sysroot: false,
            },
            arguments: vec![mires_object::jir::semantic::Operand {
                kind: mires_object::jir::semantic::OperandKind::Copy(
                    mires_object::jir::semantic::Place {
                        local: mires_object::jir::semantic::LocalId(1),
                        projection: Vec::new(),
                        ty: arg_ty,
                    },
                ),
                ty: arg_ty,
            }],
            destination: mires_object::jir::semantic::Place {
                local: mires_object::jir::semantic::LocalId(0),
                projection: Vec::new(),
                ty: ret_ty,
            },
            target: None,
            unwind: mires_object::jir::semantic::Unwind::Continue,
            semantic: CallSemantic::Host(HostPayload::Block(mires_object::jir::interns::BytesId(
                0,
            ))),
            track_caller: mires_object::jir::origin::CallerLocation::None,
        };

        assert!(
            !host_call_may_expose_box_sym(
                Some(&interns),
                &mk_block_call(t_pinned_handle, t_pinned_handle),
            ),
            "direct opaque PinnedBoundary::Host handle must not expose _box_sym"
        );
        assert!(
            host_call_may_expose_box_sym(Some(&interns), &mk_block_call(t_host_box, t_u32)),
            "HostBox with PinnedBoundary::Host must still fail closed"
        );
        assert!(
            is_box_sym_safe_checked_export_arg(&interns, t_opt_unit),
            "checked #[js_export] Option<()> with 0-field Some must allow FastDirect"
        );

        let interns_arc = std::sync::Arc::new(interns);
        let mk_fn = |name: &str, args: Vec<TypeId>, result: TypeId, semantic: BodySemantic| {
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 200,
                    },
                    instantiation: 0,
                },
                signature: Signature {
                    arguments: args,
                    result,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic,
            });
            let mut item = LinkItem {
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "app".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: crate::item::LinkJir::Synthesized,
            };
            item.jir = crate::item::LinkJir::from_decoded(
                crate::jir::ItemSummary::synthetic_available(JsName::new(name.to_owned()), None),
                body,
                crate::jir::OriginTable::empty(handle_name),
                std::sync::Arc::clone(&interns_arc),
            );
            item
        };

        let inner = mk_fn(
            "api$rs",
            vec![t_opt_unit],
            t_pinned_handle,
            BodySemantic::JsExport,
        );
        let sibling = mk_fn("api$rs_helper", vec![t_u32], t_u32, BodySemantic::Ordinary);
        let wrapper = LinkItem {
            name: JsName::new("api".to_owned()),
            kind: ItemKind::Fn,
            js: "function api(a){return api$rs(api$rs_helper(a));}\n".to_owned(),
            refs: BTreeSet::from([
                JsName::new("api$rs".to_owned()),
                JsName::new("api$rs_helper".to_owned()),
            ]),
            zombies: Vec::new(),
            linkage: Linkage::exported(JsName::new("api".to_owned())),
            debug_path: "api (js_export wrapper)".to_owned(),
            crate_name: "generated".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::Synthesized,
        };
        let opts = Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
        let mut direct_entry = mk_fn(
            "dom_entry",
            vec![t_pinned_handle],
            t_pinned_handle,
            BodySemantic::Ordinary,
        );
        direct_entry.linkage = Linkage::exported(JsName::new("dom_entry".to_owned()));
        assert_eq!(
            select_box_sym_mode_with_prescan(
                &opts,
                1,
                &[&direct_entry],
                false,
                None,
                crate::link::BoxSymPrescan::BodiesSafe,
            ),
            BoxSymMode::FastDirect,
            "direct entry taking/returning opaque PinnedBoundary::Host handle must allow FastDirect"
        );
        assert_eq!(
            select_box_sym_mode_with_prescan(
                &opts,
                1,
                &[&wrapper, &inner, &sibling],
                false,
                None,
                crate::link::BoxSymPrescan::BodiesSafe,
            ),
            BoxSymMode::FastDirect,
            "js_export wrapper referencing sibling `api$rs_helper` must resolve `api$rs` unambiguously and allow FastDirect"
        );
    }
}
