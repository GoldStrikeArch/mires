//! `.d.ts` synthesis, `TyCtxt` side: maps Rust function signatures to [`Dts`] records.
//!
//! The [`Dts`] wire types live in [`mires_object::dts`] and the link-time `.d.ts` writer lives
//! in `mires_jsast::dts`; the link step
//! has no `TyCtxt` to walk Rust types with, and this half writes nothing to disk.
//!
//! # Why the representation makes this worth having
//!
//! The types are readable because the value model is nameable. A fieldless enum is its variant's
//! NAME, so it is a union of string literals and TypeScript narrows it; an enum with a payload is
//! an object under [`TAG`], so it is a discriminated union and TypeScript narrows that too. Before
//! the string-tag migration both were integers, and every one of them would have been `number`.
//!
//! # What is opaque, and why that is the honest answer
//!
//! A `Sig`, a `Node`, a `JsValue` and an `Owner` are one-word handles whose contents are the
//! runtime's: a `Sig<T>` is really the `[read, write]` pair `createSignal` answered. Spelling that
//! as `number`, which is what the handle's field says, would be a lie a caller could act on. They
//! are declared as distinct opaque types instead, so TypeScript refuses to swap one for another
//! and refuses to do arithmetic on either.
//!
//! [`TAG`]: crate::value::TAG

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use mires_marker_abi::export::{
    default_callback_param_name_from_type_name, parse_class_export, ClassExportOp,
    ExportFieldFlags, ExportSchemaWire,
};
use rustc_data_structures::fx::FxHashMap;
use rustc_hir::def_id::DefId;
use rustc_middle::ty::{self, Instance, Ty, TyCtxt};

use mires_object::dts::{DtsParam, DtsTypeDecl};
use mires_object::jir::types::{BoundaryKind, WireEnumRepr};

use crate::jir::classify::classify_boundary;
use crate::value::{jir_enum_repr, TAG};

pub(crate) use mires_object::dts::Dts;

/// Safety depth ceiling for non-nominal structural recursion; nominal structs and enums break
/// cycles immediately via `DtsState::resolved_names` before checking this ceiling.
const MAX_DEPTH: u32 = 32;

/// Top-level rendering surface for `.d.ts` synthesis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DtsRenderMode {
    /// Raw internal Rust-to-JS value model (never applies `#[js_export]` wire schemas or
    /// boundary marshaling).
    Raw,
    /// Marshaled `#[js_export]` boundary surface (`string` for `String`, `T[]` for `Vec<T>`,
    /// `readonly T[]` (plus matching JS `TypedArray` for 8/16/32-bit ints & floats) for input
    /// `&[T]`, optional `Option<T>` parameters/fields, unwrapped `Result<T, E>` with `@throws`,
    /// native host types, export schemas, and JSDoc comments).
    JsExport,
}

impl DtsRenderMode {
    fn is_js_export(self) -> bool {
        matches!(self, Self::JsExport)
    }

    fn with_schema<'a>(self, schema: Option<&'a ExportSchemaWire>) -> AdtRenderMode<'a> {
        match self {
            Self::Raw => AdtRenderMode::Raw,
            Self::JsExport => AdtRenderMode::JsExport { schema },
        }
    }
}

/// Position within a function signature being synthesized.
///
/// Governs whether `#[js_export(default)]` non-`Option` struct fields are emitted as optional
/// (`field?: T`): callers may omit defaulted input fields, whereas serialized outputs always
/// populate them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DtsDirection {
    Input,
    Output,
}

impl DtsDirection {
    fn default_field_is_optional(self) -> bool {
        matches!(self, Self::Input)
    }

    fn flip(self) -> Self {
        match self {
            Self::Input => Self::Output,
            Self::Output => Self::Input,
        }
    }
}

/// Lifecycle state of one named TypeScript type declaration in [`DtsState::types`].
#[derive(Clone, Debug, Eq, PartialEq)]
enum DeclSlot {
    /// Placeholder reserved while walking a recursive nominal struct or enum's fields so cycles
    /// terminate without inserting a sentinel `"unknown"` body directly.
    Pending { exported: bool },
    /// Finalized TypeScript declaration ready to emit in [`Dts::types`].
    Defined(DtsTypeDecl),
}

impl DeclSlot {
    fn into_decl(self) -> DtsTypeDecl {
        match self {
            Self::Defined(decl) => decl,
            Self::Pending { exported } => DtsTypeDecl {
                exported,
                body: "unknown".to_owned(),
            },
        }
    }
}

/// Result of resolving or claiming a nominal TypeScript alias name in [`DtsState`].
#[derive(Debug, Eq, PartialEq)]
enum NameClaim {
    /// This Rust type was already resolved earlier in the signature; reuse its TypeScript name.
    Existing(String),
    /// Freshly claimed TypeScript name whose declaration body should now be populated.
    Fresh(String),
}

/// Class-export role of an exported function signature, replacing correlated skip flags.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SignatureRole {
    /// Ordinary function or static method.
    Plain,
    /// Instance method, getter, or setter whose param 0 is the hidden `__mires_ptr: HostBox<Self>`.
    ClassInstanceMember,
    /// Constructor or static constructor whose return value is the synthesized class instance.
    ClassConstructor,
}

impl SignatureRole {
    fn from_class_op(op: Option<ClassExportOp>) -> Self {
        match op {
            Some(
                ClassExportOp::Method(_)
                | ClassExportOp::ConsumingMethod(_)
                | ClassExportOp::Getter(_)
                | ClassExportOp::Setter(_),
            ) => Self::ClassInstanceMember,
            Some(
                ClassExportOp::Ctor
                | ClassExportOp::StaticCtor(_)
                | ClassExportOp::StaticOptCtor(_)
                | ClassExportOp::AsyncStaticCtor(_)
                | ClassExportOp::AsyncStaticOptCtor(_),
            ) => Self::ClassConstructor,
            Some(ClassExportOp::Drop | ClassExportOp::StaticMethod(_)) | None => Self::Plain,
        }
    }
}

/// TypeScript spelling discovered from a `#[js_opaque]` associated constant (`__MIRES_TS_TYPE`).
enum OpaqueTs {
    /// Non-empty explicit TS type spelling (e.g. `"JSX.Element"`), emitted inline.
    Explicit(String),
    /// Empty `__MIRES_TS_TYPE`, emitted as a branded unique-symbol type alias.
    Branded(String),
}

/// A rendered TypeScript object member or union arm together with its cleaned `///` doc lines.
struct DocumentedText {
    docs: Vec<String>,
    text: String,
}

/// Declaration key, generic alias body, and instantiated call-site reference for a generic
/// structural `#[js_interface]` type (e.g. `ListProps<T>`, `{ items: T[] }`, `ListProps<Item>`).
#[derive(Debug, Eq, PartialEq)]
struct GenericInterfaceDecl {
    decl_key: String,
    body: String,
    call_ref: String,
}

/// Per-signature `.d.ts` synthesis state: tracks named type bodies and resolves clean short names
/// with automatic full-path disambiguation on intra-signature collisions.
struct DtsState<'tcx> {
    tcx: TyCtxt<'tcx>,
    mode: DtsRenderMode,
    direction: DtsDirection,
    types: BTreeMap<String, DeclSlot>,
    type_imports: BTreeSet<String>,
    name_owners: BTreeMap<String, Ty<'tcx>>,
    resolved_names: FxHashMap<Ty<'tcx>, String>,
}

impl<'tcx> DtsState<'tcx> {
    fn new(tcx: TyCtxt<'tcx>, mode: DtsRenderMode) -> Self {
        Self {
            tcx,
            mode,
            direction: DtsDirection::Input,
            types: BTreeMap::new(),
            type_imports: BTreeSet::new(),
            name_owners: BTreeMap::new(),
            resolved_names: FxHashMap::default(),
        }
    }

    /// Resolves a TypeScript alias name for `ty`, returning [`NameClaim::Existing`] if already
    /// registered or [`NameClaim::Fresh`] after claiming a unique alias name.
    fn claim_nominal_name(&mut self, ty: Ty<'tcx>) -> NameClaim {
        if let Some(existing) = self.resolved_names.get(&ty) {
            return NameClaim::Existing(existing.clone());
        }
        let preferred = match self.mode {
            DtsRenderMode::JsExport => ts_short_name(self.tcx, ty),
            DtsRenderMode::Raw => ts_name(self.tcx, ty),
        };
        let chosen = self.claim_name(ty, preferred);
        self.resolved_names.insert(ty, chosen.clone());
        NameClaim::Fresh(chosen)
    }

    /// Reserves a [`DeclSlot::Pending`] entry before walking a recursive nominal type's fields.
    fn reserve_pending_decl(&mut self, name: &str) {
        self.types.insert(
            name.to_owned(),
            DeclSlot::Pending {
                exported: self.mode.is_js_export(),
            },
        );
    }

    /// Finalizes a named TypeScript declaration slot in [`Self::types`].
    fn define_decl(&mut self, name: &str, body: String) {
        self.types.insert(
            name.to_owned(),
            DeclSlot::Defined(DtsTypeDecl {
                exported: self.mode.is_js_export(),
                body,
            }),
        );
    }

    /// Consumes the synthesis state and lowers finalized [`DeclSlot`]s into wire [`DtsTypeDecl`]s.
    fn into_parts(self) -> (BTreeMap<String, DtsTypeDecl>, BTreeSet<String>) {
        let types = self
            .types
            .into_iter()
            .map(|(name, slot)| {
                debug_assert!(
                    matches!(slot, DeclSlot::Defined(_)),
                    "unfinalized DTS declaration slot `{name}`"
                );
                (name, slot.into_decl())
            })
            .collect();
        (types, self.type_imports)
    }

    fn claim_name(&mut self, ty: Ty<'tcx>, preferred: String) -> String {
        if !self.name_owners.contains_key(&preferred) {
            self.name_owners.insert(preferred.clone(), ty);
            return preferred;
        }
        let full = ts_name(self.tcx, ty);
        if !self.name_owners.contains_key(&full) {
            self.name_owners.insert(full.clone(), ty);
            return full;
        }
        let mut suffix = 2u32;
        loop {
            let candidate = format!("{full}_{suffix}");
            if !self.name_owners.contains_key(&candidate) {
                self.name_owners.insert(candidate.clone(), ty);
                return candidate;
            }
            suffix += 1;
        }
    }
}

/// The signature of `instance`, whose emitted parameters are `params`.
///
/// Under [`DtsRenderMode::JsExport`] (`#[js_export]` / `link_section = "mires.export.v1"`), the
/// generated TypeScript describes the marshaled JavaScript boundary surface (`string` for
/// `String`, `T[]` for `Vec<T>`, `readonly T[]` (plus matching JS `TypedArray` for 8/16/32-bit
/// ints & floats) for input `&[T]`, `T | undefined` / `field?: T | undefined` (or `field?: T`
/// with `skip_if_none`) for `Option<T>`, unwrapped
/// `T` with `@throws` for top-level `Result<T, E>`, and native types for `JsValue`/`JsString`/
/// `JsArray`). Under [`DtsRenderMode::Raw`], the signature reflects the raw internal value model
/// unchanged.
///
/// Returns `None` when the emitted parameter list and the Rust signature disagree in length, which
/// is every shape that takes a hidden argument: a `#[track_caller]` callee takes a `Location`, and
/// a `"rust-call"` body takes its arguments splatted out of a tuple. Neither is an exported entry
/// point, and describing one wrongly would be worse than not describing it.
pub(crate) fn signature<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: Instance<'tcx>,
    params: &[String],
    mode: DtsRenderMode,
) -> Option<Dts> {
    let sig = tcx.normalize_erasing_late_bound_regions(
        crate::value::typing_env(),
        instance.ty(tcx, crate::value::typing_env()).fn_sig(tcx),
    );
    if sig.inputs().len() != params.len() {
        return None;
    }

    let class_op = mode
        .is_js_export()
        .then(|| parse_class_export(tcx.symbol_name(instance).name).map(|(_, op)| op))
        .flatten();
    if matches!(class_op, Some(ClassExportOp::Drop)) {
        return class_drop_dts(tcx, instance, sig);
    }

    let role = SignatureRole::from_class_op(class_op);
    let mut state = DtsState::new(tcx, mode);
    let named = render_params(&mut state, params, sig.inputs(), role);
    let rust = format!("{sig}");
    state.direction = DtsDirection::Output;
    let (ret, throws) = render_return(&mut state, sig.output(), role);
    let (types, type_imports) = state.into_parts();

    Some(Dts {
        params: named,
        ret,
        types,
        type_imports,
        rust,
        throws,
        docs: extract_doc(tcx, instance),
    })
}

/// Carries class-level `///` docs (from `#[js_export] impl Foo` or fallback `struct Foo`) on the
/// class drop marker so `mires-jsast::dts::module_dts` renders them on `export declare class Foo`
/// without emitting any duplicate type alias.
fn class_drop_dts<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: Instance<'tcx>,
    sig: ty::FnSig<'tcx>,
) -> Option<Dts> {
    let mut docs = extract_doc(tcx, instance);
    if docs.is_empty() {
        if let Some(&first_input) = sig.inputs().first() {
            if let ty::Adt(_, args) = first_input.kind() {
                if let Some(self_ty) = args.types().next() {
                    if let ty::Adt(self_def, _) = self_ty.kind() {
                        docs = extract_def_docs(tcx, self_def.did());
                    }
                }
            }
        }
    }
    if docs.is_empty() {
        return None;
    }
    Some(Dts {
        params: Vec::new(),
        ret: "void".to_owned(),
        types: BTreeMap::new(),
        type_imports: BTreeSet::new(),
        rust: String::new(),
        throws: None,
        docs,
    })
}

fn render_params<'tcx>(
    state: &mut DtsState<'tcx>,
    params: &[String],
    inputs: &[Ty<'tcx>],
    role: SignatureRole,
) -> Vec<DtsParam> {
    let tcx = state.tcx;
    let optional_tail_start = match state.mode {
        DtsRenderMode::JsExport => inputs
            .iter()
            .rposition(|ty| option_inner_ty(tcx, *ty).is_none())
            .map_or(0, |idx| idx + 1),
        DtsRenderMode::Raw => inputs.len(),
    };
    params
        .iter()
        .zip(inputs)
        .enumerate()
        .map(|(idx, (name, ty))| {
            if idx == 0 && role == SignatureRole::ClassInstanceMember {
                // Instance class helpers receive `__mires_ptr: HostBox<Self>` as param 0, which
                // `mires_jsast::dts::module_dts` strips when synthesizing `declare class`. Avoid
                // walking `HostBox<Self>` here so internal `Self` / `HostBox<T>` type aliases do
                // not collide with `export declare class Self`.
                return DtsParam {
                    name: name.clone(),
                    ty: "unknown".to_owned(),
                    optional: false,
                };
            }
            if state.mode.is_js_export() && idx >= optional_tail_start {
                if let Some(inner) = option_inner_ty(tcx, *ty) {
                    return DtsParam {
                        name: name.clone(),
                        ty: ts_type(state, inner, 0),
                        optional: true,
                    };
                }
            }
            DtsParam {
                name: name.clone(),
                ty: ts_type(state, *ty, 0),
                optional: false,
            }
        })
        .collect()
}

fn ts_return_or_void<'tcx>(state: &mut DtsState<'tcx>, ty: Ty<'tcx>, depth: u32) -> String {
    if ty.is_unit() {
        "void".to_owned()
    } else {
        ts_type(state, ty, depth)
    }
}

fn render_return<'tcx>(
    state: &mut DtsState<'tcx>,
    output: Ty<'tcx>,
    role: SignatureRole,
) -> (String, Option<String>) {
    let tcx = state.tcx;
    if role == SignatureRole::ClassConstructor {
        // Class constructors and static constructors return `HostBox<Self>` (or
        // `Result<HostBox<Self>, E>`); `module_dts` synthesizes the class return type directly,
        // so only extract `@throws` error metadata without emitting a duplicate `export type Self`.
        let inner_out = typed_promise_inner(tcx, output).unwrap_or(output);
        let throws =
            result_type_args(tcx, inner_out).map(|(_, err_ty)| dts_throws_type(state, err_ty));
        return ("void".to_owned(), throws);
    }
    match state.mode {
        DtsRenderMode::JsExport => {
            if let Some(inner_ty) = typed_promise_inner(tcx, output) {
                if let Some((ok_ty, err_ty)) = result_type_args(tcx, inner_ty) {
                    let ok_ts = ts_return_or_void(state, ok_ty, 0);
                    let throws = Some(dts_throws_type(state, err_ty));
                    (format!("Promise<{ok_ts}>"), throws)
                } else {
                    let inner_ts = ts_return_or_void(state, inner_ty, 0);
                    (format!("Promise<{inner_ts}>"), None)
                }
            } else if let Some((ok_ty, err_ty)) = result_type_args(tcx, output) {
                let ok_ts = ts_return_or_void(state, ok_ty, 0);
                let throws = Some(dts_throws_type(state, err_ty));
                (ok_ts, throws)
            } else {
                (ts_return_or_void(state, output, 0), None)
            }
        }
        DtsRenderMode::Raw => (ts_return_or_void(state, output, 0), None),
    }
}

/// Formats the runtime JavaScript error type thrown by `emit_out::build_throw_error_expr` for an
/// exported `Result<T, E>` error type `err_ty`.
///
/// String errors (`String`, `&str`, `JsString`), `mires::JsError`, `Error` handles, and `JsValue`
/// emit `Error`; structured Rust error values emit `Error & { cause: E }`.
fn dts_throws_type<'tcx>(state: &mut DtsState<'tcx>, err_ty: Ty<'tcx>) -> String {
    debug_assert_eq!(state.mode, DtsRenderMode::JsExport);
    if is_mires_js_error(state.tcx, err_ty) {
        return "Error".to_owned();
    }
    let err_ts = ts_type(state, err_ty, 0);
    if matches!(err_ts.as_str(), "string" | "Error" | "unknown") {
        "Error".to_owned()
    } else {
        format!("Error & {{ cause: {err_ts} }}")
    }
}

fn is_mires_js_error<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(def, _) = ty.kind() else {
        return false;
    };
    let did = def.did();
    if tcx.item_name(did).as_str() != "JsError" {
        return false;
    }
    if tcx.crate_name(did.krate).as_str() == "mires" {
        return true;
    }
    let path = tcx.def_path_str(did);
    path == "mires::error::JsError"
        || path == "mires::JsError"
        || path.ends_with("::mires::error::JsError")
}

/// Extracts cleaned `///` doc comment lines from an exported function item, if any.
fn extract_doc<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> Vec<String> {
    let ty::InstanceKind::Item(def_id) = instance.def else {
        return Vec::new();
    };
    extract_def_docs(tcx, def_id)
}

/// Extracts `///` doc comment lines from any Rust item, field, or enum variant `DefId`,
/// preserving paragraph breaks (single empty line) and cleaning Rust intra-doc links.
fn extract_def_docs(tcx: TyCtxt<'_>, def_id: DefId) -> Vec<String> {
    let mut lines = Vec::new();
    let mut prev_blank = true;
    #[expect(
        deprecated,
        reason = "collects all doc attributes on a DefId in declaration order"
    )]
    let attrs = tcx.get_all_attrs(def_id);
    for attr in attrs {
        let rustc_attr_ir::Attribute::Parsed(rustc_attr_ir::AttributeKind::DocComment {
            comment,
            ..
        }) = attr
        else {
            continue;
        };
        for raw_line in comment.as_str().lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                if !prev_blank {
                    lines.push(String::new());
                    prev_blank = true;
                }
            } else {
                lines.push(clean_rust_doc_links(trimmed));
                prev_blank = false;
            }
        }
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

/// Simplifies Rust intra-doc links in a doc line into plain Markdown/JSDoc:
/// - `[`crate::foo::Bar`]` -> `` `Bar` `` (or `` `Type::item` ``)
/// - `[`Bar`]` -> `` `Bar` ``
/// - `[label](crate::foo::Bar)` (non-URL target) -> `label`
/// - `[label][`Bar`]` -> `label`
fn clean_rust_doc_links(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            // Pattern 1: `[`path`]` (optionally followed by `(...)` or `[...]`)
            if bytes.get(i + 1) == Some(&b'`') {
                if let Some(close_tick) = line[i + 2..].find("`]") {
                    let raw_target = &line[i + 2..i + 2 + close_tick];
                    let after_bracket = i + 2 + close_tick + 2;
                    let cleaned = shorten_rust_doc_path(raw_target);
                    out.push('`');
                    out.push_str(cleaned);
                    out.push('`');
                    // Skip trailing Rust intra-doc destination `(...)` or `[...]` when non-URL.
                    if let Some(rest) = line.get(after_bracket..) {
                        if let Some(skip_len) = trailing_rust_link_dest(rest) {
                            i = after_bracket + skip_len;
                            continue;
                        }
                    }
                    i = after_bracket;
                    continue;
                }
            }
            // Pattern 2: `[label](rust::path)` or `[label][`target`]`
            if let Some(close_label) = line[i + 1..].find(']') {
                let label = &line[i + 1..i + 1 + close_label];
                let after_label = i + 1 + close_label + 1;
                if let Some(rest) = line.get(after_label..) {
                    if let Some(skip_len) = trailing_rust_link_dest(rest) {
                        out.push_str(label);
                        i = after_label + skip_len;
                        continue;
                    }
                }
            }
        }
        let ch = line[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Shortens a Rust path inside `[`...`]` to its readable trailing item (preserving `Type::method`
/// when the penultimate segment is an uppercase type name).
fn shorten_rust_doc_path(path: &str) -> &str {
    let trimmed = path.trim();
    let parts: Vec<&str> = trimmed.split("::").filter(|p| !p.is_empty()).collect();
    match parts.as_slice() {
        [] => trimmed,
        [single] => single,
        [.., prev, last] if prev.chars().next().is_some_and(|c| c.is_ascii_uppercase()) => {
            let suffix_len = prev.len() + 2 + last.len();
            &trimmed[trimmed.len() - suffix_len..]
        }
        [.., last] => last,
    }
}

/// If `rest` begins with a non-URL Markdown link target `(...)` or reference `[...]` pointing at
/// a Rust item path, returns its byte length to strip. Real URLs (`http://`, `https://`, `/`, `#`)
/// are preserved untouched.
fn trailing_rust_link_dest(rest: &str) -> Option<usize> {
    if let Some(after_open) = rest.strip_prefix('(') {
        let close = after_open.find(')')?;
        let dest = after_open[..close].trim();
        let is_url = dest.starts_with("http://")
            || dest.starts_with("https://")
            || dest.starts_with("mailto:")
            || dest.starts_with('/')
            || dest.starts_with('#');
        if !is_url && !dest.is_empty() {
            return Some(1 + close + 1);
        }
    } else if let Some(after_open) = rest.strip_prefix('[') {
        let close = after_open.find(']')?;
        let dest = after_open[..close].trim();
        if dest.starts_with('`') || dest.contains("::") {
            return Some(1 + close + 1);
        }
    }
    None
}

/// Renders a slice of cleaned doc lines as a single-line or multi-line JSDoc block with `indent`,
/// escaping `*/` so it cannot terminate the block early.
fn format_jsdoc_block(docs: &[String], indent: &str) -> Option<String> {
    if !docs.iter().any(|l| !l.is_empty()) {
        return None;
    }
    if docs.len() == 1 {
        let safe = docs[0].replace("*/", "*\\/");
        return Some(format!("{indent}/** {safe} */"));
    }
    let mut out = format!("{indent}/**\n");
    for line in docs {
        if line.is_empty() {
            let _ = writeln!(out, "{indent} *");
        } else {
            let safe = line.replace("*/", "*\\/");
            let _ = writeln!(out, "{indent} * {safe}");
        }
    }
    let _ = write!(out, "{indent} */");
    Some(out)
}

/// Formats an integer enum variant discriminant for `.d.mts` numeric / bigint literal unions.
fn format_int_discriminant(
    raw: u128,
    width: mires_object::jir::types::IntWidth,
    signed: bool,
) -> String {
    let bits = width.bits();
    if bits >= 64 {
        if bits == 64 {
            if signed {
                format!("{}n", raw as i64)
            } else {
                format!("{}n", raw as u64)
            }
        } else if signed {
            format!("{}n", raw as i128)
        } else {
            format!("{raw}n")
        }
    } else if signed {
        let shift = 128 - bits;
        let val = ((raw as i128) << shift) >> shift;
        val.to_string()
    } else {
        let mask = (1u128 << bits) - 1;
        (raw & mask).to_string()
    }
}

/// Formats `inner` as a TypeScript array type, parenthesizing unions, intersections, function
/// types, and `readonly` array/tuple types so element precedence stays exact.
fn ts_array_type(inner: String) -> String {
    if inner.contains(" | ")
        || inner.contains(" & ")
        || inner.contains(" => ")
        || inner.starts_with("readonly ")
    {
        format!("({inner})[]")
    } else {
        format!("{inner}[]")
    }
}

/// Formats `inner` as a TypeScript `readonly` array type for borrowed input slices `&[T]`.
fn ts_readonly_array_type(inner: String) -> String {
    format!("readonly {}", ts_array_type(inner))
}

/// Maps a primitive integer `(signed, width)` to the exact JavaScript `TypedArray` constructor
/// accepted by `mires-link`'s `export_boundary::emit_in::exact_primitive_ta_kind`, or `None` when
/// checked marshaling only accepts plain JS `Array`s (`u64`/`i64`/`u128`/`i128` reject
/// `BigUint64Array`/`BigInt64Array`).
fn primitive_int_typed_array_ctor(
    signed: bool,
    width: mires_object::jir::types::IntWidth,
) -> Option<&'static str> {
    use mires_object::jir::types::IntWidth;
    match (signed, width) {
        (false, IntWidth::W8) => Some("Uint8Array"),
        (true, IntWidth::W8) => Some("Int8Array"),
        (false, IntWidth::W16) => Some("Uint16Array"),
        (true, IntWidth::W16) => Some("Int16Array"),
        (false, IntWidth::W32) => Some("Uint32Array"),
        (true, IntWidth::W32) => Some("Int32Array"),
        (_, IntWidth::W64 | IntWidth::W128) => None,
    }
}

/// Resolves the exact JS `TypedArray` constructor accepted at runtime for a borrowed slice `&[elem]`.
fn slice_typed_array_ctor<'tcx>(tcx: TyCtxt<'tcx>, elem: Ty<'tcx>) -> Option<&'static str> {
    if matches!(
        elem.kind(),
        ty::Adt(def, _) if classify_boundary(tcx, def.did()) != BoundaryKind::None
    ) {
        return None;
    }
    let peeled = crate::value::peel_transparent(tcx, elem);
    if let Some((signed, width)) = crate::value::int_info(tcx, peeled) {
        return primitive_int_typed_array_ctor(signed, width);
    }
    match peeled.kind() {
        ty::Float(ty::FloatTy::F32) => Some("Float32Array"),
        ty::Float(ty::FloatTy::F64) => Some("Float64Array"),
        _ => None,
    }
}

/// Formats a borrowed immutable slice `&[T]` on `#[js_export]` boundaries.
///
/// - In input position (`slice_js_to_rust`): accepts `readonly T[]` plus the exact matching JS
///   `TypedArray` when `elem` is a supported 8/16/32-bit integer or IEEE-754 float (with
///   `Uint8Array` leading for `&[u8]`).
/// - In output position (`slice_rust_to_js`): emits `Uint8Array` for `&[u8]` and plain `T[]` for
///   every other element type.
fn format_borrowed_slice_ts(
    direction: DtsDirection,
    elem_ts: String,
    ta_ctor: Option<&'static str>,
) -> String {
    let numeric_ta = if elem_ts == "number" { ta_ctor } else { None };
    match direction {
        DtsDirection::Input => {
            let readonly_arr = ts_readonly_array_type(elem_ts);
            match numeric_ta {
                Some("Uint8Array") => format!("Uint8Array | {readonly_arr}"),
                Some(ctor) => format!("{readonly_arr} | {ctor}"),
                None => readonly_arr,
            }
        }
        DtsDirection::Output => match numeric_ta {
            Some("Uint8Array") => "Uint8Array".to_owned(),
            _ => ts_array_type(elem_ts),
        },
    }
}

/// Formats `ty_ts` as a TypeScript union including `undefined`, avoiding duplicate top-level
/// `undefined` arms (e.g. `Option<()>` or `Option<Option<T>>`) and parenthesizing top-level
/// function or intersection types (`((arg0: number) => void) | undefined`).
fn ts_type_with_undefined(ty_ts: &str) -> String {
    let trimmed = ty_ts.trim();
    let bytes = trimmed.as_bytes();
    let len = bytes.len();
    let mut paren = 0usize;
    let mut brace = 0usize;
    let mut bracket = 0usize;
    let mut angle = 0usize;
    let mut arm_start = 0usize;
    let mut has_top_arrow_or_amp = false;
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];
        if matches!(b, b'"' | b'\'' | b'`') {
            let quote = b;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        let at_top = paren == 0 && brace == 0 && bracket == 0 && angle == 0;
        if b == b'=' && bytes.get(i + 1) == Some(&b'>') {
            if at_top {
                has_top_arrow_or_amp = true;
            }
            i += 2;
            continue;
        }
        match b {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'{' => brace += 1,
            b'}' => brace = brace.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'<' => angle += 1,
            b'>' => angle = angle.saturating_sub(1),
            b'|' if at_top => {
                if trimmed[arm_start..i].trim() == "undefined" {
                    return trimmed.to_owned();
                }
                arm_start = i + 1;
            }
            b'&' if at_top => {
                has_top_arrow_or_amp = true;
            }
            _ => {}
        }
        i += 1;
    }

    if trimmed[arm_start..].trim() == "undefined" {
        return trimmed.to_owned();
    }
    if has_top_arrow_or_amp {
        format!("({trimmed}) | undefined")
    } else {
        format!("{trimmed} | undefined")
    }
}

/// If `ty` is `Option<T>`, returns `Some(T)`.
fn option_inner_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(def, args) = ty.kind() else {
        return None;
    };
    if classify_boundary(tcx, def.did()) != BoundaryKind::Option {
        return None;
    }
    let inner = args.types().next();
    inner
}

/// If `ty` is `Result<T, E>`, returns `Some((T, E))`.
fn result_type_args<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<(Ty<'tcx>, Ty<'tcx>)> {
    let ty::Adt(def, args) = ty.kind() else {
        return None;
    };
    if classify_boundary(tcx, def.did()) != BoundaryKind::Result {
        return None;
    }
    let mut types = args.types();
    Some((types.next()?, types.next()?))
}

fn typed_promise_inner<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(def, args) = ty.kind() else {
        return None;
    };
    if classify_boundary(tcx, def.did()) != BoundaryKind::TypedPromise {
        return None;
    }
    let inner = args.types().next();
    inner
}

/// Whether map key type `ty` is a string key (`String`, `&str`, or `str`), which marshals to
/// TypeScript `Record<string, V>` rather than `Map<K, V>`.
fn is_string_key_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    match ty.kind() {
        ty::Str => true,
        ty::Ref(_, pointee, mutbl) if !mutbl.is_mut() => pointee.is_str(),
        ty::Adt(def, _) => classify_boundary(tcx, def.did()) == BoundaryKind::String,
        _ => false,
    }
}

/// Whether generic allocator argument `alloc_arg` of `Box`/`Vec` is a custom (non-`Global`)
/// allocator.
fn has_custom_allocator<'tcx>(
    tcx: TyCtxt<'tcx>,
    args: ty::GenericArgs<'tcx>,
    alloc_arg: usize,
) -> bool {
    let Some(allocator) = args.types().nth(alloc_arg) else {
        return false;
    };
    let Some(global) = tcx.lang_items().global_alloc_ty() else {
        return false;
    };
    !matches!(
        allocator.kind(),
        ty::Adt(def, alloc_args) if def.did() == global && alloc_args.is_empty()
    )
}

/// Formats a map-like `(K, V)` generic type as `Record<string, V>` or `Map<K, V>`.
fn ts_map_type<'tcx>(
    state: &mut DtsState<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) -> String {
    let mut type_args = args.types();
    let Some(key_ty) = type_args.next() else {
        return "Map<unknown, unknown>".to_owned();
    };
    let val_ts = type_args
        .next()
        .map(|val_ty| ts_type(state, val_ty, depth + 1))
        .unwrap_or_else(|| "unknown".to_owned());
    if is_string_key_ty(state.tcx, key_ty) {
        format!("Record<string, {val_ts}>")
    } else {
        let key_ts = ts_type(state, key_ty, depth + 1);
        format!("Map<{key_ts}, {val_ts}>")
    }
}

/// Formats a set-like `T` generic type as `Set<T>`.
fn ts_set_type<'tcx>(
    state: &mut DtsState<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) -> String {
    let elem_ts = args
        .types()
        .next()
        .map(|elem_ty| ts_type(state, elem_ty, depth + 1))
        .unwrap_or_else(|| "unknown".to_owned());
    format!("Set<{elem_ts}>")
}

/// Registers the reusable generic `HostBox<T>` brand alias once per `.d.ts` signature.
fn register_host_box_type(types: &mut BTreeMap<String, DeclSlot>) {
    types.entry("HostBox<T>".to_owned()).or_insert_with(|| {
        DeclSlot::Defined(DtsTypeDecl {
            exported: true,
            body: "{ readonly __miresHostBox: T }".to_owned(),
        })
    });
}

fn ts_host_box_type<'tcx>(
    state: &mut DtsState<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) -> String {
    register_host_box_type(&mut state.types);
    let inner = args
        .types()
        .next()
        .map(|inner| ts_type(state, inner, depth + 1))
        .unwrap_or_else(|| "unknown".to_owned());
    format!("HostBox<{inner}>")
}

/// Classification of a callback parameter type for unnamed single-argument parameter naming.
#[derive(Clone, Copy, Debug)]
enum CallbackParamKind<'a> {
    /// Named user-defined ADT (struct/enum/opaque handle) whose Rust/JS type name converts to
    /// `lowerCamelCase` (guarded against JS/TS reserved words).
    NamedAdt(&'a str),
    /// Primitive, built-in collection, `Option`/`Result`, `JsValue`, tuple, generic param, etc.
    Other,
}

/// Resolves the TypeScript parameter name for argument index `idx` of a `total`-argument
/// callback:
/// 1. Explicit `arg_names` (when matching arity)
/// 2. For unnamed 1-arg callbacks: `lowerCamelCase` ADT name (falling back to `"value"` on
///    reserved words) or `"value"` for primitives/collections/generics
/// 3. For unnamed 2+ arg callbacks: `arg0`, `arg1`, ...
fn callback_param_name(
    idx: usize,
    total: usize,
    kind: CallbackParamKind<'_>,
    explicit_arg_names: Option<&[String]>,
) -> String {
    if let Some(names) = explicit_arg_names {
        if names.len() == total {
            return names[idx].clone();
        }
    }
    if total == 1 {
        match kind {
            CallbackParamKind::NamedAdt(type_name) => {
                default_callback_param_name_from_type_name(type_name)
            }
            CallbackParamKind::Other => "value".to_owned(),
        }
    } else {
        format!("arg{idx}")
    }
}

/// Formats a callback TypeScript signature from pre-classified parameter kinds, parameter TS
/// types, return TS type, and optional explicit parameter names.
#[cfg(test)]
fn format_callback_sig(
    params: &[(CallbackParamKind<'_>, &str)],
    ret_ts: &str,
    explicit_arg_names: Option<&[String]>,
) -> String {
    let total = params.len();
    let params_ts = params
        .iter()
        .enumerate()
        .map(|(idx, (kind, ty_ts))| {
            let name = callback_param_name(idx, total, *kind, explicit_arg_names);
            format!("{name}: {ty_ts}")
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("({params_ts}) => {ret_ts}")
}

/// Returns the Rust/JS type name when `ty` is a named user-defined ADT (struct, enum, or
/// `#[js_opaque]` handle), excluding primitives, built-in collections/wrappers, transparent
/// non-opaque newtypes, unsupported boundary types, and generic parameters.
fn classify_callback_param_adt_name<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<String> {
    let ty::Adt(def, _) = ty.kind() else {
        return None;
    };
    if !(def.is_struct() || def.is_enum()) {
        return None;
    }
    let boundary_kind = classify_boundary(tcx, def.did());
    match boundary_kind {
        BoundaryKind::None => {
            if def.repr().transparent() || is_export_as_callback(tcx, def.did()) {
                return None;
            }
            if crate::jir::classify::unsupported_export_boundary_reason(tcx, ty).is_some() {
                return None;
            }
            Some(
                crate::naming::export_schema(tcx, def.did())
                    .and_then(|s| s.js_name().map(str::to_owned))
                    .unwrap_or_else(|| tcx.item_name(def.did()).as_str().to_owned()),
            )
        }
        BoundaryKind::Opaque => Some(tcx.item_name(def.did()).as_str().to_owned()),
        _ => None,
    }
}

/// Whether `def_id` defines the generic callback-wrapper marker associated constant
/// [`mires_marker_abi::export::EXPORT_AS_CALLBACK_CONST_NAME`] (`__MIRES_EXPORT_AS_CALLBACK`).
fn is_export_as_callback(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    crate::naming::eval_str_const(
        tcx,
        def_id,
        mires_marker_abi::export::EXPORT_AS_CALLBACK_CONST_NAME,
    )
    .is_some_and(|val| !val.is_empty())
}

/// Renders a callback parameter list with contravariant [`DtsDirection`] flipping and smart
/// parameter naming (explicit `explicit_arg_names`, lowerCamelCase ADT name, `"value"`, or
/// `arg0, arg1, ...`).
fn render_ts_fn_params<'tcx>(
    state: &mut DtsState<'tcx>,
    param_tys: &[Ty<'tcx>],
    depth: u32,
    explicit_arg_names: Option<&[String]>,
) -> String {
    let saved_dir = state.direction;
    state.direction = saved_dir.flip();
    let total = param_tys.len();
    let has_matching_explicit = explicit_arg_names.is_some_and(|names| names.len() == total);
    let params_ts = param_tys
        .iter()
        .enumerate()
        .map(|(idx, &elem)| {
            let adt_name = (total == 1 && !has_matching_explicit)
                .then(|| classify_callback_param_adt_name(state.tcx, elem))
                .flatten();
            let kind = match adt_name.as_deref() {
                Some(name) => CallbackParamKind::NamedAdt(name),
                None => CallbackParamKind::Other,
            };
            let name = callback_param_name(idx, total, kind, explicit_arg_names);
            let ty_ts = ts_type(state, elem, depth + 1);
            format!("{name}: {ty_ts}")
        })
        .collect::<Vec<_>>()
        .join(", ");
    state.direction = saved_dir;
    params_ts
}

/// Whether an `__MIRES_EXPORT_AS_CALLBACK` wrapper's tuple payload of length `tuple_len` should
/// spread into multiple TypeScript callback parameters for `explicit_arg_names`.
fn should_spread_export_callback_tuple(
    tuple_len: usize,
    explicit_arg_names: Option<&[String]>,
) -> bool {
    (2..=4).contains(&tuple_len) && explicit_arg_names.is_some_and(|names| names.len() == tuple_len)
}

/// Formats a 1-parameter generic callback wrapper ADT marked with `__MIRES_EXPORT_AS_CALLBACK`
/// (such as `mires_react::Callback<T>` or any type alias resolving to it) as a TypeScript function
/// type `() => void`, `(name0: T0, name1: T1, ...) => void`, or `(paramName: T) => void`.
fn ts_export_callback_wrapper<'tcx>(
    state: &mut DtsState<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
    explicit_arg_names: Option<&[String]>,
) -> Option<String> {
    let mut type_args = args.types();
    let payload_ty = type_args.next()?;
    if type_args.next().is_some() {
        return None;
    }
    if payload_ty.is_unit() {
        return Some("() => void".to_owned());
    }
    let param_tys: Vec<Ty<'tcx>> = match payload_ty.kind() {
        ty::Tuple(elems)
            if should_spread_export_callback_tuple(elems.len(), explicit_arg_names) =>
        {
            elems.iter().collect()
        }
        _ => vec![payload_ty],
    };
    let params_ts = render_ts_fn_params(state, &param_tys, depth, explicit_arg_names);
    Some(format!("({params_ts}) => void"))
}

/// Formats a callable `(Args, Ret)` generic type (`JsFn` / `JsCallback` / `DisposableCallback`)
/// as `(...) => Ret`, flipping [`DtsDirection`] for contravariant parameter positions.
fn ts_fn_type<'tcx>(
    state: &mut DtsState<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
    explicit_arg_names: Option<&[String]>,
) -> String {
    let mut type_args = args.types();
    let param_tys: Vec<Ty<'tcx>> = match type_args.next() {
        Some(args_ty) => match args_ty.kind() {
            ty::Tuple(elems) => elems.iter().collect(),
            _ => vec![args_ty],
        },
        None => Vec::new(),
    };
    let params_ts = render_ts_fn_params(state, &param_tys, depth, explicit_arg_names);
    let ret_ts = match type_args.next() {
        Some(ret_ty) => ts_return_or_void(state, ret_ty, depth + 1),
        None => "void".to_owned(),
    };
    format!("({params_ts}) => {ret_ts}")
}

/// Like [`ts_type`], applying explicit field-level callback parameter names (`#[js(arg = "..")]`
/// / `#[js(args(..))]`) when `ty` (or the inner type of `Option<T>`) is a boundary callback type
/// or an `__MIRES_EXPORT_AS_CALLBACK` wrapper.
fn ts_type_with_callback_args<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    depth: u32,
    explicit_arg_names: Option<&[String]>,
) -> String {
    let Some(arg_names) = explicit_arg_names.filter(|names| !names.is_empty()) else {
        return ts_type(state, ty, depth);
    };
    if depth > MAX_DEPTH || !state.mode.is_js_export() {
        return ts_type(state, ty, depth);
    }
    if let ty::Adt(def, args) = ty.kind() {
        match classify_boundary(state.tcx, def.did()) {
            BoundaryKind::JsFn | BoundaryKind::JsCallback => {
                return ts_fn_type(state, args, depth, Some(arg_names));
            }
            BoundaryKind::DisposableCallback => {
                return format_disposable_callback_ts(&ts_fn_type(
                    state,
                    args,
                    depth,
                    Some(arg_names),
                ));
            }
            BoundaryKind::Option => {
                if let Some(inner) = args.types().next() {
                    let inner_ts =
                        ts_type_with_callback_args(state, inner, depth + 1, Some(arg_names));
                    return ts_type_with_undefined(&inner_ts);
                }
            }
            _ => {
                if is_export_as_callback(state.tcx, def.did()) {
                    if let Some(ts) =
                        ts_export_callback_wrapper(state, args, depth, Some(arg_names))
                    {
                        return ts;
                    }
                }
            }
        }
    }
    ts_type(state, ty, depth)
}

/// Formats a `DisposableCallback<Args, Ret>` from its rendered callable signature.
fn format_disposable_callback_ts(fn_sig: &str) -> String {
    format!("({fn_sig}) & {{ dispose(): void }}")
}

/// Formats a canonical [`BoundaryKind`] ADT for `#[js_export]` `.d.ts` output.
///
/// Returns `None` for ordinary user ADTs (`BoundaryKind::None`) and opaque handles
/// (`BoundaryKind::Opaque`, handled uniformly for both exported and raw signatures).
fn boundary_adt_ts<'tcx>(
    state: &mut DtsState<'tcx>,
    kind: BoundaryKind,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) -> Option<String> {
    debug_assert_eq!(state.mode, DtsRenderMode::JsExport);
    let tcx = state.tcx;
    match kind {
        BoundaryKind::None | BoundaryKind::Opaque => None,
        BoundaryKind::HostAny => Some("unknown".to_owned()),
        BoundaryKind::JsObject => Some("Record<string, unknown>".to_owned()),
        BoundaryKind::HostBox => Some(ts_host_box_type(state, args, depth)),
        BoundaryKind::DisposableCallback => Some(format_disposable_callback_ts(&ts_fn_type(
            state, args, depth, None,
        ))),
        BoundaryKind::JsUint8Array => Some("Uint8Array".to_owned()),
        BoundaryKind::JsString | BoundaryKind::String => Some("string".to_owned()),
        BoundaryKind::JsArray => {
            let elem = args
                .types()
                .next()
                .map(|inner| ts_type(state, inner, depth + 1))
                .unwrap_or_else(|| "unknown".to_owned());
            Some(ts_array_type(elem))
        }
        BoundaryKind::Vec => {
            if has_custom_allocator(tcx, args, 1) {
                return None;
            }
            if let Some(inner) = args.types().next() {
                if matches!(inner.kind(), ty::Uint(ty::UintTy::U8)) {
                    return Some("Uint8Array".to_owned());
                }
                let elem = ts_type(state, inner, depth + 1);
                return Some(ts_array_type(elem));
            }
            Some(ts_array_type("unknown".to_owned()))
        }
        BoundaryKind::Box => {
            if has_custom_allocator(tcx, args, 1) {
                return Some("unknown".to_owned());
            }
            let Some(inner) = args.types().next() else {
                return Some("unknown".to_owned());
            };
            if !inner.is_sized(tcx, crate::value::typing_env()) {
                return Some("unknown".to_owned());
            }
            Some(ts_type(state, inner, depth + 1))
        }
        BoundaryKind::Promise => Some("Promise<unknown>".to_owned()),
        BoundaryKind::TypedPromise => {
            let Some(inner_ty) = args.types().next() else {
                return Some("Promise<unknown>".to_owned());
            };
            let resolved_ty = result_type_args(tcx, inner_ty)
                .map(|(ok_ty, _)| ok_ty)
                .unwrap_or(inner_ty);
            Some(format!(
                "Promise<{}>",
                ts_return_or_void(state, resolved_ty, depth + 1)
            ))
        }
        BoundaryKind::JsFn | BoundaryKind::JsCallback => Some(ts_fn_type(state, args, depth, None)),
        BoundaryKind::StdHashMap
        | BoundaryKind::HostHashMap
        | BoundaryKind::BTreeMap
        | BoundaryKind::JsMapEntries
        | BoundaryKind::JsBTreeMapEntries => Some(ts_map_type(state, args, depth)),
        BoundaryKind::StdHashSet
        | BoundaryKind::HostHashSet
        | BoundaryKind::BTreeSet
        | BoundaryKind::JsSetEntries
        | BoundaryKind::JsBTreeSetEntries => Some(ts_set_type(state, args, depth)),
        BoundaryKind::Option => {
            let inner = args
                .types()
                .next()
                .map(|inner| ts_type(state, inner, depth + 1))
                .unwrap_or_else(|| "unknown".to_owned());
            Some(ts_type_with_undefined(&inner))
        }
        BoundaryKind::Result => {
            let mut type_args = args.types();
            let ok_ts = type_args
                .next()
                .map(|inner| ts_type(state, inner, depth + 1))
                .unwrap_or_else(|| "unknown".to_owned());
            let err_ts = type_args
                .next()
                .map(|inner| ts_type(state, inner, depth + 1))
                .unwrap_or_else(|| "unknown".to_owned());
            Some(format!(
                "{{ {TAG}: \"Ok\"; _0: {ok_ts} }} | {{ {TAG}: \"Err\"; _0: {err_ts} }}"
            ))
        }
    }
}

/// The TypeScript for `ty`, registering any named types it needs in `state`.
fn ts_type<'tcx>(state: &mut DtsState<'tcx>, ty: Ty<'tcx>, depth: u32) -> String {
    if let Some(existing) = state.resolved_names.get(&ty) {
        return existing.clone();
    }
    if depth > MAX_DEPTH {
        return "unknown".to_owned();
    }
    let tcx = state.tcx;
    let is_js_export = state.mode.is_js_export();
    match ty.kind() {
        ty::Bool => "boolean".to_owned(),
        // Across `#[js_export]` boundaries `char` marshals as a single-character JS string;
        // raw internal Rust-JS values carry the numeric Unicode scalar code point.
        ty::Char => match state.mode {
            DtsRenderMode::JsExport => "string".to_owned(),
            DtsRenderMode::Raw => "number".to_owned(),
        },
        // Wider than 53 bits, so these are `BigInt`s and not numbers. Getting this wrong is the
        // one primitive mistake that survives testing: a small `u64` reads fine as a number.
        ty::Int(ty::IntTy::I64 | ty::IntTy::I128)
        | ty::Uint(ty::UintTy::U64 | ty::UintTy::U128) => "bigint".to_owned(),
        ty::Int(_) | ty::Uint(_) | ty::Float(_) => "number".to_owned(),
        ty::Str => "string".to_owned(),
        ty::Never => "never".to_owned(),
        ty::Ref(_, pointee, mutbl) => {
            if is_js_export && !mutbl.is_mut() {
                if let ty::Slice(elem) = pointee.kind() {
                    let ta_ctor = slice_typed_array_ctor(tcx, elem);
                    let elem_ts = ts_type(state, elem, depth + 1);
                    return format_borrowed_slice_ts(state.direction, elem_ts, ta_ctor);
                }
            }
            match crate::value::is_slot(tcx, ty)
                || (mutbl.is_mut() && matches!(pointee.kind(), ty::Str))
            {
                // A reference the model keeps in a slot record (or a mutable `str` byte slice) is
                // a pointer into a buffer, which has no useful TypeScript type: it is the model's
                // own bookkeeping.
                true => "unknown".to_owned(),
                false => ts_type(state, pointee, depth + 1),
            }
        }
        ty::Tuple(fields) if fields.is_empty() => "undefined".to_owned(),
        ty::Tuple(fields) => {
            let members: Vec<String> = fields
                .iter()
                .map(|field| ts_type(state, field, depth + 1))
                .collect();
            format!("[{}]", members.join(", "))
        }
        ty::Array(elem, len) => {
            let elem_ts = ts_type(state, elem, depth + 1);
            match len.try_to_target_usize(tcx) {
                Some(n) if n <= 16 => {
                    let members = vec![elem_ts; n as usize];
                    format!("[{}]", members.join(", "))
                }
                _ => ts_array_type(elem_ts),
            }
        }
        ty::RawPtr(..) => match state.mode {
            DtsRenderMode::JsExport => "never".to_owned(),
            DtsRenderMode::Raw => "unknown".to_owned(),
        },
        ty::Adt(def, args) => {
            let boundary_kind = classify_boundary(tcx, def.did());
            if is_js_export {
                if let Some(ts) = boundary_adt_ts(state, boundary_kind, args, depth) {
                    return ts;
                }
            }
            if boundary_kind == BoundaryKind::Opaque {
                if let Some(ts) = render_opaque_ts(state, ty, def.did(), args, depth) {
                    return ts;
                }
            }
            if is_js_export && is_export_as_callback(tcx, def.did()) {
                if let Some(ts) = ts_export_callback_wrapper(state, args, depth, None) {
                    return ts;
                }
            }
            if is_js_export
                && boundary_kind == BoundaryKind::None
                && crate::jir::classify::unsupported_export_boundary_reason(tcx, ty).is_some()
            {
                return "never".to_owned();
            }
            match def.is_enum() {
                true => ts_enum(state, ty, def, args, depth),
                false => ts_struct(state, ty, def, args, depth),
            }
        }
        _ => "unknown".to_owned(),
    }
}

/// Whether an explicit `#[js_opaque]` / `#[js_interface]` `__MIRES_TS_TYPE` template represents a
/// structural object or intersection-object shape (for example `"{ items: T[] }"` or
/// `"BaseProps & { items: T[] }"`) that should be hoisted into a named exported type alias.
fn is_structural_interface_template(template: &str) -> bool {
    let trimmed = template.trim();
    if trimmed.starts_with('{') {
        if let Some((_, end)) = parse_positional_placeholder(trimmed, 0) {
            if end == trimmed.len() {
                return false;
            }
        }
        return true;
    }
    trimmed.contains(" & ")
}

/// Visits any `extends` base interfaces or nested field types recorded on a `#[js_interface]`
/// struct via its hidden `__mires_ts_deps` helper so their TypeScript aliases are emitted in
/// `.d.mts` even when not directly named in a `#[js_export]` signature.
fn register_interface_ts_deps<'tcx>(
    state: &mut DtsState<'tcx>,
    def_id: DefId,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) {
    debug_assert_eq!(state.mode, DtsRenderMode::JsExport);
    let tcx = state.tcx;
    for &impl_id in tcx.inherent_impls(def_id) {
        for item in tcx.associated_items(impl_id).in_definition_order() {
            if matches!(item.kind, ty::AssocKind::Fn { .. })
                && item
                    .opt_name()
                    .is_some_and(|name| name.as_str() == "__mires_ts_deps")
            {
                let sig = tcx.fn_sig(item.def_id).instantiate(tcx, args).skip_binder();
                for &param_ty in sig.inputs() {
                    let norm = tcx.normalize_erasing_regions(
                        crate::value::typing_env(),
                        ty::Unnormalized::new_wip(param_ty),
                    );
                    if let ty::Tuple(elems) = norm.kind() {
                        for elem in elems.iter() {
                            let _ = ts_type(state, elem, depth + 1);
                        }
                    } else {
                        let _ = ts_type(state, norm, depth + 1);
                    }
                }
                return;
            }
        }
    }
}

/// Builds declaration key, generic alias body, and instantiated call-site reference for a generic
/// structural `#[js_interface]` alias such as `ListProps<T>` instantiated at `rendered_args`
/// (e.g. `["Item"]`).
fn generic_interface_decl(
    base: &str,
    template: &str,
    param_names: &[String],
    rendered_args: &[String],
) -> GenericInterfaceDecl {
    let body = substitute_opaque_ts_with(template, param_names, |idx| param_names[idx].clone());
    let decl_key = format!("{base}<{}>", param_names.join(", "));
    let call_ref = format!("{base}<{}>", rendered_args.join(", "));
    GenericInterfaceDecl {
        decl_key,
        body,
        call_ref,
    }
}

/// Recognizes a `#[js_opaque]` structural-extension template of the form
/// `<Base> & Omit<<Ext>, keyof <Base>>` (with optional whitespace around `&`, `<`, `,`, `>`),
/// returning `(base_param_idx, ext_param_idx)` when both name distinct generic type parameters.
fn parse_struct_omit_ext_template(
    template: &str,
    param_names: &[String],
) -> Option<(usize, usize)> {
    let trimmed = template.trim();
    let (lhs, rhs) = trimmed.split_once('&')?;
    let base_name = lhs.trim();
    if base_name.is_empty() {
        return None;
    }
    let omit_inner = rhs
        .trim()
        .strip_prefix("Omit")?
        .trim_start()
        .strip_prefix('<')?
        .strip_suffix('>')?;
    let (ext_part, keyof_part) = omit_inner.split_once(',')?;
    let ext_name = ext_part.trim();
    let keyof_target = keyof_part.trim().strip_prefix("keyof")?;
    if !keyof_target.starts_with(char::is_whitespace) || keyof_target.trim() != base_name {
        return None;
    }
    let base_idx = param_names
        .iter()
        .position(|name| !name.is_empty() && name == base_name)?;
    let ext_idx = param_names
        .iter()
        .position(|name| !name.is_empty() && name == ext_name)?;
    (base_idx != ext_idx).then_some((base_idx, ext_idx))
}

/// Normalizes bare `&` intersection operators (outside string/template literals) to `" & "`
/// so compact `#[js_opaque]` intersection templates render idiomatically in `.d.mts` output.
fn format_ts_intersection_spacing(ty: &str) -> String {
    let bytes = ty.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 4);
    let mut i = 0;
    while i < len {
        let b = bytes[i];
        if matches!(b, b'"' | b'\'' | b'`') {
            let quote = b;
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i < len {
                        let escaped = ty[i..].chars().next().expect("valid utf-8 boundary");
                        i += escaped.len_utf8();
                    }
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                let next = ty[i..].chars().next().expect("valid utf-8 boundary");
                i += next.len_utf8();
            }
            out.push_str(&ty[start..i]);
            continue;
        }
        if b == b'&' {
            if !out.ends_with(' ') && !out.is_empty() {
                out.push(' ');
            }
            out.push('&');
            if i + 1 < len && bytes[i + 1] != b' ' {
                out.push(' ');
            }
            i += 1;
            continue;
        }
        let ch = ty[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Formats the RHS body of an extended named props alias:
/// - with own fields: `{ ... } & Omit<Ext, "k1" | "k2">`
/// - with zero own fields (rest-only): `Ext`
fn format_struct_omit_ext_body(
    members: &[DocumentedText],
    js_keys: &[String],
    ext_ts: &str,
) -> String {
    debug_assert_eq!(members.len(), js_keys.len());
    if members.is_empty() {
        return ext_ts.to_owned();
    }
    let own_obj = object_with_docs(members);
    let omit_keys = js_keys
        .iter()
        .map(|key| quote_ts_string(key))
        .collect::<Vec<_>>()
        .join(" | ");
    format!("{own_obj} & Omit<{ext_ts}, {omit_keys}>")
}

/// Hoists a `Base & Omit<Ext, keyof Base>` opaque wrapper directly under `base_ty`'s exported
/// nominal alias name so TypeScript callers importing `FooProps` get both declared fields and
/// pass-through attributes (and rest-only zero-field carriers emit `export type FooProps = Ext`).
fn render_struct_omit_ext<'tcx>(
    state: &mut DtsState<'tcx>,
    wrapper_ty: Ty<'tcx>,
    def_id: DefId,
    args: ty::GenericArgs<'tcx>,
    base_ty: Ty<'tcx>,
    ext_ty: Ty<'tcx>,
    depth: u32,
) -> Option<String> {
    debug_assert_eq!(state.mode, DtsRenderMode::JsExport);
    let tcx = state.tcx;
    let ty::Adt(base_def, base_args) = base_ty.kind() else {
        return None;
    };
    if base_def.is_enum()
        || base_def.repr().transparent()
        || classify_boundary(tcx, base_def.did()) != BoundaryKind::None
        || crate::jir::classify::unsupported_export_boundary_reason(tcx, base_ty).is_some()
    {
        return None;
    }
    let variant = base_def.non_enum_variant();
    let is_tuple_struct = !variant.fields.is_empty()
        && variant
            .fields
            .iter()
            .enumerate()
            .all(|(i, f)| f.name.as_str() == i.to_string());
    if is_tuple_struct {
        return None;
    }

    if let Some(existing) = state.resolved_names.get(&wrapper_ty) {
        return Some(existing.clone());
    }
    let preferred = ts_short_name(tcx, base_ty);
    let name = state.claim_name(wrapper_ty, preferred);
    state.resolved_names.insert(wrapper_ty, name.clone());
    state.reserve_pending_decl(&name);

    let schema = crate::naming::export_schema(tcx, base_def.did());
    let ctx = VariantFieldsCtx {
        def_id: base_def.did(),
        flavor: AdtFlavor::Struct,
        args: base_args,
        depth,
        mode: state.mode.with_schema(schema.as_ref()),
    };
    let (members, js_keys) = render_variant_fields_with_keys(state, &ctx, variant);
    let raw_ext_ts = ts_type(state, ext_ty, depth + 1);
    let ext_ts = format_ts_intersection_spacing(&raw_ext_ts);

    let raw_body = format_struct_omit_ext_body(&members, &js_keys, &ext_ts);
    let body = attach_def_docs(tcx, base_def.did(), state.mode, raw_body);
    state.define_decl(&name, body);
    register_interface_ts_deps(state, def_id, args, depth);
    Some(name)
}

/// Renders a `#[js_opaque]` ADT's TypeScript representation, hoisting structural `#[js_interface]`
/// shapes (including generic interfaces) into named exported aliases, substituting concrete
/// generic type arguments into inline `ts = "..."` templates, and disambiguating generic branded
/// handles.
fn render_opaque_ts<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    def_id: DefId,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) -> Option<String> {
    let opaque = opaque_handle(state.tcx, def_id)?;
    if let Some(ts_import) = crate::naming::eval_str_const(
        state.tcx,
        def_id,
        mires_marker_abi::export::OPAQUE_TS_IMPORT_CONST_NAME,
    ) {
        if !ts_import.is_empty() {
            state.type_imports.insert(ts_import);
        }
    }
    match opaque {
        OpaqueTs::Explicit(template) => Some(render_explicit_opaque_ts(
            state, ty, def_id, args, depth, template,
        )),
        OpaqueTs::Branded(preferred) => {
            Some(render_branded_opaque_ts(state, ty, def_id, args, preferred))
        }
    }
}

fn render_explicit_opaque_ts<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    def_id: DefId,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
    template: String,
) -> String {
    let type_args: Vec<Ty<'tcx>> = args.types().collect();
    let is_js_export = state.mode.is_js_export();
    if type_args.is_empty() {
        // Structural object types (such as those synthesized by `#[js_interface]` or
        // `#[js_interface(extends = ...)]`) are emitted as named exported TypeScript aliases on
        // `#[js_export]` boundaries so TS consumers can `import type { CounterProps }` cleanly
        // instead of repeating inline object shapes at every call site.
        if is_js_export && is_structural_interface_template(&template) {
            return match state.claim_nominal_name(ty) {
                NameClaim::Existing(name) => name,
                NameClaim::Fresh(name) => {
                    state.define_decl(&name, template);
                    register_interface_ts_deps(state, def_id, args, depth);
                    name
                }
            };
        }
        if is_js_export {
            register_interface_ts_deps(state, def_id, args, depth);
        }
        return template;
    }

    let param_names = opaque_type_param_names(state.tcx, def_id, args);
    if is_js_export && param_names.len() == type_args.len() {
        if let Some((base_idx, ext_idx)) = parse_struct_omit_ext_template(&template, &param_names) {
            if let Some(name) = render_struct_omit_ext(
                state,
                ty,
                def_id,
                args,
                type_args[base_idx],
                type_args[ext_idx],
                depth,
            ) {
                return name;
            }
        }
    }
    if is_js_export
        && is_structural_interface_template(&template)
        && param_names.len() == type_args.len()
        && param_names.iter().all(|name| !name.is_empty())
    {
        if let Some(existing) = state.resolved_names.get(&ty).cloned() {
            return existing;
        }
        let base = sanitize_ts_type_ident(pascal_ident(state.tcx.item_name(def_id).as_str()));
        // Visit every concrete type argument so referenced types (such as `Item` in
        // `ListProps<Item>`) are registered in `state.types`.
        let rendered_args: Vec<String> = type_args
            .iter()
            .map(|arg_ty| ts_type(state, *arg_ty, depth + 1))
            .collect();
        let decl = generic_interface_decl(&base, &template, &param_names, &rendered_args);
        state.types.entry(decl.decl_key).or_insert_with(|| {
            DeclSlot::Defined(DtsTypeDecl {
                exported: true,
                body: decl.body,
            })
        });
        state.resolved_names.insert(ty, decl.call_ref.clone());
        register_interface_ts_deps(state, def_id, args, depth);
        return decl.call_ref;
    }

    if is_js_export {
        register_interface_ts_deps(state, def_id, args, depth);
    }
    let mut rendered: Vec<Option<String>> = vec![None; type_args.len()];
    substitute_opaque_ts_with(&template, &param_names, |idx| {
        if let Some(existing) = &rendered[idx] {
            return existing.clone();
        }
        let ts = ts_type(state, type_args[idx], depth + 1);
        rendered[idx] = Some(ts.clone());
        ts
    })
}

fn render_branded_opaque_ts<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    def_id: DefId,
    args: ty::GenericArgs<'tcx>,
    preferred: String,
) -> String {
    let name = if args.types().next().is_none() {
        let existing_same_def = state
            .name_owners
            .get(&preferred)
            .is_some_and(|owner| matches!(owner.kind(), ty::Adt(d, _) if d.did() == def_id));
        let chosen = if existing_same_def {
            preferred
        } else {
            state.claim_name(ty, preferred)
        };
        state.resolved_names.insert(ty, chosen.clone());
        chosen
    } else {
        match state.claim_nominal_name(ty) {
            NameClaim::Existing(chosen) => return chosen,
            NameClaim::Fresh(chosen) => chosen,
        }
    };
    state.define_decl(&name, format!("{{ readonly __{name}: unique symbol }}"));
    name
}

/// Collects the Rust generic type parameter names on `def_id`, aligned 1-to-1 with `args.types()`.
fn opaque_type_param_names<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
    args: ty::GenericArgs<'tcx>,
) -> Vec<String> {
    let generics = tcx.generics_of(def_id);
    let mut names = Vec::new();
    for (idx, arg) in args.iter().enumerate() {
        if matches!(arg.kind(), ty::GenericArgKind::Type(_)) {
            let name = if idx < generics.count() {
                let param = generics.param_at(idx, tcx);
                if matches!(param.kind, ty::GenericParamDefKind::Type { .. }) {
                    param.name.as_str().to_owned()
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            names.push(name);
        }
    }
    names
}

/// Substitutes positional placeholders (`{0}`, `{1}`, …) and standalone Rust type-parameter
/// identifiers inside an explicit `#[js_opaque(ts = "...")]` template in a single lexical pass.
///
/// Identifiers inside string/template literals (`"..."`, `'...'`, `` `...` ``), member/namespace
/// segments preceded by `.` (such as `JSX.Element`), and property/parameter keys followed by `:`
/// or `?:` (outside conditional-type `? T :` branches) are left untouched.
fn substitute_opaque_ts_with<S: AsRef<str>>(
    template: &str,
    param_names: &[S],
    mut render: impl FnMut(usize) -> String,
) -> String {
    let bytes = template.as_bytes();
    let len = template.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;

    while i < len {
        let ch = template[i..].chars().next().expect("i < template.len()");
        // String / template literals: copy verbatim (respecting backslash escapes).
        if matches!(ch, '"' | '\'' | '`') {
            let quote = ch as u8;
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i < len {
                        let escaped = template[i..].chars().next().expect("i < len");
                        i += escaped.len_utf8();
                    }
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                let next = template[i..].chars().next().expect("i < len");
                i += next.len_utf8();
            }
            out.push_str(&template[start..i]);
            continue;
        }

        // Positional placeholder `{0}`, `{1}`, ...
        if ch == '{' {
            if let Some((idx, end)) = parse_positional_placeholder(template, i) {
                if idx < param_names.len() {
                    out.push_str(&render(idx));
                    i = end;
                    continue;
                }
            }
            out.push('{');
            i += 1;
            continue;
        }

        // Numeric literal token (e.g. `1n`, `0xff`, `1e5`): copy verbatim so suffixes like `n` or
        // `x` are never misread as standalone generic parameter identifiers.
        if ch.is_ascii_digit() {
            let start = i;
            while i < len {
                let c = bytes[i];
                if c.is_ascii_alphanumeric() || c == b'_' {
                    i += 1;
                } else {
                    break;
                }
            }
            out.push_str(&template[start..i]);
            continue;
        }

        // TypeScript identifier token.
        if is_ts_ident_start(ch) {
            let start = i;
            i += ch.len_utf8();
            while i < len {
                let next = template[i..].chars().next().expect("i < len");
                if is_ts_ident_continue(next) {
                    i += next.len_utf8();
                } else {
                    break;
                }
            }
            let ident = &template[start..i];
            if !is_protected_ts_ident(template, start, i) {
                if let Some(param_idx) = param_names
                    .iter()
                    .position(|name| !name.as_ref().is_empty() && name.as_ref() == ident)
                {
                    out.push_str(&render(param_idx));
                    continue;
                }
            }
            out.push_str(ident);
            continue;
        }

        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Parses a `{<digits>}` positional placeholder starting at `open_brace`, returning `(index, end)`.
fn parse_positional_placeholder(template: &str, open_brace: usize) -> Option<(usize, usize)> {
    let bytes = template.as_bytes();
    let mut j = open_brace + 1;
    let digits_start = j;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
    }
    if j == digits_start || j >= bytes.len() || bytes[j] != b'}' {
        return None;
    }
    let idx = template[digits_start..j].parse::<usize>().ok()?;
    Some((idx, j + 1))
}

/// Whether the identifier token at `start..end` is in a non-type-reference position (member segment
/// after `.`, or property/parameter/label key before `:` or `?:`) and must not be substituted.
fn is_protected_ts_ident(template: &str, start: usize, end: usize) -> bool {
    let before = template[..start].trim_end();
    // Member / namespace access like `JSX.Element` or `Ns.T` (but NOT rest/spread `...T`).
    if before.ends_with('.') && !before.ends_with("..") {
        return true;
    }
    let after = template[end..].trim_start();
    // Optional property / parameter / tuple-label key like `{ T?: string }` or `(T?: number) => void`.
    if after
        .strip_prefix('?')
        .is_some_and(|rest| rest.trim_start().starts_with(':'))
    {
        return true;
    }
    // Property / parameter / tuple-label key like `{ T: string }` or `(T: number) => void`,
    // while still substituting conditional-type true branches like `Cond ? T : U`.
    if after.starts_with(':') && !before.ends_with('?') {
        return true;
    }
    false
}

fn is_ts_ident_start(ch: char) -> bool {
    ch == '_' || ch == '$' || ch.is_alphabetic()
}

fn is_ts_ident_continue(ch: char) -> bool {
    ch == '_' || ch == '$' || ch.is_alphanumeric()
}

/// Evaluates `#[js_opaque]`'s hidden `__MIRES_TS_TYPE: &'static str` associated constant on
/// `def_id`, if present.
///
/// Checked before [`ts_struct`] so a `#[js_opaque]` `#[repr(transparent)]` wrapper around
/// `HostHandle` never peels down to `number`.
fn opaque_handle(tcx: TyCtxt<'_>, def_id: DefId) -> Option<OpaqueTs> {
    let text =
        crate::naming::eval_str_const(tcx, def_id, mires_marker_abi::export::OPAQUE_TS_CONST_NAME)?;
    if text.is_empty() {
        let name = sanitize_ts_type_ident(pascal_ident(tcx.item_name(def_id).as_str()));
        Some(OpaqueTs::Branded(name))
    } else {
        Some(OpaqueTs::Explicit(text))
    }
}

/// Per-ADT rendering mode pairing [`DtsRenderMode`] with an optional unified export schema
/// (present only under [`AdtRenderMode::JsExport`], never under [`AdtRenderMode::Raw`]).
#[derive(Clone, Copy)]
enum AdtRenderMode<'a> {
    /// Raw internal Rust-to-JS value model (never applies `#[js_export]` wire schemas).
    Raw,
    /// Marshaled `#[js_export]` boundary surface with its optional unified export schema.
    JsExport {
        schema: Option<&'a ExportSchemaWire>,
    },
}

/// Whether a variant belongs to a struct or an enum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AdtFlavor {
    Struct,
    Enum,
}

impl AdtFlavor {
    fn is_enum(self) -> bool {
        matches!(self, Self::Enum)
    }
}

/// Whether a Rust field's type is `Option<T>` (making the JS property optional on export).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FieldNullability {
    Required,
    Option,
}

/// Exported struct/variant field descriptor handed to [`schema_field_member`].
struct ExportFieldSpec<'a> {
    variant: Option<&'a str>,
    rust_field: &'a str,
    default_key: &'a str,
    nullability: FieldNullability,
    ty_ts: &'a str,
}

/// Context shared when rendering the fields of a struct or enum variant into TypeScript object
/// members.
struct VariantFieldsCtx<'a, 'tcx> {
    def_id: DefId,
    flavor: AdtFlavor,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
    mode: AdtRenderMode<'a>,
}

/// Renders all visible fields of `variant` for `.d.ts`, honoring unified `ExportSchemaWire`
/// directives (`skip`, `default`, `skip_if_none`, wire renames, and JSON-quoted keys) and
/// forwarding `///` field doc comments on `#[js_export]` boundaries.
fn render_variant_fields<'tcx>(
    state: &mut DtsState<'tcx>,
    ctx: &VariantFieldsCtx<'_, 'tcx>,
    variant: &ty::VariantDef,
) -> Vec<DocumentedText> {
    render_variant_fields_with_keys(state, ctx, variant).0
}

/// Like [`render_variant_fields`], also returning each emitted member's unquoted JS property key
/// in lockstep order (used for `Omit<Ext, "k1" | "k2">` on extended component props).
fn render_variant_fields_with_keys<'tcx>(
    state: &mut DtsState<'tcx>,
    ctx: &VariantFieldsCtx<'_, 'tcx>,
    variant: &ty::VariantDef,
) -> (Vec<DocumentedText>, Vec<String>) {
    let tcx = state.tcx;
    let variant_opt = ctx.flavor.is_enum().then(|| variant.name.as_str());
    let direction = state.direction;
    let mut members = Vec::with_capacity(variant.fields.len());
    let mut js_keys = Vec::with_capacity(variant.fields.len());
    for (field_idx, field) in variant.fields.iter_enumerated() {
        let rust_field = field.name.as_str();
        match ctx.mode {
            AdtRenderMode::JsExport { schema } => {
                let flags = schema.map_or(ExportFieldFlags::NONE, |schema| {
                    schema.field_flags(variant_opt, rust_field)
                });
                if flags.is_skip() {
                    continue;
                }
                let rust_field_ty = tcx
                    .normalize_erasing_regions(crate::value::typing_env(), field.ty(tcx, ctx.args));
                let default_key = crate::naming::Namer::field_name(variant, field_idx);
                let arg_names = schema.and_then(|s| s.field_arg_names(variant_opt, rust_field));
                let (nullability, ty_ts) = if let Some(inner) = option_inner_ty(tcx, rust_field_ty)
                {
                    (
                        FieldNullability::Option,
                        ts_type_with_callback_args(state, inner, ctx.depth + 1, arg_names),
                    )
                } else {
                    (
                        FieldNullability::Required,
                        ts_type_with_callback_args(state, rust_field_ty, ctx.depth + 1, arg_names),
                    )
                };
                let spec = ExportFieldSpec {
                    variant: variant_opt,
                    rust_field,
                    default_key: &default_key,
                    nullability,
                    ty_ts: &ty_ts,
                };
                if let Some((key, member)) = schema_field_member_with_key(schema, &spec, direction)
                {
                    js_keys.push(key.to_owned());
                    members.push(DocumentedText {
                        docs: extract_def_docs(tcx, field.did),
                        text: member,
                    });
                }
            }
            AdtRenderMode::Raw => {
                let rust_field_ty = tcx
                    .normalize_erasing_regions(crate::value::typing_env(), field.ty(tcx, ctx.args));
                let raw_rename = crate::naming::raw_internal_field_rename(
                    tcx,
                    ctx.def_id,
                    ctx.flavor.is_enum(),
                    variant,
                    field_idx,
                );
                let field_name = raw_rename
                    .as_deref()
                    .map(format_ts_prop_key)
                    .unwrap_or_else(|| rust_field.to_owned());
                let field_ty = ts_type(state, rust_field_ty, ctx.depth + 1);
                js_keys.push(raw_rename.unwrap_or_else(|| rust_field.to_owned()));
                members.push(DocumentedText {
                    docs: Vec::new(),
                    text: format!("{field_name}: {field_ty}"),
                });
            }
        }
    }
    (members, js_keys)
}

/// Formats one exported struct/variant field member according to `schema` (`skip`, `default`,
/// `skip_if_none`, wire renames, and quoted non-identifier property keys) and `direction`.
///
/// Without `skip_if_none`, runtime serialization always emits `{ key: undefined }` as an own
/// property for `Option::None`. Under TypeScript `--exactOptionalPropertyTypes`, `key?: T`
/// forbids `undefined` values on present own properties, so non-`skip_if_none` `Option<T>` fields
/// render `key?: T | undefined` consistently across input and output positions.
#[cfg(test)]
fn schema_field_member(
    schema: Option<&ExportSchemaWire>,
    field: &ExportFieldSpec<'_>,
    direction: DtsDirection,
) -> Option<String> {
    schema_field_member_with_key(schema, field, direction).map(|(_, member)| member)
}

fn schema_field_member_with_key<'a>(
    schema: Option<&'a ExportSchemaWire>,
    field: &ExportFieldSpec<'a>,
    direction: DtsDirection,
) -> Option<(&'a str, String)> {
    let flags = schema.map_or(ExportFieldFlags::NONE, |s| {
        s.field_flags(field.variant, field.rust_field)
    });
    if flags.is_skip() {
        return None;
    }
    let key = schema
        .and_then(|s| s.field_js_name(field.variant, field.rust_field))
        .unwrap_or(field.default_key);
    let formatted_key = format_ts_prop_key(key);
    let member = match field.nullability {
        FieldNullability::Option => {
            if flags.skip_if_none() {
                format!("{formatted_key}?: {}", field.ty_ts)
            } else {
                let nullable_ty = ts_type_with_undefined(field.ty_ts);
                format!("{formatted_key}?: {nullable_ty}")
            }
        }
        FieldNullability::Required => {
            if direction.default_field_is_optional() && flags.is_default() {
                format!("{formatted_key}?: {}", field.ty_ts)
            } else {
                format!("{formatted_key}: {}", field.ty_ts)
            }
        }
    };
    Some((key, member))
}

fn attach_def_docs(tcx: TyCtxt<'_>, def_id: DefId, mode: DtsRenderMode, body: String) -> String {
    if !mode.is_js_export() {
        return body;
    }
    let docs = extract_def_docs(tcx, def_id);
    match format_jsdoc_block(&docs, "") {
        Some(jsdoc) => format!("{jsdoc}\n{body}"),
        None => body,
    }
}

fn render_tuple_struct_body<'tcx>(
    state: &mut DtsState<'tcx>,
    variant: &ty::VariantDef,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
    schema: Option<&ExportSchemaWire>,
) -> String {
    let tcx = state.tcx;
    let mut elem_types = Vec::with_capacity(variant.fields.len());
    for field in &variant.fields {
        let rust_field = field.name.as_str();
        let flags = schema.map_or(ExportFieldFlags::NONE, |s| s.field_flags(None, rust_field));
        if flags.is_skip() {
            continue;
        }
        let rust_field_ty =
            tcx.normalize_erasing_regions(crate::value::typing_env(), field.ty(tcx, args));
        let arg_names = schema.and_then(|s| s.field_arg_names(None, rust_field));
        elem_types.push(ts_type_with_callback_args(
            state,
            rust_field_ty,
            depth + 1,
            arg_names,
        ));
    }
    if variant.fields.len() == 1 {
        elem_types
            .into_iter()
            .next()
            .unwrap_or_else(|| "undefined".to_owned())
    } else {
        format!("[{}]", elem_types.join(", "))
    }
}

/// A struct, as an object type keyed by field name.
fn ts_struct<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    def: ty::AdtDef<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) -> String {
    let tcx = state.tcx;
    let variant = def.non_enum_variant();
    // A `repr(transparent)` struct IS its single non-ZST field in the value model.
    if def.repr().transparent() {
        if let Some(field_ty) = crate::value::transparent_field(tcx, ty) {
            return ts_type(state, field_ty, depth + 1);
        }
    }
    let name = match state.claim_nominal_name(ty) {
        NameClaim::Existing(name) => return name,
        NameClaim::Fresh(name) => name,
    };
    // Registered before the fields are walked, so a struct that mentions itself terminates.
    state.reserve_pending_decl(&name);
    let schema = state
        .mode
        .is_js_export()
        .then(|| crate::naming::export_schema(tcx, def.did()))
        .flatten();
    let is_tuple_struct = state.mode.is_js_export()
        && !variant.fields.is_empty()
        && variant
            .fields
            .iter()
            .enumerate()
            .all(|(i, f)| f.name.as_str() == i.to_string());
    let raw_body = if is_tuple_struct {
        render_tuple_struct_body(state, variant, args, depth, schema.as_ref())
    } else {
        let ctx = VariantFieldsCtx {
            def_id: def.did(),
            flavor: AdtFlavor::Struct,
            args,
            depth,
            mode: state.mode.with_schema(schema.as_ref()),
        };
        let members = render_variant_fields(state, &ctx, variant);
        object_with_docs(&members)
    };
    let body = attach_def_docs(tcx, def.did(), state.mode, raw_body);
    state.define_decl(&name, body);
    name
}

/// Quotes an arbitrary string as a valid JSON / TypeScript string literal.
fn quote_ts_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// Formats a TypeScript object property name, quoting keys that are not plain JS identifiers
/// (for example `kebab-case` names such as `"first-name"`).
fn format_ts_prop_key(name: &str) -> String {
    let mut bytes = name.bytes();
    let is_plain_ident = bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || matches!(b, b'_' | b'$'))
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$'));
    if is_plain_ident {
        name.to_owned()
    } else {
        quote_ts_string(name)
    }
}

/// An object type, written `{}` when empty, single-line `{ a: T; b: U }` when undocumented, or
/// multi-line with JSDoc comments when any field carries `///` documentation.
fn object_with_docs(members: &[DocumentedText]) -> String {
    if members.is_empty() {
        return "{}".to_owned();
    }
    let has_docs = members.iter().any(|m| !m.docs.is_empty());
    if !has_docs {
        let joined: Vec<&str> = members.iter().map(|m| m.text.as_str()).collect();
        return format!("{{ {} }}", joined.join("; "));
    }
    let mut out = String::from("{\n");
    for member in members {
        if let Some(jsdoc) = format_jsdoc_block(&member.docs, "  ") {
            out.push_str(&jsdoc);
            out.push('\n');
        }
        let _ = writeln!(out, "  {};", member.text);
    }
    out.push('}');
    out
}

/// Resolves the TypeScript discriminant literal name for an enum variant, honoring
/// `ExportSchemaWire::variant_js_name` on `#[js_export]` boundaries.
fn resolve_enum_variant_name<'a>(mode: AdtRenderMode<'a>, rust_variant: &'a str) -> &'a str {
    match mode {
        AdtRenderMode::JsExport { schema: Some(s) } => {
            s.variant_js_name(rust_variant).unwrap_or(rust_variant)
        }
        AdtRenderMode::JsExport { schema: None } | AdtRenderMode::Raw => rust_variant,
    }
}

fn ts_number_enum<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    def: ty::AdtDef<'tcx>,
    width: mires_object::jir::types::IntWidth,
    signed: bool,
) -> String {
    if !state.mode.is_js_export() {
        return if width.bits() >= 64 {
            "bigint".to_owned()
        } else {
            "number".to_owned()
        };
    }
    let name = match state.claim_nominal_name(ty) {
        NameClaim::Existing(name) => return name,
        NameClaim::Fresh(name) => name,
    };
    let tcx = state.tcx;
    let arms: Vec<DocumentedText> = def
        .variants()
        .iter_enumerated()
        .map(|(v_idx, variant)| {
            let lit = match ty.discriminant_for_variant(tcx, v_idx) {
                Some(discr) => format_int_discriminant(discr.val, width, signed),
                None => v_idx.as_usize().to_string(),
            };
            DocumentedText {
                docs: extract_def_docs(tcx, variant.def_id),
                text: lit,
            }
        })
        .collect();
    let raw_body = format_union_arms(&arms);
    let body = attach_def_docs(tcx, def.did(), state.mode, raw_body);
    state.define_decl(&name, body);
    name
}

/// An enum, as whatever its runtime representation is.
fn ts_enum<'tcx>(
    state: &mut DtsState<'tcx>,
    ty: Ty<'tcx>,
    def: ty::AdtDef<'tcx>,
    args: ty::GenericArgs<'tcx>,
    depth: u32,
) -> String {
    let tcx = state.tcx;
    let Some(repr) = jir_enum_repr(tcx, ty) else {
        return "unknown".to_owned();
    };
    if def.variants().is_empty() {
        return "never".to_owned();
    }
    let fieldless = match repr {
        // A `repr(int)` fieldless enum IS its integer discriminant. On `#[js_export]` boundaries,
        // emit a named numeric literal union (`0 | 1 | 2` or `0n | 1n` for 64-bit) so TypeScript
        // callers get exact discriminant narrowing.
        WireEnumRepr::Number { width, signed } => {
            return ts_number_enum(state, ty, def, width, signed);
        }
        // A coroutine's states have no names to spell, so its tag is an index.
        WireEnumRepr::State => return format!("{{ {TAG}: number }}"),
        WireEnumRepr::Tag { fieldless } => fieldless,
    };

    let name = match state.claim_nominal_name(ty) {
        NameClaim::Existing(name) => return name,
        NameClaim::Fresh(name) => name,
    };
    state.reserve_pending_decl(&name);

    let schema = state
        .mode
        .is_js_export()
        .then(|| crate::naming::export_schema(tcx, def.did()))
        .flatten();
    let mode = state.mode.with_schema(schema.as_ref());
    let ctx = VariantFieldsCtx {
        def_id: def.did(),
        flavor: AdtFlavor::Enum,
        args,
        depth,
        mode,
    };
    let arms: Vec<DocumentedText> = def
        .variants()
        .iter()
        .map(|variant| {
            let variant_js = resolve_enum_variant_name(mode, variant.name.as_str());
            let v_docs = if state.mode.is_js_export() {
                extract_def_docs(tcx, variant.def_id)
            } else {
                Vec::new()
            };
            // A wholly fieldless enum is the bare string; a mixed one keeps the object form even
            // for its empty variants, because such a value has to have an identity to write
            // through.
            if fieldless {
                return DocumentedText {
                    docs: v_docs,
                    text: quote_ts_string(variant_js),
                };
            }
            let mut members = vec![DocumentedText {
                docs: Vec::new(),
                text: format_enum_tag_member(mode, variant_js),
            }];
            members.extend(render_variant_fields(state, &ctx, variant));
            DocumentedText {
                docs: v_docs,
                text: object_with_docs(&members),
            }
        })
        .collect();
    let raw_body = format_union_arms(&arms);
    let body = attach_def_docs(tcx, def.did(), state.mode, raw_body);
    state.define_decl(&name, body);
    name
}

/// Formats union arms single-line (`"A" | "B"`) when no arm carries JSDoc or multi-line blocks,
/// and multi-line with JSDoc comments above each documented variant arm otherwise.
fn format_union_arms(arms: &[DocumentedText]) -> String {
    let has_docs_or_multiline = arms
        .iter()
        .any(|arm| !arm.docs.is_empty() || arm.text.contains('\n'));
    if !has_docs_or_multiline {
        let joined: Vec<&str> = arms.iter().map(|arm| arm.text.as_str()).collect();
        return joined.join(" | ");
    }
    let mut out = String::new();
    for arm in arms {
        out.push('\n');
        if let Some(jsdoc) = format_jsdoc_block(&arm.docs, "  ") {
            out.push_str(&jsdoc);
            out.push('\n');
        }
        let indented = arm.text.replace('\n', "\n  ");
        let _ = write!(out, "  | {indented}");
    }
    out
}

/// Formats the discriminant property member of a tagged enum variant for `.d.mts`.
///
/// On `#[js_export]` boundaries, a custom `#[js_export(tag = "..")]` / `#[js(tag = "..")]` key
/// overrides `"TAG"`; raw exports always keep `"TAG"`.
fn format_enum_tag_member(mode: AdtRenderMode<'_>, variant_name: &str) -> String {
    let tag_prop = match mode {
        AdtRenderMode::JsExport { schema: Some(s) } => s
            .tag()
            .filter(|tag| !tag.is_empty() && *tag != TAG)
            .unwrap_or(TAG),
        AdtRenderMode::JsExport { schema: None } | AdtRenderMode::Raw => TAG,
    };
    format!(
        "{}: {}",
        format_ts_prop_key(tag_prop),
        quote_ts_string(variant_name)
    )
}

/// Ensures a TypeScript type identifier is non-empty and does not start with an ASCII digit.
fn sanitize_ts_type_ident(raw: String) -> String {
    if raw.is_empty() || raw.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("T{raw}")
    } else {
        raw
    }
}

/// Converts an arbitrary Rust identifier or path string into a PascalCase TypeScript fragment.
fn pascal_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut fresh = true;
    for character in raw.chars() {
        match character.is_ascii_alphanumeric() {
            true => {
                out.push(match fresh {
                    true => character.to_ascii_uppercase(),
                    false => character,
                });
                fresh = false;
            }
            false => fresh = true,
        }
    }
    out
}

/// Clean short TypeScript name for a `#[js_export]` type: the item's own ident plus PascalCase
/// generic type arguments (e.g. `shared::TaskItem` -> `TaskItem`, `Page<User>` -> `PageUser`).
fn ts_short_name<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> String {
    sanitize_ts_type_ident(ts_short_fragment(tcx, ty, 0))
}

fn ts_short_fragment<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>, depth: u32) -> String {
    if depth > MAX_DEPTH {
        return "Unknown".to_owned();
    }
    match ty.kind() {
        ty::Adt(def, args) => {
            let custom_name = crate::naming::export_schema(tcx, def.did())
                .and_then(|s| s.js_name().map(str::to_owned));
            let mut out =
                custom_name.unwrap_or_else(|| pascal_ident(tcx.item_name(def.did()).as_str()));
            for arg in args.types() {
                out.push_str(&ts_short_fragment(tcx, arg, depth + 1));
            }
            out
        }
        ty::Ref(_, pointee, _) => ts_short_fragment(tcx, pointee, depth + 1),
        ty::Slice(elem) => format!("Slice{}", ts_short_fragment(tcx, elem, depth + 1)),
        ty::Array(elem, _) => format!("Array{}", ts_short_fragment(tcx, elem, depth + 1)),
        ty::Tuple(fields) if fields.is_empty() => "Unit".to_owned(),
        ty::Tuple(fields) => {
            let mut out = String::from("Tuple");
            for field in fields.iter() {
                out.push_str(&ts_short_fragment(tcx, field, depth + 1));
            }
            out
        }
        _ => pascal_ident(&rustc_middle::ty::print::with_no_trimmed_paths!(format!(
            "{ty}"
        ))),
    }
}

/// The TypeScript name for a named type: its full Rust path, with everything TypeScript will not
/// take replaced. Used for raw exports and as the collision fallback for short names.
fn ts_name<'tcx>(_tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> String {
    let printed = rustc_middle::ty::print::with_no_trimmed_paths!(format!("{ty}"));
    sanitize_ts_type_ident(pascal_ident(&printed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn substitute_opaque_ts(template: &str, params: &[(&str, &str)]) -> String {
        let names: Vec<&str> = params.iter().map(|(name, _)| *name).collect();
        substitute_opaque_ts_with(template, &names, |idx| params[idx].1.to_owned())
    }

    #[test]
    fn substitutes_named_and_positional_opaque_type_params() {
        assert_eq!(
            substitute_opaque_ts("Signal<T>", &[("T", "number")]),
            "Signal<number>"
        );
        assert_eq!(
            substitute_opaque_ts("Record<K, V>", &[("K", "string"), ("V", "User")]),
            "Record<string, User>"
        );
        assert_eq!(
            substitute_opaque_ts("Accessor<{0}>", &[("T", "number")]),
            "Accessor<number>"
        );
        assert_eq!(
            substitute_opaque_ts("Map<{0}, {1}>", &[("K", "string"), ("V", "boolean")]),
            "Map<string, boolean>"
        );
        assert_eq!(
            substitute_opaque_ts("Pair<{0}, V>", &[("K", "string"), ("V", "number")]),
            "Pair<string, number>"
        );
        assert_eq!(
            substitute_opaque_ts("[() => T, (next: T) => void]", &[("T", "User")]),
            "[() => User, (next: User) => void]"
        );
    }

    #[test]
    fn preserves_longer_identifiers_member_paths_and_string_literals() {
        // Substring `T` inside `HTMLElement` or identifier-adjacent tokens must remain untouched.
        assert_eq!(
            substitute_opaque_ts("HTMLElement", &[("T", "number")]),
            "HTMLElement"
        );
        assert_eq!(
            substitute_opaque_ts("$T | T$ | _T | T_ | T1 | T", &[("T", "number")]),
            "$T | T$ | _T | T_ | T1 | number"
        );
        // Member / namespace segment after `.` must remain untouched.
        assert_eq!(
            substitute_opaque_ts("JSX.Element", &[("Element", "number")]),
            "JSX.Element"
        );
        assert_eq!(
            substitute_opaque_ts("Ns.T | T", &[("T", "string")]),
            "Ns.T | string"
        );
        // String / template literals must remain untouched, including escaped quotes.
        assert_eq!(substitute_opaque_ts("\"T\"", &[("T", "number")]), "\"T\"");
        assert_eq!(
            substitute_opaque_ts(
                "Record<\"T\", T> | 'T' | `T` | \"a\\\"T\" | \"{0}\"",
                &[("T", "number")]
            ),
            "Record<\"T\", number> | 'T' | `T` | \"a\\\"T\" | \"{0}\""
        );
        // Numeric literal suffixes must not match parameter names.
        assert_eq!(
            substitute_opaque_ts("1n | 0xff | n", &[("n", "string"), ("x", "boolean")]),
            "1n | 0xff | string"
        );
    }

    #[test]
    fn preserves_property_keys_while_substituting_types_and_conditionals() {
        assert_eq!(
            substitute_opaque_ts(
                "{ T: T; K?: V; readonly V: K }",
                &[("T", "number"), ("K", "string"), ("V", "boolean")]
            ),
            "{ T: number; K?: boolean; readonly V: string }"
        );
        assert_eq!(
            substitute_opaque_ts("(T: T, K?: K) => T", &[("T", "number"), ("K", "string")]),
            "(T: number, K?: string) => number"
        );
        assert_eq!(
            substitute_opaque_ts(
                "T extends string ? T : U",
                &[("T", "string"), ("U", "number")]
            ),
            "string extends string ? string : number"
        );
        assert_eq!(
            substitute_opaque_ts("[...T]", &[("T", "string[]")]),
            "[...string[]]"
        );
    }

    #[test]
    fn single_pass_prevents_double_substitution_and_keeps_out_of_bounds_placeholders() {
        // Substituting `T` -> `U` must not subsequently replace that `U` with `number`.
        assert_eq!(
            substitute_opaque_ts("Foo<T, U>", &[("T", "U"), ("U", "number")]),
            "Foo<U, number>"
        );
        assert_eq!(
            substitute_opaque_ts("Pair<{0}, U>", &[("T", "U"), ("U", "number")]),
            "Pair<U, number>"
        );
        // Out-of-bounds positional placeholders stay verbatim; object `{0: T}` is not a placeholder.
        assert_eq!(
            substitute_opaque_ts("Pair<{0}, {2}>", &[("T", "string"), ("U", "number")]),
            "Pair<string, {2}>"
        );
        assert_eq!(
            substitute_opaque_ts("{0: T}", &[("T", "number")]),
            "{0: number}"
        );
    }

    #[test]
    fn lazy_renderer_only_evaluates_referenced_params() {
        let mut calls = Vec::new();
        let out = substitute_opaque_ts_with("HTMLElement", &["T"], |idx| {
            calls.push(idx);
            "number".to_owned()
        });
        assert_eq!(out, "HTMLElement");
        assert!(calls.is_empty());
    }

    #[test]
    fn custom_enum_tag_applies_only_to_js_exports() {
        let with_tag =
            |tag: &str| ExportSchemaWire::for_enum(Some(tag.to_owned()), Vec::new(), Vec::new());
        let kind_schema = with_tag("kind");
        let type_schema = with_tag("type");
        let empty_schema = with_tag("");
        let default_schema = with_tag("TAG");

        assert_eq!(
            format_enum_tag_member(
                DtsRenderMode::JsExport.with_schema(Some(&kind_schema)),
                "Submitted",
            ),
            "kind: \"Submitted\""
        );
        assert_eq!(
            format_enum_tag_member(
                DtsRenderMode::JsExport.with_schema(Some(&type_schema)),
                "Cancelled",
            ),
            "type: \"Cancelled\""
        );
        // Default / absent / empty / "TAG" fall back to `"TAG"`.
        assert_eq!(
            format_enum_tag_member(DtsRenderMode::JsExport.with_schema(None), "Submitted"),
            "TAG: \"Submitted\""
        );
        assert_eq!(
            format_enum_tag_member(
                DtsRenderMode::JsExport.with_schema(Some(&empty_schema)),
                "Submitted",
            ),
            "TAG: \"Submitted\""
        );
        assert_eq!(
            format_enum_tag_member(
                DtsRenderMode::JsExport.with_schema(Some(&default_schema)),
                "Submitted",
            ),
            "TAG: \"Submitted\""
        );
        // Raw exports always keep `"TAG"`, and ignore any passed schema.
        assert_eq!(
            format_enum_tag_member(
                DtsRenderMode::Raw.with_schema(Some(&kind_schema)),
                "Submitted"
            ),
            "TAG: \"Submitted\""
        );
    }

    #[test]
    fn ts_prop_key_quotes_kebab_case_and_keeps_plain_identifiers_bare() {
        assert_eq!(format_ts_prop_key("count"), "count");
        assert_eq!(format_ts_prop_key("$val_0"), "$val_0");
        assert_eq!(format_ts_prop_key("first-name"), "\"first-name\"");
        assert_eq!(format_ts_prop_key("x-api-key"), "\"x-api-key\"");
        assert_eq!(format_ts_prop_key("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
    }

    #[test]
    fn wave4_host_box_disposable_callback_and_array_parenthesization() {
        let mut types = BTreeMap::new();
        register_host_box_type(&mut types);
        register_host_box_type(&mut types);
        assert_eq!(types.len(), 1);
        assert_eq!(
            types.get("HostBox<T>"),
            Some(&DeclSlot::Defined(DtsTypeDecl {
                exported: true,
                body: "{ readonly __miresHostBox: T }".to_owned(),
            }))
        );

        let cb = format_disposable_callback_ts("(arg0: number, arg1: string) => boolean");
        assert_eq!(
            cb,
            "((arg0: number, arg1: string) => boolean) & { dispose(): void }"
        );
        assert_eq!(
            ts_array_type(cb),
            "(((arg0: number, arg1: string) => boolean) & { dispose(): void })[]"
        );
        assert_eq!(
            ts_array_type("Base & { x: number }".to_owned()),
            "(Base & { x: number })[]"
        );
    }

    #[test]
    fn export_schema_controls_skip_default_variant_renames_and_quoted_keys() {
        use mires_marker_abi::export::{ExportFieldWire, ExportVariantWire};

        let struct_schema = ExportSchemaWire::for_struct(vec![
            ExportFieldWire {
                rust_field: "internal".to_owned(),
                js_name: None,
                flags: ExportFieldFlags::Skip,
            },
            ExportFieldWire {
                rust_field: "view_width".to_owned(),
                js_name: Some("view-width".to_owned()),
                flags: ExportFieldFlags::NONE,
            },
            ExportFieldWire {
                rust_field: "kebab_key".to_owned(),
                js_name: Some("kebab-key".to_owned()),
                flags: ExportFieldFlags::Include {
                    default: true,
                    skip_if_none: false,
                },
            },
            ExportFieldWire {
                rust_field: "label".to_owned(),
                js_name: None,
                flags: ExportFieldFlags::Include {
                    default: false,
                    skip_if_none: true,
                },
            },
        ]);
        let enum_schema = ExportSchemaWire::for_enum(
            Some("event-type".to_owned()),
            vec![ExportVariantWire {
                rust_variant: "ResizeView".to_owned(),
                js_name: "resize-view".to_owned(),
            }],
            Vec::new(),
        );

        let input_field = |rust_field, nullability, ty_ts| {
            schema_field_member(
                Some(&struct_schema),
                &ExportFieldSpec {
                    variant: None,
                    rust_field,
                    default_key: rust_field,
                    nullability,
                    ty_ts,
                },
                DtsDirection::Input,
            )
        };

        // Skipped field is omitted.
        assert_eq!(
            input_field("internal", FieldNullability::Required, "number"),
            None
        );
        // Non-ident key is JSON-quoted.
        assert_eq!(
            input_field("view_width", FieldNullability::Required, "number"),
            Some("\"view-width\": number".to_owned())
        );
        // `default` marks non-Option field optional with quoted key in input position.
        assert_eq!(
            input_field("kebab_key", FieldNullability::Required, "string"),
            Some("\"kebab-key\"?: string".to_owned())
        );
        // `Option<T>` with `skip_if_none` omits the key on `None`, so `field?: T` is exact.
        assert_eq!(
            input_field("label", FieldNullability::Option, "string"),
            Some("label?: string".to_owned())
        );
        // `Option<T>` without `skip_if_none` emits `{ field: undefined }` on `None`, so it must
        // include `| undefined` in both directions for `--exactOptionalPropertyTypes` soundness.
        assert_eq!(
            schema_field_member(
                None,
                &ExportFieldSpec {
                    variant: None,
                    rust_field: "overflow",
                    default_key: "overflow",
                    nullability: FieldNullability::Option,
                    ty_ts: "number",
                },
                DtsDirection::Output,
            ),
            Some("overflow?: number | undefined".to_owned())
        );
        assert_eq!(
            schema_field_member(
                None,
                &ExportFieldSpec {
                    variant: None,
                    rust_field: "overflow",
                    default_key: "overflow",
                    nullability: FieldNullability::Option,
                    ty_ts: "number",
                },
                DtsDirection::Input,
            ),
            Some("overflow?: number | undefined".to_owned())
        );
        // Enum variant rename and custom non-identifier tag key.
        let export_mode = DtsRenderMode::JsExport.with_schema(Some(&enum_schema));
        let variant_js = resolve_enum_variant_name(export_mode, "ResizeView");
        assert_eq!(variant_js, "resize-view");
        assert_eq!(
            resolve_enum_variant_name(AdtRenderMode::Raw, "ResizeView"),
            "ResizeView"
        );
        assert_eq!(
            format_enum_tag_member(export_mode, variant_js),
            "\"event-type\": \"resize-view\""
        );
    }

    #[test]
    fn generic_js_interface_hoists_structural_and_extended_aliases() {
        assert!(is_structural_interface_template(
            "{ items: T[]; onSelect: (arg0: T) => void }"
        ));
        assert!(is_structural_interface_template(
            "BaseProps & { items: T[] }"
        ));
        assert!(!is_structural_interface_template("Signal<T>"));
        assert!(!is_structural_interface_template("{0}"));
        assert!(!is_structural_interface_template("HTMLElement"));

        let decl = generic_interface_decl(
            "ListProps",
            "{ items: T[]; onSelect: (arg0: T) => void }",
            &["T".to_owned()],
            &["Item".to_owned()],
        );
        assert_eq!(decl.decl_key, "ListProps<T>");
        assert_eq!(decl.body, "{ items: T[]; onSelect: (arg0: T) => void }");
        assert_eq!(decl.call_ref, "ListProps<Item>");

        let decl = generic_interface_decl(
            "ChildProps",
            "BaseProps & { items: {0}[]; key: K }",
            &["T".to_owned(), "K".to_owned()],
            &["number".to_owned(), "string".to_owned()],
        );
        assert_eq!(decl.decl_key, "ChildProps<T, K>");
        assert_eq!(decl.body, "BaseProps & { items: T[]; key: K }");
        assert_eq!(decl.call_ref, "ChildProps<number, string>");

        // Verify `register_host_box_type` registers the generic `HostBox<T>` alias identically.
        let mut types = BTreeMap::new();
        register_host_box_type(&mut types);
        assert_eq!(
            types.get("HostBox<T>"),
            Some(&DeclSlot::Defined(DtsTypeDecl {
                exported: true,
                body: "{ readonly __miresHostBox: T }".to_owned(),
            }))
        );
    }

    #[test]
    fn doc_cleaning_jsdoc_formatting_int_discriminants_and_output_defaults() {
        assert_eq!(
            clean_rust_doc_links(
                "See [`crate::auth::User`] and [`User::new`] for [details](crate::auth)."
            ),
            "See `User` and `User::new` for details."
        );
        assert_eq!(
            clean_rust_doc_links("Visit [docs](https://example.com) and [`Foo`]."),
            "Visit [docs](https://example.com) and `Foo`."
        );
        assert_eq!(
            format_jsdoc_block(
                &[
                    "First para.".to_owned(),
                    String::new(),
                    "Second para.".to_owned()
                ],
                "  "
            ),
            Some("  /**\n   * First para.\n   *\n   * Second para.\n   */".to_owned())
        );

        use mires_object::jir::types::IntWidth;
        assert_eq!(format_int_discriminant(0, IntWidth::W8, false), "0");
        assert_eq!(format_int_discriminant(255, IntWidth::W8, true), "-1");
        assert_eq!(format_int_discriminant(255, IntWidth::W8, false), "255");
        assert_eq!(
            format_int_discriminant(u64::MAX as u128, IntWidth::W64, true),
            "-1n"
        );
        assert_eq!(format_int_discriminant(42, IntWidth::W64, false), "42n");

        // Return-only structs do not mark `#[js_export(default)]` non-Option fields optional.
        let struct_schema =
            ExportSchemaWire::for_struct(vec![mires_marker_abi::export::ExportFieldWire {
                rust_field: "retries".to_owned(),
                js_name: Some("retries".to_owned()),
                flags: ExportFieldFlags::Include {
                    default: true,
                    skip_if_none: false,
                },
            }]);
        let field = ExportFieldSpec {
            variant: None,
            rust_field: "retries",
            default_key: "retries",
            nullability: FieldNullability::Required,
            ty_ts: "number",
        };
        assert_eq!(
            schema_field_member(Some(&struct_schema), &field, DtsDirection::Input),
            Some("retries?: number".to_owned())
        );
        assert_eq!(
            schema_field_member(Some(&struct_schema), &field, DtsDirection::Output),
            Some("retries: number".to_owned())
        );
    }

    #[test]
    fn decl_slot_direction_and_signature_role_invariants() {
        assert!(DtsDirection::Input.default_field_is_optional());
        assert!(!DtsDirection::Output.default_field_is_optional());

        assert_eq!(
            DeclSlot::Pending { exported: true }.into_decl(),
            DtsTypeDecl {
                exported: true,
                body: "unknown".to_owned(),
            }
        );
        let defined = DtsTypeDecl {
            exported: false,
            body: "{ x: number }".to_owned(),
        };
        assert_eq!(DeclSlot::Defined(defined.clone()).into_decl(), defined);

        assert_eq!(SignatureRole::from_class_op(None), SignatureRole::Plain);
        assert_eq!(
            SignatureRole::from_class_op(Some(ClassExportOp::Ctor)),
            SignatureRole::ClassConstructor
        );
        assert_eq!(
            SignatureRole::from_class_op(Some(ClassExportOp::Method("tick"))),
            SignatureRole::ClassInstanceMember
        );
    }

    #[test]
    fn exact_optional_property_types_option_fields_and_undefined_dedup() {
        use mires_marker_abi::export::ExportFieldWire;

        let schema = ExportSchemaWire::for_struct(vec![
            ExportFieldWire {
                rust_field: "bio".to_owned(),
                js_name: None,
                flags: ExportFieldFlags::Include {
                    default: false,
                    skip_if_none: true,
                },
            },
            ExportFieldWire {
                rust_field: "note".to_owned(),
                js_name: None,
                flags: ExportFieldFlags::Include {
                    default: false,
                    skip_if_none: false,
                },
            },
            ExportFieldWire {
                rust_field: "retries".to_owned(),
                js_name: None,
                flags: ExportFieldFlags::Include {
                    default: true,
                    skip_if_none: false,
                },
            },
        ]);

        let render = |rust_field, nullability, ty_ts, dir| {
            schema_field_member(
                Some(&schema),
                &ExportFieldSpec {
                    variant: None,
                    rust_field,
                    default_key: rust_field,
                    nullability,
                    ty_ts,
                },
                dir,
            )
        };

        // `skip_if_none`: omits key on `None`, so `field?: T` on both input and output.
        assert_eq!(
            render(
                "bio",
                FieldNullability::Option,
                "string",
                DtsDirection::Input
            ),
            Some("bio?: string".to_owned())
        );
        assert_eq!(
            render(
                "bio",
                FieldNullability::Option,
                "string",
                DtsDirection::Output
            ),
            Some("bio?: string".to_owned())
        );
        // Plain `Option<T>` (no `skip_if_none`): emits `{ note: undefined }`, so `| undefined`.
        assert_eq!(
            render(
                "note",
                FieldNullability::Option,
                "string",
                DtsDirection::Input
            ),
            Some("note?: string | undefined".to_owned())
        );
        assert_eq!(
            render(
                "note",
                FieldNullability::Option,
                "string",
                DtsDirection::Output
            ),
            Some("note?: string | undefined".to_owned())
        );
        // `Option<()>` and `Option<Option<T>>` never duplicate `| undefined`.
        assert_eq!(
            render(
                "note",
                FieldNullability::Option,
                "undefined",
                DtsDirection::Output
            ),
            Some("note?: undefined".to_owned())
        );
        assert_eq!(
            render(
                "note",
                FieldNullability::Option,
                "string | undefined",
                DtsDirection::Output,
            ),
            Some("note?: string | undefined".to_owned())
        );
        // Function & intersection types parenthesize before `| undefined`; already-nullable
        // function unions stay unchanged; nested `=>` / `|` inside braces/generics are ignored.
        assert_eq!(
            render(
                "note",
                FieldNullability::Option,
                "(arg0: number) => void",
                DtsDirection::Output,
            ),
            Some("note?: ((arg0: number) => void) | undefined".to_owned())
        );
        assert_eq!(
            render(
                "note",
                FieldNullability::Option,
                "((arg0: number) => void) | undefined",
                DtsDirection::Output,
            ),
            Some("note?: ((arg0: number) => void) | undefined".to_owned())
        );
        assert_eq!(
            ts_type_with_undefined("((arg0: number) => boolean) & { dispose(): void }"),
            "(((arg0: number) => boolean) & { dispose(): void }) | undefined"
        );
        assert_eq!(
            ts_type_with_undefined("{ cb: (x: number) => void; x?: number | undefined }"),
            "{ cb: (x: number) => void; x?: number | undefined } | undefined"
        );
        assert_eq!(
            ts_type_with_undefined("Record<string, number | undefined>"),
            "Record<string, number | undefined> | undefined"
        );
        assert_eq!(
            ts_type_with_undefined("\"a | undefined\""),
            "\"a | undefined\" | undefined"
        );
        assert_eq!(
            ts_type_with_undefined("\"a\" | \"b\""),
            "\"a\" | \"b\" | undefined"
        );
        // Non-Option `#[js_export(default)]` stays `retries?: number` on input and `retries: number`
        // on output (outputs always populate non-Option defaulted fields).
        assert_eq!(
            render(
                "retries",
                FieldNullability::Required,
                "number",
                DtsDirection::Input
            ),
            Some("retries?: number".to_owned())
        );
        assert_eq!(
            render(
                "retries",
                FieldNullability::Required,
                "number",
                DtsDirection::Output
            ),
            Some("retries: number".to_owned())
        );
    }

    #[test]
    fn struct_omit_ext_template_parsing_spacing_and_body_formatting() {
        let params = vec!["T".to_owned(), "E".to_owned()];
        assert_eq!(
            parse_struct_omit_ext_template("T&Omit<E, keyof T>", &params),
            Some((0, 1))
        );
        assert_eq!(
            parse_struct_omit_ext_template("T & Omit<E, keyof T>", &params),
            Some((0, 1))
        );
        assert_eq!(
            parse_struct_omit_ext_template("E & Omit<T, keyof E>", &params),
            Some((1, 0))
        );
        assert_eq!(parse_struct_omit_ext_template("T", &params), None);
        assert_eq!(parse_struct_omit_ext_template("E", &params), None);
        assert_eq!(
            parse_struct_omit_ext_template("T & Omit<E, keyof E>", &params),
            None
        );
        assert_eq!(
            parse_struct_omit_ext_template("T & Omit<T, keyof T>", &params),
            None
        );
        assert_eq!(
            parse_struct_omit_ext_template("T & Omit<E, keyofT>", &params),
            None
        );
        assert_eq!(
            parse_struct_omit_ext_template("BaseProps & { items: T[] }", &params),
            None
        );

        let btn_raw =
            "React.ButtonHTMLAttributes<HTMLButtonElement>&React.RefAttributes<HTMLButtonElement>";
        let btn_spaced = format_ts_intersection_spacing(btn_raw);
        assert_eq!(
            btn_spaced,
            "React.ButtonHTMLAttributes<HTMLButtonElement> & React.RefAttributes<HTMLButtonElement>"
        );
        assert_eq!(format_ts_intersection_spacing(&btn_spaced), btn_spaced);
        assert_eq!(
            format_ts_intersection_spacing("Record<string, unknown>"),
            "Record<string, unknown>"
        );
        assert_eq!(format_ts_intersection_spacing("\"a&b\"&C"), "\"a&b\" & C");

        // Declared props + rest: inline own object intersected with Omit<Ext, "k1" | "k2">.
        let members = vec![
            DocumentedText {
                docs: Vec::new(),
                text: "label: string".to_owned(),
            },
            DocumentedText {
                docs: Vec::new(),
                text: "variant?: string | undefined".to_owned(),
            },
        ];
        let keys = vec!["label".to_owned(), "variant".to_owned()];
        assert_eq!(
            format_struct_omit_ext_body(&members, &keys, &btn_spaced),
            "{ label: string; variant?: string | undefined } & Omit<React.ButtonHTMLAttributes<HTMLButtonElement> & React.RefAttributes<HTMLButtonElement>, \"label\" | \"variant\">"
        );

        // Documented declared props preserve field JSDoc comments inside the extended alias.
        let doc_members = vec![
            DocumentedText {
                docs: vec!["Button text.".to_owned()],
                text: "label: string".to_owned(),
            },
            DocumentedText {
                docs: Vec::new(),
                text: "onClick?: ((arg0: string) => void) | undefined".to_owned(),
            },
        ];
        let doc_keys = vec!["label".to_owned(), "onClick".to_owned()];
        assert_eq!(
            format_struct_omit_ext_body(&doc_members, &doc_keys, &btn_spaced),
            "{\n  /** Button text. */\n  label: string;\n  onClick?: ((arg0: string) => void) | undefined;\n} & Omit<React.ButtonHTMLAttributes<HTMLButtonElement> & React.RefAttributes<HTMLButtonElement>, \"label\" | \"onClick\">"
        );

        // Rest-only (zero declared fields) emits the pass-through attribute type directly.
        assert_eq!(
            format_struct_omit_ext_body(&[], &[], &btn_spaced),
            btn_spaced
        );
        assert_eq!(
            format_struct_omit_ext_body(&[], &[], "React.SVGProps<SVGSVGElement>"),
            "React.SVGProps<SVGSVGElement>"
        );
        assert_eq!(
            format_struct_omit_ext_body(&[], &[], "Record<string, unknown>"),
            "Record<string, unknown>"
        );
    }

    #[test]
    fn empty_string_unit_enum_variant_rename_formats_clean_string_literal_union() {
        use mires_marker_abi::export::{
            encode_export_schema, parse_export_schema, ExportVariantWire,
        };

        let schema = ExportSchemaWire::for_enum(
            None,
            vec![
                ExportVariantWire {
                    rust_variant: "Auto".to_owned(),
                    js_name: String::new(),
                },
                ExportVariantWire {
                    rust_variant: "Ltr".to_owned(),
                    js_name: "ltr".to_owned(),
                },
                ExportVariantWire {
                    rust_variant: "Rtl".to_owned(),
                    js_name: "rtl".to_owned(),
                },
            ],
            Vec::new(),
        );
        let roundtripped =
            parse_export_schema(&encode_export_schema(&schema)).expect("empty variant round-trips");
        let mode = DtsRenderMode::JsExport.with_schema(Some(&roundtripped));

        let arms: Vec<DocumentedText> = ["Auto", "Ltr", "Rtl"]
            .into_iter()
            .map(|rust_var| DocumentedText {
                docs: Vec::new(),
                text: quote_ts_string(resolve_enum_variant_name(mode, rust_var)),
            })
            .collect();
        let union_ts = format_union_arms(&arms);
        assert_eq!(union_ts, "\"\" | \"ltr\" | \"rtl\"");
        assert_eq!(
            ts_type_with_undefined(&union_ts),
            "\"\" | \"ltr\" | \"rtl\" | undefined"
        );
        assert_eq!(format_enum_tag_member(mode, ""), "TAG: \"\"");
    }

    #[test]
    fn borrowed_slice_typed_array_and_readonly_formatting_matches_runtime() {
        use mires_object::jir::types::IntWidth;

        // Exact mapping matching `export_boundary::emit_in::exact_primitive_ta_kind`.
        assert_eq!(
            primitive_int_typed_array_ctor(false, IntWidth::W8),
            Some("Uint8Array")
        );
        assert_eq!(
            primitive_int_typed_array_ctor(true, IntWidth::W8),
            Some("Int8Array")
        );
        assert_eq!(
            primitive_int_typed_array_ctor(false, IntWidth::W16),
            Some("Uint16Array")
        );
        assert_eq!(
            primitive_int_typed_array_ctor(true, IntWidth::W16),
            Some("Int16Array")
        );
        assert_eq!(
            primitive_int_typed_array_ctor(false, IntWidth::W32),
            Some("Uint32Array")
        );
        assert_eq!(
            primitive_int_typed_array_ctor(true, IntWidth::W32),
            Some("Int32Array")
        );
        // 64-bit & 128-bit slices reject BigInt64Array/BigUint64Array in checked marshaling.
        assert_eq!(primitive_int_typed_array_ctor(false, IntWidth::W64), None);
        assert_eq!(primitive_int_typed_array_ctor(true, IntWidth::W64), None);
        assert_eq!(primitive_int_typed_array_ctor(false, IntWidth::W128), None);
        assert_eq!(primitive_int_typed_array_ctor(true, IntWidth::W128), None);

        // Input direction: exact TypedArray + readonly number[] for supported primitive slices.
        assert_eq!(
            format_borrowed_slice_ts(DtsDirection::Input, "number".to_owned(), Some("Uint8Array")),
            "Uint8Array | readonly number[]"
        );
        assert_eq!(
            format_borrowed_slice_ts(DtsDirection::Input, "number".to_owned(), Some("Int8Array")),
            "readonly number[] | Int8Array"
        );
        assert_eq!(
            format_borrowed_slice_ts(
                DtsDirection::Input,
                "number".to_owned(),
                Some("Uint16Array")
            ),
            "readonly number[] | Uint16Array"
        );
        assert_eq!(
            format_borrowed_slice_ts(DtsDirection::Input, "number".to_owned(), Some("Int16Array")),
            "readonly number[] | Int16Array"
        );
        assert_eq!(
            format_borrowed_slice_ts(
                DtsDirection::Input,
                "number".to_owned(),
                Some("Uint32Array")
            ),
            "readonly number[] | Uint32Array"
        );
        assert_eq!(
            format_borrowed_slice_ts(DtsDirection::Input, "number".to_owned(), Some("Int32Array")),
            "readonly number[] | Int32Array"
        );
        assert_eq!(
            format_borrowed_slice_ts(
                DtsDirection::Input,
                "number".to_owned(),
                Some("Float32Array")
            ),
            "readonly number[] | Float32Array"
        );
        assert_eq!(
            format_borrowed_slice_ts(
                DtsDirection::Input,
                "number".to_owned(),
                Some("Float64Array")
            ),
            "readonly number[] | Float64Array"
        );
        // Non-TypedArray slices (`u64`/`i64`, structs, unions, nested slices).
        assert_eq!(
            format_borrowed_slice_ts(DtsDirection::Input, "bigint".to_owned(), None),
            "readonly bigint[]"
        );
        assert_eq!(
            format_borrowed_slice_ts(DtsDirection::Input, "TaskItem".to_owned(), None),
            "readonly TaskItem[]"
        );
        assert_eq!(
            format_borrowed_slice_ts(DtsDirection::Input, "number | undefined".to_owned(), None),
            "readonly (number | undefined)[]"
        );
        assert_eq!(
            ts_readonly_array_type("readonly string[]".to_owned()),
            "readonly (readonly string[])[]"
        );
        assert_eq!(
            ts_array_type("readonly string[]".to_owned()),
            "(readonly string[])[]"
        );
        assert_eq!(
            ts_type_with_undefined("readonly number[] | Uint32Array"),
            "readonly number[] | Uint32Array | undefined"
        );

        // Output direction: `Uint8Array` for `&[u8]`, plain `T[]` for all other slices.
        assert_eq!(
            format_borrowed_slice_ts(
                DtsDirection::Output,
                "number".to_owned(),
                Some("Uint8Array")
            ),
            "Uint8Array"
        );
        assert_eq!(
            format_borrowed_slice_ts(
                DtsDirection::Output,
                "number".to_owned(),
                Some("Uint32Array")
            ),
            "number[]"
        );
        assert_eq!(
            format_borrowed_slice_ts(DtsDirection::Output, "bigint".to_owned(), None),
            "bigint[]"
        );

        // Direction flip for contravariant callback parameter variance.
        assert_eq!(DtsDirection::Input.flip(), DtsDirection::Output);
        assert_eq!(DtsDirection::Output.flip(), DtsDirection::Input);
    }

    #[test]
    fn callback_parameter_names_smart_defaults_reserved_guard_and_explicit_overrides() {
        // 0-arg callback.
        assert_eq!(format_callback_sig(&[], "void", None), "() => void");

        // Unnamed 1-arg primitive / built-in / generic -> `value`.
        assert_eq!(
            format_callback_sig(&[(CallbackParamKind::Other, "number")], "void", None),
            "(value: number) => void"
        );
        assert_eq!(
            format_callback_sig(&[(CallbackParamKind::Other, "string")], "boolean", None),
            "(value: string) => boolean"
        );
        assert_eq!(
            format_callback_sig(&[(CallbackParamKind::Other, "T")], "void", None),
            "(value: T) => void"
        );

        // Unnamed 1-arg named ADT -> `lowerCamelCase`.
        assert_eq!(
            format_callback_sig(
                &[(CallbackParamKind::NamedAdt("User"), "User")],
                "void",
                None
            ),
            "(user: User) => void"
        );
        assert_eq!(
            format_callback_sig(
                &[(
                    CallbackParamKind::NamedAdt("MouseEvent"),
                    "React.MouseEvent"
                )],
                "void",
                None,
            ),
            "(mouseEvent: React.MouseEvent) => void"
        );
        assert_eq!(
            format_callback_sig(
                &[(CallbackParamKind::NamedAdt("ClickPayload"), "ClickPayload")],
                "void",
                None,
            ),
            "(clickPayload: ClickPayload) => void"
        );

        // Reserved-word ADT falls back to `value`.
        for reserved_adt in [
            "Class",
            "Default",
            "Delete",
            "Return",
            "Type",
            "In",
            "Function",
            "New",
            "Void",
            "Async",
            "Arguments",
            "Eval",
        ] {
            assert_eq!(
                format_callback_sig(
                    &[(CallbackParamKind::NamedAdt(reserved_adt), reserved_adt)],
                    "void",
                    None,
                ),
                format!("(value: {reserved_adt}) => void"),
                "reserved ADT `{reserved_adt}` must fall back to `value`"
            );
        }

        // Unnamed 2+ args keep `arg0, arg1, ...`.
        assert_eq!(
            format_callback_sig(
                &[
                    (CallbackParamKind::Other, "number"),
                    (CallbackParamKind::NamedAdt("User"), "User"),
                ],
                "boolean",
                None,
            ),
            "(arg0: number, arg1: User) => boolean"
        );

        // Explicit `arg_names` override both single-arg and multi-arg defaults (including
        // round-tripped schema lookup via `ExportSchemaWire::field_arg_names`).
        use mires_marker_abi::export::{
            encode_export_schema, parse_export_schema, ExportFieldArgNamesWire,
        };
        let schema = ExportSchemaWire::for_struct_with_arg_names(
            None,
            Vec::new(),
            vec![
                ExportFieldArgNamesWire {
                    rust_field: "on_change".to_owned(),
                    arg_names: vec!["nextCount".to_owned()],
                },
                ExportFieldArgNamesWire {
                    rust_field: "on_range".to_owned(),
                    arg_names: vec!["min".to_owned(), "max".to_owned()],
                },
            ],
        );
        let decoded = parse_export_schema(&encode_export_schema(&schema)).expect("schema parses");
        assert_eq!(
            format_callback_sig(
                &[(CallbackParamKind::Other, "number")],
                "void",
                decoded.field_arg_names(None, "on_change"),
            ),
            "(nextCount: number) => void"
        );
        assert_eq!(
            format_callback_sig(
                &[
                    (CallbackParamKind::Other, "number"),
                    (CallbackParamKind::Other, "number"),
                ],
                "void",
                decoded.field_arg_names(None, "on_range"),
            ),
            "(min: number, max: number) => void"
        );
        assert_eq!(
            format_disposable_callback_ts(&format_callback_sig(
                &[(CallbackParamKind::Other, "string")],
                "void",
                Some(&["reason".to_owned()]),
            )),
            "((reason: string) => void) & { dispose(): void }"
        );
    }

    #[test]
    fn export_callback_wrapper_tuple_spread_rules_match_runtime_decoding() {
        let one = vec!["x".to_owned()];
        let two = vec!["min".to_owned(), "max".to_owned()];
        let four = vec![
            "a".to_owned(),
            "b".to_owned(),
            "c".to_owned(),
            "d".to_owned(),
        ];
        let five = vec![
            "a".to_owned(),
            "b".to_owned(),
            "c".to_owned(),
            "d".to_owned(),
            "e".to_owned(),
        ];

        assert!(!should_spread_export_callback_tuple(0, None));
        assert!(!should_spread_export_callback_tuple(1, Some(&one)));
        assert!(!should_spread_export_callback_tuple(2, None));
        assert!(!should_spread_export_callback_tuple(2, Some(&one)));
        assert!(should_spread_export_callback_tuple(2, Some(&two)));
        assert!(should_spread_export_callback_tuple(4, Some(&four)));
        assert!(!should_spread_export_callback_tuple(5, Some(&five)));
    }
}
