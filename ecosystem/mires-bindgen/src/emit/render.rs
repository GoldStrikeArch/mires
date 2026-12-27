//! Top-level module, interface, type alias, enum, const, and function Rust code emission.

use std::borrow::Cow;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ast::{
    ParamKind, TsConst, TsEnum, TsEnumValue, TsFunction, TsInterface, TsInterfaceMember, TsParam,
    TsPrimitive, TsType, TsTypeAlias, TsTypeParam, TsTypeRef,
};
use crate::{BindgenOutput, BindgenStats, ImportMode};

use super::ident::{
    allocate_unique_const_ident, allocate_unique_field_ident, allocate_unique_free_fn_ident,
    class_rust_ident, default_export_value_ident, emit_doc_comment, escape_rust_ident,
    escape_rust_str, format_extends_attr, format_f64_literal, format_generics,
    format_generics_with_defaults, is_js_ident, is_js_name, is_reserved_rust_crate_mod,
    parse_ts_int, qualify_js_name, sanitize_generic_param_ident, sanitize_non_raw_snake_ident,
    sanitize_param_ident, sanitize_snake_ident, sanitize_type_ident,
    sanitize_type_params_with_renames, snake_to_camel, strip_keyword_escape, strip_raw_prefix,
};
use super::index::{
    callable_interface_fn_type, is_hybrid_callable_interface, IndexedProgram, TsCallSig,
};
use super::react::{
    default_type_param_subst, is_react_class_component, DetectedReactComponent, PropsSpec,
};
use super::render_class::{
    ImplEmitOut, ImplMemberCtx, IndexSignatureSpec, MemberReceiver, PropertyAccessorSpec,
};
use super::rust_type::{MiresBuiltin, RustPrimitive, RustType, TypePos};
use super::scope::{
    compound_path_matches, step_member_tails, MergedScope, ScopeId, ScopeMemberSelection,
    ScopedDecl, SymbolEntry, SymbolShape, TypeAliasTarget,
};
use super::ts_ops::{
    describe_literal_union, extract_object_interface_parts, string_literal_to_variant_ident,
    strip_undefined, substitute_iface_member, substitute_param, substitute_type,
    substitute_type_ref, type_param_ref, unwrap_parens,
};
use super::type_map::PromiseExtendsInfo;

/// Scope, target import mode, JS prefix, and indentation context shared by declaration emitters.
#[derive(Clone, Copy)]
pub(super) struct ScopeEmitCtx<'a> {
    pub(super) scope_id: ScopeId<'a>,
    pub(super) import_mode: &'a ImportMode,
    pub(super) js_prefix: Option<&'a str>,
    pub(super) indent: usize,
}

/// Parameters governing how a [`MergedScope`] is emitted into Rust code.
struct ScopeRenderSpec<'a> {
    scope_id: ScopeId<'a>,
    member_selection: &'a ScopeMemberSelection<'a>,
    indent: usize,
    scope_visible_types: &'a BTreeSet<String>,
    /// Type names that this child module expects to import via `use super::{...}`, checked by
    /// `allocate_component_ident` and enum-mod allocation to avoid E0255 collisions.
    imported_from_parent: &'a BTreeSet<String>,
}

/// Whether helper types in a scope are emitted unconditionally or pruned to referenced types.
enum TypePruning {
    EmitAll,
    RetainReferenced { explicit_include: BTreeSet<String> },
}

/// Classification of a TypeScript enum's member value kinds.
#[derive(Clone, Copy, Eq, PartialEq)]
enum EnumFlavor {
    Empty,
    AllString,
    AllNumeric,
    Mixed,
}

impl EnumFlavor {
    fn observe_string(&mut self) {
        *self = match *self {
            Self::Empty | Self::AllString => Self::AllString,
            Self::AllNumeric | Self::Mixed => Self::Mixed,
        };
    }

    fn observe_numeric(&mut self) {
        *self = match *self {
            Self::Empty | Self::AllNumeric => Self::AllNumeric,
            Self::AllString | Self::Mixed => Self::Mixed,
        };
    }

    fn observe_opaque(&mut self) {
        *self = Self::Mixed;
    }

    fn rust_alias_type(self) -> RustType {
        match self {
            Self::AllString => RustType::js_string(),
            Self::AllNumeric => RustType::Primitive(RustPrimitive::F64),
            Self::Empty | Self::Mixed => RustType::js_value(),
        }
    }
}

struct InterfaceImplSpec<'a> {
    struct_name: &'a str,
    generics_decl: &'a str,
    type_param_list: &'a [String],
    type_param_set: &'a BTreeSet<String>,
    fields: &'a [PreparedField],
    methods: &'a [TsInterfaceMember],
    indexers: &'a [&'a TsInterfaceMember],
    scope_id: ScopeId<'a>,
    indent: usize,
}

#[derive(Default)]
pub(super) struct TypeEmitPieces {
    pub(super) before_bindings: String,
    pub(super) in_bindings: Option<String>,
    pub(super) after_bindings: Option<String>,
}

/// Canonical post-lowering signature used to deduplicate overloads whose Rust parameter types
/// AND return type are identical (normalizing function-local generic names by appearance order).
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct CanonicalParamSig {
    pub(super) param_tys: Vec<RustType>,
    pub(super) return_ty: Option<RustType>,
    pub(super) is_variadic: bool,
}

/// Full-generic `<name>_typed<...>` companion preserved whenever a primary function or method
/// collapses one or more live generic type parameters.
pub(super) struct TypedCompanion<'a> {
    pub(super) doc: Option<&'a str>,
    pub(super) tps: Vec<String>,
    pub(super) params: Vec<TsParam>,
    pub(super) ret: Option<TsType>,
    pub(super) owner_slots: BTreeSet<usize>,
}

/// Result of analyzing function/method generic parameters for linked-default unification,
/// non-required-inferrable / auxiliary default substitution, and `_typed` companion emission.
pub(super) struct FnGenericAnalysis {
    pub(super) primary_tps: Vec<String>,
    pub(super) primary_params: Vec<TsParam>,
    pub(super) primary_ret: Option<TsType>,
    pub(super) full_typed_companion: Option<(Vec<String>, Vec<TsParam>, Option<TsType>)>,
}

pub(super) fn canonicalize_param_sig(
    params: &[(String, RustType)],
    return_ty: Option<&RustType>,
    fn_type_params: &BTreeSet<String>,
    is_variadic: bool,
) -> CanonicalParamSig {
    let mut norm_map: BTreeMap<String, RustType> = BTreeMap::new();
    let mut param_tys = Vec::with_capacity(params.len());
    for (_, ty) in params {
        param_tys.push(canonicalize_rust_type(ty, fn_type_params, &mut norm_map));
    }
    let return_ty = return_ty.map(|r| canonicalize_rust_type(r, fn_type_params, &mut norm_map));
    CanonicalParamSig {
        param_tys,
        return_ty,
        is_variadic,
    }
}

fn canonicalize_rust_type(
    ty: &RustType,
    fn_type_params: &BTreeSet<String>,
    norm_map: &mut BTreeMap<String, RustType>,
) -> RustType {
    match ty {
        RustType::GenericParam(name) if fn_type_params.contains(name) => {
            if let Some(existing) = norm_map.get(name) {
                existing.clone()
            } else {
                let idx = norm_map.len();
                let placeholder = RustType::GenericParam(format!("#{idx}"));
                norm_map.insert(name.clone(), placeholder.clone());
                placeholder
            }
        }
        RustType::Option(inner) => RustType::Option(Box::new(canonicalize_rust_type(
            inner,
            fn_type_params,
            norm_map,
        ))),
        RustType::JsArray(inner) => RustType::JsArray(Box::new(canonicalize_rust_type(
            inner,
            fn_type_params,
            norm_map,
        ))),
        RustType::TypedPromise(inner) => RustType::TypedPromise(Box::new(canonicalize_rust_type(
            inner,
            fn_type_params,
            norm_map,
        ))),
        RustType::SliceRef(inner) => RustType::SliceRef(Box::new(canonicalize_rust_type(
            inner,
            fn_type_params,
            norm_map,
        ))),
        RustType::JsFn { args, ret } => RustType::JsFn {
            args: args
                .iter()
                .map(|a| canonicalize_rust_type(a, fn_type_params, norm_map))
                .collect(),
            ret: Box::new(canonicalize_rust_type(ret, fn_type_params, norm_map)),
        },
        RustType::Named { path, args } => RustType::Named {
            path: path.clone(),
            args: args
                .iter()
                .map(|a| canonicalize_rust_type(a, fn_type_params, norm_map))
                .collect(),
        },
        other => other.clone(),
    }
}

/// Counts trailing optional parameters (`r` required + `o` trailing optional).
/// Returns `(required_count, trailing_optional_count)`. Variadic signatures return `(len, 0)`.
pub(super) fn split_trailing_optional_params(params: &[TsParam]) -> (usize, usize) {
    if params.last().is_some_and(|p| p.kind == ParamKind::Rest) {
        return (params.len(), 0);
    }
    let mut req = params.len();
    while req > 0 && params[req - 1].kind.is_optional() {
        req -= 1;
    }
    (req, params.len() - req)
}

/// Allocates a companion name (`{base}_{suffix}`), refusing to collide with `used` OR with any
/// real JS declaration's base name in `reserved`.
pub(super) fn allocate_companion_ident(
    base_raw: &str,
    suffix: &str,
    used: &mut BTreeSet<String>,
    reserved: &BTreeSet<String>,
    free_fn: bool,
) -> String {
    let base = if suffix.is_empty() {
        strip_raw_prefix(base_raw)
    } else {
        strip_keyword_escape(base_raw)
    };
    let raw_candidate = format!("{base}_{suffix}");
    let first = if free_fn {
        sanitize_non_raw_snake_ident(&raw_candidate)
    } else {
        escape_rust_ident(&raw_candidate)
    };
    if !used.contains(&first) && !reserved.contains(&first) {
        used.insert(first.clone());
        return first;
    }
    let clean_base = strip_keyword_escape(&first).to_owned();
    let mut n = 2usize;
    loop {
        let next_raw = format!("{clean_base}_{n}");
        let candidate = if free_fn {
            sanitize_non_raw_snake_ident(&next_raw)
        } else {
            escape_rust_ident(&next_raw)
        };
        if !used.contains(&candidate) && !reserved.contains(&candidate) {
            used.insert(candidate.clone());
            return candidate;
        }
        n += 1;
    }
}

/// Returns `true` for generic placeholder parameter names (`arg0`, `_value`, `_item`, etc.)
/// that should not be used as descriptive overload suffixes.
fn is_synthetic_param_suffix(name: &str) -> bool {
    if name.is_empty() || name.starts_with('_') {
        return true;
    }
    if let Some(rest) = name.strip_prefix("arg") {
        if rest.is_empty() || rest.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    false
}

/// Arity and required-parameter metadata for one surviving overload candidate.
pub(super) struct OverloadCandidate<'a> {
    pub(super) req_count: usize,
    pub(super) opt_count: usize,
    pub(super) req_params: &'a [(String, RustType)],
}

/// Inputs for naming one surviving overload relative to the chosen primary overload.
pub(super) struct OverloadNameSpec<'a> {
    pub(super) js_name: &'a str,
    pub(super) is_primary: bool,
    pub(super) primary_req_params: &'a [(String, RustType)],
    pub(super) this_req_params: &'a [(String, RustType)],
    pub(super) reserved: &'a BTreeSet<String>,
    pub(super) free_fn: bool,
}

fn named_param_type_path(ty: &RustType) -> Option<&str> {
    match ty {
        RustType::Named { path, .. } => Some(path.as_str()),
        RustType::Option(inner) => match inner.as_ref() {
            RustType::Named { path, .. } => Some(path.as_str()),
            _ => None,
        },
        _ => None,
    }
}

fn derive_type_name_overload_suffix(
    base_raw: &str,
    primary_req_params: &[(String, RustType)],
    this_req_params: &[(String, RustType)],
) -> Option<String> {
    let (_, this_ty) = this_req_params
        .iter()
        .zip(primary_req_params.iter())
        .find(|((_, a), (_, b))| named_param_type_path(a) != named_param_type_path(b))
        .map(|(a, _)| a)?;
    let path = named_param_type_path(this_ty)?;
    let leaf = path.rsplit("::").next().unwrap_or(path);
    const COMMON_SUFFIXES: &[&str] = &[
        "Options", "Opts", "Params", "Config", "Props", "Settings", "Args", "Input",
    ];
    let stem = COMMON_SUFFIXES
        .iter()
        .find_map(|sfx| leaf.strip_suffix(sfx).filter(|s| !s.is_empty()))
        .unwrap_or(leaf);
    let snake_ident = sanitize_snake_ident(stem);
    let mut suffix = strip_keyword_escape(&snake_ident);
    let base_prefix = format!("{base_raw}_");
    if let Some(trimmed) = suffix.strip_prefix(&base_prefix) {
        if !trimmed.is_empty() {
            suffix = trimmed;
        }
    }
    if is_synthetic_param_suffix(suffix) || suffix == base_raw {
        return None;
    }
    Some(suffix.to_owned())
}

/// Picks a descriptive overload name derived from parameter names, parameter type names, and
/// arity for a surviving non-primary overload, falling back to `{base}_2` when both names and
/// types collide or are generic.
pub(super) fn allocate_overload_ident(
    spec: &OverloadNameSpec<'_>,
    used: &mut BTreeSet<String>,
) -> String {
    let base_ident = if spec.free_fn {
        sanitize_non_raw_snake_ident(spec.js_name)
    } else {
        sanitize_snake_ident(spec.js_name)
    };
    if spec.is_primary {
        if used.insert(base_ident.clone()) {
            return base_ident;
        }
        return if spec.free_fn {
            allocate_unique_free_fn_ident(spec.js_name, used)
        } else {
            super::ident::allocate_unique_fn_ident(spec.js_name, used)
        };
    }

    let base_raw = strip_keyword_escape(&base_ident);
    let param_suffix: Option<&str> = if spec.this_req_params.len() == 1 {
        let p = strip_keyword_escape(&spec.this_req_params[0].0);
        if spec.primary_req_params.len() == 1
            && strip_keyword_escape(&spec.primary_req_params[0].0) == p
        {
            None
        } else {
            Some(p)
        }
    } else if spec.this_req_params.len() > spec.primary_req_params.len()
        && spec
            .this_req_params
            .iter()
            .zip(spec.primary_req_params.iter())
            .all(|((a, _), (b, _))| strip_keyword_escape(a) == strip_keyword_escape(b))
    {
        spec.this_req_params
            .last()
            .map(|(s, _)| strip_keyword_escape(s))
    } else {
        spec.this_req_params
            .iter()
            .zip(spec.primary_req_params.iter())
            .find(|((a, _), (b, _))| strip_keyword_escape(a) != strip_keyword_escape(b))
            .map(|((a, _), _)| strip_keyword_escape(a))
    };

    let candidate_suffix: Option<Cow<'_, str>> = param_suffix
        .filter(|s| !is_synthetic_param_suffix(s) && *s != base_raw)
        .map(Cow::Borrowed)
        .or_else(|| {
            derive_type_name_overload_suffix(
                base_raw,
                spec.primary_req_params,
                spec.this_req_params,
            )
            .map(Cow::Owned)
        });

    if let Some(suffix) = candidate_suffix {
        let raw_cand = format!("{base_raw}_{suffix}");
        let cand = if spec.free_fn {
            sanitize_non_raw_snake_ident(&raw_cand)
        } else {
            escape_rust_ident(&raw_cand)
        };
        if !used.contains(&cand) && !spec.reserved.contains(&cand) {
            used.insert(cand.clone());
            return cand;
        }
    }

    if spec.free_fn {
        allocate_unique_free_fn_ident(spec.js_name, used)
    } else {
        super::ident::allocate_unique_fn_ident(spec.js_name, used)
    }
}

/// Chooses the primary overload index in a group of surviving overloads:
/// prefers a 0-argument overload (`watch()`, `call()`), otherwise the minimum-arity overload.
///
/// When multiple overloads tie on `(req_count, opt_count)` with matching required parameter names
/// and distinct options-struct/interface parameters (e.g. `useQuery(DefinedInitialDataOptions)` vs
/// `useQuery(UndefinedInitialDataOptions)` vs `useQuery(UseQueryOptions)`), prefers the overload
/// whose options interface has the fewest required fields and breaks remaining ties toward the
/// last (most general) TypeScript overload.
pub(super) fn choose_primary_overload_index(
    candidates: &[OverloadCandidate<'_>],
    program: &IndexedProgram,
    scope_id: ScopeId<'_>,
) -> usize {
    if let Some((idx, _)) = candidates
        .iter()
        .enumerate()
        .find(|(_, c)| c.req_count == 0 && c.opt_count == 0)
    {
        return idx;
    }
    let Some(min_req) = candidates.iter().map(|c| c.req_count).min() else {
        return 0;
    };
    let tied: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter_map(|(idx, c)| (c.req_count == min_req).then_some(idx))
        .collect();
    if tied.len() <= 1 {
        return tied.first().copied().unwrap_or(0);
    }

    let first_names: Vec<&str> = candidates[tied[0]]
        .req_params
        .iter()
        .map(|(n, _)| strip_keyword_escape(n))
        .collect();
    let names_match = tied.iter().all(|&idx| {
        candidates[idx].req_params.len() == first_names.len()
            && candidates[idx]
                .req_params
                .iter()
                .zip(first_names.iter())
                .all(|((n, _), expected)| strip_keyword_escape(n) == *expected)
    });

    if names_match {
        let mut distinct_option_types: BTreeSet<&str> = BTreeSet::new();
        let mut scores: Vec<(usize, Option<usize>)> = Vec::with_capacity(tied.len());
        for &idx in &tied {
            let mut found = None;
            for (_, ty) in candidates[idx].req_params {
                if let Some(path) = named_param_type_path(ty) {
                    if let Some(req_fields) = program.count_required_options_fields(scope_id, path)
                    {
                        distinct_option_types.insert(path);
                        found = Some(req_fields);
                        break;
                    }
                }
            }
            scores.push((idx, found));
        }
        if distinct_option_types.len() >= 2 {
            return scores
                .into_iter()
                .min_by_key(|&(idx, req_fields)| {
                    (req_fields.unwrap_or(usize::MAX), std::cmp::Reverse(idx))
                })
                .map_or(tied[0], |(idx, _)| idx);
        }
    }

    tied[0]
}

/// How a parameter on a generated wrapper function, method, constructor, or hybrid `.call()`
/// adapts an ergonomic Rust argument into the raw ABI type expected by `js_bindings!`.
#[derive(Clone, Debug)]
pub(super) enum WrapperParamKind {
    Direct(RustType),
    StringEnum { enum_path: String, is_opt: bool },
    IntoJsArg,
    IntoOptionalJsArg,
    IntoJsFn { args: Vec<RustType>, ret: RustType },
    IntoOptionalJsFn { args: Vec<RustType>, ret: RustType },
}

impl WrapperParamKind {
    pub(super) fn needs_wrapper(&self) -> bool {
        !matches!(self, Self::Direct(_))
    }
}

/// Rendered parameter list, marker generic parameters, and forwarding argument expressions for an
/// ergonomic wrapper signature.
pub(super) struct BuiltWrapperSig {
    pub(super) marker_generics: Vec<String>,
    pub(super) wrapper_params: Vec<String>,
    pub(super) call_args: Vec<String>,
}

fn rust_type_has_relative_named(ty: &RustType) -> bool {
    match ty {
        RustType::Named { path, args } => {
            let is_abs = path.starts_with("::")
                || path.starts_with("mires_web::")
                || path.starts_with("mires_react::")
                || path.starts_with("mires::");
            !is_abs || args.iter().any(rust_type_has_relative_named)
        }
        RustType::Option(inner)
        | RustType::JsArray(inner)
        | RustType::TypedPromise(inner)
        | RustType::SliceRef(inner) => rust_type_has_relative_named(inner),
        RustType::JsFn { args, ret } => {
            args.iter().any(rust_type_has_relative_named) || rust_type_has_relative_named(ret)
        }
        RustType::Unit
        | RustType::SelfTy
        | RustType::StrRef
        | RustType::OwnedString
        | RustType::Primitive(_)
        | RustType::Mires(_)
        | RustType::GenericParam(_) => false,
    }
}

fn allocate_marker_generic(taken: &mut BTreeSet<String>, next_idx: &mut usize) -> String {
    loop {
        let cand = format!("__M{}", *next_idx);
        *next_idx += 1;
        if taken.insert(cand.clone()) {
            return cand;
        }
    }
}

struct FunctionEmitOut<'a> {
    bindings: &'a mut String,
    wrappers: &'a mut String,
    outer_indent: usize,
}

/// Emission-only mutable accumulator (warnings, `mires::Js*` imports, tuples, referenced types, degradations).
#[derive(Default)]
pub(super) struct EmitSink {
    pub(super) warnings: Vec<String>,
    pub(super) used_mires_imports: BTreeSet<MiresBuiltin>,
    pub(super) used_tuple_arities: BTreeSet<usize>,
    pub(super) referenced_types: BTreeSet<(Option<String>, String)>,
    pub(super) degraded_types: usize,
}

struct PreparedNamespace {
    doc: Option<String>,
    rust_mod: String,
    sub_mires_imports: BTreeSet<MiresBuiltin>,
    sub_tuple_arities: BTreeSet<usize>,
    imported_candidates: Vec<String>,
    /// Rust type-namespace identifiers actually emitted directly in this module (types, classes,
    /// interfaces, aliases, enums, non-empty child modules) — available for direct child modules
    /// to import via `use super::{...}`.
    emitted_type_idents: BTreeSet<String>,
    /// All Rust type-namespace identifiers defined inside this module (types, `extern_components!`
    /// structs, builders, enum mods, sub-mods), excluded from `use super::{...}`.
    defined_local_type_ns: BTreeSet<String>,
    /// Rendered items directly inside this module (excluding child `pub mod` blocks in `children`).
    body: String,
    children: Vec<PreparedNamespace>,
}

struct PreparedScopeValues {
    import_mode: ImportMode,
    indent: usize,
    used_type_ns: BTreeSet<String>,
    defined_local_type_ns: BTreeSet<String>,
    emitted_type_idents: BTreeSet<String>,
    bindings_body: String,
    fn_wrappers_body: String,
    react_components_body: String,
    prepared_namespaces: BTreeMap<usize, PreparedNamespace>,
    deferred_ref_namespaces: Vec<DeferredRefNamespace>,
}

struct DeferredRefNamespace {
    decl_idx: usize,
    ns_lookup_key: String,
    rust_mod: String,
    scope_visible_types: BTreeSet<String>,
    indent: usize,
    prepared_refs: BTreeSet<(String, String)>,
    stats_delta: BindgenStats,
}

struct PreparedScope {
    body: String,
    emitted_type_idents: BTreeSet<String>,
    defined_local_type_ns: BTreeSet<String>,
    namespaces: Vec<PreparedNamespace>,
}

/// Read-only code generator borrowing an immutable [`IndexedProgram`].
pub(super) struct EmitContext<'a> {
    pub(super) program: &'a IndexedProgram,
    pub(super) sink: EmitSink,
    pub(super) stats: BindgenStats,
}

impl<'a> EmitContext<'a> {
    pub(super) fn generate(&mut self) -> BindgenOutput {
        let effective_banner_mode = self.program.infer_banner_import_mode();
        let mut top_level_fns = BTreeSet::new();
        let mut top_level_types = BTreeSet::new();
        for scope in &self.program.scopes {
            self.program.collect_scope_exported_rust_types(
                scope,
                ScopeId::Root,
                &mut top_level_types,
            );
        }
        let empty_imports = BTreeSet::new();
        let mut emitted_root_ts_names = BTreeSet::new();
        let root_selection = if self.program.include_filter.is_some() {
            ScopeMemberSelection::ReferencedOnly
        } else {
            ScopeMemberSelection::All
        };
        let root_pruning = match &self.program.include_filter {
            None => TypePruning::EmitAll,
            Some(filter) => TypePruning::RetainReferenced {
                explicit_include: filter.whole_roots.clone(),
            },
        };

        // Pass 1: prepare values, classes, components, and nested namespace trees across ALL
        // root scopes so `self.sink.referenced_types` captures every cross-scope type reference.
        let mut root_stages: Vec<PreparedScopeValues> =
            Vec::with_capacity(self.program.scopes.len());
        for scope in &self.program.scopes {
            let stage = self.prepare_scope_values(
                scope,
                &ScopeRenderSpec {
                    scope_id: ScopeId::Root,
                    member_selection: &root_selection,
                    indent: 0,
                    scope_visible_types: &top_level_types,
                    imported_from_parent: &empty_imports,
                },
                &mut top_level_fns,
                Some(&mut emitted_root_ts_names),
            );
            root_stages.push(stage);
        }

        // Pass 2: emit type declarations AND referenced-only sibling namespaces across all root
        // scopes to a fixed point so declaration order (`namespace core` before `styled`) never
        // drops a namespace type referenced from a later sibling scope or namespace.
        let mut root_rendered_types: Vec<BTreeMap<usize, TypeEmitPieces>> =
            (0..self.program.scopes.len())
                .map(|_| BTreeMap::new())
                .collect();
        loop {
            let mut progress = false;
            for (scope_idx, scope) in self.program.scopes.iter().enumerate() {
                let stage = &mut root_stages[scope_idx];
                if self.emit_scope_type_decls_step(
                    scope,
                    ScopeId::Root,
                    0,
                    &root_pruning,
                    &mut stage.used_type_ns,
                    &mut stage.emitted_type_idents,
                    &mut stage.defined_local_type_ns,
                    Some(&mut emitted_root_ts_names),
                    &mut root_rendered_types[scope_idx],
                ) {
                    progress = true;
                }
            }
            if progress {
                continue;
            }
            for (scope_idx, scope) in self.program.scopes.iter().enumerate() {
                let stage = &mut root_stages[scope_idx];
                if self.prepare_deferred_ref_namespaces_step(
                    scope,
                    stage,
                    Some(&mut emitted_root_ts_names),
                ) {
                    progress = true;
                }
            }
            if matches!(root_pruning, TypePruning::EmitAll) || !progress {
                break;
            }
        }

        // Pass 3: unify all actually-emitted root type/module idents (including root `JsTuple*`
        // helpers) BEFORE emitting any nested `pub mod` tree top-down so no child namespace at
        // any depth can ever emit an unresolved `use super::{...}` import.
        let mut all_root_emitted_type_idents = BTreeSet::new();
        for stage in &root_stages {
            all_root_emitted_type_idents.extend(stage.emitted_type_idents.iter().cloned());
        }
        for arity in &self.sink.used_tuple_arities {
            all_root_emitted_type_idents.insert(format!("JsTuple{arity}"));
        }

        let mut body = String::new();
        for (idx, (stage, rendered_types)) in
            root_stages.into_iter().zip(root_rendered_types).enumerate()
        {
            if idx > 0 && !body.ends_with("\n\n") {
                body.push('\n');
            }
            let prepared = assemble_prepared_scope(stage, rendered_types);
            body.push_str(&prepared.body);
            emit_prepared_namespaces(
                &mut body,
                prepared.namespaces,
                &all_root_emitted_type_idents,
                0,
            );
        }

        let mut code = String::new();
        if self.program.options.emit_header {
            self.emit_header(&mut code, &effective_banner_mode);
        }
        if !self.sink.used_tuple_arities.is_empty() {
            let arities: Vec<usize> = self.sink.used_tuple_arities.iter().copied().collect();
            emit_tuple_helpers(&mut code, &arities);
        }
        code.push_str(&body);
        if !code.is_empty() && !code.ends_with('\n') {
            code.push('\n');
        }

        let mut warnings = Vec::with_capacity(
            self.program.retained_decl_warnings.len() + self.sink.warnings.len(),
        );
        for (owner, msg) in &self.program.retained_decl_warnings {
            let keep = match (&self.program.include_filter, owner) {
                (None, _) | (_, None) => true,
                (Some(_), Some(name)) => {
                    let head = name.split('.').next().unwrap_or(name.as_str());
                    emitted_root_ts_names.contains(name) || emitted_root_ts_names.contains(head)
                }
            };
            if keep {
                warnings.push(msg.clone());
            }
        }
        warnings.extend(std::mem::take(&mut self.sink.warnings));
        if let Some(source_name) = self.program.options.source_name.as_deref() {
            for warning in &mut warnings {
                if !warning.contains(".d.ts")
                    && !warning.contains(".d.mts")
                    && !warning.contains(".d.cts")
                    && !warning.starts_with(source_name)
                {
                    *warning = format!("{source_name}: {warning}");
                }
            }
        }
        let warnings = deduplicate_warnings(warnings);
        self.stats.degraded_types = self.sink.degraded_types;

        BindgenOutput {
            code,
            ts_fallback: None,
            unmatched_includes: self.program.unmatched_includes.clone(),
            warnings,
            stats: self.stats.clone(),
        }
    }

    pub(super) fn emit_header(&self, out: &mut String, import_mode: &ImportMode) {
        let source = self
            .program
            .options
            .source_name
            .as_deref()
            .unwrap_or("TypeScript declarations");
        let _ = writeln!(
            out,
            "//! Generated `mires` JavaScript bindings from `{source}`."
        );
        let _ = writeln!(out, "//!");
        match import_mode {
            ImportMode::Module(spec) => {
                let _ = writeln!(out, "//! Module specifier: `\"{spec}\"`");
            }
            ImportMode::Global => {
                let _ = writeln!(out, "//! Target scope: global (browser / host globals)");
            }
        }
        let _ = writeln!(out, "//!");
        let _ = writeln!(out, "//! Automatically generated by `mires-bindgen`.");
        out.push('\n');
        out.push_str(
            "#![allow(\n    dead_code,\n    non_camel_case_types,\n    non_snake_case,\n    \
             unexpected_cfgs,\n    unused_imports,\n    clippy::all,\n    reason = \"generated \
             TypeScript bindings preserve source API shapes\"\n)]\n\n",
        );
        out.push_str("use mires::prelude::*;\n");
        write_mires_builtin_imports(out, "", &self.sink.used_mires_imports);
        out.push('\n');
    }

    fn warn_unflagged_react_components(&mut self, scope: &MergedScope, scope_id: ScopeId<'_>) {
        if self.program.options.use_mires_react {
            return;
        }
        let mut count = 0_usize;
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Const(c) if !c.export.is_internal_only() => {
                    count += self.program.detect_const_components(c, scope_id).len();
                }
                ScopedDecl::Function(f)
                    if self.program.detect_fn_component(f, scope_id).is_some() =>
                {
                    count += 1;
                }
                ScopedDecl::Class(cls)
                    if self.program.detect_class_component(cls, scope_id).is_some() =>
                {
                    count += 1;
                }
                _ => {}
            }
        }
        if count > 0 {
            self.sink.warnings.push(format!(
                "detected {count} React component export(s) emitted as plain JS bindings; \
                 re-run with `--react` to generate typed `mires_react::extern_components!` usable in `rsx!`"
            ));
        }
    }

    fn collect_scope_type_ns(
        &self,
        scope: &MergedScope,
        scope_id: ScopeId<'_>,
    ) -> BTreeSet<String> {
        let mut used_type_ns = BTreeSet::new();
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Class(c) => {
                    if !(self.program.options.use_mires_react
                        && is_react_class_component(c, &self.program.react_namespaces))
                    {
                        used_type_ns.insert(class_rust_ident(&c.name));
                    }
                }
                ScopedDecl::Interface(i) => {
                    used_type_ns.insert(sanitize_type_ident(&i.name));
                }
                ScopedDecl::TypeAlias(t) => {
                    used_type_ns.insert(sanitize_type_ident(&t.name));
                }
                ScopedDecl::Enum(e) => {
                    used_type_ns.insert(sanitize_type_ident(&e.name));
                }
                ScopedDecl::Namespace(ns) => {
                    let ns_key = scope_id.child_ns_key(&ns.name);
                    let rust_mod = self
                        .program
                        .ns_mod_names
                        .get(&ns_key)
                        .cloned()
                        .unwrap_or_else(|| sanitize_snake_ident(&ns.name.replace('.', "_")));
                    used_type_ns.insert(rust_mod);
                }
                ScopedDecl::Function(_) | ScopedDecl::Const(_) => {}
            }
        }
        used_type_ns
    }

    fn is_compound_component_allowed(
        &self,
        scope_id: ScopeId<'_>,
        member_selection: &ScopeMemberSelection<'_>,
        const_name: &str,
        compound_path: Option<&str>,
    ) -> bool {
        match scope_id {
            ScopeId::Root => {
                self.program.include_filter.as_ref().is_none_or(|filter| {
                    filter.allows_compound_component(const_name, compound_path)
                })
            }
            ScopeId::Namespace(_) => match member_selection {
                ScopeMemberSelection::All => true,
                ScopeMemberSelection::ReferencedOnly => false,
                ScopeMemberSelection::Filtered(tails) => match step_member_tails(tails, const_name)
                {
                    Some(None) => true,
                    Some(Some(sub_tails)) => compound_path.is_some_and(|path| {
                        sub_tails.iter().any(|t| compound_path_matches(path, t))
                    }),
                    None => false,
                },
            },
        }
    }

    fn is_dotted_only_const(
        &self,
        scope_id: ScopeId<'_>,
        member_selection: &ScopeMemberSelection<'_>,
        const_name: &str,
    ) -> bool {
        match scope_id {
            ScopeId::Root => self
                .program
                .include_filter
                .as_ref()
                .is_some_and(|f| f.is_dotted_only_root(const_name)),
            ScopeId::Namespace(_) => matches!(
                member_selection,
                ScopeMemberSelection::Filtered(tails)
                    if matches!(step_member_tails(tails, const_name), Some(Some(_)))
            ),
        }
    }

    fn prepare_scope_values(
        &mut self,
        scope: &MergedScope,
        spec: &ScopeRenderSpec<'_>,
        used_free_fns: &mut BTreeSet<String>,
        mut emitted_ts_names: Option<&mut BTreeSet<String>>,
    ) -> PreparedScopeValues {
        let scope_id = spec.scope_id;
        let member_selection = spec.member_selection;
        let indent = spec.indent;
        let scope_visible_types = spec.scope_visible_types;
        let mut used_type_ns = self.collect_scope_type_ns(scope, scope_id);
        used_type_ns.extend(spec.imported_from_parent.iter().cloned());
        let mut defined_local_type_ns = BTreeSet::new();

        // 1. Emit `js_bindings! { ... }` and `mires_react::extern_components! { ... }` value items
        //    first when `--include` pruning is active so `self.sink.referenced_types` records the
        //    exact set of helper types actually referenced by emitted Rust code.
        let mut bindings_body = String::new();
        let mut fn_wrappers_body = String::new();
        let mut react_components_body = String::new();
        let mut pending_fn_components: Vec<(String, DetectedReactComponent)> = Vec::new();
        let mut emitted_value_type_idents = BTreeSet::new();
        let inner_scope_ctx = ScopeEmitCtx {
            scope_id,
            import_mode: &scope.import_mode,
            js_prefix: scope.js_prefix.as_deref(),
            indent: indent + 4,
        };

        self.warn_unflagged_react_components(scope, scope_id);

        // Pre-collect base Rust names of declared free functions & consts in this scope so
        // `_with` / `_typed` / `{base}_{param}` companions never collide with real JS exports.
        let mut reserved_free_fn_names: BTreeSet<String> = BTreeSet::new();
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Function(f) => {
                    let fn_src = default_export_value_ident(&f.name, &f.export);
                    reserved_free_fn_names.insert(sanitize_non_raw_snake_ident(fn_src));
                }
                ScopedDecl::Const(c) if !c.export.is_internal_only() => {
                    let const_src = default_export_value_ident(&c.name, &c.export);
                    reserved_free_fn_names.insert(sanitize_non_raw_snake_ident(const_src));
                    if c.mutable {
                        reserved_free_fn_names
                            .insert(sanitize_non_raw_snake_ident(&format!("set_{const_src}")));
                    }
                }
                _ => {}
            }
        }

        // Group non-component top-level functions by `(name, js_target)` in first-seen order so
        // overloads are deduplicated, named descriptively, and split cleanly.
        let mut fn_groups: Vec<((String, String), Vec<&TsFunction>)> = Vec::new();
        let mut fn_group_idx: BTreeMap<(String, String), usize> = BTreeMap::new();

        for decl in &scope.decls {
            match decl {
                ScopedDecl::Const(c) => {
                    if c.export.is_internal_only() {
                        continue;
                    }
                    if self.program.options.use_mires_react {
                        let comps = self.program.detect_const_components(c, scope_id);
                        if !comps.is_empty() {
                            for comp in comps {
                                if !self.is_compound_component_allowed(
                                    scope_id,
                                    member_selection,
                                    &c.name,
                                    comp.compound_path.as_deref(),
                                ) {
                                    continue;
                                }
                                if let Some(rust_ident) = self.emit_react_component(
                                    &mut react_components_body,
                                    &comp,
                                    inner_scope_ctx,
                                    &mut used_type_ns,
                                ) {
                                    defined_local_type_ns.insert(rust_ident.clone());
                                    defined_local_type_ns
                                        .insert(format!("{rust_ident}PropsBuilder"));
                                    if let Some(names) = emitted_ts_names.as_deref_mut() {
                                        names.insert(c.name.clone());
                                    }
                                    self.stats.components += 1;
                                }
                            }
                            continue;
                        }
                    }
                    if self.is_dotted_only_const(scope_id, member_selection, &c.name) {
                        continue;
                    }
                    if self.emit_const(&mut bindings_body, c, inner_scope_ctx, used_free_fns) {
                        if let Some(names) = emitted_ts_names.as_deref_mut() {
                            names.insert(c.name.clone());
                        }
                        self.stats.constants += 1;
                    }
                }
                ScopedDecl::Function(f) => {
                    if self.program.options.use_mires_react {
                        if let Some(comp) = self.program.detect_fn_component(f, scope_id) {
                            push_merged_fn_component(
                                &mut pending_fn_components,
                                f.name.clone(),
                                comp,
                            );
                            continue;
                        }
                    }
                    let key = (f.name.clone(), f.export.js_name(&f.name).to_owned());
                    if let Some(&idx) = fn_group_idx.get(&key) {
                        fn_groups[idx].1.push(f);
                    } else {
                        let idx = fn_groups.len();
                        fn_group_idx.insert(key.clone(), idx);
                        fn_groups.push((key, vec![f]));
                    }
                }
                ScopedDecl::Class(cls) => {
                    if self.program.options.use_mires_react {
                        if let Some(comp) = self.program.detect_class_component(cls, scope_id) {
                            if !cls.export.is_internal_only() {
                                if let Some(rust_ident) = self.emit_react_component(
                                    &mut react_components_body,
                                    &comp,
                                    inner_scope_ctx,
                                    &mut used_type_ns,
                                ) {
                                    defined_local_type_ns.insert(rust_ident.clone());
                                    defined_local_type_ns
                                        .insert(format!("{rust_ident}PropsBuilder"));
                                    if let Some(names) = emitted_ts_names.as_deref_mut() {
                                        names.insert(cls.name.clone());
                                    }
                                    self.stats.components += 1;
                                }
                            }
                            continue;
                        }
                    }
                    let mut class_out = ImplEmitOut {
                        bindings: &mut bindings_body,
                        wrappers: &mut fn_wrappers_body,
                        wrapper_indent: indent,
                    };
                    self.emit_class(&mut class_out, cls, inner_scope_ctx);
                    if let Some(sym) = self.program.lookup_symbol(scope_id, &cls.name) {
                        emitted_value_type_idents.insert(sym.rust_name.clone());
                        defined_local_type_ns.insert(sym.rust_name.clone());
                    }
                    if let Some(names) = emitted_ts_names.as_deref_mut() {
                        names.insert(cls.name.clone());
                    }
                    self.stats.classes += 1;
                }
                ScopedDecl::Interface(_)
                | ScopedDecl::TypeAlias(_)
                | ScopedDecl::Enum(_)
                | ScopedDecl::Namespace(_) => {}
            }
        }

        for ((ts_name, _), group) in fn_groups {
            let mut fn_out = FunctionEmitOut {
                bindings: &mut bindings_body,
                wrappers: &mut fn_wrappers_body,
                outer_indent: indent,
            };
            let emitted = self.emit_function_group(
                &mut fn_out,
                &group,
                inner_scope_ctx,
                used_free_fns,
                &reserved_free_fn_names,
            );
            if emitted > 0 {
                if let Some(names) = emitted_ts_names.as_deref_mut() {
                    names.insert(ts_name);
                }
                self.stats.functions += emitted;
            }
        }

        for (ts_name, comp) in pending_fn_components {
            if let Some(rust_ident) = self.emit_react_component(
                &mut react_components_body,
                &comp,
                inner_scope_ctx,
                &mut used_type_ns,
            ) {
                defined_local_type_ns.insert(rust_ident.clone());
                defined_local_type_ns.insert(format!("{rust_ident}PropsBuilder"));
                if let Some(names) = emitted_ts_names.as_deref_mut() {
                    names.insert(ts_name);
                }
                self.stats.components += 1;
            }
        }

        let (prepared_namespaces, deferred_ref_namespaces) = self.prepare_nested_namespaces(
            scope,
            scope_id,
            member_selection,
            indent,
            scope_visible_types,
            &mut emitted_value_type_idents,
            &mut defined_local_type_ns,
            emitted_ts_names,
        );

        PreparedScopeValues {
            import_mode: scope.import_mode.clone(),
            indent,
            used_type_ns,
            defined_local_type_ns,
            emitted_type_idents: emitted_value_type_idents,
            bindings_body,
            fn_wrappers_body,
            react_components_body,
            prepared_namespaces,
            deferred_ref_namespaces,
        }
    }

    fn prepare_scope(
        &mut self,
        scope: &MergedScope,
        spec: &ScopeRenderSpec<'_>,
        used_free_fns: &mut BTreeSet<String>,
        mut emitted_ts_names: Option<&mut BTreeSet<String>>,
    ) -> PreparedScope {
        let scope_id = spec.scope_id;
        let type_pruning = match scope_id {
            ScopeId::Root => match &self.program.include_filter {
                None => TypePruning::EmitAll,
                Some(filter) => TypePruning::RetainReferenced {
                    explicit_include: filter.whole_roots.clone(),
                },
            },
            ScopeId::Namespace(_) => match spec.member_selection {
                ScopeMemberSelection::All => TypePruning::EmitAll,
                ScopeMemberSelection::Filtered(tails) => TypePruning::RetainReferenced {
                    explicit_include: tails.iter().filter(|t| !t.contains('.')).cloned().collect(),
                },
                ScopeMemberSelection::ReferencedOnly => TypePruning::RetainReferenced {
                    explicit_include: BTreeSet::new(),
                },
            },
        };
        let mut stage =
            self.prepare_scope_values(scope, spec, used_free_fns, emitted_ts_names.as_deref_mut());
        let mut rendered_types: BTreeMap<usize, TypeEmitPieces> = BTreeMap::new();
        loop {
            let mut progress = self.emit_scope_type_decls_step(
                scope,
                scope_id,
                spec.indent,
                &type_pruning,
                &mut stage.used_type_ns,
                &mut stage.emitted_type_idents,
                &mut stage.defined_local_type_ns,
                emitted_ts_names.as_deref_mut(),
                &mut rendered_types,
            );
            if !progress {
                progress = self.prepare_deferred_ref_namespaces_step(
                    scope,
                    &mut stage,
                    emitted_ts_names.as_deref_mut(),
                );
            }
            if matches!(type_pruning, TypePruning::EmitAll) || !progress {
                break;
            }
        }
        assemble_prepared_scope(stage, rendered_types)
    }

    fn prepare_deferred_ref_namespaces_step(
        &mut self,
        scope: &MergedScope,
        stage: &mut PreparedScopeValues,
        mut emitted_ts_names: Option<&mut BTreeSet<String>>,
    ) -> bool {
        let mut progress = false;
        for deferred in &mut stage.deferred_ref_namespaces {
            let matching_refs: BTreeSet<(String, String)> = self
                .sink
                .referenced_types
                .iter()
                .filter_map(|(owner_opt, name)| {
                    let owner = owner_opt.as_deref()?;
                    let matches = owner == deferred.ns_lookup_key.as_str()
                        || owner
                            .strip_prefix(deferred.ns_lookup_key.as_str())
                            .is_some_and(|rest| rest.starts_with('.'));
                    matches.then(|| (owner.to_owned(), name.clone()))
                })
                .collect();
            if matching_refs.is_empty() || matching_refs == deferred.prepared_refs {
                continue;
            }
            let Some(ScopedDecl::Namespace(ns)) = scope.decls.get(deferred.decl_idx) else {
                continue;
            };
            // Roll back any stats from an earlier partial pass of this same deferred namespace
            // before re-preparing it with the expanded reference set.
            subtract_bindgen_stats(&mut self.stats, &deferred.stats_delta);
            let stats_before = self.stats.clone();
            let prepared = self.prepare_one_nested_namespace(
                ns,
                &deferred.ns_lookup_key,
                &deferred.rust_mod,
                &ScopeMemberSelection::ReferencedOnly,
                deferred.indent,
                &deferred.scope_visible_types,
            );
            deferred.stats_delta = diff_bindgen_stats(&self.stats, &stats_before);
            deferred.prepared_refs = matching_refs;
            if let Some(prepared_ns) = prepared {
                stage.emitted_type_idents.insert(deferred.rust_mod.clone());
                stage
                    .defined_local_type_ns
                    .insert(deferred.rust_mod.clone());
                if let Some(names) = emitted_ts_names.as_deref_mut() {
                    names.insert(ns.name.clone());
                }
                stage
                    .prepared_namespaces
                    .insert(deferred.decl_idx, prepared_ns);
                progress = true;
            }
        }
        progress
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single fixed-point pass emitting needed type declarations for one scope"
    )]
    fn emit_scope_type_decls_step(
        &mut self,
        scope: &MergedScope,
        scope_id: ScopeId<'_>,
        indent: usize,
        pruning: &TypePruning,
        used_type_ns: &mut BTreeSet<String>,
        emitted_type_idents: &mut BTreeSet<String>,
        defined_local_type_ns: &mut BTreeSet<String>,
        mut emitted_ts_names: Option<&mut BTreeSet<String>>,
        rendered_types: &mut BTreeMap<usize, TypeEmitPieces>,
    ) -> bool {
        let scope_key = scope_id.to_owned_key();
        let mut progress = false;
        for (idx, decl) in scope.decls.iter().enumerate() {
            if rendered_types.contains_key(&idx) {
                continue;
            }
            let type_name = match decl {
                ScopedDecl::Interface(i) => i.name.as_str(),
                ScopedDecl::TypeAlias(a) => a.name.as_str(),
                ScopedDecl::Enum(e) => e.name.as_str(),
                _ => continue,
            };
            if let TypePruning::RetainReferenced { explicit_include } = pruning {
                let needed = explicit_include.contains(type_name)
                    || self
                        .sink
                        .referenced_types
                        .contains(&(scope_key.clone(), type_name.to_owned()));
                if !needed {
                    continue;
                }
            }
            let mut emits_js_interface = false;
            let pieces = match decl {
                ScopedDecl::Interface(iface) => {
                    let res = self.emit_interface(iface, scope_id, indent);
                    if callable_interface_fn_type(iface).is_some() {
                        self.stats.type_aliases += 1;
                    } else {
                        emits_js_interface = !is_hybrid_callable_interface(iface);
                        self.stats.interfaces += 1;
                    }
                    res
                }
                ScopedDecl::TypeAlias(alias) => {
                    let sym_shape = self.program.lookup_symbol(scope_id, &alias.name);
                    let is_string_enum =
                        sym_shape.is_some_and(|s| s.shape.string_union_nullable().is_some());
                    let is_hybrid = self
                        .program
                        .synthetic_interface_for_object_alias(alias, scope_id)
                        .is_some_and(|s| is_hybrid_callable_interface(&s));
                    emits_js_interface = !is_hybrid
                        && sym_shape.is_some_and(|s| {
                            matches!(s.shape, SymbolShape::TypeAliasObject { .. })
                        });
                    let res = self.emit_type_alias(alias, scope_id, indent);
                    if is_string_enum {
                        self.stats.enums += 1;
                    } else {
                        self.stats.type_aliases += 1;
                    }
                    res
                }
                ScopedDecl::Enum(ts_enum) => {
                    let mut piece = String::new();
                    if let Some(mod_name) =
                        self.emit_enum(&mut piece, ts_enum, scope_id, indent, used_type_ns)
                    {
                        defined_local_type_ns.insert(mod_name);
                    }
                    self.stats.enums += 1;
                    TypeEmitPieces {
                        before_bindings: piece,
                        in_bindings: None,
                        after_bindings: None,
                    }
                }
                _ => continue,
            };
            if let Some(sym) = self.program.lookup_symbol(scope_id, type_name) {
                emitted_type_idents.insert(sym.rust_name.clone());
                defined_local_type_ns.insert(sym.rust_name.clone());
                if emits_js_interface {
                    defined_local_type_ns.insert(format!("{}Builder", sym.rust_name));
                }
            }
            if let Some(names) = emitted_ts_names.as_deref_mut() {
                names.insert(type_name.to_owned());
            }
            rendered_types.insert(idx, pieces);
            progress = true;
        }
        progress
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "prepares nested pub mod namespaces with full collision and visibility sets"
    )]
    fn prepare_nested_namespaces(
        &mut self,
        scope: &MergedScope,
        scope_id: ScopeId<'_>,
        parent_selection: &ScopeMemberSelection<'_>,
        indent: usize,
        scope_visible_types: &BTreeSet<String>,
        emitted_value_type_idents: &mut BTreeSet<String>,
        defined_local_type_ns: &mut BTreeSet<String>,
        mut emitted_ts_names: Option<&mut BTreeSet<String>>,
    ) -> (
        BTreeMap<usize, PreparedNamespace>,
        Vec<DeferredRefNamespace>,
    ) {
        let mut prepared_namespaces: BTreeMap<usize, PreparedNamespace> = BTreeMap::new();
        let mut deferred_ref_namespaces: Vec<DeferredRefNamespace> = Vec::new();
        for (decl_idx, decl) in scope.decls.iter().enumerate() {
            if let ScopedDecl::Namespace(ns) = decl {
                if ns.scope.is_empty() {
                    continue;
                }
                let ns_lookup_key = scope_id.child_ns_key(&ns.name);
                let rust_mod = self
                    .program
                    .ns_mod_names
                    .get(&ns_lookup_key)
                    .cloned()
                    .unwrap_or_else(|| sanitize_snake_ident(&ns.name.replace('.', "_")));

                let child_selection = match scope_id {
                    ScopeId::Root => match &self.program.include_filter {
                        None => ScopeMemberSelection::All,
                        Some(filter) => filter.root_namespace_selection(&ns.name),
                    },
                    ScopeId::Namespace(_) => match parent_selection {
                        ScopeMemberSelection::All => ScopeMemberSelection::All,
                        ScopeMemberSelection::ReferencedOnly => {
                            ScopeMemberSelection::ReferencedOnly
                        }
                        ScopeMemberSelection::Filtered(tails) => {
                            match step_member_tails(tails, &ns.name) {
                                Some(None) => ScopeMemberSelection::All,
                                Some(Some(sub)) => ScopeMemberSelection::Filtered(Cow::Owned(sub)),
                                None => ScopeMemberSelection::ReferencedOnly,
                            }
                        }
                    },
                };

                if matches!(child_selection, ScopeMemberSelection::ReferencedOnly) {
                    deferred_ref_namespaces.push(DeferredRefNamespace {
                        decl_idx,
                        ns_lookup_key,
                        rust_mod,
                        scope_visible_types: scope_visible_types.clone(),
                        indent,
                        prepared_refs: BTreeSet::new(),
                        stats_delta: BindgenStats::default(),
                    });
                    continue;
                }

                if let Some(prepared) = self.prepare_one_nested_namespace(
                    ns,
                    &ns_lookup_key,
                    &rust_mod,
                    &child_selection,
                    indent,
                    scope_visible_types,
                ) {
                    emitted_value_type_idents.insert(rust_mod.clone());
                    defined_local_type_ns.insert(rust_mod);
                    if let Some(names) = emitted_ts_names.as_deref_mut() {
                        names.insert(ns.name.clone());
                    }
                    prepared_namespaces.insert(decl_idx, prepared);
                }
            }
        }
        (prepared_namespaces, deferred_ref_namespaces)
    }

    fn prepare_one_nested_namespace(
        &mut self,
        ns: &super::scope::MergedNamespace,
        ns_lookup_key: &str,
        rust_mod: &str,
        child_selection: &ScopeMemberSelection<'_>,
        indent: usize,
        scope_visible_types: &BTreeSet<String>,
    ) -> Option<PreparedNamespace> {
        let child_scope_id = ScopeId::Namespace(ns_lookup_key);
        let mut child_own_types = BTreeSet::new();
        self.program.collect_scope_exported_rust_types(
            &ns.scope,
            child_scope_id,
            &mut child_own_types,
        );
        let mut child_component_names = BTreeSet::new();
        self.program.collect_scope_react_component_idents(
            &ns.scope,
            child_scope_id,
            &mut child_component_names,
        );

        let imported_candidates: Vec<String> = scope_visible_types
            .iter()
            .filter(|name| {
                name.as_str() != rust_mod
                    && !child_own_types.contains(*name)
                    && !child_component_names.contains(*name)
            })
            .cloned()
            .collect();

        let imported_set: BTreeSet<String> = imported_candidates.iter().cloned().collect();
        let mut child_visible = child_own_types;
        child_visible.extend(imported_candidates.iter().cloned());

        let prev_imports = std::mem::take(&mut self.sink.used_mires_imports);
        let prev_tuples = std::mem::take(&mut self.sink.used_tuple_arities);
        let mut ns_fns = BTreeSet::new();
        let child_scope = self.prepare_scope(
            &ns.scope,
            &ScopeRenderSpec {
                scope_id: child_scope_id,
                member_selection: child_selection,
                indent: indent + 4,
                scope_visible_types: &child_visible,
                imported_from_parent: &imported_set,
            },
            &mut ns_fns,
            None,
        );
        let sub_mires_imports = std::mem::replace(&mut self.sink.used_mires_imports, prev_imports);
        let sub_tuple_arities = std::mem::replace(&mut self.sink.used_tuple_arities, prev_tuples);
        self.sink
            .used_mires_imports
            .extend(sub_mires_imports.iter().copied());
        self.sink
            .used_tuple_arities
            .extend(sub_tuple_arities.iter().copied());

        if !child_scope.body.trim().is_empty() || !child_scope.namespaces.is_empty() {
            Some(PreparedNamespace {
                doc: ns.doc.clone(),
                rust_mod: rust_mod.to_owned(),
                sub_mires_imports,
                sub_tuple_arities,
                imported_candidates,
                emitted_type_idents: child_scope.emitted_type_idents,
                defined_local_type_ns: child_scope.defined_local_type_ns,
                body: child_scope.body,
                children: child_scope.namespaces,
            })
        } else {
            None
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles callable aliases, hybrid handles, fields, methods, indexers, and builders for one interface"
    )]
    pub(super) fn emit_interface(
        &mut self,
        iface: &TsInterface,
        scope_id: ScopeId<'_>,
        indent: usize,
    ) -> TypeEmitPieces {
        if let Some(fn_ty) = callable_interface_fn_type(iface) {
            let synthetic = TsTypeAlias {
                doc: iface.doc.clone(),
                name: iface.name.clone(),
                export: iface.export.clone(),
                type_params: iface.type_params.clone(),
                ty: fn_ty,
            };
            return self.emit_type_alias(&synthetic, scope_id, indent);
        }

        let struct_name = self
            .program
            .lookup_symbol(scope_id, &iface.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| sanitize_type_ident(&iface.name));
        let (all_type_param_list, param_renames) =
            sanitize_type_params_with_renames(&iface.type_params);
        let kept_indices: Vec<usize> = self
            .program
            .lookup_symbol(scope_id, &iface.name)
            .map(|s| s.shape.kept_param_indices().to_vec())
            .unwrap_or_else(|| (0..all_type_param_list.len()).collect());
        let type_param_list: Vec<String> = kept_indices
            .iter()
            .filter_map(|&idx| all_type_param_list.get(idx).cloned())
            .collect();
        let type_param_set: BTreeSet<String> = type_param_list.iter().cloned().collect();
        let decl_generics = self.format_decl_generics_with_defaults(
            &iface.type_params,
            &all_type_param_list,
            &param_renames,
            &kept_indices,
            &struct_name,
            scope_id,
        );
        let generics_decl = format_generics(&type_param_list);

        let renamed_extends: Vec<TsTypeRef> = if param_renames.is_empty() {
            iface.extends.clone()
        } else {
            iface
                .extends
                .iter()
                .map(|r| substitute_type_ref(r, &param_renames))
                .collect()
        };
        let renamed_members: Vec<TsInterfaceMember> = if param_renames.is_empty() {
            iface.members.clone()
        } else {
            iface
                .members
                .iter()
                .map(|m| substitute_iface_member(m, &param_renames))
                .collect()
        };

        // Collect valid `extends` bases.
        let extends_paths = self.program.resolve_extends(
            &renamed_extends,
            scope_id,
            &struct_name,
            &type_param_set,
            Some(&mut self.sink),
        );
        let promise_extends = self.program.extract_promise_extends(
            &renamed_extends,
            scope_id,
            &type_param_set,
            Some(&mut self.sink),
        );

        // Value-level hybrid callable handle (`Fn & { methods/props }`, e.g. `UseBoundStore<S>`):
        // emit as an opaque `js_bindings! { pub type ...; impl ... }` handle (safe for `typeof === "function"`)
        // plus an inherent `impl` with `.call(...)` (and overload companions).
        if is_hybrid_callable_interface(iface) {
            return self.emit_hybrid_callable_handle(
                iface.doc.as_deref(),
                &struct_name,
                &decl_generics,
                &generics_decl,
                &type_param_list,
                &type_param_set,
                &extends_paths,
                &renamed_extends,
                &renamed_members,
                scope_id,
                indent,
            );
        }

        let pad = " ".repeat(indent);

        // Split interface members into struct fields vs attached `js_bindings!` impl methods/indexers.
        let mut fields: Vec<PreparedField> = Vec::new();
        let mut methods: Vec<TsInterfaceMember> = Vec::new();
        let mut indexers: Vec<&TsInterfaceMember> = Vec::new();
        let mut seen_js_keys = BTreeSet::new();
        let mut used_field_idents: BTreeSet<String> = [
            "as_value",
            "as_object",
            "from_value_unchecked",
            "builder",
            "default_builder",
            "new",
            "build",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        // Pre-index non-optional method overloads by JS name so each method name gets ONE
        // `#[js(no_getter)]` builder field using its best `JsFn`-compatible overload while ALL
        // overloads stay in `methods` for `#[js(method = "...")]`.
        type MethodOverloadSig<'b> = (&'b [TsTypeParam], &'b [TsParam], Option<&'b TsType>);
        let mut method_overloads: BTreeMap<&str, Vec<MethodOverloadSig<'_>>> = BTreeMap::new();
        for member in &renamed_members {
            if let TsInterfaceMember::Method {
                name,
                type_params,
                params,
                return_type,
                optional: false,
                ..
            } = member
            {
                method_overloads.entry(name.as_str()).or_default().push((
                    type_params.as_slice(),
                    params.as_slice(),
                    return_type.as_ref(),
                ));
            }
        }

        for member in &renamed_members {
            match member {
                TsInterfaceMember::Property {
                    doc,
                    name,
                    ty,
                    optional,
                    readonly,
                } => {
                    if name.is_empty() {
                        self.sink.warnings.push(format!(
                            "skipped property with empty JS key on interface `{struct_name}`"
                        ));
                        continue;
                    }
                    if !*optional && is_js_ident(name) {
                        if let Some(sigs) = self
                            .program
                            .extract_callable_property_signatures(ty, scope_id)
                        {
                            if !seen_js_keys.insert(name.clone()) {
                                continue;
                            }
                            for (sig_idx, sig) in sigs.into_iter().enumerate() {
                                methods.push(TsInterfaceMember::Method {
                                    doc: if sig_idx == 0 { doc.clone() } else { None },
                                    name: name.clone(),
                                    type_params: sig.type_params,
                                    params: sig.params,
                                    return_type: sig.return_type,
                                    optional: false,
                                });
                            }
                            // Emit a `#[js(no_getter)]` field alongside the attached `#[js(method)]`
                            // so BOTH `Opts::builder().foo(...)` AND `this`-preserving `obj.foo(...)`
                            // work without method name collisions. Record imports/references without
                            // duplicating degradation warnings already checked by method emission.
                            let rust_ident =
                                allocate_unique_field_ident(name, &mut used_field_idents);
                            let mapped_ty = self
                                .map_no_getter_callable_field_type(ty, scope_id, &type_param_set)
                                .non_unit_or_js_value();
                            fields.push(PreparedField {
                                doc: None,
                                js_key: name.clone(),
                                rust_ident,
                                rust_ty: mapped_ty,
                                readonly: *readonly,
                                no_getter: true,
                                emit_mutable: false,
                            });
                            continue;
                        }
                    }
                    if !seen_js_keys.insert(name.clone()) {
                        continue;
                    }
                    let rust_ident = allocate_unique_field_ident(name, &mut used_field_idents);
                    let mut mapped_ty = self
                        .program
                        .map_type(
                            ty,
                            TypePos::Field,
                            scope_id,
                            &type_param_set,
                            None,
                            Some(&mut self.sink),
                        )
                        .non_unit_or_js_value();
                    if *optional {
                        mapped_ty = mapped_ty.option_wrap();
                    }
                    fields.push(PreparedField {
                        doc: doc.clone(),
                        js_key: name.clone(),
                        rust_ident,
                        rust_ty: mapped_ty,
                        readonly: *readonly,
                        no_getter: false,
                        emit_mutable: false,
                    });
                }
                TsInterfaceMember::Method {
                    doc,
                    name,
                    type_params,
                    params,
                    return_type,
                    optional: true,
                } => {
                    // Optional interface methods (e.g. `onHover?(ev: Event): void`) are callback
                    // fields on JS options objects so builders can configure them ergonomically.
                    if name.is_empty() {
                        self.sink.warnings.push(format!(
                            "skipped optional method with empty JS key on interface `{struct_name}`"
                        ));
                        continue;
                    }
                    if !seen_js_keys.insert(name.clone()) {
                        continue;
                    }
                    let rust_ident = allocate_unique_field_ident(name, &mut used_field_idents);
                    let fn_ty = TsType::Function {
                        type_params: type_params.clone(),
                        params: params.clone(),
                        return_type: Box::new(
                            return_type
                                .clone()
                                .unwrap_or(TsType::Primitive(TsPrimitive::Void)),
                        ),
                    };
                    let raw_fn_ty = self.program.map_type(
                        &fn_ty,
                        TypePos::Field,
                        scope_id,
                        &type_param_set,
                        None,
                        Some(&mut self.sink),
                    );
                    let mapped_ty = raw_fn_ty.option_wrap();
                    fields.push(PreparedField {
                        doc: doc.clone(),
                        js_key: name.clone(),
                        rust_ident,
                        rust_ty: mapped_ty,
                        readonly: false,
                        no_getter: false,
                        emit_mutable: false,
                    });
                }
                TsInterfaceMember::Method {
                    doc: _,
                    name,
                    type_params,
                    params,
                    return_type,
                    optional: false,
                } => {
                    methods.push(member.clone());
                    if !name.is_empty() && is_js_ident(name) && seen_js_keys.insert(name.clone()) {
                        let chosen = method_overloads
                            .get(name.as_str())
                            .and_then(|ov| {
                                ov.iter()
                                    .find(|(_, p, _)| {
                                        p.len() <= 4 && !p.iter().any(|a| a.kind.is_rest())
                                    })
                                    .or_else(|| ov.first())
                                    .copied()
                            })
                            .unwrap_or((
                                type_params.as_slice(),
                                params.as_slice(),
                                return_type.as_ref(),
                            ));
                        let fn_ty = TsType::Function {
                            type_params: chosen.0.to_vec(),
                            params: chosen.1.to_vec(),
                            return_type: Box::new(
                                chosen
                                    .2
                                    .cloned()
                                    .unwrap_or(TsType::Primitive(TsPrimitive::Void)),
                            ),
                        };
                        let rust_ident = allocate_unique_field_ident(name, &mut used_field_idents);
                        let mapped_ty = self
                            .map_no_getter_callable_field_type(&fn_ty, scope_id, &type_param_set)
                            .non_unit_or_js_value();
                        fields.push(PreparedField {
                            doc: None,
                            js_key: name.clone(),
                            rust_ident,
                            rust_ty: mapped_ty,
                            readonly: true,
                            no_getter: true,
                            emit_mutable: false,
                        });
                    }
                }
                TsInterfaceMember::IndexSignature { .. } => {
                    indexers.push(member);
                }
                TsInterfaceMember::CallSignature { .. }
                | TsInterfaceMember::ConstructSignature { .. } => {}
            }
        }

        if let Some(promise_ext) = &promise_extends {
            let existing_methods: BTreeSet<String> = methods
                .iter()
                .filter_map(|m| match m {
                    TsInterfaceMember::Method { name, .. } => Some(name.clone()),
                    _ => None,
                })
                .collect();
            let promise_any_ret = TsType::Reference(TsTypeRef {
                path: vec!["Promise".to_owned()],
                type_args: vec![TsType::Primitive(TsPrimitive::Any)],
            });
            let reject_cb = TsType::Function {
                type_params: Vec::new(),
                params: vec![TsParam {
                    name: "reason".to_owned(),
                    ty: TsType::Primitive(TsPrimitive::Any),
                    kind: ParamKind::Required,
                }],
                return_type: Box::new(TsType::Primitive(TsPrimitive::Any)),
            };
            if !seen_js_keys.contains("then") && !existing_methods.contains("then") {
                let fulfilled_params = if promise_ext.rust_inner.is_unit() {
                    Vec::new()
                } else {
                    vec![TsParam {
                        name: "value".to_owned(),
                        ty: promise_ext.raw_inner.clone(),
                        kind: ParamKind::Required,
                    }]
                };
                methods.push(TsInterfaceMember::Method {
                    doc: None,
                    name: "then".to_owned(),
                    type_params: Vec::new(),
                    params: vec![
                        TsParam {
                            name: "onfulfilled".to_owned(),
                            ty: TsType::Function {
                                type_params: Vec::new(),
                                params: fulfilled_params,
                                return_type: Box::new(TsType::Primitive(TsPrimitive::Any)),
                            },
                            kind: ParamKind::Required,
                        },
                        TsParam {
                            name: "onrejected".to_owned(),
                            ty: reject_cb.clone(),
                            kind: ParamKind::Optional,
                        },
                    ],
                    return_type: Some(promise_any_ret.clone()),
                    optional: false,
                });
            }
            if promise_ext.is_full_promise {
                if !seen_js_keys.contains("catch") && !existing_methods.contains("catch") {
                    methods.push(TsInterfaceMember::Method {
                        doc: None,
                        name: "catch".to_owned(),
                        type_params: Vec::new(),
                        params: vec![TsParam {
                            name: "onrejected".to_owned(),
                            ty: reject_cb,
                            kind: ParamKind::Required,
                        }],
                        return_type: Some(promise_any_ret),
                        optional: false,
                    });
                }
                if !seen_js_keys.contains("finally") && !existing_methods.contains("finally") {
                    let finally_ret = TsType::Reference(TsTypeRef {
                        path: vec!["Promise".to_owned()],
                        type_args: vec![promise_ext.raw_inner.clone()],
                    });
                    methods.push(TsInterfaceMember::Method {
                        doc: None,
                        name: "finally".to_owned(),
                        type_params: Vec::new(),
                        params: vec![TsParam {
                            name: "onfinally".to_owned(),
                            ty: TsType::Function {
                                type_params: Vec::new(),
                                params: Vec::new(),
                                return_type: Box::new(TsType::Primitive(TsPrimitive::Void)),
                            },
                            kind: ParamKind::Required,
                        }],
                        return_type: Some(finally_ret),
                        optional: false,
                    });
                }
            }
        }

        // Determine whether `rename_all = "camelCase"` makes the interface cleaner.
        let use_camel_case = fields.iter().any(|f| {
            let raw = strip_raw_prefix(&f.rust_ident);
            snake_to_camel(raw) == f.js_key && raw != f.js_key
        });

        // Build `#[js_interface(...)]` attribute arguments.
        let mut attr_args = Vec::new();
        if use_camel_case {
            attr_args.push("rename_all = \"camelCase\"".to_owned());
        }
        if let Some(ext) = format_extends_attr(&extends_paths) {
            attr_args.push(ext);
        }

        let mut out = String::new();
        emit_doc_comment(&mut out, iface.doc.as_deref(), indent);
        if attr_args.is_empty() {
            let _ = writeln!(out, "{pad}#[js_interface]");
        } else {
            let _ = writeln!(out, "{pad}#[js_interface({})]", attr_args.join(", "));
        }
        if fields.is_empty() {
            let _ = writeln!(out, "{pad}pub struct {struct_name}{decl_generics} {{}}\n");
        } else {
            let _ = writeln!(out, "{pad}pub struct {struct_name}{decl_generics} {{");
            // Track names taken by getters and required methods to avoid `set_<field>` collisions.
            let mut method_names: BTreeSet<String> = fields
                .iter()
                .filter(|f| !f.no_getter)
                .map(|f| strip_raw_prefix(&f.rust_ident).to_owned())
                .collect();
            for m in &methods {
                if let TsInterfaceMember::Method { name, .. } = m {
                    method_names.insert(strip_raw_prefix(&sanitize_snake_ident(name)).to_owned());
                }
            }

            for field in &mut fields {
                emit_doc_comment(&mut out, field.doc.as_deref(), indent + 4);
                let raw = strip_raw_prefix(&field.rust_ident);
                let default_key = if use_camel_case {
                    snake_to_camel(raw)
                } else {
                    raw.to_owned()
                };
                let mut field_attrs = Vec::new();
                if default_key != field.js_key {
                    field_attrs.push(format!("rename = \"{}\"", escape_rust_str(&field.js_key)));
                }
                if field.no_getter {
                    field_attrs.push("no_getter".to_owned());
                }
                let setter_name = format!("set_{raw}");
                if !field.readonly && !method_names.contains(&setter_name) {
                    field_attrs.push("mutable".to_owned());
                    field.emit_mutable = true;
                    method_names.insert(setter_name);
                }
                if !field_attrs.is_empty() {
                    let _ = writeln!(out, "{pad}    #[js({})]", field_attrs.join(", "));
                }
                let field_ty = self.program.render_type(scope_id, &field.rust_ty);
                let _ = writeln!(out, "{pad}    pub {}: {field_ty},", field.rust_ident);
            }
            let _ = writeln!(out, "{pad}}}\n");
        }

        let (in_bindings, mut after_bindings) =
            self.emit_interface_impl_block(&InterfaceImplSpec {
                struct_name: &struct_name,
                generics_decl: &generics_decl,
                type_param_list: &type_param_list,
                type_param_set: &type_param_set,
                fields: &fields,
                methods: &methods,
                indexers: &indexers,
                scope_id,
                indent,
            });

        if let Some(promise_ext) = &promise_extends {
            let has_as_promise = fields
                .iter()
                .any(|f| !f.no_getter && strip_raw_prefix(&f.rust_ident) == "as_promise")
                || methods.iter().any(|m| {
                    matches!(m, TsInterfaceMember::Method { name, .. } if strip_raw_prefix(&sanitize_snake_ident(name)) == "as_promise")
                });
            let after_buf = after_bindings.get_or_insert_with(String::new);
            self.emit_promise_extends_impls(
                &mut out,
                after_buf,
                &struct_name,
                &generics_decl,
                &type_param_list,
                promise_ext,
                has_as_promise,
                scope_id,
                indent,
            );
        }

        TypeEmitPieces {
            before_bindings: out,
            in_bindings,
            after_bindings,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "emits opaque js_bindings type/impl plus inherent call impl for value-level hybrid handles"
    )]
    fn emit_hybrid_callable_handle(
        &mut self,
        doc: Option<&str>,
        struct_name: &str,
        decl_generics: &str,
        generics_decl: &str,
        type_param_list: &[String],
        type_param_set: &BTreeSet<String>,
        extends_paths: &[String],
        renamed_extends: &[TsTypeRef],
        renamed_members: &[TsInterfaceMember],
        scope_id: ScopeId<'_>,
        indent: usize,
    ) -> TypeEmitPieces {
        let effective_members =
            self.program
                .flatten_hybrid_extends_members(renamed_extends, renamed_members, scope_id);

        let mut call_sigs: Vec<TsCallSig> = Vec::new();
        let mut props: Vec<(Option<String>, String, TsType, bool, bool)> = Vec::new();
        let mut methods: Vec<TsInterfaceMember> = Vec::new();
        let mut indexers: Vec<TsInterfaceMember> = Vec::new();
        let mut seen_props = BTreeSet::new();

        for member in effective_members {
            match member {
                TsInterfaceMember::CallSignature {
                    type_params,
                    params,
                    return_type,
                } => {
                    call_sigs.push(TsCallSig {
                        type_params,
                        params,
                        return_type,
                    });
                }
                TsInterfaceMember::Property {
                    doc,
                    name,
                    ty,
                    optional,
                    readonly,
                } => {
                    if name.is_empty() {
                        continue;
                    }
                    if !optional && is_js_ident(&name) {
                        if let Some(sigs) = self
                            .program
                            .extract_callable_property_signatures(&ty, scope_id)
                        {
                            if seen_props.insert(name.clone()) {
                                for (sig_idx, sig) in sigs.into_iter().enumerate() {
                                    methods.push(TsInterfaceMember::Method {
                                        doc: if sig_idx == 0 { doc.clone() } else { None },
                                        name: name.clone(),
                                        type_params: sig.type_params,
                                        params: sig.params,
                                        return_type: sig.return_type,
                                        optional: false,
                                    });
                                }
                            }
                            continue;
                        }
                    }
                    if seen_props.insert(name.clone()) {
                        props.push((doc, name, ty, optional, readonly));
                    }
                }
                TsInterfaceMember::Method {
                    optional: false, ..
                } => {
                    methods.push(member);
                }
                TsInterfaceMember::Method {
                    doc,
                    name,
                    type_params,
                    params,
                    return_type,
                    optional: true,
                } => {
                    if !name.is_empty() && seen_props.insert(name.clone()) {
                        let fn_ty = TsType::Function {
                            type_params,
                            params,
                            return_type: Box::new(
                                return_type.unwrap_or(TsType::Primitive(TsPrimitive::Void)),
                            ),
                        };
                        props.push((doc, name, fn_ty, true, true));
                    }
                }
                TsInterfaceMember::IndexSignature { .. } => {
                    indexers.push(member);
                }
                TsInterfaceMember::ConstructSignature { .. } => {}
            }
        }

        let bindings_indent = indent + 4;
        let bindings_pad = " ".repeat(bindings_indent);
        let mut bindings_buf = String::new();
        emit_doc_comment(&mut bindings_buf, doc, bindings_indent);
        if let Some(ext_attr) = format_extends_attr(extends_paths) {
            let _ = writeln!(bindings_buf, "{bindings_pad}#[js({ext_attr})]");
        }
        let _ = writeln!(
            bindings_buf,
            "{bindings_pad}pub type {struct_name}{decl_generics};\n"
        );

        let mut used_impl_methods: BTreeSet<String> = ["as_value", "from_value_unchecked"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut reserved_method_names: BTreeSet<String> = BTreeSet::new();
        reserved_method_names.insert("call".to_owned());
        for (_, name, _, _, readonly) in &props {
            let ident = sanitize_snake_ident(name);
            reserved_method_names.insert(ident.clone());
            if !*readonly {
                reserved_method_names.insert(format!("set_{}", strip_raw_prefix(&ident)));
            }
        }
        for m in &methods {
            if let TsInterfaceMember::Method { name, .. } = m {
                reserved_method_names.insert(sanitize_snake_ident(name));
            }
        }

        let mut impl_methods_buf = String::new();
        let mut call_methods_buf = String::new();
        let member_owner = ImplMemberCtx {
            scope_id,
            type_params: type_param_set,
            self_name: struct_name,
            indent: bindings_indent + 4,
        };

        for (pdoc, pname, pty, popt, pro) in &props {
            self.emit_class_getter(
                &mut impl_methods_buf,
                &PropertyAccessorSpec {
                    doc: pdoc.as_deref(),
                    js_name: pname,
                    ty: pty,
                    optional: *popt,
                    receiver: MemberReceiver::Instance,
                },
                &member_owner,
                &mut used_impl_methods,
            );
            if !*pro {
                let mut setter_out = ImplEmitOut {
                    bindings: &mut impl_methods_buf,
                    wrappers: &mut call_methods_buf,
                    wrapper_indent: indent + 4,
                };
                self.emit_class_setter(
                    &mut setter_out,
                    &PropertyAccessorSpec {
                        doc: None,
                        js_name: pname,
                        ty: pty,
                        optional: *popt,
                        receiver: MemberReceiver::Instance,
                    },
                    &member_owner,
                    &mut used_impl_methods,
                );
            }
        }

        // Group methods by JS name so overloads, dedup, and `_with` / `_typed` work identically.
        let mut method_groups: Vec<(String, Vec<&TsInterfaceMember>)> = Vec::new();
        let mut method_group_idx: BTreeMap<String, usize> = BTreeMap::new();
        for m in &methods {
            if let TsInterfaceMember::Method { name, .. } = m {
                if let Some(&idx) = method_group_idx.get(name) {
                    method_groups[idx].1.push(m);
                } else {
                    let idx = method_groups.len();
                    method_group_idx.insert(name.clone(), idx);
                    method_groups.push((name.clone(), vec![m]));
                }
            }
        }
        for (js_name, group) in method_groups {
            let specs: Vec<MethodEmitSpec<'_>> = group
                .into_iter()
                .filter_map(|m| {
                    if let TsInterfaceMember::Method {
                        doc,
                        type_params,
                        params,
                        return_type,
                        ..
                    } = m
                    {
                        Some(MethodEmitSpec {
                            doc: doc.as_deref(),
                            js_name: &js_name,
                            method_type_params: type_params,
                            params,
                            return_type: return_type.as_ref(),
                            receiver: MemberReceiver::Instance,
                            owner_type_params: type_param_list,
                            owner_name: struct_name,
                            scope_id,
                            indent: member_owner.indent,
                        })
                    } else {
                        None
                    }
                })
                .collect();
            let mut method_out = ImplEmitOut {
                bindings: &mut impl_methods_buf,
                wrappers: &mut call_methods_buf,
                wrapper_indent: indent + 4,
            };
            self.emit_method_group(
                &mut method_out,
                &specs,
                &mut used_impl_methods,
                &reserved_method_names,
            );
        }

        for idx_sig in &indexers {
            if let TsInterfaceMember::IndexSignature {
                doc,
                key_name,
                key_type,
                value_type,
                readonly,
            } = idx_sig
            {
                self.emit_index_signature(
                    &mut impl_methods_buf,
                    &IndexSignatureSpec {
                        doc: doc.as_deref(),
                        key_name,
                        key_type,
                        value_type,
                        readonly: *readonly,
                    },
                    &member_owner,
                    &mut used_impl_methods,
                );
            }
        }

        if !impl_methods_buf.is_empty() {
            let _ = writeln!(
                bindings_buf,
                "{bindings_pad}impl{generics_decl} {struct_name}{generics_decl} {{"
            );
            bindings_buf.push_str(&impl_methods_buf);
            let _ = writeln!(bindings_buf, "{bindings_pad}}}\n");
        }

        // Emit inherent `impl` with ergonomic method wrappers and `.call(...)` (plus overload
        // companions) forwarding through `self.as_value().read::<JsFn<...>>().call(...)` (or
        // `::mires::invoke(...)`).
        self.emit_hybrid_call_group(
            &mut call_methods_buf,
            &call_sigs,
            type_param_list,
            struct_name,
            scope_id,
            indent + 4,
            &mut used_impl_methods,
            &reserved_method_names,
        );
        let after_bindings = if call_methods_buf.is_empty() {
            None
        } else {
            let pad = " ".repeat(indent);
            let mut block = String::new();
            let _ = writeln!(
                block,
                "{pad}impl{generics_decl} {struct_name}{generics_decl} {{"
            );
            block.push_str(&call_methods_buf);
            let _ = writeln!(block, "{pad}}}\n");
            Some(block)
        };

        TypeEmitPieces {
            before_bindings: String::new(),
            in_bindings: Some(bindings_buf),
            after_bindings,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "emits inherent call methods, deduped overloads, and _typed companions for a hybrid callable handle"
    )]
    fn emit_hybrid_call_group(
        &mut self,
        out: &mut String,
        call_sigs: &[TsCallSig],
        owner_type_params: &[String],
        owner_name: &str,
        scope_id: ScopeId<'_>,
        indent: usize,
        used_methods: &mut BTreeSet<String>,
        reserved: &BTreeSet<String>,
    ) {
        if call_sigs.is_empty() {
            return;
        }
        let owner_base_set: BTreeSet<String> = owner_type_params.iter().cloned().collect();

        struct LoweredCall {
            primary_tps: Vec<String>,
            primary_params: Vec<TsParam>,
            primary_ret: Option<TsType>,
            probe_params: Vec<(String, RustType)>,
            req_count: usize,
            opt_count: usize,
        }

        struct HybridTypedCompanion {
            tps: Vec<String>,
            params: Vec<TsParam>,
            ret: Option<TsType>,
            owner_slots: BTreeSet<usize>,
        }

        let mut deduped: Vec<LoweredCall> = Vec::new();
        let mut dedup_map: BTreeMap<CanonicalParamSig, usize> = BTreeMap::new();
        let mut typed_companions: Vec<HybridTypedCompanion> = Vec::new();
        let mut typed_dedup: BTreeMap<CanonicalParamSig, usize> = BTreeMap::new();

        for sig in call_sigs {
            let mut taken_names = owner_base_set.clone();
            let mut method_generics = Vec::new();
            let mut renames: BTreeMap<String, TsType> = BTreeMap::new();
            for tp in &sig.type_params {
                let mut candidate = sanitize_generic_param_ident(&tp.name);
                let orig = candidate.clone();
                let mut suffix = 2usize;
                while taken_names.contains(&candidate) {
                    candidate = format!("{orig}{suffix}");
                    suffix += 1;
                }
                if candidate != tp.name {
                    renames.insert(tp.name.clone(), type_param_ref(candidate.clone()));
                }
                taken_names.insert(candidate.clone());
                method_generics.push(candidate);
            }

            let analysis = self.analyze_fn_generics(
                &sig.type_params,
                &method_generics,
                &renames,
                &owner_base_set,
                &sig.params,
                sig.return_type.as_ref(),
                scope_id,
                Some(owner_name),
            );
            let mut active = owner_base_set.clone();
            active.extend(analysis.primary_tps.iter().cloned());
            let (probe_params, is_variadic) = self.probe_fn_params(
                &analysis.primary_params,
                scope_id,
                &active,
                Some(owner_name),
            );
            let probe_ret = self.probe_return_type(
                analysis.primary_ret.as_ref(),
                scope_id,
                &active,
                Some(owner_name),
            );
            let fn_tp_set: BTreeSet<String> = analysis.primary_tps.iter().cloned().collect();
            let canon =
                canonicalize_param_sig(&probe_params, probe_ret.as_ref(), &fn_tp_set, is_variadic);
            let (req_count, opt_count) = split_trailing_optional_params(&analysis.primary_params);

            let item = LoweredCall {
                primary_tps: analysis.primary_tps,
                primary_params: analysis.primary_params,
                primary_ret: analysis.primary_ret,
                probe_params,
                req_count,
                opt_count,
            };
            let dedup_slot = if let Some(&slot) = dedup_map.get(&canon) {
                deduped[slot] = item;
                slot
            } else {
                let slot = deduped.len();
                dedup_map.insert(canon, slot);
                deduped.push(item);
                slot
            };

            if let Some((t_tps, t_params, t_ret)) = analysis.full_typed_companion {
                let mut t_active = owner_base_set.clone();
                t_active.extend(t_tps.iter().cloned());
                let (t_probe, t_var) =
                    self.probe_fn_params(&t_params, scope_id, &t_active, Some(owner_name));
                let t_ret_probe =
                    self.probe_return_type(t_ret.as_ref(), scope_id, &t_active, Some(owner_name));
                let t_set: BTreeSet<String> = t_tps.iter().cloned().collect();
                let t_canon = canonicalize_param_sig(&t_probe, t_ret_probe.as_ref(), &t_set, t_var);
                if let Some(&slot) = typed_dedup.get(&t_canon) {
                    typed_companions[slot].tps = t_tps;
                    typed_companions[slot].params = t_params;
                    typed_companions[slot].ret = t_ret;
                    typed_companions[slot].owner_slots.insert(dedup_slot);
                } else {
                    let slot = typed_companions.len();
                    typed_dedup.insert(t_canon, slot);
                    let mut owner_slots = BTreeSet::new();
                    owner_slots.insert(dedup_slot);
                    typed_companions.push(HybridTypedCompanion {
                        tps: t_tps,
                        params: t_params,
                        ret: t_ret,
                        owner_slots,
                    });
                }
            }
        }

        let candidates: Vec<OverloadCandidate<'_>> = deduped
            .iter()
            .map(|c| OverloadCandidate {
                req_count: c.req_count,
                opt_count: c.opt_count,
                req_params: &c.probe_params[..c.req_count],
            })
            .collect();
        let primary_idx = choose_primary_overload_index(&candidates, self.program, scope_id);
        let primary_req_params =
            &deduped[primary_idx].probe_params[..deduped[primary_idx].req_count];

        // Emit primary overload first so bare `call` is always allocated cleanly before siblings.
        let mut order: Vec<usize> = Vec::with_capacity(deduped.len());
        order.push(primary_idx);
        for i in 0..deduped.len() {
            if i != primary_idx {
                order.push(i);
            }
        }

        let mut emitted_sig_names: BTreeMap<CanonicalParamSig, String> = BTreeMap::new();
        for idx in order {
            let item = &deduped[idx];
            let this_req_params = &item.probe_params[..item.req_count];
            let mut active = owner_base_set.clone();
            active.extend(item.primary_tps.iter().cloned());
            let fn_tp_set: BTreeSet<String> = item.primary_tps.iter().cloned().collect();

            if item.opt_count == 0 {
                let (prepared, is_variadic) = self.prepare_fn_params(
                    &item.primary_params,
                    scope_id,
                    &active,
                    Some(owner_name),
                );
                let ret_ty = self.map_return_type(
                    item.primary_ret.as_ref(),
                    scope_id,
                    &active,
                    Some(owner_name),
                );
                let canon =
                    canonicalize_param_sig(&prepared, ret_ty.as_ref(), &fn_tp_set, is_variadic);
                if emitted_sig_names.contains_key(&canon) {
                    continue;
                }
                let rust_fn = allocate_overload_ident(
                    &OverloadNameSpec {
                        js_name: "call",
                        is_primary: idx == primary_idx,
                        primary_req_params,
                        this_req_params,
                        reserved,
                        free_fn: false,
                    },
                    used_methods,
                );
                emitted_sig_names.insert(canon, rust_fn.clone());
                self.emit_one_hybrid_call_method(
                    out,
                    &rust_fn,
                    &item.primary_tps,
                    owner_type_params,
                    &prepared,
                    is_variadic,
                    ret_ty.as_ref(),
                    scope_id,
                    indent,
                );
            } else {
                let req_slice = &item.primary_params[..item.req_count];
                let (req_prepared, _) =
                    self.prepare_fn_params(req_slice, scope_id, &active, Some(owner_name));
                let ret_ty = self.map_return_type(
                    item.primary_ret.as_ref(),
                    scope_id,
                    &active,
                    Some(owner_name),
                );
                let req_canon =
                    canonicalize_param_sig(&req_prepared, ret_ty.as_ref(), &fn_tp_set, false);
                let base_name = if let Some(existing) = emitted_sig_names.get(&req_canon) {
                    existing.clone()
                } else {
                    let name = allocate_overload_ident(
                        &OverloadNameSpec {
                            js_name: "call",
                            is_primary: idx == primary_idx,
                            primary_req_params,
                            this_req_params,
                            reserved,
                            free_fn: false,
                        },
                        used_methods,
                    );
                    emitted_sig_names.insert(req_canon, name.clone());
                    self.emit_one_hybrid_call_method(
                        out,
                        &name,
                        &item.primary_tps,
                        owner_type_params,
                        &req_prepared,
                        false,
                        ret_ty.as_ref(),
                        scope_id,
                        indent,
                    );
                    name
                };

                let with_params = self.build_with_params(&item.primary_params, item.req_count);
                let (with_prepared, _) =
                    self.prepare_fn_params(&with_params, scope_id, &active, Some(owner_name));
                let with_canon =
                    canonicalize_param_sig(&with_prepared, ret_ty.as_ref(), &fn_tp_set, false);
                if let Entry::Vacant(entry) = emitted_sig_names.entry(with_canon) {
                    let with_name = allocate_companion_ident(
                        strip_raw_prefix(&base_name),
                        "with",
                        used_methods,
                        reserved,
                        false,
                    );
                    entry.insert(with_name.clone());
                    self.emit_one_hybrid_call_method(
                        out,
                        &with_name,
                        &item.primary_tps,
                        owner_type_params,
                        &with_prepared,
                        false,
                        ret_ty.as_ref(),
                        scope_id,
                        indent,
                    );
                }
            }
        }

        let mut typed_order: Vec<usize> = Vec::with_capacity(typed_companions.len());
        for (idx, tc) in typed_companions.iter().enumerate() {
            if tc.owner_slots.contains(&primary_idx) {
                typed_order.push(idx);
            }
        }
        for (idx, tc) in typed_companions.iter().enumerate() {
            if !tc.owner_slots.contains(&primary_idx) {
                typed_order.push(idx);
            }
        }

        for tc_idx in typed_order {
            let HybridTypedCompanion {
                tps: t_tps,
                params: t_params,
                ret: t_ret,
                ..
            } = &typed_companions[tc_idx];
            let mut active = owner_base_set.clone();
            active.extend(t_tps.iter().cloned());
            let (prepared, is_variadic) =
                self.prepare_fn_params(t_params, scope_id, &active, Some(owner_name));
            let ret_ty = self.map_return_type(t_ret.as_ref(), scope_id, &active, Some(owner_name));
            let kept_tps: Vec<String> = t_tps
                .iter()
                .filter(|tp| {
                    prepared.iter().any(|(_, ty)| ty.mentions_param(tp))
                        || ret_ty.as_ref().is_some_and(|r| r.mentions_param(tp))
                })
                .cloned()
                .collect();
            if kept_tps.is_empty() {
                continue;
            }
            let typed_name =
                allocate_companion_ident("call", "typed", used_methods, reserved, false);
            self.emit_one_hybrid_call_method(
                out,
                &typed_name,
                &kept_tps,
                owner_type_params,
                &prepared,
                is_variadic,
                ret_ty.as_ref(),
                scope_id,
                indent,
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "emits one inherent call method forwarding through JsFn or mires::invoke"
    )]
    fn emit_one_hybrid_call_method(
        &self,
        out: &mut String,
        rust_fn: &str,
        candidate_method_tps: &[String],
        owner_type_params: &[String],
        prepared_params: &[(String, RustType)],
        is_variadic: bool,
        ret_ty: Option<&RustType>,
        scope_id: ScopeId<'_>,
        indent: usize,
    ) {
        let kept_method_tps: Vec<String> = candidate_method_tps
            .iter()
            .filter(|tp| {
                prepared_params.iter().any(|(_, ty)| ty.mentions_param(tp))
                    || ret_ty.is_some_and(|r| r.mentions_param(tp))
            })
            .cloned()
            .collect();
        let ergonomic_kinds: Vec<WrapperParamKind> = if kept_method_tps.is_empty() {
            prepared_params
                .iter()
                .map(|(_, ty)| self.classify_ergonomic_param(scope_id, ty))
                .collect()
        } else {
            prepared_params
                .iter()
                .map(|(_, ty)| WrapperParamKind::Direct(ty.clone()))
                .collect()
        };
        let has_ergonomic = ergonomic_kinds.iter().any(WrapperParamKind::needs_wrapper);

        let mut taken_generics: BTreeSet<String> = owner_type_params.iter().cloned().collect();
        taken_generics.extend(kept_method_tps.iter().cloned());

        let (generics_decl, params_str, ergonomic_bindings) = if has_ergonomic {
            let built = self.build_wrapper_sig_and_args(
                prepared_params,
                &ergonomic_kinds,
                &mut taken_generics,
                scope_id,
            );
            let bindings: Vec<(String, String)> = prepared_params
                .iter()
                .zip(ergonomic_kinds.iter())
                .zip(built.call_args)
                .filter_map(|(((name, _), kind), conv)| {
                    kind.needs_wrapper().then_some((name.clone(), conv))
                })
                .collect();
            (
                format_generics(&built.marker_generics),
                built.wrapper_params.join(", "),
                bindings,
            )
        } else {
            (
                format_generics(&kept_method_tps),
                self.render_prepared_params(scope_id, prepared_params),
                Vec::new(),
            )
        };
        let full_params = if params_str.is_empty() {
            "&self".to_owned()
        } else {
            format!("&self, {params_str}")
        };
        let ret_suffix = match ret_ty {
            Some(ret) => format!(" -> {}", self.program.render_type(scope_id, ret)),
            None => String::new(),
        };

        let mut all_generic_names: BTreeSet<String> = owner_type_params.iter().cloned().collect();
        all_generic_names.extend(kept_method_tps.iter().cloned());

        let mut host_bounds: BTreeSet<String> = BTreeSet::new();
        for (_, ty) in prepared_params {
            self.collect_hybrid_host_bounds(scope_id, ty, &all_generic_names, &mut host_bounds);
        }
        if let Some(ret) = ret_ty {
            self.collect_hybrid_host_bounds(scope_id, ret, &all_generic_names, &mut host_bounds);
        }

        let pad = " ".repeat(indent);
        let where_clause = if host_bounds.is_empty() {
            String::new()
        } else {
            let preds: Vec<String> = host_bounds
                .iter()
                .map(|tp| format!("{pad}    {tp}: ::mires::HostValue,"))
                .collect();
            format!("\n{pad}where\n{}", preds.join("\n"))
        };

        let can_use_js_fn = !is_variadic
            && prepared_params.len() <= 4
            && prepared_params
                .iter()
                .all(|(_, ty)| self.is_host_value_type(scope_id, ty))
            && ret_ty.is_none_or(|r| self.is_host_value_type(scope_id, r));

        let _ = writeln!(out, "{pad}#[inline]");
        if where_clause.is_empty() {
            let _ = writeln!(
                out,
                "{pad}pub fn {rust_fn}{generics_decl}({full_params}){ret_suffix} {{"
            );
        } else {
            let _ = writeln!(
                out,
                "{pad}pub fn {rust_fn}{generics_decl}({full_params}){ret_suffix}{where_clause}\n{pad}{{"
            );
        }
        for (name, conv_expr) in &ergonomic_bindings {
            let _ = writeln!(out, "{pad}    let {name} = {conv_expr};");
        }

        if can_use_js_fn {
            let js_fn_ty = RustType::JsFn {
                args: prepared_params.iter().map(|(_, ty)| ty.clone()).collect(),
                ret: Box::new(ret_ty.cloned().unwrap_or(RustType::Unit)),
            };
            let js_fn_rendered = self.program.render_type(scope_id, &js_fn_ty);
            let arg_tuple = match prepared_params {
                [] => String::new(),
                [(single, _)] => format!("{single},"),
                many => many
                    .iter()
                    .map(|(n, _)| n.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
            };
            let _ = writeln!(
                out,
                "{pad}    self.as_value().read::<{js_fn_rendered}>().call(({arg_tuple}))"
            );
        } else {
            let js_val = self.program.mires_ty(scope_id, "JsValue");
            let js_arr = self.program.mires_ty(scope_id, "JsArray");
            let resolved_ret = ret_ty.map(|r| self.resolve_inline_alias_ty(scope_id, r));
            if is_variadic {
                let (last_pair, fixed) = prepared_params
                    .split_last()
                    .expect("variadic signature has at least one parameter");
                let _ = writeln!(
                    out,
                    "{pad}    let mut __mires_args: ::std::vec::Vec<{js_val}> = ::std::vec::Vec::new();"
                );
                for (name, ty) in fixed {
                    let arg_expr = self.hybrid_arg_to_js_expr(name, ty, scope_id, &js_val);
                    let _ = writeln!(out, "{pad}    __mires_args.push({arg_expr});");
                }
                let elem_ty = match &last_pair.1 {
                    RustType::SliceRef(inner) => inner.as_ref(),
                    other => other,
                };
                let elem_expr = self.hybrid_arg_to_js_expr("__v", elem_ty, scope_id, &js_val);
                let _ = writeln!(
                    out,
                    "{pad}    for &__v in {} {{ __mires_args.push({elem_expr}); }}",
                    last_pair.0
                );
                let call_expr = format!(
                    "::mires::invoke(self.as_value(), {js_val}::undefined(), &__mires_args)"
                );
                emit_hybrid_invoke_return(out, &pad, &call_expr, resolved_ret.as_ref(), &js_arr);
            } else {
                let arg_exprs: Vec<String> = prepared_params
                    .iter()
                    .map(|(name, ty)| self.hybrid_arg_to_js_expr(name, ty, scope_id, &js_val))
                    .collect();
                let call_expr = format!(
                    "::mires::invoke(self.as_value(), {js_val}::undefined(), &[{}])",
                    arg_exprs.join(", ")
                );
                emit_hybrid_invoke_return(out, &pad, &call_expr, resolved_ret.as_ref(), &js_arr);
            }
        }
        let _ = writeln!(out, "{pad}}}\n");
    }

    pub(super) fn resolve_ergonomic_param_ty(
        &self,
        scope_id: ScopeId<'_>,
        ty: &RustType,
    ) -> RustType {
        let mut cur = ty.clone();
        for _ in 0..4 {
            let RustType::Named { path, args } = &cur else {
                break;
            };
            let Some((def_scope, _, sym)) = self
                .program
                .lookup_symbol_by_rust_path_with_meta(scope_id, path)
            else {
                break;
            };
            match sym.shape.alias_target() {
                Some(TypeAliasTarget::JsValue) => {
                    cur = RustType::js_value();
                }
                Some(TypeAliasTarget::InlineTemplate(tpl)) => {
                    if tpl.params.len() != args.len() {
                        break;
                    }
                    if def_scope.as_deref() != scope_id.as_option()
                        && rust_type_has_relative_named(&tpl.rhs)
                    {
                        break;
                    }
                    let next = if tpl.params.is_empty() {
                        tpl.rhs.clone()
                    } else {
                        // `substitute_params` sanitizes `Option<T>` (and `()` in `JsFn` arg slots)
                        // to `JsValue`, which diverges from Rust's verbatim expansion of
                        // `type Alias<T> = JsFn<(T, ...), ...>`. Skip unfolding when an argument
                        // would be rewritten so wrapper signatures always match the raw binding.
                        if let RustType::JsFn { args: fn_args, .. } = &tpl.rhs {
                            let would_diverge =
                                tpl.params.iter().zip(args.iter()).any(|((_, p), a)| {
                                    a.is_option()
                                        || (a.is_unit()
                                            && fn_args.iter().any(|fa| fa.mentions_param(p)))
                                });
                            if would_diverge {
                                break;
                            }
                        }
                        let mut subst = BTreeMap::new();
                        for ((_, param_name), arg_ty) in tpl.params.iter().zip(args.iter()) {
                            subst.insert(param_name.clone(), arg_ty.clone());
                        }
                        tpl.rhs.substitute_params(&subst)
                    };
                    if next == cur {
                        break;
                    }
                    cur = next;
                }
                _ => break,
            }
        }
        cur
    }

    /// Erases method/function-level type parameters that are completely unobservable in the
    /// return type and appear solely as the return type of a callback parameter (e.g.
    /// `handleSubmit<TResult>(onValid: SubmitHandler<T, TResult>) => ... -> Promise`).
    /// Replacing such callback-return-only type parameters with `JsValue` avoids uninferable
    /// method generics and enables `IntoJsFn` closure wrappers (including void closures).
    pub(super) fn erase_callback_return_only_tps(
        &self,
        scope_id: ScopeId<'_>,
        candidate_tps: &[String],
        prepared_params: &mut [(String, RustType)],
        ret_ty: Option<&RustType>,
    ) {
        if candidate_tps.is_empty() {
            return;
        }
        let mut subst: BTreeMap<String, RustType> = BTreeMap::new();
        for tp in candidate_tps {
            if ret_ty.is_some_and(|r| r.mentions_param(tp)) {
                continue;
            }
            let mut seen_in_param = false;
            let mut only_cb_return = true;
            for (_, param_ty) in prepared_params.iter() {
                if !param_ty.mentions_param(tp) {
                    continue;
                }
                seen_in_param = true;
                let resolved = self.resolve_ergonomic_param_ty(scope_id, param_ty);
                let cb = match resolved {
                    RustType::Option(inner) => self.resolve_ergonomic_param_ty(scope_id, &inner),
                    other => other,
                };
                match cb {
                    RustType::JsFn { args, ret }
                        if args.len() <= 4
                            && !args.iter().any(|a| a.mentions_param(tp))
                            && matches!(*ret, RustType::GenericParam(ref p) if p == tp) => {}
                    _ => {
                        only_cb_return = false;
                        break;
                    }
                }
            }
            if seen_in_param && only_cb_return {
                subst.insert(tp.clone(), RustType::js_value());
            }
        }
        if !subst.is_empty() {
            // Only apply callback-return-only erasure when doing so leaves no other live
            // function/method-level type parameters, because `IntoJsFn` ergonomic wrappers only
            // activate when `kept_tps.is_empty()`. Otherwise erasing `B -> JsValue` while `A`
            // stays generic would drop the callback's generic return type without enabling
            // closure conversion.
            let leaves_other_kept_tp = candidate_tps.iter().any(|tp| {
                !subst.contains_key(tp)
                    && (ret_ty.is_some_and(|r| r.mentions_param(tp))
                        || prepared_params.iter().any(|(_, ty)| ty.mentions_param(tp)))
            });
            if !leaves_other_kept_tp {
                for (_, param_ty) in prepared_params.iter_mut() {
                    *param_ty = param_ty.substitute_params(&subst);
                }
            }
        }
    }

    pub(super) fn classify_ergonomic_param(
        &self,
        scope_id: ScopeId<'_>,
        ty: &RustType,
    ) -> WrapperParamKind {
        if matches!(ty, RustType::SliceRef(_)) {
            return WrapperParamKind::Direct(ty.clone());
        }
        match self.resolve_ergonomic_param_ty(scope_id, ty) {
            RustType::Mires(MiresBuiltin::JsValue) => WrapperParamKind::IntoJsArg,
            RustType::JsFn { args, ret } if args.len() <= 4 => {
                WrapperParamKind::IntoJsFn { args, ret: *ret }
            }
            RustType::Option(inner) => match self.resolve_ergonomic_param_ty(scope_id, &inner) {
                RustType::Mires(MiresBuiltin::JsValue) => WrapperParamKind::IntoOptionalJsArg,
                RustType::JsFn { args, ret } if args.len() <= 4 => {
                    WrapperParamKind::IntoOptionalJsFn { args, ret: *ret }
                }
                _ => WrapperParamKind::Direct(ty.clone()),
            },
            _ => WrapperParamKind::Direct(ty.clone()),
        }
    }

    fn format_js_fn_args_tuple(&self, scope_id: ScopeId<'_>, args: &[RustType]) -> String {
        match args {
            [] => "()".to_owned(),
            [single] => format!("({},)", self.program.render_type(scope_id, single)),
            many => format!(
                "({})",
                many.iter()
                    .map(|a| self.program.render_type(scope_id, a))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }

    pub(super) fn build_wrapper_sig_and_args(
        &self,
        prepared_params: &[(String, RustType)],
        kinds: &[WrapperParamKind],
        taken_generics: &mut BTreeSet<String>,
        scope_id: ScopeId<'_>,
    ) -> BuiltWrapperSig {
        let mut marker_generics = Vec::new();
        let mut wrapper_params = Vec::with_capacity(prepared_params.len());
        let mut call_args = Vec::with_capacity(prepared_params.len());
        let mut next_marker = 0usize;

        for ((arg_ident, _), kind) in prepared_params.iter().zip(kinds.iter()) {
            match kind {
                WrapperParamKind::Direct(ty) => {
                    let ty_rendered = self.program.render_type(scope_id, ty);
                    wrapper_params.push(format!("{arg_ident}: {ty_rendered}"));
                    call_args.push(arg_ident.clone());
                }
                WrapperParamKind::StringEnum { enum_path, is_opt } => {
                    if *is_opt {
                        let opt_prefix = if self.program.is_ident_shadowed(scope_id, "Option") {
                            "::core::option::Option"
                        } else {
                            "Option"
                        };
                        wrapper_params.push(format!("{arg_ident}: {opt_prefix}<{enum_path}>"));
                        call_args.push(format!("{arg_ident}.map({enum_path}::as_str)"));
                    } else {
                        wrapper_params.push(format!("{arg_ident}: {enum_path}"));
                        call_args.push(format!("{arg_ident}.as_str()"));
                    }
                }
                WrapperParamKind::IntoJsArg => {
                    let m = allocate_marker_generic(taken_generics, &mut next_marker);
                    wrapper_params.push(format!("{arg_ident}: impl ::mires::IntoJsArg<{m}>"));
                    call_args.push(format!("::mires::IntoJsArg::into_js_arg({arg_ident})"));
                    marker_generics.push(m);
                }
                WrapperParamKind::IntoOptionalJsArg => {
                    let m = allocate_marker_generic(taken_generics, &mut next_marker);
                    wrapper_params
                        .push(format!("{arg_ident}: impl ::mires::IntoOptionalJsArg<{m}>"));
                    call_args.push(format!(
                        "::mires::IntoOptionalJsArg::into_optional_js_arg({arg_ident})"
                    ));
                    marker_generics.push(m);
                }
                WrapperParamKind::IntoJsFn { args, ret } => {
                    let m = allocate_marker_generic(taken_generics, &mut next_marker);
                    let args_tuple = self.format_js_fn_args_tuple(scope_id, args);
                    let ret_rendered = self.program.render_type(scope_id, ret);
                    wrapper_params.push(format!(
                        "{arg_ident}: impl ::mires::IntoJsFn<{args_tuple}, {ret_rendered}, {m}>"
                    ));
                    call_args.push(format!("::mires::IntoJsFn::into_js_fn({arg_ident})"));
                    marker_generics.push(m);
                }
                WrapperParamKind::IntoOptionalJsFn { args, ret } => {
                    let m = allocate_marker_generic(taken_generics, &mut next_marker);
                    let args_tuple = self.format_js_fn_args_tuple(scope_id, args);
                    let ret_rendered = self.program.render_type(scope_id, ret);
                    wrapper_params.push(format!(
                        "{arg_ident}: impl ::mires::IntoOptionalJsFn<{args_tuple}, {ret_rendered}, {m}>"
                    ));
                    call_args.push(format!(
                        "::mires::IntoOptionalJsFn::into_optional_js_fn({arg_ident})"
                    ));
                    marker_generics.push(m);
                }
            }
        }

        BuiltWrapperSig {
            marker_generics,
            wrapper_params,
            call_args,
        }
    }

    fn resolve_inline_alias_ty(&self, scope_id: ScopeId<'_>, ty: &RustType) -> RustType {
        let RustType::Named { path, args } = ty else {
            return ty.clone();
        };
        let Some((_, _, sym)) = self
            .program
            .lookup_symbol_by_rust_path_with_meta(scope_id, path)
        else {
            return ty.clone();
        };
        let Some(TypeAliasTarget::InlineTemplate(tpl)) = sym.shape.alias_target() else {
            return ty.clone();
        };
        if tpl.params.is_empty() {
            return tpl.rhs.clone();
        }
        let mut subst = BTreeMap::new();
        for ((_, param_name), arg_ty) in tpl.params.iter().zip(args.iter()) {
            subst.insert(param_name.clone(), arg_ty.clone());
        }
        tpl.rhs.substitute_params(&subst)
    }

    fn map_no_getter_callable_field_type(
        &mut self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        type_param_set: &BTreeSet<String>,
    ) -> RustType {
        let mut scratch = EmitSink::default();
        let mapped = self.program.map_type(
            ty,
            TypePos::Field,
            scope_id,
            type_param_set,
            None,
            Some(&mut scratch),
        );
        self.sink
            .used_mires_imports
            .extend(scratch.used_mires_imports);
        self.sink
            .used_tuple_arities
            .extend(scratch.used_tuple_arities);
        self.sink.referenced_types.extend(scratch.referenced_types);
        // When a named callable type alias (e.g. variadic `UseMutateFunction<...>`) cannot be
        // represented as `JsFn` and degrades to `JsValue`, preserve the semantic alias name on
        // the `#[js(no_getter)]` field instead of flattening it to bare `JsValue`.
        if matches!(mapped, RustType::Mires(MiresBuiltin::JsValue)) {
            if let TsType::Reference(type_ref) = unwrap_parens(ty) {
                if let [name] = type_ref.path.as_slice() {
                    if let Some((owner_scope, sym)) = self
                        .program
                        .lookup_visible_symbol_with_scope(scope_id, name)
                    {
                        if matches!(
                            sym.shape,
                            SymbolShape::TypeAlias {
                                target: TypeAliasTarget::JsValue,
                                ..
                            }
                        ) && sym.shape.has_no_kept_params()
                        {
                            self.sink
                                .referenced_types
                                .insert((owner_scope, name.clone()));
                            return RustType::Named {
                                path: sym.rust_name.clone(),
                                args: Vec::new(),
                            };
                        }
                    }
                } else if let Some((ns_key, item_key, sym)) = self
                    .program
                    .resolve_qualified_symbol(scope_id, &type_ref.path)
                {
                    if matches!(
                        sym.shape,
                        SymbolShape::TypeAlias {
                            target: TypeAliasTarget::JsValue,
                            ..
                        }
                    ) && sym.shape.has_no_kept_params()
                    {
                        let qualified =
                            self.program
                                .qualify_ns_item(scope_id, &ns_key, &sym.rust_name);
                        self.sink.referenced_types.insert((Some(ns_key), item_key));
                        return RustType::Named {
                            path: qualified,
                            args: Vec::new(),
                        };
                    }
                }
            }
        }
        mapped
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "emits inherent as_promise, From<Self> for Promise/TypedPromise, and sound IntoFuture impls"
    )]
    pub(super) fn emit_promise_extends_impls(
        &self,
        inherent_out: &mut String,
        trait_out: &mut String,
        type_name: &str,
        generics_decl: &str,
        type_param_list: &[String],
        promise_ext: &PromiseExtendsInfo,
        has_as_promise: bool,
        scope_id: ScopeId<'_>,
        indent: usize,
    ) {
        let pad = " ".repeat(indent);
        let inner_rendered = self.program.render_type(scope_id, &promise_ext.rust_inner);
        let typed_promise = format!("::mires::TypedPromise<{inner_rendered}>");
        if !has_as_promise {
            let _ = writeln!(
                inherent_out,
                "{pad}impl{generics_decl} {type_name}{generics_decl} {{"
            );
            let _ = writeln!(inherent_out, "{pad}    #[inline]");
            let _ = writeln!(inherent_out, "{pad}    #[must_use]");
            let _ = writeln!(
                inherent_out,
                "{pad}    pub fn as_promise(self) -> {typed_promise} {{"
            );
            let _ = writeln!(
                inherent_out,
                "{pad}        ::mires::TypedPromise::from_promise(::mires::Promise::resolve(self.as_value()))"
            );
            let _ = writeln!(inherent_out, "{pad}    }}");
            let _ = writeln!(inherent_out, "{pad}}}\n");
        }
        let _ = writeln!(
            trait_out,
            "{pad}impl{generics_decl} ::core::convert::From<{type_name}{generics_decl}> for {typed_promise} {{"
        );
        let _ = writeln!(trait_out, "{pad}    #[inline]");
        let _ = writeln!(
            trait_out,
            "{pad}    fn from(value: {type_name}{generics_decl}) -> Self {{"
        );
        let _ = writeln!(
            trait_out,
            "{pad}        ::mires::TypedPromise::from_promise(::mires::Promise::resolve(value.as_value()))"
        );
        let _ = writeln!(trait_out, "{pad}    }}");
        let _ = writeln!(trait_out, "{pad}}}\n");
        let _ = writeln!(
            trait_out,
            "{pad}impl{generics_decl} ::core::convert::From<{type_name}{generics_decl}> for ::mires::Promise {{"
        );
        let _ = writeln!(trait_out, "{pad}    #[inline]");
        let _ = writeln!(
            trait_out,
            "{pad}    fn from(value: {type_name}{generics_decl}) -> Self {{"
        );
        let _ = writeln!(
            trait_out,
            "{pad}        ::mires::Promise::resolve(value.as_value())"
        );
        let _ = writeln!(trait_out, "{pad}    }}");
        let _ = writeln!(trait_out, "{pad}}}\n");

        let can_await_typed = self.is_host_call_return_type(scope_id, &promise_ext.rust_inner);
        let (await_inner, where_clause) = if can_await_typed {
            let inner_mentions_tp = type_param_list
                .iter()
                .any(|tp| promise_ext.rust_inner.mentions_param(tp));
            let clause = if inner_mentions_tp {
                format!("\n{pad}where\n{pad}    {inner_rendered}: ::mires::HostCallReturn,")
            } else {
                String::new()
            };
            (inner_rendered, clause)
        } else {
            ("::mires::JsValue".to_owned(), String::new())
        };
        let _ = writeln!(
            trait_out,
            "{pad}impl{generics_decl} ::core::future::IntoFuture for {type_name}{generics_decl}{where_clause} {{"
        );
        let _ = writeln!(
            trait_out,
            "{pad}    type Output = ::core::result::Result<{await_inner}, ::mires::JsValue>;"
        );
        let _ = writeln!(
            trait_out,
            "{pad}    type IntoFuture = ::mires::TypedPromiseFuture<{await_inner}>;"
        );
        let _ = writeln!(trait_out, "{pad}    #[inline]");
        let _ = writeln!(
            trait_out,
            "{pad}    fn into_future(self) -> Self::IntoFuture {{"
        );
        let _ = writeln!(
            trait_out,
            "{pad}        ::core::future::IntoFuture::into_future(::mires::TypedPromise::<{await_inner}>::from_promise(::mires::Promise::resolve(self.as_value())))"
        );
        let _ = writeln!(trait_out, "{pad}    }}");
        let _ = writeln!(trait_out, "{pad}}}\n");
    }

    fn is_host_value_type(&self, scope_id: ScopeId<'_>, ty: &RustType) -> bool {
        match self.resolve_ergonomic_param_ty(scope_id, ty) {
            RustType::Primitive(_)
            | RustType::StrRef
            | RustType::Mires(_)
            | RustType::SelfTy
            | RustType::TypedPromise(_)
            | RustType::JsFn { .. }
            | RustType::GenericParam(_) => true,
            RustType::Named { path, .. } => {
                if matches!(
                    path.as_str(),
                    "mires_web::Response" | "mires_react::Callback" | "mires_react::NumOrStr"
                ) {
                    return false;
                }
                !self
                    .program
                    .lookup_symbol_by_rust_path_with_meta(scope_id, &path)
                    .is_some_and(|(_, _, sym)| {
                        matches!(sym.shape, SymbolShape::StringUnionEnum { .. })
                    })
            }
            RustType::JsArray(inner) => {
                matches!(inner.as_ref(), RustType::Mires(MiresBuiltin::JsValue))
            }
            RustType::Unit
            | RustType::OwnedString
            | RustType::Option(_)
            | RustType::SliceRef(_) => false,
        }
    }

    pub(super) fn is_host_call_return_type(&self, scope_id: ScopeId<'_>, ty: &RustType) -> bool {
        match self.resolve_ergonomic_param_ty(scope_id, ty) {
            RustType::Unit => true,
            RustType::StrRef => false,
            other => self.is_host_value_type(scope_id, &other),
        }
    }

    fn collect_hybrid_host_bounds(
        &self,
        scope_id: ScopeId<'_>,
        ty: &RustType,
        all_generic_names: &BTreeSet<String>,
        out: &mut BTreeSet<String>,
    ) {
        match self.resolve_inline_alias_ty(scope_id, ty) {
            RustType::GenericParam(p) if all_generic_names.contains(&p) => {
                out.insert(p);
            }
            RustType::Option(inner) | RustType::SliceRef(inner) | RustType::JsArray(inner) => {
                self.collect_hybrid_host_bounds(scope_id, &inner, all_generic_names, out);
            }
            _ => {}
        }
    }

    fn hybrid_arg_to_js_expr(
        &self,
        expr: &str,
        ty: &RustType,
        scope_id: ScopeId<'_>,
        js_val: &str,
    ) -> String {
        match self.resolve_inline_alias_ty(scope_id, ty) {
            RustType::Mires(MiresBuiltin::JsValue) => expr.to_owned(),
            RustType::JsArray(_) => format!("{expr}.as_value()"),
            RustType::Option(inner) => {
                let inner_expr = self.hybrid_arg_to_js_expr("__v", &inner, scope_id, js_val);
                format!(
                    "match {expr} {{ ::core::option::Option::Some(__v) => {inner_expr}, ::core::option::Option::None => {js_val}::undefined() }}"
                )
            }
            _ => format!("{js_val}::erase({expr})"),
        }
    }

    fn emit_interface_impl_block(
        &mut self,
        spec: &InterfaceImplSpec<'_>,
    ) -> (Option<String>, Option<String>) {
        // Emit attached `js_bindings! { impl ... }` block if the interface has required methods
        // or index signatures, plus an inherent wrapper `impl` block when any method accepts
        // ergonomic `IntoJsArg` / `IntoJsFn` parameters.
        if spec.methods.is_empty() && spec.indexers.is_empty() {
            return (None, None);
        }
        let mut used_impl_methods: BTreeSet<String> = [
            "as_value",
            "as_object",
            "from_value_unchecked",
            "builder",
            "default_builder",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let mut reserved_method_names = used_impl_methods.clone();
        for f in spec.fields {
            let raw = strip_raw_prefix(&f.rust_ident);
            if !f.no_getter {
                used_impl_methods.insert(f.rust_ident.clone());
                reserved_method_names.insert(f.rust_ident.clone());
            }
            if f.emit_mutable {
                used_impl_methods.insert(format!("set_{raw}"));
                reserved_method_names.insert(format!("set_{raw}"));
            }
        }
        for m in spec.methods {
            if let TsInterfaceMember::Method { name, .. } = m {
                reserved_method_names.insert(sanitize_snake_ident(name));
            }
        }

        let mut impl_methods_buf = String::new();
        let mut wrapper_methods_buf = String::new();
        let impl_indent = spec.indent + 4;
        let member_owner = ImplMemberCtx {
            scope_id: spec.scope_id,
            type_params: spec.type_param_set,
            self_name: spec.struct_name,
            indent: impl_indent + 4,
        };

        let mut method_groups: Vec<(String, Vec<&TsInterfaceMember>)> = Vec::new();
        let mut method_group_idx: BTreeMap<String, usize> = BTreeMap::new();
        for m in spec.methods {
            if let TsInterfaceMember::Method { name, .. } = m {
                if let Some(&idx) = method_group_idx.get(name) {
                    method_groups[idx].1.push(m);
                } else {
                    let idx = method_groups.len();
                    method_group_idx.insert(name.clone(), idx);
                    method_groups.push((name.clone(), vec![m]));
                }
            }
        }
        for (js_name, group) in method_groups {
            let specs: Vec<MethodEmitSpec<'_>> = group
                .into_iter()
                .filter_map(|m| {
                    if let TsInterfaceMember::Method {
                        doc,
                        type_params,
                        params,
                        return_type,
                        ..
                    } = m
                    {
                        Some(MethodEmitSpec {
                            doc: doc.as_deref(),
                            js_name: &js_name,
                            method_type_params: type_params,
                            params,
                            return_type: return_type.as_ref(),
                            receiver: MemberReceiver::Instance,
                            owner_type_params: spec.type_param_list,
                            owner_name: spec.struct_name,
                            scope_id: spec.scope_id,
                            indent: member_owner.indent,
                        })
                    } else {
                        None
                    }
                })
                .collect();
            let mut method_out = ImplEmitOut {
                bindings: &mut impl_methods_buf,
                wrappers: &mut wrapper_methods_buf,
                wrapper_indent: spec.indent + 4,
            };
            self.emit_method_group(
                &mut method_out,
                &specs,
                &mut used_impl_methods,
                &reserved_method_names,
            );
        }
        for idx_sig in spec.indexers {
            if let TsInterfaceMember::IndexSignature {
                doc,
                key_name,
                key_type,
                value_type,
                readonly,
            } = idx_sig
            {
                self.emit_index_signature(
                    &mut impl_methods_buf,
                    &IndexSignatureSpec {
                        doc: doc.as_deref(),
                        key_name,
                        key_type,
                        value_type,
                        readonly: *readonly,
                    },
                    &member_owner,
                    &mut used_impl_methods,
                );
            }
        }

        if impl_methods_buf.is_empty() {
            return (None, None);
        }

        let impl_pad = " ".repeat(impl_indent);
        let mut block = String::new();
        let _ = writeln!(
            block,
            "{impl_pad}impl{} {}{} {{",
            spec.generics_decl, spec.struct_name, spec.generics_decl
        );
        block.push_str(&impl_methods_buf);
        let _ = writeln!(block, "{impl_pad}}}\n");

        let after_block = if wrapper_methods_buf.is_empty() {
            None
        } else {
            let outer_pad = " ".repeat(spec.indent);
            let mut wrap = String::new();
            let _ = writeln!(
                wrap,
                "{outer_pad}impl{} {}{} {{",
                spec.generics_decl, spec.struct_name, spec.generics_decl
            );
            wrap.push_str(&wrapper_methods_buf);
            let _ = writeln!(wrap, "{outer_pad}}}\n");
            Some(wrap)
        };

        (Some(block), after_block)
    }

    pub(super) fn emit_type_alias(
        &mut self,
        alias: &TsTypeAlias,
        scope_id: ScopeId<'_>,
        indent: usize,
    ) -> TypeEmitPieces {
        let pad = " ".repeat(indent);

        // 1. Local utility, mapped, union-of-objects, and non-extendable intersection expansion
        //    (`Partial<I>`, `Required<I>`, `Readonly<I>`, `Pick<I, K>`, `Omit<I, K>`,
        //    `OmitKeyof<Base<T>, 'x'> & { extra: bool }`, `SuccessResult<T> | ErrorResult<E>`).
        if let Some(synthetic) = self.program.expand_utility_alias(alias, scope_id) {
            return self.emit_interface(&synthetic, scope_id, indent);
        }

        // 2. Object literal alias `type Foo = { a: string; }` or extendable intersection
        //    `type Foo = Base & { a: string; }` becomes a zero-allocation `#[js_interface]`!
        if let Some((extends, members)) = extract_object_interface_parts(&alias.ty) {
            let synthetic = TsInterface {
                doc: alias.doc.clone(),
                name: alias.name.clone(),
                export: alias.export.clone(),
                type_params: alias.type_params.clone(),
                extends,
                members,
            };
            return self.emit_interface(&synthetic, scope_id, indent);
        }

        let rust_name = self
            .program
            .lookup_symbol(scope_id, &alias.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| sanitize_type_ident(&alias.name));

        let mut out = String::new();

        // 3. Named string-literal union enum (`export type ChartType = 'line' | 'bar' | 'pie';`
        //    or `type Mode = (typeof Mode)[keyof typeof Mode];`).
        if alias.type_params.is_empty() {
            if let Some(su) = self
                .program
                .extract_resolved_string_literal_union(&alias.ty, scope_id)
            {
                self.emit_string_union_enum(
                    &mut out,
                    alias,
                    &rust_name,
                    &su.literals,
                    scope_id,
                    indent,
                );
                return TypeEmitPieces {
                    before_bindings: out,
                    in_bindings: None,
                    after_bindings: None,
                };
            }
        }

        // 4. Plain Rust type alias, pruning unused generic params (E0091) and breaking alias cycles (E0391).
        let (all_type_params, param_renames) =
            sanitize_type_params_with_renames(&alias.type_params);
        let type_param_set: BTreeSet<String> = all_type_params.iter().cloned().collect();
        let alias_ty = if param_renames.is_empty() {
            alias.ty.clone()
        } else {
            substitute_type(&alias.ty, &param_renames)
        };

        let is_cyclic = self
            .program
            .cyclic_aliases
            .contains(&(scope_id.to_owned_key(), alias.name.clone()));

        let union_doc = describe_literal_union(&alias.ty);
        let mut rhs = if is_cyclic {
            RustType::js_value()
        } else {
            self.program.map_type(
                &alias_ty,
                TypePos::Field,
                scope_id,
                &type_param_set,
                None,
                Some(&mut self.sink),
            )
        };
        // Prevent trivial self-referential alias cycle (`pub type Foo = Foo;`).
        if rhs.is_named(&rust_name) {
            rhs = RustType::js_value();
        }

        let kept_indices: Vec<usize> = if let Some(SymbolEntry {
            shape: SymbolShape::TypeAlias {
                kept_param_indices, ..
            },
            ..
        }) = self.program.lookup_symbol(scope_id, &alias.name)
        {
            kept_param_indices.clone()
        } else {
            all_type_params
                .iter()
                .enumerate()
                .filter(|(_, tp)| rhs.mentions_param(tp))
                .map(|(idx, _)| idx)
                .collect()
        };
        let generics_decl = self.format_decl_generics_with_defaults(
            &alias.type_params,
            &all_type_params,
            &param_renames,
            &kept_indices,
            &rust_name,
            scope_id,
        );

        emit_doc_comment(&mut out, alias.doc.as_deref(), indent);
        if let Some(extra_doc) = union_doc {
            let _ = writeln!(out, "{pad}/// {extra_doc}");
        }
        let rhs_rendered = self.program.render_type(scope_id, &rhs);
        let _ = writeln!(
            out,
            "{pad}pub type {rust_name}{generics_decl} = {rhs_rendered};\n"
        );
        TypeEmitPieces {
            before_bindings: out,
            in_bindings: None,
            after_bindings: None,
        }
    }

    pub(super) fn emit_string_union_enum(
        &self,
        out: &mut String,
        alias: &TsTypeAlias,
        rust_name: &str,
        literals: &[String],
        scope_id: ScopeId<'_>,
        indent: usize,
    ) {
        let pad = " ".repeat(indent);
        let to_js_derive = self.program.mires_ty(scope_id, "ToJs");
        let from_js_derive = self.program.mires_ty(scope_id, "FromJs");
        let js_string_ty = self.program.mires_ty(scope_id, "JsString");
        let js_value_ty = self.program.mires_ty(scope_id, "JsValue");

        let mut used_variants = BTreeSet::new();
        let mut variants: Vec<(String, &str)> = Vec::with_capacity(literals.len());
        for lit in literals {
            let var_ident = string_literal_to_variant_ident(lit, &mut used_variants);
            variants.push((var_ident, lit.as_str()));
        }

        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        emit_doc_comment(out, alias.doc.as_deref(), indent);
        let _ = writeln!(
            out,
            "{pad}#[allow(unexpected_cfgs, reason = \"mires target cfg is supplied by cargo-mires\")]"
        );
        let _ = writeln!(
            out,
            "{pad}#[derive(Clone, Copy, Debug, PartialEq, Eq, {to_js_derive}, {from_js_derive})]"
        );
        let _ = writeln!(out, "{pad}pub enum {rust_name} {{");
        for (var_ident, lit) in &variants {
            let escaped = escape_rust_str(lit);
            let _ = writeln!(out, "{pad}    #[js(rename = \"{escaped}\")]");
            let _ = writeln!(out, "{pad}    {var_ident},");
        }
        let _ = writeln!(out, "{pad}}}\n");

        let _ = writeln!(out, "{pad}impl {rust_name} {{");
        let _ = writeln!(out, "{pad}    #[must_use]");
        let _ = writeln!(out, "{pad}    pub const fn as_str(self) -> &'static str {{");
        let _ = writeln!(out, "{pad}        match self {{");
        for (var_ident, lit) in &variants {
            let escaped = escape_rust_str(lit);
            let _ = writeln!(out, "{pad}            Self::{var_ident} => \"{escaped}\",");
        }
        let _ = writeln!(out, "{pad}        }}");
        let _ = writeln!(out, "{pad}    }}\n");

        let _ = writeln!(out, "{pad}    #[must_use]");
        let _ = writeln!(
            out,
            "{pad}    pub fn to_js_string(self) -> {js_string_ty} {{"
        );
        let _ = writeln!(out, "{pad}        {js_string_ty}::new(self.as_str())");
        let _ = writeln!(out, "{pad}    }}\n");

        let _ = writeln!(out, "{pad}    #[must_use]");
        let _ = writeln!(
            out,
            "{pad}    pub fn from_js_str(value: &str) -> ::core::option::Option<Self> {{"
        );
        let _ = writeln!(out, "{pad}        match value {{");
        for (var_ident, lit) in &variants {
            let escaped = escape_rust_str(lit);
            let _ = writeln!(
                out,
                "{pad}            \"{escaped}\" => ::core::option::Option::Some(Self::{var_ident}),"
            );
        }
        let _ = writeln!(out, "{pad}            _ => ::core::option::Option::None,");
        let _ = writeln!(out, "{pad}        }}");
        let _ = writeln!(out, "{pad}    }}");
        let _ = writeln!(out, "{pad}}}\n");

        let _ = writeln!(
            out,
            "{pad}impl ::core::convert::From<{rust_name}> for {js_string_ty} {{"
        );
        let _ = writeln!(out, "{pad}    fn from(value: {rust_name}) -> Self {{");
        let _ = writeln!(out, "{pad}        value.to_js_string()");
        let _ = writeln!(out, "{pad}    }}");
        let _ = writeln!(out, "{pad}}}\n");

        let _ = writeln!(
            out,
            "{pad}impl ::core::convert::From<{rust_name}> for {js_value_ty} {{"
        );
        let _ = writeln!(out, "{pad}    fn from(value: {rust_name}) -> Self {{");
        let _ = writeln!(out, "{pad}        {js_value_ty}::erase(value.as_str())");
        let _ = writeln!(out, "{pad}    }}");
        let _ = writeln!(out, "{pad}}}\n");

        let _ = writeln!(
            out,
            "{pad}impl ::core::convert::From<{rust_name}> for &'static str {{"
        );
        let _ = writeln!(out, "{pad}    fn from(value: {rust_name}) -> Self {{");
        let _ = writeln!(out, "{pad}        value.as_str()");
        let _ = writeln!(out, "{pad}    }}");
        let _ = writeln!(out, "{pad}}}\n");

        let string_ty = if self.program.is_ident_shadowed(scope_id, "String") {
            "::std::string::String"
        } else {
            "String"
        };
        let _ = writeln!(
            out,
            "{pad}impl ::core::convert::From<{rust_name}> for {string_ty} {{"
        );
        let _ = writeln!(out, "{pad}    fn from(value: {rust_name}) -> Self {{");
        let _ = writeln!(out, "{pad}        Self::from(value.as_str())");
        let _ = writeln!(out, "{pad}    }}");
        let _ = writeln!(out, "{pad}}}\n");

        if self.program.options.use_mires_react {
            let _ = writeln!(
                out,
                "{pad}impl mires_react::IntoPropValue for {rust_name} {{"
            );
            let _ = writeln!(out, "{pad}    #[inline(always)]");
            let _ = writeln!(out, "{pad}    fn into_prop_value(self) -> {js_value_ty} {{");
            let _ = writeln!(out, "{pad}        {js_value_ty}::erase(self.as_str())");
            let _ = writeln!(out, "{pad}    }}");
            let _ = writeln!(out, "{pad}}}\n");
        }
    }

    pub(super) fn emit_enum(
        &self,
        out: &mut String,
        ts_enum: &TsEnum,
        scope_id: ScopeId<'_>,
        indent: usize,
        used_type_ns: &mut BTreeSet<String>,
    ) -> Option<String> {
        let pad = " ".repeat(indent);
        let rust_name = self
            .program
            .lookup_symbol(scope_id, &ts_enum.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| sanitize_type_ident(&ts_enum.name));

        let mut flavor = EnumFlavor::Empty;
        let mut resolved_members: Vec<(Option<&str>, String, EnumConstVal)> = Vec::new();
        let mut next_num: i64 = 0;

        for member in &ts_enum.members {
            let val = match &member.value {
                Some(TsEnumValue::String(s)) => {
                    flavor.observe_string();
                    EnumConstVal::Str(s.clone())
                }
                Some(TsEnumValue::Number(raw)) => {
                    flavor.observe_numeric();
                    if let Ok(parsed) = parse_ts_int(raw) {
                        next_num = parsed.saturating_add(1);
                    }
                    EnumConstVal::Num(format_f64_literal(raw))
                }
                Some(TsEnumValue::Expr(expr)) => {
                    flavor.observe_opaque();
                    EnumConstVal::Opaque(expr.clone())
                }
                None => {
                    flavor.observe_numeric();
                    let current = next_num;
                    next_num = next_num.saturating_add(1);
                    EnumConstVal::Num(format!("{current}.0"))
                }
            };
            resolved_members.push((member.doc.as_deref(), member.name.clone(), val));
        }

        let alias_ty = flavor.rust_alias_type();

        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        emit_doc_comment(out, ts_enum.doc.as_deref(), indent);
        let _ = writeln!(out, "{pad}/// TypeScript enum `{}`.", ts_enum.name);
        let alias_rendered = self.program.render_type(scope_id, &alias_ty);
        let _ = writeln!(out, "{pad}pub type {rust_name} = {alias_rendered};\n");

        if resolved_members.is_empty() {
            return None;
        }

        let mut mod_name = sanitize_snake_ident(&ts_enum.name);
        if used_type_ns.contains(&mod_name) || is_reserved_rust_crate_mod(&mod_name) {
            mod_name = format!("{}_values", strip_raw_prefix(&mod_name));
            while used_type_ns.contains(&mod_name) || is_reserved_rust_crate_mod(&mod_name) {
                mod_name.push('_');
            }
        }
        used_type_ns.insert(mod_name.clone());

        let _ = writeln!(
            out,
            "{pad}/// Constants for TypeScript enum `{}`.",
            ts_enum.name
        );
        let _ = writeln!(out, "{pad}pub mod {mod_name} {{");
        let mut used_consts = BTreeSet::new();
        for (doc, member_name, val) in resolved_members {
            let const_name = allocate_unique_const_ident(&member_name, &mut used_consts);
            match val {
                EnumConstVal::Str(s) => {
                    emit_doc_comment(out, doc, indent + 4);
                    let _ = writeln!(
                        out,
                        "{pad}    pub const {const_name}: &str = \"{}\";",
                        escape_rust_str(&s)
                    );
                }
                EnumConstVal::Num(lit) => {
                    emit_doc_comment(out, doc, indent + 4);
                    let _ = writeln!(out, "{pad}    pub const {const_name}: f64 = {lit};");
                }
                EnumConstVal::Opaque(expr) => {
                    let _ = writeln!(
                        out,
                        "{pad}    // Skipped non-literal enum member `{member_name} = {expr}`"
                    );
                }
            }
        }
        let _ = writeln!(out, "{pad}}}\n");
        Some(mod_name)
    }

    pub(super) fn emit_const(
        &mut self,
        out: &mut String,
        c: &TsConst,
        scope: ScopeEmitCtx<'_>,
        used_fns: &mut BTreeSet<String>,
    ) -> bool {
        let js_target = c.export.js_name(&c.name);
        let js_path = qualify_js_name(scope.js_prefix, js_target);
        if !is_js_name(&js_path) {
            self.sink.warnings.push(format!(
                "skipped constant `{js_path}`: not a valid JS identifier path"
            ));
            return false;
        }
        let pad = " ".repeat(scope.indent);
        let empty_params = BTreeSet::new();
        let ret_ty = self
            .program
            .map_type(
                &c.ty,
                TypePos::Return,
                scope.scope_id,
                &empty_params,
                None,
                Some(&mut self.sink),
            )
            .non_unit_or_js_value();
        let nullable = self.program.is_nullable_return(scope.scope_id, &ret_ty);
        let binding_ret_ty = shift_super_for_binding_mod(&ret_ty);
        let ret_rendered = self.program.render_type(scope.scope_id, &binding_ret_ty);
        let const_src = default_export_value_ident(&c.name, &c.export);
        let rust_fn = allocate_unique_free_fn_ident(const_src, used_fns);

        let mut attr_parts = Vec::new();
        if scope.import_mode.is_global() {
            attr_parts.push("global".to_owned());
        }
        if nullable {
            attr_parts.push("nullable".to_owned());
        }
        attr_parts.push(format!("get = \"{}\"", escape_rust_str(&js_path)));

        emit_doc_comment(out, c.doc.as_deref(), scope.indent);
        let _ = writeln!(out, "{pad}#[js({})]", attr_parts.join(", "));
        let _ = writeln!(out, "{pad}pub fn {rust_fn}() -> {ret_rendered};\n");

        if c.mutable {
            let setter_fn = allocate_unique_free_fn_ident(&format!("set_{const_src}"), used_fns);
            let param_ty = self.program.map_type(
                &c.ty,
                TypePos::Param,
                scope.scope_id,
                &empty_params,
                None,
                Some(&mut self.sink),
            );
            let binding_param_ty = shift_super_for_binding_mod(&param_ty);
            let param_rendered = self.program.render_type(scope.scope_id, &binding_param_ty);
            let mut set_parts = Vec::new();
            if scope.import_mode.is_global() {
                set_parts.push("global".to_owned());
            }
            set_parts.push(format!("set = \"{}\"", escape_rust_str(&js_path)));
            let _ = writeln!(out, "{pad}#[js({})]", set_parts.join(", "));
            let _ = writeln!(out, "{pad}pub fn {setter_fn}(value: {param_rendered});\n");
        }
        true
    }

    /// Formats Rust generic parameter declarations for a `struct`, opaque `type`, or `type` alias,
    /// preserving TypeScript generic defaults on trailing parameters where sound in Rust.
    pub(super) fn format_decl_generics_with_defaults(
        &mut self,
        ts_params: &[TsTypeParam],
        sanitized_names: &[String],
        param_renames: &BTreeMap<String, TsType>,
        kept_indices: &[usize],
        self_rust_name: &str,
        scope_id: ScopeId<'_>,
    ) -> String {
        if kept_indices.is_empty() {
            return String::new();
        }
        // Rust requires defaulted type parameters to form a contiguous trailing suffix.
        let mut default_start = kept_indices.len();
        while default_start > 0 {
            let orig_idx = kept_indices[default_start - 1];
            if ts_params
                .get(orig_idx)
                .and_then(|tp| tp.default.as_ref())
                .is_some()
            {
                default_start -= 1;
            } else {
                break;
            }
        }

        // Build a substitution map for renamed params + pruned params that had TS defaults so
        // defaults referencing an earlier pruned parameter (e.g. `<T = string, U = T>`) stay valid.
        let kept_orig: BTreeSet<usize> = kept_indices.iter().copied().collect();
        let mut subst = param_renames.clone();
        for (idx, tp) in ts_params.iter().enumerate() {
            if kept_orig.contains(&idx) {
                continue;
            }
            if let Some(def) = &tp.default {
                let resolved = if subst.is_empty() {
                    def.clone()
                } else {
                    substitute_type(def, &subst)
                };
                subst.insert(tp.name.clone(), resolved.clone());
                if let Some(san) = sanitized_names.get(idx) {
                    subst.insert(san.clone(), resolved);
                }
            }
        }

        let mut prior_params = BTreeSet::new();
        let mut rendered = Vec::with_capacity(kept_indices.len());
        for (pos, &orig_idx) in kept_indices.iter().enumerate() {
            let Some(name) = sanitized_names.get(orig_idx).cloned() else {
                continue;
            };
            let default_rendered = if pos >= default_start {
                ts_params
                    .get(orig_idx)
                    .and_then(|tp| tp.default.as_ref())
                    .map(|raw_def| {
                        let resolved_def = if subst.is_empty() {
                            raw_def.clone()
                        } else {
                            substitute_type(raw_def, &subst)
                        };
                        let probe = self.program.map_type(
                            &resolved_def,
                            TypePos::GenericArg,
                            scope_id,
                            &prior_params,
                            None,
                            None,
                        );
                        let final_ty = if probe.is_invalid_generic_default()
                            || probe.mentions_named(self_rust_name)
                        {
                            RustType::js_value()
                        } else {
                            let mut tmp_sink = EmitSink {
                                warnings: Vec::new(),
                                used_mires_imports: BTreeSet::new(),
                                used_tuple_arities: BTreeSet::new(),
                                referenced_types: BTreeSet::new(),
                                degraded_types: 0,
                            };
                            let mapped = self.program.map_type(
                                &resolved_def,
                                TypePos::GenericArg,
                                scope_id,
                                &prior_params,
                                None,
                                Some(&mut tmp_sink),
                            );
                            self.sink
                                .used_mires_imports
                                .extend(tmp_sink.used_mires_imports);
                            self.sink
                                .used_tuple_arities
                                .extend(tmp_sink.used_tuple_arities);
                            self.sink.referenced_types.extend(tmp_sink.referenced_types);
                            mapped
                        };
                        self.program.render_type(scope_id, &final_ty)
                    })
            } else {
                None
            };
            prior_params.insert(name.clone());
            rendered.push((name, default_rendered));
        }

        format_generics_with_defaults(&rendered)
    }

    /// Analyzes function/method generic parameters for ergonomic primary binding emission:
    /// - Only generic parameters appearing in **required** parameters can be call-site inferred
    ///   (return-type-only and optional-param-only defaulted params are instantiated to defaults).
    /// - Linked defaults (`TData = TQueryFnData`, `TTransformedValues = TFieldValues`) unify with
    ///   their target parameter when not strongly required at the call site.
    /// - Auxiliary concrete-defaulted params inside options structs (`TError = DefaultError`,
    ///   `TQueryKey extends QueryKey = QueryKey`, `TContext = any`) are substituted with their
    ///   TS default in the primary binding.
    /// - Whenever `>= 1` live generic parameter is collapsed/instantiated, returns a full-generic
    ///   `full_typed_companion` so `<name>_typed<...>` exposes full type-parameter control.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared analyzer for free functions, class/interface methods, and hybrid handle calls"
    )]
    pub(super) fn analyze_fn_generics(
        &self,
        ts_params: &[TsTypeParam],
        sanitized_names: &[String],
        initial_renames: &BTreeMap<String, TsType>,
        owner_type_params: &BTreeSet<String>,
        params: &[TsParam],
        return_type: Option<&TsType>,
        scope_id: ScopeId<'_>,
        self_name: Option<&str>,
    ) -> FnGenericAnalysis {
        let renamed_params: Vec<TsParam> = if initial_renames.is_empty() {
            params.to_vec()
        } else {
            params
                .iter()
                .map(|p| substitute_param(p, initial_renames))
                .collect()
        };
        let renamed_ret = return_type.map(|r| {
            if initial_renames.is_empty() {
                r.clone()
            } else {
                substitute_type(r, initial_renames)
            }
        });

        if !ts_params.iter().any(|tp| tp.default.is_some()) {
            return FnGenericAnalysis {
                primary_tps: sanitized_names.to_vec(),
                primary_params: renamed_params,
                primary_ret: renamed_ret,
                full_typed_companion: None,
            };
        }

        let mut probe_tps = owner_type_params.clone();
        probe_tps.extend(sanitized_names.iter().cloned());
        let fn_tp_set: BTreeSet<String> = sanitized_names.iter().cloned().collect();

        let (all_probe_params, _) =
            self.probe_fn_params(&renamed_params, scope_id, &probe_tps, self_name);
        let mapped_ret = renamed_ret
            .as_ref()
            .map(|r| {
                self.program
                    .map_type(r, TypePos::Return, scope_id, &probe_tps, self_name, None)
            })
            .filter(|r| !r.is_unit());

        let mut live_in_full = BTreeSet::new();
        let mut in_required_param = BTreeSet::new();
        let mut strongly_inferred = BTreeSet::new();
        let mut direct_non_struct_inferred = BTreeSet::new();
        let mut in_return = BTreeSet::new();

        for (param, (_, mapped_ty)) in renamed_params.iter().zip(all_probe_params.iter()) {
            for san in sanitized_names {
                if mapped_ty.mentions_param(san) {
                    live_in_full.insert(san.clone());
                    if !param.kind.is_optional() {
                        in_required_param.insert(san.clone());
                    }
                }
            }
            if !param.kind.is_optional() {
                self.collect_strongly_inferred_params(
                    mapped_ty,
                    scope_id,
                    &fn_tp_set,
                    &mut strongly_inferred,
                );
                self.collect_direct_non_struct_params(
                    mapped_ty,
                    scope_id,
                    &fn_tp_set,
                    &mut direct_non_struct_inferred,
                );
            }
        }
        if let Some(ref ret) = mapped_ret {
            for san in sanitized_names {
                if ret.mentions_param(san) {
                    live_in_full.insert(san.clone());
                    in_return.insert(san.clone());
                }
            }
        }

        // Map TS and sanitized param names -> positional index in `ts_params` to detect linked defaults.
        let mut name_to_idx: BTreeMap<String, usize> = BTreeMap::new();
        for (idx, (tp, san)) in ts_params.iter().zip(sanitized_names.iter()).enumerate() {
            name_to_idx.insert(tp.name.clone(), idx);
            name_to_idx.insert(san.clone(), idx);
        }

        let linked_target = |idx: usize, def: &TsType| -> Option<usize> {
            let TsType::Reference(r) = unwrap_parens(def) else {
                return None;
            };
            if r.path.len() == 1 && r.type_args.is_empty() {
                let target = *name_to_idx.get(&r.path[0])?;
                (target != idx).then_some(target)
            } else {
                None
            }
        };

        let is_top_type_default = |def: &TsType| -> bool {
            matches!(
                unwrap_parens(def),
                TsType::Primitive(TsPrimitive::Unknown | TsPrimitive::Any)
            )
        };

        let mut collapsed_indices = BTreeSet::new();
        for (idx, (tp, san)) in ts_params.iter().zip(sanitized_names.iter()).enumerate() {
            let Some(def) = &tp.default else {
                continue;
            };
            if !live_in_full.contains(san) {
                // Dead / erased generic param: substitute without triggering `_typed`.
                collapsed_indices.insert(idx);
                continue;
            }
            if !in_required_param.contains(san) {
                // Return-type-only or optional-parameter-only defaulted param: not call-site inferrable.
                collapsed_indices.insert(idx);
                continue;
            }
            if linked_target(idx, def).is_some() {
                // Linked default (`TData = TQueryFnData`, `TTransformedValues = TFieldValues`):
                // unify with its target param unless directly strongly required at the call site.
                if !strongly_inferred.contains(san) {
                    collapsed_indices.insert(idx);
                }
                continue;
            }
            if !is_top_type_default(def) && !direct_non_struct_inferred.contains(san) {
                // Auxiliary concrete-defaulted param nested inside an options interface
                // (e.g. `TError = DefaultError`, `TQueryKey extends QueryKey = QueryKey`):
                // substitute with its concrete default unless required for both input & return.
                if !strongly_inferred.contains(san) || !in_return.contains(san) {
                    collapsed_indices.insert(idx);
                }
            }
        }

        if collapsed_indices.is_empty() {
            return FnGenericAnalysis {
                primary_tps: sanitized_names.to_vec(),
                primary_params: renamed_params,
                primary_ret: renamed_ret,
                full_typed_companion: None,
            };
        }

        // Build raw per-param replacement map, then iterate to resolve chained linked defaults
        // (`TTransformedValues -> TFieldValues -> FieldValues`, `TData -> TQueryFnData`).
        let mut collapse_subst: BTreeMap<String, TsType> = BTreeMap::new();
        for &idx in &collapsed_indices {
            let san = &sanitized_names[idx];
            if let Some(def) = &ts_params[idx].default {
                let renamed_def = if initial_renames.is_empty() {
                    def.clone()
                } else {
                    substitute_type(def, initial_renames)
                };
                collapse_subst.insert(san.clone(), renamed_def);
            }
        }
        for _ in 0..ts_params.len() {
            let prev = collapse_subst.clone();
            let mut updated = false;
            for (k, v) in &mut collapse_subst {
                let next = substitute_type(v, &prev);
                if format!("{next:?}") != format!("{v:?}")
                    && !matches!(
                        unwrap_parens(&next),
                        TsType::Reference(r) if r.path.len() == 1 && r.type_args.is_empty() && &r.path[0] == k
                    )
                {
                    *v = next;
                    updated = true;
                }
            }
            if !updated {
                break;
            }
        }

        let collapsed_live_count = collapsed_indices
            .iter()
            .filter(|&&idx| live_in_full.contains(&sanitized_names[idx]))
            .count();

        let primary_tps: Vec<String> = sanitized_names
            .iter()
            .enumerate()
            .filter(|(idx, _)| !collapsed_indices.contains(idx))
            .map(|(_, san)| san.clone())
            .collect();
        let primary_params: Vec<TsParam> = renamed_params
            .iter()
            .map(|p| substitute_param(p, &collapse_subst))
            .collect();
        let primary_ret = renamed_ret
            .as_ref()
            .map(|r| substitute_type(r, &collapse_subst));

        let full_typed_companion = if collapsed_live_count > 0 {
            let full_live_tps: Vec<String> = sanitized_names
                .iter()
                .filter(|san| live_in_full.contains(*san))
                .cloned()
                .collect();
            (!full_live_tps.is_empty()).then_some((full_live_tps, renamed_params, renamed_ret))
        } else {
            None
        };

        FnGenericAnalysis {
            primary_tps,
            primary_params,
            primary_ret,
            full_typed_companion,
        }
    }

    fn collect_strongly_inferred_params(
        &self,
        ty: &RustType,
        scope_id: ScopeId<'_>,
        candidates: &BTreeSet<String>,
        out: &mut BTreeSet<String>,
    ) {
        match ty {
            RustType::GenericParam(name) if candidates.contains(name) => {
                out.insert(name.clone());
            }
            RustType::Option(inner)
            | RustType::JsArray(inner)
            | RustType::TypedPromise(inner)
            | RustType::SliceRef(inner) => {
                self.collect_strongly_inferred_params(inner, scope_id, candidates, out);
            }
            RustType::JsFn { args, ret } => {
                for a in args {
                    self.collect_strongly_inferred_params(a, scope_id, candidates, out);
                }
                self.collect_strongly_inferred_params(ret, scope_id, candidates, out);
            }
            RustType::Named { path, args } => {
                if let Some(req_positions) = self
                    .program
                    .struct_required_field_arg_positions(scope_id, path)
                {
                    for (pos, arg) in args.iter().enumerate() {
                        if req_positions.contains(&pos) {
                            self.collect_strongly_inferred_params(arg, scope_id, candidates, out);
                        }
                    }
                } else {
                    for arg in args {
                        self.collect_strongly_inferred_params(arg, scope_id, candidates, out);
                    }
                }
            }
            _ => {}
        }
    }

    fn collect_direct_non_struct_params(
        &self,
        ty: &RustType,
        scope_id: ScopeId<'_>,
        candidates: &BTreeSet<String>,
        out: &mut BTreeSet<String>,
    ) {
        match ty {
            RustType::GenericParam(name) if candidates.contains(name) => {
                out.insert(name.clone());
            }
            RustType::Option(inner)
            | RustType::JsArray(inner)
            | RustType::TypedPromise(inner)
            | RustType::SliceRef(inner) => {
                self.collect_direct_non_struct_params(inner, scope_id, candidates, out);
            }
            RustType::JsFn { args, ret } => {
                for a in args {
                    self.collect_direct_non_struct_params(a, scope_id, candidates, out);
                }
                self.collect_direct_non_struct_params(ret, scope_id, candidates, out);
            }
            RustType::Named { path, args }
                if self
                    .program
                    .struct_required_field_arg_positions(scope_id, path)
                    .is_none() =>
            {
                for arg in args {
                    self.collect_direct_non_struct_params(arg, scope_id, candidates, out);
                }
            }
            _ => {}
        }
    }

    pub(super) fn probe_fn_params(
        &self,
        params: &[TsParam],
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: Option<&str>,
    ) -> (Vec<(String, RustType)>, bool) {
        let mut out = Vec::with_capacity(params.len());
        let mut used_names = BTreeSet::new();
        let mut is_variadic = false;
        for (idx, param) in params.iter().enumerate() {
            let mut rust_name = sanitize_param_ident(&param.name, idx);
            let base = strip_raw_prefix(&rust_name).to_owned();
            let mut n = 2usize;
            while !used_names.insert(rust_name.clone()) {
                rust_name = format!("{base}_{n}");
                n += 1;
            }
            let is_last = idx + 1 == params.len();
            let rust_ty = match param.kind {
                ParamKind::Rest if is_last => {
                    is_variadic = true;
                    let inner = match unwrap_parens(&param.ty) {
                        TsType::Array(elem) => Some(elem.as_ref()),
                        TsType::Reference(r)
                            if r.path.len() == 1
                                && matches!(r.path[0].as_str(), "Array" | "ReadonlyArray") =>
                        {
                            r.type_args.first()
                        }
                        _ => None,
                    };
                    let elem_ty = match inner {
                        Some(TsType::Primitive(TsPrimitive::String)) => RustType::StrRef,
                        Some(elem) => self.program.map_type(
                            elem,
                            TypePos::GenericArg,
                            scope_id,
                            type_params,
                            self_name,
                            None,
                        ),
                        None => RustType::js_value(),
                    };
                    RustType::SliceRef(Box::new(elem_ty))
                }
                ParamKind::Optional => self
                    .program
                    .map_type(
                        &param.ty,
                        TypePos::Param,
                        scope_id,
                        type_params,
                        self_name,
                        None,
                    )
                    .option_wrap(),
                ParamKind::Required | ParamKind::Rest => self.program.map_type(
                    &param.ty,
                    TypePos::Param,
                    scope_id,
                    type_params,
                    self_name,
                    None,
                ),
            };
            out.push((rust_name, rust_ty));
        }
        (out, is_variadic)
    }

    pub(super) fn probe_return_type(
        &self,
        ret: Option<&TsType>,
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: Option<&str>,
    ) -> Option<RustType> {
        ret.and_then(|ty| {
            let mapped =
                self.program
                    .map_type(ty, TypePos::Return, scope_id, type_params, self_name, None);
            (!mapped.is_unit()).then_some(mapped)
        })
    }

    /// Builds the parameter list for `<name>_with(...)`:
    /// - When `o == 1` (single trailing optional param), unwraps that parameter to required `T`
    ///   (stripping `| undefined` so callers never write `Some(...)`).
    /// - When `o >= 2`, preserves all trailing optional parameters as `Option<T1>, Option<T2>, ...`.
    pub(super) fn build_with_params(&self, params: &[TsParam], req_count: usize) -> Vec<TsParam> {
        let opt_count = params.len().saturating_sub(req_count);
        let mut out = params.to_vec();
        if opt_count == 1 {
            if let Some(last) = out.last_mut() {
                last.kind = ParamKind::Required;
                let stripped = strip_undefined(&last.ty);
                if !matches!(stripped, TsType::Primitive(TsPrimitive::Never)) {
                    last.ty = stripped;
                }
            }
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "deduplicates overloads by params+return, splits trailing optionals, and emits _typed companions"
    )]
    fn emit_function_group(
        &mut self,
        out: &mut FunctionEmitOut<'_>,
        group: &[&TsFunction],
        scope: ScopeEmitCtx<'_>,
        used_fns: &mut BTreeSet<String>,
        reserved_fn_names: &BTreeSet<String>,
    ) -> usize {
        let Some(first) = group.first() else {
            return 0;
        };
        let js_target = first.export.js_name(&first.name);
        let js_path = qualify_js_name(scope.js_prefix, js_target);
        if !is_js_name(&js_path) {
            self.sink.warnings.push(format!(
                "skipped function `{js_path}`: not a valid JS identifier path"
            ));
            return 0;
        }

        let empty_owner = BTreeSet::new();
        struct LoweredFn<'b> {
            doc: Option<&'b str>,
            primary_tps: Vec<String>,
            primary_params: Vec<TsParam>,
            primary_ret: Option<TsType>,
            probe_params: Vec<(String, RustType)>,
            req_count: usize,
            opt_count: usize,
        }

        let mut deduped: Vec<LoweredFn<'_>> = Vec::new();
        let mut dedup_map: BTreeMap<CanonicalParamSig, usize> = BTreeMap::new();
        let mut typed_companions: Vec<TypedCompanion<'_>> = Vec::new();
        let mut typed_dedup: BTreeMap<CanonicalParamSig, usize> = BTreeMap::new();

        for &f in group {
            let (all_type_param_list, param_renames) =
                sanitize_type_params_with_renames(&f.type_params);
            let analysis = self.analyze_fn_generics(
                &f.type_params,
                &all_type_param_list,
                &param_renames,
                &empty_owner,
                &f.params,
                f.return_type.as_ref(),
                scope.scope_id,
                None,
            );
            let tp_set: BTreeSet<String> = analysis.primary_tps.iter().cloned().collect();
            let (probe_params, is_variadic) =
                self.probe_fn_params(&analysis.primary_params, scope.scope_id, &tp_set, None);
            let probe_ret = self.probe_return_type(
                analysis.primary_ret.as_ref(),
                scope.scope_id,
                &tp_set,
                None,
            );
            let canon =
                canonicalize_param_sig(&probe_params, probe_ret.as_ref(), &tp_set, is_variadic);
            let (req_count, opt_count) = split_trailing_optional_params(&analysis.primary_params);

            let entry = LoweredFn {
                doc: f.doc.as_deref(),
                primary_tps: analysis.primary_tps,
                primary_params: analysis.primary_params,
                primary_ret: analysis.primary_ret,
                probe_params,
                req_count,
                opt_count,
            };
            let dedup_slot = if let Some(&slot) = dedup_map.get(&canon) {
                let prev_doc = deduped[slot].doc;
                deduped[slot] = LoweredFn {
                    doc: entry.doc.or(prev_doc),
                    ..entry
                };
                slot
            } else {
                let slot = deduped.len();
                dedup_map.insert(canon, slot);
                deduped.push(entry);
                slot
            };

            if let Some((t_tps, t_params, t_ret)) = analysis.full_typed_companion {
                let t_set: BTreeSet<String> = t_tps.iter().cloned().collect();
                let (t_probe, t_var) =
                    self.probe_fn_params(&t_params, scope.scope_id, &t_set, None);
                let t_ret_probe =
                    self.probe_return_type(t_ret.as_ref(), scope.scope_id, &t_set, None);
                let t_canon = canonicalize_param_sig(&t_probe, t_ret_probe.as_ref(), &t_set, t_var);
                if let Some(&slot) = typed_dedup.get(&t_canon) {
                    let prev_doc = typed_companions[slot].doc;
                    typed_companions[slot].doc = f.doc.as_deref().or(prev_doc);
                    typed_companions[slot].tps = t_tps;
                    typed_companions[slot].params = t_params;
                    typed_companions[slot].ret = t_ret;
                    typed_companions[slot].owner_slots.insert(dedup_slot);
                } else {
                    let slot = typed_companions.len();
                    typed_dedup.insert(t_canon, slot);
                    let mut owner_slots = BTreeSet::new();
                    owner_slots.insert(dedup_slot);
                    typed_companions.push(TypedCompanion {
                        doc: f.doc.as_deref(),
                        tps: t_tps,
                        params: t_params,
                        ret: t_ret,
                        owner_slots,
                    });
                }
            }
        }

        let candidates: Vec<OverloadCandidate<'_>> = deduped
            .iter()
            .map(|item| OverloadCandidate {
                req_count: item.req_count,
                opt_count: item.opt_count,
                req_params: &item.probe_params[..item.req_count],
            })
            .collect();
        let primary_idx = choose_primary_overload_index(&candidates, self.program, scope.scope_id);
        let primary_req_params =
            &deduped[primary_idx].probe_params[..deduped[primary_idx].req_count];

        let mut order: Vec<usize> = Vec::with_capacity(deduped.len());
        order.push(primary_idx);
        for i in 0..deduped.len() {
            if i != primary_idx {
                order.push(i);
            }
        }

        let fn_name_src = default_export_value_ident(&first.name, &first.export);
        let base_fn_ident = sanitize_non_raw_snake_ident(fn_name_src);
        let mut emitted_sig_names: BTreeMap<CanonicalParamSig, String> = BTreeMap::new();
        let mut emitted_count = 0usize;

        for idx in order {
            let item = &deduped[idx];
            let this_req_params = &item.probe_params[..item.req_count];
            let tp_set: BTreeSet<String> = item.primary_tps.iter().cloned().collect();
            let probe_ret =
                self.probe_return_type(item.primary_ret.as_ref(), scope.scope_id, &tp_set, None);

            if item.opt_count == 0 {
                let (probe, is_var) =
                    self.probe_fn_params(&item.primary_params, scope.scope_id, &tp_set, None);
                let canon = canonicalize_param_sig(&probe, probe_ret.as_ref(), &tp_set, is_var);
                if emitted_sig_names.contains_key(&canon) {
                    continue;
                }
                let rust_fn = allocate_overload_ident(
                    &OverloadNameSpec {
                        js_name: fn_name_src,
                        is_primary: idx == primary_idx,
                        primary_req_params,
                        this_req_params,
                        reserved: reserved_fn_names,
                        free_fn: true,
                    },
                    used_fns,
                );
                emitted_sig_names.insert(canon, rust_fn.clone());
                self.emit_one_function_binding(
                    out,
                    item.doc,
                    &rust_fn,
                    &js_path,
                    &item.primary_tps,
                    &item.primary_params,
                    item.primary_ret.as_ref(),
                    scope,
                );
                emitted_count += 1;
            } else {
                let req_slice = &item.primary_params[..item.req_count];
                let (req_probe, _) = self.probe_fn_params(req_slice, scope.scope_id, &tp_set, None);
                let req_canon =
                    canonicalize_param_sig(&req_probe, probe_ret.as_ref(), &tp_set, false);
                let ov_base = if let Some(existing) = emitted_sig_names.get(&req_canon) {
                    existing.clone()
                } else {
                    let rust_fn = allocate_overload_ident(
                        &OverloadNameSpec {
                            js_name: fn_name_src,
                            is_primary: idx == primary_idx,
                            primary_req_params,
                            this_req_params,
                            reserved: reserved_fn_names,
                            free_fn: true,
                        },
                        used_fns,
                    );
                    emitted_sig_names.insert(req_canon, rust_fn.clone());
                    self.emit_one_function_binding(
                        out,
                        item.doc,
                        &rust_fn,
                        &js_path,
                        &item.primary_tps,
                        req_slice,
                        item.primary_ret.as_ref(),
                        scope,
                    );
                    emitted_count += 1;
                    rust_fn
                };

                let with_params = self.build_with_params(&item.primary_params, item.req_count);
                let (with_probe, _) =
                    self.probe_fn_params(&with_params, scope.scope_id, &tp_set, None);
                let with_canon =
                    canonicalize_param_sig(&with_probe, probe_ret.as_ref(), &tp_set, false);
                if let Entry::Vacant(entry) = emitted_sig_names.entry(with_canon) {
                    let with_fn = allocate_companion_ident(
                        strip_raw_prefix(&ov_base),
                        "with",
                        used_fns,
                        reserved_fn_names,
                        true,
                    );
                    entry.insert(with_fn.clone());
                    self.emit_one_function_binding(
                        out,
                        item.doc,
                        &with_fn,
                        &js_path,
                        &item.primary_tps,
                        &with_params,
                        item.primary_ret.as_ref(),
                        scope,
                    );
                }
            }
        }

        // Emit the typed companion corresponding to `primary_idx` first so bare `*_typed` always
        // binds the chosen primary overload (e.g. `use_query_typed` -> `UseQueryOptions`).
        let mut typed_order: Vec<usize> = Vec::with_capacity(typed_companions.len());
        for (idx, tc) in typed_companions.iter().enumerate() {
            if tc.owner_slots.contains(&primary_idx) {
                typed_order.push(idx);
            }
        }
        for (idx, tc) in typed_companions.iter().enumerate() {
            if !tc.owner_slots.contains(&primary_idx) {
                typed_order.push(idx);
            }
        }

        for tc_idx in typed_order {
            let TypedCompanion {
                doc,
                tps: t_tps,
                params: t_params,
                ret: t_ret,
                ..
            } = &typed_companions[tc_idx];
            let t_set: BTreeSet<String> = t_tps.iter().cloned().collect();
            let (t_probe, _) = self.probe_fn_params(t_params, scope.scope_id, &t_set, None);
            let t_ret_mapped = t_ret.as_ref().map(|r| {
                self.program
                    .map_type(r, TypePos::Return, scope.scope_id, &t_set, None, None)
            });
            let kept_tps: Vec<String> = t_tps
                .iter()
                .filter(|tp| {
                    t_probe.iter().any(|(_, ty)| ty.mentions_param(tp))
                        || t_ret_mapped
                            .as_ref()
                            .is_some_and(|r| !r.is_unit() && r.mentions_param(tp))
                })
                .cloned()
                .collect();
            if kept_tps.is_empty() {
                continue;
            }
            let typed_fn = allocate_companion_ident(
                strip_raw_prefix(&base_fn_ident),
                "typed",
                used_fns,
                reserved_fn_names,
                true,
            );
            self.emit_one_function_binding(
                out,
                *doc,
                &typed_fn,
                &js_path,
                &kept_tps,
                t_params,
                t_ret.as_ref(),
                scope,
            );
        }

        emitted_count
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "emits one lowered free-function binding (and optional string-union enum wrapper)"
    )]
    fn emit_one_function_binding(
        &mut self,
        out: &mut FunctionEmitOut<'_>,
        doc: Option<&str>,
        rust_fn: &str,
        js_path: &str,
        candidate_tps: &[String],
        renamed_params: &[TsParam],
        renamed_ret: Option<&TsType>,
        scope: ScopeEmitCtx<'_>,
    ) {
        let pad = " ".repeat(scope.indent);
        let type_param_set: BTreeSet<String> = candidate_tps.iter().cloned().collect();

        let enum_params: Vec<Option<(String, bool)>> = renamed_params
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let is_last_rest = idx + 1 == renamed_params.len() && p.kind == ParamKind::Rest;
                if is_last_rest {
                    return None;
                }
                let matched = self
                    .program
                    .lookup_string_union_enum_param(&p.ty, scope.scope_id)?;
                self.sink
                    .referenced_types
                    .insert((matched.owner_scope, matched.ts_name));
                Some((
                    matched.rust_path,
                    matched.is_nullable || p.kind.is_optional(),
                ))
            })
            .collect();

        let (mut prepared_params, is_variadic) =
            self.prepare_fn_params(renamed_params, scope.scope_id, &type_param_set, None);
        let ret_ty = self.map_return_type(renamed_ret, scope.scope_id, &type_param_set, None);
        self.erase_callback_return_only_tps(
            scope.scope_id,
            candidate_tps,
            &mut prepared_params,
            ret_ty.as_ref(),
        );

        // Prune any generic type parameter that does not appear in any emitted Rust param or
        // return type (e.g. erased `Record<string, T>` or phantom `TRouter` generics).
        let kept_tps: Vec<String> = candidate_tps
            .iter()
            .filter(|tp| {
                prepared_params.iter().any(|(_, ty)| ty.mentions_param(tp))
                    || ret_ty.as_ref().is_some_and(|r| r.mentions_param(tp))
            })
            .cloned()
            .collect();
        let generics_decl = format_generics(&kept_tps);
        let binding_params: Vec<(String, RustType)> = prepared_params
            .iter()
            .map(|(n, ty)| (n.clone(), shift_super_for_binding_mod(ty)))
            .collect();
        let params_str = self.render_prepared_params(scope.scope_id, &binding_params);
        let binding_ret_ty = ret_ty.as_ref().map(shift_super_for_binding_mod);
        let nullable = ret_ty
            .as_ref()
            .is_some_and(|r| self.program.is_nullable_return(scope.scope_id, r));

        let mut attr_parts = Vec::new();
        if nullable {
            attr_parts.push("nullable".to_owned());
        }
        if is_variadic {
            attr_parts.push("variadic".to_owned());
        }
        attr_parts.push(format!("call = \"{}\"", escape_rust_str(js_path)));

        let allow_ergonomic = kept_tps.is_empty();
        let wrapper_kinds: Vec<WrapperParamKind> = prepared_params
            .iter()
            .enumerate()
            .map(|(idx, (_, ty))| {
                if let Some((enum_path, is_opt)) = &enum_params[idx] {
                    WrapperParamKind::StringEnum {
                        enum_path: enum_path.clone(),
                        is_opt: *is_opt,
                    }
                } else if allow_ergonomic {
                    self.classify_ergonomic_param(scope.scope_id, ty)
                } else {
                    WrapperParamKind::Direct(ty.clone())
                }
            })
            .collect();
        let needs_wrapper = wrapper_kinds.iter().any(WrapperParamKind::needs_wrapper);

        if !needs_wrapper {
            emit_doc_comment(out.bindings, doc, scope.indent);
            let _ = writeln!(out.bindings, "{pad}#[js({})]", attr_parts.join(", "));
            match binding_ret_ty {
                Some(ret) => {
                    let ret_rendered = self.program.render_type(scope.scope_id, &ret);
                    let _ = writeln!(
                        out.bindings,
                        "{pad}pub fn {rust_fn}{generics_decl}({params_str}) -> {ret_rendered};\n"
                    );
                }
                None => {
                    let _ = writeln!(
                        out.bindings,
                        "{pad}pub fn {rust_fn}{generics_decl}({params_str});\n"
                    );
                }
            }
            return;
        }

        // Emit a private raw `js_bindings!` marker taking concrete ABI types and a public
        // `#[inline]` ergonomic wrapper accepting string-union enums, `IntoJsArg`, `IntoJsFn`, etc.
        let raw_fn = format!("__mires_raw_{}", strip_raw_prefix(rust_fn));
        let _ = writeln!(out.bindings, "{pad}#[js({})]", attr_parts.join(", "));
        let binding_ret_suffix = match &binding_ret_ty {
            Some(ret) => format!(" -> {}", self.program.render_type(scope.scope_id, ret)),
            None => String::new(),
        };
        let wrapper_ret_suffix = match &ret_ty {
            Some(ret) => format!(" -> {}", self.program.render_type(scope.scope_id, ret)),
            None => String::new(),
        };
        let _ = writeln!(
            out.bindings,
            "{pad}fn {raw_fn}{generics_decl}({params_str}){binding_ret_suffix};\n"
        );

        let mut taken_generics: BTreeSet<String> = kept_tps.iter().cloned().collect();
        let built = self.build_wrapper_sig_and_args(
            &prepared_params,
            &wrapper_kinds,
            &mut taken_generics,
            scope.scope_id,
        );
        let wrapper_generics_list: Vec<String> = kept_tps
            .iter()
            .cloned()
            .chain(built.marker_generics)
            .collect();
        let wrapper_generics_decl = format_generics(&wrapper_generics_list);
        let outer_pad = " ".repeat(out.outer_indent);
        let turbofish = if !kept_tps.is_empty() {
            format!("::{generics_decl}")
        } else {
            String::new()
        };
        emit_doc_comment(out.wrappers, doc, out.outer_indent);
        let _ = writeln!(out.wrappers, "{outer_pad}#[inline]");
        let _ = writeln!(
            out.wrappers,
            "{outer_pad}pub fn {rust_fn}{wrapper_generics_decl}({}){wrapper_ret_suffix} {{",
            built.wrapper_params.join(", ")
        );
        let _ = writeln!(
            out.wrappers,
            "{outer_pad}    {raw_fn}{turbofish}({})",
            built.call_args.join(", ")
        );
        let _ = writeln!(out.wrappers, "{outer_pad}}}\n");
    }
}

/// Shifts leading `super::` paths in named types by one extra `super::` level for free
/// functions and constants emitted inside `js_bindings!`, because `mires-macro` wraps each such
/// binding in `mod __mires_binding_{ident} { use super::*; ... }`.
fn shift_super_for_binding_mod(ty: &RustType) -> RustType {
    match ty {
        RustType::Option(inner) => RustType::Option(Box::new(shift_super_for_binding_mod(inner))),
        RustType::JsArray(inner) => RustType::JsArray(Box::new(shift_super_for_binding_mod(inner))),
        RustType::TypedPromise(inner) => {
            RustType::TypedPromise(Box::new(shift_super_for_binding_mod(inner)))
        }
        RustType::SliceRef(inner) => {
            RustType::SliceRef(Box::new(shift_super_for_binding_mod(inner)))
        }
        RustType::JsFn { args, ret } => RustType::JsFn {
            args: args.iter().map(shift_super_for_binding_mod).collect(),
            ret: Box::new(shift_super_for_binding_mod(ret)),
        },
        RustType::Named { path, args } => RustType::Named {
            path: if path.starts_with("super::") {
                format!("super::{path}")
            } else {
                path.clone()
            },
            args: args.iter().map(shift_super_for_binding_mod).collect(),
        },
        other => other.clone(),
    }
}

fn assemble_prepared_scope(
    mut stage: PreparedScopeValues,
    rendered_types: BTreeMap<usize, TypeEmitPieces>,
) -> PreparedScope {
    let pad = " ".repeat(stage.indent);
    let mut out = String::new();
    let mut iface_impl_blocks: Vec<String> = Vec::new();
    let mut post_bindings_blocks: Vec<String> = Vec::new();
    for pieces in rendered_types.into_values() {
        if !pieces.before_bindings.is_empty() {
            if !out.is_empty() && !out.ends_with("\n\n") {
                out.push('\n');
            }
            out.push_str(pieces.before_bindings.trim_start_matches('\n'));
        }
        if let Some(impl_block) = pieces.in_bindings {
            iface_impl_blocks.push(impl_block);
        }
        if let Some(after_block) = pieces.after_bindings {
            post_bindings_blocks.push(after_block);
        }
    }

    for impl_block in iface_impl_blocks {
        if !stage.bindings_body.is_empty() && !stage.bindings_body.ends_with("\n\n") {
            stage.bindings_body.push('\n');
        }
        stage.bindings_body.push_str(&impl_block);
    }

    if !stage.bindings_body.is_empty() {
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        let _ = writeln!(out, "{pad}js_bindings! {{");
        if let ImportMode::Module(spec) = &stage.import_mode {
            let escaped = escape_rust_str(spec);
            let _ = writeln!(out, "{pad}    module = \"{escaped}\";\n");
        }
        out.push_str(&stage.bindings_body);
        let _ = writeln!(out, "{pad}}}\n");
    }

    for after_block in post_bindings_blocks {
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        out.push_str(after_block.trim_start_matches('\n'));
    }

    if !stage.fn_wrappers_body.is_empty() {
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        out.push_str(&stage.fn_wrappers_body);
    }

    if !stage.react_components_body.is_empty() {
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        let _ = writeln!(out, "{pad}mires_react::extern_components! {{");
        if let ImportMode::Module(spec) = &stage.import_mode {
            let escaped = escape_rust_str(spec);
            let _ = writeln!(out, "{pad}    module = \"{escaped}\";\n");
        }
        out.push_str(&stage.react_components_body);
        let _ = writeln!(out, "{pad}}}\n");
    }

    PreparedScope {
        body: out,
        emitted_type_idents: stage.emitted_type_idents,
        defined_local_type_ns: stage.defined_local_type_ns,
        namespaces: stage.prepared_namespaces.into_values().collect(),
    }
}

fn diff_bindgen_stats(after: &BindgenStats, before: &BindgenStats) -> BindgenStats {
    BindgenStats {
        functions: after.functions.saturating_sub(before.functions),
        constants: after.constants.saturating_sub(before.constants),
        classes: after.classes.saturating_sub(before.classes),
        interfaces: after.interfaces.saturating_sub(before.interfaces),
        type_aliases: after.type_aliases.saturating_sub(before.type_aliases),
        enums: after.enums.saturating_sub(before.enums),
        components: after.components.saturating_sub(before.components),
        degraded_types: after.degraded_types.saturating_sub(before.degraded_types),
    }
}

fn subtract_bindgen_stats(total: &mut BindgenStats, delta: &BindgenStats) {
    total.functions = total.functions.saturating_sub(delta.functions);
    total.constants = total.constants.saturating_sub(delta.constants);
    total.classes = total.classes.saturating_sub(delta.classes);
    total.interfaces = total.interfaces.saturating_sub(delta.interfaces);
    total.type_aliases = total.type_aliases.saturating_sub(delta.type_aliases);
    total.enums = total.enums.saturating_sub(delta.enums);
    total.components = total.components.saturating_sub(delta.components);
    total.degraded_types = total.degraded_types.saturating_sub(delta.degraded_types);
}

fn emit_hybrid_invoke_return(
    out: &mut String,
    pad: &str,
    call_expr: &str,
    ret_ty: Option<&RustType>,
    js_arr: &str,
) {
    match ret_ty {
        None => {
            let _ = writeln!(out, "{pad}    let _ = {call_expr};");
        }
        Some(RustType::Mires(MiresBuiltin::JsValue)) => {
            let _ = writeln!(out, "{pad}    {call_expr}");
        }
        Some(RustType::JsArray(_)) => {
            let _ = writeln!(out, "{pad}    {js_arr}::from_value_unchecked({call_expr})");
        }
        Some(RustType::Option(inner)) => {
            let _ = writeln!(out, "{pad}    let __mires_ret = {call_expr};");
            let some_expr = match inner.as_ref() {
                RustType::Mires(MiresBuiltin::JsValue) => "__mires_ret".to_owned(),
                RustType::JsArray(_) => format!("{js_arr}::from_value_unchecked(__mires_ret)"),
                _ => "__mires_ret.read()".to_owned(),
            };
            let _ = writeln!(
                out,
                "{pad}    if __mires_ret.is_nullish() {{ ::core::option::Option::None }} else {{ ::core::option::Option::Some({some_expr}) }}"
            );
        }
        Some(_) => {
            let _ = writeln!(out, "{pad}    {call_expr}.read()");
        }
    }
}

fn emit_prepared_namespaces(
    out: &mut String,
    prepared_namespaces: Vec<PreparedNamespace>,
    parent_available_types: &BTreeSet<String>,
    indent: usize,
) {
    let pad = " ".repeat(indent);
    for ns in prepared_namespaces {
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        let mut imported: Vec<String> = ns
            .imported_candidates
            .into_iter()
            .filter(|name| {
                !ns.defined_local_type_ns.contains(name) && parent_available_types.contains(name)
            })
            .collect();
        for arity in &ns.sub_tuple_arities {
            let name = format!("JsTuple{arity}");
            if !ns.defined_local_type_ns.contains(&name)
                && parent_available_types.contains(&name)
                && !imported.contains(&name)
            {
                imported.push(name);
            }
        }
        emit_doc_comment(out, ns.doc.as_deref(), indent);
        let _ = writeln!(out, "{pad}pub mod {} {{", ns.rust_mod);
        let _ = writeln!(out, "{pad}    use mires::prelude::*;");
        let sub_pad = format!("{pad}    ");
        write_mires_builtin_imports(out, &sub_pad, &ns.sub_mires_imports);
        if !imported.is_empty() {
            let _ = writeln!(out, "{pad}    use super::{{{}}};", imported.join(", "));
        }
        out.push('\n');
        out.push_str(&ns.body);

        let mut child_parent_available = ns.emitted_type_idents;
        child_parent_available.extend(imported);
        emit_prepared_namespaces(out, ns.children, &child_parent_available, indent + 4);

        let _ = writeln!(out, "{pad}}}\n");
    }
}

fn write_mires_builtin_imports(out: &mut String, pad: &str, imports: &BTreeSet<MiresBuiltin>) {
    let explicit: Vec<&'static str> = imports
        .iter()
        .copied()
        .filter(|b| b.needs_explicit_import())
        .map(MiresBuiltin::ident)
        .collect();
    match explicit.as_slice() {
        [] => {}
        [single] => {
            let _ = writeln!(out, "{pad}use mires::{single};");
        }
        many => {
            let _ = writeln!(out, "{pad}use mires::{{{}}};", many.join(", "));
        }
    }
}

fn emit_tuple_helpers(out: &mut String, arities: &[usize]) {
    if arities.is_empty() {
        return;
    }
    let _ = writeln!(out, "js_bindings! {{");
    for &n in arities {
        let params: Vec<String> = (0..n).map(|i| format!("T{i}")).collect();
        let gen = format!("<{}>", params.join(", "));
        let _ = writeln!(out, "    pub type JsTuple{n}{gen};\n");
        let _ = writeln!(out, "    impl{gen} JsTuple{n}{gen} {{");
        for i in 0..n {
            let _ = writeln!(out, "        #[js(index)]");
            let _ = writeln!(out, "        fn __raw_get_{i}(&self, idx: u32) -> T{i};\n");
        }
        let _ = writeln!(out, "        #[js(getter = \"length\")]");
        let _ = writeln!(out, "        pub fn len(&self) -> u32;");
        let _ = writeln!(out, "    }}\n");
    }
    let _ = writeln!(out, "}}\n");

    for &n in arities {
        let params: Vec<String> = (0..n).map(|i| format!("T{i}")).collect();
        let gen = format!("<{}>", params.join(", "));
        let _ = writeln!(out, "impl{gen} JsTuple{n}{gen} {{");
        if n == 2 {
            let _ = writeln!(out, "    #[inline]");
            let _ = writeln!(out, "    #[must_use]");
            let _ = writeln!(out, "    pub fn first(&self) -> T0 {{");
            let _ = writeln!(out, "        self.__raw_get_0(0)");
            let _ = writeln!(out, "    }}\n");
            let _ = writeln!(out, "    #[inline]");
            let _ = writeln!(out, "    #[must_use]");
            let _ = writeln!(out, "    pub fn second(&self) -> T1 {{");
            let _ = writeln!(out, "        self.__raw_get_1(1)");
            let _ = writeln!(out, "    }}\n");
        }
        for i in 0..n {
            let _ = writeln!(out, "    #[inline]");
            let _ = writeln!(out, "    #[must_use]");
            let _ = writeln!(out, "    pub fn get_{i}(&self) -> T{i} {{");
            let _ = writeln!(out, "        self.__raw_get_{i}({i})");
            let _ = writeln!(out, "    }}\n");
        }
        let tuple_ret = format!("({})", params.join(", "));
        let tuple_calls: Vec<String> = (0..n).map(|i| format!("self.__raw_get_{i}({i})")).collect();
        let _ = writeln!(out, "    #[inline]");
        let _ = writeln!(out, "    #[must_use]");
        let _ = writeln!(out, "    pub fn to_tuple(&self) -> {tuple_ret} {{");
        let _ = writeln!(out, "        ({})", tuple_calls.join(", "));
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out, "}}\n");
    }
}

pub(super) struct PreparedField {
    pub(super) doc: Option<String>,
    pub(super) js_key: String,
    pub(super) rust_ident: String,
    pub(super) rust_ty: RustType,
    pub(super) readonly: bool,
    pub(super) no_getter: bool,
    pub(super) emit_mutable: bool,
}

pub(super) enum EnumConstVal {
    Str(String),
    Num(String),
    Opaque(String),
}

pub(super) struct MethodEmitSpec<'a> {
    pub(super) doc: Option<&'a str>,
    pub(super) js_name: &'a str,
    pub(super) method_type_params: &'a [TsTypeParam],
    pub(super) params: &'a [TsParam],
    pub(super) return_type: Option<&'a TsType>,
    pub(super) receiver: MemberReceiver,
    pub(super) owner_type_params: &'a [String],
    pub(super) owner_name: &'a str,
    pub(super) scope_id: ScopeId<'a>,
    pub(super) indent: usize,
}

fn push_merged_fn_component(
    pending: &mut Vec<(String, DetectedReactComponent)>,
    ts_name: String,
    mut comp: DetectedReactComponent,
) {
    if let Some((_, existing)) = pending.iter_mut().find(|(_, c)| c.export == comp.export) {
        if existing.doc.is_none() && comp.doc.is_some() {
            existing.doc = comp.doc;
        }
        for disc in comp.sig.defaulted_discriminants {
            if !existing.sig.defaulted_discriminants.contains(&disc) {
                existing.sig.defaulted_discriminants.push(disc);
            }
        }
        // Keep shared generic parameters when one overload's type params extend the other's
        // (e.g. `Subscribe<TSource>` + `Subscribe<TSource, TSelected>`); otherwise fall back to
        // substituting each overload's params with defaults.
        let shared_prefix = existing
            .sig
            .type_params
            .iter()
            .zip(comp.sig.type_params.iter())
            .all(|(a, b)| a.name == b.name);
        if shared_prefix {
            if comp.sig.type_params.len() > existing.sig.type_params.len() {
                existing.sig.type_params = comp.sig.type_params;
            }
        } else {
            if !existing.sig.type_params.is_empty() {
                let subst = default_type_param_subst(&existing.sig.type_params);
                let prev = std::mem::replace(&mut existing.sig.props, PropsSpec::None);
                existing.sig.props = prev.substitute(&subst);
                existing.sig.type_params.clear();
            }
            if !comp.sig.type_params.is_empty() {
                let subst = default_type_param_subst(&comp.sig.type_params);
                comp.sig.props = comp.sig.props.substitute(&subst);
            }
        }
        let prev = std::mem::replace(&mut existing.sig.props, PropsSpec::None);
        existing.sig.props = prev.merge_overload(comp.sig.props);
    } else {
        pending.push((ts_name, comp));
    }
}

/// Splits a warning into `(file_prefix, optional_location, core_message)` so identical warnings
/// emitted at many lines or component props collapse into a single summary with occurrence count.
fn split_warning_key(warning: &str) -> (&str, Option<&str>, &str) {
    let (file_prefix, rest) = match warning.find(": ") {
        Some(idx)
            if warning[..idx].ends_with(".d.ts")
                || warning[..idx].ends_with(".d.mts")
                || warning[..idx].ends_with(".d.cts")
                || warning[..idx].ends_with(".ts")
                || warning[..idx].ends_with(".tsx") =>
        {
            (&warning[..idx + 2], &warning[idx + 2..])
        }
        _ => ("", warning),
    };

    // Parser location prefix: `line L:C: <message>`
    if let Some(after_line) = rest.strip_prefix("line ") {
        if let Some(colon_space) = after_line.find(": ") {
            let loc_part = &after_line[..colon_space];
            if loc_part.contains(':') && loc_part.chars().all(|c| c.is_ascii_digit() || c == ':') {
                let loc = &rest[..5 + colon_space];
                let core = &after_line[colon_space + 2..];
                return (file_prefix, Some(loc), core);
            }
        }
    }

    // React prop location prefix: `` `Comp.prop`: <message> ``
    if let Some(after_tick) = rest.strip_prefix('`') {
        if let Some(end_tick) = after_tick.find("`: ") {
            let loc = &rest[..end_tick + 2];
            let core = &after_tick[end_tick + 3..];
            return (file_prefix, Some(loc), core);
        }
    }

    (file_prefix, None, rest)
}

/// Deduplicates identical warnings (including same-message warnings across multiple line numbers
/// or React prop paths) in deterministic first-seen order with occurrence counts.
fn deduplicate_warnings(warnings: Vec<String>) -> Vec<String> {
    struct Entry {
        first_raw: String,
        file_prefix: String,
        first_loc: Option<String>,
        core: String,
        count: usize,
    }

    let mut entries: Vec<Entry> = Vec::new();
    let mut index: BTreeMap<(String, String), usize> = BTreeMap::new();

    for warning in warnings {
        let (file_prefix, loc, core) = split_warning_key(&warning);
        let key = (file_prefix.to_owned(), core.to_owned());
        if let Some(&idx) = index.get(&key) {
            entries[idx].count += 1;
        } else {
            let idx = entries.len();
            index.insert(key, idx);
            entries.push(Entry {
                file_prefix: file_prefix.to_owned(),
                first_loc: loc.map(str::to_owned),
                core: core.to_owned(),
                first_raw: warning,
                count: 1,
            });
        }
    }

    entries
        .into_iter()
        .map(|entry| {
            if entry.count == 1 {
                entry.first_raw
            } else if let Some(first_loc) = entry.first_loc {
                format!(
                    "{}{} ({} occurrences; first at {first_loc})",
                    entry.file_prefix, entry.core, entry.count
                )
            } else {
                format!(
                    "{}{} ({} occurrences)",
                    entry.file_prefix, entry.core, entry.count
                )
            }
        })
        .collect()
}
