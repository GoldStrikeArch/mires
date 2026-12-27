//! Symbol indexing, alias cycle detection, and scope lookup for [`IndexedProgram`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ast::{
    DtsFile, ExportKind, ParamKind, TsClass, TsClassMember, TsConst, TsFunction, TsImport,
    TsInterface, TsInterfaceMember, TsParam, TsPrimitive, TsType, TsTypeAlias, TsTypeParam,
};
use crate::resolve::ResolvedDtsProgram;
use crate::{BindgenOptions, BindgenOutput, BindgenStats, ImportMode};

use super::deps::{collect_scope_dependencies, collect_type_deps};
use super::ident::{
    class_rust_ident, default_export_value_ident, is_js_ident, is_reserved_rust_crate_mod,
    qualify_js_name, sanitize_generic_param_ident, sanitize_snake_ident, sanitize_type_ident,
    sanitize_type_params_with_renames, strip_keyword_escape,
};
use super::react::is_react_class_component;
use super::render::{EmitContext, EmitSink};
use super::rust_type::{MiresBuiltin, RustType, TypePos};
use super::scope::{
    compound_path_matches, filter_scope, partition_scopes, IncludeFilter, InlineAliasTemplate,
    MergedNamespace, MergedScope, ScopeId, ScopedDecl, SymbolEntry, SymbolShape, TypeAliasTarget,
};
use super::ts_ops::{
    extract_object_interface_parts, substitute_class_member, substitute_iface_member,
    substitute_param, substitute_type, substitute_type_ref, type_param_ref, unwrap_parens,
};

/// One extracted TypeScript call signature (`<T>(params...): ret`).
#[derive(Clone, Debug)]
pub(super) struct TsCallSig {
    pub(super) type_params: Vec<TsTypeParam>,
    pub(super) params: Vec<TsParam>,
    pub(super) return_type: Option<TsType>,
}

/// Phase 3 of the bindgen pipeline: a resolved `.d.ts` program whose scopes have been merged,
/// filtered, symbol-indexed, cycle-checked, and alias-refined.
///
/// All symbol tables and definitions on `IndexedProgram` are frozen prior to code emission.
/// Consume it via [`IndexedProgram::emit`] to produce [`BindgenOutput`].
#[derive(Clone, Debug)]
pub struct IndexedProgram {
    pub(super) options: BindgenOptions,
    pub(super) scopes: Vec<MergedScope>,
    pub(super) warnings: Vec<String>,
    /// Retained parser/resolution warnings tagged with their top-level owner declaration name so
    /// emission can also discard warnings for helper types pruned by `--include`.
    pub(super) retained_decl_warnings: Vec<(Option<String>, String)>,
    pub(super) symbols: BTreeMap<String, SymbolEntry>,
    /// Namespace-qualified symbol table: `(ns_key, item_name) -> SymbolEntry`.
    pub(super) ns_symbols: BTreeMap<(String, String), SymbolEntry>,
    /// Leaf Rust module identifier for each TypeScript namespace key (`"z.core"` -> `"core_ns"`),
    /// kept separate from `symbols` so declaration-merged `class Foo` + `namespace Foo` never
    /// overwrite the namespace's mod name.
    pub(super) ns_mod_names: BTreeMap<String, String>,
    /// Full Rust module path segments from crate root for each namespace key
    /// (`"z.core"` -> `["z", "core_ns"]`, `"A.B"` -> `["a_b"]`).
    pub(super) ns_rust_paths: BTreeMap<String, Vec<String>>,
    /// Local interface definitions for utility type expansion (`Partial`, `Pick`, `Omit`, etc.).
    pub(super) local_interfaces: BTreeMap<String, TsInterface>,
    /// Namespace-local interface definitions.
    pub(super) ns_interfaces: BTreeMap<(String, String), TsInterface>,
    /// Local type alias definitions for utility type & string-key resolution.
    pub(super) local_aliases: BTreeMap<String, TsTypeAlias>,
    /// Namespace-local type alias definitions.
    pub(super) ns_aliases: BTreeMap<(String, String), TsTypeAlias>,
    /// Local class definitions indexed for generic default & liveness lookup.
    pub(super) local_classes: BTreeMap<String, TsClass>,
    /// Namespace-local class definitions.
    pub(super) ns_classes: BTreeMap<(String, String), TsClass>,
    /// Local `const` value declarations indexed by name for `typeof Foo` type queries.
    pub(super) local_consts: BTreeMap<String, TsType>,
    /// Namespace-local `const` declarations for `typeof Ns.Foo` type queries.
    pub(super) ns_consts: BTreeMap<(String, String), TsType>,
    /// Plain type aliases participating in a recursive cycle (degraded to `JsValue`).
    pub(super) cyclic_aliases: BTreeSet<(Option<String>, String)>,
    /// Top-level Rust type identifiers defined in the generated module (for prelude shadow checks).
    pub(super) defined_type_idents: BTreeSet<String>,
    /// Per-namespace defined Rust type identifiers.
    pub(super) ns_defined_type_idents: BTreeMap<String, BTreeSet<String>>,
    /// Identifiers imported as React namespaces (`import * as React$1 from "react"`).
    pub(super) react_namespaces: BTreeSet<String>,
    /// Resolved `--include` allowlist (including dotted member filters), if active.
    pub(super) include_filter: Option<IncludeFilter>,
    /// Requested `--include` targets that did not match any declaration or dotted member.
    pub(super) unmatched_includes: Vec<String>,
}

/// Returns `true` when `iface` should lower as an opaque callable handle (`js_bindings! { pub type ... }`
/// plus inherent `.call(...)` overloads): either a value-level hybrid callable object (call
/// signature(s) alongside properties, methods, indexers, or `extends` bases) OR a multi-overload
/// pure callable interface (`call_sigs.len() > 1`, such as `NavigateFunction` or `UseFormWatch`)
/// that cannot be represented faithfully by a single `JsFn<...>` alias without losing overloads.
pub(super) fn is_hybrid_callable_interface(iface: &TsInterface) -> bool {
    let call_count = iface
        .members
        .iter()
        .filter(|m| matches!(m, TsInterfaceMember::CallSignature { .. }))
        .count();
    if call_count == 0 {
        return false;
    }
    call_count > 1
        || !iface.extends.is_empty()
        || iface
            .members
            .iter()
            .any(|m| !matches!(m, TsInterfaceMember::CallSignature { .. }))
}

/// If `iface` is a single-signature pure callable interface (no `extends`, no
/// fields/methods/indexers/constructors, exactly one call signature), returns a synthetic
/// `TsType::Function` so it lowers to a callable `JsFn<...>` type alias instead of an empty
/// `#[js_interface]`.
pub(super) fn callable_interface_fn_type(iface: &TsInterface) -> Option<TsType> {
    if !iface.extends.is_empty() || iface.members.len() != 1 {
        return None;
    }
    let TsInterfaceMember::CallSignature {
        type_params,
        params,
        return_type,
    } = &iface.members[0]
    else {
        return None;
    };
    Some(TsType::Function {
        type_params: type_params.clone(),
        params: params.clone(),
        return_type: Box::new(
            return_type
                .clone()
                .unwrap_or(TsType::Primitive(TsPrimitive::Void)),
        ),
    })
}

fn collect_react_namespaces(file: &DtsFile) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for imp in &file.imports {
        match imp {
            TsImport::Clause {
                specifier,
                bindings,
                ..
            } if matches!(
                specifier.as_str(),
                "react" | "react/jsx-runtime" | "react/jsx-dev-runtime"
            ) =>
            {
                if let Some(ns) = bindings.namespace_binding() {
                    out.insert(ns.to_owned());
                }
                if let Some(def) = bindings.default_binding() {
                    out.insert(def.to_owned());
                }
            }
            TsImport::EqualsRequire { alias, specifier }
                if matches!(
                    specifier.as_str(),
                    "react" | "react/jsx-runtime" | "react/jsx-dev-runtime"
                ) =>
            {
                out.insert(alias.clone());
            }
            _ => {}
        }
    }
    out
}

impl ResolvedDtsProgram {
    /// Consumes this resolved program and builds an immutable [`IndexedProgram`] ready for
    /// Rust code emission.
    #[must_use]
    pub fn index(self, options: &BindgenOptions) -> IndexedProgram {
        let file = self.into_inner();
        let mut program = IndexedProgram {
            options: options.clone(),
            scopes: Vec::new(),
            warnings: Vec::new(),
            retained_decl_warnings: Vec::new(),
            symbols: BTreeMap::new(),
            ns_symbols: BTreeMap::new(),
            ns_mod_names: BTreeMap::new(),
            ns_rust_paths: BTreeMap::new(),
            local_interfaces: BTreeMap::new(),
            ns_interfaces: BTreeMap::new(),
            local_aliases: BTreeMap::new(),
            ns_aliases: BTreeMap::new(),
            local_classes: BTreeMap::new(),
            ns_classes: BTreeMap::new(),
            local_consts: BTreeMap::new(),
            ns_consts: BTreeMap::new(),
            cyclic_aliases: BTreeSet::new(),
            defined_type_idents: BTreeSet::new(),
            ns_defined_type_idents: BTreeMap::new(),
            react_namespaces: collect_react_namespaces(&file),
            include_filter: None,
            unmatched_includes: Vec::new(),
        };
        program.build_from_file(&file);
        program
    }
}

impl IndexedProgram {
    /// Non-fatal diagnostics collected through parsing, resolution, and indexing.
    #[must_use]
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Consumes this indexed program and emits compile-ready `mires` Rust bindings.
    ///
    /// Emission borrows the frozen symbol tables immutably, ensuring no symbol table or scope
    /// definition can be mutated while generating Rust code.
    #[must_use]
    pub fn emit(self) -> BindgenOutput {
        let mut ctx = EmitContext {
            program: &self,
            sink: EmitSink {
                warnings: Vec::new(),
                used_mires_imports: BTreeSet::new(),
                used_tuple_arities: BTreeSet::new(),
                referenced_types: BTreeSet::new(),
                degraded_types: 0,
            },
            stats: BindgenStats::default(),
        };
        ctx.generate()
    }

    pub(super) fn build_from_file(&mut self, file: &DtsFile) {
        let mut scopes = partition_scopes(file, &self.options);

        // Index full scope type definitions BEFORE `--include` filtering so React prop flattening
        // and utility type evaluation always see supporting interfaces/aliases even when pruned.
        for scope in &scopes {
            self.index_scope_definitions(scope, ScopeId::Root);
        }

        // Desugar module-exported hybrid callable `const`s (`Fn & { methods/props }`, excluding
        // React compound components) into callable `Function`s + a sibling `Namespace` BEFORE
        // `--include` filtering so both `foo` and `foo.bar` selectors work seamlessly.
        for scope in &mut scopes {
            self.expand_hybrid_callable_consts(scope, ScopeId::Root);
        }

        // Apply transitive `--include` filtering (supporting `--include default` and dotted
        // member selectors like `--include motion.div` / `--include Dialog.Root`) when requested.
        let mut matched_dotted = BTreeSet::new();
        let (include_filter, pending_dotted) = if self.options.include.is_empty() {
            (None, Vec::new())
        } else {
            let (filter, pending) = self.compute_include_closure(&scopes);
            (Some(filter), pending)
        };

        // Filter incoming parser/resolution warnings against `--include` so pruned declarations
        // never emit noise.
        let incoming_decl_warnings: Vec<(Option<String>, String)> =
            if !file.decl_warnings.is_empty() {
                file.decl_warnings.clone()
            } else {
                file.warnings.iter().map(|w| (None, w.clone())).collect()
            };
        let mut retained = Vec::with_capacity(incoming_decl_warnings.len());
        for (owner, msg) in incoming_decl_warnings {
            let keep = match (&include_filter, &owner) {
                (None, _) | (_, None) => true,
                (Some(filter), Some(name)) => {
                    let head = name.split('.').next().unwrap_or(name.as_str());
                    filter.retained_roots.contains(name)
                        || filter.retained_roots.contains(head)
                        || filter.whole_roots.contains(name)
                        || filter.whole_roots.contains(head)
                }
            };
            if keep {
                retained.push((owner, msg));
            }
        }
        // Keep parser warnings first, followed by any unmatched `--include` warnings recorded above.
        let extra_warnings = std::mem::take(&mut self.warnings);
        for (_, msg) in &retained {
            self.warnings.push(msg.clone());
        }
        for w in extra_warnings {
            retained.push((None, w.clone()));
            self.warnings.push(w);
        }
        self.retained_decl_warnings = retained;

        let scopes: Vec<MergedScope> = scopes
            .into_iter()
            .map(|scope| filter_scope(scope, include_filter.as_ref(), &mut matched_dotted))
            .filter(|scope| !scope.is_empty())
            .collect();

        if let Some(ref filter) = include_filter {
            if !pending_dotted.is_empty() {
                if self.options.use_mires_react {
                    self.record_matched_compound_includes(&scopes, filter, &mut matched_dotted);
                }
                for (raw_requested, resolved_roots, tail) in pending_dotted {
                    let matched = resolved_roots
                        .iter()
                        .any(|root| matched_dotted.contains(&(root.clone(), tail.clone())));
                    if !matched {
                        self.record_unmatched_include(&raw_requested);
                    }
                }
            }
        }
        self.include_filter = include_filter;

        // Pass 2: register all symbol kinds, disambiguate builder collisions, and record shadowed
        // Rust/mires prelude identifiers (including React component unit structs emitted by
        // `extern_components!`, e.g. `pub fn Option(...)` shadowing `core::option::Option`).
        for scope in &scopes {
            self.register_scope_symbols(scope, ScopeId::Root);
        }
        for scope in &scopes {
            self.register_scope_react_components(scope, ScopeId::Root);
        }

        // Pass 3: detect cyclic `pub type` aliases (including pure callable interfaces) across
        // all root scopes and nested namespaces so Rust never hits E0391.
        let root_refs: Vec<&MergedScope> = scopes.iter().collect();
        self.detect_cyclic_aliases_in_scopes(&root_refs, ScopeId::Root);

        // Pass 4: whole-graph fixed-point phantom generic pruning across ALL `Class`, `Interface`,
        // `TypeAliasObject`, and `TypeAlias` declarations (growing live `kept_param_indices`
        // monotonically from `[]` to least fixed point), plus alias target/nullable refinement.
        for _ in 0..64 {
            let mut changed = false;
            for scope in &scopes {
                if self.refine_generic_and_alias_symbols(scope, ScopeId::Root) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        self.scopes = scopes;
    }

    fn expand_hybrid_callable_consts(&self, scope: &mut MergedScope, scope_id: ScopeId<'_>) {
        let mut expanded: Vec<ScopedDecl> = Vec::with_capacity(scope.decls.len());
        let mut pending_ns_merges: BTreeMap<String, Vec<ScopedDecl>> = BTreeMap::new();

        for decl in scope.decls.drain(..) {
            match decl {
                ScopedDecl::Namespace(mut ns) => {
                    let ns_key = scope_id.child_ns_key(&ns.name);
                    self.expand_hybrid_callable_consts(&mut ns.scope, ScopeId::Namespace(&ns_key));
                    expanded.push(ScopedDecl::Namespace(ns));
                }
                ScopedDecl::Const(c) if !c.export.is_internal_only() => {
                    let is_react_comp = self.options.use_mires_react
                        && !self.detect_const_components(&c, scope_id).is_empty();
                    if !is_react_comp {
                        if let Some((call_sigs, members)) =
                            self.extract_hybrid_callable_parts(&c.ty, scope_id)
                        {
                            // Inside nested namespaces (e.g. `bind.placeholder: LoDashStatic`),
                            // keep large/root API interfaces as typed `const` getters instead of
                            // inlining hundreds of sub-methods and causing cyclic expansion.
                            let allow_expand =
                                matches!(scope_id, ScopeId::Root) || members.len() <= 32;
                            if allow_expand {
                                let js_target = c.export.js_name(&c.name);
                                let child_prefix =
                                    qualify_js_name(scope.js_prefix.as_deref(), js_target);
                                let mut visited = BTreeSet::new();
                                if let TsType::Reference(tr) = unwrap_parens(&c.ty) {
                                    visited.insert(tr.path.join("."));
                                }
                                let child_decls = self.build_hybrid_namespace_decls(
                                    &members,
                                    &scope.import_mode,
                                    &child_prefix,
                                    scope_id,
                                    0,
                                    &mut visited,
                                );
                                if !child_decls.is_empty() {
                                    for (idx, sig) in call_sigs.into_iter().enumerate() {
                                        expanded.push(ScopedDecl::Function(TsFunction {
                                            doc: if idx == 0 { c.doc.clone() } else { None },
                                            name: c.name.clone(),
                                            export: c.export.clone(),
                                            type_params: sig.type_params,
                                            params: sig.params,
                                            return_type: sig.return_type,
                                        }));
                                    }
                                    pending_ns_merges
                                        .entry(c.name.clone())
                                        .or_default()
                                        .extend(child_decls);
                                    continue;
                                }
                            }
                        }
                    }
                    expanded.push(ScopedDecl::Const(c));
                }
                other => expanded.push(other),
            }
        }

        // Merge generated member decls into any existing same-named namespace, or append a new one.
        for decl in &mut expanded {
            if let ScopedDecl::Namespace(ns) = decl {
                if let Some(extra) = pending_ns_merges.remove(&ns.name) {
                    ns.scope.decls.extend(extra);
                }
            }
        }
        for (ns_name, child_decls) in pending_ns_merges {
            let child_prefix = qualify_js_name(scope.js_prefix.as_deref(), &ns_name);
            let export = expanded
                .iter()
                .find_map(|d| match d {
                    ScopedDecl::Function(f) if f.name == ns_name => Some(f.export.clone()),
                    _ => None,
                })
                .unwrap_or(ExportKind::Named { alias: None });
            let effective_prefix =
                qualify_js_name(scope.js_prefix.as_deref(), export.js_name(&ns_name));
            let _ = child_prefix;
            expanded.push(ScopedDecl::Namespace(MergedNamespace {
                doc: None,
                name: ns_name,
                export,
                scope: MergedScope {
                    import_mode: scope.import_mode.clone(),
                    js_prefix: Some(effective_prefix),
                    decls: child_decls,
                },
            }));
        }

        scope.decls = expanded;
    }

    fn build_hybrid_namespace_decls(
        &self,
        members: &[TsInterfaceMember],
        import_mode: &ImportMode,
        parent_js_prefix: &str,
        scope_id: ScopeId<'_>,
        depth: usize,
        visited: &mut BTreeSet<String>,
    ) -> Vec<ScopedDecl> {
        let mut out = Vec::new();
        for member in members {
            match member {
                TsInterfaceMember::Method {
                    doc,
                    name,
                    type_params,
                    params,
                    return_type,
                    optional: false,
                } if is_js_ident(name) => {
                    out.push(ScopedDecl::Function(TsFunction {
                        doc: doc.clone(),
                        name: name.clone(),
                        export: ExportKind::Named { alias: None },
                        type_params: type_params.clone(),
                        params: params.clone(),
                        return_type: return_type.clone(),
                    }));
                }
                TsInterfaceMember::Property {
                    doc,
                    name,
                    ty,
                    optional: false,
                    readonly,
                } if is_js_ident(name) => {
                    let ref_key = match unwrap_parens(ty) {
                        TsType::Reference(tr) => Some(tr.path.join(".")),
                        _ => None,
                    };
                    let not_cyclic = ref_key.as_deref().is_none_or(|k| !visited.contains(k));
                    if depth < 2 && not_cyclic {
                        if let Some((sub_calls, sub_members)) =
                            self.extract_hybrid_callable_parts(ty, scope_id)
                        {
                            if sub_members.len() <= 32 {
                                let inserted =
                                    ref_key.as_ref().is_some_and(|k| visited.insert(k.clone()));
                                let sub_prefix = format!("{parent_js_prefix}.{name}");
                                let sub_decls = self.build_hybrid_namespace_decls(
                                    &sub_members,
                                    import_mode,
                                    &sub_prefix,
                                    scope_id,
                                    depth + 1,
                                    visited,
                                );
                                if inserted {
                                    if let Some(k) = &ref_key {
                                        visited.remove(k);
                                    }
                                }
                                if !sub_decls.is_empty() {
                                    for (idx, sig) in sub_calls.into_iter().enumerate() {
                                        out.push(ScopedDecl::Function(TsFunction {
                                            doc: if idx == 0 { doc.clone() } else { None },
                                            name: name.clone(),
                                            export: ExportKind::Named { alias: None },
                                            type_params: sig.type_params,
                                            params: sig.params,
                                            return_type: sig.return_type,
                                        }));
                                    }
                                    out.push(ScopedDecl::Namespace(MergedNamespace {
                                        doc: None,
                                        name: name.clone(),
                                        export: ExportKind::Named { alias: None },
                                        scope: MergedScope {
                                            import_mode: import_mode.clone(),
                                            js_prefix: Some(sub_prefix),
                                            decls: sub_decls,
                                        },
                                    }));
                                    continue;
                                }
                            }
                        }
                    }
                    if let Some(sigs) = self.extract_callable_property_signatures(ty, scope_id) {
                        for (idx, sig) in sigs.into_iter().enumerate() {
                            out.push(ScopedDecl::Function(TsFunction {
                                doc: if idx == 0 { doc.clone() } else { None },
                                name: name.clone(),
                                export: ExportKind::Named { alias: None },
                                type_params: sig.type_params,
                                params: sig.params,
                                return_type: sig.return_type,
                            }));
                        }
                    } else {
                        out.push(ScopedDecl::Const(TsConst {
                            doc: doc.clone(),
                            name: name.clone(),
                            export: ExportKind::Named { alias: None },
                            ty: ty.clone(),
                            mutable: !*readonly,
                        }));
                    }
                }
                TsInterfaceMember::Property {
                    doc,
                    name,
                    ty,
                    optional: true,
                    readonly,
                } if is_js_ident(name) => {
                    out.push(ScopedDecl::Const(TsConst {
                        doc: doc.clone(),
                        name: name.clone(),
                        export: ExportKind::Named { alias: None },
                        ty: TsType::Union(vec![
                            ty.clone(),
                            TsType::Primitive(TsPrimitive::Undefined),
                        ]),
                        mutable: !*readonly,
                    }));
                }
                _ => {}
            }
        }
        out
    }

    pub(super) fn compute_include_closure(
        &mut self,
        scopes: &[MergedScope],
    ) -> (IncludeFilter, Vec<(String, Vec<String>, String)>) {
        let mut defined = BTreeSet::new();
        let mut deps: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut default_export_names: Vec<String> = Vec::new();

        for scope in scopes {
            collect_scope_dependencies(scope, &mut defined, &mut deps);
            collect_default_export_names(scope, &mut default_export_names);
        }

        let mut filter = IncludeFilter::default();
        let mut pending_dotted: Vec<(String, Vec<String>, String)> = Vec::new();
        let mut queue = VecDeque::new();

        let requested_list = self.options.include.clone();
        for requested in &requested_list {
            if requested == "default" {
                let mut matched = false;
                if defined.contains("default") {
                    matched = true;
                    filter.whole_roots.insert("default".to_owned());
                    if filter.retained_roots.insert("default".to_owned()) {
                        queue.push_back("default".to_owned());
                    }
                }
                for def_name in &default_export_names {
                    matched = true;
                    filter.whole_roots.insert(def_name.clone());
                    if filter.retained_roots.insert(def_name.clone()) {
                        queue.push_back(def_name.clone());
                    }
                }
                if !matched {
                    self.record_unmatched_include(requested);
                }
                continue;
            }

            if defined.contains(requested) {
                filter.whole_roots.insert(requested.clone());
                if filter.retained_roots.insert(requested.clone()) {
                    queue.push_back(requested.clone());
                }
                continue;
            }

            // Dotted member selector (e.g. `motion.div`, `Dialog.Root`, `Form.Field.Label`,
            // `default.Item`, `Ns.Sub.fn`). Try splitting from longest prefix to shortest prefix
            // so `declare namespace A.B` matches `("A.B", "fn")` before `("A", "B.fn")`.
            if let Some((roots, tail)) =
                resolve_dotted_include_root(requested, &defined, &default_export_names)
            {
                for root in &roots {
                    filter
                        .member_filters
                        .entry(root.clone())
                        .or_default()
                        .insert(tail.clone());
                    if filter.retained_roots.insert(root.clone()) {
                        queue.push_back(root.clone());
                    }
                }
                pending_dotted.push((requested.clone(), roots, tail));
            } else {
                self.record_unmatched_include(requested);
            }
        }

        while let Some(name) = queue.pop_front() {
            if let Some(referenced) = deps.get(&name) {
                for dep in referenced {
                    if defined.contains(dep) && filter.retained_roots.insert(dep.clone()) {
                        queue.push_back(dep.clone());
                    }
                }
            }
        }
        (filter, pending_dotted)
    }

    fn record_unmatched_include(&mut self, requested: &str) {
        if !self.unmatched_includes.iter().any(|s| s == requested) {
            self.unmatched_includes.push(requested.to_owned());
        }
        let msg = format!("--include target `{requested}` was not found in the input `.d.ts`");
        self.warnings.push(msg.clone());
        self.retained_decl_warnings.push((None, msg));
    }

    fn record_matched_compound_includes(
        &self,
        scopes: &[MergedScope],
        filter: &IncludeFilter,
        matched_dotted: &mut BTreeSet<(String, String)>,
    ) {
        for scope in scopes {
            for decl in &scope.decls {
                if let ScopedDecl::Const(c) = decl {
                    let Some(tails) = filter.member_filters.get(&c.name) else {
                        continue;
                    };
                    let comps = self.detect_const_components(c, ScopeId::Root);
                    for comp in comps {
                        let Some(path) = comp.compound_path.as_deref() else {
                            continue;
                        };
                        for tail in tails {
                            if compound_path_matches(path, tail) {
                                matched_dotted.insert((c.name.clone(), tail.clone()));
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn index_scope_definitions(&mut self, scope: &MergedScope, scope_id: ScopeId<'_>) {
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Interface(iface) => match scope_id {
                    ScopeId::Namespace(ns) => {
                        self.ns_interfaces
                            .insert((ns.to_owned(), iface.name.clone()), iface.clone());
                    }
                    ScopeId::Root => {
                        self.local_interfaces
                            .insert(iface.name.clone(), iface.clone());
                    }
                },
                ScopedDecl::TypeAlias(alias) => match scope_id {
                    ScopeId::Namespace(ns) => {
                        self.ns_aliases
                            .insert((ns.to_owned(), alias.name.clone()), alias.clone());
                    }
                    ScopeId::Root => {
                        self.local_aliases.insert(alias.name.clone(), alias.clone());
                    }
                },
                ScopedDecl::Namespace(ns) => {
                    let ns_key = scope_id.child_ns_key(&ns.name);
                    self.index_scope_definitions(&ns.scope, ScopeId::Namespace(&ns_key));
                }
                ScopedDecl::Const(c) => match scope_id {
                    ScopeId::Namespace(ns) => {
                        self.ns_consts
                            .insert((ns.to_owned(), c.name.clone()), c.ty.clone());
                    }
                    ScopeId::Root => {
                        self.local_consts.insert(c.name.clone(), c.ty.clone());
                    }
                },
                ScopedDecl::Class(cls) => match scope_id {
                    ScopeId::Namespace(ns) => {
                        self.ns_classes
                            .insert((ns.to_owned(), cls.name.clone()), cls.clone());
                    }
                    ScopeId::Root => {
                        self.local_classes.insert(cls.name.clone(), cls.clone());
                    }
                },
                ScopedDecl::Function(_) | ScopedDecl::Enum(_) => {}
            }
        }
    }

    pub(super) fn lookup_decl_type_params(
        &self,
        owner_scope: Option<&str>,
        ts_name: &str,
    ) -> Option<&[TsTypeParam]> {
        match owner_scope {
            Some(ns) => self
                .ns_interfaces
                .get(&(ns.to_owned(), ts_name.to_owned()))
                .map(|i| i.type_params.as_slice())
                .or_else(|| {
                    self.ns_aliases
                        .get(&(ns.to_owned(), ts_name.to_owned()))
                        .map(|a| a.type_params.as_slice())
                })
                .or_else(|| {
                    self.ns_classes
                        .get(&(ns.to_owned(), ts_name.to_owned()))
                        .map(|c| c.type_params.as_slice())
                }),
            None => self
                .local_interfaces
                .get(ts_name)
                .map(|i| i.type_params.as_slice())
                .or_else(|| {
                    self.local_aliases
                        .get(ts_name)
                        .map(|a| a.type_params.as_slice())
                })
                .or_else(|| {
                    self.local_classes
                        .get(ts_name)
                        .map(|c| c.type_params.as_slice())
                }),
        }
    }

    pub(super) fn resolve_struct_interface_def(
        &self,
        owner_scope: Option<&str>,
        ts_name: &str,
        def_scope: ScopeId<'_>,
    ) -> Option<TsInterface> {
        let iface_opt = match owner_scope {
            Some(ns) => self.ns_interfaces.get(&(ns.to_owned(), ts_name.to_owned())),
            None => self.local_interfaces.get(ts_name),
        };
        if let Some(iface) = iface_opt {
            return Some(iface.clone());
        }
        let alias = match owner_scope {
            Some(ns) => self.ns_aliases.get(&(ns.to_owned(), ts_name.to_owned()))?,
            None => self.local_aliases.get(ts_name)?,
        };
        self.synthetic_interface_for_object_alias(alias, def_scope)
    }

    pub(super) fn synthetic_interface_for_object_alias(
        &self,
        alias: &TsTypeAlias,
        scope_id: ScopeId<'_>,
    ) -> Option<TsInterface> {
        if let Some(synthetic) = self.expand_utility_alias(alias, scope_id) {
            return Some(synthetic);
        }
        extract_object_interface_parts(&alias.ty).map(|(extends, members)| TsInterface {
            doc: alias.doc.clone(),
            name: alias.name.clone(),
            export: alias.export.clone(),
            type_params: alias.type_params.clone(),
            extends,
            members,
        })
    }

    pub(super) fn register_scope_symbols(&mut self, scope: &MergedScope, scope_id: ScopeId<'_>) {
        // Pre-collect `#[js_interface]` builder names (`{Name}Builder`) so no class/interface/alias
        // collides with a macro-synthesized builder struct in the same module.
        let mut reserved_builders: BTreeSet<String> = BTreeSet::new();
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Interface(iface)
                    if callable_interface_fn_type(iface).is_none()
                        && !is_hybrid_callable_interface(iface) =>
                {
                    let name = sanitize_type_ident(&iface.name);
                    reserved_builders.insert(format!("{name}Builder"));
                }
                ScopedDecl::TypeAlias(alias) => {
                    if let Some(synth) = self.synthetic_interface_for_object_alias(alias, scope_id)
                    {
                        if callable_interface_fn_type(&synth).is_none()
                            && !is_hybrid_callable_interface(&synth)
                        {
                            let name = sanitize_type_ident(&alias.name);
                            reserved_builders.insert(format!("{name}Builder"));
                        }
                    }
                }
                _ => {}
            }
        }

        let mut used_rust_names: BTreeSet<String> = BTreeSet::new();
        let alloc_rust_type = |base: String, used: &mut BTreeSet<String>| -> String {
            let mut candidate = base.clone();
            if reserved_builders.contains(&candidate) || used.contains(&candidate) {
                candidate = format!("{base}_");
                let mut n = 2usize;
                while reserved_builders.contains(&candidate) || used.contains(&candidate) {
                    candidate = format!("{base}_{n}");
                    n += 1;
                }
            }
            used.insert(candidate.clone());
            candidate
        };

        // Pass 2a: register all type declarations (`class`, `interface`, `type`, `enum`) before
        // namespaces so declaration-merged `interface foo` + `namespace foo` always give the type
        // `foo` and cleanly disambiguate the namespace to `foo_ns` regardless of declaration order.
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Class(cls) => {
                    if self.options.use_mires_react
                        && is_react_class_component(cls, &self.react_namespaces)
                    {
                        continue;
                    }
                    let rust_name =
                        alloc_rust_type(class_rust_ident(&cls.name), &mut used_rust_names);
                    self.record_defined_type(scope_id, &rust_name);
                    let entry = SymbolEntry {
                        rust_name,
                        shape: SymbolShape::Class {
                            kept_param_indices: Vec::new(),
                        },
                    };
                    self.insert_symbol(scope_id, cls.name.clone(), entry);
                }
                ScopedDecl::Interface(iface) => {
                    let rust_name =
                        alloc_rust_type(sanitize_type_ident(&iface.name), &mut used_rust_names);
                    self.record_defined_type(scope_id, &rust_name);
                    let shape = if callable_interface_fn_type(iface).is_some() {
                        SymbolShape::TypeAlias {
                            kept_param_indices: Vec::new(),
                            target: TypeAliasTarget::Other,
                            nullable: false,
                        }
                    } else {
                        SymbolShape::Interface {
                            kept_param_indices: Vec::new(),
                        }
                    };
                    let entry = SymbolEntry { rust_name, shape };
                    self.insert_symbol(scope_id, iface.name.clone(), entry);
                }
                ScopedDecl::TypeAlias(alias) => {
                    let synth_obj = self.synthetic_interface_for_object_alias(alias, scope_id);
                    let is_pure_callable_obj = synth_obj
                        .as_ref()
                        .is_some_and(|s| callable_interface_fn_type(s).is_some());
                    let is_obj = synth_obj.is_some() && !is_pure_callable_obj;
                    let string_union =
                        if !is_obj && !is_pure_callable_obj && alias.type_params.is_empty() {
                            self.extract_resolved_string_literal_union(&alias.ty, scope_id)
                        } else {
                            None
                        };
                    let rust_name =
                        alloc_rust_type(sanitize_type_ident(&alias.name), &mut used_rust_names);
                    self.record_defined_type(scope_id, &rust_name);
                    let shape = if is_obj {
                        SymbolShape::TypeAliasObject {
                            kept_param_indices: Vec::new(),
                        }
                    } else if let Some(su) = string_union {
                        SymbolShape::StringUnionEnum {
                            nullable: su.nullable,
                        }
                    } else {
                        SymbolShape::TypeAlias {
                            kept_param_indices: Vec::new(),
                            target: TypeAliasTarget::Other,
                            nullable: false,
                        }
                    };
                    let entry = SymbolEntry { rust_name, shape };
                    self.insert_symbol(scope_id, alias.name.clone(), entry);
                }
                ScopedDecl::Enum(e) => {
                    let rust_name =
                        alloc_rust_type(sanitize_type_ident(&e.name), &mut used_rust_names);
                    self.record_defined_type(scope_id, &rust_name);
                    let entry = SymbolEntry {
                        rust_name,
                        shape: SymbolShape::Enum,
                    };
                    self.insert_symbol(scope_id, e.name.clone(), entry);
                }
                ScopedDecl::Namespace(_) | ScopedDecl::Function(_) | ScopedDecl::Const(_) => {}
            }
        }

        // Pass 2b: register namespaces after types so same-named modules never steal type names.
        for decl in &scope.decls {
            if let ScopedDecl::Namespace(ns) = decl {
                let ns_ident_src = default_export_value_ident(&ns.name, &ns.export);
                let mut rust_mod = sanitize_snake_ident(&ns_ident_src.replace('.', "_"));
                if used_rust_names.contains(&rust_mod)
                    || reserved_builders.contains(&rust_mod)
                    || is_reserved_rust_crate_mod(&rust_mod)
                {
                    let base = strip_keyword_escape(&rust_mod).to_owned();
                    rust_mod = format!("{base}_ns");
                    let mut n = 2usize;
                    while used_rust_names.contains(&rust_mod)
                        || reserved_builders.contains(&rust_mod)
                        || is_reserved_rust_crate_mod(&rust_mod)
                    {
                        rust_mod = format!("{base}_ns_{n}");
                        n += 1;
                    }
                }
                used_rust_names.insert(rust_mod.clone());
                let ns_key = scope_id.child_ns_key(&ns.name);
                let mut rust_path = match scope_id {
                    ScopeId::Root => Vec::new(),
                    ScopeId::Namespace(parent) => {
                        self.ns_rust_paths.get(parent).cloned().unwrap_or_default()
                    }
                };
                rust_path.push(rust_mod.clone());
                self.ns_mod_names.insert(ns_key.clone(), rust_mod.clone());
                self.ns_rust_paths.insert(ns_key.clone(), rust_path);
                // Only insert into `symbols` if no class/interface/type with the same TS name
                // already exists (declaration merging like `class JSZip` + `namespace JSZip`).
                if self.lookup_symbol(scope_id, &ns.name).is_none() {
                    let entry = SymbolEntry {
                        rust_name: rust_mod,
                        shape: SymbolShape::Namespace,
                    };
                    self.insert_symbol(scope_id, ns.name.clone(), entry);
                }
                self.register_scope_symbols(&ns.scope, ScopeId::Namespace(&ns_key));
            }
        }
    }

    pub(super) fn record_defined_type(&mut self, scope_id: ScopeId<'_>, rust_name: &str) {
        match scope_id {
            ScopeId::Namespace(ns) => {
                self.ns_defined_type_idents
                    .entry(ns.to_owned())
                    .or_default()
                    .insert(rust_name.to_owned());
            }
            ScopeId::Root => {
                self.defined_type_idents.insert(rust_name.to_owned());
            }
        }
    }

    pub(super) fn detect_cyclic_aliases_in_scopes(
        &mut self,
        scopes: &[&MergedScope],
        scope_id: ScopeId<'_>,
    ) {
        // Build directed graph among all declarations emitted as `pub type` aliases in this scope:
        // plain `TypeAlias` definitions and pure callable `Interface` definitions.
        let mut edges: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut alias_names: Vec<String> = Vec::new();

        for scope in scopes {
            for decl in &scope.decls {
                match decl {
                    ScopedDecl::TypeAlias(alias) => {
                        let is_plain_alias = matches!(
                            self.lookup_symbol(scope_id, &alias.name).map(|s| &s.shape),
                            Some(SymbolShape::TypeAlias { .. })
                        );
                        if !is_plain_alias {
                            continue;
                        }
                        alias_names.push(alias.name.clone());
                        let mut refs = Vec::new();
                        collect_type_deps(&alias.ty, &mut refs);
                        edges.entry(alias.name.clone()).or_default().extend(refs);
                    }
                    ScopedDecl::Interface(iface) => {
                        let Some(fn_ty) = callable_interface_fn_type(iface) else {
                            continue;
                        };
                        alias_names.push(iface.name.clone());
                        let mut refs = Vec::new();
                        collect_type_deps(&fn_ty, &mut refs);
                        edges.entry(iface.name.clone()).or_default().extend(refs);
                    }
                    _ => {}
                }
            }
        }

        // Standard 3-color DFS to mark any alias participating in a cycle.
        let mut color: BTreeMap<String, u8> = BTreeMap::new();
        for start in &alias_names {
            let mut stack = Vec::new();
            self.dfs_alias_cycle(start, &edges, &mut color, &mut stack, scope_id);
        }

        for scope in scopes {
            for decl in &scope.decls {
                if let ScopedDecl::Namespace(ns) = decl {
                    let ns_key = scope_id.child_ns_key(&ns.name);
                    self.detect_cyclic_aliases_in_scopes(&[&ns.scope], ScopeId::Namespace(&ns_key));
                }
            }
        }
    }

    pub(super) fn dfs_alias_cycle(
        &mut self,
        node: &str,
        edges: &BTreeMap<String, Vec<String>>,
        color: &mut BTreeMap<String, u8>,
        stack: &mut Vec<String>,
        scope_id: ScopeId<'_>,
    ) {
        if color.get(node).copied() == Some(2) {
            return;
        }
        if color.get(node).copied() == Some(1) {
            // Mark the cycle-closing node so Rust never hits E0391.
            self.cyclic_aliases
                .insert((scope_id.to_owned_key(), node.to_owned()));
            return;
        }
        color.insert(node.to_owned(), 1);
        stack.push(node.to_owned());
        if let Some(neighbors) = edges.get(node) {
            for next in neighbors {
                if edges.contains_key(next) {
                    self.dfs_alias_cycle(next, edges, color, stack, scope_id);
                }
            }
        }
        stack.pop();
        color.insert(node.to_owned(), 2);
    }

    pub(super) fn refine_generic_and_alias_symbols(
        &mut self,
        scope: &MergedScope,
        scope_id: ScopeId<'_>,
    ) -> bool {
        let mut changed = false;

        for decl in &scope.decls {
            match decl {
                ScopedDecl::TypeAlias(alias) => {
                    let shape_kind =
                        self.lookup_symbol(scope_id, &alias.name)
                            .map(|s| match &s.shape {
                                SymbolShape::TypeAlias { .. } => 1u8,
                                SymbolShape::TypeAliasObject { .. } => 2u8,
                                _ => 0u8,
                            });
                    if shape_kind == Some(2) {
                        if let Some(synth) =
                            self.synthetic_interface_for_object_alias(alias, scope_id)
                        {
                            let live = self.compute_interface_live_params(&synth, scope_id);
                            let sym_opt = match scope_id {
                                ScopeId::Namespace(ns) => self
                                    .ns_symbols
                                    .get_mut(&(ns.to_owned(), alias.name.clone())),
                                ScopeId::Root => self.symbols.get_mut(&alias.name),
                            };
                            if let Some(SymbolEntry {
                                shape: SymbolShape::TypeAliasObject { kept_param_indices },
                                ..
                            }) = sym_opt
                            {
                                if *kept_param_indices != live {
                                    *kept_param_indices = live;
                                    changed = true;
                                }
                            }
                        }
                        continue;
                    }
                    if shape_kind != Some(1) {
                        continue;
                    }

                    let is_cyclic = self
                        .cyclic_aliases
                        .contains(&(scope_id.to_owned_key(), alias.name.clone()));

                    let (type_param_list, param_renames) =
                        sanitize_type_params_with_renames(&alias.type_params);
                    let type_param_set: BTreeSet<String> =
                        type_param_list.iter().cloned().collect();
                    let raw_ty = self
                        .synthetic_interface_for_object_alias(alias, scope_id)
                        .and_then(|s| callable_interface_fn_type(&s))
                        .unwrap_or_else(|| alias.ty.clone());
                    let alias_ty = if param_renames.is_empty() {
                        raw_ty
                    } else {
                        substitute_type(&raw_ty, &param_renames)
                    };

                    let mapped = if is_cyclic {
                        RustType::js_value()
                    } else {
                        self.map_type(
                            &alias_ty,
                            TypePos::Field,
                            scope_id,
                            &type_param_set,
                            None,
                            None,
                        )
                    };

                    // Prune any generic type parameter not referenced in the mapped Rust RHS
                    // (fixes Rust E0091 on `pub type Foo<T> = JsValue;` etc.).
                    let kept_indices: Vec<usize> = type_param_list
                        .iter()
                        .enumerate()
                        .filter(|(_, tp)| mapped.mentions_param(tp))
                        .map(|(idx, _)| idx)
                        .collect();

                    let target = classify_alias_target(&type_param_list, &kept_indices, &mapped);
                    let is_nullable_alias = mapped.is_option();

                    let sym_opt = match scope_id {
                        ScopeId::Namespace(ns) => self
                            .ns_symbols
                            .get_mut(&(ns.to_owned(), alias.name.clone())),
                        ScopeId::Root => self.symbols.get_mut(&alias.name),
                    };
                    if let Some(SymbolEntry {
                        shape:
                            SymbolShape::TypeAlias {
                                kept_param_indices,
                                target: sym_target,
                                nullable: sym_nullable,
                            },
                        ..
                    }) = sym_opt
                    {
                        if *kept_param_indices != kept_indices
                            || *sym_target != target
                            || *sym_nullable != is_nullable_alias
                        {
                            *kept_param_indices = kept_indices;
                            *sym_target = target;
                            *sym_nullable = is_nullable_alias;
                            changed = true;
                        }
                    }
                }
                ScopedDecl::Interface(iface) => {
                    if let Some(fn_ty) = callable_interface_fn_type(iface) {
                        let is_cyclic = self
                            .cyclic_aliases
                            .contains(&(scope_id.to_owned_key(), iface.name.clone()));
                        let (type_param_list, param_renames) =
                            sanitize_type_params_with_renames(&iface.type_params);
                        let type_param_set: BTreeSet<String> =
                            type_param_list.iter().cloned().collect();
                        let alias_ty = if param_renames.is_empty() {
                            fn_ty
                        } else {
                            substitute_type(&fn_ty, &param_renames)
                        };
                        let mapped = if is_cyclic {
                            RustType::js_value()
                        } else {
                            self.map_type(
                                &alias_ty,
                                TypePos::Field,
                                scope_id,
                                &type_param_set,
                                None,
                                None,
                            )
                        };
                        let kept_indices: Vec<usize> = type_param_list
                            .iter()
                            .enumerate()
                            .filter(|(_, tp)| mapped.mentions_param(tp))
                            .map(|(idx, _)| idx)
                            .collect();
                        let target =
                            classify_alias_target(&type_param_list, &kept_indices, &mapped);
                        let sym_opt = match scope_id {
                            ScopeId::Namespace(ns) => self
                                .ns_symbols
                                .get_mut(&(ns.to_owned(), iface.name.clone())),
                            ScopeId::Root => self.symbols.get_mut(&iface.name),
                        };
                        if let Some(SymbolEntry {
                            shape:
                                SymbolShape::TypeAlias {
                                    kept_param_indices,
                                    target: sym_target,
                                    ..
                                },
                            ..
                        }) = sym_opt
                        {
                            if *kept_param_indices != kept_indices || *sym_target != target {
                                *kept_param_indices = kept_indices;
                                *sym_target = target;
                                changed = true;
                            }
                        }
                    } else {
                        let live = self.compute_interface_live_params(iface, scope_id);
                        let sym_opt = match scope_id {
                            ScopeId::Namespace(ns) => self
                                .ns_symbols
                                .get_mut(&(ns.to_owned(), iface.name.clone())),
                            ScopeId::Root => self.symbols.get_mut(&iface.name),
                        };
                        if let Some(SymbolEntry {
                            shape: SymbolShape::Interface { kept_param_indices },
                            ..
                        }) = sym_opt
                        {
                            if *kept_param_indices != live {
                                *kept_param_indices = live;
                                changed = true;
                            }
                        }
                    }
                }
                ScopedDecl::Class(cls) => {
                    let is_registered_class = matches!(
                        self.lookup_symbol(scope_id, &cls.name).map(|s| &s.shape),
                        Some(SymbolShape::Class { .. })
                    );
                    if !is_registered_class {
                        continue;
                    }
                    let live = self.compute_class_live_params(cls, scope_id);
                    let sym_opt = match scope_id {
                        ScopeId::Namespace(ns) => {
                            self.ns_symbols.get_mut(&(ns.to_owned(), cls.name.clone()))
                        }
                        ScopeId::Root => self.symbols.get_mut(&cls.name),
                    };
                    if let Some(SymbolEntry {
                        shape: SymbolShape::Class { kept_param_indices },
                        ..
                    }) = sym_opt
                    {
                        if *kept_param_indices != live {
                            *kept_param_indices = live;
                            changed = true;
                        }
                    }
                }
                ScopedDecl::Namespace(ns) => {
                    let ns_key = scope_id.child_ns_key(&ns.name);
                    if self.refine_generic_and_alias_symbols(&ns.scope, ScopeId::Namespace(&ns_key))
                    {
                        changed = true;
                    }
                }
                ScopedDecl::Function(_) | ScopedDecl::Const(_) | ScopedDecl::Enum(_) => {}
            }
        }

        changed
    }

    fn mark_live_params_in_rust_ty(
        ty: &RustType,
        owner_params: &[String],
        live: &mut BTreeSet<String>,
    ) {
        for tp in owner_params {
            if !live.contains(tp) && ty.mentions_param(tp) {
                live.insert(tp.clone());
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "checks parameter, return, and method-default liveness against owner generic params"
    )]
    fn mark_live_params_in_callable(
        &self,
        method_type_params: &[TsTypeParam],
        params: &[TsParam],
        return_type: Option<&TsType>,
        owner_params: &[String],
        owner_set: &BTreeSet<String>,
        self_name: Option<&str>,
        scope_id: ScopeId<'_>,
        live: &mut BTreeSet<String>,
    ) {
        let mut taken = owner_set.clone();
        let mut method_renames: BTreeMap<String, TsType> = BTreeMap::new();
        let mut active_set = owner_set.clone();
        for tp in method_type_params {
            let mut candidate = sanitize_generic_param_ident(&tp.name);
            let orig = candidate.clone();
            let mut suffix = 2usize;
            while taken.contains(&candidate) {
                candidate = format!("{orig}{suffix}");
                suffix += 1;
            }
            if candidate != tp.name {
                method_renames.insert(tp.name.clone(), type_param_ref(candidate.clone()));
            }
            taken.insert(candidate.clone());
            active_set.insert(candidate);
        }
        // If a method-level type parameter default references an owner type parameter (e.g.
        // `bar<U = T>(): U`), keep that owner parameter live so substituting `U -> T` is valid.
        for tp in method_type_params {
            if let Some(def) = &tp.default {
                let renamed_def = if method_renames.is_empty() {
                    def.clone()
                } else {
                    substitute_type(def, &method_renames)
                };
                let mapped = self.map_type(
                    &renamed_def,
                    TypePos::GenericArg,
                    scope_id,
                    &active_set,
                    self_name,
                    None,
                );
                Self::mark_live_params_in_rust_ty(&mapped, owner_params, live);
            }
        }
        for (idx, p) in params.iter().enumerate() {
            let renamed_p = if method_renames.is_empty() {
                p.clone()
            } else {
                substitute_param(p, &method_renames)
            };
            let is_last_rest = idx + 1 == params.len() && renamed_p.kind == ParamKind::Rest;
            let mapped = if is_last_rest {
                let inner = match unwrap_parens(&renamed_p.ty) {
                    TsType::Array(elem) => Some(elem.as_ref()),
                    TsType::Reference(r)
                        if r.path.len() == 1
                            && matches!(r.path[0].as_str(), "Array" | "ReadonlyArray") =>
                    {
                        r.type_args.first()
                    }
                    _ => None,
                };
                match inner {
                    Some(elem) => self.map_type(
                        elem,
                        TypePos::GenericArg,
                        scope_id,
                        &active_set,
                        self_name,
                        None,
                    ),
                    None => RustType::js_value(),
                }
            } else {
                self.map_type(
                    &renamed_p.ty,
                    TypePos::Param,
                    scope_id,
                    &active_set,
                    self_name,
                    None,
                )
            };
            Self::mark_live_params_in_rust_ty(&mapped, owner_params, live);
        }
        if let Some(ret) = return_type {
            let renamed_ret = if method_renames.is_empty() {
                ret.clone()
            } else {
                substitute_type(ret, &method_renames)
            };
            let mapped = self.map_type(
                &renamed_ret,
                TypePos::Return,
                scope_id,
                &active_set,
                self_name,
                None,
            );
            Self::mark_live_params_in_rust_ty(&mapped, owner_params, live);
        }
    }

    fn compute_interface_live_params(
        &self,
        iface: &TsInterface,
        scope_id: ScopeId<'_>,
    ) -> Vec<usize> {
        if iface.type_params.is_empty() {
            return Vec::new();
        }
        let rust_name = self
            .lookup_symbol(scope_id, &iface.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| sanitize_type_ident(&iface.name));
        let (type_param_list, param_renames) =
            sanitize_type_params_with_renames(&iface.type_params);
        let type_param_set: BTreeSet<String> = type_param_list.iter().cloned().collect();
        let mut live = BTreeSet::new();

        let renamed_extends: Vec<_> = if param_renames.is_empty() {
            iface.extends.clone()
        } else {
            iface
                .extends
                .iter()
                .map(|r| substitute_type_ref(r, &param_renames))
                .collect()
        };
        for ext_ty in self.resolve_extends_rust_types(
            &renamed_extends,
            scope_id,
            &rust_name,
            &type_param_set,
            None,
        ) {
            Self::mark_live_params_in_rust_ty(&ext_ty, &type_param_list, &mut live);
        }
        if let Some(promise_ext) =
            self.extract_promise_extends(&renamed_extends, scope_id, &type_param_set, None)
        {
            Self::mark_live_params_in_rust_ty(&promise_ext.rust_inner, &type_param_list, &mut live);
        }

        let raw_members: Vec<TsInterfaceMember> = if param_renames.is_empty() {
            iface.members.clone()
        } else {
            iface
                .members
                .iter()
                .map(|m| substitute_iface_member(m, &param_renames))
                .collect()
        };
        let effective_members = if is_hybrid_callable_interface(iface) {
            self.flatten_hybrid_extends_members(&renamed_extends, &raw_members, scope_id)
        } else {
            raw_members
        };

        for member in &effective_members {
            match member {
                TsInterfaceMember::Property {
                    name, ty, optional, ..
                } => {
                    if !*optional && is_js_ident(name) {
                        if let Some(sigs) = self.extract_callable_property_signatures(ty, scope_id)
                        {
                            for sig in &sigs {
                                self.mark_live_params_in_callable(
                                    &sig.type_params,
                                    &sig.params,
                                    sig.return_type.as_ref(),
                                    &type_param_list,
                                    &type_param_set,
                                    Some(&rust_name),
                                    scope_id,
                                    &mut live,
                                );
                            }
                        }
                    }
                    let mapped =
                        self.map_type(ty, TypePos::Field, scope_id, &type_param_set, None, None);
                    Self::mark_live_params_in_rust_ty(&mapped, &type_param_list, &mut live);
                }
                TsInterfaceMember::Method {
                    type_params,
                    params,
                    return_type,
                    optional: true,
                    ..
                } => {
                    let fn_ty = TsType::Function {
                        type_params: type_params.clone(),
                        params: params.clone(),
                        return_type: Box::new(
                            return_type
                                .clone()
                                .unwrap_or(TsType::Primitive(TsPrimitive::Void)),
                        ),
                    };
                    let mapped = self.map_type(
                        &fn_ty,
                        TypePos::Field,
                        scope_id,
                        &type_param_set,
                        None,
                        None,
                    );
                    Self::mark_live_params_in_rust_ty(&mapped, &type_param_list, &mut live);
                }
                TsInterfaceMember::Method {
                    name,
                    type_params,
                    params,
                    return_type,
                    optional: false,
                    ..
                } => {
                    self.mark_live_params_in_callable(
                        type_params,
                        params,
                        return_type.as_ref(),
                        &type_param_list,
                        &type_param_set,
                        Some(&rust_name),
                        scope_id,
                        &mut live,
                    );
                    if !name.is_empty() && is_js_ident(name) {
                        let fn_ty = TsType::Function {
                            type_params: type_params.clone(),
                            params: params.clone(),
                            return_type: Box::new(
                                return_type
                                    .clone()
                                    .unwrap_or(TsType::Primitive(TsPrimitive::Void)),
                            ),
                        };
                        let mapped = self.map_type(
                            &fn_ty,
                            TypePos::Field,
                            scope_id,
                            &type_param_set,
                            None,
                            None,
                        );
                        Self::mark_live_params_in_rust_ty(&mapped, &type_param_list, &mut live);
                    }
                }
                TsInterfaceMember::CallSignature {
                    type_params,
                    params,
                    return_type,
                } => {
                    self.mark_live_params_in_callable(
                        type_params,
                        params,
                        return_type.as_ref(),
                        &type_param_list,
                        &type_param_set,
                        Some(&rust_name),
                        scope_id,
                        &mut live,
                    );
                }
                TsInterfaceMember::IndexSignature {
                    key_type,
                    value_type,
                    readonly,
                    ..
                } => {
                    let k = self.map_type(
                        key_type,
                        TypePos::Param,
                        scope_id,
                        &type_param_set,
                        Some(&rust_name),
                        None,
                    );
                    Self::mark_live_params_in_rust_ty(&k, &type_param_list, &mut live);
                    let vr = self.map_type(
                        value_type,
                        TypePos::Return,
                        scope_id,
                        &type_param_set,
                        Some(&rust_name),
                        None,
                    );
                    Self::mark_live_params_in_rust_ty(&vr, &type_param_list, &mut live);
                    if !*readonly {
                        let vp = self.map_type(
                            value_type,
                            TypePos::Param,
                            scope_id,
                            &type_param_set,
                            Some(&rust_name),
                            None,
                        );
                        Self::mark_live_params_in_rust_ty(&vp, &type_param_list, &mut live);
                    }
                }
                TsInterfaceMember::ConstructSignature { .. } => {}
            }
        }

        type_param_list
            .iter()
            .enumerate()
            .filter(|(_, tp)| live.contains(*tp))
            .map(|(idx, _)| idx)
            .collect()
    }

    fn compute_class_live_params(&self, cls: &TsClass, scope_id: ScopeId<'_>) -> Vec<usize> {
        if cls.type_params.is_empty() {
            return Vec::new();
        }
        let rust_name = self
            .lookup_symbol(scope_id, &cls.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| class_rust_ident(&cls.name));
        let (type_param_list, param_renames) = sanitize_type_params_with_renames(&cls.type_params);
        let type_param_set: BTreeSet<String> = type_param_list.iter().cloned().collect();
        let mut live = BTreeSet::new();
        let internal_only = cls.export.is_internal_only();

        if let Some(ext) = &cls.extends {
            let ext_renamed = if param_renames.is_empty() {
                ext.clone()
            } else {
                substitute_type_ref(ext, &param_renames)
            };
            let ext_slice = [ext_renamed];
            for ext_ty in self.resolve_extends_rust_types(
                &ext_slice,
                scope_id,
                &rust_name,
                &type_param_set,
                None,
            ) {
                Self::mark_live_params_in_rust_ty(&ext_ty, &type_param_list, &mut live);
            }
            if let Some(promise_ext) =
                self.extract_promise_extends(&ext_slice, scope_id, &type_param_set, None)
            {
                Self::mark_live_params_in_rust_ty(
                    &promise_ext.rust_inner,
                    &type_param_list,
                    &mut live,
                );
            }
        }

        let renamed_members: Vec<TsClassMember> = if param_renames.is_empty() {
            cls.members.clone()
        } else {
            cls.members
                .iter()
                .map(|m| substitute_class_member(m, &param_renames))
                .collect()
        };

        for member in &renamed_members {
            match member {
                TsClassMember::Constructor { params, .. } => {
                    if !cls.is_abstract && !internal_only {
                        self.mark_live_params_in_callable(
                            &[],
                            params,
                            None,
                            &type_param_list,
                            &type_param_set,
                            Some(&rust_name),
                            scope_id,
                            &mut live,
                        );
                    }
                }
                TsClassMember::Getter { ty, is_static, .. } => {
                    if *is_static && internal_only {
                        continue;
                    }
                    let mapped = self.map_type(
                        ty,
                        TypePos::Return,
                        scope_id,
                        &type_param_set,
                        Some(&rust_name),
                        None,
                    );
                    Self::mark_live_params_in_rust_ty(&mapped, &type_param_list, &mut live);
                }
                TsClassMember::Setter {
                    param, is_static, ..
                } => {
                    if *is_static && internal_only {
                        continue;
                    }
                    let mapped = self.map_type(
                        &param.ty,
                        TypePos::Param,
                        scope_id,
                        &type_param_set,
                        Some(&rust_name),
                        None,
                    );
                    Self::mark_live_params_in_rust_ty(&mapped, &type_param_list, &mut live);
                }
                TsClassMember::Property {
                    ty,
                    readonly,
                    is_static,
                    ..
                } => {
                    if *is_static && internal_only {
                        continue;
                    }
                    let r = self.map_type(
                        ty,
                        TypePos::Return,
                        scope_id,
                        &type_param_set,
                        Some(&rust_name),
                        None,
                    );
                    Self::mark_live_params_in_rust_ty(&r, &type_param_list, &mut live);
                    if !*readonly {
                        let p = self.map_type(
                            ty,
                            TypePos::Param,
                            scope_id,
                            &type_param_set,
                            Some(&rust_name),
                            None,
                        );
                        Self::mark_live_params_in_rust_ty(&p, &type_param_list, &mut live);
                    }
                }
                TsClassMember::Method {
                    type_params,
                    params,
                    return_type,
                    is_static,
                    ..
                } => {
                    if *is_static && internal_only {
                        continue;
                    }
                    self.mark_live_params_in_callable(
                        type_params,
                        params,
                        return_type.as_ref(),
                        &type_param_list,
                        &type_param_set,
                        Some(&rust_name),
                        scope_id,
                        &mut live,
                    );
                }
                TsClassMember::IndexSignature {
                    key_type,
                    value_type,
                    readonly,
                    ..
                } => {
                    let k = self.map_type(
                        key_type,
                        TypePos::Param,
                        scope_id,
                        &type_param_set,
                        Some(&rust_name),
                        None,
                    );
                    Self::mark_live_params_in_rust_ty(&k, &type_param_list, &mut live);
                    let vr = self.map_type(
                        value_type,
                        TypePos::Return,
                        scope_id,
                        &type_param_set,
                        Some(&rust_name),
                        None,
                    );
                    Self::mark_live_params_in_rust_ty(&vr, &type_param_list, &mut live);
                    if !*readonly {
                        let vp = self.map_type(
                            value_type,
                            TypePos::Param,
                            scope_id,
                            &type_param_set,
                            Some(&rust_name),
                            None,
                        );
                        Self::mark_live_params_in_rust_ty(&vp, &type_param_list, &mut live);
                    }
                }
            }
        }

        type_param_list
            .iter()
            .enumerate()
            .filter(|(_, tp)| live.contains(*tp))
            .map(|(idx, _)| idx)
            .collect()
    }

    pub(super) fn lookup_symbol(&self, scope_id: ScopeId<'_>, name: &str) -> Option<&SymbolEntry> {
        match scope_id {
            ScopeId::Namespace(ns) => self.ns_symbols.get(&(ns.to_owned(), name.to_owned())),
            ScopeId::Root => self.symbols.get(name),
        }
    }

    pub(super) fn lookup_visible_symbol(
        &self,
        scope_id: ScopeId<'_>,
        name: &str,
    ) -> Option<&SymbolEntry> {
        self.lookup_visible_symbol_with_scope(scope_id, name)
            .map(|(_, sym)| sym)
    }

    pub(super) fn lookup_visible_symbol_with_scope(
        &self,
        scope_id: ScopeId<'_>,
        name: &str,
    ) -> Option<(Option<String>, &SymbolEntry)> {
        for anc in scope_id.ancestor_namespaces() {
            if let Some(sym) = self.ns_symbols.get(&(anc.to_owned(), name.to_owned())) {
                return Some((Some(anc.to_owned()), sym));
            }
        }
        self.symbols.get(name).map(|sym| (None, sym))
    }

    /// Computes a relative Rust path from `current_scope` to `item_rust_name` inside
    /// `target_ns_key` (e.g. `z::core_ns::Base` from root, `core_ns::Base` from `z`,
    /// `super::super::core_ns::Base` from `z::core_ns` to root `core_ns`).
    pub(super) fn qualify_ns_item(
        &self,
        current_scope: ScopeId<'_>,
        target_ns_key: &str,
        item_rust_name: &str,
    ) -> String {
        let target_segs: Vec<String> = self
            .ns_rust_paths
            .get(target_ns_key)
            .cloned()
            .unwrap_or_else(|| {
                vec![self
                    .ns_mod_names
                    .get(target_ns_key)
                    .cloned()
                    .unwrap_or_else(|| sanitize_snake_ident(&target_ns_key.replace('.', "_")))]
            });
        let cur_segs: &[String] = match current_scope {
            ScopeId::Root => &[],
            ScopeId::Namespace(cur) => self
                .ns_rust_paths
                .get(cur)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
        };
        let mut lcp = 0usize;
        while lcp < cur_segs.len() && lcp < target_segs.len() && cur_segs[lcp] == target_segs[lcp] {
            lcp += 1;
        }
        let ups = cur_segs.len() - lcp;
        let mut parts: Vec<&str> = Vec::with_capacity(ups + (target_segs.len() - lcp) + 1);
        parts.resize(ups, "super");
        for seg in &target_segs[lcp..] {
            parts.push(seg.as_str());
        }
        parts.push(item_rust_name);
        parts.join("::")
    }

    /// Rebases any relative `RustType::Named` paths (produced while evaluating a generic type
    /// parameter default in `from_scope`) so they resolve cleanly from `to_scope`.
    pub(super) fn rebase_rust_type_scope(
        &self,
        ty: RustType,
        from_scope: ScopeId<'_>,
        to_scope: ScopeId<'_>,
    ) -> RustType {
        if from_scope == to_scope {
            return ty;
        }
        match ty {
            RustType::Option(inner) => RustType::Option(Box::new(
                self.rebase_rust_type_scope(*inner, from_scope, to_scope),
            )),
            RustType::JsArray(inner) => RustType::JsArray(Box::new(
                self.rebase_rust_type_scope(*inner, from_scope, to_scope),
            )),
            RustType::TypedPromise(inner) => RustType::TypedPromise(Box::new(
                self.rebase_rust_type_scope(*inner, from_scope, to_scope),
            )),
            RustType::SliceRef(inner) => RustType::SliceRef(Box::new(
                self.rebase_rust_type_scope(*inner, from_scope, to_scope),
            )),
            RustType::JsFn { args, ret } => RustType::JsFn {
                args: args
                    .into_iter()
                    .map(|a| self.rebase_rust_type_scope(a, from_scope, to_scope))
                    .collect(),
                ret: Box::new(self.rebase_rust_type_scope(*ret, from_scope, to_scope)),
            },
            RustType::Named { path, args } => {
                let rebased_args = args
                    .into_iter()
                    .map(|a| self.rebase_rust_type_scope(a, from_scope, to_scope))
                    .collect();
                let rebased_path = self.rebase_named_path(&path, from_scope, to_scope);
                RustType::Named {
                    path: rebased_path,
                    args: rebased_args,
                }
            }
            other => other,
        }
    }

    fn rebase_named_path(
        &self,
        path: &str,
        from_scope: ScopeId<'_>,
        to_scope: ScopeId<'_>,
    ) -> String {
        if path.starts_with("::") {
            return path.to_owned();
        }
        let segs: Vec<&str> = path.split("::").collect();
        let Some(&first) = segs.first() else {
            return path.to_owned();
        };
        if matches!(
            first,
            "mires" | "mires_react" | "mires_web" | "core" | "std" | "alloc" | "crate"
        ) {
            return path.to_owned();
        }
        let from_segs: &[String] = match from_scope {
            ScopeId::Root => &[],
            ScopeId::Namespace(cur) => self
                .ns_rust_paths
                .get(cur)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
        };
        let to_segs: &[String] = match to_scope {
            ScopeId::Root => &[],
            ScopeId::Namespace(cur) => self
                .ns_rust_paths
                .get(cur)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
        };
        let mut canonical: Vec<String> = Vec::new();
        if first == "super" {
            let mut ups = 0usize;
            while segs.get(ups) == Some(&"super") {
                ups += 1;
            }
            if ups > from_segs.len() {
                return path.to_owned();
            }
            canonical.extend(from_segs[..from_segs.len() - ups].iter().cloned());
            canonical.extend(segs[ups..].iter().map(|s| (*s).to_owned()));
        } else if segs.len() == 1 {
            // Single unqualified ident: defined in `from_scope` or imported via `use super::` from
            // an ancestor scope.
            let defined_in_from = match from_scope {
                ScopeId::Root => true,
                ScopeId::Namespace(ns) => self
                    .ns_defined_type_idents
                    .get(ns)
                    .is_some_and(|set| set.contains(first)),
            };
            if defined_in_from {
                canonical.extend(from_segs.iter().cloned());
                canonical.push(first.to_owned());
            } else {
                // Imported from root / ancestor via `use super::`: leave unqualified if `to_scope`
                // also imports root types, or resolve against root.
                return path.to_owned();
            }
        } else {
            // Multi-segment relative path without `super::` (child namespace inside `from_scope`).
            canonical.extend(from_segs.iter().cloned());
            canonical.extend(segs.iter().map(|s| (*s).to_owned()));
        }
        let (target_mod_segs, item_name) = match canonical.split_last() {
            Some((last, prefix)) => (prefix, last.as_str()),
            None => return path.to_owned(),
        };
        let mut lcp = 0usize;
        while lcp < to_segs.len()
            && lcp < target_mod_segs.len()
            && to_segs[lcp] == target_mod_segs[lcp]
        {
            lcp += 1;
        }
        let ups = to_segs.len() - lcp;
        let mut parts: Vec<&str> = Vec::with_capacity(ups + (target_mod_segs.len() - lcp) + 1);
        parts.resize(ups, "super");
        for seg in &target_mod_segs[lcp..] {
            parts.push(seg.as_str());
        }
        parts.push(item_name);
        parts.join("::")
    }

    pub(super) fn is_ident_shadowed(&self, scope_id: ScopeId<'_>, ident: &str) -> bool {
        if self.defined_type_idents.contains(ident) {
            return true;
        }
        for anc in scope_id.ancestor_namespaces() {
            if self
                .ns_defined_type_idents
                .get(anc)
                .is_some_and(|set| set.contains(ident))
            {
                return true;
            }
        }
        false
    }

    pub(super) fn mires_ty(&self, scope_id: ScopeId<'_>, name: &str) -> String {
        if self.is_ident_shadowed(scope_id, name) {
            format!("::mires::{name}")
        } else {
            name.to_owned()
        }
    }

    pub(super) fn render_type(&self, scope_id: ScopeId<'_>, ty: &RustType) -> String {
        let elided = self.elide_trailing_default_args(scope_id, ty);
        elided.render(&|ident| self.is_ident_shadowed(scope_id, ident))
    }

    /// Computes the exact trailing Rust generic defaults declared on a struct-backed symbol
    /// (`Class`, `Interface`, `TypeAliasObject`), matching `format_decl_generics_with_defaults`.
    fn declared_struct_trailing_defaults(
        &self,
        owner_scope: Option<&str>,
        ts_name: &str,
        rust_name: &str,
        kept_indices: &[usize],
    ) -> Option<Vec<(String, Option<RustType>)>> {
        let ts_params = self.lookup_decl_type_params(owner_scope, ts_name)?;
        if kept_indices.is_empty() {
            return Some(Vec::new());
        }
        let (sanitized_names, param_renames) = sanitize_type_params_with_renames(ts_params);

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
        if default_start == kept_indices.len() {
            return None;
        }

        let kept_orig: BTreeSet<usize> = kept_indices.iter().copied().collect();
        let mut subst = param_renames;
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

        let def_scope = match owner_scope {
            Some(ns) => ScopeId::Namespace(ns),
            None => ScopeId::Root,
        };
        let mut prior_params = BTreeSet::new();
        let mut out = Vec::with_capacity(kept_indices.len());
        for (pos, &orig_idx) in kept_indices.iter().enumerate() {
            let name = sanitized_names.get(orig_idx)?.clone();
            let def_ty = if pos >= default_start {
                ts_params
                    .get(orig_idx)
                    .and_then(|tp| tp.default.as_ref())
                    .map(|raw_def| {
                        let resolved_def = if subst.is_empty() {
                            raw_def.clone()
                        } else {
                            substitute_type(raw_def, &subst)
                        };
                        let probe = self.map_type(
                            &resolved_def,
                            TypePos::GenericArg,
                            def_scope,
                            &prior_params,
                            None,
                            None,
                        );
                        if probe.is_invalid_generic_default() || probe.mentions_named(rust_name) {
                            RustType::js_value()
                        } else {
                            probe
                        }
                    })
            } else {
                None
            };
            prior_params.insert(name.clone());
            out.push((name, def_ty));
        }
        Some(out)
    }

    /// Elides trailing generic type arguments on struct-backed Rust types (`#[js_interface]` and
    /// opaque `js_bindings!` types) when they match the declaration's own Rust trailing defaults
    /// (e.g. `UseFormReturn<FieldValues, FieldValues>` → `UseFormReturn`,
    /// `UseQueryOptions<T, T, QueryKey>` → `UseQueryOptions<T>`).
    fn elide_trailing_default_args(&self, scope_id: ScopeId<'_>, ty: &RustType) -> RustType {
        match ty {
            RustType::Option(inner) => {
                RustType::Option(Box::new(self.elide_trailing_default_args(scope_id, inner)))
            }
            RustType::JsArray(inner) => {
                RustType::JsArray(Box::new(self.elide_trailing_default_args(scope_id, inner)))
            }
            RustType::TypedPromise(inner) => {
                RustType::TypedPromise(Box::new(self.elide_trailing_default_args(scope_id, inner)))
            }
            RustType::SliceRef(inner) => {
                RustType::SliceRef(Box::new(self.elide_trailing_default_args(scope_id, inner)))
            }
            RustType::JsFn { args, ret } => RustType::JsFn {
                args: args
                    .iter()
                    .map(|a| self.elide_trailing_default_args(scope_id, a))
                    .collect(),
                ret: Box::new(self.elide_trailing_default_args(scope_id, ret)),
            },
            RustType::Named { path, args } => {
                let mut keep_len = args.len();
                if !args.is_empty() {
                    if let Some((owner_scope, ts_name, sym)) =
                        self.lookup_symbol_by_rust_path_with_meta(scope_id, path)
                    {
                        if sym.shape.is_struct_backed()
                            && owner_scope.as_deref() == scope_id.as_option()
                        {
                            let kept = sym.shape.kept_param_indices();
                            if kept.len() == args.len() {
                                if let Some(defaults) = self.declared_struct_trailing_defaults(
                                    owner_scope.as_deref(),
                                    &ts_name,
                                    &sym.rust_name,
                                    kept,
                                ) {
                                    let mut subst = BTreeMap::new();
                                    for ((param_name, _), arg_ty) in
                                        defaults.iter().zip(args.iter())
                                    {
                                        subst.insert(param_name.clone(), arg_ty.clone());
                                    }
                                    while keep_len > 0 {
                                        if let Some(ref def_ty) = defaults[keep_len - 1].1 {
                                            let expected = def_ty.substitute_params(&subst);
                                            if args[keep_len - 1] == expected {
                                                keep_len -= 1;
                                                continue;
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                let elided_args = args[..keep_len]
                    .iter()
                    .map(|a| self.elide_trailing_default_args(scope_id, a))
                    .collect();
                RustType::Named {
                    path: path.clone(),
                    args: elided_args,
                }
            }
            other => other.clone(),
        }
    }

    pub(super) fn insert_symbol(
        &mut self,
        scope_id: ScopeId<'_>,
        name: String,
        entry: SymbolEntry,
    ) {
        match scope_id {
            ScopeId::Namespace(ns) => {
                self.ns_symbols.insert((ns.to_owned(), name), entry);
            }
            ScopeId::Root => {
                self.symbols.insert(name, entry);
            }
        }
    }

    pub(super) fn infer_banner_import_mode(&self) -> ImportMode {
        if let ImportMode::Module(spec) = self.options.import_mode() {
            return ImportMode::Module(spec);
        }
        let mods: BTreeSet<&str> = self
            .scopes
            .iter()
            .filter_map(|s| s.import_mode.module_specifier())
            .collect();
        if mods.len() == 1 {
            ImportMode::Module(
                mods.into_iter()
                    .next()
                    .expect("checked len == 1")
                    .to_owned(),
            )
        } else {
            ImportMode::Global
        }
    }

    pub(super) fn collect_scope_exported_rust_types(
        &self,
        scope: &MergedScope,
        scope_id: ScopeId<'_>,
        out: &mut BTreeSet<String>,
    ) {
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Class(cls) => {
                    if self.options.use_mires_react
                        && is_react_class_component(cls, &self.react_namespaces)
                    {
                        continue;
                    }
                    let rust = self
                        .lookup_symbol(scope_id, &cls.name)
                        .map(|s| s.rust_name.clone())
                        .unwrap_or_else(|| class_rust_ident(&cls.name));
                    out.insert(rust);
                }
                ScopedDecl::Interface(iface) => {
                    let rust = self
                        .lookup_symbol(scope_id, &iface.name)
                        .map(|s| s.rust_name.clone())
                        .unwrap_or_else(|| sanitize_type_ident(&iface.name));
                    out.insert(rust);
                }
                ScopedDecl::TypeAlias(alias) => {
                    let rust = self
                        .lookup_symbol(scope_id, &alias.name)
                        .map(|s| s.rust_name.clone())
                        .unwrap_or_else(|| sanitize_type_ident(&alias.name));
                    out.insert(rust);
                }
                ScopedDecl::Enum(e) => {
                    let rust = self
                        .lookup_symbol(scope_id, &e.name)
                        .map(|s| s.rust_name.clone())
                        .unwrap_or_else(|| sanitize_type_ident(&e.name));
                    out.insert(rust);
                }
                ScopedDecl::Namespace(ns) => {
                    if ns.scope.is_empty() {
                        continue;
                    }
                    let ns_key = scope_id.child_ns_key(&ns.name);
                    let rust_mod = self
                        .ns_mod_names
                        .get(&ns_key)
                        .cloned()
                        .unwrap_or_else(|| sanitize_snake_ident(&ns.name.replace('.', "_")));
                    out.insert(rust_mod);
                }
                ScopedDecl::Function(_) | ScopedDecl::Const(_) => {}
            }
        }
    }

    /// Records React component struct identifiers emitted by `extern_components!` as defined
    /// type-namespace names in `scope_id` (recursing into child namespaces) so components named
    /// `Option`, `String`, `JsArray`, etc. trigger fully-qualified prelude paths.
    fn register_scope_react_components(&mut self, scope: &MergedScope, scope_id: ScopeId<'_>) {
        if !self.options.use_mires_react {
            return;
        }
        let mut idents = BTreeSet::new();
        self.collect_scope_react_component_idents(scope, scope_id, &mut idents);
        for ident in idents {
            self.record_defined_type(scope_id, &ident);
        }
        for decl in &scope.decls {
            if let ScopedDecl::Namespace(ns) = decl {
                let ns_key = scope_id.child_ns_key(&ns.name);
                self.register_scope_react_components(&ns.scope, ScopeId::Namespace(&ns_key));
            }
        }
    }

    /// Collects Rust component struct identifiers that `extern_components!` will emit inside
    /// `scope` (from `const`, `function`, and React `class` declarations) so enclosing
    /// `use super::{...}` imports never collide with locally emitted component structs (E0255).
    pub(super) fn collect_scope_react_component_idents(
        &self,
        scope: &MergedScope,
        scope_id: ScopeId<'_>,
        out: &mut BTreeSet<String>,
    ) {
        if !self.options.use_mires_react {
            return;
        }
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Const(c) if !c.export.is_internal_only() => {
                    for comp in self.detect_const_components(c, scope_id) {
                        out.insert(comp.rust_base_name);
                    }
                }
                ScopedDecl::Function(f) => {
                    if let Some(comp) = self.detect_fn_component(f, scope_id) {
                        out.insert(comp.rust_base_name);
                    }
                }
                ScopedDecl::Class(cls) if !cls.export.is_internal_only() => {
                    if let Some(comp) = self.detect_class_component(cls, scope_id) {
                        out.insert(comp.rust_base_name);
                    }
                }
                _ => {}
            }
        }
    }
}

fn classify_alias_target(
    type_param_list: &[String],
    kept_indices: &[usize],
    mapped: &RustType,
) -> TypeAliasTarget {
    if matches!(mapped, RustType::Mires(MiresBuiltin::JsValue)) {
        TypeAliasTarget::JsValue
    } else if matches!(mapped, RustType::Mires(MiresBuiltin::JsObject)) {
        TypeAliasTarget::JsObject
    } else if mapped.is_js_array()
        || mapped.is_typed_promise()
        || mapped.is_option()
        || mapped.is_js_fn()
    {
        let params: Vec<(usize, String)> = kept_indices
            .iter()
            .filter_map(|&idx| type_param_list.get(idx).map(|name| (idx, name.clone())))
            .collect();
        TypeAliasTarget::InlineTemplate(InlineAliasTemplate {
            params,
            rhs: mapped.clone(),
        })
    } else {
        TypeAliasTarget::Other
    }
}

fn collect_default_export_names(scope: &MergedScope, out: &mut Vec<String>) {
    let mut push_unique = |name: &str| {
        if !out.iter().any(|existing| existing == name) {
            out.push(name.to_owned());
        }
    };
    for decl in &scope.decls {
        match decl {
            ScopedDecl::Function(f) if f.export.is_default() => push_unique(&f.name),
            ScopedDecl::Const(c) if c.export.is_default() => push_unique(&c.name),
            ScopedDecl::Class(c) if c.export.is_default() => push_unique(&c.name),
            ScopedDecl::Interface(i) if i.export.is_default() => push_unique(&i.name),
            ScopedDecl::TypeAlias(t) if t.export.is_default() => push_unique(&t.name),
            ScopedDecl::Enum(e) if e.export.is_default() => push_unique(&e.name),
            ScopedDecl::Namespace(ns) if ns.export.is_default() => push_unique(&ns.name),
            _ => {}
        }
    }
}

fn resolve_dotted_include_root(
    requested: &str,
    defined: &BTreeSet<String>,
    default_export_names: &[String],
) -> Option<(Vec<String>, String)> {
    for (dot_idx, _) in requested.rmatch_indices('.') {
        let prefix = &requested[..dot_idx];
        let suffix = &requested[dot_idx + 1..];
        if prefix.is_empty() || suffix.is_empty() {
            continue;
        }
        if prefix == "default" {
            let mut roots = Vec::new();
            if defined.contains("default") {
                roots.push("default".to_owned());
            }
            for def_name in default_export_names {
                if !roots.iter().any(|r| r == def_name) {
                    roots.push(def_name.clone());
                }
            }
            if !roots.is_empty() {
                return Some((roots, suffix.to_owned()));
            }
        } else if defined.contains(prefix) {
            return Some((vec![prefix.to_owned()], suffix.to_owned()));
        }
    }
    None
}
