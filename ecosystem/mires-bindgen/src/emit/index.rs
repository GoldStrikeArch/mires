//! Symbol indexing, alias cycle detection, and scope lookup for [`IndexedProgram`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ast::{
    DtsFile, TsImport, TsInterface, TsInterfaceMember, TsPrimitive, TsType, TsTypeAlias,
};
use crate::resolve::ResolvedDtsProgram;
use crate::{BindgenOptions, BindgenOutput, BindgenStats, ImportMode};

use super::deps::{collect_scope_dependencies, collect_type_deps};
use super::ident::{
    class_rust_ident, is_reserved_rust_crate_mod, sanitize_snake_ident, sanitize_type_ident,
    sanitize_type_params_with_renames, strip_raw_prefix,
};
use super::react::is_react_class_component;
use super::render::{EmitContext, EmitSink};
use super::rust_type::{RustType, TypePos};
use super::scope::{
    compound_path_matches, filter_scope, partition_scopes, IncludeFilter, MergedScope, ScopeId,
    ScopedDecl, SymbolEntry, SymbolShape,
};
use super::ts_ops::{is_object_interface_alias, substitute_type};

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
    pub(super) symbols: BTreeMap<String, SymbolEntry>,
    /// Namespace-qualified symbol table: `(ns_name, item_name) -> SymbolEntry`.
    pub(super) ns_symbols: BTreeMap<(String, String), SymbolEntry>,
    /// Rust module identifier for each TypeScript namespace (kept separate from `symbols` so
    /// declaration-merged `class Foo` + `namespace Foo` never overwrite the namespace's mod name).
    pub(super) ns_mod_names: BTreeMap<String, String>,
    /// Local interface definitions for utility type expansion (`Partial`, `Pick`, `Omit`, etc.).
    pub(super) local_interfaces: BTreeMap<String, TsInterface>,
    /// Namespace-local interface definitions.
    pub(super) ns_interfaces: BTreeMap<(String, String), TsInterface>,
    /// Local type alias definitions for utility type & string-key resolution.
    pub(super) local_aliases: BTreeMap<String, TsTypeAlias>,
    /// Namespace-local type alias definitions.
    pub(super) ns_aliases: BTreeMap<(String, String), TsTypeAlias>,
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

/// If `iface` is a pure callable interface (no `extends`, no fields/methods/indexers/constructors,
/// at least one call signature), returns a synthetic `TsType::Function` for its primary signature
/// so it lowers to a callable `JsFn<...>` type alias instead of an empty `#[js_interface]`.
pub(super) fn callable_interface_fn_type(iface: &TsInterface) -> Option<TsType> {
    if !iface.extends.is_empty() || iface.members.is_empty() {
        return None;
    }
    let mut call_sigs = Vec::new();
    for m in &iface.members {
        match m {
            TsInterfaceMember::CallSignature {
                type_params,
                params,
                return_type,
            } => call_sigs.push((type_params, params, return_type)),
            _ => return None,
        }
    }
    if call_sigs.is_empty() {
        return None;
    }
    let &(type_params, params, return_type) = call_sigs
        .iter()
        .find(|(_, p, _)| p.len() <= 4 && !p.iter().any(|arg| arg.kind.is_rest()))
        .unwrap_or(&call_sigs[0]);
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
            warnings: file.warnings.clone(),
            symbols: BTreeMap::new(),
            ns_symbols: BTreeMap::new(),
            ns_mod_names: BTreeMap::new(),
            local_interfaces: BTreeMap::new(),
            ns_interfaces: BTreeMap::new(),
            local_aliases: BTreeMap::new(),
            ns_aliases: BTreeMap::new(),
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
                warnings: self.warnings.clone(),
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
        let scopes = partition_scopes(file, &self.options);

        // Index full scope type definitions BEFORE `--include` filtering so React prop flattening
        // and utility type evaluation always see supporting interfaces/aliases even when pruned.
        for scope in &scopes {
            self.index_scope_definitions(scope, ScopeId::Root);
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
        // Rust/mires prelude identifiers.
        for scope in &scopes {
            self.register_scope_symbols(scope, ScopeId::Root);
        }

        // Pass 3: detect cyclic `pub type` aliases so Rust never hits E0391.
        for scope in &scopes {
            self.detect_cyclic_aliases(scope, ScopeId::Root);
        }

        // Pass 4: iteratively prune unused generic params on plain `pub type` aliases (prevents
        // Rust E0091) and compute inline/nullable metadata for `#[js_interface]` / `js_bindings!`.
        for _ in 0..8 {
            let mut changed = false;
            for scope in &scopes {
                if self.refine_type_alias_symbols(scope, ScopeId::Root) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        self.scopes = scopes;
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
        self.warnings.push(format!(
            "--include target `{requested}` was not found in the input `.d.ts`"
        ));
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
                    self.index_scope_definitions(&ns.scope, ScopeId::Namespace(&ns.name));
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
                ScopedDecl::Function(_) | ScopedDecl::Class(_) | ScopedDecl::Enum(_) => {}
            }
        }
    }

    pub(super) fn register_scope_symbols(&mut self, scope: &MergedScope, scope_id: ScopeId<'_>) {
        // Pre-collect `#[js_interface]` builder names (`{Name}Builder`) so no class/interface/alias
        // collides with a macro-synthesized builder struct in the same module.
        let mut reserved_builders: BTreeSet<String> = BTreeSet::new();
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Interface(iface) if callable_interface_fn_type(iface).is_none() => {
                    let name = sanitize_type_ident(&iface.name);
                    reserved_builders.insert(format!("{name}Builder"));
                }
                ScopedDecl::TypeAlias(alias)
                    if is_object_interface_alias(&alias.ty)
                        || self.expand_utility_alias(alias, scope_id).is_some() =>
                {
                    let name = sanitize_type_ident(&alias.name);
                    reserved_builders.insert(format!("{name}Builder"));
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
                            param_arity: cls.type_params.len(),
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
                            kept_param_indices: (0..iface.type_params.len()).collect(),
                            inline_for_field: None,
                            nullable: false,
                        }
                    } else {
                        SymbolShape::Interface {
                            param_arity: iface.type_params.len(),
                        }
                    };
                    let entry = SymbolEntry { rust_name, shape };
                    self.insert_symbol(scope_id, iface.name.clone(), entry);
                }
                ScopedDecl::TypeAlias(alias) => {
                    let is_obj = is_object_interface_alias(&alias.ty)
                        || self.expand_utility_alias(alias, scope_id).is_some();
                    let string_union = if !is_obj && alias.type_params.is_empty() {
                        self.extract_resolved_string_literal_union(&alias.ty, scope_id)
                    } else {
                        None
                    };
                    let rust_name =
                        alloc_rust_type(sanitize_type_ident(&alias.name), &mut used_rust_names);
                    self.record_defined_type(scope_id, &rust_name);
                    let arity = alias.type_params.len();
                    let shape = if is_obj {
                        SymbolShape::TypeAliasObject { param_arity: arity }
                    } else if let Some(su) = string_union {
                        SymbolShape::StringUnionEnum {
                            nullable: su.nullable,
                        }
                    } else {
                        SymbolShape::TypeAlias {
                            kept_param_indices: (0..arity).collect(),
                            inline_for_field: None,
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
                ScopedDecl::Namespace(ns) => {
                    let mut rust_mod = sanitize_snake_ident(&ns.name.replace('.', "_"));
                    if used_rust_names.contains(&rust_mod)
                        || reserved_builders.contains(&rust_mod)
                        || is_reserved_rust_crate_mod(&rust_mod)
                    {
                        let base = strip_raw_prefix(&rust_mod).to_owned();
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
                    self.ns_mod_names.insert(ns_key, rust_mod.clone());
                    // Only insert into `symbols` if no class/interface/type with the same TS name
                    // already exists (declaration merging like `class JSZip` + `namespace JSZip`).
                    if self.lookup_symbol(scope_id, &ns.name).is_none() {
                        let entry = SymbolEntry {
                            rust_name: rust_mod,
                            shape: SymbolShape::Namespace,
                        };
                        self.insert_symbol(scope_id, ns.name.clone(), entry);
                    }
                    self.register_scope_symbols(&ns.scope, ScopeId::Namespace(&ns.name));
                }
                ScopedDecl::Function(_) | ScopedDecl::Const(_) => {}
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

    pub(super) fn detect_cyclic_aliases(&mut self, scope: &MergedScope, scope_id: ScopeId<'_>) {
        // Build directed graph among plain `TypeAlias` definitions in this scope.
        let mut edges: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut alias_names: Vec<String> = Vec::new();

        for decl in &scope.decls {
            if let ScopedDecl::TypeAlias(alias) = decl {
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
                edges.insert(alias.name.clone(), refs);
            }
        }

        // Standard 3-color DFS to mark any alias participating in a cycle.
        let mut color: BTreeMap<String, u8> = BTreeMap::new();
        for start in &alias_names {
            let mut stack = Vec::new();
            self.dfs_alias_cycle(start, &edges, &mut color, &mut stack, scope_id);
        }

        for decl in &scope.decls {
            if let ScopedDecl::Namespace(ns) = decl {
                self.detect_cyclic_aliases(&ns.scope, ScopeId::Namespace(&ns.name));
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

    pub(super) fn refine_type_alias_symbols(
        &mut self,
        scope: &MergedScope,
        scope_id: ScopeId<'_>,
    ) -> bool {
        let mut changed = false;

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

                    let is_cyclic = self
                        .cyclic_aliases
                        .contains(&(scope_id.to_owned_key(), alias.name.clone()));

                    let (type_param_list, param_renames) =
                        sanitize_type_params_with_renames(&alias.type_params);
                    let type_param_set: BTreeSet<String> =
                        type_param_list.iter().cloned().collect();
                    let alias_ty = if param_renames.is_empty() {
                        alias.ty.clone()
                    } else {
                        substitute_type(&alias.ty, &param_renames)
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

                    let inline_for_field = if kept_indices.is_empty()
                        && (mapped.is_js_array() || mapped.is_typed_promise() || mapped.is_option())
                    {
                        Some(mapped.clone())
                    } else {
                        None
                    };
                    let is_nullable_alias = kept_indices.is_empty() && mapped.is_option();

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
                                inline_for_field: sym_inline,
                                nullable: sym_nullable,
                            },
                        ..
                    }) = sym_opt
                    {
                        if *kept_param_indices != kept_indices
                            || *sym_inline != inline_for_field
                            || *sym_nullable != is_nullable_alias
                        {
                            *kept_param_indices = kept_indices;
                            *sym_inline = inline_for_field;
                            *sym_nullable = is_nullable_alias;
                            changed = true;
                        }
                    }
                }
                ScopedDecl::Interface(iface) => {
                    let Some(fn_ty) = callable_interface_fn_type(iface) else {
                        continue;
                    };
                    let (type_param_list, param_renames) =
                        sanitize_type_params_with_renames(&iface.type_params);
                    let type_param_set: BTreeSet<String> =
                        type_param_list.iter().cloned().collect();
                    let alias_ty = if param_renames.is_empty() {
                        fn_ty
                    } else {
                        substitute_type(&fn_ty, &param_renames)
                    };
                    let mapped = self.map_type(
                        &alias_ty,
                        TypePos::Field,
                        scope_id,
                        &type_param_set,
                        None,
                        None,
                    );
                    let kept_indices: Vec<usize> = type_param_list
                        .iter()
                        .enumerate()
                        .filter(|(_, tp)| mapped.mentions_param(tp))
                        .map(|(idx, _)| idx)
                        .collect();
                    let sym_opt = match scope_id {
                        ScopeId::Namespace(ns) => self
                            .ns_symbols
                            .get_mut(&(ns.to_owned(), iface.name.clone())),
                        ScopeId::Root => self.symbols.get_mut(&iface.name),
                    };
                    if let Some(SymbolEntry {
                        shape:
                            SymbolShape::TypeAlias {
                                kept_param_indices, ..
                            },
                        ..
                    }) = sym_opt
                    {
                        if *kept_param_indices != kept_indices {
                            *kept_param_indices = kept_indices;
                            changed = true;
                        }
                    }
                }
                ScopedDecl::Namespace(ns) => {
                    if self.refine_type_alias_symbols(&ns.scope, ScopeId::Namespace(&ns.name)) {
                        changed = true;
                    }
                }
                ScopedDecl::Function(_)
                | ScopedDecl::Const(_)
                | ScopedDecl::Class(_)
                | ScopedDecl::Enum(_) => {}
            }
        }

        changed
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
        match scope_id {
            ScopeId::Namespace(ns) => self
                .ns_symbols
                .get(&(ns.to_owned(), name.to_owned()))
                .or_else(|| self.symbols.get(name)),
            ScopeId::Root => self.symbols.get(name),
        }
    }

    pub(super) fn is_ident_shadowed(&self, scope_id: ScopeId<'_>, ident: &str) -> bool {
        if self.defined_type_idents.contains(ident) {
            return true;
        }
        if let ScopeId::Namespace(ns) = scope_id {
            if self
                .ns_defined_type_idents
                .get(ns)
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
        ty.render(&|ident| self.is_ident_shadowed(scope_id, ident))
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
