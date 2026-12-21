//! Symbol indexing, alias cycle detection, and scope lookup for [`IndexedProgram`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ast::{
    DtsFile, TsImport, TsInterface, TsInterfaceMember, TsPrimitive, TsType, TsTypeAlias,
};
use crate::resolve::ResolvedDtsProgram;
use crate::{BindgenOptions, BindgenOutput, BindgenStats, ImportMode};

use super::deps::{collect_scope_dependencies, collect_type_deps};
use super::ident::{
    class_rust_ident, sanitize_snake_ident, sanitize_type_ident, sanitize_type_params_with_renames,
    strip_raw_prefix,
};
use super::react::is_react_class_component;
use super::render::{EmitContext, EmitSink};
use super::rust_type::{RustType, TypePos};
use super::scope::{
    filter_scope, partition_scopes, MergedScope, ScopeId, ScopedDecl, SymbolEntry, SymbolShape,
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

        // Apply transitive `--include` filtering when requested.
        let retained_names = if self.options.include.is_empty() {
            None
        } else {
            Some(self.compute_include_closure(&scopes))
        };

        let scopes: Vec<MergedScope> = scopes
            .into_iter()
            .map(|scope| filter_scope(scope, retained_names.as_ref()))
            .filter(|scope| !scope.is_empty())
            .collect();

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

    pub(super) fn compute_include_closure(&mut self, scopes: &[MergedScope]) -> BTreeSet<String> {
        let mut defined = BTreeSet::new();
        let mut deps: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for scope in scopes {
            collect_scope_dependencies(scope, &mut defined, &mut deps);
        }

        let mut retained = BTreeSet::new();
        let mut queue = VecDeque::new();
        for requested in &self.options.include {
            if !defined.contains(requested) {
                self.warnings.push(format!(
                    "--include target `{requested}` was not found in the input `.d.ts`"
                ));
            }
            if retained.insert(requested.clone()) {
                queue.push_back(requested.clone());
            }
        }

        while let Some(name) = queue.pop_front() {
            if let Some(referenced) = deps.get(&name) {
                for dep in referenced {
                    if defined.contains(dep) && retained.insert(dep.clone()) {
                        queue.push_back(dep.clone());
                    }
                }
            }
        }
        retained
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
                    if used_rust_names.contains(&rust_mod) || reserved_builders.contains(&rust_mod)
                    {
                        let base = strip_raw_prefix(&rust_mod).to_owned();
                        rust_mod = format!("{base}_ns");
                        let mut n = 2usize;
                        while used_rust_names.contains(&rust_mod)
                            || reserved_builders.contains(&rust_mod)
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
