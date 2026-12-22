//! Top-level module, interface, type alias, enum, const, and function Rust code emission.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ast::{
    ParamKind, TsConst, TsEnum, TsEnumValue, TsFunction, TsInterface, TsInterfaceMember, TsParam,
    TsPrimitive, TsType, TsTypeAlias, TsTypeParam, TsTypeRef,
};
use crate::{BindgenOutput, BindgenStats, ImportMode};

use super::ident::{
    allocate_unique_const_ident, allocate_unique_field_ident, allocate_unique_free_fn_ident,
    class_rust_ident, emit_doc_comment, escape_rust_str, format_extends_attr, format_f64_literal,
    format_generics, format_generics_with_defaults, is_js_name, is_reserved_rust_crate_mod,
    parse_ts_int, qualify_js_name, sanitize_param_ident, sanitize_snake_ident, sanitize_type_ident,
    sanitize_type_params_with_renames, snake_to_camel, strip_raw_prefix,
};
use super::index::{callable_interface_fn_type, IndexedProgram};
use super::react::{
    default_type_param_subst, is_react_class_component, DetectedReactComponent, PropsSpec,
};
use super::render_class::{ImplMemberCtx, IndexSignatureSpec, MemberReceiver};
use super::rust_type::{MiresBuiltin, RustPrimitive, RustType, TypePos};
use super::scope::{
    compound_path_matches, step_member_tails, MergedScope, ScopeId, ScopeMemberSelection,
    ScopedDecl, SymbolEntry, SymbolShape,
};
use super::ts_ops::{
    describe_literal_union, extract_object_interface_parts, string_literal_to_variant_ident,
    substitute_iface_member, substitute_param, substitute_type, substitute_type_ref,
};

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
    methods: &'a [&'a TsInterfaceMember],
    indexers: &'a [&'a TsInterfaceMember],
    scope_id: ScopeId<'a>,
    indent: usize,
}

struct FunctionEmitOut<'a> {
    bindings: &'a mut String,
    wrappers: &'a mut String,
    outer_indent: usize,
}

/// Emission-only mutable accumulator (warnings, `mires::Js*` imports, tuples, referenced types, degradations).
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
    sub_body: String,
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
        let mut body = String::new();
        let mut top_level_fns = BTreeSet::new();
        let mut top_level_types = BTreeSet::new();
        for scope in &self.program.scopes {
            self.program.collect_scope_exported_rust_types(
                scope,
                ScopeId::Root,
                &mut top_level_types,
            );
        }
        for (idx, scope) in self.program.scopes.iter().enumerate() {
            if idx > 0 && !body.ends_with("\n\n") {
                body.push('\n');
            }
            let root_selection = if self.program.include_filter.is_some() {
                ScopeMemberSelection::ReferencedOnly
            } else {
                ScopeMemberSelection::All
            };
            self.emit_scope(
                &mut body,
                scope,
                &ScopeRenderSpec {
                    scope_id: ScopeId::Root,
                    member_selection: &root_selection,
                    indent: 0,
                    scope_visible_types: &top_level_types,
                },
                &mut top_level_fns,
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

        let mut warnings = std::mem::take(&mut self.sink.warnings);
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
                ScopedDecl::Function(f) if self.program.detect_fn_component(f).is_some() => {
                    count += 1;
                }
                ScopedDecl::Class(cls) if self.program.detect_class_component(cls).is_some() => {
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

    fn emit_scope(
        &mut self,
        out: &mut String,
        scope: &MergedScope,
        spec: &ScopeRenderSpec<'_>,
        used_free_fns: &mut BTreeSet<String>,
    ) {
        let scope_id = spec.scope_id;
        let member_selection = spec.member_selection;
        let indent = spec.indent;
        let scope_visible_types = spec.scope_visible_types;
        let pad = " ".repeat(indent);
        let mut used_type_ns = self.collect_scope_type_ns(scope, scope_id);
        let type_pruning = match scope_id {
            ScopeId::Root => match &self.program.include_filter {
                None => TypePruning::EmitAll,
                Some(filter) => TypePruning::RetainReferenced {
                    explicit_include: filter.whole_roots.clone(),
                },
            },
            ScopeId::Namespace(_) => match member_selection {
                ScopeMemberSelection::All => TypePruning::EmitAll,
                ScopeMemberSelection::Filtered(tails) => TypePruning::RetainReferenced {
                    explicit_include: tails.iter().filter(|t| !t.contains('.')).cloned().collect(),
                },
                ScopeMemberSelection::ReferencedOnly => TypePruning::RetainReferenced {
                    explicit_include: BTreeSet::new(),
                },
            },
        };

        // 1. Emit `js_bindings! { ... }` and `mires_react::extern_components! { ... }` value items
        //    first when `--include` pruning is active so `self.sink.referenced_types` records the
        //    exact set of helper types actually referenced by emitted Rust code.
        let mut bindings_body = String::new();
        let mut fn_wrappers_body = String::new();
        let mut react_components_body = String::new();
        let mut pending_fn_components: Vec<DetectedReactComponent> = Vec::new();
        let mut emitted_value_type_idents = BTreeSet::new();
        let inner_scope_ctx = ScopeEmitCtx {
            scope_id,
            import_mode: &scope.import_mode,
            js_prefix: scope.js_prefix.as_deref(),
            indent: indent + 4,
        };

        self.warn_unflagged_react_components(scope, scope_id);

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
                                if self.emit_react_component(
                                    &mut react_components_body,
                                    &comp,
                                    inner_scope_ctx,
                                    &mut used_type_ns,
                                ) {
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
                        self.stats.constants += 1;
                    }
                }
                ScopedDecl::Function(f) => {
                    if self.program.options.use_mires_react {
                        if let Some(comp) = self.program.detect_fn_component(f) {
                            push_merged_fn_component(&mut pending_fn_components, comp);
                            continue;
                        }
                    }
                    let mut fn_out = FunctionEmitOut {
                        bindings: &mut bindings_body,
                        wrappers: &mut fn_wrappers_body,
                        outer_indent: indent,
                    };
                    if self.emit_function(&mut fn_out, f, inner_scope_ctx, used_free_fns) {
                        self.stats.functions += 1;
                    }
                }
                ScopedDecl::Class(cls) => {
                    if self.program.options.use_mires_react {
                        if let Some(comp) = self.program.detect_class_component(cls) {
                            if self.emit_react_component(
                                &mut react_components_body,
                                &comp,
                                inner_scope_ctx,
                                &mut used_type_ns,
                            ) {
                                self.stats.components += 1;
                            }
                            continue;
                        }
                    }
                    self.emit_class(&mut bindings_body, cls, inner_scope_ctx);
                    if let Some(sym) = self.program.lookup_symbol(scope_id, &cls.name) {
                        emitted_value_type_idents.insert(sym.rust_name.clone());
                    }
                    self.stats.classes += 1;
                }
                ScopedDecl::Interface(_)
                | ScopedDecl::TypeAlias(_)
                | ScopedDecl::Enum(_)
                | ScopedDecl::Namespace(_) => {}
            }
        }

        for comp in pending_fn_components {
            if self.emit_react_component(
                &mut react_components_body,
                &comp,
                inner_scope_ctx,
                &mut used_type_ns,
            ) {
                self.stats.components += 1;
            }
        }

        let prepared_namespaces = self.prepare_nested_namespaces(
            scope,
            scope_id,
            member_selection,
            indent,
            scope_visible_types,
            &mut emitted_value_type_idents,
        );

        // 3. Emit `#[js_interface]` structs, type aliases, and enums (outside `js_bindings!`),
        //    pruning unreferenced helper types when `--include` filtering is active.
        let mut emitted_type_idents = emitted_value_type_idents;
        let rendered_types = self.emit_scope_type_decls(
            scope,
            scope_id,
            indent,
            &type_pruning,
            &mut used_type_ns,
            &mut emitted_type_idents,
        );

        let mut iface_impl_blocks: Vec<String> = Vec::new();
        for (piece, extra_impl) in rendered_types.into_values() {
            if !piece.is_empty() {
                if !out.is_empty() && !out.ends_with("\n\n") {
                    out.push('\n');
                }
                out.push_str(piece.trim_start_matches('\n'));
            }
            if let Some(impl_block) = extra_impl {
                iface_impl_blocks.push(impl_block);
            }
        }

        for impl_block in iface_impl_blocks {
            if !bindings_body.is_empty() && !bindings_body.ends_with("\n\n") {
                bindings_body.push('\n');
            }
            bindings_body.push_str(&impl_block);
        }

        if !bindings_body.is_empty() {
            if !out.is_empty() && !out.ends_with("\n\n") {
                out.push('\n');
            }
            let _ = writeln!(out, "{pad}js_bindings! {{");
            if let ImportMode::Module(spec) = &scope.import_mode {
                let escaped = escape_rust_str(spec);
                let _ = writeln!(out, "{pad}    module = \"{escaped}\";\n");
            }
            out.push_str(&bindings_body);
            let _ = writeln!(out, "{pad}}}\n");
        }

        if !fn_wrappers_body.is_empty() {
            if !out.is_empty() && !out.ends_with("\n\n") {
                out.push('\n');
            }
            out.push_str(&fn_wrappers_body);
        }

        if !react_components_body.is_empty() {
            if !out.is_empty() && !out.ends_with("\n\n") {
                out.push('\n');
            }
            let _ = writeln!(out, "{pad}mires_react::extern_components! {{");
            if let ImportMode::Module(spec) = &scope.import_mode {
                let escaped = escape_rust_str(spec);
                let _ = writeln!(out, "{pad}    module = \"{escaped}\";\n");
            }
            out.push_str(&react_components_body);
            let _ = writeln!(out, "{pad}}}\n");
        }

        for ns in prepared_namespaces {
            if !out.is_empty() && !out.ends_with("\n\n") {
                out.push('\n');
            }
            let mut imported: Vec<String> = match type_pruning {
                TypePruning::RetainReferenced { .. } => ns
                    .imported_candidates
                    .into_iter()
                    .filter(|name| emitted_type_idents.contains(name))
                    .collect(),
                TypePruning::EmitAll => ns.imported_candidates,
            };
            for arity in &ns.sub_tuple_arities {
                let name = format!("JsTuple{arity}");
                if !imported.contains(&name) {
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
            out.push_str(&ns.sub_body);
            let _ = writeln!(out, "{pad}}}\n");
        }
    }

    fn emit_scope_type_decls(
        &mut self,
        scope: &MergedScope,
        scope_id: ScopeId<'_>,
        indent: usize,
        pruning: &TypePruning,
        used_type_ns: &mut BTreeSet<String>,
        emitted_type_idents: &mut BTreeSet<String>,
    ) -> BTreeMap<usize, (String, Option<String>)> {
        let scope_key = scope_id.to_owned_key();
        let mut rendered_types: BTreeMap<usize, (String, Option<String>)> = BTreeMap::new();
        loop {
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
                let mut piece = String::new();
                let extra_impl = match decl {
                    ScopedDecl::Interface(iface) => {
                        let res = self.emit_interface(&mut piece, iface, scope_id, indent);
                        if callable_interface_fn_type(iface).is_some() {
                            self.stats.type_aliases += 1;
                        } else {
                            self.stats.interfaces += 1;
                        }
                        res
                    }
                    ScopedDecl::TypeAlias(alias) => {
                        let is_string_enum = self
                            .program
                            .lookup_symbol(scope_id, &alias.name)
                            .is_some_and(|s| s.shape.string_union_nullable().is_some());
                        let res = self.emit_type_alias(&mut piece, alias, scope_id, indent);
                        if is_string_enum {
                            self.stats.enums += 1;
                        } else {
                            self.stats.type_aliases += 1;
                        }
                        res
                    }
                    ScopedDecl::Enum(ts_enum) => {
                        self.emit_enum(&mut piece, ts_enum, scope_id, indent, used_type_ns);
                        self.stats.enums += 1;
                        None
                    }
                    _ => continue,
                };
                if let Some(sym) = self.program.lookup_symbol(scope_id, type_name) {
                    emitted_type_idents.insert(sym.rust_name.clone());
                }
                rendered_types.insert(idx, (piece, extra_impl));
                progress = true;
            }
            if matches!(pruning, TypePruning::EmitAll) || !progress {
                break;
            }
        }
        rendered_types
    }

    fn prepare_nested_namespaces(
        &mut self,
        scope: &MergedScope,
        scope_id: ScopeId<'_>,
        parent_selection: &ScopeMemberSelection<'_>,
        indent: usize,
        scope_visible_types: &BTreeSet<String>,
        emitted_value_type_idents: &mut BTreeSet<String>,
    ) -> Vec<PreparedNamespace> {
        let mut prepared_namespaces: Vec<PreparedNamespace> = Vec::new();
        for decl in &scope.decls {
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

                let child_scope_id = ScopeId::Namespace(&ns.name);
                let mut child_own_types = BTreeSet::new();
                self.program.collect_scope_exported_rust_types(
                    &ns.scope,
                    child_scope_id,
                    &mut child_own_types,
                );

                let imported_candidates: Vec<String> = scope_visible_types
                    .iter()
                    .filter(|name| {
                        name.as_str() != rust_mod.as_str() && !child_own_types.contains(*name)
                    })
                    .cloned()
                    .collect();

                let mut child_visible = child_own_types;
                child_visible.extend(imported_candidates.iter().cloned());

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

                let mut sub_body = String::new();
                let prev_imports = std::mem::take(&mut self.sink.used_mires_imports);
                let prev_tuples = std::mem::take(&mut self.sink.used_tuple_arities);
                let mut ns_fns = BTreeSet::new();
                self.emit_scope(
                    &mut sub_body,
                    &ns.scope,
                    &ScopeRenderSpec {
                        scope_id: child_scope_id,
                        member_selection: &child_selection,
                        indent: indent + 4,
                        scope_visible_types: &child_visible,
                    },
                    &mut ns_fns,
                );
                let sub_mires_imports =
                    std::mem::replace(&mut self.sink.used_mires_imports, prev_imports);
                let sub_tuple_arities =
                    std::mem::replace(&mut self.sink.used_tuple_arities, prev_tuples);
                self.sink
                    .used_mires_imports
                    .extend(sub_mires_imports.iter().copied());
                self.sink
                    .used_tuple_arities
                    .extend(sub_tuple_arities.iter().copied());

                if !sub_body.trim().is_empty() {
                    emitted_value_type_idents.insert(rust_mod.clone());
                    prepared_namespaces.push(PreparedNamespace {
                        doc: ns.doc.clone(),
                        rust_mod,
                        sub_mires_imports,
                        sub_tuple_arities,
                        imported_candidates,
                        sub_body,
                    });
                }
            }
        }
        prepared_namespaces
    }

    pub(super) fn emit_interface(
        &mut self,
        out: &mut String,
        iface: &TsInterface,
        scope_id: ScopeId<'_>,
        indent: usize,
    ) -> Option<String> {
        if let Some(fn_ty) = callable_interface_fn_type(iface) {
            let synthetic = TsTypeAlias {
                doc: iface.doc.clone(),
                name: iface.name.clone(),
                export: iface.export.clone(),
                type_params: iface.type_params.clone(),
                ty: fn_ty,
            };
            return self.emit_type_alias(out, &synthetic, scope_id, indent);
        }

        let pad = " ".repeat(indent);
        let struct_name = self
            .program
            .lookup_symbol(scope_id, &iface.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| sanitize_type_ident(&iface.name));
        let (type_param_list, param_renames) =
            sanitize_type_params_with_renames(&iface.type_params);
        let type_param_set: BTreeSet<String> = type_param_list.iter().cloned().collect();
        let all_indices: Vec<usize> = (0..type_param_list.len()).collect();
        let decl_generics = self.format_decl_generics_with_defaults(
            &iface.type_params,
            &type_param_list,
            &param_renames,
            &all_indices,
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

        // Split interface members into struct fields vs attached `js_bindings!` impl methods/indexers.
        let mut fields: Vec<PreparedField> = Vec::new();
        let mut methods: Vec<&TsInterfaceMember> = Vec::new();
        let mut indexers: Vec<&TsInterfaceMember> = Vec::new();
        let mut seen_js_keys = BTreeSet::new();
        let mut used_field_idents: BTreeSet<String> = [
            "as_value",
            "as_object",
            "from_value_unchecked",
            "builder",
            "new",
            "build",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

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
                    });
                }
                TsInterfaceMember::Method {
                    optional: false, ..
                } => {
                    methods.push(member);
                }
                TsInterfaceMember::IndexSignature { .. } => {
                    indexers.push(member);
                }
                TsInterfaceMember::CallSignature { .. }
                | TsInterfaceMember::ConstructSignature { .. } => {}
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

        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        emit_doc_comment(out, iface.doc.as_deref(), indent);
        if attr_args.is_empty() {
            let _ = writeln!(out, "{pad}#[js_interface]");
        } else {
            let _ = writeln!(out, "{pad}#[js_interface({})]", attr_args.join(", "));
        }
        if fields.is_empty() {
            let _ = writeln!(out, "{pad}pub struct {struct_name}{decl_generics} {{}}\n");
        } else {
            let _ = writeln!(out, "{pad}pub struct {struct_name}{decl_generics} {{");
            // Track names taken by fields and required methods to avoid `set_<field>` collisions.
            let mut method_names: BTreeSet<String> = fields
                .iter()
                .map(|f| strip_raw_prefix(&f.rust_ident).to_owned())
                .collect();
            for m in &methods {
                if let TsInterfaceMember::Method { name, .. } = m {
                    method_names.insert(strip_raw_prefix(&sanitize_snake_ident(name)).to_owned());
                }
            }

            for field in &fields {
                emit_doc_comment(out, field.doc.as_deref(), indent + 4);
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
                let setter_name = format!("set_{raw}");
                if !field.readonly && !method_names.contains(&setter_name) {
                    field_attrs.push("mutable".to_owned());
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
        })
    }

    fn emit_interface_impl_block(&mut self, spec: &InterfaceImplSpec<'_>) -> Option<String> {
        // Emit attached `js_bindings! { impl ... }` block if the interface has required methods
        // or index signatures.
        if spec.methods.is_empty() && spec.indexers.is_empty() {
            return None;
        }
        let mut used_impl_methods: BTreeSet<String> =
            ["as_value", "as_object", "from_value_unchecked", "builder"]
                .into_iter()
                .map(str::to_owned)
                .collect();
        for f in spec.fields {
            let raw = strip_raw_prefix(&f.rust_ident);
            used_impl_methods.insert(f.rust_ident.clone());
            used_impl_methods.insert(format!("set_{raw}"));
        }

        let mut impl_methods_buf = String::new();
        let impl_indent = spec.indent + 4;
        let member_owner = ImplMemberCtx {
            scope_id: spec.scope_id,
            type_params: spec.type_param_set,
            self_name: spec.struct_name,
            indent: impl_indent + 4,
        };
        for m in spec.methods {
            if let TsInterfaceMember::Method {
                doc,
                name,
                type_params,
                params,
                return_type,
                ..
            } = m
            {
                self.emit_class_method(
                    &mut impl_methods_buf,
                    &MethodEmitSpec {
                        doc: doc.as_deref(),
                        js_name: name,
                        method_type_params: type_params,
                        params,
                        return_type: return_type.as_ref(),
                        receiver: MemberReceiver::Instance,
                        owner_type_params: spec.type_param_list,
                        owner_name: spec.struct_name,
                        scope_id: spec.scope_id,
                        indent: member_owner.indent,
                    },
                    &mut used_impl_methods,
                );
            }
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
            return None;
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
        Some(block)
    }

    pub(super) fn emit_type_alias(
        &mut self,
        out: &mut String,
        alias: &TsTypeAlias,
        scope_id: ScopeId<'_>,
        indent: usize,
    ) -> Option<String> {
        let pad = " ".repeat(indent);

        // 1. Local utility, mapped, union-of-objects, and non-extendable intersection expansion
        //    (`Partial<I>`, `Required<I>`, `Readonly<I>`, `Pick<I, K>`, `Omit<I, K>`,
        //    `OmitKeyof<Base<T>, 'x'> & { extra: bool }`, `SuccessResult<T> | ErrorResult<E>`).
        if let Some(synthetic) = self.program.expand_utility_alias(alias, scope_id) {
            return self.emit_interface(out, &synthetic, scope_id, indent);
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
            return self.emit_interface(out, &synthetic, scope_id, indent);
        }

        let rust_name = self
            .program
            .lookup_symbol(scope_id, &alias.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| sanitize_type_ident(&alias.name));

        // 3. Named string-literal union enum (`export type ChartType = 'line' | 'bar' | 'pie';`
        //    or `type Mode = (typeof Mode)[keyof typeof Mode];`).
        if alias.type_params.is_empty() {
            if let Some(su) = self
                .program
                .extract_resolved_string_literal_union(&alias.ty, scope_id)
            {
                self.emit_string_union_enum(out, alias, &rust_name, &su.literals, scope_id, indent);
                return None;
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

        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        emit_doc_comment(out, alias.doc.as_deref(), indent);
        if let Some(extra_doc) = union_doc {
            let _ = writeln!(out, "{pad}/// {extra_doc}");
        }
        let rhs_rendered = self.program.render_type(scope_id, &rhs);
        let _ = writeln!(
            out,
            "{pad}pub type {rust_name}{generics_decl} = {rhs_rendered};\n"
        );
        None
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
    ) {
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
            return;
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
        let ret_rendered = self.program.render_type(scope.scope_id, &ret_ty);
        let rust_fn = allocate_unique_free_fn_ident(&c.name, used_fns);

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
            let setter_fn = allocate_unique_free_fn_ident(&format!("set_{}", c.name), used_fns);
            let param_ty = self.program.map_type(
                &c.ty,
                TypePos::Param,
                scope.scope_id,
                &empty_params,
                None,
                Some(&mut self.sink),
            );
            let param_rendered = self.program.render_type(scope.scope_id, &param_ty);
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

    /// Substitutes defaulted function/method generic parameters that cannot be inferred from any
    /// required parameter or return type (e.g. phantom/optional-only defaults like `TRouter = ...`),
    /// returning the remaining candidate generic names and the rewritten params/return type.
    #[expect(
        clippy::too_many_arguments,
        reason = "shared helper for free functions and class/interface methods with distinct owner scopes"
    )]
    pub(super) fn substitute_non_inferred_fn_defaults(
        &self,
        ts_params: &[TsTypeParam],
        sanitized_names: &[String],
        initial_renames: &BTreeMap<String, TsType>,
        owner_type_params: &BTreeSet<String>,
        params: &[TsParam],
        return_type: Option<&TsType>,
        scope_id: ScopeId<'_>,
        self_name: Option<&str>,
    ) -> (Vec<String>, Vec<TsParam>, Option<TsType>) {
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
            return (sanitized_names.to_vec(), renamed_params, renamed_ret);
        }

        let mut probe_tps = owner_type_params.clone();
        probe_tps.extend(sanitized_names.iter().cloned());

        let mut inferred_tys: Vec<RustType> = Vec::new();
        for (idx, param) in renamed_params.iter().enumerate() {
            if param.kind.is_optional() {
                continue;
            }
            let is_last_rest = idx + 1 == renamed_params.len() && param.kind == ParamKind::Rest;
            let ty = if is_last_rest {
                let inner = match super::ts_ops::unwrap_parens(&param.ty) {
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
                    Some(elem) => self.program.map_type(
                        elem,
                        TypePos::GenericArg,
                        scope_id,
                        &probe_tps,
                        self_name,
                        None,
                    ),
                    None => RustType::js_value(),
                }
            } else {
                self.program.map_type(
                    &param.ty,
                    TypePos::Param,
                    scope_id,
                    &probe_tps,
                    self_name,
                    None,
                )
            };
            inferred_tys.push(ty);
        }
        if let Some(ret) = &renamed_ret {
            let mapped_ret =
                self.program
                    .map_type(ret, TypePos::Return, scope_id, &probe_tps, self_name, None);
            if !mapped_ret.is_unit() {
                inferred_tys.push(mapped_ret);
            }
        }

        let mut kept_names = Vec::with_capacity(sanitized_names.len());
        let mut default_subst: BTreeMap<String, TsType> = BTreeMap::new();
        for (tp, sanitized) in ts_params.iter().zip(sanitized_names.iter()) {
            let referenced_for_inference = inferred_tys.iter().any(|t| t.mentions_param(sanitized));
            if let Some(def) = &tp.default {
                if !referenced_for_inference {
                    let mut combined = initial_renames.clone();
                    combined.extend(default_subst.iter().map(|(k, v)| (k.clone(), v.clone())));
                    let resolved = if combined.is_empty() {
                        def.clone()
                    } else {
                        substitute_type(def, &combined)
                    };
                    default_subst.insert(sanitized.clone(), resolved);
                    continue;
                }
            }
            kept_names.push(sanitized.clone());
        }

        if default_subst.is_empty() {
            return (kept_names, renamed_params, renamed_ret);
        }
        let final_params = renamed_params
            .iter()
            .map(|p| substitute_param(p, &default_subst))
            .collect();
        let final_ret = renamed_ret
            .as_ref()
            .map(|r| substitute_type(r, &default_subst));
        (kept_names, final_params, final_ret)
    }

    fn emit_function(
        &mut self,
        out: &mut FunctionEmitOut<'_>,
        f: &TsFunction,
        scope: ScopeEmitCtx<'_>,
        used_fns: &mut BTreeSet<String>,
    ) -> bool {
        let js_target = f.export.js_name(&f.name);
        let js_path = qualify_js_name(scope.js_prefix, js_target);
        if !is_js_name(&js_path) {
            self.sink.warnings.push(format!(
                "skipped function `{js_path}`: not a valid JS identifier path"
            ));
            return false;
        }
        let pad = " ".repeat(scope.indent);
        let (all_type_param_list, param_renames) =
            sanitize_type_params_with_renames(&f.type_params);
        let empty_owner = BTreeSet::new();
        let (candidate_tps, renamed_params, renamed_ret) = self
            .substitute_non_inferred_fn_defaults(
                &f.type_params,
                &all_type_param_list,
                &param_renames,
                &empty_owner,
                &f.params,
                f.return_type.as_ref(),
                scope.scope_id,
                None,
            );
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
        let has_enum_param = enum_params.iter().any(Option::is_some);

        let (prepared_params, is_variadic) =
            self.prepare_fn_params(&renamed_params, scope.scope_id, &type_param_set, None);
        let ret_ty =
            self.map_return_type(renamed_ret.as_ref(), scope.scope_id, &type_param_set, None);

        // Prune any generic type parameter that does not appear in any emitted Rust param or
        // return type (e.g. erased `Record<string, T>` or phantom `TRouter` generics).
        let kept_tps: Vec<String> = candidate_tps
            .into_iter()
            .filter(|tp| {
                prepared_params.iter().any(|(_, ty)| ty.mentions_param(tp))
                    || ret_ty.as_ref().is_some_and(|r| r.mentions_param(tp))
            })
            .collect();
        let generics_decl = format_generics(&kept_tps);
        let params_str = self.render_prepared_params(scope.scope_id, &prepared_params);
        let nullable = ret_ty
            .as_ref()
            .is_some_and(|r| self.program.is_nullable_return(scope.scope_id, r));

        let rust_fn = allocate_unique_free_fn_ident(&f.name, used_fns);
        let mut attr_parts = Vec::new();
        if nullable {
            attr_parts.push("nullable".to_owned());
        }
        if is_variadic {
            attr_parts.push("variadic".to_owned());
        }
        attr_parts.push(format!("call = \"{}\"", escape_rust_str(&js_path)));

        if !has_enum_param {
            emit_doc_comment(out.bindings, f.doc.as_deref(), scope.indent);
            let _ = writeln!(out.bindings, "{pad}#[js({})]", attr_parts.join(", "));
            match ret_ty {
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
            return true;
        }

        // Emit a private raw `js_bindings!` marker taking `&str` and a public `#[inline]` typed
        // wrapper accepting the generated string-literal union enum directly via `.as_str()`.
        let raw_fn = format!("__mires_raw_{}", strip_raw_prefix(&rust_fn));
        let _ = writeln!(out.bindings, "{pad}#[js({})]", attr_parts.join(", "));
        let ret_suffix = match &ret_ty {
            Some(ret) => format!(" -> {}", self.program.render_type(scope.scope_id, ret)),
            None => String::new(),
        };
        let _ = writeln!(
            out.bindings,
            "{pad}fn {raw_fn}{generics_decl}({params_str}){ret_suffix};\n"
        );

        let kept_tp_set: BTreeSet<String> = kept_tps.iter().cloned().collect();
        self.emit_enum_param_fn_wrapper(
            out,
            &EnumParamWrapperSpec {
                doc: f.doc.as_deref(),
                rust_fn: &rust_fn,
                raw_fn: &raw_fn,
                generics_decl: &generics_decl,
                has_generics: !kept_tps.is_empty(),
                ret_suffix: &ret_suffix,
                renamed_params: &renamed_params,
                enum_params: &enum_params,
                type_param_set: &kept_tp_set,
                scope_id: scope.scope_id,
            },
        );
        true
    }

    fn emit_enum_param_fn_wrapper(
        &mut self,
        out: &mut FunctionEmitOut<'_>,
        spec: &EnumParamWrapperSpec<'_>,
    ) {
        let mut wrapper_params = Vec::with_capacity(spec.renamed_params.len());
        let mut call_args = Vec::with_capacity(spec.renamed_params.len());
        let mut used_names = BTreeSet::new();
        for (idx, param) in spec.renamed_params.iter().enumerate() {
            let mut arg_ident = sanitize_param_ident(&param.name, idx);
            let base = strip_raw_prefix(&arg_ident).to_owned();
            let mut n = 2usize;
            while !used_names.insert(arg_ident.clone()) {
                arg_ident = format!("{base}_{n}");
                n += 1;
            }
            if let Some((enum_path, is_opt)) = &spec.enum_params[idx] {
                if *is_opt {
                    let opt_prefix = if self.program.is_ident_shadowed(spec.scope_id, "Option") {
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
            } else {
                let is_last = idx + 1 == spec.renamed_params.len();
                let rust_ty = match param.kind {
                    ParamKind::Rest if is_last => self.map_rest_param_type(
                        &param.ty,
                        spec.scope_id,
                        spec.type_param_set,
                        None,
                    ),
                    ParamKind::Optional => self
                        .program
                        .map_type(
                            &param.ty,
                            TypePos::Param,
                            spec.scope_id,
                            spec.type_param_set,
                            None,
                            None,
                        )
                        .option_wrap(),
                    ParamKind::Required | ParamKind::Rest => self.program.map_type(
                        &param.ty,
                        TypePos::Param,
                        spec.scope_id,
                        spec.type_param_set,
                        None,
                        None,
                    ),
                };
                let ty_rendered = self.program.render_type(spec.scope_id, &rust_ty);
                wrapper_params.push(format!("{arg_ident}: {ty_rendered}"));
                call_args.push(arg_ident);
            }
        }

        let outer_pad = " ".repeat(out.outer_indent);
        let turbofish = if spec.has_generics {
            format!("::{}", spec.generics_decl)
        } else {
            String::new()
        };
        emit_doc_comment(out.wrappers, spec.doc, out.outer_indent);
        let _ = writeln!(out.wrappers, "{outer_pad}#[inline]");
        let _ = writeln!(
            out.wrappers,
            "{outer_pad}pub fn {}{}({}){} {{",
            spec.rust_fn,
            spec.generics_decl,
            wrapper_params.join(", "),
            spec.ret_suffix
        );
        let _ = writeln!(
            out.wrappers,
            "{outer_pad}    {}{turbofish}({})",
            spec.raw_fn,
            call_args.join(", ")
        );
        let _ = writeln!(out.wrappers, "{outer_pad}}}\n");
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
}

pub(super) enum EnumConstVal {
    Str(String),
    Num(String),
    Opaque(String),
}

struct EnumParamWrapperSpec<'a> {
    doc: Option<&'a str>,
    rust_fn: &'a str,
    raw_fn: &'a str,
    generics_decl: &'a str,
    has_generics: bool,
    ret_suffix: &'a str,
    renamed_params: &'a [TsParam],
    enum_params: &'a [Option<(String, bool)>],
    type_param_set: &'a BTreeSet<String>,
    scope_id: ScopeId<'a>,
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
    pending: &mut Vec<DetectedReactComponent>,
    mut comp: DetectedReactComponent,
) {
    if let Some(existing) = pending.iter_mut().find(|c| c.export == comp.export) {
        if existing.doc.is_none() && comp.doc.is_some() {
            existing.doc = comp.doc;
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
        pending.push(comp);
    }
}
