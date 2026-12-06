//! Idiomatic `mires` Rust code generator targeting type-attached `js_bindings!` and `#[js_interface]`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::{self, Write as _};

use crate::ast::{
    DtsFile, DtsItem, ExportKind, ParamKind, TsClass, TsClassMember, TsConst, TsEnum, TsEnumValue,
    TsFunction, TsInterface, TsInterfaceMember, TsLiteral, TsNamespace, TsParam, TsPrimitive,
    TsType, TsTypeAlias, TsTypeParam, TsTypeRef, TypePredicate,
};
use crate::resolve::ResolvedDtsProgram;
use crate::{BindgenOptions, BindgenOutput, BindgenStats};

/// Syntactic context in which a TypeScript type is being mapped to a Rust type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TypePos {
    /// Function, method, or setter parameter (`&str` allowed).
    Param,
    /// Function, method, or getter return (`JsString`, `()` for void, `Option<T>` sets `nullable`).
    Return,
    /// `#[js_interface]` struct field (`JsString`, no `&str`, no `()`).
    Field,
    /// Type argument inside `JsArray<T>`, `TypedPromise<T>`, or user generics (`JsString`, no `&str`).
    GenericArg,
    /// Argument inside `JsFn<(Args...), Ret>` (must be a `HostValue`; nullable degrades to `JsValue`).
    FnArg,
    /// Return type inside `JsFn<(Args...), Ret>` (`()` for void; nullable degrades to `JsValue`).
    FnReturn,
}

/// Built-in non-generic host types imported from `mires::prelude` (or `mires::JsUint8Array`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MiresBuiltin {
    JsValue,
    JsString,
    JsObject,
    JsUint8Array,
    Promise,
}

impl MiresBuiltin {
    fn ident(self) -> &'static str {
        match self {
            Self::JsValue => "JsValue",
            Self::JsString => "JsString",
            Self::JsObject => "JsObject",
            Self::JsUint8Array => "JsUint8Array",
            Self::Promise => "Promise",
        }
    }
}

/// Rust primitive scalar types produced by `.d.ts` lowering.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RustPrimitive {
    F64,
    Bool,
    I64,
}

impl RustPrimitive {
    const fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::Bool => "bool",
            Self::I64 => "i64",
        }
    }
}

/// Typed Rust type IR constructed during `.d.ts` → Rust lowering and rendered at emission time.
///
/// Replaces stringly-typed prefix/suffix matching (`Option<`, `JsArray<`, `TypedPromise<`, `()`)
/// and raw byte-scanning identifier checks with exact structural queries.
#[derive(Clone, Debug, Eq, PartialEq)]
enum RustType {
    /// `()`
    Unit,
    /// `Self`
    SelfTy,
    /// `&str`
    StrRef,
    /// `&[T]` (variadic rest parameter)
    SliceRef(Box<RustType>),
    /// Rust primitive scalar (`f64`, `bool`, `i64`).
    Primitive(RustPrimitive),
    /// Non-generic `mires` host type (`JsValue`, `JsString`, `JsObject`, `JsUint8Array`, `Promise`).
    Mires(MiresBuiltin),
    /// `Option<T>` (or `::core::option::Option<T>` when `Option` is shadowed).
    Option(Box<RustType>),
    /// `JsArray<T>` (or `::mires::JsArray<T>` when `JsArray` is shadowed).
    JsArray(Box<RustType>),
    /// `TypedPromise<T>` (or `::mires::TypedPromise<T>` when `TypedPromise` is shadowed).
    TypedPromise(Box<RustType>),
    /// `JsFn<(Args...), Ret>` (or `::mires::JsFn<...>` when `JsFn` is shadowed).
    JsFn {
        args: Vec<RustType>,
        ret: Box<RustType>,
    },
    /// User-defined or `mires_web::*` named type path with optional generic arguments.
    Named { path: String, args: Vec<RustType> },
    /// Active generic type parameter in scope (e.g. `T`, `TData`).
    GenericParam(String),
}

impl RustType {
    fn js_value() -> Self {
        Self::Mires(MiresBuiltin::JsValue)
    }

    fn js_string() -> Self {
        Self::Mires(MiresBuiltin::JsString)
    }

    fn js_object() -> Self {
        Self::Mires(MiresBuiltin::JsObject)
    }

    fn js_uint8_array() -> Self {
        Self::Mires(MiresBuiltin::JsUint8Array)
    }

    fn promise() -> Self {
        Self::Mires(MiresBuiltin::Promise)
    }

    fn is_unit(&self) -> bool {
        matches!(self, Self::Unit)
    }

    fn is_option(&self) -> bool {
        matches!(self, Self::Option(_))
    }

    fn is_js_array(&self) -> bool {
        matches!(self, Self::JsArray(_))
    }

    fn is_typed_promise(&self) -> bool {
        matches!(self, Self::TypedPromise(_))
    }

    fn is_named(&self, expected: &str) -> bool {
        matches!(self, Self::Named { path, .. } if path == expected)
    }

    /// Exact structural check for whether generic type parameter `param` appears anywhere inside
    /// this type (never falsely matching type names or path segments).
    fn mentions_param(&self, param: &str) -> bool {
        match self {
            Self::Unit | Self::SelfTy | Self::StrRef | Self::Primitive(_) | Self::Mires(_) => false,
            Self::GenericParam(name) => name == param,
            Self::SliceRef(inner)
            | Self::Option(inner)
            | Self::JsArray(inner)
            | Self::TypedPromise(inner) => inner.mentions_param(param),
            Self::JsFn { args, ret } => {
                args.iter().any(|a| a.mentions_param(param)) || ret.mentions_param(param)
            }
            Self::Named { args, .. } => args.iter().any(|a| a.mentions_param(param)),
        }
    }

    fn non_unit_or_js_value(self) -> Self {
        if self.is_unit() {
            Self::js_value()
        } else {
            self
        }
    }

    fn option_wrap(self) -> Self {
        if self.is_option() {
            return self;
        }
        Self::Option(Box::new(self.non_unit_or_js_value()))
    }

    /// Renders this Rust type into valid Rust source, qualifying prelude / `mires` types when
    /// `is_shadowed(ident)` reports a colliding local type name in the active scope.
    fn render(&self, is_shadowed: &impl Fn(&str) -> bool) -> String {
        let mut out = String::new();
        self.write_rendered(&mut out, is_shadowed);
        out
    }

    fn write_rendered(&self, out: &mut String, is_shadowed: &impl Fn(&str) -> bool) {
        match self {
            Self::Unit => out.push_str("()"),
            Self::SelfTy => out.push_str("Self"),
            Self::StrRef => out.push_str("&str"),
            Self::SliceRef(elem) => {
                out.push_str("&[");
                elem.write_rendered(out, is_shadowed);
                out.push(']');
            }
            Self::Primitive(prim) => out.push_str(prim.as_str()),
            Self::Mires(builtin) => {
                let ident = builtin.ident();
                if is_shadowed(ident) {
                    out.push_str("::mires::");
                }
                out.push_str(ident);
            }
            Self::Option(inner) => {
                if is_shadowed("Option") {
                    out.push_str("::core::option::Option<");
                } else {
                    out.push_str("Option<");
                }
                inner.write_rendered(out, is_shadowed);
                out.push('>');
            }
            Self::JsArray(elem) => {
                if is_shadowed("JsArray") {
                    out.push_str("::mires::JsArray<");
                } else {
                    out.push_str("JsArray<");
                }
                elem.write_rendered(out, is_shadowed);
                out.push('>');
            }
            Self::TypedPromise(inner) => {
                if is_shadowed("TypedPromise") {
                    out.push_str("::mires::TypedPromise<");
                } else {
                    out.push_str("TypedPromise<");
                }
                inner.write_rendered(out, is_shadowed);
                out.push('>');
            }
            Self::JsFn { args, ret } => {
                if is_shadowed("JsFn") {
                    out.push_str("::mires::JsFn<(");
                } else {
                    out.push_str("JsFn<(");
                }
                match args.as_slice() {
                    [] => {}
                    [single] => {
                        single.write_rendered(out, is_shadowed);
                        out.push(',');
                    }
                    many => {
                        for (i, arg) in many.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            arg.write_rendered(out, is_shadowed);
                        }
                    }
                }
                out.push_str("), ");
                ret.write_rendered(out, is_shadowed);
                out.push('>');
            }
            Self::Named { path, args } => {
                out.push_str(path);
                if !args.is_empty() {
                    out.push('<');
                    for (i, arg) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        arg.write_rendered(out, is_shadowed);
                    }
                    out.push('>');
                }
            }
            Self::GenericParam(name) => out.push_str(name),
        }
    }
}

impl fmt::Display for RustType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render(&|_| false))
    }
}

/// Explicit active lexical scope (top-level or inside a TypeScript namespace).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum ScopeId<'a> {
    Root,
    Namespace(&'a str),
}

impl<'a> ScopeId<'a> {
    fn as_option(self) -> Option<&'a str> {
        match self {
            Self::Root => None,
            Self::Namespace(ns) => Some(ns),
        }
    }

    fn to_owned_key(self) -> Option<String> {
        self.as_option().map(str::to_owned)
    }

    fn child_ns_key(self, child_name: &str) -> String {
        match self {
            Self::Root => child_name.to_owned(),
            Self::Namespace(parent) => format!("{parent}.{child_name}"),
        }
    }
}

/// Variant-specific metadata for an indexed TypeScript symbol.
#[derive(Clone, Debug)]
enum SymbolShape {
    Class {
        param_arity: usize,
    },
    Interface {
        param_arity: usize,
    },
    TypeAliasObject {
        param_arity: usize,
    },
    StringUnionEnum {
        /// True when the string union includes `null` or `undefined`.
        nullable: bool,
    },
    TypeAlias {
        /// Positional indices of TS type params that remain on the emitted Rust declaration.
        kept_param_indices: Vec<usize>,
        /// For a non-generic `TypeAlias` that resolves to a non-`HostValue` container
        /// (`JsArray<...>` / `TypedPromise<...>` / `Option<...>`), holds the inline expansion so
        /// `#[js_interface]` fields stay valid.
        inline_for_field: Option<RustType>,
        /// True when a non-generic `TypeAlias` represents a nullable (`| null | undefined`) type.
        nullable: bool,
    },
    Enum,
    Namespace,
}

impl SymbolShape {
    fn is_extendable(&self) -> bool {
        matches!(
            self,
            Self::Class { .. } | Self::Interface { .. } | Self::TypeAliasObject { .. }
        )
    }

    fn string_union_nullable(&self) -> Option<bool> {
        match self {
            Self::StringUnionEnum { nullable } => Some(*nullable),
            _ => None,
        }
    }

    fn is_nullable_alias(&self) -> bool {
        match self {
            Self::StringUnionEnum { nullable } | Self::TypeAlias { nullable, .. } => *nullable,
            _ => false,
        }
    }

    fn inline_for_field(&self) -> Option<&RustType> {
        match self {
            Self::TypeAlias {
                inline_for_field, ..
            } => inline_for_field.as_ref(),
            _ => None,
        }
    }

    fn has_no_kept_params(&self) -> bool {
        match self {
            Self::Class { param_arity }
            | Self::Interface { param_arity }
            | Self::TypeAliasObject { param_arity } => *param_arity == 0,
            Self::TypeAlias {
                kept_param_indices, ..
            } => kept_param_indices.is_empty(),
            Self::StringUnionEnum { .. } | Self::Enum | Self::Namespace => true,
        }
    }
}

#[derive(Clone, Debug)]
struct SymbolEntry {
    rust_name: String,
    shape: SymbolShape,
}

/// One merged declaration inside a [`MergedScope`].
#[derive(Clone, Debug)]
enum ScopedDecl {
    Function(TsFunction),
    Const(TsConst),
    Class(TsClass),
    Interface(TsInterface),
    TypeAlias(TsTypeAlias),
    Enum(TsEnum),
    Namespace(MergedNamespace),
}

/// A merged TypeScript namespace whose child declarations are already partitioned and merged.
#[derive(Clone, Debug)]
struct MergedNamespace {
    doc: Option<String>,
    name: String,
    scope: MergedScope,
}

/// Merged declarations belonging to one Rust module scope and one JS module specifier.
#[derive(Clone, Debug)]
struct MergedScope {
    module: Option<String>,
    js_prefix: Option<String>,
    decls: Vec<ScopedDecl>,
}

impl MergedScope {
    fn is_empty(&self) -> bool {
        self.decls.is_empty()
    }
}

/// Phase 3 of the bindgen pipeline: a resolved `.d.ts` program whose scopes have been merged,
/// filtered, symbol-indexed, cycle-checked, and alias-refined.
///
/// All symbol tables and definitions on `IndexedProgram` are frozen prior to code emission.
/// Consume it via [`IndexedProgram::emit`] to produce [`BindgenOutput`].
#[derive(Clone, Debug)]
pub struct IndexedProgram {
    options: BindgenOptions,
    scopes: Vec<MergedScope>,
    warnings: Vec<String>,
    symbols: HashMap<String, SymbolEntry>,
    /// Namespace-qualified symbol table: `(ns_name, item_name) -> SymbolEntry`.
    ns_symbols: HashMap<(String, String), SymbolEntry>,
    /// Rust module identifier for each TypeScript namespace (kept separate from `symbols` so
    /// declaration-merged `class Foo` + `namespace Foo` never overwrite the namespace's mod name).
    ns_mod_names: HashMap<String, String>,
    /// Local interface definitions for utility type expansion (`Partial`, `Pick`, `Omit`, etc.).
    local_interfaces: HashMap<String, TsInterface>,
    /// Namespace-local interface definitions.
    ns_interfaces: HashMap<(String, String), TsInterface>,
    /// Local type alias definitions for utility type & string-key resolution.
    local_aliases: HashMap<String, TsTypeAlias>,
    /// Namespace-local type alias definitions.
    ns_aliases: HashMap<(String, String), TsTypeAlias>,
    /// Plain type aliases participating in a recursive cycle (degraded to `JsValue`).
    cyclic_aliases: HashSet<(Option<String>, String)>,
    /// Top-level Rust type identifiers defined in the generated module (for prelude shadow checks).
    defined_type_idents: HashSet<String>,
    /// Per-namespace defined Rust type identifiers.
    ns_defined_type_idents: HashMap<String, HashSet<String>>,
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
            symbols: HashMap::new(),
            ns_symbols: HashMap::new(),
            ns_mod_names: HashMap::new(),
            local_interfaces: HashMap::new(),
            ns_interfaces: HashMap::new(),
            local_aliases: HashMap::new(),
            ns_aliases: HashMap::new(),
            cyclic_aliases: HashSet::new(),
            defined_type_idents: HashSet::new(),
            ns_defined_type_idents: HashMap::new(),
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
                uses_uint8_array: false,
            },
            stats: BindgenStats::default(),
        };
        ctx.generate()
    }

    fn build_from_file(&mut self, file: &DtsFile) {
        let scopes = partition_scopes(file, &self.options);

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

        // Pass 1: index interfaces and type aliases so utility expansion works regardless of order.
        for scope in &scopes {
            self.index_scope_definitions(scope, ScopeId::Root);
        }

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

    fn compute_include_closure(&mut self, scopes: &[MergedScope]) -> HashSet<String> {
        let mut defined = HashSet::new();
        let mut deps: HashMap<String, Vec<String>> = HashMap::new();

        for scope in scopes {
            collect_scope_dependencies(scope, &mut defined, &mut deps);
        }

        let mut retained = HashSet::new();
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

    fn index_scope_definitions(&mut self, scope: &MergedScope, scope_id: ScopeId<'_>) {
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
                ScopedDecl::Function(_)
                | ScopedDecl::Const(_)
                | ScopedDecl::Class(_)
                | ScopedDecl::Enum(_) => {}
            }
        }
    }

    fn register_scope_symbols(&mut self, scope: &MergedScope, scope_id: ScopeId<'_>) {
        // Pre-collect `#[js_interface]` builder names (`{Name}Builder`) so no class/interface/alias
        // collides with a macro-synthesized builder struct in the same module.
        let mut reserved_builders: HashSet<String> = HashSet::new();
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Interface(iface) => {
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

        let mut used_rust_names: HashSet<String> = HashSet::new();
        let alloc_rust_type = |base: String, used: &mut HashSet<String>| -> String {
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
                    let entry = SymbolEntry {
                        rust_name,
                        shape: SymbolShape::Interface {
                            param_arity: iface.type_params.len(),
                        },
                    };
                    self.insert_symbol(scope_id, iface.name.clone(), entry);
                }
                ScopedDecl::TypeAlias(alias) => {
                    let is_obj = is_object_interface_alias(&alias.ty)
                        || self.expand_utility_alias(alias, scope_id).is_some();
                    let string_union = if !is_obj && alias.type_params.is_empty() {
                        extract_string_literal_union(&alias.ty)
                    } else {
                        None
                    };
                    let rust_name =
                        alloc_rust_type(sanitize_type_ident(&alias.name), &mut used_rust_names);
                    self.record_defined_type(scope_id, &rust_name);
                    let arity = alias.type_params.len();
                    let shape = if is_obj {
                        SymbolShape::TypeAliasObject { param_arity: arity }
                    } else if let Some((_, nullable)) = string_union {
                        SymbolShape::StringUnionEnum { nullable }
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

    fn record_defined_type(&mut self, scope_id: ScopeId<'_>, rust_name: &str) {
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

    fn detect_cyclic_aliases(&mut self, scope: &MergedScope, scope_id: ScopeId<'_>) {
        // Build directed graph among plain `TypeAlias` definitions in this scope.
        let mut edges: HashMap<String, Vec<String>> = HashMap::new();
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
        let mut color: HashMap<String, u8> = HashMap::new();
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

    fn dfs_alias_cycle(
        &mut self,
        node: &str,
        edges: &HashMap<String, Vec<String>>,
        color: &mut HashMap<String, u8>,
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

    fn refine_type_alias_symbols(&mut self, scope: &MergedScope, scope_id: ScopeId<'_>) -> bool {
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
                    let type_param_set: HashSet<String> = type_param_list.iter().cloned().collect();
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
                ScopedDecl::Namespace(ns) => {
                    if self.refine_type_alias_symbols(&ns.scope, ScopeId::Namespace(&ns.name)) {
                        changed = true;
                    }
                }
                ScopedDecl::Function(_)
                | ScopedDecl::Const(_)
                | ScopedDecl::Class(_)
                | ScopedDecl::Interface(_)
                | ScopedDecl::Enum(_) => {}
            }
        }

        changed
    }

    fn lookup_symbol(&self, scope_id: ScopeId<'_>, name: &str) -> Option<&SymbolEntry> {
        match scope_id {
            ScopeId::Namespace(ns) => self.ns_symbols.get(&(ns.to_owned(), name.to_owned())),
            ScopeId::Root => self.symbols.get(name),
        }
    }

    fn lookup_visible_symbol(&self, scope_id: ScopeId<'_>, name: &str) -> Option<&SymbolEntry> {
        match scope_id {
            ScopeId::Namespace(ns) => self
                .ns_symbols
                .get(&(ns.to_owned(), name.to_owned()))
                .or_else(|| self.symbols.get(name)),
            ScopeId::Root => self.symbols.get(name),
        }
    }

    fn is_ident_shadowed(&self, scope_id: ScopeId<'_>, ident: &str) -> bool {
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

    fn mires_ty(&self, scope_id: ScopeId<'_>, name: &str) -> String {
        if self.is_ident_shadowed(scope_id, name) {
            format!("::mires::{name}")
        } else {
            name.to_owned()
        }
    }

    fn render_type(&self, scope_id: ScopeId<'_>, ty: &RustType) -> String {
        ty.render(&|ident| self.is_ident_shadowed(scope_id, ident))
    }

    fn insert_symbol(&mut self, scope_id: ScopeId<'_>, name: String, entry: SymbolEntry) {
        match scope_id {
            ScopeId::Namespace(ns) => {
                self.ns_symbols.insert((ns.to_owned(), name), entry);
            }
            ScopeId::Root => {
                self.symbols.insert(name, entry);
            }
        }
    }

    fn infer_banner_module(&self) -> Option<String> {
        if let Some(m) = &self.options.module {
            return Some(m.clone());
        }
        let mods: BTreeSet<&str> = self
            .scopes
            .iter()
            .filter_map(|s| s.module.as_deref())
            .collect();
        if mods.len() == 1 {
            mods.into_iter().next().map(str::to_owned)
        } else {
            None
        }
    }

    fn collect_scope_exported_rust_types(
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

    fn is_nullable_return(&self, scope_id: ScopeId<'_>, rust_ty: &RustType) -> bool {
        if rust_ty.is_option() {
            return true;
        }
        let RustType::Named { path, args } = rust_ty else {
            return false;
        };
        if !args.is_empty() {
            return false;
        }
        if let ScopeId::Namespace(ns) = scope_id {
            if self.ns_symbols.iter().any(|((s_ns, _), sym)| {
                s_ns == ns && sym.rust_name == *path && sym.shape.is_nullable_alias()
            }) {
                return true;
            }
        }
        self.symbols
            .values()
            .any(|sym| sym.rust_name == *path && sym.shape.is_nullable_alias())
    }

    fn map_primitive_ty(prim: TsPrimitive, pos: TypePos) -> RustType {
        match prim {
            TsPrimitive::String => match pos {
                TypePos::Param => RustType::StrRef,
                TypePos::Return
                | TypePos::Field
                | TypePos::GenericArg
                | TypePos::FnArg
                | TypePos::FnReturn => RustType::js_string(),
            },
            TsPrimitive::Number => RustType::Primitive(RustPrimitive::F64),
            TsPrimitive::Boolean => RustType::Primitive(RustPrimitive::Bool),
            TsPrimitive::BigInt => RustType::Primitive(RustPrimitive::I64),
            TsPrimitive::Void | TsPrimitive::Undefined | TsPrimitive::Never => match pos {
                TypePos::Return | TypePos::FnReturn => RustType::Unit,
                TypePos::Param | TypePos::Field | TypePos::GenericArg | TypePos::FnArg => {
                    RustType::js_value()
                }
            },
            TsPrimitive::Any
            | TsPrimitive::Unknown
            | TsPrimitive::Object
            | TsPrimitive::Symbol
            | TsPrimitive::Null => RustType::js_value(),
        }
    }

    fn map_type(
        &self,
        ty: &TsType,
        pos: TypePos,
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: Option<&str>,
        sink: Option<&mut EmitSink>,
    ) -> RustType {
        match ty {
            TsType::Parenthesized(inner) => {
                self.map_type(inner, pos, scope_id, type_params, self_name, sink)
            }
            TsType::Primitive(prim) => Self::map_primitive_ty(*prim, pos),
            TsType::Literal(lit) => match lit {
                TsLiteral::String(_) => Self::map_primitive_ty(TsPrimitive::String, pos),
                TsLiteral::Number(_) => RustType::Primitive(RustPrimitive::F64),
                TsLiteral::Boolean(_) => RustType::Primitive(RustPrimitive::Bool),
            },
            TsType::TemplateLiteral => Self::map_primitive_ty(TsPrimitive::String, pos),
            TsType::Array(elem) => {
                let inner = if matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
                    RustType::js_value()
                } else {
                    self.map_type(
                        elem,
                        TypePos::GenericArg,
                        scope_id,
                        type_params,
                        self_name,
                        sink,
                    )
                };
                RustType::JsArray(Box::new(inner))
            }
            TsType::Tuple(_) => RustType::JsArray(Box::new(RustType::js_value())),
            TsType::Object(_) => RustType::js_object(),
            TsType::This => match self_name {
                Some(_) => RustType::SelfTy,
                None => RustType::js_value(),
            },
            TsType::TypePredicate(pred) => match pred {
                TypePredicate::Is(_) => RustType::Primitive(RustPrimitive::Bool),
                TypePredicate::Asserts(_) => Self::map_primitive_ty(TsPrimitive::Void, pos),
            },
            TsType::Function {
                params,
                return_type,
                ..
            } => {
                self.map_function_type(params, return_type, scope_id, type_params, self_name, sink)
            }
            TsType::Constructor { .. } => RustType::js_value(),
            TsType::Union(members) => {
                self.map_union_type(members, pos, scope_id, type_params, self_name, sink)
            }
            TsType::Intersection(_) => RustType::js_value(),
            TsType::Unknown(raw) => {
                if raw.starts_with('`') && raw.ends_with('`') {
                    Self::map_primitive_ty(TsPrimitive::String, pos)
                } else {
                    RustType::js_value()
                }
            }
            TsType::Reference(type_ref) => {
                self.map_type_ref(type_ref, pos, scope_id, type_params, self_name, sink)
            }
        }
    }

    fn map_function_type(
        &self,
        params: &[TsParam],
        return_type: &TsType,
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: Option<&str>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        if params.len() > 4 || params.iter().any(|p| p.kind.is_rest()) {
            if let Some(sink) = sink {
                sink.warnings.push(format!(
                    "function type with {} parameter(s) degraded to `JsValue` (`JsFn` supports arity 0..=4 without rest params)",
                    params.len()
                ));
            }
            return RustType::js_value();
        }
        let mut arg_tys = Vec::with_capacity(params.len());
        for p in params {
            if p.kind.is_optional() {
                arg_tys.push(RustType::js_value());
            } else {
                arg_tys.push(self.map_type(
                    &p.ty,
                    TypePos::FnArg,
                    scope_id,
                    type_params,
                    self_name,
                    sink.as_deref_mut(),
                ));
            }
        }
        let ret = self.map_type(
            return_type,
            TypePos::FnReturn,
            scope_id,
            type_params,
            self_name,
            sink,
        );
        RustType::JsFn {
            args: arg_tys,
            ret: Box::new(ret),
        }
    }

    fn map_union_type(
        &self,
        members: &[TsType],
        pos: TypePos,
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: Option<&str>,
        sink: Option<&mut EmitSink>,
    ) -> RustType {
        let mut flat = Vec::new();
        flatten_union(members, &mut flat);

        let mut has_nullish = false;
        let mut non_null = Vec::new();
        for m in flat {
            match m {
                TsType::Primitive(TsPrimitive::Null | TsPrimitive::Undefined) => {
                    has_nullish = true;
                }
                other => non_null.push(other),
            }
        }

        if non_null.is_empty() {
            return RustType::js_value();
        }

        let allow_option = matches!(
            pos,
            TypePos::Param | TypePos::Return | TypePos::Field | TypePos::GenericArg
        );

        let base = if non_null.len() == 1 {
            self.map_type(non_null[0], pos, scope_id, type_params, self_name, sink)
        } else if non_null.iter().all(|t| {
            matches!(
                t,
                TsType::Literal(TsLiteral::String(_))
                    | TsType::Primitive(TsPrimitive::String)
                    | TsType::TemplateLiteral
            ) || is_string_branded_intersection(t)
        }) {
            Self::map_primitive_ty(TsPrimitive::String, pos)
        } else if non_null.iter().all(|t| {
            matches!(
                t,
                TsType::Literal(TsLiteral::Number(_)) | TsType::Primitive(TsPrimitive::Number)
            )
        }) {
            RustType::Primitive(RustPrimitive::F64)
        } else if non_null.iter().all(|t| {
            matches!(
                t,
                TsType::Literal(TsLiteral::Boolean(_)) | TsType::Primitive(TsPrimitive::Boolean)
            )
        }) {
            RustType::Primitive(RustPrimitive::Bool)
        } else {
            RustType::js_value()
        };

        if has_nullish {
            if allow_option && !base.is_unit() {
                base.option_wrap()
            } else if matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
                RustType::js_value()
            } else {
                base
            }
        } else {
            base
        }
    }

    fn map_type_ref(
        &self,
        type_ref: &TsTypeRef,
        pos: TypePos,
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: Option<&str>,
        sink: Option<&mut EmitSink>,
    ) -> RustType {
        if type_ref.path.len() == 1 {
            let name = &type_ref.path[0];

            // Active generic type parameter in scope.
            let sanitized_tp = sanitize_type_ident(name);
            if type_params.contains(&sanitized_tp) && type_ref.type_args.is_empty() {
                return RustType::GenericParam(sanitized_tp);
            }

            // Built-in JS/TS generic & utility types.
            match name.as_str() {
                "Uint8Array" => {
                    if let Some(sink) = sink {
                        sink.uses_uint8_array = true;
                    }
                    return RustType::js_uint8_array();
                }
                "Array" | "ReadonlyArray" => {
                    if matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
                        return RustType::JsArray(Box::new(RustType::js_value()));
                    }
                    let elem = type_ref
                        .type_args
                        .first()
                        .map(|t| {
                            self.map_type(
                                t,
                                TypePos::GenericArg,
                                scope_id,
                                type_params,
                                self_name,
                                sink,
                            )
                        })
                        .unwrap_or_else(RustType::js_value);
                    return RustType::JsArray(Box::new(elem));
                }
                "Promise" | "PromiseLike" => {
                    if matches!(pos, TypePos::FnArg | TypePos::FnReturn) {
                        return RustType::promise();
                    }
                    return match type_ref.type_args.first().map(unwrap_parens) {
                        None
                        | Some(TsType::Primitive(
                            TsPrimitive::Void
                            | TsPrimitive::Any
                            | TsPrimitive::Unknown
                            | TsPrimitive::Undefined,
                        )) => RustType::promise(),
                        Some(inner) => {
                            let mapped = self.map_type(
                                inner,
                                TypePos::GenericArg,
                                scope_id,
                                type_params,
                                self_name,
                                sink,
                            );
                            RustType::TypedPromise(Box::new(mapped))
                        }
                    };
                }
                "Record" | "Object" => return RustType::js_object(),
                "NonNullable" => {
                    if let Some(inner) = type_ref.type_args.first() {
                        let non_null = strip_nullish(inner);
                        return self.map_type(
                            &non_null,
                            pos,
                            scope_id,
                            type_params,
                            self_name,
                            sink,
                        );
                    }
                    return RustType::js_value();
                }
                "Readonly" | "Required" => {
                    if let Some(inner) = type_ref.type_args.first() {
                        return self.map_type(inner, pos, scope_id, type_params, self_name, sink);
                    }
                    return RustType::js_object();
                }
                "Partial" | "Pick" | "Omit" => return RustType::js_object(),
                "String" => return Self::map_primitive_ty(TsPrimitive::String, pos),
                "Number" => return RustType::Primitive(RustPrimitive::F64),
                "Boolean" => return RustType::Primitive(RustPrimitive::Bool),
                "BigInt" => return RustType::Primitive(RustPrimitive::I64),
                "Function"
                | "Date"
                | "RegExp"
                | "Error"
                | "TypeError"
                | "RangeError"
                | "Map"
                | "ReadonlyMap"
                | "Set"
                | "ReadonlySet"
                | "WeakMap"
                | "WeakSet"
                | "ArrayBuffer"
                | "SharedArrayBuffer"
                | "ArrayBufferView"
                | "DataView"
                | "Int8Array"
                | "Uint8ClampedArray"
                | "Int16Array"
                | "Uint16Array"
                | "Int32Array"
                | "Uint32Array"
                | "Float32Array"
                | "Float64Array"
                | "BigInt64Array"
                | "BigUint64Array"
                | "Iterable"
                | "IterableIterator"
                | "Iterator"
                | "AsyncIterable"
                | "AsyncIterator"
                | "Generator"
                | "AsyncGenerator"
                | "Symbol"
                | "PropertyKey"
                | "ThisParameterType"
                | "OmitThisParameter"
                | "ReturnType"
                | "Parameters"
                | "ConstructorParameters"
                | "InstanceType"
                | "Awaited"
                | "Exclude"
                | "Extract"
                | "Uppercase"
                | "Lowercase"
                | "Capitalize"
                | "Uncapitalize" => {
                    return RustType::js_value();
                }
                _ => {}
            }

            // Local declared type in the current namespace or top-level scope.
            if let Some(sym) = self.lookup_visible_symbol(scope_id, name) {
                if let Some(is_nullable) = sym.shape.string_union_nullable() {
                    return Self::map_string_union_enum_ref(is_nullable, pos);
                }
                if pos == TypePos::Field {
                    if let Some(inlined) = sym.shape.inline_for_field() {
                        return inlined.clone();
                    }
                }
                // Inside `impl Foo<T>`, a self-reference matching `Foo` (with matching arity or
                // empty type args when non-generic) maps ergonomically to `Self`.
                if self_name == Some(sym.rust_name.as_str())
                    && sym.shape.has_no_kept_params()
                    && type_ref.type_args.is_empty()
                {
                    return RustType::SelfTy;
                }
                return self.build_symbol_ref(
                    &sym.rust_name,
                    &sym.shape,
                    &type_ref.type_args,
                    scope_id,
                    type_params,
                    self_name,
                    sink,
                );
            }

            // Standard DOM / Web API type mapped to `mires_web::*` when enabled.
            if self.options.use_mires_web {
                if let Some(web_ty) = map_mires_web_type(name) {
                    return RustType::Named {
                        path: web_ty.to_owned(),
                        args: Vec::new(),
                    };
                }
            }

            return RustType::js_value();
        }

        // Namespace-qualified type reference like `Chart.ChartOptions` or `A.B.Config`.
        for split in 1..type_ref.path.len() {
            let ns_key = type_ref.path[..split].join(".");
            let item_key = type_ref.path[split..].join(".");
            if let Some(sym) = self.ns_symbols.get(&(ns_key.clone(), item_key)) {
                if let Some(is_nullable) = sym.shape.string_union_nullable() {
                    return Self::map_string_union_enum_ref(is_nullable, pos);
                }
                if pos == TypePos::Field {
                    if let Some(inlined) = sym.shape.inline_for_field() {
                        return inlined.clone();
                    }
                }
                let mod_name = self
                    .ns_mod_names
                    .get(&ns_key)
                    .cloned()
                    .unwrap_or_else(|| sanitize_snake_ident(&ns_key.replace('.', "_")));
                let qualified = format!("{mod_name}::{}", sym.rust_name);
                return self.build_symbol_ref(
                    &qualified,
                    &sym.shape,
                    &type_ref.type_args,
                    scope_id,
                    type_params,
                    self_name,
                    sink,
                );
            }
        }

        RustType::js_value()
    }

    fn map_string_union_enum_ref(is_nullable: bool, pos: TypePos) -> RustType {
        // String-literal union enums implement `ToJs`/`FromJs` (for Rust & `#[js_export]`),
        // whereas raw `js_bindings!` and `#[js_interface]` cross the JS boundary as host strings.
        let base = Self::map_primitive_ty(TsPrimitive::String, pos);
        if is_nullable {
            if matches!(
                pos,
                TypePos::Param | TypePos::Return | TypePos::Field | TypePos::GenericArg
            ) {
                base.option_wrap()
            } else {
                RustType::js_value()
            }
        } else {
            base
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "generic symbol reference lowering requires explicit scope and sink context"
    )]
    fn build_symbol_ref(
        &self,
        rust_path: &str,
        shape: &SymbolShape,
        raw_args: &[TsType],
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: Option<&str>,
        mut sink: Option<&mut EmitSink>,
    ) -> RustType {
        let map_arg = |idx: usize| -> RustType {
            if let Some(arg) = raw_args.get(idx) {
                self.map_type(
                    arg,
                    TypePos::GenericArg,
                    scope_id,
                    type_params,
                    self_name,
                    sink.as_deref_mut(),
                )
            } else {
                RustType::js_value()
            }
        };
        let args = match shape {
            SymbolShape::Class { param_arity }
            | SymbolShape::Interface { param_arity }
            | SymbolShape::TypeAliasObject { param_arity } => {
                (0..*param_arity).map(map_arg).collect()
            }
            SymbolShape::TypeAlias {
                kept_param_indices, ..
            } => kept_param_indices.iter().copied().map(map_arg).collect(),
            SymbolShape::StringUnionEnum { .. } | SymbolShape::Enum | SymbolShape::Namespace => {
                Vec::new()
            }
        };
        RustType::Named {
            path: rust_path.to_owned(),
            args,
        }
    }

    /// Resolves `extends` type references to valid Rust host-handle paths (`Class`, `Interface`,
    /// object `TypeAlias`, or `mires_web::*`). Skips self-extension, duplicates, and unresolved
    /// types so generated `extends` clauses always compile.
    fn resolve_extends(
        &self,
        refs: &[TsTypeRef],
        scope_id: ScopeId<'_>,
        self_rust_name: &str,
        type_params: &HashSet<String>,
        mut sink: Option<&mut EmitSink>,
    ) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();

        for type_ref in refs {
            let resolved = if type_ref.path.len() == 1 {
                let name = &type_ref.path[0];
                if let Some(sym) = self.lookup_visible_symbol(scope_id, name) {
                    if sym.shape.is_extendable() && sym.rust_name != self_rust_name {
                        let ty = self.build_symbol_ref(
                            &sym.rust_name,
                            &sym.shape,
                            &type_ref.type_args,
                            scope_id,
                            type_params,
                            None,
                            sink.as_deref_mut(),
                        );
                        Some(self.render_type(scope_id, &ty))
                    } else {
                        None
                    }
                } else if self.options.use_mires_web {
                    map_mires_web_type(name).map(str::to_owned)
                } else {
                    None
                }
            } else {
                let head = &type_ref.path[0];
                let tail = type_ref.path[1..].join(".");
                self.ns_symbols.get(&(head.clone(), tail)).and_then(|sym| {
                    if sym.shape.is_extendable() {
                        let mod_name = self
                            .ns_mod_names
                            .get(head)
                            .cloned()
                            .unwrap_or_else(|| sanitize_snake_ident(head));
                        let qualified = format!("{mod_name}::{}", sym.rust_name);
                        let ty = self.build_symbol_ref(
                            &qualified,
                            &sym.shape,
                            &type_ref.type_args,
                            scope_id,
                            type_params,
                            None,
                            sink.as_deref_mut(),
                        );
                        Some(self.render_type(scope_id, &ty))
                    } else {
                        None
                    }
                })
            };

            if let Some(path) = resolved {
                if seen.insert(path.clone()) {
                    out.push(path);
                }
            }
        }
        out
    }

    // ========================================================================
    // Local Utility Type Expansion (`Partial`, `Required`, `Readonly`, `Pick`, `Omit`)
    // ========================================================================

    /// Expands a named type alias using local TS utility types (`Partial<I>`, `Required<I>`,
    /// `Readonly<I>`, `Pick<I, K>`, `Omit<I, K>`, including compositions and intersections like
    /// `Omit<I, 'a'> & { extra: number }`) into a concrete `TsInterface` when resolvable.
    fn expand_utility_alias(
        &self,
        alias: &TsTypeAlias,
        scope_id: ScopeId<'_>,
    ) -> Option<TsInterface> {
        let mut visited = HashSet::new();
        visited.insert(alias.name.clone());
        let members = self.expand_utility_type_members(&alias.ty, scope_id, &mut visited)?;
        Some(TsInterface {
            doc: alias.doc.clone(),
            name: alias.name.clone(),
            export: alias.export.clone(),
            type_params: alias.type_params.clone(),
            extends: Vec::new(),
            members,
        })
    }

    fn expand_utility_type_members(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut HashSet<String>,
    ) -> Option<Vec<TsInterfaceMember>> {
        match unwrap_parens(ty) {
            TsType::Reference(r) if r.path.len() == 1 => match r.path[0].as_str() {
                "Partial" => {
                    let target = r.type_args.first()?;
                    let mut members = self.resolve_interface_members(target, scope_id, visited)?;
                    for m in &mut members {
                        match m {
                            TsInterfaceMember::Property { optional, .. }
                            | TsInterfaceMember::Method { optional, .. } => {
                                *optional = true;
                            }
                            _ => {}
                        }
                    }
                    Some(members)
                }
                "Required" => {
                    let target = r.type_args.first()?;
                    let mut members = self.resolve_interface_members(target, scope_id, visited)?;
                    for m in &mut members {
                        match m {
                            TsInterfaceMember::Property { optional, ty, .. } => {
                                *optional = false;
                                *ty = strip_undefined(ty);
                            }
                            TsInterfaceMember::Method { optional, .. } => {
                                *optional = false;
                            }
                            _ => {}
                        }
                    }
                    Some(members)
                }
                "Readonly" => {
                    let target = r.type_args.first()?;
                    let mut members = self.resolve_interface_members(target, scope_id, visited)?;
                    for m in &mut members {
                        match m {
                            TsInterfaceMember::Property { readonly, .. }
                            | TsInterfaceMember::IndexSignature { readonly, .. } => {
                                *readonly = true;
                            }
                            TsInterfaceMember::Method {
                                doc,
                                name,
                                type_params,
                                params,
                                return_type,
                                optional: true,
                            } => {
                                *m = TsInterfaceMember::Property {
                                    doc: doc.clone(),
                                    name: name.clone(),
                                    ty: TsType::Function {
                                        type_params: type_params.clone(),
                                        params: params.clone(),
                                        return_type: Box::new(
                                            return_type
                                                .clone()
                                                .unwrap_or(TsType::Primitive(TsPrimitive::Void)),
                                        ),
                                    },
                                    optional: true,
                                    readonly: true,
                                };
                            }
                            _ => {}
                        }
                    }
                    Some(members)
                }
                "Pick" => {
                    let target = r.type_args.first()?;
                    let key_ty = r.type_args.get(1)?;
                    let keys =
                        self.extract_string_literal_keys(key_ty, scope_id, &mut HashSet::new())?;
                    let members = self.resolve_interface_members(target, scope_id, visited)?;
                    let filtered = members
                        .into_iter()
                        .filter(|m| match m {
                            TsInterfaceMember::Property { name, .. }
                            | TsInterfaceMember::Method { name, .. } => keys.contains(name),
                            _ => false,
                        })
                        .collect();
                    Some(filtered)
                }
                "Omit" => {
                    let target = r.type_args.first()?;
                    let key_ty = r.type_args.get(1)?;
                    let keys =
                        self.extract_string_literal_keys(key_ty, scope_id, &mut HashSet::new())?;
                    let members = self.resolve_interface_members(target, scope_id, visited)?;
                    let filtered = members
                        .into_iter()
                        .filter(|m| match m {
                            TsInterfaceMember::Property { name, .. }
                            | TsInterfaceMember::Method { name, .. } => !keys.contains(name),
                            TsInterfaceMember::IndexSignature { .. } => true,
                            _ => false,
                        })
                        .collect();
                    Some(filtered)
                }
                _ => None,
            },
            TsType::Intersection(parts) => {
                // Only trigger utility intersection expansion when at least one branch is a
                // utility type (`Omit<I, 'k'> & { k: number }`, `Base & Partial<Extra>`).
                let has_utility = parts.iter().any(is_utility_type_ref);
                if !has_utility {
                    return None;
                }
                let mut combined = Vec::new();
                let mut seen_idx: HashMap<String, usize> = HashMap::new();
                for part in parts {
                    let part_members = self.resolve_interface_members(part, scope_id, visited)?;
                    for m in part_members {
                        let key = match &m {
                            TsInterfaceMember::Property { name, .. }
                            | TsInterfaceMember::Method { name, .. } => Some(name.clone()),
                            _ => None,
                        };
                        if let Some(k) = key {
                            if let Some(&prev) = seen_idx.get(&k) {
                                // Later intersection members refine earlier ones (e.g. `Omit<A, 'x'> & { x: T }`).
                                combined[prev] = m;
                            } else {
                                seen_idx.insert(k, combined.len());
                                combined.push(m);
                            }
                        } else {
                            combined.push(m);
                        }
                    }
                }
                Some(combined)
            }
            _ => None,
        }
    }

    fn resolve_interface_members(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut HashSet<String>,
    ) -> Option<Vec<TsInterfaceMember>> {
        match unwrap_parens(ty) {
            TsType::Object(members) => Some(members.clone()),
            TsType::Reference(r) => {
                if r.path.len() == 1 && is_utility_name(&r.path[0]) {
                    return self.expand_utility_type_members(ty, scope_id, visited);
                }
                let (key_name, iface_opt, alias_opt) =
                    self.lookup_interface_or_alias(scope_id, &r.path);
                if !visited.insert(key_name.clone()) {
                    return None;
                }
                let result = if let Some(iface) = iface_opt {
                    self.flatten_interface_with_args(&iface, &r.type_args, scope_id, visited)
                } else if let Some(alias) = alias_opt {
                    let instantiated = instantiate_type_alias(&alias, &r.type_args)?;
                    if let Some((bases, own)) = extract_object_interface_parts(&instantiated) {
                        let synth = TsInterface {
                            doc: alias.doc.clone(),
                            name: alias.name.clone(),
                            export: alias.export,
                            type_params: Vec::new(),
                            extends: bases,
                            members: own,
                        };
                        self.flatten_interface_with_args(&synth, &[], scope_id, visited)
                    } else {
                        self.resolve_interface_members(&instantiated, scope_id, visited)
                    }
                } else {
                    None
                };
                visited.remove(&key_name);
                result
            }
            TsType::Intersection(_) => {
                if let Some(m) = self.expand_utility_type_members(ty, scope_id, visited) {
                    return Some(m);
                }
                let (bases, own) = extract_object_interface_parts(ty)?;
                let synth = TsInterface {
                    doc: None,
                    name: String::new(),
                    export: ExportKind::Local,
                    type_params: Vec::new(),
                    extends: bases,
                    members: own,
                };
                self.flatten_interface_with_args(&synth, &[], scope_id, visited)
            }
            _ => None,
        }
    }

    fn lookup_interface_or_alias(
        &self,
        scope_id: ScopeId<'_>,
        path: &[String],
    ) -> (String, Option<TsInterface>, Option<TsTypeAlias>) {
        if path.len() == 1 {
            let name = &path[0];
            if let ScopeId::Namespace(ns) = scope_id {
                if let Some(iface) = self.ns_interfaces.get(&(ns.to_owned(), name.clone())) {
                    return (format!("{ns}.{name}"), Some(iface.clone()), None);
                }
                if let Some(alias) = self.ns_aliases.get(&(ns.to_owned(), name.clone())) {
                    return (format!("{ns}.{name}"), None, Some(alias.clone()));
                }
            }
            if let Some(iface) = self.local_interfaces.get(name) {
                return (name.clone(), Some(iface.clone()), None);
            }
            if let Some(alias) = self.local_aliases.get(name) {
                return (name.clone(), None, Some(alias.clone()));
            }
            return (name.clone(), None, None);
        }
        let full = path.join(".");
        for split in 1..path.len() {
            let ns_key = path[..split].join(".");
            let item_key = path[split..].join(".");
            if let Some(iface) = self.ns_interfaces.get(&(ns_key.clone(), item_key.clone())) {
                return (full, Some(iface.clone()), None);
            }
            if let Some(alias) = self.ns_aliases.get(&(ns_key, item_key)) {
                return (full, None, Some(alias.clone()));
            }
        }
        (full, None, None)
    }

    fn flatten_interface_with_args(
        &self,
        iface: &TsInterface,
        type_args: &[TsType],
        scope_id: ScopeId<'_>,
        visited: &mut HashSet<String>,
    ) -> Option<Vec<TsInterfaceMember>> {
        let subst = build_type_param_subst(&iface.type_params, type_args)?;
        let mut combined: Vec<TsInterfaceMember> = Vec::new();
        let mut seen_idx: HashMap<String, usize> = HashMap::new();

        for base_ref in &iface.extends {
            let inst_base = if subst.is_empty() {
                base_ref.clone()
            } else {
                substitute_type_ref(base_ref, &subst)
            };
            if let Some(base_members) =
                self.resolve_interface_members(&TsType::Reference(inst_base), scope_id, visited)
            {
                for m in base_members {
                    insert_or_override_member(&mut combined, &mut seen_idx, m);
                }
            }
        }

        for member in &iface.members {
            let inst_member = if subst.is_empty() {
                member.clone()
            } else {
                substitute_iface_member(member, &subst)
            };
            insert_or_override_member(&mut combined, &mut seen_idx, inst_member);
        }
        Some(combined)
    }

    fn extract_string_literal_keys(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        visited: &mut HashSet<String>,
    ) -> Option<HashSet<String>> {
        let mut out = HashSet::new();
        self.collect_string_keys_rec(ty, scope_id, &mut out, visited)?;
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    fn collect_string_keys_rec(
        &self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        out: &mut HashSet<String>,
        visited: &mut HashSet<String>,
    ) -> Option<()> {
        match unwrap_parens(ty) {
            TsType::Literal(TsLiteral::String(s)) => {
                out.insert(s.clone());
                Some(())
            }
            TsType::Union(members) => {
                for m in members {
                    self.collect_string_keys_rec(m, scope_id, out, visited)?;
                }
                Some(())
            }
            TsType::Reference(r) if r.type_args.is_empty() => {
                let (key_name, _, alias_opt) = self.lookup_interface_or_alias(scope_id, &r.path);
                let alias = alias_opt?;
                if !alias.type_params.is_empty() || !visited.insert(key_name) {
                    return None;
                }
                self.collect_string_keys_rec(&alias.ty, scope_id, out, visited)
            }
            _ => None,
        }
    }
}

/// Partition top-level items, `declare module "..."`, and `declare global` into merged scopes.
fn partition_scopes(file: &DtsFile, options: &BindgenOptions) -> Vec<MergedScope> {
    let mut declared_modules = BTreeSet::new();
    for item in &file.items {
        if let DtsItem::Module(m) = item {
            declared_modules.insert(m.specifier.clone());
        }
    }

    // If `options.module` is `None` and the file declares a single `declare module "pkg"`,
    // inherit `"pkg"` automatically as the default module specifier.
    let inherited_single_module = if options.module.is_none() && declared_modules.len() == 1 {
        declared_modules.iter().next().cloned()
    } else {
        None
    };
    let default_module = options.module.clone().or(inherited_single_module);

    let mut top_items = Vec::new();
    let mut module_groups: BTreeMap<String, Vec<DtsItem>> = BTreeMap::new();
    let mut global_items = Vec::new();

    for item in &file.items {
        match item {
            DtsItem::Module(m) => {
                let target = options
                    .module
                    .clone()
                    .unwrap_or_else(|| m.specifier.clone());
                if default_module.as_deref() == Some(target.as_str()) {
                    top_items.extend(m.items.iter().cloned());
                } else {
                    module_groups
                        .entry(target)
                        .or_default()
                        .extend(m.items.iter().cloned());
                }
            }
            DtsItem::Global(items) => {
                if default_module.is_none() {
                    top_items.extend(items.iter().cloned());
                } else {
                    global_items.extend(items.iter().cloned());
                }
            }
            other => top_items.push(other.clone()),
        }
    }

    let mut scopes = Vec::new();
    if !top_items.is_empty() {
        scopes.push(merge_items(default_module, None, &top_items));
    }
    for (spec, items) in module_groups {
        if !items.is_empty() {
            scopes.push(merge_items(Some(spec), None, &items));
        }
    }
    if !global_items.is_empty() {
        scopes.push(merge_items(None, None, &global_items));
    }
    scopes
}

enum RawDecl {
    Function(TsFunction),
    Const(TsConst),
    Class(TsClass),
    Interface(TsInterface),
    TypeAlias(TsTypeAlias),
    Enum(TsEnum),
    Namespace(TsNamespace),
}

fn merge_items(
    module: Option<String>,
    js_prefix: Option<String>,
    items: &[DtsItem],
) -> MergedScope {
    let mut raw: Vec<RawDecl> = Vec::with_capacity(items.len());
    let mut class_idx: HashMap<String, usize> = HashMap::new();
    let mut iface_idx: HashMap<String, usize> = HashMap::new();
    let mut alias_seen: HashSet<String> = HashSet::new();
    let mut const_seen: HashSet<String> = HashSet::new();
    let mut const_indices: Vec<usize> = Vec::new();
    let mut enum_idx: HashMap<String, usize> = HashMap::new();
    let mut ns_idx: HashMap<String, usize> = HashMap::new();

    for item in items {
        match item {
            DtsItem::Function(f) => {
                raw.push(RawDecl::Function(f.clone()));
            }
            DtsItem::Const(c) => {
                if const_seen.insert(c.name.clone()) {
                    const_indices.push(raw.len());
                    raw.push(RawDecl::Const(c.clone()));
                }
            }
            DtsItem::Class(cls) => {
                if let Some(&idx) = class_idx.get(&cls.name) {
                    if let RawDecl::Class(existing) = &mut raw[idx] {
                        existing.members.extend(cls.members.iter().cloned());
                    }
                } else {
                    let mut merged = cls.clone();
                    // If an interface with the same name was already parsed, merge its members
                    // into the class so we never emit duplicate Rust type definitions.
                    if let Some(&i_idx) = iface_idx.get(&cls.name) {
                        if let RawDecl::Interface(existing) = &raw[i_idx] {
                            merge_interface_into_class(&mut merged, existing);
                        }
                    }
                    let idx = raw.len();
                    class_idx.insert(cls.name.clone(), idx);
                    raw.push(RawDecl::Class(merged));
                }
            }
            DtsItem::Interface(iface) => {
                if let Some(&c_idx) = class_idx.get(&iface.name) {
                    if let RawDecl::Class(existing) = &mut raw[c_idx] {
                        merge_interface_into_class(existing, iface);
                    }
                } else if let Some(&idx) = iface_idx.get(&iface.name) {
                    if let RawDecl::Interface(existing) = &mut raw[idx] {
                        merge_interface_into_interface(existing, iface);
                    }
                } else {
                    let idx = raw.len();
                    iface_idx.insert(iface.name.clone(), idx);
                    raw.push(RawDecl::Interface(iface.clone()));
                }
            }
            DtsItem::TypeAlias(alias) => {
                if alias_seen.insert(alias.name.clone()) {
                    raw.push(RawDecl::TypeAlias(alias.clone()));
                }
            }
            DtsItem::Enum(ts_enum) => {
                if let Some(&idx) = enum_idx.get(&ts_enum.name) {
                    if let RawDecl::Enum(existing) = &mut raw[idx] {
                        existing.members.extend(ts_enum.members.iter().cloned());
                    }
                } else {
                    let idx = raw.len();
                    enum_idx.insert(ts_enum.name.clone(), idx);
                    raw.push(RawDecl::Enum(ts_enum.clone()));
                }
            }
            DtsItem::Namespace(ns) => {
                if let Some(&idx) = ns_idx.get(&ns.name) {
                    if let RawDecl::Namespace(existing) = &mut raw[idx] {
                        existing.items.extend(ns.items.iter().cloned());
                    }
                } else {
                    let idx = raw.len();
                    ns_idx.insert(ns.name.clone(), idx);
                    raw.push(RawDecl::Namespace(ns.clone()));
                }
            }
            DtsItem::Module(m) => {
                for sub in &m.items {
                    if let DtsItem::Function(f) = sub {
                        raw.push(RawDecl::Function(f.clone()));
                    }
                }
            }
            DtsItem::Global(_) => {}
        }
    }

    // Promote paired `interface Foo { ... }` + `declare const Foo: FooConstructor` /
    // `declare var Foo: { new(...): Foo; ... }` into a single `TsClass` with constructor and
    // static members so callers get ergonomic `Foo::new(...)` without duplicate definitions.
    let mut promotions: Vec<(usize, usize, String, TsClass)> = Vec::new();
    for &c_idx in &const_indices {
        let RawDecl::Const(c) = &raw[c_idx] else {
            continue;
        };
        if class_idx.contains_key(&c.name) {
            continue;
        }
        let Some(&i_idx) = iface_idx.get(&c.name) else {
            continue;
        };
        let ctor_members: Option<(Vec<TsInterfaceMember>, bool)> = match unwrap_parens(&c.ty) {
            TsType::Object(members) if has_construct_signature(members) => {
                Some((members.clone(), false))
            }
            TsType::Reference(r) if r.path.len() == 1 => {
                iface_idx.get(&r.path[0]).and_then(|&target_idx| {
                    if let RawDecl::Interface(target_iface) = &raw[target_idx] {
                        has_construct_signature(&target_iface.members)
                            .then(|| (target_iface.members.clone(), target_idx == i_idx))
                    } else {
                        None
                    }
                })
            }
            _ => None,
        };
        let Some((ctor_members, same_as_instance)) = ctor_members else {
            continue;
        };

        let RawDecl::Interface(iface) = &raw[i_idx] else {
            continue;
        };
        let export = if c.export.is_exported() {
            c.export.clone()
        } else if iface.export.is_exported() {
            ExportKind::Named { alias: None }
        } else {
            ExportKind::Local
        };
        let mut promoted = TsClass {
            doc: iface.doc.clone().or_else(|| c.doc.clone()),
            name: iface.name.clone(),
            export,
            type_params: iface.type_params.clone(),
            extends: iface.extends.first().cloned(),
            implements: Vec::new(),
            is_abstract: false,
            members: Vec::new(),
        };
        merge_interface_into_class(&mut promoted, iface);
        merge_ctor_interface_into_class(&mut promoted, &ctor_members, same_as_instance);
        promotions.push((i_idx, c_idx, c.name.clone(), promoted));
    }

    let mut consumed_consts: HashSet<usize> = HashSet::new();
    for (i_idx, c_idx, name, promoted) in promotions {
        raw[i_idx] = RawDecl::Class(promoted);
        class_idx.insert(name, i_idx);
        consumed_consts.insert(c_idx);
    }

    // Finalize declarations into `Vec<ScopedDecl>`, dropping consumed consts, interfaces that
    // merged into a class of the same name, and shadowed type aliases, and recursively merging
    // nested namespaces once.
    let mut decls = Vec::with_capacity(raw.len());
    for (idx, decl) in raw.into_iter().enumerate() {
        if consumed_consts.contains(&idx) {
            continue;
        }
        match decl {
            RawDecl::Function(f) => decls.push(ScopedDecl::Function(f)),
            RawDecl::Const(c) => decls.push(ScopedDecl::Const(c)),
            RawDecl::Class(c) => decls.push(ScopedDecl::Class(c)),
            RawDecl::Interface(i) => {
                if !class_idx.contains_key(&i.name) {
                    decls.push(ScopedDecl::Interface(i));
                }
            }
            RawDecl::TypeAlias(t) => {
                if !class_idx.contains_key(&t.name) && !iface_idx.contains_key(&t.name) {
                    decls.push(ScopedDecl::TypeAlias(t));
                }
            }
            RawDecl::Enum(e) => decls.push(ScopedDecl::Enum(e)),
            RawDecl::Namespace(ns) => {
                let ns_js = ns.export.js_name(&ns.name);
                let full_prefix = match &js_prefix {
                    Some(prev) => format!("{prev}.{ns_js}"),
                    None => ns_js.to_owned(),
                };
                let sub_scope = merge_items(module.clone(), Some(full_prefix), &ns.items);
                decls.push(ScopedDecl::Namespace(MergedNamespace {
                    doc: ns.doc,
                    name: ns.name,
                    scope: sub_scope,
                }));
            }
        }
    }

    MergedScope {
        module,
        js_prefix,
        decls,
    }
}

fn filter_scope(mut scope: MergedScope, retained: Option<&HashSet<String>>) -> MergedScope {
    let Some(keep) = retained else {
        return scope;
    };
    scope.decls.retain(|decl| match decl {
        ScopedDecl::Function(f) => keep.contains(&f.name),
        ScopedDecl::Const(c) => keep.contains(&c.name),
        ScopedDecl::Class(c) => keep.contains(&c.name),
        ScopedDecl::Interface(i) => keep.contains(&i.name),
        ScopedDecl::TypeAlias(t) => keep.contains(&t.name),
        ScopedDecl::Enum(e) => keep.contains(&e.name),
        ScopedDecl::Namespace(ns) => {
            let head = ns.name.split('.').next().unwrap_or(&ns.name);
            keep.contains(&ns.name) || keep.contains(head)
        }
    });
    scope
}

/// Emission-only mutable accumulator (warnings + `JsUint8Array` usage tracking).
struct EmitSink {
    warnings: Vec<String>,
    uses_uint8_array: bool,
}

/// Read-only code generator borrowing an immutable [`IndexedProgram`].
struct EmitContext<'a> {
    program: &'a IndexedProgram,
    sink: EmitSink,
    stats: BindgenStats,
}

impl<'a> EmitContext<'a> {
    fn generate(&mut self) -> BindgenOutput {
        let effective_banner_module = self.program.infer_banner_module();
        let mut body = String::new();
        let mut top_level_fns = HashSet::new();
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
            self.emit_scope(
                &mut body,
                scope,
                ScopeId::Root,
                0,
                &mut top_level_fns,
                &top_level_types,
            );
        }

        let mut code = String::new();
        if self.program.options.emit_header {
            self.emit_header(&mut code, effective_banner_module.as_deref());
        }
        code.push_str(&body);
        if !code.is_empty() && !code.ends_with('\n') {
            code.push('\n');
        }

        BindgenOutput {
            code,
            warnings: std::mem::take(&mut self.sink.warnings),
            stats: self.stats.clone(),
        }
    }

    fn emit_header(&self, out: &mut String, module: Option<&str>) {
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
        match module {
            Some(spec) => {
                let _ = writeln!(out, "//! Module specifier: `\"{spec}\"`");
            }
            None => {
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
        if self.sink.uses_uint8_array {
            out.push_str("use mires::JsUint8Array;\n");
        }
        out.push('\n');
    }

    fn emit_scope(
        &mut self,
        out: &mut String,
        scope: &MergedScope,
        scope_id: ScopeId<'_>,
        indent: usize,
        used_free_fns: &mut HashSet<String>,
        scope_visible_types: &BTreeSet<String>,
    ) {
        let pad = " ".repeat(indent);

        // Track type-namespace names in this scope to prevent enum module collisions.
        let mut used_type_ns = HashSet::new();
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Class(c) => {
                    used_type_ns.insert(class_rust_ident(&c.name));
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
                    used_type_ns.insert(sanitize_snake_ident(&ns.name.replace('.', "_")));
                }
                ScopedDecl::Function(_) | ScopedDecl::Const(_) => {}
            }
        }

        // 1. Emit `#[js_interface]` structs, type aliases, and enums (outside `js_bindings!`).
        let mut iface_impl_blocks: Vec<String> = Vec::new();
        for decl in &scope.decls {
            match decl {
                ScopedDecl::Interface(iface) => {
                    let extra_impl = self.emit_interface(out, iface, scope_id, indent);
                    if let Some(impl_block) = extra_impl {
                        iface_impl_blocks.push(impl_block);
                    }
                    self.stats.interfaces += 1;
                }
                ScopedDecl::TypeAlias(alias) => {
                    let is_string_enum = self
                        .program
                        .lookup_symbol(scope_id, &alias.name)
                        .is_some_and(|s| s.shape.string_union_nullable().is_some());
                    if let Some(impl_block) = self.emit_type_alias(out, alias, scope_id, indent) {
                        iface_impl_blocks.push(impl_block);
                    }
                    if is_string_enum {
                        self.stats.enums += 1;
                    } else {
                        self.stats.type_aliases += 1;
                    }
                }
                ScopedDecl::Enum(ts_enum) => {
                    self.emit_enum(out, ts_enum, scope_id, indent, &mut used_type_ns);
                    self.stats.enums += 1;
                }
                ScopedDecl::Function(_)
                | ScopedDecl::Const(_)
                | ScopedDecl::Class(_)
                | ScopedDecl::Namespace(_) => {}
            }
        }

        // 2. Emit `js_bindings! { ... }` block containing free consts, free functions, classes,
        //    class impls, and any method/indexer impls attached to `#[js_interface]` types.
        let mut bindings_body = String::new();
        let inner_indent = indent + 4;

        for decl in &scope.decls {
            match decl {
                ScopedDecl::Const(c) => {
                    if self.emit_const(
                        &mut bindings_body,
                        c,
                        scope_id,
                        scope.module.as_deref(),
                        scope.js_prefix.as_deref(),
                        inner_indent,
                        used_free_fns,
                    ) {
                        self.stats.constants += 1;
                    }
                }
                ScopedDecl::Function(f) => {
                    if self.emit_function(
                        &mut bindings_body,
                        f,
                        scope_id,
                        scope.js_prefix.as_deref(),
                        inner_indent,
                        used_free_fns,
                    ) {
                        self.stats.functions += 1;
                    }
                }
                ScopedDecl::Class(cls) => {
                    self.emit_class(
                        &mut bindings_body,
                        cls,
                        scope_id,
                        scope.js_prefix.as_deref(),
                        inner_indent,
                    );
                    self.stats.classes += 1;
                }
                ScopedDecl::Interface(_)
                | ScopedDecl::TypeAlias(_)
                | ScopedDecl::Enum(_)
                | ScopedDecl::Namespace(_) => {}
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
            if let Some(spec) = &scope.module {
                let escaped = escape_rust_str(spec);
                let _ = writeln!(out, "{pad}    module = \"{escaped}\";\n");
            }
            out.push_str(&bindings_body);
            let _ = writeln!(out, "{pad}}}\n");
        }

        // 3. Emit nested namespaces as `pub mod <snake_name> { ... }`.
        //    Import only identifiers guaranteed to exist in `super` (plus `mires::prelude::*`)
        //    instead of `use super::*;` so `js_bindings!`'s private `__mires_binding_*` modules
        //    in the parent scope never cause E0659 ambiguity inside child modules.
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
                if !out.is_empty() && !out.ends_with("\n\n") {
                    out.push('\n');
                }

                let child_scope_id = ScopeId::Namespace(&ns.name);
                // Compute identifiers declared directly in this child namespace so we never
                // import a parent item that collides with a child declaration.
                let mut child_own_types = BTreeSet::new();
                self.program.collect_scope_exported_rust_types(
                    &ns.scope,
                    child_scope_id,
                    &mut child_own_types,
                );

                let imported: Vec<String> = scope_visible_types
                    .iter()
                    .filter(|name| {
                        name.as_str() != rust_mod.as_str() && !child_own_types.contains(*name)
                    })
                    .cloned()
                    .collect();

                let mut child_visible = child_own_types;
                child_visible.extend(imported.iter().cloned());

                let mut sub_body = String::new();
                let prev_u8 = std::mem::replace(&mut self.sink.uses_uint8_array, false);
                let mut ns_fns = HashSet::new();
                self.emit_scope(
                    &mut sub_body,
                    &ns.scope,
                    child_scope_id,
                    indent + 4,
                    &mut ns_fns,
                    &child_visible,
                );
                let sub_uses_u8 = self.sink.uses_uint8_array;
                self.sink.uses_uint8_array = prev_u8 || sub_uses_u8;

                emit_doc_comment(out, ns.doc.as_deref(), indent);
                let _ = writeln!(out, "{pad}pub mod {rust_mod} {{");
                let _ = writeln!(out, "{pad}    use mires::prelude::*;");
                if sub_uses_u8 {
                    let _ = writeln!(out, "{pad}    use mires::JsUint8Array;");
                }
                if !imported.is_empty() {
                    let _ = writeln!(out, "{pad}    use super::{{{}}};", imported.join(", "));
                }
                out.push('\n');
                out.push_str(&sub_body);
                let _ = writeln!(out, "{pad}}}\n");
            }
        }
    }

    fn emit_interface(
        &mut self,
        out: &mut String,
        iface: &TsInterface,
        scope_id: ScopeId<'_>,
        indent: usize,
    ) -> Option<String> {
        let pad = " ".repeat(indent);
        let struct_name = self
            .program
            .lookup_symbol(scope_id, &iface.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| sanitize_type_ident(&iface.name));
        let (type_param_list, param_renames) =
            sanitize_type_params_with_renames(&iface.type_params);
        let type_param_set: HashSet<String> = type_param_list.iter().cloned().collect();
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
        let mut seen_js_keys = HashSet::new();
        let mut used_field_idents: HashSet<String> = [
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
                    if !seen_js_keys.insert(name.clone()) {
                        continue;
                    }
                    let rust_ident = allocate_unique_field_ident(name, &mut used_field_idents);
                    let raw_ident = strip_raw_prefix(&rust_ident).to_owned();
                    used_field_idents.insert(format!("{raw_ident}_getter"));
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
                    if !seen_js_keys.insert(name.clone()) {
                        continue;
                    }
                    let rust_ident = allocate_unique_field_ident(name, &mut used_field_idents);
                    let raw_ident = strip_raw_prefix(&rust_ident).to_owned();
                    used_field_idents.insert(format!("{raw_ident}_getter"));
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
            let _ = writeln!(out, "{pad}pub struct {struct_name}{generics_decl} {{}}\n");
        } else {
            let _ = writeln!(out, "{pad}pub struct {struct_name}{generics_decl} {{");
            // Track names taken by fields and required methods to avoid `set_<field>` collisions.
            let mut method_names: HashSet<String> = fields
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

        self.emit_interface_impl_block(
            &struct_name,
            &generics_decl,
            &type_param_list,
            &type_param_set,
            &fields,
            &methods,
            &indexers,
            scope_id,
            indent,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "interface impl block emission requires resolved type params, fields, and scope"
    )]
    fn emit_interface_impl_block(
        &mut self,
        struct_name: &str,
        generics_decl: &str,
        type_param_list: &[String],
        type_param_set: &HashSet<String>,
        fields: &[PreparedField],
        methods: &[&TsInterfaceMember],
        indexers: &[&TsInterfaceMember],
        scope_id: ScopeId<'_>,
        indent: usize,
    ) -> Option<String> {
        // Emit attached `js_bindings! { impl ... }` block if the interface has required methods
        // or index signatures.
        if methods.is_empty() && indexers.is_empty() {
            return None;
        }
        let mut used_impl_methods: HashSet<String> =
            ["as_value", "as_object", "from_value_unchecked", "builder"]
                .into_iter()
                .map(str::to_owned)
                .collect();
        for f in fields {
            let raw = strip_raw_prefix(&f.rust_ident);
            used_impl_methods.insert(f.rust_ident.clone());
            used_impl_methods.insert(format!("set_{raw}"));
        }

        let mut impl_methods_buf = String::new();
        let impl_indent = indent + 4;
        for m in methods {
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
                        is_static: false,
                        owner_type_params: type_param_list,
                        owner_name: struct_name,
                        scope_id,
                        indent: impl_indent + 4,
                    },
                    &mut used_impl_methods,
                );
            }
        }
        for idx_sig in indexers {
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
                    doc.as_deref(),
                    key_name,
                    key_type,
                    value_type,
                    *readonly,
                    scope_id,
                    type_param_set,
                    struct_name,
                    impl_indent + 4,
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
            "{impl_pad}impl{generics_decl} {struct_name}{generics_decl} {{"
        );
        block.push_str(&impl_methods_buf);
        let _ = writeln!(block, "{impl_pad}}}\n");
        Some(block)
    }

    fn emit_type_alias(
        &mut self,
        out: &mut String,
        alias: &TsTypeAlias,
        scope_id: ScopeId<'_>,
        indent: usize,
    ) -> Option<String> {
        let pad = " ".repeat(indent);

        // 1. Object literal alias `type Foo = { a: string; }` or intersection `type Foo = Base & { a: string; }`
        //    becomes a zero-allocation `#[js_interface]`!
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

        // 2. Local utility type expansion (`Partial<I>`, `Required<I>`, `Readonly<I>`,
        //    `Pick<I, 'a' | 'b'>`, `Omit<I, 'secret'>`, and intersections thereof).
        if let Some(synthetic) = self.program.expand_utility_alias(alias, scope_id) {
            return self.emit_interface(out, &synthetic, scope_id, indent);
        }

        let rust_name = self
            .program
            .lookup_symbol(scope_id, &alias.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| sanitize_type_ident(&alias.name));

        // 3. Named string-literal union enum (`export type ChartType = 'line' | 'bar' | 'pie';`).
        if alias.type_params.is_empty() {
            if let Some((literals, _has_nullish)) = extract_string_literal_union(&alias.ty) {
                self.emit_string_union_enum(out, alias, &rust_name, &literals, scope_id, indent);
                return None;
            }
        }

        // 4. Plain Rust type alias, pruning unused generic params (E0091) and breaking alias cycles (E0391).
        let (all_type_params, param_renames) =
            sanitize_type_params_with_renames(&alias.type_params);
        let type_param_set: HashSet<String> = all_type_params.iter().cloned().collect();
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

        let kept_params: Vec<String> = if let Some(SymbolEntry {
            shape: SymbolShape::TypeAlias {
                kept_param_indices, ..
            },
            ..
        }) = self.program.lookup_symbol(scope_id, &alias.name)
        {
            kept_param_indices
                .iter()
                .filter_map(|&idx| all_type_params.get(idx).cloned())
                .collect()
        } else {
            all_type_params
                .into_iter()
                .filter(|tp| rhs.mentions_param(tp))
                .collect()
        };
        let generics_decl = format_generics(&kept_params);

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

    fn emit_string_union_enum(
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

        let mut used_variants = HashSet::new();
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
    }

    fn emit_enum(
        &self,
        out: &mut String,
        ts_enum: &TsEnum,
        scope_id: ScopeId<'_>,
        indent: usize,
        used_type_ns: &mut HashSet<String>,
    ) {
        let pad = " ".repeat(indent);
        let rust_name = self
            .program
            .lookup_symbol(scope_id, &ts_enum.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| sanitize_type_ident(&ts_enum.name));

        let mut all_string = !ts_enum.members.is_empty();
        let mut all_numeric = !ts_enum.members.is_empty();
        let mut resolved_members: Vec<(Option<&str>, String, EnumConstVal)> = Vec::new();
        let mut next_num: i64 = 0;

        for member in &ts_enum.members {
            let val = match &member.value {
                Some(TsEnumValue::String(s)) => {
                    all_numeric = false;
                    EnumConstVal::Str(s.clone())
                }
                Some(TsEnumValue::Number(raw)) => {
                    all_string = false;
                    if let Ok(parsed) = parse_ts_int(raw) {
                        next_num = parsed.saturating_add(1);
                    }
                    EnumConstVal::Num(format_f64_literal(raw))
                }
                Some(TsEnumValue::Expr(expr)) => {
                    all_string = false;
                    all_numeric = false;
                    EnumConstVal::Opaque(expr.clone())
                }
                None => {
                    all_string = false;
                    let current = next_num;
                    next_num = next_num.saturating_add(1);
                    EnumConstVal::Num(format!("{current}.0"))
                }
            };
            resolved_members.push((member.doc.as_deref(), member.name.clone(), val));
        }

        let alias_ty = if all_string {
            RustType::js_string()
        } else if all_numeric {
            RustType::Primitive(RustPrimitive::F64)
        } else {
            RustType::js_value()
        };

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
        if used_type_ns.contains(&mod_name) {
            mod_name = format!("{}_values", strip_raw_prefix(&mod_name));
            while used_type_ns.contains(&mod_name) {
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
        let mut used_consts = HashSet::new();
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

    #[allow(
        clippy::too_many_arguments,
        reason = "const emission requires explicit scope, module, and prefix context"
    )]
    fn emit_const(
        &mut self,
        out: &mut String,
        c: &TsConst,
        scope_id: ScopeId<'_>,
        module: Option<&str>,
        js_prefix: Option<&str>,
        indent: usize,
        used_fns: &mut HashSet<String>,
    ) -> bool {
        let js_target = c.export.js_name(&c.name);
        let js_path = qualify_js_name(js_prefix, js_target);
        if !is_js_name(&js_path) {
            self.sink.warnings.push(format!(
                "skipped constant `{js_path}`: not a valid JS identifier path"
            ));
            return false;
        }
        let pad = " ".repeat(indent);
        let empty_params = HashSet::new();
        let ret_ty = self
            .program
            .map_type(
                &c.ty,
                TypePos::Return,
                scope_id,
                &empty_params,
                None,
                Some(&mut self.sink),
            )
            .non_unit_or_js_value();
        let nullable = self.program.is_nullable_return(scope_id, &ret_ty);
        let ret_rendered = self.program.render_type(scope_id, &ret_ty);
        let rust_fn = allocate_unique_free_fn_ident(&c.name, used_fns);

        let mut attr_parts = Vec::new();
        if module.is_none() {
            attr_parts.push("global".to_owned());
        }
        if nullable {
            attr_parts.push("nullable".to_owned());
        }
        attr_parts.push(format!("get = \"{}\"", escape_rust_str(&js_path)));

        emit_doc_comment(out, c.doc.as_deref(), indent);
        let _ = writeln!(out, "{pad}#[js({})]", attr_parts.join(", "));
        let _ = writeln!(out, "{pad}pub fn {rust_fn}() -> {ret_rendered};\n");

        if c.mutable {
            let setter_fn = allocate_unique_free_fn_ident(&format!("set_{}", c.name), used_fns);
            let param_ty = self.program.map_type(
                &c.ty,
                TypePos::Param,
                scope_id,
                &empty_params,
                None,
                Some(&mut self.sink),
            );
            let param_rendered = self.program.render_type(scope_id, &param_ty);
            let mut set_parts = Vec::new();
            if module.is_none() {
                set_parts.push("global".to_owned());
            }
            set_parts.push(format!("set = \"{}\"", escape_rust_str(&js_path)));
            let _ = writeln!(out, "{pad}#[js({})]", set_parts.join(", "));
            let _ = writeln!(out, "{pad}pub fn {setter_fn}(value: {param_rendered});\n");
        }
        true
    }

    fn emit_function(
        &mut self,
        out: &mut String,
        f: &TsFunction,
        scope_id: ScopeId<'_>,
        js_prefix: Option<&str>,
        indent: usize,
        used_fns: &mut HashSet<String>,
    ) -> bool {
        let js_target = f.export.js_name(&f.name);
        let js_path = qualify_js_name(js_prefix, js_target);
        if !is_js_name(&js_path) {
            self.sink.warnings.push(format!(
                "skipped function `{js_path}`: not a valid JS identifier path"
            ));
            return false;
        }
        let pad = " ".repeat(indent);
        let (type_param_list, param_renames) = sanitize_type_params_with_renames(&f.type_params);
        let type_param_set: HashSet<String> = type_param_list.iter().cloned().collect();
        let generics_decl = format_generics(&type_param_list);

        let renamed_params: Vec<TsParam> = if param_renames.is_empty() {
            f.params.clone()
        } else {
            f.params
                .iter()
                .map(|p| substitute_param(p, &param_renames))
                .collect()
        };
        let renamed_ret = f.return_type.as_ref().map(|r| {
            if param_renames.is_empty() {
                r.clone()
            } else {
                substitute_type(r, &param_renames)
            }
        });

        let (params_str, is_variadic) =
            self.format_fn_params(&renamed_params, scope_id, &type_param_set, None);
        let ret_ty = self.map_return_type(renamed_ret.as_ref(), scope_id, &type_param_set, None);
        let nullable = ret_ty
            .as_ref()
            .is_some_and(|r| self.program.is_nullable_return(scope_id, r));

        let rust_fn = allocate_unique_free_fn_ident(&f.name, used_fns);
        let mut attr_parts = Vec::new();
        if nullable {
            attr_parts.push("nullable".to_owned());
        }
        if is_variadic {
            attr_parts.push("variadic".to_owned());
        }
        attr_parts.push(format!("call = \"{}\"", escape_rust_str(&js_path)));

        emit_doc_comment(out, f.doc.as_deref(), indent);
        let _ = writeln!(out, "{pad}#[js({})]", attr_parts.join(", "));
        match ret_ty {
            Some(ret) => {
                let ret_rendered = self.program.render_type(scope_id, &ret);
                let _ = writeln!(
                    out,
                    "{pad}pub fn {rust_fn}{generics_decl}({params_str}) -> {ret_rendered};\n"
                );
            }
            None => {
                let _ = writeln!(out, "{pad}pub fn {rust_fn}{generics_decl}({params_str});\n");
            }
        }
        true
    }

    fn emit_class(
        &mut self,
        out: &mut String,
        cls: &TsClass,
        scope_id: ScopeId<'_>,
        js_prefix: Option<&str>,
        indent: usize,
    ) {
        let pad = " ".repeat(indent);
        let rust_name = self
            .program
            .lookup_symbol(scope_id, &cls.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| class_rust_ident(&cls.name));
        let js_target = cls.export.js_name(&cls.name);
        let full_js_name = qualify_js_name(js_prefix, js_target);
        let (type_param_list, param_renames) = sanitize_type_params_with_renames(&cls.type_params);
        let type_param_set: HashSet<String> = type_param_list.iter().cloned().collect();
        let generics_decl = format_generics(&type_param_list);
        let internal_only = cls.export.is_internal_only();

        let mut type_attrs = Vec::new();
        if !internal_only
            && full_js_name != strip_raw_prefix(&rust_name)
            && is_js_name(&full_js_name)
        {
            type_attrs.push(format!("js_name = \"{}\"", escape_rust_str(&full_js_name)));
        }
        let mut extends_refs = Vec::new();
        if let Some(ext) = &cls.extends {
            let ext_renamed = if param_renames.is_empty() {
                ext.clone()
            } else {
                substitute_type_ref(ext, &param_renames)
            };
            extends_refs.push(ext_renamed);
        }
        let extends_paths = self.program.resolve_extends(
            &extends_refs,
            scope_id,
            &rust_name,
            &type_param_set,
            Some(&mut self.sink),
        );
        if let Some(ext_attr) = format_extends_attr(&extends_paths) {
            type_attrs.push(ext_attr);
        }

        emit_doc_comment(out, cls.doc.as_deref(), indent);
        if !type_attrs.is_empty() {
            let _ = writeln!(out, "{pad}#[js({})]", type_attrs.join(", "));
        }
        let _ = writeln!(out, "{pad}pub type {rust_name}{generics_decl};\n");

        let renamed_members: Vec<TsClassMember> = if param_renames.is_empty() {
            cls.members.clone()
        } else {
            cls.members
                .iter()
                .map(|m| substitute_class_member(m, &param_renames))
                .collect()
        };

        // Pre-scan explicit getters and setters to avoid duplicating properties.
        let mut explicit_getters: HashSet<(bool, String)> = HashSet::new();
        let mut explicit_setters: HashSet<(bool, String)> = HashSet::new();
        for member in &renamed_members {
            match member {
                TsClassMember::Getter {
                    name, is_static, ..
                } => {
                    explicit_getters.insert((*is_static, name.clone()));
                }
                TsClassMember::Setter {
                    name, is_static, ..
                } => {
                    explicit_setters.insert((*is_static, name.clone()));
                }
                _ => {}
            }
        }

        let mut used_methods: HashSet<String> = ["as_value", "from_value_unchecked"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut seen_props: HashSet<(bool, String)> = HashSet::new();
        let mut impl_body = String::new();
        let member_indent = indent + 4;

        for member in &renamed_members {
            match member {
                TsClassMember::Constructor { doc, params } => {
                    if cls.is_abstract || internal_only {
                        continue;
                    }
                    self.emit_constructor(
                        &mut impl_body,
                        doc.as_deref(),
                        params,
                        scope_id,
                        &type_param_set,
                        &rust_name,
                        member_indent,
                        &mut used_methods,
                    );
                }
                TsClassMember::Getter {
                    doc,
                    name,
                    ty,
                    is_static,
                } => {
                    if *is_static && internal_only {
                        continue;
                    }
                    self.emit_class_getter(
                        &mut impl_body,
                        doc.as_deref(),
                        name,
                        ty,
                        false,
                        *is_static,
                        scope_id,
                        &type_param_set,
                        &rust_name,
                        member_indent,
                        &mut used_methods,
                    );
                }
                TsClassMember::Setter {
                    doc,
                    name,
                    param,
                    is_static,
                } => {
                    if *is_static && internal_only {
                        continue;
                    }
                    self.emit_class_setter(
                        &mut impl_body,
                        doc.as_deref(),
                        name,
                        &param.ty,
                        param.kind.is_optional(),
                        *is_static,
                        scope_id,
                        &type_param_set,
                        &rust_name,
                        member_indent,
                        &mut used_methods,
                    );
                }
                TsClassMember::Property {
                    doc,
                    name,
                    ty,
                    optional,
                    readonly,
                    is_static,
                } => {
                    if *is_static && internal_only {
                        continue;
                    }
                    let key = (*is_static, name.clone());
                    if !seen_props.insert(key.clone()) {
                        continue;
                    }
                    if !explicit_getters.contains(&key) {
                        self.emit_class_getter(
                            &mut impl_body,
                            doc.as_deref(),
                            name,
                            ty,
                            *optional,
                            *is_static,
                            scope_id,
                            &type_param_set,
                            &rust_name,
                            member_indent,
                            &mut used_methods,
                        );
                    }
                    if !*readonly && !explicit_setters.contains(&key) {
                        self.emit_class_setter(
                            &mut impl_body,
                            None,
                            name,
                            ty,
                            *optional,
                            *is_static,
                            scope_id,
                            &type_param_set,
                            &rust_name,
                            member_indent,
                            &mut used_methods,
                        );
                    }
                }
                TsClassMember::Method {
                    doc,
                    name,
                    type_params,
                    params,
                    return_type,
                    is_static,
                    ..
                } => {
                    if *is_static && internal_only {
                        continue;
                    }
                    self.emit_class_method(
                        &mut impl_body,
                        &MethodEmitSpec {
                            doc: doc.as_deref(),
                            js_name: name,
                            method_type_params: type_params,
                            params,
                            return_type: return_type.as_ref(),
                            is_static: *is_static,
                            owner_type_params: &type_param_list,
                            owner_name: &rust_name,
                            scope_id,
                            indent: member_indent,
                        },
                        &mut used_methods,
                    );
                }
                TsClassMember::IndexSignature {
                    doc,
                    key_name,
                    key_type,
                    value_type,
                    readonly,
                } => {
                    self.emit_index_signature(
                        &mut impl_body,
                        doc.as_deref(),
                        key_name,
                        key_type,
                        value_type,
                        *readonly,
                        scope_id,
                        &type_param_set,
                        &rust_name,
                        member_indent,
                        &mut used_methods,
                    );
                }
            }
        }

        if !impl_body.is_empty() {
            let _ = writeln!(
                out,
                "{pad}impl{generics_decl} {rust_name}{generics_decl} {{"
            );
            out.push_str(&impl_body);
            let _ = writeln!(out, "{pad}}}\n");
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "constructor emission requires explicit class and scope context"
    )]
    fn emit_constructor(
        &mut self,
        out: &mut String,
        doc: Option<&str>,
        params: &[TsParam],
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: &str,
        indent: usize,
        used_methods: &mut HashSet<String>,
    ) {
        let pad = " ".repeat(indent);
        let (params_str, is_variadic) =
            self.format_fn_params(params, scope_id, type_params, Some(self_name));
        let rust_fn = allocate_unique_fn_ident("new", used_methods);
        let attr = if is_variadic {
            "#[js(variadic, constructor)]"
        } else {
            "#[js(constructor)]"
        };
        emit_doc_comment(out, doc, indent);
        let _ = writeln!(out, "{pad}{attr}");
        let _ = writeln!(out, "{pad}pub fn {rust_fn}({params_str}) -> Self;\n");
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "getter emission requires class, scope, and nullability context"
    )]
    fn emit_class_getter(
        &mut self,
        out: &mut String,
        doc: Option<&str>,
        js_name: &str,
        ty: &TsType,
        optional: bool,
        is_static: bool,
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: &str,
        indent: usize,
        used_methods: &mut HashSet<String>,
    ) {
        if !is_js_ident(js_name) {
            self.sink.warnings.push(format!(
                "skipped property getter `{self_name}.{js_name}`: not a valid JS identifier"
            ));
            return;
        }
        let pad = " ".repeat(indent);
        let mut ret_ty = self
            .program
            .map_type(
                ty,
                TypePos::Return,
                scope_id,
                type_params,
                Some(self_name),
                Some(&mut self.sink),
            )
            .non_unit_or_js_value();
        if optional {
            ret_ty = ret_ty.option_wrap();
        }
        let nullable = self.program.is_nullable_return(scope_id, &ret_ty);
        let ret_rendered = self.program.render_type(scope_id, &ret_ty);
        let rust_fn = allocate_unique_fn_ident(js_name, used_methods);
        let raw_rust = strip_raw_prefix(&rust_fn);

        let shape_part = match (is_static, raw_rust == js_name) {
            (false, true) => "getter".to_owned(),
            (false, false) => format!("getter = \"{}\"", escape_rust_str(js_name)),
            (true, true) => "static_getter".to_owned(),
            (true, false) => format!("static_getter = \"{}\"", escape_rust_str(js_name)),
        };
        let attr = if nullable {
            format!("#[js(nullable, {shape_part})]")
        } else {
            format!("#[js({shape_part})]")
        };

        emit_doc_comment(out, doc, indent);
        let _ = writeln!(out, "{pad}{attr}");
        if is_static {
            let _ = writeln!(out, "{pad}pub fn {rust_fn}() -> {ret_rendered};\n");
        } else {
            let _ = writeln!(out, "{pad}pub fn {rust_fn}(&self) -> {ret_rendered};\n");
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "setter emission requires class, scope, and optionality context"
    )]
    fn emit_class_setter(
        &mut self,
        out: &mut String,
        doc: Option<&str>,
        js_name: &str,
        ty: &TsType,
        optional: bool,
        is_static: bool,
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: &str,
        indent: usize,
        used_methods: &mut HashSet<String>,
    ) {
        if !is_js_ident(js_name) {
            return;
        }
        let pad = " ".repeat(indent);
        let mut param_ty = self.program.map_type(
            ty,
            TypePos::Param,
            scope_id,
            type_params,
            Some(self_name),
            Some(&mut self.sink),
        );
        if optional {
            param_ty = param_ty.option_wrap();
        }
        let param_rendered = self.program.render_type(scope_id, &param_ty);
        let base_snake = strip_raw_prefix(&sanitize_snake_ident(js_name)).to_owned();
        let rust_fn = allocate_unique_fn_ident(&format!("set_{base_snake}"), used_methods);
        let attr = if is_static {
            format!("#[js(static_setter = \"{}\")]", escape_rust_str(js_name))
        } else {
            format!("#[js(setter = \"{}\")]", escape_rust_str(js_name))
        };

        emit_doc_comment(out, doc, indent);
        let _ = writeln!(out, "{pad}{attr}");
        if is_static {
            let _ = writeln!(out, "{pad}pub fn {rust_fn}(value: {param_rendered});\n");
        } else {
            let _ = writeln!(
                out,
                "{pad}pub fn {rust_fn}(&self, value: {param_rendered});\n"
            );
        }
    }

    fn emit_class_method(
        &mut self,
        out: &mut String,
        spec: &MethodEmitSpec<'_>,
        used_methods: &mut HashSet<String>,
    ) {
        if !is_js_ident(spec.js_name) {
            self.sink.warnings.push(format!(
                "skipped method `{}.{}`: not a valid JS identifier",
                spec.owner_name, spec.js_name
            ));
            return;
        }

        // Rename any method-level type parameter that shadows an enclosing `impl` type parameter
        // or a Rust/mires prelude type name so `js_bindings!` stays 100% compile-clean.
        let mut owner_set: HashSet<String> = spec.owner_type_params.iter().cloned().collect();
        let mut method_generics = Vec::new();
        let mut renames: HashMap<String, TsType> = HashMap::new();
        for tp in spec.method_type_params {
            let mut candidate = sanitize_generic_param_ident(&tp.name);
            let orig = candidate.clone();
            let mut suffix = 2usize;
            while owner_set.contains(&candidate) {
                candidate = format!("{orig}{suffix}");
                suffix += 1;
            }
            if candidate != tp.name {
                renames.insert(tp.name.clone(), type_param_ref(candidate.clone()));
            }
            owner_set.insert(candidate.clone());
            method_generics.push(candidate);
        }

        let renamed_params: Vec<TsParam> = if renames.is_empty() {
            spec.params.to_vec()
        } else {
            spec.params
                .iter()
                .map(|p| substitute_param(p, &renames))
                .collect()
        };
        let renamed_ret = spec.return_type.map(|ret| {
            if renames.is_empty() {
                ret.clone()
            } else {
                substitute_type(ret, &renames)
            }
        });

        let pad = " ".repeat(spec.indent);
        let generics_decl = format_generics(&method_generics);
        let (params_str, is_variadic) = self.format_fn_params(
            &renamed_params,
            spec.scope_id,
            &owner_set,
            Some(spec.owner_name),
        );
        let ret_ty = self.map_return_type(
            renamed_ret.as_ref(),
            spec.scope_id,
            &owner_set,
            Some(spec.owner_name),
        );
        let nullable = ret_ty
            .as_ref()
            .is_some_and(|r| self.program.is_nullable_return(spec.scope_id, r));
        let rust_fn = allocate_unique_fn_ident(spec.js_name, used_methods);

        let mut attr_parts = Vec::new();
        if nullable {
            attr_parts.push("nullable".to_owned());
        }
        if is_variadic {
            attr_parts.push("variadic".to_owned());
        }
        if spec.is_static {
            attr_parts.push(format!(
                "static_method = \"{}\"",
                escape_rust_str(spec.js_name)
            ));
        } else {
            attr_parts.push(format!("method = \"{}\"", escape_rust_str(spec.js_name)));
        }

        let full_params = if spec.is_static {
            params_str
        } else if params_str.is_empty() {
            "&self".to_owned()
        } else {
            format!("&self, {params_str}")
        };

        emit_doc_comment(out, spec.doc, spec.indent);
        let _ = writeln!(out, "{pad}#[js({})]", attr_parts.join(", "));
        match ret_ty {
            Some(ret) => {
                let ret_rendered = self.program.render_type(spec.scope_id, &ret);
                let _ = writeln!(
                    out,
                    "{pad}pub fn {rust_fn}{generics_decl}({full_params}) -> {ret_rendered};\n"
                );
            }
            None => {
                let _ = writeln!(
                    out,
                    "{pad}pub fn {rust_fn}{generics_decl}({full_params});\n"
                );
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "index signature emission requires key/value, scope, and owner context"
    )]
    fn emit_index_signature(
        &mut self,
        out: &mut String,
        doc: Option<&str>,
        key_name: &str,
        key_type: &TsType,
        value_type: &TsType,
        readonly: bool,
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: &str,
        indent: usize,
        used_methods: &mut HashSet<String>,
    ) {
        let pad = " ".repeat(indent);
        let key_ident = sanitize_param_ident(key_name, 0);
        let key_ty = self.program.map_type(
            key_type,
            TypePos::Param,
            scope_id,
            type_params,
            Some(self_name),
            Some(&mut self.sink),
        );
        let key_rendered = self.program.render_type(scope_id, &key_ty);
        let val_ret = self
            .program
            .map_type(
                value_type,
                TypePos::Return,
                scope_id,
                type_params,
                Some(self_name),
                Some(&mut self.sink),
            )
            .non_unit_or_js_value();
        let nullable = self.program.is_nullable_return(scope_id, &val_ret);
        let val_ret_rendered = self.program.render_type(scope_id, &val_ret);

        let get_fn = allocate_unique_fn_ident("get_index", used_methods);
        let get_attr = if nullable {
            "#[js(nullable, index)]"
        } else {
            "#[js(index)]"
        };
        emit_doc_comment(out, doc, indent);
        let _ = writeln!(out, "{pad}{get_attr}");
        let _ = writeln!(
            out,
            "{pad}pub fn {get_fn}(&self, {key_ident}: {key_rendered}) -> {val_ret_rendered};\n"
        );

        if !readonly {
            let set_fn = allocate_unique_fn_ident("set_index", used_methods);
            let val_param = self.program.map_type(
                value_type,
                TypePos::Param,
                scope_id,
                type_params,
                Some(self_name),
                Some(&mut self.sink),
            );
            let val_param_rendered = self.program.render_type(scope_id, &val_param);
            let val_ident = if key_ident == "value" { "val" } else { "value" };
            let _ = writeln!(out, "{pad}#[js(index_set)]");
            let _ = writeln!(
                out,
                "{pad}pub fn {set_fn}(&self, {key_ident}: {key_rendered}, {val_ident}: {val_param_rendered});\n"
            );
        }
    }

    fn format_fn_params(
        &mut self,
        params: &[TsParam],
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: Option<&str>,
    ) -> (String, bool) {
        let mut out = Vec::with_capacity(params.len());
        let mut used_names = HashSet::new();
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
                    self.map_rest_param_type(&param.ty, scope_id, type_params, self_name)
                }
                ParamKind::Optional => self
                    .program
                    .map_type(
                        &param.ty,
                        TypePos::Param,
                        scope_id,
                        type_params,
                        self_name,
                        Some(&mut self.sink),
                    )
                    .option_wrap(),
                ParamKind::Required | ParamKind::Rest => self.program.map_type(
                    &param.ty,
                    TypePos::Param,
                    scope_id,
                    type_params,
                    self_name,
                    Some(&mut self.sink),
                ),
            };
            let ty_rendered = self.program.render_type(scope_id, &rust_ty);
            out.push(format!("{rust_name}: {ty_rendered}"));
        }

        (out.join(", "), is_variadic)
    }

    fn map_rest_param_type(
        &mut self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: Option<&str>,
    ) -> RustType {
        let inner = match unwrap_parens(ty) {
            TsType::Array(elem) => Some(elem.as_ref()),
            TsType::Reference(r)
                if r.path.len() == 1 && matches!(r.path[0].as_str(), "Array" | "ReadonlyArray") =>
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
                Some(&mut self.sink),
            ),
            None => RustType::js_value(),
        };
        RustType::SliceRef(Box::new(elem_ty))
    }

    fn map_return_type(
        &mut self,
        ret: Option<&TsType>,
        scope_id: ScopeId<'_>,
        type_params: &HashSet<String>,
        self_name: Option<&str>,
    ) -> Option<RustType> {
        let ret = ret?;
        let mapped = self.program.map_type(
            ret,
            TypePos::Return,
            scope_id,
            type_params,
            self_name,
            Some(&mut self.sink),
        );
        (!mapped.is_unit()).then_some(mapped)
    }
}

struct PreparedField {
    doc: Option<String>,
    js_key: String,
    rust_ident: String,
    rust_ty: RustType,
    readonly: bool,
}

enum EnumConstVal {
    Str(String),
    Num(String),
    Opaque(String),
}

struct MethodEmitSpec<'a> {
    doc: Option<&'a str>,
    js_name: &'a str,
    method_type_params: &'a [TsTypeParam],
    params: &'a [TsParam],
    return_type: Option<&'a TsType>,
    is_static: bool,
    owner_type_params: &'a [String],
    owner_name: &'a str,
    scope_id: ScopeId<'a>,
    indent: usize,
}

fn is_utility_name(name: &str) -> bool {
    matches!(name, "Partial" | "Required" | "Readonly" | "Pick" | "Omit")
}

fn is_utility_type_ref(ty: &TsType) -> bool {
    matches!(unwrap_parens(ty), TsType::Reference(r) if r.path.len() == 1 && is_utility_name(&r.path[0]))
}

/// Returns `true` for the TS autocomplete idiom `string & {}` (or `string & Record<never, never>`).
fn is_string_branded_intersection(ty: &TsType) -> bool {
    let TsType::Intersection(parts) = unwrap_parens(ty) else {
        return false;
    };
    let has_string = parts
        .iter()
        .any(|p| matches!(unwrap_parens(p), TsType::Primitive(TsPrimitive::String)));
    let rest_are_empty_objs = parts.iter().all(|p| match unwrap_parens(p) {
        TsType::Primitive(TsPrimitive::String) => true,
        TsType::Object(ms) => ms.is_empty(),
        TsType::Reference(r) if r.path.len() == 1 && r.path[0] == "Record" => true,
        _ => false,
    });
    has_string && rest_are_empty_objs
}

/// Extracts a pure string-literal union with `>= 2` distinct string literals (optionally nullable).
///
/// Mixed unions like `'auto' | string` or `'auto' | (string & {})` or template literal unions
/// return `None` so they stay `&str` / `JsString`.
fn extract_string_literal_union(ty: &TsType) -> Option<(Vec<String>, bool)> {
    let TsType::Union(members) = unwrap_parens(ty) else {
        return None;
    };
    let mut flat = Vec::new();
    flatten_union(members, &mut flat);

    let mut has_nullish = false;
    let mut seen = HashSet::new();
    let mut literals = Vec::new();
    for m in flat {
        match m {
            TsType::Primitive(TsPrimitive::Null | TsPrimitive::Undefined) => {
                has_nullish = true;
            }
            TsType::Literal(TsLiteral::String(s)) => {
                if seen.insert(s.clone()) {
                    literals.push(s.clone());
                }
            }
            _ => return None,
        }
    }
    if literals.len() >= 2 {
        Some((literals, has_nullish))
    } else {
        None
    }
}

/// Converts an arbitrary TS string literal into a unique, valid PascalCase Rust enum variant ident.
fn string_literal_to_variant_ident(lit: &str, used: &mut HashSet<String>) -> String {
    let base = if lit.is_empty() {
        "Empty".to_owned()
    } else {
        let mut pascal = String::with_capacity(lit.len() + 2);
        let mut new_word = true;
        for ch in lit.chars() {
            if ch.is_ascii_alphanumeric() {
                if new_word {
                    pascal.push(ch.to_ascii_uppercase());
                    new_word = false;
                } else {
                    pascal.push(ch);
                }
            } else {
                new_word = true;
            }
        }
        if pascal.is_empty() {
            match lit {
                "*" => "Star".to_owned(),
                "+" => "Plus".to_owned(),
                "-" => "Minus".to_owned(),
                "/" => "Slash".to_owned(),
                "." => "Dot".to_owned(),
                "_" => "Underscore".to_owned(),
                _ => "Symbol".to_owned(),
            }
        } else {
            if pascal.as_bytes()[0].is_ascii_digit() {
                pascal.insert(0, 'V');
            }
            if is_rust_non_raw_keyword(&pascal) || is_rust_raw_keyword(&pascal) {
                pascal.push('_');
            }
            pascal
        }
    };

    if used.insert(base.clone()) {
        return base;
    }
    let mut n = 2usize;
    loop {
        let candidate = format!("{base}{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

fn strip_undefined(ty: &TsType) -> TsType {
    match unwrap_parens(ty) {
        TsType::Union(members) => {
            let mut flat = Vec::new();
            flatten_union(members, &mut flat);
            let remaining: Vec<TsType> = flat
                .into_iter()
                .filter(|t| !matches!(t, TsType::Primitive(TsPrimitive::Undefined)))
                .cloned()
                .collect();
            match remaining.len() {
                0 => TsType::Primitive(TsPrimitive::Never),
                1 => remaining.into_iter().next().expect("checked len == 1"),
                _ => TsType::Union(remaining),
            }
        }
        other => other.clone(),
    }
}

fn build_type_param_subst(
    type_params: &[TsTypeParam],
    type_args: &[TsType],
) -> Option<HashMap<String, TsType>> {
    if type_params.is_empty() {
        return Some(HashMap::new());
    }
    let mut subst = HashMap::new();
    for (idx, tp) in type_params.iter().enumerate() {
        if let Some(arg) = type_args.get(idx) {
            subst.insert(tp.name.clone(), arg.clone());
        } else if let Some(def) = &tp.default {
            subst.insert(tp.name.clone(), def.clone());
        } else {
            return None;
        }
    }
    Some(subst)
}

fn instantiate_type_alias(alias: &TsTypeAlias, type_args: &[TsType]) -> Option<TsType> {
    let subst = build_type_param_subst(&alias.type_params, type_args)?;
    if subst.is_empty() {
        Some(alias.ty.clone())
    } else {
        Some(substitute_type(&alias.ty, &subst))
    }
}

fn type_param_ref(name: String) -> TsType {
    TsType::Reference(TsTypeRef {
        path: vec![name],
        type_args: Vec::new(),
    })
}

fn shadow_subst<'a>(
    subst: &'a HashMap<String, TsType>,
    type_params: &[TsTypeParam],
) -> Option<Cow<'a, HashMap<String, TsType>>> {
    if subst.is_empty() {
        return None;
    }
    if !type_params.iter().any(|tp| subst.contains_key(&tp.name)) {
        return Some(Cow::Borrowed(subst));
    }
    let mut local = subst.clone();
    for tp in type_params {
        local.remove(&tp.name);
    }
    (!local.is_empty()).then_some(Cow::Owned(local))
}

fn substitute_param(p: &TsParam, subst: &HashMap<String, TsType>) -> TsParam {
    TsParam {
        name: p.name.clone(),
        ty: substitute_type(&p.ty, subst),
        kind: p.kind,
    }
}

fn substitute_type(ty: &TsType, subst: &HashMap<String, TsType>) -> TsType {
    match ty {
        TsType::Reference(r) if r.path.len() == 1 && r.type_args.is_empty() => {
            if let Some(replacement) = subst.get(&r.path[0]) {
                replacement.clone()
            } else {
                ty.clone()
            }
        }
        TsType::Reference(r) => TsType::Reference(substitute_type_ref(r, subst)),
        TsType::Array(inner) => TsType::Array(Box::new(substitute_type(inner, subst))),
        TsType::Parenthesized(inner) => {
            TsType::Parenthesized(Box::new(substitute_type(inner, subst)))
        }
        TsType::Tuple(elems) => {
            TsType::Tuple(elems.iter().map(|e| substitute_type(e, subst)).collect())
        }
        TsType::Union(elems) => {
            TsType::Union(elems.iter().map(|e| substitute_type(e, subst)).collect())
        }
        TsType::Intersection(elems) => {
            TsType::Intersection(elems.iter().map(|e| substitute_type(e, subst)).collect())
        }
        TsType::Object(members) => TsType::Object(
            members
                .iter()
                .map(|m| substitute_iface_member(m, subst))
                .collect(),
        ),
        TsType::Function {
            type_params,
            params,
            return_type,
        } => {
            let Some(local_subst) = shadow_subst(subst, type_params) else {
                return ty.clone();
            };
            TsType::Function {
                type_params: type_params.clone(),
                params: params
                    .iter()
                    .map(|p| substitute_param(p, &local_subst))
                    .collect(),
                return_type: Box::new(substitute_type(return_type, &local_subst)),
            }
        }
        TsType::Constructor {
            type_params,
            params,
            return_type,
        } => {
            let Some(local_subst) = shadow_subst(subst, type_params) else {
                return ty.clone();
            };
            TsType::Constructor {
                type_params: type_params.clone(),
                params: params
                    .iter()
                    .map(|p| substitute_param(p, &local_subst))
                    .collect(),
                return_type: Box::new(substitute_type(return_type, &local_subst)),
            }
        }
        TsType::TypePredicate(TypePredicate::Is(inner)) => {
            TsType::TypePredicate(TypePredicate::Is(Box::new(substitute_type(inner, subst))))
        }
        TsType::TypePredicate(TypePredicate::Asserts(Some(inner))) => TsType::TypePredicate(
            TypePredicate::Asserts(Some(Box::new(substitute_type(inner, subst)))),
        ),
        _ => ty.clone(),
    }
}

fn substitute_type_ref(r: &TsTypeRef, subst: &HashMap<String, TsType>) -> TsTypeRef {
    TsTypeRef {
        path: r.path.clone(),
        type_args: r
            .type_args
            .iter()
            .map(|a| substitute_type(a, subst))
            .collect(),
    }
}

fn substitute_iface_member(
    member: &TsInterfaceMember,
    subst: &HashMap<String, TsType>,
) -> TsInterfaceMember {
    match member {
        TsInterfaceMember::Property {
            doc,
            name,
            ty,
            optional,
            readonly,
        } => TsInterfaceMember::Property {
            doc: doc.clone(),
            name: name.clone(),
            ty: substitute_type(ty, subst),
            optional: *optional,
            readonly: *readonly,
        },
        TsInterfaceMember::Method {
            doc,
            name,
            type_params,
            params,
            return_type,
            optional,
        } => {
            let Some(local_subst) = shadow_subst(subst, type_params) else {
                return member.clone();
            };
            TsInterfaceMember::Method {
                doc: doc.clone(),
                name: name.clone(),
                type_params: type_params.clone(),
                params: params
                    .iter()
                    .map(|p| substitute_param(p, &local_subst))
                    .collect(),
                return_type: return_type
                    .as_ref()
                    .map(|r| substitute_type(r, &local_subst)),
                optional: *optional,
            }
        }
        TsInterfaceMember::IndexSignature {
            doc,
            key_name,
            key_type,
            value_type,
            readonly,
        } => TsInterfaceMember::IndexSignature {
            doc: doc.clone(),
            key_name: key_name.clone(),
            key_type: substitute_type(key_type, subst),
            value_type: substitute_type(value_type, subst),
            readonly: *readonly,
        },
        other => other.clone(),
    }
}

fn substitute_class_member(
    member: &TsClassMember,
    subst: &HashMap<String, TsType>,
) -> TsClassMember {
    match member {
        TsClassMember::Constructor { doc, params } => TsClassMember::Constructor {
            doc: doc.clone(),
            params: params.iter().map(|p| substitute_param(p, subst)).collect(),
        },
        TsClassMember::Property {
            doc,
            name,
            ty,
            optional,
            readonly,
            is_static,
        } => TsClassMember::Property {
            doc: doc.clone(),
            name: name.clone(),
            ty: substitute_type(ty, subst),
            optional: *optional,
            readonly: *readonly,
            is_static: *is_static,
        },
        TsClassMember::Getter {
            doc,
            name,
            ty,
            is_static,
        } => TsClassMember::Getter {
            doc: doc.clone(),
            name: name.clone(),
            ty: substitute_type(ty, subst),
            is_static: *is_static,
        },
        TsClassMember::Setter {
            doc,
            name,
            param,
            is_static,
        } => TsClassMember::Setter {
            doc: doc.clone(),
            name: name.clone(),
            param: substitute_param(param, subst),
            is_static: *is_static,
        },
        TsClassMember::Method {
            doc,
            name,
            type_params,
            params,
            return_type,
            is_static,
        } => {
            let Some(local_subst) = shadow_subst(subst, type_params) else {
                return member.clone();
            };
            TsClassMember::Method {
                doc: doc.clone(),
                name: name.clone(),
                type_params: type_params.clone(),
                params: params
                    .iter()
                    .map(|p| substitute_param(p, &local_subst))
                    .collect(),
                return_type: return_type
                    .as_ref()
                    .map(|r| substitute_type(r, &local_subst)),
                is_static: *is_static,
            }
        }
        TsClassMember::IndexSignature {
            doc,
            key_name,
            key_type,
            value_type,
            readonly,
        } => TsClassMember::IndexSignature {
            doc: doc.clone(),
            key_name: key_name.clone(),
            key_type: substitute_type(key_type, subst),
            value_type: substitute_type(value_type, subst),
            readonly: *readonly,
        },
    }
}

fn insert_or_override_member(
    combined: &mut Vec<TsInterfaceMember>,
    seen_idx: &mut HashMap<String, usize>,
    member: TsInterfaceMember,
) {
    let key = match &member {
        TsInterfaceMember::Property { name, .. } | TsInterfaceMember::Method { name, .. } => {
            Some(name.clone())
        }
        _ => None,
    };
    if let Some(k) = key {
        if let Some(&prev) = seen_idx.get(&k) {
            combined[prev] = member;
        } else {
            seen_idx.insert(k, combined.len());
            combined.push(member);
        }
    } else {
        combined.push(member);
    }
}

fn has_construct_signature(members: &[TsInterfaceMember]) -> bool {
    members
        .iter()
        .any(|m| matches!(m, TsInterfaceMember::ConstructSignature { .. }))
}

fn merge_ctor_interface_into_class(
    target: &mut TsClass,
    ctor_members: &[TsInterfaceMember],
    same_as_instance: bool,
) {
    for member in ctor_members {
        match member {
            TsInterfaceMember::ConstructSignature { params, .. } => {
                target.members.push(TsClassMember::Constructor {
                    doc: None,
                    params: params.clone(),
                });
            }
            TsInterfaceMember::Property {
                doc,
                name,
                ty,
                optional,
                readonly,
            } if !same_as_instance && name != "prototype" => {
                target.members.push(TsClassMember::Property {
                    doc: doc.clone(),
                    name: name.clone(),
                    ty: ty.clone(),
                    optional: *optional,
                    readonly: *readonly,
                    is_static: true,
                });
            }
            TsInterfaceMember::Method {
                doc,
                name,
                type_params,
                params,
                return_type,
                ..
            } if !same_as_instance => {
                target.members.push(TsClassMember::Method {
                    doc: doc.clone(),
                    name: name.clone(),
                    type_params: type_params.clone(),
                    params: params.clone(),
                    return_type: return_type.clone(),
                    is_static: true,
                });
            }
            _ => {}
        }
    }
}

fn map_mires_web_type(ts_name: &str) -> Option<&'static str> {
    Some(match ts_name {
        "Window" => "mires_web::Window",
        "Location" => "mires_web::Location",
        "Document" => "mires_web::Document",
        "Node" => "mires_web::Node",
        "Text" => "mires_web::Text",
        "Comment" => "mires_web::Comment",
        "Element" | "HTMLElement" | "SVGElement" => "mires_web::Element",
        "HTMLInputElement" | "HtmlInputElement" => "mires_web::HtmlInputElement",
        "HTMLTextAreaElement" | "HtmlTextAreaElement" => "mires_web::HtmlTextAreaElement",
        "HTMLSelectElement" | "HtmlSelectElement" => "mires_web::HtmlSelectElement",
        "HTMLFormElement" | "HtmlFormElement" => "mires_web::HtmlFormElement",
        "HTMLCanvasElement" | "HtmlCanvasElement" => "mires_web::HtmlCanvasElement",
        "CanvasRenderingContext2D" => "mires_web::CanvasRenderingContext2D",
        "ImageData" => "mires_web::ImageData",
        "DOMTokenList" | "DomTokenList" => "mires_web::DomTokenList",
        "CSSStyleDeclaration" | "CssStyleDeclaration" => "mires_web::CssStyleDeclaration",
        "DOMRect" | "DOMRectReadOnly" | "DomRect" => "mires_web::DomRect",
        "NodeList" | "NodeListOf" => "mires_web::NodeList",
        "HTMLCollection" | "HTMLCollectionOf" | "HtmlCollection" => "mires_web::HtmlCollection",
        "Event" => "mires_web::Event",
        "MouseEvent" => "mires_web::MouseEvent",
        "PointerEvent" => "mires_web::PointerEvent",
        "KeyboardEvent" => "mires_web::KeyboardEvent",
        "InputEvent" => "mires_web::InputEvent",
        "Response" => "mires_web::Response",
        "Headers" => "mires_web::Headers",
        "Storage" => "mires_web::Storage",
        "History" => "mires_web::History",
        _ => return None,
    })
}

fn is_object_interface_alias(ty: &TsType) -> bool {
    extract_object_interface_parts(ty).is_some()
}

/// Recognizes `type Foo = { ... }` and `type Foo = Base1 & Base2 & { ... }` so they emit as
/// `#[js_interface]` structs rather than opaque `JsObject` / `JsValue` aliases.
fn extract_object_interface_parts(ty: &TsType) -> Option<(Vec<TsTypeRef>, Vec<TsInterfaceMember>)> {
    match unwrap_parens(ty) {
        TsType::Object(members) => Some((Vec::new(), members.clone())),
        TsType::Intersection(parts) => {
            let mut bases = Vec::new();
            let mut members = Vec::new();
            let mut saw_object = false;
            for part in parts {
                match unwrap_parens(part) {
                    TsType::Reference(r) => bases.push(r.clone()),
                    TsType::Object(ms) => {
                        saw_object = true;
                        members.extend(ms.iter().cloned());
                    }
                    _ => return None,
                }
            }
            if saw_object {
                Some((bases, members))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn describe_literal_union(ty: &TsType) -> Option<String> {
    let TsType::Union(members) = unwrap_parens(ty) else {
        return None;
    };
    let mut flat = Vec::new();
    flatten_union(members, &mut flat);
    let mut labels = Vec::new();
    for m in flat {
        match m {
            TsType::Literal(TsLiteral::String(s)) => labels.push(format!("\"{s}\"")),
            TsType::Literal(TsLiteral::Number(n)) => labels.push(n.clone()),
            TsType::Literal(TsLiteral::Boolean(b)) => labels.push(b.to_string()),
            _ => return None,
        }
    }
    if labels.is_empty() {
        None
    } else {
        Some(format!(
            "TypeScript literal union: `{}`.",
            labels.join(" | ")
        ))
    }
}

fn unwrap_parens(mut ty: &TsType) -> &TsType {
    while let TsType::Parenthesized(inner) = ty {
        ty = inner;
    }
    ty
}

fn flatten_union<'a>(members: &'a [TsType], out: &mut Vec<&'a TsType>) {
    for member in members {
        match unwrap_parens(member) {
            TsType::Union(nested) => flatten_union(nested, out),
            other => out.push(other),
        }
    }
}

fn strip_nullish(ty: &TsType) -> TsType {
    match unwrap_parens(ty) {
        TsType::Union(members) => {
            let mut flat = Vec::new();
            flatten_union(members, &mut flat);
            let remaining: Vec<TsType> = flat
                .into_iter()
                .filter(|t| {
                    !matches!(
                        t,
                        TsType::Primitive(TsPrimitive::Null | TsPrimitive::Undefined)
                    )
                })
                .cloned()
                .collect();
            match remaining.len() {
                0 => TsType::Primitive(TsPrimitive::Never),
                1 => remaining.into_iter().next().expect("checked len == 1"),
                _ => TsType::Union(remaining),
            }
        }
        other => other.clone(),
    }
}

fn merge_interface_into_interface(target: &mut TsInterface, extra: &TsInterface) {
    if target.doc.is_none() {
        target.doc.clone_from(&extra.doc);
    }
    if extra.type_params.len() > target.type_params.len() {
        target.type_params.clone_from(&extra.type_params);
    }
    target.extends.extend(extra.extends.iter().cloned());
    target.members.extend(extra.members.iter().cloned());
}

fn merge_interface_into_class(target: &mut TsClass, iface: &TsInterface) {
    if target.doc.is_none() {
        target.doc.clone_from(&iface.doc);
    }
    for member in &iface.members {
        match member {
            TsInterfaceMember::Property {
                doc,
                name,
                ty,
                optional,
                readonly,
            } => {
                target.members.push(TsClassMember::Property {
                    doc: doc.clone(),
                    name: name.clone(),
                    ty: ty.clone(),
                    optional: *optional,
                    readonly: *readonly,
                    is_static: false,
                });
            }
            TsInterfaceMember::Method {
                doc,
                name,
                type_params,
                params,
                return_type,
                ..
            } => {
                target.members.push(TsClassMember::Method {
                    doc: doc.clone(),
                    name: name.clone(),
                    type_params: type_params.clone(),
                    params: params.clone(),
                    return_type: return_type.clone(),
                    is_static: false,
                });
            }
            TsInterfaceMember::IndexSignature {
                doc,
                key_name,
                key_type,
                value_type,
                readonly,
            } => {
                target.members.push(TsClassMember::IndexSignature {
                    doc: doc.clone(),
                    key_name: key_name.clone(),
                    key_type: key_type.clone(),
                    value_type: value_type.clone(),
                    readonly: *readonly,
                });
            }
            TsInterfaceMember::CallSignature { .. }
            | TsInterfaceMember::ConstructSignature { .. } => {}
        }
    }
}

fn collect_scope_dependencies(
    scope: &MergedScope,
    defined: &mut HashSet<String>,
    deps: &mut HashMap<String, Vec<String>>,
) {
    for decl in &scope.decls {
        match decl {
            ScopedDecl::Function(f) => {
                defined.insert(f.name.clone());
                let entry = deps.entry(f.name.clone()).or_default();
                collect_type_params_deps(&f.type_params, entry);
                for p in &f.params {
                    collect_type_deps(&p.ty, entry);
                }
                if let Some(ret) = &f.return_type {
                    collect_type_deps(ret, entry);
                }
            }
            ScopedDecl::Const(c) => {
                defined.insert(c.name.clone());
                let entry = deps.entry(c.name.clone()).or_default();
                collect_type_deps(&c.ty, entry);
            }
            ScopedDecl::Class(cls) => {
                defined.insert(cls.name.clone());
                let entry = deps.entry(cls.name.clone()).or_default();
                collect_type_params_deps(&cls.type_params, entry);
                if let Some(ext) = &cls.extends {
                    collect_type_ref_deps(ext, entry);
                }
                for imp in &cls.implements {
                    collect_type_ref_deps(imp, entry);
                }
                for m in &cls.members {
                    collect_class_member_deps(m, entry);
                }
            }
            ScopedDecl::Interface(iface) => {
                defined.insert(iface.name.clone());
                let entry = deps.entry(iface.name.clone()).or_default();
                collect_type_params_deps(&iface.type_params, entry);
                for ext in &iface.extends {
                    collect_type_ref_deps(ext, entry);
                }
                for m in &iface.members {
                    collect_iface_member_deps(m, entry);
                }
            }
            ScopedDecl::TypeAlias(alias) => {
                defined.insert(alias.name.clone());
                let entry = deps.entry(alias.name.clone()).or_default();
                collect_type_params_deps(&alias.type_params, entry);
                collect_type_deps(&alias.ty, entry);
            }
            ScopedDecl::Enum(e) => {
                defined.insert(e.name.clone());
            }
            ScopedDecl::Namespace(ns) => {
                let head = ns.name.split('.').next().unwrap_or(&ns.name).to_owned();
                defined.insert(ns.name.clone());
                defined.insert(head.clone());
                let entry = deps.entry(head).or_default();
                collect_merged_scope_deps(&ns.scope, entry);
            }
        }
    }
}

fn collect_merged_scope_deps(scope: &MergedScope, out: &mut Vec<String>) {
    for decl in &scope.decls {
        match decl {
            ScopedDecl::Function(f) => {
                collect_type_params_deps(&f.type_params, out);
                for p in &f.params {
                    collect_type_deps(&p.ty, out);
                }
                if let Some(ret) = &f.return_type {
                    collect_type_deps(ret, out);
                }
            }
            ScopedDecl::Const(c) => collect_type_deps(&c.ty, out),
            ScopedDecl::Class(cls) => {
                collect_type_params_deps(&cls.type_params, out);
                if let Some(ext) = &cls.extends {
                    collect_type_ref_deps(ext, out);
                }
                for imp in &cls.implements {
                    collect_type_ref_deps(imp, out);
                }
                for m in &cls.members {
                    collect_class_member_deps(m, out);
                }
            }
            ScopedDecl::Interface(iface) => {
                collect_type_params_deps(&iface.type_params, out);
                for ext in &iface.extends {
                    collect_type_ref_deps(ext, out);
                }
                for m in &iface.members {
                    collect_iface_member_deps(m, out);
                }
            }
            ScopedDecl::TypeAlias(alias) => {
                collect_type_params_deps(&alias.type_params, out);
                collect_type_deps(&alias.ty, out);
            }
            ScopedDecl::Namespace(ns) => collect_merged_scope_deps(&ns.scope, out),
            ScopedDecl::Enum(_) => {}
        }
    }
}

/// Collects all named type references reachable from a single [`DtsItem`].
pub(crate) fn collect_item_type_refs(item: &DtsItem, out: &mut Vec<String>) {
    collect_items_deps(std::slice::from_ref(item), out);
}

fn collect_items_deps(items: &[DtsItem], out: &mut Vec<String>) {
    for item in items {
        match item {
            DtsItem::Function(f) => {
                collect_type_params_deps(&f.type_params, out);
                for p in &f.params {
                    collect_type_deps(&p.ty, out);
                }
                if let Some(ret) = &f.return_type {
                    collect_type_deps(ret, out);
                }
            }
            DtsItem::Const(c) => collect_type_deps(&c.ty, out),
            DtsItem::Class(cls) => {
                collect_type_params_deps(&cls.type_params, out);
                if let Some(ext) = &cls.extends {
                    collect_type_ref_deps(ext, out);
                }
                for m in &cls.members {
                    collect_class_member_deps(m, out);
                }
            }
            DtsItem::Interface(iface) => {
                collect_type_params_deps(&iface.type_params, out);
                for ext in &iface.extends {
                    collect_type_ref_deps(ext, out);
                }
                for m in &iface.members {
                    collect_iface_member_deps(m, out);
                }
            }
            DtsItem::TypeAlias(alias) => {
                collect_type_params_deps(&alias.type_params, out);
                collect_type_deps(&alias.ty, out);
            }
            DtsItem::Namespace(ns) => collect_items_deps(&ns.items, out),
            DtsItem::Module(m) => collect_items_deps(&m.items, out),
            DtsItem::Global(items) => collect_items_deps(items, out),
            DtsItem::Enum(_) => {}
        }
    }
}

fn collect_type_params_deps(params: &[TsTypeParam], out: &mut Vec<String>) {
    for tp in params {
        if let Some(c) = &tp.constraint {
            collect_type_deps(c, out);
        }
        if let Some(d) = &tp.default {
            collect_type_deps(d, out);
        }
    }
}

fn collect_class_member_deps(member: &TsClassMember, out: &mut Vec<String>) {
    match member {
        TsClassMember::Constructor { params, .. } => {
            for p in params {
                collect_type_deps(&p.ty, out);
            }
        }
        TsClassMember::Property { ty, .. } | TsClassMember::Getter { ty, .. } => {
            collect_type_deps(ty, out);
        }
        TsClassMember::Setter { param, .. } => collect_type_deps(&param.ty, out),
        TsClassMember::Method {
            type_params,
            params,
            return_type,
            ..
        } => {
            collect_type_params_deps(type_params, out);
            for p in params {
                collect_type_deps(&p.ty, out);
            }
            if let Some(ret) = return_type {
                collect_type_deps(ret, out);
            }
        }
        TsClassMember::IndexSignature {
            key_type,
            value_type,
            ..
        } => {
            collect_type_deps(key_type, out);
            collect_type_deps(value_type, out);
        }
    }
}

fn collect_iface_member_deps(member: &TsInterfaceMember, out: &mut Vec<String>) {
    match member {
        TsInterfaceMember::Property { ty, .. } => collect_type_deps(ty, out),
        TsInterfaceMember::Method {
            type_params,
            params,
            return_type,
            ..
        }
        | TsInterfaceMember::CallSignature {
            type_params,
            params,
            return_type,
            ..
        }
        | TsInterfaceMember::ConstructSignature {
            type_params,
            params,
            return_type,
            ..
        } => {
            collect_type_params_deps(type_params, out);
            for p in params {
                collect_type_deps(&p.ty, out);
            }
            if let Some(ret) = return_type {
                collect_type_deps(ret, out);
            }
        }
        TsInterfaceMember::IndexSignature {
            key_type,
            value_type,
            ..
        } => {
            collect_type_deps(key_type, out);
            collect_type_deps(value_type, out);
        }
    }
}

fn collect_type_ref_deps(type_ref: &TsTypeRef, out: &mut Vec<String>) {
    if let Some(head) = type_ref.path.first() {
        out.push(head.clone());
    }
    for arg in &type_ref.type_args {
        collect_type_deps(arg, out);
    }
}

fn collect_type_deps(ty: &TsType, out: &mut Vec<String>) {
    match ty {
        TsType::Reference(r) => collect_type_ref_deps(r, out),
        TsType::Array(inner) | TsType::Parenthesized(inner) => collect_type_deps(inner, out),
        TsType::Tuple(elems) | TsType::Union(elems) | TsType::Intersection(elems) => {
            for e in elems {
                collect_type_deps(e, out);
            }
        }
        TsType::Function {
            type_params,
            params,
            return_type,
        }
        | TsType::Constructor {
            type_params,
            params,
            return_type,
        } => {
            collect_type_params_deps(type_params, out);
            for p in params {
                collect_type_deps(&p.ty, out);
            }
            collect_type_deps(return_type, out);
        }
        TsType::Object(members) => {
            for m in members {
                collect_iface_member_deps(m, out);
            }
        }
        TsType::TypePredicate(TypePredicate::Is(inner) | TypePredicate::Asserts(Some(inner))) => {
            collect_type_deps(inner, out);
        }
        TsType::Primitive(_)
        | TsType::Literal(_)
        | TsType::TemplateLiteral
        | TsType::TypePredicate(TypePredicate::Asserts(None))
        | TsType::This
        | TsType::Unknown(_) => {}
    }
}

fn is_prelude_collision_type_param(ident: &str) -> bool {
    matches!(
        ident,
        "Option"
            | "Result"
            | "String"
            | "Vec"
            | "Box"
            | "Error"
            | "Default"
            | "Copy"
            | "Clone"
            | "Send"
            | "Sync"
            | "Iterator"
            | "From"
            | "Into"
            | "TryFrom"
            | "TryInto"
            | "AsRef"
            | "AsMut"
            | "Drop"
            | "Fn"
            | "FnMut"
            | "FnOnce"
            | "Sized"
            | "Unpin"
            | "JsValue"
            | "JsString"
            | "JsObject"
            | "JsArray"
            | "JsFn"
            | "Promise"
            | "TypedPromise"
            | "JsUint8Array"
            | "HostBox"
            | "HostHandle"
            | "HostValue"
            | "ToJs"
            | "FromJs"
            | "Self"
    )
}

fn sanitize_generic_param_ident(raw: &str) -> String {
    let base = sanitize_type_ident(raw);
    if is_prelude_collision_type_param(&base) {
        format!("T{base}")
    } else {
        base
    }
}

fn sanitize_type_params_with_renames(
    params: &[TsTypeParam],
) -> (Vec<String>, HashMap<String, TsType>) {
    let mut out = Vec::with_capacity(params.len());
    let mut seen = HashSet::new();
    let mut renames = HashMap::new();
    for tp in params {
        let mut ident = sanitize_generic_param_ident(&tp.name);
        let base = ident.clone();
        let mut n = 2usize;
        while !seen.insert(ident.clone()) {
            ident = format!("{base}{n}");
            n += 1;
        }
        if ident != tp.name {
            renames.insert(tp.name.clone(), type_param_ref(ident.clone()));
        }
        out.push(ident);
    }
    (out, renames)
}

fn format_generics(params: &[String]) -> String {
    if params.is_empty() {
        String::new()
    } else {
        format!("<{}>", params.join(", "))
    }
}

fn format_extends_attr(bases: &[String]) -> Option<String> {
    match bases {
        [] => None,
        [single] => Some(format!("extends = {single}")),
        many => Some(format!("extends({})", many.join(", "))),
    }
}

fn qualify_js_name(prefix: Option<&str>, name: &str) -> String {
    match prefix {
        Some(p) if !p.is_empty() => format!("{p}.{name}"),
        _ => name.to_owned(),
    }
}

fn emit_doc_comment(out: &mut String, doc: Option<&str>, indent: usize) {
    let Some(doc) = doc else {
        return;
    };
    let trimmed = doc.trim();
    if trimmed.is_empty() {
        return;
    }
    let pad = " ".repeat(indent);
    let mut in_fence = false;
    for line in trimmed.lines() {
        let cleaned = line.trim_end();
        if cleaned.is_empty() {
            let _ = writeln!(out, "{pad}///");
        } else if cleaned.trim_start().starts_with("```") {
            if !in_fence && cleaned.trim() == "```" {
                // Prevent `rustdoc` from treating bare JSDoc code fences as Rust doctests.
                let _ = writeln!(out, "{pad}/// ```text");
            } else {
                let _ = writeln!(out, "{pad}/// {cleaned}");
            }
            in_fence = !in_fence;
        } else {
            let _ = writeln!(out, "{pad}/// {cleaned}");
        }
    }
}

fn is_js_ident(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || c == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

fn is_js_name(name: &str) -> bool {
    !name.is_empty() && name.split('.').all(is_js_ident)
}

fn escape_rust_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn strip_raw_prefix(ident: &str) -> &str {
    ident.strip_prefix("r#").unwrap_or(ident)
}

/// Allocates a unique free-function identifier inside `js_bindings!` without `r#` raw prefixes
/// (because `js_bindings!` generates `mod __mires_binding_{ident}`, which rejects `r#` idents).
fn allocate_unique_free_fn_ident(js_name: &str, used: &mut HashSet<String>) -> String {
    let first = sanitize_non_raw_snake_ident(js_name);
    if used.insert(first.clone()) {
        return first;
    }
    let mut n = 2usize;
    loop {
        let candidate = format!("{first}_{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

fn sanitize_non_raw_snake_ident(raw: &str) -> String {
    let ident = sanitize_snake_ident(raw);
    if let Some(stripped) = ident.strip_prefix("r#") {
        format!("{stripped}_")
    } else {
        ident
    }
}

fn allocate_unique_fn_ident(js_name: &str, used: &mut HashSet<String>) -> String {
    let first = sanitize_snake_ident(js_name);
    if used.insert(first.clone()) {
        return first;
    }
    let base = strip_raw_prefix(&first).to_owned();
    let mut n = 2usize;
    loop {
        let candidate = escape_rust_ident(&format!("{base}_{n}"));
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

fn allocate_unique_field_ident(js_name: &str, used: &mut HashSet<String>) -> String {
    let first = sanitize_snake_ident(js_name);
    if !used.contains(&first) {
        used.insert(first.clone());
        return first;
    }
    let base = strip_raw_prefix(&first).to_owned();
    let prop_candidate = escape_rust_ident(&format!("{base}_prop"));
    if used.insert(prop_candidate.clone()) {
        return prop_candidate;
    }
    let mut n = 2usize;
    loop {
        let candidate = escape_rust_ident(&format!("{base}_{n}"));
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

fn allocate_unique_const_ident(js_name: &str, used: &mut HashSet<String>) -> String {
    let first = to_screaming_snake(js_name);
    if used.insert(first.clone()) {
        return first;
    }
    let mut n = 2usize;
    loop {
        let candidate = format!("{first}_{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

fn sanitize_param_ident(raw: &str, idx: usize) -> String {
    let cleaned = sanitize_snake_ident(raw);
    if cleaned == "_" || cleaned.is_empty() {
        format!("arg{idx}")
    } else {
        cleaned
    }
}

/// Converts a JS identifier or property key into a valid Rust `snake_case` identifier.
pub(crate) fn sanitize_snake_ident(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cleaned.push(ch);
        } else if ch == '$' {
            if !cleaned.is_empty() && !cleaned.ends_with('_') {
                cleaned.push('_');
            }
            cleaned.push_str("dollar");
        } else if !cleaned.is_empty() && !cleaned.ends_with('_') {
            cleaned.push('_');
        }
    }

    let snake = camel_to_snake(&cleaned);
    let trimmed = snake.trim_end_matches('_');
    let mut ident = if trimmed.is_empty() {
        "_item".to_owned()
    } else {
        trimmed.to_owned()
    };

    if ident.as_bytes()[0].is_ascii_digit() {
        ident.insert(0, '_');
    }
    if ident == "_" {
        return "_value".to_owned();
    }
    escape_rust_ident(&ident)
}

fn class_rust_ident(raw: &str) -> String {
    if raw == "default" {
        "DefaultExport".to_owned()
    } else {
        sanitize_type_ident(raw)
    }
}

/// Sanitizes a JS type / class / interface / generic name into a valid Rust type identifier.
///
/// Appends `_` instead of `r#` for Rust keywords so `#[js_interface]` can safely synthesize
/// `{Ident}Builder` without panicking in `format_ident!`.
pub(crate) fn sanitize_type_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else if ch == '$' {
            out.push_str("Dollar");
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        return "JsType".to_owned();
    }
    if out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, 'T');
    }
    if is_rust_non_raw_keyword(&out) || is_rust_raw_keyword(&out) {
        out.push('_');
    }
    out
}

fn to_screaming_snake(raw: &str) -> String {
    let snake = strip_raw_prefix(&sanitize_snake_ident(raw)).to_ascii_uppercase();
    if snake.is_empty() {
        "VALUE".to_owned()
    } else if is_rust_non_raw_keyword(&snake) || is_rust_raw_keyword(&snake) {
        format!("{snake}_")
    } else {
        snake
    }
}

fn camel_to_snake(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len() + 4);
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_uppercase() {
            let prev = i.checked_sub(1).map(|p| bytes[p]);
            let next = bytes.get(i + 1).copied();
            let boundary = match prev {
                Some(p) if p.is_ascii_lowercase() || p.is_ascii_digit() => true,
                Some(p)
                    if p.is_ascii_uppercase() && next.is_some_and(|n| n.is_ascii_lowercase()) =>
                {
                    true
                }
                _ => false,
            };
            if boundary && !out.is_empty() && !out.ends_with('_') {
                out.push('_');
            }
            out.push(b.to_ascii_lowercase() as char);
        } else {
            out.push(b as char);
        }
    }
    out
}

/// Mirrors `mires_marker_abi::export::RenameRule::CamelCase` for `#[js_interface]`.
fn snake_to_camel(ident: &str) -> String {
    let leading = ident.bytes().take_while(|&b| b == b'_').count();
    let rest = &ident[leading..];
    if rest.is_empty() {
        return ident.to_owned();
    }
    let trailing = rest.bytes().rev().take_while(|&b| b == b'_').count();
    let core = &rest[..rest.len() - trailing];

    let mut out = String::with_capacity(ident.len());
    out.push_str(&ident[..leading]);
    let mut first = true;
    for part in core.split('_') {
        if part.is_empty() {
            continue;
        }
        if first {
            out.push_str(part);
            first = false;
        } else {
            let mut chars = part.chars();
            if let Some(c) = chars.next() {
                out.push(c.to_ascii_uppercase());
                out.push_str(chars.as_str());
            }
        }
    }
    out.push_str(&rest[rest.len() - trailing..]);
    out
}

fn escape_rust_ident(ident: &str) -> String {
    if is_rust_non_raw_keyword(ident) {
        format!("{ident}_")
    } else if is_rust_raw_keyword(ident) {
        format!("r#{ident}")
    } else {
        ident.to_owned()
    }
}

fn is_rust_non_raw_keyword(ident: &str) -> bool {
    matches!(ident, "self" | "Self" | "super" | "crate")
}

fn is_rust_raw_keyword(ident: &str) -> bool {
    matches!(
        ident,
        "as" | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "static"
            | "struct"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "abstract"
            | "become"
            | "box"
            | "do"
            | "final"
            | "gen"
            | "macro"
            | "override"
            | "priv"
            | "try"
            | "typeof"
            | "unsized"
            | "virtual"
            | "yield"
    )
}

fn parse_ts_int(raw: &str) -> Result<i64, ()> {
    let cleaned = raw.trim().replace('_', "");
    let (neg, rest) = match cleaned.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, cleaned.as_str()),
    };
    let val = if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).map_err(|_| ())?
    } else if let Some(bin) = rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
        i64::from_str_radix(bin, 2).map_err(|_| ())?
    } else if let Some(oct) = rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
        i64::from_str_radix(oct, 8).map_err(|_| ())?
    } else {
        rest.parse::<i64>().map_err(|_| ())?
    };
    Ok(if neg { -val } else { val })
}

fn format_f64_literal(raw: &str) -> String {
    if let Ok(int_val) = parse_ts_int(raw) {
        return format!("{int_val}.0");
    }
    let cleaned = raw.trim().replace('_', "");
    if let Ok(f) = cleaned.parse::<f64>() {
        if f.fract() == 0.0
            && !cleaned.contains('.')
            && !cleaned.contains('e')
            && !cleaned.contains('E')
        {
            format!("{cleaned}.0")
        } else {
            cleaned
        }
    } else {
        "0.0".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_type_structural_predicates_and_rendering() {
        let opt = RustType::js_string().option_wrap();
        assert!(opt.is_option());
        assert_eq!(opt.to_string(), "Option<JsString>");
        // Idempotent option wrapping and Unit -> Option<JsValue> fallback.
        assert_eq!(opt.clone().option_wrap(), opt);
        assert_eq!(RustType::Unit.option_wrap().to_string(), "Option<JsValue>");

        // Shadow-aware rendering qualifies prelude and mires types cleanly.
        assert_eq!(
            opt.render(&|id| matches!(id, "Option" | "JsString")),
            "::core::option::Option<::mires::JsString>"
        );

        let arr = RustType::JsArray(Box::new(RustType::GenericParam("T".to_owned())));
        assert!(arr.is_js_array());
        assert!(arr.mentions_param("T"));
        assert!(!arr.mentions_param("U"));
        assert_eq!(arr.to_string(), "JsArray<T>");

        let prom = RustType::TypedPromise(Box::new(RustType::Primitive(RustPrimitive::F64)));
        assert!(prom.is_typed_promise());
        assert_eq!(prom.to_string(), "TypedPromise<f64>");

        // `mentions_param` never falsely matches type/module path segments like `ns::T`.
        let qualified = RustType::Named {
            path: "ns::T".to_owned(),
            args: vec![RustType::GenericParam("U".to_owned())],
        };
        assert!(!qualified.mentions_param("T"));
        assert!(qualified.mentions_param("U"));

        // `JsFn` renders 0-, 1-, and multi-arg tuple signatures accurately.
        let fn0 = RustType::JsFn {
            args: vec![],
            ret: Box::new(RustType::Unit),
        };
        let fn1 = RustType::JsFn {
            args: vec![RustType::Primitive(RustPrimitive::F64)],
            ret: Box::new(RustType::Primitive(RustPrimitive::Bool)),
        };
        let fn2 = RustType::JsFn {
            args: vec![
                RustType::GenericParam("A".to_owned()),
                RustType::js_string(),
            ],
            ret: Box::new(RustType::GenericParam("B".to_owned())),
        };
        assert_eq!(fn0.to_string(), "JsFn<(), ()>");
        assert_eq!(fn1.to_string(), "JsFn<(f64,), bool>");
        assert_eq!(fn2.to_string(), "JsFn<(A, JsString), B>");
        assert!(fn2.mentions_param("A") && fn2.mentions_param("B"));
    }

    #[test]
    fn substitute_type_respects_function_type_param_shadowing() {
        let mut subst = HashMap::new();
        subst.insert("T".to_owned(), type_param_ref("TReplaced".to_owned()));
        subst.insert("U".to_owned(), type_param_ref("UReplaced".to_owned()));

        let fn_ty = TsType::Function {
            type_params: vec![TsTypeParam {
                name: "T".to_owned(),
                constraint: None,
                default: None,
            }],
            params: vec![
                TsParam {
                    name: "a".to_owned(),
                    ty: type_param_ref("T".to_owned()),
                    kind: ParamKind::Required,
                },
                TsParam {
                    name: "b".to_owned(),
                    ty: type_param_ref("U".to_owned()),
                    kind: ParamKind::Required,
                },
            ],
            return_type: Box::new(type_param_ref("T".to_owned())),
        };

        let TsType::Function {
            params,
            return_type,
            ..
        } = substitute_type(&fn_ty, &subst)
        else {
            panic!("expected TsType::Function");
        };
        // Shadowed `T` stays `T`; outer `U` is substituted to `UReplaced`.
        assert!(matches!(&params[0].ty, TsType::Reference(r) if r.path == ["T"]));
        assert!(matches!(&params[1].ty, TsType::Reference(r) if r.path == ["UReplaced"]));
        assert!(matches!(return_type.as_ref(), TsType::Reference(r) if r.path == ["T"]));
    }
}
