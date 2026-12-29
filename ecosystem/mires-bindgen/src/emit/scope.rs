//! Scope partitioning, declaration merging, symbol tables, and `--include` filtering.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    DtsFile, DtsItem, ExportKind, TsClass, TsConst, TsEnum, TsFunction, TsInterface, TsNamespace,
    TsType, TsTypeAlias,
};
use crate::{BindgenOptions, ImportMode};

use super::deps::collect_scope_dependencies;
use super::rust_type::RustType;
use super::ts_ops::{
    has_construct_signature, merge_ctor_interface_into_class, merge_interface_into_class,
    merge_interface_into_interface, unwrap_parens, CtorStaticHandling,
};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum ScopeId<'a> {
    Root,
    Namespace(&'a str),
}

impl<'a> ScopeId<'a> {
    pub(super) fn as_option(self) -> Option<&'a str> {
        match self {
            Self::Root => None,
            Self::Namespace(ns) => Some(ns),
        }
    }

    pub(super) fn to_owned_key(self) -> Option<String> {
        self.as_option().map(str::to_owned)
    }

    pub(super) fn child_ns_key(self, child_name: &str) -> String {
        match self {
            Self::Root => child_name.to_owned(),
            Self::Namespace(parent) => format!("{parent}.{child_name}"),
        }
    }

    /// Walks from the current namespace upward through enclosing namespaces (e.g. `"a.b.c"`,
    /// `"a.b"`, `"a"`), yielding each ancestor namespace key before `Root`.
    pub(super) fn ancestor_namespaces(self) -> impl Iterator<Item = &'a str> {
        let mut next = self.as_option();
        std::iter::from_fn(move || {
            let cur = next?;
            next = cur.rfind('.').map(|dot| &cur[..dot]);
            Some(cur)
        })
    }
}

/// Template for inlining a `pub type` alias inside `#[js_interface]` fields and React props
/// (including generic aliases such as `type List<T> = T[]` or `type Maybe<T> = T | null`) so
/// `#[js_interface]` syntactically recognizes `JsArray<...>`, `Option<...>`, `TypedPromise<...>`,
/// and `JsFn<...>` without hitting E0277.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct InlineAliasTemplate {
    /// `(ts_param_index, rust_param_name)` pairs for every generic parameter referenced in `rhs`.
    pub(super) params: Vec<(usize, String)>,
    /// Mapped Rust RHS type containing `RustType::GenericParam(rust_param_name)` placeholders.
    pub(super) rhs: RustType,
}

/// Semantic target classification of a plain `SymbolShape::TypeAlias`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum TypeAliasTarget {
    /// Standard alias with no special field inlining or `extends` rewriting.
    Other,
    /// Resolves to `JsValue` (inlined in fields, promoted to `ReactNode` for `children`, skipped in `extends`).
    JsValue,
    /// Resolves to `JsObject` (rewritten to `JsObject` in `extends` to prevent duplicate `From<T> for JsObject`).
    JsObject,
    /// Resolves to a container/callback (`JsArray<...>`, `Option<...>`, `TypedPromise<...>`, `JsFn<...>`)
    /// inlined in `#[js_interface]` fields and React props.
    InlineTemplate(InlineAliasTemplate),
}

/// Variant-specific metadata for an indexed TypeScript symbol.
#[derive(Clone, Debug)]
pub(super) enum SymbolShape {
    Class {
        /// Positional indices of TS type params that remain live after whole-graph pruning.
        kept_param_indices: Vec<usize>,
    },
    Interface {
        /// Positional indices of TS type params that remain live after whole-graph pruning.
        kept_param_indices: Vec<usize>,
    },
    TypeAliasObject {
        /// Positional indices of TS type params that remain live after whole-graph pruning.
        kept_param_indices: Vec<usize>,
    },
    StringUnionEnum {
        /// True when the string union includes `null` or `undefined`.
        nullable: bool,
    },
    TypeAlias {
        /// Positional indices of TS type params that remain on the emitted Rust declaration.
        kept_param_indices: Vec<usize>,
        /// Semantic target for field inlining, `children` promotion, and `extends` resolution.
        target: TypeAliasTarget,
        /// True when the alias represents a nullable (`| null | undefined`) type.
        nullable: bool,
    },
    Enum,
    Namespace,
}

impl SymbolShape {
    pub(super) fn is_extendable(&self) -> bool {
        matches!(
            self,
            Self::Class { .. } | Self::Interface { .. } | Self::TypeAliasObject { .. }
        )
    }

    pub(super) fn is_struct_backed(&self) -> bool {
        self.is_extendable()
    }

    pub(super) fn kept_param_indices(&self) -> &[usize] {
        match self {
            Self::Class { kept_param_indices }
            | Self::Interface { kept_param_indices }
            | Self::TypeAliasObject { kept_param_indices }
            | Self::TypeAlias {
                kept_param_indices, ..
            } => kept_param_indices.as_slice(),
            Self::StringUnionEnum { .. } | Self::Enum | Self::Namespace => &[],
        }
    }

    pub(super) fn string_union_nullable(&self) -> Option<bool> {
        match self {
            Self::StringUnionEnum { nullable } => Some(*nullable),
            _ => None,
        }
    }

    pub(super) fn is_nullable_alias(&self) -> bool {
        match self {
            Self::StringUnionEnum { nullable } | Self::TypeAlias { nullable, .. } => *nullable,
            _ => false,
        }
    }

    pub(super) fn alias_target(&self) -> Option<&TypeAliasTarget> {
        match self {
            Self::TypeAlias { target, .. } => Some(target),
            _ => None,
        }
    }

    pub(super) fn has_no_kept_params(&self) -> bool {
        self.kept_param_indices().is_empty()
    }
}

#[derive(Clone, Debug)]
pub(super) struct SymbolEntry {
    pub(super) rust_name: String,
    pub(super) shape: SymbolShape,
}

/// One merged declaration inside a [`MergedScope`].
#[derive(Clone, Debug)]
pub(super) enum ScopedDecl {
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
pub(super) struct MergedNamespace {
    pub(super) doc: Option<String>,
    pub(super) name: String,
    pub(super) export: ExportKind,
    pub(super) scope: MergedScope,
}

/// Active `--include` filtering policy resolved against the program's top-level declarations.
#[derive(Clone, Debug, Default)]
pub(super) struct IncludeFilter {
    /// Whole top-level symbols explicitly requested (including concrete names resolved from
    /// `--include default`).
    pub(super) whole_roots: BTreeSet<String>,
    /// Transitive closure of top-level symbol names needed by all requested targets.
    pub(super) retained_roots: BTreeSet<String>,
    /// Dotted member path tails requested per resolved top-level root symbol (e.g.
    /// `"motion" => {"div", "span"}`, `"Form" => {"Field.Label"}`). Only applies when the root is
    /// not in `whole_roots`.
    pub(super) member_filters: BTreeMap<String, BTreeSet<String>>,
}

/// Member-level selection state inside a namespace or compound component.
#[derive(Clone, Debug)]
pub(super) enum ScopeMemberSelection<'a> {
    /// Emit all declarations in this scope (no `--include`, or the enclosing root was requested whole).
    All,
    /// Only emit members matching these dotted path tails (plus transitively referenced types).
    Filtered(Cow<'a, BTreeSet<String>>),
    /// Scope was pulled in solely as a transitive dependency; emit only referenced types.
    ReferencedOnly,
}

impl IncludeFilter {
    /// Returns whether a compound component under `root_name` should be emitted.
    ///
    /// `compound_path` is `None` for the root component itself (e.g. `Form`) and `Some("div")` /
    /// `Some("Field.Label")` for compound sub-components.
    pub(super) fn allows_compound_component(
        &self,
        root_name: &str,
        compound_path: Option<&str>,
    ) -> bool {
        if self.whole_roots.contains(root_name) {
            return true;
        }
        let Some(tails) = self.member_filters.get(root_name) else {
            return false;
        };
        let Some(path) = compound_path else {
            return false;
        };
        tails.iter().any(|tail| compound_path_matches(path, tail))
    }

    /// Returns `true` when `root_name` was retained solely for dotted member selection (never
    /// requested as a whole root value).
    pub(super) fn is_dotted_only_root(&self, root_name: &str) -> bool {
        !self.whole_roots.contains(root_name) && self.member_filters.contains_key(root_name)
    }

    /// Returns the selection state for a top-level namespace `ns_name`.
    pub(super) fn root_namespace_selection(&self, ns_name: &str) -> ScopeMemberSelection<'_> {
        let head = ns_name.split('.').next().unwrap_or(ns_name);
        if self.whole_roots.contains(ns_name) || self.whole_roots.contains(head) {
            return ScopeMemberSelection::All;
        }
        if let Some(tails) = self.member_filters.get(ns_name) {
            return ScopeMemberSelection::Filtered(Cow::Borrowed(tails));
        }
        if let Some(tails) = self.member_filters.get(head) {
            let rest_prefix = ns_name
                .strip_prefix(head)
                .and_then(|s| s.strip_prefix('.'))
                .unwrap_or("");
            if !rest_prefix.is_empty() {
                return match step_member_tails(tails, rest_prefix) {
                    Some(None) => ScopeMemberSelection::All,
                    Some(Some(sub)) => ScopeMemberSelection::Filtered(Cow::Owned(sub)),
                    None => ScopeMemberSelection::ReferencedOnly,
                };
            }
        }
        ScopeMemberSelection::ReferencedOnly
    }
}

/// Returns `true` when a compound sub-component path (`"div"`, `"Field.Label"`) matches a
/// requested dotted member tail (`"div"`, `"Field"`, `"Field.Label"`).
pub(super) fn compound_path_matches(compound_path: &str, requested_tail: &str) -> bool {
    compound_path == requested_tail
        || compound_path
            .strip_prefix(requested_tail)
            .is_some_and(|rest| rest.starts_with('.'))
}

/// Steps a set of dotted member tails into child `child_name`.
///
/// Returns `None` if no tail selects `child_name`, `Some(None)` if `child_name` itself was
/// selected whole, or `Some(Some(nested_tails))` if only nested members under `child_name.*` were
/// selected.
pub(super) fn step_member_tails(
    tails: &BTreeSet<String>,
    child_name: &str,
) -> Option<Option<BTreeSet<String>>> {
    if tails.contains(child_name) {
        return Some(None);
    }
    let mut nested = BTreeSet::new();
    for tail in tails {
        if let Some(rest) = tail
            .strip_prefix(child_name)
            .and_then(|s| s.strip_prefix('.'))
        {
            if !rest.is_empty() {
                nested.insert(rest.to_owned());
            }
        }
    }
    if nested.is_empty() {
        None
    } else {
        Some(Some(nested))
    }
}

/// Merged declarations belonging to one Rust module scope and one JS binding target.
#[derive(Clone, Debug)]
pub(super) struct MergedScope {
    pub(super) import_mode: ImportMode,
    pub(super) js_prefix: Option<String>,
    pub(super) decls: Vec<ScopedDecl>,
}

impl MergedScope {
    pub(super) fn is_empty(&self) -> bool {
        self.decls.is_empty()
    }
}

/// Partition top-level items, `declare module "..."`, and `declare global` into merged scopes.
pub(super) fn partition_scopes(file: &DtsFile, options: &BindgenOptions) -> Vec<MergedScope> {
    let mut declared_modules = BTreeSet::new();
    for item in &file.items {
        if let DtsItem::Module(m) = item {
            declared_modules.insert(m.specifier.clone());
        }
    }

    // If `options.module` is `None` and the file declares a single `declare module "pkg"`,
    // inherit `"pkg"` automatically as the default module specifier.
    let default_import_mode = match options.import_mode() {
        ImportMode::Module(spec) => ImportMode::Module(spec),
        ImportMode::Global if declared_modules.len() == 1 => ImportMode::Module(
            declared_modules
                .into_iter()
                .next()
                .expect("checked len == 1"),
        ),
        ImportMode::Global => ImportMode::Global,
    };

    let mut top_items = Vec::new();
    let mut module_groups: BTreeMap<String, Vec<DtsItem>> = BTreeMap::new();
    let mut global_items = Vec::new();

    for item in &file.items {
        match item {
            DtsItem::Module(m) => {
                let target = options.module.as_deref().unwrap_or(m.specifier.as_str());
                if default_import_mode.module_specifier() == Some(target) {
                    top_items.extend(m.items.iter().cloned());
                } else {
                    module_groups
                        .entry(target.to_owned())
                        .or_default()
                        .extend(m.items.iter().cloned());
                }
            }
            DtsItem::Global(items) => {
                if default_import_mode.is_global() {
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
        scopes.push(merge_items(default_import_mode, None, &top_items));
    }
    for (spec, items) in module_groups {
        if !items.is_empty() {
            scopes.push(merge_items(ImportMode::Module(spec), None, &items));
        }
    }
    if !global_items.is_empty() {
        scopes.push(merge_items(ImportMode::Global, None, &global_items));
    }
    scopes
}

pub(super) enum RawDecl {
    Function(TsFunction),
    Const(TsConst),
    Class(TsClass),
    Interface(TsInterface),
    TypeAlias(TsTypeAlias),
    Enum(TsEnum),
    Namespace(TsNamespace),
}

pub(super) fn merge_items(
    import_mode: ImportMode,
    js_prefix: Option<String>,
    items: &[DtsItem],
) -> MergedScope {
    let mut raw: Vec<RawDecl> = Vec::with_capacity(items.len());
    let mut class_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut iface_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut alias_seen: BTreeSet<String> = BTreeSet::new();
    let mut const_seen: BTreeSet<String> = BTreeSet::new();
    let mut const_indices: Vec<usize> = Vec::new();
    let mut enum_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut ns_idx: BTreeMap<String, usize> = BTreeMap::new();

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

    let consumed_consts =
        promote_paired_ctor_interfaces(&mut raw, &const_indices, &mut class_idx, &iface_idx);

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
                let sub_scope = merge_items(import_mode.clone(), Some(full_prefix), &ns.items);
                decls.push(ScopedDecl::Namespace(MergedNamespace {
                    doc: ns.doc,
                    name: ns.name,
                    export: ns.export,
                    scope: sub_scope,
                }));
            }
        }
    }

    MergedScope {
        import_mode,
        js_prefix,
        decls,
    }
}

/// Promotes paired `interface Foo { ... }` + `declare const Foo: FooConstructor` /
/// `declare var Foo: { new(...): Foo; ... }` into a single `TsClass` with constructor and
/// static members so callers get ergonomic `Foo::new(...)` without duplicate definitions.
fn promote_paired_ctor_interfaces(
    raw: &mut [RawDecl],
    const_indices: &[usize],
    class_idx: &mut BTreeMap<String, usize>,
    iface_idx: &BTreeMap<String, usize>,
) -> BTreeSet<usize> {
    let mut promotions: Vec<(usize, usize, String, TsClass)> = Vec::new();
    for &c_idx in const_indices {
        let RawDecl::Const(c) = &raw[c_idx] else {
            continue;
        };
        if class_idx.contains_key(&c.name) {
            continue;
        }
        let Some(&i_idx) = iface_idx.get(&c.name) else {
            continue;
        };
        let ctor_source = match unwrap_parens(&c.ty) {
            TsType::Object(members) if has_construct_signature(members) => {
                Some((members.clone(), CtorStaticHandling::IncludeStaticMembers))
            }
            TsType::Reference(r) if r.path.len() == 1 => {
                iface_idx.get(&r.path[0]).and_then(|&target_idx| {
                    let RawDecl::Interface(target_iface) = &raw[target_idx] else {
                        return None;
                    };
                    let handling = if target_idx == i_idx {
                        CtorStaticHandling::InstanceOnly
                    } else {
                        CtorStaticHandling::IncludeStaticMembers
                    };
                    has_construct_signature(&target_iface.members)
                        .then(|| (target_iface.members.clone(), handling))
                })
            }
            _ => None,
        };
        let Some((ctor_members, static_handling)) = ctor_source else {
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
        merge_ctor_interface_into_class(&mut promoted, &ctor_members, static_handling);
        promotions.push((i_idx, c_idx, c.name.clone(), promoted));
    }

    let mut consumed_consts = BTreeSet::new();
    for (i_idx, c_idx, name, promoted) in promotions {
        raw[i_idx] = RawDecl::Class(promoted);
        class_idx.insert(name, i_idx);
        consumed_consts.insert(c_idx);
    }
    consumed_consts
}

pub(super) fn filter_scope(
    mut scope: MergedScope,
    include_filter: Option<&IncludeFilter>,
    matched_dotted: &mut BTreeSet<(String, String)>,
) -> MergedScope {
    let Some(filter) = include_filter else {
        return scope;
    };
    let keep = &filter.retained_roots;
    let mut next_decls = Vec::with_capacity(scope.decls.len());
    for decl in scope.decls.drain(..) {
        match decl {
            ScopedDecl::Function(f) => {
                if keep.contains(&f.name) && !filter.is_dotted_only_root(&f.name) {
                    next_decls.push(ScopedDecl::Function(f));
                }
            }
            ScopedDecl::Const(c) => {
                if keep.contains(&c.name) {
                    next_decls.push(ScopedDecl::Const(c));
                }
            }
            ScopedDecl::Class(c) => {
                if keep.contains(&c.name) {
                    next_decls.push(ScopedDecl::Class(c));
                }
            }
            ScopedDecl::Interface(i) => {
                if keep.contains(&i.name) {
                    next_decls.push(ScopedDecl::Interface(i));
                }
            }
            ScopedDecl::TypeAlias(t) => {
                if keep.contains(&t.name) {
                    next_decls.push(ScopedDecl::TypeAlias(t));
                }
            }
            ScopedDecl::Enum(e) => {
                if keep.contains(&e.name) {
                    next_decls.push(ScopedDecl::Enum(e));
                }
            }
            ScopedDecl::Namespace(mut ns) => {
                let head = ns.name.split('.').next().unwrap_or(&ns.name);
                if !(keep.contains(&ns.name) || keep.contains(head)) {
                    continue;
                }
                if filter.whole_roots.contains(&ns.name) || filter.whole_roots.contains(head) {
                    next_decls.push(ScopedDecl::Namespace(ns));
                } else if let Some(tails) = filter.member_filters.get(&ns.name) {
                    let (filtered_sub, local_matched) = filter_namespace_scope(ns.scope, tails);
                    for matched_tail in local_matched {
                        matched_dotted.insert((ns.name.clone(), matched_tail));
                    }
                    ns.scope = filtered_sub;
                    if !ns.scope.is_empty() {
                        next_decls.push(ScopedDecl::Namespace(ns));
                    }
                } else if let Some(tails) = filter.member_filters.get(head) {
                    // Dotted namespace declaration like `declare namespace A.B { ... }` matched by
                    // `--include A.B.foo` when `A` was chosen as root.
                    let rest_prefix = ns
                        .name
                        .strip_prefix(head)
                        .and_then(|s| s.strip_prefix('.'))
                        .unwrap_or("");
                    if !rest_prefix.is_empty() {
                        if let Some(step) = step_member_tails(tails, rest_prefix) {
                            match step {
                                None => {
                                    matched_dotted
                                        .insert((head.to_owned(), rest_prefix.to_owned()));
                                    next_decls.push(ScopedDecl::Namespace(ns));
                                }
                                Some(sub_tails) => {
                                    let (filtered_sub, local_matched) =
                                        filter_namespace_scope(ns.scope, &sub_tails);
                                    for matched_tail in local_matched {
                                        matched_dotted.insert((
                                            head.to_owned(),
                                            format!("{rest_prefix}.{matched_tail}"),
                                        ));
                                    }
                                    ns.scope = filtered_sub;
                                    if !ns.scope.is_empty() {
                                        next_decls.push(ScopedDecl::Namespace(ns));
                                    }
                                }
                            }
                            continue;
                        }
                    }
                    next_decls.push(ScopedDecl::Namespace(ns));
                } else {
                    // Namespace pulled in purely as a transitive dependency (e.g. `read(): Ns.Row`).
                    // Keep its type declarations so `TypePruning::RetainReferenced` retains only
                    // referenced items and prunes the rest.
                    ns.scope.decls.retain(|d| {
                        matches!(
                            d,
                            ScopedDecl::Interface(_)
                                | ScopedDecl::TypeAlias(_)
                                | ScopedDecl::Enum(_)
                                | ScopedDecl::Class(_)
                                | ScopedDecl::Namespace(_)
                        )
                    });
                    if !ns.scope.is_empty() {
                        next_decls.push(ScopedDecl::Namespace(ns));
                    }
                }
            }
        }
    }
    scope.decls = next_decls;
    scope
}

fn filter_namespace_scope(
    mut scope: MergedScope,
    tails: &BTreeSet<String>,
) -> (MergedScope, BTreeSet<String>) {
    let mut defined = BTreeSet::new();
    let mut deps: BTreeMap<String, Vec<String>> = BTreeMap::new();
    collect_scope_dependencies(&scope, &mut defined, &mut deps);

    let mut matched_tails = BTreeSet::new();
    let mut local_whole = BTreeSet::new();
    let mut sub_filters: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut retained = BTreeSet::new();
    let mut queue = std::collections::VecDeque::new();

    for tail in tails {
        if defined.contains(tail) {
            matched_tails.insert(tail.clone());
            local_whole.insert(tail.clone());
            if retained.insert(tail.clone()) {
                queue.push_back(tail.clone());
            }
            continue;
        }
        // Try longest matching prefix split (`Sub.Nested.fn` -> `("Sub.Nested", "fn")` then `("Sub", "Nested.fn")`).
        for (dot_idx, _) in tail.rmatch_indices('.') {
            let prefix = &tail[..dot_idx];
            let suffix = &tail[dot_idx + 1..];
            if !prefix.is_empty() && !suffix.is_empty() && defined.contains(prefix) {
                sub_filters
                    .entry(prefix.to_owned())
                    .or_default()
                    .insert(suffix.to_owned());
                if retained.insert(prefix.to_owned()) {
                    queue.push_back(prefix.to_owned());
                }
                break;
            }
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

    let mut next_decls = Vec::with_capacity(scope.decls.len());
    for decl in scope.decls.drain(..) {
        match decl {
            ScopedDecl::Function(f) => {
                if local_whole.contains(&f.name) {
                    next_decls.push(ScopedDecl::Function(f));
                }
            }
            ScopedDecl::Const(c) => {
                if local_whole.contains(&c.name) || sub_filters.contains_key(&c.name) {
                    next_decls.push(ScopedDecl::Const(c));
                }
            }
            ScopedDecl::Class(c) => {
                if retained.contains(&c.name) {
                    next_decls.push(ScopedDecl::Class(c));
                }
            }
            // Keep type decls in scope so `TypePruning::RetainReferenced` retains all types
            // referenced by selected namespace members or root components and prunes the rest.
            ScopedDecl::Interface(i) => next_decls.push(ScopedDecl::Interface(i)),
            ScopedDecl::TypeAlias(t) => next_decls.push(ScopedDecl::TypeAlias(t)),
            ScopedDecl::Enum(e) => next_decls.push(ScopedDecl::Enum(e)),
            ScopedDecl::Namespace(mut sub_ns) => {
                if local_whole.contains(&sub_ns.name) {
                    next_decls.push(ScopedDecl::Namespace(sub_ns));
                } else if let Some(sub_tails) = sub_filters.get(&sub_ns.name) {
                    let (filtered, sub_matched) = filter_namespace_scope(sub_ns.scope, sub_tails);
                    for m in sub_matched {
                        matched_tails.insert(format!("{}.{m}", sub_ns.name));
                    }
                    sub_ns.scope = filtered;
                    if !sub_ns.scope.is_empty() {
                        next_decls.push(ScopedDecl::Namespace(sub_ns));
                    }
                } else if retained.contains(&sub_ns.name) {
                    next_decls.push(ScopedDecl::Namespace(sub_ns));
                }
            }
        }
    }
    scope.decls = next_decls;
    (scope, matched_tails)
}
