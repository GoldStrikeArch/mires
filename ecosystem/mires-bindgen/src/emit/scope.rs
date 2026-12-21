//! Scope partitioning, declaration merging, symbol tables, and `--include` filtering.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    DtsFile, DtsItem, ExportKind, TsClass, TsConst, TsEnum, TsFunction, TsInterface, TsNamespace,
    TsType, TsTypeAlias,
};
use crate::{BindgenOptions, ImportMode};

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
}

/// Variant-specific metadata for an indexed TypeScript symbol.
#[derive(Clone, Debug)]
pub(super) enum SymbolShape {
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
    pub(super) fn is_extendable(&self) -> bool {
        matches!(
            self,
            Self::Class { .. } | Self::Interface { .. } | Self::TypeAliasObject { .. }
        )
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

    pub(super) fn inline_for_field(&self) -> Option<&RustType> {
        match self {
            Self::TypeAlias {
                inline_for_field, ..
            } => inline_for_field.as_ref(),
            _ => None,
        }
    }

    pub(super) fn has_no_kept_params(&self) -> bool {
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
    pub(super) scope: MergedScope,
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
    retained: Option<&BTreeSet<String>>,
) -> MergedScope {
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
