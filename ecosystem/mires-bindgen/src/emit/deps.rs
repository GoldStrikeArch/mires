//! Scope and declaration type-reference dependency collection for `--include` filtering.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    DtsItem, TsClassMember, TsInterfaceMember, TsType, TsTypeParam, TsTypeRef, TypePredicate,
};

use super::scope::{MergedScope, ScopedDecl};

pub(super) fn collect_scope_dependencies(
    scope: &MergedScope,
    defined: &mut BTreeSet<String>,
    deps: &mut BTreeMap<String, Vec<String>>,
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

pub(super) fn collect_merged_scope_deps(scope: &MergedScope, out: &mut Vec<String>) {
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

pub(super) fn collect_items_deps(items: &[DtsItem], out: &mut Vec<String>) {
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

pub(super) fn collect_type_params_deps(params: &[TsTypeParam], out: &mut Vec<String>) {
    for tp in params {
        if let Some(c) = &tp.constraint {
            collect_type_deps(c, out);
        }
        if let Some(d) = &tp.default {
            collect_type_deps(d, out);
        }
    }
}

pub(super) fn collect_class_member_deps(member: &TsClassMember, out: &mut Vec<String>) {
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

pub(super) fn collect_iface_member_deps(member: &TsInterfaceMember, out: &mut Vec<String>) {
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

pub(super) fn collect_type_ref_deps(type_ref: &TsTypeRef, out: &mut Vec<String>) {
    if let Some(head) = type_ref.path.first() {
        out.push(head.clone());
    }
    for arg in &type_ref.type_args {
        collect_type_deps(arg, out);
    }
}

pub(super) fn collect_type_deps(ty: &TsType, out: &mut Vec<String>) {
    match ty {
        TsType::Reference(r) => collect_type_ref_deps(r, out),
        TsType::Array(inner) | TsType::Parenthesized(inner) => collect_type_deps(inner, out),
        TsType::Tuple { elems, .. } | TsType::Union(elems) | TsType::Intersection(elems) => {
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
        TsType::IndexedAccess { object, index } => {
            collect_type_deps(object, out);
            collect_type_deps(index, out);
        }
        TsType::KeyOf(inner) => collect_type_deps(inner, out),
        TsType::TypeQuery(segments) => {
            if let Some(head) = segments.first() {
                out.push(head.clone());
            }
        }
        TsType::Conditional {
            check,
            extends,
            true_ty,
            false_ty,
        } => {
            collect_type_deps(check, out);
            collect_type_deps(extends, out);
            collect_type_deps(true_ty, out);
            collect_type_deps(false_ty, out);
        }
        TsType::Mapped {
            constraint, value, ..
        } => {
            collect_type_deps(constraint, out);
            collect_type_deps(value, out);
        }
        TsType::Primitive(_)
        | TsType::Literal(_)
        | TsType::TemplateLiteral
        | TsType::TypePredicate(TypePredicate::Asserts(None))
        | TsType::This
        | TsType::Unknown(_) => {}
    }
}
