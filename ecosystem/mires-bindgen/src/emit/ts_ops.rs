//! TypeScript type algebra: utility predicates, instantiation, substitution, and declaration merging.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    TsClass, TsClassMember, TsInterface, TsInterfaceMember, TsLiteral, TsParam, TsPrimitive,
    TsType, TsTypeAlias, TsTypeParam, TsTypeRef, TypePredicate,
};

use super::ident::{is_rust_non_raw_keyword, is_rust_raw_keyword};

pub(super) fn is_utility_name(name: &str) -> bool {
    matches!(
        name,
        "Partial" | "Required" | "Readonly" | "Pick" | "Omit" | "DistributiveOmit"
    )
}

/// Returns `true` for the TS autocomplete idiom `string & {}` (or `string & Record<never, never>`).
pub(super) fn is_string_branded_intersection(ty: &TsType) -> bool {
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

/// Extracted pure string-literal union with `>= 2` distinct string literals.
#[derive(Clone, Debug)]
pub(super) struct StringLiteralUnion {
    pub(super) literals: Vec<String>,
    pub(super) nullable: bool,
}

/// Extracts a pure string-literal union with `>= 2` distinct string literals (optionally nullable).
///
/// Mixed unions like `'auto' | string` or `'auto' | (string & {})` or template literal unions
/// return `None` so they stay `&str` / `JsString`.
pub(super) fn extract_string_literal_union(ty: &TsType) -> Option<StringLiteralUnion> {
    let TsType::Union(members) = unwrap_parens(ty) else {
        return None;
    };
    let mut flat = Vec::new();
    flatten_union(members, &mut flat);

    let mut nullable = false;
    let mut seen = BTreeSet::new();
    let mut literals = Vec::new();
    for m in flat {
        match m {
            TsType::Primitive(TsPrimitive::Null | TsPrimitive::Undefined) => {
                nullable = true;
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
        Some(StringLiteralUnion { literals, nullable })
    } else {
        None
    }
}

/// Converts an arbitrary TS string literal into a unique, valid PascalCase Rust enum variant ident.
pub(super) fn string_literal_to_variant_ident(lit: &str, used: &mut BTreeSet<String>) -> String {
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

pub(super) fn strip_undefined(ty: &TsType) -> TsType {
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

pub(super) fn build_type_param_subst(
    type_params: &[TsTypeParam],
    type_args: &[TsType],
) -> Option<BTreeMap<String, TsType>> {
    if type_params.is_empty() {
        return Some(BTreeMap::new());
    }
    let mut subst = BTreeMap::new();
    for (idx, tp) in type_params.iter().enumerate() {
        if let Some(arg) = type_args.get(idx) {
            subst.insert(tp.name.clone(), arg.clone());
        } else if let Some(def) = &tp.default {
            // Substitute earlier type params into chained defaults (e.g. `<TQueryFnData, TError = Error, TData = TQueryFnData>`).
            let resolved = if subst.is_empty() {
                def.clone()
            } else {
                substitute_type(def, &subst)
            };
            subst.insert(tp.name.clone(), resolved);
        } else {
            return None;
        }
    }
    Some(subst)
}

/// Builds a type-parameter substitution map, falling back to `unknown` for omitted non-defaulted
/// arguments so partial generic references can still be instantiated safely.
pub(super) fn build_type_param_subst_lenient(
    type_params: &[TsTypeParam],
    type_args: &[TsType],
) -> BTreeMap<String, TsType> {
    let mut subst = BTreeMap::new();
    for (idx, tp) in type_params.iter().enumerate() {
        let replacement = if let Some(arg) = type_args.get(idx) {
            arg.clone()
        } else if let Some(def) = &tp.default {
            if subst.is_empty() {
                def.clone()
            } else {
                substitute_type(def, &subst)
            }
        } else {
            TsType::Primitive(TsPrimitive::Unknown)
        };
        subst.insert(tp.name.clone(), replacement);
    }
    subst
}

pub(super) fn instantiate_type_alias(alias: &TsTypeAlias, type_args: &[TsType]) -> Option<TsType> {
    let subst = build_type_param_subst(&alias.type_params, type_args)?;
    if subst.is_empty() {
        Some(alias.ty.clone())
    } else {
        Some(substitute_type(&alias.ty, &subst))
    }
}

pub(super) fn type_param_ref(name: String) -> TsType {
    TsType::Reference(TsTypeRef {
        path: vec![name],
        type_args: Vec::new(),
    })
}

pub(super) fn shadow_subst<'a>(
    subst: &'a BTreeMap<String, TsType>,
    type_params: &[TsTypeParam],
) -> Option<Cow<'a, BTreeMap<String, TsType>>> {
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

pub(super) fn substitute_param(p: &TsParam, subst: &BTreeMap<String, TsType>) -> TsParam {
    TsParam {
        name: p.name.clone(),
        ty: substitute_type(&p.ty, subst),
        kind: p.kind,
    }
}

pub(super) fn substitute_type(ty: &TsType, subst: &BTreeMap<String, TsType>) -> TsType {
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
        TsType::Tuple { elems, has_rest } => TsType::Tuple {
            elems: elems.iter().map(|e| substitute_type(e, subst)).collect(),
            has_rest: *has_rest,
        },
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
        TsType::IndexedAccess { object, index } => TsType::IndexedAccess {
            object: Box::new(substitute_type(object, subst)),
            index: Box::new(substitute_type(index, subst)),
        },
        TsType::KeyOf(inner) => TsType::KeyOf(Box::new(substitute_type(inner, subst))),
        TsType::Conditional {
            check,
            extends,
            true_ty,
            false_ty,
        } => TsType::Conditional {
            check: Box::new(substitute_type(check, subst)),
            extends: Box::new(substitute_type(extends, subst)),
            true_ty: Box::new(substitute_type(true_ty, subst)),
            false_ty: Box::new(substitute_type(false_ty, subst)),
        },
        TsType::Mapped {
            param,
            constraint,
            value,
            optional,
        } => {
            let new_constraint = substitute_type(constraint, subst);
            let new_value = if subst.contains_key(param) {
                let mut local = subst.clone();
                local.remove(param);
                if local.is_empty() {
                    (**value).clone()
                } else {
                    substitute_type(value, &local)
                }
            } else {
                substitute_type(value, subst)
            };
            TsType::Mapped {
                param: param.clone(),
                constraint: Box::new(new_constraint),
                value: Box::new(new_value),
                optional: *optional,
            }
        }
        _ => ty.clone(),
    }
}

pub(super) fn substitute_type_ref(r: &TsTypeRef, subst: &BTreeMap<String, TsType>) -> TsTypeRef {
    TsTypeRef {
        path: r.path.clone(),
        type_args: r
            .type_args
            .iter()
            .map(|a| substitute_type(a, subst))
            .collect(),
    }
}

pub(super) fn substitute_iface_member(
    member: &TsInterfaceMember,
    subst: &BTreeMap<String, TsType>,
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
        TsInterfaceMember::CallSignature {
            type_params,
            params,
            return_type,
        } => {
            let Some(local_subst) = shadow_subst(subst, type_params) else {
                return member.clone();
            };
            TsInterfaceMember::CallSignature {
                type_params: type_params.clone(),
                params: params
                    .iter()
                    .map(|p| substitute_param(p, &local_subst))
                    .collect(),
                return_type: return_type
                    .as_ref()
                    .map(|r| substitute_type(r, &local_subst)),
            }
        }
        TsInterfaceMember::ConstructSignature {
            type_params,
            params,
            return_type,
        } => {
            let Some(local_subst) = shadow_subst(subst, type_params) else {
                return member.clone();
            };
            TsInterfaceMember::ConstructSignature {
                type_params: type_params.clone(),
                params: params
                    .iter()
                    .map(|p| substitute_param(p, &local_subst))
                    .collect(),
                return_type: return_type
                    .as_ref()
                    .map(|r| substitute_type(r, &local_subst)),
            }
        }
    }
}

pub(super) fn substitute_class_member(
    member: &TsClassMember,
    subst: &BTreeMap<String, TsType>,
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

pub(super) fn insert_or_override_member(
    combined: &mut Vec<TsInterfaceMember>,
    seen_idx: &mut BTreeMap<String, usize>,
    member: TsInterfaceMember,
) {
    match &member {
        TsInterfaceMember::Property { name, .. } => {
            if let Some(&prev) = seen_idx.get(name) {
                combined[prev] = member;
            } else {
                seen_idx.insert(name.clone(), combined.len());
                combined.push(member);
            }
        }
        TsInterfaceMember::Method { name, .. } => {
            // Preserve all method overload signatures instead of overwriting earlier overloads.
            seen_idx.entry(name.clone()).or_insert(combined.len());
            combined.push(member);
        }
        _ => combined.push(member),
    }
}

pub(super) fn has_construct_signature(members: &[TsInterfaceMember]) -> bool {
    members
        .iter()
        .any(|m| matches!(m, TsInterfaceMember::ConstructSignature { .. }))
}

/// Whether constructor-interface properties/methods should also be merged as `static` class members.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CtorStaticHandling {
    /// Separate constructor interface (`FooConstructor`): non-`prototype` members become `static`.
    IncludeStaticMembers,
    /// Constructor signature lives on the instance interface itself: only constructors are copied.
    InstanceOnly,
}

pub(super) fn merge_ctor_interface_into_class(
    target: &mut TsClass,
    ctor_members: &[TsInterfaceMember],
    static_handling: CtorStaticHandling,
) {
    let include_static = static_handling == CtorStaticHandling::IncludeStaticMembers;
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
            } if include_static && name != "prototype" => {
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
            } if include_static => {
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

/// Recognizes `type Foo = { ... }` and `type Foo = Base1 & Base2 & { ... }` so they emit as
/// `#[js_interface]` structs rather than opaque `JsObject` / `JsValue` aliases.
pub(super) fn extract_object_interface_parts(
    ty: &TsType,
) -> Option<(Vec<TsTypeRef>, Vec<TsInterfaceMember>)> {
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

pub(super) fn describe_literal_union(ty: &TsType) -> Option<String> {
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

pub(super) fn unwrap_parens(mut ty: &TsType) -> &TsType {
    while let TsType::Parenthesized(inner) = ty {
        ty = inner;
    }
    ty
}

pub(super) fn flatten_union<'a>(members: &'a [TsType], out: &mut Vec<&'a TsType>) {
    for member in members {
        match unwrap_parens(member) {
            TsType::Union(nested) => flatten_union(nested, out),
            other => out.push(other),
        }
    }
}

pub(super) fn strip_nullish(ty: &TsType) -> TsType {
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

/// Merges member lists from discriminated/tagged object union arms into a single flattened member
/// list: properties required in every arm stay required, properties missing or `never` in some
/// arms become optional, and distinct arm types combine as unions.
pub(super) fn merge_union_object_members(
    arms: &[Vec<TsInterfaceMember>],
) -> Vec<TsInterfaceMember> {
    if arms.is_empty() {
        return Vec::new();
    }
    if arms.len() == 1 {
        return arms[0].clone();
    }

    struct Acc {
        doc: Option<String>,
        types: Vec<TsType>,
        required_count: usize,
        all_readonly: bool,
    }

    let mut order: Vec<String> = Vec::new();
    let mut map: BTreeMap<String, Acc> = BTreeMap::new();
    let total_arms = arms.len();

    for arm in arms {
        let mut seen_in_arm = BTreeSet::new();
        for member in arm {
            let (doc, name, ty, optional, readonly) = match member {
                TsInterfaceMember::Property {
                    doc,
                    name,
                    ty,
                    optional,
                    readonly,
                } => (doc.clone(), name.clone(), ty.clone(), *optional, *readonly),
                TsInterfaceMember::Method {
                    doc,
                    name,
                    type_params,
                    params,
                    return_type,
                    optional,
                } => (
                    doc.clone(),
                    name.clone(),
                    TsType::Function {
                        type_params: type_params.clone(),
                        params: params.clone(),
                        return_type: Box::new(
                            return_type
                                .clone()
                                .unwrap_or(TsType::Primitive(TsPrimitive::Void)),
                        ),
                    },
                    *optional,
                    false,
                ),
                _ => continue,
            };
            if !seen_in_arm.insert(name.clone()) {
                continue;
            }
            let stripped = strip_undefined(&ty);
            let is_never = matches!(
                unwrap_parens(&stripped),
                TsType::Primitive(TsPrimitive::Never | TsPrimitive::Undefined)
            );
            let entry = map.entry(name.clone()).or_insert_with(|| {
                order.push(name);
                Acc {
                    doc: None,
                    types: Vec::new(),
                    required_count: 0,
                    all_readonly: true,
                }
            });
            if entry.doc.is_none() && doc.is_some() {
                entry.doc = doc;
            }
            if !readonly {
                entry.all_readonly = false;
            }
            if !is_never {
                entry.types.push(ty);
                if !optional {
                    entry.required_count += 1;
                }
            }
        }
    }

    let mut out = Vec::new();
    for name in order {
        let Some(acc) = map.remove(&name) else {
            continue;
        };
        if acc.types.is_empty() {
            continue;
        }
        let ty = if acc.types.len() == 1 {
            acc.types.into_iter().next().expect("checked len == 1")
        } else {
            TsType::Union(acc.types)
        };
        let optional = acc.required_count < total_arms;
        out.push(TsInterfaceMember::Property {
            doc: acc.doc,
            name,
            ty,
            optional,
            readonly: acc.all_readonly,
        });
    }
    out
}

pub(super) fn merge_interface_into_interface(target: &mut TsInterface, extra: &TsInterface) {
    if target.doc.is_none() {
        target.doc.clone_from(&extra.doc);
    }
    if extra.type_params.len() > target.type_params.len() {
        target.type_params.clone_from(&extra.type_params);
    }
    target.extends.extend(extra.extends.iter().cloned());
    target.members.extend(extra.members.iter().cloned());
}

pub(super) fn merge_interface_into_class(target: &mut TsClass, iface: &TsInterface) {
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
