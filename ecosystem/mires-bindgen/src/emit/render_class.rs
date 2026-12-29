//! Class, constructor, getter, setter, method, and index-signature emission.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ast::{ParamKind, TsClass, TsClassMember, TsParam, TsPrimitive, TsType, TsTypeRef};

use super::ident::{
    allocate_unique_fn_ident, class_rust_ident, emit_doc_comment, escape_rust_str,
    format_extends_attr, format_generics, is_js_ident, is_js_name, qualify_js_name,
    sanitize_generic_param_ident, sanitize_param_ident, sanitize_snake_ident,
    sanitize_type_params_with_renames, strip_raw_prefix,
};
use super::render::{
    allocate_companion_ident, allocate_overload_ident, canonicalize_param_sig,
    choose_primary_overload_index, split_trailing_optional_params, CanonicalParamSig, EmitContext,
    MethodEmitSpec, OverloadCandidate, OverloadNameSpec, ScopeEmitCtx, TypedCompanion,
    WrapperParamKind,
};
use super::rust_type::{RustType, TypePos};
use super::scope::ScopeId;
use super::ts_ops::{substitute_class_member, substitute_type_ref, type_param_ref, unwrap_parens};

/// Whether a class member is attached to an instance (`&self`) or the class constructor (`static`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum MemberReceiver {
    Instance,
    Static,
}

impl MemberReceiver {
    pub(super) const fn from_is_static(is_static: bool) -> Self {
        if is_static {
            Self::Static
        } else {
            Self::Instance
        }
    }

    pub(super) const fn is_static(self) -> bool {
        matches!(self, Self::Static)
    }
}

/// Paired output buffers for an `impl` block: raw `js_bindings!` items plus ergonomic wrappers
/// emitted outside `js_bindings!`.
pub(super) struct ImplEmitOut<'a> {
    pub(super) bindings: &'a mut String,
    pub(super) wrappers: &'a mut String,
    pub(super) wrapper_indent: usize,
}

/// Shared owner context for emitting members inside an `impl` block.
#[derive(Clone, Copy)]
pub(super) struct ImplMemberCtx<'a> {
    pub(super) scope_id: ScopeId<'a>,
    pub(super) type_params: &'a BTreeSet<String>,
    pub(super) self_name: &'a str,
    pub(super) indent: usize,
}

/// Specification for emitting a class property getter or setter.
pub(super) struct PropertyAccessorSpec<'a> {
    pub(super) doc: Option<&'a str>,
    pub(super) js_name: &'a str,
    pub(super) ty: &'a TsType,
    pub(super) optional: bool,
    pub(super) receiver: MemberReceiver,
}

/// Specification for emitting a class or interface index signature (`[key: K]: V`).
pub(super) struct IndexSignatureSpec<'a> {
    pub(super) doc: Option<&'a str>,
    pub(super) key_name: &'a str,
    pub(super) key_type: &'a TsType,
    pub(super) value_type: &'a TsType,
    pub(super) readonly: bool,
}

impl<'a> EmitContext<'a> {
    pub(super) fn emit_class(
        &mut self,
        out: &mut ImplEmitOut<'_>,
        cls: &TsClass,
        scope: ScopeEmitCtx<'_>,
    ) {
        let scope_id = scope.scope_id;
        let indent = scope.indent;
        let pad = " ".repeat(indent);
        let rust_name = self
            .program
            .lookup_symbol(scope_id, &cls.name)
            .map(|s| s.rust_name.clone())
            .unwrap_or_else(|| class_rust_ident(&cls.name));
        let js_target = cls.export.js_name(&cls.name);
        let full_js_name = qualify_js_name(scope.js_prefix, js_target);
        let (all_type_param_list, param_renames) =
            sanitize_type_params_with_renames(&cls.type_params);
        let kept_indices: Vec<usize> = self
            .program
            .lookup_symbol(scope_id, &cls.name)
            .map(|s| s.shape.kept_param_indices().to_vec())
            .unwrap_or_else(|| (0..all_type_param_list.len()).collect());
        let type_param_list: Vec<String> = kept_indices
            .iter()
            .filter_map(|&idx| all_type_param_list.get(idx).cloned())
            .collect();
        let type_param_set: BTreeSet<String> = type_param_list.iter().cloned().collect();
        let decl_generics = self.format_decl_generics_with_defaults(
            &cls.type_params,
            &all_type_param_list,
            &param_renames,
            &kept_indices,
            &rust_name,
            scope_id,
        );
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
        let promise_extends = self.program.extract_promise_extends(
            &extends_refs,
            scope_id,
            &type_param_set,
            Some(&mut self.sink),
        );
        if let Some(ext_attr) = format_extends_attr(&extends_paths) {
            type_attrs.push(ext_attr);
        }

        emit_doc_comment(out.bindings, cls.doc.as_deref(), indent);
        if !type_attrs.is_empty() {
            let _ = writeln!(out.bindings, "{pad}#[js({})]", type_attrs.join(", "));
        }
        let _ = writeln!(out.bindings, "{pad}pub type {rust_name}{decl_generics};\n");

        let mut renamed_members: Vec<TsClassMember> = if param_renames.is_empty() {
            cls.members.clone()
        } else {
            cls.members
                .iter()
                .map(|m| substitute_class_member(m, &param_renames))
                .collect()
        };

        if let Some(promise_ext) = &promise_extends {
            let existing_instance: BTreeSet<String> = renamed_members
                .iter()
                .filter_map(|m| match m {
                    TsClassMember::Method {
                        name,
                        is_static: false,
                        ..
                    }
                    | TsClassMember::Property {
                        name,
                        is_static: false,
                        ..
                    }
                    | TsClassMember::Getter {
                        name,
                        is_static: false,
                        ..
                    } => Some(name.clone()),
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
            if !existing_instance.contains("then") {
                let fulfilled_params = if promise_ext.rust_inner.is_unit() {
                    Vec::new()
                } else {
                    vec![TsParam {
                        name: "value".to_owned(),
                        ty: promise_ext.raw_inner.clone(),
                        kind: ParamKind::Required,
                    }]
                };
                renamed_members.push(TsClassMember::Method {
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
                    is_static: false,
                });
            }
            if promise_ext.is_full_promise {
                if !existing_instance.contains("catch") {
                    renamed_members.push(TsClassMember::Method {
                        doc: None,
                        name: "catch".to_owned(),
                        type_params: Vec::new(),
                        params: vec![TsParam {
                            name: "onrejected".to_owned(),
                            ty: reject_cb,
                            kind: ParamKind::Required,
                        }],
                        return_type: Some(promise_any_ret),
                        is_static: false,
                    });
                }
                if !existing_instance.contains("finally") {
                    let finally_ret = TsType::Reference(TsTypeRef {
                        path: vec!["Promise".to_owned()],
                        type_args: vec![promise_ext.raw_inner.clone()],
                    });
                    renamed_members.push(TsClassMember::Method {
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
                        is_static: false,
                    });
                }
            }
        }

        let mut used_methods: BTreeSet<String> = ["as_value", "from_value_unchecked"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut impl_body = String::new();
        let mut wrapper_body = String::new();
        let member_owner = ImplMemberCtx {
            scope_id,
            type_params: &type_param_set,
            self_name: &rust_name,
            indent: indent + 4,
        };

        let mut members_out = ImplEmitOut {
            bindings: &mut impl_body,
            wrappers: &mut wrapper_body,
            wrapper_indent: out.wrapper_indent + 4,
        };
        self.emit_class_members(
            &mut members_out,
            &renamed_members,
            &type_param_list,
            &member_owner,
            cls.is_abstract,
            internal_only,
            &mut used_methods,
        );

        if !impl_body.is_empty() {
            let _ = writeln!(
                out.bindings,
                "{pad}impl{generics_decl} {rust_name}{generics_decl} {{"
            );
            out.bindings.push_str(&impl_body);
            let _ = writeln!(out.bindings, "{pad}}}\n");
        }
        if !wrapper_body.is_empty() {
            let outer_pad = " ".repeat(out.wrapper_indent);
            let _ = writeln!(
                out.wrappers,
                "{outer_pad}impl{generics_decl} {rust_name}{generics_decl} {{"
            );
            out.wrappers.push_str(&wrapper_body);
            let _ = writeln!(out.wrappers, "{outer_pad}}}\n");
        }
        if let Some(promise_ext) = &promise_extends {
            let has_as_promise = used_methods.contains("as_promise");
            let mut promise_inherent = String::new();
            let mut promise_traits = String::new();
            self.emit_promise_extends_impls(
                &mut promise_inherent,
                &mut promise_traits,
                &rust_name,
                &generics_decl,
                &type_param_list,
                promise_ext,
                has_as_promise,
                scope_id,
                out.wrapper_indent,
            );
            out.wrappers.push_str(&promise_inherent);
            out.wrappers.push_str(&promise_traits);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper splitting class header and member emission to keep functions concise"
    )]
    fn emit_class_members(
        &mut self,
        impl_out: &mut ImplEmitOut<'_>,
        renamed_members: &[TsClassMember],
        type_param_list: &[String],
        member_owner: &ImplMemberCtx<'_>,
        is_abstract: bool,
        internal_only: bool,
        used_methods: &mut BTreeSet<String>,
    ) {
        let mut explicit_getters: BTreeSet<(bool, String)> = BTreeSet::new();
        let mut explicit_setters: BTreeSet<(bool, String)> = BTreeSet::new();
        let mut reserved_method_names: BTreeSet<String> = used_methods.clone();
        reserved_method_names.insert("new".to_owned());

        let mut all_constructors: Vec<(Option<&str>, &[TsParam])> = Vec::new();
        let mut methods_by_key: BTreeMap<(bool, String), Vec<&TsClassMember>> = BTreeMap::new();

        for member in renamed_members {
            match member {
                TsClassMember::Constructor { doc, params } => {
                    if !is_abstract && !internal_only {
                        all_constructors.push((doc.as_deref(), params.as_slice()));
                    }
                }
                TsClassMember::Getter {
                    name, is_static, ..
                } => {
                    explicit_getters.insert((*is_static, name.clone()));
                    if !(*is_static && internal_only) {
                        reserved_method_names.insert(sanitize_snake_ident(name));
                    }
                }
                TsClassMember::Setter {
                    name, is_static, ..
                } => {
                    explicit_setters.insert((*is_static, name.clone()));
                    if !(*is_static && internal_only) {
                        let base = strip_raw_prefix(&sanitize_snake_ident(name)).to_owned();
                        reserved_method_names.insert(format!("set_{base}"));
                    }
                }
                TsClassMember::Property {
                    name,
                    readonly,
                    is_static,
                    ..
                } => {
                    if !(*is_static && internal_only) {
                        let getter = sanitize_snake_ident(name);
                        let base = strip_raw_prefix(&getter).to_owned();
                        reserved_method_names.insert(getter);
                        if !*readonly {
                            reserved_method_names.insert(format!("set_{base}"));
                        }
                    }
                }
                TsClassMember::Method {
                    name, is_static, ..
                } => {
                    if !(*is_static && internal_only) {
                        reserved_method_names.insert(sanitize_snake_ident(name));
                        methods_by_key
                            .entry((*is_static, name.clone()))
                            .or_default()
                            .push(member);
                    }
                }
                TsClassMember::IndexSignature { .. } => {}
            }
        }

        let mut seen_props: BTreeSet<(bool, String)> = BTreeSet::new();
        let mut emitted_constructors = false;
        let mut emitted_method_keys: BTreeSet<(bool, String)> = BTreeSet::new();

        for member in renamed_members {
            match member {
                TsClassMember::Constructor { .. } => {
                    if is_abstract || internal_only || emitted_constructors {
                        continue;
                    }
                    emitted_constructors = true;
                    self.emit_constructor_group(
                        impl_out,
                        &all_constructors,
                        member_owner,
                        used_methods,
                        &reserved_method_names,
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
                        impl_out.bindings,
                        &PropertyAccessorSpec {
                            doc: doc.as_deref(),
                            js_name: name,
                            ty,
                            optional: false,
                            receiver: MemberReceiver::from_is_static(*is_static),
                        },
                        member_owner,
                        used_methods,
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
                        impl_out,
                        &PropertyAccessorSpec {
                            doc: doc.as_deref(),
                            js_name: name,
                            ty: &param.ty,
                            optional: param.kind.is_optional(),
                            receiver: MemberReceiver::from_is_static(*is_static),
                        },
                        member_owner,
                        used_methods,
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
                    let receiver = MemberReceiver::from_is_static(*is_static);
                    if !explicit_getters.contains(&key) {
                        self.emit_class_getter(
                            impl_out.bindings,
                            &PropertyAccessorSpec {
                                doc: doc.as_deref(),
                                js_name: name,
                                ty,
                                optional: *optional,
                                receiver,
                            },
                            member_owner,
                            used_methods,
                        );
                    }
                    if !*readonly && !explicit_setters.contains(&key) {
                        self.emit_class_setter(
                            impl_out,
                            &PropertyAccessorSpec {
                                doc: None,
                                js_name: name,
                                ty,
                                optional: *optional,
                                receiver,
                            },
                            member_owner,
                            used_methods,
                        );
                    }
                }
                TsClassMember::Method {
                    name, is_static, ..
                } => {
                    if *is_static && internal_only {
                        continue;
                    }
                    let key = (*is_static, name.clone());
                    if !emitted_method_keys.insert(key.clone()) {
                        continue;
                    }
                    let Some(group) = methods_by_key.get(&key) else {
                        continue;
                    };
                    let specs: Vec<MethodEmitSpec<'_>> = group
                        .iter()
                        .filter_map(|m| {
                            if let TsClassMember::Method {
                                doc,
                                name,
                                type_params,
                                params,
                                return_type,
                                is_static,
                                ..
                            } = m
                            {
                                Some(MethodEmitSpec {
                                    doc: doc.as_deref(),
                                    js_name: name,
                                    method_type_params: type_params,
                                    params,
                                    return_type: return_type.as_ref(),
                                    receiver: MemberReceiver::from_is_static(*is_static),
                                    owner_type_params: type_param_list,
                                    owner_name: member_owner.self_name,
                                    scope_id: member_owner.scope_id,
                                    indent: member_owner.indent,
                                })
                            } else {
                                None
                            }
                        })
                        .collect();
                    self.emit_method_group(impl_out, &specs, used_methods, &reserved_method_names);
                }
                TsClassMember::IndexSignature {
                    doc,
                    key_name,
                    key_type,
                    value_type,
                    readonly,
                } => {
                    self.emit_index_signature(
                        impl_out.bindings,
                        &IndexSignatureSpec {
                            doc: doc.as_deref(),
                            key_name,
                            key_type,
                            value_type,
                            readonly: *readonly,
                        },
                        member_owner,
                        used_methods,
                    );
                }
            }
        }
    }

    fn emit_constructor_group(
        &mut self,
        out: &mut ImplEmitOut<'_>,
        ctors: &[(Option<&str>, &[TsParam])],
        owner: &ImplMemberCtx<'_>,
        used_methods: &mut BTreeSet<String>,
        reserved: &BTreeSet<String>,
    ) {
        if ctors.is_empty() {
            return;
        }
        let empty_fn_tps = BTreeSet::new();
        struct LoweredCtor<'b> {
            doc: Option<&'b str>,
            params: &'b [TsParam],
            probe_params: Vec<(String, RustType)>,
            req_count: usize,
            opt_count: usize,
        }

        let mut deduped: Vec<LoweredCtor<'_>> = Vec::new();
        let mut dedup_map: BTreeMap<CanonicalParamSig, usize> = BTreeMap::new();
        for &(doc, params) in ctors {
            let (probe_params, is_var) = self.probe_fn_params(
                params,
                owner.scope_id,
                owner.type_params,
                Some(owner.self_name),
            );
            let canon = canonicalize_param_sig(&probe_params, None, &empty_fn_tps, is_var);
            let (req_count, opt_count) = split_trailing_optional_params(params);
            let entry = LoweredCtor {
                doc,
                params,
                probe_params,
                req_count,
                opt_count,
            };
            if let Some(&slot) = dedup_map.get(&canon) {
                let prev_doc = deduped[slot].doc;
                deduped[slot] = LoweredCtor {
                    doc: entry.doc.or(prev_doc),
                    ..entry
                };
            } else {
                let slot = deduped.len();
                dedup_map.insert(canon, slot);
                deduped.push(entry);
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
        let primary_idx = choose_primary_overload_index(&candidates, self.program, owner.scope_id);
        let primary_req_params =
            &deduped[primary_idx].probe_params[..deduped[primary_idx].req_count];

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
            if item.opt_count == 0 {
                let (probe, is_var) = self.probe_fn_params(
                    item.params,
                    owner.scope_id,
                    owner.type_params,
                    Some(owner.self_name),
                );
                let canon = canonicalize_param_sig(&probe, None, &empty_fn_tps, is_var);
                if emitted_sig_names.contains_key(&canon) {
                    continue;
                }
                let rust_fn = allocate_overload_ident(
                    &OverloadNameSpec {
                        js_name: "new",
                        is_primary: idx == primary_idx,
                        primary_req_params,
                        this_req_params,
                        reserved,
                        free_fn: false,
                    },
                    used_methods,
                );
                emitted_sig_names.insert(canon, rust_fn.clone());
                self.emit_one_constructor(out, item.doc, &rust_fn, item.params, owner);
            } else {
                let req_slice = &item.params[..item.req_count];
                let (req_probe, _) = self.probe_fn_params(
                    req_slice,
                    owner.scope_id,
                    owner.type_params,
                    Some(owner.self_name),
                );
                let req_canon = canonicalize_param_sig(&req_probe, None, &empty_fn_tps, false);
                let ov_base = if let Some(existing) = emitted_sig_names.get(&req_canon) {
                    existing.clone()
                } else {
                    let rust_fn = allocate_overload_ident(
                        &OverloadNameSpec {
                            js_name: "new",
                            is_primary: idx == primary_idx,
                            primary_req_params,
                            this_req_params,
                            reserved,
                            free_fn: false,
                        },
                        used_methods,
                    );
                    emitted_sig_names.insert(req_canon, rust_fn.clone());
                    self.emit_one_constructor(out, item.doc, &rust_fn, req_slice, owner);
                    rust_fn
                };

                let with_params = self.build_with_params(item.params, item.req_count);
                let (with_probe, _) = self.probe_fn_params(
                    &with_params,
                    owner.scope_id,
                    owner.type_params,
                    Some(owner.self_name),
                );
                let with_canon = canonicalize_param_sig(&with_probe, None, &empty_fn_tps, false);
                if let Entry::Vacant(entry) = emitted_sig_names.entry(with_canon) {
                    let with_fn = allocate_companion_ident(
                        strip_raw_prefix(&ov_base),
                        "with",
                        used_methods,
                        reserved,
                        false,
                    );
                    entry.insert(with_fn.clone());
                    self.emit_one_constructor(out, item.doc, &with_fn, &with_params, owner);
                }
            }
        }
    }

    fn emit_one_constructor(
        &mut self,
        out: &mut ImplEmitOut<'_>,
        doc: Option<&str>,
        rust_fn: &str,
        params: &[TsParam],
        owner: &ImplMemberCtx<'_>,
    ) {
        let pad = " ".repeat(owner.indent);
        let (prepared_params, is_variadic) = self.prepare_fn_params(
            params,
            owner.scope_id,
            owner.type_params,
            Some(owner.self_name),
        );
        let params_str = self.render_prepared_params(owner.scope_id, &prepared_params);
        let attr = if is_variadic {
            "#[js(variadic, constructor)]"
        } else {
            "#[js(constructor)]"
        };
        let kinds: Vec<WrapperParamKind> = prepared_params
            .iter()
            .map(|(_, ty)| self.classify_ergonomic_param(owner.scope_id, ty))
            .collect();
        if !kinds.iter().any(WrapperParamKind::needs_wrapper) {
            emit_doc_comment(out.bindings, doc, owner.indent);
            let _ = writeln!(out.bindings, "{pad}{attr}");
            let _ = writeln!(
                out.bindings,
                "{pad}pub fn {rust_fn}({params_str}) -> Self;\n"
            );
            return;
        }

        let raw_fn = format!("__mires_raw_{}", strip_raw_prefix(rust_fn));
        let _ = writeln!(out.bindings, "{pad}{attr}");
        let _ = writeln!(out.bindings, "{pad}fn {raw_fn}({params_str}) -> Self;\n");

        let mut taken = owner.type_params.clone();
        let built =
            self.build_wrapper_sig_and_args(&prepared_params, &kinds, &mut taken, owner.scope_id);
        let wpad = " ".repeat(out.wrapper_indent);
        let marker_decl = format_generics(&built.marker_generics);
        emit_doc_comment(out.wrappers, doc, out.wrapper_indent);
        let _ = writeln!(out.wrappers, "{wpad}#[inline]");
        let _ = writeln!(
            out.wrappers,
            "{wpad}pub fn {rust_fn}{marker_decl}({}) -> Self {{",
            built.wrapper_params.join(", ")
        );
        let _ = writeln!(
            out.wrappers,
            "{wpad}    Self::{raw_fn}({})",
            built.call_args.join(", ")
        );
        let _ = writeln!(out.wrappers, "{wpad}}}\n");
    }

    pub(super) fn emit_class_getter(
        &mut self,
        out: &mut String,
        spec: &PropertyAccessorSpec<'_>,
        owner: &ImplMemberCtx<'_>,
        used_methods: &mut BTreeSet<String>,
    ) {
        if !is_js_ident(spec.js_name) {
            self.sink.warnings.push(format!(
                "skipped property getter `{}.{}`: not a valid JS identifier",
                owner.self_name, spec.js_name
            ));
            return;
        }
        let pad = " ".repeat(owner.indent);
        let mut ret_ty = self
            .program
            .map_type(
                spec.ty,
                TypePos::Return,
                owner.scope_id,
                owner.type_params,
                Some(owner.self_name),
                Some(&mut self.sink),
            )
            .non_unit_or_js_value();
        if spec.optional {
            ret_ty = ret_ty.option_wrap();
        }
        let nullable = self.program.is_nullable_return(owner.scope_id, &ret_ty);
        let ret_rendered = self.program.render_type(owner.scope_id, &ret_ty);
        let rust_fn = allocate_unique_fn_ident(spec.js_name, used_methods);
        let raw_rust = strip_raw_prefix(&rust_fn);

        let shape_part = match (spec.receiver, raw_rust == spec.js_name) {
            (MemberReceiver::Instance, true) => "getter".to_owned(),
            (MemberReceiver::Instance, false) => {
                format!("getter = \"{}\"", escape_rust_str(spec.js_name))
            }
            (MemberReceiver::Static, true) => "static_getter".to_owned(),
            (MemberReceiver::Static, false) => {
                format!("static_getter = \"{}\"", escape_rust_str(spec.js_name))
            }
        };
        let attr = if nullable {
            format!("#[js(nullable, {shape_part})]")
        } else {
            format!("#[js({shape_part})]")
        };

        emit_doc_comment(out, spec.doc, owner.indent);
        let _ = writeln!(out, "{pad}{attr}");
        if spec.receiver.is_static() {
            let _ = writeln!(out, "{pad}pub fn {rust_fn}() -> {ret_rendered};\n");
        } else {
            let _ = writeln!(out, "{pad}pub fn {rust_fn}(&self) -> {ret_rendered};\n");
        }
    }

    pub(super) fn emit_class_setter(
        &mut self,
        out: &mut ImplEmitOut<'_>,
        spec: &PropertyAccessorSpec<'_>,
        owner: &ImplMemberCtx<'_>,
        used_methods: &mut BTreeSet<String>,
    ) {
        if !is_js_ident(spec.js_name) {
            return;
        }
        let pad = " ".repeat(owner.indent);
        let mut param_ty = self.program.map_type(
            spec.ty,
            TypePos::Param,
            owner.scope_id,
            owner.type_params,
            Some(owner.self_name),
            Some(&mut self.sink),
        );
        if spec.optional {
            param_ty = param_ty.option_wrap();
        }
        let param_rendered = self.program.render_type(owner.scope_id, &param_ty);
        let base_snake = strip_raw_prefix(&sanitize_snake_ident(spec.js_name)).to_owned();
        let rust_fn = allocate_unique_fn_ident(&format!("set_{base_snake}"), used_methods);
        let attr = match spec.receiver {
            MemberReceiver::Static => {
                format!(
                    "#[js(static_setter = \"{}\")]",
                    escape_rust_str(spec.js_name)
                )
            }
            MemberReceiver::Instance => {
                format!("#[js(setter = \"{}\")]", escape_rust_str(spec.js_name))
            }
        };

        let kind = self.classify_ergonomic_param(owner.scope_id, &param_ty);
        if !kind.needs_wrapper() {
            emit_doc_comment(out.bindings, spec.doc, owner.indent);
            let _ = writeln!(out.bindings, "{pad}{attr}");
            if spec.receiver.is_static() {
                let _ = writeln!(
                    out.bindings,
                    "{pad}pub fn {rust_fn}(value: {param_rendered});\n"
                );
            } else {
                let _ = writeln!(
                    out.bindings,
                    "{pad}pub fn {rust_fn}(&self, value: {param_rendered});\n"
                );
            }
            return;
        }

        let raw_fn = format!("__mires_raw_{}", strip_raw_prefix(&rust_fn));
        let _ = writeln!(out.bindings, "{pad}{attr}");
        if spec.receiver.is_static() {
            let _ = writeln!(out.bindings, "{pad}fn {raw_fn}(value: {param_rendered});\n");
        } else {
            let _ = writeln!(
                out.bindings,
                "{pad}fn {raw_fn}(&self, value: {param_rendered});\n"
            );
        }

        let prepared = vec![("value".to_owned(), param_ty)];
        let kinds = vec![kind];
        let mut taken = owner.type_params.clone();
        let built = self.build_wrapper_sig_and_args(&prepared, &kinds, &mut taken, owner.scope_id);
        let wpad = " ".repeat(out.wrapper_indent);
        let marker_decl = format_generics(&built.marker_generics);
        let (sig_params, callee) = if spec.receiver.is_static() {
            (built.wrapper_params.join(", "), format!("Self::{raw_fn}"))
        } else {
            (
                format!("&self, {}", built.wrapper_params.join(", ")),
                format!("self.{raw_fn}"),
            )
        };
        emit_doc_comment(out.wrappers, spec.doc, out.wrapper_indent);
        let _ = writeln!(out.wrappers, "{wpad}#[inline]");
        let _ = writeln!(
            out.wrappers,
            "{wpad}pub fn {rust_fn}{marker_decl}({sig_params}) {{"
        );
        let _ = writeln!(
            out.wrappers,
            "{wpad}    {callee}({});",
            built.call_args.join(", ")
        );
        let _ = writeln!(out.wrappers, "{wpad}}}\n");
    }

    #[expect(
        clippy::too_many_lines,
        reason = "deduplicates overloads, splits trailing optional params, and emits _typed companions for a method group"
    )]
    pub(super) fn emit_method_group(
        &mut self,
        out: &mut ImplEmitOut<'_>,
        specs: &[MethodEmitSpec<'_>],
        used_methods: &mut BTreeSet<String>,
        reserved_method_names: &BTreeSet<String>,
    ) {
        let Some(first) = specs.first() else {
            return;
        };
        if !is_js_ident(first.js_name) {
            self.sink.warnings.push(format!(
                "skipped method `{}.{}`: not a valid JS identifier",
                first.owner_name, first.js_name
            ));
            return;
        }

        let owner_base_set: BTreeSet<String> = first.owner_type_params.iter().cloned().collect();
        struct LoweredMethod<'b> {
            doc: Option<&'b str>,
            primary_tps: Vec<String>,
            primary_params: Vec<TsParam>,
            primary_ret: Option<TsType>,
            probe_params: Vec<(String, RustType)>,
            req_count: usize,
            opt_count: usize,
        }

        let mut deduped: Vec<LoweredMethod<'_>> = Vec::new();
        let mut dedup_map: BTreeMap<CanonicalParamSig, usize> = BTreeMap::new();
        let mut typed_companions: Vec<TypedCompanion<'_>> = Vec::new();
        let mut typed_dedup: BTreeMap<CanonicalParamSig, usize> = BTreeMap::new();

        for spec in specs {
            // Rename any method-level type parameter that shadows an enclosing `impl` type
            // parameter or a Rust/mires prelude type name so `js_bindings!` stays compile-clean.
            let mut taken_names = owner_base_set.clone();
            let mut method_generics = Vec::new();
            let mut renames: BTreeMap<String, TsType> = BTreeMap::new();
            for tp in spec.method_type_params {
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
                spec.method_type_params,
                &method_generics,
                &renames,
                &owner_base_set,
                spec.params,
                spec.return_type,
                spec.scope_id,
                Some(spec.owner_name),
            );
            let mut active = owner_base_set.clone();
            active.extend(analysis.primary_tps.iter().cloned());
            let fn_tp_set: BTreeSet<String> = analysis.primary_tps.iter().cloned().collect();
            let (probe_params, is_variadic) = self.probe_fn_params(
                &analysis.primary_params,
                spec.scope_id,
                &active,
                Some(spec.owner_name),
            );
            let probe_ret = self.probe_return_type(
                analysis.primary_ret.as_ref(),
                spec.scope_id,
                &active,
                Some(spec.owner_name),
            );
            let canon =
                canonicalize_param_sig(&probe_params, probe_ret.as_ref(), &fn_tp_set, is_variadic);
            let (req_count, opt_count) = split_trailing_optional_params(&analysis.primary_params);

            let entry = LoweredMethod {
                doc: spec.doc,
                primary_tps: analysis.primary_tps,
                primary_params: analysis.primary_params,
                primary_ret: analysis.primary_ret,
                probe_params,
                req_count,
                opt_count,
            };
            let dedup_slot = if let Some(&slot) = dedup_map.get(&canon) {
                let prev_doc = deduped[slot].doc;
                deduped[slot] = LoweredMethod {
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
                let mut t_active = owner_base_set.clone();
                t_active.extend(t_tps.iter().cloned());
                let t_set: BTreeSet<String> = t_tps.iter().cloned().collect();
                let (t_probe, t_var) = self.probe_fn_params(
                    &t_params,
                    spec.scope_id,
                    &t_active,
                    Some(spec.owner_name),
                );
                let t_ret_probe = self.probe_return_type(
                    t_ret.as_ref(),
                    spec.scope_id,
                    &t_active,
                    Some(spec.owner_name),
                );
                let t_canon = canonicalize_param_sig(&t_probe, t_ret_probe.as_ref(), &t_set, t_var);
                if let Some(&slot) = typed_dedup.get(&t_canon) {
                    let prev_doc = typed_companions[slot].doc;
                    typed_companions[slot].doc = spec.doc.or(prev_doc);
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
                        doc: spec.doc,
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
        let primary_idx = choose_primary_overload_index(&candidates, self.program, first.scope_id);
        let primary_req_params =
            &deduped[primary_idx].probe_params[..deduped[primary_idx].req_count];

        let mut order: Vec<usize> = Vec::with_capacity(deduped.len());
        order.push(primary_idx);
        for i in 0..deduped.len() {
            if i != primary_idx {
                order.push(i);
            }
        }

        let base_method_ident = sanitize_snake_ident(first.js_name);
        let mut emitted_sig_names: BTreeMap<CanonicalParamSig, String> = BTreeMap::new();

        for idx in order {
            let item = &deduped[idx];
            let this_req_params = &item.probe_params[..item.req_count];
            let mut active = owner_base_set.clone();
            active.extend(item.primary_tps.iter().cloned());
            let fn_tp_set: BTreeSet<String> = item.primary_tps.iter().cloned().collect();
            let probe_ret = self.probe_return_type(
                item.primary_ret.as_ref(),
                first.scope_id,
                &active,
                Some(first.owner_name),
            );

            if item.opt_count == 0 {
                let (probe, is_var) = self.probe_fn_params(
                    &item.primary_params,
                    first.scope_id,
                    &active,
                    Some(first.owner_name),
                );
                let canon = canonicalize_param_sig(&probe, probe_ret.as_ref(), &fn_tp_set, is_var);
                if emitted_sig_names.contains_key(&canon) {
                    continue;
                }
                let rust_fn = allocate_overload_ident(
                    &OverloadNameSpec {
                        js_name: first.js_name,
                        is_primary: idx == primary_idx,
                        primary_req_params,
                        this_req_params,
                        reserved: reserved_method_names,
                        free_fn: false,
                    },
                    used_methods,
                );
                emitted_sig_names.insert(canon, rust_fn.clone());
                self.emit_one_class_method(
                    out,
                    item.doc,
                    &rust_fn,
                    first,
                    &owner_base_set,
                    &item.primary_tps,
                    &item.primary_params,
                    item.primary_ret.as_ref(),
                );
            } else {
                let req_slice = &item.primary_params[..item.req_count];
                let (req_probe, _) = self.probe_fn_params(
                    req_slice,
                    first.scope_id,
                    &active,
                    Some(first.owner_name),
                );
                let req_canon =
                    canonicalize_param_sig(&req_probe, probe_ret.as_ref(), &fn_tp_set, false);
                let ov_base = if let Some(existing) = emitted_sig_names.get(&req_canon) {
                    existing.clone()
                } else {
                    let rust_fn = allocate_overload_ident(
                        &OverloadNameSpec {
                            js_name: first.js_name,
                            is_primary: idx == primary_idx,
                            primary_req_params,
                            this_req_params,
                            reserved: reserved_method_names,
                            free_fn: false,
                        },
                        used_methods,
                    );
                    emitted_sig_names.insert(req_canon, rust_fn.clone());
                    self.emit_one_class_method(
                        out,
                        item.doc,
                        &rust_fn,
                        first,
                        &owner_base_set,
                        &item.primary_tps,
                        req_slice,
                        item.primary_ret.as_ref(),
                    );
                    rust_fn
                };

                let with_params = self.build_with_params(&item.primary_params, item.req_count);
                let (with_probe, _) = self.probe_fn_params(
                    &with_params,
                    first.scope_id,
                    &active,
                    Some(first.owner_name),
                );
                let with_canon =
                    canonicalize_param_sig(&with_probe, probe_ret.as_ref(), &fn_tp_set, false);
                if let Entry::Vacant(entry) = emitted_sig_names.entry(with_canon) {
                    let with_fn = allocate_companion_ident(
                        strip_raw_prefix(&ov_base),
                        "with",
                        used_methods,
                        reserved_method_names,
                        false,
                    );
                    entry.insert(with_fn.clone());
                    self.emit_one_class_method(
                        out,
                        item.doc,
                        &with_fn,
                        first,
                        &owner_base_set,
                        &item.primary_tps,
                        &with_params,
                        item.primary_ret.as_ref(),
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
            let TypedCompanion {
                doc,
                tps: t_tps,
                params: t_params,
                ret: t_ret,
                ..
            } = &typed_companions[tc_idx];
            let mut t_active = owner_base_set.clone();
            t_active.extend(t_tps.iter().cloned());
            let (t_probe, _) =
                self.probe_fn_params(t_params, first.scope_id, &t_active, Some(first.owner_name));
            let t_ret_mapped = t_ret.as_ref().map(|r| {
                self.program.map_type(
                    r,
                    TypePos::Return,
                    first.scope_id,
                    &t_active,
                    Some(first.owner_name),
                    None,
                )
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
                strip_raw_prefix(&base_method_ident),
                "typed",
                used_methods,
                reserved_method_names,
                false,
            );
            self.emit_one_class_method(
                out,
                *doc,
                &typed_fn,
                first,
                &owner_base_set,
                &kept_tps,
                t_params,
                t_ret.as_ref(),
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "emits one lowered class/interface method declaration inside js_bindings! and optional ergonomic wrapper"
    )]
    fn emit_one_class_method(
        &mut self,
        out: &mut ImplEmitOut<'_>,
        doc: Option<&str>,
        rust_fn: &str,
        spec: &MethodEmitSpec<'_>,
        owner_base_set: &BTreeSet<String>,
        candidate_method_tps: &[String],
        renamed_params: &[TsParam],
        renamed_ret: Option<&TsType>,
    ) {
        let mut active_set = owner_base_set.clone();
        active_set.extend(candidate_method_tps.iter().cloned());

        let pad = " ".repeat(spec.indent);
        let (mut prepared_params, is_variadic) = self.prepare_fn_params(
            renamed_params,
            spec.scope_id,
            &active_set,
            Some(spec.owner_name),
        );
        let ret_ty = self.map_return_type(
            renamed_ret,
            spec.scope_id,
            &active_set,
            Some(spec.owner_name),
        );
        self.erase_callback_return_only_tps(
            spec.scope_id,
            candidate_method_tps,
            &mut prepared_params,
            ret_ty.as_ref(),
        );
        let kept_method_tps: Vec<String> = candidate_method_tps
            .iter()
            .filter(|tp| {
                prepared_params.iter().any(|(_, ty)| ty.mentions_param(tp))
                    || ret_ty.as_ref().is_some_and(|r| r.mentions_param(tp))
            })
            .cloned()
            .collect();
        let generics_decl = format_generics(&kept_method_tps);
        let params_str = self.render_prepared_params(spec.scope_id, &prepared_params);
        let nullable = ret_ty
            .as_ref()
            .is_some_and(|r| self.program.is_nullable_return(spec.scope_id, r));

        let mut attr_parts = Vec::new();
        if nullable {
            attr_parts.push("nullable".to_owned());
        }
        if is_variadic {
            attr_parts.push("variadic".to_owned());
        }
        match spec.receiver {
            MemberReceiver::Static => {
                attr_parts.push(format!(
                    "static_method = \"{}\"",
                    escape_rust_str(spec.js_name)
                ));
            }
            MemberReceiver::Instance => {
                attr_parts.push(format!("method = \"{}\"", escape_rust_str(spec.js_name)));
            }
        }

        let full_params = if spec.receiver.is_static() {
            params_str
        } else if params_str.is_empty() {
            "&self".to_owned()
        } else {
            format!("&self, {params_str}")
        };
        let ret_suffix = match &ret_ty {
            Some(ret) => format!(" -> {}", self.program.render_type(spec.scope_id, ret)),
            None => String::new(),
        };

        let kinds: Vec<WrapperParamKind> = if kept_method_tps.is_empty() {
            prepared_params
                .iter()
                .map(|(_, ty)| self.classify_ergonomic_param(spec.scope_id, ty))
                .collect()
        } else {
            prepared_params
                .iter()
                .map(|(_, ty)| WrapperParamKind::Direct(ty.clone()))
                .collect()
        };

        if !kinds.iter().any(WrapperParamKind::needs_wrapper) {
            emit_doc_comment(out.bindings, doc, spec.indent);
            let _ = writeln!(out.bindings, "{pad}#[js({})]", attr_parts.join(", "));
            let _ = writeln!(
                out.bindings,
                "{pad}pub fn {rust_fn}{generics_decl}({full_params}){ret_suffix};\n"
            );
            return;
        }

        let raw_fn = format!("__mires_raw_{}", strip_raw_prefix(rust_fn));
        let _ = writeln!(out.bindings, "{pad}#[js({})]", attr_parts.join(", "));
        let _ = writeln!(
            out.bindings,
            "{pad}fn {raw_fn}{generics_decl}({full_params}){ret_suffix};\n"
        );

        let mut taken = owner_base_set.clone();
        let built =
            self.build_wrapper_sig_and_args(&prepared_params, &kinds, &mut taken, spec.scope_id);
        let wpad = " ".repeat(out.wrapper_indent);
        let marker_decl = format_generics(&built.marker_generics);
        let wrapper_params_str = built.wrapper_params.join(", ");
        let (wrapper_full_params, callee) = if spec.receiver.is_static() {
            (wrapper_params_str, format!("Self::{raw_fn}"))
        } else if wrapper_params_str.is_empty() {
            ("&self".to_owned(), format!("self.{raw_fn}"))
        } else {
            (
                format!("&self, {wrapper_params_str}"),
                format!("self.{raw_fn}"),
            )
        };
        emit_doc_comment(out.wrappers, doc, out.wrapper_indent);
        let _ = writeln!(out.wrappers, "{wpad}#[inline]");
        let _ = writeln!(
            out.wrappers,
            "{wpad}pub fn {rust_fn}{marker_decl}({wrapper_full_params}){ret_suffix} {{"
        );
        let _ = writeln!(
            out.wrappers,
            "{wpad}    {callee}({})",
            built.call_args.join(", ")
        );
        let _ = writeln!(out.wrappers, "{wpad}}}\n");
    }

    pub(super) fn emit_index_signature(
        &mut self,
        out: &mut String,
        spec: &IndexSignatureSpec<'_>,
        owner: &ImplMemberCtx<'_>,
        used_methods: &mut BTreeSet<String>,
    ) {
        let pad = " ".repeat(owner.indent);
        let key_ident = sanitize_param_ident(spec.key_name, 0);
        let key_ty = self.program.map_type(
            spec.key_type,
            TypePos::Param,
            owner.scope_id,
            owner.type_params,
            Some(owner.self_name),
            Some(&mut self.sink),
        );
        let key_rendered = self.program.render_type(owner.scope_id, &key_ty);
        let val_ret = self
            .program
            .map_type(
                spec.value_type,
                TypePos::Return,
                owner.scope_id,
                owner.type_params,
                Some(owner.self_name),
                Some(&mut self.sink),
            )
            .non_unit_or_js_value();
        let nullable = self.program.is_nullable_return(owner.scope_id, &val_ret);
        let val_ret_rendered = self.program.render_type(owner.scope_id, &val_ret);

        let get_fn = allocate_unique_fn_ident("get_index", used_methods);
        let get_attr = if nullable {
            "#[js(nullable, index)]"
        } else {
            "#[js(index)]"
        };
        emit_doc_comment(out, spec.doc, owner.indent);
        let _ = writeln!(out, "{pad}{get_attr}");
        let _ = writeln!(
            out,
            "{pad}pub fn {get_fn}(&self, {key_ident}: {key_rendered}) -> {val_ret_rendered};\n"
        );

        if !spec.readonly {
            let set_fn = allocate_unique_fn_ident("set_index", used_methods);
            let val_param = self.program.map_type(
                spec.value_type,
                TypePos::Param,
                owner.scope_id,
                owner.type_params,
                Some(owner.self_name),
                Some(&mut self.sink),
            );
            let val_param_rendered = self.program.render_type(owner.scope_id, &val_param);
            let val_ident = if key_ident == "value" { "val" } else { "value" };
            let _ = writeln!(out, "{pad}#[js(index_set)]");
            let _ = writeln!(
                out,
                "{pad}pub fn {set_fn}(&self, {key_ident}: {key_rendered}, {val_ident}: {val_param_rendered});\n"
            );
        }
    }

    pub(super) fn prepare_fn_params(
        &mut self,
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
            out.push((rust_name, rust_ty));
        }

        (out, is_variadic)
    }

    pub(super) fn render_prepared_params(
        &self,
        scope_id: ScopeId<'_>,
        params: &[(String, RustType)],
    ) -> String {
        params
            .iter()
            .map(|(rust_name, rust_ty)| {
                let ty_rendered = self.program.render_type(scope_id, rust_ty);
                format!("{rust_name}: {ty_rendered}")
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub(super) fn map_rest_param_type(
        &mut self,
        ty: &TsType,
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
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

    pub(super) fn map_return_type(
        &mut self,
        ret: Option<&TsType>,
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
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
