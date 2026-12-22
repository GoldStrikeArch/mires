//! Class, constructor, getter, setter, method, and index-signature emission.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ast::{ParamKind, TsClass, TsClassMember, TsParam, TsPrimitive, TsType};

use super::ident::{
    allocate_unique_fn_ident, class_rust_ident, emit_doc_comment, escape_rust_str,
    format_extends_attr, format_generics, is_js_ident, is_js_name, qualify_js_name,
    sanitize_generic_param_ident, sanitize_param_ident, sanitize_snake_ident,
    sanitize_type_params_with_renames, strip_raw_prefix,
};
use super::render::{EmitContext, MethodEmitSpec, ScopeEmitCtx};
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
    pub(super) fn emit_class(&mut self, out: &mut String, cls: &TsClass, scope: ScopeEmitCtx<'_>) {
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
        let (type_param_list, param_renames) = sanitize_type_params_with_renames(&cls.type_params);
        let type_param_set: BTreeSet<String> = type_param_list.iter().cloned().collect();
        let all_indices: Vec<usize> = (0..type_param_list.len()).collect();
        let decl_generics = self.format_decl_generics_with_defaults(
            &cls.type_params,
            &type_param_list,
            &param_renames,
            &all_indices,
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
        if let Some(ext_attr) = format_extends_attr(&extends_paths) {
            type_attrs.push(ext_attr);
        }

        emit_doc_comment(out, cls.doc.as_deref(), indent);
        if !type_attrs.is_empty() {
            let _ = writeln!(out, "{pad}#[js({})]", type_attrs.join(", "));
        }
        let _ = writeln!(out, "{pad}pub type {rust_name}{decl_generics};\n");

        let renamed_members: Vec<TsClassMember> = if param_renames.is_empty() {
            cls.members.clone()
        } else {
            cls.members
                .iter()
                .map(|m| substitute_class_member(m, &param_renames))
                .collect()
        };

        let mut used_methods: BTreeSet<String> = ["as_value", "from_value_unchecked"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut impl_body = String::new();
        let member_owner = ImplMemberCtx {
            scope_id,
            type_params: &type_param_set,
            self_name: &rust_name,
            indent: indent + 4,
        };

        self.emit_class_members(
            &mut impl_body,
            &renamed_members,
            &type_param_list,
            &member_owner,
            cls.is_abstract,
            internal_only,
            &mut used_methods,
        );

        if !impl_body.is_empty() {
            let _ = writeln!(
                out,
                "{pad}impl{generics_decl} {rust_name}{generics_decl} {{"
            );
            out.push_str(&impl_body);
            let _ = writeln!(out, "{pad}}}\n");
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper splitting class header and member emission to keep functions concise"
    )]
    fn emit_class_members(
        &mut self,
        impl_body: &mut String,
        renamed_members: &[TsClassMember],
        type_param_list: &[String],
        member_owner: &ImplMemberCtx<'_>,
        is_abstract: bool,
        internal_only: bool,
        used_methods: &mut BTreeSet<String>,
    ) {
        let mut explicit_getters: BTreeSet<(bool, String)> = BTreeSet::new();
        let mut explicit_setters: BTreeSet<(bool, String)> = BTreeSet::new();
        for member in renamed_members {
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
        let mut seen_props: BTreeSet<(bool, String)> = BTreeSet::new();

        for member in renamed_members {
            match member {
                TsClassMember::Constructor { doc, params } => {
                    if is_abstract || internal_only {
                        continue;
                    }
                    self.emit_constructor(
                        impl_body,
                        doc.as_deref(),
                        params,
                        member_owner,
                        used_methods,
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
                        impl_body,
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
                        impl_body,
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
                            impl_body,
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
                            impl_body,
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
                        impl_body,
                        &MethodEmitSpec {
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
                        },
                        used_methods,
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
                        impl_body,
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

    pub(super) fn emit_constructor(
        &mut self,
        out: &mut String,
        doc: Option<&str>,
        params: &[TsParam],
        owner: &ImplMemberCtx<'_>,
        used_methods: &mut BTreeSet<String>,
    ) {
        let pad = " ".repeat(owner.indent);
        let (params_str, is_variadic) = self.format_fn_params(
            params,
            owner.scope_id,
            owner.type_params,
            Some(owner.self_name),
        );
        let rust_fn = allocate_unique_fn_ident("new", used_methods);
        let attr = if is_variadic {
            "#[js(variadic, constructor)]"
        } else {
            "#[js(constructor)]"
        };
        emit_doc_comment(out, doc, owner.indent);
        let _ = writeln!(out, "{pad}{attr}");
        let _ = writeln!(out, "{pad}pub fn {rust_fn}({params_str}) -> Self;\n");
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
        out: &mut String,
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

        emit_doc_comment(out, spec.doc, owner.indent);
        let _ = writeln!(out, "{pad}{attr}");
        if spec.receiver.is_static() {
            let _ = writeln!(out, "{pad}pub fn {rust_fn}(value: {param_rendered});\n");
        } else {
            let _ = writeln!(
                out,
                "{pad}pub fn {rust_fn}(&self, value: {param_rendered});\n"
            );
        }
    }

    pub(super) fn emit_class_method(
        &mut self,
        out: &mut String,
        spec: &MethodEmitSpec<'_>,
        used_methods: &mut BTreeSet<String>,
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
        let owner_base_set: BTreeSet<String> = spec.owner_type_params.iter().cloned().collect();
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

        let (candidate_method_tps, renamed_params, renamed_ret) = self
            .substitute_non_inferred_fn_defaults(
                spec.method_type_params,
                &method_generics,
                &renames,
                &owner_base_set,
                spec.params,
                spec.return_type,
                spec.scope_id,
                Some(spec.owner_name),
            );
        let mut active_set = owner_base_set;
        active_set.extend(candidate_method_tps.iter().cloned());

        let pad = " ".repeat(spec.indent);
        let (prepared_params, is_variadic) = self.prepare_fn_params(
            &renamed_params,
            spec.scope_id,
            &active_set,
            Some(spec.owner_name),
        );
        let ret_ty = self.map_return_type(
            renamed_ret.as_ref(),
            spec.scope_id,
            &active_set,
            Some(spec.owner_name),
        );
        let kept_method_tps: Vec<String> = candidate_method_tps
            .into_iter()
            .filter(|tp| {
                prepared_params.iter().any(|(_, ty)| ty.mentions_param(tp))
                    || ret_ty.as_ref().is_some_and(|r| r.mentions_param(tp))
            })
            .collect();
        let generics_decl = format_generics(&kept_method_tps);
        let params_str = self.render_prepared_params(spec.scope_id, &prepared_params);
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

    pub(super) fn format_fn_params(
        &mut self,
        params: &[TsParam],
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: Option<&str>,
    ) -> (String, bool) {
        let (prepared, is_variadic) =
            self.prepare_fn_params(params, scope_id, type_params, self_name);
        (
            self.render_prepared_params(scope_id, &prepared),
            is_variadic,
        )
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
