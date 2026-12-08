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
use super::render::{EmitContext, MethodEmitSpec};
use super::rust_type::{RustType, TypePos};
use super::scope::ScopeId;
use super::ts_ops::{
    substitute_class_member, substitute_param, substitute_type, substitute_type_ref,
    type_param_ref, unwrap_parens,
};

impl<'a> EmitContext<'a> {
    pub(super) fn emit_class(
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
        let type_param_set: BTreeSet<String> = type_param_list.iter().cloned().collect();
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
        let mut explicit_getters: BTreeSet<(bool, String)> = BTreeSet::new();
        let mut explicit_setters: BTreeSet<(bool, String)> = BTreeSet::new();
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

        let mut used_methods: BTreeSet<String> = ["as_value", "from_value_unchecked"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut seen_props: BTreeSet<(bool, String)> = BTreeSet::new();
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

    #[expect(
        clippy::too_many_arguments,
        reason = "constructor emission requires explicit class and scope context"
    )]
    pub(super) fn emit_constructor(
        &mut self,
        out: &mut String,
        doc: Option<&str>,
        params: &[TsParam],
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: &str,
        indent: usize,
        used_methods: &mut BTreeSet<String>,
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

    #[expect(
        clippy::too_many_arguments,
        reason = "getter emission requires class, scope, and nullability context"
    )]
    pub(super) fn emit_class_getter(
        &mut self,
        out: &mut String,
        doc: Option<&str>,
        js_name: &str,
        ty: &TsType,
        optional: bool,
        is_static: bool,
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: &str,
        indent: usize,
        used_methods: &mut BTreeSet<String>,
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

    #[expect(
        clippy::too_many_arguments,
        reason = "setter emission requires class, scope, and optionality context"
    )]
    pub(super) fn emit_class_setter(
        &mut self,
        out: &mut String,
        doc: Option<&str>,
        js_name: &str,
        ty: &TsType,
        optional: bool,
        is_static: bool,
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: &str,
        indent: usize,
        used_methods: &mut BTreeSet<String>,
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
        let mut owner_set: BTreeSet<String> = spec.owner_type_params.iter().cloned().collect();
        let mut method_generics = Vec::new();
        let mut renames: BTreeMap<String, TsType> = BTreeMap::new();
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

    #[expect(
        clippy::too_many_arguments,
        reason = "index signature emission requires key/value, scope, and owner context"
    )]
    pub(super) fn emit_index_signature(
        &mut self,
        out: &mut String,
        doc: Option<&str>,
        key_name: &str,
        key_type: &TsType,
        value_type: &TsType,
        readonly: bool,
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: &str,
        indent: usize,
        used_methods: &mut BTreeSet<String>,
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

    pub(super) fn format_fn_params(
        &mut self,
        params: &[TsParam],
        scope_id: ScopeId<'_>,
        type_params: &BTreeSet<String>,
        self_name: Option<&str>,
    ) -> (String, bool) {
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
            let ty_rendered = self.program.render_type(scope_id, &rust_ty);
            out.push(format!("{rust_name}: {ty_rendered}"));
        }

        (out.join(", "), is_variadic)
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
