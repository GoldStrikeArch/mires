//! Export boundary facade synthesis for `#[js_export]`, `js-str=bytes`/fat-slice `str`, and
//! `#[track_caller]` `Location` parameters.

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::std_index::StdCrateIndex;
use crate::diag::Sink;
use crate::item::{BodyRef, ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::jir::semantic::{Callee, Terminator};
use crate::jir::types::{TypeId, TypeKind, TypeTable};
use crate::jir::{DefinitionId, Interns};
use crate::jsast;
use crate::lower::bstr::{self, Crossing};
use crate::lower::js::constant::{resolve_location_field_keys, LocationKeysOutcome};
use crate::lower::js::export_boundary::{
    format_boundary_export_name, needs_js_export_wrapper_with_checks, BoundaryCx, MarshalRecorder,
};
use crate::lower::js::value;
use crate::lower::StrWireRepr;
use crate::opts::Opts;

use super::SHIM_NAMESPACE;

/// Resolved field keys and representation of `core::panic::Location`.
struct PanicLocationKeys {
    file: String,
    file_is_mut_str: bool,
    line: String,
    col: String,
}

/// Returns the `core::panic::Location` ADT definition referenced by any `caller_location`
/// intrinsic inside `body`, if present.
pub(crate) fn item_caller_location_def(
    body: BodyRef<'_>,
    interns: &Interns,
) -> Option<DefinitionId> {
    let types = &interns.types;
    match body {
        BodyRef::Decoded(body) => {
            for block in body.function_blocks() {
                let Terminator::Call(call) = &block.terminator else {
                    continue;
                };
                if let Callee::Intrinsic { name, .. } = &call.callee {
                    if interns.str(*name) == Some("caller_location") {
                        let loc_ty = value::pointee_of(types, call.destination.ty)
                            .unwrap_or(call.destination.ty);
                        if let Some(TypeKind::Adt { def, .. }) =
                            types.get(types.peeled(loc_ty)).map(|d| &d.kind)
                        {
                            return Some(*def);
                        }
                    }
                }
            }
            None
        }
        BodyRef::EvictedFn(header) => {
            for &loc_ty in &header.caller_location_tys {
                if let Some(TypeKind::Adt { def, .. }) =
                    types.get(types.peeled(loc_ty)).map(|d| &d.kind)
                {
                    return Some(*def);
                }
            }
            None
        }
    }
}

/// Collects global `core::panic::Location` definition IDs and `core` crate IDs across the link
/// table so `panic_location_field_keys` can disambiguate `core::panic::Location` from user structs
/// named `Location`.
pub(crate) fn collect_panic_location_context(
    table: &BTreeMap<JsName, LinkItem>,
) -> (BTreeSet<DefinitionId>, BTreeSet<u64>) {
    let mut global_loc_defs = BTreeSet::new();
    for item in table.values() {
        let (Some(body), Some(interns)) = (item.jir.body_ref(), item.jir.interns()) else {
            continue;
        };
        if let Some(def) = item_caller_location_def(body, interns) {
            global_loc_defs.insert(def);
        }
    }
    let std_index = StdCrateIndex::discover(table);
    (global_loc_defs, std_index.core_crate_ids().clone())
}

fn panic_location_field_keys(
    types: &TypeTable,
    interns: &Interns,
    body: Option<BodyRef<'_>>,
    global_loc_defs: &BTreeSet<DefinitionId>,
    core_crate_ids: &BTreeSet<u64>,
) -> PanicLocationKeys {
    let mut exact_tys = BTreeSet::new();
    let mut own_crate = None;
    if let Some(body) = body {
        own_crate = Some(body.item().definition.crate_id);
        match body {
            BodyRef::Decoded(body) => {
                for block in body.function_blocks() {
                    if let Terminator::Call(call) = &block.terminator {
                        if let Callee::Intrinsic { name, .. } = &call.callee {
                            if interns.str(*name) == Some("caller_location") {
                                let loc_ty = value::pointee_of(types, call.destination.ty)
                                    .unwrap_or(call.destination.ty);
                                exact_tys.insert(types.peeled(loc_ty));
                            }
                        }
                    }
                }
            }
            BodyRef::EvictedFn(header) => {
                for &loc_ty in &header.caller_location_tys {
                    exact_tys.insert(types.peeled(loc_ty));
                }
            }
        }
    }
    let (file, file_is_mut_str, line, col) = match resolve_location_field_keys(
        types,
        interns,
        &exact_tys,
        global_loc_defs,
        core_crate_ids,
        own_crate,
        false,
    ) {
        Ok(LocationKeysOutcome::Found(keys)) => keys,
        _ => (
            "filename".to_owned(),
            false,
            "line".to_owned(),
            "col".to_owned(),
        ),
    };
    PanicLocationKeys {
        file,
        file_is_mut_str,
        line,
        col,
    }
}

/// Builds the `(param_name, converted_expr)` pair for an exported `#[track_caller]` function's
/// trailing `Location` argument across all facade modes (`#[js_export]`, `js-str=bytes`/fat-slice,
/// and default UTF-16 `NonNull<str>` `Location`).
///
/// The emitted expression defaults omitted/`null` arguments to a synthetic `<host>:0:1` location
/// and converts plain host string filenames into the target Rust representation while leaving
/// already-converted Rust `Location` objects untouched.
fn build_caller_location_arg(keys: PanicLocationKeys, mode: StrWireRepr) -> (String, jsast::Expr) {
    let loc_param = "a_loc".to_owned();
    let loc_id = jsast::id(loc_param.clone());
    let file_member = jsast::member(loc_id.clone(), keys.file.clone());
    let wrap_string_field = |converted_file: jsast::Expr, file_member: jsast::Expr| {
        jsast::cond(
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::unary(jsast::UnOp::TypeOf, file_member),
                jsast::string("string"),
            ),
            jsast::object(vec![
                (keys.file.clone(), converted_file),
                (
                    keys.line.clone(),
                    jsast::member(loc_id.clone(), keys.line.clone()),
                ),
                (
                    keys.col.clone(),
                    jsast::member(loc_id.clone(), keys.col.clone()),
                ),
            ]),
            loc_id.clone(),
        )
    };
    let (default_file, wrapped_loc) = match (mode, keys.file_is_mut_str) {
        (StrWireRepr::Bytes | StrWireRepr::HostUtf16, true) | (StrWireRepr::FatSlice, _) => {
            let default_file = bstr::ByteStrExpr::literal("<host>")
                .into_fat_slice()
                .into_expr();
            let converted_file = bstr::HostStrExpr::from_host(file_member.clone())
                .encode_to_fat_slice()
                .into_expr();
            (default_file, wrap_string_field(converted_file, file_member))
        }
        (StrWireRepr::HostUtf16, false) => {
            let default_file = jsast::string("<host>");
            let converted_file = bstr::HostStrExpr::from_host(file_member.clone())
                .sanitize_for_host_utf16()
                .into_expr();
            (default_file, wrap_string_field(converted_file, file_member))
        }
        (StrWireRepr::Bytes, false) => {
            let default_file = bstr::ByteStrExpr::literal("<host>").into_expr();
            let loc_spec = jsast::object_of(vec![
                ("k", jsast::string("o")),
                (
                    "f",
                    jsast::object(vec![(keys.file.clone(), jsast::string("s"))]),
                ),
            ]);
            let wrapped = jsast::rt_call("bstr_ref_in", vec![loc_id.clone(), loc_spec]);
            (default_file, wrapped)
        }
    };
    let default_loc = jsast::object(vec![
        (keys.file, default_file),
        (keys.line, jsast::num(0)),
        (keys.col, jsast::num(1)),
    ]);
    let loc_expr = jsast::cond(
        jsast::binary(jsast::BinOp::Eq, loc_id, jsast::null()),
        default_loc,
        wrapped_loc,
    );
    (loc_param, loc_expr)
}

fn export_source_location(item: &LinkItem) -> Option<String> {
    let origins = item.jir.origins()?;
    let interns = item.jir.interns()?;
    let fact_id = origins
        .root
        .or_else(|| origins.origins.iter().find_map(|origin| origin.source))?;
    let fact = interns.source_fact(fact_id)?;
    let file = interns.str(fact.file)?;
    if file.is_empty() {
        return None;
    }
    Some(format!("{file}:{}:{}", fact.line, fact.col + 1))
}

fn build_unsupported_export_zombie(
    item: &LinkItem,
    name: &JsName,
    reason: String,
) -> mires_object::item::Zombie {
    let raw_export = item
        .linkage
        .fixed_name_str()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| name.as_str());
    let export_display = format_boundary_export_name(raw_export);
    if let Some(source_loc) = export_source_location(item) {
        mires_object::item::Zombie {
            loc: source_loc,
            message: format!("cannot export `{export_display}`: {reason}"),
        }
    } else {
        mires_object::item::Zombie {
            loc: format!("cannot export `{export_display}`"),
            message: reason,
        }
    }
}

/// Wraps exported `#[js_export]` (`BodySemantic::JsExport`) functions in thin external JavaScript
/// boundary facades (`name -> name$rs`) whenever their signature needs JS↔Rust marshaling (or
/// `js-str=bytes` string conversion).
///
/// The compiled Rust body stays unmodified under `name$rs`, so Rust-to-Rust callers (recursion,
/// sibling functions, function pointers, and `cargo mires test` unit tests) pass and receive pure
/// Rust representations. Identity-only exports emit zero wrapper code.
pub(super) fn js_export_facades(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    heap: &crate::analysis::heap::HeapPlan,
    opts: &Opts,
    str_repr_for: impl Fn(&JsName) -> StrWireRepr,
) -> Vec<(JsName, JsName)> {
    let mut recorder = MarshalRecorder::with_reserved(table.keys().map(|k| k.as_str().to_owned()))
        .with_boundary_checks(opts.boundary_checks);
    let mut eligible = Vec::new();

    // Pass 1: scan every eligible `#[js_export]` signature into the shared marshaling recorder so
    // cyclic ADTs and types shared across multiple exports hoist once into `$m_in_N` / `$m_out_N`.
    let mut unsupported_zombies: Vec<(JsName, String)> = Vec::new();
    for name in reachable.iter() {
        let Some(item) = table.get(name) else {
            continue;
        };
        if !item.linkage.is_exported() {
            continue;
        }
        let (Some(semantic), Some(signature), Some(interns)) = (
            item.jir.semantic(),
            item.jir.fn_signature(),
            item.jir.interns(),
        ) else {
            continue;
        };
        if !semantic.is_js_export() {
            continue;
        }
        if signature.abi.spread.is_some()
            || usize::from(signature.abi.parameters)
                != signature.arguments.len() + usize::from(signature.abi.caller_location)
        {
            continue;
        }
        let str_repr = str_repr_for(name);
        let boundary = BoundaryCx {
            table: &interns.types,
            interns,
            heap,
            str_repr,
        };
        if let Some(reason) = crate::lower::js::export_boundary::find_unsupported_nested_collection(
            &boundary, signature,
        ) {
            unsupported_zombies.push((name.clone(), reason));
            continue;
        }
        let checks = opts.boundary_checks && !semantic.is_js_export_unchecked();
        if !needs_js_export_wrapper_with_checks(&boundary, signature, checks) {
            continue;
        }
        recorder.record_signature_with_checks(&boundary, signature, checks);
        eligible.push((name.clone(), checks));
    }

    for (name, reason) in unsupported_zombies {
        if let Some(item) = table.get_mut(&name) {
            item.zombies
                .push(build_unsupported_export_zombie(item, &name, reason));
        }
    }

    if eligible.is_empty() {
        return Vec::new();
    }

    // Pass 2: freeze the recorded reuse/cycle graph and build export facades against the pool.
    let mut pool = recorder.finalize();
    let mut loc_ctx: Option<(BTreeSet<DefinitionId>, BTreeSet<u64>)> = None;
    let mut facades = Vec::new();
    let mut reserved_inners: BTreeSet<JsName> = BTreeSet::new();

    for (name, checks) in &eligible {
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body), Some(interns)) = (item.jir.body_ref(), item.jir.interns()) else {
            continue;
        };
        let Some(signature) = body.fn_signature() else {
            continue;
        };
        let str_repr = str_repr_for(name);
        let boundary = BoundaryCx {
            table: &interns.types,
            interns,
            heap,
            str_repr,
        };
        let mut inner = JsName::new(format!("{}$rs", name.as_str()));
        if table.contains_key(&inner) || reserved_inners.contains(&inner) {
            let mut suffix = 0u32;
            loop {
                let candidate = JsName::new(format!("{}$rs{suffix}", name.as_str()));
                if !table.contains_key(&candidate) && !reserved_inners.contains(&candidate) {
                    inner = candidate;
                    break;
                }
                suffix += 1;
            }
        }
        let loc_arg = if signature.abi.caller_location {
            let (global_loc_defs, core_crate_ids) =
                loc_ctx.get_or_insert_with(|| collect_panic_location_context(table));
            let keys = panic_location_field_keys(
                &interns.types,
                interns,
                Some(body),
                global_loc_defs,
                core_crate_ids,
            );
            Some(build_caller_location_arg(keys, str_repr))
        } else {
            None
        };
        let param_names: Option<Vec<String>> = item
            .dts
            .as_ref()
            .map(|dts| dts.params.iter().map(|p| p.name.clone()).collect());
        if let Some(decl) = pool.build_export_wrapper_named_with_checks(
            &boundary,
            name.as_str(),
            inner.as_str(),
            signature,
            param_names.as_deref(),
            loc_arg,
            *checks,
        ) {
            reserved_inners.insert(inner.clone());
            facades.push((name.clone(), inner, decl));
        }
    }
    let moved = install_export_facades(table, reachable, facades, "js_export wrapper", opts);

    let helpers = pool.finish();
    if !helpers.is_empty() {
        let minify_enabled = opts.minify.is_enabled();
        let print_opts = jsast::PrintOptions::from_opts(opts);
        for (helper_name, mut decl) in helpers {
            if minify_enabled {
                crate::minify::shorten_locals_for_measurement(&mut decl);
            }
            let mut refs: BTreeSet<JsName> = BTreeSet::new();
            jsast::visit_free_idents(&decl, &mut |ident| {
                if ident != helper_name.as_str() {
                    refs.insert(JsName::new(ident.to_owned()));
                }
            });
            let js_name = JsName::new(helper_name.clone());
            let helper_item = LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: jsast::program_to_string_with_options(std::slice::from_ref(&decl), print_opts),
                refs,
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: format!("{helper_name} (js_export marshal helper)"),
                crate_name: "generated".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: Default::default(),
            };
            table.insert(js_name.clone(), helper_item);
            reachable.push(js_name);
        }
    }

    moved
}

/// `js-str=bytes` / fat-slice `str`: an exported function that takes or returns a `str` gets a
/// **facade**.
///
/// An export is the item itself, called by the host under its fixed name, so the host's text
/// would reach a byte-string body unencoded and Rust's byte string would reach the host
/// undecoded. The body is renamed `<name>$bstr` (or `<name>$fstr`) — every reference to it in the
/// program with it, so a Rust caller keeps calling the body directly and converts nothing — and a
/// facade takes the exported name: `function name(a0, a1) { return <out>(name$bstr(<in>(a0), a1)); }`,
/// each argument and the result converted wherever they reach a `str` (`bstr::host_convert`: the
/// value itself, a field, an element, a variant payload, a shared pointee). A signature that
/// conversion cannot rebuild exactly is refused with the reason, and so is one whose JavaScript
/// parameters are not one per Rust argument.
pub(super) fn byte_string_facades(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    str_repr_for: impl Fn(&JsName) -> StrWireRepr,
    opts: &Opts,
) -> Vec<(JsName, JsName)> {
    let (global_loc_defs, core_crate_ids) = collect_panic_location_context(table);
    let mut facades = Vec::new();
    let mut any_fat = false;
    for name in reachable.iter() {
        let Some(item) = table.get(name) else {
            continue;
        };
        if !item.linkage.is_exported() {
            continue;
        }
        let s = name.as_str();
        if s == "rust_begin_unwind" || s.ends_with("17rust_begin_unwind") {
            continue;
        }
        let (Some(body), Some(interns)) = (item.jir.body_ref(), item.jir.interns()) else {
            continue;
        };
        let Some(signature) = body.fn_signature() else {
            continue;
        };
        let mode = str_repr_for(name);
        let is_fat = mode.is_fat();
        any_fat |= is_fat;
        let types = &interns.types;
        let reaches = |ty: &TypeId| bstr::reaches_str(types, *ty);
        let any_arg_reaches = signature.arguments.iter().any(reaches);
        let ret_reaches = reaches(&signature.result);
        if !any_arg_reaches && !ret_reaches && !signature.abi.caller_location {
            continue;
        }
        if mode.is_host_utf16() && !any_arg_reaches && !signature.abi.caller_location {
            continue;
        }
        let refuse = |why: &str| {
            dcx.err(format!(
                "mires: cannot give the exported `{}` a string boundary facade: {why}",
                name.as_str()
            ))
        };
        if signature.abi.spread.is_some()
            || usize::from(signature.abi.parameters)
                != signature.arguments.len() + usize::from(signature.abi.caller_location)
        {
            refuse("its JavaScript parameters are not one per Rust argument");
            continue;
        }
        let suffix = if is_fat {
            "fstr"
        } else if mode.is_host_utf16() {
            "hstr"
        } else {
            "bstr"
        };
        let inner = JsName::new(format!("{}${suffix}", name.as_str()));
        if table.contains_key(&inner) {
            refuse("its body's private name is taken");
            continue;
        }
        let mut params: Vec<String> = (0..signature.arguments.len())
            .map(|i| format!("a{i}"))
            .collect();
        let arguments: Result<Vec<_>, String> = signature
            .arguments
            .iter()
            .zip(&params)
            .map(|(ty, param)| {
                bstr::host_convert_for(
                    types,
                    interns,
                    *ty,
                    jsast::id(param.clone()),
                    Crossing::In,
                    mode,
                )
            })
            .collect();
        let mut arguments = match arguments {
            Ok(arguments) => arguments,
            Err(why) => {
                refuse(&why);
                continue;
            }
        };
        if signature.abi.caller_location {
            let keys = panic_location_field_keys(
                types,
                interns,
                Some(body),
                &global_loc_defs,
                &core_crate_ids,
            );
            let (loc_param, loc_expr) = build_caller_location_arg(keys, mode);
            params.push(loc_param);
            arguments.push(loc_expr);
        }
        let call = jsast::call(jsast::id(inner.as_str().to_owned()), arguments);
        let result = match bstr::host_convert_for(
            types,
            interns,
            signature.result,
            call,
            Crossing::Out,
            mode,
        ) {
            Ok(result) => result,
            Err(why) => {
                refuse(&why);
                continue;
            }
        };
        let decl = jsast::function(name.as_str().to_owned(), params, vec![jsast::ret(result)]);
        facades.push((name.clone(), inner, decl));
    }
    install_export_facades(
        table,
        reachable,
        facades,
        if any_fat {
            "fat-str facade"
        } else {
            "bstr facade"
        },
        opts,
    )
}

fn install_export_facades(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    facades: Vec<(JsName, JsName, jsast::Stmt)>,
    label: &str,
    opts: &Opts,
) -> Vec<(JsName, JsName)> {
    if facades.is_empty() {
        return Vec::new();
    }
    let moved: Vec<(JsName, JsName)> = facades
        .iter()
        .map(|(name, inner, _)| (name.clone(), inner.clone()))
        .collect();
    let renames: BTreeMap<String, String> = facades
        .iter()
        .map(|(name, inner, _)| (name.as_str().to_owned(), inner.as_str().to_owned()))
        .collect();
    for item in table.values_mut() {
        if !item.refs.iter().any(|r| renames.contains_key(r.as_str()))
            && !renames.contains_key(item.name.as_str())
        {
            continue;
        }
        let (js, map) = crate::minify::apply_renames_mapped(&item.js, &item.map, &renames);
        item.js = js;
        item.map = map;
        item.refs = std::mem::take(&mut item.refs)
            .into_iter()
            .map(|r| match renames.get(r.as_str()) {
                Some(to) => JsName::new(to.clone()),
                None => r,
            })
            .collect();
    }
    let minify_enabled = opts.minify.is_enabled();
    let print_opts = jsast::PrintOptions::from_opts(opts);
    for (name, inner, mut decl) in facades {
        let Some(mut body) = table.remove(&name) else {
            continue;
        };
        if minify_enabled {
            crate::minify::shorten_locals_for_measurement(&mut decl);
        }
        let mut refs: BTreeSet<JsName> = BTreeSet::new();
        refs.insert(inner.clone());
        refs.insert(JsName::new(SHIM_NAMESPACE.to_owned()));
        jsast::visit_free_idents(&decl, &mut |ident| {
            if ident != name.as_str() {
                refs.insert(JsName::new(ident.to_owned()));
            }
        });
        let facade = LinkItem {
            name: name.clone(),
            kind: ItemKind::Fn,
            js: jsast::program_to_string_with_options(std::slice::from_ref(&decl), print_opts),
            refs,
            zombies: Vec::new(),
            linkage: body.linkage.clone(),
            debug_path: format!("{} ({label})", body.debug_path),
            crate_name: body.crate_name.clone(),
            synthesized: None,
            map: ItemMap::default(),
            dts: body.dts.take(),
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        body.name = inner.clone();
        body.linkage = Linkage::internal();
        table.insert(inner.clone(), body);
        table.insert(name, facade);
        reachable.push(inner);
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::LinkJir;
    use mires_object::jir::origin::{OriginTable, SourceFact};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, FnBody, ItemId, Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::TypeId;
    use mires_object::jir::{DefinitionId, Interns};
    use std::sync::Arc;

    fn make_export_item(
        export_name: &str,
        debug_path: &str,
        with_origin: bool,
    ) -> (JsName, LinkItem) {
        let mut interns = Interns::default();
        let path_sid = interns.intern_str(debug_path);
        let mut origins = OriginTable::empty(path_sid);
        if with_origin {
            let file = interns.intern_str("src/lib.rs");
            let fact = interns.intern_source_fact(SourceFact {
                file,
                line: 14,
                col: 4,
            });
            origins.root = Some(fact);
        }
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let js_name = JsName::new(export_name.to_owned());
        let body = Body::Function(FnBody {
            item: item_id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::JsExport,
            signature: Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: TypeId(0),
            },
        });
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id));
        let jir = LinkJir::Decoded {
            summary: Box::new(summary),
            object: None,
            linked_interns: Some(Arc::new(interns)),
            body: Box::new(body),
            origins: with_origin.then(|| Box::new(origins)),
        };
        let item = LinkItem {
            name: js_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::exported(js_name.clone()),
            debug_path: debug_path.to_owned(),
            crate_name: "demo".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        };
        (js_name, item)
    }

    #[test]
    fn unsupported_export_zombie_uses_export_name_and_source_location_not_mangled_wrapper() {
        let (name, item) = make_export_item("bad_fn", "_::_::__mires_export", true);
        let z = build_unsupported_export_zombie(&item, &name, "cannot marshal `Rc<T>`".to_owned());
        assert_eq!(z.loc, "src/lib.rs:14:5");
        assert_eq!(z.message, "cannot export `bad_fn`: cannot marshal `Rc<T>`");

        let (no_orig_name, no_orig_item) =
            make_export_item("bad_fn", "_::_::__mires_export", false);
        let z2 = build_unsupported_export_zombie(
            &no_orig_item,
            &no_orig_name,
            "cannot marshal `Rc<T>`".to_owned(),
        );
        assert_eq!(z2.loc, "cannot export `bad_fn`");
        assert_eq!(z2.message, "cannot marshal `Rc<T>`");
        assert!(!z2.loc.contains("__mires_export"));

        let (cls_name, cls_item) =
            make_export_item("__mires_cls$Counter$new", "_::_::__mires_export", true);
        let z3 = build_unsupported_export_zombie(
            &cls_item,
            &cls_name,
            "cannot marshal `dyn Trait`".to_owned(),
        );
        assert_eq!(z3.loc, "src/lib.rs:14:5");
        assert_eq!(
            z3.message,
            "cannot export `new Counter`: cannot marshal `dyn Trait`"
        );
    }
}
