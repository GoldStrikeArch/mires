//! Export boundary facade synthesis for `#[js_export]`, `js-str=bytes`/fat-slice `str`, and
//! `#[track_caller]` `Location` parameters.

use std::collections::{BTreeMap, BTreeSet};

use crate::diag::Sink;
use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::jir::semantic::{BodySemantic, CallSemantic, Callee, StandardOperation, Terminator};
use crate::jir::types::{TypeId, TypeKind, TypeTable};
use crate::jir::{Body, DefinitionId, Interns};
use crate::jsast;
use crate::lower::bstr::{self, Crossing, StrHostMode};
use crate::lower::js::constant::{resolve_location_field_keys, LocationKeysOutcome};
use crate::lower::js::export_boundary::{
    build_js_export_wrapper_with_pool, needs_js_export_wrapper_with_checks, BoundaryCx, MarshalPool,
};
use crate::lower::js::value;
use crate::opts::Opts;

use super::SHIM_NAMESPACE;

/// How a `#[track_caller]` `Location`'s filename field is represented on the Rust side of an
/// export facade.
#[derive(Clone, Copy)]
enum LocationFilenameMode {
    /// Default UTF-16 `str`: plain JS string unless `Location::filename` is `NonNull<str>`
    /// (real `core`), which stores a `FatSlice` built by `__rt.str_bytes`.
    Utf16,
    /// `js-str=bytes`: `Uint8Array` (or `FatSlice` over `Uint8Array` when `filename` is
    /// `NonNull<str>`).
    Bytes,
    /// Fat-slice `str`: always a `FatSlice` built by `__rt.str_bytes`.
    FatSlice,
}

/// Resolved field keys and representation of `core::panic::Location`.
struct PanicLocationKeys {
    file: String,
    file_is_mut_str: bool,
    line: String,
    col: String,
}

/// Returns the `core::panic::Location` ADT definition referenced by any `caller_location`
/// intrinsic inside `body`, if present.
pub(crate) fn item_caller_location_def(body: &Body, interns: &Interns) -> Option<DefinitionId> {
    let types = &interns.types;
    for block in body.function_blocks() {
        let Terminator::Call(call) = &block.terminator else {
            continue;
        };
        if let Callee::Intrinsic { name, .. } = &call.callee {
            if interns.str(*name) == Some("caller_location") {
                let loc_ty =
                    value::pointee_of(types, call.destination.ty).unwrap_or(call.destination.ty);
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

/// Collects global `core::panic::Location` definition IDs and `core` crate IDs across the link
/// table so `panic_location_field_keys` can disambiguate `core::panic::Location` from user structs
/// named `Location`.
pub(crate) fn collect_panic_location_context(
    table: &BTreeMap<JsName, LinkItem>,
) -> (BTreeSet<DefinitionId>, BTreeSet<u64>) {
    let mut global_loc_defs = BTreeSet::new();
    let mut std_core_crates = BTreeSet::new();
    let mut named_core_crates = BTreeSet::new();
    for item in table.values() {
        let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
            continue;
        };
        if let Some(def) = item_caller_location_def(body, interns) {
            global_loc_defs.insert(def);
        }
        for block in body.function_blocks() {
            let Terminator::Call(call) = &block.terminator else {
                continue;
            };
            if let Callee::Direct {
                item: callee_item, ..
            } = &call.callee
            {
                if matches!(
                    call.semantic,
                    CallSemantic::Standard(op)
                        if op.is_str() || matches!(op, StandardOperation::SliceSwap)
                ) {
                    std_core_crates.insert(callee_item.definition.crate_id);
                }
            }
        }
        if item.crate_name == "core" {
            let (origin_crate, _) = crate::lower::semantic_ops::item_origin_info(item, interns);
            if origin_crate == "core" {
                named_core_crates.insert(body.item.definition.crate_id);
            }
        }
    }
    let core_crate_ids = if !std_core_crates.is_empty() {
        std_core_crates
    } else {
        named_core_crates
    };
    (global_loc_defs, core_crate_ids)
}

fn panic_location_field_keys(
    types: &TypeTable,
    interns: &Interns,
    body: Option<&Body>,
    global_loc_defs: &BTreeSet<DefinitionId>,
    core_crate_ids: &BTreeSet<u64>,
) -> PanicLocationKeys {
    let mut exact_tys = BTreeSet::new();
    let mut own_crate = None;
    if let Some(body) = body {
        own_crate = Some(body.item.definition.crate_id);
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
fn build_caller_location_arg(
    keys: PanicLocationKeys,
    mode: LocationFilenameMode,
) -> (String, jsast::Expr) {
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
        (LocationFilenameMode::Bytes, true) => {
            let default_file =
                jsast::rt_call("bstr_bytes", vec![bstr::literal_for("<host>", true)]);
            let converted_file = jsast::rt_call(
                "bstr_bytes",
                vec![jsast::rt_call("bstr_in", vec![file_member.clone()])],
            );
            (default_file, wrap_string_field(converted_file, file_member))
        }
        (LocationFilenameMode::Bytes, false) => {
            let default_file = bstr::literal_for("<host>", true);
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
        (LocationFilenameMode::FatSlice, _) | (LocationFilenameMode::Utf16, true) => {
            let default_file = jsast::rt_call("str_bytes", vec![jsast::string("<host>")]);
            let converted_file = jsast::rt_call("str_bytes", vec![file_member.clone()]);
            (default_file, wrap_string_field(converted_file, file_member))
        }
        (LocationFilenameMode::Utf16, false) => (jsast::string("<host>"), loc_id.clone()),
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
    fat_str: bool,
) -> Vec<(JsName, JsName)> {
    let bstr_enabled = !fat_str && bstr::enabled_for(opts);
    let loc_mode = if fat_str {
        LocationFilenameMode::FatSlice
    } else if bstr_enabled {
        LocationFilenameMode::Bytes
    } else {
        LocationFilenameMode::Utf16
    };
    let mut pool = MarshalPool::with_reserved(table.keys().map(|k| k.as_str().to_owned()))
        .with_boundary_checks(opts.boundary_checks);
    let mut eligible = Vec::new();

    // Pass 1: scan every eligible `#[js_export]` signature into the shared marshaling pool so
    // cyclic ADTs and types shared across multiple exports hoist once into `$m_in_N` / `$m_out_N`.
    for name in reachable.iter() {
        let Some(item) = table.get(name) else {
            continue;
        };
        if !item.linkage.exported {
            continue;
        }
        let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
            continue;
        };
        if body.semantic != BodySemantic::JsExport {
            continue;
        }
        let signature = &body.signature;
        if signature.abi.spread.is_some()
            || usize::from(signature.abi.parameters)
                != signature.arguments.len() + usize::from(signature.abi.caller_location)
        {
            continue;
        }
        let boundary = BoundaryCx {
            table: &interns.types,
            interns,
            heap,
            bstr: bstr_enabled,
            fat_str,
        };
        if !needs_js_export_wrapper_with_checks(&boundary, signature, opts.boundary_checks) {
            continue;
        }
        pool.record_signature(&boundary, signature);
        eligible.push(name.clone());
    }

    if eligible.is_empty() {
        return Vec::new();
    }

    // Pass 2: build export facades against the shared pool.
    let mut loc_ctx: Option<(BTreeSet<DefinitionId>, BTreeSet<u64>)> = None;
    let mut facades = Vec::new();
    let mut reserved_inners: BTreeSet<JsName> = BTreeSet::new();

    for name in &eligible {
        let Some(item) = table.get(name) else {
            continue;
        };
        let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
            continue;
        };
        let signature = &body.signature;
        let boundary = BoundaryCx {
            table: &interns.types,
            interns,
            heap,
            bstr: bstr_enabled,
            fat_str,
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
            Some(build_caller_location_arg(keys, loc_mode))
        } else {
            None
        };
        if let Some(decl) = build_js_export_wrapper_with_pool(
            &boundary,
            name.as_str(),
            inner.as_str(),
            signature,
            loc_arg,
            &mut pool,
        ) {
            reserved_inners.insert(inner.clone());
            facades.push((name.clone(), inner, decl));
        }
    }
    let moved = install_export_facades(table, reachable, facades, "js_export wrapper", opts);

    let helpers = pool.take_helpers();
    if !helpers.is_empty() {
        let minify_enabled = opts.minify.is_enabled();
        let style = match minify_enabled {
            true => jsast::Style::Compact,
            false => jsast::Style::Readable,
        };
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
                js: jsast::program_to_string_with_str_repr(
                    std::slice::from_ref(&decl),
                    style,
                    opts.ecma_target,
                    opts.str_repr,
                ),
                refs,
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: format!("{helper_name} (js_export marshal helper)"),
                crate_name: "generated".to_owned(),
                order: None,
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
    mode: StrHostMode,
    opts: &Opts,
) -> Vec<(JsName, JsName)> {
    let is_fat = mode == StrHostMode::FatSlice;
    let loc_mode = match mode {
        StrHostMode::FatSlice => LocationFilenameMode::FatSlice,
        StrHostMode::Bytes => LocationFilenameMode::Bytes,
    };
    let (global_loc_defs, core_crate_ids) = collect_panic_location_context(table);
    let mut facades = Vec::new();
    for name in reachable.iter() {
        let Some(item) = table.get(name) else {
            continue;
        };
        if !item.linkage.exported {
            continue;
        }
        let s = name.as_str();
        if s == "rust_begin_unwind" || s.ends_with("17rust_begin_unwind") {
            continue;
        }
        let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
            continue;
        };
        let types = &interns.types;
        let signature = &body.signature;
        let reaches = |ty: &TypeId| bstr::reaches_str(types, *ty);
        if !signature.arguments.iter().any(reaches)
            && !reaches(&signature.result)
            && !signature.abi.caller_location
        {
            continue;
        }
        let refuse = |why: &str| {
            dcx.err(format!(
                "rustc_codegen_js: cannot give the exported `{}` a string boundary facade: {why}",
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
        let inner = JsName::new(format!(
            "{}${}",
            name.as_str(),
            if is_fat { "fstr" } else { "bstr" }
        ));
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
            let (loc_param, loc_expr) = build_caller_location_arg(keys, loc_mode);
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
        if is_fat {
            "fat-str facade"
        } else {
            "js-str=bytes facade"
        },
        opts,
    )
}

/// Under default UTF-16 `str` mode, exported `#[track_caller]` functions whose `Location` stores
/// `filename: NonNull<str>` (real `core`) accept either a Rust `Location` (already carrying a
/// `FatSlice` `filename`) or a host-constructed `{ filename: "...", line, col }` object (or
/// omitted/`null` location). Wrap only those exported `#[track_caller]` entries so Rust-to-Rust
/// calls stay zero-overhead and JS hosts keep passing plain string filenames.
pub(super) fn track_caller_location_facades(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    opts: &Opts,
) -> Vec<(JsName, JsName)> {
    let (global_loc_defs, core_crate_ids) = collect_panic_location_context(table);
    let mut facades = Vec::new();
    for name in reachable.iter() {
        let Some(item) = table.get(name) else {
            continue;
        };
        if !item.linkage.exported {
            continue;
        }
        let s = name.as_str();
        if s == "rust_begin_unwind" || s.ends_with("17rust_begin_unwind") {
            continue;
        }
        let (Some(body), Some(interns)) = (item.jir.body.as_ref(), item.jir.interns()) else {
            continue;
        };
        let signature = &body.signature;
        if !signature.abi.caller_location
            || signature.abi.spread.is_some()
            || usize::from(signature.abi.parameters) != signature.arguments.len() + 1
        {
            continue;
        }
        let keys = panic_location_field_keys(
            &interns.types,
            interns,
            Some(body),
            &global_loc_defs,
            &core_crate_ids,
        );
        if !keys.file_is_mut_str {
            continue;
        }
        let inner = JsName::new(format!("{}$loc", name.as_str()));
        if table.contains_key(&inner) {
            continue;
        }
        let mut params: Vec<String> = (0..signature.arguments.len())
            .map(|i| format!("a{i}"))
            .collect();
        let mut arguments: Vec<jsast::Expr> = params.iter().cloned().map(jsast::id).collect();
        let (loc_param, loc_expr) = build_caller_location_arg(keys, LocationFilenameMode::Utf16);
        params.push(loc_param);
        arguments.push(loc_expr);
        let call = jsast::call(jsast::id(inner.as_str().to_owned()), arguments);
        let decl = jsast::function(name.as_str().to_owned(), params, vec![jsast::ret(call)]);
        facades.push((name.clone(), inner, decl));
    }
    install_export_facades(table, reachable, facades, "track_caller facade", opts)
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
    let style = match minify_enabled {
        true => jsast::Style::Compact,
        false => jsast::Style::Readable,
    };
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
            js: jsast::program_to_string_with_str_repr(
                std::slice::from_ref(&decl),
                style,
                opts.ecma_target,
                opts.str_repr,
            ),
            refs,
            zombies: Vec::new(),
            linkage: body.linkage.clone(),
            debug_path: format!("{} ({label})", body.debug_path),
            crate_name: body.crate_name.clone(),
            order: None,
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

/// `js-str=bytes`: no item the program prints may still call a UTF-16 `str` helper — a verbatim
/// fragment the byte-string rewrite cannot see, or synthesized text that predates it.
pub(super) fn refuse_hybrid_strings(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) {
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        if let Some(helper) = bstr::leftover_helper(&item.js) {
            dcx.err(format!(
                "rustc_codegen_js: `js-str=bytes`, but `{}` still calls the UTF-16 helper \
                 `__rt.{helper}`",
                name.as_str()
            ));
        }
    }
}
