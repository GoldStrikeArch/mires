//! Zero-macro JS↔Rust boundary marshaling for `#[js_export]` functions
//! (`BodySemantic::JsExport`, tagged by `link_section = "mires.export.v1"`).
//!
//! Plain `#[unsafe(no_mangle)]` and `#[js_export(raw)]` functions remain `BodySemantic::Ordinary`
//! and never pass through this module. For `BodySemantic::JsExport` functions, identity types
//! (primitives, `()`, host handles `JsValue`/`JsString`/`JsArray`, `&str`, fieldless enums, and
//! plain structs/enums whose fields are all identity) emit **zero** wrapper code.
//!
//! Supported recursive conversions (arbitrary depth via deduplicated named marshaling helpers
//! `$m_in_N` / `$m_out_N` with zero depth ceiling, driven by a single canonical [`classify::MarshalPlan`]):
//! - `Option<T>`: JS `null`/`undefined` ↔ Rust `None` / `Some(T)` (matching exact `EnumRepr`,
//!   including `Tag`, `IntTag`, `NullNiche`, `SentinelNiche`, and `Number`).
//! - Top-level return `Result<T, E>`: `Ok(v)` returns converted `v` (or `undefined` for `()`);
//!   `Err(e)` converts `e` and throws a JavaScript `Error` (preserving `Error` instances and
//!   attaching `{ cause: e }` for structured non-string errors).
//! - `alloc::boxed::Box<T>` (sized, global allocator): transparent JS `T` ↔ Rust heap slot
//!   (`{ $b: [val], $o: 0 }` / `__rt.t_box_new_tracked` in typed-heap mode, `_register`'d heap
//!   block in debug/raw-alloc mode, dangling align for ZST `Box<()>`), enabling recursive ADTs.
//! - `alloc::string::String`: JS UTF-16 string ↔ Rust `String` in all representation modes
//!   (`native_string_enabled`, `native_vec_enabled`, and `RawVec` fallback, under both `utf16` and
//!   `bytes` string modes).
//! - `alloc::vec::Vec<T>`: JS `Array` ↔ Rust `Vec<T>` in both `native_vec_enabled` (TypedArray /
//!   JS Array) and `RawVec` modes.
//! - `&[T]`: JS `Array` ↔ Rust fat slice `{ buf, off, len }`.
//! - `JsMapEntries<K, V>` / `JsBTreeMapEntries<K, V>`: JS plain object / `Map` ↔ Rust `Vec<(K, V)>`.
//! - `JsSetEntries<T>` / `JsBTreeSetEntries<T>`: JS `Set<T>` (or iterable) ↔ Rust `Vec<T>`.
//! - `std::collections::HashMap<K, V, S>` (`mires-std`) and `mires_js::collections::HashMap<K, V>`:
//!   Rust map → JS plain object `{}` (string keys) or `Map` (non-string keys).
//! - `std::collections::HashSet<T, S>` (`mires-std`) and `mires_js::collections::HashSet<T>`:
//!   Rust set → JS `Set<T>` (both top-level and nested inside structs/enums/collections).
//! - Plain Rust `struct`s, `enum`s, tuples, fixed arrays, and shared `Thin` references (`&T`):
//!   recursive field/element marshaling when any constituent requires conversion.
//! - `BodySemantic::JsExportOut` (`link_section = "mires.export.out.v1"`): direct Rust→JS return
//!   marshaling helper for `#[js_export] async fn`.
//! - `BodySemantic::JsMarshalToJs` (`link_section = "mires.export.tojs.v1"`) and
//!   `BodySemantic::JsMarshalFromJs` (`link_section = "mires.export.fromjs.v1"`): compiler-driven
//!   2-phase [`MarshalRecorder`] / [`FinalizedMarshalPool`] intrinsics backing
//!   `mires::marshal_to_js` / `marshal_from_js`.

mod classify;
mod codec;
mod emit_in;
mod emit_out;
mod helpers;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::collections::BTreeSet;

use mires_jsast::jsast::{self, Expr, Stmt};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::Signature;
use mires_object::jir::types::{
    BoundaryKind, PinnedBoundary, PointerForm, TypeId, TypeKind, TypeTable,
};
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::heap::HeapPlan;
use crate::lower::bstr::{ByteStrExpr, FatStrSliceExpr, HostStrExpr};

use classify::{
    classify_return, needs_conversion, should_peel_transparent, ConvertMode, OutputStyle,
    ReturnPlan,
};
use helpers::MarshalEmitter;

pub(crate) use classify::find_unsupported_nested_collection;
pub use helpers::{FinalizedMarshalPool, MarshalRecorder};

#[inline]
pub(super) fn rt_call(helper: ShimHelper, args: Vec<Expr>) -> Expr {
    jsast::rt_call(helper.name(), args)
}

#[inline]
pub(super) fn rt_member(helper: ShimHelper) -> Expr {
    jsast::member(jsast::id("__rt"), helper.name())
}

/// Type and runtime-representation context for JS↔Rust boundary marshaling.
pub struct BoundaryCx<'a> {
    pub table: &'a TypeTable,
    pub interns: &'a Interns,
    pub heap: &'a HeapPlan,
    pub str_repr: crate::lower::StrWireRepr,
}

impl BoundaryCx<'_> {
    #[inline]
    pub(super) fn str_ref_in(&self, expr: Expr) -> Expr {
        match self.str_repr {
            crate::lower::StrWireRepr::FatSlice => HostStrExpr::from_host(expr)
                .encode_to_fat_slice()
                .into_expr(),
            crate::lower::StrWireRepr::Bytes => {
                HostStrExpr::from_host(expr).encode_to_bytes().into_expr()
            }
            crate::lower::StrWireRepr::HostUtf16 => HostStrExpr::from_host(expr)
                .sanitize_for_host_utf16()
                .into_expr(),
        }
    }

    #[inline]
    pub(super) fn str_ref_out(&self, expr: Expr) -> Expr {
        match self.str_repr {
            crate::lower::StrWireRepr::FatSlice => FatStrSliceExpr::from_slice(expr)
                .decode_to_host()
                .into_expr(),
            crate::lower::StrWireRepr::Bytes => {
                ByteStrExpr::from_bytes(expr).decode_to_host().into_expr()
            }
            crate::lower::StrWireRepr::HostUtf16 => expr,
        }
    }
}

/// Whether an exported `#[js_export]` function with signature `sig` requires a separate external
/// JavaScript wrapper function to marshal arguments, return values, or `js-str=bytes` strings.
///
/// Returns `false` when all parameters and the return type are identity at the JS↔Rust boundary
/// (so the internal Rust function can be exported directly with zero wrapper bytes).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "unchecked wrapper predicate preserved for tests and callers"
    )
)]
pub fn needs_js_export_wrapper(cx: &BoundaryCx<'_>, sig: &Signature) -> bool {
    needs_js_export_wrapper_with_checks(cx, sig, false)
}

/// Like [`needs_js_export_wrapper`], also returning `true` when `boundary_checks` is enabled and
/// any JS→Rust parameter requires runtime type/range validation.
pub fn needs_js_export_wrapper_with_checks(
    cx: &BoundaryCx<'_>,
    sig: &Signature,
    boundary_checks: bool,
) -> bool {
    if sig.abi.spread.is_some() {
        return false;
    }
    let in_mode = ConvertMode::export_in(boundary_checks);
    let out_mode = ConvertMode::export_out();
    let ret_needs = match classify_return(cx, sig.result) {
        ReturnPlan::Result(_) => return true,
        ReturnPlan::Zst => false,
        ReturnPlan::Value(ty) => needs_conversion(cx, ty, out_mode),
    };
    sig.arguments
        .iter()
        .any(|&arg_ty| needs_conversion(cx, arg_ty, in_mode))
        || ret_needs
}

#[cfg(test)]
pub(super) fn build_export_wrapper_in_pool(
    cx: &BoundaryCx<'_>,
    export_name: &str,
    inner_name: &str,
    sig: &Signature,
    param_names: Option<&[String]>,
    loc_arg: Option<(String, Expr)>,
    pool: &mut FinalizedMarshalPool,
) -> Option<Stmt> {
    let boundary_checks = pool.boundary_checks();
    build_export_wrapper_in_pool_with_checks(
        cx,
        export_name,
        inner_name,
        sig,
        param_names,
        loc_arg,
        pool,
        boundary_checks,
    )
}

pub(crate) fn format_boundary_export_name(export_name: &str) -> Cow<'_, str> {
    if let Some((raw_class, op)) = mires_jsast::dts::parse_class_export(export_name) {
        let class_name = mires_jsast::dts::parse_default_export(raw_class).unwrap_or(raw_class);
        let formatted = match op {
            mires_jsast::dts::ClassExportOp::Ctor => format!("new {class_name}"),
            mires_jsast::dts::ClassExportOp::Drop => format!("{class_name}.free"),
            mires_jsast::dts::ClassExportOp::Method(m)
            | mires_jsast::dts::ClassExportOp::ConsumingMethod(m)
            | mires_jsast::dts::ClassExportOp::StaticCtor(m)
            | mires_jsast::dts::ClassExportOp::StaticOptCtor(m)
            | mires_jsast::dts::ClassExportOp::AsyncStaticCtor(m)
            | mires_jsast::dts::ClassExportOp::AsyncStaticOptCtor(m)
            | mires_jsast::dts::ClassExportOp::StaticMethod(m)
            | mires_jsast::dts::ClassExportOp::Getter(m)
            | mires_jsast::dts::ClassExportOp::Setter(m) => format!("{class_name}.{m}"),
        };
        return Cow::Owned(formatted);
    }
    if let Some(default_name) = mires_jsast::dts::parse_default_export(export_name) {
        return Cow::Borrowed(default_name);
    }
    Cow::Borrowed(export_name)
}

#[expect(
    clippy::too_many_arguments,
    reason = "synthesizes one wrapper function with per-export boundary_checks override"
)]
pub(super) fn build_export_wrapper_in_pool_with_checks(
    cx: &BoundaryCx<'_>,
    export_name: &str,
    inner_name: &str,
    sig: &Signature,
    param_names: Option<&[String]>,
    loc_arg: Option<(String, Expr)>,
    pool: &mut FinalizedMarshalPool,
    boundary_checks: bool,
) -> Option<Stmt> {
    if !needs_js_export_wrapper_with_checks(cx, sig, boundary_checks) {
        return None;
    }
    let mut emitter = MarshalEmitter::new_wrapper_with_checks(cx, pool, boundary_checks);
    let mut params: Vec<String> = (0..sig.arguments.len()).map(|i| format!("a{i}")).collect();
    let mut prelude_stmts: Vec<Stmt> = Vec::new();
    let mut call_args: Vec<Expr> = Vec::with_capacity(sig.arguments.len() + 1);
    let display_export = format_boundary_export_name(export_name);
    for (idx, (param, &arg_ty)) in params.iter().zip(&sig.arguments).enumerate() {
        let arg_expr = jsast::id(param.clone());
        if emitter.needs_js_to_rust_value(arg_ty) {
            let converted = emitter.js_to_rust(arg_expr, arg_ty);
            if boundary_checks {
                let param_label = param_names
                    .and_then(|names| names.get(idx))
                    .filter(|name| !name.is_empty() && !name.starts_with("__mires_arg_"))
                    .map_or_else(|| format!("arg{idx}"), String::clone);
                let bound_name = format!("$b{idx}");
                let prefix = format!("{display_export}({param_label}): ");
                prelude_stmts.push(jsast::let_uninit(bound_name.clone()));
                prelude_stmts.push(Stmt::TryCatch {
                    body: vec![jsast::expr_stmt(jsast::assign(
                        jsast::AssignTarget::Ident(bound_name.clone()),
                        converted,
                    ))],
                    binding: "$e".to_owned(),
                    handler: vec![
                        jsast::if_(
                            helpers::is_proto_of("TypeError", jsast::id("$e")),
                            vec![jsast::expr_stmt(jsast::assign(
                                jsast::AssignTarget::Member(
                                    Box::new(jsast::id("$e")),
                                    "message".to_owned(),
                                ),
                                jsast::binary(
                                    jsast::BinOp::Add,
                                    jsast::string(prefix),
                                    jsast::member(jsast::id("$e"), "message"),
                                ),
                            ))],
                        ),
                        Stmt::Throw(jsast::id("$e")),
                    ],
                });
                call_args.push(jsast::id(bound_name));
            } else {
                call_args.push(converted);
            }
        } else {
            call_args.push(arg_expr);
        }
    }
    if let Some((loc_param, loc_expr)) = loc_arg {
        params.push(loc_param);
        call_args.push(loc_expr);
    }
    let call = jsast::call(jsast::id(inner_name.to_owned()), call_args);
    let mut body = prelude_stmts;
    match classify_return(cx, sig.result) {
        ReturnPlan::Result(res) => body.extend(emitter.result_return_stmts(call, &res)),
        ReturnPlan::Zst => body.push(jsast::expr_stmt(call)),
        ReturnPlan::Value(ret_ty) if emitter.needs_rust_to_js_value(ret_ty) => {
            body.push(jsast::ret(emitter.rust_to_js(call, ret_ty)));
        }
        ReturnPlan::Value(_) => body.push(jsast::ret(call)),
    }
    Some(jsast::function(export_name.to_owned(), params, body))
}

/// Standalone single-export wrapper builder: records `sig` into a local [`MarshalRecorder`],
/// finalizes it into a [`FinalizedMarshalPool`], and embeds any synthesized helpers inside the
/// wrapper function body so the returned statement is self-contained.
#[cfg(test)]
pub fn build_js_export_wrapper(
    cx: &BoundaryCx<'_>,
    export_name: &str,
    inner_name: &str,
    sig: &Signature,
    loc_arg: Option<(String, Expr)>,
) -> Option<Stmt> {
    build_js_export_wrapper_with_checks(cx, export_name, inner_name, sig, loc_arg, false)
}

#[cfg(test)]
pub fn build_js_export_wrapper_with_checks(
    cx: &BoundaryCx<'_>,
    export_name: &str,
    inner_name: &str,
    sig: &Signature,
    loc_arg: Option<(String, Expr)>,
    boundary_checks: bool,
) -> Option<Stmt> {
    let mut recorder = MarshalRecorder::new().with_boundary_checks(boundary_checks);
    recorder.record_signature(cx, sig);
    let mut pool = recorder.finalize();
    let mut decl = pool.build_export_wrapper(cx, export_name, inner_name, sig, loc_arg)?;
    let helpers = pool.finish();
    if !helpers.is_empty() {
        if let Stmt::FunctionDecl { body, .. } = &mut decl {
            let mut combined: Vec<Stmt> = helpers.into_iter().map(|(_, stmt)| stmt).collect();
            combined.append(body);
            *body = combined;
        }
    }
    Some(decl)
}

/// Lowers the complete body of an internal `BodySemantic::JsExportOut` function
/// (`fn __mires_export_out(value: R) -> JsValue`) used by `#[js_export] async fn`.
///
/// - `()` / ZST returns `return undefined;`
/// - `Result<T, E>` unwraps `Ok(v)` via `rust_to_js` or throws a JS `Error` on `Err(e)`
///   (rejecting the returned `Promise` at the poll boundary)
/// - Any other type returns `rust_to_js($p0, R)` (or bare `return $p0;` when identity).
/// - Any recursive or shared helper declarations are emitted locally at the top of the body.
pub fn lower_export_out_body(cx: &BoundaryCx<'_>, param_name: &str, value_ty: TypeId) -> Vec<Stmt> {
    if cx.table.is_zst(value_ty) {
        return vec![jsast::ret(jsast::undefined())];
    }
    let mut recorder = MarshalRecorder::new();
    recorder.record_return(cx, value_ty);
    let mut pool = recorder.finalize();
    let stmts = {
        let mut emitter = MarshalEmitter::new_export_out(cx, &mut pool);
        match classify_return(cx, value_ty) {
            ReturnPlan::Result(res) => emitter.result_return_stmts(jsast::id(param_name), &res),
            ReturnPlan::Zst => vec![jsast::ret(jsast::undefined())],
            ReturnPlan::Value(ty) if emitter.needs_rust_to_js_value(ty) => {
                vec![jsast::ret(emitter.rust_to_js(jsast::id(param_name), ty))]
            }
            ReturnPlan::Value(_) => vec![jsast::ret(jsast::id(param_name))],
        }
    };
    prepend_helpers(pool, stmts)
}

/// Lowers the complete body of an internal `BodySemantic::JsMarshalToJs` intrinsic
/// (`link_section = "mires.export.tojs.v1"`, `fn __mires_marshal_to_js<T: ?Sized>(value: &T) -> JsValue`).
///
/// Unlike [`lower_export_out_body`], top-level `Result<T, E>` is marshaled directly as a tagged
/// value (`{ TAG: "Ok", _0: ... } | { TAG: "Err", _0: ... }`) rather than throwing on `Err`.
/// Shared references `&T` are transparently unwrapped according to their [`PointerForm`]
/// (`Slot` dereferences `$p0.$b[$p0.$o]`, `Thin` forwards `$p0` at `T`, while `&str` and `&[T]`
/// marshal directly), ZST values return `undefined`, and any cyclic or shared helpers are hoisted
/// at the top of the function body.
pub fn lower_marshal_to_js_body(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    value_ty: TypeId,
) -> Vec<Stmt> {
    if let Some((inner_expr, inner_ref_ty)) = unwrap_json_marshal_ref(cx, param_name, value_ty) {
        return lower_marshal_to_json_expr(cx, param_name, inner_expr, inner_ref_ty);
    }
    let Some((raw_expr, target_ty)) = unwrap_shared_ref_expr_for_marshal(
        cx,
        jsast::id(param_name),
        value_ty,
        OutputStyle::Export,
    ) else {
        return vec![jsast::ret(jsast::undefined())];
    };
    let mut recorder = MarshalRecorder::with_reserved([param_name.to_owned()]);
    recorder.record_type(cx, target_ty, ConvertMode::export_out());
    let mut pool = recorder.finalize();
    let stmts = {
        let mut emitter = MarshalEmitter::new_export_out(cx, &mut pool);
        let expr = if emitter.needs_rust_to_js_value(target_ty) {
            emitter.rust_to_js(raw_expr, target_ty)
        } else {
            raw_expr
        };
        vec![jsast::ret(expr)]
    };
    prepend_helpers(pool, stmts)
}

/// Lowers a JSON-safe `Rust -> JsValue` marshal helper (using [`OutputStyle::JsonCodec`] so
/// `Vec<u8>` emits a plain JSON array, `Option::None` emits `null`, `i64`/`u64` emits finite JS
/// numbers, `char` emits a 1-char string, and tuple structs emit arrays).
#[cfg(test)]
pub fn lower_marshal_to_json_body(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    value_ty: TypeId,
) -> Vec<Stmt> {
    lower_marshal_to_json_expr(cx, param_name, jsast::id(param_name), value_ty)
}

fn lower_marshal_to_json_expr(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    start_expr: Expr,
    value_ty: TypeId,
) -> Vec<Stmt> {
    let Some((raw_expr, target_ty)) =
        unwrap_shared_ref_expr_for_marshal(cx, start_expr, value_ty, OutputStyle::JsonCodec)
    else {
        return vec![jsast::ret(jsast::null())];
    };
    let mut recorder = MarshalRecorder::with_reserved([param_name.to_owned()]);
    recorder.record_type(cx, target_ty, ConvertMode::json_codec_out());
    let mut pool = recorder.finalize();
    let stmts = {
        let mut emitter = MarshalEmitter::new_json_codec(cx, &mut pool);
        let expr = if emitter.needs_rust_to_js_value(target_ty) {
            emitter.rust_to_js(raw_expr, target_ty)
        } else {
            raw_expr
        };
        vec![jsast::ret(expr)]
    };
    prepend_helpers(pool, stmts)
}

/// Lowers a JSON-safe `JsValue -> Rust` marshal helper using [`InputStyle::JsonCodec`].
#[cfg(test)]
pub fn lower_marshal_from_json_body(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    ret_ty: TypeId,
) -> Vec<Stmt> {
    let mut recorder = MarshalRecorder::with_reserved([param_name.to_owned()]);
    recorder.record_type(cx, ret_ty, ConvertMode::json_codec_in());
    let mut pool = recorder.finalize();
    let stmts = {
        let mut emitter = MarshalEmitter::new_json_codec(cx, &mut pool);
        let expr = if emitter.needs_js_to_rust_value(ret_ty) {
            emitter.js_to_rust(jsast::id(param_name), ret_ty)
        } else {
            jsast::id(param_name)
        };
        vec![jsast::ret(expr)]
    };
    prepend_helpers(pool, stmts)
}

/// Lowers the complete body of an internal `BodySemantic::JsMarshalFromJs` intrinsic
/// (`link_section = "mires.export.fromjs.v1"`, `fn __mires_marshal_from_js<T>(value: JsValue) -> T`).
///
/// Validates JS inputs by default (`boundary_checks = true`) so `#[component(export)]` prop
/// decoders (`export_decode_prop`) and `mires::marshal_from_js` reject malformed JS inputs with
/// clear field-path `TypeError`s.
#[cfg(test)]
pub fn lower_marshal_from_js_body(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    ret_ty: TypeId,
) -> Vec<Stmt> {
    lower_marshal_from_js_body_with_checks(cx, param_name, ret_ty, true)
}

/// Like [`lower_marshal_from_js_body`], with an explicit `boundary_checks` flag matching
/// `opts.boundary_checks`.
pub fn lower_marshal_from_js_body_with_checks(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    ret_ty: TypeId,
    boundary_checks: bool,
) -> Vec<Stmt> {
    if let Some((inner_ty, wrap_key)) = unwrap_json_marshal_owned(cx, ret_ty) {
        let mut recorder = MarshalRecorder::with_reserved([param_name.to_owned()]);
        recorder.record_type(cx, inner_ty, ConvertMode::json_codec_in());
        let mut pool = recorder.finalize();
        let stmts = {
            let mut emitter = MarshalEmitter::new_json_codec(cx, &mut pool);
            let decoded = if emitter.needs_js_to_rust_value(inner_ty) {
                emitter.js_to_rust(jsast::id(param_name), inner_ty)
            } else {
                jsast::id(param_name)
            };
            let out = match wrap_key {
                Some(key) => jsast::object(vec![(key, decoded)]),
                None => decoded,
            };
            vec![jsast::ret(out)]
        };
        return prepend_helpers(pool, stmts);
    }
    if cx.table.is_zst(ret_ty) {
        return vec![jsast::ret(jsast::undefined())];
    }
    let mut recorder = MarshalRecorder::with_reserved([param_name.to_owned()])
        .with_boundary_checks(boundary_checks);
    recorder.record_type(cx, ret_ty, ConvertMode::export_in(boundary_checks));
    let mut pool = recorder.finalize();
    let stmts = {
        let mut emitter = MarshalEmitter::new_wrapper_with_checks(cx, &mut pool, boundary_checks);
        let expr = if emitter.needs_js_to_rust_value(ret_ty) {
            emitter.js_to_rust(jsast::id(param_name), ret_ty)
        } else {
            jsast::id(param_name)
        };
        vec![jsast::ret(expr)]
    };
    prepend_helpers(pool, stmts)
}

/// Lowers the complete body of a compiler-driven `#[derive(ToJs)]` method
/// (`BodySemantic::JsCodecToJs`, `fn to_js(&self) -> JsValue`) using [`OutputStyle::JsonCodec`].
pub fn lower_codec_to_js_body(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    value_ty: TypeId,
) -> Vec<Stmt> {
    let Some((raw_expr, target_ty)) =
        unwrap_shared_ref_for_marshal(cx, param_name, value_ty, OutputStyle::JsonCodec)
    else {
        return vec![jsast::ret(jsast::null())];
    };
    let mut recorder = MarshalRecorder::with_reserved([param_name.to_owned()]);
    recorder.record_type(cx, target_ty, ConvertMode::json_codec_out());
    let mut pool = recorder.finalize();
    let stmts = {
        let mut emitter = MarshalEmitter::new_json_codec(cx, &mut pool);
        let expr = if emitter.needs_rust_to_js_value(target_ty) {
            emitter.rust_to_js(raw_expr, target_ty)
        } else {
            raw_expr
        };
        vec![jsast::ret(expr)]
    };
    prepend_helpers(pool, stmts)
}

/// Lowers the complete body of a compiler-driven `#[derive(FromJs)]` method
/// (`BodySemantic::JsCodecFromJs`, `fn from_js(value: JsValue) -> Result<T, JsDecodeError>`)
/// using `InputStyle::JsonCodec`.
///
/// Returns `None` if `result_ty` is not a valid `Result<T, E>` descriptor.
pub fn lower_codec_from_js_body(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    result_ty: TypeId,
) -> Option<Vec<Stmt>> {
    let res = classify::result_info(cx.table, cx.interns, result_ty)?;
    let mut recorder = MarshalRecorder::with_reserved([
        param_name.to_owned(),
        "$ok".to_owned(),
        "$e".to_owned(),
        "$msg".to_owned(),
        "$err".to_owned(),
    ]);
    recorder.record_type(cx, res.ok_ty, ConvertMode::json_codec_in());
    codec::record_decode_error(cx, res.err_ty, &mut recorder);
    let mut pool = recorder.finalize();
    let try_body = {
        let mut emitter = MarshalEmitter::new_json_codec(cx, &mut pool);
        let ok_expr = if emitter.needs_js_to_rust_value(res.ok_ty) {
            emitter.js_to_rust(jsast::id(param_name), res.ok_ty)
        } else {
            jsast::id(param_name)
        };
        let ok_field_key = classify::field_key_str(cx.interns, res.ok_field_key)
            .unwrap_or_else(|| "_0".to_owned());
        let ok_val = crate::lower::js::value::enum_value(
            cx.table,
            cx.interns,
            res.ty,
            res.ok_idx,
            vec![(ok_field_key, jsast::id("$ok"))],
        )?;
        vec![jsast::const_("$ok", ok_expr), jsast::ret(ok_val)]
    };
    let err_field_key =
        classify::field_key_str(cx.interns, res.err_field_key).unwrap_or_else(|| "_0".to_owned());
    let err_payload = codec::build_decode_error_expr(cx, res.err_ty, jsast::id("$msg"), &mut pool);
    let err_val = crate::lower::js::value::enum_value(
        cx.table,
        cx.interns,
        res.ty,
        res.err_idx,
        vec![(err_field_key, jsast::id("$err"))],
    )?;
    let handler = vec![
        jsast::const_("$msg", helpers::err_message_expr(jsast::id("$e"))),
        jsast::const_("$err", err_payload),
        jsast::ret(err_val),
    ];
    let stmts = vec![Stmt::TryCatch {
        body: try_body,
        binding: "$e".to_owned(),
        handler,
    }];
    Some(prepend_helpers(pool, stmts))
}

/// Detects `mires::marshal::__MiresJsonRef<'a, T>` passed by reference to
/// `mires.export.tojs.v1`, returning the extracted inner `&T` expression and its `TypeId`.
fn unwrap_json_marshal_ref(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    value_ty: TypeId,
) -> Option<(Expr, TypeId)> {
    let ref_desc = cx.table.get(value_ty)?;
    let TypeKind::Reference {
        pointee,
        mutable: false,
    } = ref_desc.kind
    else {
        return None;
    };
    let form = cx.table.pointer_form(value_ty)?;
    if !matches!(form, PointerForm::Slot | PointerForm::Thin) {
        return None;
    }
    let pointee_desc = cx.table.get(pointee)?;
    let TypeKind::Adt {
        kind: mires_object::jir::types::AdtKind::Struct { name, fields },
        ..
    } = &pointee_desc.kind
    else {
        return None;
    };
    if cx.interns.str(*name) != Some("__MiresJsonRef") || fields.len() != 1 {
        return None;
    }
    let param_expr = jsast::id(param_name);
    let wrapper_expr = if form == PointerForm::Slot {
        mires_jsast::ptr::slot_element(param_expr)
    } else {
        param_expr
    };
    let f0 = &fields[0];
    let inner_expr = if pointee_desc.js.transparent.is_some() {
        wrapper_expr
    } else {
        crate::lower::js::value::field_expr(cx.interns, wrapper_expr, f0.key)
    };
    Some((inner_expr, f0.ty))
}

/// Detects `mires::marshal::__MiresJsonOwned<T>` returned from `mires.export.fromjs.v1`,
/// returning `(inner_ty, Some(field_key))` for non-transparent wrapper structs or
/// `(inner_ty, None)` when transparent/ZST.
fn unwrap_json_marshal_owned(
    cx: &BoundaryCx<'_>,
    ret_ty: TypeId,
) -> Option<(TypeId, Option<String>)> {
    let desc = cx.table.get(ret_ty)?;
    let TypeKind::Adt {
        kind: mires_object::jir::types::AdtKind::Struct { name, fields },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if cx.interns.str(*name) != Some("__MiresJsonOwned") || fields.len() != 1 {
        return None;
    }
    let f0 = &fields[0];
    let wrap_key = if desc.js.transparent.is_some() || cx.table.is_zst(ret_ty) {
        None
    } else {
        Some(classify::field_key_str(cx.interns, f0.key).unwrap_or_else(|| "_0".to_owned()))
    };
    Some((f0.ty, wrap_key))
}

/// Unwraps outer shared reference layers (`&T`, `&&T`, ...) passed to `marshal_to_js` or
/// `ToJs::to_js` into the underlying value expression and target Rust type.
fn unwrap_shared_ref_for_marshal(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    value_ty: TypeId,
    style: OutputStyle,
) -> Option<(Expr, TypeId)> {
    unwrap_shared_ref_expr_for_marshal(cx, jsast::id(param_name), value_ty, style)
}

fn unwrap_shared_ref_expr_for_marshal(
    cx: &BoundaryCx<'_>,
    mut expr: Expr,
    value_ty: TypeId,
    style: OutputStyle,
) -> Option<(Expr, TypeId)> {
    let is_json_codec = style == OutputStyle::JsonCodec;
    let mut ty = value_ty;
    let mut seen = BTreeSet::new();
    let mut slot_depth = 0usize;
    while seen.insert(ty) {
        if !is_json_codec && cx.table.is_zst(ty) {
            return None;
        }
        let Some(desc) = cx.table.get(ty) else {
            break;
        };
        if desc.boundary_kind() != BoundaryKind::None
            || desc.boundary() == PinnedBoundary::Host
            || desc.js.crosses_transparent_union
        {
            break;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            ty = inner;
            continue;
        }
        if let Some(transparent) = desc.js.transparent {
            if should_peel_transparent(cx, ty, desc, is_json_codec) {
                ty = transparent.ty;
                continue;
            }
        }
        let TypeKind::Reference {
            pointee,
            mutable: false,
        } = desc.kind
        else {
            break;
        };
        let Some(form @ (PointerForm::Slot | PointerForm::Thin)) = cx.table.pointer_form(ty) else {
            break;
        };
        if cx.table.is_zst(pointee) {
            if is_json_codec {
                expr = jsast::undefined();
                ty = pointee;
                break;
            }
            return None;
        }
        if form == PointerForm::Slot {
            expr = match cx.table.get(cx.table.peeled(pointee)).map(|d| &d.kind) {
                Some(TypeKind::Array { length, .. }) => rt_call(
                    ShimHelper::ReadArray,
                    vec![expr, jsast::num(*length as f64)],
                ),
                _ if matches!(expr, Expr::Ident(_)) => mires_jsast::ptr::slot_element(expr),
                _ => {
                    let tmp = format!("$ms{slot_depth}");
                    slot_depth += 1;
                    let tmp_id = jsast::id(tmp.clone());
                    jsast::call(
                        jsast::arrow(vec![tmp], mires_jsast::ptr::slot_element(tmp_id)),
                        vec![expr],
                    )
                }
            };
        }
        ty = pointee;
    }
    if !is_json_codec && cx.table.is_zst(ty) {
        return None;
    }
    Some((expr, ty))
}

fn prepend_helpers(pool: FinalizedMarshalPool, mut stmts: Vec<Stmt>) -> Vec<Stmt> {
    let helpers = pool.finish();
    if helpers.is_empty() {
        return stmts;
    }
    let mut out: Vec<Stmt> = helpers.into_iter().map(|(_, stmt)| stmt).collect();
    out.append(&mut stmts);
    out
}

/// Whether a JS caller value of Rust type `ty` requires marshaling into Rust's representation.
#[cfg(test)]
pub fn needs_js_to_rust(cx: &BoundaryCx<'_>, ty: TypeId) -> bool {
    needs_conversion(cx, ty, ConvertMode::export_in(false))
}

/// Whether a Rust value of type `ty` requires marshaling into a JS value for JS callers.
#[cfg(test)]
pub fn needs_rust_to_js(cx: &BoundaryCx<'_>, ty: TypeId) -> bool {
    needs_conversion(cx, ty, ConvertMode::export_out())
}
