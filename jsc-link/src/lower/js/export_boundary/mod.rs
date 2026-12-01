//! Zero-macro JS↔Rust boundary marshaling for `#[js_export]` functions
//! (`BodySemantic::JsExport`, tagged by `link_section = "rcgjs.export.v1"`).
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
//! - `BodySemantic::JsExportOut` (`link_section = "rcgjs.export.out.v1"`): direct Rust→JS return
//!   marshaling helper for `#[js_export] async fn`.
//! - `BodySemantic::JsMarshalToJs` (`link_section = "rcgjs.export.tojs.v1"`) and
//!   `BodySemantic::JsMarshalFromJs` (`link_section = "rcgjs.export.fromjs.v1"`): compiler-driven
//!   `MarshalPool` intrinsics backing `mires::marshal_to_js` / `marshal_from_js`.

mod classify;
mod codec;
mod emit_in;
mod emit_out;
mod helpers;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::Signature;
use rcgjs_object::jir::types::{
    BoundaryKind, NominalForm, PinnedBoundary, PointerForm, TypeId, TypeKind, TypeTable,
};
use rcgjs_object::jsast::{self, Expr, Stmt};

use crate::analysis::heap::HeapPlan;

use classify::{
    classify_return, has_export_schema, needs_conversion, ConvertMode, Dir, ReturnPlan, WireStyle,
};
use helpers::MarshalEmitter;

pub use helpers::MarshalPool;

/// Type and runtime-representation context for JS↔Rust boundary marshaling.
pub struct BoundaryCx<'a> {
    pub table: &'a TypeTable,
    pub interns: &'a Interns,
    pub heap: &'a HeapPlan,
    pub bstr: bool,
    pub fat_str: bool,
}

impl BoundaryCx<'_> {
    #[inline]
    pub(super) fn converts_str_refs(&self) -> bool {
        self.bstr || self.fat_str
    }

    #[inline]
    pub(super) fn str_ref_in(&self, expr: Expr) -> Expr {
        if self.fat_str {
            jsast::rt_call("str_bytes", vec![expr])
        } else {
            jsast::rt_call("bstr_in", vec![expr])
        }
    }

    #[inline]
    pub(super) fn str_ref_out(&self, expr: Expr) -> Expr {
        if self.fat_str {
            jsast::rt_call("fstr_out", vec![expr])
        } else {
            jsast::rt_call("bstr_out", vec![expr])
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
    allow(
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
    let convert_str_refs = cx.converts_str_refs();
    let in_mode = ConvertMode::export_with_checks(Dir::JsToRust, convert_str_refs, boundary_checks);
    let out_mode = ConvertMode::export(Dir::RustToJs, convert_str_refs);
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

/// Builds a thin external JavaScript wrapper declaration `function <export_name>(...)` using a
/// shared [`MarshalPool`] so cyclic ADTs and reused marshalers are emitted once as named helpers
/// (`$m_in_N` / `$m_out_N`) across all exports in the module or chunk graph.
///
/// Returns `None` when [`needs_js_export_wrapper_with_checks`] is `false` (zero wrapper overhead).
pub fn build_js_export_wrapper_with_pool(
    cx: &BoundaryCx<'_>,
    export_name: &str,
    inner_name: &str,
    sig: &Signature,
    loc_arg: Option<(String, Expr)>,
    pool: &mut MarshalPool,
) -> Option<Stmt> {
    let boundary_checks = pool.boundary_checks();
    if !needs_js_export_wrapper_with_checks(cx, sig, boundary_checks) {
        return None;
    }
    let mut emitter = MarshalEmitter::new_wrapper_with_checks(cx, pool, boundary_checks);
    let mut params: Vec<String> = (0..sig.arguments.len()).map(|i| format!("a{i}")).collect();
    let mut call_args: Vec<Expr> = params
        .iter()
        .zip(&sig.arguments)
        .map(|(param, &arg_ty)| {
            let arg_expr = jsast::id(param.clone());
            if emitter.needs_js_to_rust_value(arg_ty) {
                emitter.js_to_rust(arg_expr, arg_ty)
            } else {
                arg_expr
            }
        })
        .collect();
    if let Some((loc_param, loc_expr)) = loc_arg {
        params.push(loc_param);
        call_args.push(loc_expr);
    }
    let call = jsast::call(jsast::id(inner_name.to_owned()), call_args);
    let body = match classify_return(cx, sig.result) {
        ReturnPlan::Result(res) => emitter.result_return_stmts(call, &res),
        ReturnPlan::Zst => vec![jsast::expr_stmt(call)],
        ReturnPlan::Value(ret_ty) if emitter.needs_rust_to_js_value(ret_ty) => {
            vec![jsast::ret(emitter.rust_to_js(call, ret_ty))]
        }
        ReturnPlan::Value(_) => vec![jsast::ret(call)],
    };
    Some(jsast::function(export_name.to_owned(), params, body))
}

/// Standalone single-export wrapper builder: records `sig` into a local [`MarshalPool`] and embeds
/// any synthesized helpers inside the wrapper function body so the returned statement is
/// self-contained.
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
    let mut pool = MarshalPool::new().with_boundary_checks(boundary_checks);
    pool.record_signature(cx, sig);
    let mut decl =
        build_js_export_wrapper_with_pool(cx, export_name, inner_name, sig, loc_arg, &mut pool)?;
    let helpers = pool.take_helpers();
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
    let mut pool = MarshalPool::new();
    pool.record_return(cx, value_ty);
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
    prepend_helpers(&mut pool, stmts)
}

/// Lowers the complete body of an internal `BodySemantic::JsMarshalToJs` intrinsic
/// (`link_section = "rcgjs.export.tojs.v1"`, `fn __mires_marshal_to_js<T: ?Sized>(value: &T) -> JsValue`).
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
    let Some((raw_expr, target_ty)) =
        unwrap_shared_ref_for_marshal(cx, param_name, value_ty, WireStyle::Export)
    else {
        return vec![jsast::ret(jsast::undefined())];
    };
    let mut pool = MarshalPool::with_reserved([param_name.to_owned()]);
    pool.record_type(
        cx,
        target_ty,
        ConvertMode::export(Dir::RustToJs, cx.converts_str_refs()),
    );
    let stmts = {
        let mut emitter = MarshalEmitter::new_export_out(cx, &mut pool);
        let expr = if emitter.needs_rust_to_js_value(target_ty) {
            emitter.rust_to_js(raw_expr, target_ty)
        } else {
            raw_expr
        };
        vec![jsast::ret(expr)]
    };
    prepend_helpers(&mut pool, stmts)
}

/// Lowers the complete body of an internal `BodySemantic::JsMarshalFromJs` intrinsic
/// (`link_section = "rcgjs.export.fromjs.v1"`, `fn __mires_marshal_from_js<T>(value: JsValue) -> T`).
///
/// - ZST return types (`()`) emit `return undefined;`.
/// - Identity types emit bare `return $p0;`.
/// - All other types (structs, enums, `Result`, `Option`, `Vec`, `String`, `Box`, cyclic ADTs,
///   host maps/sets, tuples, arrays) convert `param_name` via [`MarshalPool`] in `Dir::JsToRust`,
///   hoisting any cyclic or shared `$m_in_N` helpers at the top of the body.
pub fn lower_marshal_from_js_body(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    ret_ty: TypeId,
) -> Vec<Stmt> {
    if cx.table.is_zst(ret_ty) {
        return vec![jsast::ret(jsast::undefined())];
    }
    let mut pool = MarshalPool::with_reserved([param_name.to_owned()]);
    pool.record_type(
        cx,
        ret_ty,
        ConvertMode::export(Dir::JsToRust, cx.converts_str_refs()),
    );
    let stmts = {
        let mut emitter = MarshalEmitter::new_wrapper(cx, &mut pool);
        let expr = if emitter.needs_js_to_rust_value(ret_ty) {
            emitter.js_to_rust(jsast::id(param_name), ret_ty)
        } else {
            jsast::id(param_name)
        };
        vec![jsast::ret(expr)]
    };
    prepend_helpers(&mut pool, stmts)
}

/// Lowers the complete body of a compiler-driven `#[derive(ToJs)]` method
/// (`BodySemantic::JsCodecToJs`, `fn to_js(&self) -> JsValue`) using [`WireStyle::JsonCodec`].
pub fn lower_codec_to_js_body(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    value_ty: TypeId,
) -> Vec<Stmt> {
    let Some((raw_expr, target_ty)) =
        unwrap_shared_ref_for_marshal(cx, param_name, value_ty, WireStyle::JsonCodec)
    else {
        return vec![jsast::ret(jsast::null())];
    };
    let mut pool = MarshalPool::with_reserved([param_name.to_owned()]);
    pool.record_type(
        cx,
        target_ty,
        ConvertMode::json_codec(Dir::RustToJs, cx.converts_str_refs()),
    );
    let stmts = {
        let mut emitter = MarshalEmitter::new_json_codec(cx, &mut pool);
        let expr = if emitter.needs_rust_to_js_value(target_ty) {
            emitter.rust_to_js(raw_expr, target_ty)
        } else {
            raw_expr
        };
        vec![jsast::ret(expr)]
    };
    prepend_helpers(&mut pool, stmts)
}

/// Lowers the complete body of a compiler-driven `#[derive(FromJs)]` method
/// (`BodySemantic::JsCodecFromJs`, `fn from_js(value: JsValue) -> Result<T, JsDecodeError>`)
/// using [`WireStyle::JsonCodec`].
///
/// Returns `None` if `result_ty` is not a valid `Result<T, E>` descriptor.
pub fn lower_codec_from_js_body(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    result_ty: TypeId,
) -> Option<Vec<Stmt>> {
    let res = classify::result_info(cx.table, cx.interns, result_ty)?;
    let mut pool = MarshalPool::with_reserved([
        param_name.to_owned(),
        "$ok".to_owned(),
        "$e".to_owned(),
        "$msg".to_owned(),
        "$err".to_owned(),
    ]);
    pool.record_type(
        cx,
        res.ok_ty,
        ConvertMode::json_codec(Dir::JsToRust, cx.converts_str_refs()),
    );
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
    Some(prepend_helpers(&mut pool, stmts))
}

/// Unwraps outer shared reference layers (`&T`, `&&T`, ...) passed to `marshal_to_js` or
/// `ToJs::to_js` into the underlying value expression and target Rust type.
fn unwrap_shared_ref_for_marshal(
    cx: &BoundaryCx<'_>,
    param_name: &str,
    value_ty: TypeId,
    style: WireStyle,
) -> Option<(Expr, TypeId)> {
    let mut expr = jsast::id(param_name);
    let mut ty = value_ty;
    let mut seen = BTreeSet::new();
    let mut slot_depth = 0usize;
    while seen.insert(ty) {
        if style == WireStyle::Export && cx.table.is_zst(ty) {
            return None;
        }
        let Some(desc) = cx.table.get(ty) else {
            break;
        };
        if desc.meta.boundary_kind != BoundaryKind::None
            || desc.meta.boundary == PinnedBoundary::Host
            || desc.js.crosses_transparent_union
        {
            break;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            ty = inner;
            continue;
        }
        if let Some(transparent) = desc.js.transparent {
            let preserve_struct = has_export_schema(cx, ty)
                || (style == WireStyle::JsonCodec
                    && matches!(
                        desc.kind,
                        TypeKind::Adt {
                            form: NominalForm::Struct,
                            ..
                        }
                    ));
            if !preserve_struct {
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
        match cx.table.pointer_form(ty) {
            Some(PointerForm::Slot) => {
                if cx.table.is_zst(pointee) {
                    if style == WireStyle::JsonCodec {
                        expr = jsast::undefined();
                        ty = pointee;
                        break;
                    }
                    return None;
                }
                expr = match cx.table.get(cx.table.peeled(pointee)).map(|d| &d.kind) {
                    Some(TypeKind::Array { length, .. }) => {
                        jsast::rt_call("read_array", vec![expr, jsast::num(*length as f64)])
                    }
                    _ if matches!(expr, Expr::Ident(_)) => rcgjs_object::ptr::slot_element(expr),
                    _ => {
                        let tmp = format!("$ms{slot_depth}");
                        slot_depth += 1;
                        let tmp_id = jsast::id(tmp.clone());
                        jsast::call(
                            jsast::arrow(vec![tmp], rcgjs_object::ptr::slot_element(tmp_id)),
                            vec![expr],
                        )
                    }
                };
                ty = pointee;
            }
            Some(PointerForm::Thin) => {
                if cx.table.is_zst(pointee) {
                    if style == WireStyle::JsonCodec {
                        expr = jsast::undefined();
                        ty = pointee;
                        break;
                    }
                    return None;
                }
                ty = pointee;
            }
            _ => break,
        }
    }
    if style == WireStyle::Export && cx.table.is_zst(ty) {
        return None;
    }
    Some((expr, ty))
}

fn prepend_helpers(pool: &mut MarshalPool, mut stmts: Vec<Stmt>) -> Vec<Stmt> {
    let helpers = pool.take_helpers();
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
    needs_conversion(cx, ty, ConvertMode::export(Dir::JsToRust, false))
}

/// Whether a Rust value of type `ty` requires marshaling into a JS value for JS callers.
#[cfg(test)]
pub fn needs_rust_to_js(cx: &BoundaryCx<'_>, ty: TypeId) -> bool {
    needs_conversion(cx, ty, ConvertMode::export(Dir::RustToJs, false))
}
