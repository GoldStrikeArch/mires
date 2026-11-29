//! Zero-macro JS↔Rust boundary marshaling for `#[js_export]` functions
//! (`BodySemantic::JsExport`, tagged by `link_section = "rcgjs.export.v1"`).
//!
//! Plain `#[unsafe(no_mangle)]` and `#[js_export(raw)]` functions remain `BodySemantic::Ordinary`
//! and never pass through this module. For `BodySemantic::JsExport` functions, identity types
//! (primitives, `()`, host handles `JsValue`/`JsString`/`JsArray`, `&str`, fieldless enums, and
//! plain structs/enums whose fields are all identity) emit **zero** wrapper code.
//!
//! Supported recursive conversions (arbitrary depth via deduplicated named marshaling helpers
//! `$m_in_N` / `$m_out_N` with zero depth ceiling):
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

#[cfg(test)]
use std::collections::HashSet;
use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::jir::interns::Interns;
#[cfg(test)]
use rcgjs_object::jir::repr::Func;
use rcgjs_object::jir::semantic::Signature;
use rcgjs_object::jir::types::{
    AllocatorIdentity, BoundaryKind, EnumRepr, FieldDescriptor, FieldKey, NominalForm,
    PinnedBoundary, PointerForm, TypeId, TypeKind, TypeTable, VariantDescriptor,
};
use rcgjs_object::jsast::{self, ArrowBody, BinOp, Expr, Stmt, UnOp};

use crate::analysis::heap::HeapPlan;

use super::ast_util::TA_CTORS;
use super::value;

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
    fn converts_str_refs(&self) -> bool {
        self.bstr || self.fat_str
    }

    #[inline]
    fn str_ref_in(&self, expr: Expr) -> Expr {
        if self.fat_str {
            jsast::rt_call("str_bytes", vec![expr])
        } else {
            jsast::rt_call("bstr_in", vec![expr])
        }
    }

    #[inline]
    fn str_ref_out(&self, expr: Expr) -> Expr {
        if self.fat_str {
            jsast::rt_call("fstr_out", vec![expr])
        } else {
            jsast::rt_call("bstr_out", vec![expr])
        }
    }
}

/// Cross-export pool of deduplicated, named JS↔Rust boundary marshaling helpers
/// (`$m_in_N` / `$m_out_N`).
///
/// Pass 1 ([`MarshalPool::record_signature`] / [`MarshalPool::record_return`]) scans exported
/// signatures to find:
/// - **Cyclic types** (recursive structs/enums through `Box<T>`, `Vec<T>`, `Option<T>`, etc.),
///   which are always hoisted into a named helper whose name is registered *before* lowering its
///   body, eliminating any depth ceiling.
/// - **Shared non-trivial types** reused across multiple fields or exports, which are emitted once
///   and shared across callers (including across multi-chunk ESM outputs via `link.rs`).
#[derive(Default)]
pub struct MarshalPool {
    uses: BTreeMap<(TypeId, Dir), u32>,
    expanded: BTreeSet<(TypeId, Dir)>,
    cyclic: BTreeSet<(TypeId, Dir)>,
    names: BTreeMap<(TypeId, Dir), String>,
    defs: Vec<(String, Stmt)>,
    reserved: BTreeSet<String>,
    next_in: usize,
    next_out: usize,
}

impl MarshalPool {
    /// Creates an empty pool with no pre-reserved identifiers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty pool that avoids colliding with any name in `reserved`.
    pub fn with_reserved(reserved: impl IntoIterator<Item = String>) -> Self {
        Self {
            reserved: reserved.into_iter().collect(),
            ..Self::default()
        }
    }

    /// Records every marshaled parameter and return type of `sig` for cycle detection and reuse
    /// counting (Pass 1).
    pub fn record_signature(&mut self, cx: &BoundaryCx<'_>, sig: &Signature) {
        if sig.abi.spread.is_some() {
            return;
        }
        let in_mode = ConvertMode {
            dir: Dir::JsToRust,
            convert_str_refs: cx.converts_str_refs(),
        };
        for &arg_ty in &sig.arguments {
            self.record_type(cx, arg_ty, in_mode);
        }
        self.record_return(cx, sig.result);
    }

    /// Records a return type (unwrapping top-level `Result<T, E>` into `T` and `E`) for Pass 1.
    pub fn record_return(&mut self, cx: &BoundaryCx<'_>, ret_ty: TypeId) {
        let out_mode = ConvertMode {
            dir: Dir::RustToJs,
            convert_str_refs: cx.converts_str_refs(),
        };
        if let Some(res) = result_info(cx.table, cx.interns, ret_ty) {
            if !cx.table.is_zst(res.ok_ty) {
                self.record_type(cx, res.ok_ty, out_mode);
            }
            if !cx.table.is_zst(res.err_ty) {
                self.record_type(cx, res.err_ty, out_mode);
            }
        } else if !cx.table.is_zst(ret_ty) {
            self.record_type(cx, ret_ty, out_mode);
        }
    }

    fn record_type(&mut self, cx: &BoundaryCx<'_>, ty: TypeId, mode: ConvertMode) {
        let mut stack = Vec::new();
        self.record_type_inner(cx, ty, mode, &mut stack);
    }

    fn record_type_inner(
        &mut self,
        cx: &BoundaryCx<'_>,
        ty: TypeId,
        mode: ConvertMode,
        stack: &mut Vec<(TypeId, Dir)>,
    ) {
        if !needs_conversion(cx, ty, mode) {
            return;
        }
        let key_ty = canonical_key(cx.table, ty);
        let key = (key_ty, mode.dir);
        *self.uses.entry(key).or_insert(0) += 1;
        if let Some(pos) = stack.iter().position(|k| *k == key) {
            let mut marked_nominal = false;
            for &(cyc_ty, cyc_dir) in &stack[pos..] {
                if is_nominal_adt(cx.table, cyc_ty) {
                    self.cyclic.insert((cyc_ty, cyc_dir));
                    marked_nominal = true;
                }
            }
            if !marked_nominal {
                self.cyclic.insert(stack[pos]);
            }
            return;
        }
        if !self.expanded.insert(key) {
            return;
        }
        stack.push(key);
        for child in child_conversion_types(cx, key_ty, mode) {
            self.record_type_inner(cx, child, mode, stack);
        }
        stack.pop();
    }

    fn should_hoist(&self, cx: &BoundaryCx<'_>, key_ty: TypeId, dir: Dir) -> bool {
        let key = (key_ty, dir);
        if self.cyclic.contains(&key) {
            return true;
        }
        self.uses.get(&key).copied().unwrap_or(0) >= 2 && is_worth_hoisting(cx, key_ty, dir)
    }

    fn alloc_name(&mut self, dir: Dir) -> String {
        let (prefix, counter) = match dir {
            Dir::JsToRust => ("$m_in_", &mut self.next_in),
            Dir::RustToJs => ("$m_out_", &mut self.next_out),
        };
        loop {
            let n = *counter;
            *counter += 1;
            let candidate = format!("{prefix}{n}");
            if self.reserved.insert(candidate.clone()) {
                return candidate;
            }
        }
    }

    /// Drains all synthesized helper declarations `(name, function_stmt)` in deterministic order.
    pub fn take_helpers(&mut self) -> Vec<(String, Stmt)> {
        std::mem::take(&mut self.defs)
    }
}

/// Whether an exported `#[js_export]` function with signature `sig` requires a separate external
/// JavaScript wrapper function to marshal arguments, return values, or `js-str=bytes` strings.
///
/// Returns `false` when all parameters and the return type are identity at the JS↔Rust boundary
/// (so the internal Rust function can be exported directly with zero wrapper bytes).
pub fn needs_js_export_wrapper(cx: &BoundaryCx<'_>, sig: &Signature) -> bool {
    if sig.abi.spread.is_some() {
        return false;
    }
    if result_info(cx.table, cx.interns, sig.result).is_some() {
        return true;
    }
    let convert_str_refs = cx.converts_str_refs();
    let arg_needs = sig.arguments.iter().any(|&arg_ty| {
        needs_conversion(
            cx,
            arg_ty,
            ConvertMode {
                dir: Dir::JsToRust,
                convert_str_refs,
            },
        )
    });
    if arg_needs {
        return true;
    }
    needs_conversion(
        cx,
        sig.result,
        ConvertMode {
            dir: Dir::RustToJs,
            convert_str_refs,
        },
    )
}

/// Builds a thin external JavaScript wrapper declaration `function <export_name>(...)` using a
/// shared [`MarshalPool`] so cyclic ADTs and reused marshalers are emitted once as named helpers
/// (`$m_in_N` / `$m_out_N`) across all exports in the module or chunk graph.
///
/// Returns `None` when [`needs_js_export_wrapper`] is `false` (zero wrapper overhead).
pub fn build_js_export_wrapper_with_pool(
    cx: &BoundaryCx<'_>,
    export_name: &str,
    inner_name: &str,
    sig: &Signature,
    loc_arg: Option<(String, Expr)>,
    pool: &mut MarshalPool,
) -> Option<Stmt> {
    if !needs_js_export_wrapper(cx, sig) {
        return None;
    }
    let mut emitter = MarshalEmitter::new_wrapper(cx, pool);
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
    let ret_ty = sig.result;
    let body = if let Some(res) = result_info(cx.table, cx.interns, ret_ty) {
        emitter.result_return_stmts(call, &res)
    } else if cx.table.is_zst(ret_ty) {
        vec![jsast::expr_stmt(call)]
    } else if emitter.needs_rust_to_js_value(ret_ty) {
        vec![jsast::ret(emitter.rust_to_js(call, ret_ty))]
    } else {
        vec![jsast::ret(call)]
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
    let mut pool = MarshalPool::new();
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

/// Applies JS↔Rust boundary marshaling to a lowered `BodySemantic::JsExport` function body in
/// place. Retained for unit tests covering direct body-rewriting semantics.
#[cfg(test)]
pub fn wrap_js_export(
    cx: &BoundaryCx<'_>,
    func: &Func,
    formal_params: &[String],
    body: &mut Vec<Stmt>,
) -> HashSet<String> {
    let mut pool = MarshalPool::new();
    if func.sig.abi.spread.is_none() {
        let in_mode = ConvertMode {
            dir: Dir::JsToRust,
            convert_str_refs: false,
        };
        for &arg_ty in &func.sig.arguments {
            pool.record_type(cx, arg_ty, in_mode);
        }
    }
    let out_mode = ConvertMode {
        dir: Dir::RustToJs,
        convert_str_refs: false,
    };
    if let Some(res) = result_info(cx.table, cx.interns, func.sig.result) {
        if !cx.table.is_zst(res.ok_ty) {
            pool.record_type(cx, res.ok_ty, out_mode);
        }
        if !cx.table.is_zst(res.err_ty) {
            pool.record_type(cx, res.err_ty, out_mode);
        }
    } else if !cx.table.is_zst(func.sig.result) {
        pool.record_type(cx, func.sig.result, out_mode);
    }

    let mut emitter = MarshalEmitter::new(cx, &mut pool);
    let mut reassigned = HashSet::new();

    if func.sig.abi.spread.is_none() {
        let mut prelude = Vec::new();
        for (param_name, &arg_ty) in formal_params.iter().zip(&func.sig.arguments) {
            if needs_js_to_rust(cx, arg_ty) {
                let converted = emitter.js_to_rust(jsast::id(param_name), arg_ty);
                prelude.push(jsast::assign_stmt(jsast::id(param_name), converted));
                reassigned.insert(param_name.clone());
            }
        }
        if !prelude.is_empty() {
            prelude.append(body);
            *body = prelude;
        }
    }

    let ret_ty = func.sig.result;
    if let Some(res) = result_info(cx.table, cx.interns, ret_ty) {
        emitter.rewrite_returns_result(body, &res);
    } else if needs_rust_to_js(cx, ret_ty) {
        emitter.rewrite_returns_value(body, ret_ty);
    }

    let helpers = pool.take_helpers();
    if !helpers.is_empty() {
        let mut combined: Vec<Stmt> = helpers.into_iter().map(|(_, stmt)| stmt).collect();
        combined.append(body);
        *body = combined;
    }

    reassigned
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
    let mut stmts = {
        let mut emitter = MarshalEmitter::new_export_out(cx, &mut pool);
        if let Some(res) = result_info(cx.table, cx.interns, value_ty) {
            emitter.result_return_stmts(jsast::id(param_name), &res)
        } else if emitter.needs_rust_to_js_value(value_ty) {
            vec![jsast::ret(
                emitter.rust_to_js(jsast::id(param_name), value_ty),
            )]
        } else {
            vec![jsast::ret(jsast::id(param_name))]
        }
    };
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
    needs_conversion(
        cx,
        ty,
        ConvertMode {
            dir: Dir::JsToRust,
            convert_str_refs: false,
        },
    )
}

/// Whether a Rust value of type `ty` requires marshaling into a JS value for JS callers.
#[cfg(test)]
pub fn needs_rust_to_js(cx: &BoundaryCx<'_>, ty: TypeId) -> bool {
    needs_conversion(
        cx,
        ty,
        ConvertMode {
            dir: Dir::RustToJs,
            convert_str_refs: false,
        },
    )
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Dir {
    JsToRust,
    RustToJs,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct ConvertMode {
    dir: Dir,
    /// Convert `&str` (`PointerForm::Str`) directly via `__rt.bstr_in` / `__rt.bstr_out` when
    /// `bstr` is active.
    convert_str_refs: bool,
}

/// Peels `TypeKind::Pattern`, non-special transparent wrappers, and immutable `Thin` references
/// to obtain the canonical `TypeId` key for [`MarshalPool`] helper lookup.
fn canonical_key(table: &TypeTable, mut ty: TypeId) -> TypeId {
    let mut seen = BTreeSet::new();
    while seen.insert(ty) {
        let Some(desc) = table.get(ty) else {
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
            ty = transparent.ty;
            continue;
        }
        if let TypeKind::Reference {
            pointee,
            mutable: false,
        } = desc.kind
        {
            if table.pointer_form(ty) == Some(PointerForm::Thin) {
                ty = pointee;
                continue;
            }
        }
        break;
    }
    ty
}

/// Whether `ty` is an ordinary user-defined nominal struct or enum (not a built-in boundary
/// container like `Box`, `Option`, `Vec`, `String`, map, or set).
fn is_nominal_adt(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    desc.meta.boundary_kind == BoundaryKind::None
        && matches!(
            desc.kind,
            TypeKind::Adt {
                form: NominalForm::Struct | NominalForm::Enum,
                ..
            }
        )
}

/// Whether hoisting a non-cyclic type `key_ty` (with `uses >= 2`) into a named helper reduces
/// emitted code size rather than adding overhead around an already tiny one-liner.
fn is_worth_hoisting(cx: &BoundaryCx<'_>, key_ty: TypeId, dir: Dir) -> bool {
    let Some(desc) = cx.table.get(key_ty) else {
        return false;
    };
    match desc.meta.boundary_kind {
        BoundaryKind::String => match dir {
            Dir::JsToRust => true,
            Dir::RustToJs => !cx.heap.native_string_enabled,
        },
        BoundaryKind::Box => match dir {
            Dir::JsToRust => !cx.heap.typed_heap_enabled,
            Dir::RustToJs => false,
        },
        BoundaryKind::Option => false,
        BoundaryKind::Vec
        | BoundaryKind::StdHashMap
        | BoundaryKind::HostHashMap
        | BoundaryKind::StdHashSet
        | BoundaryKind::HostHashSet
        | BoundaryKind::JsMapEntries
        | BoundaryKind::JsBTreeMapEntries
        | BoundaryKind::JsSetEntries
        | BoundaryKind::JsBTreeSetEntries => true,
        BoundaryKind::None | BoundaryKind::Result => match &desc.kind {
            TypeKind::Reference { .. } => {
                cx.table.pointer_form(key_ty) == Some(PointerForm::FatSlice)
            }
            TypeKind::Tuple(_) | TypeKind::Array { .. } | TypeKind::Adt { .. } => true,
            _ => false,
        },
        _ => false,
    }
}

/// Exact child types that converting `key_ty` in `mode` invokes conversion on (used by Pass 1
/// cycle detection and reuse counting).
fn child_conversion_types(cx: &BoundaryCx<'_>, key_ty: TypeId, mode: ConvertMode) -> Vec<TypeId> {
    let Some(desc) = cx.table.get(key_ty) else {
        return Vec::new();
    };
    match desc.meta.boundary_kind {
        BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries => {
            let Some(info) = map_entries_info(cx.table, key_ty) else {
                return Vec::new();
            };
            match mode.dir {
                Dir::JsToRust => vec![info.pair_ty],
                Dir::RustToJs => vec![info.key_ty, info.val_ty],
            }
        }
        BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries => {
            let Some(info) = set_entries_info(cx.table, key_ty) else {
                return Vec::new();
            };
            vec![info.elem_ty]
        }
        BoundaryKind::HostHashMap => {
            if mode.dir != Dir::RustToJs {
                return Vec::new();
            }
            mires_js_hashmap_info(cx.table, key_ty)
                .map(|info| vec![info.val_ty])
                .unwrap_or_default()
        }
        BoundaryKind::HostHashSet => Vec::new(),
        BoundaryKind::StdHashMap => {
            if mode.dir != Dir::RustToJs {
                return Vec::new();
            }
            std_hashmap_info(cx.table, cx.interns, key_ty)
                .map(|info| vec![info.key_ty, info.val_ty])
                .unwrap_or_default()
        }
        BoundaryKind::StdHashSet => {
            if mode.dir != Dir::RustToJs {
                return Vec::new();
            }
            std_hashset_info(cx.table, cx.interns, key_ty)
                .map(|info| vec![info.map.key_ty])
                .unwrap_or_default()
        }
        BoundaryKind::Box => box_info(cx.table, key_ty)
            .filter(|info| !info.is_zst)
            .map(|info| vec![info.inner_ty])
            .unwrap_or_default(),
        BoundaryKind::Vec => vec_elem_and_global(cx.table, key_ty)
            .filter(|(elem, _)| !cx.table.is_zst(*elem))
            .map(|(elem, _)| vec![elem])
            .unwrap_or_default(),
        BoundaryKind::Option => option_info(cx.table, cx.interns, key_ty)
            .filter(|opt| !cx.table.is_zst(opt.inner_ty))
            .map(|opt| vec![opt.inner_ty])
            .unwrap_or_default(),
        BoundaryKind::String
        | BoundaryKind::BTreeMap
        | BoundaryKind::BTreeSet
        | BoundaryKind::HostAny
        | BoundaryKind::JsString
        | BoundaryKind::JsArray
        | BoundaryKind::JsUint8Array
        | BoundaryKind::JsFn
        | BoundaryKind::Promise
        | BoundaryKind::TypedPromise
        | BoundaryKind::Opaque => Vec::new(),
        BoundaryKind::None | BoundaryKind::Result => match &desc.kind {
            TypeKind::Reference {
                pointee,
                mutable: false,
            } => match cx.table.pointer_form(key_ty) {
                Some(PointerForm::FatSlice) => {
                    match cx.table.get(cx.table.peeled(*pointee)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(elem)) if !cx.table.is_zst(*elem) => vec![*elem],
                        _ => Vec::new(),
                    }
                }
                _ => Vec::new(),
            },
            TypeKind::Tuple(elems) => elems
                .iter()
                .copied()
                .filter(|&e| !cx.table.is_zst(e))
                .collect(),
            TypeKind::Array { element, .. } => {
                if cx.table.is_zst(*element) {
                    Vec::new()
                } else {
                    vec![*element]
                }
            }
            TypeKind::Adt {
                form: NominalForm::Struct,
                variants,
                ..
            } => variants
                .first()
                .map(|v| {
                    v.fields
                        .iter()
                        .map(|f| f.ty)
                        .filter(|&t| !cx.table.is_zst(t))
                        .collect()
                })
                .unwrap_or_default(),
            TypeKind::Adt {
                form: NominalForm::Enum,
                variants,
                ..
            } => {
                let Some(repr) = cx.table.enum_repr(key_ty) else {
                    return Vec::new();
                };
                match repr {
                    EnumRepr::NullNiche { .. } | EnumRepr::SentinelNiche { .. } => repr
                        .niche_variants()
                        .and_then(|(_, sv, sf)| {
                            variants
                                .get(sv as usize)
                                .and_then(|v| v.fields.get(sf as usize))
                                .map(|f| f.ty)
                        })
                        .filter(|&t| !cx.table.is_zst(t))
                        .into_iter()
                        .collect(),
                    EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false } => {
                        let mut out = Vec::new();
                        for variant in variants {
                            if variant
                                .fields
                                .iter()
                                .any(|f| needs_conversion(cx, f.ty, mode))
                            {
                                for field in &variant.fields {
                                    if !cx.table.is_zst(field.ty) {
                                        out.push(field.ty);
                                    }
                                }
                            }
                        }
                        out
                    }
                    _ => Vec::new(),
                }
            }
            _ => Vec::new(),
        },
    }
}

/// Whether `ty` requires non-identity conversion in `mode`, computed via monotone graph
/// reachability with zero depth ceiling (handles arbitrary nesting and cyclic ADTs in O(V+E)).
fn needs_conversion(cx: &BoundaryCx<'_>, ty: TypeId, mode: ConvertMode) -> bool {
    let mut visited = BTreeSet::new();
    needs_conversion_inner(cx, ty, mode, &mut visited)
}

fn needs_conversion_inner(
    cx: &BoundaryCx<'_>,
    ty: TypeId,
    mode: ConvertMode,
    visited: &mut BTreeSet<TypeId>,
) -> bool {
    if cx.table.is_zst(ty) || !visited.insert(ty) {
        return false;
    }
    let Some(desc) = cx.table.get(ty) else {
        return false;
    };
    match desc.meta.boundary_kind {
        BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries => {
            return map_entries_info(cx.table, ty).is_some();
        }
        BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries => {
            return set_entries_info(cx.table, ty).is_some();
        }
        BoundaryKind::HostHashMap => {
            return mode.dir == Dir::RustToJs && mires_js_hashmap_info(cx.table, ty).is_some();
        }
        BoundaryKind::HostHashSet => {
            return mode.dir == Dir::RustToJs && mires_js_hashset_info(cx.table, ty).is_some();
        }
        BoundaryKind::StdHashMap => {
            return mode.dir == Dir::RustToJs
                && std_hashmap_info(cx.table, cx.interns, ty).is_some();
        }
        BoundaryKind::StdHashSet => {
            return mode.dir == Dir::RustToJs
                && std_hashset_info(cx.table, cx.interns, ty).is_some();
        }
        BoundaryKind::String => return true,
        BoundaryKind::Vec => return vec_elem_and_global(cx.table, ty).is_some(),
        BoundaryKind::Box => return box_info(cx.table, ty).is_some(),
        BoundaryKind::Option => return option_info(cx.table, cx.interns, ty).is_some(),
        BoundaryKind::BTreeMap
        | BoundaryKind::BTreeSet
        | BoundaryKind::HostAny
        | BoundaryKind::JsString
        | BoundaryKind::JsArray
        | BoundaryKind::JsUint8Array
        | BoundaryKind::JsFn
        | BoundaryKind::Promise
        | BoundaryKind::TypedPromise
        | BoundaryKind::Opaque => return false,
        BoundaryKind::None | BoundaryKind::Result => {}
    }
    if desc.meta.boundary == PinnedBoundary::Host || desc.js.crosses_transparent_union {
        return false;
    }
    if let TypeKind::Pattern(inner) = desc.kind {
        return needs_conversion_inner(cx, inner, mode, visited);
    }
    if let Some(transparent) = desc.js.transparent {
        return needs_conversion_inner(cx, transparent.ty, mode, visited);
    }
    match &desc.kind {
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => match cx.table.pointer_form(ty) {
            Some(PointerForm::FatSlice) => matches!(
                cx.table.get(cx.table.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Slice(_))
            ),
            Some(PointerForm::Str) => mode.convert_str_refs,
            Some(PointerForm::Thin) => needs_conversion_inner(cx, *pointee, mode, visited),
            _ => false,
        },
        TypeKind::Tuple(elems) => elems
            .iter()
            .any(|&elem| needs_conversion_inner(cx, elem, mode, visited)),
        TypeKind::Array { element, .. } => needs_conversion_inner(cx, *element, mode, visited),
        TypeKind::Adt {
            form: NominalForm::Struct,
            variants,
            ..
        } => variants.first().is_some_and(|variant| {
            variant
                .fields
                .iter()
                .any(|f| needs_conversion_inner(cx, f.ty, mode, visited))
        }),
        TypeKind::Adt {
            form: NominalForm::Enum,
            variants,
            ..
        } => enum_needs_conversion(cx, ty, variants, mode, visited),
        _ => false,
    }
}

fn enum_needs_conversion(
    cx: &BoundaryCx<'_>,
    ty: TypeId,
    variants: &[VariantDescriptor],
    mode: ConvertMode,
    visited: &mut BTreeSet<TypeId>,
) -> bool {
    let Some(repr) = cx.table.enum_repr(ty) else {
        return false;
    };
    match repr {
        EnumRepr::Number { .. }
        | EnumRepr::State
        | EnumRepr::Tag { fieldless: true }
        | EnumRepr::IntTag { fieldless: true } => false,
        EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false } => {
            variants.iter().any(|v| {
                v.fields
                    .iter()
                    .any(|f| needs_conversion_inner(cx, f.ty, mode, visited))
            })
        }
        EnumRepr::NullNiche { .. } | EnumRepr::SentinelNiche { .. } => {
            let Some((_, some_variant, some_field)) = repr.niche_variants() else {
                return false;
            };
            variants
                .get(some_variant as usize)
                .and_then(|v| v.fields.get(some_field as usize))
                .is_some_and(|f| needs_conversion_inner(cx, f.ty, mode, visited))
        }
    }
}

/// Structural info extracted for `core::option::Option<T>`.
struct OptionInfo {
    ty: TypeId,
    none_idx: u32,
    some_idx: u32,
    some_field_key: FieldKey,
    inner_ty: TypeId,
    repr: EnumRepr,
}

/// Structural info extracted for `core::result::Result<T, E>`.
struct ResultInfo {
    ty: TypeId,
    ok_idx: u32,
    err_idx: u32,
    ok_field_key: FieldKey,
    ok_ty: TypeId,
    err_field_key: FieldKey,
    err_ty: TypeId,
    repr: EnumRepr,
}

/// Extracted `RawVec` field keys for non-native `Vec<T>` / `String`.
struct RawVecLayout {
    buf_key: String,
    len_key: String,
    vec_extra_keys: Vec<String>,
    inner_key: Option<String>,
    raw_extra_keys: Vec<String>,
    ptr_key: String,
    cap_key: String,
    inner_extra_keys: Vec<String>,
}

/// Structural info for `JsMapEntries<K, V>` / `JsBTreeMapEntries<K, V>` transparent adapters.
struct MapEntriesInfo {
    vec_ty: TypeId,
    pair_ty: TypeId,
    key_ty: TypeId,
    val_ty: TypeId,
    is_global: bool,
}

/// Structural info for `JsSetEntries<T>` / `JsBTreeSetEntries<T>` transparent adapters.
struct SetEntriesInfo {
    vec_ty: TypeId,
    elem_ty: TypeId,
    is_global: bool,
}

/// Structural info for `alloc::boxed::Box<T, Global>` with sized pointee `T`.
struct BoxInfo {
    inner_ty: TypeId,
    is_zst: bool,
    elem_size: u64,
    elem_align: u64,
    array_len: Option<u64>,
}

/// Structural info for `mires-std`'s open-addressing `HashMap<K, V, S>`.
struct StdHashMapInfo {
    slots_field_key: FieldKey,
    slots_vec_ty: TypeId,
    slots_is_global: bool,
    slot_ty: TypeId,
    slot_repr: EnumRepr,
    occupied_idx: u32,
    key_field_key: FieldKey,
    key_ty: TypeId,
    val_field_key: FieldKey,
    val_ty: TypeId,
}

/// Structural info for `mires-std`'s `HashSet<T, S>` wrapping `HashMap<T, (), S>`.
struct StdHashSetInfo {
    map_field_key: FieldKey,
    map: StdHashMapInfo,
}

/// Structural info for `mires_js::collections::HashMap<K, V>`.
struct MiresJsHashMapInfo {
    key_ty: TypeId,
    val_ty: TypeId,
}

/// Structural info for `mires_js::collections::HashSet<T>`.
struct MiresJsHashSetInfo {
    elem_ty: TypeId,
}

/// Precomputed element layout facts for native `Vec<T, Global>` JS→Rust conversion.
struct NativeVecElem {
    elem_ty: TypeId,
    is_zst: bool,
    elem_needs: bool,
    ta_kind: Option<u8>,
    tracked: bool,
}

fn is_str_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Str) => true,
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) => {
            table.pointer_form(peeled) == Some(PointerForm::Str)
                || matches!(
                    table.get(table.peeled(*pointee)).map(|d| &d.kind),
                    Some(TypeKind::Str)
                )
        }
        _ => false,
    }
}

fn is_string_key_ty(table: &TypeTable, ty: TypeId) -> bool {
    is_string_ty(table, ty) || is_str_ref_ty(table, ty)
}

fn map_entries_info(table: &TypeTable, ty: TypeId) -> Option<MapEntriesInfo> {
    let desc = table.get(ty)?;
    if !matches!(
        desc.meta.boundary_kind,
        BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries
    ) {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        args,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    let transparent = desc.js.transparent?;
    let (pair_ty, is_global) = vec_elem_and_global(table, transparent.ty)?;
    Some(MapEntriesInfo {
        vec_ty: transparent.ty,
        pair_ty,
        key_ty: args[0],
        val_ty: args[1],
        is_global,
    })
}

fn set_entries_info(table: &TypeTable, ty: TypeId) -> Option<SetEntriesInfo> {
    let desc = table.get(ty)?;
    if !matches!(
        desc.meta.boundary_kind,
        BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries
    ) {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        args,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    let transparent = desc.js.transparent?;
    let (elem_ty, is_global) = vec_elem_and_global(table, transparent.ty)?;
    Some(SetEntriesInfo {
        vec_ty: transparent.ty,
        elem_ty,
        is_global,
    })
}

fn box_info(table: &TypeTable, ty: TypeId) -> Option<BoxInfo> {
    let desc = table.get(ty)?;
    if desc.meta.boundary_kind != BoundaryKind::Box {
        return None;
    }
    if desc.meta.allocator == AllocatorIdentity::Custom {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let inner_ty = *args.first()?;
    let inner_desc = table.get(inner_ty)?;
    if !inner_desc.layout.sized {
        return None;
    }
    let is_zst = inner_desc.layout.zst;
    let elem_size = inner_desc.layout.size.unwrap_or(1).max(1);
    let elem_align = inner_desc.layout.align.unwrap_or(1).max(1);
    let array_len = match table.get(table.peeled(inner_ty)).map(|d| &d.kind) {
        Some(TypeKind::Array { length, .. }) => Some(*length),
        _ => None,
    };
    Some(BoxInfo {
        inner_ty,
        is_zst,
        elem_size,
        elem_align,
        array_len,
    })
}

fn mires_js_hashmap_info(table: &TypeTable, ty: TypeId) -> Option<MiresJsHashMapInfo> {
    let desc = table.get(ty)?;
    if desc.meta.boundary_kind != BoundaryKind::HostHashMap {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        args,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if args.len() != 2 {
        return None;
    }
    Some(MiresJsHashMapInfo {
        key_ty: args[0],
        val_ty: args[1],
    })
}

fn mires_js_hashset_info(table: &TypeTable, ty: TypeId) -> Option<MiresJsHashSetInfo> {
    let desc = table.get(ty)?;
    if desc.meta.boundary_kind != BoundaryKind::HostHashSet {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        args,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    Some(MiresJsHashSetInfo { elem_ty: args[0] })
}

fn std_hashmap_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<StdHashMapInfo> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.meta.boundary_kind != BoundaryKind::StdHashMap {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        variants,
        ..
    } = &desc.kind
    else {
        return None;
    };
    let [variant] = variants.as_slice() else {
        return None;
    };
    let mut slots_field = None;
    let mut has_len = false;
    let mut has_tombstones = false;
    for field in &variant.fields {
        match field_key_str(interns, field.key).as_deref() {
            Some("slots") => slots_field = Some((field.key, field.ty)),
            Some("len") => has_len = true,
            Some("tombstones") => has_tombstones = true,
            _ => {}
        }
    }
    if !has_len || !has_tombstones {
        return None;
    }
    let (slots_field_key, slots_vec_ty) = slots_field?;
    let (slot_ty_raw, slots_is_global) = vec_elem_and_global(table, slots_vec_ty)?;
    let slot_ty = table.peeled(slot_ty_raw);
    let slot_desc = table.get(slot_ty)?;
    let TypeKind::Adt {
        form: NominalForm::Enum,
        variants: slot_variants,
        ..
    } = &slot_desc.kind
    else {
        return None;
    };
    let slot_repr = table.enum_repr(slot_ty)?;
    let (occupied_idx, occupied_variant) = slot_variants
        .iter()
        .enumerate()
        .find(|(_, v)| interns.str(v.name) == Some("Occupied"))?;
    let mut key_field = None;
    let mut val_field = None;
    for field in &occupied_variant.fields {
        match field_key_str(interns, field.key).as_deref() {
            Some("key") => key_field = Some((field.key, field.ty)),
            Some("value") => val_field = Some((field.key, field.ty)),
            _ => {}
        }
    }
    let (key_field_key, key_ty) = key_field?;
    let (val_field_key, val_ty) = val_field?;
    Some(StdHashMapInfo {
        slots_field_key,
        slots_vec_ty,
        slots_is_global,
        slot_ty,
        slot_repr,
        occupied_idx: occupied_idx as u32,
        key_field_key,
        key_ty,
        val_field_key,
        val_ty,
    })
}

fn std_hashset_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<StdHashSetInfo> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.meta.boundary_kind != BoundaryKind::StdHashSet {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Struct,
        variants,
        ..
    } = &desc.kind
    else {
        return None;
    };
    let [variant] = variants.as_slice() else {
        return None;
    };
    let map_field = variant
        .fields
        .iter()
        .find(|f| field_key_str(interns, f.key).as_deref() == Some("map"))
        .or_else(|| variant.fields.iter().find(|f| !table.is_zst(f.ty)))?;
    let map = std_hashmap_info(table, interns, map_field.ty)?;
    Some(StdHashSetInfo {
        map_field_key: map_field.key,
        map,
    })
}

/// Finds the exact `Option<val_ty>` descriptor used inside `mires_js::collections::map::MapEntry<V>`
/// when present in `table`.
fn find_map_entry_option(
    table: &TypeTable,
    interns: &Interns,
    val_ty: TypeId,
) -> Option<OptionInfo> {
    let peeled_val = table.peeled(val_ty);
    for desc in table.descriptors() {
        if desc.meta.boundary != PinnedBoundary::Host {
            continue;
        }
        let TypeKind::Adt {
            form: NominalForm::Struct,
            args,
            variants,
            ..
        } = &desc.kind
        else {
            continue;
        };
        let [variant] = variants.as_slice() else {
            continue;
        };
        if interns.str(variant.name) == Some("MapEntry")
            && args.first().copied().map(|t| table.peeled(t)) == Some(peeled_val)
        {
            if let Some(field) = variant
                .fields
                .iter()
                .find(|f| field_key_str(interns, f.key).as_deref() == Some("value"))
            {
                if let Some(opt) = option_info(table, interns, field.ty) {
                    return Some(opt);
                }
            }
        }
    }
    for desc in table.descriptors() {
        if let Some(opt) = option_info(table, interns, desc.id) {
            if opt.inner_ty == val_ty || table.peeled(opt.inner_ty) == peeled_val {
                return Some(opt);
            }
        }
    }
    None
}

fn is_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(ty)
        .is_some_and(|desc| desc.meta.boundary_kind == BoundaryKind::String)
}

fn vec_elem_and_global(table: &TypeTable, ty: TypeId) -> Option<(TypeId, bool)> {
    let desc = table.get(ty)?;
    if desc.meta.boundary_kind != BoundaryKind::Vec {
        return None;
    }
    if desc.meta.allocator == AllocatorIdentity::Custom {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let elem = *args.first()?;
    Some((elem, desc.meta.allocator == AllocatorIdentity::Global))
}

fn option_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<OptionInfo> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.meta.boundary_kind != BoundaryKind::Option {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Enum,
        variants,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let mut none_idx = None;
    let mut some_idx = None;
    for (idx, variant) in variants.iter().enumerate() {
        match interns.str(variant.name) {
            Some("None") if variant.fields.is_empty() => none_idx = Some(idx as u32),
            Some("Some") if variant.fields.len() == 1 => some_idx = Some(idx as u32),
            _ => return None,
        }
    }
    let (none_idx, some_idx) = (none_idx?, some_idx?);
    let some_field = variants[some_idx as usize].fields.first()?;
    let repr = table.enum_repr(peeled)?;
    Some(OptionInfo {
        ty: peeled,
        none_idx,
        some_idx,
        some_field_key: some_field.key,
        inner_ty: some_field.ty,
        repr,
    })
}

fn result_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<ResultInfo> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.meta.boundary_kind != BoundaryKind::Result {
        return None;
    }
    let TypeKind::Adt {
        form: NominalForm::Enum,
        variants,
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() != 2 {
        return None;
    }
    let (ok_idx, err_idx) = if variants[0].result_ok {
        (0u32, 1u32)
    } else if variants[1].result_ok {
        (1u32, 0u32)
    } else {
        let n0 = interns.str(variants[0].name);
        let n1 = interns.str(variants[1].name);
        match (n0, n1) {
            (Some("Ok"), Some("Err")) => (0u32, 1u32),
            (Some("Err"), Some("Ok")) => (1u32, 0u32),
            _ => return None,
        }
    };
    let ok_field = variants[ok_idx as usize].fields.first()?;
    let err_field = variants[err_idx as usize].fields.first()?;
    let repr = table.enum_repr(peeled)?;
    Some(ResultInfo {
        ty: peeled,
        ok_idx,
        err_idx,
        ok_field_key: ok_field.key,
        ok_ty: ok_field.ty,
        err_field_key: err_field.key,
        err_ty: err_field.ty,
        repr,
    })
}

fn struct_fields(table: &TypeTable, ty: TypeId) -> Option<&[FieldDescriptor]> {
    let desc = table.get(table.peeled(ty))?;
    let TypeKind::Adt {
        form: NominalForm::Struct,
        variants,
        ..
    } = &desc.kind
    else {
        return None;
    };
    let [variant] = variants.as_slice() else {
        return None;
    };
    Some(&variant.fields)
}

fn field_key_str(interns: &Interns, key: FieldKey) -> Option<String> {
    match key {
        FieldKey::Name(id) => interns.str(id).map(str::to_owned),
        FieldKey::Index(i) => Some(format!("_{i}")),
        FieldKey::Transparent => None,
    }
}

/// Inspects a `Vec<T>` type descriptor to discover the exact field keys of `Vec`, `RawVec`, and
/// `RawVecInner`, falling back to standard `alloc` names when simplified descriptors are used.
fn raw_vec_layout(table: &TypeTable, interns: &Interns, vec_ty: TypeId) -> RawVecLayout {
    let default = || RawVecLayout {
        buf_key: "buf".to_owned(),
        len_key: "len".to_owned(),
        vec_extra_keys: Vec::new(),
        inner_key: Some("inner".to_owned()),
        raw_extra_keys: vec!["_marker".to_owned()],
        ptr_key: "ptr".to_owned(),
        cap_key: "cap".to_owned(),
        inner_extra_keys: vec!["alloc".to_owned()],
    };
    let Some(vec_fields) = struct_fields(table, vec_ty) else {
        return default();
    };
    let mut buf_field = None;
    let mut len_key = None;
    let mut vec_extra_keys = Vec::new();
    for field in vec_fields {
        let Some(name) = field_key_str(interns, field.key) else {
            continue;
        };
        if name == "len" {
            len_key = Some(name);
        } else if name == "buf" {
            buf_field = Some((name, field.ty));
        } else {
            vec_extra_keys.push(name);
        }
    }
    let (Some((buf_key, buf_ty)), Some(len_key)) = (buf_field, len_key) else {
        return default();
    };
    let Some(raw_fields) = struct_fields(table, buf_ty) else {
        return default();
    };
    // Check whether `RawVec` directly holds `{ ptr, cap }` or wraps `inner: RawVecInner`.
    let has_direct_ptr = raw_fields
        .iter()
        .any(|f| field_key_str(interns, f.key).as_deref() == Some("ptr"));
    if has_direct_ptr {
        let mut ptr_key = "ptr".to_owned();
        let mut cap_key = "cap".to_owned();
        let mut inner_extra_keys = Vec::new();
        for f in raw_fields {
            let Some(name) = field_key_str(interns, f.key) else {
                continue;
            };
            if name == "ptr" {
                ptr_key = name;
            } else if name == "cap" {
                cap_key = name;
            } else {
                inner_extra_keys.push(name);
            }
        }
        return RawVecLayout {
            buf_key,
            len_key,
            vec_extra_keys,
            inner_key: None,
            raw_extra_keys: Vec::new(),
            ptr_key,
            cap_key,
            inner_extra_keys,
        };
    }
    let mut inner_field = None;
    let mut raw_extra_keys = Vec::new();
    for f in raw_fields {
        let Some(name) = field_key_str(interns, f.key) else {
            continue;
        };
        if name == "inner" {
            inner_field = Some((name, f.ty));
        } else {
            raw_extra_keys.push(name);
        }
    }
    let Some((inner_key, inner_ty)) = inner_field else {
        return default();
    };
    let mut ptr_key = "ptr".to_owned();
    let mut cap_key = "cap".to_owned();
    let mut inner_extra_keys = Vec::new();
    if let Some(inner_fields) = struct_fields(table, inner_ty) {
        for f in inner_fields {
            let Some(name) = field_key_str(interns, f.key) else {
                continue;
            };
            if name == "ptr" {
                ptr_key = name;
            } else if name == "cap" {
                cap_key = name;
            } else {
                inner_extra_keys.push(name);
            }
        }
    }
    RawVecLayout {
        buf_key,
        len_key,
        vec_extra_keys,
        inner_key: Some(inner_key),
        raw_extra_keys,
        ptr_key,
        cap_key,
        inner_extra_keys,
    }
}

impl RawVecLayout {
    fn build_object(&self, ptr: Expr, cap: Expr, len: Expr) -> Expr {
        let mut inner_entries = vec![(self.ptr_key.clone(), ptr), (self.cap_key.clone(), cap)];
        for key in &self.inner_extra_keys {
            inner_entries.push((key.clone(), jsast::undefined()));
        }
        let inner_obj = jsast::object(inner_entries);
        let buf_obj = match &self.inner_key {
            Some(inner_key) => {
                let mut raw_entries = vec![(inner_key.clone(), inner_obj)];
                for key in &self.raw_extra_keys {
                    raw_entries.push((key.clone(), jsast::undefined()));
                }
                jsast::object(raw_entries)
            }
            None => inner_obj,
        };
        let mut vec_entries = vec![(self.buf_key.clone(), buf_obj), (self.len_key.clone(), len)];
        for key in &self.vec_extra_keys {
            vec_entries.push((key.clone(), jsast::undefined()));
        }
        jsast::object(vec_entries)
    }

    fn ptr_expr(&self, vec_expr: Expr) -> Expr {
        let buf = jsast::member(vec_expr, self.buf_key.clone());
        let inner = match &self.inner_key {
            Some(inner_key) => jsast::member(buf, inner_key.clone()),
            None => buf,
        };
        jsast::member(inner, self.ptr_key.clone())
    }

    fn len_expr(&self, vec_expr: Expr) -> Expr {
        jsast::member(vec_expr, self.len_key.clone())
    }
}

/// Unwraps an immediately-invoked single-parameter arrow `((p) => { ... })(v)` or `((p) => expr)(v)`
/// directly into `function <name>(p) { ... }` to eliminate redundant IIFE wrappers inside hoisted
/// boundary marshaling helpers.
fn unwrap_iife_to_function(helper_name: String, param_name: &str, body_expr: Expr) -> Stmt {
    match body_expr {
        Expr::Call(callee, mut args)
            if args.len() == 1
                && matches!(args.first(), Some(Expr::Ident(id)) if id == param_name) =>
        {
            match *callee {
                Expr::Arrow(params, ArrowBody::Block(stmts)) if params.len() == 1 => {
                    jsast::function(helper_name, params, stmts)
                }
                Expr::Arrow(params, ArrowBody::Expr(inner)) if params.len() == 1 => {
                    jsast::function(helper_name, params, vec![jsast::ret(*inner)])
                }
                other => {
                    let arg = args.pop().expect("single arg");
                    jsast::function(
                        helper_name,
                        vec![param_name.to_owned()],
                        vec![jsast::ret(jsast::call(other, vec![arg]))],
                    )
                }
            }
        }
        other => jsast::function(
            helper_name,
            vec![param_name.to_owned()],
            vec![jsast::ret(other)],
        ),
    }
}

/// Stateful AST emitter keeping synthetic boundary variable names collision-free and dispatching
/// cyclic or shared conversions through [`MarshalPool`] named helper functions.
struct MarshalEmitter<'a, 'p> {
    cx: &'a BoundaryCx<'a>,
    pool: &'p mut MarshalPool,
    next_id: usize,
    convert_str_refs: bool,
}

impl<'a, 'p> MarshalEmitter<'a, 'p> {
    #[cfg(test)]
    fn new(cx: &'a BoundaryCx<'a>, pool: &'p mut MarshalPool) -> Self {
        Self {
            cx,
            pool,
            next_id: 0,
            convert_str_refs: false,
        }
    }

    fn new_wrapper(cx: &'a BoundaryCx<'a>, pool: &'p mut MarshalPool) -> Self {
        Self {
            cx,
            pool,
            next_id: 0,
            convert_str_refs: cx.converts_str_refs(),
        }
    }

    fn new_export_out(cx: &'a BoundaryCx<'a>, pool: &'p mut MarshalPool) -> Self {
        Self {
            cx,
            pool,
            next_id: 0,
            convert_str_refs: cx.converts_str_refs(),
        }
    }

    fn needs_js_to_rust_value(&self, ty: TypeId) -> bool {
        needs_conversion(
            self.cx,
            ty,
            ConvertMode {
                dir: Dir::JsToRust,
                convert_str_refs: self.convert_str_refs,
            },
        )
    }

    fn needs_rust_to_js_value(&self, ty: TypeId) -> bool {
        needs_conversion(
            self.cx,
            ty,
            ConvertMode {
                dir: Dir::RustToJs,
                convert_str_refs: self.convert_str_refs,
            },
        )
    }

    fn fresh(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("$eb_{prefix}{id}")
    }

    /// Evaluates `expr` once; if it is already an identifier, passes it straight through without
    /// introducing an IIFE.
    fn bind_once(
        &mut self,
        expr: Expr,
        prefix: &str,
        f: impl FnOnce(&mut Self, Expr) -> Expr,
    ) -> Expr {
        if matches!(expr, Expr::Ident(_)) {
            return f(self, expr);
        }
        let name = self.fresh(prefix);
        let body = f(self, jsast::id(name.clone()));
        jsast::call(jsast::arrow(vec![name], body), vec![expr])
    }

    fn js_to_rust(&mut self, expr: Expr, ty: TypeId) -> Expr {
        self.convert(expr, ty, Dir::JsToRust)
    }

    fn rust_to_js(&mut self, expr: Expr, ty: TypeId) -> Expr {
        self.convert(expr, ty, Dir::RustToJs)
    }

    fn convert(&mut self, expr: Expr, ty: TypeId, dir: Dir) -> Expr {
        let mode = ConvertMode {
            dir,
            convert_str_refs: self.convert_str_refs,
        };
        if !needs_conversion(self.cx, ty, mode) {
            return expr;
        }
        let key_ty = canonical_key(self.cx.table, ty);
        let key = (key_ty, dir);
        if !self.pool.expanded.contains(&key) {
            self.pool.record_type(self.cx, key_ty, mode);
        }
        if self.pool.should_hoist(self.cx, key_ty, dir) {
            if let Some(existing) = self.pool.names.get(&key).cloned() {
                return jsast::call(jsast::id(existing), vec![expr]);
            }
            let helper_name = self.pool.alloc_name(dir);
            // Register BEFORE lowering body so self- and mutually-recursive references emit
            // direct calls `$m_in_N(field)` / `$m_out_N(field)` with zero depth ceiling.
            self.pool.names.insert(key, helper_name.clone());
            let body_expr = {
                let mut helper_emitter = MarshalEmitter {
                    cx: self.cx,
                    pool: self.pool,
                    next_id: 0,
                    convert_str_refs: self.convert_str_refs,
                };
                helper_emitter.convert_inline(jsast::id("v"), key_ty, dir)
            };
            let decl = unwrap_iife_to_function(helper_name.clone(), "v", body_expr);
            self.pool.defs.push((helper_name.clone(), decl));
            return jsast::call(jsast::id(helper_name), vec![expr]);
        }
        self.convert_inline(expr, key_ty, dir)
    }

    fn convert_inline(&mut self, expr: Expr, ty: TypeId, dir: Dir) -> Expr {
        match dir {
            Dir::JsToRust => self.js_to_rust_inline(expr, ty),
            Dir::RustToJs => self.rust_to_js_inline(expr, ty),
        }
    }

    fn js_to_rust_inline(&mut self, expr: Expr, ty: TypeId) -> Expr {
        let Some(desc) = self.cx.table.get(ty) else {
            return expr;
        };
        match desc.meta.boundary_kind {
            BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries => {
                if let Some(info) = map_entries_info(self.cx.table, ty) {
                    return self.map_entries_js_to_rust(expr, &info);
                }
                return expr;
            }
            BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries => {
                if let Some(info) = set_entries_info(self.cx.table, ty) {
                    return self.set_entries_js_to_rust(expr, &info);
                }
                return expr;
            }
            BoundaryKind::String => return self.string_js_to_rust(expr, ty),
            BoundaryKind::Vec => {
                if let Some((elem, is_global)) = vec_elem_and_global(self.cx.table, ty) {
                    return self.vec_js_to_rust(expr, ty, elem, is_global);
                }
                return expr;
            }
            BoundaryKind::Box => {
                if let Some(info) = box_info(self.cx.table, ty) {
                    return self.box_js_to_rust(expr, &info);
                }
                return expr;
            }
            BoundaryKind::Option => {
                if let Some(opt) = option_info(self.cx.table, self.cx.interns, ty) {
                    return self.option_js_to_rust(expr, &opt);
                }
                return expr;
            }
            BoundaryKind::StdHashMap
            | BoundaryKind::HostHashMap
            | BoundaryKind::BTreeMap
            | BoundaryKind::StdHashSet
            | BoundaryKind::HostHashSet
            | BoundaryKind::BTreeSet
            | BoundaryKind::HostAny
            | BoundaryKind::JsString
            | BoundaryKind::JsArray
            | BoundaryKind::JsUint8Array
            | BoundaryKind::JsFn
            | BoundaryKind::Promise
            | BoundaryKind::TypedPromise
            | BoundaryKind::Opaque => return expr,
            BoundaryKind::None | BoundaryKind::Result => {}
        }
        if desc.meta.boundary == PinnedBoundary::Host {
            return expr;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            return self.js_to_rust(expr, inner);
        }
        if let Some(transparent) = desc.js.transparent {
            return self.js_to_rust(expr, transparent.ty);
        }
        match &desc.kind {
            TypeKind::Reference {
                pointee,
                mutable: false,
            } => match self.cx.table.pointer_form(ty) {
                Some(PointerForm::FatSlice) => {
                    if let Some(TypeKind::Slice(elem)) = self
                        .cx
                        .table
                        .get(self.cx.table.peeled(*pointee))
                        .map(|d| &d.kind)
                    {
                        return self.slice_js_to_rust(expr, *elem);
                    }
                    expr
                }
                Some(PointerForm::Str) if self.convert_str_refs => self.cx.str_ref_in(expr),
                Some(PointerForm::Thin) => self.js_to_rust(expr, *pointee),
                _ => expr,
            },
            TypeKind::Tuple(elems) => self.tuple_convert(expr, elems, Dir::JsToRust),
            TypeKind::Array { element, .. } => self.array_convert(expr, *element, Dir::JsToRust),
            TypeKind::Adt {
                form: NominalForm::Struct,
                variants,
                ..
            } => match variants.first() {
                Some(variant) => self.struct_js_to_rust(expr, &variant.fields),
                None => expr,
            },
            TypeKind::Adt {
                form: NominalForm::Enum,
                variants,
                ..
            } => self.enum_convert(expr, ty, variants, Dir::JsToRust),
            _ => expr,
        }
    }

    fn rust_to_js_inline(&mut self, expr: Expr, ty: TypeId) -> Expr {
        let Some(desc) = self.cx.table.get(ty) else {
            return expr;
        };
        match desc.meta.boundary_kind {
            BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries => {
                if let Some(info) = map_entries_info(self.cx.table, ty) {
                    return self.map_entries_rust_to_js(expr, &info);
                }
                return expr;
            }
            BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries => {
                if let Some(info) = set_entries_info(self.cx.table, ty) {
                    return self.set_entries_rust_to_js(expr, &info);
                }
                return expr;
            }
            BoundaryKind::HostHashMap => {
                if let Some(info) = mires_js_hashmap_info(self.cx.table, ty) {
                    return self.mires_js_hashmap_rust_to_js(expr, &info);
                }
                return expr;
            }
            BoundaryKind::HostHashSet => {
                if let Some(info) = mires_js_hashset_info(self.cx.table, ty) {
                    return self.mires_js_hashset_rust_to_js(expr, &info);
                }
                return expr;
            }
            BoundaryKind::StdHashMap => {
                if let Some(info) = std_hashmap_info(self.cx.table, self.cx.interns, ty) {
                    return self.std_hashmap_rust_to_js(expr, &info);
                }
                return expr;
            }
            BoundaryKind::StdHashSet => {
                if let Some(info) = std_hashset_info(self.cx.table, self.cx.interns, ty) {
                    return self.std_hashset_rust_to_js(expr, &info);
                }
                return expr;
            }
            BoundaryKind::String => return self.string_rust_to_js(expr, ty),
            BoundaryKind::Vec => {
                if let Some((elem, is_global)) = vec_elem_and_global(self.cx.table, ty) {
                    return self.vec_rust_to_js(expr, ty, elem, is_global);
                }
                return expr;
            }
            BoundaryKind::Box => {
                if let Some(info) = box_info(self.cx.table, ty) {
                    return self.box_rust_to_js(expr, &info);
                }
                return expr;
            }
            BoundaryKind::Option => {
                if let Some(opt) = option_info(self.cx.table, self.cx.interns, ty) {
                    return self.option_rust_to_js(expr, &opt);
                }
                return expr;
            }
            BoundaryKind::BTreeMap
            | BoundaryKind::BTreeSet
            | BoundaryKind::HostAny
            | BoundaryKind::JsString
            | BoundaryKind::JsArray
            | BoundaryKind::JsUint8Array
            | BoundaryKind::JsFn
            | BoundaryKind::Promise
            | BoundaryKind::TypedPromise
            | BoundaryKind::Opaque => return expr,
            BoundaryKind::None | BoundaryKind::Result => {}
        }
        if desc.meta.boundary == PinnedBoundary::Host {
            return expr;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            return self.rust_to_js(expr, inner);
        }
        if let Some(transparent) = desc.js.transparent {
            return self.rust_to_js(expr, transparent.ty);
        }
        match &desc.kind {
            TypeKind::Reference {
                pointee,
                mutable: false,
            } => match self.cx.table.pointer_form(ty) {
                Some(PointerForm::FatSlice) => {
                    if let Some(TypeKind::Slice(elem)) = self
                        .cx
                        .table
                        .get(self.cx.table.peeled(*pointee))
                        .map(|d| &d.kind)
                    {
                        return self.slice_rust_to_js(expr, *elem);
                    }
                    expr
                }
                Some(PointerForm::Str) if self.convert_str_refs => self.cx.str_ref_out(expr),
                Some(PointerForm::Thin) => self.rust_to_js(expr, *pointee),
                _ => expr,
            },
            TypeKind::Tuple(elems) => self.tuple_convert(expr, elems, Dir::RustToJs),
            TypeKind::Array { element, .. } => self.array_convert(expr, *element, Dir::RustToJs),
            TypeKind::Adt {
                form: NominalForm::Struct,
                variants,
                ..
            } => match variants.first() {
                Some(variant) => self.struct_rust_to_js(expr, &variant.fields),
                None => expr,
            },
            TypeKind::Adt {
                form: NominalForm::Enum,
                variants,
                ..
            } => self.enum_convert(expr, ty, variants, Dir::RustToJs),
            _ => expr,
        }
    }

    fn box_js_to_rust(&mut self, expr: Expr, info: &BoxInfo) -> Expr {
        if info.is_zst {
            return jsast::num(info.elem_align as f64);
        }
        let val = self.js_to_rust(expr, info.inner_ty);
        let peeled_inner = self.cx.table.peeled(info.inner_ty);
        let is_indirect = self.cx.table.is_indirect(peeled_inner);
        let tracked = self
            .cx
            .heap
            .needs_box_tracking(self.cx.table, info.inner_ty)
            && is_indirect
            && value::is_slot_pointee(self.cx.table, peeled_inner);
        if self.cx.heap.typed_heap_enabled {
            if tracked {
                jsast::rt_call("t_box_new_tracked", vec![val])
            } else {
                rcgjs_object::ptr::slot(jsast::array(vec![val]), jsast::num(0))
            }
        } else {
            let x_name = self.fresh("x");
            let x_id = jsast::id(x_name.clone());
            let b_name = self.fresh("b");
            let b_id = jsast::id(b_name.clone());
            let p_name = self.fresh("p");
            let p_id = jsast::id(p_name.clone());
            let m_name = self.fresh("m");
            let m_id = jsast::id(m_name.clone());
            let mut stmts = vec![
                jsast::const_(b_name, jsast::array(vec![x_id.clone()])),
                jsast::const_(
                    p_name,
                    jsast::rt_call(
                        "_register",
                        vec![
                            b_id.clone(),
                            jsast::num(info.elem_size as f64),
                            jsast::boolean(false),
                        ],
                    ),
                ),
                jsast::const_(
                    m_name,
                    jsast::method_call(
                        jsast::member(jsast::id("__rt"), "_blocks"),
                        "get",
                        vec![b_id],
                    ),
                ),
            ];
            if info.elem_size != 1 {
                stmts.push(jsast::assign_stmt(
                    jsast::member(m_id.clone(), "es"),
                    jsast::num(info.elem_size as f64),
                ));
            } else if is_indirect {
                stmts.push(jsast::assign_stmt(
                    jsast::member(m_id.clone(), "ind1"),
                    jsast::boolean(true),
                ));
            }
            stmts.push(jsast::assign_stmt(
                jsast::member(m_id, "fresh"),
                jsast::boolean(false),
            ));
            if tracked {
                let cond = jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictNe, x_id.clone(), jsast::null()),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, x_id.clone()),
                            jsast::string("object"),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(jsast::id("__rt"), "_boxes"),
                        jsast::null(),
                    ),
                );
                stmts.push(jsast::if_(
                    cond,
                    vec![jsast::expr_stmt(jsast::method_call(
                        jsast::member(jsast::id("__rt"), "_boxes"),
                        "set",
                        vec![x_id, p_id.clone()],
                    ))],
                ));
            }
            stmts.push(jsast::ret(p_id));
            jsast::call(jsast::arrow_block(vec![x_name], stmts), vec![val])
        }
    }

    fn box_rust_to_js(&mut self, expr: Expr, info: &BoxInfo) -> Expr {
        if info.is_zst {
            return jsast::undefined();
        }
        if let Some(len) = info.array_len {
            let raw = jsast::rt_call("read_array", vec![expr, jsast::num(len as f64)]);
            return self.rust_to_js(raw, info.inner_ty);
        }
        self.bind_once(expr, "bx", |this, p| {
            let raw = jsast::index(
                jsast::member(p.clone(), rcgjs_object::ptr::BUF),
                jsast::member(p, rcgjs_object::ptr::OFF),
            );
            this.rust_to_js(raw, info.inner_ty)
        })
    }

    fn option_js_to_rust(&mut self, expr: Expr, opt: &OptionInfo) -> Expr {
        let Some(rust_none) = value::enum_value(
            self.cx.table,
            self.cx.interns,
            opt.ty,
            opt.none_idx,
            Vec::new(),
        ) else {
            return expr;
        };
        self.bind_once(expr, "o", |this, v| {
            let inner = if this.cx.table.is_zst(opt.inner_ty) {
                jsast::undefined()
            } else {
                this.js_to_rust(v.clone(), opt.inner_ty)
            };
            let field_key = field_key_str(this.cx.interns, opt.some_field_key)
                .unwrap_or_else(|| "_0".to_owned());
            let Some(rust_some) = value::enum_value(
                this.cx.table,
                this.cx.interns,
                opt.ty,
                opt.some_idx,
                vec![(field_key, inner)],
            ) else {
                return v;
            };
            let is_nullish = jsast::binary(BinOp::Eq, v, jsast::null());
            jsast::cond(is_nullish, rust_none, rust_some)
        })
    }

    fn option_rust_to_js(&mut self, expr: Expr, opt: &OptionInfo) -> Expr {
        self.bind_once(expr, "o", |this, v| {
            let Some(is_none) = this.enum_variant_test(opt.ty, opt.repr, opt.none_idx, v.clone())
            else {
                return v;
            };
            let payload = this.extract_variant_field(
                opt.repr,
                opt.some_idx,
                opt.some_field_key,
                opt.inner_ty,
                v,
            );
            let converted = if this.cx.table.is_zst(opt.inner_ty) {
                jsast::undefined()
            } else {
                this.rust_to_js(payload, opt.inner_ty)
            };
            jsast::cond(is_none, jsast::undefined(), converted)
        })
    }

    fn enum_variant_test(
        &self,
        ty: TypeId,
        repr: EnumRepr,
        variant: u32,
        val: Expr,
    ) -> Option<Expr> {
        if let Some((none_variant, _some_variant, _)) = repr.niche_variants() {
            let none_expr = value::niche_none_expr(self.cx.table, repr)?;
            let op = if variant == none_variant {
                BinOp::StrictEq
            } else {
                BinOp::StrictNe
            };
            return Some(jsast::binary(op, val, none_expr));
        }
        let tag = value::tag_expr(repr, val);
        let expected = value::variant_tag(self.cx.table, self.cx.interns, ty, variant)?;
        Some(jsast::binary(BinOp::StrictEq, tag, expected))
    }

    fn extract_variant_field(
        &self,
        repr: EnumRepr,
        variant: u32,
        field_key: FieldKey,
        field_ty: TypeId,
        val: Expr,
    ) -> Expr {
        if self.cx.table.is_zst(field_ty) {
            return jsast::undefined();
        }
        if let Some((_, some_variant, _)) = repr.niche_variants() {
            if variant == some_variant {
                return val;
            }
            return jsast::undefined();
        }
        if matches!(
            repr,
            EnumRepr::Number { .. }
                | EnumRepr::Tag { fieldless: true }
                | EnumRepr::IntTag { fieldless: true }
        ) {
            return jsast::undefined();
        }
        value::field_expr(self.cx.interns, val, field_key)
    }

    fn string_vec_field(&self, str_ty: TypeId) -> (String, Option<TypeId>, Vec<String>) {
        if let Some(fields) = struct_fields(self.cx.table, str_ty) {
            let mut vec_field = None;
            let mut extras = Vec::new();
            for f in fields {
                let Some(name) = field_key_str(self.cx.interns, f.key) else {
                    continue;
                };
                if vec_field.is_none() && (name == "vec" || !self.cx.table.is_zst(f.ty)) {
                    vec_field = Some((name, f.ty));
                } else {
                    extras.push(name);
                }
            }
            if let Some((name, vec_ty)) = vec_field {
                return (name, Some(vec_ty), extras);
            }
        }
        ("vec".to_owned(), None, Vec::new())
    }

    fn string_js_to_rust(&mut self, expr: Expr, str_ty: TypeId) -> Expr {
        if self.cx.heap.native_string_enabled {
            let s_name = self.fresh("s");
            let s_id = jsast::id(s_name.clone());
            let encoded = jsast::rt_call("bstr_in", vec![expr]);
            let obj = jsast::object_of(vec![
                ("s", s_id.clone()),
                ("cap", jsast::member(s_id, "length")),
            ]);
            return jsast::call(jsast::arrow(vec![s_name], obj), vec![encoded]);
        }

        let (vec_key, vec_ty_opt, str_extras) = self.string_vec_field(str_ty);
        let wrap_string = |vec_expr: Expr| {
            let mut entries = vec![(vec_key.clone(), vec_expr)];
            for key in &str_extras {
                entries.push((key.clone(), jsast::undefined()));
            }
            jsast::object(entries)
        };

        let bytes_call = if self.cx.bstr {
            jsast::rt_call(
                "bstr_bytes_mut",
                vec![jsast::rt_call("bstr_in", vec![expr])],
            )
        } else {
            jsast::rt_call("str_bytes_mut", vec![expr])
        };

        let use_native_vec = self.cx.heap.native_vec_enabled
            && vec_ty_opt.is_none_or(|vt| {
                self.cx
                    .table
                    .get(self.cx.table.peeled(vt))
                    .is_none_or(|d| d.meta.allocator != AllocatorIdentity::Custom)
            });

        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        let vec_expr = if use_native_vec {
            let buf_expr = if self.cx.bstr {
                // `bstr_bytes_mut` already returns a fresh `Uint8Array`.
                jsast::member(b_id.clone(), rcgjs_object::ptr::BUF)
            } else {
                // `str_bytes_mut` returns a fresh plain JS `Array`; native `Vec<u8>` uses `Uint8Array`.
                jsast::new(
                    jsast::id("Uint8Array"),
                    vec![jsast::member(b_id.clone(), rcgjs_object::ptr::BUF)],
                )
            };
            jsast::object_of(vec![
                ("buf", buf_expr),
                ("len", jsast::member(b_id, rcgjs_object::ptr::LEN)),
            ])
        } else {
            let layout = vec_ty_opt.map_or_else(
                || raw_vec_layout(self.cx.table, self.cx.interns, str_ty),
                |vt| raw_vec_layout(self.cx.table, self.cx.interns, vt),
            );
            let len_expr = jsast::member(b_id.clone(), rcgjs_object::ptr::LEN);
            let buf_expr = if self.cx.bstr && !self.cx.heap.typed_heap_enabled {
                // RawVec debug `realloc` sets `active.length`, which requires a plain JS `Array`.
                jsast::method_call(
                    jsast::id("Array"),
                    "from",
                    vec![jsast::member(b_id, rcgjs_object::ptr::BUF)],
                )
            } else {
                jsast::member(b_id, rcgjs_object::ptr::BUF)
            };
            let non_empty_ptr = if self.cx.heap.typed_heap_enabled {
                rcgjs_object::ptr::slot(buf_expr, jsast::num(0))
            } else {
                jsast::rt_call(
                    "_register",
                    vec![buf_expr, len_expr.clone(), jsast::boolean(false)],
                )
            };
            let ptr_expr = jsast::cond(
                jsast::binary(BinOp::StrictEq, len_expr.clone(), jsast::num(0)),
                jsast::num(1),
                non_empty_ptr,
            );
            layout.build_object(ptr_expr, len_expr.clone(), len_expr)
        };
        jsast::call(
            jsast::arrow(vec![b_name], wrap_string(vec_expr)),
            vec![bytes_call],
        )
    }

    fn string_rust_to_js(&mut self, expr: Expr, str_ty: TypeId) -> Expr {
        if self.cx.heap.native_string_enabled {
            return jsast::rt_call("bstr_out", vec![jsast::member(expr, "s")]);
        }

        let (vec_key, vec_ty_opt, _) = self.string_vec_field(str_ty);
        let vec_expr = jsast::member(expr, vec_key);
        let use_native_vec = self.cx.heap.native_vec_enabled
            && vec_ty_opt.is_none_or(|vt| {
                self.cx
                    .table
                    .get(self.cx.table.peeled(vt))
                    .is_none_or(|d| d.meta.allocator != AllocatorIdentity::Custom)
            });

        let decode = |buf: Expr, off: Expr, len: Expr| -> Expr {
            if self.cx.bstr {
                jsast::rt_call(
                    "bstr_out",
                    vec![jsast::rt_call("bstr_of", vec![buf, off, len])],
                )
            } else {
                jsast::rt_call("bytes_str", vec![buf, off, len])
            }
        };

        self.bind_once(vec_expr, "sv", |this, v| {
            if use_native_vec {
                let len = jsast::member(v.clone(), "len");
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, len.clone(), jsast::num(0)),
                    jsast::string(""),
                    decode(jsast::member(v, "buf"), jsast::num(0), len),
                )
            } else {
                let layout = vec_ty_opt.map_or_else(
                    || raw_vec_layout(this.cx.table, this.cx.interns, str_ty),
                    |vt| raw_vec_layout(this.cx.table, this.cx.interns, vt),
                );
                let len = layout.len_expr(v.clone());
                let ptr = layout.ptr_expr(v);
                let p_name = this.fresh("p");
                let p_id = jsast::id(p_name.clone());
                let decoded = jsast::call(
                    jsast::arrow(
                        vec![p_name],
                        decode(
                            jsast::member(p_id.clone(), rcgjs_object::ptr::BUF),
                            jsast::member(p_id, rcgjs_object::ptr::OFF),
                            len.clone(),
                        ),
                    ),
                    vec![ptr],
                );
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, len, jsast::num(0)),
                    jsast::string(""),
                    decoded,
                )
            }
        })
    }

    fn vec_js_to_rust(
        &mut self,
        expr: Expr,
        vec_ty: TypeId,
        elem_ty: TypeId,
        is_global: bool,
    ) -> Expr {
        let elem_desc = self.cx.table.get(elem_ty);
        let is_zst = elem_desc.is_some_and(|d| d.layout.zst);
        let elem_size = elem_desc.and_then(|d| d.layout.size).unwrap_or(1).max(1);
        let elem_align = elem_desc.and_then(|d| d.layout.align).unwrap_or(1).max(1);
        let elem_needs = !is_zst && self.needs_js_to_rust_value(elem_ty);
        let ta_kind = if is_zst {
            None
        } else {
            crate::analysis::heap::native_vec_ta_kind(self.cx.table, elem_ty)
        };
        let peeled_elem = self.cx.table.peeled(elem_ty);
        let tracked = !is_zst
            && ta_kind.is_none()
            && self.cx.heap.needs_box_tracking(self.cx.table, elem_ty)
            && self.cx.table.is_indirect(peeled_elem)
            && value::is_slot_pointee(self.cx.table, peeled_elem);

        let elem_info = NativeVecElem {
            elem_ty,
            is_zst,
            elem_needs,
            ta_kind,
            tracked,
        };
        if self.cx.heap.native_vec_enabled && is_global {
            return self.native_vec_js_to_rust(expr, elem_info);
        }

        let layout = raw_vec_layout(self.cx.table, self.cx.interns, vec_ty);
        let a_name = self.fresh("a");
        let n_name = self.fresh("n");
        let a_id = jsast::id(a_name.clone());
        let n_id = jsast::id(n_name.clone());
        let mut stmts = vec![jsast::const_(n_name, jsast::member(a_id.clone(), "length"))];
        if is_zst {
            stmts.push(jsast::ret(layout.build_object(
                jsast::num(elem_align as f64),
                jsast::num(0),
                n_id,
            )));
            return jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr]);
        }

        let p_name = self.fresh("p");
        let p_id = jsast::id(p_name.clone());
        stmts.push(jsast::let_(p_name, jsast::num(elem_align as f64)));

        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        let mut init_stmts = Vec::new();
        let buf_init = if elem_needs {
            let e_name = self.fresh("e");
            let converted = self.js_to_rust(jsast::id(e_name.clone()), elem_ty);
            let mapped =
                jsast::method_call(a_id, "map", vec![jsast::arrow(vec![e_name], converted)]);
            if self.cx.heap.typed_heap_enabled {
                if let Some(k) = ta_kind {
                    jsast::new(jsast::id(TA_CTORS[k as usize]), vec![mapped])
                } else {
                    mapped
                }
            } else {
                mapped
            }
        } else if self.cx.heap.typed_heap_enabled {
            if let Some(k) = ta_kind {
                jsast::new(jsast::id(TA_CTORS[k as usize]), vec![a_id])
            } else {
                jsast::method_call(a_id, "slice", Vec::new())
            }
        } else {
            jsast::method_call(jsast::id("Array"), "from", vec![a_id])
        };
        init_stmts.push(jsast::const_(b_name, buf_init));
        if tracked {
            init_stmts.push(jsast::expr_stmt(jsast::rt_call(
                "nv_box_track_arr",
                vec![b_id.clone()],
            )));
        }
        if self.cx.heap.typed_heap_enabled {
            init_stmts.push(jsast::assign_stmt(
                p_id.clone(),
                rcgjs_object::ptr::slot(b_id, jsast::num(0)),
            ));
        } else {
            let total_bytes = if elem_size == 1 {
                n_id.clone()
            } else {
                jsast::binary(BinOp::Mul, n_id.clone(), jsast::num(elem_size as f64))
            };
            init_stmts.push(jsast::assign_stmt(
                p_id.clone(),
                jsast::rt_call(
                    "_register",
                    vec![b_id.clone(), total_bytes, jsast::boolean(false)],
                ),
            ));
            let m_name = self.fresh("m");
            let m_id = jsast::id(m_name.clone());
            init_stmts.push(jsast::const_(
                m_name,
                jsast::method_call(
                    jsast::member(jsast::id("__rt"), "_blocks"),
                    "get",
                    vec![b_id],
                ),
            ));
            if elem_size != 1 {
                init_stmts.push(jsast::assign_stmt(
                    jsast::member(m_id.clone(), "es"),
                    jsast::num(elem_size as f64),
                ));
            }
            init_stmts.push(jsast::assign_stmt(
                jsast::member(m_id, "fresh"),
                jsast::boolean(false),
            ));
        }
        stmts.push(jsast::if_(
            jsast::binary(BinOp::Gt, n_id.clone(), jsast::num(0)),
            init_stmts,
        ));
        stmts.push(jsast::ret(layout.build_object(p_id, n_id.clone(), n_id)));
        jsast::call(jsast::arrow_block(vec![a_name], stmts), vec![expr])
    }

    fn native_vec_js_to_rust(&mut self, expr: Expr, info: NativeVecElem) -> Expr {
        self.bind_once(expr, "a", |this, a| {
            if info.is_zst {
                return jsast::object_of(vec![
                    ("buf", jsast::undefined()),
                    ("len", jsast::member(a, "length")),
                ]);
            }
            let len = jsast::member(a.clone(), "length");
            let mapped = if info.elem_needs {
                let e_name = this.fresh("e");
                let converted = this.js_to_rust(jsast::id(e_name.clone()), info.elem_ty);
                jsast::method_call(a, "map", vec![jsast::arrow(vec![e_name], converted)])
            } else if info.ta_kind.is_some() {
                a
            } else {
                jsast::method_call(a, "slice", Vec::new())
            };
            let mut buf = match info.ta_kind {
                Some(k) => jsast::new(jsast::id(TA_CTORS[k as usize]), vec![mapped]),
                None => mapped,
            };
            if info.tracked {
                buf = jsast::rt_call("nv_box_track_arr", vec![buf]);
            }
            jsast::object_of(vec![("buf", buf), ("len", len)])
        })
    }

    fn vec_rust_to_js(
        &mut self,
        expr: Expr,
        vec_ty: TypeId,
        elem_ty: TypeId,
        is_global: bool,
    ) -> Expr {
        let is_zst = self.cx.table.is_zst(elem_ty);
        let elem_needs = !is_zst && self.needs_rust_to_js_value(elem_ty);
        let native = self.cx.heap.native_vec_enabled && is_global;
        let ta_kind = if is_zst {
            None
        } else {
            crate::analysis::heap::native_vec_ta_kind(self.cx.table, elem_ty)
        };

        let v_name = self.fresh("v");
        let v_id = jsast::id(v_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        let (len_expr, ptr_expr) = if native {
            (jsast::member(v_id.clone(), "len"), None)
        } else {
            let layout = raw_vec_layout(self.cx.table, self.cx.interns, vec_ty);
            (
                layout.len_expr(v_id.clone()),
                Some(layout.ptr_expr(v_id.clone())),
            )
        };

        if is_zst {
            return jsast::call(
                jsast::arrow(vec![v_name], jsast::new(jsast::id("Array"), vec![len_expr])),
                vec![expr],
            );
        }

        let mut stmts = vec![
            jsast::const_(n_name, len_expr),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(jsast::array(Vec::new()))],
            ),
        ];

        let (buf_expr, off_expr) = if let Some(ptr) = ptr_expr {
            let p_name = self.fresh("p");
            let p_id = jsast::id(p_name.clone());
            stmts.push(jsast::const_(p_name, ptr));
            (
                jsast::member(p_id.clone(), rcgjs_object::ptr::BUF),
                Some(jsast::member(p_id, rcgjs_object::ptr::OFF)),
            )
        } else {
            (jsast::member(v_id, "buf"), None)
        };

        if !elem_needs {
            let sliced =
                self.slice_identity_array(buf_expr, off_expr, n_id, native && ta_kind.is_some());
            stmts.push(jsast::ret(sliced));
            return jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr]);
        }

        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        stmts.push(jsast::const_(b_name, buf_expr));
        let off_id = off_expr.map(|off| {
            let o_name = self.fresh("off");
            stmts.push(jsast::const_(o_name.clone(), off));
            jsast::id(o_name)
        });
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::const_(
            out_name,
            jsast::new(jsast::id("Array"), vec![n_id.clone()]),
        ));
        stmts.push(jsast::let_(i_name, jsast::num(0)));
        let idx_expr = match off_id {
            Some(off) => jsast::binary(BinOp::Add, off, i_id.clone()),
            None => i_id.clone(),
        };
        let converted = self.rust_to_js(jsast::index(b_id, idx_expr), elem_ty);
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id.clone(), n_id),
            vec![
                jsast::assign_stmt(jsast::index(out_id.clone(), i_id.clone()), converted),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    i_id,
                    jsast::num(1),
                )),
            ],
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    fn slice_identity_array(
        &mut self,
        buf_expr: Expr,
        off_expr: Option<Expr>,
        len_expr: Expr,
        known_typed_array: bool,
    ) -> Expr {
        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        let start = off_expr.clone().unwrap_or_else(|| jsast::num(0));
        let end = match off_expr {
            Some(off) => jsast::binary(BinOp::Add, off, len_expr),
            None => len_expr,
        };
        let body = if known_typed_array {
            jsast::method_call(
                jsast::id("Array"),
                "from",
                vec![jsast::method_call(b_id, "subarray", vec![start, end])],
            )
        } else {
            let is_view =
                jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![b_id.clone()]);
            let from_view = jsast::method_call(
                jsast::id("Array"),
                "from",
                vec![jsast::method_call(
                    b_id.clone(),
                    "subarray",
                    vec![start.clone(), end.clone()],
                )],
            );
            let from_arr = jsast::method_call(b_id, "slice", vec![start, end]);
            jsast::cond(is_view, from_view, from_arr)
        };
        jsast::call(jsast::arrow(vec![b_name], body), vec![buf_expr])
    }

    fn map_entries_js_to_rust(&mut self, expr: Expr, info: &MapEntriesInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        let key_is_bstr_str = self.cx.converts_str_refs()
            && !self.convert_str_refs
            && is_str_ref_ty(self.cx.table, info.key_ty);
        let entries_expr = self.bind_once(expr, "m", |_, v| {
            let is_map = jsast::method_call(
                jsast::member(jsast::id("Map"), "prototype"),
                "isPrototypeOf",
                vec![v.clone()],
            );
            let from_map = jsast::method_call(
                jsast::id("Array"),
                "from",
                vec![jsast::method_call(v.clone(), "entries", Vec::new())],
            );
            let is_nullish = jsast::binary(BinOp::Eq, v.clone(), jsast::null());
            let fallback = if string_key {
                let safe_obj = jsast::cond(is_nullish, jsast::object(Vec::new()), v);
                jsast::method_call(jsast::id("Object"), "entries", vec![safe_obj])
            } else {
                let safe_iter = jsast::cond(is_nullish, jsast::array(Vec::new()), v);
                jsast::method_call(jsast::id("Array"), "from", vec![safe_iter])
            };
            jsast::cond(is_map, from_map, fallback)
        });
        let entries_expr = if key_is_bstr_str {
            let p_name = self.fresh("p");
            let p_id = jsast::id(p_name.clone());
            let k_conv = self
                .cx
                .str_ref_in(jsast::index(p_id.clone(), jsast::num(0)));
            let pair = jsast::array(vec![k_conv, jsast::index(p_id, jsast::num(1))]);
            jsast::method_call(entries_expr, "map", vec![jsast::arrow(vec![p_name], pair)])
        } else {
            entries_expr
        };
        self.vec_js_to_rust(entries_expr, info.vec_ty, info.pair_ty, info.is_global)
    }

    /// Stores `out[key] = val` on a plain JS object while using `Object.defineProperty` for
    /// `"__proto__"` so primitive values are not silently dropped and object values cannot
    /// mutate `out`'s prototype chain.
    fn store_string_map_prop(&mut self, out_id: Expr, js_key: Expr, js_val: Expr) -> Vec<Stmt> {
        let k_name = self.fresh("k");
        let k_id = jsast::id(k_name.clone());
        let v_name = self.fresh("v");
        let v_id = jsast::id(v_name.clone());
        let is_proto = jsast::binary(BinOp::StrictEq, k_id.clone(), jsast::string("__proto__"));
        let define_proto = jsast::expr_stmt(jsast::method_call(
            jsast::id("Object"),
            "defineProperty",
            vec![
                out_id.clone(),
                k_id.clone(),
                jsast::object_of(vec![
                    ("value", v_id.clone()),
                    ("writable", jsast::boolean(true)),
                    ("enumerable", jsast::boolean(true)),
                    ("configurable", jsast::boolean(true)),
                ]),
            ],
        ));
        let normal_assign = jsast::assign_stmt(jsast::index(out_id, k_id), v_id);
        vec![
            jsast::const_(k_name, js_key),
            jsast::const_(v_name, js_val),
            jsast::if_else(is_proto, vec![define_proto], vec![normal_assign]),
        ]
    }

    fn map_entries_rust_to_js(&mut self, expr: Expr, info: &MapEntriesInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        let key_is_bstr_str =
            self.cx.converts_str_refs() && is_str_ref_ty(self.cx.table, info.key_ty);
        let key_is_zst = self.cx.table.is_zst(info.key_ty);
        let val_is_zst = self.cx.table.is_zst(info.val_ty);
        let pair_is_zst = self.cx.table.is_zst(info.pair_ty);
        let pair_transparent = self
            .cx
            .table
            .get(info.pair_ty)
            .and_then(|d| d.js.transparent)
            .is_some();
        let native = self.cx.heap.native_vec_enabled && info.is_global;

        let v_name = self.fresh("me");
        let v_id = jsast::id(v_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        let init_out = if string_key {
            jsast::object(Vec::new())
        } else {
            jsast::new(jsast::id("Map"), Vec::new())
        };
        let (len_expr, ptr_expr) = if native {
            (jsast::member(v_id.clone(), "len"), None)
        } else {
            let layout = raw_vec_layout(self.cx.table, self.cx.interns, info.vec_ty);
            (
                layout.len_expr(v_id.clone()),
                Some(layout.ptr_expr(v_id.clone())),
            )
        };

        let mut stmts = vec![
            jsast::const_(out_name, init_out),
            jsast::const_(n_name, len_expr),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(out_id.clone())],
            ),
        ];

        if pair_is_zst {
            stmts.push(jsast::expr_stmt(jsast::method_call(
                out_id.clone(),
                "set",
                vec![jsast::undefined(), jsast::undefined()],
            )));
            stmts.push(jsast::ret(out_id));
            return jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr]);
        }

        let (buf_expr, off_expr) = if let Some(ptr) = ptr_expr {
            let p_name = self.fresh("p");
            let p_id = jsast::id(p_name.clone());
            stmts.push(jsast::const_(p_name, ptr));
            (
                jsast::member(p_id.clone(), rcgjs_object::ptr::BUF),
                Some(jsast::member(p_id, rcgjs_object::ptr::OFF)),
            )
        } else {
            (jsast::member(v_id, "buf"), None)
        };

        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        stmts.push(jsast::const_(b_name, buf_expr));
        let off_id = off_expr.map(|off| {
            let o_name = self.fresh("off");
            stmts.push(jsast::const_(o_name.clone(), off));
            jsast::id(o_name)
        });
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::let_(i_name, jsast::num(0)));

        let idx_expr = match off_id {
            Some(off) => jsast::binary(BinOp::Add, off, i_id.clone()),
            None => i_id.clone(),
        };
        let entry_name = self.fresh("e");
        let entry_id = jsast::id(entry_name.clone());
        let mut loop_body = vec![jsast::const_(entry_name, jsast::index(b_id, idx_expr))];

        let raw_key = if key_is_zst {
            jsast::undefined()
        } else if pair_transparent && val_is_zst {
            entry_id.clone()
        } else {
            jsast::index(entry_id.clone(), jsast::num(0))
        };
        let raw_val = if val_is_zst {
            jsast::undefined()
        } else if pair_transparent && key_is_zst {
            entry_id
        } else {
            jsast::index(entry_id, jsast::num(1))
        };
        let js_key = if key_is_zst {
            jsast::undefined()
        } else if key_is_bstr_str {
            self.cx.str_ref_out(raw_key)
        } else {
            self.rust_to_js(raw_key, info.key_ty)
        };
        let js_val = if val_is_zst {
            jsast::undefined()
        } else {
            self.rust_to_js(raw_val, info.val_ty)
        };
        if string_key {
            loop_body.extend(self.store_string_map_prop(out_id.clone(), js_key, js_val));
        } else {
            loop_body.push(jsast::expr_stmt(jsast::method_call(
                out_id.clone(),
                "set",
                vec![js_key, js_val],
            )));
        }
        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        )));
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id, n_id),
            loop_body,
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    fn set_entries_js_to_rust(&mut self, expr: Expr, info: &SetEntriesInfo) -> Expr {
        let elem_is_bstr_str = self.cx.converts_str_refs()
            && !self.convert_str_refs
            && is_str_ref_ty(self.cx.table, info.elem_ty);
        let items_expr = self.bind_once(expr, "s", |_, v| {
            let is_nullish = jsast::binary(BinOp::Eq, v.clone(), jsast::null());
            jsast::cond(
                is_nullish,
                jsast::array(Vec::new()),
                jsast::method_call(jsast::id("Array"), "from", vec![v]),
            )
        });
        let items_expr = if elem_is_bstr_str {
            let e_name = self.fresh("e");
            let e_id = jsast::id(e_name.clone());
            jsast::method_call(
                items_expr,
                "map",
                vec![jsast::arrow(vec![e_name], self.cx.str_ref_in(e_id))],
            )
        } else {
            items_expr
        };
        self.vec_js_to_rust(items_expr, info.vec_ty, info.elem_ty, info.is_global)
    }

    fn set_entries_rust_to_js(&mut self, expr: Expr, info: &SetEntriesInfo) -> Expr {
        let elem_is_bstr_str =
            self.cx.converts_str_refs() && is_str_ref_ty(self.cx.table, info.elem_ty);
        let elem_is_zst = self.cx.table.is_zst(info.elem_ty);
        let native = self.cx.heap.native_vec_enabled && info.is_global;

        let v_name = self.fresh("se");
        let v_id = jsast::id(v_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        let (len_expr, ptr_expr) = if native {
            (jsast::member(v_id.clone(), "len"), None)
        } else {
            let layout = raw_vec_layout(self.cx.table, self.cx.interns, info.vec_ty);
            (
                layout.len_expr(v_id.clone()),
                Some(layout.ptr_expr(v_id.clone())),
            )
        };

        let mut stmts = vec![
            jsast::const_(out_name, jsast::new(jsast::id("Set"), Vec::new())),
            jsast::const_(n_name, len_expr),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(out_id.clone())],
            ),
        ];

        if elem_is_zst {
            stmts.push(jsast::expr_stmt(jsast::method_call(
                out_id.clone(),
                "add",
                vec![jsast::undefined()],
            )));
            stmts.push(jsast::ret(out_id));
            return jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr]);
        }

        let (buf_expr, off_expr) = if let Some(ptr) = ptr_expr {
            let p_name = self.fresh("p");
            let p_id = jsast::id(p_name.clone());
            stmts.push(jsast::const_(p_name, ptr));
            (
                jsast::member(p_id.clone(), rcgjs_object::ptr::BUF),
                Some(jsast::member(p_id, rcgjs_object::ptr::OFF)),
            )
        } else {
            (jsast::member(v_id, "buf"), None)
        };

        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        stmts.push(jsast::const_(b_name, buf_expr));
        let off_id = off_expr.map(|off| {
            let o_name = self.fresh("off");
            stmts.push(jsast::const_(o_name.clone(), off));
            jsast::id(o_name)
        });
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::let_(i_name, jsast::num(0)));

        let idx_expr = match off_id {
            Some(off) => jsast::binary(BinOp::Add, off, i_id.clone()),
            None => i_id.clone(),
        };
        let raw_elem = jsast::index(b_id, idx_expr);
        let js_elem = if elem_is_bstr_str {
            self.cx.str_ref_out(raw_elem)
        } else {
            self.rust_to_js(raw_elem, info.elem_ty)
        };
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id.clone(), n_id),
            vec![
                jsast::expr_stmt(jsast::method_call(out_id.clone(), "add", vec![js_elem])),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    i_id,
                    jsast::num(1),
                )),
            ],
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![v_name], stmts), vec![expr])
    }

    fn std_hashmap_rust_to_js(&mut self, expr: Expr, info: &StdHashMapInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        let key_is_bstr_str =
            self.cx.converts_str_refs() && is_str_ref_ty(self.cx.table, info.key_ty);
        let native = self.cx.heap.native_vec_enabled && info.slots_is_global;

        let m_name = self.fresh("hm");
        let m_id = jsast::id(m_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let v_name = self.fresh("sv");
        let v_id = jsast::id(v_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        let init_out = if string_key {
            jsast::object(Vec::new())
        } else {
            jsast::new(jsast::id("Map"), Vec::new())
        };
        let slots_expr = value::field_expr(self.cx.interns, m_id, info.slots_field_key);
        let (len_expr, ptr_expr) = if native {
            (jsast::member(v_id.clone(), "len"), None)
        } else {
            let layout = raw_vec_layout(self.cx.table, self.cx.interns, info.slots_vec_ty);
            (
                layout.len_expr(v_id.clone()),
                Some(layout.ptr_expr(v_id.clone())),
            )
        };

        let mut stmts = vec![
            jsast::const_(out_name, init_out),
            jsast::const_(v_name, slots_expr),
            jsast::const_(n_name, len_expr),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(out_id.clone())],
            ),
        ];

        let (buf_expr, off_expr) = if let Some(ptr) = ptr_expr {
            let p_name = self.fresh("p");
            let p_id = jsast::id(p_name.clone());
            stmts.push(jsast::const_(p_name, ptr));
            (
                jsast::member(p_id.clone(), rcgjs_object::ptr::BUF),
                Some(jsast::member(p_id, rcgjs_object::ptr::OFF)),
            )
        } else {
            (jsast::member(v_id, "buf"), None)
        };

        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        stmts.push(jsast::const_(b_name, buf_expr));
        let off_id = off_expr.map(|off| {
            let o_name = self.fresh("off");
            stmts.push(jsast::const_(o_name.clone(), off));
            jsast::id(o_name)
        });
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::let_(i_name, jsast::num(0)));

        let idx_expr = match off_id {
            Some(off) => jsast::binary(BinOp::Add, off, i_id.clone()),
            None => i_id.clone(),
        };
        let s_name = self.fresh("sl");
        let s_id = jsast::id(s_name.clone());
        let mut loop_body = vec![jsast::const_(s_name, jsast::index(b_id, idx_expr))];

        if let Some(is_occupied) = self.enum_variant_test(
            info.slot_ty,
            info.slot_repr,
            info.occupied_idx,
            s_id.clone(),
        ) {
            let raw_key = self.extract_variant_field(
                info.slot_repr,
                info.occupied_idx,
                info.key_field_key,
                info.key_ty,
                s_id.clone(),
            );
            let raw_val = self.extract_variant_field(
                info.slot_repr,
                info.occupied_idx,
                info.val_field_key,
                info.val_ty,
                s_id,
            );
            let js_key = if key_is_bstr_str {
                self.cx.str_ref_out(raw_key)
            } else {
                self.rust_to_js(raw_key, info.key_ty)
            };
            let js_val = if self.cx.table.is_zst(info.val_ty) {
                jsast::undefined()
            } else {
                self.rust_to_js(raw_val, info.val_ty)
            };
            let store_stmts = if string_key {
                self.store_string_map_prop(out_id.clone(), js_key, js_val)
            } else {
                vec![jsast::expr_stmt(jsast::method_call(
                    out_id.clone(),
                    "set",
                    vec![js_key, js_val],
                ))]
            };
            loop_body.push(jsast::if_(is_occupied, store_stmts));
        }

        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        )));
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id, n_id),
            loop_body,
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![m_name], stmts), vec![expr])
    }

    fn std_hashset_rust_to_js(&mut self, expr: Expr, info: &StdHashSetInfo) -> Expr {
        let map = &info.map;
        let key_is_zst = self.cx.table.is_zst(map.key_ty);
        let key_is_bstr_str =
            self.cx.converts_str_refs() && is_str_ref_ty(self.cx.table, map.key_ty);
        let native = self.cx.heap.native_vec_enabled && map.slots_is_global;

        let hs_name = self.fresh("hs");
        let hs_id = jsast::id(hs_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let v_name = self.fresh("sv");
        let v_id = jsast::id(v_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        let map_expr = value::field_expr(self.cx.interns, hs_id, info.map_field_key);
        let slots_expr = value::field_expr(self.cx.interns, map_expr, map.slots_field_key);
        let (len_expr, ptr_expr) = if native {
            (jsast::member(v_id.clone(), "len"), None)
        } else {
            let layout = raw_vec_layout(self.cx.table, self.cx.interns, map.slots_vec_ty);
            (
                layout.len_expr(v_id.clone()),
                Some(layout.ptr_expr(v_id.clone())),
            )
        };

        let mut stmts = vec![
            jsast::const_(out_name, jsast::new(jsast::id("Set"), Vec::new())),
            jsast::const_(v_name, slots_expr),
            jsast::const_(n_name, len_expr),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(out_id.clone())],
            ),
        ];

        let (buf_expr, off_expr) = if let Some(ptr) = ptr_expr {
            let p_name = self.fresh("p");
            let p_id = jsast::id(p_name.clone());
            stmts.push(jsast::const_(p_name, ptr));
            (
                jsast::member(p_id.clone(), rcgjs_object::ptr::BUF),
                Some(jsast::member(p_id, rcgjs_object::ptr::OFF)),
            )
        } else {
            (jsast::member(v_id, "buf"), None)
        };

        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        stmts.push(jsast::const_(b_name, buf_expr));
        let off_id = off_expr.map(|off| {
            let o_name = self.fresh("off");
            stmts.push(jsast::const_(o_name.clone(), off));
            jsast::id(o_name)
        });
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::let_(i_name, jsast::num(0)));

        let idx_expr = match off_id {
            Some(off) => jsast::binary(BinOp::Add, off, i_id.clone()),
            None => i_id.clone(),
        };
        let s_name = self.fresh("sl");
        let s_id = jsast::id(s_name.clone());
        let mut loop_body = vec![jsast::const_(s_name, jsast::index(b_id, idx_expr))];

        if let Some(is_occupied) =
            self.enum_variant_test(map.slot_ty, map.slot_repr, map.occupied_idx, s_id.clone())
        {
            let raw_key = self.extract_variant_field(
                map.slot_repr,
                map.occupied_idx,
                map.key_field_key,
                map.key_ty,
                s_id,
            );
            let js_key = if key_is_zst {
                jsast::undefined()
            } else if key_is_bstr_str {
                self.cx.str_ref_out(raw_key)
            } else {
                self.rust_to_js(raw_key, map.key_ty)
            };
            loop_body.push(jsast::if_(
                is_occupied,
                vec![jsast::expr_stmt(jsast::method_call(
                    out_id.clone(),
                    "add",
                    vec![js_key],
                ))],
            ));
        }

        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        )));
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id, n_id),
            loop_body,
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![hs_name], stmts), vec![expr])
    }

    fn mires_js_hashmap_rust_to_js(&mut self, expr: Expr, info: &MiresJsHashMapInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.key_ty);
        let val_is_zst = self.cx.table.is_zst(info.val_ty);
        let opt_info = find_map_entry_option(self.cx.table, self.cx.interns, info.val_ty);

        let m_name = self.fresh("hm");
        let m_id = jsast::id(m_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let es_name = self.fresh("es");
        let es_id = jsast::id(es_name.clone());
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        let p_name = self.fresh("p");
        let p_id = jsast::id(p_name.clone());

        let init_out = if string_key {
            jsast::object(Vec::new())
        } else {
            jsast::new(jsast::id("Map"), Vec::new())
        };
        let mut stmts = vec![
            jsast::const_(out_name, init_out),
            jsast::const_(
                es_name,
                jsast::method_call(
                    jsast::id("Array"),
                    "from",
                    vec![jsast::method_call(m_id, "entries", Vec::new())],
                ),
            ),
            jsast::let_(i_name, jsast::num(0)),
        ];

        let raw_key = jsast::index(p_id.clone(), jsast::num(0));
        let js_key = if string_key && self.cx.bstr {
            jsast::rt_call("bstr_out", vec![raw_key])
        } else {
            raw_key
        };

        let raw_entry = jsast::index(p_id, jsast::num(1));
        let mut loop_body = vec![jsast::const_(
            p_name,
            jsast::index(es_id.clone(), i_id.clone()),
        )];

        let opt_name = self.fresh("ev");
        let opt_id = jsast::id(opt_name.clone());
        loop_body.push(jsast::const_(opt_name, jsast::member(raw_entry, "value")));

        let store_stmts = |this: &mut Self, raw_val: Expr| -> Vec<Stmt> {
            let js_val = if val_is_zst {
                jsast::undefined()
            } else {
                this.rust_to_js(raw_val, info.val_ty)
            };
            if string_key {
                this.store_string_map_prop(out_id.clone(), js_key.clone(), js_val)
            } else {
                vec![jsast::expr_stmt(jsast::method_call(
                    out_id.clone(),
                    "set",
                    vec![js_key.clone(), js_val],
                ))]
            }
        };

        if let Some(opt) = opt_info {
            if let Some(is_none) =
                self.enum_variant_test(opt.ty, opt.repr, opt.none_idx, opt_id.clone())
            {
                let payload = self.extract_variant_field(
                    opt.repr,
                    opt.some_idx,
                    opt.some_field_key,
                    opt.inner_ty,
                    opt_id,
                );
                let body_stmts = store_stmts(self, payload);
                loop_body.push(jsast::if_(jsast::not(is_none), body_stmts));
            } else {
                let body_stmts = store_stmts(self, opt_id);
                loop_body.extend(body_stmts);
            }
        } else {
            let (is_none, unwrapped) = self.dynamic_map_entry_unwrap(opt_id, info.val_ty);
            let body_stmts = store_stmts(self, unwrapped);
            loop_body.push(jsast::if_(jsast::not(is_none), body_stmts));
        }

        loop_body.push(jsast::expr_stmt(jsast::compound_assign(
            jsast::CompoundOp::Add,
            i_id.clone(),
            jsast::num(1),
        )));
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id, jsast::member(es_id, "length")),
            loop_body,
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![m_name], stmts), vec![expr])
    }

    fn mires_js_hashset_rust_to_js(&mut self, expr: Expr, info: &MiresJsHashSetInfo) -> Expr {
        let string_key = is_string_key_ty(self.cx.table, info.elem_ty);
        if string_key && self.cx.bstr {
            let hs_name = self.fresh("hs");
            let hs_id = jsast::id(hs_name.clone());
            let out_name = self.fresh("out");
            let out_id = jsast::id(out_name.clone());
            let ks_name = self.fresh("ks");
            let ks_id = jsast::id(ks_name.clone());
            let i_name = self.fresh("i");
            let i_id = jsast::id(i_name.clone());
            let stmts = vec![
                jsast::const_(out_name, jsast::new(jsast::id("Set"), Vec::new())),
                jsast::const_(
                    ks_name,
                    jsast::method_call(
                        jsast::id("Array"),
                        "from",
                        vec![jsast::method_call(hs_id, "keys", Vec::new())],
                    ),
                ),
                jsast::let_(i_name, jsast::num(0)),
                jsast::while_(
                    jsast::binary(
                        BinOp::Lt,
                        i_id.clone(),
                        jsast::member(ks_id.clone(), "length"),
                    ),
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            out_id.clone(),
                            "add",
                            vec![jsast::rt_call(
                                "bstr_out",
                                vec![jsast::index(ks_id, i_id.clone())],
                            )],
                        )),
                        jsast::expr_stmt(jsast::compound_assign(
                            jsast::CompoundOp::Add,
                            i_id,
                            jsast::num(1),
                        )),
                    ],
                ),
                jsast::ret(out_id),
            ];
            return jsast::call(jsast::arrow_block(vec![hs_name], stmts), vec![expr]);
        }
        jsast::new(
            jsast::id("Set"),
            vec![jsast::method_call(expr, "keys", Vec::new())],
        )
    }

    fn dynamic_map_entry_unwrap(&self, opt_id: Expr, val_ty: TypeId) -> (Expr, Expr) {
        let val_is_zst = self.cx.table.is_zst(val_ty);
        let peeled_val = self.cx.table.peeled(val_ty);
        let val_is_tagged = matches!(
            self.cx.table.enum_repr(peeled_val),
            Some(
                EnumRepr::Tag { fieldless: false }
                    | EnumRepr::IntTag { fieldless: false }
                    | EnumRepr::State
            )
        );
        let is_obj = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, opt_id.clone()),
                jsast::string("object"),
            ),
            jsast::binary(BinOp::StrictNe, opt_id.clone(), jsast::null()),
        );
        let mut is_none = if val_is_zst {
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::StrictEq, opt_id.clone(), jsast::string("None")),
                jsast::binary(BinOp::StrictEq, opt_id.clone(), jsast::num(0)),
            )
        } else {
            jsast::binary(BinOp::StrictEq, opt_id.clone(), jsast::null())
        };
        if let Some(sn) = value::sentinel_none_expr(self.cx.table) {
            is_none = jsast::binary(
                BinOp::Or,
                is_none,
                jsast::binary(BinOp::StrictEq, opt_id.clone(), sn),
            );
        }
        if !val_is_tagged {
            let tag_is_none = jsast::binary(
                BinOp::And,
                is_obj.clone(),
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(opt_id.clone(), value::TAG),
                        jsast::string("None"),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(opt_id.clone(), value::TAG),
                        jsast::num(0),
                    ),
                ),
            );
            is_none = jsast::binary(BinOp::Or, is_none, tag_is_none);
        }
        let unwrapped = if val_is_tagged {
            let has_some_variant = self
                .cx
                .table
                .variants(peeled_val)
                .iter()
                .any(|v| self.cx.interns.str(v.name) == Some("Some"));
            if has_some_variant {
                opt_id
            } else {
                let tag_is_some = jsast::binary(
                    BinOp::And,
                    is_obj,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(opt_id.clone(), value::TAG),
                        jsast::string("Some"),
                    ),
                );
                jsast::cond(tag_is_some, jsast::member(opt_id.clone(), "_0"), opt_id)
            }
        } else {
            let tag_is_some = jsast::binary(
                BinOp::And,
                is_obj,
                jsast::binary(
                    BinOp::Or,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(opt_id.clone(), value::TAG),
                        jsast::string("Some"),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(opt_id.clone(), value::TAG),
                        jsast::num(1),
                    ),
                ),
            );
            jsast::cond(tag_is_some, jsast::member(opt_id.clone(), "_0"), opt_id)
        };
        (is_none, unwrapped)
    }

    fn slice_js_to_rust(&mut self, expr: Expr, elem_ty: TypeId) -> Expr {
        let is_zst = self.cx.table.is_zst(elem_ty);
        let elem_needs = !is_zst && self.needs_js_to_rust_value(elem_ty);
        self.bind_once(expr, "a", |this, a| {
            let len = jsast::member(a.clone(), "length");
            let buf = if is_zst {
                jsast::undefined()
            } else if elem_needs {
                let e_name = this.fresh("e");
                let converted = this.js_to_rust(jsast::id(e_name.clone()), elem_ty);
                jsast::method_call(a, "map", vec![jsast::arrow(vec![e_name], converted)])
            } else {
                a
            };
            rcgjs_object::ptr::fat_slice(buf, jsast::num(0), len)
        })
    }

    fn slice_rust_to_js(&mut self, expr: Expr, elem_ty: TypeId) -> Expr {
        let is_zst = self.cx.table.is_zst(elem_ty);
        let elem_needs = !is_zst && self.needs_rust_to_js_value(elem_ty);
        let s_name = self.fresh("sl");
        let s_id = jsast::id(s_name.clone());
        let n_name = self.fresh("n");
        let n_id = jsast::id(n_name.clone());

        if is_zst {
            return jsast::call(
                jsast::arrow(
                    vec![s_name],
                    jsast::new(
                        jsast::id("Array"),
                        vec![jsast::member(s_id, rcgjs_object::ptr::LEN)],
                    ),
                ),
                vec![expr],
            );
        }

        let mut stmts = vec![
            jsast::const_(n_name, jsast::member(s_id.clone(), rcgjs_object::ptr::LEN)),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, n_id.clone(), jsast::num(0)),
                vec![jsast::ret(jsast::array(Vec::new()))],
            ),
        ];

        if !elem_needs {
            let sliced = self.slice_identity_array(
                jsast::member(s_id.clone(), rcgjs_object::ptr::BUF),
                Some(jsast::member(s_id, rcgjs_object::ptr::OFF)),
                n_id,
                false,
            );
            stmts.push(jsast::ret(sliced));
            return jsast::call(jsast::arrow_block(vec![s_name], stmts), vec![expr]);
        }

        let b_name = self.fresh("b");
        let b_id = jsast::id(b_name.clone());
        let off_name = self.fresh("off");
        let off_id = jsast::id(off_name.clone());
        let out_name = self.fresh("out");
        let out_id = jsast::id(out_name.clone());
        let i_name = self.fresh("i");
        let i_id = jsast::id(i_name.clone());
        stmts.push(jsast::const_(
            b_name,
            jsast::member(s_id.clone(), rcgjs_object::ptr::BUF),
        ));
        stmts.push(jsast::const_(
            off_name,
            jsast::member(s_id, rcgjs_object::ptr::OFF),
        ));
        stmts.push(jsast::const_(
            out_name,
            jsast::new(jsast::id("Array"), vec![n_id.clone()]),
        ));
        stmts.push(jsast::let_(i_name, jsast::num(0)));
        let converted = self.rust_to_js(
            jsast::index(b_id, jsast::binary(BinOp::Add, off_id, i_id.clone())),
            elem_ty,
        );
        stmts.push(jsast::while_(
            jsast::binary(BinOp::Lt, i_id.clone(), n_id),
            vec![
                jsast::assign_stmt(jsast::index(out_id.clone(), i_id.clone()), converted),
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    i_id,
                    jsast::num(1),
                )),
            ],
        ));
        stmts.push(jsast::ret(out_id));
        jsast::call(jsast::arrow_block(vec![s_name], stmts), vec![expr])
    }

    fn struct_js_to_rust(&mut self, expr: Expr, fields: &[FieldDescriptor]) -> Expr {
        let in_name = self.fresh("in");
        let in_id = jsast::id(in_name.clone());
        let v_name = self.fresh("st");
        let v_id = jsast::id(v_name.clone());
        let mut entries = Vec::with_capacity(fields.len());
        for field in fields {
            let Some(key) = field_key_str(self.cx.interns, field.key) else {
                continue;
            };
            let val = if self.cx.table.is_zst(field.ty) {
                jsast::undefined()
            } else {
                let raw = jsast::member(v_id.clone(), key.clone());
                self.js_to_rust(raw, field.ty)
            };
            entries.push((key, val));
        }
        // Default `null`/`undefined` options objects to `{}` so omitted optional properties become
        // `None` rather than throwing a `TypeError` on property read.
        let safe_obj = jsast::cond(
            jsast::binary(BinOp::Eq, in_id.clone(), jsast::null()),
            jsast::object(Vec::new()),
            in_id,
        );
        jsast::call(
            jsast::arrow_block(
                vec![in_name],
                vec![
                    jsast::const_(v_name, safe_obj),
                    jsast::ret(jsast::object(entries)),
                ],
            ),
            vec![expr],
        )
    }

    fn struct_rust_to_js(&mut self, expr: Expr, fields: &[FieldDescriptor]) -> Expr {
        self.bind_once(expr, "st", |this, v| {
            let mut entries = Vec::with_capacity(fields.len());
            for field in fields {
                let Some(key) = field_key_str(this.cx.interns, field.key) else {
                    continue;
                };
                let val = if this.cx.table.is_zst(field.ty) {
                    jsast::undefined()
                } else {
                    let raw = jsast::member(v.clone(), key.clone());
                    this.rust_to_js(raw, field.ty)
                };
                entries.push((key, val));
            }
            jsast::object(entries)
        })
    }

    fn tuple_convert(&mut self, expr: Expr, elems: &[TypeId], dir: Dir) -> Expr {
        self.bind_once(expr, "tup", |this, v| {
            let items = elems
                .iter()
                .enumerate()
                .map(|(i, &elem_ty)| {
                    if this.cx.table.is_zst(elem_ty) {
                        jsast::undefined()
                    } else {
                        let raw = jsast::index(v.clone(), jsast::num(i as f64));
                        this.convert(raw, elem_ty, dir)
                    }
                })
                .collect();
            jsast::array(items)
        })
    }

    fn array_convert(&mut self, expr: Expr, elem_ty: TypeId, dir: Dir) -> Expr {
        let e_name = self.fresh("e");
        let converted = self.convert(jsast::id(e_name.clone()), elem_ty, dir);
        jsast::method_call(expr, "map", vec![jsast::arrow(vec![e_name], converted)])
    }

    fn enum_convert(
        &mut self,
        expr: Expr,
        ty: TypeId,
        variants: &[VariantDescriptor],
        dir: Dir,
    ) -> Expr {
        let peeled = self.cx.table.peeled(ty);
        let Some(repr) = self.cx.table.enum_repr(peeled) else {
            return expr;
        };
        if let Some((_, some_variant, some_field)) = repr.niche_variants() {
            let Some(none_expr) = value::niche_none_expr(self.cx.table, repr) else {
                return expr;
            };
            let Some(payload_ty) = variants
                .get(some_variant as usize)
                .and_then(|v| v.fields.get(some_field as usize))
                .map(|f| f.ty)
            else {
                return expr;
            };
            return self.bind_once(expr, "en", |this, v| {
                let converted = this.convert(v.clone(), payload_ty, dir);
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, v, none_expr.clone()),
                    none_expr,
                    converted,
                )
            });
        }
        if !matches!(
            repr,
            EnumRepr::Tag { fieldless: false } | EnumRepr::IntTag { fieldless: false }
        ) {
            return expr;
        }
        let v_name = self.fresh("en");
        let v_id = jsast::id(v_name.clone());
        let mut cases = Vec::new();
        for (idx, variant) in variants.iter().enumerate() {
            let variant_needs = variant.fields.iter().any(|f| match dir {
                Dir::JsToRust => self.needs_js_to_rust_value(f.ty),
                Dir::RustToJs => self.needs_rust_to_js_value(f.ty),
            });
            if !variant_needs {
                continue;
            }
            let Some(tag) = value::variant_tag(self.cx.table, self.cx.interns, peeled, idx as u32)
            else {
                continue;
            };
            let mut entries = vec![(value::TAG.to_owned(), tag.clone())];
            for field in &variant.fields {
                let Some(key) = field_key_str(self.cx.interns, field.key) else {
                    continue;
                };
                let val = if self.cx.table.is_zst(field.ty) {
                    jsast::undefined()
                } else {
                    let raw = jsast::member(v_id.clone(), key.clone());
                    self.convert(raw, field.ty, dir)
                };
                entries.push((key, val));
            }
            cases.push(jsast::case(
                vec![tag],
                vec![jsast::ret(jsast::object(entries))],
            ));
        }
        if cases.is_empty() {
            return expr;
        }
        cases.push(jsast::default_case(vec![jsast::ret(v_id.clone())]));
        let sw = jsast::switch(value::tag_expr(repr, v_id), cases);
        jsast::call(jsast::arrow_block(vec![v_name], vec![sw]), vec![expr])
    }

    #[cfg(test)]
    fn rewrite_returns_value(&mut self, stmts: &mut [Stmt], ret_ty: TypeId) {
        for stmt in stmts.iter_mut() {
            match stmt {
                Stmt::Return(Some(expr)) => {
                    let taken = std::mem::replace(expr, Expr::Undefined);
                    *expr = self.rust_to_js(taken, ret_ty);
                }
                Stmt::Block(inner) | Stmt::LoopForever(_, inner) | Stmt::While(_, inner) => {
                    self.rewrite_returns_value(inner, ret_ty);
                }
                Stmt::If(_, then_body, else_body) => {
                    self.rewrite_returns_value(then_body, ret_ty);
                    if let Some(els) = else_body {
                        self.rewrite_returns_value(els, ret_ty);
                    }
                }
                Stmt::Switch(_, cases) => {
                    for case in cases {
                        self.rewrite_returns_value(&mut case.body, ret_ty);
                    }
                }
                Stmt::Labeled(_, inner) => {
                    self.rewrite_returns_value(std::slice::from_mut(inner.as_mut()), ret_ty);
                }
                Stmt::TryCatch { body, handler, .. } => {
                    self.rewrite_returns_value(body, ret_ty);
                    self.rewrite_returns_value(handler, ret_ty);
                }
                Stmt::FunctionDecl { .. } => {}
                _ => {}
            }
        }
    }

    #[cfg(test)]
    fn rewrite_returns_result(&mut self, stmts: &mut Vec<Stmt>, res: &ResultInfo) {
        let mut out = Vec::with_capacity(stmts.len());
        for stmt in std::mem::take(stmts) {
            match stmt {
                Stmt::Return(Some(expr)) => {
                    out.extend(self.result_return_stmts(expr, res));
                }
                Stmt::Block(mut inner) => {
                    self.rewrite_returns_result(&mut inner, res);
                    out.push(Stmt::Block(inner));
                }
                Stmt::LoopForever(label, mut inner) => {
                    self.rewrite_returns_result(&mut inner, res);
                    out.push(Stmt::LoopForever(label, inner));
                }
                Stmt::While(cond, mut inner) => {
                    self.rewrite_returns_result(&mut inner, res);
                    out.push(Stmt::While(cond, inner));
                }
                Stmt::If(cond, mut then_body, else_body) => {
                    self.rewrite_returns_result(&mut then_body, res);
                    let else_body = else_body.map(|mut els| {
                        self.rewrite_returns_result(&mut els, res);
                        els
                    });
                    out.push(Stmt::If(cond, then_body, else_body));
                }
                Stmt::Switch(disc, mut cases) => {
                    for case in &mut cases {
                        self.rewrite_returns_result(&mut case.body, res);
                    }
                    out.push(Stmt::Switch(disc, cases));
                }
                Stmt::Labeled(label, inner) => {
                    let mut single = vec![*inner];
                    self.rewrite_returns_result(&mut single, res);
                    let wrapped = if single.len() == 1 {
                        single.pop().expect("one statement")
                    } else {
                        Stmt::Block(single)
                    };
                    out.push(Stmt::Labeled(label, Box::new(wrapped)));
                }
                Stmt::TryCatch {
                    mut body,
                    binding,
                    mut handler,
                } => {
                    self.rewrite_returns_result(&mut body, res);
                    self.rewrite_returns_result(&mut handler, res);
                    out.push(Stmt::TryCatch {
                        body,
                        binding,
                        handler,
                    });
                }
                Stmt::FunctionDecl { .. } => out.push(stmt),
                other => out.push(other),
            }
        }
        *stmts = out;
    }

    fn result_return_stmts(&mut self, expr: Expr, res: &ResultInfo) -> Vec<Stmt> {
        let r_name = self.fresh("r");
        let r_id = jsast::id(r_name.clone());
        let Some(is_ok) = self.enum_variant_test(res.ty, res.repr, res.ok_idx, r_id.clone()) else {
            return vec![jsast::ret(expr)];
        };
        let ok_ret = if self.cx.table.is_zst(res.ok_ty) {
            jsast::ret_void()
        } else {
            let ok_val = self.extract_variant_field(
                res.repr,
                res.ok_idx,
                res.ok_field_key,
                res.ok_ty,
                r_id.clone(),
            );
            jsast::ret(self.rust_to_js(ok_val, res.ok_ty))
        };
        let err_val =
            self.extract_variant_field(res.repr, res.err_idx, res.err_field_key, res.err_ty, r_id);
        let err_js = self.rust_to_js(err_val, res.err_ty);
        let e_name = self.fresh("e");
        let e_id = jsast::id(e_name.clone());
        let thrown = build_throw_error_expr(e_id);
        vec![
            jsast::const_(r_name, expr),
            jsast::if_(is_ok, vec![ok_ret]),
            jsast::const_(e_name, err_js),
            jsast::throw(thrown),
        ]
    }
}

/// Converts a marshaled JavaScript error value `e` into a throwable `Error` instance:
/// - string -> `new Error(e)`
/// - `Error` instance -> `e` unchanged
/// - object with string `.message` -> `Object.assign(new Error(e.message), { cause: e })`
/// - anything else -> `Object.assign(new Error(String(e)), { cause: e })`
fn build_throw_error_expr(e: Expr) -> Expr {
    let is_string = jsast::binary(
        BinOp::StrictEq,
        jsast::unary(UnOp::TypeOf, e.clone()),
        jsast::string("string"),
    );
    let is_error = jsast::method_call(
        jsast::member(jsast::id("Error"), "prototype"),
        "isPrototypeOf",
        vec![e.clone()],
    );
    let has_message = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, e.clone()),
                jsast::string("object"),
            ),
            jsast::binary(BinOp::StrictNe, e.clone(), jsast::null()),
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::unary(UnOp::TypeOf, jsast::member(e.clone(), "message")),
            jsast::string("string"),
        ),
    );
    let msg = jsast::cond(
        has_message,
        jsast::member(e.clone(), "message"),
        jsast::call(jsast::id("String"), vec![e.clone()]),
    );
    let wrapped = jsast::method_call(
        jsast::id("Object"),
        "assign",
        vec![
            jsast::new(jsast::id("Error"), vec![msg]),
            jsast::object_of(vec![("cause", e.clone())]),
        ],
    );
    jsast::cond(
        is_string,
        jsast::new(jsast::id("Error"), vec![e.clone()]),
        jsast::cond(is_error, e, wrapped),
    )
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::process::Command;

    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::repr::Func;
    use rcgjs_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use rcgjs_object::jir::types::{
        AllocatorIdentity, BoundaryKind, EnumRepr, FieldDescriptor, FieldKey, IntFacts, IntRepr,
        JsFacts, LayoutFacts, NominalAbi, NominalForm, PinnedBoundary, PointerForm,
        RepresentationCandidate, TransparentField, TypeDescriptor, TypeId, TypeKind, TypeMeta,
        VariantDescriptor,
    };
    use rcgjs_object::jsast::{self, Stmt};

    use crate::analysis::heap::HeapPlan;

    use super::{
        build_js_export_wrapper, build_js_export_wrapper_with_pool, lower_export_out_body,
        needs_js_export_wrapper, needs_js_to_rust, needs_rust_to_js, wrap_js_export, BoundaryCx,
        MarshalPool,
    };

    struct TestTypes {
        interns: Interns,
        next_ty: u128,
        next_def: u64,
    }

    impl TestTypes {
        fn new() -> Self {
            Self {
                interns: Interns::new(),
                next_ty: 1,
                next_def: 1,
            }
        }

        fn id(&mut self) -> TypeId {
            let id = TypeId(self.next_ty);
            self.next_ty += 1;
            id
        }

        fn def(&mut self) -> DefinitionId {
            let def = DefinitionId {
                crate_id: 1,
                local_hash: self.next_def,
            };
            self.next_def += 1;
            def
        }

        fn insert(&mut self, desc: TypeDescriptor) -> TypeId {
            let id = desc.id;
            self.interns.intern_type(desc);
            id
        }

        fn unit(&mut self) -> TypeId {
            let id = self.id();
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts {
                    size: Some(0),
                    align: Some(1),
                    sized: true,
                    zst: true,
                    one_zst: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            })
        }

        fn bool_ty(&mut self) -> TypeId {
            let id = self.id();
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts {
                    size: Some(1),
                    align: Some(1),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            })
        }

        fn int(&mut self, signed: bool, bits: u32) -> TypeId {
            let id = self.id();
            let bytes = u64::from(bits / 8);
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer { signed, bits },
                layout: LayoutFacts {
                    size: Some(bytes),
                    align: Some(bytes),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: Some(IntFacts {
                        signed,
                        bits,
                        repr: if bits > 32 {
                            IntRepr::BigInt
                        } else {
                            IntRepr::Number
                        },
                    }),
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: bits == 8,
                    fields: Vec::new(),
                },
            })
        }

        fn host_value(&mut self, u32_ty: TypeId) -> TypeId {
            let id = self.id();
            let def = self.def();
            let name = self.interns.intern_str("JsValue");
            let handle = self.interns.intern_str("handle");
            let field = FieldDescriptor {
                key: FieldKey::Name(handle),
                ty: u32_ty,
                offset: 0,
            };
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: Vec::new(),
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name,
                        fields: vec![field.clone()],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(4),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::Host,
                    boundary_kind: BoundaryKind::HostAny,
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: Some(TransparentField {
                        field: 0,
                        ty: u32_ty,
                    }),
                    peeled: u32_ty,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: vec![field],
                },
            })
        }

        fn str_ref(&mut self) -> TypeId {
            let str_id = self.id();
            self.insert(TypeDescriptor {
                id: str_id,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::default(),
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: str_id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            let ref_id = self.id();
            self.insert(TypeDescriptor {
                id: ref_id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: str_id,
                    mutable: false,
                },
                layout: LayoutFacts {
                    size: Some(8),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: ref_id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: Some(PointerForm::Str),
                    byte_element: false,
                    fields: Vec::new(),
                },
            })
        }

        fn slice_ref(&mut self, elem: TypeId) -> TypeId {
            let slice_id = self.id();
            self.insert(TypeDescriptor {
                id: slice_id,
                name: None,
                kind: TypeKind::Slice(elem),
                layout: LayoutFacts::default(),
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: slice_id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            let ref_id = self.id();
            self.insert(TypeDescriptor {
                id: ref_id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: slice_id,
                    mutable: false,
                },
                layout: LayoutFacts {
                    size: Some(8),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: ref_id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: Some(PointerForm::FatSlice),
                    byte_element: false,
                    fields: Vec::new(),
                },
            })
        }

        fn option(&mut self, inner: TypeId, repr: EnumRepr) -> TypeId {
            let id = self.id();
            let def = self.def();
            let s_none = self.interns.intern_str("None");
            let s_some = self.interns.intern_str("Some");
            let s_0 = self.interns.intern_str("_0");
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![inner],
                    form: NominalForm::Enum,
                    variants: vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: Vec::new(),
                            logical_discr: 0,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: inner,
                                offset: 0,
                            }],
                            logical_discr: 1,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        },
                    ],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(8),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    boundary_kind: BoundaryKind::Option,
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: !repr.is_null_or_sentinel_niche(),
                    needs_clone: !repr.is_null_or_sentinel_niche(),
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: Some(repr),
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            })
        }

        fn result(&mut self, ok: TypeId, err: TypeId) -> TypeId {
            let id = self.id();
            let def = self.def();
            let s_ok = self.interns.intern_str("Ok");
            let s_err = self.interns.intern_str("Err");
            let s_0 = self.interns.intern_str("_0");
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![ok, err],
                    form: NominalForm::Enum,
                    variants: vec![
                        VariantDescriptor {
                            name: s_ok,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: ok,
                                offset: 0,
                            }],
                            logical_discr: 0,
                            physical_tag: None,
                            result_ok: true,
                            saved_local_keys: Vec::new(),
                        },
                        VariantDescriptor {
                            name: s_err,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: err,
                                offset: 0,
                            }],
                            logical_discr: 1,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        },
                    ],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(16),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    boundary_kind: BoundaryKind::Result,
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: Some(EnumRepr::Tag { fieldless: false }),
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            })
        }

        fn vec(&mut self, elem: TypeId, usize_ty: TypeId, unit_ty: TypeId) -> TypeId {
            let ptr_ty = self.id();
            self.insert(TypeDescriptor {
                id: ptr_ty,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: elem,
                    mutable: true,
                },
                layout: LayoutFacts {
                    size: Some(4),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: ptr_ty,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: Some(PointerForm::Slot),
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            let inner_ty = self.plain_struct(
                "RawVecInner",
                &[("ptr", ptr_ty), ("cap", usize_ty), ("alloc", unit_ty)],
            );
            let raw_ty = self.plain_struct("RawVec", &[("inner", inner_ty), ("_marker", unit_ty)]);
            let id = self.id();
            let def = self.def();
            let s_vec = self.interns.intern_str("Vec");
            let s_buf = self.interns.intern_str("buf");
            let s_len = self.interns.intern_str("len");
            let fields = vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_buf),
                    ty: raw_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_len),
                    ty: usize_ty,
                    offset: 8,
                },
            ];
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![elem],
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: s_vec,
                        fields: fields.clone(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(12),
                    align: Some(4),
                    sized: true,
                    needs_drop: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    candidate: RepresentationCandidate::Vec,
                    allocator: AllocatorIdentity::Global,
                    boundary_kind: BoundaryKind::Vec,
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields,
                },
            })
        }

        fn string(&mut self, u8_ty: TypeId, usize_ty: TypeId, unit_ty: TypeId) -> TypeId {
            let vec_u8 = self.vec(u8_ty, usize_ty, unit_ty);
            let id = self.id();
            let def = self.def();
            let s_string = self.interns.intern_str("String");
            let s_vec = self.interns.intern_str("vec");
            let fields = vec![FieldDescriptor {
                key: FieldKey::Name(s_vec),
                ty: vec_u8,
                offset: 0,
            }];
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: Vec::new(),
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: s_string,
                        fields: fields.clone(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(12),
                    align: Some(4),
                    sized: true,
                    needs_drop: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    candidate: RepresentationCandidate::String,
                    allocator: AllocatorIdentity::Global,
                    boundary_kind: BoundaryKind::String,
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields,
                },
            })
        }

        fn plain_struct(&mut self, name: &str, fields: &[(&str, TypeId)]) -> TypeId {
            let id = self.id();
            let def = self.def();
            let s_name = self.interns.intern_str(name);
            let fds: Vec<FieldDescriptor> = fields
                .iter()
                .enumerate()
                .map(|(i, (fname, fty))| FieldDescriptor {
                    key: FieldKey::Name(self.interns.intern_str(fname)),
                    ty: *fty,
                    offset: (i * 4) as u64,
                })
                .collect();
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: Vec::new(),
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: s_name,
                        fields: fds.clone(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some((fields.len().max(1) * 4) as u64),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: fds,
                },
            })
        }

        fn tuple(&mut self, elems: Vec<TypeId>) -> TypeId {
            let id = self.id();
            let fields: Vec<FieldDescriptor> = elems
                .iter()
                .enumerate()
                .map(|(i, &ty)| FieldDescriptor {
                    key: FieldKey::Index(i as u32),
                    ty,
                    offset: (i * 4) as u64,
                })
                .collect();
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Tuple(elems.clone()),
                layout: LayoutFacts {
                    size: Some((elems.len().max(1) * 4) as u64),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields,
                },
            })
        }

        fn raw_mut_ptr(&mut self, pointee: TypeId) -> TypeId {
            let id = self.id();
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                },
                layout: LayoutFacts {
                    size: Some(4),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: Some(PointerForm::Slot),
                    byte_element: false,
                    fields: Vec::new(),
                },
            })
        }

        fn typed_promise(&mut self, inner: TypeId, u32_ty: TypeId) -> TypeId {
            let promise_ty = self.host_value(u32_ty);
            let id = self.id();
            let def = self.def();
            let name = self.interns.intern_str("TypedPromise");
            let inner_key = self.interns.intern_str("inner");
            let field = FieldDescriptor {
                key: FieldKey::Name(inner_key),
                ty: promise_ty,
                offset: 0,
            };
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![inner],
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name,
                        fields: vec![field.clone()],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(4),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::Host,
                    boundary_kind: BoundaryKind::TypedPromise,
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: Some(TransparentField {
                        field: 0,
                        ty: promise_ty,
                    }),
                    peeled: u32_ty,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: vec![field],
                },
            })
        }

        fn map_entries(
            &mut self,
            variant_name: &str,
            key_ty: TypeId,
            val_ty: TypeId,
            usize_ty: TypeId,
            unit_ty: TypeId,
        ) -> TypeId {
            let pair_ty = self.tuple(vec![key_ty, val_ty]);
            let vec_ty = self.vec(pair_ty, usize_ty, unit_ty);
            let id = self.id();
            let def = self.def();
            let v_name = self.interns.intern_str(variant_name);
            let field = FieldDescriptor {
                key: FieldKey::Transparent,
                ty: vec_ty,
                offset: 0,
            };
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![key_ty, val_ty],
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: v_name,
                        fields: vec![field.clone()],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(12),
                    align: Some(4),
                    sized: true,
                    needs_drop: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::Host,
                    boundary_kind: if variant_name == "JsBTreeMapEntries" {
                        BoundaryKind::JsBTreeMapEntries
                    } else {
                        BoundaryKind::JsMapEntries
                    },
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: Some(TransparentField {
                        field: 0,
                        ty: vec_ty,
                    }),
                    peeled: vec_ty,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: vec![field],
                },
            })
        }

        fn std_hash_map(
            &mut self,
            key_ty: TypeId,
            val_ty: TypeId,
            u64_ty: TypeId,
            usize_ty: TypeId,
            unit_ty: TypeId,
            slot_repr: EnumRepr,
        ) -> TypeId {
            let slot_id = self.id();
            let slot_def = self.def();
            let s_empty = self.interns.intern_str("Empty");
            let s_tomb = self.interns.intern_str("Tombstone");
            let s_occ = self.interns.intern_str("Occupied");
            let s_hash = self.interns.intern_str("hash");
            let s_key = self.interns.intern_str("key");
            let s_val = self.interns.intern_str("value");
            self.insert(TypeDescriptor {
                id: slot_id,
                name: None,
                kind: TypeKind::Adt {
                    def: slot_def,
                    args: vec![key_ty, val_ty],
                    form: NominalForm::Enum,
                    variants: vec![
                        VariantDescriptor {
                            name: s_empty,
                            fields: Vec::new(),
                            logical_discr: 0,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        },
                        VariantDescriptor {
                            name: s_tomb,
                            fields: Vec::new(),
                            logical_discr: 1,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        },
                        VariantDescriptor {
                            name: s_occ,
                            fields: vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_hash),
                                    ty: u64_ty,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_key),
                                    ty: key_ty,
                                    offset: 8,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_val),
                                    ty: val_ty,
                                    offset: 16,
                                },
                            ],
                            logical_discr: 2,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        },
                    ],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(24),
                    align: Some(8),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: slot_id,
                    unsized_tail: None,
                    enum_repr: Some(slot_repr),
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
            let slots_vec = self.vec(slot_id, usize_ty, unit_ty);
            let id = self.id();
            let def = self.def();
            let s_hm = self.interns.intern_str("HashMap");
            let s_slots = self.interns.intern_str("slots");
            let s_len = self.interns.intern_str("len");
            let s_tombs = self.interns.intern_str("tombstones");
            let s_hb = self.interns.intern_str("hash_builder");
            let fields = vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_slots),
                    ty: slots_vec,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_len),
                    ty: usize_ty,
                    offset: 12,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_tombs),
                    ty: usize_ty,
                    offset: 16,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_hb),
                    ty: unit_ty,
                    offset: 20,
                },
            ];
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![key_ty, val_ty, unit_ty],
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: s_hm,
                        fields: fields.clone(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(24),
                    align: Some(4),
                    sized: true,
                    needs_drop: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    boundary_kind: BoundaryKind::StdHashMap,
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields,
                },
            })
        }

        fn mires_js_hash_map(&mut self, key_ty: TypeId, val_ty: TypeId, u32_ty: TypeId) -> TypeId {
            let raw_map = self.host_value(u32_ty);
            let id = self.id();
            let def = self.def();
            let s_hm = self.interns.intern_str("HashMap");
            let s_raw = self.interns.intern_str("raw");
            let field = FieldDescriptor {
                key: FieldKey::Name(s_raw),
                ty: raw_map,
                offset: 0,
            };
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![key_ty, val_ty],
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: s_hm,
                        fields: vec![field.clone()],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(4),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::Host,
                    boundary_kind: BoundaryKind::HostHashMap,
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: Some(TransparentField {
                        field: 0,
                        ty: raw_map,
                    }),
                    peeled: u32_ty,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: vec![field],
                },
            })
        }

        fn box_ty(&mut self, inner: TypeId) -> TypeId {
            let ptr_ty = self.raw_mut_ptr(inner);
            let id = self.id();
            let def = self.def();
            let s_box = self.interns.intern_str("Box");
            let field = FieldDescriptor {
                key: FieldKey::Transparent,
                ty: ptr_ty,
                offset: 0,
            };
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![inner],
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: s_box,
                        fields: vec![field.clone()],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(4),
                    align: Some(4),
                    sized: true,
                    needs_drop: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    abi: NominalAbi::Transparent,
                    allocator: AllocatorIdentity::Global,
                    boundary_kind: BoundaryKind::Box,
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: Some(TransparentField {
                        field: 0,
                        ty: ptr_ty,
                    }),
                    peeled: ptr_ty,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: Some(PointerForm::Slot),
                    byte_element: false,
                    fields: vec![field],
                },
            })
        }

        fn set_entries(
            &mut self,
            variant_name: &str,
            elem_ty: TypeId,
            usize_ty: TypeId,
            unit_ty: TypeId,
        ) -> TypeId {
            let vec_ty = self.vec(elem_ty, usize_ty, unit_ty);
            let id = self.id();
            let def = self.def();
            let v_name = self.interns.intern_str(variant_name);
            let field = FieldDescriptor {
                key: FieldKey::Transparent,
                ty: vec_ty,
                offset: 0,
            };
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![elem_ty],
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: v_name,
                        fields: vec![field.clone()],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(12),
                    align: Some(4),
                    sized: true,
                    needs_drop: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::Host,
                    boundary_kind: if variant_name == "JsBTreeSetEntries" {
                        BoundaryKind::JsBTreeSetEntries
                    } else {
                        BoundaryKind::JsSetEntries
                    },
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: Some(TransparentField {
                        field: 0,
                        ty: vec_ty,
                    }),
                    peeled: vec_ty,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: vec![field],
                },
            })
        }

        fn std_hash_set(
            &mut self,
            elem_ty: TypeId,
            u64_ty: TypeId,
            usize_ty: TypeId,
            unit_ty: TypeId,
            slot_repr: EnumRepr,
        ) -> TypeId {
            let map_ty = self.std_hash_map(elem_ty, unit_ty, u64_ty, usize_ty, unit_ty, slot_repr);
            let id = self.id();
            let def = self.def();
            let s_hs = self.interns.intern_str("HashSet");
            let s_map = self.interns.intern_str("map");
            let field = FieldDescriptor {
                key: FieldKey::Name(s_map),
                ty: map_ty,
                offset: 0,
            };
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![elem_ty, unit_ty],
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: s_hs,
                        fields: vec![field.clone()],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(24),
                    align: Some(4),
                    sized: true,
                    needs_drop: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    boundary_kind: BoundaryKind::StdHashSet,
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: true,
                    needs_clone: true,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: vec![field],
                },
            })
        }

        fn mires_js_hash_set(&mut self, elem_ty: TypeId, u32_ty: TypeId) -> TypeId {
            let raw_map = self.host_value(u32_ty);
            let id = self.id();
            let def = self.def();
            let s_hs = self.interns.intern_str("HashSet");
            let s_raw = self.interns.intern_str("raw");
            let field = FieldDescriptor {
                key: FieldKey::Name(s_raw),
                ty: raw_map,
                offset: 0,
            };
            self.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args: vec![elem_ty],
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: s_hs,
                        fields: vec![field.clone()],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(4),
                    align: Some(4),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::Host,
                    boundary_kind: BoundaryKind::HostHashSet,
                    ..TypeMeta::default()
                },
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: Some(TransparentField {
                        field: 0,
                        ty: raw_map,
                    }),
                    peeled: u32_ty,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: vec![field],
                },
            })
        }
    }

    fn dummy_func(args: Vec<TypeId>, result: TypeId) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: args.clone(),
                result,
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    ..AbiSignature::default()
                },
            },
            params: Vec::new(),
            values: rcgjs_object::index_vec::IndexVec::new(),
            cells: rcgjs_object::index_vec::IndexVec::new(),
            blocks: rcgjs_object::index_vec::IndexVec::new(),
        }
    }

    fn shim_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("runtime")
            .join("shim.js")
    }

    fn run_node_script(script: &str) {
        let full = format!(
            "const fs = require('fs');\n\
             eval(fs.readFileSync({}, 'utf8'));\n\
             const assert = require('assert');\n\
             {script}\n",
            serde_json::to_string(&shim_path().display().to_string()).expect("path json"),
        );
        let out = Command::new("node")
            .arg("-e")
            .arg(&full)
            .output()
            .expect("node executable must be available");
        assert!(
            out.status.success(),
            "node failed:\n--- script ---\n{script}\n--- stdout ---\n{}\n--- stderr ---\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    fn identity_types_emit_zero_wrapper_overhead() {
        let mut tt = TestTypes::new();
        let unit = tt.unit();
        let b = tt.bool_ty();
        let i32_ty = tt.int(true, 32);
        let u32_ty = tt.int(false, 32);
        let js_val = tt.host_value(u32_ty);
        let str_ref = tt.str_ref();
        let point = tt.plain_struct("Point", &[("x", i32_ty), ("y", i32_ty)]);
        let heap = HeapPlan::default();
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap,
            bstr: false,
            fat_str: false,
        };
        for ty in [unit, b, i32_ty, js_val, str_ref, point] {
            assert!(!needs_js_to_rust(&cx, ty));
            assert!(!needs_rust_to_js(&cx, ty));
        }

        let func = dummy_func(vec![i32_ty, js_val, str_ref, point], i32_ty);
        let orig_body = vec![jsast::ret(jsast::id("a"))];
        let mut body = orig_body.clone();
        let params = vec![
            "a".to_owned(),
            "b".to_owned(),
            "c".to_owned(),
            "d".to_owned(),
        ];
        let reassigned = wrap_js_export(&cx, &func, &params, &mut body);
        assert!(reassigned.is_empty());
        assert_eq!(body, orig_body);
    }

    #[test]
    fn option_tagged_and_niche_roundtrip_in_node() {
        let mut tt = TestTypes::new();
        let i32_ty = tt.int(true, 32);
        let opt_tagged = tt.option(i32_ty, EnumRepr::Tag { fieldless: false });
        let opt_niche = tt.option(
            i32_ty,
            EnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
        );
        let heap = HeapPlan::default();
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap,
            bstr: false,
            fat_str: false,
        };

        // Tagged Option<i32>: JS undefined/null <-> { TAG: "None" }, 42 <-> { TAG: "Some", _0: 42 }
        let f_tagged = dummy_func(vec![opt_tagged], opt_tagged);
        let mut body_tagged = vec![
            jsast::if_(
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::member(jsast::id("x"), "TAG"),
                    jsast::string("Some"),
                ),
                vec![jsast::ret(jsast::object_of(vec![
                    ("TAG", jsast::string("Some")),
                    (
                        "_0",
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::member(jsast::id("x"), "_0"),
                            jsast::num(1),
                        ),
                    ),
                ]))],
            ),
            jsast::ret(jsast::object_of(vec![("TAG", jsast::string("None"))])),
        ];
        wrap_js_export(&cx, &f_tagged, &["x".to_owned()], &mut body_tagged);
        let decl_tagged = jsast::function("inc_tagged", vec!["x".to_owned()], body_tagged);

        // NullNiche Option<i32>: JS undefined/null <-> null, 42 <-> 42
        let f_niche = dummy_func(vec![opt_niche], opt_niche);
        let mut body_niche = vec![
            jsast::if_(
                jsast::binary(jsast::BinOp::StrictEq, jsast::id("x"), jsast::null()),
                vec![jsast::ret(jsast::null())],
            ),
            jsast::ret(jsast::binary(
                jsast::BinOp::Add,
                jsast::id("x"),
                jsast::num(10),
            )),
        ];
        wrap_js_export(&cx, &f_niche, &["x".to_owned()], &mut body_niche);
        let decl_niche = jsast::function("inc_niche", vec!["x".to_owned()], body_niche);

        let js = format!(
            "{}\n{}\n\
             assert.strictEqual(inc_tagged(undefined), undefined);\n\
             assert.strictEqual(inc_tagged(null), undefined);\n\
             assert.strictEqual(inc_tagged(41), 42);\n\
             assert.strictEqual(inc_tagged(0), 1);\n\
             assert.strictEqual(inc_niche(undefined), undefined);\n\
             assert.strictEqual(inc_niche(null), undefined);\n\
             assert.strictEqual(inc_niche(5), 15);\n",
            jsast::stmt_to_string(&decl_tagged),
            jsast::stmt_to_string(&decl_niche),
        );
        run_node_script(&js);
    }

    #[test]
    fn result_ok_and_err_throw_in_node() {
        let mut tt = TestTypes::new();
        let u8_ty = tt.int(false, 8);
        let usize_ty = tt.int(false, 32);
        let unit = tt.unit();
        let bool_ty = tt.bool_ty();
        let str_ty = tt.string(u8_ty, usize_ty, unit);
        let res_ty = tt.result(str_ty, str_ty);

        let heap = HeapPlan {
            native_string_enabled: true,
            native_vec_enabled: true,
            typed_heap_enabled: true,
            ..HeapPlan::default()
        };
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap,
            bstr: true,
            fat_str: false,
        };

        let func = dummy_func(vec![bool_ty, str_ty], res_ty);
        let mut body = vec![
            jsast::if_(
                jsast::id("ok"),
                vec![jsast::ret(jsast::object_of(vec![
                    ("TAG", jsast::string("Ok")),
                    ("_0", jsast::id("msg")),
                ]))],
            ),
            jsast::ret(jsast::object_of(vec![
                ("TAG", jsast::string("Err")),
                ("_0", jsast::id("msg")),
            ])),
        ];
        wrap_js_export(&cx, &func, &["ok".to_owned(), "msg".to_owned()], &mut body);
        let decl = jsast::function(
            "check_result",
            vec!["ok".to_owned(), "msg".to_owned()],
            body,
        );

        let js = format!(
            "{}\n\
             assert.strictEqual(check_result(true, 'héllo 🚀'), 'héllo 🚀');\n\
             assert.throws(() => check_result(false, 'boom 💥'), (err) => {{\n\
               assert.ok(err instanceof Error);\n\
               assert.strictEqual(err.message, 'boom 💥');\n\
               return true;\n\
             }});\n",
            jsast::stmt_to_string(&decl),
        );
        run_node_script(&js);
    }

    #[test]
    fn string_native_and_rawvec_and_bstr_roundtrip_in_node() {
        let mut tt = TestTypes::new();
        let u8_ty = tt.int(false, 8);
        let usize_ty = tt.int(false, 32);
        let unit = tt.unit();
        let str_ty = tt.string(u8_ty, usize_ty, unit);

        let configs = [
            (
                "echo_native",
                HeapPlan {
                    typed_heap_enabled: true,
                    native_string_enabled: true,
                    native_vec_enabled: true,
                    ..HeapPlan::default()
                },
                true,
            ),
            (
                "echo_nvec_utf16",
                HeapPlan {
                    typed_heap_enabled: true,
                    native_string_enabled: false,
                    native_vec_enabled: true,
                    ..HeapPlan::default()
                },
                false,
            ),
            (
                "echo_rawvec_utf16",
                HeapPlan {
                    typed_heap_enabled: false,
                    native_string_enabled: false,
                    native_vec_enabled: false,
                    ..HeapPlan::default()
                },
                false,
            ),
            (
                "echo_rawvec_bstr",
                HeapPlan {
                    typed_heap_enabled: false,
                    native_string_enabled: false,
                    native_vec_enabled: false,
                    ..HeapPlan::default()
                },
                true,
            ),
        ];

        let mut decls = String::new();
        let mut checks = String::new();
        for (name, heap, bstr) in configs {
            let cx = BoundaryCx {
                table: &tt.interns.types,
                interns: &tt.interns,
                heap: &heap,
                bstr,
                fat_str: false,
            };
            let func = dummy_func(vec![str_ty], str_ty);
            let mut body = vec![jsast::ret(jsast::id("s"))];
            wrap_js_export(&cx, &func, &["s".to_owned()], &mut body);
            let decl = jsast::function(name, vec!["s".to_owned()], body);
            decls.push_str(&jsast::stmt_to_string(&decl));
            decls.push('\n');
            checks.push_str(&format!(
                "for (const t of ['', 'ascii', 'café', 'こんにちは🌍']) {{\n\
                   assert.strictEqual({name}(t), t, '{name}: ' + t);\n\
                 }}\n"
            ));
        }

        // Also test RawVec dealloc on an incoming String to prove `_register` keeps `_blocks` valid.
        let raw_heap = HeapPlan::default();
        let cx_raw = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &raw_heap,
            bstr: false,
            fat_str: false,
        };
        let f_drop = dummy_func(vec![str_ty], unit);
        let mut b_drop = vec![
            jsast::expr_stmt(jsast::rt_call(
                "dealloc",
                vec![
                    jsast::member(
                        jsast::member(
                            jsast::member(jsast::member(jsast::id("s"), "vec"), "buf"),
                            "inner",
                        ),
                        "ptr",
                    ),
                    jsast::member(jsast::member(jsast::id("s"), "vec"), "len"),
                    jsast::num(1),
                ],
            )),
            jsast::ret_void(),
        ];
        wrap_js_export(&cx_raw, &f_drop, &["s".to_owned()], &mut b_drop);
        decls.push_str(&jsast::stmt_to_string(&jsast::function(
            "drop_raw_string",
            vec!["s".to_owned()],
            b_drop,
        )));
        checks.push_str("drop_raw_string('hello world');\n");

        run_node_script(&format!("{decls}\n{checks}"));
    }

    #[test]
    fn vec_i32_and_vec_string_native_and_rawvec_in_node() {
        let mut tt = TestTypes::new();
        let u8_ty = tt.int(false, 8);
        let i32_ty = tt.int(true, 32);
        let usize_ty = tt.int(false, 32);
        let unit = tt.unit();
        let str_ty = tt.string(u8_ty, usize_ty, unit);
        let vec_i32 = tt.vec(i32_ty, usize_ty, unit);
        let vec_str = tt.vec(str_ty, usize_ty, unit);

        let native_heap = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: true,
            native_vec_enabled: true,
            ..HeapPlan::default()
        };
        let raw_heap = HeapPlan::default();

        let make_echo = |name: &str, ty: TypeId, heap: &HeapPlan, bstr: bool| -> Stmt {
            let cx = BoundaryCx {
                table: &tt.interns.types,
                interns: &tt.interns,
                heap,
                bstr,
                fat_str: false,
            };
            let func = dummy_func(vec![ty], ty);
            let mut body = vec![jsast::ret(jsast::id("v"))];
            wrap_js_export(&cx, &func, &["v".to_owned()], &mut body);
            jsast::function(name, vec!["v".to_owned()], body)
        };

        let d1 = make_echo("vec_i32_native", vec_i32, &native_heap, true);
        let d2 = make_echo("vec_i32_raw", vec_i32, &raw_heap, false);
        let d3 = make_echo("vec_str_native", vec_str, &native_heap, true);
        let d4 = make_echo("vec_str_raw", vec_str, &raw_heap, false);

        // Also test `&[i32]` slice param conversion.
        let slice_i32 = tt.slice_ref(i32_ty);
        let cx_slice = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &native_heap,
            bstr: false,
            fat_str: false,
        };
        let f_slice = dummy_func(vec![slice_i32], i32_ty);
        let mut b_slice = vec![jsast::ret(jsast::binary(
            jsast::BinOp::Add,
            jsast::member(jsast::id("xs"), "$l"),
            jsast::index(
                jsast::member(jsast::id("xs"), "$b"),
                jsast::member(jsast::id("xs"), "$o"),
            ),
        ))];
        let reassigned = wrap_js_export(&cx_slice, &f_slice, &["xs".to_owned()], &mut b_slice);
        assert!(reassigned.contains("xs"));
        let d5 = jsast::function("slice_check", vec!["xs".to_owned()], b_slice);

        let js = format!(
            "{}\n{}\n{}\n{}\n{}\n\
             assert.deepStrictEqual(vec_i32_native([]), []);\n\
             assert.deepStrictEqual(vec_i32_native([1, -2, 3]), [1, -2, 3]);\n\
             assert.ok(Array.isArray(vec_i32_native([1, 2])));\n\
             assert.deepStrictEqual(vec_i32_raw([]), []);\n\
             assert.deepStrictEqual(vec_i32_raw([10, 20, 30]), [10, 20, 30]);\n\
             assert.deepStrictEqual(vec_str_native(['a', 'héllo', '🦀']), ['a', 'héllo', '🦀']);\n\
             assert.deepStrictEqual(vec_str_raw(['x', 'über', '']), ['x', 'über', '']);\n\
             assert.strictEqual(slice_check([100, 200, 300]), 103);\n",
            jsast::stmt_to_string(&d1),
            jsast::stmt_to_string(&d2),
            jsast::stmt_to_string(&d3),
            jsast::stmt_to_string(&d4),
            jsast::stmt_to_string(&d5),
        );
        run_node_script(&js);
    }

    #[test]
    fn parse_options_struct_with_optional_bools_roundtrip_in_node() {
        let mut tt = TestTypes::new();
        let bool_ty = tt.bool_ty();
        let i32_ty = tt.int(true, 32);
        let opt_bool = tt.option(bool_ty, EnumRepr::Tag { fieldless: false });
        let opts_struct =
            tt.plain_struct("ParseOptions", &[("gfm", opt_bool), ("breaks", opt_bool)]);

        let heap = HeapPlan::default();
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap,
            bstr: false,
            fat_str: false,
        };
        assert!(needs_js_to_rust(&cx, opts_struct));
        assert!(needs_rust_to_js(&cx, opts_struct));

        let func = dummy_func(vec![opts_struct], opts_struct);
        let mut body = vec![jsast::ret(jsast::id("opts"))];
        wrap_js_export(&cx, &func, &["opts".to_owned()], &mut body);
        let decl = jsast::function("echo_opts", vec!["opts".to_owned()], body);

        // Also inspect the marshaled Rust shape directly via a helper that reads `.gfm.TAG`.
        let f_inspect = dummy_func(vec![opts_struct], i32_ty);
        let mut b_inspect = vec![jsast::ret(jsast::binary(
            jsast::BinOp::Add,
            jsast::cond(
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::member(jsast::member(jsast::id("opts"), "gfm"), "TAG"),
                        jsast::string("Some"),
                    ),
                    jsast::member(jsast::member(jsast::id("opts"), "gfm"), "_0"),
                ),
                jsast::num(1),
                jsast::num(0),
            ),
            jsast::cond(
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::member(jsast::member(jsast::id("opts"), "breaks"), "TAG"),
                    jsast::string("None"),
                ),
                jsast::num(10),
                jsast::num(0),
            ),
        ))];
        wrap_js_export(&cx, &f_inspect, &["opts".to_owned()], &mut b_inspect);
        let d_inspect = jsast::function("inspect_opts", vec!["opts".to_owned()], b_inspect);

        let js = format!(
            "{}\n{}\n\
             assert.deepStrictEqual(echo_opts({{ gfm: true }}), {{ gfm: true, breaks: undefined }});\n\
             assert.deepStrictEqual(echo_opts({{ gfm: false, breaks: true }}), {{ gfm: false, breaks: true }});\n\
             assert.deepStrictEqual(echo_opts(undefined), {{ gfm: undefined, breaks: undefined }});\n\
             assert.strictEqual(inspect_opts({{ gfm: true }}), 11);\n\
             assert.strictEqual(inspect_opts({{ gfm: false, breaks: false }}), 0);\n",
            jsast::stmt_to_string(&decl),
            jsast::stmt_to_string(&d_inspect),
        );
        run_node_script(&js);
    }

    #[test]
    fn structured_result_error_and_payload_enum_roundtrip_in_node() {
        let mut tt = TestTypes::new();
        let u8_ty = tt.int(false, 8);
        let i32_ty = tt.int(true, 32);
        let usize_ty = tt.int(false, 32);
        let bool_ty = tt.bool_ty();
        let unit = tt.unit();
        let str_ty = tt.string(u8_ty, usize_ty, unit);
        let opt_bool = tt.option(bool_ty, EnumRepr::Tag { fieldless: false });

        // Structured error `{ message: String, line: i32 }`, plus `Result<(), i32>`.
        let err_struct = tt.plain_struct("ParseError", &[("message", str_ty), ("line", i32_ty)]);
        let res_struct_err = tt.result(unit, err_struct);
        let res_int_err = tt.result(unit, i32_ty);

        // Tagged payload enum `Action { Empty, Rename(String), SetFlag { flag: Option<bool> } }`.
        let action_id = tt.id();
        let action_def = tt.def();
        let s_empty = tt.interns.intern_str("Empty");
        let s_rename = tt.interns.intern_str("Rename");
        let s_set_flag = tt.interns.intern_str("SetFlag");
        let s_0 = tt.interns.intern_str("_0");
        let s_flag = tt.interns.intern_str("flag");
        tt.insert(TypeDescriptor {
            id: action_id,
            name: None,
            kind: TypeKind::Adt {
                def: action_def,
                args: Vec::new(),
                form: NominalForm::Enum,
                variants: vec![
                    VariantDescriptor {
                        name: s_empty,
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: s_rename,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: str_ty,
                            offset: 0,
                        }],
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: s_set_flag,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(s_flag),
                            ty: opt_bool,
                            offset: 0,
                        }],
                        logical_discr: 2,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            layout: LayoutFacts {
                size: Some(16),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: action_id,
                unsized_tail: None,
                enum_repr: Some(EnumRepr::Tag { fieldless: false }),
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

        // SentinelNiche Option<i32>
        tt.interns.types.set_sentinel_none(Some("$sn".to_owned()));
        let opt_sentinel = tt.option(
            i32_ty,
            EnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 0,
            },
        );

        let heap = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: true,
            native_vec_enabled: true,
            ..HeapPlan::default()
        };
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap,
            bstr: true,
            fat_str: false,
        };

        let f_struct_err = dummy_func(vec![bool_ty, err_struct], res_struct_err);
        let mut b_struct_err = vec![
            jsast::if_(
                jsast::id("ok"),
                vec![jsast::ret(jsast::object_of(vec![
                    ("TAG", jsast::string("Ok")),
                    ("_0", jsast::undefined()),
                ]))],
            ),
            jsast::ret(jsast::object_of(vec![
                ("TAG", jsast::string("Err")),
                ("_0", jsast::id("err")),
            ])),
        ];
        wrap_js_export(
            &cx,
            &f_struct_err,
            &["ok".to_owned(), "err".to_owned()],
            &mut b_struct_err,
        );
        let d_struct_err = jsast::function(
            "check_struct_err",
            vec!["ok".to_owned(), "err".to_owned()],
            b_struct_err,
        );

        let f_int_err = dummy_func(vec![bool_ty, i32_ty], res_int_err);
        let mut b_int_err = vec![
            jsast::if_(
                jsast::id("ok"),
                vec![jsast::ret(jsast::object_of(vec![
                    ("TAG", jsast::string("Ok")),
                    ("_0", jsast::undefined()),
                ]))],
            ),
            jsast::ret(jsast::object_of(vec![
                ("TAG", jsast::string("Err")),
                ("_0", jsast::id("code")),
            ])),
        ];
        wrap_js_export(
            &cx,
            &f_int_err,
            &["ok".to_owned(), "code".to_owned()],
            &mut b_int_err,
        );
        let d_int_err = jsast::function(
            "check_int_err",
            vec!["ok".to_owned(), "code".to_owned()],
            b_int_err,
        );

        let f_action = dummy_func(vec![action_id], action_id);
        let mut b_action = vec![jsast::ret(jsast::id("a"))];
        wrap_js_export(&cx, &f_action, &["a".to_owned()], &mut b_action);
        let d_action = jsast::function("echo_action", vec!["a".to_owned()], b_action);

        let f_sentinel = dummy_func(vec![opt_sentinel], opt_sentinel);
        let mut b_sentinel = vec![
            jsast::if_(
                jsast::binary(jsast::BinOp::StrictEq, jsast::id("x"), jsast::id("$sn")),
                vec![jsast::ret(jsast::id("$sn"))],
            ),
            jsast::ret(jsast::binary(
                jsast::BinOp::Add,
                jsast::id("x"),
                jsast::num(1),
            )),
        ];
        wrap_js_export(&cx, &f_sentinel, &["x".to_owned()], &mut b_sentinel);
        let d_sentinel = jsast::function("inc_sentinel", vec!["x".to_owned()], b_sentinel);

        let js = format!(
            "const $sn = {{}};\n{}\n{}\n{}\n{}\n\
             assert.strictEqual(check_struct_err(true, {{ message: 'unused', line: 0 }}), undefined);\n\
             assert.throws(() => check_struct_err(false, {{ message: 'bad token', line: 7 }}), (e) => {{\n\
               assert.ok(e instanceof Error);\n\
               assert.strictEqual(e.message, 'bad token');\n\
               assert.deepStrictEqual(e.cause, {{ message: 'bad token', line: 7 }});\n\
               return true;\n\
             }});\n\
             assert.strictEqual(check_int_err(true, 0), undefined);\n\
             assert.throws(() => check_int_err(false, 404), (e) => {{\n\
               assert.ok(e instanceof Error);\n\
               assert.strictEqual(e.message, '404');\n\
               assert.strictEqual(e.cause, 404);\n\
               return true;\n\
             }});\n\
             assert.deepStrictEqual(echo_action({{ TAG: 'Empty' }}), {{ TAG: 'Empty' }});\n\
             assert.deepStrictEqual(echo_action({{ TAG: 'Rename', _0: 'café' }}), {{ TAG: 'Rename', _0: 'café' }});\n\
             assert.deepStrictEqual(echo_action({{ TAG: 'SetFlag', flag: true }}), {{ TAG: 'SetFlag', flag: true }});\n\
             assert.deepStrictEqual(echo_action({{ TAG: 'SetFlag' }}), {{ TAG: 'SetFlag', flag: undefined }});\n\
             assert.strictEqual(inc_sentinel(undefined), undefined);\n\
             assert.strictEqual(inc_sentinel(null), undefined);\n\
             assert.strictEqual(inc_sentinel(9), 10);\n",
            jsast::stmt_to_string(&d_struct_err),
            jsast::stmt_to_string(&d_int_err),
            jsast::stmt_to_string(&d_action),
            jsast::stmt_to_string(&d_sentinel),
        );
        run_node_script(&js);
    }

    #[test]
    fn export_out_body_handles_unit_plain_and_result_in_node() {
        let mut tt = TestTypes::new();
        let u8_ty = tt.int(false, 8);
        let u32_ty = tt.int(false, 32);
        let i32_ty = tt.int(true, 32);
        let usize_ty = tt.int(false, 32);
        let unit = tt.unit();
        let str_ty = tt.string(u8_ty, usize_ty, unit);
        let res_str = tt.result(str_ty, str_ty);
        let promise_str = tt.typed_promise(str_ty, u32_ty);
        let raw_ptr = tt.raw_mut_ptr(i32_ty);

        let heap = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: true,
            native_vec_enabled: true,
            ..HeapPlan::default()
        };
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap,
            bstr: true,
            fat_str: false,
        };

        // TypedPromise and raw *mut T are identity at the JS export boundary.
        assert!(!needs_rust_to_js(&cx, promise_str));
        assert!(!needs_js_to_rust(&cx, raw_ptr));
        assert!(!needs_rust_to_js(&cx, raw_ptr));

        let unit_fn = jsast::function(
            "out_unit",
            vec!["$p0".to_owned()],
            lower_export_out_body(&cx, "$p0", unit),
        );
        let str_fn = jsast::function(
            "out_str",
            vec!["$p0".to_owned()],
            lower_export_out_body(&cx, "$p0", str_ty),
        );
        let res_fn = jsast::function(
            "out_res",
            vec!["$p0".to_owned()],
            lower_export_out_body(&cx, "$p0", res_str),
        );
        let id_fn = jsast::function(
            "out_i32",
            vec!["$p0".to_owned()],
            lower_export_out_body(&cx, "$p0", i32_ty),
        );

        let js = format!(
            "{}\n{}\n{}\n{}\n\
             const mkStr = (s) => {{ const b = __rt.bstr_in(s); return {{ s: b, cap: b.length }}; }};\n\
             assert.strictEqual(out_unit(123), undefined);\n\
             assert.strictEqual(out_i32(42), 42);\n\
             assert.strictEqual(out_str(mkStr('async 🦀')), 'async 🦀');\n\
             assert.strictEqual(out_res({{ TAG: 'Ok', _0: mkStr('done') }}), 'done');\n\
             assert.throws(() => out_res({{ TAG: 'Err', _0: mkStr('async fail') }}), (e) => {{\n\
               assert.ok(e instanceof Error);\n\
               assert.strictEqual(e.message, 'async fail');\n\
               return true;\n\
             }});\n",
            jsast::stmt_to_string(&unit_fn),
            jsast::stmt_to_string(&str_fn),
            jsast::stmt_to_string(&res_fn),
            jsast::stmt_to_string(&id_fn),
        );
        run_node_script(&js);
    }

    #[test]
    fn map_entries_and_hashmap_marshaling_in_node() {
        let mut tt = TestTypes::new();
        let u8_ty = tt.int(false, 8);
        let i32_ty = tt.int(true, 32);
        let u32_ty = tt.int(false, 32);
        let u64_ty = tt.int(false, 64);
        let usize_ty = tt.int(false, 32);
        let unit = tt.unit();
        let str_ty = tt.string(u8_ty, usize_ty, unit);

        let entries_str_i32 = tt.map_entries("JsMapEntries", str_ty, i32_ty, usize_ty, unit);
        let entries_i32_str = tt.map_entries("JsBTreeMapEntries", i32_ty, str_ty, usize_ty, unit);
        let hm_str_u32_tag = tt.std_hash_map(
            str_ty,
            u32_ty,
            u64_ty,
            usize_ty,
            unit,
            EnumRepr::Tag { fieldless: false },
        );
        let hm_i32_str_int = tt.std_hash_map(
            i32_ty,
            str_ty,
            u64_ty,
            usize_ty,
            unit,
            EnumRepr::IntTag { fieldless: false },
        );
        let report_struct =
            tt.plain_struct("Report", &[("counts", hm_str_u32_tag), ("total", u32_ty)]);
        let host_hm_str = tt.mires_js_hash_map(str_ty, str_ty, u32_ty);
        let host_hm_i32 = tt.mires_js_hash_map(i32_ty, i32_ty, u32_ty);
        let _opt_str = tt.option(str_ty, EnumRepr::Tag { fieldless: false });

        let native_heap = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: true,
            native_vec_enabled: true,
            ..HeapPlan::default()
        };
        let raw_heap = HeapPlan::default();

        let cx_native = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &native_heap,
            bstr: true,
            fat_str: false,
        };
        let cx_raw = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &raw_heap,
            bstr: false,
            fat_str: false,
        };

        assert!(needs_js_to_rust(&cx_native, entries_str_i32));
        assert!(needs_js_to_rust(&cx_native, entries_i32_str));
        assert!(needs_rust_to_js(&cx_native, hm_str_u32_tag));
        assert!(!needs_js_to_rust(&cx_native, hm_str_u32_tag));
        assert!(needs_rust_to_js(&cx_native, report_struct));
        assert!(needs_rust_to_js(&cx_native, host_hm_str));
        assert!(needs_rust_to_js(&cx_native, host_hm_i32));

        // 1. JsMapEntries<String, i32> input (native Vec + native String) -> returns raw Vec for inspection
        let f_in_str = dummy_func(vec![entries_str_i32], unit);
        let mut b_in_str = vec![jsast::ret(jsast::id("m"))];
        wrap_js_export(&cx_native, &f_in_str, &["m".to_owned()], &mut b_in_str);
        let d_in_str = jsast::function("in_str_map_native", vec!["m".to_owned()], b_in_str);

        // 2. JsMapEntries<String, i32> input (RawVec mode)
        let mut b_in_raw = vec![jsast::ret(jsast::id("m"))];
        wrap_js_export(&cx_raw, &f_in_str, &["m".to_owned()], &mut b_in_raw);
        let d_in_raw = jsast::function("in_str_map_raw", vec!["m".to_owned()], b_in_raw);

        // 3. JsBTreeMapEntries<i32, String> input (native Vec)
        let f_in_i32 = dummy_func(vec![entries_i32_str], unit);
        let mut b_in_i32 = vec![jsast::ret(jsast::id("m"))];
        wrap_js_export(&cx_native, &f_in_i32, &["m".to_owned()], &mut b_in_i32);
        let d_in_i32 = jsast::function("in_i32_map", vec!["m".to_owned()], b_in_i32);

        // 4. mires-std HashMap<String, u32> nested inside Report struct (native Vec + Tag)
        let f_rep = dummy_func(Vec::new(), report_struct);
        let mut b_rep = vec![jsast::ret(jsast::id("r"))];
        wrap_js_export(&cx_native, &f_rep, &[], &mut b_rep);
        let d_rep = jsast::function("out_report_native", vec!["r".to_owned()], b_rep);

        // 5. mires-std HashMap<i32, String> (RawVec + IntTag)
        let f_hm_i32 = dummy_func(Vec::new(), hm_i32_str_int);
        let mut b_hm_i32 = vec![jsast::ret(jsast::id("m"))];
        wrap_js_export(&cx_raw, &f_hm_i32, &[], &mut b_hm_i32);
        let d_hm_i32 = jsast::function("out_hm_i32_raw", vec!["m".to_owned()], b_hm_i32);

        // 6. mires_js::collections::HashMap<String, String> & <i32, i32>
        let f_host_str = dummy_func(Vec::new(), host_hm_str);
        let mut b_host_str = vec![jsast::ret(jsast::id("m"))];
        wrap_js_export(&cx_native, &f_host_str, &[], &mut b_host_str);
        let d_host_str = jsast::function("out_host_hm_str", vec!["m".to_owned()], b_host_str);

        let f_host_i32 = dummy_func(Vec::new(), host_hm_i32);
        let mut b_host_i32 = vec![jsast::ret(jsast::id("m"))];
        wrap_js_export(&cx_native, &f_host_i32, &[], &mut b_host_i32);
        let d_host_i32 = jsast::function("out_host_hm_i32", vec!["m".to_owned()], b_host_i32);

        let js = format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n{}\n\
             const mkNStr = (s) => {{ const b = __rt.bstr_in(s); return {{ s: b, cap: b.length }}; }};\n\
             const mkRawStr = (s) => {{\n\
               const b = __rt.str_bytes_mut(s);\n\
               const ptr = b.$l === 0 ? 1 : __rt._register(b.$b, b.$l, false);\n\
               return {{ vec: {{ buf: {{ inner: {{ ptr, cap: b.$l, alloc: undefined }}, _marker: undefined }}, len: b.$l }} }};\n\
             }};\n\
             // JsMapEntries<String, i32> from plain object, JS Map, and null\n\
             const vObj = in_str_map_native({{ a: 1, 'café': 2 }});\n\
             assert.strictEqual(vObj.len, 2);\n\
             assert.strictEqual(__rt.bstr_out(vObj.buf[0][0].s), 'a');\n\
             assert.strictEqual(vObj.buf[0][1], 1);\n\
             assert.strictEqual(__rt.bstr_out(vObj.buf[1][0].s), 'café');\n\
             assert.strictEqual(vObj.buf[1][1], 2);\n\
             const vMap = in_str_map_native(new Map([['k', 99]]));\n\
             assert.strictEqual(vMap.len, 1);\n\
             assert.strictEqual(__rt.bstr_out(vMap.buf[0][0].s), 'k');\n\
             assert.strictEqual(vMap.buf[0][1], 99);\n\
             assert.strictEqual(in_str_map_native(undefined).len, 0);\n\
             const vRaw = in_str_map_raw({{ hi: 7 }});\n\
             assert.strictEqual(vRaw.len, 1);\n\
             const rEntry = vRaw.buf.inner.ptr.$b[vRaw.buf.inner.ptr.$o];\n\
             assert.strictEqual(rEntry[1], 7);\n\
             // JsBTreeMapEntries<i32, String> from JS Map and entries array\n\
             const bMap = in_i32_map(new Map([[10, 'ten'], [20, 'twenty']]));\n\
             assert.strictEqual(bMap.len, 2);\n\
             assert.strictEqual(bMap.buf[0][0], 10);\n\
             assert.strictEqual(__rt.bstr_out(bMap.buf[0][1].s), 'ten');\n\
             const bArr = in_i32_map([[3, 'three']]);\n\
             assert.strictEqual(bArr.len, 1);\n\
             assert.strictEqual(bArr.buf[0][0], 3);\n\
             // Report {{ counts: HashMap<String, u32>, total: u32 }} (native Vec + Tag)\n\
             const rep = out_report_native({{\n\
               counts: {{\n\
                 slots: {{ buf: [\n\
                   {{ TAG: 'Empty' }},\n\
                   {{ TAG: 'Occupied', hash: 1n, key: mkNStr('rust'), value: 3 }},\n\
                   {{ TAG: 'Tombstone' }},\n\
                   {{ TAG: 'Occupied', hash: 2n, key: mkNStr('js'), value: 5 }},\n\
                 ], len: 4 }},\n\
                 len: 2, tombstones: 1, hash_builder: undefined\n\
               }},\n\
               total: 8\n\
             }});\n\
             assert.deepStrictEqual(rep, {{ counts: {{ rust: 3, js: 5 }}, total: 8 }});\n\
             // Empty HashMap\n\
             assert.deepStrictEqual(out_report_native({{\n\
               counts: {{ slots: {{ buf: [], len: 0 }}, len: 0, tombstones: 0, hash_builder: undefined }},\n\
               total: 0\n\
             }}), {{ counts: {{}}, total: 0 }});\n\
             // mires-std HashMap<i32, String> (RawVec + IntTag where Empty=0, Tombstone=1, Occupied=2)\n\
             const rawSlots = [\n\
               {{ TAG: 0 }},\n\
               {{ TAG: 2, hash: 1n, key: 7, value: mkRawStr('seven') }},\n\
               {{ TAG: 1 }},\n\
               {{ TAG: 2, hash: 2n, key: 9, value: mkRawStr('nine') }},\n\
             ];\n\
             const outMap = out_hm_i32_raw({{\n\
               slots: {{ buf: {{ inner: {{ ptr: {{ $b: rawSlots, $o: 0 }}, cap: 4, alloc: undefined }}, _marker: undefined }}, len: 4 }},\n\
               len: 2, tombstones: 1, hash_builder: undefined\n\
             }});\n\
             assert.ok(outMap instanceof Map);\n\
             assert.strictEqual(outMap.size, 2);\n\
             assert.strictEqual(outMap.get(7), 'seven');\n\
             assert.strictEqual(outMap.get(9), 'nine');\n\
             const emptyRawMap = out_hm_i32_raw({{\n\
               slots: {{ buf: {{ inner: {{ ptr: 8, cap: 0, alloc: undefined }}, _marker: undefined }}, len: 0 }},\n\
               len: 0, tombstones: 0, hash_builder: undefined\n\
             }});\n\
             assert.ok(emptyRawMap instanceof Map && emptyRawMap.size === 0);\n\
             // mires_js::collections::HashMap<String, String> (with Option<String> Tag in TypeTable)\n\
             const hostStr = new Map([\n\
               [__rt.bstr_in('greeting'), {{ value: {{ TAG: 'Some', _0: mkNStr('héllo') }} }}],\n\
               [__rt.bstr_in('dead'), {{ value: {{ TAG: 'None' }} }}],\n\
             ]);\n\
             assert.deepStrictEqual(out_host_hm_str(hostStr), {{ greeting: 'héllo' }});\n\
             // mires_js::collections::HashMap<i32, i32> (dynamic MapEntry unwrap: Tag + NullNiche)\n\
             const hostI32 = new Map([\n\
               [1, {{ value: {{ TAG: 'Some', _0: 100 }} }}],\n\
               [2, {{ value: 200 }}],\n\
               [3, {{ value: null }}],\n\
             ]);\n\
             const outHostI32 = out_host_hm_i32(hostI32);\n\
             assert.ok(outHostI32 instanceof Map);\n\
             assert.strictEqual(outHostI32.size, 2);\n\
             assert.strictEqual(outHostI32.get(1), 100);\n\
             assert.strictEqual(outHostI32.get(2), 200);\n",
            jsast::stmt_to_string(&d_in_str),
            jsast::stmt_to_string(&d_in_raw),
            jsast::stmt_to_string(&d_in_i32),
            jsast::stmt_to_string(&d_rep),
            jsast::stmt_to_string(&d_hm_i32),
            jsast::stmt_to_string(&d_host_str),
            jsast::stmt_to_string(&d_host_i32),
        );
        run_node_script(&js);
    }

    #[test]
    fn lower_item_short_circuits_js_export_out_and_collects_rt_refs() {
        use rcgjs_object::item::JsName;
        use rcgjs_object::jir::semantic::{
            BasicBlock, BlockId, Body, BodyKind, BodySemantic, Call, CallSemantic, Callee,
            Constant, Local, LocalId, LocalRole, Operand, OperandKind, Place, Terminator, Unwind,
        };

        let mut tt = TestTypes::new();
        let u8_ty = tt.int(false, 8);
        let u32_ty = tt.int(false, 32);
        let usize_ty = tt.int(false, 32);
        let unit = tt.unit();
        let str_ty = tt.string(u8_ty, usize_ty, unit);
        let js_val = tt.host_value(u32_ty);
        let dummy_callee = tt.interns.intern_str("never_emit_dummy_callee");

        // Dummy MIR body calls `never_emit_dummy_callee` (simulating `ManuallyDrop::new` +
        // `JsValue::undefined()`). `BodySemantic::JsExportOut` MUST short-circuit before lowering
        // this MIR so `never_emit_dummy_callee` is absent from both JS and `refs`, while `__rt`
        // (needed for `bstr_out` / `bytes_str`) IS recorded in `refs`.
        let body = Body {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 1,
            },
            kind: BodyKind::Function {
                locals: rcgjs_object::index_vec::IndexVec::from(vec![
                    Local {
                        id: LocalId(0),
                        role: LocalRole::Return,
                        ty: js_val,
                    },
                    Local {
                        id: LocalId(1),
                        role: LocalRole::Argument,
                        ty: str_ty,
                    },
                ]),
                blocks: rcgjs_object::index_vec::IndexVec::from(vec![
                    BasicBlock {
                        id: BlockId(0),
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            function: Operand {
                                ty: unit,
                                kind: OperandKind::Constant(Constant::ZeroSized),
                            },
                            callee: Callee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 100,
                                    },
                                    instantiation: 1,
                                },
                                link_name: dummy_callee,
                            },
                            semantic: CallSemantic::Ordinary,
                            arguments: Vec::new(),
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: js_val,
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Continue,
                            track_caller: rcgjs_object::jir::origin::CallerLocation::None,
                            host: None,
                        }),
                    },
                    BasicBlock {
                        id: BlockId(1),
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                    },
                ]),
            },
            semantic: BodySemantic::JsExportOut,
            signature: Signature {
                arguments: vec![str_ty],
                result: js_val,
                abi: AbiSignature {
                    parameters: 1,
                    inline: rcgjs_object::jir::semantic::InlineHint::Never,
                    ..AbiSignature::default()
                },
            },
        };

        let heap = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: true,
            native_vec_enabled: true,
            ..HeapPlan::default()
        };
        let opts = crate::opts::Opts::default();
        let name = JsName::new("__mires_export_out$h0123456789abcdef".to_owned());
        let summary = rcgjs_object::jir::summary::ItemSummary {
            key: rcgjs_object::jir::summary::SemanticKey {
                link_name: name.as_str().to_owned(),
                item: Some(body.item),
            },
            body_hash: None,
            semantic_hash: None,
            availability: rcgjs_object::jir::summary::Availability::Available,
            deps: Vec::new(),
            abi: Some(body.signature.abi),
            physical: None,
            kind: rcgjs_object::object::ItemKind::Fn,
            linkage: rcgjs_object::object::Linkage::internal(),
            order: None,
            dts: false,
            fallback: rcgjs_object::object::BlobRef {
                offset: 0,
                clen: 0,
                ulen: 0,
            },
            body: None,
            origin: None,
            estimated_bytes: 0,
            class: rcgjs_object::jir::summary::ItemClass::empty(),
        };
        let input = crate::lower::LowerInput {
            name: &name,
            body: &body,
            origins: None,
            table: &tt.interns.types,
            interns: &tt.interns,
            opts: &opts,
            summary: &summary,
            items: crate::lower::js::host::EMPTY_ITEMS,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
            spills: &[],
            abi: None,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            bigints: None,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: Some(&heap),
            nested_clone: crate::lower::NestedClone::default(),
            fat_str: false,
            final_lowering: true,
        };
        let lowered = crate::lower::lower_item(&input).expect("JsExportOut lowers cleanly");
        let printed = jsast::stmt_to_string(&lowered.decl);
        assert!(
            !printed.contains("never_emit_dummy_callee"),
            "dummy MIR body must be bypassed:\n{printed}"
        );
        assert!(
            !lowered.refs.contains("never_emit_dummy_callee"),
            "dummy callee must not appear in refs: {:?}",
            lowered.refs
        );
        assert!(
            lowered.refs.contains("__rt"),
            "marshaled return must record `__rt` in refs: {:?}",
            lowered.refs
        );
        assert!(
            printed.contains("__rt.bstr_out($p0.s)"),
            "expected native String conversion in body:\n{printed}"
        );
    }

    #[test]
    fn separate_js_export_wrapper_skips_identity_and_wraps_marshaled_signatures() {
        let mut tt = TestTypes::new();
        let unit = tt.unit();
        let u8_ty = tt.int(false, 8);
        let usize_ty = tt.int(false, 32);
        let i32_ty = tt.int(true, 32);
        let bool_ty = tt.bool_ty();
        let str_ref = tt.str_ref();
        let string_ty = tt.string(u8_ty, usize_ty, unit);
        let vec_i32 = tt.vec(i32_ty, usize_ty, unit);
        let opt_string = tt.option(string_ty, EnumRepr::Tag { fieldless: false });
        let res_vec_str = tt.result(vec_i32, string_ty);

        let heap_default = HeapPlan::default();
        let heap_native = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: true,
            native_vec_enabled: true,
            ..HeapPlan::default()
        };
        let cx_utf16 = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap_default,
            bstr: false,
            fat_str: false,
        };
        let cx_bstr = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap_native,
            bstr: true,
            fat_str: false,
        };

        // Identity-only signature under UTF-16 emits zero wrapper (None).
        let id_sig = Signature {
            arguments: vec![i32_ty, str_ref],
            result: bool_ty,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        assert!(!needs_js_export_wrapper(&cx_utf16, &id_sig));
        assert!(build_js_export_wrapper(&cx_utf16, "id_fn", "id_fn$rs", &id_sig, None).is_none());

        // Under `js-str=bytes`, the `&str` parameter requires one thin wrapper with `__rt.bstr_in`.
        assert!(needs_js_export_wrapper(&cx_bstr, &id_sig));
        let bstr_id_decl = build_js_export_wrapper(&cx_bstr, "id_fn", "id_fn$rs", &id_sig, None)
            .expect("bstr wrapper emitted");
        let bstr_id_js = jsast::stmt_to_string(&bstr_id_decl);
        assert!(
            bstr_id_js.contains("function id_fn(a0, a1)"),
            "{bstr_id_js}"
        );
        assert!(
            bstr_id_js.contains("id_fn$rs(a0, __rt.bstr_in(a1))"),
            "{bstr_id_js}"
        );

        // `fn render_markdown(&str) -> String` (npm-markdown shape):
        // UTF-16 leaves `&str` untouched and converts return `String` via `__rt.bytes_str`.
        let md_sig = Signature {
            arguments: vec![str_ref],
            result: string_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let md_utf16 = jsast::stmt_to_string(
            &build_js_export_wrapper(
                &cx_utf16,
                "render_markdown",
                "render_markdown$rs",
                &md_sig,
                None,
            )
            .expect("utf16 wrapper"),
        );
        assert!(md_utf16.contains("render_markdown$rs(a0)"), "{md_utf16}");
        assert!(md_utf16.contains("__rt.bytes_str"), "{md_utf16}");

        // Under `bstr + native_string`, one wrapper does BOTH `bstr_in` and `bstr_out` with zero UTF-16 helpers.
        let md_bstr = jsast::stmt_to_string(
            &build_js_export_wrapper(
                &cx_bstr,
                "render_markdown",
                "render_markdown$rs",
                &md_sig,
                None,
            )
            .expect("bstr wrapper"),
        );
        assert!(
            md_bstr.contains("__rt.bstr_out(render_markdown$rs(__rt.bstr_in(a0)).s)"),
            "{md_bstr}"
        );
        assert!(!md_bstr.contains("str_bytes"), "{md_bstr}");
        assert!(!md_bstr.contains("bytes_str"), "{md_bstr}");

        // Complex `fn(Option<String>) -> Result<Vec<i32>, String>` wrapper unwraps Ok / throws Err.
        let complex_sig = Signature {
            arguments: vec![opt_string],
            result: res_vec_str,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let complex_js = jsast::stmt_to_string(
            &build_js_export_wrapper(
                &cx_bstr,
                "parse_items",
                "parse_items$rs",
                &complex_sig,
                None,
            )
            .expect("complex wrapper"),
        );
        assert!(complex_js.contains("parse_items$rs("), "{complex_js}");
        assert!(complex_js.contains("throw "), "{complex_js}");
    }

    #[test]
    fn box_and_recursive_expr_tree_depth_25_roundtrip_in_node() {
        let mut tt = TestTypes::new();
        let i32_ty = tt.int(true, 32);
        let unit_ty = tt.unit();
        let box_unit = tt.box_ty(unit_ty);

        // Self-recursive `enum ExprTree { Lit(i32), Neg(Box<ExprTree>), Add(Box<ExprTree>, Box<ExprTree>) }`.
        let expr_id = tt.id();
        let expr_def = tt.def();
        let box_expr = tt.box_ty(expr_id);
        let s_lit = tt.interns.intern_str("Lit");
        let s_neg = tt.interns.intern_str("Neg");
        let s_add = tt.interns.intern_str("Add");
        let s_0 = tt.interns.intern_str("_0");
        let s_1 = tt.interns.intern_str("_1");
        tt.insert(TypeDescriptor {
            id: expr_id,
            name: None,
            kind: TypeKind::Adt {
                def: expr_def,
                args: Vec::new(),
                form: NominalForm::Enum,
                variants: vec![
                    VariantDescriptor {
                        name: s_lit,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: i32_ty,
                            offset: 0,
                        }],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: s_neg,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: box_expr,
                            offset: 0,
                        }],
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: s_add,
                        fields: vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: box_expr,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_1),
                                ty: box_expr,
                                offset: 4,
                            },
                        ],
                        logical_discr: 2,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            layout: LayoutFacts {
                size: Some(12),
                align: Some(4),
                sized: true,
                needs_drop: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: expr_id,
                unsized_tail: None,
                enum_repr: Some(EnumRepr::Tag { fieldless: false }),
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

        let sig = Signature {
            arguments: vec![expr_id],
            result: expr_id,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let zst_sig = Signature {
            arguments: vec![box_unit],
            result: box_unit,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };

        let mut script = String::new();
        for (label, typed_heap) in [("typed", true), ("raw", false)] {
            let heap = HeapPlan {
                typed_heap_enabled: typed_heap,
                native_vec_enabled: typed_heap,
                native_string_enabled: typed_heap,
                ..HeapPlan::default()
            };
            let cx = BoundaryCx {
                table: &tt.interns.types,
                interns: &tt.interns,
                heap: &heap,
                bstr: typed_heap,
                fat_str: false,
            };
            let mut pool = MarshalPool::new();
            pool.record_signature(&cx, &sig);
            pool.record_signature(&cx, &zst_sig);
            let export_name = format!("roundtrip_{label}");
            let inner_name = format!("inner_{label}");
            let decl = build_js_export_wrapper_with_pool(
                &cx,
                &export_name,
                &inner_name,
                &sig,
                None,
                &mut pool,
            )
            .expect("recursive ExprTree wrapper emitted");
            let zst_name = format!("zst_{label}");
            let zst_inner = format!("zst_inner_{label}");
            let zst_decl = build_js_export_wrapper_with_pool(
                &cx, &zst_name, &zst_inner, &zst_sig, None, &mut pool,
            )
            .expect("Box<()> wrapper emitted");
            let helpers = pool.take_helpers();
            assert!(
                helpers.iter().any(|(n, _)| n.starts_with("$m_in_")),
                "expected recursive JS->Rust helper for ExprTree ({label})"
            );
            assert!(
                helpers.iter().any(|(n, _)| n.starts_with("$m_out_")),
                "expected recursive Rust->JS helper for ExprTree ({label})"
            );
            let mut helpers_js = String::new();
            for (_, h) in &helpers {
                helpers_js.push_str(&jsast::stmt_to_string(h));
                helpers_js.push('\n');
            }
            script.push_str(&format!(
                "(() => {{\n\
                 {helpers_js}\n\
                 function {inner_name}(e) {{\n\
                   // Verify internal Box<ExprTree> representation: slot {{$b, $o}} and (in raw mode) _blocks entry.\n\
                   function checkBox(p) {{\n\
                     assert.strictEqual(typeof p, 'object');\n\
                     assert.ok(Array.isArray(p.$b));\n\
                     assert.strictEqual(p.$o, 0);\n\
                     if (!{typed_heap}) {{\n\
                       const meta = __rt._blocks.get(p.$b);\n\
                       assert.ok(meta, 'raw mode Box must be registered in __rt._blocks');\n\
                       assert.strictEqual(meta.es, 12);\n\
                       assert.strictEqual(meta.fresh, false);\n\
                     }}\n\
                   }}\n\
                   let cur = e;\n\
                   let depth = 0;\n\
                   while (cur.TAG !== 'Lit') {{\n\
                     depth++;\n\
                     if (cur.TAG === 'Neg') {{ checkBox(cur._0); cur = cur._0.$b[cur._0.$o]; }}\n\
                     else if (cur.TAG === 'Add') {{ checkBox(cur._0); checkBox(cur._1); cur = cur._1.$b[cur._1.$o]; }}\n\
                   }}\n\
                   assert.strictEqual(depth, 26);\n\
                   return e;\n\
                 }}\n\
                 function {zst_inner}(p) {{ assert.strictEqual(p, 1); return p; }}\n\
                 {}\n\
                 {}\n\
                 let tree = {{ TAG: 'Lit', _0: 7 }};\n\
                 for (let i = 0; i < 26; i++) {{\n\
                   tree = (i % 2 === 0)\n\
                     ? {{ TAG: 'Neg', _0: tree }}\n\
                     : {{ TAG: 'Add', _0: {{ TAG: 'Lit', _0: i }}, _1: tree }};\n\
                 }}\n\
                 const out = {export_name}(tree);\n\
                 assert.deepStrictEqual(out, tree);\n\
                 assert.strictEqual({zst_name}(undefined), undefined);\n\
                 }})();\n",
                jsast::stmt_to_string(&decl),
                jsast::stmt_to_string(&zst_decl),
            ));
        }
        run_node_script(&script);
    }

    #[test]
    fn set_entries_std_hashset_and_host_hashset_roundtrip_in_node() {
        let mut tt = TestTypes::new();
        let u8_ty = tt.int(false, 8);
        let u32_ty = tt.int(false, 32);
        let i32_ty = tt.int(true, 32);
        let u64_ty = tt.int(false, 64);
        let usize_ty = tt.int(false, 32);
        let unit = tt.unit();
        let str_ty = tt.string(u8_ty, usize_ty, unit);

        let js_set_str = tt.set_entries("JsSetEntries", str_ty, usize_ty, unit);
        let js_bset_i32 = tt.set_entries("JsBTreeSetEntries", i32_ty, usize_ty, unit);
        let std_hs_str = tt.std_hash_set(
            str_ty,
            u64_ty,
            usize_ty,
            unit,
            EnumRepr::Tag { fieldless: false },
        );
        let tag_bag = tt.plain_struct("TagBag", &[("owner", str_ty), ("tags", std_hs_str)]);
        let host_hs_str = tt.mires_js_hash_set(str_ty, u32_ty);

        let heap_native = HeapPlan {
            typed_heap_enabled: true,
            native_vec_enabled: true,
            native_string_enabled: true,
            ..HeapPlan::default()
        };
        let cx_bstr = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap_native,
            bstr: true,
            fat_str: false,
        };

        let set_str_sig = Signature {
            arguments: vec![js_set_str],
            result: js_set_str,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let set_i32_sig = Signature {
            arguments: vec![js_bset_i32],
            result: js_bset_i32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let bag_sig = Signature {
            arguments: Vec::new(),
            result: tag_bag,
            abi: AbiSignature::default(),
        };
        let host_sig = Signature {
            arguments: Vec::new(),
            result: host_hs_str,
            abi: AbiSignature::default(),
        };

        let d_str = build_js_export_wrapper(&cx_bstr, "echo_set_str", "id_rs", &set_str_sig, None)
            .expect("set_str wrapper");
        let d_i32 = build_js_export_wrapper(&cx_bstr, "echo_set_i32", "id_rs", &set_i32_sig, None)
            .expect("set_i32 wrapper");
        let d_bag = build_js_export_wrapper(&cx_bstr, "get_bag", "bag_rs", &bag_sig, None)
            .expect("bag wrapper");
        let d_host = build_js_export_wrapper(&cx_bstr, "get_host_set", "host_rs", &host_sig, None)
            .expect("host_set wrapper");

        let js = format!(
            "function id_rs(x) {{ return x; }}\n\
             function bag_rs() {{\n\
               return {{\n\
                 owner: {{ s: __rt.bstr_in('alice'), cap: 5 }},\n\
                 tags: {{\n\
                   map: {{\n\
                     slots: {{\n\
                       buf: [\n\
                         {{ TAG: 'Empty' }},\n\
                         {{ TAG: 'Occupied', hash: 1n, key: {{ s: __rt.bstr_in('__proto__'), cap: 9 }}, value: undefined }},\n\
                         {{ TAG: 'Tombstone' }},\n\
                         {{ TAG: 'Occupied', hash: 2n, key: {{ s: __rt.bstr_in('rust🦀'), cap: 8 }}, value: undefined }}\n\
                       ],\n\
                       len: 4\n\
                     }},\n\
                     len: 2, tombstones: 1, hash_builder: undefined\n\
                   }}\n\
                 }}\n\
               }};\n\
             }}\n\
             function host_rs() {{\n\
               const m = new Map();\n\
               m.set(__rt.bstr_in('alpha'), true);\n\
               m.set(__rt.bstr_in('βeta'), true);\n\
               return m;\n\
             }}\n\
             {}\n{}\n{}\n{}\n\
             const s1 = echo_set_str(new Set(['__proto__', 'hello 🌍']));\n\
             assert.ok(s1 instanceof Set);\n\
             assert.deepStrictEqual(Array.from(s1), ['__proto__', 'hello 🌍']);\n\
             const s1Arr = echo_set_str(['from-array']);\n\
             assert.deepStrictEqual(Array.from(s1Arr), ['from-array']);\n\
             assert.strictEqual(echo_set_str(null).size, 0);\n\
             const s2 = echo_set_i32(new Set([-5, 0, 42]));\n\
             assert.ok(s2 instanceof Set);\n\
             assert.deepStrictEqual(Array.from(s2), [-5, 0, 42]);\n\
             const bag = get_bag();\n\
             assert.strictEqual(bag.owner, 'alice');\n\
             assert.ok(bag.tags instanceof Set);\n\
             assert.deepStrictEqual(Array.from(bag.tags), ['__proto__', 'rust🦀']);\n\
             const hs = get_host_set();\n\
             assert.ok(hs instanceof Set);\n\
             assert.deepStrictEqual(Array.from(hs), ['alpha', 'βeta']);\n",
            jsast::stmt_to_string(&d_str),
            jsast::stmt_to_string(&d_i32),
            jsast::stmt_to_string(&d_bag),
            jsast::stmt_to_string(&d_host),
        );
        run_node_script(&js);
    }

    #[test]
    fn shared_marshal_pool_deduplicates_helpers_across_exports() {
        let mut tt = TestTypes::new();
        let u8_ty = tt.int(false, 8);
        let usize_ty = tt.int(false, 32);
        let unit = tt.unit();
        let str_ty = tt.string(u8_ty, usize_ty, unit);
        let vec_str = tt.vec(str_ty, usize_ty, unit);
        let user = tt.plain_struct("UserRecord", &[("name", str_ty), ("tags", vec_str)]);

        let heap = HeapPlan {
            typed_heap_enabled: true,
            native_vec_enabled: true,
            native_string_enabled: true,
            ..HeapPlan::default()
        };
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap,
            bstr: true,
            fat_str: false,
        };
        let sig = Signature {
            arguments: vec![user],
            result: user,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };

        let mut pool = MarshalPool::new();
        pool.record_signature(&cx, &sig);
        pool.record_signature(&cx, &sig);
        pool.record_signature(&cx, &sig);
        let w1 = build_js_export_wrapper_with_pool(&cx, "export_a", "id_rs", &sig, None, &mut pool)
            .expect("export_a");
        let w2 = build_js_export_wrapper_with_pool(&cx, "export_b", "id_rs", &sig, None, &mut pool)
            .expect("export_b");
        let w3 = build_js_export_wrapper_with_pool(&cx, "export_c", "id_rs", &sig, None, &mut pool)
            .expect("export_c");
        let helpers = pool.take_helpers();
        let in_helpers: Vec<_> = helpers
            .iter()
            .filter(|(n, _)| n.starts_with("$m_in_"))
            .collect();
        let out_helpers: Vec<_> = helpers
            .iter()
            .filter(|(n, _)| n.starts_with("$m_out_"))
            .collect();
        // `UserRecord` (shared across 3 exports) + `String` (shared across `name` and `tags`) ->
        // 2 JS->Rust helpers total across all 3 exports; 1 Rust->JS helper (`UserRecord`, since
        // native `String` Rust->JS is a tiny inline `__rt.bstr_out(v.s)`).
        assert_eq!(
            in_helpers.len(),
            2,
            "JS->Rust helpers deduplicated across all 3 exports"
        );
        assert_eq!(
            out_helpers.len(),
            1,
            "Rust->JS helper deduplicated across all 3 exports"
        );

        let w1_js = jsast::stmt_to_string(&w1);
        let w2_js = jsast::stmt_to_string(&w2);
        let w3_js = jsast::stmt_to_string(&w3);
        for w_js in [&w1_js, &w2_js, &w3_js] {
            assert!(w_js.contains("$m_in_0("), "{w_js}");
            assert!(w_js.contains("$m_out_0("), "{w_js}");
        }

        let mut script = String::from("function id_rs(x) { return x; }\n");
        for (_, h) in &helpers {
            script.push_str(&jsast::stmt_to_string(h));
            script.push('\n');
        }
        script.push_str(&w1_js);
        script.push('\n');
        script.push_str(&w2_js);
        script.push('\n');
        script.push_str(&w3_js);
        script.push_str(
            "\nconst input = { name: 'ada', tags: ['a', 'b'] };\n\
             assert.deepStrictEqual(export_a(input), input);\n\
             assert.deepStrictEqual(export_b(input), input);\n\
             assert.deepStrictEqual(export_c(input), input);\n",
        );
        run_node_script(&script);
    }
}
