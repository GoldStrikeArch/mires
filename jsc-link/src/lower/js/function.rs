//! One item as a top level declaration: a function (`base.rs::codegen_fn` and `codegen_body`),
//! a `static` (`base.rs::codegen_static`), or a vtable (`vtable.rs`).

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap, HashSet};

use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::item::JsName;
use rcgjs_object::jir::decline::{Decline, OpClass};
use rcgjs_object::jir::repr::Func;
use rcgjs_object::jir::semantic::{BodyKind, BodySemantic, VtableEntry};
use rcgjs_object::jsast::{self, Expr, Stmt};
use rcgjs_object::ptr;
use structurizer::Region;

use crate::opts::OptimizerPass;

use super::super::plan::{BlockPayload, Plan, RScrut};
use super::super::{LowerInput, LoweredItem};
use super::{decline, emit, fn_opt, value, JsCx, ProgramPlans};

pub(crate) use super::fn_opt::fold_bstr_in_bytes_decl;
#[allow(
    unused_imports,
    reason = "re-exported for crate-internal and test callers"
)]
pub(crate) use super::fn_opt::fold_bstr_in_bytes_stmts;
#[cfg(test)]
pub(super) use super::fn_opt::fuse_local_bytes_str;
#[allow(
    unused_imports,
    reason = "re-exported for sibling lowering modules and tests"
)]
pub(super) use super::fn_opt::{
    cse_slice_loads, fold_offset_slot_derefs, fold_sfp_deref_only, fold_zero_offset_arith,
    fuse_local_bytes_str_with,
};

/// MIR-derived per-function type and ownership facts passed into downstream JS AST passes
/// (`loop_opt`, `i64_pair`) through a scoped thread-local without widening external pass APIs.
#[derive(Clone, Debug, Default)]
pub(super) struct LoweringFacts {
    /// Formal JS params for `&[u32; N]`/`&mut [u32; N]` or flat `&[u32]`/`&mut [u32]` `$buf`
    /// parameters. Because small or non-uniform array literals lower to plain JS `Array`s while
    /// repeated/Vec buffers use `Uint32Array`, demoting writes requires a cold
    /// `!ArrayBuffer.isView(p)` normalization guard at function exits.
    pub(super) u32_slice_params: HashSet<String>,
    /// Formal JS params for `&[i32; N]`/`&mut [i32; N]` or flat `&[i32]`/`&mut [i32]` `$buf`.
    pub(super) i32_slice_params: HashSet<String>,
    /// Formal JS params for unflattened fat `{ $b, $o, $l }` `&[u32]`/`&mut [u32]` slices.
    pub(super) u32_fat_slice_params: HashSet<String>,
    /// Formal JS params for unflattened fat `{ $b, $o, $l }` `&[i32]`/`&mut [i32]` slices.
    pub(super) i32_fat_slice_params: HashSet<String>,
    /// Formal JS params for guaranteed TypedArray-backed `NativeVec<u32|i32>` (`p.buf` is always
    /// a `Uint32Array`/`Int32Array`, never a plain JS `Array`).
    pub(super) ta_i32_u32_vec_params: HashSet<String>,
    /// Owned (by-value) `NativeVec<T>` formal JS params -> TypedArray suffix (`"u8"`, `"u32"`, ...).
    pub(super) owned_ta_native_vec_params: HashMap<String, &'static str>,
    /// Formal JS params known by MIR to be unsigned 32-bit-or-narrower integers (`u8`..`usize`).
    pub(super) u32_int_params: HashSet<String>,
    /// Formal JS params known by MIR to be signed 32-bit-or-narrower integers (`i8`..`isize`).
    pub(super) i32_int_params: HashSet<String>,
    /// True when no `i64`/`i128`/`u128` type appears anywhere in this function's signature,
    /// values, or cells — so every `BigInt` value is already canonical unsigned `u64` (`[0, 2^64)`).
    pub(super) all_bigints_u64: bool,
    /// Dual of `all_bigints_u64`: no `u64`/`u128`/`i128` in this function, so every `BigInt` is
    /// canonical signed `i64`.
    pub(super) all_bigints_i64: bool,
    /// Struct field names whose type across the function's type table is exclusively `u64`.
    pub(super) u64_only_fields: HashSet<String>,
    /// Struct field names whose type across the function's type table is exclusively `i64`.
    pub(super) i64_only_fields: HashSet<String>,
    /// Formal JS params proven to hold canonical `u64` `BigInt` values.
    pub(super) u64_bigint_params: HashSet<String>,
    /// Formal JS params proven to hold canonical `i64` `BigInt` values.
    pub(super) i64_bigint_params: HashSet<String>,
}

thread_local! {
    static CURRENT_LOWERING_FACTS: RefCell<LoweringFacts> = RefCell::new(LoweringFacts::default());
    static INLINE_SIZING_PROBE: Cell<bool> = const { Cell::new(false) };
}

struct InlineSizingProbeGuard(bool);

impl Drop for InlineSizingProbeGuard {
    fn drop(&mut self) {
        INLINE_SIZING_PROBE.with(|slot| slot.set(self.0));
    }
}

/// Runs `f` with the thread-local inline-sizing probe flag enabled, restoring the previous state
/// even if `f` unwinds.
///
/// Used exclusively by [`crate::plan::cost::measure_inline_item`] so throwaway inliner byte-sizing
/// probes skip post-AST cleanups that do not affect inlining decisions while leaving physical ABI
/// screening (`plan::cost::lower_item`), Phase C final lowering, and direct lowering unit tests
/// completely untouched.
pub(crate) fn with_inline_sizing_probe<R>(f: impl FnOnce() -> R) -> R {
    let prev = INLINE_SIZING_PROBE.with(|slot| slot.replace(true));
    let _guard = InlineSizingProbeGuard(prev);
    f()
}

fn is_inline_sizing_probe() -> bool {
    INLINE_SIZING_PROBE.with(Cell::get)
}

struct LoweringFactsGuard(LoweringFacts);

impl Drop for LoweringFactsGuard {
    fn drop(&mut self) {
        let prev = std::mem::take(&mut self.0);
        CURRENT_LOWERING_FACTS.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

/// Executes `f` with `facts` installed as the thread-local [`LoweringFacts`], restoring the prior
/// value even if `f` unwinds.
pub(super) fn with_lowering_facts<R>(facts: LoweringFacts, f: impl FnOnce() -> R) -> R {
    let prev =
        CURRENT_LOWERING_FACTS.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), facts));
    let _guard = LoweringFactsGuard(prev);
    f()
}

/// Reads the thread-local [`LoweringFacts`] active during post-lowering AST optimization.
pub(super) fn with_current_lowering_facts<R>(f: impl FnOnce(&LoweringFacts) -> R) -> R {
    CURRENT_LOWERING_FACTS.with(|slot| f(&slot.borrow()))
}

struct LoweredParams {
    params: Vec<String>,
    formal_param_names: HashSet<String>,
    param_names: HashSet<String>,
    unpacked_i64_params: Vec<(String, String, String)>,
}

struct LoweredBody {
    body: Vec<Stmt>,
    declarations: Vec<(String, Option<Expr>)>,
    local_names: HashSet<String>,
}

/// Lowers a function body whose SSA form, plan and region tree are in hand.
#[allow(
    dead_code,
    reason = "public lowering entrypoint used by unit tests and probes"
)]
pub fn lower(
    input: &LowerInput<'_>,
    func: &Func,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
) -> Result<LoweredItem, Decline> {
    lower_with_ascii(input, func, plan, region, None)
}

/// [`lower`] carrying whole-program ASCII provenance facts (`js-str=bytes`).
pub fn lower_with_ascii(
    input: &LowerInput<'_>,
    func: &Func,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
    ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'_>>,
) -> Result<LoweredItem, Decline> {
    lower_with_plans(input, func, plan, region, ascii, None)
}

/// [`lower`] carrying whole-program ASCII provenance facts and SoA `Vec` plan.
pub fn lower_with_plans(
    input: &LowerInput<'_>,
    func: &Func,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
    ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'_>>,
    soa: Option<&crate::plan::soa_vec::SoaPlan>,
) -> Result<LoweredItem, Decline> {
    let physical = input
        .abi
        .and_then(|abi| abi.target_signature(input.name, func.item));
    if let Some(lowered) = try_lower_noop_drop_glue(input, func) {
        return Ok(lowered);
    }
    match input.body.semantic {
        BodySemantic::JsExportOut => return lower_js_export_out(input, func),
        BodySemantic::JsMarshalToJs => return lower_js_marshal_to_js(input, func),
        BodySemantic::JsMarshalFromJs => return lower_js_marshal_from_js(input, func),
        BodySemantic::JsCodecToJs => return lower_js_codec_to_js(input, func),
        BodySemantic::JsCodecFromJs => return lower_js_codec_from_js(input, func),
        _ => {}
    }
    if input.body.semantic
        == BodySemantic::Standard(rcgjs_object::jir::semantic::StandardOperation::SliceSort)
    {
        if let Some(lowered) = try_lower_slice_sort(input, func, physical)? {
            return Ok(lowered);
        }
    }
    let mut cx = crate::profile::time("js_emit.build_cx", || {
        build_js_cx(input, func, plan, physical, ascii, soa)
    });
    let mut lowered_params = setup_flat_abi_params(&mut cx, input, func, plan, physical)?;
    let mut lowered_body = crate::profile::time("js_emit.emit_body", || {
        lower_body_regions(
            &mut cx,
            plan,
            region,
            &lowered_params.formal_param_names,
            &lowered_params.param_names,
            std::mem::take(&mut lowered_params.unpacked_i64_params),
        )
    })?;
    apply_local_post_passes(&cx, input, &mut lowered_body);
    crate::profile::time("js_emit.build_decl", || {
        build_function_decl(&mut cx, input, func, plan, lowered_params, lowered_body)
    })
}

fn try_lower_noop_drop_glue(input: &LowerInput<'_>, func: &Func) -> Option<LoweredItem> {
    let heap = input.heap?;
    let BodySemantic::DropGlue(ty) = input.body.semantic else {
        return None;
    };
    let is_noop_str = heap.native_string_enabled
        && input.table.get(ty).is_some_and(|d| {
            d.meta.candidate == rcgjs_object::jir::types::RepresentationCandidate::String
        });
    let is_noop_vec = heap.native_vec_enabled
        && !heap.non_rc_raw_alloc_reachable
        && crate::analysis::heap::is_direct_global_vec_ty(input.table, ty)
        && !crate::analysis::heap::ty_effectively_needs_drop(
            input.table,
            ty,
            heap.native_string_enabled,
            true,
        );
    if !is_noop_str && !is_noop_vec {
        return None;
    }
    let params: Vec<String> = (0..func.params.len()).map(|i| format!("$p{i}")).collect();
    let decl = jsast::function(input.name.as_str(), params, Vec::new());
    Some(LoweredItem {
        decl,
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        loc: None,
        names: Vec::new(),
        dts: None,
        js_alloc_origins: Vec::new(),
        bigints: BTreeSet::new(),
        hoisted_consts: std::collections::BTreeMap::new(),
    })
}

/// Shared lowering driver for single-argument compiler-synthesized boundary marshaling helpers
/// (`BodySemantic::{JsExportOut, JsMarshalToJs, JsMarshalFromJs}`).
fn lower_boundary_helper(
    input: &LowerInput<'_>,
    build_body: impl FnOnce(&super::export_boundary::BoundaryCx<'_>, &str) -> Vec<Stmt>,
) -> Result<LoweredItem, Decline> {
    let default_heap = crate::analysis::heap::HeapPlan::default();
    let boundary = super::export_boundary::BoundaryCx {
        table: input.table,
        interns: input.interns,
        heap: input.heap.unwrap_or(&default_heap),
        bstr: !input.fat_str && crate::lower::bstr::enabled_for(input.opts),
        fat_str: input.fat_str,
    };
    let param = "$p0".to_owned();
    let body = build_body(&boundary, &param);
    let decl = jsast::function(input.name.as_str(), vec![param], body);
    finish(
        input,
        decl,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        input.bigints,
        &HashSet::new(),
        &LoweringFacts::default(),
        true,
        std::collections::BTreeMap::new(),
    )
}

/// Directly lowers an internal `BodySemantic::JsExportOut` helper (`link_section =
/// "rcgjs.export.out.v1"`) emitted by `#[js_export] async fn`, replacing its dummy MIR body with
/// Rust→JS return marshaling (and `Result` unwrap/throw) before any MIR lowering runs.
fn lower_js_export_out(input: &LowerInput<'_>, func: &Func) -> Result<LoweredItem, Decline> {
    let Some(&value_ty) = func.sig.arguments.first() else {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsExportOut function must take one argument",
        ));
    };
    lower_boundary_helper(input, |boundary, param| {
        super::export_boundary::lower_export_out_body(boundary, param, value_ty)
    })
}

/// Directly lowers an internal `BodySemantic::JsMarshalToJs` intrinsic (`link_section =
/// "rcgjs.export.tojs.v1"`) backing `mires::marshal_to_js`, replacing its dummy MIR body with
/// Rust→JS value marshaling via `MarshalPool` (preserving `Result<T, E>` as a tagged value).
fn lower_js_marshal_to_js(input: &LowerInput<'_>, func: &Func) -> Result<LoweredItem, Decline> {
    let Some(&value_ty) = func.sig.arguments.first() else {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsMarshalToJs function must take one argument",
        ));
    };
    lower_boundary_helper(input, |boundary, param| {
        super::export_boundary::lower_marshal_to_js_body(boundary, param, value_ty)
    })
}

/// Directly lowers an internal `BodySemantic::JsMarshalFromJs` intrinsic (`link_section =
/// "rcgjs.export.fromjs.v1"`) backing `mires::marshal_from_js`, replacing its dummy MIR body with
/// JS→Rust value marshaling via `MarshalPool`.
fn lower_js_marshal_from_js(input: &LowerInput<'_>, func: &Func) -> Result<LoweredItem, Decline> {
    if func.sig.arguments.is_empty() {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsMarshalFromJs function must take one argument",
        ));
    }
    let ret_ty = func.sig.result;
    lower_boundary_helper(input, |boundary, param| {
        super::export_boundary::lower_marshal_from_js_body(boundary, param, ret_ty)
    })
}

/// Directly lowers a compiler-driven `#[derive(ToJs)]` method (`BodySemantic::JsCodecToJs`,
/// `fn to_js(&self) -> JsValue`), replacing its fallback Rust MIR body with `MarshalPool`
/// lowering under `WireStyle::JsonCodec`.
fn lower_js_codec_to_js(input: &LowerInput<'_>, func: &Func) -> Result<LoweredItem, Decline> {
    let Some(&value_ty) = func.sig.arguments.first() else {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsCodecToJs function must take one argument",
        ));
    };
    lower_boundary_helper(input, |boundary, param| {
        super::export_boundary::lower_codec_to_js_body(boundary, param, value_ty)
    })
}

/// Directly lowers a compiler-driven `#[derive(FromJs)]` method (`BodySemantic::JsCodecFromJs`,
/// `fn from_js(value: JsValue) -> Result<T, JsDecodeError>`), replacing its fallback Rust MIR
/// body with `MarshalPool` lowering under `WireStyle::JsonCodec`.
fn lower_js_codec_from_js(input: &LowerInput<'_>, func: &Func) -> Result<LoweredItem, Decline> {
    if func.sig.arguments.is_empty() {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsCodecFromJs function must take one argument",
        ));
    }
    let default_heap = crate::analysis::heap::HeapPlan::default();
    let boundary = super::export_boundary::BoundaryCx {
        table: input.table,
        interns: input.interns,
        heap: input.heap.unwrap_or(&default_heap),
        bstr: !input.fat_str && crate::lower::bstr::enabled_for(input.opts),
        fat_str: input.fat_str,
    };
    let param = "$p0".to_owned();
    let Some(body) =
        super::export_boundary::lower_codec_from_js_body(&boundary, &param, func.sig.result)
    else {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsCodecFromJs return type must be Result<T, JsDecodeError>",
        ));
    };
    let decl = jsast::function(input.name.as_str(), vec![param], body);
    finish(
        input,
        decl,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        input.bigints,
        &HashSet::new(),
        &LoweringFacts::default(),
        true,
        std::collections::BTreeMap::new(),
    )
}

fn build_js_cx<'a>(
    input: &LowerInput<'a>,
    func: &'a Func,
    plan: &'a Plan,
    physical: Option<&'a crate::plan::abi_flat::FlatSig>,
    ascii: Option<crate::analysis::ascii::FuncAsciiFacts<'a>>,
    soa: Option<&'a crate::plan::soa_vec::SoaPlan>,
) -> JsCx<'a> {
    JsCx::with_plans(
        func,
        plan,
        input.table,
        input.interns,
        input.opts,
        input.summary,
        ProgramPlans {
            origins: input.origins,
            items: input.items,
            drop_glue: input.drop_glue,
            vtables: input.vtables,
            spills: input.spills,
            abi: input.abi,
            target_abi: physical,
            call_retargets: input.call_retargets,
            hoists_bigints: input.bigints.is_some(),
            byte_views: input.byte_views,
            heap: input.heap,
            soa,
            nested_clone: input.nested_clone,
            ascii,
            fat_str: input.fat_str,
            track_alloc_origins: input.final_lowering && input.opts.needs_lane_telemetry(),
            track_panic_unwind: input.track_panic_unwind,
        },
    )
}

/// Binds physical slice/slot locals and expands flat direct-call ABI parameters (`base.rs::params`),
/// then verifies every `ByteStrParam` parameter survived `byte_view_analysis`.
fn setup_flat_abi_params(
    cx: &mut JsCx<'_>,
    input: &LowerInput<'_>,
    func: &Func,
    plan: &Plan,
    physical: Option<&crate::plan::abi_flat::FlatSig>,
) -> Result<LoweredParams, Decline> {
    let slice_positions = physical.map_or_else(Vec::new, |sig| sig.slice_jir_positions());
    let off_zero_slice_positions =
        physical.map_or_else(Vec::new, |sig| sig.off_zero_slice_jir_positions());
    let byte_str_positions = physical.map_or_else(Vec::new, |sig| sig.byte_str_jir_positions());
    let tagged_positions = physical.map_or_else(Vec::new, |sig| sig.tagged_jir_positions());
    let recursive_positions = physical.map_or_else(Vec::new, |sig| sig.recursive_jir_positions());
    let i64_positions = physical.map_or_else(Vec::new, |sig| sig.i64_pair_jir_positions());

    for value in &plan.physical_slices {
        let Some(name) = cx.name_of(*value) else {
            return Err(decline(
                OpClass::Other,
                format!("physical slice {} has no name in the plan", value.0),
            ));
        };
        cx.bind_expr(
            *value,
            ptr::fat_slice(
                jsast::id(format!("{name}$buf")),
                jsast::id(format!("{name}$off")),
                jsast::id(format!("{name}$len")),
            ),
        );
    }
    for value in &plan.physical_slots {
        let Some(name) = cx.name_of(*value) else {
            return Err(decline(
                OpClass::Other,
                format!("physical slot {} has no name in the plan", value.0),
            ));
        };
        cx.bind_expr(
            *value,
            ptr::slot(
                jsast::id(format!("{name}$buf")),
                jsast::id(format!("{name}$off")),
            ),
        );
    }

    let mut params: Vec<String> = Vec::with_capacity(func.params.len());
    let mut logical_param_names = Vec::new();
    let mut unpacked_i64_params: Vec<(String, String, String)> = Vec::new();
    for (position, param) in func.params.iter().enumerate() {
        let Some(name) = cx.name_of(*param) else {
            return Err(decline(
                OpClass::Other,
                format!("parameter {} has no name in the plan", param.0),
            ));
        };
        let slice = slice_positions.contains(&position)
            || byte_str_positions.iter().any(|&(pos, mode)| {
                pos == position && mode == crate::plan::abi_flat::ByteStrParam::Sub
            });
        if off_zero_slice_positions.contains(&position) {
            let buf = format!("{name}$buf");
            let len = format!("{name}$len");
            params.extend([buf.clone(), len.clone()]);
            logical_param_names.push(name.to_owned());
            cx.bind_expr(
                *param,
                ptr::fat_slice(jsast::id(buf), jsast::num(0), jsast::id(len)),
            );
        } else if slice {
            let buf = format!("{name}$buf");
            let off = format!("{name}$off");
            let len = format!("{name}$len");
            params.extend([buf.clone(), off.clone(), len.clone()]);
            logical_param_names.push(name.to_owned());
            cx.bind_expr(
                *param,
                ptr::fat_slice(jsast::id(buf), jsast::id(off), jsast::id(len)),
            );
        } else if i64_positions.contains(&position) {
            let (lo, hi) = super::i64_pair::pair_names(name);
            params.extend([lo.clone(), hi.clone()]);
            logical_param_names.push(name.to_owned());
            cx.bind_pair(*param, jsast::id(lo), jsast::id(hi));
        } else if let Some((_, shape)) = tagged_positions
            .iter()
            .find(|(tagged_position, _)| *tagged_position == position)
        {
            let tag = format!("{name}$tag");
            let payloads: Vec<String> = (0..shape.fields().saturating_sub(1) as usize)
                .map(|lane| format!("{name}$p{lane}"))
                .collect();
            params.push(tag.clone());
            params.extend(payloads.iter().cloned());
            logical_param_names.push(name.to_owned());
            let Some(value) = value::tagged_product_value(
                input.table,
                input.interns,
                shape,
                jsast::id(tag),
                payloads.into_iter().map(jsast::id).collect(),
            ) else {
                return Err(decline(
                    OpClass::Other,
                    format!(
                        "tagged parameter {} has an unprintable product shape",
                        param.0
                    ),
                ));
            };
            cx.bind_expr(*param, value);
        } else if let Some((_, shape)) = recursive_positions
            .iter()
            .find(|(recursive_position, _)| *recursive_position == position)
        {
            let lanes: Vec<String> = (0..shape.fields() as usize)
                .map(|lane| format!("{name}$p{lane}"))
                .collect();
            params.extend(lanes.iter().cloned());
            logical_param_names.push(name.to_owned());
            let Some(value) = value::recursive_product_value(
                input.table,
                input.interns,
                shape,
                lanes.into_iter().map(jsast::id).collect(),
            ) else {
                return Err(decline(
                    OpClass::Other,
                    format!(
                        "recursive parameter {} has an unprintable product shape",
                        param.0
                    ),
                ));
            };
            cx.bind_expr(*param, value);
        } else if cx.is_i64_ty(cx.ty_of(*param)?) {
            let (lo, hi) = super::i64_pair::pair_names(name);
            params.push(name.to_owned());
            cx.bind_pair(*param, jsast::id(lo.clone()), jsast::id(hi.clone()));
            unpacked_i64_params.push((name.to_owned(), lo, hi));
        } else {
            params.push(name.to_owned());
        }
    }

    let formal_param_names: HashSet<String> = params.iter().cloned().collect();
    cx.set_formal_param_names(formal_param_names.clone());
    let mut param_names: HashSet<String> = formal_param_names.clone();
    param_names.extend(logical_param_names);

    // Fail-closed verification: every `ByteStrParam` parameter promised by `target_abi` MUST
    // survive `byte_view_analysis` with the exact physical mode (`Full => FullSlice`,
    // `Sub => VarSlice`); otherwise decline so the lane retries cleanly.
    for &(pos, bs_mode) in &byte_str_positions {
        let Some(&param) = func.params.get(pos) else {
            return Err(decline(
                OpClass::Other,
                format!("byte_str param position {pos} out of bounds"),
            ));
        };
        let expected = match bs_mode {
            crate::plan::abi_flat::ByteStrParam::Full => super::ByteViewMode::FullSlice,
            crate::plan::abi_flat::ByteStrParam::Sub => super::ByteViewMode::VarSlice,
        };
        if cx.byte_view(param).map(|bv| bv.mode) != Some(expected) {
            return Err(decline(
                OpClass::Other,
                format!("byte_str param {pos} did not survive byte_view_analysis as {expected:?}"),
            ));
        }
    }

    Ok(LoweredParams {
        params,
        formal_param_names,
        param_names,
        unpacked_i64_params,
    })
}

/// Emits the structured region tree, prepends lazy `i64` entry unpacks, and builds the prelude
/// declaration list (`base.rs::codegen_body`).
fn lower_body_regions(
    cx: &mut JsCx<'_>,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
    formal_param_names: &HashSet<String>,
    param_names: &HashSet<String>,
    unpacked_i64_params: Vec<(String, String, String)>,
) -> Result<LoweredBody, Decline> {
    let (mut body, structure_temps) = emit::emit(cx, region)?;
    if let Some(last) = body.iter().rposition(|stmt| !matches!(stmt, Stmt::Loc(_))) {
        if matches!(body[last], Stmt::Return(None)) {
            body.truncate(last);
        }
    }
    let body_mentions_initial = (!unpacked_i64_params.is_empty() || !plan.copy_temps.is_empty())
        .then(|| mentioned_names(&body));
    let mut entry_unpacks = Vec::new();
    let mut unpacked_pair_locals = Vec::new();
    if let Some(mentions) = body_mentions_initial.as_ref() {
        for (canonical, lo, hi) in unpacked_i64_params {
            let uses_lo = mentions.contains(&lo);
            let uses_hi = mentions.contains(&hi);
            if !uses_lo && !uses_hi {
                continue;
            }
            let (lo_expr, hi_expr) = super::i64_pair::unpack_bigint_exprs(jsast::id(canonical));
            if uses_lo {
                entry_unpacks.push(jsast::assign_stmt(jsast::id(lo.clone()), lo_expr));
                unpacked_pair_locals.push(lo);
            }
            if uses_hi {
                entry_unpacks.push(jsast::assign_stmt(jsast::id(hi.clone()), hi_expr));
                unpacked_pair_locals.push(hi);
            }
        }
    }
    if !entry_unpacks.is_empty() {
        entry_unpacks.append(&mut body);
        body = entry_unpacks;
    }

    let mut declarations: Vec<(String, Option<Expr>)> = Vec::new();
    let mut declared: HashSet<String> = HashSet::new();
    for v in &plan.declared_order {
        let Some(name) = cx.name_of(*v) else {
            return Err(decline(
                OpClass::Other,
                format!("declared value {} has no name in the plan", v.0),
            ));
        };
        if param_names.contains(name) {
            continue;
        }
        if plan.physical_slices.contains(v) {
            for suffix in ["$buf", "$off", "$len"] {
                let lane = format!("{name}{suffix}");
                if declared.insert(lane.clone()) {
                    declarations.push((lane, None));
                }
            }
        } else if plan.physical_slots.contains(v) {
            for suffix in ["$buf", "$off"] {
                let lane = format!("{name}{suffix}");
                if declared.insert(lane.clone()) {
                    declarations.push((lane, None));
                }
            }
        } else if cx.is_i64_ty(cx.ty_of(*v)?) {
            let (lo, hi) = super::i64_pair::pair_names(name);
            for lane in [lo, hi] {
                if declared.insert(lane.clone()) {
                    declarations.push((lane, None));
                }
            }
        } else if declared.insert(name.to_owned()) {
            declarations.push((name.to_owned(), None));
        }
    }
    for lane in unpacked_pair_locals {
        if declared.insert(lane.clone()) {
            declarations.push((lane, None));
        }
    }
    for (cell, name) in &plan.cell_names {
        if formal_param_names.contains(name) {
            continue;
        }
        if !declared.insert(name.clone()) {
            continue;
        }
        let init = cx.cell_boxed(*cell).then(|| jsast::array(Vec::new()));
        declarations.push((name.clone(), init));
    }
    for name in plan.invoke_names.values().chain(plan.exception_name.iter()) {
        if declared.insert(name.clone()) {
            declarations.push((name.clone(), None));
        }
    }
    for name in &plan.copy_temps {
        if declared.insert(name.clone()) {
            declarations.push((name.clone(), None));
        }
        let (lo, hi) = super::i64_pair::pair_names(name);
        for lane in [lo, hi] {
            if body_mentions_initial
                .as_ref()
                .is_some_and(|mentions| mentions.contains(&lane))
                && declared.insert(lane.clone())
            {
                declarations.push((lane, None));
            }
        }
    }
    declarations.extend(cx.temps().into_iter().map(|name| (name, None)));
    declarations.extend(structure_temps.into_iter().map(|name| (name, None)));
    let mut local_names = declared;
    local_names.extend(param_names.iter().cloned());

    Ok(LoweredBody {
        body,
        declarations,
        local_names,
    })
}

fn apply_local_post_passes(cx: &JsCx<'_>, input: &LowerInput<'_>, lowered_body: &mut LoweredBody) {
    if !super::pass_disabled("fn_opt") {
        fn_opt::run_local_passes(
            &mut lowered_body.body,
            &mut lowered_body.declarations,
            &mut lowered_body.local_names,
            fn_opt::LocalOptConfig {
                ast_dce: input.opts.applies(OptimizerPass::AstDce),
                needs_byte_slice_ref: cx.needs_byte_slice_ref(),
                bstr_enabled: cx.bstr_enabled() && !super::pass_disabled("bstr_opt"),
                cse_slice_loads: input.opts.is_optimized()
                    && !cx.byte_views.raw_byte_derefs
                    && cx.byte_views.elide_scale_scalar,
            },
        );
    }
    if input.opts.queue && !lowered_body.declarations.is_empty() {
        retain_used_declarations(&mut lowered_body.declarations, &lowered_body.body);
    }
}

fn build_function_decl(
    cx: &mut JsCx<'_>,
    input: &LowerInput<'_>,
    func: &Func,
    plan: &Plan,
    lowered_params: LoweredParams,
    lowered_body: LoweredBody,
) -> Result<LoweredItem, Decline> {
    let LoweredParams {
        params,
        formal_param_names,
        ..
    } = lowered_params;
    let LoweredBody {
        body, declarations, ..
    } = lowered_body;
    let mut out = Vec::new();
    if !declarations.is_empty() {
        out.push(jsast::lets(declarations));
    }
    out.extend(body);

    if input.body.semantic == BodySemantic::PanicImpl {
        out = jsast::wrap_panic_impl_body(out);
    }

    let decl = jsast::function(input.name.as_str(), params, out);
    let mut immutable_slices: HashSet<String> = HashSet::new();
    if input.final_lowering {
        for &param in &func.params {
            let Ok(ty) = cx.ty_of(param) else { continue };
            if input.table.pointer_form(ty) != Some(rcgjs_object::jir::types::PointerForm::FatSlice)
                && !(input.fat_str && value::is_const_str_ptr(input.table, ty))
            {
                continue;
            }
            let Some(name) = cx.name_of(param) else {
                continue;
            };
            let is_boxed_param = plan
                .param_cells
                .iter()
                .any(|(cell, p)| *p == param && cx.cell_boxed(*cell));
            if !is_boxed_param && formal_param_names.contains(name) {
                immutable_slices.insert(name.to_owned());
            }
        }
    }
    let (facts, has_bigint_ty) = collect_lowering_facts(cx, input, func, plan, &formal_param_names);
    let allocation_origins = if input.final_lowering && input.opts.needs_lane_telemetry() {
        crate::analysis::js_alloc::Origin::many(
            cx.take_allocation_origins(),
            func,
            input.interns,
            plan,
        )
    } else {
        Vec::new()
    };
    finish(
        input,
        decl,
        plan.source_names.clone(),
        cx.take_zombies(),
        allocation_origins,
        input.bigints,
        &immutable_slices,
        &facts,
        has_bigint_ty,
        cx.take_hoisted_consts(),
    )
}

fn collect_lowering_facts(
    cx: &JsCx<'_>,
    input: &LowerInput<'_>,
    func: &Func,
    plan: &Plan,
    formal_param_names: &HashSet<String>,
) -> (LoweringFacts, bool) {
    use rcgjs_object::jir::types::TypeKind;

    let mut facts = LoweringFacts::default();
    let table = input.table;

    let mut has_u64 = false;
    let mut has_i64 = false;
    let mut has_128 = false;
    let mut observe_ty = |ty: rcgjs_object::jir::semantic::TypeId| {
        if let Some((signed, bits)) = table.int_info(table.peeled(ty)) {
            if bits == 64 {
                if signed {
                    has_i64 = true;
                } else {
                    has_u64 = true;
                }
            } else if bits > 64 {
                has_128 = true;
            }
        }
    };
    for &arg_ty in &func.sig.arguments {
        observe_ty(arg_ty);
    }
    observe_ty(func.sig.result);
    for def in &func.values {
        observe_ty(def.ty);
    }
    for cell in &func.cells {
        observe_ty(cell.ty);
    }
    let has_bigint_ty = has_u64 || has_i64 || has_128;
    facts.all_bigints_u64 = has_u64 && !has_i64 && !has_128;
    facts.all_bigints_i64 = has_i64 && !has_u64 && !has_128;

    // Non-final probes never run `loop_opt` (`with_current_lowering_facts`); they only consult
    // the 4 BigInt fields inside `i64_pair::elide_dead_bigint_unpack_repack_with_table`.
    if !input.final_lowering {
        if has_bigint_ty
            && input.opts.applies(OptimizerPass::AstDce)
            && input.opts.is_optimized()
            && !super::pass_disabled("i64_pair")
        {
            for &param in &func.params {
                let Ok(ty) = cx.ty_of(param) else { continue };
                let Some(name) = cx.name_of(param) else {
                    continue;
                };
                if !formal_param_names.contains(name) || table.is_indirect(ty) {
                    continue;
                }
                let is_boxed_param = plan
                    .param_cells
                    .iter()
                    .any(|(cell, p)| *p == param && cx.cell_boxed(*cell));
                if is_boxed_param {
                    continue;
                }
                match table.int_info(table.peeled(ty)) {
                    Some((false, 64)) => {
                        facts.u64_bigint_params.insert(name.to_owned());
                    }
                    Some((true, 64)) => {
                        facts.i64_bigint_params.insert(name.to_owned());
                    }
                    _ => {}
                }
            }
        }
        return (facts, has_bigint_ty);
    }

    let native_vec_enabled = input.heap.is_some_and(|h| h.native_vec_enabled);

    for &param in &func.params {
        let Ok(ty) = cx.ty_of(param) else { continue };
        let Some(name) = cx.name_of(param) else {
            continue;
        };
        let is_boxed_param = plan
            .param_cells
            .iter()
            .any(|(cell, p)| *p == param && cx.cell_boxed(*cell));
        if is_boxed_param {
            continue;
        }
        let peeled_ty = table.peeled(ty);
        match table.get(peeled_ty).map(|d| &d.kind) {
            Some(TypeKind::Reference { pointee, .. }) => {
                let peeled_pointee = table.peeled(*pointee);
                match table.get(peeled_pointee).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. }) => {
                        if !plan.physical_slots.contains(&param)
                            && !plan.physical_slices.contains(&param)
                            && formal_param_names.contains(name)
                            && !table.is_indirect(*element)
                        {
                            match table.int_info(table.peeled(*element)) {
                                Some((false, 32)) => {
                                    facts.u32_slice_params.insert(name.to_owned());
                                }
                                Some((true, 32)) => {
                                    facts.i32_slice_params.insert(name.to_owned());
                                }
                                _ => {}
                            }
                        }
                    }
                    Some(TypeKind::Slice(elem)) => {
                        if !table.is_indirect(*elem) {
                            let buf_name = format!("{name}$buf");
                            match table.int_info(table.peeled(*elem)) {
                                Some((false, 32)) => {
                                    if formal_param_names.contains(&buf_name) {
                                        facts.u32_slice_params.insert(buf_name);
                                    } else if formal_param_names.contains(name) {
                                        facts.u32_fat_slice_params.insert(name.to_owned());
                                    }
                                }
                                Some((true, 32)) => {
                                    if formal_param_names.contains(&buf_name) {
                                        facts.i32_slice_params.insert(buf_name);
                                    } else if formal_param_names.contains(name) {
                                        facts.i32_fat_slice_params.insert(name.to_owned());
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {
                        if native_vec_enabled
                            && formal_param_names.contains(name)
                            && crate::analysis::heap::is_global_vec_ty(table, *pointee)
                        {
                            if let Some(elem) =
                                crate::analysis::heap::global_vec_elem_ty(table, *pointee)
                            {
                                if matches!(
                                    crate::analysis::heap::native_vec_ta_kind(
                                        table,
                                        input.interns,
                                        elem
                                    ),
                                    Some(4 | 5)
                                ) {
                                    facts.ta_i32_u32_vec_params.insert(name.to_owned());
                                }
                            }
                        }
                    }
                }
            }
            _ => {
                if native_vec_enabled
                    && formal_param_names.contains(name)
                    && crate::analysis::heap::is_direct_global_vec_ty(table, ty)
                {
                    if let Some(elem) = crate::analysis::heap::global_vec_elem_ty(table, ty) {
                        if let Some(kind) =
                            crate::analysis::heap::native_vec_ta_kind(table, input.interns, elem)
                        {
                            facts.owned_ta_native_vec_params.insert(
                                name.to_owned(),
                                super::ast_util::TA_SUFFIXES[kind as usize],
                            );
                            if matches!(kind, 4 | 5) {
                                facts.ta_i32_u32_vec_params.insert(name.to_owned());
                            }
                        }
                    }
                } else if formal_param_names.contains(name) && !table.is_indirect(ty) {
                    match table.int_info(peeled_ty) {
                        Some((false, bits)) if bits <= 32 => {
                            facts.u32_int_params.insert(name.to_owned());
                        }
                        Some((true, bits)) if bits <= 32 => {
                            facts.i32_int_params.insert(name.to_owned());
                        }
                        Some((false, 64)) => {
                            facts.u64_bigint_params.insert(name.to_owned());
                        }
                        Some((true, 64)) => {
                            facts.i64_bigint_params.insert(name.to_owned());
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // `u64_only_fields` / `i64_only_fields` are populated lazily inside
    // `i64_pair::elide_dead_bigint_unpack_repack_with_table` only when the lowered body actually
    // mentions `BigInt` and accesses struct fields, avoiding an O(|TypeTable|) scan per probe.
    (facts, has_bigint_ty)
}

/// Host-delegated lowering for `core::slice::sort::{stable,unstable}::sort`
/// (`StandardOperation::SliceSort`). Replaces the fallback insertion-sort body with a direct call
/// to a monomorphic runtime helper (`__rt.slice_sort_val`, `__rt.slice_sort_ind`, or
/// `__rt.slice_sort_str` for `&str`/`NativeString` under `Ord::lt`), or a bare `return;` for ZST
/// element types.
fn try_lower_slice_sort(
    input: &LowerInput<'_>,
    func: &Func,
    physical: Option<&crate::plan::abi_flat::FlatSig>,
) -> Result<Option<LoweredItem>, Decline> {
    use rcgjs_object::jir::repr::OpKind;
    use rcgjs_object::jir::semantic::{CallSemantic, Callee, StandardOperation};
    use rcgjs_object::jir::types::TypeKind;

    if physical.is_some()
        || func.params.len() != 2
        || func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
    {
        return Ok(None);
    }
    let Some(&slice_ref_ty) = func.sig.arguments.first() else {
        return Ok(None);
    };
    let Some(TypeKind::Reference {
        pointee,
        mutable: true,
    }) = input.table.get(slice_ref_ty).map(|d| &d.kind)
    else {
        return Ok(None);
    };
    let Some(TypeKind::Slice(elem_ty)) = input.table.get(*pointee).map(|d| &d.kind) else {
        return Ok(None);
    };
    let Some(elem_desc) = input.table.get(*elem_ty) else {
        return Ok(None);
    };
    if !elem_desc.layout.sized {
        return Ok(None);
    }
    let params = vec!["_v".to_owned(), "_is_less".to_owned()];
    if elem_desc.layout.zst {
        let decl = jsast::function(input.name.as_str(), params, vec![jsast::ret_void()]);
        return finish(
            input,
            decl,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            input.bigints,
            &HashSet::new(),
            &LoweringFacts::default(),
            true,
            std::collections::BTreeMap::new(),
        )
        .map(Some);
    }
    let mut cmp_target = None;
    'search: for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: Callee::Direct { item, link_name },
                semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                ..
            } = &op.kind
            {
                cmp_target = Some((*item, *link_name));
                break 'search;
            }
        }
    }
    let Some((cmp_item, cmp_link_name)) = cmp_target else {
        return Ok(None);
    };
    let cmp_name = match input.call_retargets.get(&cmp_item) {
        Some(name) => name.as_str().to_owned(),
        None => {
            let Some(name) = input.interns.str(cmp_link_name) else {
                return Ok(None);
            };
            name.to_owned()
        }
    };
    let is_std_lt = func
        .sig
        .arguments
        .get(1)
        .is_some_and(|&cmp_ty| is_standard_partial_ord_lt(input, cmp_ty));
    let is_indirect = input.table.is_indirect(*elem_ty);
    let body = if let Some(ctor) = int_typed_array_ctor(elem_desc).filter(|_| is_std_lt) {
        // Unboxed integer TypedArray fast path: `TypedArray.prototype.sort()` uses numerical
        // ascending order in C++/Torque, which is 100% spec-identical to Rust `Ord::cmp` for all
        // 8/16/32-bit signed and unsigned integer TypedArrays (no NaN / -0). Plain JS arrays or
        // mismatched buffer views fall back cleanly to `__rt.slice_sort_val`.
        let v_off = jsast::member(jsast::id("_v"), rcgjs_object::ptr::OFF);
        let fast_cond = jsast::binary(
            jsast::BinOp::And,
            jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![jsast::id("_b")]),
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::member(jsast::id("_b"), "constructor"),
                jsast::id(ctor),
            ),
        );
        let fast_sort = jsast::method_call(
            jsast::method_call(
                jsast::id("_b"),
                "subarray",
                vec![
                    v_off.clone(),
                    jsast::binary(jsast::BinOp::Add, v_off.clone(), jsast::id("_l")),
                ],
            ),
            "sort",
            Vec::new(),
        );
        let fallback = jsast::rt_call(
            "slice_sort_val",
            vec![
                jsast::id("_b"),
                v_off,
                jsast::id("_l"),
                jsast::id("_is_less"),
                jsast::id(cmp_name),
            ],
        );
        vec![
            jsast::let_("_l", jsast::member(jsast::id("_v"), rcgjs_object::ptr::LEN)),
            jsast::if_(
                jsast::binary(jsast::BinOp::Lt, jsast::id("_l"), jsast::num(2.0)),
                vec![jsast::ret_void()],
            ),
            jsast::let_("_b", jsast::member(jsast::id("_v"), rcgjs_object::ptr::BUF)),
            jsast::if_(
                fast_cond,
                vec![jsast::expr_stmt(fast_sort), jsast::ret_void()],
            ),
            jsast::expr_stmt(fallback),
        ]
    } else if let Some(is_native_str) = str_slice_sort_kind(input, elem_desc).filter(|_| is_std_lt)
    {
        let call = jsast::rt_call(
            "slice_sort_str",
            vec![
                jsast::member(jsast::id("_v"), rcgjs_object::ptr::BUF),
                jsast::member(jsast::id("_v"), rcgjs_object::ptr::OFF),
                jsast::member(jsast::id("_v"), rcgjs_object::ptr::LEN),
                jsast::boolean(is_native_str),
            ],
        );
        vec![jsast::expr_stmt(call)]
    } else if !is_indirect && input.opts.is_optimized() {
        build_monomorphized_direct_slice_sort(&cmp_name)
    } else {
        let helper = if is_indirect {
            "slice_sort_ind"
        } else {
            "slice_sort_val"
        };
        let call = jsast::rt_call(
            helper,
            vec![
                jsast::member(jsast::id("_v"), rcgjs_object::ptr::BUF),
                jsast::member(jsast::id("_v"), rcgjs_object::ptr::OFF),
                jsast::member(jsast::id("_v"), rcgjs_object::ptr::LEN),
                jsast::id("_is_less"),
                jsast::id(cmp_name),
            ],
        );
        vec![jsast::expr_stmt(call)]
    };
    let decl = jsast::function(input.name.as_str(), params, body);
    finish(
        input,
        decl,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        input.bigints,
        &HashSet::new(),
        &LoweringFacts::default(),
        true,
        std::collections::BTreeMap::new(),
    )
    .map(Some)
}

/// Emits a monomorphized, spec-stable, panic-safe, re-entrant inline sort for direct
/// (`!is_indirect`) slices with a custom comparator `cmp_name`.
///
/// Calling `cmp_name` directly (instead of passing it as an opaque callback to the shared
/// `__rt.slice_sort`) gives V8/JSC a monomorphic call site so TurboFan inlines `cmp_name`,
/// escape-analyzes the reusable `{ $b, $o }` slot views into registers, and hoists closure/vtable
/// loads out of the comparison loops.
#[allow(
    clippy::too_many_lines,
    reason = "structured JS AST emission for monomorphized insertion + bottom-up merge sort"
)]
fn build_monomorphized_direct_slice_sort(cmp_name: &str) -> Vec<Stmt> {
    use jsast::{BinOp, CompoundOp};
    use rcgjs_object::ptr::{BUF, LEN, OFF};

    fn id(s: &str) -> jsast::Expr {
        jsast::id(s)
    }
    let num = jsast::num;
    let bin = jsast::binary;
    let idx = jsast::index;
    let assign = jsast::assign_stmt;
    let add_assign = |var: &str, rhs: jsast::Expr| {
        jsast::expr_stmt(jsast::compound_assign(CompoundOp::Add, id(var), rhs))
    };
    let sub_assign = |var: &str, rhs: jsast::Expr| {
        jsast::expr_stmt(jsast::compound_assign(CompoundOp::Sub, id(var), rhs))
    };
    let set_ra = |off_expr: jsast::Expr| assign(jsast::member(id("_sra"), OFF), off_expr);
    let set_rb = |off_expr: jsast::Expr| assign(jsast::member(id("_srb"), OFF), off_expr);
    let cmp_call = |a: &str, b: &str| jsast::call(id(cmp_name), vec![id("_is_less"), id(a), id(b)]);

    // len === 2 fast path
    let len2_if = jsast::if_(
        bin(BinOp::StrictEq, id("_sl"), num(2.0)),
        vec![
            jsast::if_(
                cmp_call("_srb", "_sra"),
                vec![
                    jsast::let_("_st", idx(id("_sb"), id("_so"))),
                    assign(
                        idx(id("_sb"), id("_so")),
                        idx(id("_sb"), bin(BinOp::Add, id("_so"), num(1.0))),
                    ),
                    assign(
                        idx(id("_sb"), bin(BinOp::Add, id("_so"), num(1.0))),
                        id("_st"),
                    ),
                ],
            ),
            jsast::ret_void(),
        ],
    );

    // len <= 16 zero-alloc find-then-shift insertion sort (panic-safe valid permutation on throw)
    let small_if = jsast::if_(
        bin(BinOp::Le, id("_sl"), num(16.0)),
        vec![
            jsast::let_("_se", bin(BinOp::Add, id("_so"), id("_sl"))),
            jsast::let_("_si", bin(BinOp::Add, id("_so"), num(1.0))),
            jsast::while_(
                bin(BinOp::Lt, id("_si"), id("_se")),
                vec![
                    set_ra(id("_si")),
                    set_rb(bin(BinOp::Sub, id("_si"), num(1.0))),
                    jsast::if_(
                        cmp_call("_sra", "_srb"),
                        vec![
                            jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(2.0))),
                            jsast::while_(
                                bin(BinOp::Ge, id("_sj"), id("_so")),
                                vec![
                                    set_rb(id("_sj")),
                                    jsast::if_(
                                        jsast::not(cmp_call("_sra", "_srb")),
                                        vec![Stmt::Break(None)],
                                    ),
                                    sub_assign("_sj", num(1.0)),
                                ],
                            ),
                            jsast::let_("_st", idx(id("_sb"), id("_si"))),
                            jsast::let_("_sk", id("_si")),
                            jsast::while_(
                                bin(BinOp::Gt, id("_sk"), bin(BinOp::Add, id("_sj"), num(1.0))),
                                vec![
                                    assign(
                                        idx(id("_sb"), id("_sk")),
                                        idx(id("_sb"), bin(BinOp::Sub, id("_sk"), num(1.0))),
                                    ),
                                    sub_assign("_sk", num(1.0)),
                                ],
                            ),
                            assign(
                                idx(id("_sb"), bin(BinOp::Add, id("_sj"), num(1.0))),
                                id("_st"),
                            ),
                        ],
                    ),
                    add_assign("_si", num(1.0)),
                ],
            ),
            jsast::ret_void(),
        ],
    );

    // len > 16: index-based 16-element insertion runs + iterative bottom-up merge sort
    let init_indices = vec![
        jsast::let_("_sa", jsast::new(id("Int32Array"), vec![id("_sl")])),
        jsast::let_("_si", num(0.0)),
        jsast::while_(
            bin(BinOp::Lt, id("_si"), id("_sl")),
            vec![
                assign(
                    idx(id("_sa"), id("_si")),
                    bin(BinOp::Add, id("_so"), id("_si")),
                ),
                add_assign("_si", num(1.0)),
            ],
        ),
    ];

    let run_sort = vec![
        jsast::let_("_sch", jsast::boolean(false)),
        jsast::let_("_ss", num(0.0)),
        jsast::while_(
            bin(BinOp::Lt, id("_ss"), id("_sl")),
            vec![
                jsast::let_(
                    "_se",
                    jsast::cond(
                        bin(BinOp::Lt, bin(BinOp::Add, id("_ss"), num(16.0)), id("_sl")),
                        bin(BinOp::Add, id("_ss"), num(16.0)),
                        id("_sl"),
                    ),
                ),
                jsast::let_("_si", bin(BinOp::Add, id("_ss"), num(1.0))),
                jsast::while_(
                    bin(BinOp::Lt, id("_si"), id("_se")),
                    vec![
                        jsast::let_("_soi", idx(id("_sa"), id("_si"))),
                        set_ra(id("_soi")),
                        jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(1.0))),
                        set_rb(idx(id("_sa"), id("_sj"))),
                        jsast::if_(
                            cmp_call("_sra", "_srb"),
                            vec![
                                assign(id("_sch"), jsast::boolean(true)),
                                assign(
                                    idx(id("_sa"), bin(BinOp::Add, id("_sj"), num(1.0))),
                                    idx(id("_sa"), id("_sj")),
                                ),
                                sub_assign("_sj", num(1.0)),
                                jsast::while_(
                                    bin(BinOp::Ge, id("_sj"), id("_ss")),
                                    vec![
                                        set_rb(idx(id("_sa"), id("_sj"))),
                                        jsast::if_(
                                            jsast::not(cmp_call("_sra", "_srb")),
                                            vec![Stmt::Break(None)],
                                        ),
                                        assign(
                                            idx(id("_sa"), bin(BinOp::Add, id("_sj"), num(1.0))),
                                            idx(id("_sa"), id("_sj")),
                                        ),
                                        sub_assign("_sj", num(1.0)),
                                    ],
                                ),
                                assign(
                                    idx(id("_sa"), bin(BinOp::Add, id("_sj"), num(1.0))),
                                    id("_soi"),
                                ),
                            ],
                        ),
                        add_assign("_si", num(1.0)),
                    ],
                ),
                add_assign("_ss", num(16.0)),
            ],
        ),
    ];

    let merge_sort = vec![
        jsast::let_("_sc", jsast::new(id("Int32Array"), vec![id("_sl")])),
        jsast::let_("_sw", num(16.0)),
        jsast::while_(
            bin(BinOp::Lt, id("_sw"), id("_sl")),
            vec![
                jsast::let_("_s2w", bin(BinOp::Mul, id("_sw"), num(2.0))),
                jsast::let_("_slo", num(0.0)),
                jsast::while_(
                    bin(BinOp::Lt, id("_slo"), id("_sl")),
                    vec![
                        jsast::let_(
                            "_smid",
                            jsast::cond(
                                bin(BinOp::Lt, bin(BinOp::Add, id("_slo"), id("_sw")), id("_sl")),
                                bin(BinOp::Add, id("_slo"), id("_sw")),
                                id("_sl"),
                            ),
                        ),
                        jsast::let_(
                            "_shi",
                            jsast::cond(
                                bin(
                                    BinOp::Lt,
                                    bin(BinOp::Add, id("_slo"), id("_s2w")),
                                    id("_sl"),
                                ),
                                bin(BinOp::Add, id("_slo"), id("_s2w")),
                                id("_sl"),
                            ),
                        ),
                        jsast::let_("_si", id("_slo")),
                        jsast::let_("_sj", id("_smid")),
                        jsast::let_("_sk", id("_slo")),
                        jsast::if_(
                            bin(BinOp::Lt, id("_smid"), id("_shi")),
                            vec![
                                set_ra(idx(id("_sa"), id("_smid"))),
                                set_rb(idx(id("_sa"), bin(BinOp::Sub, id("_smid"), num(1.0)))),
                                jsast::if_(
                                    cmp_call("_sra", "_srb"),
                                    vec![
                                        assign(id("_sch"), jsast::boolean(true)),
                                        jsast::while_(
                                            bin(
                                                BinOp::And,
                                                bin(BinOp::Lt, id("_si"), id("_smid")),
                                                bin(BinOp::Lt, id("_sj"), id("_shi")),
                                            ),
                                            vec![
                                                set_ra(idx(id("_sa"), id("_sj"))),
                                                set_rb(idx(id("_sa"), id("_si"))),
                                                jsast::if_else(
                                                    cmp_call("_sra", "_srb"),
                                                    vec![
                                                        assign(
                                                            idx(id("_sc"), id("_sk")),
                                                            idx(id("_sa"), id("_sj")),
                                                        ),
                                                        add_assign("_sj", num(1.0)),
                                                    ],
                                                    vec![
                                                        assign(
                                                            idx(id("_sc"), id("_sk")),
                                                            idx(id("_sa"), id("_si")),
                                                        ),
                                                        add_assign("_si", num(1.0)),
                                                    ],
                                                ),
                                                add_assign("_sk", num(1.0)),
                                            ],
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        jsast::while_(
                            bin(BinOp::Lt, id("_si"), id("_smid")),
                            vec![
                                assign(idx(id("_sc"), id("_sk")), idx(id("_sa"), id("_si"))),
                                add_assign("_si", num(1.0)),
                                add_assign("_sk", num(1.0)),
                            ],
                        ),
                        jsast::while_(
                            bin(BinOp::Lt, id("_sj"), id("_shi")),
                            vec![
                                assign(idx(id("_sc"), id("_sk")), idx(id("_sa"), id("_sj"))),
                                add_assign("_sj", num(1.0)),
                                add_assign("_sk", num(1.0)),
                            ],
                        ),
                        add_assign("_slo", id("_s2w")),
                    ],
                ),
                jsast::let_("_st", id("_sa")),
                assign(id("_sa"), id("_sc")),
                assign(id("_sc"), id("_st")),
                assign(id("_sw"), id("_s2w")),
            ],
        ),
    ];

    let writeback = vec![
        jsast::if_(jsast::not(id("_sch")), vec![jsast::ret_void()]),
        jsast::let_(
            "_siv",
            bin(
                BinOp::And,
                jsast::method_call(id("ArrayBuffer"), "isView", vec![id("_sb")]),
                bin(
                    BinOp::Gt,
                    jsast::member(id("_sb"), "BYTES_PER_ELEMENT"),
                    num(0.0),
                ),
            ),
        ),
        jsast::let_(
            "_stp",
            jsast::cond(
                id("_siv"),
                jsast::new(jsast::member(id("_sb"), "constructor"), vec![id("_sl")]),
                jsast::new(id("Array"), vec![id("_sl")]),
            ),
        ),
        assign(id("_si"), num(0.0)),
        jsast::while_(
            bin(BinOp::Lt, id("_si"), id("_sl")),
            vec![
                assign(
                    idx(id("_stp"), id("_si")),
                    idx(id("_sb"), idx(id("_sa"), id("_si"))),
                ),
                add_assign("_si", num(1.0)),
            ],
        ),
        jsast::if_else(
            id("_siv"),
            vec![jsast::expr_stmt(jsast::method_call(
                id("_sb"),
                "set",
                vec![id("_stp"), id("_so")],
            ))],
            vec![
                assign(id("_si"), num(0.0)),
                jsast::while_(
                    bin(BinOp::Lt, id("_si"), id("_sl")),
                    vec![
                        assign(
                            idx(id("_sb"), bin(BinOp::Add, id("_so"), id("_si"))),
                            idx(id("_stp"), id("_si")),
                        ),
                        add_assign("_si", num(1.0)),
                    ],
                ),
            ],
        ),
    ];

    let mut stmts = vec![
        jsast::let_("_sl", jsast::member(id("_v"), LEN)),
        jsast::if_(bin(BinOp::Lt, id("_sl"), num(2.0)), vec![jsast::ret_void()]),
        jsast::let_("_sb", jsast::member(id("_v"), BUF)),
        jsast::let_("_so", jsast::member(id("_v"), OFF)),
        jsast::let_(
            "_sra",
            jsast::object_of(vec![(BUF, id("_sb")), (OFF, id("_so"))]),
        ),
        jsast::let_(
            "_srb",
            jsast::object_of(vec![
                (BUF, id("_sb")),
                (OFF, bin(BinOp::Add, id("_so"), num(1.0))),
            ]),
        ),
        len2_if,
        small_if,
    ];
    stmts.extend(init_indices);
    stmts.extend(run_sort);
    stmts.extend(merge_sort);
    stmts.extend(writeback);
    stmts
}

/// Returns `Some(false)` for bare `&str` or `Some(true)` for NativeString (`alloc::string::String`
/// when `native_string_enabled`) under `js-str=bytes` (`!fat_str`), where every JS string code
/// unit is an unsigned UTF-8 byte so direct `<` comparison is 100% spec-identical to Rust
/// `Ord::lt`. Rejects `StrRepr::Utf16`, `fat_str`, and transparent newtypes over `&str`, `str`, or
/// `String` (which may define custom `Ord`).
fn str_slice_sort_kind(
    input: &LowerInput<'_>,
    desc: &rcgjs_object::jir::types::TypeDescriptor,
) -> Option<bool> {
    use rcgjs_object::jir::types::{RepresentationCandidate, TypeKind};
    if input.fat_str
        || !crate::lower::bstr::enabled_for(input.opts)
        || desc.js.transparent.is_some()
        || desc.layout.zst
        || !desc.layout.sized
    {
        return None;
    }
    if let TypeKind::Reference {
        pointee,
        mutable: false,
    } = desc.kind
    {
        if input
            .table
            .get(pointee)
            .is_some_and(|p| p.js.transparent.is_none() && matches!(p.kind, TypeKind::Str))
        {
            return Some(false);
        }
    }
    if input.heap.is_some_and(|h| h.native_string_enabled)
        && desc.meta.candidate == RepresentationCandidate::String
    {
        return Some(true);
    }
    None
}

/// Returns the matching JavaScript integer TypedArray constructor for bare primitive 8/16/32-bit
/// Rust integers (`i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `isize`, `usize`). Deliberately does NOT
/// peel transparent newtypes (which may define custom `Ord`) and excludes floats (`-0`/`NaN`) and
/// 64/128-bit BigInt integers.
fn int_typed_array_ctor(desc: &rcgjs_object::jir::types::TypeDescriptor) -> Option<&'static str> {
    use rcgjs_object::jir::types::TypeKind;
    if desc.js.transparent.is_some() || desc.layout.zst || !desc.layout.sized {
        return None;
    }
    match desc.kind {
        TypeKind::Integer {
            signed: false,
            bits: 8,
        } => Some("Uint8Array"),
        TypeKind::Integer {
            signed: true,
            bits: 8,
        } => Some("Int8Array"),
        TypeKind::Integer {
            signed: false,
            bits: 16,
        } => Some("Uint16Array"),
        TypeKind::Integer {
            signed: true,
            bits: 16,
        } => Some("Int16Array"),
        TypeKind::Integer {
            signed: false,
            bits: 32,
        } => Some("Uint32Array"),
        TypeKind::Integer {
            signed: true,
            bits: 32,
        } => Some("Int32Array"),
        _ => None,
    }
}

/// Checks whether `cmp_arg_ty` (`&mut F` in `slice::sort::{stable,unstable}::sort<T, F>`) is a
/// zero-sized `FnDef` resolving directly to `core::cmp::PartialOrd::lt` (or its primitive impl in
/// `core::cmp::impls`), ruling out closures, function pointers, and custom comparators.
fn is_standard_partial_ord_lt(
    input: &LowerInput<'_>,
    cmp_arg_ty: rcgjs_object::jir::semantic::TypeId,
) -> bool {
    use rcgjs_object::jir::types::TypeKind;
    let Some(TypeKind::Reference {
        pointee: fn_ty,
        mutable: true,
    }) = input.table.get(cmp_arg_ty).map(|d| &d.kind)
    else {
        return false;
    };
    let Some(f_desc) = input.table.get(*fn_ty) else {
        return false;
    };
    if !f_desc.layout.zst {
        return false;
    }
    let TypeKind::FnDef {
        instance: Some(direct),
        ..
    } = &f_desc.kind
    else {
        return false;
    };
    if let Some(entry) = input.items.get(&direct.item) {
        if !entry.is_core {
            return false;
        }
    }
    let Some(link_name) = input.interns.str(direct.link_name) else {
        return false;
    };
    let stem = match link_name.rsplit_once("$h") {
        Some((head, hex)) if hex.len() == 16 && hex.bytes().all(|b| b.is_ascii_hexdigit()) => head,
        _ => link_name,
    };
    stem == "core$cmp$PartialOrd$lt"
        || (stem.starts_with("core$cmp$impls$") && stem.ends_with("$lt"))
}

/// A `static`: `let NAME = <value>`, boxed as `[value]` when the type is direct
/// (`base.rs::codegen_static`).
pub fn lower_static(input: &LowerInput<'_>, plan: &Plan) -> Result<LoweredItem, Decline> {
    let BodyKind::Static { init, .. } = &input.body.kind else {
        return Err(decline(OpClass::Static, "not a static"));
    };
    let func = empty_func(input);
    let mut cx = JsCx::with_plans(
        &func,
        plan,
        input.table,
        input.interns,
        input.opts,
        input.summary,
        ProgramPlans {
            origins: input.origins,
            items: input.items,
            drop_glue: input.drop_glue,
            vtables: input.vtables,
            spills: input.spills,
            abi: input.abi,
            call_retargets: input.call_retargets,
            fat_str: input.fat_str,
            ..ProgramPlans::default()
        },
    );
    let ty = input.body.signature.result;
    let value = cx.const_expr(init, ty)?;
    let value = if input.table.is_indirect(ty) {
        value
    } else {
        jsast::array(vec![value])
    };
    let decl = jsast::let_(input.name.as_str(), value);
    // A static's initializer runs once, while the module evaluates, so naming its BigInt constants
    // would buy nothing at run time and cost a declaration per value (`lower/bigint.rs`).
    finish(
        input,
        decl,
        Vec::new(),
        cx.take_zombies(),
        Vec::new(),
        None,
        &HashSet::new(),
        &LoweringFacts::default(),
        true,
        cx.take_hoisted_consts(),
    )
}

/// A vtable: `const NAME = [<drop or null>, <size>, <align>, <method>, ..]` (`vtable.rs`).
pub fn lower_vtable(input: &LowerInput<'_>) -> Result<LoweredItem, Decline> {
    let BodyKind::Vtable {
        concrete, entries, ..
    } = &input.body.kind
    else {
        return Err(decline(OpClass::Vtable, "not a vtable"));
    };
    let table = input.table;
    let (size, align) = match table.get(*concrete) {
        Some(descriptor) => (
            descriptor.layout.size.unwrap_or(0),
            descriptor.layout.align.unwrap_or(1),
        ),
        None => (0, 1),
    };
    let name_of = |id| input.interns.str(id).unwrap_or("").to_owned();
    let slots = entries
        .iter()
        .map(|entry| match entry {
            VtableEntry::Drop(None) | VtableEntry::Vacant => jsast::null(),
            VtableEntry::Drop(Some(glue)) => jsast::id(name_of(glue.link_name)),
            VtableEntry::Size(size) => jsast::num(*size as f64),
            VtableEntry::Align(align) => jsast::num(*align as f64),
            VtableEntry::Method(method) => jsast::id(name_of(method.link_name)),
            VtableEntry::TraitVPtr(name) => jsast::id(name_of(*name)),
        })
        .collect();
    let _ = (size, align);
    let decl = jsast::const_(input.name.as_str(), jsast::array(slots));
    finish(
        input,
        decl,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        &HashSet::new(),
        &LoweringFacts::default(),
        true,
        std::collections::BTreeMap::new(),
    )
}

/// A function with no blocks, for the contexts that lower a static (constants only).
fn empty_func(input: &LowerInput<'_>) -> Func {
    Func {
        item: input.body.item,
        sig: input.body.signature.clone(),
        params: Vec::new(),
        values: IndexVec::new(),
        cells: IndexVec::new(),
        blocks: IndexVec::new(),
    }
}

/// The `LoweredItem` around a finished declaration: refs by `visit_free_idents`, the names table
/// led by the item's own debug path, the root location. `bigints` names the declaration's BigInt
/// constants when it is a function lowered for phase C on the ES2018 target.
#[allow(
    clippy::too_many_arguments,
    reason = "collects all lowering outputs into one LoweredItem"
)]
fn finish(
    input: &LowerInput<'_>,
    decl: Stmt,
    originals: Vec<(String, String)>,
    zombies: Vec<rcgjs_object::item::FlatZombie>,
    js_alloc_origins: Vec<crate::analysis::js_alloc::Origin>,
    bigints: Option<&crate::lower::bigint::BigIntNames>,
    immutable_slices: &HashSet<String>,
    facts: &LoweringFacts,
    has_bigint_ty: bool,
    mut hoisted_consts: std::collections::BTreeMap<JsName, Expr>,
) -> Result<LoweredItem, Decline> {
    let inline_probe = !input.final_lowering && is_inline_sizing_probe();
    // A baseline item passes through the shared finished-JavaScript SROA and DCE pipeline in
    // `JsItem::new`. JIR replacements are installed directly by the linker, so run the same
    // passes here: the semantic optimizer has already done the typed work, but final structuring
    // can expose one last object literal that is only read field by field.
    let (decl, sroa_changed) = if input.opts.applies(OptimizerPass::Sroa)
        && !super::pass_disabled("sroa")
    {
        let speed_priority = input.opts.profile == Some(rcgjs_object::opts::Profile::ReleaseSpeed);
        crate::profile::time("finish.sroa", || {
            if input.final_lowering {
                rcgjs_object::sroa::optimize_jir_for_speed_tracked(
                    decl,
                    input.opts.optimizer,
                    input.opts.ecma_target,
                    input.opts.str_repr,
                    speed_priority,
                )
            } else {
                rcgjs_object::sroa::optimize_jir_for_probe_tracked(
                    decl,
                    input.opts.optimizer,
                    input.opts.ecma_target,
                    input.opts.str_repr,
                    speed_priority,
                )
            }
        })
    } else {
        (decl, false)
    };
    let (mut decl, ast_opt_changed) = if input.opts.applies(OptimizerPass::AstDce) {
        crate::profile::time("finish.ast_opt", || {
            rcgjs_object::optimizer::optimize_tracked(decl, input.opts.optimizer)
        })
    } else {
        (decl, false)
    };
    if input.opts.applies(OptimizerPass::AstDce) {
        let run_fn_opt = !super::pass_disabled("fn_opt");
        let run_post_opt = !super::pass_disabled("post_opt");
        let run_i64_pair = !super::pass_disabled("i64_pair");
        if run_fn_opt
            && (input.final_lowering || sroa_changed || (!inline_probe && ast_opt_changed))
        {
            if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
                fn_opt::run_post_sroa_passes(params, body);
            }
        }
        let is_size_profile = input.opts.profile == Some(rcgjs_object::opts::Profile::ReleaseSize);
        if run_post_opt {
            if input.final_lowering {
                let mode = if is_size_profile {
                    super::post_opt::PostOptMode::SizeFirst
                } else {
                    super::post_opt::PostOptMode::SpeedFirst
                };
                with_lowering_facts(facts.clone(), || {
                    super::post_opt::run_speed_post_opts_with_mode(
                        &mut decl,
                        mode,
                        immutable_slices,
                    );
                });
            } else if inline_probe {
                if sroa_changed {
                    super::post_opt::run_inline_probe_fold_const(&mut decl);
                }
            } else {
                super::post_opt::run_speed_post_opts_with_mode(
                    &mut decl,
                    super::post_opt::PostOptMode::Probe,
                    immutable_slices,
                );
            }
        }
        if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
            if run_i64_pair && input.opts.is_optimized() && (!inline_probe || has_bigint_ty) {
                super::i64_pair::elide_dead_bigint_unpack_repack_with_table(
                    body,
                    facts,
                    input.table,
                    input.interns,
                    input.final_lowering,
                );
                if input.final_lowering
                    && input.opts.profile != Some(rcgjs_object::opts::Profile::ReleaseSize)
                {
                    super::i64_pair::specialize_i64_div_fast_paths(body);
                }
            }
            if input.final_lowering {
                if run_fn_opt {
                    fn_opt::run_post_speed_cleanup(params, body);
                }
                if run_post_opt
                    && input.opts.is_optimized()
                    && crate::profile::time("post_opt.post_cleanup_clones", || {
                        super::post_opt::elide_post_cleanup_shallow_clones(params, body)
                    })
                    && run_fn_opt
                {
                    fn_opt::run_post_speed_cleanup(params, body);
                }
            }
        }
        if run_post_opt && input.final_lowering && input.opts.is_optimized() && !is_size_profile {
            crate::profile::time("post_opt.outline_switch", || {
                super::post_opt::outline_large_switch_arms(
                    &mut decl,
                    input.name.as_str(),
                    &mut hoisted_consts,
                );
            });
        }
    }
    if crate::opt::witness::enabled() {
        let mut known_globals: BTreeSet<&str> = hoisted_consts.keys().map(JsName::as_str).collect();
        for spill in input.spills {
            known_globals.insert(spill.as_str());
        }
        if let Some(sentinel) = input.abi.and_then(|abi| abi.sentinel_err_name()) {
            known_globals.insert(sentinel.as_str());
        }
        // Synthetic unit-test probes sometimes construct a manual `Plan` without appending `$loc`
        // to `plan.params` when testing `caller_location` forwarding; final lowering and
        // `driver::prepare_apply` still strictly require `$loc` to be declared as a parameter.
        if !input.final_lowering && input.body.signature.abi.caller_location {
            known_globals.insert(super::CALLER_LOCATION_PARAM);
        }
        let cfg = super::verify_ast::VerifyConfig {
            spills: input.spills,
            spills_exact: input.abi.is_some() || !input.spills.is_empty(),
            known_globals,
        };
        if let Err(errors) = super::verify_ast::verify_decl(&decl, &cfg) {
            return Err(decline(
                OpClass::Other,
                format!(
                    "JS-AST invariant verification failed for `{}`: {}",
                    input.name.as_str(),
                    super::verify_ast::format_errors(&errors),
                ),
            ));
        }
    }
    // On the ES2018 target a BigInt constant is a call that parses its digits whenever it runs, so
    // a function's final lowering names a module-level binding instead (`lower/bigint.rs`). Last,
    // so the passes above see the constants the trials priced, and before the refs are taken, so
    // the bindings are references like any other. When `OptimizerMode::On` is active, `lane.rs`
    // runs `hoist_consts::run` (including `split_bigint_props`) first and invokes
    // `lower::bigint::hoist` immediately afterwards so struct-field BigInt literals are split
    // before remaining BigInt constants are hoisted into load-safe `$BI_*` bindings.
    let mut hoisted = BTreeSet::new();
    if !input.opts.is_optimized() {
        if let Some(names) = bigints {
            crate::lower::bigint::hoist(&mut decl, names, &mut hoisted);
        }
    }
    let mut refs = BTreeSet::new();
    jsast::visit_free_idents(&decl, &mut |ident| {
        if ident != input.name.as_str() && !refs.contains(ident) {
            refs.insert(JsName::new(ident.to_owned()));
        }
    });
    let debug_path = input
        .origins
        .and_then(|origins| input.interns.str(origins.item_path))
        .unwrap_or("")
        .to_owned();
    let mut names = vec![(input.name.as_str().to_owned(), debug_path)];
    names.extend(originals);
    let loc = if input.opts.source_map {
        input
            .origins
            .and_then(|origins| origins.root)
            .and_then(|fact| input.interns.source_fact(fact))
            .and_then(|fact| {
                let file = input.interns.str(fact.file)?;
                if file.is_empty() {
                    return None;
                }
                Some(jsast::Loc {
                    file: file.to_owned(),
                    line: fact.line,
                    col: fact.col,
                })
            })
    } else {
        None
    };
    Ok(LoweredItem {
        decl,
        refs,
        names,
        loc,
        // The TypeScript signature needs the type walk `dts::signature(tcx, ..)` ran; the
        // driver keeps the baseline's when this is `None`.
        dts: None,
        zombies,
        js_alloc_origins,
        bigints: hoisted,
        hoisted_consts,
    })
}

/// Retains only prelude declarations that are mentioned in `body` and not re-declared at the top
/// level of `body`, avoiding per-identifier `String` allocations.
fn retain_used_declarations(declarations: &mut Vec<(String, Option<Expr>)>, body: &[Stmt]) {
    let mut needed: HashMap<&str, bool> = declarations
        .iter()
        .map(|(name, _)| (name.as_str(), false))
        .collect();
    for stmt in body {
        match stmt {
            Stmt::Const(name, _) | Stmt::Let(name, _) => {
                needed.remove(name.as_str());
            }
            _ => {}
        }
    }
    if needed.is_empty() {
        drop(needed);
        declarations.clear();
        return;
    }
    let mut remaining = needed.len();
    for stmt in body {
        if remaining == 0 {
            break;
        }
        jsast::visit_idents(stmt, &mut |name| {
            if let Some(seen) = needed.get_mut(name) {
                if !*seen {
                    *seen = true;
                    remaining -= 1;
                }
            }
        });
    }
    let keep: Vec<bool> = declarations
        .iter()
        .map(|(name, _)| needed.get(name.as_str()).copied().unwrap_or(false))
        .collect();
    drop(needed);
    let mut idx = 0;
    declarations.retain(|_| {
        let keep_this = keep[idx];
        idx += 1;
        keep_this
    });
}

/// Every identifier a finished body mentions (`base.rs::mentioned_names`).
fn mentioned_names(body: &[Stmt]) -> HashSet<String> {
    let mut names = HashSet::new();
    for stmt in body {
        jsast::visit_idents(stmt, &mut |name| {
            if !names.contains(name) {
                names.insert(name.to_string());
            }
        });
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use rcgjs_object::jir::interns::{Interns, SigId};
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::repr::{FuncBuilder, OpKind, RTerm};
    use rcgjs_object::jir::semantic::{
        AbiSignature, Body, CallSemantic, Callee, DefinitionId, DirectItemRef, ItemId, Signature,
        StandardOperation, TypeId,
    };
    use rcgjs_object::jir::summary::ItemSummary;
    use rcgjs_object::jir::types::{
        FieldDescriptor, FieldKey, JsFacts, LayoutFacts, NominalForm, TransparentField,
        TypeDescriptor, TypeKind, TypeMeta, VariantDescriptor,
    };
    use rcgjs_object::opts::Opts;

    use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::unsize::VtableIndex;
    use crate::lower::{CallRetargets, NestedClone};

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "constructs self-contained JIR fixtures covering positive and negative slice_sort cases"
    )]
    fn slice_sort_emits_typed_array_fast_path_for_primitive_ints_and_rejects_others() {
        const UNIT: TypeId = TypeId(1);
        const ELEM: TypeId = TypeId(2);
        const SLICE: TypeId = TypeId(3);
        const MUT_SLICE: TypeId = TypeId(4);
        const CMP_FN: TypeId = TypeId(5);
        const MUT_CMP_FN: TypeId = TypeId(6);
        const INNER_I32: TypeId = TypeId(7);

        let base_js = |id| JsFacts {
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
        };

        let run_case = |elem_desc: TypeDescriptor,
                        cmp_kind: TypeKind,
                        cmp_zst: bool,
                        is_core: bool,
                        cmp_item: ItemId,
                        cmp_link: &str|
         -> String {
            let mut interns = Interns::new();
            let cmp_str = interns.intern_str(cmp_link);
            let sort_cmp_str = interns.intern_str("rcgjs_sort_cmp$h0123456789abcdef");

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts {
                    sized: true,
                    zst: true,
                    one_zst: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(UNIT),
            });
            interns.intern_type(TypeDescriptor {
                id: INNER_I32,
                name: None,
                kind: TypeKind::Integer {
                    signed: true,
                    bits: 32,
                },
                layout: LayoutFacts {
                    sized: true,
                    size: Some(4),
                    align: Some(4),
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(INNER_I32),
            });
            interns.intern_type(elem_desc);
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts {
                    sized: false,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(SLICE),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts {
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(MUT_SLICE),
            });
            let fn_kind = match cmp_kind {
                TypeKind::FnDef { def, sig, .. } => TypeKind::FnDef {
                    def,
                    sig,
                    instance: Some(DirectItemRef {
                        item: cmp_item,
                        link_name: cmp_str,
                    }),
                },
                other => other,
            };
            interns.intern_type(TypeDescriptor {
                id: CMP_FN,
                name: None,
                kind: fn_kind,
                layout: LayoutFacts {
                    sized: true,
                    zst: cmp_zst,
                    one_zst: cmp_zst,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(CMP_FN),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts {
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(MUT_CMP_FN),
            });

            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            };
            let sort_cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_SLICE, MUT_CMP_FN],
                result: UNIT,
            };
            let mut b = FuncBuilder::new(sort_item, sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _v = b.param(MUT_SLICE, OriginId(0));
            let _f = b.param(MUT_CMP_FN, OriginId(0));
            b.effect(
                entry,
                OpKind::Call {
                    callee: Callee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                    host: None,
                },
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut items: ItemIndex = BTreeMap::new();
            items.insert(
                cmp_item,
                ItemEntry {
                    name: cmp_link.to_owned(),
                    params: 2,
                    abi_known: true,
                    result: None,
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let name = JsName::new("test_sort".to_owned());
            let summary = ItemSummary {
                key: rcgjs_object::jir::summary::SemanticKey {
                    link_name: name.as_str().to_owned(),
                    item: Some(sort_item),
                },
                body_hash: None,
                semantic_hash: None,
                availability: rcgjs_object::jir::summary::Availability::Available,
                deps: Vec::new(),
                abi: Some(sig.abi),
                physical: None,
                kind: rcgjs_object::object::ItemKind::Fn,
                linkage: rcgjs_object::item::Linkage::internal(),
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
                class: rcgjs_object::jir::summary::ItemClass::default(),
            };
            let body = Body {
                item: sort_item,
                signature: sig,
                kind: BodyKind::Function {
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                },
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            };
            let opts = Opts::default();
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                spills: &[],
                abi: None,
                final_lowering: true,
                call_retargets: &call_retargets,
                bigints: None,
                byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
                heap: None,
                nested_clone: NestedClone::default(),
                fat_str: false,
                track_panic_unwind: false,
            };
            let lowered = try_lower_slice_sort(&input, &func, None)
                .expect("lowering succeeds")
                .expect("slice_sort produces lowered item");
            jsast::stmt_to_string(&lowered.decl)
        };

        let cmp_item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 50,
            },
            instantiation: 0,
        };
        let fn_def = TypeKind::FnDef {
            def: cmp_item.definition,
            sig: SigId(0),
            instance: None,
        };
        let int_desc = |signed, bits| TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Integer { signed, bits },
            layout: LayoutFacts {
                sized: true,
                size: Some(u64::from(bits / 8)),
                align: Some(u64::from(bits / 8)),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: base_js(ELEM),
        };

        // Positive: all 8/16/32-bit signed and unsigned integer slices with core PartialOrd::lt.
        for (signed, bits, ctor, link) in [
            (
                false,
                8,
                "Uint8Array",
                "core$cmp$impls$_impl_1$lt$h0123456789abcdef",
            ),
            (
                true,
                8,
                "Int8Array",
                "core$cmp$impls$_impl_2$lt$h0123456789abcdef",
            ),
            (
                false,
                16,
                "Uint16Array",
                "core$cmp$impls$_impl_3$lt$h0123456789abcdef",
            ),
            (
                true,
                16,
                "Int16Array",
                "core$cmp$impls$_impl_4$lt$h0123456789abcdef",
            ),
            (
                false,
                32,
                "Uint32Array",
                "core$cmp$PartialOrd$lt$h0123456789abcdef",
            ),
            (
                true,
                32,
                "Int32Array",
                "core$cmp$impls$_impl_5$lt$h0123456789abcdef",
            ),
        ] {
            let js = run_case(
                int_desc(signed, bits),
                fn_def.clone(),
                true,
                true,
                cmp_item,
                link,
            );
            assert!(
                js.contains(&format!("constructor === {ctor}"))
                    && js.contains("ArrayBuffer.isView(_b)")
                    && js.contains(".subarray(_v.$o, _v.$o + _l).sort()")
                    && js.contains("__rt.slice_sort_val("),
                "expected {ctor} fast path with slice_sort_val fallback, got:\n{js}"
            );
        }

        // Negative 1: f64 must NOT emit Float64Array.sort (NaN / -0 semantics).
        let f64_desc = TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Float { bits: 64 },
            layout: LayoutFacts {
                sized: true,
                size: Some(8),
                align: Some(8),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: base_js(ELEM),
        };
        let js_f64 = run_case(
            f64_desc,
            fn_def.clone(),
            true,
            true,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
        );
        assert!(
            !js_f64.contains("subarray") && js_f64.contains("__rt.slice_sort_val("),
            "f64 must stay on __rt.slice_sort_val:\n{js_f64}"
        );

        // Negative 2: u64 must NOT emit BigUint64Array fast path.
        let js_u64 = run_case(
            int_desc(false, 64),
            fn_def.clone(),
            true,
            true,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
        );
        assert!(
            !js_u64.contains("subarray") && js_u64.contains("__rt.slice_sort_val("),
            "u64 must stay on __rt.slice_sort_val:\n{js_u64}"
        );

        // Negative 3: transparent newtype over i32 (may have custom Ord) must NOT take fast path.
        let rev_desc = TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 77,
                },
                args: Vec::new(),
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: rcgjs_object::jir::interns::StrId(0),
                    logical_discr: 0,
                    physical_tag: None,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: INNER_I32,
                        offset: 0,
                    }],
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            layout: LayoutFacts {
                sized: true,
                size: Some(4),
                align: Some(4),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: 0,
                    ty: INNER_I32,
                }),
                peeled: INNER_I32,
                ..base_js(ELEM)
            },
        };
        let js_rev = run_case(
            rev_desc,
            fn_def.clone(),
            true,
            true,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
        );
        assert!(
            !js_rev.contains("subarray") && js_rev.contains("__rt.slice_sort_val("),
            "transparent newtype must stay on __rt.slice_sort_val:\n{js_rev}"
        );

        // Negative 4: custom Closure comparator on i32 must NOT take fast path.
        let closure_kind = TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 88,
            },
            upvars: Vec::new(),
            fn_pointer_shim: None,
        };
        let js_closure = run_case(
            int_desc(true, 32),
            closure_kind,
            true,
            false,
            cmp_item,
            "my_crate$closure$h0123456789abcdef",
        );
        assert!(
            !js_closure.contains("subarray") && js_closure.contains("__rt.slice_sort_val("),
            "custom closure comparator must stay on __rt.slice_sort_val:\n{js_closure}"
        );

        // Negative 5: non-core FnDef or PartialOrd::gt must NOT take fast path.
        let js_non_core = run_case(
            int_desc(true, 32),
            fn_def.clone(),
            true,
            false,
            cmp_item,
            "core$cmp$PartialOrd$lt$h0123456789abcdef",
        );
        assert!(
            !js_non_core.contains("subarray") && js_non_core.contains("__rt.slice_sort_val("),
            "non-core FnDef must stay on __rt.slice_sort_val:\n{js_non_core}"
        );
        let js_gt = run_case(
            int_desc(true, 32),
            fn_def,
            true,
            true,
            cmp_item,
            "core$cmp$impls$_impl_5$gt$h0123456789abcdef",
        );
        assert!(
            !js_gt.contains("subarray") && js_gt.contains("__rt.slice_sort_val("),
            "PartialOrd::gt must stay on __rt.slice_sort_val:\n{js_gt}"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "constructs JIR fixtures testing slice_sort_ind and slice_sort_str positive/negative cases"
    )]
    fn slice_sort_dispatches_specialized_val_ind_and_str_helpers() {
        use rcgjs_object::jir::types::RepresentationCandidate;
        use rcgjs_object::opts::StrRepr;

        const UNIT: TypeId = TypeId(1);
        const ELEM: TypeId = TypeId(2);
        const SLICE: TypeId = TypeId(3);
        const MUT_SLICE: TypeId = TypeId(4);
        const CMP_FN: TypeId = TypeId(5);
        const MUT_CMP_FN: TypeId = TypeId(6);
        const STR_TY: TypeId = TypeId(7);
        const WRAP_STR_TY: TypeId = TypeId(8);
        const INNER_STRING: TypeId = TypeId(9);

        let base_js = |id, is_indirect| JsFacts {
            int: None,
            is_indirect,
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
        };

        struct CaseCfg {
            str_repr: StrRepr,
            fat_str: bool,
            native_string: bool,
            custom_closure: bool,
        }

        let run_case = |elem_desc: TypeDescriptor, cfg: CaseCfg| -> String {
            let mut interns = Interns::new();
            let cmp_link = if cfg.custom_closure {
                "my_crate$closure$h0123456789abcdef"
            } else {
                "core$cmp$PartialOrd$lt$h0123456789abcdef"
            };
            let cmp_str = interns.intern_str(cmp_link);
            let sort_cmp_str = interns.intern_str("rcgjs_sort_cmp$h0123456789abcdef");

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts {
                    sized: true,
                    zst: true,
                    one_zst: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(UNIT, false),
            });
            interns.intern_type(TypeDescriptor {
                id: STR_TY,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts {
                    sized: false,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(STR_TY, false),
            });
            interns.intern_type(TypeDescriptor {
                id: WRAP_STR_TY,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 91,
                    },
                    args: Vec::new(),
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: rcgjs_object::jir::interns::StrId(0),
                        logical_discr: 0,
                        physical_tag: None,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: STR_TY,
                            offset: 0,
                        }],
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    sized: false,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    transparent: Some(TransparentField {
                        field: 0,
                        ty: STR_TY,
                    }),
                    peeled: STR_TY,
                    ..base_js(WRAP_STR_TY, false)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: INNER_STRING,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 92,
                    },
                    args: Vec::new(),
                    form: NominalForm::Struct,
                    variants: Vec::new(),
                    niche: None,
                },
                layout: LayoutFacts {
                    sized: true,
                    size: Some(24),
                    align: Some(8),
                    ..LayoutFacts::default()
                },
                meta: TypeMeta {
                    candidate: RepresentationCandidate::String,
                    ..TypeMeta::default()
                },
                js: base_js(INNER_STRING, true),
            });
            interns.intern_type(elem_desc);
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts {
                    sized: false,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(SLICE, false),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts {
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(MUT_SLICE, false),
            });

            let cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 50,
                },
                instantiation: 0,
            };
            let cmp_kind = if cfg.custom_closure {
                TypeKind::Closure {
                    def: cmp_item.definition,
                    upvars: Vec::new(),
                    fn_pointer_shim: None,
                }
            } else {
                TypeKind::FnDef {
                    def: cmp_item.definition,
                    sig: SigId(0),
                    instance: Some(DirectItemRef {
                        item: cmp_item,
                        link_name: cmp_str,
                    }),
                }
            };
            interns.intern_type(TypeDescriptor {
                id: CMP_FN,
                name: None,
                kind: cmp_kind,
                layout: LayoutFacts {
                    sized: true,
                    zst: true,
                    one_zst: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(CMP_FN, false),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts {
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(MUT_CMP_FN, false),
            });

            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            };
            let sort_cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_SLICE, MUT_CMP_FN],
                result: UNIT,
            };
            let mut b = FuncBuilder::new(sort_item, sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _v = b.param(MUT_SLICE, OriginId(0));
            let _f = b.param(MUT_CMP_FN, OriginId(0));
            b.effect(
                entry,
                OpKind::Call {
                    callee: Callee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                    host: None,
                },
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut items: ItemIndex = BTreeMap::new();
            items.insert(
                cmp_item,
                ItemEntry {
                    name: cmp_link.to_owned(),
                    params: 2,
                    abi_known: true,
                    result: None,
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: !cfg.custom_closure,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let name = JsName::new("test_sort".to_owned());
            let summary = ItemSummary {
                key: rcgjs_object::jir::summary::SemanticKey {
                    link_name: name.as_str().to_owned(),
                    item: Some(sort_item),
                },
                body_hash: None,
                semantic_hash: None,
                availability: rcgjs_object::jir::summary::Availability::Available,
                deps: Vec::new(),
                abi: Some(sig.abi),
                physical: None,
                kind: rcgjs_object::object::ItemKind::Fn,
                linkage: rcgjs_object::item::Linkage::internal(),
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
                class: rcgjs_object::jir::summary::ItemClass::default(),
            };
            let body = Body {
                item: sort_item,
                signature: sig,
                kind: BodyKind::Function {
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                },
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            };
            let opts = Opts {
                str_repr: cfg.str_repr,
                ..Opts::default()
            };
            let mut heap_plan = crate::analysis::heap::DEFAULT_HEAP_PLAN.clone();
            heap_plan.native_string_enabled = cfg.native_string;
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                spills: &[],
                abi: None,
                final_lowering: true,
                call_retargets: &call_retargets,
                bigints: None,
                byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
                heap: Some(&heap_plan),
                nested_clone: NestedClone::default(),
                fat_str: cfg.fat_str,
                track_panic_unwind: false,
            };
            let lowered = try_lower_slice_sort(&input, &func, None)
                .expect("lowering succeeds")
                .expect("slice_sort produces lowered item");
            jsast::stmt_to_string(&lowered.decl)
        };

        let ref_str_desc = |pointee| TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Reference {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts {
                sized: true,
                size: Some(16),
                align: Some(8),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: base_js(ELEM, false),
        };
        let string_desc = |candidate| TypeDescriptor {
            id: ELEM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 93,
                },
                args: Vec::new(),
                form: NominalForm::Struct,
                variants: Vec::new(),
                niche: None,
            },
            layout: LayoutFacts {
                sized: true,
                size: Some(24),
                align: Some(8),
                ..LayoutFacts::default()
            },
            meta: TypeMeta {
                candidate,
                ..TypeMeta::default()
            },
            js: base_js(ELEM, true),
        };

        // 1. Plain indirect struct -> __rt.slice_sort_ind
        let js_ind = run_case(
            string_desc(RepresentationCandidate::None),
            CaseCfg {
                str_repr: StrRepr::Bytes,
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_ind.contains("__rt.slice_sort_ind(") && !js_ind.contains("slice_sort_str"),
            "indirect struct must dispatch to slice_sort_ind:\n{js_ind}"
        );

        // 2. `&str` under Bytes + !fat_str + Ord::lt -> __rt.slice_sort_str(..., false)
        let js_str = run_case(
            ref_str_desc(STR_TY),
            CaseCfg {
                str_repr: StrRepr::Bytes,
                fat_str: false,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_str.contains("__rt.slice_sort_str(_v.$b, _v.$o, _v.$l, false)"),
            "&str Ord::lt must dispatch to slice_sort_str(..., false):\n{js_str}"
        );

        // 3. NativeString (`String`) under Bytes + !fat_str + native_string_enabled -> slice_sort_str(..., true)
        let js_nstr = run_case(
            string_desc(RepresentationCandidate::String),
            CaseCfg {
                str_repr: StrRepr::Bytes,
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_nstr.contains("__rt.slice_sort_str(_v.$b, _v.$o, _v.$l, true)"),
            "NativeString Ord::lt must dispatch to slice_sort_str(..., true):\n{js_nstr}"
        );

        // 4. Negative: `&str` with fat_str=true must NOT use slice_sort_str.
        let js_fat = run_case(
            ref_str_desc(STR_TY),
            CaseCfg {
                str_repr: StrRepr::Bytes,
                fat_str: true,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_fat.contains("__rt.slice_sort_val(") && !js_fat.contains("slice_sort_str"),
            "fat_str &str must fall back to slice_sort_val:\n{js_fat}"
        );

        // 5. Negative: `&str` with StrRepr::Utf16 must NOT use slice_sort_str (UTF-16 != UTF-8 order).
        let js_utf16 = run_case(
            ref_str_desc(STR_TY),
            CaseCfg {
                str_repr: StrRepr::Utf16,
                fat_str: false,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_utf16.contains("__rt.slice_sort_val(") && !js_utf16.contains("slice_sort_str"),
            "Utf16 &str must fall back to slice_sort_val:\n{js_utf16}"
        );

        // 6. Negative: `String` with native_string_enabled=false must use slice_sort_ind.
        let js_non_native = run_case(
            string_desc(RepresentationCandidate::String),
            CaseCfg {
                str_repr: StrRepr::Bytes,
                fat_str: false,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_non_native.contains("__rt.slice_sort_ind(")
                && !js_non_native.contains("slice_sort_str"),
            "non-native String must fall back to slice_sort_ind:\n{js_non_native}"
        );

        // 7. Negative: `&MyStr` (transparent DST wrapper around `str`) must NOT use slice_sort_str.
        let js_wrap_str = run_case(
            ref_str_desc(WRAP_STR_TY),
            CaseCfg {
                str_repr: StrRepr::Bytes,
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_wrap_str.contains("__rt.slice_sort_val(") && !js_wrap_str.contains("slice_sort_str"),
            "&MyStr transparent wrapper must NOT use slice_sort_str:\n{js_wrap_str}"
        );

        // 8. Negative: transparent newtype over `String` must NOT use slice_sort_str.
        let mut wrap_string = string_desc(RepresentationCandidate::String);
        wrap_string.js.transparent = Some(TransparentField {
            field: 0,
            ty: INNER_STRING,
        });
        wrap_string.js.peeled = INNER_STRING;
        let js_wrap_string = run_case(
            wrap_string,
            CaseCfg {
                str_repr: StrRepr::Bytes,
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_wrap_string.contains("__rt.slice_sort_ind(")
                && !js_wrap_string.contains("slice_sort_str"),
            "transparent newtype over String must NOT use slice_sort_str:\n{js_wrap_string}"
        );

        // 9. Negative: custom closure comparator on `&str` must NOT use slice_sort_str.
        let js_custom = run_case(
            ref_str_desc(STR_TY),
            CaseCfg {
                str_repr: StrRepr::Bytes,
                fat_str: false,
                native_string: true,
                custom_closure: true,
            },
        );
        assert!(
            js_custom.contains("__rt.slice_sort_val(") && !js_custom.contains("slice_sort_str"),
            "custom closure on &str must fall back to slice_sort_val:\n{js_custom}"
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "self-contained synthetic JIR harness covering positive and negative cases"
    )]
    fn monomorphized_direct_slice_sort_respects_opt_mode_and_indirect() {
        use crate::lower::NestedClone;
        use rcgjs_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind, TypeMeta};
        use rcgjs_object::opts::{OptimizerMode, Opts};

        let base_js = |id| JsFacts {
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
        };

        let run_case = |is_indirect: bool, optimizer: OptimizerMode| -> String {
            let mut interns = Interns::new();
            let sort_cmp_str = interns.intern_str("rcgjs_sort_cmp");

            const UNIT: TypeId = TypeId(1);
            const ELEM: TypeId = TypeId(2);
            const SLICE: TypeId = TypeId(3);
            const MUT_SLICE: TypeId = TypeId(4);
            const CMP_FN: TypeId = TypeId(5);
            const MUT_CMP_FN: TypeId = TypeId(6);

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts {
                    sized: true,
                    size: Some(0),
                    align: Some(1),
                    zst: true,
                    one_zst: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(UNIT),
            });
            interns.intern_type(TypeDescriptor {
                id: ELEM,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    bits: 32,
                },
                layout: LayoutFacts {
                    sized: true,
                    size: Some(4),
                    align: Some(4),
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    is_indirect,
                    ..base_js(ELEM)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts {
                    sized: false,
                    size: None,
                    align: Some(4),
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(SLICE),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts {
                    sized: true,
                    size: Some(8),
                    align: Some(4),
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(MUT_SLICE),
            });
            interns.intern_type(TypeDescriptor {
                id: CMP_FN,
                name: None,
                kind: TypeKind::Closure {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 91,
                    },
                    upvars: Vec::new(),
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts {
                    sized: true,
                    size: Some(4),
                    align: Some(4),
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(CMP_FN),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts {
                    sized: true,
                    size: Some(4),
                    align: Some(4),
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: base_js(MUT_CMP_FN),
            });

            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            };
            let sort_cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![MUT_SLICE, MUT_CMP_FN],
                result: UNIT,
            };
            let mut b = FuncBuilder::new(sort_item, sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _v = b.param(MUT_SLICE, OriginId(0));
            let _f = b.param(MUT_CMP_FN, OriginId(0));
            b.effect(
                entry,
                OpKind::Call {
                    callee: Callee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                    host: None,
                },
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();

            let mut items: ItemIndex = BTreeMap::new();
            items.insert(
                sort_cmp_item,
                ItemEntry {
                    name: "custom_direct_cmp".to_owned(),
                    params: 3,
                    abi_known: true,
                    result: None,
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
            let name = JsName::new("test_direct_sort".to_owned());
            let summary = ItemSummary {
                key: rcgjs_object::jir::summary::SemanticKey {
                    link_name: name.as_str().to_owned(),
                    item: Some(sort_item),
                },
                body_hash: None,
                semantic_hash: None,
                availability: rcgjs_object::jir::summary::Availability::Available,
                deps: Vec::new(),
                abi: Some(sig.abi),
                physical: None,
                kind: rcgjs_object::object::ItemKind::Fn,
                linkage: rcgjs_object::item::Linkage::internal(),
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
                class: rcgjs_object::jir::summary::ItemClass::default(),
            };
            let body = Body {
                item: sort_item,
                signature: sig,
                kind: BodyKind::Function {
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                },
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            };
            let opts = Opts {
                optimizer,
                ..Opts::default()
            };
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: &body,
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                spills: &[],
                abi: None,
                final_lowering: true,
                call_retargets: &call_retargets,
                bigints: None,
                byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
                heap: None,
                nested_clone: NestedClone::default(),
                fat_str: false,
                track_panic_unwind: false,
            };
            let lowered = try_lower_slice_sort(&input, &func, None)
                .expect("lowering succeeds")
                .expect("slice_sort produces lowered item");
            jsast::stmt_to_string(&lowered.decl)
        };

        // Positive: non-indirect element with OptimizerMode::On emits monomorphized direct sort.
        let opt_direct = run_case(false, OptimizerMode::On);
        assert!(
            opt_direct.contains("rcgjs_sort_cmp(_is_less,")
                && !opt_direct.contains("__rt.slice_sort(")
                && opt_direct.contains("new Int32Array("),
            "expected monomorphized direct slice sort, got:\n{opt_direct}"
        );

        // Negative 1: OptimizerMode::Off stays on __rt.slice_sort_val.
        let unopt = run_case(false, OptimizerMode::Off);
        assert!(
            unopt.contains("__rt.slice_sort_val("),
            "unoptimized direct sort must stay on __rt.slice_sort_val:\n{unopt}"
        );

        // Negative 2: indirect element stays on __rt.slice_sort_ind.
        let indirect = run_case(true, OptimizerMode::On);
        assert!(
            indirect.contains("__rt.slice_sort_ind("),
            "indirect element sort must stay on __rt.slice_sort_ind:\n{indirect}"
        );
    }
}
