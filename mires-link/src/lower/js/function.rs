//! One item as a top-level declaration: a function, a `static`, or a vtable.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::jir::decline::{Decline, OpClass};
use mires_jir_ssa::repr::Func;
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::index_vec::IndexVec;
use mires_object::item::JsName;
use mires_object::jir::semantic::{BodySemantic, VtableMethod};
use structurizer::Region;

use crate::opt::dynamic_witness::{self, WitnessPass};
use crate::opt::pass_config::PassConfig;

use super::super::plan::{BlockPayload, Plan, RScrut};
use super::super::{ActiveAbi, LowerInput, LowerPassPlans, LoweredItem};
use super::{decline, emit, fn_opt, value, ErasedCastInfo, JsCx, ProgramPlans};

/// Output of function/static/vtable lowering pairing [`LoweredItem`] with whether
/// [`super::verify_ast::verify_decl`] already passed on the final emitted AST without subsequent
/// mutations in `finish` (Track 4 B2 Stage-7 verification elision hook).
pub(crate) struct LoweredOutput {
    pub item: LoweredItem,
    pub ast_verified: bool,
}

struct LoweredParams {
    params: Vec<String>,
    formal_param_names: HashSet<String>,
    param_names: HashSet<String>,
    unpacked_i64_params: Vec<(String, String, String)>,
    unpacked_i128_params: Vec<(String, [String; 4])>,
}

struct LoweredBody {
    body: Vec<Stmt>,
    declarations: Vec<(String, Option<Expr>)>,
    local_names: HashSet<String>,
}

/// Lowers a function body whose SSA form, plan and region tree are in hand.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "public lowering entrypoint used by unit tests and probes"
    )
)]
pub fn lower(
    input: &LowerInput<'_>,
    func: &Func,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
) -> Result<LoweredItem, Decline> {
    lower_with_ascii(input, func, plan, region, None)
}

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
    lower_with_pass_plans(
        input,
        func,
        plan,
        region,
        LowerPassPlans {
            ascii,
            soa,
            ..LowerPassPlans::default()
        },
    )
}

/// Full function-lowering entrypoint carrying Phase C whole-program plans,
/// [`crate::plan::flat_i64_array::FlatI64ArrayPlan`], full
/// [`super::ptr::cast_aggregate::ErasedCastFacts`], and the `ast_verified` flag for Track 4 B2.
pub(crate) fn lower_func_with_flat_and_erased_facts<S>(
    input: &LowerInput<'_>,
    func: &mires_jir_ssa::repr::VerifiedFunc<S>,
    pass_plans: LowerPassPlans<'_>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    erased_cast_facts: Option<&super::ptr::cast_aggregate::ErasedCastFacts>,
) -> Result<LoweredOutput, Decline> {
    lower_func_with_flat_and_erased_info(
        input,
        func,
        pass_plans,
        flat_i64_array,
        erased_cast_facts.map_or(ErasedCastInfo::Conservative, ErasedCastInfo::Facts),
    )
}

fn lower_func_with_flat_and_erased_info<S>(
    input: &LowerInput<'_>,
    func: &mires_jir_ssa::repr::VerifiedFunc<S>,
    pass_plans: LowerPassPlans<'_>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    erased_cast_info: ErasedCastInfo<'_>,
) -> Result<LoweredOutput, Decline> {
    if let Some(BodySemantic::Standard(
        op @ (mires_object::jir::semantic::StandardOperation::F64FromStr
        | mires_object::jir::semantic::StandardOperation::F32FromStr),
    )) = input.body.semantic()
    {
        if let Some(lowered) = crate::lower::semantic_ops::num::lower_float_from_str(
            input,
            op == mires_object::jir::semantic::StandardOperation::F32FromStr,
        ) {
            return lowered.map(|item| LoweredOutput {
                item,
                ast_verified: false,
            });
        }
    }
    let plan = crate::profile::time("lower.fuse", || {
        crate::lower::fuse::plan_with_utf16_str(
            func,
            input.origins,
            input.table,
            input.interns,
            input.opts,
            input.heap.is_some_and(|h| h.utf16_str_enabled),
        )
    });
    let structured = crate::profile::time("lower.structure", || {
        crate::lower::structure::structure(func, &plan, input.table)
    })?;
    crate::profile::time("lower.js_emit", || {
        lower_with_pass_plans_and_erased_info(
            input,
            func,
            &plan,
            structured.region,
            pass_plans,
            flat_i64_array,
            erased_cast_info,
        )
    })
}

/// [`lower`] carrying the full set of Phase C whole-program lowering plans.
pub fn lower_with_pass_plans(
    input: &LowerInput<'_>,
    func: &Func,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
    pass_plans: LowerPassPlans<'_>,
) -> Result<LoweredItem, Decline> {
    lower_with_pass_plans_and_erased_info(
        input,
        func,
        plan,
        region,
        pass_plans,
        None,
        ErasedCastInfo::Conservative,
    )
    .map(|out| out.item)
}

fn lower_with_pass_plans_and_erased_info(
    input: &LowerInput<'_>,
    func: &Func,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
    pass_plans: LowerPassPlans<'_>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
    erased_cast_info: ErasedCastInfo<'_>,
) -> Result<LoweredOutput, Decline> {
    let active_abi = input
        .phase
        .abi()
        .map(|abi| abi.for_target(input.name, func.item));
    let physical = active_abi.and_then(ActiveAbi::target);
    if let Some(lowered) = try_lower_noop_drop_glue(input, func, pass_plans.soa) {
        return Ok(LoweredOutput {
            item: lowered,
            ast_verified: false,
        });
    }
    let semantic = input.body.semantic();
    match semantic {
        Some(BodySemantic::JsExportOut) => return lower_js_export_out(input, func),
        Some(BodySemantic::JsMarshalToJs) => return lower_js_marshal_to_js(input, func),
        Some(BodySemantic::JsMarshalFromJs) => return lower_js_marshal_from_js(input, func),
        Some(BodySemantic::JsCodecToJs) => return lower_js_codec_to_js(input, func),
        Some(BodySemantic::JsCodecFromJs) => return lower_js_codec_from_js(input, func),
        _ => {}
    }
    if semantic
        == Some(BodySemantic::Standard(
            mires_object::jir::semantic::StandardOperation::SliceSort,
        ))
    {
        if let Some(lowered) = try_lower_slice_sort_verified(input, func, physical)? {
            return Ok(lowered);
        }
    }
    let mut cx = crate::profile::time("js_emit.build_cx", || {
        let mut cx = build_js_cx(input, func, plan, active_abi, pass_plans, flat_i64_array);
        cx.set_erased_cast_info(erased_cast_info);
        cx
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
            std::mem::take(&mut lowered_params.unpacked_i128_params),
        )
    })?;
    apply_local_post_passes(input, &mut lowered_body);
    crate::profile::time("js_emit.build_decl", || {
        build_function_decl(
            &mut cx,
            input,
            func,
            plan,
            lowered_params,
            lowered_body,
            pass_plans.readonly_callees,
        )
    })
}

fn is_soa_global_boxed_slice_ty(
    table: &mires_object::jir::types::TypeTable,
    soa: Option<&crate::plan::soa_vec::SoaPlan>,
    ty: mires_object::jir::semantic::TypeId,
) -> bool {
    let Some(soa) = soa.filter(|s| !s.is_empty()) else {
        return false;
    };
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if desc.candidate() != mires_object::jir::types::RepresentationCandidate::Box
        || desc.allocator() != mires_object::jir::types::AllocatorIdentity::Global
    {
        return false;
    }
    let mires_object::jir::types::TypeKind::Adt { args, .. } = &desc.kind else {
        return false;
    };
    let Some(&inner) = args.first() else {
        return false;
    };
    matches!(
        value::kind(table, table.peeled(inner)),
        Some(mires_object::jir::types::TypeKind::Slice(elem)) if soa.get(table, *elem).is_some()
    )
}

fn try_lower_noop_drop_glue(
    input: &LowerInput<'_>,
    func: &Func,
    soa: Option<&crate::plan::soa_vec::SoaPlan>,
) -> Option<LoweredItem> {
    let heap = input.heap?;
    let is_noop_soa_boxed_slice = soa.is_some_and(|s| s.is_noop_drop_fn(input.name))
        || match input.body.semantic() {
            Some(BodySemantic::DropGlue { ty, .. }) => {
                is_soa_global_boxed_slice_ty(input.table, soa, ty)
            }
            Some(BodySemantic::StdContainerDrop) if input.table.is_zst(func.sig.result) => {
                matches!(
                    func.sig.arguments.as_slice(),
                    [arg0] if value::pointee_of(input.table, *arg0)
                        .is_some_and(|pt| is_soa_global_boxed_slice_ty(input.table, soa, pt))
                )
            }
            _ => false,
        };
    let is_noop_str_or_vec = if let Some(BodySemantic::DropGlue { ty, .. }) = input.body.semantic()
    {
        let is_noop_str = heap.native_string_enabled
            && input.table.get(ty).is_some_and(|d| {
                d.candidate() == mires_object::jir::types::RepresentationCandidate::String
            });
        let is_noop_vec = heap.native_vec_enabled
            && !heap.non_rc_raw_alloc_reachable
            && crate::analysis::heap::is_direct_global_vec_ty(input.table, ty)
            && heap.is_native_vec_ty(input.table, ty)
            && !crate::analysis::heap::ty_effectively_needs_drop_for_heap(
                input.table,
                ty,
                heap,
                &BTreeSet::new(),
            );
        is_noop_str || is_noop_vec
    } else {
        false
    };
    if !is_noop_soa_boxed_slice && !is_noop_str_or_vec {
        return None;
    }
    let params: Vec<String> = (0..func.params().len()).map(|i| format!("$p{i}")).collect();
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
) -> Result<LoweredOutput, Decline> {
    let default_heap = crate::analysis::heap::HeapPlan::default();
    let boundary = super::export_boundary::BoundaryCx {
        table: input.table,
        interns: input.interns,
        heap: input.heap.unwrap_or(&default_heap),
        str_repr: input.str_repr,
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
        input.phase.bigints(),
        &super::loop_opt::ImmutableSliceFacts::default(),
        std::collections::BTreeMap::new(),
        None,
    )
}

/// Directly lowers an internal `BodySemantic::JsExportOut` helper (`link_section =
/// "mires.export.out.v1"`) emitted by `#[js_export] async fn`, replacing its dummy MIR body with
/// Rust→JS return marshaling (and `Result` unwrap/throw) before any MIR lowering runs.
fn lower_js_export_out(input: &LowerInput<'_>, func: &Func) -> Result<LoweredOutput, Decline> {
    let Some(&value_ty) = func.sig.arguments.first() else {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsExportOut function must take one argument",
        ));
    };
    let default_heap = crate::analysis::heap::HeapPlan::default();
    let boundary_check = super::export_boundary::BoundaryCx {
        table: input.table,
        interns: input.interns,
        heap: input.heap.unwrap_or(&default_heap),
        str_repr: input.str_repr,
    };
    if let Some(reason) = super::export_boundary::check_export_out_ty(&boundary_check, value_ty) {
        return Err(decline(OpClass::Host, reason));
    }
    lower_boundary_helper(input, |boundary, param| {
        super::export_boundary::lower_export_out_body(boundary, param, value_ty)
    })
}

/// Directly lowers an internal `BodySemantic::JsMarshalToJs` intrinsic (`link_section =
/// "mires.export.tojs.v1"`) backing `mires::marshal_to_js`, replacing its dummy MIR body with
/// Rust→JS value marshaling via [`super::export_boundary::MarshalRecorder`] /
/// [`super::export_boundary::FinalizedMarshalPool`] (preserving `Result<T, E>` as a tagged value).
fn lower_js_marshal_to_js(input: &LowerInput<'_>, func: &Func) -> Result<LoweredOutput, Decline> {
    let Some(&value_ty) = func.sig.arguments.first() else {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsMarshalToJs function must take one argument",
        ));
    };
    let default_heap = crate::analysis::heap::HeapPlan::default();
    let boundary_check = super::export_boundary::BoundaryCx {
        table: input.table,
        interns: input.interns,
        heap: input.heap.unwrap_or(&default_heap),
        str_repr: input.str_repr,
    };
    if let Some(reason) = super::export_boundary::check_marshal_output_ty(&boundary_check, value_ty)
    {
        return Err(decline(OpClass::Host, reason));
    }
    lower_boundary_helper(input, |boundary, param| {
        super::export_boundary::lower_marshal_to_js_body(boundary, param, value_ty)
    })
}

/// Directly lowers an internal `BodySemantic::JsMarshalFromJs` intrinsic (`link_section =
/// "mires.export.fromjs.v1"`) backing `mires::marshal_from_js`, replacing its dummy MIR body with
/// JS→Rust value marshaling via [`super::export_boundary::MarshalRecorder`] /
/// [`super::export_boundary::FinalizedMarshalPool`].
fn lower_js_marshal_from_js(input: &LowerInput<'_>, func: &Func) -> Result<LoweredOutput, Decline> {
    if func.sig.arguments.is_empty() {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsMarshalFromJs function must take one argument",
        ));
    }
    let ret_ty = func.sig.result;
    let default_heap = crate::analysis::heap::HeapPlan::default();
    let boundary_check = super::export_boundary::BoundaryCx {
        table: input.table,
        interns: input.interns,
        heap: input.heap.unwrap_or(&default_heap),
        str_repr: input.str_repr,
    };
    if let Some(reason) = super::export_boundary::check_marshal_input_ty(&boundary_check, ret_ty) {
        return Err(decline(OpClass::Host, reason));
    }
    lower_boundary_helper(input, |boundary, param| {
        super::export_boundary::lower_marshal_from_js_body_with_checks(
            boundary,
            param,
            ret_ty,
            input.opts.boundary_checks,
        )
    })
}

/// Directly lowers a compiler-driven `#[derive(ToJs)]` method (`BodySemantic::JsCodecToJs`,
/// `fn to_js(&self) -> JsValue`), replacing its fallback Rust MIR body with
/// [`super::export_boundary::MarshalRecorder`] / [`super::export_boundary::FinalizedMarshalPool`]
/// lowering under `WireStyle::JsonCodec`.
fn lower_js_codec_to_js(input: &LowerInput<'_>, func: &Func) -> Result<LoweredOutput, Decline> {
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
/// body with [`super::export_boundary::MarshalRecorder`] /
/// [`super::export_boundary::FinalizedMarshalPool`] lowering under `WireStyle::JsonCodec`.
fn lower_js_codec_from_js(input: &LowerInput<'_>, func: &Func) -> Result<LoweredOutput, Decline> {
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
        str_repr: input.str_repr,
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
        input.phase.bigints(),
        &super::loop_opt::ImmutableSliceFacts::default(),
        std::collections::BTreeMap::new(),
        None,
    )
}

fn build_js_cx<'a>(
    input: &LowerInput<'a>,
    func: &'a Func,
    plan: &'a Plan,
    active_abi: Option<ActiveAbi<'a>>,
    pass_plans: LowerPassPlans<'a>,
    flat_i64_array: Option<&'a crate::plan::flat_i64_array::FlatI64ArrayPlan>,
) -> JsCx<'a> {
    JsCx::with_plans_for_phase(
        func,
        plan,
        input.table,
        input.interns,
        input.opts,
        input.summary,
        ProgramPlans {
            origins: input.origins,
            origin_object: pass_plans.origin_object,
            items: input.items,
            drop_glue: input.drop_glue,
            vtables: input.vtables,
            vtable_pics: pass_plans
                .vtable_pics
                .unwrap_or(&super::unsize::EMPTY_VTABLE_PICS),
            active_abi,
            call_retargets: input.call_retargets,
            hoists_bigints: input.phase.bigints().is_some(),
            byte_views: input.byte_views,
            heap: input.heap,
            windowed_chunk_slice_params: pass_plans.windowed_chunk_slice_params,
            has_int_to_ptr: pass_plans.has_int_to_ptr,
            soa: pass_plans.soa,
            pod_flat: pass_plans.pod_flat,
            rc_cell_ops: pass_plans.rc_cell_ops,
            map_inline_ops: pass_plans.map_inline_ops,
            native_map_iters: pass_plans.native_map_iters,
            bounds_facts: pass_plans.bounds_facts,
            flat_i64_array,
            nested_clone: input.nested_clone,
            ascii: pass_plans.ascii,
            str_repr: input.str_repr,
            track_alloc_origins: input.phase.is_final() && input.opts.needs_lane_telemetry(),
            track_panic_unwind: input.track_panic_unwind,
        },
        input.phase,
    )
}

/// Binds physical slice/slot locals and expands flat direct-call ABI parameters,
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
        if cx.pair_arrays().is_skipped_decl(*value) {
            continue;
        }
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
        if cx.pair_arrays().is_skipped_decl(*value) || cx.is_skipped_scalar_entry_decl(*value) {
            continue;
        }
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

    let mut params: Vec<String> = Vec::with_capacity(func.params().len());
    let mut logical_param_names = Vec::new();
    let mut unpacked_i64_params: Vec<(String, String, String)> = Vec::new();
    let mut unpacked_i128_params: Vec<(String, [String; 4])> = Vec::new();
    for (position, param) in func.params().iter().enumerate() {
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
            cx.bind_pair(*param, super::i64_pair::I64PairExpr::from_names(lo, hi));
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
        } else if cx.is_i64_pair_value(*param) {
            let (lo, hi) = super::i64_pair::pair_names(name);
            params.push(name.to_owned());
            cx.bind_pair(
                *param,
                super::i64_pair::I64PairExpr::from_names(lo.clone(), hi.clone()),
            );
            unpacked_i64_params.push((name.to_owned(), lo, hi));
        } else if cx.is_i128_limbs_value(*param) {
            let lanes = super::i128_limbs::limb_names(name);
            params.push(name.to_owned());
            cx.bind_limbs(
                *param,
                super::i128_limbs::I128LimbsExpr::from_names(lanes.clone()),
            );
            unpacked_i128_params.push((name.to_owned(), lanes));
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
        let Some(&param) = func.params().get(pos) else {
            return Err(decline(
                OpClass::Other,
                format!("byte_str param position {pos} out of bounds"),
            ));
        };
        let expected = match bs_mode {
            crate::plan::abi_flat::ByteStrParam::Full => super::ByteViewMode::FullSlice,
            crate::plan::abi_flat::ByteStrParam::Sub => super::ByteViewMode::VarSlice,
        };
        if cx.byte_view(param).map(|bv| bv.mode()) != Some(expected) {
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
        unpacked_i128_params,
    })
}

/// Emits entry-block unpack assignments for `i64`/`i128` parameters whose scalar lanes are read in
/// the body, recording every newly unpacked lane name in `unpacked_pair_locals`.
fn emit_wide_param_entry_unpacks(
    mentions: &HashSet<String>,
    unpacked_i64_params: Vec<(String, String, String)>,
    unpacked_i128_params: Vec<(String, [String; 4])>,
    entry_unpacks: &mut Vec<Stmt>,
    unpacked_pair_locals: &mut Vec<String>,
) {
    for (canonical, lo, hi) in unpacked_i64_params {
        let uses_lo = mentions.contains(&lo);
        let uses_hi = mentions.contains(&hi);
        if !uses_lo && !uses_hi {
            continue;
        }
        let (lo_expr, hi_expr) = super::i64_pair::BigIntExpr::from_bigint(jsast::id(canonical))
            .unpack_to_pair()
            .into_pair();
        if uses_lo {
            entry_unpacks.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(lo.clone()),
                lo_expr,
            ));
            unpacked_pair_locals.push(lo);
        }
        if uses_hi {
            entry_unpacks.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(hi.clone()),
                hi_expr,
            ));
            unpacked_pair_locals.push(hi);
        }
    }
    for (canonical, lanes) in unpacked_i128_params {
        if !lanes.iter().any(|l| mentions.contains(l)) {
            continue;
        }
        let exprs = super::i128_limbs::I128LimbsExpr::unpack_bigint(
            super::i64_pair::BigIntExpr::from_bigint(jsast::id(canonical)),
        )
        .into_array();
        for (lane, expr) in lanes.into_iter().zip(exprs) {
            if mentions.contains(&lane) {
                entry_unpacks.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(lane.clone()),
                    expr,
                ));
                unpacked_pair_locals.push(lane);
            }
        }
    }
}

/// Emits the structured region tree, prepends lazy `i64`/`i128` entry unpacks, and builds the
/// prelude declaration list.
fn lower_body_regions(
    cx: &mut JsCx<'_>,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
    formal_param_names: &HashSet<String>,
    param_names: &HashSet<String>,
    unpacked_i64_params: Vec<(String, String, String)>,
    unpacked_i128_params: Vec<(String, [String; 4])>,
) -> Result<LoweredBody, Decline> {
    cx.init_boxed_cell_inits(formal_param_names);
    let (mut body, structure_temps) = emit::emit(cx, region)?;
    if let Some(last) = body.iter().rposition(|stmt| !matches!(stmt, Stmt::Loc(_))) {
        if matches!(body[last], Stmt::Return(None)) {
            body.truncate(last);
        }
    }
    let body_mentions_initial = (!unpacked_i64_params.is_empty()
        || !unpacked_i128_params.is_empty()
        || !plan.copy_temps.is_empty())
    .then(|| mentioned_names(&body));
    let mut entry_unpacks = Vec::new();
    let mut unpacked_pair_locals = Vec::new();
    for &param in cx.func.params() {
        if !cx.is_soa_boxed_value(param) {
            continue;
        }
        let Some(name) = cx.name_of(param) else {
            continue;
        };
        if !formal_param_names.contains(name) {
            continue;
        }
        if let Ok(ty) = cx.ty_of(param) {
            if let Some(layout) = cx.soa_layout(ty) {
                let name_owned = name.to_owned();
                let boxed =
                    cx.soa_box_one_expr(layout, jsast::id(name_owned.clone()), &mut entry_unpacks);
                entry_unpacks.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(name_owned),
                    boxed,
                ));
            }
        }
    }
    if let Some(mentions) = body_mentions_initial.as_ref() {
        emit_wide_param_entry_unpacks(
            mentions,
            unpacked_i64_params,
            unpacked_i128_params,
            &mut entry_unpacks,
            &mut unpacked_pair_locals,
        );
    }
    if !entry_unpacks.is_empty() {
        entry_unpacks.append(&mut body);
        body = entry_unpacks;
    }

    let mut declarations: Vec<(String, Option<Expr>)> = Vec::new();
    let mut declared: HashSet<String> = HashSet::new();
    for v in &plan.declared_order {
        if cx.pair_arrays().is_skipped_decl(*v)
            || cx.is_skipped_ptr_to_int_decl(*v)
            || cx.is_skipped_scalar_entry_decl(*v)
        {
            continue;
        }
        let Some(name) = cx.name_of(*v) else {
            return Err(decline(
                OpClass::Other,
                format!("declared value {} has no name in the plan", v.0),
            ));
        };
        if cx.is_i64_pair_value(*v) {
            let (lo, hi) = super::i64_pair::pair_names(name);
            for lane in [lo, hi] {
                if !formal_param_names.contains(&lane) && declared.insert(lane.clone()) {
                    declarations.push((lane, None));
                }
            }
            continue;
        }
        if cx.is_i128_limbs_value(*v) {
            for lane in super::i128_limbs::limb_names(name) {
                if !formal_param_names.contains(&lane) && declared.insert(lane.clone()) {
                    declarations.push((lane, None));
                }
            }
            continue;
        }
        if cx.is_bigint_native(*v) {
            if !formal_param_names.contains(name) && declared.insert(name.to_owned()) {
                declarations.push((name.to_owned(), None));
            }
            continue;
        }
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
        } else if declared.insert(name.to_owned()) {
            declarations.push((name.to_owned(), None));
        }
    }
    for lane in unpacked_pair_locals {
        if declared.insert(lane.clone()) {
            declarations.push((lane, None));
        }
    }
    for decl in cx.scalar_entry_decls() {
        if declared.insert(decl.clone()) {
            declarations.push((decl, None));
        }
    }
    let mut soa_cell_inits: Vec<Stmt> = Vec::new();
    for (cell, name) in &plan.cell_names {
        if cx
            .pair_arrays()
            .get(super::i64_pair::PairArrayRoot::Cell(*cell))
            .is_some()
        {
            continue;
        }
        if formal_param_names.contains(name) {
            continue;
        }
        if !declared.insert(name.clone()) {
            continue;
        }
        let init = if cx.is_soa_boxed_cell(*cell) {
            if let Some(layout) = cx.soa_layout(cx.func.cells[*cell].ty) {
                let entries = layout
                    .fields
                    .iter()
                    .map(|f| (f.col_name.clone(), jsast::array(vec![jsast::num(0.0)])))
                    .collect();
                soa_cell_inits.push(jsast::assign_stmt(
                    jsast::AssignTarget::ident(name.clone()),
                    jsast::object(entries),
                ));
            }
            None
        } else {
            (cx.cell_boxed(*cell) && !cx.state.boxed_cell_inits.prelude_elided.contains(cell))
                .then(|| super::boxed_cell_empty_init(cx.table, cx.func.cells[*cell].ty))
        };
        declarations.push((name.clone(), init));
    }
    if !soa_cell_inits.is_empty() {
        soa_cell_inits.append(&mut body);
        body = soa_cell_inits;
    }
    for info in cx.pair_arrays().arrays.values() {
        match &info.storage {
            super::i64_pair::PairArrayStorage::ScalarSlots { slots } => {
                for (lo, hi) in slots.values() {
                    for lane in [lo, hi] {
                        if declared.insert(lane.clone()) {
                            declarations.push((lane.clone(), None));
                        }
                    }
                }
            }
            super::i64_pair::PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                for lane in [lo_arr, hi_arr] {
                    if declared.insert(lane.clone()) {
                        declarations.push((lane.clone(), None));
                    }
                }
            }
            super::i64_pair::PairArrayStorage::InterleavedTypedArray { arr } => {
                if declared.insert(arr.clone()) {
                    declarations.push((arr.clone(), None));
                }
            }
        }
    }
    if let Some(invoke) = &plan.invoke {
        for name in invoke.declared_locals() {
            if declared.insert(name.to_owned()) {
                declarations.push((name.to_owned(), None));
            }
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
        for lane in super::i128_limbs::limb_names(name) {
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

fn apply_local_post_passes(input: &LowerInput<'_>, lowered_body: &mut LoweredBody) {
    let passes = PassConfig::from_opts(input.opts);
    if passes.fn_opt() {
        fn_opt::run_local_passes(
            &mut lowered_body.body,
            &mut lowered_body.declarations,
            &mut lowered_body.local_names,
            fn_opt::LocalOptConfig {
                ast_dce: passes.ast_dce(),
            },
        );
    }
    if !lowered_body.declarations.is_empty() {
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
    readonly_callees: Option<&std::sync::Arc<BTreeSet<JsName>>>,
) -> Result<LoweredOutput, Decline> {
    let LoweredParams {
        params,
        formal_param_names,
        ..
    } = lowered_params;
    let LoweredBody {
        body, declarations, ..
    } = lowered_body;
    let mut out = Vec::new();
    if cx.utf16_str_enabled()
        && params.len() == 1
        && input.opts.is_optimized()
        && crate::analysis::utf16_str::is_host_string_code_units_collect(
            func,
            input.table,
            input.interns,
        )
    {
        let p0 = jsast::id(params[0].clone());
        let len = jsast::member(p0.clone(), "length");
        let cond = jsast::binary(
            jsast::BinOp::And,
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::type_of(p0.clone()),
                jsast::string("string"),
            ),
            jsast::binary(jsast::BinOp::Le, len.clone(), jsast::num(1_073_741_823.0)),
        );
        out.push(jsast::if_(
            cond,
            vec![jsast::ret(jsast::object_of(vec![
                ("buf", p0),
                ("len", len),
            ]))],
        ));
    }
    if !declarations.is_empty() {
        out.push(jsast::lets(declarations));
    }
    out.extend(body);

    if input.body.semantic() == Some(BodySemantic::PanicImpl) {
        out = jsast::wrap_panic_impl_body(out);
    }

    let decl = jsast::function(input.name.as_str(), params, out);
    let mut slice_facts = super::loop_opt::ImmutableSliceFacts::default();
    if input.phase.is_final() {
        let is_readonly_scalar_slice = |ty: mires_object::jir::semantic::TypeId| -> bool {
            let Some(mires_object::jir::types::TypeKind::Reference {
                mutable: false,
                pointee,
            }) = input.table.get(input.table.peeled(ty)).map(|d| &d.kind)
            else {
                return false;
            };
            let Some(mires_object::jir::types::TypeKind::Slice(elem)) = input
                .table
                .get(input.table.peeled(*pointee))
                .map(|d| &d.kind)
            else {
                return false;
            };
            matches!(
                input.table.get(input.table.peeled(*elem)).map(|d| &d.kind),
                Some(
                    mires_object::jir::types::TypeKind::Integer { .. }
                        | mires_object::jir::types::TypeKind::Float(_)
                        | mires_object::jir::types::TypeKind::Bool
                        | mires_object::jir::types::TypeKind::Char
                )
            )
        };
        for &param in func.params() {
            let Ok(ty) = cx.ty_of(param) else { continue };
            if input.table.pointer_form(ty) != Some(mires_object::jir::types::PointerForm::FatSlice)
                && !(input.str_repr.is_fat() && value::is_const_str_ptr(input.table, ty))
            {
                continue;
            }
            if cx.utf16_str_enabled()
                && crate::analysis::utf16_str::is_utf16_str_slice_carrier(input.table, ty)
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
            if is_boxed_param {
                continue;
            }
            let ro_scalar = is_readonly_scalar_slice(ty);
            if formal_param_names.contains(name) {
                slice_facts.descriptors.insert(name.to_owned());
                if ro_scalar {
                    slice_facts.readonly_descriptors.insert(name.to_owned());
                }
            } else if ro_scalar {
                let buf = format!("{name}$buf");
                let off = format!("{name}$off");
                if formal_param_names.contains(&buf) && formal_param_names.contains(&off) {
                    slice_facts.readonly_flat_pairs.push((buf, off));
                }
            }
        }
    }
    let allocation_origins = if input.phase.is_final() && input.opts.needs_lane_telemetry() {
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
        if input.phase.is_final() {
            plan.source_names.clone()
        } else {
            Vec::new()
        },
        cx.take_zombies(),
        allocation_origins,
        input.phase.bigints(),
        &slice_facts,
        cx.take_hoisted_consts(),
        readonly_callees,
    )
}

#[cfg(test)]
fn try_lower_slice_sort(
    input: &LowerInput<'_>,
    func: &Func,
    physical: Option<&crate::plan::abi_flat::FlatSig>,
) -> Result<Option<LoweredItem>, Decline> {
    try_lower_slice_sort_verified(input, func, physical).map(|opt| opt.map(|out| out.item))
}

/// Host-delegated lowering for `core::slice::sort::{stable,unstable}::sort`
/// (`StandardOperation::SliceSort`). Replaces the fallback insertion-sort body with a direct call
/// to a monomorphic runtime helper (`__rt.slice_sort_val`, `__rt.slice_sort_ind`, or
/// `__rt.slice_sort_str` for `&str`/`NativeString` under `Ord::lt`), or a bare `return;` for ZST
/// element types.
#[expect(
    clippy::too_many_lines,
    reason = "slice sort lowering handles specialized runtime helpers and monomorphized comparators with shared guard setup"
)]
fn try_lower_slice_sort_verified(
    input: &LowerInput<'_>,
    func: &Func,
    physical: Option<&crate::plan::abi_flat::FlatSig>,
) -> Result<Option<LoweredOutput>, Decline> {
    use mires_jir_ssa::repr::{OpKind, RCallee};
    use mires_object::jir::semantic::{CallSemantic, StandardOperation};
    use mires_object::jir::types::TypeKind;

    let is_flat_single_lane_sig = |sig: &crate::plan::abi_flat::FlatSig| {
        sig.result.is_none()
            && sig.spill == 0
            && !sig.returns_out_field
            && sig.slice_jir_positions().is_empty()
            && sig.off_zero_slice_jir_positions().is_empty()
            && sig.byte_str_jir_positions().is_empty()
            && sig.tagged_jir_positions().is_empty()
            && sig.recursive_jir_positions().is_empty()
            && sig.i64_pair_jir_positions().is_empty()
    };
    let physical_ok = match physical {
        None => true,
        Some(sig) => is_flat_single_lane_sig(sig) && sig.params.first().is_none_or(Option::is_none),
    };
    if !physical_ok
        || func.params().is_empty()
        || func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
    {
        return Ok(None);
    }
    let capture_count = func.params().len() - 1;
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
    if !elem_desc.layout.is_sized() {
        return Ok(None);
    }
    let capture_params: Vec<String> = if capture_count == 1 {
        vec!["_is_less".to_owned()]
    } else {
        (0..capture_count)
            .map(|i| format!("_is_less_{i}"))
            .collect()
    };
    let params: Vec<String> = std::iter::once("_v".to_owned())
        .chain(capture_params.iter().cloned())
        .collect();
    if elem_desc.layout.is_zst() {
        let decl = jsast::function(input.name.as_str(), params, vec![jsast::ret_void()]);
        return finish(
            input,
            decl,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            input.phase.bigints(),
            &super::loop_opt::ImmutableSliceFacts::default(),
            std::collections::BTreeMap::new(),
            None,
        )
        .map(Some);
    }
    let mut cmp_target = None;
    'search: for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                args,
                semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                ..
            } = &op.kind
            {
                cmp_target = Some((*item, *link_name, args.clone()));
                break 'search;
            }
        }
    }
    let Some((cmp_item, cmp_link_name, cmp_args)) = cmp_target else {
        return Ok(None);
    };
    // Verify `SliceSortCmp` expects the exact 1:1 capture parameters from `SliceSort` followed by
    // `(a, b)` and has no Phase-C JS parameter lane splits so flattened comparator signatures
    // never mismatch arity or argument order.
    let cmp_physical_ok = input
        .phase
        .abi()
        .and_then(|abi| abi.plan.call_signature(cmp_item))
        .is_none_or(|sig| {
            is_flat_single_lane_sig(sig)
                && sig.params.len() >= 2
                && sig.params[sig.params.len() - 2..]
                    .iter()
                    .all(Option::is_none)
        });
    if !cmp_physical_ok {
        return Ok(None);
    }
    let cmp_args_ok = if capture_count == 1 && cmp_args.is_empty() {
        true
    } else {
        cmp_args.len() == capture_count + 2
            && slice_sort_capture_args_match_params(func, input.table, &cmp_args[..capture_count])
    };
    if !cmp_args_ok {
        return Ok(None);
    }
    let cmp_name = match input.call_retargets.get(&cmp_item) {
        Some(name) => name.as_str().to_owned(),
        None => {
            let Some(name) = input.interns.str(cmp_link_name) else {
                return Ok(None);
            };
            name.to_owned()
        }
    };
    let is_std_lt = capture_count == 1
        && func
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
        let v_off = jsast::member(jsast::id("_v"), mires_jsast::ptr::OFF);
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
            jsast::let_("_l", jsast::member(jsast::id("_v"), mires_jsast::ptr::LEN)),
            jsast::if_(
                jsast::binary(jsast::BinOp::Lt, jsast::id("_l"), jsast::num(2.0)),
                vec![jsast::ret_void()],
            ),
            jsast::let_("_b", jsast::member(jsast::id("_v"), mires_jsast::ptr::BUF)),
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
                jsast::member(jsast::id("_v"), mires_jsast::ptr::BUF),
                jsast::member(jsast::id("_v"), mires_jsast::ptr::OFF),
                jsast::id("_sl"),
                jsast::boolean(is_native_str),
            ],
        );
        vec![
            jsast::let_("_sl", jsast::member(jsast::id("_v"), mires_jsast::ptr::LEN)),
            jsast::if_(
                jsast::binary(jsast::BinOp::Lt, jsast::id("_sl"), jsast::num(2.0)),
                vec![jsast::ret_void()],
            ),
            jsast::expr_stmt(call),
        ]
    } else if !is_indirect && input.opts.is_optimized() {
        build_monomorphized_direct_slice_sort(&cmp_name, &capture_params)
    } else if is_indirect
        && input.opts.is_optimized()
        && input.opts.profile != Some(mires_object::opts::Profile::ReleaseSize)
    {
        build_monomorphized_indirect_slice_sort(&cmp_name, &capture_params)
    } else {
        let helper = if is_indirect {
            "slice_sort_ind"
        } else {
            "slice_sort_val"
        };
        let (rt_env, rt_cmp) = if capture_count == 1 {
            (jsast::id("_is_less"), jsast::id(cmp_name))
        } else {
            let mut call_args: Vec<jsast::Expr> = capture_params.iter().map(jsast::id).collect();
            call_args.push(jsast::id("_a"));
            call_args.push(jsast::id("_b"));
            (
                jsast::null(),
                jsast::arrow(
                    vec!["_".to_owned(), "_a".to_owned(), "_b".to_owned()],
                    jsast::call(jsast::id(cmp_name), call_args),
                ),
            )
        };
        let call = jsast::rt_call(
            helper,
            vec![
                jsast::member(jsast::id("_v"), mires_jsast::ptr::BUF),
                jsast::member(jsast::id("_v"), mires_jsast::ptr::OFF),
                jsast::id("_sl"),
                rt_env,
                rt_cmp,
            ],
        );
        vec![
            jsast::let_("_sl", jsast::member(jsast::id("_v"), mires_jsast::ptr::LEN)),
            jsast::if_(
                jsast::binary(jsast::BinOp::Lt, jsast::id("_sl"), jsast::num(2.0)),
                vec![jsast::ret_void()],
            ),
            jsast::expr_stmt(call),
        ]
    };
    let decl = jsast::function(input.name.as_str(), params, body);
    finish(
        input,
        decl,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        input.phase.bigints(),
        &super::loop_opt::ImmutableSliceFacts::default(),
        std::collections::BTreeMap::new(),
        None,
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
/// Verifies that the leading `cmp_args` passed to `SliceSortCmp` trace 1:1 in exact order to
/// `func.params()[1..]` (supporting pass-through `Copy`/`Move`, reborrows, and un-simplified
/// `abi_flat` `Aggregate`+`BorrowView`+`Deref`+`Field` / `CellAlloc`+`CellStore`+`Deref` chains).
fn slice_sort_capture_args_match_params(
    func: &Func,
    table: &mires_object::jir::types::TypeTable,
    cmp_args: &[mires_jir_ssa::repr::ValueId],
) -> bool {
    use mires_jir_ssa::repr::{CellId, OpKind, Proj, Root, ValueId};

    let expected_params = &func.params()[1..];
    if cmp_args.len() != expected_params.len() {
        return false;
    }
    if cmp_args == expected_params {
        return true;
    }
    let mut def_op: std::collections::BTreeMap<ValueId, &mires_jir_ssa::repr::Op> =
        std::collections::BTreeMap::new();
    let mut single_cell_store: std::collections::BTreeMap<CellId, Option<ValueId>> =
        std::collections::BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                def_op.insert(res, op);
            }
            if let OpKind::CellStore { cell, v } = op.kind {
                single_cell_store
                    .entry(cell)
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(v));
            }
        }
    }
    let trace_to_param = |mut v: ValueId| -> Option<ValueId> {
        for _ in 0..16 {
            if expected_params.contains(&v) {
                return Some(v);
            }
            let op = *def_op.get(&v)?;
            v = match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) => *src,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                } if path.as_slice() == [Proj::Deref] => *src,
                OpKind::Deref(ptr) => {
                    let ptr_op = *def_op.get(ptr)?;
                    match &ptr_op.kind {
                        OpKind::BorrowView {
                            root: Root::Value(agg),
                            path,
                            ..
                        } if path.is_empty() => *agg,
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            path,
                            ..
                        } if path.is_empty() => (*single_cell_store.get(cell)?)?,
                        _ => return None,
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    let mut cur = *base;
                    for _ in 0..8 {
                        let base_op = *def_op.get(&cur)?;
                        match &base_op.kind {
                            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                            OpKind::Deref(ptr) => {
                                let ptr_op = *def_op.get(ptr)?;
                                if let OpKind::BorrowView {
                                    root: Root::Value(agg),
                                    path,
                                    ..
                                } = &ptr_op.kind
                                {
                                    if path.is_empty() {
                                        cur = *agg;
                                        continue;
                                    }
                                }
                                return None;
                            }
                            OpKind::Aggregate { fields, .. } => {
                                cur = *fields.get(*field as usize)?;
                                break;
                            }
                            _ => return None,
                        }
                    }
                    cur
                }
                OpKind::CellLoad(cell) => (*single_cell_store.get(cell)?)?,
                _ => return None,
            };
        }
        expected_params.contains(&v).then_some(v)
    };
    cmp_args
        .iter()
        .zip(expected_params.iter())
        .all(|(&arg, &expected)| {
            trace_to_param(arg) == Some(expected)
                || func
                    .ty(arg)
                    .zip(func.ty(expected))
                    .is_some_and(|(a_ty, e_ty)| a_ty == e_ty && table.is_zst(a_ty))
        })
}

#[expect(
    clippy::too_many_lines,
    reason = "structured JS AST emission for monomorphized insertion + bottom-up merge sort"
)]
pub(crate) fn build_monomorphized_direct_slice_sort(
    cmp_name: &str,
    capture_params: &[String],
) -> Vec<Stmt> {
    use jsast::{AssignTarget, BinOp, CompoundOp};
    use mires_jsast::ptr::{BUF, LEN, OFF};

    fn id(s: &str) -> jsast::Expr {
        jsast::id(s)
    }
    let num = jsast::num;
    let bin = jsast::binary;
    let idx = jsast::index;
    let set_id = |var: &str, rhs: jsast::Expr| jsast::assign_stmt(AssignTarget::ident(var), rhs);
    let set_idx = |arr: &str, i: jsast::Expr, rhs: jsast::Expr| {
        jsast::assign_stmt(AssignTarget::index(id(arr), i), rhs)
    };
    let add_assign = |var: &str, rhs: jsast::Expr| {
        jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            AssignTarget::ident(var),
            rhs,
        ))
    };
    let sub_assign = |var: &str, rhs: jsast::Expr| {
        jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Sub,
            AssignTarget::ident(var),
            rhs,
        ))
    };
    let set_ra =
        |off_expr: jsast::Expr| jsast::assign_stmt(AssignTarget::member(id("_sra"), OFF), off_expr);
    let set_rb =
        |off_expr: jsast::Expr| jsast::assign_stmt(AssignTarget::member(id("_srb"), OFF), off_expr);
    let cmp_call = |a: &str, b: &str| {
        let mut args: Vec<jsast::Expr> = capture_params.iter().map(|p| id(p)).collect();
        args.push(id(a));
        args.push(id(b));
        jsast::call(id(cmp_name), args)
    };

    let emit_dw = dynamic_witness::enabled();
    let entry_bounds_check = || {
        dynamic_witness::js_shadow_abort_stmt(
            WitnessPass::SliceSort,
            "monomorphized direct slice_sort bounds violated",
            bin(
                BinOp::And,
                bin(BinOp::Ne, id("_sb"), Expr::Null),
                bin(
                    BinOp::And,
                    bin(BinOp::Ge, id("_so"), num(0.0)),
                    bin(
                        BinOp::Le,
                        bin(BinOp::Add, id("_so"), id("_sl")),
                        jsast::member(id("_sb"), "length"),
                    ),
                ),
            ),
        )
    };
    let post_invariant_check = || {
        dynamic_witness::js_shadow_abort_stmt(
            WitnessPass::SliceSort,
            "monomorphized direct slice_sort length/buffer invariant violated",
            bin(
                BinOp::And,
                bin(
                    BinOp::And,
                    bin(BinOp::StrictEq, jsast::member(id("_v"), BUF), id("_sb")),
                    bin(BinOp::StrictEq, jsast::member(id("_v"), OFF), id("_so")),
                ),
                bin(
                    BinOp::And,
                    bin(BinOp::StrictEq, jsast::member(id("_v"), LEN), id("_sl")),
                    bin(
                        BinOp::Le,
                        bin(BinOp::Add, id("_so"), id("_sl")),
                        jsast::member(id("_sb"), "length"),
                    ),
                ),
            ),
        )
    };

    // len === 2 fast path
    let mut len2_body = vec![jsast::if_(
        cmp_call("_srb", "_sra"),
        vec![
            jsast::let_("_st", idx(id("_sb"), id("_so"))),
            set_idx(
                "_sb",
                id("_so"),
                idx(id("_sb"), bin(BinOp::Add, id("_so"), num(1.0))),
            ),
            set_idx("_sb", bin(BinOp::Add, id("_so"), num(1.0)), id("_st")),
        ],
    )];
    if emit_dw {
        len2_body.push(post_invariant_check());
    }
    len2_body.push(jsast::ret_void());
    let len2_if = jsast::if_(bin(BinOp::StrictEq, id("_sl"), num(2.0)), len2_body);

    // len <= 16 zero-alloc find-then-shift insertion sort (panic-safe valid permutation on throw)
    let mut small_body = vec![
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
                                set_idx(
                                    "_sb",
                                    id("_sk"),
                                    idx(id("_sb"), bin(BinOp::Sub, id("_sk"), num(1.0))),
                                ),
                                sub_assign("_sk", num(1.0)),
                            ],
                        ),
                        set_idx("_sb", bin(BinOp::Add, id("_sj"), num(1.0)), id("_st")),
                    ],
                ),
                add_assign("_si", num(1.0)),
            ],
        ),
    ];
    if emit_dw {
        small_body.push(post_invariant_check());
    }
    small_body.push(jsast::ret_void());
    let small_if = jsast::if_(bin(BinOp::Le, id("_sl"), num(16.0)), small_body);

    // len > 16: O(N) zero-alloc already-sorted pre-check before allocating Int32Array buffers
    let sorted_precheck = vec![
        jsast::let_("_sord", jsast::boolean(true)),
        jsast::let_("_si", num(1.0)),
        jsast::while_(
            bin(BinOp::Lt, id("_si"), id("_sl")),
            vec![
                jsast::let_("_sp", bin(BinOp::Add, id("_so"), id("_si"))),
                set_ra(id("_sp")),
                set_rb(bin(BinOp::Sub, id("_sp"), num(1.0))),
                jsast::if_(
                    cmp_call("_sra", "_srb"),
                    vec![set_id("_sord", jsast::boolean(false)), Stmt::Break(None)],
                ),
                add_assign("_si", num(1.0)),
            ],
        ),
        jsast::if_(
            id("_sord"),
            if emit_dw {
                vec![post_invariant_check(), jsast::ret_void()]
            } else {
                vec![jsast::ret_void()]
            },
        ),
    ];

    // len > 16: index-based 16-element insertion runs + iterative bottom-up merge sort
    let init_indices = vec![
        jsast::let_("_sa", jsast::new(id("Int32Array"), vec![id("_sl")])),
        set_id("_si", num(0.0)),
        jsast::while_(
            bin(BinOp::Lt, id("_si"), id("_sl")),
            vec![
                set_idx("_sa", id("_si"), bin(BinOp::Add, id("_so"), id("_si"))),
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
                        jsast::let_("_soj", idx(id("_sa"), id("_sj"))),
                        set_rb(id("_soj")),
                        jsast::if_(
                            cmp_call("_sra", "_srb"),
                            vec![
                                set_id("_sch", jsast::boolean(true)),
                                set_idx("_sa", bin(BinOp::Add, id("_sj"), num(1.0)), id("_soj")),
                                sub_assign("_sj", num(1.0)),
                                jsast::while_(
                                    bin(BinOp::Ge, id("_sj"), id("_ss")),
                                    vec![
                                        set_id("_soj", idx(id("_sa"), id("_sj"))),
                                        set_rb(id("_soj")),
                                        jsast::if_(
                                            jsast::not(cmp_call("_sra", "_srb")),
                                            vec![Stmt::Break(None)],
                                        ),
                                        set_idx(
                                            "_sa",
                                            bin(BinOp::Add, id("_sj"), num(1.0)),
                                            id("_soj"),
                                        ),
                                        sub_assign("_sj", num(1.0)),
                                    ],
                                ),
                                set_idx("_sa", bin(BinOp::Add, id("_sj"), num(1.0)), id("_soi")),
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
                                        set_id("_sch", jsast::boolean(true)),
                                        jsast::let_("_sai", idx(id("_sa"), id("_si"))),
                                        jsast::let_("_saj", idx(id("_sa"), id("_sj"))),
                                        set_ra(id("_saj")),
                                        set_rb(id("_sai")),
                                        Stmt::LoopForever(vec![jsast::if_else(
                                            cmp_call("_sra", "_srb"),
                                            vec![
                                                set_idx("_sc", id("_sk"), id("_saj")),
                                                add_assign("_sk", num(1.0)),
                                                add_assign("_sj", num(1.0)),
                                                jsast::if_(
                                                    bin(BinOp::Ge, id("_sj"), id("_shi")),
                                                    vec![Stmt::Break(None)],
                                                ),
                                                set_id("_saj", idx(id("_sa"), id("_sj"))),
                                                set_ra(id("_saj")),
                                            ],
                                            vec![
                                                set_idx("_sc", id("_sk"), id("_sai")),
                                                add_assign("_sk", num(1.0)),
                                                add_assign("_si", num(1.0)),
                                                jsast::if_(
                                                    bin(BinOp::Ge, id("_si"), id("_smid")),
                                                    vec![Stmt::Break(None)],
                                                ),
                                                set_id("_sai", idx(id("_sa"), id("_si"))),
                                                set_rb(id("_sai")),
                                            ],
                                        )]),
                                    ],
                                ),
                            ],
                        ),
                        jsast::while_(
                            bin(BinOp::Lt, id("_si"), id("_smid")),
                            vec![
                                set_idx("_sc", id("_sk"), idx(id("_sa"), id("_si"))),
                                add_assign("_si", num(1.0)),
                                add_assign("_sk", num(1.0)),
                            ],
                        ),
                        jsast::while_(
                            bin(BinOp::Lt, id("_sj"), id("_shi")),
                            vec![
                                set_idx("_sc", id("_sk"), idx(id("_sa"), id("_sj"))),
                                add_assign("_sj", num(1.0)),
                                add_assign("_sk", num(1.0)),
                            ],
                        ),
                        add_assign("_slo", id("_s2w")),
                    ],
                ),
                jsast::let_("_st", id("_sa")),
                set_id("_sa", id("_sc")),
                set_id("_sc", id("_st")),
                set_id("_sw", id("_s2w")),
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
        set_id("_si", num(0.0)),
        jsast::while_(
            bin(BinOp::Lt, id("_si"), id("_sl")),
            vec![
                set_idx("_stp", id("_si"), idx(id("_sb"), idx(id("_sa"), id("_si")))),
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
                set_id("_si", num(0.0)),
                jsast::while_(
                    bin(BinOp::Lt, id("_si"), id("_sl")),
                    vec![
                        set_idx(
                            "_sb",
                            bin(BinOp::Add, id("_so"), id("_si")),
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
    ];
    if emit_dw {
        stmts.push(entry_bounds_check());
    }
    stmts.extend([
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
    ]);
    stmts.extend(sorted_precheck);
    stmts.extend(init_indices);
    stmts.extend(run_sort);
    stmts.extend(merge_sort);
    stmts.extend(writeback);
    if emit_dw {
        stmts.push(post_invariant_check());
    }
    stmts
}

/// Emits a monomorphized, spec-stable, panic-safe, re-entrant inline sort for indirect
/// (`is_indirect`) slices under optimized non-`ReleaseSize` profiles, passing direct element
/// object references (`_sb[i]`) straight to `cmp_name` with zero `{ $b, $o }` wrapper allocations
/// and syncing `_boxes` via `__rt.sync_boxes`.
#[expect(
    clippy::too_many_lines,
    reason = "structured JS AST emission for monomorphized indirect insertion + bottom-up merge sort"
)]
pub(crate) fn build_monomorphized_indirect_slice_sort(
    cmp_name: &str,
    capture_params: &[String],
) -> Vec<Stmt> {
    use jsast::{AssignTarget, BinOp, CompoundOp};
    use mires_jsast::ptr::{BUF, LEN, OFF};

    fn id(s: &str) -> jsast::Expr {
        jsast::id(s)
    }
    let num = jsast::num;
    let bin = jsast::binary;
    let idx = jsast::index;
    let set_id = |var: &str, rhs: jsast::Expr| jsast::assign_stmt(AssignTarget::ident(var), rhs);
    let set_idx = |arr: &str, i: jsast::Expr, rhs: jsast::Expr| {
        jsast::assign_stmt(AssignTarget::index(id(arr), i), rhs)
    };
    let add_assign = |var: &str, rhs: jsast::Expr| {
        jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Add,
            AssignTarget::ident(var),
            rhs,
        ))
    };
    let sub_assign = |var: &str, rhs: jsast::Expr| {
        jsast::expr_stmt(jsast::compound_assign(
            CompoundOp::Sub,
            AssignTarget::ident(var),
            rhs,
        ))
    };
    let cmp_call = |a: jsast::Expr, b: jsast::Expr| {
        let mut args: Vec<jsast::Expr> = capture_params.iter().map(|p| id(p)).collect();
        args.push(a);
        args.push(b);
        jsast::call(id(cmp_name), args)
    };
    let sync_boxes = |len_expr: jsast::Expr| {
        jsast::expr_stmt(jsast::rt_call(
            mires_runtime::rt_helper::ShimHelper::SyncBoxes.js_name(),
            vec![id("_sb"), id("_so"), len_expr],
        ))
    };

    let emit_dw = dynamic_witness::enabled();
    let entry_bounds_check = || {
        dynamic_witness::js_shadow_abort_stmt(
            WitnessPass::SliceSort,
            "monomorphized indirect slice_sort bounds violated",
            bin(
                BinOp::And,
                bin(BinOp::Ne, id("_sb"), Expr::Null),
                bin(
                    BinOp::And,
                    bin(BinOp::Ge, id("_so"), num(0.0)),
                    bin(
                        BinOp::Le,
                        bin(BinOp::Add, id("_so"), id("_sl")),
                        jsast::member(id("_sb"), "length"),
                    ),
                ),
            ),
        )
    };
    let post_invariant_check = || {
        dynamic_witness::js_shadow_abort_stmt(
            WitnessPass::SliceSort,
            "monomorphized indirect slice_sort length/buffer invariant violated",
            bin(
                BinOp::And,
                bin(
                    BinOp::And,
                    bin(BinOp::StrictEq, jsast::member(id("_v"), BUF), id("_sb")),
                    bin(BinOp::StrictEq, jsast::member(id("_v"), OFF), id("_so")),
                ),
                bin(
                    BinOp::And,
                    bin(BinOp::StrictEq, jsast::member(id("_v"), LEN), id("_sl")),
                    bin(
                        BinOp::Le,
                        bin(BinOp::Add, id("_so"), id("_sl")),
                        jsast::member(id("_sb"), "length"),
                    ),
                ),
            ),
        )
    };

    // len === 2 fast path
    let mut len2_body = vec![
        jsast::let_("_s0", idx(id("_sb"), id("_so"))),
        jsast::let_("_s1", idx(id("_sb"), bin(BinOp::Add, id("_so"), num(1.0)))),
        jsast::if_(
            cmp_call(id("_s1"), id("_s0")),
            vec![
                set_idx("_sb", id("_so"), id("_s1")),
                set_idx("_sb", bin(BinOp::Add, id("_so"), num(1.0)), id("_s0")),
                sync_boxes(num(2.0)),
            ],
        ),
    ];
    if emit_dw {
        len2_body.push(post_invariant_check());
    }
    len2_body.push(jsast::ret_void());
    let len2_if = jsast::if_(bin(BinOp::StrictEq, id("_sl"), num(2.0)), len2_body);

    // len <= 16 zero-alloc find-then-shift insertion sort (panic-safe valid permutation on throw;
    // syncs `_boxes` only when mutated, including on unwind before rethrowing).
    let small_loop = vec![
        jsast::let_("_si", bin(BinOp::Add, id("_so"), num(1.0))),
        jsast::while_(
            bin(BinOp::Lt, id("_si"), id("_se")),
            vec![
                jsast::let_("_sv", idx(id("_sb"), id("_si"))),
                jsast::if_(
                    cmp_call(
                        id("_sv"),
                        idx(id("_sb"), bin(BinOp::Sub, id("_si"), num(1.0))),
                    ),
                    vec![
                        jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(2.0))),
                        jsast::while_(
                            bin(BinOp::Ge, id("_sj"), id("_so")),
                            vec![
                                jsast::if_(
                                    jsast::not(cmp_call(id("_sv"), idx(id("_sb"), id("_sj")))),
                                    vec![Stmt::Break(None)],
                                ),
                                sub_assign("_sj", num(1.0)),
                            ],
                        ),
                        set_id("_sch", jsast::boolean(true)),
                        jsast::let_("_sk", id("_si")),
                        jsast::while_(
                            bin(BinOp::Gt, id("_sk"), bin(BinOp::Add, id("_sj"), num(1.0))),
                            vec![
                                set_idx(
                                    "_sb",
                                    id("_sk"),
                                    idx(id("_sb"), bin(BinOp::Sub, id("_sk"), num(1.0))),
                                ),
                                sub_assign("_sk", num(1.0)),
                            ],
                        ),
                        set_idx("_sb", bin(BinOp::Add, id("_sj"), num(1.0)), id("_sv")),
                    ],
                ),
                add_assign("_si", num(1.0)),
            ],
        ),
    ];
    let mut small_body = vec![
        jsast::let_("_se", bin(BinOp::Add, id("_so"), id("_sl"))),
        jsast::let_("_sch", jsast::boolean(false)),
        Stmt::TryCatch {
            body: small_loop,
            binding: "_sex".to_owned(),
            handler: vec![
                jsast::if_(id("_sch"), vec![sync_boxes(id("_sl"))]),
                jsast::throw(id("_sex")),
            ],
        },
        jsast::if_(id("_sch"), vec![sync_boxes(id("_sl"))]),
    ];
    if emit_dw {
        small_body.push(post_invariant_check());
    }
    small_body.push(jsast::ret_void());
    let small_if = jsast::if_(bin(BinOp::Le, id("_sl"), num(16.0)), small_body);

    // len > 16: O(N) zero-alloc already-sorted pre-check before allocating element arrays
    let sorted_precheck = vec![
        jsast::let_("_sord", jsast::boolean(true)),
        jsast::let_("_si", num(1.0)),
        jsast::while_(
            bin(BinOp::Lt, id("_si"), id("_sl")),
            vec![
                jsast::let_("_sp", bin(BinOp::Add, id("_so"), id("_si"))),
                jsast::if_(
                    cmp_call(
                        idx(id("_sb"), id("_sp")),
                        idx(id("_sb"), bin(BinOp::Sub, id("_sp"), num(1.0))),
                    ),
                    vec![set_id("_sord", jsast::boolean(false)), Stmt::Break(None)],
                ),
                add_assign("_si", num(1.0)),
            ],
        ),
        jsast::if_(
            id("_sord"),
            if emit_dw {
                vec![post_invariant_check(), jsast::ret_void()]
            } else {
                vec![jsast::ret_void()]
            },
        ),
    ];

    let init_elems = vec![
        jsast::let_("_sa", jsast::new(id("Array"), vec![id("_sl")])),
        set_id("_si", num(0.0)),
        jsast::while_(
            bin(BinOp::Lt, id("_si"), id("_sl")),
            vec![
                set_idx(
                    "_sa",
                    id("_si"),
                    idx(id("_sb"), bin(BinOp::Add, id("_so"), id("_si"))),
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
                        jsast::let_("_sv", idx(id("_sa"), id("_si"))),
                        jsast::let_("_sj", bin(BinOp::Sub, id("_si"), num(1.0))),
                        jsast::if_(
                            cmp_call(id("_sv"), idx(id("_sa"), id("_sj"))),
                            vec![
                                set_id("_sch", jsast::boolean(true)),
                                set_idx(
                                    "_sa",
                                    bin(BinOp::Add, id("_sj"), num(1.0)),
                                    idx(id("_sa"), id("_sj")),
                                ),
                                sub_assign("_sj", num(1.0)),
                                jsast::while_(
                                    bin(BinOp::Ge, id("_sj"), id("_ss")),
                                    vec![
                                        jsast::if_(
                                            jsast::not(cmp_call(
                                                id("_sv"),
                                                idx(id("_sa"), id("_sj")),
                                            )),
                                            vec![Stmt::Break(None)],
                                        ),
                                        set_idx(
                                            "_sa",
                                            bin(BinOp::Add, id("_sj"), num(1.0)),
                                            idx(id("_sa"), id("_sj")),
                                        ),
                                        sub_assign("_sj", num(1.0)),
                                    ],
                                ),
                                set_idx("_sa", bin(BinOp::Add, id("_sj"), num(1.0)), id("_sv")),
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
        jsast::let_("_sc", jsast::new(id("Array"), vec![id("_sl")])),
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
                            vec![jsast::if_(
                                cmp_call(
                                    idx(id("_sa"), id("_smid")),
                                    idx(id("_sa"), bin(BinOp::Sub, id("_smid"), num(1.0))),
                                ),
                                vec![
                                    set_id("_sch", jsast::boolean(true)),
                                    jsast::let_("_sai", idx(id("_sa"), id("_si"))),
                                    jsast::let_("_saj", idx(id("_sa"), id("_sj"))),
                                    Stmt::LoopForever(vec![jsast::if_else(
                                        cmp_call(id("_saj"), id("_sai")),
                                        vec![
                                            set_idx("_sc", id("_sk"), id("_saj")),
                                            add_assign("_sk", num(1.0)),
                                            add_assign("_sj", num(1.0)),
                                            jsast::if_(
                                                bin(BinOp::Ge, id("_sj"), id("_shi")),
                                                vec![Stmt::Break(None)],
                                            ),
                                            set_id("_saj", idx(id("_sa"), id("_sj"))),
                                        ],
                                        vec![
                                            set_idx("_sc", id("_sk"), id("_sai")),
                                            add_assign("_sk", num(1.0)),
                                            add_assign("_si", num(1.0)),
                                            jsast::if_(
                                                bin(BinOp::Ge, id("_si"), id("_smid")),
                                                vec![Stmt::Break(None)],
                                            ),
                                            set_id("_sai", idx(id("_sa"), id("_si"))),
                                        ],
                                    )]),
                                ],
                            )],
                        ),
                        jsast::while_(
                            bin(BinOp::Lt, id("_si"), id("_smid")),
                            vec![
                                set_idx("_sc", id("_sk"), idx(id("_sa"), id("_si"))),
                                add_assign("_si", num(1.0)),
                                add_assign("_sk", num(1.0)),
                            ],
                        ),
                        jsast::while_(
                            bin(BinOp::Lt, id("_sj"), id("_shi")),
                            vec![
                                set_idx("_sc", id("_sk"), idx(id("_sa"), id("_sj"))),
                                add_assign("_sj", num(1.0)),
                                add_assign("_sk", num(1.0)),
                            ],
                        ),
                        add_assign("_slo", id("_s2w")),
                    ],
                ),
                jsast::let_("_st", id("_sa")),
                set_id("_sa", id("_sc")),
                set_id("_sc", id("_st")),
                set_id("_sw", id("_s2w")),
            ],
        ),
    ];

    let writeback = vec![
        jsast::if_(jsast::not(id("_sch")), vec![jsast::ret_void()]),
        set_id("_si", num(0.0)),
        jsast::while_(
            bin(BinOp::Lt, id("_si"), id("_sl")),
            vec![
                set_idx(
                    "_sb",
                    bin(BinOp::Add, id("_so"), id("_si")),
                    idx(id("_sa"), id("_si")),
                ),
                add_assign("_si", num(1.0)),
            ],
        ),
        sync_boxes(id("_sl")),
    ];

    let mut stmts = vec![
        jsast::let_("_sl", jsast::member(id("_v"), LEN)),
        jsast::if_(bin(BinOp::Lt, id("_sl"), num(2.0)), vec![jsast::ret_void()]),
        jsast::let_("_sb", jsast::member(id("_v"), BUF)),
        jsast::let_("_so", jsast::member(id("_v"), OFF)),
    ];
    if emit_dw {
        stmts.push(entry_bounds_check());
    }
    stmts.extend([len2_if, small_if]);
    stmts.extend(sorted_precheck);
    stmts.extend(init_elems);
    stmts.extend(run_sort);
    stmts.extend(merge_sort);
    stmts.extend(writeback);
    if emit_dw {
        stmts.push(post_invariant_check());
    }
    stmts
}

/// JS comparison follows Rust ordering when each code unit holds one UTF-8 byte.
/// Transparent wrappers may define their own `Ord`. A true result indicates
/// an owned string whose payload must be extracted.
fn str_slice_sort_kind(
    input: &LowerInput<'_>,
    desc: &mires_object::jir::types::TypeDescriptor,
) -> Option<bool> {
    use mires_object::jir::types::{RepresentationCandidate, TypeKind};
    if !input.str_repr.is_bytes()
        || desc.js.transparent.is_some()
        || desc.layout.is_zst()
        || !desc.layout.is_sized()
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
        && desc.candidate() == RepresentationCandidate::String
    {
        return Some(true);
    }
    None
}

/// Returns the matching JavaScript integer TypedArray constructor for bare primitive 8/16/32-bit
/// Rust integers (`i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `isize`, `usize`). Deliberately does NOT
/// peel transparent newtypes (which may define custom `Ord`) and excludes floats (`-0`/`NaN`) and
/// 64/128-bit BigInt integers.
fn int_typed_array_ctor(desc: &mires_object::jir::types::TypeDescriptor) -> Option<&'static str> {
    use mires_object::jir::types::TypeKind;
    if desc.js.transparent.is_some() || desc.layout.is_zst() || !desc.layout.is_sized() {
        return None;
    }
    match desc.kind {
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        } => Some("Uint8Array"),
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W8,
        } => Some("Int8Array"),
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W16,
        } => Some("Uint16Array"),
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W16,
        } => Some("Int16Array"),
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        } => Some("Uint32Array"),
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        } => Some("Int32Array"),
        _ => None,
    }
}

/// Checks whether `cmp_arg_ty` (`&mut F` in `slice::sort::{stable,unstable}::sort<T, F>`) is a
/// zero-sized `FnDef` resolving directly to `core::cmp::PartialOrd::lt` (or its primitive impl in
/// `core::cmp::impls`), ruling out closures, function pointers, and custom comparators.
fn is_standard_partial_ord_lt(
    input: &LowerInput<'_>,
    cmp_arg_ty: mires_object::jir::semantic::TypeId,
) -> bool {
    use mires_object::jir::types::TypeKind;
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
    if !f_desc.layout.is_zst() {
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

/// A `static`: `let NAME = <value>`, boxed as `[value]` when the type is direct.
pub(crate) fn lower_static_with_plans(
    input: &LowerInput<'_>,
    plan: &Plan,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
    flat_i64_array: Option<&crate::plan::flat_i64_array::FlatI64ArrayPlan>,
) -> Result<LoweredOutput, Decline> {
    let Some(static_body) = input.body.as_static() else {
        return Err(decline(OpClass::Static, "not a static"));
    };
    let func = empty_func(static_body.item, static_body.ty);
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
            active_abi: input.phase.abi(),
            call_retargets: input.call_retargets,
            pod_flat,
            flat_i64_array,
            str_repr: input.str_repr,
            ..ProgramPlans::default()
        },
    );
    let ty = static_body.ty;
    let value = cx.const_expr(&static_body.init, ty)?;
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
        &super::loop_opt::ImmutableSliceFacts::default(),
        cx.take_hoisted_consts(),
        None,
    )
}

/// A vtable: `const NAME = [<drop or null>, <size>, <align>, <method>, ..]` (`vtable.rs`).
pub(crate) fn lower_vtable_verified(input: &LowerInput<'_>) -> Result<LoweredOutput, Decline> {
    let Some(vtable) = input.body.as_vtable() else {
        return Err(decline(OpClass::Vtable, "not a vtable"));
    };
    let name_of = |id| input.interns.str(id).unwrap_or("").to_owned();
    let mut slots = Vec::with_capacity(vtable.methods.len() + 3);
    slots.push(match &vtable.drop_in_place {
        Some(glue) => jsast::id(name_of(glue.link_name)),
        None => jsast::null(),
    });
    slots.push(jsast::num(vtable.size as f64));
    slots.push(jsast::num(vtable.align.get() as f64));
    for method in &vtable.methods {
        slots.push(match method {
            VtableMethod::Vacant => jsast::null(),
            VtableMethod::Method(method) => jsast::id(name_of(method.link_name)),
            VtableMethod::TraitVPtr(name) => jsast::id(name_of(*name)),
        });
    }
    let decl = jsast::const_(input.name.as_str(), jsast::array(slots));
    finish(
        input,
        decl,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        &super::loop_opt::ImmutableSliceFacts::default(),
        std::collections::BTreeMap::new(),
        None,
    )
}

/// A function with no blocks, for the contexts that lower a static (constants only).
fn empty_func(
    item: mires_object::jir::semantic::ItemId,
    result: mires_object::jir::types::TypeId,
) -> Func {
    Func {
        item,
        sig: mires_object::jir::semantic::Signature {
            arguments: Vec::new(),
            result,
            abi: mires_object::jir::semantic::AbiSignature::default(),
        },
        values: IndexVec::new(),
        cells: IndexVec::new(),
        blocks: IndexVec::new(),
    }
}

/// The `LoweredItem` around a finished declaration: refs by `visit_free_idents`, the names table
/// led by the item's own debug path, the root location. `bigints` names the declaration's BigInt
/// constants when it is a function lowered for phase C on the ES2018 target.
#[expect(
    clippy::too_many_arguments,
    reason = "collects all lowering outputs into one LoweredItem"
)]
fn finish(
    input: &LowerInput<'_>,
    decl: Stmt,
    originals: Vec<(String, String)>,
    zombies: Vec<mires_object::item::Zombie>,
    js_alloc_origins: Vec<crate::analysis::js_alloc::Origin>,
    bigints: Option<&crate::lower::bigint::BigIntNames>,
    slice_facts: &super::loop_opt::ImmutableSliceFacts,
    mut hoisted_consts: std::collections::BTreeMap<JsName, Expr>,
    readonly_callees: Option<&std::sync::Arc<BTreeSet<JsName>>>,
) -> Result<LoweredOutput, Decline> {
    // A baseline item passes through the shared finished-JavaScript SROA and DCE pipeline in
    // `JsItem::new`. JIR replacements are installed directly by the linker, so run the same
    // passes here: the semantic optimizer has already done the typed work, but final structuring
    // can expose one last object literal that is only read field by field.
    let passes = PassConfig::from_opts(input.opts);
    let decl = if passes.sroa_ast() {
        let speed_priority = input.opts.profile == Some(mires_object::opts::Profile::ReleaseSpeed);
        crate::profile::time("finish.sroa", || {
            mires_jsast::sroa::optimize_jir_for_speed_tracked(
                decl,
                input.opts.optimizer_mode(),
                input.opts.ecma_target,
                speed_priority,
            )
            .0
        })
    } else {
        decl
    };
    let mut decl = if passes.ast_dce() {
        crate::profile::time("finish.ast_opt", || {
            mires_jsast::optimizer::optimize_tracked(decl, input.opts.optimizer_mode()).0
        })
    } else {
        decl
    };
    if passes.ast_dce() {
        if passes.fn_opt() {
            if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
                fn_opt::run_post_sroa_passes(params, body);
            }
        }
        let is_size_profile = input.opts.profile == Some(mires_object::opts::Profile::ReleaseSize);
        let mut post_opt_changed = false;
        if passes.post_opt() {
            let mode = if is_size_profile {
                super::post_opt::PostOptMode::SizeFirst
            } else {
                super::post_opt::PostOptMode::SpeedFirst
            };
            post_opt_changed = super::post_opt::run_speed_post_opts_with_slice_facts(
                &mut decl,
                mode,
                slice_facts,
                readonly_callees.map(std::sync::Arc::as_ref),
            );
        }
        if post_opt_changed && passes.sroa_ast() {
            let speed_priority =
                input.opts.profile == Some(mires_object::opts::Profile::ReleaseSpeed);
            let (resplit_decl, resplit_changed) = crate::profile::time("finish.sroa_post", || {
                mires_jsast::sroa::optimize_jir_for_speed_tracked(
                    decl,
                    input.opts.optimizer_mode(),
                    input.opts.ecma_target,
                    speed_priority,
                )
            });
            decl = resplit_decl;
            if resplit_changed {
                decl = crate::profile::time("finish.ast_opt_post", || {
                    mires_jsast::optimizer::optimize_tracked(decl, input.opts.optimizer_mode()).0
                });
                if passes.post_opt() {
                    let mode = if is_size_profile {
                        super::post_opt::PostOptMode::SizeFirst
                    } else {
                        super::post_opt::PostOptMode::SpeedFirst
                    };
                    post_opt_changed |= super::post_opt::run_speed_post_opts_with_slice_facts(
                        &mut decl,
                        mode,
                        slice_facts,
                        readonly_callees.map(std::sync::Arc::as_ref),
                    );
                }
            }
        }
        if input.phase.is_final() && passes.fn_opt() {
            if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
                fn_opt::run_post_speed_cleanup_if_changed(params, body, post_opt_changed);
            }
        }
        if passes.post_opt()
            && input.phase.is_final()
            && input.opts.is_optimized()
            && !is_size_profile
        {
            crate::profile::time("post_opt.outline_switch", || {
                super::post_opt::outline_large_switch_arms_with_spills(
                    &mut decl,
                    input.name.as_str(),
                    input.phase.spills(),
                    &mut hoisted_consts,
                );
            });
        }
    }
    let mut verified_in_finish = false;
    if crate::opt::witness::enabled() {
        let mut known_globals: BTreeSet<&str> = hoisted_consts.keys().map(JsName::as_str).collect();
        let spills = input.phase.spills();
        for spill in spills {
            known_globals.insert(spill.as_str());
        }
        let sentinel_err = input.phase.abi().and_then(ActiveAbi::sentinel_err_name);
        if let Some(sentinel) = sentinel_err {
            known_globals.insert(sentinel.as_str());
        }
        // Synthetic unit-test probes sometimes construct a manual `Plan` without appending `$loc`
        // to `plan.params` when testing `caller_location` forwarding; final lowering and
        // `driver::prepare_apply` still strictly require `$loc` to be declared as a parameter.
        if !input.phase.is_final()
            && input
                .body
                .fn_signature()
                .is_some_and(|sig| sig.abi.caller_location)
        {
            known_globals.insert(super::CALLER_LOCATION_PARAM);
        }
        let cfg = super::verify_ast::VerifyConfig {
            spills,
            spills_exact: input.phase.abi().is_some(),
            sentinel_err: sentinel_err.map(JsName::as_str),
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
        verified_in_finish = true;
    }
    // Hoist ES2018 BigInt parsing before collecting references so module bindings
    // stay reachable. Optimized builds defer this until after constant splitting.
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
    let (names, loc) = if input.phase.is_final() {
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
                        file: std::sync::Arc::from(file),
                        line: fact.line,
                        col: fact.col,
                    })
                })
        } else {
            None
        };
        (names, loc)
    } else {
        (Vec::new(), None)
    };
    let ast_verified = verified_in_finish && input.phase.is_final() && hoisted.is_empty();
    Ok(LoweredOutput {
        item: LoweredItem {
            decl,
            refs,
            names,
            loc,
            // Retain the TypeScript signature encoded by the backend.
            dts: None,
            zombies,
            js_alloc_origins,
            bigints: hoisted,
            hoisted_consts,
        },
        ast_verified,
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

/// Every identifier a finished body mentions.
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
    use crate::lower::LoweringPhase;
    use std::collections::BTreeMap;

    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm};
    use mires_object::jir::interns::{Interns, SigId};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, CallSemantic, DefinitionId, DirectItemRef, ItemId, Signature,
        StandardOperation, TypeId,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, JsFacts, LayoutFacts, TransparentField, TypeDescriptor, TypeKind,
    };
    use mires_object::opts::Opts;

    use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::unsize::VtableIndex;
    use crate::lower::{CallRetargets, NestedClone};

    #[test]
    #[expect(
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
            let sort_cmp_str = interns.intern_str("mires_sort_cmp$h0123456789abcdef");

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: base_js(UNIT),
            });
            interns.intern_type(TypeDescriptor {
                id: INNER_I32,
                name: None,
                kind: TypeKind::Integer {
                    signed: true,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(INNER_I32),
            });
            interns.intern_type(elem_desc);
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts::unknown(false),
                js: base_js(SLICE),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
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
                layout: if cmp_zst {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::unknown(true)
                },
                js: base_js(CMP_FN),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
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
                    callee: crate::jir::repr::RCallee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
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
                    params: Some(2),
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
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let opts = Opts::default();
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                phase: LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
                call_retargets: &call_retargets,
                byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
                heap: None,
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::Bytes,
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
        let int_desc = |signed, bits: u32| {
            let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
            TypeDescriptor {
                id: ELEM,
                name: None,
                kind: TypeKind::Integer { signed, width },
                layout: LayoutFacts::sized(
                    u64::from(width.bytes()),
                    std::num::NonZeroU64::new(u64::from(width.bytes())).unwrap(),
                ),
                js: base_js(ELEM),
            }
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
            kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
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
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::interns::StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: INNER_I32,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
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
    #[expect(
        clippy::too_many_lines,
        reason = "constructs JIR fixtures testing slice_sort_ind and slice_sort_str positive/negative cases"
    )]
    fn slice_sort_dispatches_specialized_val_ind_and_str_helpers() {
        use mires_object::jir::types::RepresentationCandidate;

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
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };

        struct CaseCfg {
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
            let sort_cmp_str = interns.intern_str("mires_sort_cmp$h0123456789abcdef");

            interns.intern_type(TypeDescriptor {
                id: UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: base_js(UNIT, false),
            });
            interns.intern_type(TypeDescriptor {
                id: STR_TY,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unknown(false),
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
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::interns::StrId(0),
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: STR_TY,
                            offset: 0,
                        }],
                    },
                    meta: mires_object::jir::types::AdtMeta::default(),
                },
                layout: LayoutFacts::unknown(false),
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
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: Vec::new(),
                    },
                    meta: mires_object::jir::types::AdtMeta {
                        candidate: RepresentationCandidate::String,
                        ..Default::default()
                    },
                },
                layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
                js: base_js(INNER_STRING, true),
            });
            interns.intern_type(elem_desc);
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts::unknown(false),
                js: base_js(SLICE, false),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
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
                layout: LayoutFacts::zst(),
                js: base_js(CMP_FN, false),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts::unknown(true),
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
                    callee: crate::jir::repr::RCallee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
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
                    params: Some(2),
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
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let opts = Opts::default();
            let mut heap_plan = crate::analysis::heap::DEFAULT_HEAP_PLAN.clone();
            heap_plan.native_string_enabled = cfg.native_string;
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                phase: LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
                call_retargets: &call_retargets,
                byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
                heap: Some(&heap_plan),
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::from_fat(cfg.fat_str),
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
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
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
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: Vec::new(),
                },
                meta: mires_object::jir::types::AdtMeta {
                    candidate,
                    ..Default::default()
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js: base_js(ELEM, true),
        };

        // 1. Plain indirect struct -> __rt.slice_sort_ind
        let js_ind = run_case(
            string_desc(RepresentationCandidate::None),
            CaseCfg {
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
                fat_str: false,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_str.contains("if (_sl < 2)")
                && js_str.contains("__rt.slice_sort_str(_v.$b, _v.$o, _sl, false)"),
            "&str Ord::lt must guard len < 2 and dispatch to slice_sort_str(..., false):\n{js_str}"
        );

        // 3. NativeString (`String`) under Bytes + !fat_str + native_string_enabled -> slice_sort_str(..., true)
        let js_nstr = run_case(
            string_desc(RepresentationCandidate::String),
            CaseCfg {
                fat_str: false,
                native_string: true,
                custom_closure: false,
            },
        );
        assert!(
            js_nstr.contains("if (_sl < 2)")
                && js_nstr.contains("__rt.slice_sort_str(_v.$b, _v.$o, _sl, true)"),
            "NativeString Ord::lt must guard len < 2 and dispatch to slice_sort_str(..., true):\n{js_nstr}"
        );

        // 4. Negative: `&str` with fat_str=true must NOT use slice_sort_str.
        let js_fat = run_case(
            ref_str_desc(STR_TY),
            CaseCfg {
                fat_str: true,
                native_string: false,
                custom_closure: false,
            },
        );
        assert!(
            js_fat.contains("__rt.slice_sort_val(") && !js_fat.contains("slice_sort_str"),
            "fat_str &str must fall back to slice_sort_val:\n{js_fat}"
        );

        // 5. Negative: `String` with native_string_enabled=false must use slice_sort_ind.
        let js_non_native = run_case(
            string_desc(RepresentationCandidate::String),
            CaseCfg {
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
    fn monomorphized_direct_slice_sort_respects_opt_mode_and_indirect() {
        use crate::lower::NestedClone;
        use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
        use mires_object::opts::OptimizerMode;

        let base_js = |id| JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };

        let run_case = |is_indirect: bool,
                        optimizer: OptimizerMode,
                        profile: Option<crate::opts::Profile>|
         -> String {
            let mut interns = Interns::new();
            let sort_cmp_str = interns.intern_str("mires_sort_cmp");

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
                layout: LayoutFacts::zst(),
                js: base_js(UNIT),
            });
            interns.intern_type(TypeDescriptor {
                id: ELEM,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    is_indirect,
                    ..base_js(ELEM)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: SLICE,
                name: None,
                kind: TypeKind::Slice(ELEM),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(SLICE),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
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
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_js(CMP_FN),
            });
            interns.intern_type(TypeDescriptor {
                id: MUT_CMP_FN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: CMP_FN,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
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
                    callee: crate::jir::repr::RCallee::Direct {
                        item: sort_cmp_item,
                        link_name: sort_cmp_str,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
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
                    params: Some(3),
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
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let opts = crate::opts::Opts {
                optimizer: if optimizer == OptimizerMode::On {
                    crate::opts::OptimizerConfig::on()
                } else {
                    crate::opts::OptimizerConfig::default()
                },
                profile,
                ..crate::opts::Opts::default()
            };
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                phase: LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
                call_retargets: &call_retargets,
                byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
                heap: None,
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::Bytes,
                track_panic_unwind: false,
            };
            let lowered = try_lower_slice_sort(&input, &func, None)
                .expect("lowering succeeds")
                .expect("slice_sort produces lowered item");
            jsast::stmt_to_string(&lowered.decl)
        };

        // Positive 1: non-indirect element with OptimizerMode::On emits monomorphized direct sort
        // with zero-alloc already-sorted pre-check before `Int32Array`.
        let opt_direct = run_case(false, OptimizerMode::On, None);
        assert!(
            opt_direct.contains("mires_sort_cmp(_is_less,")
                && !opt_direct.contains("__rt.slice_sort(")
                && opt_direct.contains("new Int32Array(")
                && opt_direct.contains("_sord"),
            "expected monomorphized direct slice sort with sorted pre-check, got:\n{opt_direct}"
        );

        // Positive 2: indirect element with OptimizerMode::On (non-ReleaseSize / ReleaseSpeed)
        // emits monomorphized indirect sort with direct comparator calls and `__rt.sync_boxes`.
        for prof in [None, Some(crate::opts::Profile::ReleaseSpeed)] {
            let opt_indirect = run_case(true, OptimizerMode::On, prof);
            assert!(
                opt_indirect.contains("mires_sort_cmp(_is_less,")
                    && opt_indirect.contains("__rt.sync_boxes(")
                    && !opt_indirect.contains("__rt.slice_sort_ind(")
                    && !opt_indirect.contains("new Int32Array("),
                "expected monomorphized indirect slice sort for profile={prof:?}, got:\n{opt_indirect}"
            );
        }

        // Negative 1: OptimizerMode::Off stays on __rt.slice_sort_val / __rt.slice_sort_ind.
        let unopt = run_case(false, OptimizerMode::Off, None);
        assert!(
            unopt.contains("__rt.slice_sort_val("),
            "unoptimized direct sort must stay on __rt.slice_sort_val:\n{unopt}"
        );
        let unopt_ind = run_case(true, OptimizerMode::Off, None);
        assert!(
            unopt_ind.contains("__rt.slice_sort_ind("),
            "unoptimized indirect sort must stay on __rt.slice_sort_ind:\n{unopt_ind}"
        );

        // Negative 2: ReleaseSize keeps indirect element sort compact on __rt.slice_sort_ind.
        let size_indirect = run_case(
            true,
            OptimizerMode::On,
            Some(crate::opts::Profile::ReleaseSize),
        );
        assert!(
            size_indirect.contains("__rt.slice_sort_ind(")
                && !size_indirect.contains("__rt.sync_boxes("),
            "ReleaseSize indirect element sort must stay on __rt.slice_sort_ind:\n{size_indirect}"
        );
    }

    #[test]
    fn flattened_slice_sort_forwards_capture_lanes_directly_and_adapts_indirect() {
        use crate::lower::NestedClone;
        use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
        // Flattened multi-capture comparator (`capture_count == 2`): forwards both capture
        // lanes directly into `my_flat_cmp(_is_less_0, _is_less_1, ...)` with zero adapter in
        // optimized direct and non-ReleaseSize indirect modes, and adapts cleanly for ReleaseSize.
        let run_flat_cmp_case = |indirect_elem: bool,
                                 profile: Option<crate::opts::Profile>|
         -> String {
            use mires_object::jir::types::{IntFacts, IntWidth};
            const F_UNIT: TypeId = TypeId(1);
            const F_ELEM: TypeId = TypeId(2);
            const F_SLICE: TypeId = TypeId(3);
            const F_MUT_SLICE: TypeId = TypeId(4);
            let f_plain_js = |id: TypeId, is_indirect: bool| JsFacts {
                int: None,
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            };
            let mut interns = Interns::new();
            let sort_cmp_str = interns.intern_str("my_flat_cmp");
            interns.intern_type(TypeDescriptor {
                id: F_UNIT,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: f_plain_js(F_UNIT, false),
            });
            interns.intern_type(TypeDescriptor {
                id: F_ELEM,
                name: None,
                kind: if indirect_elem {
                    TypeKind::Tuple(vec![F_UNIT])
                } else {
                    TypeKind::Integer {
                        signed: true,
                        width: IntWidth::W32,
                    }
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    int: (!indirect_elem).then_some(IntFacts {
                        signed: true,
                        width: IntWidth::W32,
                    }),
                    ..f_plain_js(F_ELEM, indirect_elem)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: F_SLICE,
                name: None,
                kind: TypeKind::Slice(F_ELEM),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                js: f_plain_js(F_SLICE, false),
            });
            interns.intern_type(TypeDescriptor {
                id: F_MUT_SLICE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: F_SLICE,
                    mutable: true,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: f_plain_js(F_MUT_SLICE, false),
            });
            let sort_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 201,
                },
                instantiation: 0,
            };
            let cmp_item = ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 202,
                },
                instantiation: 0,
            };
            let sig = Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![F_MUT_SLICE, F_ELEM, F_ELEM],
                result: F_UNIT,
            };
            let mut b = FuncBuilder::new(sort_item, sig.clone());
            let entry = FuncBuilder::ENTRY;
            let _v = b.param(F_MUT_SLICE, OriginId(0));
            let c0 = b.param(F_ELEM, OriginId(0));
            let c1 = b.param(F_ELEM, OriginId(0));
            let dummy = b.op(
                entry,
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar { bits: 0, bytes: 4 }),
                F_ELEM,
                OriginId(0),
            );
            b.effect(
                entry,
                OpKind::Call {
                    callee: crate::jir::repr::RCallee::Direct {
                        item: cmp_item,
                        link_name: sort_cmp_str,
                    },
                    args: vec![c0, c1, dummy, dummy],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                },
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(None));
            let func = b.finish();
            let name = JsName::new("test_flat_sort".to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(sort_item))
                .with_abi(Some(sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: sort_item,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Standard(StandardOperation::SliceSort),
            });
            let mut opts = Opts::default();
            opts.optimizer = crate::opts::OptimizerConfig::on();
            opts.profile = profile;
            let items: ItemIndex = BTreeMap::new();
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                phase: LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
                call_retargets: &call_retargets,
                byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
                heap: None,
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::Bytes,
                track_panic_unwind: false,
            };
            let lowered = try_lower_slice_sort(&input, &func, None)
                .expect("lowering succeeds")
                .expect("flattened slice_sort produces lowered item");
            jsast::stmt_to_string(&lowered.decl)
        };

        let flat_opt_js = run_flat_cmp_case(false, None);
        assert!(
            flat_opt_js.contains("function test_flat_sort(_v, _is_less_0, _is_less_1)")
                && flat_opt_js.contains("my_flat_cmp(_is_less_0, _is_less_1, _sra, _srb)"),
            "optimized flattened slice sort must pass capture lanes directly:\n{flat_opt_js}"
        );
        let flat_ind_speed_js = run_flat_cmp_case(true, Some(crate::opts::Profile::ReleaseSpeed));
        assert!(
            flat_ind_speed_js.contains("my_flat_cmp(_is_less_0, _is_less_1,")
                && flat_ind_speed_js.contains("__rt.sync_boxes(")
                && !flat_ind_speed_js.contains("__rt.slice_sort_ind("),
            "ReleaseSpeed indirect flattened slice sort must monomorphize directly:\n{flat_ind_speed_js}"
        );
        let flat_ind_size_js = run_flat_cmp_case(true, Some(crate::opts::Profile::ReleaseSize));
        assert!(
            flat_ind_size_js.contains("__rt.slice_sort_ind(")
                && flat_ind_size_js.contains("my_flat_cmp(_is_less_0, _is_less_1, _a, _b)"),
            "ReleaseSize indirect flattened slice sort must forward capture lanes through adapter:\n{flat_ind_size_js}"
        );
    }

    #[test]
    fn monomorphized_direct_and_indirect_slice_sort_execute_soundly_in_node() {
        let dir_decl = jsast::function(
            "sort_dir",
            vec!["_v".to_owned(), "_is_less".to_owned()],
            build_monomorphized_direct_slice_sort("cmp_dir", &["_is_less".to_owned()]),
        );
        let ind_decl = jsast::function(
            "sort_ind",
            vec!["_v".to_owned(), "_is_less".to_owned()],
            build_monomorphized_indirect_slice_sort("cmp_ind", &["_is_less".to_owned()]),
        );
        crate::lower::js::verify_ast::verify_decl(
            &dir_decl,
            &crate::lower::js::verify_ast::VerifyConfig::default(),
        )
        .expect("monomorphized direct sort AST verifies");
        crate::lower::js::verify_ast::verify_decl(
            &ind_decl,
            &crate::lower::js::verify_ast::VerifyConfig::default(),
        )
        .expect("monomorphized indirect sort AST verifies");

        let dir_js = jsast::stmt_to_string(&dir_decl);
        let ind_js = jsast::stmt_to_string(&ind_decl);
        let shim_js = mires_runtime::runtime_emit::emit_full_shim(false);
        let script = format!(
            "{shim_js}\n\
             const __rt = globalThis.__rt;\n\
             let dirCmps = 0;\n\
             function cmp_dir(_il, a, b) {{ dirCmps++; return a.$b[a.$o] < b.$b[b.$o]; }}\n\
             let indCmps = 0;\n\
             let indThrowAt = 0;\n\
             function cmp_ind(_il, a, b) {{\n\
               indCmps++;\n\
               if (indThrowAt > 0 && indCmps === indThrowAt) throw new Error('cmp-boom');\n\
               return a.k < b.k;\n\
             }}\n\
             {dir_js}\n\
             {ind_js}\n\
             // 1. Direct sort across all sizes + already-sorted pre-check.\n\
             for (const len of [0, 1, 2, 5, 16, 17, 36]) {{\n\
               const raw = Array.from({{ length: len }}, (_, i) => ((len - i) * 7) % 13);\n\
               const buf = [999, ...raw, -999];\n\
               sort_dir({{ $b: buf, $o: 1, $l: len }}, null);\n\
               const want = [...raw].sort((x, y) => x - y);\n\
               if (buf[0] !== 999 || buf[len + 1] !== -999) throw new Error('dir sentinel');\n\
               for (let i = 0; i < len; i++) if (buf[1 + i] !== want[i]) throw new Error('dir order ' + len);\n\
             }}\n\
             const preDir = Array.from({{ length: 32 }}, (_, i) => i);\n\
             dirCmps = 0;\n\
             sort_dir({{ $b: preDir, $o: 0, $l: 32 }}, null);\n\
             if (dirCmps !== 31) throw new Error('dir precheck cmps=' + dirCmps);\n\
             // 2. Indirect sort stability, tracked _boxes, untracked zero-symbol, already-sorted, and panic safety.\n\
             for (const len of [0, 1, 2, 6, 16, 17, 40]) {{\n\
               const pad = {{ k: -999, id: -1 }};\n\
               const items = Array.from({{ length: len }}, (_, i) => ({{ k: (len - i) % 5, id: i }}));\n\
               const buf = [pad, ...items, pad];\n\
               sort_ind({{ $b: buf, $o: 1, $l: len }}, null);\n\
               if (buf[0] !== pad || buf[len + 1] !== pad) throw new Error('ind sentinel');\n\
               for (let i = 0; i < len; i++) {{\n\
                 if (Object.getOwnPropertySymbols(buf[1 + i]).length !== 0) throw new Error('untracked sym');\n\
                 if (i > 0) {{\n\
                   const p = buf[i], c = buf[1 + i];\n\
                   if (!(p.k < c.k || (p.k === c.k && p.id < c.id))) throw new Error('ind unstable ' + len);\n\
                 }}\n\
               }}\n\
             }}\n\
             for (const len of [2, 6, 20]) {{\n\
               let seq = 0;\n\
               const nv = __rt.nv_zeroed_arr_fn_tracked(len, 8, 100, () => ({{ k: len - seq, id: seq++ }}));\n\
               __rt.erase_indirect({{ $b: nv.buf, $o: 1 }}, 16);\n\
               sort_ind({{ $b: nv.buf, $o: 0, $l: len }}, null);\n\
               for (let i = 0; i < len; i++) {{\n\
                 const slot = __rt._boxes.get(nv.buf[i]);\n\
                 if (!slot || slot.$b !== nv.buf || slot.$o !== i || slot.$es !== 16) throw new Error('ind boxes ' + len);\n\
               }}\n\
             }}\n\
             const preInd = Array.from({{ length: 32 }}, (_, i) => ({{ k: i >> 1, id: i }}));\n\
             indCmps = 0;\n\
             sort_ind({{ $b: preInd, $o: 0, $l: 32 }}, null);\n\
             if (indCmps !== 31) throw new Error('ind precheck cmps=' + indCmps);\n\
             let pSeq = 0;\n\
             const panicVec = __rt.nv_zeroed_arr_fn_tracked(8, 8, 100, () => ({{ k: 8 - pSeq, id: pSeq++ }}));\n\
             indCmps = 0; indThrowAt = 5;\n\
             let caught = false;\n\
             try {{ sort_ind({{ $b: panicVec.buf, $o: 0, $l: 8 }}, null); }} catch (e) {{ caught = String(e).includes('cmp-boom'); }}\n\
             indThrowAt = 0;\n\
             if (!caught) throw new Error('ind panic not thrown');\n\
             const ids = panicVec.buf.map((x) => x.id).sort((a, b) => a - b);\n\
             for (let i = 0; i < 8; i++) {{\n\
               if (ids[i] !== i) throw new Error('ind panic perm');\n\
               const slot = __rt._boxes.get(panicVec.buf[i]);\n\
               if (!slot || slot.$b !== panicVec.buf || slot.$o !== i) throw new Error('ind panic boxes');\n\
             }}\n"
        );
        let output = test_node::run(test_node::Node::Stdin(&script)).expect("spawn node");
        assert!(
            output.status.success(),
            "node verification of monomorphized slice_sort failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds self-contained drop_glue fixtures across qualified, disqualified, POD, and nested Vec forms"
    )]
    fn drop_glue_native_vec_with_disqualified_sibling_intercepts_as_mut_ptr_and_elides_raw_vec_drop(
    ) {
        use std::num::NonZeroU64;

        use mires_jir_ssa::repr::{Proj, RCallee, Root};
        use mires_object::jir::semantic::{DropGlue, DropGlueLoop};
        use mires_object::jir::types::{
            AdtKind, AdtMeta, AllocatorIdentity, DropKind, IntWidth, PointerForm,
            RepresentationCandidate,
        };

        use crate::analysis::heap::{HeapPlan, HeapPlanExt, TypedHeapMode};
        use crate::lower::LowerPassPlans;

        const UNIT: TypeId = TypeId(1);
        const U32: TypeId = TypeId(2);
        const RAW_VEC: TypeId = TypeId(3);
        const DROPPABLE: TypeId = TypeId(4);
        const PTR_DROPPABLE: TypeId = TypeId(5);
        const VEC_DROPPABLE: TypeId = TypeId(6);
        const REF_VEC_DROPPABLE: TypeId = TypeId(7);
        const VEC_U32: TypeId = TypeId(8);
        const REF_VEC_U32: TypeId = TypeId(9);
        const DISQ_ELEM: TypeId = TypeId(10);
        const PTR_DISQ_ELEM: TypeId = TypeId(11);
        const VEC_DISQ: TypeId = TypeId(12);
        const REF_VEC_DISQ: TypeId = TypeId(13);
        const VEC_VEC_DISQ: TypeId = TypeId(14);
        const REF_VEC_VEC_DISQ: TypeId = TypeId(15);
        const PTR_VEC_DISQ: TypeId = TypeId(16);

        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();
        let mut interns = Interns::new();
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_inner = interns.intern_str("inner");
        let s_val = interns.intern_str("val");
        let s_vec = interns.intern_str("Vec");
        let s_raw_vec = interns.intern_str("RawVec");
        let s_droppable = interns.intern_str("Droppable");
        let s_disq = interns.intern_str("DisqElem");
        let s_as_mut_ptr_ok = interns.intern_str("alloc$vec$mires_vec_as_mut_ptr$ok");
        let s_as_mut_ptr_disq = interns.intern_str("alloc$vec$mires_vec_as_mut_ptr$disq");
        let s_as_mut_ptr_nested = interns.intern_str("alloc$vec$mires_vec_as_mut_ptr$nested");
        let s_raw_vec_drop_ok = interns.intern_str("core$ptr$drop_glue$raw_vec_ok");
        let s_raw_vec_drop_disq = interns.intern_str("core$ptr$drop_glue$raw_vec_disq");
        let s_raw_vec_drop_nested = interns.intern_str("core$ptr$drop_glue$raw_vec_nested");
        let s_drop_droppable = interns.intern_str("core$ptr$drop_glue$droppable");
        let s_drop_disq_vec = interns.intern_str("core$ptr$drop_glue$vec_disq");

        let base_js = |id| JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };
        let ind_js = |id| {
            let mut f = base_js(id);
            f.is_indirect = true;
            f.needs_clone = true;
            f
        };
        let thin_ref_js = |id| {
            let mut f = base_js(id);
            f.pointer_form = Some(PointerForm::Thin);
            f
        };
        let slot_ptr_js = |id| {
            let mut f = base_js(id);
            f.pointer_form = Some(PointerForm::Slot);
            f
        };

        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(UNIT),
        });
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: base_js(U32),
        });
        interns.intern_type(TypeDescriptor {
            id: RAW_VEC,
            name: Some(s_raw_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_raw_vec,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(s_inner),
                        ty: U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(16, align8).with_drop(DropKind::Own),
            js: ind_js(RAW_VEC),
        });
        interns.intern_type(TypeDescriptor {
            id: DROPPABLE,
            name: Some(s_droppable),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 2,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_droppable,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: ind_js(DROPPABLE),
        });
        interns.intern_type(TypeDescriptor {
            id: PTR_DROPPABLE,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: DROPPABLE,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, align8),
            js: slot_ptr_js(PTR_DROPPABLE),
        });
        interns.intern_type(TypeDescriptor {
            id: DISQ_ELEM,
            name: Some(s_disq),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_disq,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, align4),
            js: ind_js(DISQ_ELEM),
        });
        interns.intern_type(TypeDescriptor {
            id: PTR_DISQ_ELEM,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: DISQ_ELEM,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, align8),
            js: slot_ptr_js(PTR_DISQ_ELEM),
        });

        let mk_vec_desc = |id: TypeId, elem: TypeId| TypeDescriptor {
            id,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: vec![elem],
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: RAW_VEC,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: U32,
                            offset: 16,
                        },
                    ],
                },
                meta: AdtMeta {
                    candidate: RepresentationCandidate::Vec,
                    allocator: AllocatorIdentity::Global,
                    ..AdtMeta::default()
                },
            },
            layout: LayoutFacts::sized(24, align8).with_drop(DropKind::Own),
            js: ind_js(id),
        };
        let mk_ref_desc = |id: TypeId, pointee: TypeId| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, align8),
            js: thin_ref_js(id),
        };

        interns.intern_type(mk_vec_desc(VEC_DROPPABLE, DROPPABLE));
        interns.intern_type(mk_ref_desc(REF_VEC_DROPPABLE, VEC_DROPPABLE));
        interns.intern_type(mk_vec_desc(VEC_U32, U32));
        interns.intern_type(mk_ref_desc(REF_VEC_U32, VEC_U32));
        interns.intern_type(mk_vec_desc(VEC_DISQ, DISQ_ELEM));
        interns.intern_type(mk_ref_desc(REF_VEC_DISQ, VEC_DISQ));
        interns.intern_type(mk_vec_desc(VEC_VEC_DISQ, VEC_DISQ));
        interns.intern_type(mk_ref_desc(REF_VEC_VEC_DISQ, VEC_VEC_DISQ));
        interns.intern_type(TypeDescriptor {
            id: PTR_VEC_DISQ,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: VEC_DISQ,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, align8),
            js: slot_ptr_js(PTR_VEC_DISQ),
        });

        let mut heap = HeapPlan {
            typed_heap_enabled: true,
            typed_heap_mode: TypedHeapMode::Unregistered,
            native_vec_enabled: true,
            non_rc_raw_alloc_reachable: false,
            ..HeapPlan::default()
        };
        let mut ext = HeapPlanExt::default();
        ext.vec_from_raw_disqualified_types.insert(VEC_DISQ);
        heap.set_ext(ext);

        let lower_dg = |dg_name: &str, dg_ty: TypeId, func: &Func| -> String {
            let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
            let items = ItemIndex::default();
            let drop_glue = DropGlueIndex::default();
            let vtables = VtableIndex::default();
            let call_retargets = CallRetargets::default();
            let name = JsName::new(dg_name.to_owned());
            let summary = ItemSummary::synthetic_available(name.clone(), Some(func.item))
                .with_abi(Some(func.sig.abi));
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::DropGlue {
                    ty: dg_ty,
                    loop_bound: DropGlueLoop::BoundedStd,
                },
            });
            let plan = crate::lower::fuse::plan_with_utf16_str(
                func,
                None,
                &interns.types,
                &interns,
                &opts,
                false,
            );
            let structured = crate::lower::structure::structure(func, &plan, &interns.types)
                .expect("structurize drop_glue");
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                phase: LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
                call_retargets: &call_retargets,
                byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
                heap: Some(&heap),
                nested_clone: NestedClone::default(),
                str_repr: crate::lower::StrWireRepr::Bytes,
                track_panic_unwind: false,
            };
            let lowered = lower_with_pass_plans(
                &input,
                func,
                &plan,
                structured.region,
                LowerPassPlans::default(),
            )
            .expect("lower drop_glue");
            jsast::stmt_to_string(&lowered.decl)
        };

        // 1. Qualified `DropGlue(Vec<Droppable>)` with an unrelated disqualified sibling `VEC_DISQ`:
        //    must intercept `NativeVecAsMutPtr`, preserve element drop, and elide `RawVec::drop`.
        let dg_droppable = {
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 100,
                },
                instantiation: 0,
            };
            let mut b = FuncBuilder::new(
                item,
                Signature {
                    arguments: vec![REF_VEC_DROPPABLE],
                    result: UNIT,
                    abi: AbiSignature::default(),
                },
            );
            let v_arg = b.param(REF_VEC_DROPPABLE, OriginId(0));
            let elem_ptr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 201,
                            },
                            instantiation: 0,
                        },
                        link_name: s_as_mut_ptr_ok,
                    },
                    args: vec![v_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                PTR_DROPPABLE,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(elem_ptr),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 202,
                            },
                            instantiation: 0,
                        },
                        link_name: s_drop_droppable,
                    }),
                },
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(v_arg),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: RAW_VEC,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 203,
                            },
                            instantiation: 0,
                        },
                        link_name: s_raw_vec_drop_ok,
                    }),
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let js_droppable = lower_dg(
            "core$ptr$drop_glue$vec_droppable",
            VEC_DROPPABLE,
            &dg_droppable,
        );
        assert!(
            js_droppable.contains("core$ptr$drop_glue$droppable"),
            "Vec<Droppable> drop_glue must still drop elements:\n{js_droppable}"
        );
        assert!(
            !js_droppable.contains("alloc$vec$mires_vec_as_mut_ptr$ok"),
            "Vec<Droppable> drop_glue must intercept NativeVecAsMutPtr instead of calling RawVec fallback:\n{js_droppable}"
        );
        assert!(
            js_droppable.contains(".buf"),
            "Vec<Droppable> drop_glue must read flat NativeVec .buf directly:\n{js_droppable}"
        );
        assert!(
            !js_droppable.contains("core$ptr$drop_glue$raw_vec_ok"),
            "Vec<Droppable> drop_glue must elide RawVec::drop on qualified NativeVec .buf:\n{js_droppable}"
        );

        // 2. Disqualified `DropGlue(Vec<DisqElem>)` that also touches a qualified `Vec<Droppable>`:
        //    must keep fallback `NativeVecAsMutPtr` + `RawVec::drop` for `VEC_DISQ`, while STILL
        //    intercepting `NativeVecAsMutPtr` on the qualified `VEC_DROPPABLE`!
        let dg_disq = {
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 101,
                },
                instantiation: 0,
            };
            let mut b = FuncBuilder::new(
                item,
                Signature {
                    arguments: vec![REF_VEC_DISQ, REF_VEC_DROPPABLE],
                    result: UNIT,
                    abi: AbiSignature::default(),
                },
            );
            let disq_arg = b.param(REF_VEC_DISQ, OriginId(0));
            let ok_arg = b.param(REF_VEC_DROPPABLE, OriginId(0));
            let _disq_ptr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 211,
                            },
                            instantiation: 0,
                        },
                        link_name: s_as_mut_ptr_disq,
                    },
                    args: vec![disq_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                PTR_DISQ_ELEM,
                OriginId(0),
            );
            let ok_ptr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 201,
                            },
                            instantiation: 0,
                        },
                        link_name: s_as_mut_ptr_ok,
                    },
                    args: vec![ok_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                PTR_DROPPABLE,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(ok_ptr),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 202,
                            },
                            instantiation: 0,
                        },
                        link_name: s_drop_droppable,
                    }),
                },
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(disq_arg),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: RAW_VEC,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 213,
                            },
                            instantiation: 0,
                        },
                        link_name: s_raw_vec_drop_disq,
                    }),
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let js_disq = lower_dg("core$ptr$drop_glue$vec_disq", VEC_DISQ, &dg_disq);
        assert!(
            js_disq.contains("alloc$vec$mires_vec_as_mut_ptr$disq"),
            "disqualified Vec drop_glue must keep fallback NativeVecAsMutPtr for disqualified receiver:\n{js_disq}"
        );
        assert!(
            js_disq.contains("core$ptr$drop_glue$raw_vec_disq"),
            "disqualified Vec drop_glue must preserve RawVec::drop:\n{js_disq}"
        );
        assert!(
            !js_disq.contains("alloc$vec$mires_vec_as_mut_ptr$ok"),
            "disqualified Vec drop_glue must still intercept NativeVecAsMutPtr on qualified inlined Vec:\n{js_disq}"
        );

        // 3. Qualified POD `DropGlue(Vec<u32>)` still short-circuits to an empty no-op even while
        //    `VEC_DISQ` is disqualified.
        let dg_u32 = {
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 102,
                },
                instantiation: 0,
            };
            let mut b = FuncBuilder::new(
                item,
                Signature {
                    arguments: vec![REF_VEC_U32],
                    result: UNIT,
                    abi: AbiSignature::default(),
                },
            );
            let v_arg = b.param(REF_VEC_U32, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(v_arg),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: RAW_VEC,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 220,
                            },
                            instantiation: 0,
                        },
                        link_name: s_raw_vec_drop_ok,
                    }),
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let js_u32 = lower_dg("core$ptr$drop_glue$vec_u32", VEC_U32, &dg_u32);
        assert_eq!(
            js_u32.trim(),
            "function core$ptr$drop_glue$vec_u32($p0) {}",
            "qualified POD Vec<u32> drop_glue must still lower to an empty no-op"
        );

        // 4. Nested `DropGlue(Vec<Vec<DisqElem>>)`: outer Vec is qualified, inner Vec is
        //    disqualified -> must NOT empty the drop glue, must intercept outer `NativeVecAsMutPtr`,
        //    preserve inner `Vec<DisqElem>` drop, and elide outer `RawVec::drop`.
        let dg_nested = {
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 103,
                },
                instantiation: 0,
            };
            let mut b = FuncBuilder::new(
                item,
                Signature {
                    arguments: vec![REF_VEC_VEC_DISQ],
                    result: UNIT,
                    abi: AbiSignature::default(),
                },
            );
            let v_arg = b.param(REF_VEC_VEC_DISQ, OriginId(0));
            let inner_ptr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 231,
                            },
                            instantiation: 0,
                        },
                        link_name: s_as_mut_ptr_nested,
                    },
                    args: vec![v_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                PTR_VEC_DISQ,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(inner_ptr),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 101,
                            },
                            instantiation: 0,
                        },
                        link_name: s_drop_disq_vec,
                    }),
                },
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(v_arg),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: RAW_VEC,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 233,
                            },
                            instantiation: 0,
                        },
                        link_name: s_raw_vec_drop_nested,
                    }),
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let js_nested = lower_dg("core$ptr$drop_glue$vec_vec_disq", VEC_VEC_DISQ, &dg_nested);
        assert!(
            js_nested.contains("core$ptr$drop_glue$vec_disq"),
            "Vec<Vec<DisqElem>> drop_glue must NOT be emptied when inner Vec is disqualified:\n{js_nested}"
        );
        assert!(
            !js_nested.contains("alloc$vec$mires_vec_as_mut_ptr$nested"),
            "Vec<Vec<DisqElem>> drop_glue must still intercept outer qualified NativeVecAsMutPtr:\n{js_nested}"
        );
        assert!(
            !js_nested.contains("core$ptr$drop_glue$raw_vec_nested"),
            "Vec<Vec<DisqElem>> drop_glue must elide outer qualified RawVec::drop:\n{js_nested}"
        );
    }
}
