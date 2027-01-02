//! One item as a top-level declaration: a function, a `static`, or a vtable.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::jir::decline::{Decline, OpClass};
use mires_jir_ssa::repr::{AbiRewritten, Func, FuncStage, VerifiedFunc};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_jsast::ptr;
use mires_object::index_vec::IndexVec;
use mires_object::item::JsName;
use mires_object::jir::semantic::{BodySemantic, VtableMethod};
use structurizer::Region;

use crate::opt::pass_config::PassConfig;

use super::super::fuse::FusePolicy;
use super::super::plan::{BlockPayload, Plan, RScrut};
use super::super::{ActiveAbi, FinalPhase, LowerInput, LoweredItem, LoweringPhase};
use super::{decline, emit, fn_opt, value, JsCx};

#[cfg(test)]
pub(crate) use super::slice_sort::{
    build_monomorphized_direct_slice_sort, build_monomorphized_indirect_slice_sort,
};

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

/// O(1)-guarded fallback lowering for universal flat `NativeVec` and Structure-of-Arrays
/// (`SoaVec`) operations in `dev`, `SizeProbe`, and standalone unit tests where Phase C's
/// pre-pass did not already commit those carriers. Zero-clone when neither pass rewrites.
fn ensure_vec_carriers_lowered<S: FuncStage>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
    abi: Option<&crate::plan::abi_flat::AbiPlan>,
) -> Result<Option<VerifiedFunc<S>>, Decline> {
    if !input.plans.heap.native_vec_enabled() {
        return Ok(None);
    }
    let mut owned = if !func
        .carrier_policy()
        .allows(mires_jir_ssa::repr::Carrier::NativeVec)
        && crate::opt::native_vec_lower::has_any_candidate_op(func.as_func())
    {
        crate::opt::native_vec_lower::lower_native_vec_borrowed(
            func,
            input.table,
            input.interns,
            input.plans,
            abi,
        )?
    } else {
        None
    };
    if input.plans.soa.is_some_and(|soa| !soa.is_empty()) {
        owned = match owned {
            Some(f) => {
                if !f
                    .carrier_policy()
                    .allows(mires_jir_ssa::repr::Carrier::SoaVec)
                    && crate::opt::soa_vec_lower::has_any_candidate_op(f.as_func())
                {
                    Some(crate::opt::soa_vec_lower::lower_soa_vec(
                        f,
                        input.table,
                        input.interns,
                        input.plans,
                        abi,
                    )?)
                } else {
                    Some(f)
                }
            }
            None => {
                if !func
                    .carrier_policy()
                    .allows(mires_jir_ssa::repr::Carrier::SoaVec)
                    && crate::opt::soa_vec_lower::has_any_candidate_op(func.as_func())
                {
                    crate::opt::soa_vec_lower::lower_soa_vec_borrowed(
                        func,
                        input.table,
                        input.interns,
                        input.plans,
                        abi,
                    )?
                } else {
                    None
                }
            }
        };
    }
    Ok(owned)
}

/// Resolves per-function pointer-world summaries for `FusePolicy` only when World-2 linear
/// pointers are active, avoiding any overhead in pure World-1 builds.
fn resolve_fuse_ptr_world(
    input: &LowerInput<'_>,
    func: &Func,
) -> Option<crate::analysis::ptr_world::FnPtrWorld> {
    let world2_active = input.plans.heap.world2_mode() != crate::analysis::heap::World2Mode::Off
        || input
            .plans
            .ptr_world()
            .is_some_and(|pw| pw.any_world2_linear);
    if !world2_active {
        return None;
    }
    let pw = input.plans.ptr_world()?;
    let item_id = input.summary.key.item?;
    Some(pw.resolve_func(
        item_id,
        func,
        input.interns,
        input.plans.items,
        input.plans.heap,
    ))
}

/// Full final function-lowering entrypoint requiring a verified post-ABI function
/// ([`VerifiedFunc<AbiRewritten>`]) and explicit [`FinalPhase`] module bindings.
pub(crate) fn lower_final_verified(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<AbiRewritten>,
    phase: FinalPhase<'_>,
) -> Result<LoweredOutput, Decline> {
    if let Some(lowered) = try_lower_float_from_str(input) {
        return lowered;
    }
    let lowered_vecs = ensure_vec_carriers_lowered(input, func, phase.abi.map(ActiveAbi::plan))?;
    let func = lowered_vecs.as_ref().unwrap_or(func);
    let fuse_origins = (!input.opts.minify().is_enabled() || input.opts.source_map())
        .then_some(input.origins)
        .flatten();
    let fuse_ptr_world = resolve_fuse_ptr_world(input, func.as_func());
    let plan = crate::profile::time("lower.fuse", || {
        crate::lower::fuse::plan_with_policy(
            func,
            fuse_origins,
            input.table,
            input.interns,
            input.opts,
            FusePolicy::from_input(input, fuse_ptr_world.as_ref()),
        )
    });
    let structured = crate::profile::time("lower.structure", || {
        crate::lower::structure::structure(func, &plan, input.table)
    })?;
    crate::profile::time("lower.js_emit", || {
        lower_structured_final(input, func, &plan, structured.region, phase)
    })
}

/// Non-final probe function-lowering entrypoint generic over any verified stage (`PreAbi`,
/// `AbiRewritten`, `AnyStage`), always lowering in [`LoweringPhase::SizeProbe`].
pub(crate) fn lower_probe_verified<S: FuncStage>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
) -> Result<LoweredOutput, Decline> {
    if let Some(lowered) = try_lower_float_from_str(input) {
        return lowered;
    }
    let lowered_vecs = ensure_vec_carriers_lowered(input, func, None)?;
    let func = lowered_vecs.as_ref().unwrap_or(func);
    let fuse_origins = (!input.opts.minify().is_enabled() || input.opts.source_map())
        .then_some(input.origins)
        .flatten();
    let fuse_ptr_world = resolve_fuse_ptr_world(input, func.as_func());
    let plan = crate::profile::time("lower.fuse", || {
        crate::lower::fuse::plan_with_policy(
            func,
            fuse_origins,
            input.table,
            input.interns,
            input.opts,
            FusePolicy::from_input(input, fuse_ptr_world.as_ref()),
        )
    });
    let structured = crate::profile::time("lower.structure", || {
        crate::lower::structure::structure(func, &plan, input.table)
    })?;
    crate::profile::time("lower.js_emit", || {
        lower_structured_probe_verified(input, func, &plan, structured.region)
    })
}

fn try_lower_float_from_str(input: &LowerInput<'_>) -> Option<Result<LoweredOutput, Decline>> {
    if let Some(BodySemantic::Standard(
        op @ (mires_object::jir::semantic::StandardOperation::F64FromStr
        | mires_object::jir::semantic::StandardOperation::F32FromStr),
    )) = input.body.semantic()
    {
        if let Some(lowered) = crate::lower::semantic_ops::num::lower_float_from_str(
            input,
            op == mires_object::jir::semantic::StandardOperation::F32FromStr,
        ) {
            return Some(lowered.map(|item| LoweredOutput {
                item,
                ast_verified: false,
            }));
        }
    }
    None
}

/// Lowers a pre-structured verified post-ABI function in [`FinalPhase`].
pub(crate) fn lower_structured_final(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<AbiRewritten>,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
    phase: FinalPhase<'_>,
) -> Result<LoweredOutput, Decline> {
    lower_structured_inner(
        input,
        func.as_func(),
        plan,
        region,
        phase.into_phase(),
        || JsCx::for_final(func, plan, input, phase),
    )
}

fn lower_structured_probe_verified<S: FuncStage>(
    input: &LowerInput<'_>,
    func: &VerifiedFunc<S>,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
) -> Result<LoweredOutput, Decline> {
    lower_structured_inner(
        input,
        func.as_func(),
        plan,
        region,
        LoweringPhase::SizeProbe,
        || JsCx::for_probe(func, plan, input),
    )
}

/// Lowers a pre-structured raw unverified [`Func`] (synthetic unit tests only).
#[cfg(test)]
pub fn lower_raw(
    input: &LowerInput<'_>,
    func: &Func,
    plan: &Plan,
    region: Region<BlockPayload, RScrut>,
    phase: LoweringPhase<'_>,
) -> Result<LoweredItem, Decline> {
    lower_structured_inner(input, func, plan, region, phase, || {
        JsCx::for_raw_test(func, plan, input, phase)
    })
    .map(|out| out.item)
}

fn lower_structured_inner<'a>(
    input: &LowerInput<'a>,
    func: &'a Func,
    plan: &'a Plan,
    region: Region<BlockPayload, RScrut>,
    phase: LoweringPhase<'a>,
    build_cx: impl FnOnce() -> JsCx<'a>,
) -> Result<LoweredOutput, Decline> {
    if phase.is_build_only() {
        return Err(decline(
            OpClass::Other,
            "cannot emit JavaScript in LoweringPhase::BuildOnly",
        ));
    }
    let active_abi = phase.abi().map(|abi| abi.for_target(input.name, func.item));
    let physical = active_abi.and_then(ActiveAbi::target);
    if let Some(lowered) = try_lower_noop_drop_glue(input, func) {
        return Ok(LoweredOutput {
            item: lowered,
            ast_verified: false,
        });
    }
    if physical.is_none() {
        if let Some(lowered) = try_lower_native_rc_drop_glue(input, func) {
            return Ok(LoweredOutput {
                item: lowered,
                ast_verified: false,
            });
        }
    }
    let semantic = input.body.semantic();
    match semantic {
        Some(BodySemantic::JsExportOut) => return lower_js_export_out(input, func, phase),
        Some(BodySemantic::JsMarshalToJs) => return lower_js_marshal_to_js(input, func, phase),
        Some(BodySemantic::JsMarshalFromJs) => return lower_js_marshal_from_js(input, func, phase),
        Some(BodySemantic::JsCodecToJs) => return lower_js_codec_to_js(input, func, phase),
        Some(BodySemantic::JsCodecFromJs) => return lower_js_codec_from_js(input, func, phase),
        _ => {}
    }
    if semantic
        == Some(BodySemantic::Standard(
            mires_object::jir::semantic::StandardOperation::SliceSort,
        ))
    {
        if let Some(lowered) =
            super::slice_sort::try_lower_slice_sort_verified(input, func, phase, physical)?
        {
            return Ok(lowered);
        }
    }
    let mut cx = crate::profile::time("js_emit.build_cx", build_cx);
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
            phase,
            lowered_params,
            lowered_body,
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

/// Iterative 3-color DFS cycle check over `func.blocks` (used to avoid overwriting
/// `tail_call`-loopified recursive `DropGlue(Box<T, Global>)` bodies).
fn func_cfg_has_cycle(func: &Func) -> bool {
    let n = func.blocks.len();
    if n == 0 {
        return false;
    }
    // 0 = unvisited, 1 = on active stack, 2 = finished
    let mut state = vec![0u8; n];
    let mut stack: Vec<(usize, Vec<usize>, usize)> = Vec::new();
    for start in 0..n {
        if state[start] != 0 {
            continue;
        }
        state[start] = 1;
        let mut succs = Vec::new();
        func.blocks[mires_jir_ssa::repr::RBlockId(start as u32)]
            .term
            .for_each_succ(|s| succs.push(s.0 as usize));
        stack.push((start, succs, 0));
        while let Some((node, succs, next_idx)) = stack.last_mut() {
            if *next_idx < succs.len() {
                let s = succs[*next_idx];
                *next_idx += 1;
                if s >= n {
                    continue;
                }
                if state[s] == 1 {
                    return true;
                }
                if state[s] == 0 {
                    state[s] = 1;
                    let mut child_succs = Vec::new();
                    func.blocks[mires_jir_ssa::repr::RBlockId(s as u32)]
                        .term
                        .for_each_succ(|cs| child_succs.push(cs.0 as usize));
                    stack.push((s, child_succs, 0));
                }
            } else {
                state[*node] = 2;
                stack.pop();
            }
        }
    }
    false
}

/// Lowers a non-cyclic canonical `BodySemantic::DropGlue { ty: Box<T, Global> }` for a committed
/// droppable unboxed `Box<T, Global>` directly to `drop_glue_T($p0.$b[$p0.$o])` (or
/// `drop_glue_T($p0)` for by-value receivers), eliding `<Box<T, Global> as Drop>::drop` dealloc
/// and its `ptr.cast::<u8>()` completely.
fn try_lower_droppable_unboxed_box_drop_glue(
    input: &LowerInput<'_>,
    func: &Func,
    box_ty: mires_object::jir::types::TypeId,
) -> Option<LoweredItem> {
    use mires_jir_ssa::repr::{OpKind, Proj, Root};
    use mires_object::jir::semantic::{CallSemantic, DropGlue, StandardOperation};
    use mires_object::jir::types::{TypeKind, TypeTable};

    let table = input.table;
    if !input.plans.heap.is_unboxed_box_ty(table, box_ty)
        || !table.is_zst(func.sig.result)
        || func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
        || func.params().len() != 1
        || func_cfg_has_cycle(func)
    {
        return None;
    }
    let TypeKind::Adt { args, .. } = &table.get(box_ty)?.kind else {
        return None;
    };
    let &pointee_ty = args.first()?;
    if !table.is_indirect(pointee_ty) {
        return None;
    }
    let [arg0] = func.sig.arguments.as_slice() else {
        return None;
    };
    let box_expr = if value::pointee_of(table, *arg0) == Some(box_ty) {
        ptr::slot_element(jsast::id("$p0"))
    } else if *arg0 == box_ty {
        jsast::id("$p0")
    } else {
        return None;
    };

    let drop_target_ty = |table: &TypeTable, root: Root, path: &[Proj]| -> Option<_> {
        let mut cur = func.root_ty(root)?;
        for proj in path {
            match proj {
                Proj::Deref => cur = value::pointee_of(table, cur)?,
                Proj::Field { ty, .. } => cur = *ty,
                Proj::Downcast { .. } | Proj::Subslice { .. } => {}
                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                    let (TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                        &table.get(table.peeled(cur))?.kind
                    else {
                        return None;
                    };
                    cur = *element;
                }
            }
        }
        Some(cur)
    };

    let mut pointee_drop_target = None;
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Drop {
                    glue: DropGlue::Dynamic,
                    ..
                } => return None,
                OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Direct(target),
                } => {
                    if pointee_drop_target.is_some()
                        || drop_target_ty(table, *root, path) != Some(pointee_ty)
                    {
                        return None;
                    }
                    pointee_drop_target = Some(*target);
                }
                OpKind::Call {
                    args: call_args,
                    semantic,
                    ..
                } => {
                    let is_box_dealloc_call = matches!(
                        semantic,
                        CallSemantic::Standard(
                            StandardOperation::BoxDrop
                                | StandardOperation::TypedDealloc
                                | StandardOperation::TypedDeallocRaw
                                | StandardOperation::ManagedDealloc
                        )
                    ) || matches!(
                        call_args.as_slice(),
                        [a0] if func
                            .ty(*a0)
                            .and_then(|t| value::pointee_of(table, t))
                            == Some(box_ty)
                    );
                    if !is_box_dealloc_call {
                        return None;
                    }
                }
                OpKind::Intrinsic { name, .. } => {
                    let is_pure_box_layout = matches!(
                        input.interns.str(*name),
                        Some(
                            "size_of_val"
                                | "align_of_val"
                                | "min_align_of_val"
                                | "ub_checks"
                                | "likely"
                                | "unlikely"
                                | "assume"
                        )
                    );
                    if !is_pure_box_layout {
                        return None;
                    }
                }
                OpKind::Host { .. }
                | OpKind::StoreThrough { .. }
                | OpKind::SetField { .. }
                | OpKind::SetDiscriminant { .. }
                | OpKind::Assert { .. } => return None,
                _ => {}
            }
        }
    }

    let target = pointee_drop_target?;
    let callee_name = input
        .call_retargets
        .get(&target.item)
        .map(|n| n.as_str().to_owned())
        .or_else(|| input.interns.str(target.link_name).map(str::to_owned))?;
    let decl = jsast::function(
        input.name.as_str(),
        vec!["$p0".to_owned()],
        vec![jsast::expr_stmt(jsast::call(
            jsast::id(callee_name.as_str()),
            vec![box_expr],
        ))],
    );
    Some(LoweredItem {
        decl,
        refs: BTreeSet::from([JsName::new(callee_name)]),
        zombies: Vec::new(),
        loc: None,
        names: Vec::new(),
        dts: None,
        js_alloc_origins: Vec::new(),
        bigints: BTreeSet::new(),
        hoisted_consts: std::collections::BTreeMap::new(),
    })
}

/// Lowers canonical `BodySemantic::DropGlue { ty }` for `NativeRc` (`Rc<T>` / `Arc<T>`, not
/// committed in `rc_cell`) and `NativeWeak` (`rc::Weak<T>` / `sync::Weak<T>`) directly to compact
/// JS without entering liballoc's `RcInner`/`ArcInner` drop fallback body.
fn try_lower_native_rc_drop_glue(input: &LowerInput<'_>, func: &Func) -> Option<LoweredItem> {
    use super::call::native_rc::{
        build_native_rc_drop_stmts, classify_native_rc_pointee, emit_native_weak_drop_stmts,
        is_rc_cell_committed, rc_ptr_field_name,
    };

    let Some(BodySemantic::DropGlue { ty, .. }) = input.body.semantic() else {
        return None;
    };
    let table = input.table;
    let heap = input.plans.heap;
    if !heap.native_rc_enabled()
        || !table.is_zst(func.sig.result)
        || func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
        || func.params().len() != 1
        || func_cfg_has_cycle(func)
    {
        return None;
    }
    let [arg0] = func.sig.arguments.as_slice() else {
        return None;
    };
    let is_direct = !table.is_indirect(ty);
    let carrier_expr = if value::pointee_of(table, *arg0) == Some(ty) {
        if is_direct {
            ptr::slot_element(jsast::id("$p0"))
        } else {
            let field = rc_ptr_field_name(table, input.interns, ty);
            jsast::member(jsast::id("$p0"), field)
        }
    } else if *arg0 == ty {
        if is_direct {
            jsast::id("$p0")
        } else {
            let field = rc_ptr_field_name(table, input.interns, ty);
            jsast::member(jsast::id("$p0"), field)
        }
    } else {
        return None;
    };

    let stmts = if heap.is_native_weak_ty(table, ty) {
        let pointee_ty = heap.native_rc_or_weak_pointee(table, ty)?;
        let pointee = classify_native_rc_pointee(
            table,
            input.interns,
            input.plans.utf16_str_enabled(),
            pointee_ty,
        )?;
        let cell_expr = if pointee.is_fat() {
            jsast::member(carrier_expr, ptr::PTR)
        } else {
            carrier_expr
        };
        let c_id = jsast::id("$c");
        let mut stmts = vec![jsast::const_("$c", cell_expr)];
        stmts.extend(emit_native_weak_drop_stmts(c_id));
        stmts
    } else if heap.is_native_rc_ty(table, ty) && !is_rc_cell_committed(table, input.plans, ty) {
        let pointee_ty = heap.native_rc_or_weak_pointee(table, ty)?;
        let pointee = classify_native_rc_pointee(
            table,
            input.interns,
            input.plans.utf16_str_enabled(),
            pointee_ty,
        )?;
        let mut next_tmp = 0u32;
        let mut alloc_temp = || {
            let name = format!("$t{next_tmp}");
            next_tmp += 1;
            name
        };
        let mut stmts = Vec::new();
        let (r_id, c_id) = if pointee.is_fat() {
            let r_id = jsast::id("$r");
            let c_id = jsast::id("$c");
            stmts.push(jsast::const_("$r", carrier_expr));
            stmts.push(jsast::const_("$c", jsast::member(r_id.clone(), ptr::PTR)));
            (r_id, c_id)
        } else {
            let c_id = jsast::id("$c");
            stmts.push(jsast::const_("$c", carrier_expr));
            (c_id.clone(), c_id)
        };
        let drop_stmts =
            build_native_rc_drop_stmts(table, input.plans, pointee, &r_id, &c_id, &mut alloc_temp)?;
        stmts.extend(drop_stmts);
        stmts
    } else {
        return None;
    };

    let decl = jsast::function(input.name.as_str(), vec!["$p0".to_owned()], stmts);
    let mut refs = BTreeSet::new();
    jsast::visit_free_idents(&decl, &mut |ident| {
        if ident != input.name.as_str() {
            refs.insert(JsName::new(ident.to_owned()));
        }
    });
    Some(LoweredItem {
        decl,
        refs,
        zombies: Vec::new(),
        loc: None,
        names: Vec::new(),
        dts: None,
        js_alloc_origins: Vec::new(),
        bigints: BTreeSet::new(),
        hoisted_consts: std::collections::BTreeMap::new(),
    })
}

fn try_lower_noop_drop_glue(input: &LowerInput<'_>, func: &Func) -> Option<LoweredItem> {
    let heap = input.plans.heap;
    let soa = input.plans.soa;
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
    let is_noop_unboxed_box_drop_impl = match input.body.semantic() {
        Some(
            BodySemantic::StdContainerDrop
            | BodySemantic::Standard(mires_object::jir::semantic::StandardOperation::BoxDrop),
        ) if input.table.is_zst(func.sig.result) => matches!(
            func.sig.arguments.as_slice(),
            [arg0] if value::pointee_of(input.table, *arg0)
                .is_some_and(|pt| heap.is_unboxed_box_ty(input.table, pt))
        ),
        _ => false,
    };
    let is_noop_str_or_vec = if let Some(BodySemantic::DropGlue { ty, .. }) = input.body.semantic()
    {
        let is_noop_str = heap.native_string_enabled()
            && input.table.get(ty).is_some_and(|d| {
                d.candidate() == mires_object::jir::types::RepresentationCandidate::String
            });
        let is_noop_vec = heap.native_vec_enabled()
            && !heap.non_rc_raw_alloc_reachable()
            && crate::analysis::heap::is_direct_global_vec_ty(input.table, ty)
            && heap.is_native_vec_ty(input.table, ty)
            && !crate::analysis::heap::ty_effectively_needs_drop_for_heap(
                input.table,
                ty,
                heap,
                &BTreeSet::new(),
            );
        let is_noop_unboxed_box =
            crate::analysis::heap::is_drop_free_unboxed_box_ty(input.table, ty, heap);
        if !is_noop_str && !is_noop_vec && !is_noop_unboxed_box {
            if let Some(lowered) = try_lower_droppable_unboxed_box_drop_glue(input, func, ty) {
                return Some(lowered);
            }
        }
        is_noop_str || is_noop_vec || is_noop_unboxed_box
    } else {
        false
    };
    if !is_noop_soa_boxed_slice && !is_noop_unboxed_box_drop_impl && !is_noop_str_or_vec {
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
    phase: LoweringPhase<'_>,
    build_body: impl FnOnce(&super::export_boundary::BoundaryCx<'_>, &str) -> Vec<Stmt>,
) -> Result<LoweredOutput, Decline> {
    let boundary = super::export_boundary::BoundaryCx {
        table: input.table,
        interns: input.interns,
        heap: input.plans.heap,
        str_repr: input.str_repr,
    };
    let param = "$p0".to_owned();
    let body = build_body(&boundary, &param);
    let decl = jsast::function(input.name.as_str(), vec![param], body);
    finish(input, phase, decl, FinishOutputs::default())
}

/// Directly lowers an internal `BodySemantic::JsExportOut` helper (`link_section =
/// "mires.export.out.v1"`) emitted by `#[js_export] async fn`, replacing its dummy MIR body with
/// Rust→JS return marshaling (and `Result` unwrap/throw) before any MIR lowering runs.
fn lower_js_export_out(
    input: &LowerInput<'_>,
    func: &Func,
    phase: LoweringPhase<'_>,
) -> Result<LoweredOutput, Decline> {
    let Some(&value_ty) = func.sig.arguments.first() else {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsExportOut function must take one argument",
        ));
    };
    let boundary_check = super::export_boundary::BoundaryCx {
        table: input.table,
        interns: input.interns,
        heap: input.plans.heap,
        str_repr: input.str_repr,
    };
    if let Some(reason) = super::export_boundary::check_export_out_ty(&boundary_check, value_ty) {
        return Err(decline(OpClass::Host, reason));
    }
    lower_boundary_helper(input, phase, |boundary, param| {
        super::export_boundary::lower_export_out_body(boundary, param, value_ty)
    })
}

/// Directly lowers an internal `BodySemantic::JsMarshalToJs` intrinsic (`link_section =
/// "mires.export.tojs.v1"`) backing `mires::marshal_to_js`, replacing its dummy MIR body with
/// Rust→JS value marshaling via [`super::export_boundary::MarshalRecorder`] /
/// [`super::export_boundary::FinalizedMarshalPool`] (preserving `Result<T, E>` as a tagged value).
fn lower_js_marshal_to_js(
    input: &LowerInput<'_>,
    func: &Func,
    phase: LoweringPhase<'_>,
) -> Result<LoweredOutput, Decline> {
    let Some(&value_ty) = func.sig.arguments.first() else {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsMarshalToJs function must take one argument",
        ));
    };
    let boundary_check = super::export_boundary::BoundaryCx {
        table: input.table,
        interns: input.interns,
        heap: input.plans.heap,
        str_repr: input.str_repr,
    };
    if let Some(reason) = super::export_boundary::check_marshal_output_ty(&boundary_check, value_ty)
    {
        return Err(decline(OpClass::Host, reason));
    }
    lower_boundary_helper(input, phase, |boundary, param| {
        super::export_boundary::lower_marshal_to_js_body(boundary, param, value_ty)
    })
}

/// Directly lowers an internal `BodySemantic::JsMarshalFromJs` intrinsic (`link_section =
/// "mires.export.fromjs.v1"`) backing `mires::marshal_from_js`, replacing its dummy MIR body with
/// JS→Rust value marshaling via [`super::export_boundary::MarshalRecorder`] /
/// [`super::export_boundary::FinalizedMarshalPool`].
fn lower_js_marshal_from_js(
    input: &LowerInput<'_>,
    func: &Func,
    phase: LoweringPhase<'_>,
) -> Result<LoweredOutput, Decline> {
    if func.sig.arguments.is_empty() {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsMarshalFromJs function must take one argument",
        ));
    }
    let ret_ty = func.sig.result;
    let boundary_check = super::export_boundary::BoundaryCx {
        table: input.table,
        interns: input.interns,
        heap: input.plans.heap,
        str_repr: input.str_repr,
    };
    if let Some(reason) = super::export_boundary::check_marshal_input_ty(&boundary_check, ret_ty) {
        return Err(decline(OpClass::Host, reason));
    }
    lower_boundary_helper(input, phase, |boundary, param| {
        super::export_boundary::lower_marshal_from_js_body_with_checks(
            boundary,
            param,
            ret_ty,
            input.opts.boundary_checks(),
        )
    })
}

/// Directly lowers a compiler-driven `#[derive(ToJs)]` method (`BodySemantic::JsCodecToJs`,
/// `fn to_js(&self) -> JsValue`), replacing its fallback Rust MIR body with
/// [`super::export_boundary::MarshalRecorder`] / [`super::export_boundary::FinalizedMarshalPool`]
/// lowering under `WireStyle::JsonCodec`.
fn lower_js_codec_to_js(
    input: &LowerInput<'_>,
    func: &Func,
    phase: LoweringPhase<'_>,
) -> Result<LoweredOutput, Decline> {
    let Some(&value_ty) = func.sig.arguments.first() else {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsCodecToJs function must take one argument",
        ));
    };
    lower_boundary_helper(input, phase, |boundary, param| {
        super::export_boundary::lower_codec_to_js_body(boundary, param, value_ty)
    })
}

/// Directly lowers a compiler-driven `#[derive(FromJs)]` method (`BodySemantic::JsCodecFromJs`,
/// `fn from_js(value: JsValue) -> Result<T, JsDecodeError>`), replacing its fallback Rust MIR
/// body with [`super::export_boundary::MarshalRecorder`] /
/// [`super::export_boundary::FinalizedMarshalPool`] lowering under `WireStyle::JsonCodec`.
fn lower_js_codec_from_js(
    input: &LowerInput<'_>,
    func: &Func,
    phase: LoweringPhase<'_>,
) -> Result<LoweredOutput, Decline> {
    if func.sig.arguments.is_empty() {
        return Err(decline(
            OpClass::Other,
            "BodySemantic::JsCodecFromJs function must take one argument",
        ));
    }
    let boundary = super::export_boundary::BoundaryCx {
        table: input.table,
        interns: input.interns,
        heap: input.plans.heap,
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
    finish(input, phase, decl, FinishOutputs::default())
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
    if passes.fn_opt() && crate::opt::bisect::enabled("fn_opt", input.name.as_str()) {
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
    phase: LoweringPhase<'_>,
    lowered_params: LoweredParams,
    lowered_body: LoweredBody,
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
    if phase.is_final() {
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
    let allocation_origins = if phase.is_final() && input.opts.needs_lane_telemetry() {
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
        phase,
        decl,
        FinishOutputs {
            originals: if phase.is_final() {
                plan.source_names.clone()
            } else {
                Vec::new()
            },
            zombies: cx.take_zombies(),
            js_alloc_origins: allocation_origins,
            slice_facts: Some(&slice_facts),
            hoisted_consts: cx.take_hoisted_consts(),
        },
    )
}

/// A `static`: `let NAME = <value>`, boxed as `[value]` when the type is direct.
///
/// Shares `&input.plans` with function lowering so `heap`, `soa`, `pod_flat`, `flat_i64_array`,
/// and `repr` never diverge from `..default()`.
pub(crate) fn lower_static(
    input: &LowerInput<'_>,
    phase: LoweringPhase<'_>,
) -> Result<LoweredOutput, Decline> {
    let Some(static_body) = input.body.as_static() else {
        return Err(decline(OpClass::Static, "not a static"));
    };
    let func = empty_func(static_body.item, static_body.ty);
    let plan = Plan::default();
    let mut cx = JsCx::for_static(&func, &plan, input, phase);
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
        phase.without_bigints(),
        decl,
        FinishOutputs {
            zombies: cx.take_zombies(),
            hoisted_consts: cx.take_hoisted_consts(),
            ..FinishOutputs::default()
        },
    )
}

/// A vtable: `const NAME = [<drop or null>, <size>, <align>, <method>, ..]` (`vtable.rs`).
pub(crate) fn lower_vtable(
    input: &LowerInput<'_>,
    phase: LoweringPhase<'_>,
) -> Result<LoweredOutput, Decline> {
    let Some(vtable) = input.body.as_vtable() else {
        return Err(decline(OpClass::Vtable, "not a vtable"));
    };
    let name_of = |id| -> Result<String, Decline> {
        Ok(
            super::require_interned_str(input.interns, id, OpClass::Vtable, "vtable symbol")?
                .to_owned(),
        )
    };
    let mut slots = Vec::with_capacity(vtable.methods.len() + 3);
    slots.push(match &vtable.drop_in_place {
        Some(glue) => jsast::id(name_of(glue.link_name)?),
        None => jsast::null(),
    });
    slots.push(jsast::num(vtable.size as f64));
    slots.push(jsast::num(vtable.align.get() as f64));
    for method in &vtable.methods {
        slots.push(match method {
            VtableMethod::Vacant => jsast::null(),
            VtableMethod::Method(method) => jsast::id(name_of(method.link_name)?),
            VtableMethod::TraitVPtr(name) => jsast::id(name_of(*name)?),
        });
    }
    let init = super::unsize::build_vtable_init_expr(
        input.table,
        vtable.concrete,
        input.plans.heap.native_rc_enabled(),
        slots,
    );
    let decl = jsast::const_(input.name.as_str(), init);
    finish(
        input,
        phase.without_bigints(),
        decl,
        FinishOutputs::default(),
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

/// Side-channel metadata, slice facts, and hoisted constants collected while lowering a
/// declaration and consumed by [`finish`].
#[derive(Default)]
pub(super) struct FinishOutputs<'a> {
    pub(super) originals: Vec<(String, String)>,
    pub(super) zombies: Vec<mires_object::item::Zombie>,
    pub(super) js_alloc_origins: Vec<crate::analysis::js_alloc::Origin>,
    pub(super) slice_facts: Option<&'a super::loop_opt::ImmutableSliceFacts>,
    pub(super) hoisted_consts: std::collections::BTreeMap<JsName, Expr>,
}

/// The `LoweredItem` around a finished declaration: refs by `visit_free_idents`, the names table
/// led by the item's own debug path, the root location. `bigints` names the declaration's BigInt
/// constants when it is a function lowered for phase C on the ES2018 target.
fn build_verify_cfg<'a>(
    consts: &'a std::collections::BTreeMap<JsName, Expr>,
    spills: &'a [JsName],
    spills_exact: bool,
    sentinel_err: Option<&'a JsName>,
    allow_probe_caller_loc: bool,
) -> super::verify_ast::VerifyConfig<'a> {
    let mut known_globals: BTreeSet<&'a str> = consts.keys().map(JsName::as_str).collect();
    for spill in spills {
        known_globals.insert(spill.as_str());
    }
    if let Some(sentinel) = sentinel_err {
        known_globals.insert(sentinel.as_str());
    }
    // Synthetic unit-test probes sometimes construct a manual `Plan` without appending `$loc`
    // to `plan.params` when testing `caller_location` forwarding; final lowering and
    // `driver::prepare_apply` still strictly require `$loc` to be declared as a parameter.
    if allow_probe_caller_loc {
        known_globals.insert(super::CALLER_LOCATION_PARAM);
    }
    super::verify_ast::VerifyConfig {
        spills,
        spills_exact,
        sentinel_err: sentinel_err.map(JsName::as_str),
        known_globals,
    }
}

pub(super) fn finish(
    input: &LowerInput<'_>,
    phase: LoweringPhase<'_>,
    decl: Stmt,
    outputs: FinishOutputs<'_>,
) -> Result<LoweredOutput, Decline> {
    let FinishOutputs {
        originals,
        zombies,
        js_alloc_origins,
        slice_facts,
        mut hoisted_consts,
    } = outputs;
    let empty_slice_facts;
    let slice_facts = match slice_facts {
        Some(facts) => facts,
        None => {
            empty_slice_facts = super::loop_opt::ImmutableSliceFacts::default();
            &empty_slice_facts
        }
    };
    let bigints = phase.bigints();
    let readonly_callees = matches!(decl, Stmt::FunctionDecl { .. })
        .then_some(input.plans.readonly_callees)
        .flatten();
    // A baseline item passes through the shared finished-JavaScript SROA and DCE pipeline in
    // `JsItem::new`. JIR replacements are installed directly by the linker, so run the same
    // passes here: the semantic optimizer has already done the typed work, but final structuring
    // can expose one last object literal that is only read field by field.
    let passes = PassConfig::from_opts(input.opts);
    let fn_name = input.name.as_str();
    let run_sroa_ast = passes.sroa_ast() && crate::opt::bisect::enabled("sroa_ast", fn_name);
    let run_ast_opt = passes.ast_dce() && crate::opt::bisect::enabled("ast_opt", fn_name);
    let run_fn_opt = passes.fn_opt() && crate::opt::bisect::enabled("fn_opt", fn_name);
    let run_post_opt = passes.post_opt() && crate::opt::bisect::enabled("post_opt", fn_name);
    let decl = if run_sroa_ast {
        let speed_priority =
            input.opts.profile() == Some(mires_object::opts::Profile::ReleaseSpeed);
        crate::profile::time("finish.sroa", || {
            mires_jsast::sroa::optimize_jir_for_speed_tracked(
                decl,
                input.opts.optimizer_mode(),
                input.opts.ecma_target(),
                speed_priority,
            )
            .0
        })
    } else {
        decl
    };
    let mut decl = if run_ast_opt {
        crate::profile::time("finish.ast_opt", || {
            mires_jsast::optimizer::optimize_tracked(decl, input.opts.optimizer_mode()).0
        })
    } else {
        decl
    };
    let mut pre_cleanup_freshness: Option<super::verify_ast::HoistedFreshnessProof> = None;
    let spills = phase.spills();
    let spills_exact = phase.abi().is_some();
    let sentinel_err = phase.abi().and_then(ActiveAbi::sentinel_err_name);
    let allow_probe_caller_loc = !phase.is_final()
        && input
            .body
            .fn_signature()
            .is_some_and(|sig| sig.abi.caller_location);
    if passes.ast_dce() {
        if run_fn_opt {
            if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
                fn_opt::run_post_sroa_passes(params, body);
            }
        }
        let is_size_profile =
            input.opts.profile() == Some(mires_object::opts::Profile::ReleaseSize);
        let post_opt_mode = if is_size_profile {
            super::post_opt::PostOptMode::SizeFirst
        } else {
            super::post_opt::PostOptMode::SpeedFirst
        };
        let mut post_opt_changed = false;
        if run_post_opt {
            post_opt_changed = super::post_opt::run_speed_post_opts_with_slice_facts(
                &mut decl,
                post_opt_mode,
                slice_facts,
                readonly_callees.map(std::sync::Arc::as_ref),
            );
        }
        if post_opt_changed && run_sroa_ast && passes.multi_round_post_opt() {
            let speed_priority =
                input.opts.profile() == Some(mires_object::opts::Profile::ReleaseSpeed);
            let (resplit_decl, resplit_changed) = crate::profile::time("finish.sroa_post", || {
                mires_jsast::sroa::optimize_jir_for_speed_tracked(
                    decl,
                    input.opts.optimizer_mode(),
                    input.opts.ecma_target(),
                    speed_priority,
                )
            });
            decl = resplit_decl;
            if resplit_changed {
                if run_ast_opt {
                    decl = crate::profile::time("finish.ast_opt_post", || {
                        mires_jsast::optimizer::optimize_tracked(decl, input.opts.optimizer_mode())
                            .0
                    });
                }
                if run_post_opt {
                    post_opt_changed |= super::post_opt::run_speed_post_opts_with_slice_facts(
                        &mut decl,
                        post_opt_mode,
                        slice_facts,
                        readonly_callees.map(std::sync::Arc::as_ref),
                    );
                }
            }
        }
        let will_run_post_speed_cleanup = phase.is_final() && run_fn_opt && post_opt_changed;
        let will_outline_switch =
            run_post_opt && phase.is_final() && input.opts.is_optimized() && !is_size_profile;
        if crate::opt::witness::enabled() && (will_run_post_speed_cleanup || will_outline_switch) {
            // Verify hoisted-property freshness on the post-`post_opt` AST before
            // `fn_opt::run_post_speed_cleanup_if_changed` folds fresh `{ $b, $o, $l }` /
            // `__rt.box` / `__rt.sfp` wrappers directly into `$hb_*`/`$hl_*` snapshot assignments
            // (erasing their fresh-object provenance) and before `outline_switch` extracts arms.
            let pre_cfg = build_verify_cfg(
                &hoisted_consts,
                spills,
                spills_exact,
                sentinel_err,
                allow_probe_caller_loc,
            );
            pre_cleanup_freshness = super::verify_ast::verify_hoisted_freshness_if_present(
                &decl,
                &pre_cfg,
                Some(&slice_facts.descriptors),
                readonly_callees.map(std::sync::Arc::as_ref),
            )
            .map_err(|errors| {
                decline(
                    OpClass::Other,
                    format!(
                        "JS-AST invariant verification failed for `{}`: {}",
                        input.name.as_str(),
                        super::verify_ast::format_errors(&errors),
                    ),
                )
            })?;
        }
        if will_run_post_speed_cleanup {
            if let Stmt::FunctionDecl { params, body, .. } = &mut decl {
                fn_opt::run_post_speed_cleanup_if_changed(params, body, post_opt_changed);
            }
        }
        if will_outline_switch {
            crate::profile::time("post_opt.outline_switch", || {
                super::post_opt::outline_large_switch_arms_with_spills(
                    &mut decl,
                    input.name.as_str(),
                    phase.spills(),
                    &mut hoisted_consts,
                );
            });
        }
    }
    let mut verified_in_finish = false;
    if crate::opt::witness::enabled() {
        let cfg = build_verify_cfg(
            &hoisted_consts,
            spills,
            spills_exact,
            sentinel_err,
            allow_probe_caller_loc,
        );
        let hoisted_cfg = super::verify_ast::HoistedVerifyConfig {
            immutable_slices: Some(&slice_facts.descriptors),
            readonly_callees: readonly_callees.map(std::sync::Arc::as_ref),
            prop_freshness: match pre_cleanup_freshness {
                Some(proof) => super::verify_ast::HoistedPropFreshness::VerifiedPreCleanup(proof),
                None => super::verify_ast::HoistedPropFreshness::Full,
            },
        };
        if let Err(errors) = super::verify_ast::verify_decl_with_hoisted(&decl, &cfg, &hoisted_cfg)
        {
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
    let (names, loc) = if phase.is_final() {
        let debug_path = if crate::link::partition::needs_origins(input.opts) {
            input
                .origins
                .and_then(|origins| input.interns.str(origins.item_path))
                .unwrap_or("")
                .to_owned()
        } else {
            String::new()
        };
        let mut names = vec![(input.name.as_str().to_owned(), debug_path)];
        names.extend(originals);
        let loc = if input.opts.source_map() {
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
    let ast_verified = verified_in_finish && phase.is_final() && hoisted.is_empty();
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

    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RTerm};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, Body, CallSemantic, DefinitionId, DirectItemRef, ItemId, Signature,
        StandardOperation, TypeId,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, JsFacts, LayoutFacts, TypeDescriptor, TypeKind,
    };
    use mires_object::opts::Opts;

    use crate::lower::js::host::{DropGlueIndex, ItemIndex};
    use crate::lower::js::unsize::VtableIndex;
    use crate::lower::CallRetargets;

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
        use mires_object::jir::types::{DropKind, IntWidth, PointerForm};

        use crate::analysis::heap::{HeapPlan, HeapPlanExt, TypedHeapMode};
        use crate::lower::WholeProgramPlans;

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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        };
        let ind_js = |id| {
            let mut f = base_js(id);
            f.is_indirect = true;
            f.needs_clone = true;
            f
        };
        let thin_ref_js = |id| {
            let mut f = base_js(id);
            f.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
            f
        };
        let slot_ptr_js = |id| {
            let mut f = base_js(id);
            f.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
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
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_raw_vec,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_inner),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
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
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_droppable,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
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
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_disq,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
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
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_vec,
                    fields: mires_object::index_vec::IndexVec::from(vec![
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
                    ]),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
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

        let mut heap = HeapPlan::default()
            .with_typed_heap_mode(TypedHeapMode::Unregistered)
            .with_native_vec(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let mut ext = HeapPlanExt::default();
        ext.vec_from_raw_disqualified.insert(VEC_DISQ);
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
            let plan = crate::lower::fuse::plan_raw(func, None, &interns.types, &interns, &opts);
            let structured = crate::lower::structure::structure_raw(func, &plan, &interns.types)
                .expect("structurize drop_glue");
            let plans = WholeProgramPlans {
                items: &items,
                drop_glue: &drop_glue,
                vtables: &vtables,
                heap: &heap,
                ..WholeProgramPlans::default()
            };
            let input = LowerInput {
                name: &name,
                summary: &summary,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                origin_object: None,
                interns: &interns,
                table: &interns.types,
                opts: &opts,
                plans: &plans,
                call_retargets: &call_retargets,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let lowered = lower_raw(
                &input,
                func,
                &plan,
                structured.region,
                LoweringPhase::Final {
                    abi: None,
                    bigints: None,
                },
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
