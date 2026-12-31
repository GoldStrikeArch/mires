//! Interprocedural forwarding of aggregate return fields.
//!
//! A callee may return a product whose field is exactly one of its parameters. When the caller's
//! same block copies that product before either the result is used or an effect can mutate an
//! aliased argument, rebuilding the copy from copied fields exposes the forwarded value to the
//! ordinary scalar and range passes without inlining the callee. The call remains in place, so
//! panics, effects, and `#[track_caller]` behavior are unchanged. The use/effect boundary is what
//! keeps a later copy of a mutated result from being rebuilt from the call's original arguments.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    Carrier, Decision, Func, FuncStage, Op, OpKind, RBlockId, RCallee, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{CallSemantic, TypeId};
use crate::lower::fuse::{op_purity, Purity};

use super::candidates;
use super::cfg::{Cfg, DefUse};
use super::tx::{try_run_plan_with_interns, Evidence, TxOutcome};

/// What the pass changed.
#[derive(Clone, Debug, Default)]
pub struct ProjectionStats {
    pub items: BTreeSet<JsName>,
}

#[derive(Clone, Debug)]
struct Contract {
    ty: TypeId,
    /// Result field -> JavaScript ABI parameter, where the callee forwards one unchanged.
    fields: Vec<Option<usize>>,
}

/// Rebuilds eligible call-result copies in every caller, transactionally per function.
pub fn run<S: FuncStage>(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    interns: &BTreeMap<JsName, &Interns>,
) -> ProjectionStats {
    let contracts: BTreeMap<JsName, Contract> = funcs
        .iter()
        .filter_map(|(name, func)| {
            let func = func.as_ref().ok()?;
            let table = &interns.get(name)?.types;
            forwarded_fields(func, table).map(|contract| (name.clone(), contract))
        })
        .collect();
    if contracts.is_empty() {
        return ProjectionStats::default();
    }

    let mut stats = ProjectionStats::default();
    let names: Vec<JsName> = funcs.keys().cloned().collect();
    for name in names {
        if !super::bisect::enabled("projection", name.as_str()) {
            continue;
        }
        let Some(table) = interns.get(&name).copied() else {
            continue;
        };
        let Some(Ok(func)) = funcs.get(&name) else {
            continue;
        };
        match try_run_plan_with_interns::<_, _, S>(
            func,
            table,
            |f| plan_copy_expansions(f, table, &contracts),
            |rewritten, plan| {
                let fields = apply_copy_expansions(rewritten, plan);
                (
                    fields,
                    Evidence::StructuralOnly(
                        "projection field-copy expansion is validated by call contracts and SSA carrier verification",
                    ),
                )
            },
        ) {
            TxOutcome::Unchanged | TxOutcome::InvalidIr(_) | TxOutcome::WitnessRejected => {}
            TxOutcome::Committed {
                func: rewritten, ..
            } => {
                stats.items.insert(name.clone());
                funcs.insert(name, Ok(rewritten));
            }
        }
    }
    stats
}

/// Fields every normal return forwards from the same ABI parameter.
fn forwarded_fields(func: &Func, table: &crate::jir::TypeTable) -> Option<Contract> {
    let shape = candidates::scalar_shape(table, func.sig.result)?.fields;
    let def_use = DefUse::of(func);
    let resolve = |mut value: ValueId| {
        for _ in 0..8 {
            match def_use.def_kind(func, value) {
                Some(OpKind::Copy(next) | OpKind::Move(next)) => value = *next,
                _ => break,
            }
        }
        value
    };

    let mut combined: Option<Vec<Option<usize>>> = None;
    let mut returns = 0usize;
    for block in &func.blocks {
        let crate::jir::repr::RTerm::Return(Some(value)) = block.term else {
            if matches!(block.term, crate::jir::repr::RTerm::Return(None)) {
                return None;
            }
            continue;
        };
        returns += 1;
        let value = resolve(value);
        let Some(OpKind::Aggregate {
            ty,
            variant: 0,
            active_field: None,
            fields,
        }) = def_use.def_kind(func, value)
        else {
            return None;
        };
        if *ty != func.sig.result || fields.len() != shape.len() {
            return None;
        }
        let row: Vec<Option<usize>> = fields
            .iter()
            .map(|field| {
                let field = resolve(*field);
                func.params().iter().position(|param| *param == field)
            })
            .collect();
        match &mut combined {
            None => combined = Some(row),
            Some(known) => {
                for (known, returned) in known.iter_mut().zip(row) {
                    if *known != returned {
                        *known = None;
                    }
                }
            }
        }
    }
    let fields = combined.filter(|fields| returns > 0 && fields.iter().any(Option::is_some))?;
    Some(Contract {
        ty: func.sig.result,
        fields,
    })
}

struct PlannedCopySite {
    op_index: usize,
    source: ValueId,
    result_ty: TypeId,
    field_sources: Vec<(TypeId, Option<ValueId>)>,
}

struct CopyExpansionPlan {
    by_block: BTreeMap<RBlockId, Vec<PlannedCopySite>>,
}

/// Read-only analysis planning all eligible call-result copy expansions in `func`.
fn plan_copy_expansions(
    func: &Func,
    interns: &Interns,
    contracts: &BTreeMap<JsName, Contract>,
) -> Decision<(), CopyExpansionPlan> {
    let mut calls: BTreeMap<ValueId, (RBlockId, usize, Contract, Vec<ValueId>)> = BTreeMap::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_index, op) in block.all_ops().enumerate() {
            let (
                Some(result),
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    semantic: CallSemantic::Ordinary,
                    ..
                },
            ) = (op.result, &op.kind)
            else {
                continue;
            };
            let Some(name) = interns.str(*link_name) else {
                continue;
            };
            let Some(contract) = contracts.get(name) else {
                continue;
            };
            if contract.ty == func.values[result].ty
                && contract
                    .fields
                    .iter()
                    .flatten()
                    .all(|parameter| *parameter < args.len())
            {
                calls.insert(result, (block_id, op_index, contract.clone(), args.clone()));
            }
        }
    }
    if calls.is_empty() {
        return Decision::Skip(());
    }

    let cfg = Cfg::of(func);
    // A source result may cross the structuralizer's block split before MIR's local copy. Admit
    // exactly the dominance-trivial form: the call is the source block's final op, that block
    // unconditionally enters a unique-predecessor successor, and the copy occurs before any use
    // of the result or effect in that successor. The same predicate within one block admits pure
    // producer bookkeeping while continuing to reject the mutation regression protected below.
    let mut by_block: BTreeMap<RBlockId, Vec<PlannedCopySite>> = BTreeMap::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_index, op) in block.plain_ops.iter().enumerate() {
            let (Some(result), OpKind::Copy(source)) = (op.result, &op.kind) else {
                continue;
            };
            let Some((call_block, call_index, contract, args)) = calls.get(source) else {
                continue;
            };
            let prefix_is_safe = |ops: &[Op]| {
                ops.iter().all(|between| {
                    if op_purity(&between.kind) == Purity::Effect {
                        return false;
                    }
                    let mut uses_source = false;
                    between.kind.for_each_use(|v| {
                        if v == *source {
                            uses_source = true;
                        }
                    });
                    !uses_source
                })
            };
            let safe = if *call_block == block_id {
                *call_index < op_index && prefix_is_safe(&block.plain_ops[call_index + 1..op_index])
            } else {
                let source_block = &func.blocks[*call_block];
                *call_index + 1 == source_block.op_count()
                    && matches!(
                        &source_block.term,
                        crate::jir::repr::RTerm::Goto(target) if target.block == block_id
                    )
                    && cfg.preds[block_id].as_slice() == [*call_block]
                    && prefix_is_safe(&block.plain_ops[..op_index])
            };
            if !safe {
                continue;
            }
            let result_def = func.values[result];
            if result_def.ty != contract.ty || result_def.carrier != Carrier::Baseline {
                continue;
            }
            let Some(shape) =
                candidates::scalar_shape(&interns.types, result_def.ty).map(|s| s.fields)
            else {
                continue;
            };
            if shape.len() != contract.fields.len()
                || !candidates::field_reads_resolve(&interns.types, result_def.ty, 0, shape.len())
                || shape.iter().zip(&contract.fields).any(|(&ty, parameter)| {
                    parameter.is_some_and(|parameter| func.values[args[parameter]].ty != ty)
                })
            {
                continue;
            }
            let field_sources: Vec<(TypeId, Option<ValueId>)> = shape
                .iter()
                .zip(&contract.fields)
                .map(|(&ty, parameter)| (ty, parameter.map(|p| args[p])))
                .collect();
            if field_sources.iter().any(|(_, src)| src.is_some()) {
                by_block.entry(block_id).or_default().push(PlannedCopySite {
                    op_index,
                    source: *source,
                    result_ty: result_def.ty,
                    field_sources,
                });
            }
        }
    }
    if by_block.is_empty() {
        Decision::Skip(())
    } else {
        Decision::Rewrite(CopyExpansionPlan { by_block })
    }
}

/// Applies a non-empty [`CopyExpansionPlan`] to `func`, returning the number of forwarded fields.
fn apply_copy_expansions(func: &mut Func, plan: CopyExpansionPlan) -> u32 {
    let mut forwarded = 0u32;
    for (block_id, sites) in plan.by_block {
        let mut site_by_idx: BTreeMap<usize, PlannedCopySite> =
            sites.into_iter().map(|s| (s.op_index, s)).collect();
        let ops = std::mem::take(&mut func.blocks[block_id].plain_ops);
        let mut rewritten = Vec::with_capacity(ops.len());
        for (op_index, mut op) in ops.into_iter().enumerate() {
            let Some(site) = site_by_idx.remove(&op_index) else {
                rewritten.push(op);
                continue;
            };
            let mut fields = Vec::with_capacity(site.field_sources.len());
            let mut prefix = Vec::with_capacity(site.field_sources.len() * 2);
            for (field, (ty, arg_src)) in site.field_sources.into_iter().enumerate() {
                let value = match arg_src {
                    Some(arg) => {
                        forwarded += 1;
                        arg
                    }
                    None => {
                        let read = func.push_value(ty, Carrier::Baseline, op.origin);
                        prefix.push(Op {
                            result: Some(read),
                            origin: op.origin,
                            kind: OpKind::Field {
                                base: site.source,
                                variant: None,
                                field: field as u32,
                            },
                        });
                        read
                    }
                };
                // Preserve the aggregate `Copy`'s per-field clone semantics. This is free for a
                // scalar and makes a fresh pointer/product value where the baseline requires one.
                let copied = func.push_value(ty, Carrier::Baseline, op.origin);
                prefix.push(Op {
                    result: Some(copied),
                    origin: op.origin,
                    kind: OpKind::Copy(value),
                });
                fields.push(copied);
            }
            rewritten.extend(prefix);
            op.kind = OpKind::Aggregate {
                ty: site.result_ty,
                variant: 0,
                active_field: None,
                fields,
            };
            rewritten.push(op);
        }
        func.blocks[block_id].plain_ops = rewritten;
    }
    forwarded
}

/// Expands copies fed directly by contracted calls. Returns the number of forwarded fields.
#[cfg(test)]
fn expand_copies(
    func: &mut Func,
    interns: &Interns,
    contracts: &BTreeMap<JsName, Contract>,
) -> u32 {
    match plan_copy_expansions(func, interns, contracts) {
        Decision::Skip(()) => 0,
        Decision::Rewrite(plan) => apply_copy_expansions(func, plan),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::CallerLocation;
    use crate::jir::repr::{CarrierPolicy, FuncBuilder, RTerm};
    use crate::jir::semantic::{AbiSignature, ConstTree, DefinitionId, ItemId, Signature};
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, TypeDescriptor, TypeKind,
    };
    use crate::jir::OriginId;

    const I32: TypeId = TypeId(1);
    const PAIR: TypeId = TypeId(2);
    const O: OriginId = OriginId(0);

    fn item(local_hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash,
            },
            instantiation: 0,
        }
    }

    fn interns() -> Interns {
        let mut interns = Interns::new();
        let scalar = JsFacts {
            shape: crate::jir::types::JsShape::Int(IntFacts {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            ..JsFacts::plain(I32)
        };
        interns.intern_type(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: scalar,
        });
        let fields: Vec<FieldDescriptor> = (0..2)
            .map(|index| FieldDescriptor {
                key: FieldKey::Index(index),
                ty: I32,
                offset: u64::from(index) * 4,
            })
            .collect();
        interns.intern_type(TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Tuple(vec![I32, I32]),
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: crate::jir::types::JsShape::PositionalFields(
                    mires_object::index_vec::IndexVec::from(fields),
                ),
                ..JsFacts::plain(PAIR)
            },
        });
        interns
    }

    fn signature(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                ..AbiSignature::default()
            },
            arguments,
            result,
        }
    }

    #[test]
    fn a_copied_call_result_exposes_a_forwarded_parameter() {
        let mut interns = interns();
        let callee_name = JsName::new("callee".to_owned());
        let link_name = interns.intern_str(callee_name.as_str());

        let mut callee = FuncBuilder::new(item(1), signature(vec![I32, I32], PAIR));
        let entry = FuncBuilder::ENTRY;
        let first = callee.param(I32, O);
        let _second = callee.param(I32, O);
        let seven = callee.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            I32,
            O,
        );
        let pair = callee.op(
            entry,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![first, seven],
            },
            PAIR,
            O,
        );
        callee.terminate(entry, RTerm::Return(Some(pair)));
        let callee = callee.finish();
        let contract = forwarded_fields(&callee, &interns.types).expect("forwarding contract");
        assert_eq!(contract.fields, vec![Some(0), None]);

        let mut caller = FuncBuilder::new(item(2), signature(vec![I32, I32], PAIR));
        let first_arg = caller.param(I32, O);
        let second_arg = caller.param(I32, O);
        let copy_block = caller.block();
        let called = caller.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(1),
                    link_name,
                },
                args: vec![first_arg, second_arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            PAIR,
            O,
        );
        caller.terminate(
            entry,
            RTerm::Goto(crate::jir::repr::BlockTarget::bare(copy_block)),
        );
        // The SSA builder may split the MIR copy into the call's unique successor, with producer
        // bookkeeping before it. Neither should hide the forwarding contract.
        let _gap = caller.op(
            copy_block,
            OpKind::Const(ConstTree::Scalar {
                bits: 9,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            I32,
            O,
        );
        let copied = caller.op(copy_block, OpKind::Copy(called), PAIR, O);
        caller.terminate(copy_block, RTerm::Return(Some(copied)));
        let mut caller = caller.finish();
        let contracts = BTreeMap::from([(callee_name, contract)]);

        assert_eq!(expand_copies(&mut caller, &interns, &contracts), 1);
        assert!(matches!(
            caller.blocks[copy_block]
                .plain_ops
                .last()
                .map(|op| &op.kind),
            Some(OpKind::Aggregate { fields, .. }) if fields.len() == 2
        ));
        assert!(caller.blocks[copy_block]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::Copy(value) if value == first_arg)));
        caller
            .verify_carriers(&interns.types, CarrierPolicy::BASELINE)
            .unwrap();
    }

    #[test]
    fn a_copy_after_mutation_does_not_forward_the_original_argument() {
        let mut interns = interns();
        let callee_name = JsName::new("callee".to_owned());
        let link_name = interns.intern_str(callee_name.as_str());

        let mut callee = FuncBuilder::new(item(1), signature(vec![I32, I32], PAIR));
        let entry = FuncBuilder::ENTRY;
        let first = callee.param(I32, O);
        let second = callee.param(I32, O);
        let pair = callee.op(
            entry,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![first, second],
            },
            PAIR,
            O,
        );
        callee.terminate(entry, RTerm::Return(Some(pair)));
        let contract =
            forwarded_fields(&callee.finish(), &interns.types).expect("forwarding contract");

        let mut caller = FuncBuilder::new(item(2), signature(vec![I32, I32], PAIR));
        let first_arg = caller.param(I32, O);
        let second_arg = caller.param(I32, O);
        let called = caller.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(1),
                    link_name,
                },
                args: vec![first_arg, second_arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            PAIR,
            O,
        );
        caller.effect(
            entry,
            OpKind::SetField {
                base: called,
                variant: None,
                field: 0,
                v: second_arg,
            },
            O,
        );
        let copied = caller.op(entry, OpKind::Copy(called), PAIR, O);
        caller.terminate(entry, RTerm::Return(Some(copied)));
        let mut caller = caller.finish();
        let original = caller.clone();
        let contracts = BTreeMap::from([(callee_name, contract)]);

        assert_eq!(expand_copies(&mut caller, &interns, &contracts), 0);
        assert_eq!(caller, original, "the delayed copy remains intact");
    }

    #[test]
    fn run_records_modified_caller_items() {
        let mut interns = interns();
        let callee_name = JsName::new("callee".to_owned());
        let caller_name = JsName::new("caller".to_owned());
        let link_name = interns.intern_str(callee_name.as_str());

        let mut callee = FuncBuilder::new(item(1), signature(vec![I32, I32], PAIR));
        let entry = FuncBuilder::ENTRY;
        let first = callee.param(I32, O);
        let second = callee.param(I32, O);
        let pair = callee.op(
            entry,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![first, second],
            },
            PAIR,
            O,
        );
        callee.terminate(entry, RTerm::Return(Some(pair)));

        let mut caller = FuncBuilder::new(item(2), signature(vec![I32, I32], PAIR));
        let first_arg = caller.param(I32, O);
        let second_arg = caller.param(I32, O);
        let called = caller.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(1),
                    link_name,
                },
                args: vec![first_arg, second_arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            PAIR,
            O,
        );
        let copied = caller.op(entry, OpKind::Copy(called), PAIR, O);
        caller.terminate(entry, RTerm::Return(Some(copied)));

        let mut funcs = BTreeMap::from([
            (
                callee_name.clone(),
                Ok(callee
                    .finish()
                    .into_verified::<crate::jir::repr::PreAbi>(&interns.types)
                    .expect("callee verifies")),
            ),
            (
                caller_name.clone(),
                Ok(caller
                    .finish()
                    .into_verified::<crate::jir::repr::PreAbi>(&interns.types)
                    .expect("caller verifies")),
            ),
        ]);
        let before_caller = funcs[&caller_name].as_ref().unwrap().as_func().clone();
        let callee_func = funcs[&callee_name].as_ref().unwrap().as_func().clone();
        let interns_map = BTreeMap::from([
            (callee_name.clone(), &interns),
            (caller_name.clone(), &interns),
        ]);

        let stats = run(&mut funcs, &interns_map);
        assert!(stats.items.contains(&caller_name));
        let after_caller = funcs[&caller_name].as_ref().unwrap().as_func().clone();

        let callees = BTreeMap::from([(link_name, &callee_func)]);
        let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
            Err(mires_interp::Trap::Hook("unexpected".to_owned()))
        };
        let hooks = mires_interp::Hooks::new(&hook);
        let cases: Vec<mires_interp::InputCase> = vec![
            Box::new(|_| {
                vec![
                    mires_interp::Value::from_int(11, mires_interp::IntWidth::W32, true),
                    mires_interp::Value::from_int(22, mires_interp::IntWidth::W32, true),
                ]
            }),
            Box::new(|_| {
                vec![
                    mires_interp::Value::from_int(
                        (-5_i32) as u32 as u128,
                        mires_interp::IntWidth::W32,
                        true,
                    ),
                    mires_interp::Value::from_int(0, mires_interp::IntWidth::W32, true),
                ]
            }),
        ];
        mires_interp::compare_funcs_resolved(
            &before_caller,
            &after_caller,
            &interns.types,
            &interns,
            &hooks,
            mires_interp::CalleeResolution::WithMaps {
                before: Some(&callees),
                after: Some(&callees),
                trace: mires_interp::ResolvedCallTrace::Keep,
            },
            &cases,
        )
        .expect("projection forwarding must preserve observable JIR-R semantics");
    }
}
