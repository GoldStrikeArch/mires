use super::*;
use crate::jir::repr::{BlockTarget, CallLikeThrowingOpKind, RCallee, SwitchCase, ThrowingOpKind};
use test_node::Node;

const RUNTIME: &str = include_str!("../../../../../runtime/shim.js");

fn call_throwing(interns: &mut Interns, name: &str, args: Vec<ValueId>) -> CallLikeThrowingOpKind {
    CallLikeThrowingOpKind::Call {
        callee: RCallee::Direct {
            item: item(2),
            link_name: interns.intern_str(name),
        },
        args,
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Ordinary,
    }
}

fn call(interns: &mut Interns, name: &str, args: Vec<ValueId>) -> OpKind {
    OpKind::from(ThrowingOpKind::from(call_throwing(interns, name, args)))
}

fn fixture(interns: &mut Interns) -> Func {
    let mut b = FuncBuilder::new(item(1), signature(vec![I32], I32));
    let x = b.param(I32, NO_ORIGIN);
    let entry = FuncBuilder::ENTRY;
    let first = b.block();
    let second = b.block();
    let cleanup = b.block();
    let cleaned = b.block();
    let outer = b.block();
    let state = b.cell(I32, false, NO_ORIGIN);
    let carry = b.block_param(first, I32, NO_ORIGIN);
    let phase = b.block_param(cleanup, I32, NO_ORIGIN);
    let zero = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let one = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let two = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    b.effect(entry, OpKind::CellAlloc(state), NO_ORIGIN);
    b.effect(
        entry,
        OpKind::CellStore {
            cell: state,
            v: zero,
        },
        NO_ORIGIN,
    );
    let before = b.op(entry, call(interns, "before", vec![x]), I32, NO_ORIGIN);
    let a = b.invoke_op(
        entry,
        call_throwing(interns, "$invoke0", vec![one, before]),
        I32,
        NO_ORIGIN,
        BlockTarget::new(first, vec![before]),
        BlockTarget::new(cleanup, vec![one]),
    );
    b.effect(first, OpKind::CellStore { cell: state, v: a }, NO_ORIGIN);
    let result = b.invoke_op(
        first,
        call_throwing(interns, "$invoke0", vec![two, carry]),
        I32,
        NO_ORIGIN,
        BlockTarget::bare(second),
        BlockTarget::new(cleanup, vec![two]),
    );
    b.terminate(second, RTerm::Return(Some(result)));
    let loaded = b.op(cleanup, OpKind::CellLoad(state), I32, NO_ORIGIN);
    b.invoke_effect(
        cleanup,
        ThrowingOpKind::from(call_throwing(interns, "$exception", vec![phase, loaded])),
        NO_ORIGIN,
        BlockTarget::bare(cleaned),
        BlockTarget::bare(outer),
    );
    b.terminate(cleaned, RTerm::Goto(BlockTarget::bare(outer)));
    b.effect(outer, call(interns, "$caught", vec![]), NO_ORIGIN);
    b.terminate(outer, RTerm::Throw(None));
    b.finish()
}

#[test]
fn invoke_result_and_rethrow_require_their_control_path() {
    let mut interns = world();
    let func = fixture(&mut interns);
    func.verify(&interns.types).unwrap();
    let result = func.blocks[RBlockId(0)]
        .invoke_op()
        .unwrap()
        .result
        .unwrap();
    let mut bad = func.clone();
    bad.blocks[RBlockId(3)].term = RTerm::Return(Some(result));
    assert!(bad
        .verify(&interns.types)
        .unwrap_err()
        .to_string()
        .contains("not dominated"));
    let mut bad = func.clone();
    bad.blocks[RBlockId(2)].term =
        RTerm::Goto(BlockTarget::new(RBlockId(1), vec![func.params()[0]]));
    assert!(bad
        .verify(&interns.types)
        .unwrap_err()
        .to_string()
        .contains("must be private"));
    let mut bad = func.clone();
    bad.blocks[RBlockId(2)].term = RTerm::Goto(BlockTarget::bare(RBlockId(5)));
    assert!(bad
        .verify(&interns.types)
        .unwrap_err()
        .to_string()
        .contains("no pending exception"));
    // Non-throwing ops inside `RTerm::Invoke` are unrepresentable at compile time via
    // `InvokeOp` / `ThrowingOpKind` (covered by `compile_fail` doctests in `mires-jir-ssa`).
    let mut bad = func.clone();
    if let RTerm::Invoke { normal, .. } = &mut bad.blocks[RBlockId(0)].term {
        normal.args[0] = result;
    }
    assert!(bad
        .verify(&interns.types)
        .unwrap_err()
        .to_string()
        .contains("not dominated"));
    let mut bad = func;
    if let RTerm::Invoke { unwind, .. } = &mut bad.blocks[RBlockId(0)].term {
        unwind.args.clear();
    }
    assert!(bad
        .verify(&interns.types)
        .unwrap_err()
        .to_string()
        .contains("arguments"));
}

#[test]
fn invoke_emission_preserves_order_state_and_exception_identity() {
    let mut interns = world();
    let func = fixture(&mut interns);
    func.verify(&interns.types).unwrap();
    let body = body_of(fn_body_kind(), func.sig.clone());
    let harness = r#"
const assert = require('node:assert/strict');
let trace, failAt, cleanupThrows, outerThrows, thrown, replacement;
let abort;
try { __rt.js_abort('panic'); } catch (error) { abort = error; }
const trap = __rt.abort_error(new Error('mires: entered unreachable code'));
const revoked = Proxy.revocable({}, {}); revoked.revoke();
const inputs = [undefined, null, false, 0, -0, NaN, 'error', Symbol('error'), {},
  new Error('rust abort: panic'), revoked.proxy, abort, trap];
function before(x) { trace.push('before'); if (failAt === 0) throw thrown; return x; }
function $invoke0(n, x) { trace.push(n); if (failAt === n) throw thrown; return x + n; }
function $exception(phase, state) {
  trace.push(['cleanup', phase, state]); if (cleanupThrows) throw replacement;
}
function $caught() { trace.push('outer'); if (outerThrows) throw replacement; }
let checks = 0;
for (thrown of inputs) for (replacement of [{}, abort]) {
  for (failAt of [-1, 0, 1, 2]) {
    for (cleanupThrows of [false, true]) for (outerThrows of [false, true]) {
      trace = [];
      let caught = false, value;
      try { value = entry(40); } catch (error) { caught = true; value = error; }
      assert.equal(caught, failAt !== -1);
      const aborts = thrown === abort || thrown === trap;
      const cleans = failAt > 0 && !aborts;
      const outer = cleans && !(cleanupThrows && replacement === abort);
      assert.ok(Object.is(value, failAt === -1 ? 42 :
        cleans && (cleanupThrows || outerThrows) ? replacement : thrown));
      const expected = ['before'];
      if (failAt !== 0) expected.push(1);
      if (failAt === -1 || failAt === 2) expected.push(2);
      if (cleans) expected.push(['cleanup', failAt, failAt === 1 ? 0 : 41]);
      if (outer) expected.push('outer');
      assert.deepEqual(trace, expected);
      checks++;
    }
  }
}
console.log(checks);
"#;
    check_emission(&interns, &body, &func, harness, 416, "invoke");
}

fn check_emission(
    interns: &Interns,
    body: &Body,
    func: &Func,
    harness: &str,
    cases: usize,
    label: &str,
) {
    use mires_jsast::{minify, optimizer, sroa};
    use mires_object::opts::{EcmaTarget, OptimizerMode};
    let summary = summary(&[]);
    let name = JsName::new("entry".to_owned());
    for dispatch in [false, true] {
        for mode in [OptimizerMode::Off, OptimizerMode::On] {
            for rename in [false, true] {
                for style in [jsast::Style::Readable, jsast::Style::compact()] {
                    let opts = mires_object::opts::Opts::default().with_optimizer(
                        if mode == OptimizerMode::On {
                            mires_object::opts::OptimizerConfig::on()
                        } else {
                            mires_object::opts::OptimizerConfig::default()
                        },
                    );
                    let mut optimized = func.clone();
                    crate::opt::optimize(
                        &mut optimized,
                        &interns.types,
                        interns,
                        &opts,
                        &mut crate::opt::OptStats::default(),
                    )
                    .unwrap();
                    optimized.verify(&interns.types).unwrap();
                    let func = &optimized;
                    let plan =
                        crate::lower::fuse::plan_raw(func, None, &interns.types, interns, &opts);
                    if mode != OptimizerMode::On {
                        assert!(plan
                            .inline
                            .iter()
                            .all(|value| func.blocks.iter().any(|block| {
                                block.all_ops().any(|op| {
                                    op.result == Some(*value)
                                        && matches!(
                                            op.kind,
                                            OpKind::BorrowView { .. } | OpKind::RawView { .. }
                                        )
                                })
                            })));
                    } else {
                        for &value in &plan.inline {
                            let (def_block, def_pos) = func
                                .blocks
                                .iter()
                                .enumerate()
                                .find_map(|(bi, block)| {
                                    block
                                        .all_ops()
                                        .position(|op| op.result == Some(value))
                                        .map(|oi| (bi, oi))
                                })
                                .expect("inlined value must be defined by an op in a single block");
                            for (bi, block) in func.blocks.iter().enumerate() {
                                if let crate::jir::repr::RTerm::Invoke { normal, unwind, .. } =
                                    &block.term
                                {
                                    assert!(
                                        !normal.args.contains(&value)
                                            && !unwind.args.contains(&value),
                                        "inlined value {value:?} must not be used on Invoke edge"
                                    );
                                }
                                for (oi, op) in block.all_ops().enumerate() {
                                    if !op.kind.uses().contains(&value) {
                                        continue;
                                    }
                                    assert_eq!(
                                        bi, def_block,
                                        "inlined value {value:?} in Invoke fn must stay block-local and not cross Invoke boundary"
                                    );
                                    if block.is_invoke_op(oi) {
                                        let is_throwing = matches!(
                                            op.kind,
                                            OpKind::Call { .. }
                                                | OpKind::Intrinsic { .. }
                                                | OpKind::Host { .. }
                                                | OpKind::Drop { .. }
                                                | OpKind::Assert { .. }
                                        );
                                        assert!(
                                            !is_throwing,
                                            "inlined value {value:?} must not be consumed by protected Invoke op"
                                        );
                                    }
                                    for between in
                                        &block.plain_ops[def_pos + 1..oi.min(block.plain_ops.len())]
                                    {
                                        assert!(
                                            !matches!(
                                                between.kind,
                                                OpKind::Call { .. }
                                                    | OpKind::Intrinsic { .. }
                                                    | OpKind::Host { .. }
                                                    | OpKind::Drop { .. }
                                                    | OpKind::Assert { .. }
                                            ),
                                            "inlined value {value:?} must not cross a throwing op"
                                        );
                                    }
                                }
                            }
                        }
                    }
                    if let Some(invoke) = &plan.invoke {
                        for name in invoke.all_names() {
                            assert!(!interns.strings.contains(name));
                        }
                    }
                    let structured = crate::lower::structure::structure_raw_with_dispatch(
                        func,
                        &plan,
                        &interns.types,
                        dispatch,
                    )
                    .unwrap();
                    let input = LowerInput {
                        name: &name,
                        summary: &summary,
                        body: crate::item::BodyRef::Decoded(body),
                        origins: None,
                        origin_object: None,
                        interns,
                        table: &interns.types,
                        opts: &opts,
                        plans: &crate::lower::DEFAULT_WHOLE_PROGRAM_PLANS,
                        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                        str_repr: crate::lower::StrWireRepr::Bytes,
                        ascii: None,
                    };
                    let lowered = function::lower_raw(
                        &input,
                        func,
                        &plan,
                        structured.region,
                        crate::lower::LoweringPhase::SizeProbe,
                    )
                    .unwrap();
                    let (decl, _) = optimizer::optimize_tracked(lowered.decl, mode);
                    let (mut decl, _) =
                        sroa::optimize_jir_for_speed_tracked(decl, mode, EcmaTarget::Es2018, false);
                    if rename {
                        minify::shorten_locals_for_measurement(&mut decl);
                    }
                    let source =
                        jsast::stmt_to_string_styled_for_target(&decl, style, EcmaTarget::Es2018);
                    if let Some(dir) = crate::env::read_test_var_os("MIRES_INVOKE_CAPTURE") {
                        let dir = std::path::PathBuf::from(dir);
                        std::fs::create_dir_all(&dir).unwrap();
                        let path =
                            dir.join(format!("{label}-{dispatch}-{mode:?}-{rename}-{style:?}.js"));
                        std::fs::write(path, format!("{RUNTIME}\n{source}\n{harness}")).unwrap();
                    }
                    let output =
                        test_node::run(Node::Stdin(&format!("{RUNTIME}\n{source}\n{harness}")))
                            .expect("Node is required");
                    assert!(output.status.success(), "dispatch={dispatch}, mode={mode:?}, rename={rename}, style={style:?}\n{source}\n{}", String::from_utf8_lossy(&output.stderr));
                    assert_eq!(
                        String::from_utf8_lossy(&output.stdout).trim(),
                        cases.to_string()
                    );
                }
            }
        }
    }
}

#[test]
fn protected_drop_runs_each_loop_iteration_and_rethrows_its_error() {
    let mut interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![], I32));
    let entry = FuncBuilder::ENTRY;
    let header = b.block();
    let normal = b.block();
    let done = b.block();
    let cleanup = b.block();
    let index = b.block_param(header, I32, NO_ORIGIN);
    let state = b.cell(I32, true, NO_ORIGIN);
    b.effect(entry, OpKind::CellAlloc(state), NO_ORIGIN);
    let mut constant = |bits| {
        b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            I32,
            NO_ORIGIN,
        )
    };
    let zero = constant(0);
    let one = constant(1);
    let three = constant(3);
    b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![zero])));
    let next = b.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: index,
            r: one,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b.effect(
        header,
        OpKind::CellStore {
            cell: state,
            v: next,
        },
        NO_ORIGIN,
    );
    b.invoke_effect(
        header,
        ThrowingOpKind::Drop {
            root: Root::Cell(state),
            path: vec![],
            glue: DropGlue::Direct(DirectItemRef {
                item: item(2),
                link_name: interns.intern_str("drop_value"),
            }),
        },
        NO_ORIGIN,
        BlockTarget::bare(normal),
        BlockTarget::bare(cleanup),
    );
    let more = b.op(
        normal,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: next,
            r: three,
            ty: I32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(
        normal,
        RTerm::Switch {
            scrut: more,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::new(1, BlockTarget::new(header, vec![next]))],
            default: BlockTarget::bare(done),
        },
    );
    b.terminate(done, RTerm::Return(Some(next)));
    b.effect(cleanup, call(&mut interns, "outer", vec![]), NO_ORIGIN);
    b.terminate(cleanup, RTerm::Throw(None));
    let func = b.finish();
    func.verify(&interns.types).unwrap();
    let body = body_of(fn_body_kind(), func.sig.clone());
    let harness = r#"
const assert = require('node:assert/strict');
let trace, failAt, thrown;
function drop_value(slot) {
  const n = slot.$b[slot.$o]; trace.push(n); if (n === failAt) throw thrown;
}
function outer() { trace.push('outer'); }
for (thrown of [undefined, Symbol('drop')]) for (failAt of [0, 1, 2, 3]) {
  trace = []; let caught = false, result;
  try { result = entry(); } catch (error) { result = error; caught = true; }
  assert.equal(caught, failAt !== 0);
  assert.ok(Object.is(result, failAt === 0 ? 3 : thrown));
  assert.deepEqual(trace, failAt === 0 ? [1, 2, 3] :
    Array.from({length: failAt}, (_, i) => i + 1).concat('outer'));
}
"#;
    for dispatch in [false, true] {
        let plan =
            crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &Opts::default());
        let structured = crate::lower::structure::structure_raw_with_dispatch(
            &func,
            &plan,
            &interns.types,
            dispatch,
        )
        .unwrap();
        let source = lower(
            &interns,
            "entry",
            &["drop_value", "outer"],
            &body,
            &func,
            &plan,
            structured.region,
        );
        let output = test_node::run(Node::Stdin(&format!("{RUNTIME}\n{source}\n{harness}")))
            .expect("Node is required");
        assert!(
            output.status.success(),
            "{source}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn exception_optimization_preserves_report_mode_and_interpretation_declines() {
    use mires_interp::{run_func, Event, Hooks, IntWidth, Trap, Value};
    use mires_object::opts::OptimizerMode;
    let mut interns = world();
    let func = fixture(&mut interns);

    // Normal execution path: both `$invoke0` calls succeed and the second's result is returned.
    let normal_hook = |callee: &mires_object::jir::semantic::DirectItemRef, args: Vec<Value>| {
        let name = interns
            .str(callee.link_name)
            .expect("test callee link_name must be interned");
        match name {
            "before" => Ok(Value::from_int(
                (args[0].as_int().unwrap() + 1) as u32 as u128,
                IntWidth::W32,
                true,
            )),
            "$invoke0" => Ok(Value::from_int(
                (args[0].as_int().unwrap() * 10 + args[1].as_int().unwrap()) as u32 as u128,
                IntWidth::W32,
                true,
            )),
            other => Err(Trap::Hook(format!("unexpected normal callee {other}"))),
        }
    };
    let normal_hooks = Hooks::new(&normal_hook);
    let normal_outcome = run_func(
        &func,
        &interns.types,
        &interns,
        vec![Value::from_int(40, IntWidth::W32, true)],
        &normal_hooks,
    );
    assert_eq!(
        normal_outcome.ret,
        Ok(Value::from_int(61, IntWidth::W32, true))
    );

    // Unwind execution path: second `$invoke0` unwinds, running `cleanup` (`$exception(2, 51)`)
    // and `outer` (`$caught()`) before `Throw(None)` rethrows `Trap::Unwind`.
    let unwind_hook = |callee: &mires_object::jir::semantic::DirectItemRef, args: Vec<Value>| {
        let name = interns
            .str(callee.link_name)
            .expect("test callee link_name must be interned");
        match name {
            "before" => Ok(Value::from_int(
                (args[0].as_int().unwrap() + 1) as u32 as u128,
                IntWidth::W32,
                true,
            )),
            "$invoke0" if args[0].as_int() == Some(1) => {
                Ok(Value::from_int(51, IntWidth::W32, true))
            }
            "$invoke0" => Err(Trap::Unwind),
            "$exception" => {
                assert_eq!(args[0].as_int(), Some(2));
                assert_eq!(args[1].as_int(), Some(51));
                Ok(Value::Unit)
            }
            "$caught" => Ok(Value::Unit),
            other => Err(Trap::Hook(format!("unexpected unwind callee {other}"))),
        }
    };
    let unwind_hooks = Hooks::new(&unwind_hook);
    let unwind_outcome = run_func(
        &func,
        &interns.types,
        &interns,
        vec![Value::from_int(40, IntWidth::W32, true)],
        &unwind_hooks,
    );
    assert_eq!(unwind_outcome.ret, Err(Trap::Unwind));
    let called: Vec<&str> = unwind_outcome
        .trace
        .iter()
        .filter_map(|ev| match ev {
            Event::Call { callee, .. } => interns.str(callee.link_name),
            _ => None,
        })
        .collect();
    assert_eq!(
        called,
        vec!["before", "$invoke0", "$invoke0", "$exception", "$caught"]
    );
    for optimizer in [OptimizerMode::Off, OptimizerMode::On] {
        let opts =
            mires_object::opts::Opts::default().with_optimizer(if optimizer == OptimizerMode::On {
                mires_object::opts::OptimizerConfig::on()
            } else {
                mires_object::opts::OptimizerConfig::default()
            });
        let mut candidate = func.clone();
        let result = crate::opt::optimize(
            &mut candidate,
            &interns.types,
            &interns,
            &opts,
            &mut crate::opt::OptStats::default(),
        );
        result.unwrap();
        candidate.verify(&interns.types).unwrap();
        if optimizer != OptimizerMode::On {
            assert_eq!(candidate, func);
        }
    }
}

/// Repeated calls replace a destination shared with the cleanup path. Its old value must
/// survive a failed call in SSA, in a borrowed cell, and through a projected reference.
fn semantic_fixture(interns: &mut Interns, shape: usize) -> Body {
    use mires_object::jir::semantic::{
        BasicBlock, BlockId, Call, Constant, Local, LocalId, LocalRole, Operand, OperandKind,
        Place, Projection, Rvalue, Statement, StatementKind, Terminator, Unwind,
    };
    let place = |local, ty| Place {
        local: LocalId(local),
        projection: vec![],
        ty,
    };
    let read = |place: Place| Operand {
        ty: place.ty,
        kind: OperandKind::Copy(place),
    };
    let scalar = |bits| Operand {
        ty: I32,
        kind: OperandKind::Constant(Constant::Scalar {
            bits,
            width: mires_object::jir::types::IntWidth::W32,
        }),
    };
    let assign = |destination, value| Statement {
        kind: StatementKind::Assign { destination, value },
    };
    let dest = if shape == 2 {
        Place {
            local: LocalId(2),
            projection: vec![Projection::Deref],
            ty: I32,
        }
    } else if shape == 4 {
        Place {
            local: LocalId(3),
            projection: vec![Projection::Field {
                field: mires_object::jir::types::FieldIdx(0),
                ty: I32,
            }],
            ty: I32,
        }
    } else {
        place(3, I32)
    };
    let mut initial = vec![
        assign(dest.clone(), Rvalue::Use(scalar(7))),
        assign(place(4, I32), Rvalue::Use(scalar(0))),
    ];
    if shape == 4 {
        initial[0] = assign(
            place(3, POINT),
            Rvalue::Aggregate {
                result: POINT,
                kind: mires_object::jir::semantic::AggregateKind::Adt {
                    definition: def(11),
                    variant: mires_object::jir::types::VariantIdx(0),
                    active_field: None,
                },
                operands: vec![scalar(7), scalar(99)],
            },
        );
    }
    if shape == 1 {
        initial.push(assign(
            place(6, REF_I32),
            Rvalue::Reference {
                kind: mires_object::jir::semantic::BorrowKind::Shared,
                place: dest.clone(),
            },
        ));
    }
    let mut call = |name: &str, args, destination, target, unwind| {
        Terminator::Call(Call {
            callee: Callee::Direct(DirectItemRef {
                item: item(2),
                link_name: interns.intern_str(name),
            }),
            semantic: CallSemantic::Ordinary,
            arguments: args,
            destination,
            target,
            unwind,
            track_caller: CallerLocation::None,
        })
    };
    let step = call(
        "step",
        vec![read(place(4, I32)), read(dest.clone())],
        dest.clone(),
        Some(BlockId(1)),
        Unwind::Cleanup(BlockId(4)),
    );
    let cleanup = call(
        "cleanup",
        vec![read(place(4, I32)), read(dest.clone())],
        place(7, UNIT),
        Some(BlockId(5)),
        Unwind::Cleanup(BlockId(6)),
    );
    let outer = call(
        "outer",
        vec![],
        place(7, UNIT),
        Some(BlockId(7)),
        Unwind::Continue,
    );
    let cleanup = if shape == 3 {
        Terminator::Drop {
            place: dest.clone(),
            target: BlockId(5),
            unwind: Unwind::Cleanup(BlockId(6)),
            replace: false,
            async_drop: None,
            glue: DropGlue::Direct(DirectItemRef {
                item: item(2),
                link_name: interns.intern_str("drop_value"),
            }),
        }
    } else {
        cleanup
    };
    let data = vec![
        (
            initial,
            Terminator::Switch {
                discriminant: read(place(1, BOOL)),
                targets: vec![(0, BlockId(1))],
                otherwise: BlockId(3),
            },
        ),
        (
            vec![assign(
                place(5, BOOL),
                Rvalue::Binary {
                    op: BinaryOp::Lt,
                    left: read(place(4, I32)),
                    right: scalar(3),
                },
            )],
            Terminator::Switch {
                discriminant: read(place(5, BOOL)),
                targets: vec![(0, BlockId(3))],
                otherwise: BlockId(2),
            },
        ),
        (
            vec![assign(
                place(4, I32),
                Rvalue::Binary {
                    op: BinaryOp::Add,
                    left: read(place(4, I32)),
                    right: scalar(1),
                },
            )],
            step,
        ),
        (
            vec![assign(place(0, I32), Rvalue::Use(read(dest)))],
            Terminator::Return,
        ),
        (vec![], cleanup),
        (vec![], Terminator::Goto(BlockId(6))),
        (vec![], outer),
        (vec![], Terminator::UnwindResume),
    ];
    Body::Function(FnBody {
        item: item(1),
        locals: IndexVec::from(
            [
                I32,
                BOOL,
                REF_I32,
                if shape == 4 { POINT } else { I32 },
                I32,
                BOOL,
                REF_I32,
                UNIT,
            ]
            .into_iter()
            .enumerate()
            .map(|(index, ty)| Local {
                ty,
                role: match index {
                    0 => LocalRole::Return,
                    1 | 2 => LocalRole::Argument,
                    _ => LocalRole::Temporary,
                },
            })
            .collect::<Vec<_>>(),
        ),
        blocks: IndexVec::from(
            data.into_iter()
                .enumerate()
                .map(|(index, (statements, terminator))| BasicBlock {
                    cleanup: index >= 4,
                    statements,
                    terminator,
                })
                .collect::<Vec<_>>(),
        ),
        semantic: BodySemantic::Ordinary,
        signature: signature(vec![BOOL, REF_I32], I32),
    })
}

#[test]
fn semantic_cleanup_preserves_destination_state_across_loop_and_shared_targets() {
    let harness = r#"
const assert = require('node:assert/strict');
let abort; try { __rt.js_abort('abort'); } catch (error) { abort = error; }
const revoked = Proxy.revocable({}, {}); revoked.revoke();
const errors = [undefined, null, false, 0, -0, NaN, 'error', Symbol('error'), {},
  new Error('rust abort: abort'), revoked.proxy, abort];
let trace, thrown, failAt, cleanupThrows, outerThrows, replacement;
function step(index, value) {
  trace.push(['step', index, value]); if (index === failAt) throw thrown; return value + index;
}
function cleanup(index, value) { trace.push(['cleanup', index, value]); if (cleanupThrows) throw replacement; }
function drop_value(slot) { cleanup(failAt, slot.$b[slot.$o]); }
function outer() { trace.push('outer'); if (outerThrows) throw replacement; }
let checks = 0;
for (const skip of [false, true]) for (thrown of errors) for (replacement of [{}, abort]) {
  for (failAt of [0, 1, 2, 3]) for (cleanupThrows of [false, true]) for (outerThrows of [false, true]) {
    trace = []; let value, caught = false;
    try { value = entry(skip, {$b: [7], $o: 0}); } catch (error) { value = error; caught = true; }
    const fails = !skip && failAt !== 0;
    assert.equal(caught, fails);
    assert.ok(Object.is(value, !fails ? skip ? 7 : 13 : thrown === abort ? abort :
      cleanupThrows || outerThrows ? replacement : thrown));
    const expected = []; let old = 7;
    if (!skip) for (let n = 1; n <= (fails ? failAt : 3); n++) {
      expected.push(['step', n, old]); if (!fails || n !== failAt) old += n;
    }
    if (fails && thrown !== abort) {
      expected.push(['cleanup', failAt, old]);
      if (!(cleanupThrows && replacement === abort)) expected.push('outer');
    }
    assert.deepEqual(trace, expected); checks++;
  }
}
console.log(checks);
"#;
    for shape in 0..5 {
        let mut interns = world();
        let body = semantic_fixture(&mut interns, shape);
        body.verify(&interns.types, &interns).unwrap();
        let func = crate::lower::ssa::build(&body, None, &interns.types, &interns).unwrap();
        func.verify(&interns.types).unwrap();
        assert_eq!(func.blocks.len(), body.function_blocks().len() + 2);
        assert!(matches!(
            func.blocks[RBlockId(2)].term,
            RTerm::Invoke { .. }
        ));
        assert!(matches!(
            func.blocks[RBlockId(4)].term,
            RTerm::Invoke { .. }
        ));
        let RTerm::Invoke { normal, .. } = &func.blocks[RBlockId(2)].term else {
            unreachable!()
        };
        assert_ne!(normal.block, RBlockId(1));
        assert!(matches!(
            func.blocks[normal.block].term,
            RTerm::Goto(ref t) if t.block == RBlockId(1)
        ));
        check_emission(
            &interns,
            &body,
            &func,
            harness,
            768,
            &format!("semantic-{shape}"),
        );
    }
}

#[test]
fn semantic_cleanup_obeys_initialization_flags_and_zero_sized_call_results() {
    use mires_object::jir::semantic::{
        BasicBlock, BlockId, Constant, LocalId, Operand, OperandKind, Place, Rvalue, Statement,
        StatementKind, Terminator, Unwind,
    };
    let mut interns = world();
    let mut body = semantic_fixture(&mut interns, 3);
    let place = |local, ty| Place {
        local: LocalId(local),
        projection: vec![],
        ty,
    };
    let set = |local, ty, bits, bytes| Statement {
        kind: StatementKind::Assign {
            destination: place(local, ty),
            value: Rvalue::Use(Operand {
                ty,
                kind: OperandKind::Constant(Constant::Scalar {
                    bits,
                    width: match bytes {
                        1 => mires_object::jir::types::IntWidth::W8,
                        2 => mires_object::jir::types::IntWidth::W16,
                        4 => mires_object::jir::types::IntWidth::W32,
                        8 => mires_object::jir::types::IntWidth::W64,
                        16 => mires_object::jir::types::IntWidth::W128,
                        other => panic!("unexpected scalar byte width {other}"),
                    },
                }),
            }),
        },
    };
    let Terminator::Call(mut make) = body.function_blocks()[2].terminator.clone() else {
        unreachable!()
    };
    make.callee = Callee::Direct(DirectItemRef {
        item: item(2),
        link_name: interns.intern_str("make"),
    });
    make.arguments.clear();
    make.target = Some(BlockId(1));
    make.unwind = Unwind::Cleanup(BlockId(3));
    let Terminator::Call(mut step) = body.function_blocks()[2].terminator.clone() else {
        unreachable!()
    };
    step.arguments.clear();
    step.destination = place(7, UNIT);
    step.target = Some(BlockId(2));
    step.unwind = Unwind::Cleanup(BlockId(3));
    let drop = |target| Terminator::Drop {
        place: place(3, I32),
        target: BlockId(target),
        unwind: Unwind::Continue,
        replace: false,
        async_drop: None,
        glue: DropGlue::Direct(DirectItemRef {
            item: item(2),
            link_name: match &body.function_blocks()[4].terminator {
                Terminator::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => target.link_name,
                _ => unreachable!(),
            },
        }),
    };
    let data = vec![
        (
            vec![set(0, I32, 0, 4), set(5, BOOL, 0, 1)],
            Terminator::Call(make),
        ),
        (vec![set(5, BOOL, 1, 1)], Terminator::Call(step)),
        (vec![], drop(6)),
        (
            vec![],
            Terminator::Switch {
                discriminant: Operand {
                    ty: BOOL,
                    kind: OperandKind::Copy(place(5, BOOL)),
                },
                targets: vec![(0, BlockId(5))],
                otherwise: BlockId(4),
            },
        ),
        (vec![], drop(5)),
        (vec![], Terminator::UnwindResume),
        (vec![], Terminator::Return),
    ];
    *body.function_blocks_mut().unwrap() = IndexVec::from(
        data.into_iter()
            .enumerate()
            .map(|(index, (statements, terminator))| BasicBlock {
                cleanup: (3..6).contains(&index),
                statements,
                terminator,
            })
            .collect::<Vec<_>>(),
    );
    body.verify(&interns.types, &interns).unwrap();
    let func = crate::lower::ssa::build(&body, None, &interns.types, &interns).unwrap();
    let harness = r#"
const assert = require('node:assert/strict');
let abort; try { __rt.js_abort('abort'); } catch (e) { abort = e; }
let trace, failAt, thrown, replacement, dropThrows;
function make() { trace.push('make'); if (failAt === 1) throw thrown; return 41; }
function step() { trace.push('step'); if (failAt === 2) throw thrown; }
function drop_value(slot) { assert.equal(slot.$b[slot.$o], 41); trace.push('drop'); if (dropThrows) throw replacement; }
let checks = 0;
for (thrown of [undefined, null, {}, Symbol('error'), new Error('error'), abort]) {
  for (replacement of [{}, abort]) for (failAt of [0, 1, 2]) for (dropThrows of [false, true]) {
    trace = []; let caught = false, value;
    try { value = entry(false, {$b: [0], $o: 0}); } catch (error) { caught = true; value = error; }
    const drops = failAt !== 1 && !(failAt === 2 && thrown === abort);
    assert.equal(caught, failAt !== 0 || dropThrows);
    assert.ok(Object.is(value, drops && dropThrows ? replacement : failAt === 0 ? 0 : thrown));
    assert.deepEqual(trace, failAt === 1 ? ['make'] : drops ? ['make', 'step', 'drop'] : ['make', 'step']);
    checks++;
  }
}
console.log(checks);
"#;
    check_emission(&interns, &body, &func, harness, 72, "initialization");
}

#[test]
fn semantic_zero_sized_destination_keeps_its_synthetic_place() {
    use mires_object::jir::semantic::{
        BasicBlock, BlockId, Constant, Local, LocalId, LocalRole, Operand, OperandKind, Place,
        Projection, Terminator, Unwind,
    };
    use mires_object::jir::semantic::{Rvalue, Statement, StatementKind};
    let mut interns = world();
    let mut point = interns.types.get(POINT).unwrap().clone();
    let TypeKind::Adt {
        kind: mires_object::jir::types::AdtKind::Struct { fields, .. },
        ..
    } = &mut point.kind
    else {
        unreachable!()
    };
    fields[mires_object::jir::types::FieldIdx(0)].ty = UNIT;
    point.layout =
        mires_object::jir::types::LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
    interns.types.replace(point);
    let mut body = semantic_fixture(&mut interns, 0);
    let Terminator::Call(mut step) = body.function_blocks()[2].terminator.clone() else {
        unreachable!()
    };
    step.arguments.clear();
    step.target = Some(BlockId(1));
    step.unwind = Unwind::Cleanup(BlockId(2));
    step.destination = Place {
        local: LocalId(1),
        projection: vec![
            Projection::Deref,
            Projection::Field {
                field: mires_object::jir::types::FieldIdx(0),
                ty: UNIT,
            },
        ],
        ty: UNIT,
    };
    let zero_destination = step.destination.clone();
    step.destination = Place {
        local: LocalId(3),
        projection: vec![],
        ty: I32,
    };
    let mut cleanup = step.clone();
    cleanup.callee = Callee::Direct(DirectItemRef {
        item: item(2),
        link_name: interns.intern_str("cleanup"),
    });
    cleanup.target = Some(BlockId(3));
    cleanup.unwind = Unwind::Continue;
    cleanup.destination = Place {
        local: LocalId(2),
        projection: vec![],
        ty: UNIT,
    };
    let fn_body = body.as_fn_mut().unwrap();
    fn_body.signature = signature(vec![REF_POINT], UNIT);
    fn_body.locals = IndexVec::from(
        [UNIT, REF_POINT, UNIT, I32]
            .into_iter()
            .enumerate()
            .map(|(index, ty)| Local {
                ty,
                role: match index {
                    0 => LocalRole::Return,
                    1 => LocalRole::Argument,
                    _ => LocalRole::Temporary,
                },
            })
            .collect::<Vec<_>>(),
    );
    fn_body.blocks = IndexVec::from(
        [
            Terminator::Call(step),
            Terminator::Return,
            Terminator::Call(cleanup),
            Terminator::UnwindResume,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, terminator)| BasicBlock {
            cleanup: index >= 2,
            statements: vec![],
            terminator,
        })
        .collect::<Vec<_>>(),
    );
    fn_body.blocks[BlockId(1)].statements.push(Statement {
        kind: StatementKind::Assign {
            destination: zero_destination,
            value: Rvalue::Use(Operand {
                ty: UNIT,
                kind: OperandKind::Constant(Constant::ZeroSized),
            }),
        },
    });
    body.verify(&interns.types, &interns).unwrap();
    let func = crate::lower::ssa::build(&body, None, &interns.types, &interns).unwrap();
    assert!(func
        .blocks
        .iter()
        .flat_map(|block| block.all_ops())
        .any(|op| matches!(op.kind, OpKind::BorrowView { .. })
            && op.result.is_some_and(|value| func.ty(value) == Some(UNIT))));
    let harness = r#"
const assert = require('node:assert/strict');
let trace, fail, thrown;
function step() { trace.push('step'); if (fail) throw thrown; return 41; }
function cleanup() { trace.push('cleanup'); }
let checks = 0;
for (thrown of [undefined, null, {}, Symbol('error'), new Error('error'), false]) for (fail of [false, true]) {
  trace = []; let value, caught = false;
  const point = {x: undefined, y: 41};
  try { value = entry(point); } catch (error) { value = error; caught = true; }
  assert.equal(caught, fail); assert.ok(Object.is(value, fail ? thrown : undefined));
  assert.deepEqual(trace, fail ? ['step', 'cleanup'] : ['step']);
  assert.deepEqual(point, {x: undefined, y: 41}); checks++;
}
console.log(checks);
"#;
    check_emission(&interns, &body, &func, harness, 12, "zero-sized-place");
}

#[test]
fn semantic_diverging_call_rethrows_or_aborts_after_an_unexpected_return() {
    use mires_object::jir::semantic::{BlockId, Terminator};
    let mut interns = world();
    let mut body = semantic_fixture(&mut interns, 0);
    let Terminator::Call(call) = &mut body.function_blocks_mut().unwrap()[BlockId(2)].terminator
    else {
        unreachable!()
    };
    call.target = None;
    body.verify(&interns.types, &interns).unwrap();
    let func = crate::lower::ssa::build(&body, None, &interns.types, &interns).unwrap();
    let harness = r#"
const assert = require('node:assert/strict');
let abort; try { __rt.js_abort('abort'); } catch (e) { abort = e; }
let trace, fail, thrown;
function step(index, value) { trace.push(['step', index, value]); if (fail) throw thrown; return 42; }
function cleanup(index, value) { trace.push(['cleanup', index, value]); }
function outer() { trace.push('outer'); }
let checks = 0;
for (thrown of [undefined, null, {}, Symbol('error'), new Error('error'), abort]) for (fail of [false, true]) {
  trace = []; let value, caught = false;
  try { entry(false, {$b: [7], $o: 0}); } catch (error) { value = error; caught = true; }
  assert.equal(caught, true);
  if (fail) assert.ok(Object.is(value, thrown));
  else { assert.equal(value.message, 'mires: entered unreachable code'); assert.equal(__rt.is_abort(value), true); }
  assert.deepEqual(trace, fail && thrown !== abort ? [['step', 1, 7], ['cleanup', 1, 7], 'outer'] : [['step', 1, 7]]);
  checks++;
}
console.log(checks);
"#;
    check_emission(&interns, &body, &func, harness, 12, "diverging");
}

#[test]
fn synthetic_success_writes_retain_the_call_origin_and_in_cleanup_termination_declines() {
    use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
    use mires_object::jir::semantic::{BlockId, TerminateReason, Terminator};
    let mut interns = world();
    let mut body = semantic_fixture(&mut interns, 1);
    let origins = OriginTable {
        origins: body
            .function_blocks()
            .iter()
            .map(|_| Origin {
                kind: OriginKind::Terminator,
                source: None,
                local_name: None,
                inline_stack: vec![],
            })
            .collect(),
        statements: vec![
            OriginId(0);
            body.function_blocks()
                .iter()
                .map(|block| block.statements.len())
                .sum()
        ],
        terminators: (0..body.function_blocks().len())
            .map(|index| OriginId(index as u32))
            .collect(),
        locals: IndexVec::from(vec![OriginId(0); body.function_locals().len()]),
        item_path: interns.intern_str("entry"),
        root: None,
    };
    let func = crate::lower::ssa::build(&body, Some(&origins), &interns.types, &interns).unwrap();
    let RTerm::Invoke { normal, .. } = func.blocks[RBlockId(2)].term.clone() else {
        unreachable!()
    };
    let operations = &func.blocks[normal.block].plain_ops;
    assert!(operations
        .iter()
        .any(|op| matches!(op.kind, OpKind::CellStore { .. })));
    assert!(operations.iter().all(|op| op.origin == OriginId(2)));
    let resumed = crate::lower::ssa::build(&body, None, &interns.types, &interns).unwrap();
    // A terminate inside cleanup still declines: it needs an abort boundary of its own.
    body.function_blocks_mut().unwrap()[BlockId(7)].terminator =
        Terminator::UnwindTerminate(TerminateReason::InCleanup);
    assert!(
        crate::lower::ssa::build(&body, None, &interns.types, &interns)
            .unwrap_err()
            .to_string()
            .contains("separate abort boundary")
    );
    // The `Abi` reason ends the cleanup path of an `extern "C" fn` under `-Cpanic=unwind`. What
    // reaches it is a host exception (a Rust panic is an abort every handler rethrows), and it
    // leaves with its identity once the drops ran: the same lowering as `UnwindResume`.
    body.function_blocks_mut().unwrap()[BlockId(7)].terminator =
        Terminator::UnwindTerminate(TerminateReason::Abi);
    body.verify(&interns.types, &interns).unwrap();
    let terminated = crate::lower::ssa::build(&body, None, &interns.types, &interns).unwrap();
    terminated.verify(&interns.types).unwrap();
    assert_eq!(terminated, resumed);
    let harness = r#"
const assert = require('node:assert/strict');
let abort; try { __rt.js_abort('abort'); } catch (error) { abort = error; }
let trace, thrown, failAt;
function step(index, value) {
  trace.push(['step', index, value]); if (index === failAt) throw thrown; return value + index;
}
function cleanup(index, value) { trace.push(['cleanup', index, value]); }
function outer() { trace.push('outer'); }
let checks = 0;
for (thrown of [undefined, null, {}, Symbol('error'), new Error('error'), abort]) for (failAt of [0, 1, 2, 3]) {
  trace = []; let value, caught = false;
  try { value = entry(false, {$b: [7], $o: 0}); } catch (error) { value = error; caught = true; }
  const fails = failAt !== 0;
  assert.equal(caught, fails);
  assert.ok(Object.is(value, fails ? thrown : 13));
  const expected = []; let old = 7;
  for (let n = 1; n <= (fails ? failAt : 3); n++) {
    expected.push(['step', n, old]); if (!fails || n !== failAt) old += n;
  }
  if (fails && thrown !== abort) expected.push(['cleanup', failAt, old], 'outer');
  assert.deepEqual(trace, expected); checks++;
}
console.log(checks);
"#;
    check_emission(&interns, &body, &terminated, harness, 24, "terminate-abi");
}

#[test]
fn goto_chain_in_invoke_function_never_fuses_across_blocks() {
    use mires_object::jir::semantic::BinaryOp;
    let mut interns = world();
    let mut b = FuncBuilder::new(item(1), signature(vec![I32], I32));
    let x = b.param(I32, NO_ORIGIN);
    let entry = FuncBuilder::ENTRY;
    let mid = b.block();
    let after = b.block();
    let cleanup = b.block();

    let one = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    let two = b.op(
        mid,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        I32,
        NO_ORIGIN,
    );
    // Defined in `entry`, used in `mid` across an unconditional `Goto`: scoped fusion in
    // `Invoke` functions must NOT fuse `added` across blocks.
    let added = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: one,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b.terminate(entry, RTerm::Goto(BlockTarget::bare(mid)));

    let arg = b.op(
        mid,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: added,
            r: two,
            ty: I32,
        },
        I32,
        NO_ORIGIN,
    );
    let call_res = b.invoke_op(
        mid,
        call_throwing(&mut interns, "step", vec![arg]),
        I32,
        NO_ORIGIN,
        BlockTarget::bare(after),
        BlockTarget::bare(cleanup),
    );
    b.terminate(after, RTerm::Return(Some(call_res)));
    b.effect(cleanup, call(&mut interns, "cleanup", vec![x]), NO_ORIGIN);
    b.terminate(cleanup, RTerm::Throw(None));

    let func = b.finish();
    func.verify(&interns.types).unwrap();
    let body = body_of(fn_body_kind(), func.sig.clone());
    let harness = r#"
const assert = require('node:assert/strict');
let trace, shouldThrow, thrown;
function step(v) { trace.push(['step', v]); if (shouldThrow) throw thrown; return v + 10; }
function cleanup(v) { trace.push(['cleanup', v]); }
let checks = 0;
for (shouldThrow of [false, true]) {
  thrown = new Error('boom');
  trace = [];
  let value, caught = false;
  try { value = entry(5); } catch (e) { value = e; caught = true; }
  assert.equal(caught, shouldThrow);
  if (shouldThrow) {
    assert.equal(value, thrown);
    assert.deepEqual(trace, [['step', 8], ['cleanup', 5]]);
  } else {
    assert.equal(value, 18);
    assert.deepEqual(trace, [['step', 8]]);
  }
  checks++;
}
console.log(checks);
"#;
    check_emission(&interns, &body, &func, harness, 2, "goto-chain");
}
