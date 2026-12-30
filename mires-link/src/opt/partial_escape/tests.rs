//! The property the pass owes: it changes what a function *is*, never what it computes.
//!
//! Every function of the fixture corpus (`build/**/*.o`, and the sysroots' `libcore` too under
//! `MIRES_SSA_FIXTURES=core`) is built to JIR-R, run on generated arguments by the JIR-R
//! interpreter, rewritten, verified, and run again — and the two runs have to agree on the result
//! *and* the call/drop trace. A construct the interpreter does not model traps the same way on
//! both sides, so it is skipped rather than counted.
//!
//! The corpus is whatever `build/` holds, so on a checkout that has not run the suites the test
//! reports that it found nothing and passes — unless `MIRES_SSA_FIXTURES_REQUIRED=1` says the
//! corpus must be there.

#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block JIR fixtures inline"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mires_interp::Value;
use mires_object::object;

use crate::jir::interns::StrId;
use crate::jir::repr::Func;
use crate::jir::semantic::TypeId;
use crate::jir::types::TypeTable;
use crate::lower::ssa;

/// How many argument vectors and how many interpreter steps one function gets. Lower than the
/// SSA harness's on purpose: this runs the interpreter twice per vector.
const SETS: usize = 8;
const STEPS: u64 = 5_000;

#[derive(Default)]
struct Counts {
    functions: usize,
    rewritten: usize,
    agreed: usize,
    skipped: usize,
    mismatches: Vec<String>,
    verify_failures: Vec<String>,
}

#[test]
fn pea_preserves_fixture_semantics() {
    // A deep body recurses through its merge points on the way up.
    std::thread::Builder::new()
        .stack_size(512 << 20)
        .spawn(run_corpus)
        .expect("spawn")
        .join()
        .expect("fixture thread");
}

fn run_corpus() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../build");
    let mut counts = Counts::default();
    let core = crate::env::read_test_var("MIRES_SSA_FIXTURES").is_some_and(|value| value == "core");
    let mut paths = Vec::new();
    walk(&root, &mut paths, core);
    let mut seen: BTreeMap<u128, ()> = BTreeMap::new();
    for path in &paths {
        for (label, bytes) in members(path) {
            check_object(&label, &bytes, &mut counts, &mut seen);
        }
    }
    eprintln!(
        "pea property: {} functions, {} rewritten, {} argument sets agreed, {} skipped, \
         {} verify failures, {} mismatches",
        counts.functions,
        counts.rewritten,
        counts.agreed,
        counts.skipped,
        counts.verify_failures.len(),
        counts.mismatches.len(),
    );
    for failure in counts.verify_failures.iter().take(10) {
        eprintln!("  VERIFY   {failure}");
    }
    for mismatch in counts.mismatches.iter().take(10) {
        eprintln!("  MISMATCH {mismatch}");
    }
    ssa::check::require_fixtures(counts.functions, "pea property");
    assert!(
        counts.verify_failures.is_empty(),
        "{} rewritten functions failed Func::verify",
        counts.verify_failures.len()
    );
    assert!(
        counts.mismatches.is_empty(),
        "{} functions changed meaning",
        counts.mismatches.len()
    );
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>, core: bool) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
        if path.is_dir() {
            if matches!(
                name.as_deref(),
                Some("hostmacro-discover" | "sysroot-cache" | "target")
            ) || (name.as_deref() == Some("sysroots") && !core)
            {
                continue;
            }
            walk(&path, out, core);
        } else if path.extension().is_some_and(|ext| ext == "o")
            || (core
                && name
                    .as_deref()
                    .is_some_and(|n| n.starts_with("libcore-") && n.ends_with(".rlib")))
        {
            out.push(path);
        }
    }
}

fn members(path: &Path) -> Vec<(String, Vec<u8>)> {
    let Ok(bytes) = std::fs::read(path) else {
        return Vec::new();
    };
    if !bytes.starts_with(b"!<arch>\n") {
        return vec![(path.display().to_string(), bytes)];
    }
    let Ok(archive) = ::object::read::archive::ArchiveFile::parse(&*bytes) else {
        return Vec::new();
    };
    archive
        .members()
        .flatten()
        .filter_map(|member| {
            let data = member.data(&*bytes).ok()?;
            Some((
                format!(
                    "{}({})",
                    path.display(),
                    String::from_utf8_lossy(member.name())
                ),
                data.to_vec(),
            ))
        })
        .collect()
}

fn check_object(label: &str, bytes: &[u8], counts: &mut Counts, seen: &mut BTreeMap<u128, ()>) {
    if !object::is_object(bytes) {
        return;
    }
    let Ok(Some(object)) = object::read(bytes) else {
        return;
    };
    let interns = object.interns().expect("object interns should decode");
    let table = &interns.types;
    let mut decoded = Vec::new();
    let mut results: BTreeMap<StrId, TypeId> = BTreeMap::new();
    for record in &object.records {
        let item = &record.summary;
        let Ok(Some((body, origins))) = object.decode_verified(item) else {
            continue;
        };
        let Some(fn_body) = body.as_fn() else {
            continue;
        };
        if let Some(id) = interns.str_id(item.key.link_name.as_str()) {
            results.insert(id, fn_body.signature.result);
        }
        decoded.push((item.key.link_name.clone(), body, origins));
    }
    for (name, body, origins) in decoded {
        let key = crate::jir::summary::semantic_hash(&body, interns);
        let key = u128::from(key.lo) ^ (u128::from(key.hi) << 64);
        if seen.insert(key, ()).is_some() {
            continue;
        }
        let Ok(before) = ssa::build(&body, Some(&origins), table, interns) else {
            continue;
        };
        counts.functions += 1;
        let mut after = before.as_func().clone();
        let stats = super::run(&mut after, table);
        if stats.scalarized == 0 {
            continue;
        }
        counts.rewritten += 1;
        if let Err(error) = after.verify(table) {
            counts
                .verify_failures
                .push(format!("{label} {name}: {error}"));
            continue;
        }
        let Some(sets) = ssa::check::argument_sets(
            &before
                .params()
                .iter()
                .map(|param| before.values[*param].ty)
                .collect::<Vec<_>>(),
            table,
        ) else {
            continue;
        };
        for set in sets.iter().take(SETS) {
            match compare(&before, &after, table, interns, &results, set) {
                Verdict::Agree => counts.agreed += 1,
                Verdict::Skipped => counts.skipped += 1,
                Verdict::Mismatch(why) => {
                    counts.mismatches.push(format!("{label} {name}: {why}"));
                }
            }
        }
    }
}

enum Verdict {
    Agree,
    Skipped,
    Mismatch(String),
}

/// Runs the JIR-R interpreter over both functions on one argument vector.
fn compare(
    before: &Func,
    after: &Func,
    table: &TypeTable,
    interns: &crate::jir::interns::Interns,
    results: &BTreeMap<StrId, TypeId>,
    set: &[(Value, Option<Value>)],
) -> Verdict {
    match ssa::check::compare_funcs(before, after, table, interns, results, set, STEPS) {
        ssa::check::Verdict::Agree => Verdict::Agree,
        ssa::check::Verdict::Skipped(_) => Verdict::Skipped,
        ssa::check::Verdict::Mismatch(why) => Verdict::Mismatch(why),
    }
}

mod cell_demotion_tests {
    use crate::jir::interns::Interns;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{
        BlockTarget, CallLikeThrowingOpKind, CellId, FuncBuilder, OpKind, Proj, RCallee, RTerm,
        Root, SwitchCase,
    };
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, ConstTree, DefinitionId, ItemId, Signature, TypeId,
    };
    use crate::jir::types::{
        EnumMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeKind,
        VariantDescriptor, VariantIdx,
    };
    use crate::jir::{CallerLocation, InlineHint};
    use mires_object::index_vec::IndexVec;

    const O: OriginId = OriginId(0);
    const I32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const REF_I32: TypeId = TypeId(3);
    const MUT_I32: TypeId = TypeId(4);
    const PAIR: TypeId = TypeId(5);
    const REF_PAIR: TypeId = TypeId(6);
    const MAYBE_PAIR: TypeId = TypeId(7);

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        }
    }

    fn js_facts(peeled: TypeId) -> JsFacts {
        JsFacts::plain(peeled)
    }

    fn world() -> Interns {
        let mut interns = Interns::new();
        let f_a = interns.intern_str("a");
        let f_b = interns.intern_str("b");
        let pair_name = interns.intern_str("Pair");
        interns.intern_type(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..js_facts(I32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: js_facts(BOOL),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_I32,
            name: None,
            kind: TypeKind::Reference {
                pointee: I32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_I32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_I32,
            name: None,
            kind: TypeKind::Reference {
                pointee: I32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(MUT_I32)
            },
        });
        let fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: I32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_b),
                ty: I32,
                offset: 4,
            },
        ];
        interns.intern_type(TypeDescriptor {
            id: PAIR,
            name: Some(pair_name),
            kind: TypeKind::Adt {
                def: item(99).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: pair_name,
                    fields: IndexVec::from(fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..js_facts(PAIR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_PAIR,
            name: None,
            kind: TypeKind::Reference {
                pointee: PAIR,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..js_facts(REF_PAIR)
            },
        });
        let maybe_name = interns.intern_str("MaybeUninitPair");
        interns.intern_type(TypeDescriptor {
            id: MAYBE_PAIR,
            name: Some(maybe_name),
            kind: TypeKind::Adt {
                def: item(98).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Union {
                    name: maybe_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_a),
                        ty: PAIR,
                        offset: 0,
                    }]),
                    opaque: false,
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: true,
                crosses_transparent_union: true,
                peeled: PAIR,
                ..js_facts(PAIR)
            },
        });
        interns
    }

    #[test]
    fn promotes_cell_borrow_copy_and_reborrow_and_unboxes_mutated_param() {
        let interns = world();
        let table = &interns.types;
        let sig = Signature {
            arguments: vec![I32],
            result: I32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(1), sig);
        let a = b.param(I32, O);
        let cell = b.cell(I32, true, O);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
        b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: a }, O);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            MUT_I32,
            O,
        );
        let r_copy = b.op(FuncBuilder::ENTRY, OpKind::Copy(r), MUT_I32, O);
        let r_reborrow = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(r),
                path: vec![Proj::Deref],
                mutable: true,
            },
            MUT_I32,
            O,
        );
        let old = b.op(FuncBuilder::ENTRY, OpKind::Deref(r_copy), I32, O);
        let one = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            I32,
            O,
        );
        let next = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: old,
                r: one,
                ty: I32,
            },
            I32,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough {
                ptr: r_reborrow,
                v: next,
            },
            O,
        );
        let final_v = b.op(FuncBuilder::ENTRY, OpKind::CellLoad(cell), I32, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(final_v)));
        let mut func = b.finish();
        func.verify(table).expect("valid before");
        let before = func.clone();

        let opts = crate::opts::Opts::default().with_optimized();
        let mut stats = crate::opt::OptStats::default();
        crate::opt::optimize(&mut func, table, &interns, &opts, &mut stats).expect("opt succeeds");
        func.verify(table).expect("valid after");
        let sets = super::ssa::check::argument_sets(&[I32], table).expect("i32 sets");
        let results = std::collections::BTreeMap::new();
        for set in &sets {
            assert!(
                matches!(
                    super::compare(&before, &func, table, &interns, &results, set),
                    super::Verdict::Agree
                ),
                "unboxing optimization diverged under JIR interpreter"
            );
        }
        assert!(!func.cells[CellId(0)].boxed, "cell should be unboxed");
        assert!(
            !func.blocks[FuncBuilder::ENTRY]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::BorrowView { .. })),
            "dead BorrowView ops should be removed"
        );
        // Guard ensures mutated param cell is not dropped by `emit.rs` `param_cells`.
        let stores = func.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::CellStore { .. }))
            .count();
        assert_eq!(stores, 2);
        let first_store = func.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .find_map(|op| match op.kind {
                OpKind::CellStore { v, .. } => Some(v),
                _ => None,
            })
            .expect("initial store");
        assert!(
            !func.params().contains(&first_store),
            "mutated param cell's initial store must use Copy(param) so param_cells doesn't drop the second store"
        );
    }

    #[test]
    fn refuses_promotion_when_borrow_escapes_to_call_or_raw_view_or_eq() {
        let mut interns = world();
        let sink_str = interns.intern_str("sink");
        let table = &interns.types;
        let sig = Signature {
            arguments: vec![I32],
            result: I32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };

        // 1. Escapes via Call
        {
            let mut b = FuncBuilder::new(item(2), sig.clone());
            let a = b.param(I32, O);
            let cell = b.cell(I32, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: a }, O);
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_I32,
                O,
            );
            let _v = b.op(FuncBuilder::ENTRY, OpKind::Deref(r), I32, O);
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(9),
                        link_name: sink_str,
                    },
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            let mut func = b.finish();
            assert!(!super::super::promote_cell_borrows(&mut func, table));
            assert!(!super::super::unbox_cells(&mut func, table));
            assert!(func.cells[CellId(0)].boxed);
        }

        // 2. Escapes via BinaryOp::Eq
        {
            let mut b = FuncBuilder::new(item(3), sig.clone());
            let a = b.param(I32, O);
            let cell = b.cell(I32, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: a }, O);
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_I32,
                O,
            );
            let _cmp = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: r,
                    r,
                    ty: REF_I32,
                },
                BOOL,
                O,
            );
            let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(r), I32, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
            let mut func = b.finish();
            assert!(!super::super::promote_cell_borrows(&mut func, table));
            assert!(func.cells[CellId(0)].boxed);
        }

        // 3. RawView on Cell prevents unboxing
        {
            let mut b = FuncBuilder::new(item(4), sig);
            let a = b.param(I32, O);
            let cell = b.cell(I32, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: a }, O);
            let raw = b.op(
                FuncBuilder::ENTRY,
                OpKind::RawView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_I32,
                O,
            );
            let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(raw), I32, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
            let mut func = b.finish();
            assert!(!super::super::promote_cell_borrows(&mut func, table));
            assert!(!super::super::unbox_cells(&mut func, table));
            assert!(func.cells[CellId(0)].boxed);
        }
    }

    #[test]
    fn refuses_promotion_for_indirect_aggregate_cell() {
        let interns = world();
        let table = &interns.types;
        let sig = Signature {
            arguments: vec![PAIR],
            result: PAIR,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(5), sig);
        let p = b.param(PAIR, O);
        let cell = b.cell(PAIR, false, O);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
        b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: p }, O);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            REF_PAIR,
            O,
        );
        let deref = b.op(FuncBuilder::ENTRY, OpKind::Deref(r), PAIR, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(deref)));
        let mut func = b.finish();
        assert!(!super::super::promote_cell_borrows(&mut func, table));
    }

    #[test]
    fn refuses_unboxing_for_transparent_needs_clone_and_guards_unboxed_move() {
        let interns = world();
        let table = &interns.types;
        let sig = Signature {
            arguments: vec![MAYBE_PAIR],
            result: MAYBE_PAIR,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };

        // 1. `!is_indirect && needs_clone` (`MaybeUninit<Pair>`) must NEVER be unboxed.
        {
            let mut b = FuncBuilder::new(item(6), sig.clone());
            let p = b.param(MAYBE_PAIR, O);
            let cell = b.cell(MAYBE_PAIR, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: p }, O);
            let replacement = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![
                    ConstTree::Scalar {
                        bits: 99,
                        width: IntWidth::W32,
                    },
                    ConstTree::Scalar {
                        bits: 100,
                        width: IntWidth::W32,
                    },
                ])])),
                MAYBE_PAIR,
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore {
                    cell,
                    v: replacement,
                },
                O,
            );
            let out = b.op(FuncBuilder::ENTRY, OpKind::CellLoad(cell), MAYBE_PAIR, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            let mut func = b.finish();
            assert!(!super::super::unbox_cells(&mut func, table));
            assert!(
                func.cells[CellId(0)].boxed,
                "transparent needs_clone cell must remain boxed"
            );
        }

        // 2. An unboxed mutated `needs_clone` param cell is guarded with `Move(param)`.
        {
            let mut b = FuncBuilder::new(item(7), sig);
            let p = b.param(MAYBE_PAIR, O);
            let cell = b.cell(MAYBE_PAIR, false, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: p }, O);
            let replacement = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![
                    ConstTree::Scalar {
                        bits: 99,
                        width: IntWidth::W32,
                    },
                    ConstTree::Scalar {
                        bits: 100,
                        width: IntWidth::W32,
                    },
                ])])),
                MAYBE_PAIR,
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore {
                    cell,
                    v: replacement,
                },
                O,
            );
            let out = b.op(FuncBuilder::ENTRY, OpKind::CellLoad(cell), MAYBE_PAIR, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            let mut func = b.finish();
            super::super::guard_mutated_param_cells(&mut func, table);
            func.verify(table).expect("valid after Move guard");
            assert!(
                func.blocks[FuncBuilder::ENTRY]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Move(v) if v == p)),
                "expected Move(param) guard before initial CellStore"
            );
        }
    }

    #[test]
    fn promotes_loop_carried_read_only_cell_borrow_and_rejects_mixed_or_reallocated() {
        let interns = world();
        let table = &interns.types;
        let sig = Signature {
            arguments: vec![I32, I32],
            result: I32,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };

        // 1. Positive: loop-carried `&cell` across a loop header `BlockParam` with read-only
        //    `Deref` promotes to `CellLoad`, lets DCE prune the dead `BlockParam` + `BorrowView`,
        //    and lets `unbox_cells` unbox the cell completely.
        {
            let mut b = FuncBuilder::new(item(901), sig.clone());
            let init_v = b.param(I32, O);
            let n = b.param(I32, O);
            let cell = b.cell(I32, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: init_v }, O);
            let r0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_I32,
                O,
            );
            let zero = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                I32,
                O,
            );
            let lp = b.block();
            let exit = b.block();
            let p_ref = b.block_param(lp, REF_I32, O);
            let p_i = b.block_param(lp, I32, O);
            let p_acc = b.block_param(lp, I32, O);
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Goto(BlockTarget {
                    block: lp,
                    args: vec![r0, zero, zero],
                }),
            );
            let loaded = b.op(lp, OpKind::Deref(p_ref), I32, O);
            let next_acc = b.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p_acc,
                    r: loaded,
                    ty: I32,
                },
                I32,
                O,
            );
            let one = b.op(
                lp,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                I32,
                O,
            );
            let next_i = b.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p_i,
                    r: one,
                    ty: I32,
                },
                I32,
                O,
            );
            let cond = b.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: next_i,
                    r: n,
                    ty: I32,
                },
                BOOL,
                O,
            );
            b.terminate(
                lp,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: lp,
                            args: vec![p_ref, next_i, next_acc],
                        },
                    }],
                    default: BlockTarget {
                        block: exit,
                        args: vec![next_acc],
                    },
                },
            );
            let out = b.block_param(exit, I32, O);
            b.terminate(exit, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(table).expect("pre verify");
            assert!(super::super::promote_cell_borrows(&mut func, table));
            func.verify(table).expect("post promote verify");
            let mut witnesses = Vec::new();
            let _ = crate::opt::dce::run_with_interns(
                &mut func,
                table,
                &interns,
                &crate::opt::dce::Options::default(),
                &mut witnesses,
            );
            func.verify(table).expect("post dce verify");
            crate::opt::witness::check_closed(&witnesses, table).expect("witnesses check");
            let _ = super::super::unbox_cells(&mut func, table);
            func.verify(table).expect("post unbox verify");
            assert!(
                !func.cells[CellId(0)].boxed,
                "loop-carried read-only cell borrow must unbox after promotion + DCE"
            );
        }

        // 2. Negative: block param merging borrows of TWO DIFFERENT cells must NOT promote.
        {
            let mut b = FuncBuilder::new(item(902), sig.clone());
            let a = b.param(I32, O);
            let c_arg = b.param(I32, O);
            let c0 = b.cell(I32, true, O);
            let c1 = b.cell(I32, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(c0), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell: c0, v: a }, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(c1), O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell: c1, v: c_arg },
                O,
            );
            let r0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(c0),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_I32,
                O,
            );
            let r1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(c1),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_I32,
                O,
            );
            let join = b.block();
            let p_ref = b.block_param(join, REF_I32, O);
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: a,
                    scrut_ty: I32,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget {
                            block: join,
                            args: vec![r0],
                        },
                    }],
                    default: BlockTarget {
                        block: join,
                        args: vec![r1],
                    },
                },
            );
            let v = b.op(join, OpKind::Deref(p_ref), I32, O);
            b.terminate(join, RTerm::Return(Some(v)));
            let mut func = b.finish();
            func.verify(table).expect("pre mixed verify");
            assert!(
                !super::super::promote_cell_borrows(&mut func, table),
                "merging two distinct cells into a BlockParam must NOT promote"
            );
        }

        // 3. Negative: `CellAlloc(cell)` inside the loop carrying an older borrow must NOT promote.
        {
            let mut b = FuncBuilder::new(item(903), sig);
            let a = b.param(I32, O);
            let n = b.param(I32, O);
            let cell = b.cell(I32, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: a }, O);
            let r0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_I32,
                O,
            );
            let lp = b.block();
            let exit = b.block();
            let p_ref = b.block_param(lp, REF_I32, O);
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Goto(BlockTarget {
                    block: lp,
                    args: vec![r0],
                }),
            );
            let v = b.op(lp, OpKind::Deref(p_ref), I32, O);
            // Re-allocating `cell` inside the loop while `p_ref` still points to the old box!
            b.effect(lp, OpKind::CellAlloc(cell), O);
            b.effect(lp, OpKind::CellStore { cell, v: n }, O);
            b.terminate(
                lp,
                RTerm::Switch {
                    scrut: n,
                    scrut_ty: I32,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: lp,
                            args: vec![p_ref],
                        },
                    }],
                    default: BlockTarget {
                        block: exit,
                        args: vec![v],
                    },
                },
            );
            let out = b.block_param(exit, I32, O);
            b.terminate(exit, RTerm::Return(Some(out)));
            let mut func = b.finish();
            func.verify(table).expect("pre realloc verify");
            assert!(
                !super::super::promote_cell_borrows(&mut func, table),
                "re-allocating cell on loop backedge while borrow is live must NOT promote"
            );
        }
    }

    #[test]
    fn pure_packaging_exit_array_keeps_loop_carried_pair_virtual() {
        const PAIR_ARR2: TypeId = TypeId(99);
        let mut interns = world();
        let sink_str = interns.intern_str("sink");
        let elem_field = FieldDescriptor {
            key: FieldKey::Index(0),
            ty: PAIR,
            offset: 0,
        };
        interns.types.insert(TypeDescriptor {
            id: PAIR_ARR2,
            name: None,
            kind: TypeKind::Array {
                element: PAIR,
                length: 2,
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(IndexVec::from(vec![elem_field])),
                ..js_facts(PAIR_ARR2)
            },
        });
        let tbl = &interns.types;
        let sig = Signature {
            arguments: vec![I32],
            result: PAIR_ARR2,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(8), sig);
        let n = b.param(I32, O);
        let c0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            I32,
            O,
        );
        let c1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            I32,
            O,
        );
        let init_pair = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![c0, c1],
            },
            PAIR,
            O,
        );

        let header = b.block();
        let body = b.block();
        let exit_pack = b.block();
        let sink = b.block();

        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(header, vec![c0, init_pair])),
        );

        let i_param = b.block_param(header, I32, O);
        let p_param = b.block_param(header, PAIR, O);
        let cmp = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i_param,
                r: n,
                ty: I32,
            },
            I32,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cmp,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, exit_pack)],
                default: BlockTarget::bare(body),
            },
        );

        let f0 = b.op(
            body,
            OpKind::Field {
                base: p_param,
                variant: None,
                field: 0,
            },
            I32,
            O,
        );
        let f1 = b.op(
            body,
            OpKind::Field {
                base: p_param,
                variant: None,
                field: 1,
            },
            I32,
            O,
        );
        let next_f0 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: f0,
                r: f1,
                ty: I32,
            },
            I32,
            O,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i_param,
                r: c1,
                ty: I32,
            },
            I32,
            O,
        );
        let next_pair = b.op(
            body,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![next_f0, f0],
            },
            PAIR,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_pair])),
        );

        // Post-loop pure packaging `[p_param, p_param]` passed to an escaped sink parameter.
        let m0 = b.op(exit_pack, OpKind::Move(p_param), PAIR, O);
        let m1 = b.op(exit_pack, OpKind::Move(p_param), PAIR, O);
        let arr = b.op(
            exit_pack,
            OpKind::Aggregate {
                ty: PAIR_ARR2,
                variant: 0,
                active_field: None,
                fields: vec![m0, m1],
            },
            PAIR_ARR2,
            O,
        );
        b.terminate(exit_pack, RTerm::Goto(BlockTarget::new(sink, vec![arr])));

        let sink_param = b.block_param(sink, PAIR_ARR2, O);
        let _call = b.op(
            sink,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(99),
                    link_name: sink_str,
                },
                args: vec![sink_param],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(sink, RTerm::Return(Some(sink_param)));

        let mut func = b.finish();
        let stats = super::super::run(&mut func, tbl);
        func.verify(tbl).expect("valid after PEA");
        assert!(
            stats.scalarized >= 3,
            "expected init_pair, p_param, next_pair scalarized, got {stats:?}"
        );
        assert!(
            func.blocks[body]
                .plain_ops
                .iter()
                .all(|op| !matches!(op.kind, OpKind::Aggregate { .. })),
            "loop body must not allocate Pair:\n{:#?}",
            func.blocks[body].plain_ops
        );
        assert!(
            func.blocks[exit_pack]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { ty: PAIR_ARR2, .. })),
            "exit block must lazily materialize Pair and [Pair; 2]"
        );
    }

    #[test]
    fn null_niche_projected_cell_borrow_unboxes_with_zero_scalarized_and_invoke() {
        const I8: TypeId = TypeId(40);
        const ORDERING: TypeId = TypeId(41);
        const OPT_ORDERING: TypeId = TypeId(42);
        const REF_OPT_ORDERING: TypeId = TypeId(43);
        const REF_ORDERING: TypeId = TypeId(44);

        let mut interns = world();
        let v_less = interns.intern_str("Less");
        let v_equal = interns.intern_str("Equal");
        let v_greater = interns.intern_str("Greater");
        let v_none = interns.intern_str("None");
        let v_some = interns.intern_str("Some");
        let ord_name = interns.intern_str("Ordering");
        let opt_name = interns.intern_str("Option");
        let callee_name = interns.intern_str("helper");

        interns.intern_type(TypeDescriptor {
            id: I8,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W8,
                }),
                ..js_facts(I8)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ORDERING,
            name: Some(ord_name),
            kind: TypeKind::Adt {
                def: item(910).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_less,
                            fields: IndexVec::new(),
                            logical_discr: -1,
                        },
                        VariantDescriptor {
                            name: v_equal,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_greater,
                            fields: IndexVec::new(),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                shape: JsShape::Enum(mires_object::jir::types::WireEnumRepr::Number {
                    width: IntWidth::W8,
                    signed: true,
                }),
                ..js_facts(ORDERING)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: OPT_ORDERING,
            name: Some(opt_name),
            kind: TypeKind::Adt {
                def: item(911).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: ORDERING,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                shape: JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
                    fieldless: false,
                }),
                ..js_facts(OPT_ORDERING)
            },
        });
        interns.types.set_specialized_enum_repr(
            OPT_ORDERING,
            mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        interns.intern_type(TypeDescriptor {
            id: REF_OPT_ORDERING,
            name: None,
            kind: TypeKind::Reference {
                pointee: OPT_ORDERING,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_OPT_ORDERING)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_ORDERING,
            name: None,
            kind: TypeKind::Reference {
                pointee: ORDERING,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_ORDERING)
            },
        });

        let tbl = &interns.types;
        for with_invoke in [false, true] {
            let mut b = FuncBuilder::new(
                item(if with_invoke { 901 } else { 900 }),
                Signature {
                    arguments: vec![OPT_ORDERING],
                    result: BOOL,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            );
            let arg = b.param(OPT_ORDERING, O);
            let cell = b.cell(OPT_ORDERING, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: arg }, O);
            let next_block = b.block();
            if with_invoke {
                let unwind = b.block();
                let _ = b.invoke_op(
                    FuncBuilder::ENTRY,
                    CallLikeThrowingOpKind::Call {
                        callee: RCallee::Direct {
                            item: item(902),
                            link_name: callee_name,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    I32,
                    O,
                    BlockTarget::bare(next_block),
                    BlockTarget::bare(unwind),
                );
                b.terminate(unwind, RTerm::Throw(None));
            } else {
                b.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Goto(BlockTarget::bare(next_block)),
                );
            }

            let borrow_opt = b.op(
                next_block,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_OPT_ORDERING,
                O,
            );
            let deref_opt = b.op(next_block, OpKind::Deref(borrow_opt), OPT_ORDERING, O);
            let discr_opt = b.op(next_block, OpKind::Discriminant(deref_opt), I8, O);
            let some_block = b.block();
            let none_block = b.block();
            b.terminate(
                next_block,
                RTerm::Switch {
                    scrut: discr_opt,
                    scrut_ty: I8,
                    cases: vec![SwitchCase::bare(0, none_block)],
                    default: BlockTarget::bare(some_block),
                },
            );
            let f_const = b.op(
                none_block,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                BOOL,
                O,
            );
            b.terminate(none_block, RTerm::Return(Some(f_const)));

            // Projected borrow `[Deref, Downcast(1), Field(0)]` mirroring inlined `Option<Ordering>::eq`.
            let borrow_inner = b.op(
                some_block,
                OpKind::BorrowView {
                    root: Root::Value(borrow_opt),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: ORDERING,
                        },
                    ],
                    mutable: false,
                },
                REF_ORDERING,
                O,
            );
            let ord_val = b.op(some_block, OpKind::Deref(borrow_inner), ORDERING, O);
            let ord_discr = b.op(some_block, OpKind::Discriminant(ord_val), I8, O);
            let less_const = b.op(
                some_block,
                OpKind::Const(ConstTree::Scalar {
                    bits: 255,
                    width: IntWidth::W8,
                }),
                I8,
                O,
            );
            let is_less = b.op(
                some_block,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: ord_discr,
                    r: less_const,
                    ty: I8,
                },
                BOOL,
                O,
            );
            b.terminate(some_block, RTerm::Return(Some(is_less)));

            let mut func = b.finish();
            func.verify(tbl).expect("pre-opt Func::verify");

            assert!(
                super::super::promote_cell_borrows(&mut func, tbl),
                "expected projected NullNiche borrow promotion (with_invoke={with_invoke})"
            );
            func.verify(tbl).expect("post-promote Func::verify");
            crate::opt::dce::run(&mut func, tbl);
            func.verify(tbl).expect("post-dce Func::verify");

            // PEA finds 0 scalarizable objects (NullNiche is not indirect, and Invoke skips PEA).
            let stats = super::super::run(&mut func, tbl);
            assert_eq!(stats.scalarized, 0);
            assert!(
                super::super::unbox_cells(&mut func, tbl),
                "expected NullNiche cell to flip boxed true -> false (with_invoke={with_invoke})"
            );
            func.verify(tbl).expect("post-unbox Func::verify");
            assert!(!func.cells[cell].boxed);
            assert!(
                func.blocks
                    .iter()
                    .flat_map(|blk| blk.all_ops())
                    .all(|op| !matches!(op.kind, OpKind::BorrowView { .. })),
                "dead BorrowViews must disappear (with_invoke={with_invoke})"
            );
        }
    }

    #[test]
    fn sinks_cold_panic_cell_borrows_and_unboxes_hot_cell_idempotently() {
        let mut interns = world();
        let panic_sym = interns.intern_str("core$panicking$panic_fmt");
        let table = &interns.types;
        let sig = Signature {
            arguments: vec![I32, I32],
            result: I32,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(50), sig);
        let cond = b.param(I32, O);
        let val = b.param(I32, O);
        let hot_cell = b.cell(I32, true, O);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(hot_cell), O);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: hot_cell,
                v: val,
            },
            O,
        );
        let hot_ret = b.block();
        let cold_panic_a = b.block();
        let cold_panic_b = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: I32,
                cases: vec![
                    SwitchCase::bare(0, hot_ret),
                    SwitchCase::bare(1, cold_panic_a),
                ],
                default: BlockTarget::bare(cold_panic_b),
            },
        );
        let loaded = b.op(hot_ret, OpKind::CellLoad(hot_cell), I32, O);
        b.terminate(hot_ret, RTerm::Return(Some(loaded)));

        // Sibling cold panic block A (ends in Unreachable): borrows `&hot_cell` for panic formatting.
        let r_a = b.op(
            cold_panic_a,
            OpKind::BorrowView {
                root: Root::Cell(hot_cell),
                path: Vec::new(),
                mutable: false,
            },
            REF_I32,
            O,
        );
        b.effect(
            cold_panic_a,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(901),
                    link_name: panic_sym,
                },
                args: vec![r_a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(cold_panic_a, RTerm::Unreachable);

        // Sibling cold panic block B (ends in Throw): also borrows `&hot_cell`.
        let r_b = b.op(
            cold_panic_b,
            OpKind::BorrowView {
                root: Root::Cell(hot_cell),
                path: Vec::new(),
                mutable: false,
            },
            REF_I32,
            O,
        );
        b.effect(
            cold_panic_b,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(901),
                    link_name: panic_sym,
                },
                args: vec![r_b],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(cold_panic_b, RTerm::Throw(None));

        let before = b.finish();
        before.verify(table).expect("before verify");

        let mut after = before.clone();
        assert!(
            super::super::unbox_cells(&mut after, table),
            "expected hot cell borrowed only in cold diverging blocks to be sunk and unboxed"
        );
        after.verify(table).expect("after verify");
        assert!(
            !after.cells[hot_cell].boxed,
            "hot cell must be unboxed after cold borrows are split"
        );
        assert_eq!(
            after.cells.len(),
            3,
            "expected two cold snapshot cells (one per sibling panic block)"
        );
        assert!(
            !super::super::unbox_cells(&mut after, table),
            "second unbox_cells run must be a strict no-op (idempotent)"
        );
        let args = vec![
            (
                mires_interp::Value::from_int(0, mires_interp::IntWidth::W32, true),
                None,
            ),
            (
                mires_interp::Value::from_int(42, mires_interp::IntWidth::W32, true),
                None,
            ),
        ];
        assert!(matches!(
            crate::lower::ssa::check::compare_funcs(
                &before,
                &after,
                table,
                &interns,
                &std::collections::BTreeMap::new(),
                &args,
                100
            ),
            crate::lower::ssa::check::Verdict::Agree
        ));
    }

    #[test]
    fn refuses_sinking_when_borrow_is_hot_mutable_or_mutated_in_cold() {
        let mut interns = world();
        let panic_sym = interns.intern_str("core$panicking$panic_fmt");
        let table = &interns.types;
        let sig = Signature {
            arguments: vec![I32, I32],
            result: I32,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };

        // Case 1: mutable borrow in cold block must stay boxed.
        {
            let mut b = FuncBuilder::new(item(51), sig.clone());
            let cond = b.param(I32, O);
            let val = b.param(I32, O);
            let cell = b.cell(I32, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: val }, O);
            let ret_bb = b.block();
            let cold_bb = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, ret_bb)],
                    default: BlockTarget::bare(cold_bb),
                },
            );
            let loaded = b.op(ret_bb, OpKind::CellLoad(cell), I32, O);
            b.terminate(ret_bb, RTerm::Return(Some(loaded)));
            let rm = b.op(
                cold_bb,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_I32,
                O,
            );
            b.effect(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(901),
                        link_name: panic_sym,
                    },
                    args: vec![rm],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(cold_bb, RTerm::Unreachable);
            let mut func = b.finish();
            func.verify(table).expect("case 1 verify");
            assert!(!super::super::unbox_cells(&mut func, table));
            assert!(func.cells[cell].boxed);
        }

        // Case 2: borrow in a returning (non-cold) block must stay boxed.
        {
            let mut b = FuncBuilder::new(item(52), sig.clone());
            let cond = b.param(I32, O);
            let val = b.param(I32, O);
            let cell = b.cell(I32, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: val }, O);
            let ret_a = b.block();
            let ret_b = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, ret_a)],
                    default: BlockTarget::bare(ret_b),
                },
            );
            let loaded_a = b.op(ret_a, OpKind::CellLoad(cell), I32, O);
            b.terminate(ret_a, RTerm::Return(Some(loaded_a)));
            let r = b.op(
                ret_b,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_I32,
                O,
            );
            b.effect(
                ret_b,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(901),
                        link_name: panic_sym,
                    },
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let loaded_b = b.op(ret_b, OpKind::CellLoad(cell), I32, O);
            b.terminate(ret_b, RTerm::Return(Some(loaded_b)));
            let mut func = b.finish();
            func.verify(table).expect("case 2 verify");
            assert!(!super::super::unbox_cells(&mut func, table));
            assert!(func.cells[cell].boxed);
        }

        // Case 3: borrow in an infinite loop (cycle, not diverging to Unreachable/Throw) must stay boxed.
        {
            let mut b = FuncBuilder::new(item(53), sig);
            let cond = b.param(I32, O);
            let val = b.param(I32, O);
            let cell = b.cell(I32, true, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: val }, O);
            let ret_bb = b.block();
            let loop_bb = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, ret_bb)],
                    default: BlockTarget::bare(loop_bb),
                },
            );
            let loaded = b.op(ret_bb, OpKind::CellLoad(cell), I32, O);
            b.terminate(ret_bb, RTerm::Return(Some(loaded)));
            let r = b.op(
                loop_bb,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_I32,
                O,
            );
            b.effect(
                loop_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(901),
                        link_name: panic_sym,
                    },
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(loop_bb, RTerm::Goto(BlockTarget::bare(loop_bb)));
            let mut func = b.finish();
            func.verify(table).expect("case 3 verify");
            assert!(!super::super::unbox_cells(&mut func, table));
            assert!(func.cells[cell].boxed);
        }
    }

    #[test]
    fn scalarizes_transparent_closure_wrapping_cell_borrow_and_unboxes_non_borrowed_indirect_cell()
    {
        use crate::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey,
            TransparentField, VariantDescriptor, WireEnumRepr,
        };
        use crate::opt::dce;

        let mut interns = world();
        let inner_cl = TypeId(20);
        let outer_cl = TypeId(21);
        let res_enum = TypeId(22);

        // `InnerClosure(&i32, i32)` (2 upvars -> non-transparent).
        interns.intern_type(TypeDescriptor {
            id: inner_cl,
            name: None,
            kind: TypeKind::Closure {
                def: item(200).definition,
                upvars: vec![REF_I32, I32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::PositionalFields(IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: REF_I32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: I32,
                        offset: 4,
                    },
                ])),
                ..js_facts(inner_cl)
            },
        });

        // `OuterClosure(InnerClosure)` (1 upvar -> `js.transparent = Some(field 0)`).
        interns.intern_type(TypeDescriptor {
            id: outer_cl,
            name: None,
            kind: TypeKind::Closure {
                def: item(201).definition,
                upvars: vec![inner_cl],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: inner_cl,
                }),
                shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: inner_cl,
                    offset: 0,
                }])),
                ..js_facts(outer_cl)
            },
        });

        // Non-transparent `is_indirect && needs_clone` 2-variant enum (`Result<i32, Pair>`-like).
        let ok_name = interns.intern_str("Ok");
        let err_name = interns.intern_str("Err");
        let tag_key = interns.intern_str("$");
        let v0_key = interns.intern_str("0");
        interns.intern_type(TypeDescriptor {
            id: res_enum,
            name: None,
            kind: TypeKind::Adt {
                def: item(202).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: ok_name,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(v0_key),
                                ty: I32,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: err_name,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(v0_key),
                                ty: PAIR,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                    tag_key: Some(tag_key),
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..js_facts(res_enum)
            },
        });

        let table = &interns.types;

        // 1. Transparent `OuterClosure` wrapping `InnerClosure(&cell, y)` passed across a cold
        //    branch block param must scalarize completely, letting `promote_cell_borrows` + `dce`
        //    + `unbox_cells` unbox the captured cell.
        {
            let sig = Signature {
                arguments: vec![BOOL, I32, I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(210), sig);
            let entry = FuncBuilder::ENTRY;
            let cond = b.param(BOOL, O);
            let x = b.param(I32, O);
            let y = b.param(I32, O);
            let hot_bb = b.block();
            let cold_bb = b.block();

            let cell = b.cell(I32, true, O);
            b.effect(entry, OpKind::CellAlloc(cell), O);
            b.effect(entry, OpKind::CellStore { cell, v: x }, O);
            let r = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_I32,
                O,
            );
            let inner = b.op(
                entry,
                OpKind::Aggregate {
                    ty: inner_cl,
                    variant: 0,
                    active_field: None,
                    fields: vec![r, y],
                },
                inner_cl,
                O,
            );
            let outer = b.op(
                entry,
                OpKind::Aggregate {
                    ty: outer_cl,
                    variant: 0,
                    active_field: None,
                    fields: vec![inner],
                },
                outer_cl,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::new(1, BlockTarget::new(cold_bb, vec![outer]))],
                    default: BlockTarget::bare(hot_bb),
                },
            );

            let hot_load = b.op(hot_bb, OpKind::CellLoad(cell), I32, O);
            b.terminate(hot_bb, RTerm::Return(Some(hot_load)));

            let p_outer = b.block_param(cold_bb, outer_cl, O);
            let unpacked_inner = b.op(
                cold_bb,
                OpKind::Field {
                    base: p_outer,
                    variant: None,
                    field: 0,
                },
                inner_cl,
                O,
            );
            let unpacked_ref = b.op(
                cold_bb,
                OpKind::Field {
                    base: unpacked_inner,
                    variant: None,
                    field: 0,
                },
                REF_I32,
                O,
            );
            let derefed = b.op(cold_bb, OpKind::Deref(unpacked_ref), I32, O);
            b.terminate(cold_bb, RTerm::Return(Some(derefed)));

            let mut func = b.finish();
            func.verify(table).expect("pre verify transparent closure");
            let s1 = super::super::run(&mut func, table);
            func.verify(table).expect("round 1 verify");
            assert!(
                s1.scalarized >= 1,
                "round 1 must scalarize transparent OuterClosure: {s1:?}"
            );
            let _ = dce::run(&mut func, table);
            let s2 = super::super::run(&mut func, table);
            func.verify(table).expect("round 2 verify");
            assert!(
                s1.scalarized + s2.scalarized >= 2,
                "both OuterClosure and InnerClosure must scalarize: s1={s1:?}, s2={s2:?}"
            );
            assert!(
                !func.blocks.iter().any(|blk| {
                    blk.plain_ops.iter().any(|op| {
                        matches!(
                            op.kind,
                            OpKind::Aggregate { ty, .. } if ty == outer_cl || ty == inner_cl
                        )
                    })
                }),
                "no closure Aggregate may remain after PEA"
            );
            let _ = super::super::promote_cell_borrows(&mut func, table);
            let _ = dce::run(&mut func, table);
            assert!(
                super::super::unbox_cells(&mut func, table) || !func.cells[cell].boxed,
                "cell must be unboxed once closure borrows are promoted"
            );
            assert!(!func.cells[cell].boxed);
            func.verify(table).expect("final verify");
        }

        // 2. Non-borrowed non-transparent `is_indirect && needs_clone` enum cell must be unboxed.
        {
            let sig = Signature {
                arguments: vec![I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(211), sig);
            let entry = FuncBuilder::ENTRY;
            let x = b.param(I32, O);
            let cell = b.cell(res_enum, true, O);
            b.effect(entry, OpKind::CellAlloc(cell), O);
            let ok = b.op(
                entry,
                OpKind::Aggregate {
                    ty: res_enum,
                    variant: 0,
                    active_field: None,
                    fields: vec![x],
                },
                res_enum,
                O,
            );
            b.effect(entry, OpKind::CellStore { cell, v: ok }, O);
            let loaded = b.op(entry, OpKind::CellLoad(cell), res_enum, O);
            let field0 = b.op(
                entry,
                OpKind::Field {
                    base: loaded,
                    variant: Some(0),
                    field: 0,
                },
                I32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(field0)));

            let mut func = b.finish();
            func.verify(table).expect("pre verify enum cell");
            assert!(
                super::super::unbox_cells(&mut func, table),
                "non-borrowed indirect/cloning enum cell must be unboxed"
            );
            assert!(!func.cells[cell].boxed);
            func.verify(table).expect("post verify enum cell");
        }

        // 3. Fail-closed: indirect/cloning cell whose `CellLoad` is mutated by `SetField` stays boxed.
        {
            let sig = Signature {
                arguments: vec![PAIR, I32],
                result: PAIR,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(212), sig);
            let entry = FuncBuilder::ENTRY;
            let p = b.param(PAIR, O);
            let x = b.param(I32, O);
            let cell = b.cell(PAIR, true, O);
            b.effect(entry, OpKind::CellAlloc(cell), O);
            b.effect(entry, OpKind::CellStore { cell, v: p }, O);
            let loaded = b.op(entry, OpKind::CellLoad(cell), PAIR, O);
            b.effect(
                entry,
                OpKind::SetField {
                    base: loaded,
                    variant: None,
                    field: 0,
                    v: x,
                },
                O,
            );
            b.terminate(entry, RTerm::Return(Some(loaded)));

            let mut func = b.finish();
            func.verify(table).expect("pre verify mutated load");
            assert!(
                !super::super::unbox_cells(&mut func, table),
                "indirect cell with SetField on CellLoad must remain boxed"
            );
            assert!(func.cells[cell].boxed);
            func.verify(table).expect("post verify mutated load");
        }
    }
}

/// A reference to an object that escapes is still a reference to an object.
///
/// Dropping a view because the analysis *recorded* it — rather than because its node stayed
/// virtual — leaves the uses of that view with nothing to read, and the whole rewrite gives up. One
/// `&mut self` call would then cost every other aggregate in the same function its scalarization.
mod unit {
    use super::super::*;
    use crate::jir::repr::{
        BlockTarget, CallLikeThrowingOpKind, FuncBuilder, RCallee, RTerm, SwitchCase,
    };
    use crate::jir::semantic::{AbiSignature, CallSemantic, DefinitionId, ItemId, Signature};
    use crate::jir::types::{
        EnumMeta, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor, TypeKind,
        VariantDescriptor, VariantIdx,
    };
    use crate::jir::{CallerLocation, InlineHint, OriginId, StrId};
    use mires_object::index_vec::IndexVec;

    const I32: TypeId = TypeId(1);
    const PAIR: TypeId = TypeId(2);
    const REF: TypeId = TypeId(3);
    const SLICE: TypeId = TypeId(4);
    const VIEW: TypeId = TypeId(5);
    const NO_ORIGIN: OriginId = OriginId(0);

    fn js(peeled: TypeId, fields: Vec<FieldDescriptor>, needs_clone: bool) -> JsFacts {
        let mut facts = JsFacts::plain(peeled);
        facts.is_indirect = needs_clone;
        facts.needs_clone = needs_clone;
        if !fields.is_empty() {
            facts.shape = JsShape::PositionalFields(IndexVec::from(fields));
        }
        facts
    }

    fn descriptor(id: TypeId, kind: TypeKind, js: JsFacts) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::unknown(true),
            js,
        }
    }

    /// `i32`, a `Pair { a: i32, b: i32 }`, and `&mut Pair`.
    fn table() -> TypeTable {
        let field = |index: u32| FieldDescriptor {
            key: FieldKey::Index(index),
            ty: I32,
            offset: 0,
        };
        let mut table = TypeTable::new();
        let mut int = js(I32, Vec::new(), false);
        int.shape = JsShape::Int(IntFacts {
            signed: true,
            width: IntWidth::W32,
        });
        table.insert(descriptor(
            I32,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            int,
        ));
        table.insert(descriptor(
            PAIR,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![field(0), field(1)]),
                    meta: StructMeta::default(),
                },
            },
            js(PAIR, Vec::new(), true),
        ));
        table.insert(descriptor(
            REF,
            TypeKind::Reference {
                pointee: PAIR,
                mutable: true,
            },
            js(REF, Vec::new(), false),
        ));
        table
    }

    fn slice_table() -> TypeTable {
        let mut table = table();
        let mut slice = descriptor(SLICE, TypeKind::Slice(I32), js(SLICE, Vec::new(), true));
        slice.layout = LayoutFacts::unknown(false);
        table.insert(slice);
        let mut view = descriptor(
            VIEW,
            TypeKind::Reference {
                pointee: SLICE,
                mutable: false,
            },
            js(VIEW, Vec::new(), true),
        );
        view.js.shape = JsShape::Pointer(crate::jir::types::PointerForm::FatSlice);
        table.insert(view);
        table
    }

    #[test]
    fn unsupported_field_carriers_only_pin_their_own_object() {
        const TUPLE: TypeId = TypeId(6);
        const BORROW: TypeId = TypeId(7);
        let mut table = slice_table();
        table.insert(descriptor(
            TUPLE,
            TypeKind::Tuple(vec![VIEW]),
            js(
                TUPLE,
                vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: VIEW,
                    offset: 0,
                }],
                true,
            ),
        ));
        table.insert(descriptor(
            BORROW,
            TypeKind::Reference {
                pointee: VIEW,
                mutable: true,
            },
            js(BORROW, Vec::new(), false),
        ));
        for access in ["aggregate", "field", "set-field", "deref", "store-through"] {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 0,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![VIEW, VIEW],
                    result: I32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let baseline = b.param(VIEW, OriginId(1));
            let native = b.param(VIEW, OriginId(2));
            let tuple = b.op(
                entry,
                OpKind::Aggregate {
                    ty: TUPLE,
                    variant: 0,
                    active_field: None,
                    fields: vec![if access == "aggregate" {
                        native
                    } else {
                        baseline
                    }],
                },
                TUPLE,
                OriginId(3),
            );
            let mut native_read = None;
            match access {
                "aggregate" | "field" => {
                    native_read = Some(b.op(
                        entry,
                        OpKind::Field {
                            base: tuple,
                            variant: None,
                            field: 0,
                        },
                        VIEW,
                        OriginId(4),
                    ));
                }
                "set-field" => b.effect(
                    entry,
                    OpKind::SetField {
                        base: tuple,
                        variant: None,
                        field: 0,
                        v: native,
                    },
                    OriginId(4),
                ),
                _ => {
                    let ptr = b.op(
                        entry,
                        OpKind::BorrowView {
                            root: Root::Value(tuple),
                            path: vec![Proj::Field { field: 0, ty: VIEW }],
                            mutable: true,
                        },
                        BORROW,
                        OriginId(4),
                    );
                    if access == "deref" {
                        native_read = Some(b.op(entry, OpKind::Deref(ptr), VIEW, OriginId(5)));
                    } else {
                        b.effect(entry, OpKind::StoreThrough { ptr, v: native }, OriginId(5));
                    }
                }
            }
            let pair = b.op(
                entry,
                OpKind::Const(ConstTree::Aggregate(vec![
                    ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    },
                    ConstTree::Scalar {
                        bits: 2,
                        width: IntWidth::W32,
                    },
                ])),
                PAIR,
                OriginId(6),
            );
            let result = b.op(
                entry,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 0,
                },
                I32,
                OriginId(7),
            );
            b.terminate(entry, RTerm::Return(Some(result)));
            let mut func = b.finish();
            for value in std::iter::once(native).chain(native_read) {
                func.values[value].carrier = Carrier::NativeBox;
            }
            let policy = CarrierPolicy::BASELINE.with(Carrier::NativeBox);
            func.verify_carriers(&table, policy).unwrap();
            let stats = run(&mut func, &table);
            assert_eq!(
                stats.scalarized, 1,
                "{access}: unrelated pair must scalarize"
            );
            func.verify_carriers(&table, policy).unwrap();
            assert!(
                func.blocks[FuncBuilder::ENTRY]
                    .plain_ops
                    .iter()
                    .any(|op| { matches!(op.kind, OpKind::Aggregate { ty: TUPLE, .. }) }),
                "{access}: unsupported field shape stays materialized"
            );
            assert_eq!(
                func.values
                    .iter()
                    .filter(|v| v.carrier == Carrier::NativeBox)
                    .count(),
                1 + usize::from(native_read.is_some()),
                "{access}: retained carriers"
            );
        }
    }

    #[test]
    fn retained_carriers_survive_parameters_copies_and_edges() {
        let table = slice_table();
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![VIEW],
                result: VIEW,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let native = b.param(VIEW, OriginId(1));
        let pair = b.op(
            entry,
            OpKind::Const(ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                },
                ConstTree::Scalar {
                    bits: 2,
                    width: IntWidth::W32,
                },
            ])),
            PAIR,
            NO_ORIGIN,
        );
        let condition = b.op(
            entry,
            OpKind::Field {
                base: pair,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let copied = b.op(entry, OpKind::Copy(native), VIEW, OriginId(2));
        let merge = b.block();
        let merged = b.block_param(merge, VIEW, OriginId(5));
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: condition,
                scrut_ty: I32,
                cases: vec![SwitchCase::new(0, BlockTarget::new(merge, vec![native]))],
                default: BlockTarget::new(merge, vec![copied]),
            },
        );
        b.terminate(merge, RTerm::Return(Some(merged)));
        let mut func = b.finish();
        for value in [native, copied, merged] {
            func.values[value].carrier = Carrier::NativeBox;
        }
        let policy = CarrierPolicy::BASELINE.with(Carrier::NativeBox);
        func.verify_carriers(&table, policy).unwrap();
        let retained: Vec<_> = func
            .values
            .iter()
            .filter(|def| def.ty == VIEW)
            .copied()
            .collect();
        let stats = run(&mut func, &table);
        assert_eq!(
            stats.scalarized, 1,
            "the unrelated baseline pair disappears"
        );
        func.verify_carriers(&table, policy).unwrap();
        assert_eq!(
            func.values
                .iter()
                .filter(|def| def.ty == VIEW)
                .copied()
                .collect::<Vec<_>>(),
            retained,
            "retained values keep their carriers and origins even when IDs change",
        );
    }

    /// A mutable local copy of a product returned by a call can keep only copied field values.
    #[test]
    fn a_call_result_copy_is_scalarized_without_aliasing_its_source() {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: Vec::new(),
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let returned = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            PAIR,
            NO_ORIGIN,
        );
        let local = b.op(entry, OpKind::Copy(returned), PAIR, NO_ORIGIN);
        let seven = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            I32,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::SetField {
                base: local,
                variant: None,
                field: 0,
                v: seven,
            },
            NO_ORIGIN,
        );
        let second = b.op(
            entry,
            OpKind::Field {
                base: local,
                variant: None,
                field: 1,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(second)));
        let mut func = b.finish();

        let table = table();
        let stats = run(&mut func, &table);
        assert_eq!(stats.objects, 1);
        assert_eq!(stats.scalarized, 1);
        assert_eq!(stats.escaped, 0);
        func.verify(&table).expect("scalarized call copy verifies");
        assert!(!func.blocks[FuncBuilder::ENTRY].plain_ops.iter().any(|op| {
            op.result
                .is_some_and(|result| func.values[result].ty == PAIR)
                && matches!(op.kind, OpKind::Copy(_))
        }));
        assert!(func.blocks[FuncBuilder::ENTRY].plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Field {
                    base,
                    variant: None,
                    ..
                } if base == returned
            )
        }));
    }

    #[test]
    fn a_reference_to_an_escaping_object_does_not_cost_the_others_their_fields() {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: Vec::new(),
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let scalar = |b: &mut FuncBuilder, value: u128| {
            b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: value,
                    width: IntWidth::W32,
                }),
                I32,
                NO_ORIGIN,
            )
        };
        let aggregate = |b: &mut FuncBuilder, fields: Vec<ValueId>| {
            b.op(
                entry,
                OpKind::Aggregate {
                    ty: PAIR,
                    variant: 0,
                    active_field: None,
                    fields,
                },
                PAIR,
                NO_ORIGIN,
            )
        };
        // `escaping` is handed to a callee by reference, so it has to be a real object.
        let one = scalar(&mut b, 1);
        let two = scalar(&mut b, 2);
        let escaping = aggregate(&mut b, vec![one, two]);
        let view = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(escaping),
                path: Vec::new(),
                mutable: true,
            },
            REF,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![view],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        // `virtual` has nothing to do with it, and only ever has one field read.
        let virtual_pair = aggregate(&mut b, vec![two, one]);
        let read = b.op(
            entry,
            OpKind::Field {
                base: virtual_pair,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(read)));
        let mut func = b.finish();

        let table = table();
        let stats = run(&mut func, &table);
        assert_eq!(stats.objects, 2);
        assert_eq!(stats.escaped, 1);
        assert_eq!(stats.scalarized, 1, "the unrelated object keeps its fields");
        assert!(func.verify(&table).is_ok());
        assert!(
            func.blocks[FuncBuilder::ENTRY]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::BorrowView { .. })),
            "the escaping object's reference is still taken"
        );
    }

    /// A merge with mixed states: one edge passes a caller value, the other a virtual node. The
    /// parameter is real, and the node is materialized on its one edge instead of escaping.
    #[test]
    fn a_mixed_merge_materializes_on_the_edge_instead_of_escaping() {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![PAIR],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let from_caller = b.param(PAIR, NO_ORIGIN);
        let left = b.block();
        let right = b.block();
        let merge = b.block();
        let cond = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            I32,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, left)],
                default: BlockTarget::bare(right),
            },
        );
        b.terminate(
            left,
            RTerm::Goto(BlockTarget::new(merge, vec![from_caller])),
        );
        let scalar = |b: &mut FuncBuilder, value: u128| {
            b.op(
                right,
                OpKind::Const(ConstTree::Scalar {
                    bits: value,
                    width: IntWidth::W32,
                }),
                I32,
                NO_ORIGIN,
            )
        };
        let one = scalar(&mut b, 1);
        let two = scalar(&mut b, 2);
        let built = b.op(
            right,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![one, two],
            },
            PAIR,
            NO_ORIGIN,
        );
        b.terminate(right, RTerm::Goto(BlockTarget::new(merge, vec![built])));
        let merged = b.block_param(merge, PAIR, NO_ORIGIN);
        let read = b.op(
            merge,
            OpKind::Field {
                base: merged,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(merge, RTerm::Return(Some(read)));
        let mut func = b.finish();

        let table = table();
        let stats = run(&mut func, &table);
        assert_eq!(stats.objects, 2, "the parameter and the built pair");
        assert_eq!(stats.escaped, 1, "only the parameter is real");
        assert_eq!(stats.scalarized, 1, "the built pair stays virtual");
        assert!(func.verify(&table).is_ok());
        assert_eq!(
            func.blocks[right]
                .plain_ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::Aggregate { .. }))
                .count(),
            1,
            "the pair is built once, on the edge that needs it"
        );
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .all(|op| !matches!(op.kind, OpKind::Aggregate { .. })),
            "no object is built anywhere else"
        );
    }

    fn enum_state_table() -> (TypeTable, TypeId, TypeId, TypeId) {
        const STATE: TypeId = TypeId(10);
        const REF_STATE: TypeId = TypeId(11);
        const NINE_FIELD: TypeId = TypeId(12);
        let field = |index: u32| FieldDescriptor {
            key: FieldKey::Index(index),
            ty: I32,
            offset: 0,
        };
        let mut tbl = table();
        let mut state_js = js(STATE, Vec::new(), true);
        state_js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        tbl.insert(descriptor(
            STATE,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(0),
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(1),
                            fields: IndexVec::from(vec![field(0)]),
                            logical_discr: 1,
                        },
                        VariantDescriptor {
                            name: StrId(2),
                            fields: IndexVec::from(vec![field(0), field(1)]),
                            logical_discr: 2,
                        },
                        VariantDescriptor {
                            name: StrId(3),
                            fields: IndexVec::from(vec![field(0)]),
                            logical_discr: 3,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            state_js,
        ));
        tbl.insert(descriptor(
            REF_STATE,
            TypeKind::Reference {
                pointee: STATE,
                mutable: true,
            },
            js(REF_STATE, Vec::new(), false),
        ));
        let nine_fields: Vec<FieldDescriptor> = (0..9).map(field).collect();
        tbl.insert(descriptor(
            NINE_FIELD,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 12,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(nine_fields),
                    meta: StructMeta::default(),
                },
            },
            js(NINE_FIELD, Vec::new(), true),
        ));
        (tbl, STATE, REF_STATE, NINE_FIELD)
    }

    #[test]
    fn nine_field_struct_is_scalarized() {
        let (table, _, _, nine_field) = enum_state_table();
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 20,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(I32, NO_ORIGIN);
        let fields = vec![x; 9];
        let agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: nine_field,
                variant: 0,
                active_field: None,
                fields,
            },
            nine_field,
            NO_ORIGIN,
        );
        let read = b.op(
            entry,
            OpKind::Field {
                base: agg,
                variant: None,
                field: 8,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(read)));
        let mut func = b.finish();
        let stats = run(&mut func, &table);
        assert_eq!(stats.scalarized, 1);
        assert_eq!(stats.escaped, 0);
        assert!(func.verify(&table).is_ok());
        assert!(func.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .all(|op| !matches!(op.kind, OpKind::Aggregate { .. })));
    }

    #[test]
    fn multi_variant_enum_loop_state_scalarizes_with_borrow_store_and_discriminant() {
        let (table, state_ty, ref_state_ty, _) = enum_state_table();
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 21,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let arm_idle = b.block();
        let arm_scan = b.block();
        let arm_other = b.block();
        let exit = b.block();

        let limit = b.param(I32, NO_ORIGIN);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            I32,
            NO_ORIGIN,
        );
        let init_state = b.op(
            entry,
            OpKind::Aggregate {
                ty: state_ty,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            state_ty,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![zero, init_state])),
        );

        let iter_p = b.block_param(header, I32, NO_ORIGIN);
        let state_p = b.block_param(header, state_ty, NO_ORIGIN);
        let one = b.op(
            header,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            I32,
            NO_ORIGIN,
        );
        let next_i = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: iter_p,
                r: one,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        let discr = b.op(header, OpKind::Discriminant(state_p), I32, NO_ORIGIN);
        b.terminate(
            header,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, arm_idle), SwitchCase::bare(1, arm_scan)],
                default: BlockTarget::bare(arm_other),
            },
        );

        // Arm 0 (`Idle`): borrow `&mut state_p`, store `State::Scan(iter_p)` via `StoreThrough`.
        let r0 = b.op(
            arm_idle,
            OpKind::BorrowView {
                root: Root::Value(state_p),
                path: Vec::new(),
                mutable: true,
            },
            ref_state_ty,
            NO_ORIGIN,
        );
        let scan_val = b.op(
            arm_idle,
            OpKind::Aggregate {
                ty: state_ty,
                variant: 1,
                active_field: None,
                fields: vec![iter_p],
            },
            state_ty,
            NO_ORIGIN,
        );
        b.effect(
            arm_idle,
            OpKind::StoreThrough {
                ptr: r0,
                v: scan_val,
            },
            NO_ORIGIN,
        );
        b.terminate(
            arm_idle,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, state_p])),
        );

        // Arm 1 (`Scan(pos)`): read `pos`, construct `State::Match(pos, limit)` and `Deref` check.
        let r1 = b.op(
            arm_scan,
            OpKind::BorrowView {
                root: Root::Value(state_p),
                path: Vec::new(),
                mutable: false,
            },
            ref_state_ty,
            NO_ORIGIN,
        );
        let deref1 = b.op(arm_scan, OpKind::Deref(r1), state_ty, NO_ORIGIN);
        let pos = b.op(
            arm_scan,
            OpKind::Field {
                base: deref1,
                variant: Some(1),
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let match_val = b.op(
            arm_scan,
            OpKind::Aggregate {
                ty: state_ty,
                variant: 2,
                active_field: None,
                fields: vec![pos, limit],
            },
            state_ty,
            NO_ORIGIN,
        );
        b.terminate(
            arm_scan,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, match_val])),
        );

        // Default (`Match`/`Emit`): read `Match` field 1, `SetDiscriminant(3)` + `SetField(3, 0)` and exit!
        let m_val = b.op(
            arm_other,
            OpKind::Field {
                base: state_p,
                variant: Some(2),
                field: 1,
            },
            I32,
            NO_ORIGIN,
        );
        b.effect(
            arm_other,
            OpKind::SetDiscriminant {
                base: state_p,
                variant: 3,
            },
            NO_ORIGIN,
        );
        b.effect(
            arm_other,
            OpKind::SetField {
                base: state_p,
                variant: Some(3),
                field: 0,
                v: m_val,
            },
            NO_ORIGIN,
        );
        b.terminate(
            arm_other,
            RTerm::Goto(BlockTarget::new(exit, vec![state_p])),
        );

        let final_state = b.block_param(exit, state_ty, NO_ORIGIN);
        let final_d = b.op(exit, OpKind::Discriminant(final_state), I32, NO_ORIGIN);
        let final_f = b.op(
            exit,
            OpKind::Field {
                base: final_state,
                variant: Some(3),
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let out = b.op(
            exit,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: final_d,
                r: final_f,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(exit, RTerm::Return(Some(out)));

        let mut func = b.finish();
        let stats = run(&mut func, &table);
        assert_eq!(stats.escaped, 0, "multi-variant enum loop must not escape");
        assert!(stats.scalarized >= 5);
        assert!(func.verify(&table).is_ok());
        crate::opt::dce::run(&mut func, &table);
        assert!(func.verify(&table).is_ok());
        for block in &func.blocks {
            assert!(block.all_ops().all(|op| !matches!(
                op.kind,
                OpKind::Aggregate { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
            )));
        }
    }

    #[test]
    fn multi_variant_enum_const_and_branch_merge_scalarizes() {
        let (table, state_ty, _, _) = enum_state_table();
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 22,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let left = b.block();
        let right = b.block();
        let merge = b.block();

        let arg = b.param(I32, NO_ORIGIN);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: arg,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, left)],
                default: BlockTarget::bare(right),
            },
        );

        let c_idle = b.op(
            left,
            OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(0),
                fields: Vec::new(),
            }),
            state_ty,
            NO_ORIGIN,
        );
        b.terminate(left, RTerm::Goto(BlockTarget::new(merge, vec![c_idle])));

        let v_emit = b.op(
            right,
            OpKind::Aggregate {
                ty: state_ty,
                variant: 3,
                active_field: None,
                fields: vec![arg],
            },
            state_ty,
            NO_ORIGIN,
        );
        b.terminate(right, RTerm::Goto(BlockTarget::new(merge, vec![v_emit])));

        let merged = b.block_param(merge, state_ty, NO_ORIGIN);
        let discr = b.op(merge, OpKind::Discriminant(merged), I32, NO_ORIGIN);
        let payload = b.op(
            merge,
            OpKind::Field {
                base: merged,
                variant: Some(3),
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let sum = b.op(
            merge,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: discr,
                r: payload,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(merge, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        let stats = run(&mut func, &table);
        assert_eq!(stats.escaped, 0);
        assert_eq!(stats.scalarized, 3);
        assert!(func.verify(&table).is_ok());
        crate::opt::dce::run(&mut func, &table);
        assert!(func.verify(&table).is_ok());
    }

    #[test]
    fn multi_variant_enum_escaping_through_call_falls_back_cleanly() {
        let (table, state_ty, ref_state_ty, _) = enum_state_table();
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 23,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let arg = b.param(I32, NO_ORIGIN);
        let st = b.op(
            entry,
            OpKind::Aggregate {
                ty: state_ty,
                variant: 1,
                active_field: None,
                fields: vec![arg],
            },
            state_ty,
            NO_ORIGIN,
        );
        let r = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(st),
                path: Vec::new(),
                mutable: true,
            },
            ref_state_ty,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 99,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        let discr = b.op(entry, OpKind::Discriminant(st), I32, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(discr)));

        let mut func = b.finish();
        let stats = run(&mut func, &table);
        assert_eq!(stats.scalarized, 0);
        assert_eq!(stats.escaped, 1);
        assert!(func.verify(&table).is_ok());
    }

    #[test]
    fn multi_variant_enum_inactive_fieldless_zst_payload_scalarizes_and_interprets() {
        let mut tbl = table();
        let zst_ty = TypeId(10);
        let mut zst = descriptor(
            zst_ty,
            TypeKind::Tuple(Vec::new()),
            js(zst_ty, Vec::new(), false),
        );
        zst.layout = LayoutFacts::zst();
        tbl.insert(zst);

        // `enum Mode { Unit(()), Other }` — `fieldless: true`, yet variant 0 carries a ZST field.
        let mode_ty = TypeId(11);
        let mut mode_js = js(mode_ty, Vec::new(), false);
        mode_js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: true });
        tbl.insert(descriptor(
            mode_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 81,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(0),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: zst_ty,
                                offset: 0,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(1),
                            fields: IndexVec::new(),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            mode_js,
        ));

        let outer_ty = TypeId(12);
        let mut outer_js = js(outer_ty, Vec::new(), true);
        outer_js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        tbl.insert(descriptor(
            outer_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 82,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(0),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: I32,
                                offset: 0,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(1),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: mode_ty,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            outer_js,
        ));

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 83,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let left = b.block();
        let right = b.block();
        let merge = b.block();
        let ret_num = b.block();
        let ret_mode = b.block();

        let arg = b.param(I32, NO_ORIGIN);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: arg,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, left)],
                default: BlockTarget::bare(right),
            },
        );

        let v0 = b.op(
            left,
            OpKind::Aggregate {
                ty: outer_ty,
                variant: 0,
                active_field: None,
                fields: vec![arg],
            },
            outer_ty,
            NO_ORIGIN,
        );
        b.terminate(left, RTerm::Goto(BlockTarget::new(merge, vec![v0])));

        let mode = b.op(
            right,
            OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(1),
                fields: Vec::new(),
            }),
            mode_ty,
            NO_ORIGIN,
        );
        let v1 = b.op(
            right,
            OpKind::Aggregate {
                ty: outer_ty,
                variant: 1,
                active_field: None,
                fields: vec![mode],
            },
            outer_ty,
            NO_ORIGIN,
        );
        b.terminate(right, RTerm::Goto(BlockTarget::new(merge, vec![v1])));

        let merged = b.block_param(merge, outer_ty, NO_ORIGIN);
        let discr = b.op(merge, OpKind::Discriminant(merged), I32, NO_ORIGIN);
        b.terminate(
            merge,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(0, ret_num)],
                default: BlockTarget::bare(ret_mode),
            },
        );

        let n = b.op(
            ret_num,
            OpKind::Field {
                base: merged,
                variant: Some(0),
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(ret_num, RTerm::Return(Some(n)));

        let m = b.op(
            ret_mode,
            OpKind::Field {
                base: merged,
                variant: Some(1),
                field: 0,
            },
            mode_ty,
            NO_ORIGIN,
        );
        let md = b.op(ret_mode, OpKind::Discriminant(m), I32, NO_ORIGIN);
        b.terminate(ret_mode, RTerm::Return(Some(md)));

        let before = b.finish();
        assert!(before.verify(&tbl).is_ok());
        let mut after = before.clone();
        let stats = run(&mut after, &tbl);
        assert!(stats.scalarized >= 1);
        assert_eq!(stats.escaped, 0);
        crate::opt::dce::run(&mut after, &tbl);
        assert!(after.verify(&tbl).is_ok());

        let interns = crate::jir::interns::Interns::default();
        for input in [0, 7] {
            let set = vec![(
                mires_interp::Value::from_int(
                    input as u32 as u128,
                    mires_interp::IntWidth::W32,
                    true,
                ),
                None,
            )];
            let verdict = crate::lower::ssa::check::compare_funcs(
                &before,
                &after,
                &tbl,
                &interns,
                &std::collections::BTreeMap::new(),
                &set,
                100,
            );
            assert!(
                matches!(verdict, crate::lower::ssa::check::Verdict::Agree),
                "interp verdict for {input}: {verdict:?}"
            );
        }
    }

    #[test]
    fn multi_variant_enum_needs_clone_deref_store_escapes_cleanly() {
        let mut tbl = table();
        let pair_ty = TypeId(10);
        tbl.insert(descriptor(
            pair_ty,
            TypeKind::Tuple(vec![I32, I32]),
            js(pair_ty, Vec::new(), true),
        ));
        let enum_ty = TypeId(11);
        let mut enum_js = js(enum_ty, Vec::new(), true);
        enum_js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        tbl.insert(descriptor(
            enum_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 84,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(0),
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(1),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: pair_ty,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            enum_js,
        ));
        let ref_enum_ty = TypeId(12);
        tbl.insert(descriptor(
            ref_enum_ty,
            TypeKind::Reference {
                pointee: enum_ty,
                mutable: true,
            },
            js(ref_enum_ty, Vec::new(), false),
        ));

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 85,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let arg = b.param(I32, NO_ORIGIN);
        let pair = b.op(
            entry,
            OpKind::Aggregate {
                ty: pair_ty,
                variant: 0,
                active_field: None,
                fields: vec![arg, arg],
            },
            pair_ty,
            NO_ORIGIN,
        );
        let x = b.op(
            entry,
            OpKind::Aggregate {
                ty: enum_ty,
                variant: 1,
                active_field: None,
                fields: vec![pair],
            },
            enum_ty,
            NO_ORIGIN,
        );
        let r = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(x),
                path: Vec::new(),
                mutable: true,
            },
            ref_enum_ty,
            NO_ORIGIN,
        );
        let y = b.op(entry, OpKind::Deref(r), enum_ty, NO_ORIGIN);
        let z = b.op(
            entry,
            OpKind::Aggregate {
                ty: enum_ty,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            enum_ty,
            NO_ORIGIN,
        );
        b.effect(entry, OpKind::StoreThrough { ptr: r, v: z }, NO_ORIGIN);
        let d = b.op(entry, OpKind::Discriminant(y), I32, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(d)));

        let mut func = b.finish();
        let stats = run(&mut func, &tbl);
        assert_eq!(stats.scalarized, 0);
        assert!(stats.escaped >= 1);
        assert!(func.verify(&tbl).is_ok());
    }

    #[test]
    fn invoke_scalarizes_non_unwind_nodes_and_escapes_unwind_crossing_nodes() {
        let tbl = table();
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 86,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32, I32],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let normal = b.block();
        let unwind = b.block();
        let a = b.param(I32, NO_ORIGIN);
        let c = b.param(I32, NO_ORIGIN);

        // `local_pair` does NOT cross the unwind edge (only used before Invoke and in `normal`).
        let local_pair = b.op(
            entry,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![a, c],
            },
            PAIR,
            NO_ORIGIN,
        );
        // `unwind_pair` IS read inside `unwind`, so it MUST escape across the unwind edge.
        let unwind_pair = b.op(
            entry,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![c, a],
            },
            PAIR,
            NO_ORIGIN,
        );
        let call_res = b.invoke_op(
            entry,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 999,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            NO_ORIGIN,
            BlockTarget::bare(normal),
            BlockTarget::bare(unwind),
        );
        let f0 = b.op(
            normal,
            OpKind::Field {
                base: local_pair,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let sum = b.op(
            normal,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: f0,
                r: call_res,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(normal, RTerm::Return(Some(sum)));

        let uf0 = b.op(
            unwind,
            OpKind::Field {
                base: unwind_pair,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(unwind, RTerm::Throw(Some(uf0)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre-pea verify");
        let stats = run(&mut func, &tbl);
        assert_eq!(stats.objects, 2, "both pairs discovered: {stats:?}");
        assert_eq!(
            stats.scalarized, 1,
            "local_pair must scalarize despite Invoke: {stats:?}"
        );
        assert_eq!(
            stats.escaped, 1,
            "unwind_pair crossing unwind edge must escape: {stats:?}"
        );
        func.verify(&tbl).expect("post-pea verify with Invoke");
        assert!(
            func.blocks[unwind].params.is_empty(),
            "dead virtual node must not add block params to unwind block"
        );
    }

    #[test]
    fn whole_copy_struct_swap_scalarizes_and_preserves_semantics() {
        let tbl = table();
        let interns = crate::jir::Interns::default();
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 87,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![I32, I32],
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let x = b.param(I32, NO_ORIGIN);
        let y = b.param(I32, NO_ORIGIN);
        let p1 = b.op(
            entry,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![x, y],
            },
            PAIR,
            NO_ORIGIN,
        );
        let p2 = b.op(
            entry,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![y, x],
            },
            PAIR,
            NO_ORIGIN,
        );
        let r1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p1),
                path: Vec::new(),
                mutable: true,
            },
            REF,
            NO_ORIGIN,
        );
        let r2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(p2),
                path: Vec::new(),
                mutable: true,
            },
            REF,
            NO_ORIGIN,
        );
        let tmp = b.op(entry, OpKind::Deref(r1), PAIR, NO_ORIGIN);
        let v2 = b.op(entry, OpKind::Deref(r2), PAIR, NO_ORIGIN);
        b.effect(entry, OpKind::StoreThrough { ptr: r1, v: v2 }, NO_ORIGIN);
        b.effect(entry, OpKind::StoreThrough { ptr: r2, v: tmp }, NO_ORIGIN);
        let a0 = b.op(
            entry,
            OpKind::Field {
                base: p1,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let b0 = b.op(
            entry,
            OpKind::Field {
                base: p2,
                variant: None,
                field: 0,
            },
            I32,
            NO_ORIGIN,
        );
        let diff = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: a0,
                r: b0,
                ty: I32,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(diff)));

        let before = b.finish();
        before.verify(&tbl).expect("pre-pea verify");
        let mut after = before.clone();
        let stats = run(&mut after, &tbl);
        assert!(
            stats.scalarized >= 2,
            "swap pairs must scalarize: {stats:?}"
        );
        assert_eq!(stats.escaped, 0, "no pair should escape: {stats:?}");
        after.verify(&tbl).expect("post-pea verify");
        assert!(
            !after
                .blocks
                .iter()
                .flat_map(|blk| blk.all_ops())
                .any(|op| matches!(
                    op.kind,
                    OpKind::Aggregate { .. } | OpKind::StoreThrough { .. }
                )),
            "all aggregates and StoreThrough ops must vanish"
        );
        for (lv, rv) in [(10i32, 3i32), (-7, 42), (0, 0)] {
            let args = vec![
                (
                    mires_interp::Value::from_int(
                        lv as u32 as u128,
                        mires_interp::IntWidth::W32,
                        true,
                    ),
                    None,
                ),
                (
                    mires_interp::Value::from_int(
                        rv as u32 as u128,
                        mires_interp::IntWidth::W32,
                        true,
                    ),
                    None,
                ),
            ];
            let verdict = crate::lower::ssa::check::compare_funcs(
                &before,
                &after,
                &tbl,
                &interns,
                &std::collections::BTreeMap::new(),
                &args,
                100,
            );
            assert!(
                matches!(verdict, crate::lower::ssa::check::Verdict::Agree),
                "swap verdict mismatch for ({lv}, {rv}): {verdict:?}"
            );
        }
    }

    #[test]
    fn depth_two_field_borrow_scalarizes_when_exclusive_and_escapes_when_shared() {
        const OUTER: TypeId = TypeId(20);
        const REF_I32: TypeId = TypeId(21);
        let mut tbl = table();
        let outer_field = FieldDescriptor {
            key: FieldKey::Index(0),
            ty: PAIR,
            offset: 0,
        };
        tbl.insert(descriptor(
            OUTER,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 88,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![outer_field]),
                    meta: StructMeta::default(),
                },
            },
            js(OUTER, Vec::new(), true),
        ));
        tbl.insert(descriptor(
            REF_I32,
            TypeKind::Reference {
                pointee: I32,
                mutable: true,
            },
            js(REF_I32, Vec::new(), false),
        ));

        let build = |also_read_inner: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 89 + u64::from(also_read_inner),
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![I32, I32],
                    result: I32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let a = b.param(I32, NO_ORIGIN);
            let c = b.param(I32, NO_ORIGIN);
            let inner = b.op(
                entry,
                OpKind::Aggregate {
                    ty: PAIR,
                    variant: 0,
                    active_field: None,
                    fields: vec![a, c],
                },
                PAIR,
                NO_ORIGIN,
            );
            let outer = b.op(
                entry,
                OpKind::Aggregate {
                    ty: OUTER,
                    variant: 0,
                    active_field: None,
                    fields: vec![inner],
                },
                OUTER,
                NO_ORIGIN,
            );
            let r = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(outer),
                    path: vec![
                        Proj::Field { field: 0, ty: PAIR },
                        Proj::Field { field: 1, ty: I32 },
                    ],
                    mutable: true,
                },
                REF_I32,
                NO_ORIGIN,
            );
            b.effect(entry, OpKind::StoreThrough { ptr: r, v: a }, NO_ORIGIN);
            let read_back = b.op(entry, OpKind::Deref(r), I32, NO_ORIGIN);
            let out = if also_read_inner {
                let old_inner_f1 = b.op(
                    entry,
                    OpKind::Field {
                        base: inner,
                        variant: None,
                        field: 1,
                    },
                    I32,
                    NO_ORIGIN,
                );
                b.op(
                    entry,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: read_back,
                        r: old_inner_f1,
                        ty: I32,
                    },
                    I32,
                    NO_ORIGIN,
                )
            } else {
                read_back
            };
            b.terminate(entry, RTerm::Return(Some(out)));
            b.finish()
        };

        // Exclusive inner: both inner and outer scalarize cleanly and match interpreter semantics.
        let interns = crate::jir::Interns::default();
        let before_ex = build(false);
        let mut after_ex = before_ex.clone();
        let stats_ex = run(&mut after_ex, &tbl);
        assert_eq!(stats_ex.scalarized, 2, "{stats_ex:?}");
        assert_eq!(stats_ex.escaped, 0, "{stats_ex:?}");
        after_ex.verify(&tbl).expect("exclusive depth-2 verify");
        let args = vec![
            (
                mires_interp::Value::from_int(7, mires_interp::IntWidth::W32, true),
                None,
            ),
            (
                mires_interp::Value::from_int(99, mires_interp::IntWidth::W32, true),
                None,
            ),
        ];
        assert!(matches!(
            crate::lower::ssa::check::compare_funcs(
                &before_ex,
                &after_ex,
                &tbl,
                &interns,
                &std::collections::BTreeMap::new(),
                &args,
                100
            ),
            crate::lower::ssa::check::Verdict::Agree
        ));

        // Shared inner read after mutation through outer: MUST escape to preserve value semantics.
        let mut after_sh = build(true);
        let stats_sh = run(&mut after_sh, &tbl);
        assert_eq!(stats_sh.scalarized, 0, "{stats_sh:?}");
        assert_eq!(stats_sh.escaped, 2, "{stats_sh:?}");
        after_sh.verify(&tbl).expect("shared depth-2 verify");
    }

    #[test]
    fn forward_slice_views_decomposes_const_and_dynamic_u8_array_deref() {
        use crate::jir::semantic::{BinaryOp, CastKind, ConstTree};

        const U8: TypeId = TypeId(30);
        const U32: TypeId = TypeId(31);
        const SLICE_U8: TypeId = TypeId(32);
        const REF_SLICE_U8: TypeId = TypeId(33);
        const RAW_U8: TypeId = TypeId(34);
        const REF_U8: TypeId = TypeId(35);
        const ARR4_U8: TypeId = TypeId(36);
        const RAW_ARR4: TypeId = TypeId(37);
        const REF_ARR4: TypeId = TypeId(38);
        const RAW_SLICE_U8: TypeId = TypeId(39);

        let mut tbl = table();
        let int_desc = |id: TypeId, bits: u32| {
            let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
            let mut d = descriptor(
                id,
                TypeKind::Integer {
                    signed: false,
                    width,
                },
                js(id, Vec::new(), false),
            );
            let bytes = u64::from(width.bytes());
            d.layout = LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).unwrap());
            d.js.shape = JsShape::Int(crate::jir::types::IntFacts {
                signed: false,
                width,
            });
            d
        };
        tbl.insert(int_desc(U8, 8));
        tbl.insert(int_desc(U32, 32));
        tbl.insert(descriptor(
            SLICE_U8,
            TypeKind::Slice(U8),
            js(SLICE_U8, Vec::new(), true),
        ));
        tbl.insert(descriptor(
            REF_SLICE_U8,
            TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            js(REF_SLICE_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            RAW_SLICE_U8,
            TypeKind::RawPointer {
                pointee: SLICE_U8,
                mutable: false,
            },
            js(RAW_SLICE_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            RAW_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            js(RAW_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_U8,
            TypeKind::Reference {
                pointee: U8,
                mutable: false,
            },
            js(REF_U8, Vec::new(), false),
        ));
        let mut arr4_d = descriptor(
            ARR4_U8,
            TypeKind::Array {
                element: U8,
                length: 4,
            },
            js(ARR4_U8, Vec::new(), true),
        );
        arr4_d.layout = LayoutFacts::sized(4, std::num::NonZeroU64::MIN);
        tbl.insert(arr4_d);
        tbl.insert(descriptor(
            RAW_ARR4,
            TypeKind::RawPointer {
                pointee: ARR4_U8,
                mutable: false,
            },
            js(RAW_ARR4, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_ARR4,
            TypeKind::Reference {
                pointee: ARR4_U8,
                mutable: false,
            },
            js(REF_ARR4, Vec::new(), false),
        ));

        for dynamic_offset in [false, true] {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: if dynamic_offset { 71 } else { 70 },
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![REF_SLICE_U8, U32],
                    result: U8,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let slice = b.param(REF_SLICE_U8, NO_ORIGIN);
            let dyn_off = b.param(U32, NO_ORIGIN);
            let raw_s = b.op(
                entry,
                OpKind::RawView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                RAW_SLICE_U8,
                NO_ORIGIN,
            );
            let base_p = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_s,
                    from: RAW_SLICE_U8,
                    to: RAW_U8,
                },
                RAW_U8,
                NO_ORIGIN,
            );
            let off_val = if dynamic_offset {
                dyn_off
            } else {
                b.op(
                    entry,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 2,
                        width: IntWidth::W32,
                    }),
                    U32,
                    NO_ORIGIN,
                )
            };
            let shifted = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base_p,
                    r: off_val,
                    ty: RAW_U8,
                },
                RAW_U8,
                NO_ORIGIN,
            );
            let c4 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                U32,
                NO_ORIGIN,
            );
            let sv = b.op(
                entry,
                OpKind::SliceView {
                    ptr: shifted,
                    len: c4,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let sv_raw = b.op(
                entry,
                OpKind::RawView {
                    root: Root::Value(sv),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                RAW_SLICE_U8,
                NO_ORIGIN,
            );
            let arr_ptr = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: sv_raw,
                    from: RAW_SLICE_U8,
                    to: RAW_ARR4,
                },
                RAW_ARR4,
                NO_ORIGIN,
            );
            let arr_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(arr_ptr),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                REF_ARR4,
                NO_ORIGIN,
            );
            let arr_val = b.op(entry, OpKind::Deref(arr_ref), ARR4_U8, NO_ORIGIN);
            let elem_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(arr_val),
                    path: vec![Proj::ConstantIndex {
                        offset: 3,
                        min_length: 4,
                        from_end: false,
                    }],
                    mutable: false,
                },
                REF_U8,
                NO_ORIGIN,
            );
            let out = b.op(entry, OpKind::Deref(elem_ref), U8, NO_ORIGIN);
            b.terminate(entry, RTerm::Return(Some(out)));
            let mut func = b.finish();
            func.verify(&tbl).expect("pre-func verify");

            run(&mut func, &tbl);
            func.verify(&tbl).expect("post-func verify");

            // The `[u8; 4]` `Deref(arr_ref)` must be decomposed into direct byte `BorrowView`s
            // off `slice`, with ZERO `Deref` producing `ARR4_U8` remaining.
            let has_arr_deref = func.blocks[entry].plain_ops.iter().any(|op| {
                matches!(op.kind, OpKind::Deref(_))
                    && op.result.is_some_and(|r| func.values[r].ty == ARR4_U8)
            });
            assert!(
                !has_arr_deref,
                "expected [u8; 4] Deref decomposition (dynamic={dynamic_offset})"
            );
            let direct_byte_borrows = func.blocks[entry]
                .plain_ops
                .iter()
                .filter(|op| {
                    matches!(
                        &op.kind,
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            mutable: false,
                        } if *r == slice
                            && path.len() == 2
                            && matches!(path[0], Proj::Deref)
                            && if dynamic_offset {
                                matches!(path[1], Proj::Index(_))
                            } else {
                                matches!(path[1], Proj::ConstantIndex { .. })
                            }
                    )
                })
                .count();
            assert_eq!(
                direct_byte_borrows, 4,
                "expected 4 direct byte BorrowViews off src slice (dynamic={dynamic_offset})"
            );
        }
    }

    #[test]
    fn forward_slice_views_prefers_exact_u8_ref_over_peeled_newtype_u8_ref() {
        // Regression test for `crates/miniz_oxide` `opt/sroa: JIR-R deref` verifier failure:
        // If `TypeTable` contains `&Newtype(u8)` (e.g. `&MaybeUninit<u8>`, whose `peeled` type
        // is `u8`) with a lower `TypeId` than `&u8`, `find_imm_u8_ref_ty` must still select exact
        // `&u8` so `Deref(BorrowView)` returning `u8` passes `Func::verify`.
        use crate::jir::semantic::{CastKind, ConstTree};

        const NEWTYPE_U8: TypeId = TypeId(28);
        const REF_NEWTYPE_U8: TypeId = TypeId(29);
        const U8: TypeId = TypeId(30);
        const U32: TypeId = TypeId(31);
        const SLICE_U8: TypeId = TypeId(32);
        const REF_SLICE_U8: TypeId = TypeId(33);
        const RAW_U8: TypeId = TypeId(34);
        const REF_U8: TypeId = TypeId(35);
        const ARR4_U8: TypeId = TypeId(36);
        const RAW_ARR4: TypeId = TypeId(37);
        const REF_ARR4: TypeId = TypeId(38);
        const RAW_SLICE_U8: TypeId = TypeId(39);

        let mut tbl = table();
        let int_desc = |id: TypeId, bits: u32| {
            let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
            let mut d = descriptor(
                id,
                TypeKind::Integer {
                    signed: false,
                    width,
                },
                js(id, Vec::new(), false),
            );
            let bytes = u64::from(width.bytes());
            d.layout = LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).unwrap());
            d.js.shape = JsShape::Int(crate::jir::types::IntFacts {
                signed: false,
                width,
            });
            d
        };
        tbl.insert(int_desc(U8, 8));
        tbl.insert(int_desc(U32, 32));
        // Transparent newtype wrapping `u8`, inserted at lower TypeIds than `REF_U8`.
        let mut nt_desc = descriptor(
            NEWTYPE_U8,
            TypeKind::Tuple(vec![U8]),
            js(U8, Vec::new(), false),
        );
        nt_desc.layout = LayoutFacts::sized(1, std::num::NonZeroU64::MIN);
        tbl.insert(nt_desc);
        tbl.insert(descriptor(
            REF_NEWTYPE_U8,
            TypeKind::Reference {
                pointee: NEWTYPE_U8,
                mutable: false,
            },
            js(REF_NEWTYPE_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            SLICE_U8,
            TypeKind::Slice(U8),
            js(SLICE_U8, Vec::new(), true),
        ));
        tbl.insert(descriptor(
            REF_SLICE_U8,
            TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            js(REF_SLICE_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            RAW_SLICE_U8,
            TypeKind::RawPointer {
                pointee: SLICE_U8,
                mutable: false,
            },
            js(RAW_SLICE_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            RAW_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            js(RAW_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_U8,
            TypeKind::Reference {
                pointee: U8,
                mutable: false,
            },
            js(REF_U8, Vec::new(), false),
        ));
        let mut arr4_d = descriptor(
            ARR4_U8,
            TypeKind::Array {
                element: U8,
                length: 4,
            },
            js(ARR4_U8, Vec::new(), true),
        );
        arr4_d.layout = LayoutFacts::sized(4, std::num::NonZeroU64::MIN);
        tbl.insert(arr4_d);
        tbl.insert(descriptor(
            RAW_ARR4,
            TypeKind::RawPointer {
                pointee: ARR4_U8,
                mutable: false,
            },
            js(RAW_ARR4, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_ARR4,
            TypeKind::Reference {
                pointee: ARR4_U8,
                mutable: false,
            },
            js(REF_ARR4, Vec::new(), false),
        ));

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 72,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![REF_SLICE_U8],
                result: U8,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE_U8, NO_ORIGIN);
        let raw_s = b.op(
            entry,
            OpKind::RawView {
                root: Root::Value(slice),
                path: vec![Proj::Deref],
                mutable: false,
            },
            RAW_SLICE_U8,
            NO_ORIGIN,
        );
        let base_p = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_s,
                from: RAW_SLICE_U8,
                to: RAW_U8,
            },
            RAW_U8,
            NO_ORIGIN,
        );
        let c4 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let sv = b.op(
            entry,
            OpKind::SliceView {
                ptr: base_p,
                len: c4,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let sv_raw = b.op(
            entry,
            OpKind::RawView {
                root: Root::Value(sv),
                path: vec![Proj::Deref],
                mutable: false,
            },
            RAW_SLICE_U8,
            NO_ORIGIN,
        );
        let arr_ptr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: sv_raw,
                from: RAW_SLICE_U8,
                to: RAW_ARR4,
            },
            RAW_ARR4,
            NO_ORIGIN,
        );
        let arr_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr_ptr),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_ARR4,
            NO_ORIGIN,
        );
        let arr_val = b.op(entry, OpKind::Deref(arr_ref), ARR4_U8, NO_ORIGIN);
        let elem_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr_val),
                path: vec![Proj::ConstantIndex {
                    offset: 1,
                    min_length: 4,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U8,
            NO_ORIGIN,
        );
        let out = b.op(entry, OpKind::Deref(elem_ref), U8, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(out)));
        let mut func = b.finish();
        func.verify(&tbl).expect("pre-func verify");

        run(&mut func, &tbl);
        func.verify(&tbl)
            .expect("post-func verify must not pick &Newtype(u8) for u8 Deref");
        assert!(
            func.blocks[entry].plain_ops.iter().all(|op| {
                !matches!(op.kind, OpKind::BorrowView { .. })
                    || op
                        .result
                        .is_none_or(|r| func.values[r].ty != REF_NEWTYPE_U8)
            }),
            "BorrowView must use exact &u8 rather than &Newtype(u8)"
        );
    }

    #[test]
    fn decompose_byte_ptr_stores_splits_u32_and_array_writes_into_u8_stores() {
        use crate::jir::semantic::CastKind;

        const U8: TypeId = TypeId(40);
        const U32: TypeId = TypeId(41);
        const RAW_MUT_U8: TypeId = TypeId(42);
        const RAW_MUT_ARR2: TypeId = TypeId(43);
        const ARR2_U32: TypeId = TypeId(44);
        const UNIT: TypeId = TypeId(45);

        let mut tbl = table();
        let mk_u = |id: TypeId, bits: u32| {
            let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
            let mut d = descriptor(
                id,
                TypeKind::Integer {
                    signed: false,
                    width,
                },
                js(id, Vec::new(), false),
            );
            d.layout = LayoutFacts::sized(u64::from(width.bytes()), std::num::NonZeroU64::MIN);
            d.js.shape = JsShape::Int(crate::jir::types::IntFacts {
                signed: false,
                width,
            });
            d
        };
        tbl.insert(mk_u(U8, 8));
        tbl.insert(mk_u(U32, 32));
        tbl.insert(descriptor(
            RAW_MUT_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: true,
            },
            js(RAW_MUT_U8, Vec::new(), false),
        ));
        let mut arr2 = descriptor(
            ARR2_U32,
            TypeKind::Array {
                element: U32,
                length: 2,
            },
            js(ARR2_U32, Vec::new(), true),
        );
        arr2.layout = LayoutFacts::sized(8, std::num::NonZeroU64::MIN);
        tbl.insert(arr2);
        tbl.insert(descriptor(
            RAW_MUT_ARR2,
            TypeKind::RawPointer {
                pointee: ARR2_U32,
                mutable: true,
            },
            js(RAW_MUT_ARR2, Vec::new(), false),
        ));
        let mut unit_d = descriptor(
            UNIT,
            TypeKind::Tuple(Vec::new()),
            js(UNIT, Vec::new(), false),
        );
        unit_d.layout = LayoutFacts::zst();
        tbl.insert(unit_d);

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 72,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![RAW_MUT_U8, U32, U32],
                result: UNIT,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let bp = b.param(RAW_MUT_U8, NO_ORIGIN);
        let lo = b.param(U32, NO_ORIGIN);
        let hi = b.param(U32, NO_ORIGIN);
        let arr = b.op(
            entry,
            OpKind::Aggregate {
                ty: ARR2_U32,
                variant: 0,
                active_field: None,
                fields: vec![lo, hi],
            },
            ARR2_U32,
            NO_ORIGIN,
        );
        let dst = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: bp,
                from: RAW_MUT_U8,
                to: RAW_MUT_ARR2,
            },
            RAW_MUT_ARR2,
            NO_ORIGIN,
        );
        b.effect(entry, OpKind::StoreThrough { ptr: dst, v: arr }, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(None));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre verify");
        run(&mut func, &tbl);
        func.verify(&tbl).expect("post verify");

        let byte_stores = func.blocks[entry]
            .plain_ops
            .iter()
            .filter(
                |op| matches!(op.kind, OpKind::StoreThrough { v, .. } if func.values[v].ty == U8),
            )
            .count();
        let arr_stores = func.blocks[entry]
            .plain_ops
            .iter()
            .filter(|op| {
                matches!(op.kind, OpKind::StoreThrough { v, .. } if func.values[v].ty == ARR2_U32)
            })
            .count();
        assert_eq!(byte_stores, 8, "expected 8 LE u8 byte stores for [u32; 2]");
        assert_eq!(arr_stores, 0, "array StoreThrough must be decomposed");

        // Adversarial: when the cast `*mut u32` pointer has another surviving use (e.g. returned
        // or transmuted into `Box<u32>`), we must NOT decompose `*raw = v` into byte stores on `bp`
        // because doing so introduces raw byte aliasing against the live typed pointer.
        const RAW_MUT_U32: TypeId = TypeId(46);
        tbl.insert(descriptor(
            RAW_MUT_U32,
            TypeKind::RawPointer {
                pointee: U32,
                mutable: true,
            },
            js(RAW_MUT_U32, Vec::new(), false),
        ));
        let mut b2 = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 73,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![RAW_MUT_U8, U32],
                result: RAW_MUT_U32,
            },
        );
        let bp2 = b2.param(RAW_MUT_U8, NO_ORIGIN);
        let val2 = b2.param(U32, NO_ORIGIN);
        let raw2 = b2.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: bp2,
                from: RAW_MUT_U8,
                to: RAW_MUT_U32,
            },
            RAW_MUT_U32,
            NO_ORIGIN,
        );
        b2.effect(
            entry,
            OpKind::StoreThrough { ptr: raw2, v: val2 },
            NO_ORIGIN,
        );
        b2.terminate(entry, RTerm::Return(Some(raw2)));

        let mut func2 = b2.finish();
        func2.verify(&tbl).expect("pre verify 2");
        run(&mut func2, &tbl);
        func2.verify(&tbl).expect("post verify 2");

        let byte_stores2 = func2.blocks[entry]
            .plain_ops
            .iter()
            .filter(
                |op| matches!(op.kind, OpKind::StoreThrough { v, .. } if func2.values[v].ty == U8),
            )
            .count();
        let u32_stores2 = func2.blocks[entry]
            .plain_ops
            .iter()
            .filter(
                |op| matches!(op.kind, OpKind::StoreThrough { v, .. } if func2.values[v].ty == U32),
            )
            .count();
        assert_eq!(
            byte_stores2, 0,
            "live typed cast pointer must not be decomposed into aliasing byte stores"
        );
        assert_eq!(u32_stores2, 1, "typed u32 StoreThrough must stay intact");
    }

    #[test]
    fn shrink_prefix_cast_arrays_handles_wrapper_and_refuses_ptr_metadata() {
        use crate::jir::semantic::{CastKind, ConstTree, UnaryOp};

        const U8: TypeId = TypeId(50);
        const ARR40: TypeId = TypeId(51);
        const ARR10: TypeId = TypeId(52);
        const BUF_WRAP: TypeId = TypeId(53);
        const RAW_BUF: TypeId = TypeId(54);
        const RAW_ARR10: TypeId = TypeId(55);
        const REF_ARR10: TypeId = TypeId(56);
        const U32: TypeId = TypeId(57);
        const SLICE_U8: TypeId = TypeId(58);
        const REF_SLICE_U8: TypeId = TypeId(59);

        let mut tbl = table();
        let mut d_u8 = descriptor(
            U8,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            js(U8, Vec::new(), false),
        );
        d_u8.js.shape = JsShape::Int(crate::jir::types::IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        tbl.insert(d_u8);
        let mut d_u32 = descriptor(
            U32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            js(U32, Vec::new(), false),
        );
        d_u32.js.shape = JsShape::Int(crate::jir::types::IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        tbl.insert(d_u32);
        tbl.insert(descriptor(
            ARR40,
            TypeKind::Array {
                element: U8,
                length: 40,
            },
            js(ARR40, Vec::new(), true),
        ));
        tbl.insert(descriptor(
            ARR10,
            TypeKind::Array {
                element: U8,
                length: 10,
            },
            js(ARR10, Vec::new(), true),
        ));
        let wrap_fields = vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: ARR40,
            offset: 0,
        }];
        tbl.insert(descriptor(
            BUF_WRAP,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 53,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(wrap_fields),
                    meta: StructMeta::default(),
                },
            },
            js(BUF_WRAP, Vec::new(), true),
        ));
        tbl.insert(descriptor(
            RAW_BUF,
            TypeKind::RawPointer {
                pointee: ARR40,
                mutable: true,
            },
            js(RAW_BUF, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            RAW_ARR10,
            TypeKind::RawPointer {
                pointee: ARR10,
                mutable: true,
            },
            js(RAW_ARR10, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_ARR10,
            TypeKind::Reference {
                pointee: ARR10,
                mutable: true,
            },
            js(REF_ARR10, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            SLICE_U8,
            TypeKind::Slice(U8),
            js(SLICE_U8, Vec::new(), true),
        ));
        tbl.insert(descriptor(
            REF_SLICE_U8,
            TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            js(REF_SLICE_U8, Vec::new(), false),
        ));

        let build = |observe_len: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: if observe_len { 74 } else { 73 },
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 0,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: Vec::new(),
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let zero = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                U8,
                NO_ORIGIN,
            );
            let arr = b.op(
                entry,
                OpKind::Repeat { v: zero, count: 40 },
                ARR40,
                NO_ORIGIN,
            );
            let buf = b.op(
                entry,
                OpKind::Aggregate {
                    ty: BUF_WRAP,
                    variant: 0,
                    active_field: None,
                    fields: vec![arr],
                },
                BUF_WRAP,
                NO_ORIGIN,
            );
            let raw_f = b.op(
                entry,
                OpKind::RawView {
                    root: Root::Value(buf),
                    path: vec![Proj::Field {
                        field: 0,
                        ty: ARR40,
                    }],
                    mutable: true,
                },
                RAW_BUF,
                NO_ORIGIN,
            );
            let raw10 = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_f,
                    from: RAW_BUF,
                    to: RAW_ARR10,
                },
                RAW_ARR10,
                NO_ORIGIN,
            );
            let _ref10 = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(raw10),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                REF_ARR10,
                NO_ORIGIN,
            );
            let out = if observe_len {
                let sl = b.op(
                    entry,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: raw_f,
                        from: RAW_BUF,
                        to: REF_SLICE_U8,
                    },
                    REF_SLICE_U8,
                    NO_ORIGIN,
                );
                b.op(
                    entry,
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: sl,
                        ty: REF_SLICE_U8,
                    },
                    U32,
                    NO_ORIGIN,
                )
            } else {
                b.op(
                    entry,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 10,
                        width: IntWidth::W32,
                    }),
                    U32,
                    NO_ORIGIN,
                )
            };
            b.terminate(entry, RTerm::Return(Some(out)));
            b.finish()
        };

        // Positive case: wrapper over `[u8; 40]` cast only to `&mut [u8; 10]` shrinks to 10
        // and rewrites `&mut *raw10` directly to `BorrowView(buf, [])`.
        let mut f_ok = build(false);
        f_ok.verify(&tbl).expect("pre ok verify");
        run(&mut f_ok, &tbl);
        f_ok.verify(&tbl).expect("post ok verify");
        assert!(
            f_ok.blocks[FuncBuilder::ENTRY].plain_ops.iter().any(|op| {
                matches!(op.kind, OpKind::Repeat { count: 10, .. })
                    && op.result.is_some_and(|r| f_ok.values[r].ty == ARR10)
            }),
            "expected wrapped [u8; 40] buffer to shrink to [u8; 10]"
        );
        assert!(
            f_ok.blocks[FuncBuilder::ENTRY].plain_ops.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: true,
                    } if path.is_empty() && f_ok.values[*r].ty == ARR10
                )
            }),
            "expected direct BorrowView(buf, []) eliminating __rt.array_ref"
        );

        // Negative case: full length observed via PointerCoercion + PtrMetadata must refuse.
        let mut f_refuse = build(true);
        f_refuse.verify(&tbl).expect("pre refuse verify");
        run(&mut f_refuse, &tbl);
        f_refuse.verify(&tbl).expect("post refuse verify");
        assert!(
            !f_refuse.blocks[FuncBuilder::ENTRY]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Repeat { count: 10, .. })),
            "must refuse shrinking when full length is observed via PtrMetadata"
        );
    }

    #[test]
    fn upgrade_local_raw_ptrs_upgrades_deref_store_and_refuses_ptr_to_int() {
        use crate::jir::semantic::CastKind;

        const RAW_MUT_PAIR: TypeId = TypeId(60);
        const USIZE: TypeId = TypeId(61);
        const MUT_REF_PAIR: TypeId = TypeId(62);

        let mut tbl = table();
        tbl.insert(descriptor(
            MUT_REF_PAIR,
            TypeKind::Reference {
                pointee: PAIR,
                mutable: true,
            },
            js(MUT_REF_PAIR, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            RAW_MUT_PAIR,
            TypeKind::RawPointer {
                pointee: PAIR,
                mutable: true,
            },
            js(RAW_MUT_PAIR, Vec::new(), false),
        ));
        let mut d_usize = descriptor(
            USIZE,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            js(USIZE, Vec::new(), false),
        );
        d_usize.js.shape = JsShape::Int(crate::jir::types::IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        tbl.insert(d_usize);

        let build = |expose_addr: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: if expose_addr { 76 } else { 75 },
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![MUT_REF_PAIR, PAIR],
                    result: USIZE,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let r_pair = b.param(MUT_REF_PAIR, NO_ORIGIN);
            let new_val = b.param(PAIR, NO_ORIGIN);
            let raw = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: r_pair,
                    from: MUT_REF_PAIR,
                    to: RAW_MUT_PAIR,
                },
                RAW_MUT_PAIR,
                NO_ORIGIN,
            );
            b.effect(
                entry,
                OpKind::StoreThrough {
                    ptr: raw,
                    v: new_val,
                },
                NO_ORIGIN,
            );
            let out = if expose_addr {
                b.op(
                    entry,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: raw,
                        from: RAW_MUT_PAIR,
                        to: USIZE,
                    },
                    USIZE,
                    NO_ORIGIN,
                )
            } else {
                b.op(
                    entry,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    USIZE,
                    NO_ORIGIN,
                )
            };
            b.terminate(entry, RTerm::Return(Some(out)));
            b.finish()
        };

        let mut f_ok = build(false);
        run(&mut f_ok, &tbl);
        f_ok.verify(&tbl).expect("upgraded raw ptr verify");
        assert!(
            f_ok.blocks[FuncBuilder::ENTRY].plain_ops.iter().all(|op| {
                !matches!(
                    op.kind,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        ..
                    }
                )
            }),
            "Cast(&mut Pair -> *mut Pair) feeding only StoreThrough must upgrade to &mut Pair"
        );

        let mut f_refuse = build(true);
        run(&mut f_refuse, &tbl);
        f_refuse.verify(&tbl).expect("refused raw ptr verify");
        assert!(
            f_refuse.blocks[FuncBuilder::ENTRY]
                .plain_ops
                .iter()
                .any(|op| matches!(
                    op.kind,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        ..
                    }
                )),
            "must refuse upgrading *mut Pair when PointerExposeProvenance observes raw address"
        );
    }

    #[test]
    fn copy_elide_handles_option_take_fieldless_move_and_refuses_loop_hazard() {
        const HOLDER: TypeId = TypeId(80);
        const REF_HOLDER: TypeId = TypeId(81);
        const OPT_PAIR: TypeId = TypeId(82);
        const REF_OPT: TypeId = TypeId(83);
        const MUT_OPT: TypeId = TypeId(84);
        const BOOL_TY: TypeId = TypeId(85);

        let mut tbl = table();
        tbl.insert(descriptor(
            BOOL_TY,
            TypeKind::Bool,
            js(BOOL_TY, Vec::new(), false),
        ));
        let mut opt_js = js(OPT_PAIR, Vec::new(), false);
        opt_js.needs_clone = true;
        opt_js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        tbl.set_specialized_enum_repr(
            OPT_PAIR,
            mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        tbl.insert(descriptor(
            OPT_PAIR,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 82,
                },
                args: vec![PAIR],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(0),
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(1),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: PAIR,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            opt_js,
        ));
        let holder_fields = vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: OPT_PAIR,
            offset: 0,
        }];
        tbl.insert(descriptor(
            HOLDER,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 80,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(holder_fields),
                    meta: StructMeta::default(),
                },
            },
            js(HOLDER, Vec::new(), true),
        ));
        tbl.insert(descriptor(
            REF_HOLDER,
            TypeKind::Reference {
                pointee: HOLDER,
                mutable: true,
            },
            js(REF_HOLDER, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_OPT,
            TypeKind::Reference {
                pointee: OPT_PAIR,
                mutable: false,
            },
            js(REF_OPT, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            MUT_OPT,
            TypeKind::Reference {
                pointee: OPT_PAIR,
                mutable: true,
            },
            js(MUT_OPT, Vec::new(), false),
        ));

        // Test 1: Same-block `Option::take()` with TWO distinct BorrowViews (`p1: &Opt`,
        // `p2: &mut Opt`), a dead `Drop(old, None)`, AND a `Copy` of a moved `None` aggregate
        // (regression check against `UseAfterMove`), plus a follow-up `Copy(Some_payload)`.
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 77,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![REF_HOLDER],
                result: PAIR,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let h = b.param(REF_HOLDER, NO_ORIGIN);
        let none0 = b.op(
            entry,
            OpKind::Aggregate {
                ty: OPT_PAIR,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            OPT_PAIR,
            NO_ORIGIN,
        );
        let none_moved = b.op(entry, OpKind::Move(none0), OPT_PAIR, NO_ORIGIN);
        let none_copy = b.op(entry, OpKind::Copy(none_moved), OPT_PAIR, NO_ORIGIN);
        let p1 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(h),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: OPT_PAIR,
                    },
                ],
                mutable: false,
            },
            REF_OPT,
            NO_ORIGIN,
        );
        let old = b.op(entry, OpKind::Deref(p1), OPT_PAIR, NO_ORIGIN);
        let taken = b.op(entry, OpKind::Copy(old), OPT_PAIR, NO_ORIGIN);
        let p2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(h),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: OPT_PAIR,
                    },
                ],
                mutable: true,
            },
            MUT_OPT,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p2,
                v: none_copy,
            },
            NO_ORIGIN,
        );
        let payload = b.op(
            entry,
            OpKind::Field {
                base: taken,
                variant: Some(1),
                field: 0,
            },
            PAIR,
            NO_ORIGIN,
        );
        let out = b.op(entry, OpKind::Copy(payload), PAIR, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(out)));
        let mut func = b.finish();
        func.verify(&tbl).expect("pre option_take verify");

        run(&mut func, &tbl);
        func.verify(&tbl)
            .expect("post option_take verify (no UseAfterMove!)");
        let remaining_cloning_copies = func.blocks[entry]
            .plain_ops
            .iter()
            .filter(|op| {
                matches!(op.kind, OpKind::Copy(_))
                    && op
                        .result
                        .is_some_and(|r| tbl.needs_clone(func.values[r].ty))
            })
            .count();
        assert_eq!(
            remaining_cloning_copies, 0,
            "Option::take(), fieldless None copy, and follow-up payload copy must all be elided"
        );

        // Test 2: Negative check — `Copy(entry_param)` inside a loop must NOT become `Move`.
        let mut lb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 78,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![PAIR, BOOL_TY],
                result: PAIR,
            },
        );
        let l_entry = FuncBuilder::ENTRY;
        let l_loop = lb.block();
        let l_exit = lb.block();
        let p_pair = lb.param(PAIR, NO_ORIGIN);
        let p_cond = lb.param(BOOL_TY, NO_ORIGIN);
        lb.terminate(l_entry, RTerm::Goto(BlockTarget::bare(l_loop)));
        let c_in_loop = lb.op(l_loop, OpKind::Copy(p_pair), PAIR, NO_ORIGIN);
        lb.terminate(
            l_loop,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: BOOL_TY,
                cases: vec![SwitchCase::new(
                    0,
                    BlockTarget::new(l_exit, vec![c_in_loop]),
                )],
                default: BlockTarget::bare(l_loop),
            },
        );
        let res_p = lb.block_param(l_exit, PAIR, NO_ORIGIN);
        lb.terminate(l_exit, RTerm::Return(Some(res_p)));
        let mut lfunc = lb.finish();
        lfunc.verify(&tbl).expect("pre loop verify");
        run(&mut lfunc, &tbl);
        lfunc.verify(&tbl).expect("post loop verify");
        assert!(
            lfunc.blocks[l_loop]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Copy(_))),
            "Copy of loop-invariant owned param inside a loop must NOT be promoted to Move"
        );
    }

    #[test]
    fn rewrite4_array_ref_pointer_coercion_and_offset_scalarizes_byte_loads() {
        use crate::jir::semantic::{BinaryOp, CastKind, ConstTree};
        use mires_object::jir::types::IntWidth;

        const U8: TypeId = TypeId(90);
        const U32: TypeId = TypeId(91);
        const SLICE_U8: TypeId = TypeId(92);
        const REF_SLICE_U8: TypeId = TypeId(93);
        const RAW_SLICE_U8: TypeId = TypeId(94);
        const RAW_U8: TypeId = TypeId(95);
        const REF_U8: TypeId = TypeId(96);
        const ARR128_U8: TypeId = TypeId(97);
        const REF_ARR128: TypeId = TypeId(98);
        const MUT_ARR128: TypeId = TypeId(99);
        const MUT_SLICE_U8: TypeId = TypeId(100);
        const ARR8_U8: TypeId = TypeId(101);
        const RAW_ARR8: TypeId = TypeId(102);
        const REF_ARR8: TypeId = TypeId(103);

        let mut tbl = table();
        let make_int = |id: TypeId, signed: bool, width: IntWidth| {
            let mut d = descriptor(
                id,
                TypeKind::Integer { signed, width },
                js(id, Vec::new(), false),
            );
            let bytes = u64::from(width.bytes());
            d.layout = LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).unwrap());
            d.js.shape = JsShape::Int(crate::jir::types::IntFacts { signed, width });
            d
        };
        tbl.insert(make_int(U8, false, IntWidth::W8));
        tbl.insert(make_int(U32, false, IntWidth::W32));
        tbl.insert(descriptor(
            SLICE_U8,
            TypeKind::Slice(U8),
            js(SLICE_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_SLICE_U8,
            TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            js(REF_SLICE_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            MUT_SLICE_U8,
            TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: true,
            },
            js(MUT_SLICE_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            RAW_SLICE_U8,
            TypeKind::RawPointer {
                pointee: SLICE_U8,
                mutable: false,
            },
            js(RAW_SLICE_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            RAW_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            js(RAW_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_U8,
            TypeKind::Reference {
                pointee: U8,
                mutable: false,
            },
            js(REF_U8, Vec::new(), false),
        ));
        let mut arr128_d = descriptor(
            ARR128_U8,
            TypeKind::Array {
                element: U8,
                length: 128,
            },
            js(ARR128_U8, Vec::new(), true),
        );
        arr128_d.layout = LayoutFacts::sized(128, std::num::NonZeroU64::MIN);
        tbl.insert(arr128_d);
        tbl.insert(descriptor(
            REF_ARR128,
            TypeKind::Reference {
                pointee: ARR128_U8,
                mutable: false,
            },
            js(REF_ARR128, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            MUT_ARR128,
            TypeKind::Reference {
                pointee: ARR128_U8,
                mutable: true,
            },
            js(MUT_ARR128, Vec::new(), false),
        ));
        let mut arr8_d = descriptor(
            ARR8_U8,
            TypeKind::Array {
                element: U8,
                length: 8,
            },
            js(ARR8_U8, Vec::new(), true),
        );
        arr8_d.layout = LayoutFacts::sized(8, std::num::NonZeroU64::MIN);
        tbl.insert(arr8_d);
        tbl.insert(descriptor(
            RAW_ARR8,
            TypeKind::RawPointer {
                pointee: ARR8_U8,
                mutable: false,
            },
            js(RAW_ARR8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_ARR8,
            TypeKind::Reference {
                pointee: ARR8_U8,
                mutable: false,
            },
            js(REF_ARR8, Vec::new(), false),
        ));

        // 1. Positive case: `&[u8; 128]` -> `Cast(PointerCoercion)` -> `&[u8]` -> `RawView([Deref])`
        // -> `*const u8` -> `Binary(Offset, dyn_off)` -> `*const [u8; 8]` -> `&[u8; 8]` -> `Deref([u8; 8])`
        // -> read byte 3. Note: ZERO `SliceView` ops in the function!
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 79,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![REF_ARR128, U32],
                result: U8,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let arr_param = b.param(REF_ARR128, NO_ORIGIN);
        let dyn_off = b.param(U32, NO_ORIGIN);
        let slice_coerced = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: arr_param,
                from: REF_ARR128,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let raw_s = b.op(
            entry,
            OpKind::RawView {
                root: Root::Value(slice_coerced),
                path: vec![Proj::Deref],
                mutable: false,
            },
            RAW_SLICE_U8,
            NO_ORIGIN,
        );
        let base_p = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_s,
                from: RAW_SLICE_U8,
                to: RAW_U8,
            },
            RAW_U8,
            NO_ORIGIN,
        );
        let off_p = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: base_p,
                r: dyn_off,
                ty: RAW_U8,
            },
            RAW_U8,
            NO_ORIGIN,
        );
        let raw_arr8 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: off_p,
                from: RAW_U8,
                to: RAW_ARR8,
            },
            RAW_ARR8,
            NO_ORIGIN,
        );
        let arr8_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(raw_arr8),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_ARR8,
            NO_ORIGIN,
        );
        let arr8_val = b.op(entry, OpKind::Deref(arr8_ref), ARR8_U8, NO_ORIGIN);
        let elem3_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr8_val),
                path: vec![Proj::ConstantIndex {
                    offset: 3,
                    min_length: 8,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U8,
            NO_ORIGIN,
        );
        let out = b.op(entry, OpKind::Deref(elem3_ref), U8, NO_ORIGIN);
        b.terminate(entry, RTerm::Return(Some(out)));
        let mut func = b.finish();
        func.verify(&tbl).expect("pre array-ref rewrite4 verify");

        run(&mut func, &tbl);
        func.verify(&tbl).expect("post array-ref rewrite4 verify");
        assert!(
            func.blocks[entry].plain_ops.iter().any(|op| matches!(
                &op.kind,
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    mutable: false,
                } if *r == arr_param && matches!(path.as_slice(), [Proj::Deref, Proj::Index(_)])
            )),
            "Rewrite 4 must load directly from immutable `&[u8; 128]` via `Proj::Index`"
        );
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .all(|op| !matches!(op.kind, OpKind::Deref(p) if p == arr8_ref)),
            "`Deref(&[u8; 8])` must be decomposed into byte loads"
        );

        // 2. Negative case: `&mut [u8; 128]` must NOT be treated as immutable backing storage.
        let mut mb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 80,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![MUT_ARR128, U32],
                result: ARR8_U8,
            },
        );
        let m_arr = mb.param(MUT_ARR128, NO_ORIGIN);
        let m_off = mb.param(U32, NO_ORIGIN);
        let m_slice = mb.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: m_arr,
                from: MUT_ARR128,
                to: MUT_SLICE_U8,
            },
            MUT_SLICE_U8,
            NO_ORIGIN,
        );
        let m_raw_s = mb.op(
            entry,
            OpKind::RawView {
                root: Root::Value(m_slice),
                path: vec![Proj::Deref],
                mutable: false,
            },
            RAW_SLICE_U8,
            NO_ORIGIN,
        );
        let m_base = mb.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: m_raw_s,
                from: RAW_SLICE_U8,
                to: RAW_U8,
            },
            RAW_U8,
            NO_ORIGIN,
        );
        let m_off_p = mb.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: m_base,
                r: m_off,
                ty: RAW_U8,
            },
            RAW_U8,
            NO_ORIGIN,
        );
        let m_raw8 = mb.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: m_off_p,
                from: RAW_U8,
                to: RAW_ARR8,
            },
            RAW_ARR8,
            NO_ORIGIN,
        );
        let m_ref8 = mb.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(m_raw8),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_ARR8,
            NO_ORIGIN,
        );
        let m_val8 = mb.op(entry, OpKind::Deref(m_ref8), ARR8_U8, NO_ORIGIN);
        mb.terminate(entry, RTerm::Return(Some(m_val8)));
        let mut mfunc = mb.finish();
        mfunc.verify(&tbl).expect("pre mut array verify");
        run(&mut mfunc, &tbl);
        mfunc.verify(&tbl).expect("post mut array verify");
        assert!(
            mfunc.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Deref(p) if p == m_ref8)),
            "`&mut [u8; 128]` must NOT trigger immutable Rewrite 4"
        );

        // 3. Negative case: constant offset `124 + 8 > 128` exceeds static array length.
        let mut ob = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 81,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![REF_ARR128],
                result: ARR8_U8,
            },
        );
        let o_arr = ob.param(REF_ARR128, NO_ORIGIN);
        let o_slice = ob.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: o_arr,
                from: REF_ARR128,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            NO_ORIGIN,
        );
        let o_raw_s = ob.op(
            entry,
            OpKind::RawView {
                root: Root::Value(o_slice),
                path: vec![Proj::Deref],
                mutable: false,
            },
            RAW_SLICE_U8,
            NO_ORIGIN,
        );
        let o_base = ob.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: o_raw_s,
                from: RAW_SLICE_U8,
                to: RAW_U8,
            },
            RAW_U8,
            NO_ORIGIN,
        );
        let o_c124 = ob.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 124,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let o_off_p = ob.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: o_base,
                r: o_c124,
                ty: RAW_U8,
            },
            RAW_U8,
            NO_ORIGIN,
        );
        let o_raw8 = ob.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: o_off_p,
                from: RAW_U8,
                to: RAW_ARR8,
            },
            RAW_ARR8,
            NO_ORIGIN,
        );
        let o_ref8 = ob.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(o_raw8),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_ARR8,
            NO_ORIGIN,
        );
        let o_val8 = ob.op(entry, OpKind::Deref(o_ref8), ARR8_U8, NO_ORIGIN);
        ob.terminate(entry, RTerm::Return(Some(o_val8)));
        let mut ofunc = ob.finish();
        ofunc.verify(&tbl).expect("pre oob array verify");
        run(&mut ofunc, &tbl);
        ofunc.verify(&tbl).expect("post oob array verify");
        assert!(
            ofunc.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Deref(p) if p == o_ref8)),
            "out-of-bounds constant offset on `&[u8; 128]` must NOT rewrite"
        );

        // 4. Negative case: plain `Deref(p: &[u8; 8])` without cast/offset must not be churned.
        let mut pb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 82,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![REF_ARR8],
                result: ARR8_U8,
            },
        );
        let p_arr8 = pb.param(REF_ARR8, NO_ORIGIN);
        let p_val = pb.op(entry, OpKind::Deref(p_arr8), ARR8_U8, NO_ORIGIN);
        pb.terminate(entry, RTerm::Return(Some(p_val)));
        let mut pfunc = pb.finish();
        pfunc.verify(&tbl).expect("pre plain deref verify");
        run(&mut pfunc, &tbl);
        pfunc.verify(&tbl).expect("post plain deref verify");
        assert_eq!(
            pfunc.blocks[entry].plain_ops.len(),
            1,
            "plain `Deref(&[u8; 8])` must not be churned into 8 loads + Aggregate"
        );
    }

    #[test]
    fn rewrite4_traces_intrinsic_offset_and_arith_offset_and_rejects_unknown_intrinsics() {
        use crate::jir::interns::Interns;
        use crate::jir::origin::CallerLocation;
        use crate::jir::semantic::{CastKind, ConstTree};
        use crate::opt::cfg::Cfg;
        use mires_object::jir::types::IntWidth;

        const U8: TypeId = TypeId(110);
        const U32: TypeId = TypeId(111);
        const I32: TypeId = TypeId(112);
        const SLICE_U8: TypeId = TypeId(113);
        const REF_SLICE_U8: TypeId = TypeId(114);
        const RAW_U8: TypeId = TypeId(115);
        const REF_U8: TypeId = TypeId(116);
        const ARR128_U8: TypeId = TypeId(117);
        const REF_ARR128: TypeId = TypeId(118);
        const ARR8_U8: TypeId = TypeId(119);
        const RAW_ARR8: TypeId = TypeId(120);
        const REF_ARR8: TypeId = TypeId(121);

        let mut tbl = table();
        let make_int = |id: TypeId, signed: bool, width: IntWidth| {
            let mut d = descriptor(
                id,
                TypeKind::Integer { signed, width },
                js(id, Vec::new(), false),
            );
            let bytes = u64::from(width.bytes());
            d.layout = LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).unwrap());
            d.js.shape = JsShape::Int(crate::jir::types::IntFacts { signed, width });
            d
        };
        tbl.insert(make_int(U8, false, IntWidth::W8));
        tbl.insert(make_int(U32, false, IntWidth::W32));
        tbl.insert(make_int(I32, true, IntWidth::W32));
        tbl.insert(descriptor(
            SLICE_U8,
            TypeKind::Slice(U8),
            js(SLICE_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_SLICE_U8,
            TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            js(REF_SLICE_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            RAW_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            js(RAW_U8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_U8,
            TypeKind::Reference {
                pointee: U8,
                mutable: false,
            },
            js(REF_U8, Vec::new(), false),
        ));
        let mut arr128_d = descriptor(
            ARR128_U8,
            TypeKind::Array {
                element: U8,
                length: 128,
            },
            js(ARR128_U8, Vec::new(), true),
        );
        arr128_d.layout = LayoutFacts::sized(128, std::num::NonZeroU64::MIN);
        tbl.insert(arr128_d);
        tbl.insert(descriptor(
            REF_ARR128,
            TypeKind::Reference {
                pointee: ARR128_U8,
                mutable: false,
            },
            js(REF_ARR128, Vec::new(), false),
        ));
        let mut arr8_d = descriptor(
            ARR8_U8,
            TypeKind::Array {
                element: U8,
                length: 8,
            },
            js(ARR8_U8, Vec::new(), true),
        );
        arr8_d.layout = LayoutFacts::sized(8, std::num::NonZeroU64::MIN);
        tbl.insert(arr8_d);
        tbl.insert(descriptor(
            RAW_ARR8,
            TypeKind::RawPointer {
                pointee: ARR8_U8,
                mutable: false,
            },
            js(RAW_ARR8, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            REF_ARR8,
            TypeKind::Reference {
                pointee: ARR8_U8,
                mutable: false,
            },
            js(REF_ARR8, Vec::new(), false),
        ));

        let mut interns = Interns::new();
        let sym_offset = interns.strings.intern("offset".to_string());
        let sym_arith_offset = interns.strings.intern("arith_offset".to_string());
        let sym_ptr_mask = interns.strings.intern("ptr_mask".to_string());

        let build_case = |hash: u64, sym: StrId, off_kind: Option<i32>| -> (Func, ValueId) {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![REF_ARR128, U32],
                    result: ARR8_U8,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let arr_p = b.param(REF_ARR128, NO_ORIGIN);
            let dyn_u32 = b.param(U32, NO_ORIGIN);
            let slice_v = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: arr_p,
                    from: REF_ARR128,
                    to: REF_SLICE_U8,
                },
                REF_SLICE_U8,
                NO_ORIGIN,
            );
            let base_p = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: slice_v,
                    from: REF_SLICE_U8,
                    to: RAW_U8,
                },
                RAW_U8,
                NO_ORIGIN,
            );
            let off_val = match off_kind {
                Some(k) => b.op(
                    entry,
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(k as u32),
                        width: IntWidth::W32,
                    }),
                    I32,
                    NO_ORIGIN,
                ),
                None => dyn_u32,
            };
            let off_p = b.op(
                entry,
                OpKind::Intrinsic {
                    name: sym,
                    types: vec![RAW_U8],
                    fallback: None,
                    args: vec![base_p, off_val],
                    track_caller: CallerLocation::None,
                },
                RAW_U8,
                NO_ORIGIN,
            );
            let raw8 = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: off_p,
                    from: RAW_U8,
                    to: RAW_ARR8,
                },
                RAW_ARR8,
                NO_ORIGIN,
            );
            let ref8 = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(raw8),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                REF_ARR8,
                NO_ORIGIN,
            );
            let arr8 = b.op(entry, OpKind::Deref(ref8), ARR8_U8, NO_ORIGIN);
            b.terminate(entry, RTerm::Return(Some(arr8)));
            (b.finish(), arr_p)
        };

        // 1. `Intrinsic("offset")` with non-negative signed const `+16i32` rewrites to ConstantIndex 16..24.
        let (mut f_const, arr_p1) = build_case(83, sym_offset, Some(16));
        f_const.verify(&tbl).expect("pre offset const verify");
        let cfg1 = Cfg::of(&f_const);
        assert!(super::super::slice_sink::forward_slice_views_with_interns(
            &mut f_const,
            &tbl,
            Some(&interns),
            &cfg1,
            false,
        ));
        f_const.verify(&tbl).expect("post offset const verify");
        let const_loads = f_const.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    } if *r == arr_p1
                        && matches!(
                            path.as_slice(),
                            [
                                Proj::Deref,
                                Proj::ConstantIndex {
                                    offset: 16..=23,
                                    min_length: 24,
                                    from_end: false,
                                }
                            ]
                        )
                )
            })
            .count();
        assert_eq!(
            const_loads, 8,
            "`offset(+16)` must emit 8 ConstantIndex loads 16..24"
        );

        // 2. `Intrinsic("arith_offset")` with dynamic `u32` rewrites to dynamic `Proj::Index`.
        let (mut f_dyn, arr_p2) = build_case(84, sym_arith_offset, None);
        f_dyn.verify(&tbl).expect("pre arith_offset verify");
        let cfg2 = Cfg::of(&f_dyn);
        assert!(super::super::slice_sink::forward_slice_views_with_interns(
            &mut f_dyn,
            &tbl,
            Some(&interns),
            &cfg2,
            false,
        ));
        f_dyn.verify(&tbl).expect("post arith_offset verify");
        let dyn_loads = f_dyn.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .iter()
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    } if *r == arr_p2 && matches!(path.as_slice(), [Proj::Deref, Proj::Index(_)])
                )
            })
            .count();
        assert_eq!(
            dyn_loads, 8,
            "`arith_offset(dyn_u32)` must emit 8 indexed loads"
        );

        // 3. Negative: `Intrinsic("ptr_mask")` with identical signature MUST NOT rewrite.
        let (mut f_mask, _) = build_case(85, sym_ptr_mask, None);
        let cfg3 = Cfg::of(&f_mask);
        assert!(
            !super::super::slice_sink::forward_slice_views_with_interns(
                &mut f_mask,
                &tbl,
                Some(&interns),
                &cfg3,
                false,
            ),
            "`ptr_mask` must NOT be confused with pointer offset"
        );

        // 4. Negative: `Intrinsic("offset")` with negative `-4i32` MUST NOT rewrite.
        let (mut f_neg, _) = build_case(86, sym_offset, Some(-4));
        let cfg4 = Cfg::of(&f_neg);
        assert!(
            !super::super::slice_sink::forward_slice_views_with_interns(
                &mut f_neg,
                &tbl,
                Some(&interns),
                &cfg4,
                false,
            ),
            "negative signed offset `-4i32` must NOT rewrite"
        );
    }

    #[test]
    fn copy_elide_never_replaces_mutably_borrowed_fieldless_aggregate_with_fresh_none() {
        // Regression (`kurbo::bezpath::BezPath::control_box`):
        //   cbox = Aggregate(Option::None)
        //   bv   = BorrowView(cbox, [], mutable: true)
        //   call mutate(bv)   // updates `cbox` in place to `Some(pair)`
        //   out  = Copy(cbox) // MUST NOT be rewritten into fresh `Aggregate(Option::None)`!
        const OPT_PAIR: TypeId = TypeId(90);
        const MUT_OPT: TypeId = TypeId(91);
        const UNIT_TY: TypeId = TypeId(92);

        let mut tbl = table();
        let mut opt_js = js(OPT_PAIR, Vec::new(), true);
        opt_js.needs_clone = true;
        opt_js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        tbl.insert(descriptor(
            OPT_PAIR,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 90,
                },
                args: vec![PAIR],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(0),
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(1),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: PAIR,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            opt_js,
        ));
        tbl.insert(descriptor(
            MUT_OPT,
            TypeKind::Reference {
                pointee: OPT_PAIR,
                mutable: true,
            },
            js(MUT_OPT, Vec::new(), false),
        ));
        tbl.insert(descriptor(
            UNIT_TY,
            TypeKind::Tuple(Vec::new()),
            js(UNIT_TY, Vec::new(), false),
        ));

        let callee = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 99,
            },
            instantiation: 0,
        };
        let build = |hash: u64, via_copy: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: OPT_PAIR,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let cbox0 = b.op(
                entry,
                OpKind::Aggregate {
                    ty: OPT_PAIR,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                OPT_PAIR,
                NO_ORIGIN,
            );
            let target = if via_copy {
                b.op(entry, OpKind::Copy(cbox0), OPT_PAIR, NO_ORIGIN)
            } else {
                cbox0
            };
            let bv = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(target),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_OPT,
                NO_ORIGIN,
            );
            let _ = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee,
                        link_name: StrId(0),
                    },
                    args: vec![bv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                UNIT_TY,
                NO_ORIGIN,
            );
            let snap = b.op(entry, OpKind::Copy(target), OPT_PAIR, NO_ORIGIN);
            b.terminate(entry, RTerm::Return(Some(snap)));
            b.finish()
        };

        for (case_idx, via_copy) in [(91, false), (92, true)] {
            let mut func = build(case_idx, via_copy);
            func.verify(&tbl).expect("pre verify");
            let _ = run(&mut func, &tbl);
            func.verify(&tbl).expect("post verify");
            // `Return` must still return the result of `Copy`/`Move` of `target`, NEVER a freshly
            // fabricated `Aggregate(None)` that discards the in-place mutation through `bv`!
            let RTerm::Return(Some(ret_v)) = func.blocks[FuncBuilder::ENTRY].term else {
                panic!("expected Return(Some(_))");
            };
            let ret_op = func.blocks[FuncBuilder::ENTRY]
                .plain_ops
                .iter()
                .find(|op| op.result == Some(ret_v))
                .expect("return value defined in entry");
            assert!(
                !matches!(ret_op.kind, OpKind::Aggregate { ref fields, .. } if fields.is_empty()),
                "mutated fieldless aggregate (via_copy={via_copy}) must NOT be rematerialized as fresh None: {:?}",
                ret_op.kind
            );
        }
    }

    #[test]
    fn result_and_lock_result_non_escaping_scalarized_and_escaping_kept_materialized() {
        const GUARD: TypeId = TypeId(100);
        const LOCK_RES: TypeId = TypeId(101);
        const ERRBOX_RES: TypeId = TypeId(102);
        const UNIT_TY: TypeId = TypeId(103);
        const NICHE_RES: TypeId = TypeId(104);
        const PINNED_RES: TypeId = TypeId(105);
        const HOST_ENUM: TypeId = TypeId(106);

        let mut tbl = table();
        // Unit ZST.
        let mut unit_d = descriptor(
            UNIT_TY,
            TypeKind::Tuple(Vec::new()),
            js(UNIT_TY, Vec::new(), false),
        );
        unit_d.layout = LayoutFacts::sized(0, std::num::NonZeroU64::MIN);
        tbl.insert(unit_d);

        // Indirect guard type with `DropKind::OwnDrop` (like `RwLockReadGuard` / `MutexGuard`).
        let guard_field = FieldDescriptor {
            key: FieldKey::Index(0),
            ty: I32,
            offset: 0,
        };
        let mut guard_d = descriptor(
            GUARD,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![guard_field]),
                    meta: StructMeta::default(),
                },
            },
            js(GUARD, Vec::new(), true),
        );
        guard_d.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(mires_object::jir::types::DropKind::Own);
        tbl.insert(guard_d);

        let mk_result_enum = |id: TypeId,
                              ok_ty: TypeId,
                              err_ty: TypeId,
                              drop: mires_object::jir::types::DropKind,
                              boundary: mires_object::jir::types::PinnedBoundary,
                              bk: mires_object::jir::types::EnumBoundaryKind,
                              is_indirect: bool| {
            let meta = EnumMeta {
                boundary_kind: bk,
                ..EnumMeta::default()
            };
            let mut j = js(id, Vec::new(), is_indirect);
            j.shape =
                JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
            let mut d = descriptor(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: id.0 as u64,
                    },
                    args: vec![ok_ty, err_ty],
                    abi: NominalAbi::Rust,
                    boundary,
                    kind: mires_object::jir::types::AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: StrId(0),
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: ok_ty,
                                    offset: 0,
                                }]),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: StrId(1),
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: err_ty,
                                    offset: 0,
                                }]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: mires_object::jir::types::EnumTagLayout::None,
                        result_ok_variant: Some(VariantIdx(0)),
                        tag_key: None,
                        meta,
                    },
                },
                j,
            );
            d.layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()).with_drop(drop);
            d
        };

        // 1. `LockResult<Guard>` (`EnumBoundaryKind::Result`, `FieldDrop`, `IntTag { fieldless: false }`).
        tbl.insert(mk_result_enum(
            LOCK_RES,
            GUARD,
            GUARD,
            mires_object::jir::types::DropKind::Structural,
            mires_object::jir::types::PinnedBoundary::None,
            mires_object::jir::types::EnumBoundaryKind::Result,
            true,
        ));
        tbl.set_specialized_enum_repr(
            LOCK_RES,
            mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
        );

        // 2. `Result<i32, i32>` (`EnumBoundaryKind::Result`, `ErrBox`).
        tbl.insert(mk_result_enum(
            ERRBOX_RES,
            I32,
            I32,
            mires_object::jir::types::DropKind::None,
            mires_object::jir::types::PinnedBoundary::None,
            mires_object::jir::types::EnumBoundaryKind::Result,
            false,
        ));
        tbl.set_specialized_enum_repr(
            ERRBOX_RES,
            mires_object::jir::types::SpecializedEnumRepr::ErrBox {
                ok_variant: VariantIdx(0),
                ok_field: FieldIdx(0),
                err_variant: VariantIdx(1),
                err_field: FieldIdx(0),
            },
        );

        // 3. `Result<i32, ()>` (`EnumBoundaryKind::Result`, `NullNiche`).
        tbl.insert(mk_result_enum(
            NICHE_RES,
            I32,
            UNIT_TY,
            mires_object::jir::types::DropKind::None,
            mires_object::jir::types::PinnedBoundary::None,
            mires_object::jir::types::EnumBoundaryKind::Result,
            false,
        ));
        tbl.set_specialized_enum_repr(
            NICHE_RES,
            mires_object::jir::types::SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(1),
                some_variant: VariantIdx(0),
            },
        );

        // 4. `PinnedBoundary::Host` Result (must NOT be scalarized).
        tbl.insert(mk_result_enum(
            PINNED_RES,
            I32,
            I32,
            mires_object::jir::types::DropKind::None,
            mires_object::jir::types::PinnedBoundary::Host,
            mires_object::jir::types::EnumBoundaryKind::Result,
            true,
        ));

        // 5. Non-Result `EnumBoundaryKind::Opaque` enum (must NOT be scalarized).
        tbl.insert(mk_result_enum(
            HOST_ENUM,
            I32,
            I32,
            mires_object::jir::types::DropKind::None,
            mires_object::jir::types::PinnedBoundary::None,
            mires_object::jir::types::EnumBoundaryKind::Opaque,
            true,
        ));

        let mk_item = |n: u64| ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        };
        let has_aggregate_of = |f: &Func, target_ty: TypeId| {
            f.blocks.iter().any(|bb| {
                bb.plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == target_ty))
            })
        };

        // Case 1: Non-escaping `LockResult<Guard>` (`Ok(guard)` matched + unwrapped + `DropGlue::None`).
        {
            let mut b = FuncBuilder::new(
                mk_item(9101),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![GUARD],
                    result: GUARD,
                },
            );
            let e = FuncBuilder::ENTRY;
            let b_ok = b.block();
            let b_err = b.block();
            let g = b.param(GUARD, NO_ORIGIN);
            let res = b.op(
                e,
                OpKind::Aggregate {
                    ty: LOCK_RES,
                    variant: 0,
                    active_field: None,
                    fields: vec![g],
                },
                LOCK_RES,
                NO_ORIGIN,
            );
            let discr = b.op(e, OpKind::Discriminant(res), I32, NO_ORIGIN);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::new(0, BlockTarget::new(b_ok, Vec::new()))],
                    default: BlockTarget::new(b_err, Vec::new()),
                },
            );
            let out = b.op(
                b_ok,
                OpKind::Field {
                    base: res,
                    variant: Some(0),
                    field: 0,
                },
                GUARD,
                NO_ORIGIN,
            );
            b.effect(
                b_ok,
                OpKind::Drop {
                    root: Root::Value(res),
                    path: Vec::new(),
                    glue: mires_object::jir::semantic::DropGlue::None,
                },
                NO_ORIGIN,
            );
            b.terminate(b_ok, RTerm::Return(Some(out)));
            b.terminate(b_err, RTerm::Unreachable);

            let mut f = b.finish();
            f.verify(&tbl).expect("pre verify LockResult");
            let stats = run(&mut f, &tbl);
            f.verify(&tbl).expect("post verify LockResult");
            assert_eq!(
                stats.scalarized, 1,
                "LockResult Ok must scalarize: {stats:?}"
            );
            assert_eq!(stats.escaped, 0);
            assert!(
                !has_aggregate_of(&f, LOCK_RES),
                "scalarized LockResult must have no Aggregate left"
            );
        }

        // Case 2: Non-escaping multi-variant `ErrBox` `Result<i32, i32>` merged across Ok and Err.
        {
            let mut b = FuncBuilder::new(
                mk_item(9102),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![I32, I32, I32],
                    result: I32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let b_ok = b.block();
            let b_err = b.block();
            let b_merge = b.block();
            let b_use_ok = b.block();
            let b_use_err = b.block();

            let flag = b.param(I32, NO_ORIGIN);
            let ok_v = b.param(I32, NO_ORIGIN);
            let err_v = b.param(I32, NO_ORIGIN);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::new(0, BlockTarget::new(b_ok, Vec::new()))],
                    default: BlockTarget::new(b_err, Vec::new()),
                },
            );
            let r_ok = b.op(
                b_ok,
                OpKind::Aggregate {
                    ty: ERRBOX_RES,
                    variant: 0,
                    active_field: None,
                    fields: vec![ok_v],
                },
                ERRBOX_RES,
                NO_ORIGIN,
            );
            b.terminate(b_ok, RTerm::Goto(BlockTarget::new(b_merge, vec![r_ok])));

            let r_err = b.op(
                b_err,
                OpKind::Aggregate {
                    ty: ERRBOX_RES,
                    variant: 1,
                    active_field: None,
                    fields: vec![err_v],
                },
                ERRBOX_RES,
                NO_ORIGIN,
            );
            b.terminate(b_err, RTerm::Goto(BlockTarget::new(b_merge, vec![r_err])));

            let merged = b.block_param(b_merge, ERRBOX_RES, NO_ORIGIN);
            let discr = b.op(b_merge, OpKind::Discriminant(merged), I32, NO_ORIGIN);
            b.terminate(
                b_merge,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::new(0, BlockTarget::new(b_use_ok, Vec::new()))],
                    default: BlockTarget::new(b_use_err, Vec::new()),
                },
            );
            let u_ok = b.op(
                b_use_ok,
                OpKind::Field {
                    base: merged,
                    variant: Some(0),
                    field: 0,
                },
                I32,
                NO_ORIGIN,
            );
            b.terminate(b_use_ok, RTerm::Return(Some(u_ok)));
            let u_err = b.op(
                b_use_err,
                OpKind::Field {
                    base: merged,
                    variant: Some(1),
                    field: 0,
                },
                I32,
                NO_ORIGIN,
            );
            b.terminate(b_use_err, RTerm::Return(Some(u_err)));

            let orig = b.finish();
            orig.verify(&tbl).expect("pre verify ErrBox Result");
            let mut opt_f = orig.clone();
            let stats = run(&mut opt_f, &tbl);
            opt_f.verify(&tbl).expect("post verify ErrBox Result");
            assert!(
                stats.scalarized >= 3 && stats.escaped == 0,
                "multi-variant non-escaping ErrBox Result must scalarize: {stats:?}"
            );
            assert!(
                !has_aggregate_of(&opt_f, ERRBOX_RES),
                "scalarized ErrBox Result must have no Aggregate left"
            );
            let empty_interns = crate::jir::interns::Interns::default();
            for flag_val in [0u128, 1u128] {
                let args = vec![
                    (
                        mires_interp::Value::from_int(flag_val, mires_interp::IntWidth::W32, true),
                        None,
                    ),
                    (
                        mires_interp::Value::from_int(11, mires_interp::IntWidth::W32, true),
                        None,
                    ),
                    (
                        mires_interp::Value::from_int(22, mires_interp::IntWidth::W32, true),
                        None,
                    ),
                ];
                assert!(matches!(
                    crate::lower::ssa::check::compare_funcs(
                        &orig,
                        &opt_f,
                        &tbl,
                        &empty_interns,
                        &std::collections::BTreeMap::new(),
                        &args,
                        super::STEPS,
                    ),
                    crate::lower::ssa::check::Verdict::Agree
                ));
            }
        }

        // Case 3: Non-escaping single-variant `NullNiche` `Result<i32, ()>`.
        {
            let mut b = FuncBuilder::new(
                mk_item(9103),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![I32],
                    result: I32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let x = b.param(I32, NO_ORIGIN);
            let res = b.op(
                e,
                OpKind::Aggregate {
                    ty: NICHE_RES,
                    variant: 0,
                    active_field: None,
                    fields: vec![x],
                },
                NICHE_RES,
                NO_ORIGIN,
            );
            let _d = b.op(e, OpKind::Discriminant(res), I32, NO_ORIGIN);
            let v = b.op(
                e,
                OpKind::Field {
                    base: res,
                    variant: Some(0),
                    field: 0,
                },
                I32,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(v)));
            let mut f = b.finish();
            f.verify(&tbl).expect("pre verify NullNiche Result");
            let stats = run(&mut f, &tbl);
            f.verify(&tbl).expect("post verify NullNiche Result");
            assert_eq!(
                stats.scalarized, 1,
                "NullNiche Result Ok must scalarize: {stats:?}"
            );
            assert!(!has_aggregate_of(&f, NICHE_RES));
        }

        // Case 4: Escaping `Result<i32, i32>` returned from function MUST stay materialized.
        {
            let mut b = FuncBuilder::new(
                mk_item(9104),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![I32],
                    result: ERRBOX_RES,
                },
            );
            let e = FuncBuilder::ENTRY;
            let x = b.param(I32, NO_ORIGIN);
            let res = b.op(
                e,
                OpKind::Aggregate {
                    ty: ERRBOX_RES,
                    variant: 0,
                    active_field: None,
                    fields: vec![x],
                },
                ERRBOX_RES,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            let mut f = b.finish();
            f.verify(&tbl).expect("pre verify escaping Result return");
            let stats = run(&mut f, &tbl);
            f.verify(&tbl).expect("post verify escaping Result return");
            assert_eq!(stats.scalarized, 0, "returned Result must NOT scalarize");
            assert_eq!(stats.escaped, 1, "returned Result must be marked escaped");
            assert!(has_aggregate_of(&f, ERRBOX_RES));
        }

        // Case 5: Escaping `Result<i32, i32>` passed to a `Call` or `Throw` MUST stay materialized.
        for use_throw in [false, true] {
            let mut b = FuncBuilder::new(
                mk_item(if use_throw { 9106 } else { 9105 }),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![I32],
                    result: UNIT_TY,
                },
            );
            let e = FuncBuilder::ENTRY;
            let x = b.param(I32, NO_ORIGIN);
            let res = b.op(
                e,
                OpKind::Aggregate {
                    ty: ERRBOX_RES,
                    variant: 1,
                    active_field: None,
                    fields: vec![x],
                },
                ERRBOX_RES,
                NO_ORIGIN,
            );
            if use_throw {
                b.terminate(e, RTerm::Throw(Some(res)));
            } else {
                let _ = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(9199),
                            link_name: StrId(0),
                        },
                        args: vec![res],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    UNIT_TY,
                    NO_ORIGIN,
                );
                b.terminate(e, RTerm::Return(None));
            }
            let mut f = b.finish();
            f.verify(&tbl)
                .expect("pre verify escaping Result call/throw");
            let stats = run(&mut f, &tbl);
            f.verify(&tbl)
                .expect("post verify escaping Result call/throw");
            assert_eq!(
                stats.scalarized, 0,
                "call/throw escaping Result (throw={use_throw}) must stay materialized"
            );
            assert_eq!(stats.escaped, 1);
            assert!(has_aggregate_of(&f, ERRBOX_RES));
        }

        // Case 6: `PinnedBoundary::Export` Result and non-Result `BoundaryKind::HostAny` MUST be rejected.
        for (ty, id_n) in [(PINNED_RES, 9107), (HOST_ENUM, 9108)] {
            let mut b = FuncBuilder::new(
                mk_item(id_n),
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![I32],
                    result: I32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let x = b.param(I32, NO_ORIGIN);
            let res = b.op(
                e,
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![x],
                },
                ty,
                NO_ORIGIN,
            );
            let v = b.op(
                e,
                OpKind::Field {
                    base: res,
                    variant: Some(0),
                    field: 0,
                },
                I32,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(v)));
            let mut f = b.finish();
            f.verify(&tbl).expect("pre verify pinned/host enum");
            let stats = run(&mut f, &tbl);
            f.verify(&tbl).expect("post verify pinned/host enum");
            assert_eq!(
                stats.objects, 0,
                "pinned/host boundary enum {ty:?} must be rejected"
            );
            assert_eq!(stats.scalarized, 0);
            assert!(has_aggregate_of(&f, ty));
        }
    }

    #[test]
    fn forwards_loop_multi_write_unboxed_cells_and_unboxes_cell_after_same_round_scalarization() {
        use crate::jir::repr::Root;
        use crate::jir::semantic::{BinaryOp, ConstTree};
        use crate::jir::types::PointerForm;

        const BOOL: TypeId = TypeId(39);
        const REF_I32: TypeId = TypeId(40);
        const WRAP_REF: TypeId = TypeId(41);

        let mut tbl = table();
        tbl.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(BOOL),
        });
        tbl.insert(TypeDescriptor {
            id: REF_I32,
            name: None,
            kind: TypeKind::Reference {
                pointee: I32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(REF_I32)
            },
        });
        let mk_item = |n: u64| ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        };
        tbl.insert(TypeDescriptor {
            id: WRAP_REF,
            name: None,
            kind: TypeKind::Adt {
                def: mk_item(9200).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: REF_I32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: I32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: REF_I32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: I32,
                        offset: 4,
                    },
                ])),
                ..JsFacts::plain(WRAP_REF)
            },
        });

        // 1. Positive: Loop body overwrites an unboxed cell before reading it in both loop body
        //    and a nested branch -> all `CellLoad`s forward and `CellAlloc`/`CellStore` vanish.
        {
            let sig = Signature {
                arguments: vec![I32, BOOL],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(9201), sig);
            let entry = FuncBuilder::ENTRY;
            let x = b.param(I32, NO_ORIGIN);
            let cond = b.param(BOOL, NO_ORIGIN);
            let loop_hdr = b.block();
            let cold = b.block();
            let exit = b.block();
            let cell = b.cell(I32, false, NO_ORIGIN);
            b.effect(entry, OpKind::CellAlloc(cell), NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_hdr)));

            b.effect(loop_hdr, OpKind::CellStore { cell, v: x }, NO_ORIGIN);
            let l1 = b.op(loop_hdr, OpKind::CellLoad(cell), I32, NO_ORIGIN);
            b.terminate(
                loop_hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold)],
                    default: BlockTarget::new(exit, vec![l1]),
                },
            );

            let l2 = b.op(cold, OpKind::CellLoad(cell), I32, NO_ORIGIN);
            let one = b.op(
                cold,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                I32,
                NO_ORIGIN,
            );
            let sum = b.op(
                cold,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: l2,
                    r: one,
                    ty: I32,
                },
                I32,
                NO_ORIGIN,
            );
            b.effect(cold, OpKind::CellStore { cell, v: sum }, NO_ORIGIN);
            b.terminate(cold, RTerm::Goto(BlockTarget::bare(loop_hdr)));

            let res = b.block_param(exit, I32, NO_ORIGIN);
            b.terminate(exit, RTerm::Return(Some(res)));

            let mut func = b.finish();
            func.verify(&tbl).expect("pre verify loop cell forward");
            let stats = run(&mut func, &tbl);
            func.verify(&tbl).expect("post verify loop cell forward");
            assert!(stats.changed(), "expected loop cell loads forwarded");
            assert!(
                !func.blocks.iter().any(|blk| {
                    blk.plain_ops.iter().any(|op| {
                        matches!(
                            op.kind,
                            OpKind::CellAlloc(_) | OpKind::CellStore { .. } | OpKind::CellLoad(_)
                        )
                    })
                }),
                "overwrite-before-read loop cell ops must be completely eliminated"
            );
        }

        // 2. Negative: Loop-carried accumulator cell (`CellLoad` BEFORE `CellStore` in header)
        //    MUST NOT forward `CellLoad` to the initial pre-loop value!
        {
            let sig = Signature {
                arguments: vec![I32, BOOL],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(9202), sig);
            let entry = FuncBuilder::ENTRY;
            let init = b.param(I32, NO_ORIGIN);
            let cond = b.param(BOOL, NO_ORIGIN);
            let loop_hdr = b.block();
            let exit = b.block();
            let cell = b.cell(I32, false, NO_ORIGIN);
            b.effect(entry, OpKind::CellAlloc(cell), NO_ORIGIN);
            b.effect(entry, OpKind::CellStore { cell, v: init }, NO_ORIGIN);
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_hdr)));

            let cur = b.op(loop_hdr, OpKind::CellLoad(cell), I32, NO_ORIGIN);
            let one = b.op(
                loop_hdr,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                I32,
                NO_ORIGIN,
            );
            let next = b.op(
                loop_hdr,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur,
                    r: one,
                    ty: I32,
                },
                I32,
                NO_ORIGIN,
            );
            b.effect(loop_hdr, OpKind::CellStore { cell, v: next }, NO_ORIGIN);
            b.terminate(
                loop_hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, loop_hdr)],
                    default: BlockTarget::new(exit, vec![cur]),
                },
            );
            let out = b.block_param(exit, I32, NO_ORIGIN);
            b.terminate(exit, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&tbl).expect("pre verify loop-carried cell");
            let _ = run(&mut func, &tbl);
            func.verify(&tbl).expect("post verify loop-carried cell");
            assert!(
                func.blocks[loop_hdr]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::CellLoad(c) if c == cell)),
                "loop-carried CellLoad must NOT be wrongly forwarded to init"
            );
        }

        // 3. Positive: A boxed cell whose `&i32` borrow was stored inside a non-escaping wrapper
        //    aggregate MUST be promoted, swept, unboxed, AND forwarded in a SINGLE `run()` call!
        {
            let sig = Signature {
                arguments: vec![I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(9203), sig);
            let entry = FuncBuilder::ENTRY;
            let x = b.param(I32, NO_ORIGIN);
            let cell = b.cell(I32, true, NO_ORIGIN);
            b.effect(entry, OpKind::CellAlloc(cell), NO_ORIGIN);
            b.effect(entry, OpKind::CellStore { cell, v: x }, NO_ORIGIN);
            let r = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_I32,
                NO_ORIGIN,
            );
            let agg = b.op(
                entry,
                OpKind::Aggregate {
                    ty: WRAP_REF,
                    variant: 0,
                    active_field: None,
                    fields: vec![r, x],
                },
                WRAP_REF,
                NO_ORIGIN,
            );
            let f0 = b.op(
                entry,
                OpKind::Field {
                    base: agg,
                    variant: None,
                    field: 0,
                },
                REF_I32,
                NO_ORIGIN,
            );
            let loaded = b.op(entry, OpKind::Deref(f0), I32, NO_ORIGIN);
            b.terminate(entry, RTerm::Return(Some(loaded)));

            let mut func = b.finish();
            func.verify(&tbl).expect("pre verify same-round cell unbox");
            let stats = run(&mut func, &tbl);
            func.verify(&tbl)
                .expect("post verify same-round cell unbox");
            assert_eq!(stats.scalarized, 1);
            assert!(
                !func.cells[cell].boxed,
                "cell borrow exposed by scalarization must unbox in the same PEA round"
            );
            assert!(
                !func.blocks[entry].plain_ops.iter().any(|op| {
                    matches!(
                        op.kind,
                        OpKind::CellAlloc(_) | OpKind::CellStore { .. } | OpKind::CellLoad(_)
                    )
                }),
                "unboxed cell ops must also be completely forwarded and eliminated"
            );
        }
    }

    #[test]
    fn late_materializes_small_n_upvar_closure_at_cold_call_and_refuses_deeper_loop() {
        const BOOL: TypeId = TypeId(43);
        const CL2: TypeId = TypeId(44);

        let mut tbl = table();
        tbl.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(BOOL),
        });
        let mk_item = |n: u64| ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        };
        tbl.insert(TypeDescriptor {
            id: CL2,
            name: None,
            kind: TypeKind::Closure {
                def: mk_item(9205).definition,
                upvars: vec![I32, I32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: I32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: I32,
                        offset: 4,
                    },
                ])),
                ..JsFacts::plain(CL2)
            },
        });
        let sink_fn = StrId(0);

        // 1. Positive: 2-upvar closure built in ENTRY, read virtually on hot path, passed to an
        //    escaping `Call` in `cold_bb` -> zero `Aggregate` in ENTRY/hot, materialized in `cold_bb`.
        {
            let sig = Signature {
                arguments: vec![BOOL, I32, I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(9206), sig);
            let entry = FuncBuilder::ENTRY;
            let cond = b.param(BOOL, NO_ORIGIN);
            let x = b.param(I32, NO_ORIGIN);
            let y = b.param(I32, NO_ORIGIN);
            let hot = b.block();
            let cold = b.block();

            let closure = b.op(
                entry,
                OpKind::Aggregate {
                    ty: CL2,
                    variant: 0,
                    active_field: None,
                    fields: vec![x, y],
                },
                CL2,
                NO_ORIGIN,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold)],
                    default: BlockTarget::bare(hot),
                },
            );

            let f0 = b.op(
                hot,
                OpKind::Field {
                    base: closure,
                    variant: None,
                    field: 0,
                },
                I32,
                NO_ORIGIN,
            );
            b.terminate(hot, RTerm::Return(Some(f0)));

            let res = b.op(
                cold,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(9207),
                        link_name: sink_fn,
                    },
                    args: vec![closure],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                NO_ORIGIN,
            );
            b.terminate(cold, RTerm::Return(Some(res)));

            let mut func = b.finish();
            func.verify(&tbl).expect("pre verify cold call cl2");
            let stats = run(&mut func, &tbl);
            func.verify(&tbl).expect("post verify cold call cl2");
            assert_eq!(
                stats.scalarized, 1,
                "2-upvar closure must stay virtual on hot path"
            );
            assert!(
                !func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == CL2)),
                "ENTRY must have zero closure Aggregate"
            );
            assert!(
                func.blocks[cold]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == CL2)),
                "cold_bb must late-materialize closure Aggregate before Call"
            );
        }

        // 2. Negative: 2-upvar closure defined in ENTRY and called inside a deeper loop MUST NOT
        //    late-materialize inside the loop.
        {
            let sig = Signature {
                arguments: vec![BOOL, I32, I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(mk_item(9208), sig);
            let entry = FuncBuilder::ENTRY;
            let cond = b.param(BOOL, NO_ORIGIN);
            let x = b.param(I32, NO_ORIGIN);
            let y = b.param(I32, NO_ORIGIN);
            let loop_bb = b.block();
            let exit_bb = b.block();

            let closure = b.op(
                entry,
                OpKind::Aggregate {
                    ty: CL2,
                    variant: 0,
                    active_field: None,
                    fields: vec![x, y],
                },
                CL2,
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_bb)));

            let r = b.op(
                loop_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(9209),
                        link_name: sink_fn,
                    },
                    args: vec![closure],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                NO_ORIGIN,
            );
            b.terminate(
                loop_bb,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, loop_bb)],
                    default: BlockTarget::new(exit_bb, vec![r]),
                },
            );
            let out = b.block_param(exit_bb, I32, NO_ORIGIN);
            b.terminate(exit_bb, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&tbl).expect("pre verify loop call cl2");
            let stats = run(&mut func, &tbl);
            func.verify(&tbl).expect("post verify loop call cl2");
            assert_eq!(
                stats.scalarized, 0,
                "closure called in deeper loop must not late-materialize"
            );
            assert!(
                func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == CL2)),
                "closure Aggregate must remain hoisted in ENTRY"
            );
        }
    }

    #[test]
    fn wave7_transparent_cell_store_through_promotes_and_fails_closed() {
        use crate::jir::semantic::ConstTree;
        use crate::jir::types::{EnumTagLayout, PointerForm, SpecializedEnumRepr};
        use std::num::NonZeroU64;

        // Task 1 (`fuse::try_fold`): 2-layer transparent wrapper cell
        // `IntoIter(ItemIter(Option<u32>))` (`!is_indirect && !needs_clone`) with
        // `v27 = BorrowView(Cell(c0), [], mut: true)`, `Deref(v27) -> Field(0) -> Field(0)`,
        // and `StoreThrough(BorrowView(v27, [Deref, Field(0), Field(0)], mut: true), Const(None))`.
        const OPT_U32: TypeId = TypeId(701);
        const ITEM_ITER: TypeId = TypeId(702);
        const INTO_ITER: TypeId = TypeId(703);
        const REF_INTO: TypeId = TypeId(704);
        const REF_OPT: TypeId = TypeId(705);
        const PAIR_BAD: TypeId = TypeId(706);
        const REF_PAIR_BAD: TypeId = TypeId(707);
        const UNIT_TY: TypeId = TypeId(708);

        let desc = |id: TypeId, kind: TypeKind, layout: LayoutFacts, js: JsFacts| TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js,
        };
        let mk_item = |n: u64| ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        };

        let mut tbl = table();
        let mut opt_js = js(OPT_U32, Vec::new(), false);
        opt_js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        tbl.insert(desc(
            OPT_U32,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 701,
                },
                args: vec![I32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(0),
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(1),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: I32,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            opt_js,
        ));
        tbl.set_specialized_enum_repr(
            OPT_U32,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        let mk_transparent_struct = |id: TypeId, hash: u64, inner: TypeId| {
            let fields = vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: inner,
                offset: 0,
            }];
            let mut f = js(id, fields.clone(), false);
            f.peeled = OPT_U32;
            f.transparent = Some(mires_object::jir::types::TransparentField {
                field: FieldIdx(0),
                ty: inner,
            });
            desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: hash,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: StrId(0),
                        fields: IndexVec::from(fields),
                        meta: StructMeta::default(),
                    },
                },
                LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
                f,
            )
        };
        tbl.insert(mk_transparent_struct(ITEM_ITER, 702, OPT_U32));
        tbl.insert(mk_transparent_struct(INTO_ITER, 703, ITEM_ITER));
        tbl.insert(desc(
            REF_INTO,
            TypeKind::Reference {
                pointee: INTO_ITER,
                mutable: true,
            },
            LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(REF_INTO)
            },
        ));
        tbl.insert(desc(
            REF_OPT,
            TypeKind::Reference {
                pointee: OPT_U32,
                mutable: true,
            },
            LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(REF_OPT)
            },
        ));
        // Non-transparent 2-field struct wrapping Option<u32> + i32 (for fail-closed negative).
        let pair_bad_fields = vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: OPT_U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: I32,
                offset: 8,
            },
        ];
        tbl.insert(desc(
            PAIR_BAD,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 706,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(pair_bad_fields.clone()),
                    meta: StructMeta::default(),
                },
            },
            LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js(PAIR_BAD, pair_bad_fields, false),
        ));
        tbl.insert(desc(
            REF_PAIR_BAD,
            TypeKind::Reference {
                pointee: PAIR_BAD,
                mutable: true,
            },
            LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(REF_PAIR_BAD)
            },
        ));
        tbl.insert(desc(
            UNIT_TY,
            TypeKind::Tuple(Vec::new()),
            LayoutFacts::sized(0, NonZeroU64::new(1).unwrap()),
            JsFacts::plain(UNIT_TY),
        ));

        // 1. Positive: 2-layer transparent `IntoIter(ItemIter(Option<u32>))` promotes `Deref` +
        //    transparent `StoreThrough`, then `dce` + `partial_escape::run` eliminates `c0` wholly.
        {
            let mut b = FuncBuilder::new(
                mk_item(7701),
                Signature {
                    arguments: vec![OPT_U32],
                    result: OPT_U32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let opt_in = b.param(OPT_U32, NO_ORIGIN);
            let item = b.op(
                e,
                OpKind::Aggregate {
                    ty: ITEM_ITER,
                    variant: 0,
                    active_field: None,
                    fields: vec![opt_in],
                },
                ITEM_ITER,
                NO_ORIGIN,
            );
            let into = b.op(
                e,
                OpKind::Aggregate {
                    ty: INTO_ITER,
                    variant: 0,
                    active_field: None,
                    fields: vec![item],
                },
                INTO_ITER,
                NO_ORIGIN,
            );
            let c0 = b.cell(INTO_ITER, true, NO_ORIGIN);
            b.effect(e, OpKind::CellAlloc(c0), NO_ORIGIN);
            b.effect(e, OpKind::CellStore { cell: c0, v: into }, NO_ORIGIN);
            let bv = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c0),
                    path: Vec::new(),
                    mutable: true,
                },
                REF_INTO,
                NO_ORIGIN,
            );
            let loaded = b.op(e, OpKind::Deref(bv), INTO_ITER, NO_ORIGIN);
            let f1 = b.op(
                e,
                OpKind::Field {
                    base: loaded,
                    variant: None,
                    field: 0,
                },
                ITEM_ITER,
                NO_ORIGIN,
            );
            let f2 = b.op(
                e,
                OpKind::Field {
                    base: f1,
                    variant: None,
                    field: 0,
                },
                OPT_U32,
                NO_ORIGIN,
            );
            let none_v = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_U32,
                NO_ORIGIN,
            );
            let bv_inner = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(bv),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: ITEM_ITER,
                        },
                        Proj::Field {
                            field: 0,
                            ty: OPT_U32,
                        },
                    ],
                    mutable: true,
                },
                REF_OPT,
                NO_ORIGIN,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: bv_inner,
                    v: none_v,
                },
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(f2)));

            let mut func = b.finish();
            func.verify(&tbl).expect("pre transparent cell verify");
            assert!(
                super::super::promote_cell_borrows(&mut func, &tbl),
                "transparent-chain StoreThrough on direct cell must promote"
            );
            func.verify(&tbl).expect("post promote verify");
            let mut witnesses = Vec::new();
            crate::opt::dce::run_with(
                &mut func,
                &tbl,
                &crate::opt::dce::Options::default(),
                &mut witnesses,
            );
            let _ = run(&mut func, &tbl);
            crate::opt::dce::run_with(
                &mut func,
                &tbl,
                &crate::opt::dce::Options::default(),
                &mut witnesses,
            );
            func.verify(&tbl).expect("post pea+dce verify");
            assert!(
                !func.blocks.iter().any(|blk| {
                    blk.plain_ops.iter().any(|op| {
                        matches!(
                            op.kind,
                            OpKind::CellAlloc(_)
                                | OpKind::CellStore { .. }
                                | OpKind::CellLoad(_)
                                | OpKind::StoreThrough { .. }
                        )
                    })
                }),
                "dead transparent cell and dead overwrite must be completely eliminated:\n{func:#?}"
            );
        }

        // 2. Negative (fail-closed): StoreThrough into a non-transparent 2-field struct cell
        //    MUST NOT promote (would overwrite the sibling field!).
        {
            let mut b = FuncBuilder::new(
                mk_item(7702),
                Signature {
                    arguments: vec![OPT_U32, I32],
                    result: OPT_U32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let opt_in = b.param(OPT_U32, NO_ORIGIN);
            let sib = b.param(I32, NO_ORIGIN);
            let pair = b.op(
                e,
                OpKind::Aggregate {
                    ty: PAIR_BAD,
                    variant: 0,
                    active_field: None,
                    fields: vec![opt_in, sib],
                },
                PAIR_BAD,
                NO_ORIGIN,
            );
            let c0 = b.cell(PAIR_BAD, true, NO_ORIGIN);
            b.effect(e, OpKind::CellAlloc(c0), NO_ORIGIN);
            b.effect(e, OpKind::CellStore { cell: c0, v: pair }, NO_ORIGIN);
            let bv = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c0),
                    path: Vec::new(),
                    mutable: true,
                },
                REF_PAIR_BAD,
                NO_ORIGIN,
            );
            let none_v = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_U32,
                NO_ORIGIN,
            );
            let bv_f0 = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(bv),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: OPT_U32,
                        },
                    ],
                    mutable: true,
                },
                REF_OPT,
                NO_ORIGIN,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: bv_f0,
                    v: none_v,
                },
                NO_ORIGIN,
            );
            let loaded = b.op(e, OpKind::Deref(bv), PAIR_BAD, NO_ORIGIN);
            let out = b.op(
                e,
                OpKind::Field {
                    base: loaded,
                    variant: None,
                    field: 0,
                },
                OPT_U32,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&tbl).expect("pre non-transparent verify");
            assert!(
                !super::super::promote_cell_borrows(&mut func, &tbl),
                "SOUNDNESS: StoreThrough into non-transparent 2-field struct MUST fail closed"
            );
        }
    }

    #[test]
    fn wave7_pea_tracks_single_owner_view_through_loop_param_and_fails_closed() {
        use crate::jir::semantic::{BinaryOp, ConstTree};

        // Task 2a (`rgl` `filter_map::fold`): single-owner `slice::Iter`-like struct `{ a, pos }`
        // whose `&mut` `BorrowView` passes through a loop header `BlockParam`.
        const BOOL: TypeId = TypeId(710);
        const MUT_I32: TypeId = TypeId(711);
        const MUT_PAIR: TypeId = REF;

        let mut tbl = table();
        tbl.insert(descriptor(BOOL, TypeKind::Bool, JsFacts::plain(BOOL)));
        tbl.insert(descriptor(
            MUT_I32,
            TypeKind::Reference {
                pointee: I32,
                mutable: true,
            },
            JsFacts::plain(MUT_I32),
        ));
        let mk_item = |n: u64| ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        };

        // 1. Positive: single local `PAIR` whose `BorrowView` passes into loop header `BlockParam`.
        {
            let mut b = FuncBuilder::new(
                mk_item(7711),
                Signature {
                    arguments: vec![I32, I32],
                    result: I32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let end = b.param(I32, NO_ORIGIN);
            let init = b.param(I32, NO_ORIGIN);
            let lp = b.block();
            let body = b.block();
            let done = b.block();

            let iter_agg = b.op(
                e,
                OpKind::Aggregate {
                    ty: PAIR,
                    variant: 0,
                    active_field: None,
                    fields: vec![init, end],
                },
                PAIR,
                NO_ORIGIN,
            );
            let view = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(iter_agg),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_PAIR,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Goto(BlockTarget::new(lp, vec![view])));

            let p_view = b.block_param(lp, MUT_PAIR, NO_ORIGIN);
            let snap = b.op(lp, OpKind::Deref(p_view), PAIR, NO_ORIGIN);
            let cur_pos = b.op(
                lp,
                OpKind::Field {
                    base: snap,
                    variant: None,
                    field: 0,
                },
                I32,
                NO_ORIGIN,
            );
            let cur_end = b.op(
                lp,
                OpKind::Field {
                    base: snap,
                    variant: None,
                    field: 1,
                },
                I32,
                NO_ORIGIN,
            );
            let eq = b.op(
                lp,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: cur_pos,
                    r: cur_end,
                    ty: I32,
                },
                BOOL,
                NO_ORIGIN,
            );
            b.terminate(
                lp,
                RTerm::Switch {
                    scrut: eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, body)],
                    default: BlockTarget::bare(done),
                },
            );

            let one = b.op(
                body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                I32,
                NO_ORIGIN,
            );
            let next_pos = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur_pos,
                    r: one,
                    ty: I32,
                },
                I32,
                NO_ORIGIN,
            );
            let pos_ptr = b.op(
                body,
                OpKind::BorrowView {
                    root: Root::Value(p_view),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: I32 }],
                    mutable: true,
                },
                MUT_I32,
                NO_ORIGIN,
            );
            b.effect(
                body,
                OpKind::StoreThrough {
                    ptr: pos_ptr,
                    v: next_pos,
                },
                NO_ORIGIN,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(lp, vec![p_view])));
            b.terminate(done, RTerm::Return(Some(cur_pos)));

            let mut func = b.finish();
            func.verify(&tbl).expect("pre loop view param verify");
            let stats = run(&mut func, &tbl);
            func.verify(&tbl).expect("post loop view param verify");
            assert!(
                stats.scalarized >= 1 && stats.escaped == 0,
                "single-owner BorrowView through loop BlockParam must scalarize cleanly: {stats:?}"
            );
            assert!(
                !func.blocks.iter().any(|blk| {
                    blk.plain_ops
                        .iter()
                        .any(|op| matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == PAIR))
                }),
                "PAIR aggregate must be completely eliminated:\n{func:#?}"
            );
        }

        // 2. Negative (fail-closed): merge `BlockParam` combining `BorrowView`s of TWO distinct
        //    local `PAIR` nodes MUST fail closed and escape both nodes!
        {
            let mut b = FuncBuilder::new(
                mk_item(7712),
                Signature {
                    arguments: vec![BOOL, I32],
                    result: I32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let cond = b.param(BOOL, NO_ORIGIN);
            let x = b.param(I32, NO_ORIGIN);
            let left = b.block();
            let right = b.block();
            let merge = b.block();

            let p1 = b.op(
                e,
                OpKind::Aggregate {
                    ty: PAIR,
                    variant: 0,
                    active_field: None,
                    fields: vec![x, x],
                },
                PAIR,
                NO_ORIGIN,
            );
            let p2 = b.op(
                e,
                OpKind::Aggregate {
                    ty: PAIR,
                    variant: 0,
                    active_field: None,
                    fields: vec![x, x],
                },
                PAIR,
                NO_ORIGIN,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, left)],
                    default: BlockTarget::bare(right),
                },
            );
            let v1 = b.op(
                left,
                OpKind::BorrowView {
                    root: Root::Value(p1),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_PAIR,
                NO_ORIGIN,
            );
            b.terminate(left, RTerm::Goto(BlockTarget::new(merge, vec![v1])));
            let v2 = b.op(
                right,
                OpKind::BorrowView {
                    root: Root::Value(p2),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_PAIR,
                NO_ORIGIN,
            );
            b.terminate(right, RTerm::Goto(BlockTarget::new(merge, vec![v2])));

            let pm = b.block_param(merge, MUT_PAIR, NO_ORIGIN);
            let d = b.op(merge, OpKind::Deref(pm), PAIR, NO_ORIGIN);
            let out = b.op(
                merge,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 0,
                },
                I32,
                NO_ORIGIN,
            );
            b.terminate(merge, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&tbl).expect("pre two-node merge verify");
            let stats = run(&mut func, &tbl);
            func.verify(&tbl).expect("post two-node merge verify");
            assert_eq!(
                stats.scalarized, 0,
                "SOUNDNESS: BlockParam merging views of two distinct nodes MUST fail closed: {stats:?}"
            );
        }
    }

    #[test]
    fn wave7_nested_multi_enum_and_scalar_only_deref_enum_soundness() {
        use crate::jir::semantic::ConstTree;
        use crate::jir::types::{EnumTagLayout, PointerForm, SpecializedEnumRepr};
        use std::num::NonZeroU64;

        // Task 2b (`set_styles` `FlatMap`): nested `MultiEnum` `Fuse<Option<u32>>` inside an
        // outer struct `Flat { iter: Fuse, extra: i32 }`.
        // - Positive: `d = Deref(BorrowView(flat, [Field(0)]))` only reads `Discriminant(d)` while
        //   inner `Option<u32>` is mutated via `StoreThrough(None)` -> scalarizes cleanly!
        // - Negative (snapshot soundness): if `d` reads `Field(d, Some, 0)` (the nested child) and
        //   inner `Option<u32>` is mutated before reading `d`'s child -> MUST fail closed!
        const U8: TypeId = TypeId(720);
        const INNER_OPT: TypeId = TypeId(721);
        const OUTER_FUSE: TypeId = TypeId(722);
        const FLAT_WRAP: TypeId = TypeId(723);
        const REF_FLAT: TypeId = TypeId(724);
        const REF_FUSE: TypeId = TypeId(725);
        const REF_INNER: TypeId = TypeId(726);

        let desc = |id: TypeId, kind: TypeKind, layout: LayoutFacts, js: JsFacts| TypeDescriptor {
            id,
            name: None,
            kind,
            layout,
            js,
        };
        let mk_item = |n: u64| ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        };

        let mut tbl = table();
        tbl.insert(desc(
            U8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            LayoutFacts::sized(1, NonZeroU64::MIN),
            JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(U8)
            },
        ));
        let mut inner_js = js(INNER_OPT, Vec::new(), false);
        inner_js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        tbl.insert(desc(
            INNER_OPT,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 721,
                },
                args: vec![I32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(0),
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(1),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: I32,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            inner_js,
        ));
        tbl.set_specialized_enum_repr(
            INNER_OPT,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        let mut fuse_js = js(OUTER_FUSE, Vec::new(), false);
        fuse_js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        tbl.insert(desc(
            OUTER_FUSE,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 722,
                },
                args: vec![INNER_OPT],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(0),
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: StrId(1),
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: INNER_OPT,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            fuse_js,
        ));
        tbl.set_specialized_enum_repr(
            OUTER_FUSE,
            SpecializedEnumRepr::SentinelNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
                some_field: FieldIdx(0),
            },
        );
        let flat_fields = vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: OUTER_FUSE,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: I32,
                offset: 12,
            },
        ];
        tbl.insert(desc(
            FLAT_WRAP,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 723,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(flat_fields.clone()),
                    meta: StructMeta::default(),
                },
            },
            LayoutFacts::sized(16, NonZeroU64::new(4).unwrap()),
            js(FLAT_WRAP, flat_fields, true),
        ));
        for (id, pt) in [
            (REF_FLAT, FLAT_WRAP),
            (REF_FUSE, OUTER_FUSE),
            (REF_INNER, INNER_OPT),
        ] {
            tbl.insert(desc(
                id,
                TypeKind::Reference {
                    pointee: pt,
                    mutable: true,
                },
                LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(id)
                },
            ));
        }

        let build_flat = |hash: u64, read_nested_payload_after_mutate: bool| {
            let mut b = FuncBuilder::new(
                mk_item(hash),
                Signature {
                    arguments: vec![I32],
                    result: U8,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let x = b.param(I32, NO_ORIGIN);
            let inner = b.op(
                e,
                OpKind::Aggregate {
                    ty: INNER_OPT,
                    variant: 1,
                    active_field: None,
                    fields: vec![x],
                },
                INNER_OPT,
                NO_ORIGIN,
            );
            let fuse = b.op(
                e,
                OpKind::Aggregate {
                    ty: OUTER_FUSE,
                    variant: 1,
                    active_field: None,
                    fields: vec![inner],
                },
                OUTER_FUSE,
                NO_ORIGIN,
            );
            let flat = b.op(
                e,
                OpKind::Aggregate {
                    ty: FLAT_WRAP,
                    variant: 0,
                    active_field: None,
                    fields: vec![fuse, x],
                },
                FLAT_WRAP,
                NO_ORIGIN,
            );
            let bv_flat = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(flat),
                    path: Vec::new(),
                    mutable: true,
                },
                REF_FLAT,
                NO_ORIGIN,
            );
            let bv_fuse = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(bv_flat),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: OUTER_FUSE,
                        },
                    ],
                    mutable: true,
                },
                REF_FUSE,
                NO_ORIGIN,
            );
            // `d = Deref(bv_fuse)` (`DerefEnum(fuse)`).
            let d = b.op(e, OpKind::Deref(bv_fuse), OUTER_FUSE, NO_ORIGIN);
            let d_tag = b.op(e, OpKind::Discriminant(d), U8, NO_ORIGIN);
            // Mutate nested `INNER_OPT` inside `fuse` to `None`.
            let bv_inner = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(bv_fuse),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: INNER_OPT,
                        },
                    ],
                    mutable: true,
                },
                REF_INNER,
                NO_ORIGIN,
            );
            let inner_none = b.op(
                e,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                INNER_OPT,
                NO_ORIGIN,
            );
            b.effect(
                e,
                OpKind::StoreThrough {
                    ptr: bv_inner,
                    v: inner_none,
                },
                NO_ORIGIN,
            );
            let out = if read_nested_payload_after_mutate {
                let d_inner = b.op(
                    e,
                    OpKind::Field {
                        base: d,
                        variant: Some(1),
                        field: 0,
                    },
                    INNER_OPT,
                    NO_ORIGIN,
                );
                b.op(e, OpKind::Discriminant(d_inner), U8, NO_ORIGIN)
            } else {
                d_tag
            };
            b.terminate(e, RTerm::Return(Some(out)));
            b.finish()
        };

        // Positive: `d` only reads `Discriminant(d)` -> whole `Flat` + `Fuse` + `Inner` scalarizes!
        let mut f_ok = build_flat(7721, false);
        f_ok.verify(&tbl).expect("pre nested multi-enum ok");
        let stats_ok = run(&mut f_ok, &tbl);
        f_ok.verify(&tbl).expect("post nested multi-enum ok");
        assert!(
            stats_ok.scalarized >= 3 && stats_ok.escaped == 0,
            "scalar-only DerefEnum over nested MultiEnum must scalarize completely: {stats_ok:?}"
        );

        // Negative (snapshot soundness): reading `Field(d, Some, 0)` after mutating `inner` MUST
        // fail closed so `d` cannot observe the post-`Deref` mutation!
        let mut f_bad = build_flat(7722, true);
        f_bad.verify(&tbl).expect("pre nested multi-enum bad");
        let stats_bad = run(&mut f_bad, &tbl);
        f_bad.verify(&tbl).expect("post nested multi-enum bad");
        assert!(
            f_bad.blocks.iter().any(|blk| {
                blk.plain_ops.iter().any(|op| {
                    matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == OUTER_FUSE)
                })
            }),
            "SOUNDNESS: DerefEnum reading nested mutated MultiEnum child MUST fail closed: {stats_bad:?}"
        );
    }

    #[test]
    fn shared_def_use_cache_reuses_on_noop_and_invalidates_on_mutation() {
        use super::super::copy_elide::{
            elide_cross_block_copies, elide_non_scalarizable_copies, CopyElideCache, CopyElideOpts,
        };
        use super::super::slice_sink::{
            forward_slice_views_with_presence, DefUseCache, SliceForwardPhase,
        };
        use super::super::{Cfg, PeaPresence, RefTypeCache};
        use crate::jir::repr::FuncMut;
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary,
            StructMeta, TypeDescriptor,
        };

        const I32: TypeId = TypeId(1);
        const ARR2: TypeId = TypeId(2);
        const WRAP: TypeId = TypeId(3);
        let mk_item = |local_hash: u64| ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash,
            },
            instantiation: 0,
        };

        let mut tbl = TypeTable::new();
        tbl.insert(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(I32),
        });
        let mut arr_js = JsFacts::plain(ARR2);
        arr_js.needs_clone = true;
        tbl.insert(TypeDescriptor {
            id: ARR2,
            name: None,
            kind: TypeKind::Array {
                element: I32,
                length: 2,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: arr_js,
        });
        let mut wrap_js = JsFacts::plain(WRAP);
        wrap_js.needs_clone = true;
        tbl.insert(TypeDescriptor {
            id: WRAP,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 9301,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: ARR2,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: wrap_js,
        });

        // 1. No-op sub-passes share a single `DefUse` build across `PrePea` + `copy_elide` + `PostPea`.
        //    `a` is aliased in a returned `WRAP` alongside `c = Copy(a)` (with a `Tuple` return so
        //    neither `Copy` can promote to `Move`, yet `DefUse` is queried by `copy_elide` and
        //    `fold_immutable_aggregate_fields`).
        const PAIR_ARR: TypeId = TypeId(4);
        let mut pair_js = JsFacts::plain(PAIR_ARR);
        pair_js.needs_clone = true;
        tbl.insert(TypeDescriptor {
            id: PAIR_ARR,
            name: None,
            kind: TypeKind::Tuple(vec![ARR2, ARR2]),
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
            js: pair_js,
        });
        {
            let mut b = FuncBuilder::new(
                mk_item(9302),
                Signature {
                    arguments: vec![ARR2],
                    result: PAIR_ARR,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let a = b.param(ARR2, NO_ORIGIN);
            let c = b.op(entry, OpKind::Copy(a), ARR2, NO_ORIGIN);
            let out = b.op(
                entry,
                OpKind::Aggregate {
                    ty: PAIR_ARR,
                    variant: 0,
                    active_field: None,
                    fields: vec![a, c],
                },
                PAIR_ARR,
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(Some(out)));
            let mut func = b.finish();
            func.verify(&tbl).expect("pre verify");
            let cfg = Cfg::of(&func);
            let presence = PeaPresence::scan(&func, &tbl, None);
            let mut du_cache = DefUseCache::new();
            let mut copy_cache = CopyElideCache::new();
            let mut reach = None;
            let mut ref_cache = RefTypeCache::default();

            let (changed, _) = FuncMut::track(&mut func, |fm| {
                let c1 = forward_slice_views_with_presence(
                    fm,
                    &tbl,
                    None,
                    &cfg,
                    SliceForwardPhase::PrePea,
                    presence,
                    false,
                    &mut du_cache,
                );
                let c2 = elide_non_scalarizable_copies(
                    fm,
                    &tbl,
                    &cfg,
                    &mut reach,
                    &mut ref_cache,
                    &mut copy_cache,
                    &mut du_cache,
                    Some(presence),
                )
                .changed;
                let c3 = elide_cross_block_copies(
                    fm,
                    &tbl,
                    &cfg,
                    &mut reach,
                    &mut ref_cache,
                    &mut copy_cache,
                    &mut du_cache,
                    CopyElideOpts {
                        presence: Some(presence),
                        post_clean_only_dead_copies: false,
                    },
                );
                let c4 = forward_slice_views_with_presence(
                    fm,
                    &tbl,
                    None,
                    &cfg,
                    SliceForwardPhase::PostPea,
                    presence,
                    false,
                    &mut du_cache,
                );
                c1 || c2 || c3 || c4
            });
            assert!(!changed);
            assert_eq!(
                du_cache.build_count(),
                1,
                "DefUse must be built at most once across no-op sub-passes"
            );
        }

        // 2. Mutating sub-pass (`elide_cross_block_copies`) strictly invalidates `du_cache`,
        //    forcing a fresh `DefUse` build on the next sub-pass that queries it.
        {
            let mut b = FuncBuilder::new(
                mk_item(9303),
                Signature {
                    arguments: vec![I32],
                    result: WRAP,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let x = b.param(I32, NO_ORIGIN);
            let arr = b.op(entry, OpKind::Repeat { v: x, count: 2 }, ARR2, NO_ORIGIN);
            let copy = b.op(entry, OpKind::Copy(arr), ARR2, NO_ORIGIN);
            let w = b.op(
                entry,
                OpKind::Aggregate {
                    ty: WRAP,
                    variant: 0,
                    active_field: None,
                    fields: vec![copy],
                },
                WRAP,
                NO_ORIGIN,
            );
            b.terminate(entry, RTerm::Return(Some(w)));
            let mut func = b.finish();
            func.verify(&tbl).expect("pre verify");
            let cfg = Cfg::of(&func);
            let mut du_cache = DefUseCache::new();
            let mut copy_cache = CopyElideCache::new();
            let mut reach = None;
            let mut ref_cache = RefTypeCache::default();

            let (changed, _) = FuncMut::track(&mut func, |fm| {
                elide_cross_block_copies(
                    fm,
                    &tbl,
                    &cfg,
                    &mut reach,
                    &mut ref_cache,
                    &mut copy_cache,
                    &mut du_cache,
                    CopyElideOpts {
                        presence: None,
                        post_clean_only_dead_copies: false,
                    },
                )
            });
            assert!(changed, "fresh Repeat Copy must promote to Move");
            func.verify(&tbl).expect("post verify");
            let builds_after_mutate = du_cache.build_count();
            assert!(
                builds_after_mutate >= 2,
                "mutating pass must invalidate DefUseCache so subsequent fixpoint iter rebuilds it (got {builds_after_mutate})"
            );
        }
    }

    #[test]
    fn copy_of_escaped_block_param_without_field_access_never_splits_into_fields() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::repr::Root;
        use crate::jir::semantic::CallSemantic;
        use crate::jir::types::PointerForm;

        const ITER_TY: TypeId = TypeId(71);
        const MUT_REF_ITER: TypeId = TypeId(72);

        let mk_item = |n: u64| ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        };

        let mut tbl = table();
        let iter_fields = IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: I32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: I32,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Index(2),
                ty: I32,
                offset: 8,
            },
        ]);
        tbl.insert(TypeDescriptor {
            id: ITER_TY,
            name: None,
            kind: TypeKind::Adt {
                def: mk_item(9400).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: iter_fields.clone(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(iter_fields),
                ..JsFacts::plain(ITER_TY)
            },
        });
        tbl.insert(TypeDescriptor {
            id: MUT_REF_ITER,
            name: None,
            kind: TypeKind::Reference {
                pointee: ITER_TY,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(MUT_REF_ITER)
            },
        });

        let mut b = FuncBuilder::new(
            mk_item(9401),
            Signature {
                arguments: Vec::new(),
                result: I32,
                abi: AbiSignature::default(),
            },
        );
        let bb0 = FuncBuilder::ENTRY;
        let bb1 = b.block();
        let bb2 = b.block();

        let call_iter = b.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9402),
                    link_name: StrId(1),
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ITER_TY,
            NO_ORIGIN,
        );
        b.terminate(bb0, RTerm::Goto(BlockTarget::new(bb1, vec![call_iter])));

        // `p_iter` is discovered as a `BlockParam` node, then escapes because its incoming
        // argument is a real `Call` result. `copy = Copy(p_iter)` has no field accesses and
        // flows into an escaped `&mut` call parameter `p_mut`: PEA must NOT split `copy`
        // into baseline `Field(0..3)` + `Aggregate(ITER_TY)`, which corrupts opaque native
        // collection iterators whose runtime fields differ from baseline Rust fields.
        let p_iter = b.block_param(bb1, ITER_TY, NO_ORIGIN);
        let copy = b.op(bb1, OpKind::Copy(p_iter), ITER_TY, NO_ORIGIN);
        b.terminate(bb1, RTerm::Goto(BlockTarget::new(bb2, vec![copy])));

        let p_mut = b.block_param(bb2, ITER_TY, NO_ORIGIN);
        let r = b.op(
            bb2,
            OpKind::BorrowView {
                root: Root::Value(p_mut),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_ITER,
            NO_ORIGIN,
        );
        let res = b.op(
            bb2,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item(9403),
                    link_name: StrId(2),
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            NO_ORIGIN,
        );
        b.terminate(bb2, RTerm::Return(Some(res)));

        let mut func = b.finish();
        func.verify(&tbl).expect("pre verify");
        run(&mut func, &tbl);
        func.verify(&tbl).expect("post verify");

        let fabricated_fields = func.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Field { .. } | OpKind::Aggregate { ty: ITER_TY, .. }
                )
            })
        });
        assert!(
            !fabricated_fields,
            "PEA must not fabricate baseline Field/Aggregate splits for CopyOf(escaped BlockParam) with no field accesses:\n{func:#?}"
        );
    }
}
