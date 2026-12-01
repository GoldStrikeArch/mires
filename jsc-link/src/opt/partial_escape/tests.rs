//! The property the pass owes: it changes what a function *is*, never what it computes.
//!
//! Every function of the fixture corpus (`build/**/*.o`, and the sysroots' `libcore` too under
//! `RCGJS_SSA_FIXTURES=core`) is built to JIR-R, run on generated arguments by the JIR-R
//! interpreter, rewritten, verified, and run again — and the two runs have to agree on the result
//! *and* the call/drop trace. A construct the interpreter does not model traps the same way on
//! both sides, so it is skipped rather than counted.
//!
//! The corpus is whatever `build/` holds, so on a checkout that has not run the suites the test
//! reports that it found nothing and passes — unless `RCGJS_SSA_FIXTURES_REQUIRED=1` says the
//! corpus must be there.

#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block JIR fixtures inline"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rcgjs_interp::Value;
use rcgjs_object::object;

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
    let core = std::env::var("RCGJS_SSA_FIXTURES").is_ok_and(|value| value == "core");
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
    let table = &object.interns.types;
    let interns = &object.interns;
    let mut decoded = Vec::new();
    let mut results: BTreeMap<StrId, TypeId> = BTreeMap::new();
    for item in &object.summaries {
        let Ok(Some((body, origins))) = object.decode_verified(item) else {
            continue;
        };
        if !body.kind.is_function() {
            continue;
        }
        if let Some(index) = interns
            .strings
            .iter()
            .position(|string| string == &item.key.link_name)
        {
            results.insert(StrId(index as u32), body.signature.result);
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
        let mut after = before.clone();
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
                .params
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
    use crate::jir::repr::{CellId, FuncBuilder, OpKind, Proj, RTerm, Root};
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, Callee, ConstTree, DefinitionId, ItemId, Signature,
        TypeId,
    };
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts, NominalForm,
        PointerForm, TypeDescriptor, TypeKind, TypeMeta, VariantDescriptor,
    };
    use crate::jir::{CallerLocation, InlineHint};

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
        JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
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
                int: Some(IntFacts {
                    signed: true,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                ..js_facts(I32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts {
                sized: true,
                size: Some(1),
                align: Some(1),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: js_facts(BOOL),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_I32,
            name: None,
            kind: TypeKind::Reference {
                pointee: I32,
                mutable: false,
            },
            layout: LayoutFacts {
                sized: true,
                size: Some(4),
                align: Some(4),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                pointer_form: Some(PointerForm::Slot),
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
            layout: LayoutFacts {
                sized: true,
                size: Some(4),
                align: Some(4),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                pointer_form: Some(PointerForm::Slot),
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
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: pair_name,
                    logical_discr: 0,
                    physical_tag: None,
                    fields: fields.clone(),
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            layout: LayoutFacts {
                sized: true,
                size: Some(8),
                align: Some(4),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields,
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
            layout: LayoutFacts {
                sized: true,
                size: Some(4),
                align: Some(4),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                pointer_form: Some(PointerForm::Thin),
                ..js_facts(REF_PAIR)
            },
        });
        let maybe_name = interns.intern_str("MaybeUninitPair");
        interns.intern_type(TypeDescriptor {
            id: MAYBE_PAIR,
            name: Some(maybe_name),
            kind: TypeKind::Adt {
                def: item(98).definition,
                form: NominalForm::Union,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: maybe_name,
                    logical_discr: 0,
                    physical_tag: None,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_a),
                        ty: PAIR,
                        offset: 0,
                    }],
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            layout: LayoutFacts {
                sized: true,
                size: Some(8),
                align: Some(4),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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

        let opts = crate::opts::Opts {
            optimizer: crate::opts::OptimizerMode::On,
            ..crate::opts::Opts::default()
        };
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
            !func.params.contains(&first_store),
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
                    callee: Callee::Direct {
                        item: item(9),
                        link_name: sink_str,
                    },
                    function: None,
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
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
                    ConstTree::Scalar { bits: 99, bytes: 4 },
                    ConstTree::Scalar {
                        bits: 100,
                        bytes: 4,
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
                    ConstTree::Scalar { bits: 99, bytes: 4 },
                    ConstTree::Scalar {
                        bits: 100,
                        bytes: 4,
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
            layout: LayoutFacts {
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                fields: vec![elem_field],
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            I32,
            O,
        );
        let c1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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

        b.terminate(FuncBuilder::ENTRY, RTerm::Goto(header, vec![c0, init_pair]));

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
                cases: vec![(0, exit_pack, Vec::new())],
                default: (body, Vec::new()),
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
        b.terminate(body, RTerm::Goto(header, vec![next_i, next_pair]));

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
        b.terminate(exit_pack, RTerm::Goto(sink, vec![arr]));

        let sink_param = b.block_param(sink, PAIR_ARR2, O);
        let _call = b.op(
            sink,
            OpKind::Call {
                callee: Callee::Direct {
                    item: item(99),
                    link_name: sink_str,
                },
                function: None,
                args: vec![sink_param],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
        use crate::jir::types::EnumRepr;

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
                bits: 8,
            },
            layout: LayoutFacts {
                sized: true,
                size: Some(1),
                align: Some(1),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    bits: 8,
                    repr: IntRepr::Number,
                }),
                ..js_facts(I8)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ORDERING,
            name: Some(ord_name),
            kind: TypeKind::Adt {
                def: item(910).definition,
                form: NominalForm::Enum,
                args: Vec::new(),
                variants: vec![
                    VariantDescriptor {
                        name: v_less,
                        logical_discr: -1,
                        physical_tag: None,
                        fields: Vec::new(),
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: v_equal,
                        logical_discr: 0,
                        physical_tag: None,
                        fields: Vec::new(),
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: v_greater,
                        logical_discr: 1,
                        physical_tag: None,
                        fields: Vec::new(),
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            layout: LayoutFacts {
                sized: true,
                size: Some(1),
                align: Some(1),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                enum_repr: Some(EnumRepr::Number {
                    signed: true,
                    bits: 8,
                }),
                is_primitive_enum: true,
                ..js_facts(ORDERING)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: OPT_ORDERING,
            name: Some(opt_name),
            kind: TypeKind::Adt {
                def: item(911).definition,
                form: NominalForm::Enum,
                args: Vec::new(),
                variants: vec![
                    VariantDescriptor {
                        name: v_none,
                        logical_discr: 0,
                        physical_tag: None,
                        fields: Vec::new(),
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: v_some,
                        logical_discr: 1,
                        physical_tag: None,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: ORDERING,
                            offset: 0,
                        }],
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            layout: LayoutFacts {
                sized: true,
                size: Some(1),
                align: Some(1),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                enum_repr: Some(EnumRepr::NullNiche {
                    none_variant: 0,
                    some_variant: 1,
                }),
                ..js_facts(OPT_ORDERING)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_OPT_ORDERING,
            name: None,
            kind: TypeKind::Reference {
                pointee: OPT_ORDERING,
                mutable: false,
            },
            layout: LayoutFacts {
                sized: true,
                size: Some(4),
                align: Some(4),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                pointer_form: Some(PointerForm::Slot),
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
            layout: LayoutFacts {
                sized: true,
                size: Some(4),
                align: Some(4),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                pointer_form: Some(PointerForm::Slot),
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
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: item(902),
                            link_name: callee_name,
                        },
                        function: None,
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                    I32,
                    O,
                    (next_block, Vec::new()),
                    (unwind, Vec::new()),
                );
                b.terminate(unwind, RTerm::Throw(None));
            } else {
                b.terminate(FuncBuilder::ENTRY, RTerm::Goto(next_block, Vec::new()));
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
                    cases: vec![(0, none_block, Vec::new())],
                    default: (some_block, Vec::new()),
                },
            );
            let f_const = b.op(
                none_block,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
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
                    bytes: 1,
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
                    (0, hot_ret, Vec::new()),
                    (1, cold_panic_a, Vec::new()),
                ],
                default: (cold_panic_b, Vec::new()),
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
                callee: Callee::Direct {
                    item: item(901),
                    link_name: panic_sym,
                },
                function: None,
                args: vec![r_a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
                callee: Callee::Direct {
                    item: item(901),
                    link_name: panic_sym,
                },
                function: None,
                args: vec![r_b],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
                rcgjs_interp::Value::Int {
                    value: 0,
                    bits: 32,
                    signed: true,
                },
                None,
            ),
            (
                rcgjs_interp::Value::Int {
                    value: 42,
                    bits: 32,
                    signed: true,
                },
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
                    cases: vec![(0, ret_bb, Vec::new())],
                    default: (cold_bb, Vec::new()),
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
                    callee: Callee::Direct {
                        item: item(901),
                        link_name: panic_sym,
                    },
                    function: None,
                    args: vec![rm],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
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
                    cases: vec![(0, ret_a, Vec::new())],
                    default: (ret_b, Vec::new()),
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
                    callee: Callee::Direct {
                        item: item(901),
                        link_name: panic_sym,
                    },
                    function: None,
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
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
                    cases: vec![(0, ret_bb, Vec::new())],
                    default: (loop_bb, Vec::new()),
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
                    callee: Callee::Direct {
                        item: item(901),
                        link_name: panic_sym,
                    },
                    function: None,
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
                O,
            );
            b.terminate(loop_bb, RTerm::Goto(loop_bb, Vec::new()));
            let mut func = b.finish();
            func.verify(table).expect("case 3 verify");
            assert!(!super::super::unbox_cells(&mut func, table));
            assert!(func.cells[cell].boxed);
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
    use crate::jir::repr::{FuncBuilder, RTerm};
    use crate::jir::semantic::{
        AbiSignature, CallSemantic, Callee, DefinitionId, ItemId, Signature,
    };
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts, NominalForm,
        TypeDescriptor, TypeKind, TypeMeta, VariantDescriptor,
    };
    use crate::jir::{CallerLocation, InlineHint, OriginId, StrId};

    const I32: TypeId = TypeId(1);
    const PAIR: TypeId = TypeId(2);
    const REF: TypeId = TypeId(3);
    const SLICE: TypeId = TypeId(4);
    const VIEW: TypeId = TypeId(5);
    const NO_ORIGIN: OriginId = OriginId(0);

    fn js(peeled: TypeId, fields: Vec<FieldDescriptor>, needs_clone: bool) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect: needs_clone,
            needs_clone,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields,
        }
    }

    fn descriptor(id: TypeId, kind: TypeKind, js: JsFacts) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts {
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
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
        int.int = Some(IntFacts {
            signed: true,
            bits: 32,
            repr: IntRepr::Number,
        });
        table.insert(descriptor(
            I32,
            TypeKind::Integer {
                signed: true,
                bits: 32,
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
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: StrId(0),
                    fields: vec![field(0), field(1)],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            js(PAIR, vec![field(0), field(1)], true),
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
        slice.layout.sized = false;
        table.insert(slice);
        let mut view = descriptor(
            VIEW,
            TypeKind::Reference {
                pointee: SLICE,
                mutable: false,
            },
            js(VIEW, Vec::new(), true),
        );
        view.js.pointer_form = Some(crate::jir::types::PointerForm::FatSlice);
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
                    ConstTree::Scalar { bits: 1, bytes: 4 },
                    ConstTree::Scalar { bits: 2, bytes: 4 },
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
                func.values[value].carrier = Carrier::SliceView;
            }
            let policy = crate::opt::observed_carriers(&func);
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
                    .filter(|v| v.carrier == Carrier::SliceView)
                    .count(),
                1 + usize::from(native_read.is_some()),
                "{access}: retained carriers"
            );
        }
    }

    #[test]
    fn retained_carriers_survive_parameters_copies_conversions_and_edges() {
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
                ConstTree::Scalar { bits: 1, bytes: 4 },
                ConstTree::Scalar { bits: 2, bytes: 4 },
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
                cases: vec![(0, merge, vec![native])],
                default: (merge, vec![copied]),
            },
        );
        let baseline = b.op(
            merge,
            OpKind::Convert {
                v: merged,
                from: Carrier::SliceView,
                to: Carrier::Baseline,
            },
            VIEW,
            OriginId(6),
        );
        b.terminate(merge, RTerm::Return(Some(baseline)));
        let mut func = b.finish();
        for value in [native, copied, merged] {
            func.values[value].carrier = Carrier::SliceView;
        }
        let policy = crate::opt::observed_carriers(&func);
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
        assert_eq!(
            func.blocks
                .iter()
                .flat_map(|block| block.all_ops())
                .filter(|op| matches!(op.kind, OpKind::Convert { .. }))
                .count(),
            1,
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
                callee: Callee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            PAIR,
            NO_ORIGIN,
        );
        let local = b.op(entry, OpKind::Copy(returned), PAIR, NO_ORIGIN);
        let seven = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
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
                    bytes: 4,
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
                callee: Callee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                function: None,
                args: vec![view],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            I32,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: I32,
                cases: vec![(0, left, Vec::new())],
                default: (right, Vec::new()),
            },
        );
        b.terminate(left, RTerm::Goto(merge, vec![from_caller]));
        let scalar = |b: &mut FuncBuilder, value: u128| {
            b.op(
                right,
                OpKind::Const(ConstTree::Scalar {
                    bits: value,
                    bytes: 4,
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
        b.terminate(right, RTerm::Goto(merge, vec![built]));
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
        state_js.enum_repr = Some(EnumRepr::Tag { fieldless: false });
        tbl.insert(descriptor(
            STATE,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 10,
                },
                args: Vec::new(),
                form: NominalForm::Enum,
                variants: vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: StrId(1),
                        fields: vec![field(0)],
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: StrId(2),
                        fields: vec![field(0), field(1)],
                        logical_discr: 2,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: StrId(3),
                        fields: vec![field(0)],
                        logical_discr: 3,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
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
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: StrId(0),
                    fields: nine_fields.clone(),
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            js(NINE_FIELD, nine_fields, true),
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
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
        b.terminate(entry, RTerm::Goto(header, vec![zero, init_state]));

        let iter_p = b.block_param(header, I32, NO_ORIGIN);
        let state_p = b.block_param(header, state_ty, NO_ORIGIN);
        let one = b.op(
            header,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
                cases: vec![(0, arm_idle, Vec::new()), (1, arm_scan, Vec::new())],
                default: (arm_other, Vec::new()),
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
        b.terminate(arm_idle, RTerm::Goto(header, vec![next_i, state_p]));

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
        b.terminate(arm_scan, RTerm::Goto(header, vec![next_i, match_val]));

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
        b.terminate(arm_other, RTerm::Goto(exit, vec![state_p]));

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
                cases: vec![(0, left, Vec::new())],
                default: (right, Vec::new()),
            },
        );

        let c_idle = b.op(
            left,
            OpKind::Const(ConstTree::Variant {
                variant: 0,
                fields: Vec::new(),
            }),
            state_ty,
            NO_ORIGIN,
        );
        b.terminate(left, RTerm::Goto(merge, vec![c_idle]));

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
        b.terminate(right, RTerm::Goto(merge, vec![v_emit]));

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
                callee: Callee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 99,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                function: None,
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
        zst.layout.zst = true;
        tbl.insert(zst);

        // `enum Mode { Unit(()), Other }` — `fieldless: true`, yet variant 0 carries a ZST field.
        let mode_ty = TypeId(11);
        let mut mode_js = js(mode_ty, Vec::new(), false);
        mode_js.enum_repr = Some(EnumRepr::Tag { fieldless: true });
        tbl.insert(descriptor(
            mode_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 81,
                },
                args: Vec::new(),
                form: NominalForm::Enum,
                variants: vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: zst_ty,
                            offset: 0,
                        }],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: StrId(1),
                        fields: Vec::new(),
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            mode_js,
        ));

        let outer_ty = TypeId(12);
        let mut outer_js = js(outer_ty, Vec::new(), true);
        outer_js.enum_repr = Some(EnumRepr::Tag { fieldless: false });
        tbl.insert(descriptor(
            outer_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 82,
                },
                args: Vec::new(),
                form: NominalForm::Enum,
                variants: vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: I32,
                            offset: 0,
                        }],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: StrId(1),
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: mode_ty,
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
                cases: vec![(0, left, Vec::new())],
                default: (right, Vec::new()),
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
        b.terminate(left, RTerm::Goto(merge, vec![v0]));

        let mode = b.op(
            right,
            OpKind::Const(ConstTree::Variant {
                variant: 1,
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
        b.terminate(right, RTerm::Goto(merge, vec![v1]));

        let merged = b.block_param(merge, outer_ty, NO_ORIGIN);
        let discr = b.op(merge, OpKind::Discriminant(merged), I32, NO_ORIGIN);
        b.terminate(
            merge,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: I32,
                cases: vec![(0, ret_num, Vec::new())],
                default: (ret_mode, Vec::new()),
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
                rcgjs_interp::Value::Int {
                    value: input,
                    bits: 32,
                    signed: true,
                },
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
        enum_js.enum_repr = Some(EnumRepr::Tag { fieldless: false });
        tbl.insert(descriptor(
            enum_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 84,
                },
                args: Vec::new(),
                form: NominalForm::Enum,
                variants: vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: StrId(1),
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: pair_ty,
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
            OpKind::Call {
                callee: Callee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 999,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                function: None,
                args: vec![a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            I32,
            NO_ORIGIN,
            (normal, Vec::new()),
            (unwind, Vec::new()),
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
                    rcgjs_interp::Value::Int {
                        value: i128::from(lv),
                        bits: 32,
                        signed: true,
                    },
                    None,
                ),
                (
                    rcgjs_interp::Value::Int {
                        value: i128::from(rv),
                        bits: 32,
                        signed: true,
                    },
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
                form: NominalForm::Struct,
                variants: vec![VariantDescriptor {
                    name: StrId(0),
                    fields: vec![outer_field.clone()],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            js(OUTER, vec![outer_field], true),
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
                rcgjs_interp::Value::Int {
                    value: 7,
                    bits: 32,
                    signed: true,
                },
                None,
            ),
            (
                rcgjs_interp::Value::Int {
                    value: 99,
                    bits: 32,
                    signed: true,
                },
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
}
