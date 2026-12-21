#![expect(
    clippy::too_many_lines,
    reason = "unit tests build multi-block JIR fixtures inline"
)]

use super::eligibility::independent_host;
use super::remap::{InternsPool, PreImportedCallee};
use super::*;
use crate::analysis::callgraph;
use crate::jir::interns::StrId;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    BlockTarget, Carrier, FuncBuilder, OpKind, RAssertMessage, RCallee, RTerm, Root, SwitchCase,
    ValueId,
};
use crate::jir::semantic::{
    AbiSignature, BinaryOp, CallSemantic, ConstTree, DefinitionId, HostPayload, InlineHint, ItemId,
    Signature, TypeId,
};
use crate::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
use crate::jir::OriginId;
use crate::opt::observed_carriers;

const O: OriginId = OriginId(0);
const I32: TypeId = TypeId(1);

fn item(n: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: n,
        },
        instantiation: 0,
    }
}

fn sig(args: usize) -> Signature {
    Signature {
        arguments: vec![I32; args],
        result: I32,
        abi: AbiSignature {
            parameters: args as u16,
            ..AbiSignature::default()
        },
    }
}

/// A one-object program: one interns table, an `i32` descriptor, and the funcs.
struct Prog {
    interns: Interns,
    funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
}

impl Prog {
    fn new() -> Prog {
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: I32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        Prog {
            interns,
            funcs: BTreeMap::new(),
        }
    }

    fn strid(&mut self, name: &str) -> StrId {
        self.interns.intern_str(name)
    }

    fn add(&mut self, name: &str, func: Func) {
        let carriers = observed_carriers(&func);
        let verified = func
            .into_verified_carriers::<PreAbi>(&self.interns.types, carriers)
            .unwrap_or_else(|err| panic!("test fixture `{name}` failed verification: {err}"));
        self.funcs
            .insert(JsName::new(name.to_owned()), Ok(verified));
    }

    /// Runs the inliner with an op-count size measure and the given budget/referrer knobs.
    fn run(&mut self, program_bytes: u64, sole: bool) -> InlineStats {
        let interns = &self.interns;
        let funcs = &mut self.funcs;
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|name| (name.clone(), interns)).collect();
        let graph = callgraph::build(funcs, &interns_map);
        let measure = |_: &JsName, func: &VerifiedFunc<PreAbi>, metadata: &Metadata<'_>| {
            Some(measurement(func, metadata))
        };
        let mut metadata = funcs
            .keys()
            .map(|name| {
                (
                    name.clone(),
                    Metadata {
                        universe: interns,
                        interns: std::borrow::Cow::Borrowed(interns),
                        origins: None,
                        header: None,
                        summary: None,
                    },
                )
            })
            .collect();
        let sole_referrer = move |_: &JsName, _: &JsName| sole;
        let mut sizes = BTreeMap::new();
        let mut items = ItemIndex::new();
        for (name, func) in funcs.iter() {
            if let Ok(func) = func {
                sizes.insert(name.clone(), measured(func));
                items.insert(
                    func.item,
                    crate::lower::js::host::ItemEntry {
                        name: name.as_str().to_owned(),
                        params: Some(func.sig.abi.parameters as usize),
                        result: Some(func.sig.result),
                        arguments: func.sig.arguments.clone(),
                        caller_location: func.sig.abi.caller_location,
                        caller_location_def: None,
                        is_core: false,
                        is_zst_closure_receiver: false,
                        standard: None,
                    },
                );
            }
        }
        run_with_config(
            funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &items,
                measure: &measure,
                sole_referrer: &sole_referrer,
                zombie_free: &|_: &JsName| true,
                program_bytes,
                sizes: &sizes,
                allow_std_post_repr: false,
                profile: None,
                call_retargets: None,
                fat_str: false,
            },
        )
    }

    fn func(&self, name: &str) -> &Func {
        self.funcs
            .get(&JsName::new(name.to_owned()))
            .and_then(|f| f.as_ref().ok())
            .expect("func")
    }

    fn calls_in(&self, name: &str) -> usize {
        self.func(name)
            .blocks
            .iter()
            .flat_map(|block| block.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
            .count()
    }
}

/// A toy size: ops cost one, calls cost fifty more, plus a constant.
/// Inlining a small callee therefore shrinks its
/// caller, the shape the pass pays for, while the budget tests can still starve it.
fn measured(func: &Func) -> u64 {
    let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
    let calls: u64 = func
        .blocks
        .iter()
        .flat_map(|b| b.all_ops())
        .filter(|op| matches!(op.kind, OpKind::Call { .. }))
        .count() as u64;
    ops + 50 * calls + 10
}

fn measurement(func: &Func, metadata: &Metadata<'_>) -> Measurement {
    let refs = func
        .blocks
        .iter()
        .flat_map(|block| block.all_ops())
        .filter_map(|op| {
            let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } = op.kind
            else {
                return None;
            };
            metadata
                .interns
                .str(link_name)
                .map(|name| JsName::new(name.to_owned()))
        })
        .collect();
    (measured(func), refs)
}

/// `fn g(x) { return x + 1; }`
fn add_one(prog: &mut Prog) -> Func {
    let _ = prog;
    let mut b = FuncBuilder::new(item(2), sig(1));
    let x = b.param(I32, O);
    let one = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
        I32,
        O,
    );
    let sum = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: one,
            ty: I32,
        },
        I32,
        O,
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
    b.finish()
}

/// `fn f(p) { return g(p); }`
fn calls_g(prog: &mut Prog) -> Func {
    let g = prog.strid("g");
    let mut b = FuncBuilder::new(item(1), sig(1));
    let p = b.param(I32, O);
    let r = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g,
            },
            args: vec![p],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
    b.finish()
}

#[test]
fn a_small_callee_is_spliced_and_the_call_disappears() {
    let mut prog = Prog::new();
    let g = add_one(&mut prog);
    let f = calls_g(&mut prog);
    prog.add("g", g);
    prog.add("f", f);
    let stats = prog.run(100_000, false);
    assert_eq!(stats.applied, 1);
    assert_eq!(stats.declined_budget, 0);
    assert_eq!(prog.calls_in("f"), 0, "the call was replaced by the body");
    assert!(stats.items.contains(&JsName::new("f".to_owned())));
    // The spliced body carries the callee's add.
    let has_add = prog.func("f").blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    ..
                }
            )
        })
    });
    assert!(has_add);
    // Inlining currently validates via `Func::verify` rather than emitting semantic witnesses.
    assert_eq!(stats.witnesses_recorded, 0);
    assert_eq!(stats.witnesses_failed, 0);
    assert!(stats.bytes_after <= stats.bytes_before);
}

#[test]
fn recursion_is_refused() {
    let mut prog = Prog::new();
    // `g` calls itself; `f` calls `g`: neither site is inlined.
    let g_name = prog.strid("g");
    let mut b = FuncBuilder::new(item(2), sig(1));
    let x = b.param(I32, O);
    let r = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g_name,
            },
            args: vec![x],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
    prog.add("g", b.finish());
    let f = calls_g(&mut prog);
    prog.add("f", f);
    let stats = prog.run(100_000, true);
    assert_eq!(stats.applied, 0);
    assert_eq!(prog.calls_in("f"), 1);
    assert_eq!(prog.calls_in("g"), 1);
}

#[test]
fn a_budget_overrun_declines_the_whole_site() {
    let mut prog = Prog::new();
    // Removing a sole callee still cannot spend more than the caller's lifted 16 KiB growth cap.
    let ext = prog.strid("ext_step");
    let mut b = FuncBuilder::new(item(2), sig(1));
    let x = b.param(I32, O);
    for _ in 0..400 {
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 99,
                    },
                    symbol: ext,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
    }
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
    let f = calls_g(&mut prog);
    prog.add("g", b.finish());
    prog.add("f", f);
    let before = prog.func("f").clone();
    let stats = prog.run(100_000, true);
    assert_eq!(stats.applied, 0);
    assert_eq!(stats.declined_budget, 1, "the decline is `cost.budget`");
    assert_eq!(prog.func("f"), &before, "no partial inline");
}

#[test]
fn a_committed_carrier_boundary_is_refused() {
    let mut prog = Prog::new();
    let mut g = add_one(&mut prog);
    g.values[ValueId(0)].carrier = Carrier::NativeBox;
    let f = calls_g(&mut prog);
    prog.add("g", g);
    prog.add("f", f);
    let stats = prog.run(100_000, true);
    assert_eq!(stats.applied, 0);
    assert_eq!(prog.calls_in("f"), 1);
}

#[test]
fn a_caller_location_callee_is_refused() {
    let mut prog = Prog::new();
    let mut g = add_one(&mut prog);
    g.sig.abi.caller_location = true;
    let f = calls_g(&mut prog);
    prog.add("g", g);
    prog.add("f", f);
    let stats = prog.run(100_000, true);
    assert_eq!(stats.applied, 0);
    assert_eq!(prog.calls_in("f"), 1);
}

#[test]
fn a_coroutine_shaped_callee_is_refused() {
    let mut prog = Prog::new();
    let mut b = FuncBuilder::new(item(2), sig(1));
    let x = b.param(I32, O);
    let t = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
        I32,
        O,
    );
    b.effect(
        FuncBuilder::ENTRY,
        OpKind::Assert {
            cond: t,
            expected: true,
            msg: RAssertMessage::ResumedAfterReturn(
                crate::jir::semantic::CoroutineKind::Coroutine { movable: false },
            ),
            track_caller: CallerLocation::None,
        },
        O,
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
    let f = calls_g(&mut prog);
    prog.add("g", b.finish());
    prog.add("f", f);
    let stats = prog.run(100_000, true);
    assert_eq!(stats.applied, 0);
    assert_eq!(prog.calls_in("f"), 1);
}

/// Template lowering owns item-local bindings, so its caller cannot be spliced.
#[test]
fn a_host_calling_callee_is_refused() {
    let mut prog = Prog::new();
    let host = prog.strid("h");
    let mut b = FuncBuilder::new(item(2), sig(1));
    let x = b.param(I32, O);
    let r = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(3),
                link_name: host,
            },
            args: vec![x],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(mires_object::jir::semantic::HostPayload::Block(
                mires_object::jir::interns::BytesId(0),
            )),
        },
        I32,
        O,
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
    let f = calls_g(&mut prog);
    prog.add("g", b.finish());
    prog.add("f", f);
    let stats = prog.run(100_000, false);
    assert_eq!(stats.applied, 0);
    assert_eq!(prog.calls_in("f"), 1);
}

#[test]
fn dynamic_host_import_refuses_item_owned_state() {
    let mut interns = Interns::new();
    for (marker, supported) in [
        ("mires.host.isnull", true),
        ("mires.host.invoke", true),
        ("mires.host.futurepromise", false),
        ("mires.host.unknown", false),
    ] {
        let section = interns.intern_str(marker);
        let payload = HostPayload::Marker {
            section,
            def: item(1).definition,
            helpers: Vec::new(),
        };
        assert_eq!(independent_host(&payload, &interns, false), supported);
    }
}

#[test]
fn cross_object_import_preserves_metadata_and_rolls_back_as_one_transaction() {
    use crate::jir::origin::{Origin, OriginKind, OriginTable, SourceFact};
    use mires_object::object::Header;
    use std::borrow::Cow;
    fn origins(interns: &mut Interns, file: &str) -> OriginTable {
        let file = interns.intern_str(file);
        let source = interns.intern_source_fact(SourceFact {
            file,
            line: 17,
            col: 4,
        });
        OriginTable {
            origins: mires_object::index_vec::IndexVec::from(vec![Origin {
                kind: OriginKind::Statement,
                source: Some(source),
                local_name: None,
                inline_stack: Vec::new(),
            }]),
            statements: Vec::new(),
            terminators: mires_object::index_vec::IndexVec::new(),
            locals: mires_object::index_vec::IndexVec::new(),
            item_path: file,
            root: Some(source),
        }
    }
    for failure in [None, Some("type"), Some("object"), Some("cost")] {
        let mut caller = Prog::new();
        caller.strid("caller-only");
        let f = calls_g(&mut caller);
        let caller_origins = origins(&mut caller.interns, "caller.rs");
        let mut provider = Prog::new();
        let intrinsic = provider.strid("black_box");
        assert_eq!(intrinsic, StrId(0));
        let provider_origins = origins(&mut provider.interns, "provider.rs");
        let array = TypeId(2);
        let mut array_type = provider.interns.ty(I32).unwrap().clone();
        array_type.id = array;
        array_type.kind = TypeKind::Array {
            element: I32,
            length: 2,
        };
        array_type.js.peeled = array;
        array_type.js.int = None;
        array_type.js.is_indirect = true;
        array_type.js.needs_clone = true;
        provider.interns.intern_type(array_type);
        let mut b = FuncBuilder::new(item(2), sig(1));
        let x = b.param(I32, O);
        let pack = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: array,
                variant: 0,
                active_field: None,
                fields: vec![x, x],
            },
            array,
            O,
        );
        let field = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: pack,
                variant: None,
                field: 1,
            },
            I32,
            O,
        );
        let result = b.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: intrinsic,
                types: vec![I32],
                fallback: None,
                args: vec![field],
                track_caller: CallerLocation::None,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(result)));
        let g = b.finish();
        g.verify(&provider.interns.types).unwrap();
        let header = Header {
            jir_schema: crate::jir::JIR_SCHEMA,
            rustc_version_hash: 7,
            data_layout: "wasm32".to_owned(),
            crate_name: "caller".to_owned(),
            codec: crate::jir::codec::Codec::Deflate,
            hash: crate::jir::hash::HashAlgorithm::SipHash13x128,
        };
        let mut provider_header = header.clone();
        provider_header.crate_name = "provider".to_owned();
        if failure == Some("object") {
            provider_header.rustc_version_hash += 1;
        }
        if failure == Some("type") {
            let mut ty = provider.interns.ty(I32).unwrap().clone();
            ty.layout.drop = mires_object::jir::types::DropKind::Structural;
            provider.interns.types.replace(ty);
        }
        let f_name = JsName::new("f".to_owned());
        let g_name = JsName::new("g".to_owned());
        let mut funcs = BTreeMap::from([
            (
                f_name.clone(),
                Ok(f.clone()
                    .into_verified::<PreAbi>(&caller.interns.types)
                    .expect("f verifies")),
            ),
            (
                g_name.clone(),
                Ok(g.clone()
                    .into_verified::<PreAbi>(&provider.interns.types)
                    .expect("g verifies")),
            ),
        ]);
        let interns_map = BTreeMap::from([
            (f_name.clone(), &caller.interns),
            (g_name.clone(), &provider.interns),
        ]);
        let graph = callgraph::build(&funcs, &interns_map);
        let mut metadata = BTreeMap::from([
            (
                f_name.clone(),
                Metadata {
                    universe: &caller.interns,
                    interns: Cow::Borrowed(&caller.interns),
                    origins: Some(Cow::Borrowed(&caller_origins)),
                    header: Some(&header),
                    summary: None,
                },
            ),
            (
                g_name.clone(),
                Metadata {
                    universe: &provider.interns,
                    interns: Cow::Borrowed(&provider.interns),
                    origins: Some(Cow::Borrowed(&provider_origins)),
                    header: Some(&provider_header),
                    summary: None,
                },
            ),
        ]);
        let sizes = BTreeMap::from([
            (f_name.clone(), measured(&f)),
            (g_name.clone(), measured(&g)),
        ]);
        let measure = |_: &JsName, func: &VerifiedFunc<PreAbi>, metadata: &Metadata<'_>| {
            let (bytes, refs) = measurement(func, metadata);
            Some((
                if failure == Some("cost") {
                    10000
                } else {
                    bytes
                },
                refs,
            ))
        };
        let stats = run_with_config(
            &mut funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &measure,
                sole_referrer: &|_, _| true,
                zombie_free: &|_| true,
                program_bytes: 100000,
                sizes: &sizes,
                allow_std_post_repr: false,
                profile: None,
                call_retargets: None,
                fat_str: false,
            },
        );
        assert_eq!(funcs[&g_name].as_ref().unwrap().as_func(), &g);
        assert!(matches!(metadata[&g_name].interns, Cow::Borrowed(_)));
        let updated = &metadata[&f_name];
        if let Some(reason) = failure {
            assert_eq!(stats.applied, 0);
            assert_eq!(funcs[&f_name].as_ref().unwrap().as_func(), &f);
            assert!(matches!(updated.interns, Cow::Borrowed(_)));
            assert_eq!(updated.origins.as_deref(), Some(&caller_origins));
            match reason {
                "type" => assert_eq!(stats.declined["inline.type-conflict"], 1),
                "object" => assert_eq!(stats.declined["inline.object-incompatible"], 1),
                "cost" => assert_eq!(stats.declined_budget, 1),
                _ => unreachable!(),
            }
        } else {
            assert_eq!(stats.applied, 1);
            assert_eq!(stats.cross_object_applied, 1);
            let f = funcs[&f_name].as_ref().unwrap();
            f.verify(&updated.interns.types).unwrap();
            assert!(updated.interns.ty(array).is_some());
            let op = f
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .find(|op| matches!(op.kind, OpKind::Intrinsic { .. }))
                .unwrap();
            let OpKind::Intrinsic { name, .. } = op.kind else {
                unreachable!()
            };
            assert_eq!(updated.interns.str(name), Some("black_box"));
            assert_ne!(name, intrinsic);
            let origin = updated.origins.as_ref().unwrap().origin(op.origin).unwrap();
            let fact = updated.interns.source_fact(origin.source.unwrap()).unwrap();
            assert_eq!(updated.interns.str(fact.file), Some("provider.rs"));
            assert_eq!(fact.line, 17);
            assert_eq!(origin.inline_stack, vec![O]);
        }
    }
}

#[test]
fn net_nonpositive_inlines_charge_zero_budget() {
    // Two callers share a small callee soCriterion::SmallCallee applies (not SoleCaller).
    // Previously each site paid at least MIN_SITE_CHARGE (24), exhausting BUDGET_FLOOR (384)
    // after 16 calls even when each inline had net <= 0.
    let mut prog = Prog::new();
    let g = add_one(&mut prog);
    prog.add("g", g);
    for idx in 0..20 {
        let caller = calls_g(&mut prog);
        prog.add(&format!("f_{idx}"), caller);
    }
    let stats = prog.run(1, false);
    assert_eq!(
        stats.applied, 20,
        "all 20 zero-net calls must fit in BUDGET_FLOOR"
    );
    assert_eq!(stats.declined_budget, 0);
}

#[test]
fn origin_invalid_uses_fallback_origin_on_import() {
    use crate::jir::origin::{Origin, OriginKind, OriginTable};
    use mires_object::object::Header;
    use std::borrow::Cow;

    let mut provider = Interns::new();
    provider.intern_type(TypeDescriptor {
        id: I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            int: Some(IntFacts {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: I32,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    let provider_origins = OriginTable::empty(StrId(0));
    let provider_header = Header {
        jir_schema: crate::jir::JIR_SCHEMA,
        rustc_version_hash: 7,
        data_layout: "wasm32".to_owned(),
        crate_name: "provider".to_owned(),
        codec: crate::jir::codec::Codec::Deflate,
        hash: crate::jir::hash::HashAlgorithm::SipHash13x128,
    };

    let mut caller_interns = provider.clone();
    let g_str = caller_interns.intern_str("g");
    let caller_origins = OriginTable {
        origins: mires_object::index_vec::IndexVec::from(vec![Origin {
            kind: OriginKind::Statement,
            source: None,
            local_name: None,
            inline_stack: Vec::new(),
        }]),
        statements: Vec::new(),
        terminators: mires_object::index_vec::IndexVec::new(),
        locals: mires_object::index_vec::IndexVec::from(vec![O]),
        item_path: g_str,
        root: None,
    };

    let invalid_origin = OriginId(u32::MAX);
    // Callee uses OriginId(u32::MAX) while provider has empty origin table.
    let mut g_b = FuncBuilder::new(item(2), sig(1));
    let x = g_b.param(I32, invalid_origin);
    let one = g_b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
        I32,
        invalid_origin,
    );
    let sum = g_b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: one,
            ty: I32,
        },
        I32,
        invalid_origin,
    );
    g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
    let g = g_b.finish();

    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let p = f_b.param(I32, O);
    let call = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g_str,
            },
            args: vec![p],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
    let f = f_b.finish();

    let f_name = JsName::new("f".to_owned());
    let g_name = JsName::new("g".to_owned());
    let mut funcs = BTreeMap::from([
        (
            f_name.clone(),
            Ok(f.into_verified::<PreAbi>(&caller_interns.types)
                .expect("f verifies")),
        ),
        (
            g_name.clone(),
            Ok(g.clone()
                .into_verified::<PreAbi>(&provider.types)
                .expect("g verifies")),
        ),
    ]);
    let mut metadata = BTreeMap::from([
        (
            f_name.clone(),
            Metadata {
                universe: &caller_interns,
                interns: Cow::Borrowed(&caller_interns),
                origins: Some(Cow::Borrowed(&caller_origins)),
                header: Some(&provider_header),
                summary: None,
            },
        ),
        (
            g_name.clone(),
            Metadata {
                universe: &provider,
                interns: Cow::Borrowed(&provider),
                origins: Some(Cow::Borrowed(&provider_origins)),
                header: Some(&provider_header),
                summary: None,
            },
        ),
    ]);
    let interns_map = BTreeMap::from([
        (f_name.clone(), &caller_interns),
        (g_name.clone(), &provider),
    ]);
    let graph = crate::analysis::callgraph::build(&funcs, &interns_map);
    let sizes = BTreeMap::from([
        (f_name.clone(), measured(funcs[&f_name].as_ref().unwrap())),
        (g_name, measured(&g)),
    ]);
    let measure = |_: &JsName, func: &VerifiedFunc<PreAbi>, meta: &Metadata<'_>| {
        Some(measurement(func, meta))
    };
    let stats = run_with_config(
        &mut funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &measure,
            sole_referrer: &|_, _| true,
            zombie_free: &|_| true,
            program_bytes: 100_000,
            sizes: &sizes,
            allow_std_post_repr: false,
            profile: None,
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(
        stats.applied, 1,
        "OriginId::INVALID should use fallback origin"
    );
    assert!(!stats.declined.contains_key("inline.origin-invalid"));
}

#[test]
fn unused_track_caller_param_is_stripped_and_inlined() {
    let mut prog = Prog::new();
    let file = prog.strid("caller.rs");
    let fact = prog
        .interns
        .intern_source_fact(crate::jir::origin::SourceFact {
            file,
            line: 10,
            col: 1,
        });
    // `fn g(x, _loc) { return x + 1; }` with caller_location = true
    let mut g_sig = sig(2);
    g_sig.abi.caller_location = true;
    let mut g_b = FuncBuilder::new(item(2), g_sig);
    let x = g_b.param(I32, O);
    let _unused_loc = g_b.param(I32, O);
    let one = g_b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
        I32,
        O,
    );
    let sum = g_b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: one,
            ty: I32,
        },
        I32,
        O,
    );
    g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
    let g = g_b.finish();

    // Call `g(p)` with 1 explicit arg and `track_caller: CallerLocation::Site(fact)`.
    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let p = f_b.param(I32, O);
    let g_str = prog.strid("g");
    let call = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g_str,
            },
            args: vec![p],
            track_caller: CallerLocation::Site(fact),
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
    let f = f_b.finish();

    prog.add("g", g);
    prog.add("f", f);
    let stats = prog.run(100_000, true);
    assert_eq!(
        stats.applied, 1,
        "unused #[track_caller] callee should inline"
    );
    assert_eq!(prog.calls_in("f"), 0);
}

#[test]
fn dead_constant_branch_is_cleaned_before_pricing() {
    let mut prog = Prog::new();
    // `fn g(flag, x) { if flag == 0 { return x + 1; } else { return x + 1 + 2 + ...; } }`
    // When called as `g(0, p)`, pre-pricing DCE eliminates the huge dead arm so `after <= limit`.
    let mut g_b = FuncBuilder::new(item(2), sig(2));
    let flag = g_b.param(I32, O);
    let x = g_b.param(I32, O);
    let b_dead = g_b.block();
    let b_live = g_b.block();
    g_b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: flag,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, b_live)],
            default: BlockTarget::bare(b_dead),
        },
    );
    let mut dead_acc = x;
    for bits in 1..40 {
        let c = g_b.op(
            b_dead,
            OpKind::Const(ConstTree::Scalar { bits, bytes: 4 }),
            I32,
            O,
        );
        dead_acc = g_b.op(
            b_dead,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: dead_acc,
                r: c,
                ty: I32,
            },
            I32,
            O,
        );
    }
    g_b.terminate(b_dead, RTerm::Return(Some(dead_acc)));
    let one = g_b.op(
        b_live,
        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
        I32,
        O,
    );
    let live_sum = g_b.op(
        b_live,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: one,
            ty: I32,
        },
        I32,
        O,
    );
    g_b.terminate(b_live, RTerm::Return(Some(live_sum)));
    let g = g_b.finish();

    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let p = f_b.param(I32, O);
    let zero = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
        I32,
        O,
    );
    let g_str = prog.strid("g");
    let call = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g_str,
            },
            args: vec![zero, p],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
    let f = f_b.finish();

    prog.add("g", g);
    prog.add("f", f);
    let stats = prog.run(100_000, true);
    assert_eq!(
        stats.applied, 1,
        "DCE before pricing removes constant-folded dead arm"
    );
    assert_eq!(prog.calls_in("f"), 0);
}

#[test]
fn forwarded_track_caller_call_receives_site_fact_when_inlined() {
    let mut prog = Prog::new();
    let file = prog.strid("caller.rs");
    let site_fact = prog
        .interns
        .intern_source_fact(crate::jir::origin::SourceFact {
            file,
            line: 42,
            col: 5,
        });
    let caller_loc_name = prog.strid("caller_location");
    let line_of_caller_str = prog.strid("line_of_caller");
    let through_str = prog.strid("through");

    // `#[track_caller] fn line_of_caller() -> u32 { intrinsic("caller_location") }`
    let mut loc_sig = sig(1);
    loc_sig.abi.caller_location = true;
    let mut loc_b = FuncBuilder::new(item(3), loc_sig);
    let _loc_param = loc_b.param(I32, O);
    let loc_val = loc_b.op(
        FuncBuilder::ENTRY,
        OpKind::Intrinsic {
            name: caller_loc_name,
            types: Vec::new(),
            args: Vec::new(),
            fallback: None,
            track_caller: CallerLocation::None,
        },
        I32,
        O,
    );
    loc_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(loc_val)));
    let line_of_caller = loc_b.finish();

    // `#[track_caller] fn through() -> u32 { line_of_caller() }` (track_caller: None)
    let mut through_sig = sig(1);
    through_sig.abi.caller_location = true;
    let mut through_b = FuncBuilder::new(item(2), through_sig);
    let _unused_loc = through_b.param(I32, O);
    let forwarded = through_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(3),
                link_name: line_of_caller_str,
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    through_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(forwarded)));
    let through = through_b.finish();

    // `fn caller() -> u32 { through() }` with `track_caller: CallerLocation::Site(site_fact)`
    let mut caller_b = FuncBuilder::new(item(1), sig(0));
    let res = caller_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: through_str,
            },
            args: Vec::new(),
            track_caller: CallerLocation::Site(site_fact),
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    caller_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
    let caller = caller_b.finish();

    prog.add("line_of_caller", line_of_caller);
    prog.add("through", through);
    prog.add("caller", caller);
    let stats = prog.run(100_000, true);
    assert_eq!(stats.applied, 1, "through should inline into caller");

    let calls: Vec<_> = prog
        .func("caller")
        .blocks
        .iter()
        .flat_map(|b| b.all_ops())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                callee: RCallee::Direct { item, .. },
                track_caller,
                ..
            } => Some((*item, *track_caller)),
            _ => None,
        })
        .collect();
    assert_eq!(calls, vec![(item(3), CallerLocation::Site(site_fact))]);
}

#[test]
fn track_caller_callee_with_assert_is_refused_in_non_track_caller_site() {
    let mut prog = Prog::new();
    let file = prog.strid("caller.rs");
    let site_fact = prog
        .interns
        .intern_source_fact(crate::jir::origin::SourceFact {
            file,
            line: 7,
            col: 1,
        });
    let g_str = prog.strid("g");

    let mut g_sig = sig(2);
    g_sig.abi.caller_location = true;
    let mut g_b = FuncBuilder::new(item(2), g_sig);
    let x = g_b.param(I32, O);
    let _unused_loc = g_b.param(I32, O);
    g_b.effect(
        FuncBuilder::ENTRY,
        OpKind::Assert {
            cond: x,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: x,
                index: x,
            },
            track_caller: CallerLocation::None,
        },
        O,
    );
    g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
    let g = g_b.finish();

    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let p = f_b.param(I32, O);
    let call = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g_str,
            },
            args: vec![p],
            track_caller: CallerLocation::Site(site_fact),
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
    let f = f_b.finish();

    prog.add("g", g);
    prog.add("f", f);
    let stats = prog.run(100_000, true);
    assert_eq!(stats.applied, 0);
    assert_eq!(
        stats.declined.get("inline.track-caller-unavailable"),
        Some(&1)
    );
}

#[test]
fn sole_caller_negative_net_lifts_two_x_caller_limit() {
    let mut prog = Prog::new();
    let g_str = prog.strid("g");

    let mut g_b = FuncBuilder::new(item(2), sig(1));
    let gx = g_b.param(I32, O);
    g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(gx)));
    let g = g_b.finish();

    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let fx = f_b.param(I32, O);
    let call = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g_str,
            },
            args: vec![fx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
    let f = f_b.finish();

    prog.add("g", g);
    prog.add("f", f);
    let f_name = JsName::new("f".to_owned());
    let g_name = JsName::new("g".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata = funcs
        .keys()
        .map(|name| {
            (
                name.clone(),
                Metadata {
                    universe: interns,
                    interns: std::borrow::Cow::Borrowed(interns),
                    origins: None,
                    header: None,
                    summary: None,
                },
            )
        })
        .collect();
    let items = ItemIndex::new();
    let mut sizes = BTreeMap::new();
    // Tiny caller (40 B) would fail `after > entry_bytes * 2` (= 80 B) when `after = 120 B`,
    // yet sole-caller removal shrinks total program (120 - 40 - 200 = -120 <= 0).
    sizes.insert(f_name.clone(), 40);
    sizes.insert(g_name.clone(), 200);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &items,
            measure: &|_name, func, _meta| {
                let mut refs = BTreeSet::new();
                for op in func.blocks.iter().flat_map(|b| b.all_ops()) {
                    if let OpKind::Call {
                        callee: RCallee::Direct { .. },
                        ..
                    } = &op.kind
                    {
                        refs.insert(g_name.clone());
                    }
                }
                let bytes = if func.item == item(1) && refs.is_empty() {
                    120
                } else {
                    40
                };
                Some((bytes, refs))
            },
            sole_referrer: &|callee, caller| callee == &g_name && caller == &f_name,
            zombie_free: &|_| true,
            program_bytes: 10_000,
            sizes: &sizes,
            allow_std_post_repr: false,
            profile: None,
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(stats.applied, 1, "sole-caller net <= 0 lifts 2x entry cap");
    assert_eq!(prog.calls_in("f"), 0);
}

#[test]
fn sole_caller_inlines_host_boundary_while_multi_caller_declines() {
    let make_prog = |sole: bool| {
        let mut prog = Prog::new();
        let h_str = prog.strid("h");
        let bytes_id = prog.interns.intern_bytes(&[1, 2, 3]);

        let mut h_b = FuncBuilder::new(item(2), sig(1));
        let hx = h_b.param(I32, O);
        h_b.effect(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Block(bytes_id),
                args: vec![hx],
            },
            O,
        );
        h_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hx)));
        let h = h_b.finish();

        let mut f_b = FuncBuilder::new(item(1), sig(1));
        let fx = f_b.param(I32, O);
        let call = f_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: h_str,
                },
                args: vec![fx],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
        let f = f_b.finish();

        prog.add("h", h);
        prog.add("f", f);
        let stats = prog.run(10_000, sole);
        (prog, stats)
    };

    let (sole_prog, sole_stats) = make_prog(true);
    assert_eq!(sole_stats.applied, 1, "sole caller should inline Host op");
    assert_eq!(sole_prog.calls_in("f"), 0);

    let (multi_prog, multi_stats) = make_prog(false);
    assert_eq!(multi_stats.applied, 0);
    assert_eq!(multi_stats.declined.get("inline.host-boundary"), Some(&1));
    assert_eq!(multi_prog.calls_in("f"), 1);
}

#[test]
fn sole_caller_calling_host_boundary_twice_declines() {
    let mut prog = Prog::new();
    let h_str = prog.strid("h");
    let section = prog.strid("mires.host.custom");

    let mut h_b = FuncBuilder::new(item(2), sig(1));
    let hx = h_b.param(I32, O);
    h_b.effect(
        FuncBuilder::ENTRY,
        OpKind::Host {
            payload: HostPayload::Marker {
                section,
                def: item(2).definition,
                helpers: Vec::new(),
            },
            args: vec![hx],
        },
        O,
    );
    h_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hx)));
    let h = h_b.finish();

    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let fx = f_b.param(I32, O);
    let first = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: h_str,
            },
            args: vec![fx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    let second = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: h_str,
            },
            args: vec![first],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(second)));
    let f = f_b.finish();

    prog.add("h", h);
    prog.add("f", f);
    let stats = prog.run(10_000, true);
    assert_eq!(stats.applied, 0);
    assert_eq!(stats.declined.get("inline.host-boundary"), Some(&2));
    assert_eq!(prog.calls_in("f"), 2);
}

#[test]
fn loop_virtualizable_sole_caller_retains_sole_credit_and_size_limit() {
    use crate::jir::semantic::AggregateKind;
    const REF_I32: TypeId = TypeId(2);
    let mut prog = Prog::new();
    prog.interns.intern_type(TypeDescriptor {
        id: REF_I32,
        name: None,
        kind: TypeKind::Reference {
            pointee: I32,
            mutable: false,
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: REF_I32,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    let g_str = prog.strid("g");

    let g_sig = Signature {
        arguments: vec![REF_I32],
        result: I32,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let mut g_b = FuncBuilder::new(item(2), g_sig);
    let gp = g_b.param(REF_I32, O);
    let gv = g_b.op(FuncBuilder::ENTRY, OpKind::Deref(gp), I32, O);
    g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(gv)));
    let g = g_b.finish();

    // Call `g(&x)` inside a self-looping block so `qualifies()` returns `LoopVirtualizable`,
    // while `f` is also `g`'s sole referrer. Before the fix, `LoopVirtualizable` shadowed
    // `SoleCaller`, zeroing `removed` and capping `size_limit = 2 * entry_bytes`.
    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let fx = f_b.param(I32, O);
    let cell = f_b.cell(I32, false, O);
    let header = f_b.block();
    let exit = f_b.block();
    f_b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
    f_b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: fx }, O);
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(header)));
    let rx = f_b.op(
        header,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: Vec::new(),
            mutable: false,
        },
        REF_I32,
        O,
    );
    let call = f_b.op(
        header,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g_str,
            },
            args: vec![rx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    let cond = f_b.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Lt,
            ty: I32,
            l: call,
            r: fx,
        },
        I32,
        O,
    );
    f_b.terminate(
        header,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(header),
        },
    );
    f_b.terminate(exit, RTerm::Return(Some(call)));
    let _keep = AggregateKind::Tuple;
    let f = f_b.finish();

    prog.add("g", g);
    prog.add("f", f);
    let f_name = JsName::new("f".to_owned());
    let g_name = JsName::new("g".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata = funcs
        .keys()
        .map(|name| {
            (
                name.clone(),
                Metadata {
                    universe: interns,
                    interns: std::borrow::Cow::Borrowed(interns),
                    origins: None,
                    header: None,
                    summary: None,
                },
            )
        })
        .collect();
    let items = ItemIndex::new();
    // `entry_bytes = 50` (2x limit = 100) and `after = 150` (> 100), while `g` is 200 B so
    // sole-referrer removal yields `net = 100 - 200 = -100 <= 0` and lifts `size_limit`.
    let sizes = BTreeMap::from([(f_name.clone(), 50), (g_name.clone(), 200)]);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &items,
            measure: &|_name, func, _meta| {
                let mut refs = BTreeSet::new();
                for op in func.blocks.iter().flat_map(|b| b.all_ops()) {
                    if let OpKind::Call {
                        callee: RCallee::Direct { .. },
                        ..
                    } = &op.kind
                    {
                        refs.insert(g_name.clone());
                    }
                }
                let bytes = if func.item == item(1) && refs.is_empty() {
                    150
                } else {
                    50
                };
                Some((bytes, refs))
            },
            sole_referrer: &|callee, caller| callee == &g_name && caller == &f_name,
            zombie_free: &|_| true,
            program_bytes: 10_000,
            sizes: &sizes,
            allow_std_post_repr: false,
            profile: None,
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(
        stats.applied, 1,
        "sole caller inside loop must receive sole credit and lifted size limit: {:?}",
        stats.declined
    );
}

#[test]
fn bounded_loop_virtualization_admits_up_to_560b_iterator_step() {
    use crate::jir::types::{FieldDescriptor, FieldKey, VariantDescriptor};
    const PAIR: TypeId = TypeId(2);
    const REF_MUT_PAIR: TypeId = TypeId(3);
    const OPT_I32: TypeId = TypeId(4);

    let mut prog = Prog::new();
    let pair_name = prog.strid("Pair");
    let none_name = prog.strid("None");
    let some_name = prog.strid("Some");
    let g_str = prog.strid("iter_next");
    let empty_js_facts = |peeled: TypeId| JsFacts {
        int: None,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: None,
        byte_element: false,
        fields: Vec::new(),
    };
    let pair_fields = vec![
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
    ];
    prog.interns.intern_type(TypeDescriptor {
        id: PAIR,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 10,
            },
            args: Vec::new(),
            kind: mires_object::jir::types::AdtKind::Struct {
                name: pair_name,
                fields: pair_fields.clone(),
            },
            meta: mires_object::jir::types::AdtMeta::default(),
        },
        layout: LayoutFacts::unknown(true),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            fields: pair_fields,
            ..empty_js_facts(PAIR)
        },
    });
    prog.interns.intern_type(TypeDescriptor {
        id: REF_MUT_PAIR,
        name: None,
        kind: TypeKind::Reference {
            pointee: PAIR,
            mutable: true,
        },
        layout: LayoutFacts::unknown(true),
        js: empty_js_facts(REF_MUT_PAIR),
    });
    prog.interns.intern_type(TypeDescriptor {
        id: OPT_I32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 11,
            },
            args: Vec::new(),
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: Vec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: I32,
                            offset: 4,
                        }],
                        logical_discr: 1,
                    },
                ],
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
            },
            meta: mires_object::jir::types::AdtMeta::default(),
        },
        layout: LayoutFacts::unknown(true),
        js: empty_js_facts(OPT_I32),
    });

    let g_sig = Signature {
        arguments: vec![REF_MUT_PAIR],
        result: OPT_I32,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let mut g_b = FuncBuilder::new(item(2), g_sig);
    let _self_p = g_b.param(REF_MUT_PAIR, O);
    let ret = g_b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Unit),
        OPT_I32,
        O,
    );
    g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ret)));
    let g = g_b.finish();

    // Caller calls `iter_next` twice inside a loop; the first site pushes `growth` up, so
    // the second site (`callee_bytes = 455`, `delta = 300`) exceeds `BUDGET_FLOOR` (384) and
    // only passes via widened `bounded_loop_virtualization` (`<= 560` and `+360`).
    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let fx = f_b.param(I32, O);
    let header = f_b.block();
    let exit = f_b.block();
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(header)));
    let pair_v = f_b.op(header, OpKind::Const(ConstTree::Unit), PAIR, O);
    let r_pair = f_b.op(
        header,
        OpKind::BorrowView {
            root: Root::Value(pair_v),
            path: Vec::new(),
            mutable: true,
        },
        REF_MUT_PAIR,
        O,
    );
    for _ in 0..2 {
        let _ = f_b.op(
            header,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: g_str,
                },
                args: vec![r_pair],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            OPT_I32,
            O,
        );
    }
    f_b.terminate(
        header,
        RTerm::Switch {
            scrut: fx,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, exit)],
            default: BlockTarget::bare(header),
        },
    );
    f_b.terminate(exit, RTerm::Return(Some(fx)));
    let f = f_b.finish();

    prog.add("iter_next", g);
    prog.add("f", f);
    let f_name = JsName::new("f".to_owned());
    let g_name = JsName::new("iter_next".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata = funcs
        .keys()
        .map(|name| {
            (
                name.clone(),
                Metadata {
                    universe: interns,
                    interns: std::borrow::Cow::Borrowed(interns),
                    origins: None,
                    header: None,
                    summary: None,
                },
            )
        })
        .collect();
    let items = ItemIndex::new();
    let sizes = BTreeMap::from([(f_name, 1_000), (g_name.clone(), 455)]);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &items,
            measure: &|_name, func, _meta| {
                let calls = func
                    .blocks
                    .iter()
                    .flat_map(|b| b.all_ops())
                    .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                    .count() as u64;
                let refs = if calls > 0 {
                    BTreeSet::from([g_name.clone()])
                } else {
                    BTreeSet::new()
                };
                // 2 calls -> 1000 B; 1 call -> 1300 B (+300); 0 calls -> 1600 B (+300).
                let bytes = if func.item == item(1) {
                    1_000 + (2 - calls) * 300
                } else {
                    455
                };
                Some((bytes, refs))
            },
            sole_referrer: &|_, _| false,
            zombie_free: &|_| true,
            program_bytes: 1_000,
            sizes: &sizes,
            allow_std_post_repr: false,
            profile: None,
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(
        stats.applied, 2,
        "widened bounded_loop_virtualization must admit 455 B / +300 B steps past budget: {:?}",
        stats.declined
    );
}

#[test]
fn shared_callee_footprint_up_to_96_bytes_inlines_when_shrinking() {
    let mut prog = Prog::new();
    let g_str = prog.strid("shared_small");

    let mut g_b = FuncBuilder::new(item(2), sig(1));
    let gx = g_b.param(I32, O);
    let res = g_b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            ty: I32,
            l: gx,
            r: gx,
        },
        I32,
        O,
    );
    g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
    let g = g_b.finish();

    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let fx = f_b.param(I32, O);
    let call = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g_str,
            },
            args: vec![fx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
    let f = f_b.finish();

    prog.add("shared_small", g);
    prog.add("f", f);
    let f_name = JsName::new("f".to_owned());
    let g_name = JsName::new("shared_small".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata = funcs
        .keys()
        .map(|name| {
            (
                name.clone(),
                Metadata {
                    universe: interns,
                    interns: std::borrow::Cow::Borrowed(interns),
                    origins: None,
                    header: None,
                    summary: None,
                },
            )
        })
        .collect();
    let items = ItemIndex::new();
    // Shared callee at 88 B (in 65..=96): admitted when caller shrinks (`120 -> 116`).
    let sizes = BTreeMap::from([(f_name, 120), (g_name.clone(), 88)]);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &items,
            measure: &|_name, func, _meta| {
                let mut refs = BTreeSet::new();
                for op in func.blocks.iter().flat_map(|b| b.all_ops()) {
                    if matches!(op.kind, OpKind::Call { .. }) {
                        refs.insert(g_name.clone());
                    }
                }
                let bytes = if func.item == item(1) && refs.is_empty() {
                    116
                } else if func.item == item(1) {
                    120
                } else {
                    88
                };
                Some((bytes, refs))
            },
            sole_referrer: &|_, _| false,
            zombie_free: &|_| true,
            program_bytes: 10_000,
            sizes: &sizes,
            allow_std_post_repr: false,
            profile: None,
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(stats.applied, 1);
}

#[test]
fn declines_inline_never_even_for_tiny_sole_caller() {
    let mut prog = Prog::new();
    let g_str = prog.strid("g");
    let mut g_sig = sig(1);
    g_sig.abi.inline = InlineHint::Never;
    let mut g_b = FuncBuilder::new(item(2), g_sig);
    let gp = g_b.param(I32, O);
    g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(gp)));
    let g = g_b.finish();

    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let fx = f_b.param(I32, O);
    let call = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g_str,
            },
            args: vec![fx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
    let f = f_b.finish();

    prog.add("g", g);
    prog.add("f", f);
    let stats = prog.run(10_000, true);
    assert_eq!(stats.applied, 0);
    assert_eq!(stats.declined.get("inline.never"), Some(&1));
    assert_eq!(prog.calls_in("f"), 1);
}

#[test]
fn used_track_caller_location_param_is_substituted_when_site_fact_known() {
    use crate::jir::origin::SourceFact;
    use crate::jir::types::{FieldDescriptor, FieldKey, PointerForm};

    let mut prog = Prog::new();
    let file = prog.strid("caller_site.rs");
    let site_fact = prog.interns.intern_source_fact(SourceFact {
        file,
        line: 77,
        col: 8,
    });
    let str_ty = TypeId(10);
    let ref_str_ty = TypeId(11);
    let u32_ty = TypeId(12);
    let loc_ty = TypeId(13);
    let ref_loc_ty = TypeId(14);

    let loc_name = prog.strid("Location");
    let f_file = prog.strid("file");
    let f_line = prog.strid("line");
    let f_col = prog.strid("col");
    let g_str = prog.strid("used_loc_callee");

    let js_facts = |peeled: TypeId| JsFacts {
        int: None,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: None,
        byte_element: false,
        fields: Vec::new(),
    };

    prog.interns.intern_type(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unknown(false),
        js: js_facts(str_ty),
    });
    prog.interns.intern_type(TypeDescriptor {
        id: ref_str_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            pointer_form: Some(PointerForm::Str),
            ..js_facts(ref_str_ty)
        },
    });
    prog.interns.intern_type(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: Some(IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            ..js_facts(u32_ty)
        },
    });
    let loc_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(f_file),
            ty: ref_str_ty,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_line),
            ty: u32_ty,
            offset: 8,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_col),
            ty: u32_ty,
            offset: 12,
        },
    ];
    prog.interns.intern_type(TypeDescriptor {
        id: loc_ty,
        name: Some(loc_name),
        kind: TypeKind::Adt {
            def: item(99).definition,
            args: Vec::new(),
            kind: mires_object::jir::types::AdtKind::Struct {
                name: loc_name,
                fields: loc_fields.clone(),
            },
            meta: mires_object::jir::types::AdtMeta::default(),
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            fields: loc_fields,
            ..js_facts(loc_ty)
        },
    });
    prog.interns.intern_type(TypeDescriptor {
        id: ref_loc_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: loc_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            pointer_form: Some(PointerForm::Thin),
            ..js_facts(ref_loc_ty)
        },
    });

    let mut g_sig = Signature {
        arguments: vec![u32_ty],
        result: u32_ty,
        abi: AbiSignature {
            parameters: 2,
            caller_location: true,
            ..AbiSignature::default()
        },
    };
    g_sig.abi.caller_location = true;
    let mut g_b = FuncBuilder::new(item(2), g_sig);
    let x = g_b.param(u32_ty, O);
    let loc_param = g_b.param(ref_loc_ty, O);
    let loc_val = g_b.op(FuncBuilder::ENTRY, OpKind::Deref(loc_param), loc_ty, O);
    let line_val = g_b.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: loc_val,
            variant: None,
            field: 1,
        },
        u32_ty,
        O,
    );
    let sum = g_b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: line_val,
            ty: u32_ty,
        },
        u32_ty,
        O,
    );
    g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
    let g = g_b.finish();

    let f_sig = Signature {
        arguments: vec![u32_ty],
        result: u32_ty,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let mut f_b = FuncBuilder::new(item(1), f_sig);
    let p = f_b.param(u32_ty, O);
    let call = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g_str,
            },
            args: vec![p],
            track_caller: CallerLocation::Site(site_fact),
            semantic: CallSemantic::Ordinary,
        },
        u32_ty,
        O,
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
    let f = f_b.finish();

    prog.add("used_loc_callee", g);
    prog.add("f", f);
    let stats = prog.run(100_000, true);
    assert_eq!(
        stats.applied, 1,
        "used #[track_caller] callee should inline"
    );
    assert_eq!(prog.calls_in("f"), 0);
    let f_after = prog.func("f");
    f_after.verify(&prog.interns.types).expect("verified");
    let has_loc_const = f_after.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
        matches!(
            &op.kind,
            OpKind::Const(ConstTree::Reference(inner))
                if matches!(
                    inner.as_ref(),
                    ConstTree::Aggregate(fields)
                        if fields.len() == 3
                            && fields[0] == ConstTree::Str(file)
                            && fields[1] == ConstTree::Scalar { bits: 77, bytes: 4 }
                            && fields[2] == ConstTree::Scalar { bits: 9, bytes: 4 }
                )
        )
    });
    assert!(
        has_loc_const,
        "expected bound Location constant for site_fact"
    );
}

#[test]
fn track_caller_dead_assert_folds_and_live_assert_declines() {
    use crate::jir::origin::{Origin, OriginKind, OriginTable, SourceFact};
    use std::borrow::Cow;

    let build_origins = |fact| OriginTable {
        origins: mires_object::index_vec::IndexVec::from(vec![Origin {
            source: Some(fact),
            local_name: None,
            kind: OriginKind::Statement,
            inline_stack: Vec::new(),
        }]),
        statements: Vec::new(),
        terminators: mires_object::index_vec::IndexVec::new(),
        locals: mires_object::index_vec::IndexVec::new(),
        item_path: StrId(0),
        root: None,
    };

    let make_assert_callee = || {
        let mut g_sig = sig(2);
        g_sig.abi.caller_location = true;
        let mut g_b = FuncBuilder::new(item(2), g_sig);
        let x = g_b.param(I32, OriginId(0));
        let _loc = g_b.param(I32, OriginId(0));
        let zero = g_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            I32,
            OriginId(0),
        );
        let cmp = g_b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: x,
                r: zero,
                ty: I32,
            },
            I32,
            OriginId(0),
        );
        g_b.effect(
            FuncBuilder::ENTRY,
            OpKind::Assert {
                cond: cmp,
                expected: false,
                msg: RAssertMessage::RemainderByZero(x),
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
        g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
        g_b.finish()
    };

    // Case 1: Live non-optional Assert inside #[track_caller] callee MUST decline even when
    // OriginTable is present (both direct site_track_caller = Site(...) and forwarded None).
    for forward_in_track_caller in [false, true] {
        let mut prog = Prog::new();
        let caller_file = prog.strid("caller.rs");
        let core_file = prog.strid("core/slice.rs");
        let site_fact = prog.interns.intern_source_fact(SourceFact {
            file: caller_file,
            line: 55,
            col: 12,
        });
        let core_fact = prog.interns.intern_source_fact(SourceFact {
            file: core_file,
            line: 999,
            col: 1,
        });
        let g_str = prog.strid("g_assert");
        let g = make_assert_callee();

        let mut f_sig = sig(1);
        f_sig.abi.caller_location = forward_in_track_caller;
        let mut f_b = FuncBuilder::new(item(1), f_sig);
        let p = f_b.param(I32, OriginId(0));
        let call = f_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: g_str,
                },
                args: vec![p],
                track_caller: if forward_in_track_caller {
                    CallerLocation::None
                } else {
                    CallerLocation::Site(site_fact)
                },
                semantic: CallSemantic::Ordinary,
            },
            I32,
            OriginId(0),
        );
        f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
        let f = f_b.finish();

        prog.add("g_assert", g);
        prog.add("f", f);

        let interns = &prog.interns;
        let funcs = &mut prog.funcs;
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|name| (name.clone(), interns)).collect();
        let graph = callgraph::build(funcs, &interns_map);
        let f_name = JsName::new("f".to_owned());
        let g_name = JsName::new("g_assert".to_owned());
        let mut metadata = BTreeMap::from([
            (
                f_name.clone(),
                Metadata {
                    universe: interns,
                    interns: Cow::Borrowed(interns),
                    origins: Some(Cow::Owned(build_origins(site_fact))),
                    header: None,
                    summary: None,
                },
            ),
            (
                g_name.clone(),
                Metadata {
                    universe: interns,
                    interns: Cow::Borrowed(interns),
                    origins: Some(Cow::Owned(build_origins(core_fact))),
                    header: None,
                    summary: None,
                },
            ),
        ]);
        let sizes = BTreeMap::from([(f_name, 200), (g_name, 120)]);
        let stats = run_with_config(
            funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &|_, func, _| Some(measurement(func, &metadata_dummy_refs(func, interns))),
                sole_referrer: &|_, _| true,
                zombie_free: &|_| true,
                program_bytes: 100_000,
                sizes: &sizes,
                allow_std_post_repr: false,
                profile: None,
                call_retargets: None,
                fat_str: false,
            },
        );
        assert_eq!(
            stats.applied, 0,
            "live Assert in #[track_caller] callee must decline (forward={forward_in_track_caller})"
        );
        assert_eq!(
            stats
                .declined
                .get("inline.track-caller-unavailable")
                .copied()
                .unwrap_or(0),
            1
        );
    }

    // Case 2: Dead constant-folded Assert (e.g. ChunksExact::new(_, 16)) folds in DCE and inlines.
    {
        let mut prog = Prog::new();
        let caller_file = prog.strid("caller.rs");
        let site_fact = prog.interns.intern_source_fact(SourceFact {
            file: caller_file,
            line: 77,
            col: 5,
        });
        let g_str = prog.strid("g_assert");
        let g = make_assert_callee();

        let mut f_b = FuncBuilder::new(item(1), sig(0));
        let sixteen = f_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 }),
            I32,
            OriginId(0),
        );
        let call = f_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: g_str,
                },
                args: vec![sixteen],
                track_caller: CallerLocation::Site(site_fact),
                semantic: CallSemantic::Ordinary,
            },
            I32,
            OriginId(0),
        );
        f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
        let f = f_b.finish();

        prog.add("g_assert", g);
        prog.add("f", f);

        let interns = &prog.interns;
        let funcs = &mut prog.funcs;
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|name| (name.clone(), interns)).collect();
        let graph = callgraph::build(funcs, &interns_map);
        let f_name = JsName::new("f".to_owned());
        let g_name = JsName::new("g_assert".to_owned());
        let mut metadata = BTreeMap::from([
            (
                f_name.clone(),
                Metadata {
                    universe: interns,
                    interns: Cow::Borrowed(interns),
                    origins: Some(Cow::Owned(build_origins(site_fact))),
                    header: None,
                    summary: None,
                },
            ),
            (
                g_name.clone(),
                Metadata {
                    universe: interns,
                    interns: Cow::Borrowed(interns),
                    origins: Some(Cow::Owned(build_origins(site_fact))),
                    header: None,
                    summary: None,
                },
            ),
        ]);
        let sizes = BTreeMap::from([(f_name, 200), (g_name, 120)]);
        let stats = run_with_config(
            funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &|_, func, _| Some(measurement(func, &metadata_dummy_refs(func, interns))),
                sole_referrer: &|_, _| true,
                zombie_free: &|_| true,
                program_bytes: 100_000,
                sizes: &sizes,
                allow_std_post_repr: false,
                profile: None,
                call_retargets: None,
                fat_str: false,
            },
        );
        assert_eq!(
            stats.applied, 1,
            "constant-folded dead Assert in #[track_caller] callee should inline (declined={:?})",
            stats.declined
        );
        assert_eq!(prog.calls_in("f"), 0);
    }
}

fn metadata_dummy_refs<'a>(func: &Func, interns: &'a Interns) -> Metadata<'a> {
    let _ = func;
    Metadata {
        universe: interns,
        interns: std::borrow::Cow::Borrowed(interns),
        origins: None,
        header: None,
        summary: None,
    }
}

#[test]
fn trivial_pure_leaf_wrapper_inlines_even_above_96_bytes() {
    let mut prog = Prog::new();
    let g = add_one(&mut prog);
    let f = calls_g(&mut prog);
    prog.add("g", g);
    prog.add("f", f);

    let f_name = JsName::new("f".to_owned());
    let g_name = JsName::new("g".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata = funcs
        .keys()
        .map(|name| {
            (
                name.clone(),
                Metadata {
                    universe: interns,
                    interns: std::borrow::Cow::Borrowed(interns),
                    origins: None,
                    header: None,
                    summary: None,
                },
            )
        })
        .collect();
    // Shared callee (`sole_referrer = false`) priced at 120 bytes (> 96B SHARED_CALLEE_FOOTPRINT),
    // with +12B temporary caller growth (within <=16B trivial leaf slack) and 0 budget charge.
    let sizes = BTreeMap::from([(f_name, 100), (g_name.clone(), 120)]);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &|_, func, _| {
                let mut refs = BTreeSet::new();
                for op in func.blocks.iter().flat_map(|b| b.all_ops()) {
                    if matches!(op.kind, OpKind::Call { .. }) {
                        refs.insert(g_name.clone());
                    }
                }
                let bytes = if func.item == item(1) && refs.is_empty() {
                    112
                } else if func.item == item(1) {
                    100
                } else {
                    120
                };
                Some((bytes, refs))
            },
            sole_referrer: &|_, _| false,
            zombie_free: &|_| true,
            program_bytes: 10_000,
            sizes: &sizes,
            allow_std_post_repr: false,
            profile: None,
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(
        stats.applied, 1,
        "trivial pure leaf above 96B should inline"
    );
    assert_eq!(prog.calls_in("f"), 0);
}

#[test]
fn multi_site_sole_caller_batching_inlines_when_single_sites_have_positive_net() {
    let mut prog = Prog::new();
    let g = add_one(&mut prog);
    let g_str = prog.strid("g");

    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let mut cur = f_b.param(I32, O);
    for _ in 0..3 {
        cur = f_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(2),
                    link_name: g_str,
                },
                args: vec![cur],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
    }
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cur)));
    let f = f_b.finish();

    prog.add("g", g);
    prog.add("f", f);

    let f_name = JsName::new("f".to_owned());
    let g_name = JsName::new("g".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata = funcs
        .keys()
        .map(|name| {
            (
                name.clone(),
                Metadata {
                    universe: interns,
                    interns: std::borrow::Cow::Borrowed(interns),
                    origins: None,
                    header: None,
                    summary: None,
                },
            )
        })
        .collect();
    // Make each intermediate site grow by +25B (>16B slack so single-site rejects when refs still contain g),
    // while batching all 3 sites yields 150 -> 180 (+30B) - 80B removed = -50B net!
    let sizes = BTreeMap::from([(f_name, 150), (g_name.clone(), 80)]);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &|_, func, _| {
                let mut call_count = 0u64;
                let mut refs = BTreeSet::new();
                for op in func.blocks.iter().flat_map(|b| b.all_ops()) {
                    if matches!(op.kind, OpKind::Call { .. }) {
                        call_count += 1;
                        refs.insert(g_name.clone());
                    }
                }
                let bytes = if func.item == item(1) {
                    match call_count {
                        3 => 150,
                        2 => 175,
                        1 => 178,
                        _ => 180,
                    }
                } else {
                    80
                };
                Some((bytes, refs))
            },
            sole_referrer: &|_, _| true,
            zombie_free: &|_| true,
            program_bytes: 10_000,
            sizes: &sizes,
            allow_std_post_repr: false,
            profile: None,
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(
        stats.applied, 3,
        "all 3 sole-caller sites should batch-inline"
    );
    assert_eq!(prog.calls_in("f"), 0);
}

#[test]
fn track_caller_live_assert_inlines_and_imports_panic_dep_from_summary() {
    use crate::jir::origin::{Origin, OriginKind, OriginTable, SourceFact};
    use crate::jir::summary::ItemSummary;
    use std::borrow::Cow;

    let make_summary = |deps: Vec<&str>| {
        ItemSummary::synthetic_available(JsName::from("f"), None)
            .with_deps(deps.into_iter().map(JsName::from).collect())
    };
    let build_origins = |fact| OriginTable {
        origins: mires_object::index_vec::IndexVec::from(vec![Origin {
            source: Some(fact),
            local_name: None,
            kind: OriginKind::Statement,
            inline_stack: Vec::new(),
        }]),
        statements: Vec::new(),
        terminators: mires_object::index_vec::IndexVec::new(),
        locals: mires_object::index_vec::IndexVec::new(),
        item_path: StrId(0),
        root: None,
    };

    let mut prog = Prog::new();
    let caller_file = prog.strid("caller.rs");
    let core_file = prog.strid("core/slice.rs");
    let site_fact = prog.interns.intern_source_fact(SourceFact {
        file: caller_file,
        line: 55,
        col: 12,
    });
    let core_fact = prog.interns.intern_source_fact(SourceFact {
        file: core_file,
        line: 999,
        col: 1,
    });
    let g_str = prog.strid("g_bounds");

    let mut g_sig = sig(2);
    g_sig.abi.caller_location = true;
    let mut g_b = FuncBuilder::new(item(2), g_sig);
    let idx = g_b.param(I32, OriginId(0));
    let _loc = g_b.param(I32, OriginId(0));
    let len = g_b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
        I32,
        OriginId(0),
    );
    let cmp = g_b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: idx,
            r: len,
            ty: I32,
        },
        I32,
        OriginId(0),
    );
    g_b.effect(
        FuncBuilder::ENTRY,
        OpKind::Assert {
            cond: cmp,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: len,
                index: idx,
            },
            track_caller: CallerLocation::None,
        },
        OriginId(0),
    );
    g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(idx)));
    let g = g_b.finish();

    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let p = f_b.param(I32, OriginId(0));
    let call = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: g_str,
            },
            args: vec![p],
            track_caller: CallerLocation::Site(site_fact),
            semantic: CallSemantic::Ordinary,
        },
        I32,
        OriginId(0),
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call)));
    let f = f_b.finish();

    prog.add("g_bounds", g);
    prog.add("f", f);

    let panic_dep = "core$panicking$panic_bounds_check$ha80078aa06207de3";
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let f_name = JsName::new("f".to_owned());
    let g_name = JsName::new("g_bounds".to_owned());
    let mut metadata = BTreeMap::from([
        (
            f_name.clone(),
            Metadata {
                universe: interns,
                interns: Cow::Borrowed(interns),
                origins: Some(Cow::Owned(build_origins(site_fact))),
                header: None,
                summary: Some(Cow::Owned(make_summary(vec![]))),
            },
        ),
        (
            g_name.clone(),
            Metadata {
                universe: interns,
                interns: Cow::Borrowed(interns),
                origins: Some(Cow::Owned(build_origins(core_fact))),
                header: None,
                summary: Some(Cow::Owned(make_summary(vec![panic_dep]))),
            },
        ),
    ]);
    let sizes = BTreeMap::from([(f_name.clone(), 200), (g_name, 120)]);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &|_, func, _| Some(measurement(func, &metadata_dummy_refs(func, interns))),
            sole_referrer: &|_, _| true,
            zombie_free: &|_| true,
            program_bytes: 100_000,
            sizes: &sizes,
            allow_std_post_repr: false,
            profile: None,
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(
        stats.applied, 1,
        "live Assert in #[track_caller] callee should inline when panic dep resolves from summary"
    );
    assert_eq!(prog.calls_in("f"), 0);
    let f_deps = &metadata
        .get(&f_name)
        .and_then(|m| m.summary.as_deref())
        .expect("caller summary preserved")
        .deps;
    assert!(
        f_deps.iter().any(|d| d == panic_dep),
        "panic lang dep should be imported into caller summary: {f_deps:?}"
    );
}

#[test]
fn speed_tiny_leaves_inline_past_caller_cap_and_measurement_noise() {
    use crate::jir::semantic::StandardOperation;
    use crate::jir::types::{FieldDescriptor, FieldKey, PointerForm};

    let mut prog = Prog::new();
    let vec_ty = TypeId(20);
    let ref_vec_ty = TypeId(21);
    let vec_name = prog.strid("Vec");
    let f_len = prog.strid("len");
    let js_base = |peeled: TypeId| JsFacts {
        int: None,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: None,
        byte_element: false,
        fields: Vec::new(),
    };
    let vec_fields = vec![FieldDescriptor {
        key: FieldKey::Name(f_len),
        ty: I32,
        offset: 0,
    }];
    prog.interns.intern_type(TypeDescriptor {
        id: vec_ty,
        name: Some(vec_name),
        kind: TypeKind::Adt {
            def: item(80).definition,
            args: Vec::new(),
            kind: mires_object::jir::types::AdtKind::Struct {
                name: vec_name,
                fields: vec_fields.clone(),
            },
            meta: mires_object::jir::types::AdtMeta::default(),
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            fields: vec_fields,
            ..js_base(vec_ty)
        },
    });
    prog.interns.intern_type(TypeDescriptor {
        id: ref_vec_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: vec_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            pointer_form: Some(PointerForm::Thin),
            ..js_base(ref_vec_ty)
        },
    });

    // 1) Identity helper (`Range::into_iter`: `function(a){return a}`, 23 B, `#[inline]`).
    let id_str = prog.strid("into_iter");
    let mut id_sig = sig(1);
    id_sig.abi.inline = InlineHint::Hint;
    let mut id_b = FuncBuilder::new(item(2), id_sig);
    let p = id_b.param(I32, O);
    id_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
    let into_iter = id_b.finish();

    // 2) `Ord::min`-shaped 3-block leaf (`b < a ? b : a`, 35 B, `#[inline]`).
    let min_str = prog.strid("ord_min");
    let mut min_sig = sig(2);
    min_sig.abi.inline = InlineHint::Hint;
    let mut min_b = FuncBuilder::new(item(3), min_sig);
    let a = min_b.param(I32, O);
    let b = min_b.param(I32, O);
    let cmp = min_b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: b,
            r: a,
            ty: I32,
        },
        I32,
        O,
    );
    let then_bb = min_b.block();
    let else_bb = min_b.block();
    min_b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: cmp,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(1, then_bb)],
            default: BlockTarget::bare(else_bb),
        },
    );
    min_b.terminate(then_bb, RTerm::Return(Some(b)));
    min_b.terminate(else_bb, RTerm::Return(Some(a)));
    let ord_min = min_b.finish();

    // 3) `Vec::len` (`CallSemantic::Standard(VecLen)`, `Deref` + `Field`, 27 B, `#[inline]`).
    let len_str = prog.strid("vec_len");
    let len_sig = Signature {
        arguments: vec![ref_vec_ty],
        result: I32,
        abi: AbiSignature {
            parameters: 1,
            inline: InlineHint::Hint,
            ..AbiSignature::default()
        },
    };
    let mut len_b = FuncBuilder::new(item(4), len_sig);
    let vref = len_b.param(ref_vec_ty, O);
    let vval = len_b.op(FuncBuilder::ENTRY, OpKind::Deref(vref), vec_ty, O);
    let vlen = len_b.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: vval,
            variant: None,
            field: 0,
        },
        I32,
        O,
    );
    len_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(vlen)));
    let vec_len = len_b.finish();

    // Caller calls all three helpers.
    let caller_sig = Signature {
        arguments: vec![ref_vec_ty, I32],
        result: I32,
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
    };
    let mut f_b = FuncBuilder::new(item(1), caller_sig);
    let pv = f_b.param(ref_vec_ty, O);
    let px = f_b.param(I32, O);
    let c1 = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: id_str,
            },
            args: vec![px],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    let c2 = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(4),
                link_name: len_str,
            },
            args: vec![pv],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::VecLen),
        },
        I32,
        O,
    );
    let c3 = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(3),
                link_name: min_str,
            },
            args: vec![c1, c2],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c3)));
    let caller = f_b.finish();

    prog.add("into_iter", into_iter);
    prog.add("ord_min", ord_min);
    prog.add("vec_len", vec_len);
    prog.add("caller", caller);

    let f_name = JsName::new("caller".to_owned());
    let id_name = JsName::new("into_iter".to_owned());
    let min_name = JsName::new("ord_min".to_owned());
    let len_name = JsName::new("vec_len".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata = funcs
        .keys()
        .map(|name| {
            (
                name.clone(),
                metadata_dummy_refs(funcs[name].as_ref().unwrap(), interns),
            )
        })
        .collect();
    // Huge caller already past `SPEED_CALLER_CAP` (40_000 B), and each splice adds +45 B of
    // local-renaming noise (exceeding raw 23..35 B callee sizes, within the +96 B slack).
    let sizes = BTreeMap::from([
        (f_name.clone(), 40_000),
        (id_name, 23),
        (min_name, 35),
        (len_name, 27),
    ]);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &|name, func, _| {
                if name != &f_name {
                    return Some((sizes[name], BTreeSet::new()));
                }
                let mut remaining = 0u64;
                let mut refs = BTreeSet::new();
                for op in func.blocks.iter().flat_map(|b| b.all_ops()) {
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } = &op.kind
                    {
                        remaining += 1;
                        if let Some(s) = interns.str(*link_name) {
                            refs.insert(JsName::new(s.to_owned()));
                        }
                    }
                }
                let inlined = 3u64.saturating_sub(remaining);
                Some((40_000 + inlined * 45, refs))
            },
            sole_referrer: &|_, _| false,
            zombie_free: &|_| true,
            program_bytes: 50_000,
            sizes: &sizes,
            allow_std_post_repr: true,
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(
        stats.applied, 3,
        "all 3 tiny leaves should inline past cap/noise (declined={:?})",
        stats.declined
    );
    assert_eq!(stats.witnesses_failed, 0);
    assert_eq!(prog.calls_in("caller"), 0);
}

#[test]
fn speed_vec_index_nonnull_location_inlines_while_ta_vec_resize_stays_outline() {
    use crate::jir::origin::{Origin, OriginKind, OriginTable, SourceFact};
    use crate::jir::semantic::StandardOperation;
    use crate::jir::summary::ItemSummary;
    use crate::jir::types::{
        AllocatorIdentity, FieldDescriptor, FieldKey, PointerForm, RepresentationCandidate,
    };
    use std::borrow::Cow;

    let mut prog = Prog::new();
    let str_ty = TypeId(30);
    let raw_str_ty = TypeId(31);
    let u32_ty = TypeId(32);
    let loc_ty = TypeId(33);
    let ref_loc_ty = TypeId(34);
    let u8_ty = TypeId(35);
    let vec_u8_ty = TypeId(36);
    let ref_vec_u8_ty = TypeId(37);
    let mut_vec_u8_ty = TypeId(38);
    let unit_ty = TypeId(39);

    let js_base = |peeled: TypeId| JsFacts {
        int: None,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled,
        unsized_tail: None,
        enum_repr: None,
        pointer_form: None,
        byte_element: false,
        fields: Vec::new(),
    };
    prog.interns.intern_type(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unknown(false),
        js: js_base(str_ty),
    });
    // Real `core::panic::Location` stores `file: NonNull<str>` (peels to `RawPointer { pointee: Str }`).
    prog.interns.intern_type(TypeDescriptor {
        id: raw_str_ty,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            pointer_form: Some(PointerForm::FatSlice),
            ..js_base(raw_str_ty)
        },
    });
    prog.interns.intern_type(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: Some(IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            ..js_base(u32_ty)
        },
    });
    prog.interns.intern_type(TypeDescriptor {
        id: u8_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts {
            int: Some(IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            }),
            byte_element: true,
            ..js_base(u8_ty)
        },
    });
    prog.interns.intern_type(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: js_base(unit_ty),
    });
    let loc_name = prog.strid("Location");
    let f_file = prog.strid("file");
    let f_line = prog.strid("line");
    let f_col = prog.strid("col");
    let loc_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(f_file),
            ty: raw_str_ty,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_line),
            ty: u32_ty,
            offset: 8,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_col),
            ty: u32_ty,
            offset: 12,
        },
    ];
    prog.interns.intern_type(TypeDescriptor {
        id: loc_ty,
        name: Some(loc_name),
        kind: TypeKind::Adt {
            def: item(91).definition,
            args: Vec::new(),
            kind: mires_object::jir::types::AdtKind::Struct {
                name: loc_name,
                fields: loc_fields.clone(),
            },
            meta: mires_object::jir::types::AdtMeta::default(),
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            fields: loc_fields,
            ..js_base(loc_ty)
        },
    });
    prog.interns.intern_type(TypeDescriptor {
        id: ref_loc_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: loc_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            pointer_form: Some(PointerForm::Thin),
            ..js_base(ref_loc_ty)
        },
    });
    let vec_name = prog.strid("Vec");
    prog.interns.intern_type(TypeDescriptor {
        id: vec_u8_ty,
        name: Some(vec_name),
        kind: TypeKind::Adt {
            def: item(92).definition,
            args: vec![u8_ty],
            kind: mires_object::jir::types::AdtKind::Struct {
                name: vec_name,
                fields: Vec::new(),
            },
            meta: mires_object::jir::types::AdtMeta {
                candidate: RepresentationCandidate::Vec,
                allocator: AllocatorIdentity::Global,
                ..Default::default()
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..js_base(vec_u8_ty)
        },
    });
    prog.interns.intern_type(TypeDescriptor {
        id: ref_vec_u8_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: vec_u8_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            pointer_form: Some(PointerForm::Thin),
            ..js_base(ref_vec_u8_ty)
        },
    });
    prog.interns.intern_type(TypeDescriptor {
        id: mut_vec_u8_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: vec_u8_ty,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            pointer_form: Some(PointerForm::Thin),
            ..js_base(mut_vec_u8_ty)
        },
    });

    let file_s = prog.strid("enclose.rs");
    let site_fact = prog.interns.intern_source_fact(SourceFact {
        file: file_s,
        line: 42,
        col: 3,
    });
    let vec_index_s = prog.strid("vec_index");
    let vec_resize_s = prog.strid("vec_resize");
    let native_as_slice_s = prog.strid("mires_vec_as_slice");

    // `Vec::index` (`#[track_caller]`, uses `&Location` with `NonNull<str>` and calls `NativeVecAsSlice`).
    let idx_sig = Signature {
        arguments: vec![ref_vec_u8_ty, u32_ty],
        result: u32_ty,
        abi: AbiSignature {
            parameters: 3,
            caller_location: true,
            inline: InlineHint::Hint,
            ..AbiSignature::default()
        },
    };
    let mut idx_b = FuncBuilder::new(item(2), idx_sig);
    let p_vec = idx_b.param(ref_vec_u8_ty, O);
    let p_i = idx_b.param(u32_ty, O);
    let p_loc = idx_b.param(ref_loc_ty, O);
    let _slice = idx_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(9),
                link_name: native_as_slice_s,
            },
            args: vec![p_vec],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
        },
        u32_ty,
        O,
    );
    let loc_v = idx_b.op(FuncBuilder::ENTRY, OpKind::Deref(p_loc), loc_ty, O);
    let line_v = idx_b.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: loc_v,
            variant: None,
            field: 1,
        },
        u32_ty,
        O,
    );
    let out_v = idx_b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: p_i,
            r: line_v,
            ty: u32_ty,
        },
        u32_ty,
        O,
    );
    idx_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out_v)));
    let vec_index = idx_b.finish();

    // `Vec::resize` on `Vec<u8, Global>` (must NOT inline under speed so Phase 1B `call.rs` intercepts it).
    let resize_sig = Signature {
        arguments: vec![mut_vec_u8_ty, u32_ty, u8_ty],
        result: unit_ty,
        abi: AbiSignature {
            parameters: 3,
            inline: InlineHint::Hint,
            ..AbiSignature::default()
        },
    };
    let mut res_b = FuncBuilder::new(item(3), resize_sig);
    let _rv = res_b.param(mut_vec_u8_ty, O);
    let _rn = res_b.param(u32_ty, O);
    let _rx = res_b.param(u8_ty, O);
    res_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let vec_resize = res_b.finish();

    let caller_sig = Signature {
        arguments: vec![ref_vec_u8_ty, mut_vec_u8_ty, u32_ty, u8_ty],
        result: u32_ty,
        abi: AbiSignature {
            parameters: 4,
            ..AbiSignature::default()
        },
    };
    let mut f_b = FuncBuilder::new(item(1), caller_sig);
    let pv = f_b.param(ref_vec_u8_ty, O);
    let pmv = f_b.param(mut_vec_u8_ty, O);
    let pi = f_b.param(u32_ty, O);
    let px = f_b.param(u8_ty, O);
    f_b.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(3),
                link_name: vec_resize_s,
            },
            args: vec![pmv, pi, px],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::VecResize),
        },
        O,
    );
    let got = f_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: vec_index_s,
            },
            args: vec![pv, pi],
            track_caller: CallerLocation::Site(site_fact),
            semantic: CallSemantic::Standard(StandardOperation::VecIndex),
        },
        u32_ty,
        O,
    );
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(got)));
    let caller = f_b.finish();

    prog.add("vec_index", vec_index);
    prog.add("vec_resize", vec_resize);
    prog.add("caller", caller);

    let mut items = ItemIndex::new();
    items.insert(
        item(9),
        crate::lower::js::host::ItemEntry {
            name: "mires_vec_as_slice".to_owned(),
            params: Some(1),
            result: Some(u32_ty),
            arguments: vec![ref_vec_u8_ty],
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: Some(StandardOperation::NativeVecAsSlice),
        },
    );
    let make_origins = |fact| OriginTable {
        origins: mires_object::index_vec::IndexVec::from(vec![Origin {
            source: Some(fact),
            local_name: None,
            kind: OriginKind::Statement,
            inline_stack: Vec::new(),
        }]),
        statements: Vec::new(),
        terminators: mires_object::index_vec::IndexVec::new(),
        locals: mires_object::index_vec::IndexVec::new(),
        item_path: StrId(0),
        root: None,
    };
    let make_summary = || ItemSummary::synthetic_available(JsName::from("f"), None);

    let f_name = JsName::new("caller".to_owned());
    let idx_name = JsName::new("vec_index".to_owned());
    let res_name = JsName::new("vec_resize".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata = BTreeMap::from([
        (
            f_name.clone(),
            Metadata {
                universe: interns,
                interns: Cow::Borrowed(interns),
                origins: Some(Cow::Owned(make_origins(site_fact))),
                header: None,
                summary: Some(Cow::Owned(make_summary())),
            },
        ),
        (
            idx_name.clone(),
            Metadata {
                universe: interns,
                interns: Cow::Borrowed(interns),
                origins: Some(Cow::Owned(make_origins(site_fact))),
                header: None,
                summary: Some(Cow::Owned(make_summary())),
            },
        ),
        (
            res_name.clone(),
            Metadata {
                universe: interns,
                interns: Cow::Borrowed(interns),
                origins: Some(Cow::Owned(make_origins(site_fact))),
                header: None,
                summary: Some(Cow::Owned(make_summary())),
            },
        ),
    ]);
    let sizes = BTreeMap::from([(f_name.clone(), 400), (idx_name, 90), (res_name, 50)]);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &items,
            measure: &|name, func, _| {
                if name != &f_name {
                    return Some((sizes[name], BTreeSet::new()));
                }
                let has_idx = func.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            callee: RCallee::Direct { item: id, .. },
                            ..
                        } if *id == item(2)
                    )
                });
                let bytes = if has_idx { 400 } else { 440 };
                Some((bytes, BTreeSet::new()))
            },
            sole_referrer: &|_, _| false,
            zombie_free: &|_| true,
            program_bytes: 10_000,
            sizes: &sizes,
            allow_std_post_repr: true,
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(
        stats.applied, 1,
        "Vec::index with NonNull<str> Location should inline, Vec::resize must stay outline (declined={:?})",
        stats.declined
    );
    // 1 semantic-boundary decline for `mires_vec_as_slice` inside `vec_index`, plus 1 for
    // TA-eligible `Vec::resize` inside `caller`.
    assert_eq!(
        stats
            .declined
            .get("inline.semantic-boundary")
            .copied()
            .unwrap_or(0),
        2,
        "NativeVecAsSlice and TA-eligible Vec::resize should both be declined at semantic boundary"
    );
    let remaining_callees: Vec<ItemId> = prog
        .func("caller")
        .blocks
        .iter()
        .flat_map(|b| b.all_ops())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                callee: RCallee::Direct { item, .. },
                ..
            } => Some(*item),
            _ => None,
        })
        .collect();
    assert!(
        remaining_callees.contains(&item(3))
            && remaining_callees.contains(&item(9))
            && !remaining_callees.contains(&item(2)),
        "expected Vec::resize (3) + inlined NativeVecAsSlice (9), without Vec::index (2): {remaining_callees:?}"
    );
}

#[test]
fn speed_sole_caller_loop_closure_above_640b_inlines_both_sites() {
    let mut prog = Prog::new();
    let helper_str = prog.strid("external_op");
    let closure_str = prog.strid("analyse_closure_0");

    // Callee closure: non-leaf (calls `external_op`), priced at 750 B (> 640 B, <= 1024 B).
    let mut c_b = FuncBuilder::new(item(2), sig(1));
    let cx = c_b.param(I32, O);
    let cres = c_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(99),
                link_name: helper_str,
            },
            args: vec![cx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    c_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cres)));
    let closure = c_b.finish();

    // Caller calls `analyse_closure_0` twice: once inside a loop block, once after the loop.
    let mut f_b = FuncBuilder::new(item(1), sig(1));
    let x0 = f_b.param(I32, O);
    let loop_bb = f_b.block();
    let exit_bb = f_b.block();
    let lp = f_b.block_param(loop_bb, I32, O);
    f_b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Goto(BlockTarget::new(loop_bb, vec![x0])),
    );
    let in_loop = f_b.op(
        loop_bb,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: closure_str,
            },
            args: vec![lp],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    f_b.terminate(
        loop_bb,
        RTerm::Switch {
            scrut: in_loop,
            scrut_ty: I32,
            cases: vec![SwitchCase::new(0, BlockTarget::new(exit_bb, vec![in_loop]))],
            default: BlockTarget::new(loop_bb, vec![in_loop]),
        },
    );
    let ep = f_b.block_param(exit_bb, I32, O);
    let after_loop = f_b.op(
        exit_bb,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: closure_str,
            },
            args: vec![ep],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    f_b.terminate(exit_bb, RTerm::Return(Some(after_loop)));
    let caller = f_b.finish();

    prog.add("analyse_closure_0", closure);
    prog.add("analyse", caller);

    let f_name = JsName::new("analyse".to_owned());
    let c_name = JsName::new("analyse_closure_0".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata = funcs
        .keys()
        .map(|name| {
            (
                name.clone(),
                metadata_dummy_refs(funcs[name].as_ref().unwrap(), interns),
            )
        })
        .collect();
    let sizes = BTreeMap::from([(f_name.clone(), 1_200), (c_name.clone(), 750)]);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &|name, func, _| {
                if name != &f_name {
                    return Some((750, BTreeSet::new()));
                }
                let remaining = func
                    .blocks
                    .iter()
                    .flat_map(|b| b.all_ops())
                    .filter(|op| {
                        matches!(
                            &op.kind,
                            OpKind::Call {
                                callee: RCallee::Direct { item: id, .. },
                                ..
                            } if *id == item(2)
                        )
                    })
                    .count() as u64;
                let mut refs = BTreeSet::new();
                if remaining > 0 {
                    refs.insert(c_name.clone());
                }
                let inlined = 2u64.saturating_sub(remaining);
                Some((1_200 + inlined * 700, refs))
            },
            sole_referrer: &|callee, caller| callee == &c_name && caller == &f_name,
            zombie_free: &|_| true,
            program_bytes: 50_000,
            sizes: &sizes,
            allow_std_post_repr: true,
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(
        stats.applied, 2,
        "both loop and post-loop sites of 750B sole-caller closure should inline (declined={:?})",
        stats.declined
    );
    let remaining_closure_calls = prog
        .func("analyse")
        .blocks
        .iter()
        .flat_map(|b| b.all_ops())
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { item: id, .. },
                    ..
                } if *id == item(2)
            )
        })
        .count();
    assert_eq!(remaining_closure_calls, 0);
}

#[test]
fn sole_caller_mutually_recursive_helper_inlines_and_terminates() {
    // `eval` calls `helper` (1 site, sole referrer), and `helper` calls `eval` (2-node SCC).
    // Under ReleaseSpeed post-repr, `helper` should inline into `eval`, turning the mutual
    // recursion into direct self-recursion on `eval` and stopping cleanly.
    let mut prog = Prog::new();
    let eval_link = prog.strid("eval");
    let helper_link = prog.strid("helper");

    let mut hb = FuncBuilder::new(item(2), sig(1));
    let hp = hb.param(I32, O);
    let hcall = hb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(1),
                link_name: eval_link,
            },
            args: vec![hp],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    hb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hcall)));
    let helper_func = hb.finish();

    let mut eb = FuncBuilder::new(item(1), sig(1));
    let ep = eb.param(I32, O);
    let b_base = eb.block();
    let b_rec = eb.block();
    eb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: ep,
            scrut_ty: I32,
            cases: vec![SwitchCase::bare(0, b_base)],
            default: BlockTarget::bare(b_rec),
        },
    );
    eb.terminate(b_base, RTerm::Return(Some(ep)));
    let ecall = eb.op(
        b_rec,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(2),
                link_name: helper_link,
            },
            args: vec![ep],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    eb.terminate(b_rec, RTerm::Return(Some(ecall)));
    let eval_func = eb.finish();

    prog.add("eval", eval_func);
    prog.add("helper", helper_func);

    let e_name = JsName::new("eval".to_owned());
    let h_name = JsName::new("helper".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata = funcs
        .keys()
        .map(|name| {
            (
                name.clone(),
                metadata_dummy_refs(funcs[name].as_ref().unwrap(), interns),
            )
        })
        .collect();
    assert!(graph.recursive(&e_name) && graph.recursive(&h_name));
    let sizes = BTreeMap::from([(e_name.clone(), 1_600), (h_name.clone(), 1_400)]);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &|name, func, _| {
                if name != &e_name {
                    return Some((1_400, BTreeSet::new()));
                }
                let calls_helper = func.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            callee: RCallee::Direct { item: id, .. },
                            ..
                        } if *id == item(2)
                    )
                });
                let mut refs = BTreeSet::new();
                if calls_helper {
                    refs.insert(h_name.clone());
                }
                Some((if calls_helper { 1_600 } else { 2_900 }, refs))
            },
            // Only `helper` has sole referrer `eval`; `eval` is an external entry point.
            sole_referrer: &|callee, caller| callee == &h_name && caller == &e_name,
            zombie_free: &|_| true,
            program_bytes: 50_000,
            sizes: &sizes,
            allow_std_post_repr: true,
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(
        stats.applied, 1,
        "sole-caller mutually-recursive helper should inline once into eval (declined={:?})",
        stats.declined
    );
    let calls_helper = prog
        .func("eval")
        .blocks
        .iter()
        .flat_map(|b| b.all_ops())
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { item: id, .. },
                    ..
                } if *id == item(2)
            )
        });
    let calls_self = prog
        .func("eval")
        .blocks
        .iter()
        .flat_map(|b| b.all_ops())
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { item: id, .. },
                    ..
                } if *id == item(1)
            )
        });
    assert!(!calls_helper, "eval must no longer call helper");
    assert!(
        calls_self,
        "eval should now directly self-recurse after splicing helper"
    );
}

#[test]
fn wavefront_parallel_cross_object_import_and_budget_fallback() {
    use crate::jir::origin::{Origin, OriginKind, OriginTable, SourceFact};
    use crate::jir::types::PointerForm;
    use mires_object::object::Header;
    use std::borrow::Cow;

    fn assert_sync<T: Sync>() {}
    assert_sync::<InternsPool<'static>>();
    assert_sync::<PreImportedCallee>();

    fn make_origins(interns: &mut Interns, file: &str) -> OriginTable {
        let file = interns.intern_str(file);
        let source = interns.intern_source_fact(SourceFact {
            file,
            line: 17,
            col: 4,
        });
        OriginTable {
            origins: mires_object::index_vec::IndexVec::from(vec![Origin {
                kind: OriginKind::Statement,
                source: Some(source),
                local_name: None,
                inline_stack: Vec::new(),
            }]),
            statements: Vec::new(),
            terminators: mires_object::index_vec::IndexVec::new(),
            locals: mires_object::index_vec::IndexVec::new(),
            item_path: file,
            root: Some(source),
        }
    }

    let ref_i32 = TypeId(3);
    let array_ty = TypeId(2);
    let add_ref_i32 = |interns: &mut Interns| {
        let mut ref_desc = interns.ty(I32).unwrap().clone();
        ref_desc.id = ref_i32;
        ref_desc.kind = TypeKind::Reference {
            pointee: I32,
            mutable: false,
        };
        ref_desc.js.peeled = ref_i32;
        ref_desc.js.int = None;
        ref_desc.js.pointer_form = Some(PointerForm::Thin);
        interns.intern_type(ref_desc);
    };

    let mut caller_prog = Prog::new();
    add_ref_i32(&mut caller_prog.interns);
    caller_prog.strid("caller-only");
    let g_str = caller_prog.strid("g");
    let caller_origins = make_origins(&mut caller_prog.interns, "caller.rs");

    let mut provider_prog = Prog::new();
    add_ref_i32(&mut provider_prog.interns);
    let intrinsic = provider_prog.strid("black_box");
    assert_eq!(intrinsic, StrId(0));
    let provider_origins = make_origins(&mut provider_prog.interns, "provider.rs");
    let mut array_desc = provider_prog.interns.ty(I32).unwrap().clone();
    array_desc.id = array_ty;
    array_desc.kind = TypeKind::Array {
        element: I32,
        length: 2,
    };
    array_desc.js.peeled = array_ty;
    array_desc.js.int = None;
    array_desc.js.is_indirect = true;
    array_desc.js.needs_clone = true;
    provider_prog.interns.intern_type(array_desc);

    // Callee `g(&i32) -> i32` in provider universe uses `array_ty` + `black_box` intrinsic.
    let g_sig = Signature {
        arguments: vec![ref_i32],
        result: I32,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let mut gb = FuncBuilder::new(item(100), g_sig);
    let rx = gb.param(ref_i32, O);
    let loaded = gb.op(FuncBuilder::ENTRY, OpKind::Deref(rx), I32, O);
    let pack = gb.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: array_ty,
            variant: 0,
            active_field: None,
            fields: vec![loaded, loaded],
        },
        array_ty,
        O,
    );
    let field = gb.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: pack,
            variant: None,
            field: 1,
        },
        I32,
        O,
    );
    let out = gb.op(
        FuncBuilder::ENTRY,
        OpKind::Intrinsic {
            name: intrinsic,
            types: vec![I32],
            fallback: None,
            args: vec![field],
            track_caller: CallerLocation::None,
        },
        I32,
        O,
    );
    gb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
    let g_func = gb.finish();
    g_func.verify(&provider_prog.interns.types).unwrap();

    // 6 sibling callers `f_0..f_5` in caller universe (same wavefront level 1), each calling `g`
    // inside a loop with a `&i32` argument (`Criterion::LoopVirtualizable`, allowing positive net
    // growth charged against `BUDGET_FLOOR = 384`).
    let caller_sig = Signature {
        arguments: vec![ref_i32],
        result: I32,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let build_caller = |idx: u64| -> Func {
        let mut fb = FuncBuilder::new(item(idx + 1), caller_sig.clone());
        let p = fb.param(ref_i32, O);
        let loop_bb = fb.block();
        let exit_bb = fb.block();
        let lp = fb.block_param(loop_bb, ref_i32, O);
        fb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(loop_bb, vec![p])),
        );
        let res = fb.op(
            loop_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(100),
                    link_name: g_str,
                },
                args: vec![lp],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        fb.terminate(
            loop_bb,
            RTerm::Switch {
                scrut: res,
                scrut_ty: I32,
                cases: vec![SwitchCase::new(0, BlockTarget::new(exit_bb, vec![res]))],
                default: BlockTarget::new(loop_bb, vec![lp]),
            },
        );
        let ep = fb.block_param(exit_bb, I32, O);
        fb.terminate(exit_bb, RTerm::Return(Some(ep)));
        fb.finish()
    };

    let header = Header {
        jir_schema: crate::jir::JIR_SCHEMA,
        rustc_version_hash: 7,
        data_layout: "wasm32".to_owned(),
        crate_name: "caller".to_owned(),
        codec: crate::jir::codec::Codec::Deflate,
        hash: crate::jir::hash::HashAlgorithm::SipHash13x128,
    };
    let mut provider_header = header.clone();
    provider_header.crate_name = "provider".to_owned();

    let g_name = JsName::new("g".to_owned());
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut interns_map: BTreeMap<JsName, &Interns> = BTreeMap::new();
    let mut metadata: BTreeMap<JsName, Metadata<'_>> = BTreeMap::new();
    let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut originals: BTreeMap<JsName, Func> = BTreeMap::new();

    funcs.insert(
        g_name.clone(),
        Ok(g_func
            .into_verified::<PreAbi>(&provider_prog.interns.types)
            .expect("g verifies")),
    );
    interns_map.insert(g_name.clone(), &provider_prog.interns);
    metadata.insert(
        g_name.clone(),
        Metadata {
            universe: &provider_prog.interns,
            interns: Cow::Borrowed(&provider_prog.interns),
            origins: Some(Cow::Borrowed(&provider_origins)),
            header: Some(&provider_header),
            summary: None,
        },
    );
    sizes.insert(g_name.clone(), 200);

    for idx in 0..6u64 {
        let fname = JsName::new(format!("f_{idx}"));
        let f = build_caller(idx);
        originals.insert(fname.clone(), f.clone());
        funcs.insert(
            fname.clone(),
            Ok(f.into_verified::<PreAbi>(&caller_prog.interns.types)
                .expect("caller verifies")),
        );
        interns_map.insert(fname.clone(), &caller_prog.interns);
        metadata.insert(
            fname.clone(),
            Metadata {
                universe: &caller_prog.interns,
                interns: Cow::Borrowed(&caller_prog.interns),
                origins: Some(Cow::Borrowed(&caller_origins)),
                header: Some(&header),
                summary: None,
            },
        );
        sizes.insert(fname, 1_000);
    }

    let graph = callgraph::build(&funcs, &interns_map);
    let waves = graph.scc_wavefronts();
    assert_eq!(waves.len(), 2);
    assert_eq!(waves[0].len(), 1);
    assert_eq!(waves[1].len(), 6);

    let (stats, shared_interns) = run_with_shared_interns(
        &mut funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &|name, func, _| {
                if name == &g_name {
                    return Some((200, BTreeSet::new()));
                }
                let has_call = func
                    .blocks
                    .iter()
                    .flat_map(|b| b.all_ops())
                    .any(|op| matches!(op.kind, OpKind::Call { .. }));
                // Each inline costs +150 B (2 fit in BUDGET_FLOOR=384; 3rd pushes to 450 > 384).
                Some((if has_call { 1_000 } else { 1_150 }, BTreeSet::new()))
            },
            sole_referrer: &|_, _| false,
            zombie_free: &|_| true,
            program_bytes: 1_000,
            sizes: &sizes,
            allow_std_post_repr: false,
            profile: None,
            call_retargets: None,
            fat_str: false,
        },
    );

    assert_eq!(
        stats.applied, 2,
        "exactly 2 siblings fit in BUDGET_FLOOR=384"
    );
    assert_eq!(stats.cross_object_applied, 2);
    assert_eq!(stats.declined_budget, 4);
    assert_eq!(
        stats.items,
        BTreeSet::from([JsName::new("f_0".to_owned()), JsName::new("f_1".to_owned())])
    );

    let caller_uk = InternsPool::universe_key(&metadata[&JsName::new("f_0".to_owned())]);
    let committed_interns = shared_interns
        .get(&caller_uk.as_usize())
        .expect("committed caller universe returned in shared_interns");
    assert!(committed_interns.ty(array_ty).is_some());

    for idx in 0..2u64 {
        let fname = JsName::new(format!("f_{idx}"));
        let f = funcs[&fname].as_ref().unwrap();
        f.verify(&committed_interns.types).unwrap();
        let op = f
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .find(|op| matches!(op.kind, OpKind::Intrinsic { .. }))
            .expect("remapped intrinsic spliced into caller");
        let OpKind::Intrinsic { name, .. } = op.kind else {
            unreachable!();
        };
        assert_eq!(committed_interns.str(name), Some("black_box"));
        assert_ne!(name, intrinsic);
        let origin = metadata[&fname]
            .origins
            .as_ref()
            .unwrap()
            .origin(op.origin)
            .unwrap();
        let fact = committed_interns
            .source_fact(origin.source.unwrap())
            .unwrap();
        assert_eq!(committed_interns.str(fact.file), Some("provider.rs"));
        assert_eq!(fact.line, 17);
        assert_eq!(origin.inline_stack, vec![O]);
    }
    for idx in 2..6u64 {
        let fname = JsName::new(format!("f_{idx}"));
        assert_eq!(
            funcs[&fname].as_ref().unwrap().as_func(),
            &originals[&fname]
        );
        assert_eq!(metadata[&fname].origins.as_deref(), Some(&caller_origins));
    }
}

#[test]
fn speed_hot_loop_tiny_exempt_batch_commits_in_one_measurement() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mut prog = Prog::new();
    let ext_str = prog.strid("ext_op");
    let mut leaf_strs = Vec::new();
    for i in 0..6u64 {
        let lname = format!("leaf_{i}");
        leaf_strs.push((lname.clone(), prog.strid(&lname), item(10 + i)));
        let mut lb = FuncBuilder::new(item(10 + i), sig(1));
        let x = lb.param(I32, O);
        let c = lb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(i + 1),
                bytes: 4,
            }),
            I32,
            O,
        );
        let s = lb.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: c,
                ty: I32,
            },
            I32,
            O,
        );
        lb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
        prog.add(&lname, lb.finish());
    }
    // Non-exempt callee (calls `ext_op` -> non-leaf).
    let big_str = prog.strid("big_helper");
    let mut bb = FuncBuilder::new(item(50), sig(1));
    let bx = bb.param(I32, O);
    let br = bb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(99),
                link_name: ext_str,
            },
            args: vec![bx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    bb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(br)));
    prog.add("big_helper", bb.finish());

    // Caller with >= 32 blocks: a 6-block loop containing 5 unblocked `leaf_0..leaf_4` calls,
    // plus a 6th loop block where `big_helper` sits AFTER `leaf_5` (blocking `leaf_5` from the
    // exempt batch to preserve descending-op safety), followed by 28 cold pass-through blocks.
    let mut fb = FuncBuilder::new(item(1), sig(1));
    let p0 = fb.param(I32, O);
    let loop_bbs: Vec<_> = (0..6).map(|_| fb.block()).collect();
    let cold_bbs: Vec<_> = (0..28).map(|_| fb.block()).collect();
    fb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Goto(BlockTarget::new(loop_bbs[0], vec![p0])),
    );
    let mut loop_params = Vec::new();
    for &b in &loop_bbs {
        loop_params.push(fb.block_param(b, I32, O));
    }
    for i in 0..5 {
        let (_, lstr, litem) = &leaf_strs[i];
        let v = fb.op(
            loop_bbs[i],
            OpKind::Call {
                callee: RCallee::Direct {
                    item: *litem,
                    link_name: *lstr,
                },
                args: vec![loop_params[i]],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        fb.terminate(
            loop_bbs[i],
            RTerm::Goto(BlockTarget::new(loop_bbs[i + 1], vec![v])),
        );
    }
    // Block `loop_bbs[5]`: op 0 is `leaf_5`, op 1 is `big_helper` (blocks `leaf_5` in batch).
    let v5 = fb.op(
        loop_bbs[5],
        OpKind::Call {
            callee: RCallee::Direct {
                item: leaf_strs[5].2,
                link_name: leaf_strs[5].1,
            },
            args: vec![loop_params[5]],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    let v6 = fb.op(
        loop_bbs[5],
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(50),
                link_name: big_str,
            },
            args: vec![v5],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    fb.terminate(
        loop_bbs[5],
        RTerm::Switch {
            scrut: v6,
            scrut_ty: I32,
            cases: vec![SwitchCase::new(0, BlockTarget::new(cold_bbs[0], vec![v6]))],
            default: BlockTarget::new(loop_bbs[0], vec![v6]),
        },
    );
    let mut cold_params = Vec::new();
    for &b in &cold_bbs {
        cold_params.push(fb.block_param(b, I32, O));
    }
    for i in 0..(cold_bbs.len() - 1) {
        fb.terminate(
            cold_bbs[i],
            RTerm::Goto(BlockTarget::new(cold_bbs[i + 1], vec![cold_params[i]])),
        );
    }
    fb.terminate(
        *cold_bbs.last().unwrap(),
        RTerm::Return(Some(*cold_params.last().unwrap())),
    );
    let caller = fb.finish();
    assert!(caller.blocks.len() >= 32);
    prog.add("caller", caller);

    let f_name = JsName::new("caller".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
        .keys()
        .map(|name| {
            (
                name.clone(),
                metadata_dummy_refs(funcs[name].as_ref().unwrap(), interns),
            )
        })
        .collect();
    let mut sizes = BTreeMap::from([
        (f_name.clone(), 2_000),
        (JsName::new("big_helper".to_owned()), 250),
    ]);
    for (lname, _, _) in &leaf_strs {
        sizes.insert(JsName::new(lname.clone()), 30);
    }

    let measure_calls = AtomicUsize::new(0);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &|name, func, _| {
                if name != &f_name {
                    return Some((sizes[name], BTreeSet::new()));
                }
                measure_calls.fetch_add(1, Ordering::Relaxed);
                let remaining = func
                    .blocks
                    .iter()
                    .flat_map(|b| b.all_ops())
                    .filter(|op| {
                        matches!(
                            &op.kind,
                            OpKind::Call {
                                callee: RCallee::Direct { item: id, .. },
                                ..
                            } if *id != item(99)
                        )
                    })
                    .count() as u64;
                let inlined = 7u64.saturating_sub(remaining);
                Some((2_000 + inlined * 20, BTreeSet::new()))
            },
            sole_referrer: &|_, _| false,
            zombie_free: &|_| true,
            program_bytes: 50_000,
            sizes: &sizes,
            allow_std_post_repr: true,
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            call_retargets: None,
            fat_str: false,
        },
    );

    assert_eq!(stats.applied, 7, "all 7 loop sites should inline");
    assert_eq!(
        measure_calls.load(Ordering::Relaxed),
        3,
        "5 unblocked exempt loop sites batch into 1 measurement + 2 for blocked block"
    );
}

#[test]
fn speed_cold_batch_triggers_at_32_blocks_and_8_cold_sites() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mut prog = Prog::new();
    let mut callees = Vec::new();
    for i in 0..10u64 {
        let cname = format!("cold_leaf_{i}");
        callees.push((cname.clone(), prog.strid(&cname), item(20 + i)));
        let mut lb = FuncBuilder::new(item(20 + i), sig(1));
        let x = lb.param(I32, O);
        let c = lb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(i + 1),
                bytes: 4,
            }),
            I32,
            O,
        );
        let s = lb.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: c,
                ty: I32,
            },
            I32,
            O,
        );
        lb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
        prog.add(&cname, lb.finish());
    }

    // 34 non-looping blocks (`>= 32`, `< 128`) with 10 cold calls (`>= 8`, `< 16`).
    let mut fb = FuncBuilder::new(item(1), sig(1));
    let p0 = fb.param(I32, O);
    let bbs: Vec<_> = (0..33).map(|_| fb.block()).collect();
    let mut bparams = Vec::new();
    for &b in &bbs {
        bparams.push(fb.block_param(b, I32, O));
    }
    fb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Goto(BlockTarget::new(bbs[0], vec![p0])),
    );
    for i in 0..bbs.len() {
        let mut val = bparams[i];
        if i < callees.len() {
            val = fb.op(
                bbs[i],
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callees[i].2,
                        link_name: callees[i].1,
                    },
                    args: vec![val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
        }
        if i + 1 < bbs.len() {
            fb.terminate(bbs[i], RTerm::Goto(BlockTarget::new(bbs[i + 1], vec![val])));
        } else {
            fb.terminate(bbs[i], RTerm::Return(Some(val)));
        }
    }
    let caller = fb.finish();
    assert_eq!(caller.blocks.len(), 34);
    prog.add("caller", caller);

    let f_name = JsName::new("caller".to_owned());
    let interns = &prog.interns;
    let funcs = &mut prog.funcs;
    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|name| (name.clone(), interns)).collect();
    let graph = callgraph::build(funcs, &interns_map);
    let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
        .keys()
        .map(|name| {
            (
                name.clone(),
                metadata_dummy_refs(funcs[name].as_ref().unwrap(), interns),
            )
        })
        .collect();
    let mut sizes = BTreeMap::from([(f_name.clone(), 2_000)]);
    for (cname, _, _) in &callees {
        sizes.insert(JsName::new(cname.clone()), 30);
    }

    let measure_calls = AtomicUsize::new(0);
    let stats = run_with_config(
        funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &|name, func, _| {
                if name != &f_name {
                    return Some((sizes[name], BTreeSet::new()));
                }
                measure_calls.fetch_add(1, Ordering::Relaxed);
                let remaining = func
                    .blocks
                    .iter()
                    .flat_map(|b| b.all_ops())
                    .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                    .count() as u64;
                let inlined = 10u64.saturating_sub(remaining);
                Some((2_000 + inlined * 20, BTreeSet::new()))
            },
            sole_referrer: &|_, _| false,
            zombie_free: &|_| true,
            program_bytes: 50_000,
            sizes: &sizes,
            allow_std_post_repr: true,
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            call_retargets: None,
            fat_str: false,
        },
    );

    assert_eq!(stats.applied, 10, "all 10 cold sites should batch-inline");
    assert_eq!(prog.calls_in("caller"), 0);
    assert_eq!(
        measure_calls.load(Ordering::Relaxed),
        1,
        "all 10 cold tiny-exempt sites should commit in one batched measurement"
    );
}

#[test]
fn translation_validation_inlining_preserves_semantics() {
    let mut prog = Prog::new();
    let g_name = prog.strid("g");
    let g = add_one(&mut prog);
    let f_before = calls_g(&mut prog);
    prog.add("g", g.clone());
    prog.add("f", f_before.clone());
    let stats = prog.run(100_000, false);
    assert_eq!(stats.applied, 1);
    assert_eq!(prog.calls_in("f"), 0);

    let f_after = prog.func("f").clone();
    let before_callees = BTreeMap::from([(g_name, &g)]);
    let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
        Err(mires_interp::Trap::Hook("unexpected".to_owned()))
    };
    let hooks = mires_interp::Hooks::new(&hook);
    let cases: Vec<mires_interp::InputCase> = vec![
        Box::new(|_| {
            vec![mires_interp::Value::from_int(
                0,
                mires_interp::IntWidth::W32,
                true,
            )]
        }),
        Box::new(|_| {
            vec![mires_interp::Value::from_int(
                41,
                mires_interp::IntWidth::W32,
                true,
            )]
        }),
        Box::new(|_| {
            vec![mires_interp::Value::from_int(
                (-10_i32) as u32 as u128,
                mires_interp::IntWidth::W32,
                true,
            )]
        }),
        Box::new(|_| {
            vec![mires_interp::Value::from_int(
                i32::MAX as u32 as u128,
                mires_interp::IntWidth::W32,
                true,
            )]
        }),
    ];
    mires_interp::compare_funcs_resolved(
        &f_before,
        &f_after,
        &prog.interns.types,
        &prog.interns,
        &hooks,
        mires_interp::CalleeResolution::WithMaps {
            before: Some(&before_callees),
            after: None,
            trace: mires_interp::ResolvedCallTrace::Ignore,
        },
        &cases,
    )
    .expect("inlining must preserve observable JIR-R semantics");
}

#[test]
fn speed_sole_caller_scalar_array_leaf_inlines_into_large_caller_and_stays_bounded() {
    use crate::jir::types::{AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntWidth};

    const U64: TypeId = TypeId(20);
    const ARR_U64_16: TypeId = TypeId(21);
    const PAIR_STRUCT: TypeId = TypeId(22);

    let add_types = |prog: &mut Prog| {
        let base_js = |id: TypeId| JsFacts {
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
        let mut u64_js = base_js(U64);
        u64_js.int = Some(IntFacts {
            signed: false,
            width: IntWidth::W64,
        });
        prog.interns.intern_type(TypeDescriptor {
            id: U64,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: u64_js,
        });
        let mut arr_js = base_js(ARR_U64_16);
        arr_js.is_indirect = true;
        arr_js.needs_clone = true;
        prog.interns.intern_type(TypeDescriptor {
            id: ARR_U64_16,
            name: None,
            kind: TypeKind::Array {
                element: U64,
                length: 16,
            },
            layout: LayoutFacts::sized(128, std::num::NonZeroU64::new(8).unwrap()),
            js: arr_js,
        });
        let pair_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(prog.strid("a")),
                ty: U64,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(prog.strid("b")),
                ty: U64,
                offset: 8,
            },
        ];
        let mut pair_js = base_js(PAIR_STRUCT);
        pair_js.is_indirect = true;
        pair_js.needs_clone = true;
        pair_js.fields = pair_fields.clone();
        let pair_name = prog.strid("Pair64");
        prog.interns.intern_type(TypeDescriptor {
            id: PAIR_STRUCT,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 22,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: pair_name,
                    fields: pair_fields,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: pair_js,
        });
    };

    // Builds a non-trivial leaf (> 8 ops so NOT `speed_tiny_exempt`) returning `ret_ty`.
    let build_leaf = |ret_ty: TypeId, id: u64| -> Func {
        let mut b = FuncBuilder::new(
            item(id),
            Signature {
                arguments: vec![U64],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let x = b.param(U64, O);
        let mut cur = x;
        let mut elems = Vec::new();
        let n_elems = if ret_ty == ARR_U64_16 {
            16
        } else if ret_ty == PAIR_STRUCT {
            2
        } else {
            10
        };
        for i in 0..n_elems {
            let k = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: (i as u128) + 1,
                    bytes: 8,
                }),
                U64,
                O,
            );
            cur = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur,
                    r: k,
                    ty: U64,
                },
                U64,
                O,
            );
            elems.push(cur);
        }
        let ret = if ret_ty == ARR_U64_16 || ret_ty == PAIR_STRUCT {
            b.op(
                e,
                OpKind::Aggregate {
                    ty: ret_ty,
                    variant: 0,
                    active_field: None,
                    fields: elems,
                },
                ret_ty,
                O,
            )
        } else {
            cur
        };
        b.terminate(e, RTerm::Return(Some(ret)));
        b.finish()
    };

    let run_case = |ret_ty: TypeId,
                    caller_bytes: u64,
                    callee_bytes: u64,
                    sole: bool,
                    call_sites: usize,
                    profile: crate::opts::Profile|
     -> (InlineStats, Prog, Func, Func, StrId) {
        let mut prog = Prog::new();
        add_types(&mut prog);
        let leaf_str = prog.strid("load_words");
        let leaf = build_leaf(ret_ty, 100);
        prog.add("load_words", leaf.clone());

        let mut cb = FuncBuilder::new(
            item(101),
            Signature {
                arguments: vec![U64],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p = cb.param(U64, O);
        let mut last = None;
        for _ in 0..call_sites {
            let r = cb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(100),
                        link_name: leaf_str,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ret_ty,
                O,
            );
            last = Some(r);
        }
        cb.terminate(e, RTerm::Return(last));
        let caller_before = cb.finish();
        prog.add("compress", caller_before.clone());

        let caller_name = JsName::new("compress".to_owned());
        let leaf_name = JsName::new("load_words".to_owned());
        let sizes = BTreeMap::from([
            (caller_name.clone(), caller_bytes),
            (leaf_name, callee_bytes),
        ]);
        let stats = {
            let interns = &prog.interns;
            let funcs = &mut prog.funcs;
            let interns_map: BTreeMap<JsName, &Interns> =
                funcs.keys().map(|name| (name.clone(), interns)).collect();
            let graph = callgraph::build(funcs, &interns_map);
            let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
                .keys()
                .map(|name| {
                    (
                        name.clone(),
                        metadata_dummy_refs(funcs[name].as_ref().unwrap(), interns),
                    )
                })
                .collect();
            run_with_config(
                funcs,
                &mut metadata,
                InlineConfig {
                    graph: &graph,
                    items: &ItemIndex::new(),
                    measure: &|name, func, meta| {
                        if name != &caller_name {
                            return Some((sizes[name], BTreeSet::new()));
                        }
                        let (_, refs) = measurement(func, meta);
                        let rem = func
                            .blocks
                            .iter()
                            .flat_map(|b| b.all_ops())
                            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                            .count();
                        let inlined = (call_sites - rem) as u64;
                        Some((caller_bytes + inlined * (callee_bytes + 40), refs))
                    },
                    sole_referrer: &move |_, _| sole,
                    zombie_free: &|_| true,
                    program_bytes: 200_000,
                    sizes: &sizes,
                    allow_std_post_repr: true,
                    profile: Some(profile),
                    call_retargets: None,
                    fat_str: false,
                },
            )
        };
        (stats, prog, caller_before, leaf, leaf_str)
    };

    // 1. Sole-caller 587-byte leaf returning `[u64; 16]` inlines into a 60 KB caller under ReleaseSpeed.
    let (stats, prog, caller_before, leaf, leaf_str) = run_case(
        ARR_U64_16,
        60_000,
        587,
        true,
        1,
        crate::opts::Profile::ReleaseSpeed,
    );
    assert_eq!(
        stats.applied, 1,
        "sole-caller [u64; 16] leaf must inline into 60 KB caller"
    );
    assert_eq!(prog.calls_in("compress"), 0);

    // Semantic equivalence check via `mires_interp`.
    let before_callees = BTreeMap::from([(leaf_str, &leaf)]);
    let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
        Err(mires_interp::Trap::Hook("unexpected".to_owned()))
    };
    let hooks = mires_interp::Hooks::new(&hook);
    let cases: Vec<mires_interp::InputCase> = [0u64, 42, u64::MAX - 5]
        .into_iter()
        .map(|v| -> mires_interp::InputCase {
            Box::new(move |_| {
                vec![mires_interp::Value::from_int(
                    u128::from(v),
                    mires_interp::IntWidth::W64,
                    false,
                )]
            })
        })
        .collect();
    mires_interp::compare_funcs_resolved(
        &caller_before,
        prog.func("compress"),
        &prog.interns.types,
        &prog.interns,
        &hooks,
        mires_interp::CalleeResolution::WithMaps {
            before: Some(&before_callees),
            after: None,
            trace: mires_interp::ResolvedCallTrace::Ignore,
        },
        &cases,
    )
    .expect("inlining [u64; 16] leaf preserves exact semantics");

    // 2. Small scalar struct return also inlines into a 60 KB caller under ReleaseSpeed.
    let (stats_struct, prog_struct, ..) = run_case(
        PAIR_STRUCT,
        60_000,
        600,
        true,
        1,
        crate::opts::Profile::ReleaseSpeed,
    );
    assert_eq!(stats_struct.applied, 1);
    assert_eq!(prog_struct.calls_in("compress"), 0);

    // 3. Non-sole-caller stays bounded.
    let (stats_shared, prog_shared, ..) = run_case(
        ARR_U64_16,
        60_000,
        587,
        false,
        1,
        crate::opts::Profile::ReleaseSpeed,
    );
    assert_eq!(stats_shared.applied, 0);
    assert_eq!(prog_shared.calls_in("compress"), 1);

    // 4. Multi-site sole caller (`call_count == 2`) stays bounded.
    let (stats_multi, prog_multi, ..) = run_case(
        ARR_U64_16,
        60_000,
        587,
        true,
        2,
        crate::opts::Profile::ReleaseSpeed,
    );
    assert_eq!(stats_multi.applied, 0);
    assert_eq!(prog_multi.calls_in("compress"), 2);

    // 5. Medium callee (`1_500 <= SPEED_REPR_SOLE_CALLEE_FOOTPRINT = 2_048`) inlines (accounting
    // for unhoisted panic `Location` literals), while huge callee (`> 2_048` B) stays bounded.
    let (stats_med_callee, prog_med_callee, ..) = run_case(
        ARR_U64_16,
        60_000,
        1_500,
        true,
        1,
        crate::opts::Profile::ReleaseSpeed,
    );
    assert_eq!(stats_med_callee.applied, 1);
    assert_eq!(prog_med_callee.calls_in("compress"), 0);

    let (stats_huge_callee, prog_huge_callee, ..) = run_case(
        ARR_U64_16,
        60_000,
        2_500,
        true,
        1,
        crate::opts::Profile::ReleaseSpeed,
    );
    assert_eq!(stats_huge_callee.applied, 0);
    assert_eq!(prog_huge_callee.calls_in("compress"), 1);

    // 6. Pathological caller (`> 128 KiB`) stays bounded.
    let (stats_huge_caller, prog_huge_caller, ..) = run_case(
        ARR_U64_16,
        140_000,
        587,
        true,
        1,
        crate::opts::Profile::ReleaseSpeed,
    );
    assert_eq!(stats_huge_caller.applied, 0);
    assert_eq!(prog_huge_caller.calls_in("compress"), 1);

    // 7. Plain scalar return (not indirect aggregate) stays bounded above `SPEED_SMALL_SOLE_CALLER_CAP`.
    let (stats_scalar, prog_scalar, ..) = run_case(
        U64,
        60_000,
        587,
        true,
        1,
        crate::opts::Profile::ReleaseSpeed,
    );
    assert_eq!(stats_scalar.applied, 0);
    assert_eq!(prog_scalar.calls_in("compress"), 1);

    // 8. `ReleaseSize` (`SizeFirst`) remains strictly conservative.
    let (stats_size, prog_size, ..) = run_case(
        ARR_U64_16,
        60_000,
        587,
        true,
        1,
        crate::opts::Profile::ReleaseSize,
    );
    assert_eq!(stats_size.applied, 0);
    assert_eq!(prog_size.calls_in("compress"), 1);
}

#[test]
fn speed_loop_leaf_helper_within_loop_footprint_inlines_cleanly() {
    let mut prog = Prog::new();
    let helper_str = prog.strid("read_unaligned_leaf");

    // 10-op leaf helper (e.g. an 8-byte unaligned read once range folds its dead checks).
    let mut hb = FuncBuilder::new(item(200), sig(1));
    let x = hb.param(I32, O);
    let mut acc = x;
    for i in 1..=5u128 {
        let c = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: i, bytes: 4 }),
            I32,
            O,
        );
        acc = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::BitOr,
                l: acc,
                r: c,
                ty: I32,
            },
            I32,
            O,
        );
    }
    hb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(acc)));
    prog.add("read_unaligned_leaf", hb.finish());

    // Caller with a loop calling `read_unaligned_leaf`.
    let mut fb = FuncBuilder::new(item(201), sig(1));
    let p = fb.param(I32, O);
    let hdr = fb.block();
    let exit = fb.block();
    let hp = fb.block_param(hdr, I32, O);
    fb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Goto(BlockTarget::new(hdr, vec![p])),
    );
    let v = fb.op(
        hdr,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(200),
                link_name: helper_str,
            },
            args: vec![hp],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        I32,
        O,
    );
    fb.terminate(
        hdr,
        RTerm::Switch {
            scrut: v,
            scrut_ty: I32,
            cases: vec![SwitchCase::new(0, BlockTarget::new(exit, vec![v]))],
            default: BlockTarget::new(hdr, vec![v]),
        },
    );
    let ep = fb.block_param(exit, I32, O);
    fb.terminate(exit, RTerm::Return(Some(ep)));
    prog.add("loop_caller", fb.finish());

    let caller_name = JsName::new("loop_caller".to_owned());
    let helper_name = JsName::new("read_unaligned_leaf".to_owned());
    let sizes = BTreeMap::from([(caller_name.clone(), 12_000), (helper_name, 420)]);
    let stats = {
        let interns = &prog.interns;
        let funcs = &mut prog.funcs;
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|name| (name.clone(), interns)).collect();
        let graph = callgraph::build(funcs, &interns_map);
        let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
            .keys()
            .map(|name| {
                (
                    name.clone(),
                    metadata_dummy_refs(funcs[name].as_ref().unwrap(), interns),
                )
            })
            .collect();
        run_with_config(
            funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &|name, func, meta| {
                    if name != &caller_name {
                        return Some((sizes[name], BTreeSet::new()));
                    }
                    let (_, refs) = measurement(func, meta);
                    let rem = func
                        .blocks
                        .iter()
                        .flat_map(|b| b.all_ops())
                        .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                        .count();
                    let inlined = 1u64.saturating_sub(rem as u64);
                    Some((12_000 + inlined * 450, refs))
                },
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: 100_000,
                sizes: &sizes,
                allow_std_post_repr: true,
                profile: Some(crate::opts::Profile::ReleaseSpeed),
                call_retargets: None,
                fat_str: false,
            },
        )
    };
    assert_eq!(
        stats.applied, 1,
        "in-loop leaf helper within SPEED_LOOP_CALLEE_FOOTPRINT must inline"
    );
    assert_eq!(prog.calls_in("loop_caller"), 0);
}

#[test]
fn repr_sole_exempt_bypasses_probe_budget_and_prioritizes_block_zero_over_cold_sites() {
    use mires_object::jir::types::IntWidth;
    use std::num::NonZeroU64;

    const U64: TypeId = TypeId(601);
    const ARR_U64_16: TypeId = TypeId(602);

    let mut prog = Prog::new();
    prog.interns.intern_type(TypeDescriptor {
        id: U64,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            int: Some(IntFacts {
                signed: false,
                width: IntWidth::W64,
            }),
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: U64,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    prog.interns.intern_type(TypeDescriptor {
        id: ARR_U64_16,
        name: None,
        kind: TypeKind::Array {
            element: U64,
            length: 16,
        },
        layout: LayoutFacts::sized(128, NonZeroU64::new(8).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: ARR_U64_16,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });

    let repr_str = prog.strid("load_block16");
    let cold_str = prog.strid("cold_reject");

    // Sole-caller leaf returning `[u64; 16]`.
    let mut rb = FuncBuilder::new(
        item(600),
        Signature {
            arguments: vec![U64],
            result: ARR_U64_16,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let rp = rb.param(U64, O);
    let arr = rb.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: ARR_U64_16,
            variant: 0,
            active_field: None,
            fields: vec![rp; 16],
        },
        ARR_U64_16,
        O,
    );
    rb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(arr)));
    prog.add("load_block16", rb.finish());

    // Shared cold helper called from many high-numbered blocks to consume probe budget.
    let mut cb = FuncBuilder::new(item(601), sig(1));
    let cp = cb.param(I32, O);
    let one = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
        I32,
        O,
    );
    let sum = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: cp,
            r: one,
            ty: I32,
        },
        I32,
        O,
    );
    cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
    prog.add("cold_reject", cb.finish());

    // Giant caller with 520 blocks (`caller_probe_budget(520, 18_000) == Some(24)`):
    // block 0 calls sole-caller `load_block16`, while blocks 1..=30 each call `cold_reject`
    // and blocks 31..520 form a linear chain so back-to-front ordering would starve block 0.
    let mut fb = FuncBuilder::new(
        item(602),
        Signature {
            arguments: vec![U64, I32],
            result: ARR_U64_16,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
    );
    let p_u64 = fb.param(U64, O);
    let p_i32 = fb.param(I32, O);
    let loaded = fb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(600),
                link_name: repr_str,
            },
            args: vec![p_u64],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        ARR_U64_16,
        O,
    );
    let mut prev = FuncBuilder::ENTRY;
    for i in 1..520usize {
        let next = fb.block();
        fb.terminate(prev, RTerm::Goto(BlockTarget::new(next, vec![])));
        if i <= 30 {
            let _ = fb.op(
                next,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(601),
                        link_name: cold_str,
                    },
                    args: vec![p_i32],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
        }
        prev = next;
    }
    fb.terminate(prev, RTerm::Return(Some(loaded)));
    prog.add("giant_caller", fb.finish());

    let caller_name = JsName::new("giant_caller".to_owned());
    let repr_name = JsName::new("load_block16".to_owned());
    let cold_name = JsName::new("cold_reject".to_owned());
    let sizes = BTreeMap::from([
        (caller_name.clone(), 18_000),
        (repr_name.clone(), 1_500),
        (cold_name, 400),
    ]);
    let stats = {
        let interns = &prog.interns;
        let funcs = &mut prog.funcs;
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|name| (name.clone(), interns)).collect();
        let graph = callgraph::build(funcs, &interns_map);
        let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
            .keys()
            .map(|name| {
                (
                    name.clone(),
                    metadata_dummy_refs(funcs[name].as_ref().unwrap(), interns),
                )
            })
            .collect();
        run_with_config(
            funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &|name, func, meta| {
                    if name != &caller_name {
                        return Some((sizes[name], BTreeSet::new()));
                    }
                    let (_, refs) = measurement(func, meta);
                    let has_repr = refs.contains(&repr_name);
                    let cold_calls = func
                        .blocks
                        .iter()
                        .flat_map(|b| b.all_ops())
                        .filter(|op| {
                            matches!(
                                &op.kind,
                                OpKind::Call {
                                    callee: RCallee::Direct { link_name, .. },
                                    ..
                                } if meta.interns.str(*link_name) == Some("cold_reject")
                            )
                        })
                        .count();
                    let bytes = if cold_calls < 30 {
                        // Force every `cold_reject` probe to fail cost check.
                        50_000
                    } else if !has_repr {
                        18_000 + 1_450
                    } else {
                        18_000
                    };
                    Some((bytes, refs))
                },
                sole_referrer: &|callee, caller| callee == &repr_name && caller == &caller_name,
                zombie_free: &|_| true,
                program_bytes: 100_000,
                sizes: &sizes,
                allow_std_post_repr: true,
                profile: Some(crate::opts::Profile::ReleaseSpeed),
                call_retargets: None,
                fat_str: false,
            },
        )
    };
    assert_eq!(
        stats.applied, 1,
        "block-0 repr_sole_exempt helper must inline ahead of cold probe-budget exhaustion"
    );
    let (_, remaining_refs) = measurement(
        prog.func("giant_caller"),
        &Metadata {
            universe: &prog.interns,
            interns: std::borrow::Cow::Borrowed(&prog.interns),
            origins: None,
            header: None,
            summary: None,
        },
    );
    assert!(
        !remaining_refs.contains(&repr_name),
        "load_block16 must be fully inlined into giant_caller"
    );
}

#[test]
fn sole_caller_batch_skips_duplicate_probe_after_full_same_callee_rejection() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mut prog = Prog::new();
    let helper_str = prog.strid("sole_multi");

    let mut hb = FuncBuilder::new(item(700), sig(1));
    let hp = hb.param(I32, O);
    let c1 = hb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
        I32,
        O,
    );
    let mul = hb.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Mul,
            l: hp,
            r: c1,
            ty: I32,
        },
        I32,
        O,
    );
    hb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(mul)));
    prog.add("sole_multi", hb.finish());

    let mut fb = FuncBuilder::new(item(701), sig(1));
    let mut cur = fb.param(I32, O);
    for _ in 0..3 {
        cur = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(700),
                    link_name: helper_str,
                },
                args: vec![cur],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
    }
    fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cur)));
    prog.add("caller_multi", fb.finish());

    let caller_name = JsName::new("caller_multi".to_owned());
    let helper_name = JsName::new("sole_multi".to_owned());
    let sizes = BTreeMap::from([(caller_name.clone(), 1_000), (helper_name.clone(), 200)]);
    let caller_probes = AtomicUsize::new(0);

    let stats = {
        let interns = &prog.interns;
        let funcs = &mut prog.funcs;
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|name| (name.clone(), interns)).collect();
        let graph = callgraph::build(funcs, &interns_map);
        let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
            .keys()
            .map(|name| {
                (
                    name.clone(),
                    metadata_dummy_refs(funcs[name].as_ref().unwrap(), interns),
                )
            })
            .collect();
        run_with_config(
            funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &|name, func, meta| {
                    if name != &caller_name {
                        return Some((sizes[name], BTreeSet::new()));
                    }
                    caller_probes.fetch_add(1, Ordering::Relaxed);
                    let (_, refs) = measurement(func, meta);
                    let rem = func
                        .blocks
                        .iter()
                        .flat_map(|b| b.all_ops())
                        .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                        .count();
                    let inlined = 3u64.saturating_sub(rem as u64);
                    // Make every partial and full inline grow net-positively (+250 > removed 200)
                    // so `try_same_callee_batch_at` rejects all 3 sites, individual sites reject,
                    // and `try_sole_caller_batches` must skip the duplicate 3-site batch probe.
                    Some((1_000 + inlined * 150, refs))
                },
                sole_referrer: &|callee, caller| callee == &helper_name && caller == &caller_name,
                zombie_free: &|_| true,
                program_bytes: 50_000,
                sizes: &sizes,
                allow_std_post_repr: false,
                profile: None,
                call_retargets: None,
                fat_str: false,
            },
        )
    };
    assert_eq!(stats.applied, 0);
    assert_eq!(
        caller_probes.load(Ordering::Relaxed),
        4,
        "expected 1 same-callee full batch probe + 3 individual probes with zero duplicate sole_batch probe"
    );
}

#[test]
fn dynamic_dag_scheduler_is_bit_for_bit_deterministic_across_worker_counts() {
    use mires_object::object::Header;
    use std::borrow::Cow;

    let make_header = |crate_name: &str| Header {
        jir_schema: crate::jir::JIR_SCHEMA,
        rustc_version_hash: 11,
        data_layout: "wasm32".to_owned(),
        crate_name: crate_name.to_owned(),
        codec: crate::jir::codec::Codec::Deflate,
        hash: crate::jir::hash::HashAlgorithm::SipHash13x128,
    };
    let header_a = make_header("crate_a");
    let header_b = make_header("crate_b");

    let run_scenario = |program_bytes: u64,
                        workers: usize|
     -> (InlineStats, BTreeMap<JsName, Func>) {
        let mut prog_a = Prog::new();
        let mut prog_b = Prog::new();
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        let mut interns_map: BTreeMap<JsName, &Interns> = BTreeMap::new();
        let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();

        // Pre-intern all link names in both object universes.
        let names_a: Vec<String> = (0..12).map(|i| format!("a_{i}")).collect();
        let names_b: Vec<String> = (0..12).map(|i| format!("b_{i}")).collect();
        for n in names_a.iter().chain(names_b.iter()) {
            let _ = prog_a.strid(n);
            let _ = prog_b.strid(n);
        }

        let build_leaf = |id: u64, k: u64| -> Func {
            let mut b = FuncBuilder::new(item(id), sig(1));
            let p = b.param(I32, O);
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(k),
                    bytes: 4,
                }),
                I32,
                O,
            );
            let s = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p,
                    r: c,
                    ty: I32,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            b.finish()
        };

        let build_caller = |prog: &mut Prog, id: u64, callees: &[(u64, &str)]| -> Func {
            let mut b = FuncBuilder::new(item(id), sig(1));
            let mut cur = b.param(I32, O);
            for &(cid, cname) in callees {
                let sym = prog.strid(cname);
                cur = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(cid),
                            link_name: sym,
                        },
                        args: vec![cur],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    I32,
                    O,
                );
            }
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cur)));
            b.finish()
        };

        // Level 0 leaves in both universes (a_0..a_3, b_0..b_3).
        let mut built_a: Vec<(String, Func)> = Vec::new();
        let mut built_b: Vec<(String, Func)> = Vec::new();
        for i in 0..4u64 {
            built_a.push((format!("a_{i}"), build_leaf(100 + i, i + 1)));
            built_b.push((format!("b_{i}"), build_leaf(200 + i, i + 10)));
        }
        // Level 1 cross-universe diamond callers (a_4..a_7 call a_i + b_i; b_4..b_7 call b_i + a_i).
        for i in 0..4u64 {
            let na = format!("a_{i}");
            let nb = format!("b_{i}");
            built_a.push((
                format!("a_{}", 4 + i),
                build_caller(&mut prog_a, 104 + i, &[(100 + i, &na), (200 + i, &nb)]),
            ));
            built_b.push((
                format!("b_{}", 4 + i),
                build_caller(&mut prog_b, 204 + i, &[(200 + i, &nb), (100 + i, &na)]),
            ));
        }
        // Level 2 & 3 deeper chains + fan-in roots (a_8..a_11, b_8..b_11).
        for i in 0..4u64 {
            let p1 = format!("a_{}", 4 + i);
            let p2 = format!("b_{}", 4 + ((i + 1) % 4));
            built_a.push((
                format!("a_{}", 8 + i),
                build_caller(
                    &mut prog_a,
                    108 + i,
                    &[(104 + i, &p1), (204 + ((i + 1) % 4), &p2)],
                ),
            ));
            let q1 = format!("b_{}", 4 + i);
            let q2 = format!("a_{}", 4 + ((i + 2) % 4));
            built_b.push((
                format!("b_{}", 8 + i),
                build_caller(
                    &mut prog_b,
                    208 + i,
                    &[(204 + i, &q1), (104 + ((i + 2) % 4), &q2)],
                ),
            ));
        }

        let mut is_a: BTreeSet<JsName> = BTreeSet::new();
        for (name, func) in built_a {
            let jn = JsName::new(name);
            let v = func
                .into_verified::<PreAbi>(&prog_a.interns.types)
                .expect("a verifies");
            sizes.insert(jn.clone(), 400);
            funcs.insert(jn.clone(), Ok(v));
            is_a.insert(jn);
        }
        for (name, func) in built_b {
            let jn = JsName::new(name);
            let v = func
                .into_verified::<PreAbi>(&prog_b.interns.types)
                .expect("b verifies");
            sizes.insert(jn.clone(), 400);
            funcs.insert(jn, Ok(v));
        }
        for name in funcs.keys() {
            interns_map.insert(
                name.clone(),
                if is_a.contains(name) {
                    &prog_a.interns
                } else {
                    &prog_b.interns
                },
            );
        }
        let graph = callgraph::build(&funcs, &interns_map);
        let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
            .keys()
            .map(|name| {
                let (u, h) = if is_a.contains(name) {
                    (&prog_a.interns, &header_a)
                } else {
                    (&prog_b.interns, &header_b)
                };
                (
                    name.clone(),
                    Metadata {
                        universe: u,
                        interns: Cow::Borrowed(u),
                        origins: None,
                        header: Some(h),
                        summary: None,
                    },
                )
            })
            .collect();

        let stats = run_with_config_workers(
            &mut funcs,
            &mut metadata,
            InlineConfig {
                graph: &graph,
                items: &ItemIndex::new(),
                measure: &|_, func, meta| {
                    let (_, refs) = measurement(func, meta);
                    let calls = func
                        .blocks
                        .iter()
                        .flat_map(|b| b.all_ops())
                        .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                        .count() as u64;
                    let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
                    // Positive net growth per inline under ReleaseSpeed so tight budgets trigger
                    // canonical-commit conflict reruns and dependent propagation.
                    Some((400 + ops * 35 + calls * 10, refs))
                },
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes,
                sizes: &sizes,
                allow_std_post_repr: true,
                profile: Some(crate::opts::Profile::ReleaseSpeed),
                call_retargets: None,
                fat_str: false,
            },
            workers,
        );
        let final_funcs = funcs
            .into_iter()
            .map(|(k, v)| (k, v.expect("ok").as_func().clone()))
            .collect();
        (stats, final_funcs)
    };

    // Scenario A: generous budget (parallel fast-path commits across 2 universes).
    let (stats_1_gen, funcs_1_gen) = run_scenario(100_000, 1);
    let (stats_8_gen, funcs_8_gen) = run_scenario(100_000, 8);
    assert!(stats_1_gen.applied > 0);
    assert!(stats_1_gen.cross_object_applied > 0);
    assert_eq!(stats_1_gen, stats_8_gen);
    assert_eq!(funcs_1_gen.len(), funcs_8_gen.len());
    for (name, f1) in &funcs_1_gen {
        let f8 = &funcs_8_gen[name];
        assert_eq!(
            format!("{f1:?}"),
            format!("{f8:?}"),
            "func `{name}` diverged between workers=1 and workers=8 (generous budget)"
        );
    }

    // Scenario B: tight budget forcing budget-conflict sequential reruns and dependent propagation.
    let (stats_1_tight, funcs_1_tight) = run_scenario(1_000, 1);
    let (stats_8_tight, funcs_8_tight) = run_scenario(1_000, 8);
    assert!(stats_1_tight.applied > 0);
    assert_eq!(stats_1_tight, stats_8_tight);
    for (name, f1) in &funcs_1_tight {
        let f8 = &funcs_8_tight[name];
        assert_eq!(
            format!("{f1:?}"),
            format!("{f8:?}"),
            "func `{name}` diverged between workers=1 and workers=8 (tight budget)"
        );
    }
}

#[test]
fn inlines_acyclic_byte_copy_callee_with_str_derived_aggregate_arg() {
    use std::num::NonZeroU64;

    use super::eligibility::{callee_copies_bytes_from_arg, traces_to_str_ptr_with_interns};
    use crate::jir::semantic::CastKind;
    use crate::jir::types::{AdtMeta, FieldDescriptor, FieldKey, IntWidth, TransparentField};

    let mk_td = |id: u128, kind: TypeKind, size: u64| -> TypeDescriptor {
        let tid = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        let is_indirect = matches!(kind, TypeKind::Array { .. } | TypeKind::Adt { .. });
        let byte_element = matches!(
            kind,
            TypeKind::Integer {
                width: IntWidth::W8,
                ..
            }
        );
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: tid,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element,
                fields: Vec::new(),
            },
        }
    };

    let mut interns = Interns::new();
    let t_u8 = TypeId(1);
    let t_usize = TypeId(2);
    let t_bool = TypeId(3);
    let t_unit = TypeId(4);
    let t_str = TypeId(5);
    let t_ref_str = TypeId(6);
    let t_slice_u8 = TypeId(7);
    let t_ref_slice_u8 = TypeId(8);
    let t_const_u8 = TypeId(9);
    let t_mut_u8 = TypeId(10);
    let t_nonnull_u8 = TypeId(11);
    let t_iter = TypeId(12);
    let t_arr4 = TypeId(13);
    let t_ref_arr4 = TypeId(14);

    let copy_sym = interns.intern_str("copy_nonoverlapping");
    let offset_sym = interns.intern_str("offset");
    let slow_grow_sym = interns.intern_str("slow_grow");
    let acyclic_sym = interns.intern_str("acyclic_byte_copy");
    let looping_sym = interns.intern_str("looping_byte_copy");

    interns.intern_type(mk_td(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    ));
    interns.intern_type(mk_td(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));
    interns.intern_type(mk_td(3, TypeKind::Bool, 1));
    let mut unit_d = mk_td(4, TypeKind::Tuple(Vec::new()), 0);
    unit_d.layout = LayoutFacts::zst();
    interns.intern_type(unit_d);
    let mut str_d = mk_td(5, TypeKind::Str, 0);
    str_d.layout = LayoutFacts::unknown(false);
    interns.intern_type(str_d);
    interns.intern_type(mk_td(
        6,
        TypeKind::Reference {
            pointee: t_str,
            mutable: false,
        },
        8,
    ));
    let mut slice_d = mk_td(7, TypeKind::Slice(t_u8), 0);
    slice_d.layout = LayoutFacts::unknown(false);
    interns.intern_type(slice_d);
    interns.intern_type(mk_td(
        8,
        TypeKind::Reference {
            pointee: t_slice_u8,
            mutable: false,
        },
        8,
    ));
    interns.intern_type(mk_td(
        9,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: false,
        },
        4,
    ));
    interns.intern_type(mk_td(
        10,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: true,
        },
        4,
    ));
    let mut nn_d = mk_td(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 11,
            },
            args: Vec::new(),
            meta: AdtMeta::default(),
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t_const_u8,
                    offset: 0,
                }],
            },
        },
        4,
    );
    nn_d.js.is_indirect = false;
    nn_d.js.peeled = t_const_u8;
    nn_d.js.transparent = Some(TransparentField {
        field: 0,
        ty: t_const_u8,
    });
    interns.intern_type(nn_d);
    interns.intern_type(mk_td(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 12,
            },
            args: Vec::new(),
            meta: AdtMeta::default(),
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_nonnull_u8,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: t_usize,
                        offset: 4,
                    },
                ],
            },
        },
        8,
    ));
    interns.intern_type(mk_td(
        13,
        TypeKind::Array {
            element: t_u8,
            length: 4,
        },
        4,
    ));
    interns.intern_type(mk_td(
        14,
        TypeKind::Reference {
            pointee: t_arr4,
            mutable: false,
        },
        4,
    ));

    let callee_sig = Signature {
        arguments: vec![t_iter, t_mut_u8, t_bool],
        result: t_unit,
        abi: AbiSignature {
            parameters: 3,
            ..AbiSignature::default()
        },
    };
    let slow_sig = Signature {
        arguments: vec![t_usize],
        result: t_unit,
        abi: AbiSignature {
            parameters: 1,
            inline: InlineHint::Never,
            ..AbiSignature::default()
        },
    };
    let slow_func = {
        let mut b = FuncBuilder::new(item(900), slow_sig);
        let _ = b.param(t_usize, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        b.finish()
    };

    // Acyclic non-leaf byte-copying callee (contains a cold slow-path call AND
    // `copy_nonoverlapping::<u8>` whose `src` traces through `Field`s to `iter`).
    let acyclic_callee = {
        let mut b = FuncBuilder::new(item(901), callee_sig.clone());
        let p_iter = b.param(t_iter, O);
        let p_dst = b.param(t_mut_u8, O);
        let p_need_grow = b.param(t_bool, O);
        let nn = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p_iter,
                variant: None,
                field: 0,
            },
            t_nonnull_u8,
            O,
        );
        let len = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p_iter,
                variant: None,
                field: 1,
            },
            t_usize,
            O,
        );
        let grow_bb = b.block();
        let copy_bb = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p_need_grow,
                scrut_ty: t_bool,
                cases: vec![SwitchCase::new(1, BlockTarget::bare(grow_bb))],
                default: BlockTarget::bare(copy_bb),
            },
        );
        b.effect(
            grow_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(900),
                    link_name: slow_grow_sym,
                },
                args: vec![len],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(grow_bb, RTerm::Goto(BlockTarget::bare(copy_bb)));
        let raw_src = b.op(
            copy_bb,
            OpKind::Field {
                base: nn,
                variant: None,
                field: 0,
            },
            t_const_u8,
            O,
        );
        b.op(
            copy_bb,
            OpKind::Intrinsic {
                name: copy_sym,
                types: vec![t_u8],
                args: vec![raw_src, p_dst, len],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            t_unit,
            O,
        );
        b.terminate(copy_bb, RTerm::Return(None));
        b.finish()
    };

    // Looping byte-copying callee (contains a cycle, so `callee_copies_bytes_from_arg` is false).
    let looping_callee = {
        let mut b = FuncBuilder::new(item(902), callee_sig);
        let p_iter = b.param(t_iter, O);
        let p_dst = b.param(t_mut_u8, O);
        let p_cond = b.param(t_bool, O);
        let nn = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p_iter,
                variant: None,
                field: 0,
            },
            t_nonnull_u8,
            O,
        );
        let raw_src = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: nn,
                variant: None,
                field: 0,
            },
            t_const_u8,
            O,
        );
        let len = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p_iter,
                variant: None,
                field: 1,
            },
            t_usize,
            O,
        );
        let loop_bb = b.block();
        let exit_bb = b.block();
        b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(loop_bb)));
        b.op(
            loop_bb,
            OpKind::Intrinsic {
                name: copy_sym,
                types: vec![t_u8],
                args: vec![raw_src, p_dst, len],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            t_unit,
            O,
        );
        b.terminate(
            loop_bb,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: t_bool,
                cases: vec![SwitchCase::new(1, BlockTarget::bare(loop_bb))],
                default: BlockTarget::bare(exit_bb),
            },
        );
        b.terminate(exit_bb, RTerm::Return(None));
        b.finish()
    };

    assert!(callee_copies_bytes_from_arg(&acyclic_callee, &interns));
    assert!(!callee_copies_bytes_from_arg(&looping_callee, &interns));

    let build_str_caller = |id: u64, callee_item: ItemId, callee_sym: StrId| -> (Func, ValueId) {
        let mut b = FuncBuilder::new(
            item(id),
            Signature {
                arguments: vec![t_ref_str, t_mut_u8, t_usize, t_bool],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
            },
        );
        let p_str = b.param(t_ref_str, O);
        let p_dst = b.param(t_mut_u8, O);
        let p_len = b.param(t_usize, O);
        let p_flag = b.param(t_bool, O);
        let bytes = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p_str,
                from: t_ref_str,
                to: t_ref_slice_u8,
            },
            t_ref_slice_u8,
            O,
        );
        let ptr = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: bytes,
                from: t_ref_slice_u8,
                to: t_const_u8,
            },
            t_const_u8,
            O,
        );
        let off = b.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: offset_sym,
                types: vec![t_u8],
                args: vec![ptr, p_len],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            t_const_u8,
            O,
        );
        let nn = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_nonnull_u8,
                variant: 0,
                active_field: None,
                fields: vec![off],
            },
            t_nonnull_u8,
            O,
        );
        let iter = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_iter,
                variant: 0,
                active_field: None,
                fields: vec![nn, p_len],
            },
            t_iter,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_item,
                    link_name: callee_sym,
                },
                args: vec![iter, p_dst, p_flag],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        (b.finish(), nn)
    };

    let (caller_pos, nn_val) = build_str_caller(910, item(901), acyclic_sym);
    assert!(traces_to_str_ptr_with_interns(
        &caller_pos,
        &interns.types,
        Some(&interns),
        FuncBuilder::ENTRY,
        nn_val,
    ));
    let (caller_neg_loop, _) = build_str_caller(911, item(902), looping_sym);

    // Negative caller passing `&[u8; 4]`-derived aggregate (NOT `&str`-derived).
    let caller_neg_arr = {
        let mut b = FuncBuilder::new(
            item(912),
            Signature {
                arguments: vec![t_ref_arr4, t_mut_u8, t_usize, t_bool],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
            },
        );
        let p_arr = b.param(t_ref_arr4, O);
        let p_dst = b.param(t_mut_u8, O);
        let p_len = b.param(t_usize, O);
        let p_flag = b.param(t_bool, O);
        let bytes = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_arr,
                from: t_ref_arr4,
                to: t_ref_slice_u8,
            },
            t_ref_slice_u8,
            O,
        );
        let ptr = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: bytes,
                from: t_ref_slice_u8,
                to: t_const_u8,
            },
            t_const_u8,
            O,
        );
        let nn = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_nonnull_u8,
                variant: 0,
                active_field: None,
                fields: vec![ptr],
            },
            t_nonnull_u8,
            O,
        );
        let iter = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_iter,
                variant: 0,
                active_field: None,
                fields: vec![nn, p_len],
            },
            t_iter,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(901),
                    link_name: acyclic_sym,
                },
                args: vec![iter, p_dst, p_flag],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        b.finish()
    };

    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
    for (name, func, sz) in [
        ("slow_grow", slow_func, 2_000),
        ("acyclic_byte_copy", acyclic_callee, 800),
        ("looping_byte_copy", looping_callee, 800),
        ("caller_pos", caller_pos, 400),
        ("caller_neg_loop", caller_neg_loop, 400),
        ("caller_neg_arr", caller_neg_arr, 400),
    ] {
        let jn = JsName::new(name.to_owned());
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .unwrap_or_else(|err| panic!("fixture `{name}` failed verify: {err}"));
        funcs.insert(jn.clone(), Ok(verified));
        sizes.insert(jn, sz);
    }

    let interns_map: BTreeMap<JsName, &Interns> =
        funcs.keys().map(|n| (n.clone(), &interns)).collect();
    let graph = callgraph::build(&funcs, &interns_map);
    let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
        .keys()
        .map(|n| {
            (
                n.clone(),
                Metadata {
                    universe: &interns,
                    interns: std::borrow::Cow::Borrowed(&interns),
                    origins: None,
                    header: None,
                    summary: None,
                },
            )
        })
        .collect();

    let stats = run_with_config(
        &mut funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &|name, func, meta| {
                let (_, refs) = measurement(func, meta);
                let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
                Some((sizes.get(name).copied().unwrap_or(400) + ops * 10, refs))
            },
            sole_referrer: &|_, _| false,
            zombie_free: &|_| true,
            program_bytes: 100_000,
            sizes: &sizes,
            allow_std_post_repr: true,
            profile: Some(crate::opts::Profile::ReleaseSpeed),
            call_retargets: None,
            fat_str: false,
        },
    );

    let has_call_to = |name: &str, target: StrId| -> bool {
        funcs[&JsName::new(name.to_owned())]
            .as_ref()
            .unwrap()
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .any(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } if link_name == target
                )
            })
    };

    assert_eq!(
        stats.applied, 1,
        "only the &str-derived acyclic site should inline"
    );
    assert!(
        !has_call_to("caller_pos", acyclic_sym),
        "acyclic u8 byte-copying callee must inline at &str-derived aggregate site"
    );
    assert!(
        has_call_to("caller_neg_loop", looping_sym),
        "looping byte-copying callee must NOT qualify"
    );
    assert!(
        has_call_to("caller_neg_arr", acyclic_sym),
        "non-&str array-derived aggregate site must NOT qualify"
    );
}

#[test]
fn try_inline_leaf_in_place_handles_caller_with_unrelated_cells_and_pure_aggregates() {
    use std::num::NonZeroU64;

    use super::worker::{is_zero_cleanup_leaf, try_inline_leaf_in_place, CallerAnalysis};
    use crate::jir::types::{
        AdtMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, VariantDescriptor,
        WireEnumRepr,
    };

    let mut interns = Interns::new();
    let t_i32 = I32;
    let t_pair = TypeId(2);
    let t_enum = TypeId(3);
    let t_clone = TypeId(4);

    let mk_int = |id: TypeId| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: Some(IntFacts {
                signed: true,
                width: IntWidth::W32,
            }),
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
        },
    };
    interns.intern_type(mk_int(t_i32));
    interns.intern_type(TypeDescriptor {
        id: t_pair,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            args: Vec::new(),
            meta: AdtMeta::default(),
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_i32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: t_i32,
                        offset: 4,
                    },
                ],
            },
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_pair,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_enum,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 3,
            },
            args: Vec::new(),
            meta: AdtMeta::default(),
            kind: AdtKind::Enum {
                variants: vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: Vec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: StrId(0),
                        fields: Vec::new(),
                        logical_discr: 1,
                    },
                ],
                tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                result_ok_variant: None,
                tag_key: None,
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_enum,
            unsized_tail: None,
            enum_repr: Some(WireEnumRepr::Number {
                width: IntWidth::W32,
                signed: true,
            }),
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_clone,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 4,
            },
            args: Vec::new(),
            meta: AdtMeta::default(),
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t_i32,
                    offset: 0,
                }],
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_clone,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });

    let leaf_sym = interns.intern_str("pure_agg_leaf");
    let leaf_origin = OriginId(7);

    // 6-op pure cell-free leaf (`4 < 6 <= 8`) exercising Copy(!needs_clone), Move(param),
    // Discriminant, Field, Binary, and Aggregate.
    let pure_leaf = {
        let mut b = FuncBuilder::new(
            item(920),
            Signature {
                arguments: vec![t_pair, t_enum],
                result: t_pair,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let p_pair = b.param(t_pair, leaf_origin);
        let p_enum = b.param(t_enum, leaf_origin);
        let f0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p_pair,
                variant: None,
                field: 0,
            },
            t_i32,
            leaf_origin,
        );
        let c0 = b.op(FuncBuilder::ENTRY, OpKind::Copy(f0), t_i32, leaf_origin);
        let moved_enum = b.op(
            FuncBuilder::ENTRY,
            OpKind::Move(p_enum),
            t_enum,
            leaf_origin,
        );
        let discr = b.op(
            FuncBuilder::ENTRY,
            OpKind::Discriminant(moved_enum),
            t_i32,
            leaf_origin,
        );
        let sum = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: c0,
                r: discr,
                ty: t_i32,
            },
            t_i32,
            leaf_origin,
        );
        let packed = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_pair,
                variant: 0,
                active_field: None,
                fields: vec![sum, f0],
            },
            t_pair,
            leaf_origin,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(packed)));
        b.finish()
    };
    pure_leaf
        .verify(&interns.types)
        .expect("pure leaf verifies");
    assert!(is_zero_cleanup_leaf(&pure_leaf, &interns.types));

    // Negative 1: callee with its own cell must NOT qualify for in-place leaf inlining.
    let cell_leaf = {
        let mut b = FuncBuilder::new(item(921), sig(1));
        let p = b.param(t_i32, O);
        let cell = b.cell(t_i32, false, O);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), O);
        b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: p }, O);
        let v = b.op(FuncBuilder::ENTRY, OpKind::CellLoad(cell), t_i32, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        b.finish()
    };
    assert!(!is_zero_cleanup_leaf(&cell_leaf, &interns.types));

    // Negative 2: leaf copying a `needs_clone` type must NOT qualify.
    let clone_leaf = {
        let mut b = FuncBuilder::new(
            item(922),
            Signature {
                arguments: vec![t_clone],
                result: t_clone,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = b.param(t_clone, O);
        let cp = b.op(FuncBuilder::ENTRY, OpKind::Copy(p), t_clone, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cp)));
        b.finish()
    };
    assert!(!is_zero_cleanup_leaf(&clone_leaf, &interns.types));

    // Caller with an unrelated cell + subsequent use of `p_enum` after the call (ensuring
    // param-`Move` rewrite to `Copy` keeps SSA free of `UseAfterMove`).
    let mut cb = FuncBuilder::new(
        item(923),
        Signature {
            arguments: vec![t_pair, t_enum, t_i32],
            result: t_i32,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        },
    );
    let c_pair = cb.param(t_pair, O);
    let c_enum = cb.param(t_enum, O);
    let c_x = cb.param(t_i32, O);
    let unrelated_cell = cb.cell(t_i32, false, O);
    cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(unrelated_cell), O);
    cb.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore {
            cell: unrelated_cell,
            v: c_x,
        },
        O,
    );
    let call_res = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(920),
                link_name: leaf_sym,
            },
            args: vec![c_pair, c_enum],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_pair,
        O,
    );
    let loaded = cb.op(
        FuncBuilder::ENTRY,
        OpKind::CellLoad(unrelated_cell),
        t_i32,
        O,
    );
    let field0 = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: call_res,
            variant: None,
            field: 0,
        },
        t_i32,
        O,
    );
    let after_discr = cb.op(FuncBuilder::ENTRY, OpKind::Discriminant(c_enum), t_i32, O);
    let s1 = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: loaded,
            r: field0,
            ty: t_i32,
        },
        t_i32,
        O,
    );
    let s2 = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: s1,
            r: after_discr,
            ty: t_i32,
        },
        t_i32,
        O,
    );
    cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s2)));
    let mut caller = cb.finish();
    caller
        .verify(&interns.types)
        .expect("caller verifies before in-place");
    assert!(!caller.cells.is_empty());

    let analysis = CallerAnalysis::of(&caller);
    // Call op is at index 2 (after CellAlloc, CellStore).
    assert!(try_inline_leaf_in_place(
        &mut caller,
        FuncBuilder::ENTRY,
        2,
        &pure_leaf,
        &interns.types,
        &analysis,
    ));
    assert_eq!(caller.blocks.len(), 1);
    assert_eq!(caller.values[call_res].origin, leaf_origin);
    assert!(caller.blocks[FuncBuilder::ENTRY]
        .plain_ops
        .iter()
        .any(|op| op.origin == leaf_origin && matches!(op.kind, OpKind::Aggregate { .. })));
    let carriers = observed_carriers(&caller);
    caller
        .into_verified_carriers::<PreAbi>(&interns.types, carriers)
        .expect("caller with unrelated cells and in-place pure aggregate must verify cleanly");
}

#[test]
fn clean_candidate_preserves_splice_invalid_attribution_without_eager_verify() {
    use super::eligibility::{clean_candidate, SENTINEL_ASSERT_ORIGIN};

    let mut prog = Prog::new();
    let t_u32 = TypeId(2);
    let mut u32_desc = prog.interns.ty(I32).unwrap().clone();
    u32_desc.id = t_u32;
    u32_desc.kind = TypeKind::Integer {
        signed: false,
        width: mires_object::jir::types::IntWidth::W32,
    };
    u32_desc.js.int = Some(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W32,
    });
    u32_desc.js.peeled = t_u32;
    prog.interns.intern_type(u32_desc);

    let bad_callee_sym = prog.strid("bad_callee");
    // Callee expects `i32` and returns `i32`, using 2 blocks so it does not hit in-place leaf.
    let bad_callee = {
        let mut b = FuncBuilder::new(item(930), sig(1));
        let p = b.param(I32, O);
        let bb1 = b.block();
        b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(bb1)));
        let one = b.op(
            bb1,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            I32,
            O,
        );
        let sum = b.op(
            bb1,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p,
                r: one,
                ty: I32,
            },
            I32,
            O,
        );
        b.terminate(bb1, RTerm::Return(Some(sum)));
        b.finish()
    };
    prog.add("bad_callee", bad_callee);

    // Caller passes a `u32` arg to `bad_callee(i32) -> i32`, causing an invalid splice edge.
    let caller = {
        let mut b = FuncBuilder::new(
            item(931),
            Signature {
                arguments: vec![t_u32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p_u32 = b.param(t_u32, O);
        let res = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(930),
                    link_name: bad_callee_sym,
                },
                args: vec![p_u32],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
        b.finish()
    };
    prog.add("caller_mismatch", caller);

    let stats = prog.run(100_000, true);
    assert_eq!(stats.applied, 0);
    assert_eq!(
        stats.declined.get(&InlineDecline::SpliceInvalid).copied(),
        Some(1),
        "boundary-mismatched splice must still attribute InlineDecline::SpliceInvalid"
    );
    assert_eq!(
        stats.declined.get(&InlineDecline::CleanupInvalid).copied(),
        None,
        "boundary-mismatched splice must not be misattributed as CleanupInvalid"
    );

    // Direct `clean_candidate` checks: invalid SSA fails closed as `CleanupInvalid`, while a
    // verified function with a surviving sentinel assert attributes `TrackCallerUnavailable`.
    let invalid_func = {
        let mut b = FuncBuilder::new(item(932), sig(1));
        let p = b.param(I32, O);
        let moved = b.op(FuncBuilder::ENTRY, OpKind::Move(p), I32, O);
        let bad_use = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: moved,
                r: p,
                ty: I32,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad_use)));
        b.finish()
    };
    assert_eq!(
        clean_candidate(invalid_func, &prog.interns.types, None).err(),
        Some(InlineDecline::CleanupInvalid)
    );

    let t_bool = TypeId(3);
    let mut bool_desc = prog.interns.ty(I32).unwrap().clone();
    bool_desc.id = t_bool;
    bool_desc.kind = TypeKind::Bool;
    bool_desc.js.int = None;
    bool_desc.js.peeled = t_bool;
    prog.interns.intern_type(bool_desc);
    let sentinel_func = {
        let mut b = FuncBuilder::new(
            item(933),
            Signature {
                arguments: vec![t_bool, I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let cond = b.param(t_bool, O);
        let x = b.param(I32, O);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::RemainderByZero(x),
                track_caller: CallerLocation::None,
            },
            SENTINEL_ASSERT_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
        b.finish()
    };
    assert_eq!(
        clean_candidate(
            sentinel_func,
            &prog.interns.types,
            Some(SENTINEL_ASSERT_ORIGIN)
        )
        .err(),
        Some(InlineDecline::TrackCallerUnavailable)
    );
}

#[test]
fn invoke_safe_allows_pure_host_intrinsics_with_one_ordinary_call_and_rejects_two() {
    use super::eligibility::callee_invoke_safe;

    let mut interns = Interns::new();
    let s_slotget = interns.intern_str("mires.host.slotget");
    let s_slotset = interns.intern_str("mires.host.slotset");
    let s_rawtojs = interns.intern_str("mires.host.rawtojs");
    let s_rawfromjs = interns.intern_str("mires.host.rawfromjs");
    let s_stricteq = interns.intern_str("mires.host.stricteq");
    let s_propget = interns.intern_str("mires.host.propget");
    let s_init = interns.intern_str("mires.host.init");
    let s_closure = interns.intern_str("user_closure");
    let s_other = interns.intern_str("other_fn");
    let s_marker_link = interns.intern_str("host_marker");

    let mk_host = |section: StrId, args: Vec<ValueId>| OpKind::Call {
        callee: RCallee::Direct {
            item: item(950),
            link_name: s_marker_link,
        },
        args,
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Host(HostPayload::Marker {
            section,
            def: item(950).definition,
            helpers: Vec::new(),
        }),
    };
    let mk_ord = |link_name: StrId, args: Vec<ValueId>| OpKind::Call {
        callee: RCallee::Direct {
            item: item(951),
            link_name,
        },
        args,
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Ordinary,
    };

    // 1. `eval_slot`-shaped callee: `slotget` + `init` + `stricteq` + `rawfromjs` + 1 closure call
    //    + `rawtojs` + `slotset` -> must pass `callee_invoke_safe`!
    let eval_slot = {
        let mut b = FuncBuilder::new(item(952), sig(2));
        let e = FuncBuilder::ENTRY;
        let cache = b.param(I32, O);
        let idx = b.param(I32, O);
        let prev = b.op(e, mk_host(s_slotget, vec![cache, idx]), I32, O);
        let sentinel = b.op(e, mk_host(s_init, vec![idx]), I32, O);
        let _eq = b.op(e, mk_host(s_stricteq, vec![prev, sentinel]), I32, O);
        let _decoded = b.op(e, mk_host(s_rawfromjs, vec![prev]), I32, O);
        let computed = b.op(e, mk_ord(s_closure, vec![idx]), I32, O);
        let encoded = b.op(e, mk_host(s_rawtojs, vec![computed]), I32, O);
        b.effect(e, mk_host(s_slotset, vec![cache, idx, encoded]), O);
        b.terminate(e, RTerm::Return(Some(computed)));
        b.finish()
    };
    assert!(
        callee_invoke_safe(&eval_slot, &interns),
        "eval_slot-shaped callee with pure host intrinsics and 1 ordinary call must be invoke-safe"
    );

    // 2. Callee with 2 ordinary calls must still fail `callee_invoke_safe`.
    let two_calls = {
        let mut b = FuncBuilder::new(item(953), sig(1));
        let e = FuncBuilder::ENTRY;
        let x = b.param(I32, O);
        let a = b.op(e, mk_ord(s_closure, vec![x]), I32, O);
        let c = b.op(e, mk_ord(s_other, vec![a]), I32, O);
        b.terminate(e, RTerm::Return(Some(c)));
        b.finish()
    };
    assert!(
        !callee_invoke_safe(&two_calls, &interns),
        "callee with 2 ordinary calls must fail callee_invoke_safe"
    );

    // 3. Potentially throwing host marker (`propget`) plus 1 ordinary call must fail closed.
    let propget_and_call = {
        let mut b = FuncBuilder::new(item(954), sig(2));
        let e = FuncBuilder::ENTRY;
        let obj = b.param(I32, O);
        let key = b.param(I32, O);
        let val = b.op(e, mk_host(s_propget, vec![obj, key]), I32, O);
        let out = b.op(e, mk_ord(s_closure, vec![val]), I32, O);
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };
    assert!(
        !callee_invoke_safe(&propget_and_call, &interns),
        "propget + ordinary call must count as 2 non-cold calls and fail closed"
    );
}

#[test]
fn cross_object_inline_of_mires_host_init_remaps_closure_type_and_lowers() {
    use mires_object::object::Header;
    use std::borrow::Cow;

    use crate::lower::js::host::{lower_call, DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::{JsCx, ProgramPlans};
    use crate::lower::plan::Plan;
    use crate::opts::Opts;

    const CLOSURE_TY: TypeId = TypeId(100);
    let clos_def = DefinitionId {
        crate_id: 7,
        local_hash: 700,
    };

    // Caller universe knows only `I32` (neither `"mires.host.init"` nor `CLOSURE_TY`).
    let mut caller_prog = Prog::new();
    let sentinel_fn_sym = caller_prog.strid("memo_sentinel");
    let caller_func = {
        let mut b = FuncBuilder::new(item(960), sig(0));
        let e = FuncBuilder::ENTRY;
        let res = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(961),
                    link_name: sentinel_fn_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(res)));
        b.finish()
    };

    // Provider universe defines `CLOSURE_TY` and `memo_sentinel()` calling `mires.host.init(clos)`.
    let mut provider = Prog::new();
    let s_init = provider.strid("mires.host.init");
    let s_init_link = provider.strid("host_init");
    let init_payload = HostPayload::Marker {
        section: s_init,
        def: item(962).definition,
        helpers: Vec::new(),
    };
    assert!(
        independent_host(&init_payload, &provider.interns, false),
        "mires.host.init with empty helpers must be independent_host"
    );
    let init_payload_with_helpers = HostPayload::Marker {
        section: s_init,
        def: item(962).definition,
        helpers: vec![(
            s_init_link,
            crate::jir::semantic::DirectItemRef {
                item: item(963),
                link_name: s_init_link,
            },
        )],
    };
    assert!(
        !independent_host(&init_payload_with_helpers, &provider.interns, true),
        "mires.host.init with non-empty helpers must fail closed"
    );

    provider.interns.intern_type(TypeDescriptor {
        id: CLOSURE_TY,
        name: None,
        kind: TypeKind::Closure {
            def: clos_def,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: CLOSURE_TY,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    let callee_func = {
        let mut b = FuncBuilder::new(item(961), sig(0));
        let e = FuncBuilder::ENTRY;
        let clos = b.op(e, OpKind::Const(ConstTree::Unit), CLOSURE_TY, O);
        let sym = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(962),
                    link_name: s_init_link,
                },
                args: vec![clos],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(init_payload),
            },
            I32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sym)));
        b.finish()
    };

    let caller_name = JsName::new("caller".to_owned());
    let callee_name = JsName::new("memo_sentinel".to_owned());
    let header = Header {
        jir_schema: crate::jir::JIR_SCHEMA,
        rustc_version_hash: 42,
        data_layout: "wasm32".to_owned(),
        crate_name: "test".to_owned(),
        codec: crate::jir::codec::Codec::Deflate,
        hash: crate::jir::hash::HashAlgorithm::SipHash13x128,
    };
    let mut funcs = BTreeMap::from([
        (
            caller_name.clone(),
            Ok(caller_func
                .into_verified::<PreAbi>(&caller_prog.interns.types)
                .expect("caller verifies")),
        ),
        (
            callee_name.clone(),
            Ok(callee_func
                .into_verified::<PreAbi>(&provider.interns.types)
                .expect("callee verifies")),
        ),
    ]);
    let mut metadata = BTreeMap::from([
        (
            caller_name.clone(),
            Metadata {
                universe: &caller_prog.interns,
                interns: Cow::Borrowed(&caller_prog.interns),
                origins: None,
                header: Some(&header),
                summary: None,
            },
        ),
        (
            callee_name.clone(),
            Metadata {
                universe: &provider.interns,
                interns: Cow::Borrowed(&provider.interns),
                origins: None,
                header: Some(&header),
                summary: None,
            },
        ),
    ]);
    let interns_map = BTreeMap::from([
        (caller_name.clone(), &caller_prog.interns),
        (callee_name.clone(), &provider.interns),
    ]);
    let graph = callgraph::build(&funcs, &interns_map);
    let measured_init_aware = |func: &Func| -> u64 {
        let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
        let non_host_calls: u64 = func
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .filter(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        semantic: CallSemantic::Ordinary,
                        ..
                    }
                )
            })
            .count() as u64;
        ops + 50 * non_host_calls + 10
    };
    let sizes = BTreeMap::from([
        (
            caller_name.clone(),
            measured_init_aware(funcs[&caller_name].as_ref().unwrap()),
        ),
        (
            callee_name.clone(),
            measured_init_aware(funcs[&callee_name].as_ref().unwrap()),
        ),
    ]);
    let measure = |_: &JsName, func: &VerifiedFunc<PreAbi>, meta: &Metadata<'_>| {
        let mut m = measurement(func, meta);
        m.0 = measured_init_aware(func);
        Some(m)
    };

    // Multi-caller (`sole_referrer: false`): succeeds strictly because `"init"` is independent.
    let stats = run_with_config(
        &mut funcs,
        &mut metadata,
        InlineConfig {
            graph: &graph,
            items: &ItemIndex::new(),
            measure: &measure,
            sole_referrer: &|_, _| false,
            zombie_free: &|_| true,
            program_bytes: 100_000,
            sizes: &sizes,
            allow_std_post_repr: false,
            profile: None,
            call_retargets: None,
            fat_str: false,
        },
    );
    assert_eq!(
        stats.applied, 1,
        "multi-caller cross-object mires.host.init callee must inline (declined: {:?})",
        stats.declined
    );

    let inlined_caller = funcs[&caller_name].as_ref().unwrap();
    let updated_interns = metadata[&caller_name].interns.as_ref();
    let imported_desc = updated_interns
        .types
        .get(CLOSURE_TY)
        .expect("CLOSURE_TY must be imported into caller Interns");
    assert!(matches!(
        imported_desc.kind,
        TypeKind::Closure { def, .. } if def == clos_def
    ));

    // Verify the inlined `mires.host.init` op lowers cleanly in the caller's universe.
    let init_op = inlined_caller
        .blocks
        .iter()
        .flat_map(|b| b.all_ops())
        .find(|op| {
            matches!(
                op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Host(_),
                    ..
                }
            )
        })
        .expect("inlined mires.host.init call must exist in caller");
    let mut items = ItemIndex::new();
    items.insert(
        ItemId {
            definition: clos_def,
            instantiation: CLOSURE_TY.0,
        },
        ItemEntry {
            name: "init_sentinel".to_owned(),
            params: Some(1),
            result: Some(I32),
            arguments: vec![CLOSURE_TY],
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: true,
            standard: None,
        },
    );
    let drop_glue = DropGlueIndex::new();
    let plan = Plan::default();
    let opts = Opts::default();
    let summary =
        mires_object::jir::summary::ItemSummary::synthetic_available(caller_name.clone(), None);
    let mut cx = JsCx::with_plans(
        inlined_caller,
        &plan,
        &updated_interns.types,
        updated_interns,
        &opts,
        &summary,
        ProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            ..ProgramPlans::default()
        },
    );
    let expr = lower_call(&mut cx, init_op).expect("inlined mires.host.init must lower cleanly");
    let expected_name = format!(
        "$mires_init_{:016x}",
        mires_jsast::host::fnv1a64("init_sentinel")
    );
    assert_eq!(mires_jsast::jsast::expr_to_string(&expr), expected_name);
    let hoisted = cx.take_hoisted_consts();
    assert_eq!(
        hoisted
            .get(expected_name.as_str())
            .map(mires_jsast::jsast::expr_to_string)
            .as_deref(),
        Some("init_sentinel(undefined)")
    );
}
