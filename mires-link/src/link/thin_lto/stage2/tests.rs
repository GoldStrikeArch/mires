//! Unit tests for Stage 2 ThinLTO partitioning, Phase O isolation, ABI planning, and caching.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use mires_object::index_vec::IndexVec;
use mires_object::item::{
    read_object, write_object, ItemKind, JirItem, JsName, LinkItem, Linkage, ObjectIdentity,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, Origin, OriginId, OriginKind, OriginTable};
use mires_object::jir::semantic::{
    AbiSignature, BasicBlock, BinaryOp, BlockId, Body, BodySemantic, Call, CallSemantic, Callee,
    Constant, DefinitionId, DirectItemRef, FnBody, InlineHint, ItemId, Local, LocalId, LocalRole,
    Operand, OperandKind, Place, Rvalue, Signature, Statement, StatementKind, Terminator, Unwind,
};
use mires_object::jir::types::{
    FieldIdx, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
    VariantIdx,
};
use mires_object::opts::{Opts, Profile, RawOpts};

use crate::diag::Sink;
use crate::manifest::{Manifest, MANIFEST_VERSION};

const U32: TypeId = TypeId(10);

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mires-thin-lto-s2-{tag}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("clean stale temp dir");
    }
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn u32_desc() -> TypeDescriptor {
    TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(U32)
        },
    }
}

fn make_origins(item_path: mires_object::jir::interns::StrId, body: &Body) -> OriginTable {
    let stmt_count: usize = body
        .function_blocks()
        .iter()
        .map(|b| b.statements.len())
        .sum();
    let mk = |kind| Origin {
        kind,
        source: None,
        local_name: None,
        inline_stack: Vec::new(),
    };
    OriginTable {
        origins: IndexVec::from(vec![
            mk(OriginKind::Statement),
            mk(OriginKind::Terminator),
            mk(OriginKind::Local),
        ]),
        statements: vec![OriginId(0); stmt_count],
        terminators: IndexVec::from(vec![OriginId(1); body.function_blocks().len()]),
        locals: IndexVec::from(vec![OriginId(2); body.function_locals().len()]),
        item_path,
        root: None,
    }
}

fn fn_item_id(crate_id: u64, local_hash: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id,
            local_hash,
        },
        instantiation: u128::from(local_hash),
    }
}

fn copy_local(local: u32) -> Operand {
    Operand {
        kind: OperandKind::Copy(Place {
            local: LocalId(local),
            projection: Vec::new(),
            ty: U32,
        }),
        ty: U32,
    }
}

fn const_u32(val: u32) -> Operand {
    Operand {
        kind: OperandKind::Constant(Constant::Scalar {
            bits: u128::from(val),
            width: IntWidth::W32,
        }),
        ty: U32,
    }
}

#[derive(Clone, Copy)]
struct TestFnSpec<'a> {
    crate_name: &'a str,
    crate_id: u64,
    local_hash: u64,
    sym: &'a str,
    debug_path: &'a str,
}

#[derive(Clone, Copy)]
struct TestCalleeRef<'a> {
    crate_id: u64,
    local_hash: u64,
    sym: &'a str,
}

fn make_add_const_obj(
    spec: TestFnSpec<'_>,
    addend: u32,
    inline: InlineHint,
    linkage: Linkage,
) -> Vec<u8> {
    let TestFnSpec {
        crate_name,
        crate_id,
        local_hash,
        sym,
        debug_path,
    } = spec;
    let mut interns = Interns::new();
    interns.intern_type(u32_desc());
    let path_id = interns.intern_str(debug_path);
    let body = Body::Function(FnBody {
        item: fn_item_id(crate_id, local_hash),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: U32,
            },
            Local {
                role: LocalRole::Argument,
                ty: U32,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: U32,
                    },
                    value: Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: copy_local(1),
                        right: const_u32(addend),
                    },
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![U32],
            result: U32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline,
            },
        },
    });
    let origins = make_origins(path_id, &body);
    let js_item = mires_object::item::JsItem::new_jir(
        JsName::new(sym.to_owned()),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        linkage,
        debug_path.to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
    );
    write_object(
        &[js_item],
        crate_name,
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

fn make_app_obj(math_sym: &str, util_sym: &str) -> Vec<u8> {
    let mut interns = Interns::new();
    interns.intern_type(u32_desc());
    let entry_path = interns.intern_str("crate_app::main::entry");
    let math_link = interns.intern_str(math_sym);
    let util_link = interns.intern_str(util_sym);

    let body = Body::Function(FnBody {
        item: fn_item_id(1, 1),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: U32,
            },
            Local {
                role: LocalRole::Argument,
                ty: U32,
            },
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            },
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            },
        ]),
        blocks: IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: fn_item_id(2, 1),
                        link_name: math_link,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![copy_local(1)],
                    destination: Place {
                        local: LocalId(2),
                        projection: Vec::new(),
                        ty: U32,
                    },
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: fn_item_id(3, 1),
                        link_name: util_link,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![copy_local(2)],
                    destination: Place {
                        local: LocalId(3),
                        projection: Vec::new(),
                        ty: U32,
                    },
                    target: Some(BlockId(2)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: copy_local(2),
                            right: copy_local(3),
                        },
                    },
                }],
                terminator: Terminator::Return,
            },
        ]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![U32],
            result: U32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    });
    let origins = make_origins(entry_path, &body);
    let js_item = mires_object::item::JsItem::new_jir(
        JsName::new("app_entry".to_owned()),
        ItemKind::Fn,
        BTreeSet::from([
            JsName::new(math_sym.to_owned()),
            JsName::new(util_sym.to_owned()),
        ]),
        Vec::new(),
        Linkage::exported(JsName::new("app_entry".to_owned())),
        "crate_app::main::entry".to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
    );
    write_object(
        &[js_item],
        "crate_app",
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

fn make_caller_obj(spec: TestFnSpec<'_>, callee: TestCalleeRef<'_>) -> Vec<u8> {
    let TestFnSpec {
        crate_name,
        crate_id,
        local_hash,
        sym,
        debug_path,
    } = spec;
    let TestCalleeRef {
        crate_id: callee_crate_id,
        local_hash: callee_local_hash,
        sym: callee_sym,
    } = callee;
    let mut interns = Interns::new();
    interns.intern_type(u32_desc());
    let entry_path = interns.intern_str(debug_path);
    let callee_link = interns.intern_str(callee_sym);

    let body = Body::Function(FnBody {
        item: fn_item_id(crate_id, local_hash),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: U32,
            },
            Local {
                role: LocalRole::Argument,
                ty: U32,
            },
        ]),
        blocks: IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: fn_item_id(callee_crate_id, callee_local_hash),
                        link_name: callee_link,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![copy_local(1)],
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: U32,
                    },
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![U32],
            result: U32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    });
    let origins = make_origins(entry_path, &body);
    let js_item = mires_object::item::JsItem::new_jir(
        JsName::new(sym.to_owned()),
        ItemKind::Fn,
        BTreeSet::from([JsName::new(callee_sym.to_owned())]),
        Vec::new(),
        Linkage::exported(JsName::new(sym.to_owned())),
        debug_path.to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
    );
    write_object(
        &[js_item],
        crate_name,
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

fn release_fast_opts(cache_dir: Option<PathBuf>) -> Opts {
    let mut raw = RawOpts::default();
    raw.apply_profile(Profile::ReleaseFast);
    raw.runtime = mires_object::opts::RuntimeMode::None;
    raw.cache_dir = cache_dir;
    let opts = raw.validate().expect("valid ReleaseFast opts");
    assert!(opts.use_thin_lto());
    opts
}

fn crate_coalesced_partition_only_opts(cache_dir: Option<PathBuf>) -> Opts {
    let raw = RawOpts {
        optimizer: mires_object::opts::OptimizerMode::On,
        thin_lto: mires_object::opts::ThinLtoMode::On,
        runtime: mires_object::opts::RuntimeMode::None,
        cache_dir,
        ..RawOpts::default()
    };
    let opts = raw.validate().expect("valid crate-coalesced ThinLTO opts");
    assert!(opts.use_thin_lto());
    opts
}

fn read_items_table(objs: &[&[u8]]) -> (BTreeMap<JsName, LinkItem>, Vec<JsName>) {
    let mut table = BTreeMap::new();
    let mut reachable = Vec::new();
    for bytes in objs {
        let read = read_object(bytes)
            .expect("read object")
            .expect("mires object");
        for item in read.items {
            reachable.push(item.name.clone());
            table.insert(item.name.clone(), item);
        }
    }
    (table, reachable)
}

#[test]
fn thin_lto_cold_vs_warm_bit_identical_lazy_decode_and_selective_invalidation() {
    let dir = temp_dir("e2e");
    let cache_dir = dir.join("cache");

    // 5-crate graph:
    // - `crate_app::app_entry` (exported) calls `crate_math::math_add$h2` (`InlineHint::Always`)
    //   and `crate_util::util_bump$h3` (`InlineHint::Never`).
    // - `crate_other::other_entry` (exported) calls `crate_leaf::leaf_bump$h5` (`InlineHint::Never`),
    //   completely independent of `crate_util`.
    let app_bytes = make_app_obj("math_add$h2", "util_bump$h3");
    let math_bytes = make_add_const_obj(
        TestFnSpec {
            crate_name: "crate_math",
            crate_id: 2,
            local_hash: 1,
            sym: "math_add$h2",
            debug_path: "crate_math::ops::add",
        },
        7,
        InlineHint::Always,
        Linkage::internal(),
    );
    let util_spec = TestFnSpec {
        crate_name: "crate_util",
        crate_id: 3,
        local_hash: 1,
        sym: "util_bump$h3",
        debug_path: "crate_util::misc::bump",
    };
    let util_v1_bytes = make_add_const_obj(util_spec, 11, InlineHint::Never, Linkage::internal());
    let util_v2_bytes = make_add_const_obj(util_spec, 42, InlineHint::Never, Linkage::internal());
    let leaf_bytes = make_add_const_obj(
        TestFnSpec {
            crate_name: "crate_leaf",
            crate_id: 5,
            local_hash: 1,
            sym: "leaf_bump$h5",
            debug_path: "crate_leaf::ops::bump",
        },
        99,
        InlineHint::Never,
        Linkage::internal(),
    );
    let other_bytes = make_caller_obj(
        TestFnSpec {
            crate_name: "crate_other",
            crate_id: 4,
            local_hash: 1,
            sym: "other_entry",
            debug_path: "crate_other::api::entry",
        },
        TestCalleeRef {
            crate_id: 5,
            local_hash: 1,
            sym: "leaf_bump$h5",
        },
    );

    let app_o = dir.join("app.o");
    let math_o = dir.join("math.o");
    let util_o = dir.join("util.o");
    let other_o = dir.join("other.o");
    let leaf_o = dir.join("leaf.o");
    fs::write(&app_o, &app_bytes).expect("write app.o");
    fs::write(&math_o, &math_bytes).expect("write math.o");
    fs::write(&util_o, &util_v1_bytes).expect("write util.o");
    fs::write(&other_o, &other_bytes).expect("write other.o");
    fs::write(&leaf_o, &leaf_bytes).expect("write leaf.o");

    let link_to = |out_name: &str, cdir: Option<PathBuf>| -> String {
        let out_js = dir.join(out_name);
        let manifest = Manifest {
            version: MANIFEST_VERSION,
            crate_name: "crate_app".to_owned(),
            objects: vec![
                app_o.clone(),
                math_o.clone(),
                util_o.clone(),
                other_o.clone(),
                leaf_o.clone(),
            ],
            sources: Vec::new(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_js.clone()),
            rlibs: Vec::new(),
            opts: release_fast_opts(cdir),
        };
        assert_eq!(crate::link::run(&manifest), 0);
        fs::read_to_string(&out_js).expect("read linked js")
    };

    // 1. Cold build vs uncached build vs warm build must be 100% bit-identical.
    let uncached_js = link_to("uncached.js", None);
    let cold_js = link_to("cold.js", Some(cache_dir.clone()));
    let warm_js = link_to("warm.js", Some(cache_dir.clone()));
    assert_eq!(
        uncached_js, cold_js,
        "uncached ThinLTO != cold cached ThinLTO"
    );
    assert_eq!(cold_js, warm_js, "cold ThinLTO != warm cached ThinLTO");
    // Verify cross-crate inlining of `math_add$h2` fired (inlined `+ 7` into `app_entry`).
    assert!(
        !cold_js.contains("math_add$h2("),
        "expected math_add$h2 to be inlined into app_entry:\n{cold_js}"
    );
    assert!(
        cold_js.contains("util_bump$h3("),
        "expected InlineHint::Never util_bump$h3 to remain a direct call:\n{cold_js}"
    );

    // 2. On warm hit via `lane::run`, ALL untouched internal partitions stay UNDECODED!
    let dcx = Sink::new();
    let (mut warm_table, warm_reach) = read_items_table(&[
        &app_bytes,
        &math_bytes,
        &util_v1_bytes,
        &other_bytes,
        &leaf_bytes,
    ]);
    let warm_opts = release_fast_opts(Some(cache_dir.clone()));
    let warm_run = crate::link::compile::run(&dcx, &mut warm_table, &warm_reach, &warm_opts);
    assert_eq!(dcx.errors(), 0);
    assert_eq!(warm_run.witnesses_failed(), 0);
    for sym in ["math_add$h2", "util_bump$h3", "leaf_bump$h5"] {
        assert!(
            warm_table[&JsName::new(sym.to_owned())]
                .jir
                .body()
                .is_none(),
            "warm HIT internal item `{sym}` must stay undecoded"
        );
    }

    // 3. Edit ONLY `crate_util` (11 -> 42):
    //    - `crate_util` misses and decodes;
    //    - `crate_leaf` (unrelated internal crate) stays a cache HIT and remains UNDECODED;
    //    - Final linked JS is 100% bit-identical to a fresh cold build of v2!
    let dcx2 = Sink::new();
    let (mut edit_table, edit_reach) = read_items_table(&[
        &app_bytes,
        &math_bytes,
        &util_v2_bytes,
        &other_bytes,
        &leaf_bytes,
    ]);
    let edit_run = crate::link::compile::run(&dcx2, &mut edit_table, &edit_reach, &warm_opts);
    assert_eq!(dcx2.errors(), 0);
    assert_eq!(edit_run.witnesses_failed(), 0);
    assert!(
        edit_table[&JsName::new("util_bump$h3".to_owned())]
            .jir
            .body()
            .is_some(),
        "edited crate_util must miss and decode"
    );
    assert!(
        edit_table[&JsName::new("leaf_bump$h5".to_owned())]
            .jir
            .body()
            .is_none(),
        "unrelated crate_leaf must stay a cache HIT and remain undecoded"
    );

    fs::write(&util_o, &util_v2_bytes).expect("write util v2");
    let warm_v2_js = link_to("warm_v2.js", Some(cache_dir));
    let fresh_v2_cache = dir.join("fresh_v2_cache");
    let cold_v2_js = link_to("cold_v2.js", Some(fresh_v2_cache));
    assert_eq!(
        warm_v2_js, cold_v2_js,
        "warm incremental v2 JS must be bit-identical to cold v2 JS"
    );
    assert_ne!(
        warm_v2_js, cold_js,
        "edited util constant must update output JS"
    );

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

#[test]
fn thin_lto_es2018_bigint_hoisting_cold_equals_warm() {
    let dir = temp_dir("es2018_bigint");
    let cache_dir = dir.join("cache");

    let u128_ty = TypeId(1);
    let u128_desc = TypeDescriptor {
        id: u128_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W128,
        },
        layout: LayoutFacts::sized(16, NonZeroU64::new(16).expect("non-zero")),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W128,
            }),
            ..JsFacts::plain(u128_ty)
        },
    };
    let mut interns = Interns::new();
    interns.intern_type(u128_desc);
    let path_id = interns.intern_str("crate_big::math::add_big");
    let body = Body::Function(FnBody {
        item: fn_item_id(10, 1),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: u128_ty,
            },
            Local {
                role: LocalRole::Argument,
                ty: u128_ty,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: u128_ty,
                    },
                    value: Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: u128_ty,
                            }),
                            ty: u128_ty,
                        },
                        right: Operand {
                            kind: OperandKind::Constant(Constant::Scalar {
                                bits: 1_000_000_000_000_000_000_000_007u128,
                                width: IntWidth::W128,
                            }),
                            ty: u128_ty,
                        },
                    },
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![u128_ty],
            result: u128_ty,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::Never,
            },
        },
    });
    let origins = make_origins(path_id, &body);
    let js_item = mires_object::item::JsItem::new_jir(
        JsName::new("big_entry".to_owned()),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::exported(JsName::new("big_entry".to_owned())),
        "crate_big::math::add_big".to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
    );
    let big_bytes = write_object(
        &[js_item],
        "crate_big",
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    );
    let sib_spec = TestFnSpec {
        crate_name: "crate_sib",
        crate_id: 11,
        local_hash: 1,
        sym: "sib_entry",
        debug_path: "crate_sib::api::bump",
    };
    let sibling_v1 = make_add_const_obj(
        sib_spec,
        3,
        InlineHint::Never,
        Linkage::exported(JsName::new("sib_entry".to_owned())),
    );
    let sibling_v2 = make_add_const_obj(
        sib_spec,
        9,
        InlineHint::Never,
        Linkage::exported(JsName::new("sib_entry".to_owned())),
    );

    let big_o = dir.join("big.o");
    let sib_o = dir.join("sib.o");
    fs::write(&big_o, &big_bytes).expect("write big.o");
    fs::write(&sib_o, &sibling_v1).expect("write sib.o");

    let link_to =
        |out_name: &str, cdir: Option<PathBuf>, target: crate::opts::EcmaTarget| -> String {
            let out_js = dir.join(out_name);
            let opts = release_fast_opts(cdir).with_ecma_target(target);
            let manifest = Manifest {
                version: MANIFEST_VERSION,
                crate_name: "crate_big".to_owned(),
                objects: vec![big_o.clone(), sib_o.clone()],
                sources: Vec::new(),
                crate_type: "cdylib".to_owned(),
                output: Some(out_js.clone()),
                rlibs: Vec::new(),
                opts,
            };
            assert_eq!(crate::link::run(&manifest), 0);
            fs::read_to_string(&out_js).expect("read linked js")
        };

    // Default `release-fast` targets ES2020 and emits native BigInt literals directly.
    let default_es2020_js = link_to("default_es2020.js", None, crate::opts::EcmaTarget::Es2020);
    assert!(
        default_es2020_js.contains("1000000000000000000000007n"),
        "ES2020 output should emit native BigInt literal:\n{default_es2020_js}"
    );

    let uncached_js = link_to("uncached.js", None, crate::opts::EcmaTarget::Es2018);
    let cold_js = link_to(
        "cold.js",
        Some(cache_dir.clone()),
        crate::opts::EcmaTarget::Es2018,
    );
    let warm_js = link_to(
        "warm.js",
        Some(cache_dir.clone()),
        crate::opts::EcmaTarget::Es2018,
    );
    assert_eq!(uncached_js, cold_js, "ES2018 BigInt uncached != cold");
    assert_eq!(cold_js, warm_js, "ES2018 BigInt cold != warm");
    assert!(
        cold_js.contains("BigInt("),
        "expected ES2018 hoisted BigInt binding:\n{cold_js}"
    );
    assert!(
        !cold_js.contains("1000000000000000000000007n"),
        "ES2018 output must not contain raw BigInt literal:\n{cold_js}"
    );

    // Edit sibling crate so `crate_big` is a cache HIT while `crate_sib` is a cache MISS;
    // `crate_big`'s hoisted ES2018 BigInt constants must still splice cleanly!
    fs::write(&sib_o, &sibling_v2).expect("write sib v2");
    let warm_v2_js = link_to(
        "warm_v2.js",
        Some(cache_dir),
        crate::opts::EcmaTarget::Es2018,
    );
    let cold_v2_js = link_to(
        "cold_v2.js",
        Some(dir.join("fresh_v2")),
        crate::opts::EcmaTarget::Es2018,
    );
    assert_eq!(
        warm_v2_js, cold_v2_js,
        "ES2018 BigInt warm HIT + sibling MISS != fresh cold v2"
    );

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end ThinLTO test covering NullNiche, SentinelNiche, IntTag, Newtype, and PodFlat across cold/warm/edit builds"
)]
fn thin_lto_enum_repr_and_pod_flat_end_to_end_cold_warm_and_unrelated_edit() {
    use mires_object::jir::semantic::{AggregateKind, Projection};
    use mires_object::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, NominalAbi, PinnedBoundary,
        StructMeta, VariantDescriptor, WireEnumRepr,
    };

    const U8: TypeId = TypeId(11);
    const OPT_U32: TypeId = TypeId(20);
    const OPT_OPT_U32: TypeId = TypeId(21);
    const TWO_ENUM: TypeId = TypeId(22);
    const NEWTYPE_U32: TypeId = TypeId(23);
    const POD_BYTES8: TypeId = TypeId(24);

    let dir = temp_dir("enum_pod_e2e");
    let cache_dir = dir.join("cache");

    // Build `crate_repr`:
    // - Exported `repr_entry(x: u32) -> u32` calls internal `repr_work$h1(x)`.
    // - `repr_work$h1(x: u32) -> u32` exercises `Newtype`, `NullNiche`, `SentinelNiche`,
    //   `IntTag`, and `PodFlat` in real JIR-S statements/terminators so specialization,
    //   `PodFlatPlan` lowering (`Uint8Array`), and Stage 3 `$sn` sentinel emission all run.
    let repr_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        interns.intern_type(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(U8)
            },
        });

        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_a = interns.intern_str("A");
        let s_b = interns.intern_str("B");
        let s_f0 = interns.intern_str("0");
        let s_wrap = interns.intern_str("Wrap");
        let s_b8 = interns.intern_str("Bytes8");

        let mk_opt = |id: TypeId, def_hash: u64, payload: TypeId| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 21,
                    local_hash: def_hash,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: payload,
                                offset: 4,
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
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(id)
            },
        };
        interns.intern_type(mk_opt(OPT_U32, 200, U32));
        interns.intern_type(mk_opt(OPT_OPT_U32, 201, OPT_U32));
        interns.intern_type(TypeDescriptor {
            id: TWO_ENUM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 21,
                    local_hash: 202,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_a,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: U32,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_b,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: U32,
                                offset: 4,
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
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(TWO_ENUM)
            },
        });

        let wrap_fields = IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: U32,
            offset: 0,
        }]);
        interns.intern_type(TypeDescriptor {
            id: NEWTYPE_U32,
            name: Some(s_wrap),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 21,
                    local_hash: 203,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: wrap_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(NEWTYPE_U32)
            },
        });

        let mut b8_fields = IndexVec::with_capacity(8);
        for i in 0..8u64 {
            let fname = interns.intern_str(&format!("b{i}"));
            b8_fields.push(FieldDescriptor {
                key: FieldKey::Name(fname),
                ty: U8,
                offset: i,
            });
        }
        interns.intern_type(TypeDescriptor {
            id: POD_BYTES8,
            name: Some(s_b8),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 21,
                    local_hash: 204,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_b8,
                    fields: b8_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(1).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(POD_BYTES8)
            },
        });

        // Helper `repr_work$h1(x: u32) -> u32`:
        // - Builds `Wrap(x)`, extracts `w.0`.
        // - Builds `opt = Some(w.0)` (NullNiche), reads payload.
        // - Builds `outer = None` or `Some(opt)` depending on `x` (SentinelNiche -> `$sn`),
        //   switches on `Discriminant(outer)` so `$sn` is live and retained!
        // - Builds `two = A(x)` (IntTag) and `pod = Bytes8 { 0..7 }` (PodFlat -> `Uint8Array`),
        //   reads `pod.b3` + `two.0`.
        let work_path = interns.intern_str("crate_repr::ops::repr_work");
        let work_body = Body::Function(FnBody {
            item: fn_item_id(21, 2),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                }, // 0
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                }, // 1: x
                Local {
                    role: LocalRole::Temporary,
                    ty: NEWTYPE_U32,
                }, // 2: wrap
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                }, // 3: unwrapped
                Local {
                    role: LocalRole::Temporary,
                    ty: OPT_U32,
                }, // 4: opt
                Local {
                    role: LocalRole::Temporary,
                    ty: OPT_OPT_U32,
                }, // 5: outer (SentinelNiche)
                Local {
                    role: LocalRole::Temporary,
                    ty: U8,
                }, // 6: discr
                Local {
                    role: LocalRole::Temporary,
                    ty: TWO_ENUM,
                }, // 7: two (IntTag)
                Local {
                    role: LocalRole::Temporary,
                    ty: POD_BYTES8,
                }, // 8: pod (PodFlat)
                Local {
                    role: LocalRole::Temporary,
                    ty: U8,
                }, // 9: byte
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                }, // 10: byte_u32
            ]),
            blocks: IndexVec::from(vec![
                // bb0: switch on x: 0 -> bb1 (outer = None -> $sn), otherwise -> bb2 (outer = Some(Some(x)))
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(2),
                                    projection: Vec::new(),
                                    ty: NEWTYPE_U32,
                                },
                                value: Rvalue::Aggregate {
                                    kind: AggregateKind::Adt {
                                        definition: DefinitionId {
                                            crate_id: 21,
                                            local_hash: 203,
                                        },
                                        variant: VariantIdx(0),
                                        active_field: None,
                                    },
                                    result: NEWTYPE_U32,
                                    operands: vec![copy_local(1)],
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(3),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Use(Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(2),
                                        projection: vec![Projection::Field {
                                            field: FieldIdx(0),
                                            ty: U32,
                                        }],
                                        ty: U32,
                                    }),
                                    ty: U32,
                                }),
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(4),
                                    projection: Vec::new(),
                                    ty: OPT_U32,
                                },
                                value: Rvalue::Aggregate {
                                    kind: AggregateKind::Adt {
                                        definition: DefinitionId {
                                            crate_id: 21,
                                            local_hash: 200,
                                        },
                                        variant: VariantIdx(1),
                                        active_field: None,
                                    },
                                    result: OPT_U32,
                                    operands: vec![copy_local(3)],
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Switch {
                        discriminant: copy_local(1),
                        targets: vec![(0, BlockId(1))],
                        otherwise: BlockId(2),
                    },
                },
                // bb1: outer = None ($sn)
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(5),
                                projection: Vec::new(),
                                ty: OPT_OPT_U32,
                            },
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Adt {
                                    definition: DefinitionId {
                                        crate_id: 21,
                                        local_hash: 201,
                                    },
                                    variant: VariantIdx(0),
                                    active_field: None,
                                },
                                result: OPT_OPT_U32,
                                operands: Vec::new(),
                            },
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(3)),
                },
                // bb2: outer = Some(opt)
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(5),
                                projection: Vec::new(),
                                ty: OPT_OPT_U32,
                            },
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Adt {
                                    definition: DefinitionId {
                                        crate_id: 21,
                                        local_hash: 201,
                                    },
                                    variant: VariantIdx(1),
                                    active_field: None,
                                },
                                result: OPT_OPT_U32,
                                operands: vec![Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(4),
                                        projection: Vec::new(),
                                        ty: OPT_U32,
                                    }),
                                    ty: OPT_U32,
                                }],
                            },
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(3)),
                },
                // bb3: pass `outer` to `#[inline(never)]` `disc_outer$h2` so `SentinelNiche` `$sn`
                // escapes PEA and genuinely lowers across the call boundary, then branch on it.
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(7),
                                    projection: Vec::new(),
                                    ty: TWO_ENUM,
                                },
                                value: Rvalue::Aggregate {
                                    kind: AggregateKind::Adt {
                                        definition: DefinitionId {
                                            crate_id: 21,
                                            local_hash: 202,
                                        },
                                        variant: VariantIdx(0),
                                        active_field: None,
                                    },
                                    result: TWO_ENUM,
                                    operands: vec![copy_local(1)],
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(8),
                                    projection: Vec::new(),
                                    ty: POD_BYTES8,
                                },
                                value: Rvalue::Aggregate {
                                    kind: AggregateKind::Adt {
                                        definition: DefinitionId {
                                            crate_id: 21,
                                            local_hash: 204,
                                        },
                                        variant: VariantIdx(0),
                                        active_field: None,
                                    },
                                    result: POD_BYTES8,
                                    operands: (0..8u128)
                                        .map(|i| Operand {
                                            kind: OperandKind::Constant(Constant::Scalar {
                                                bits: i + 1,
                                                width: IntWidth::W8,
                                            }),
                                            ty: U8,
                                        })
                                        .collect(),
                                },
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(9),
                                    projection: Vec::new(),
                                    ty: U8,
                                },
                                value: Rvalue::Use(Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(8),
                                        projection: vec![Projection::Field {
                                            field: FieldIdx(3),
                                            ty: U8,
                                        }],
                                        ty: U8,
                                    }),
                                    ty: U8,
                                }),
                            },
                        },
                        Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(10),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Cast {
                                    kind: mires_object::jir::semantic::CastKind::IntToInt,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(9),
                                            projection: Vec::new(),
                                            ty: U8,
                                        }),
                                        ty: U8,
                                    },
                                    result: U32,
                                },
                            },
                        },
                    ],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(21, 3),
                            link_name: interns.intern_str("disc_outer$h2"),
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(5),
                                projection: Vec::new(),
                                ty: OPT_OPT_U32,
                            }),
                            ty: OPT_OPT_U32,
                        }],
                        destination: Place {
                            local: LocalId(6),
                            projection: Vec::new(),
                            ty: U8,
                        },
                        target: Some(BlockId(6)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                // bb4: None branch -> return byte_u32
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(copy_local(10)),
                        },
                    }],
                    terminator: Terminator::Return,
                },
                // bb5: Some branch -> return two.0 + byte_u32
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(7),
                                        projection: vec![
                                            Projection::Downcast {
                                                variant: VariantIdx(0),
                                            },
                                            Projection::Field {
                                                field: FieldIdx(0),
                                                ty: U32,
                                            },
                                        ],
                                        ty: U32,
                                    }),
                                    ty: U32,
                                },
                                right: copy_local(10),
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                },
                // bb6: switch on discriminant returned by `disc_outer$h2`
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Switch {
                        discriminant: Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(6),
                                projection: Vec::new(),
                                ty: U8,
                            }),
                            ty: U8,
                        },
                        targets: vec![(0, BlockId(4))],
                        otherwise: BlockId(5),
                    },
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let work_origins = make_origins(work_path, &work_body);

        let entry_path = interns.intern_str("crate_repr::ops::repr_entry");
        let work_link = interns.intern_str("repr_work$h1");
        let entry_body = Body::Function(FnBody {
            item: fn_item_id(21, 1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(21, 2),
                            link_name: work_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![copy_local(1)],
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let entry_origins = make_origins(entry_path, &entry_body);

        let disc_path = interns.intern_str("crate_repr::ops::disc_outer");
        let disc_body = Body::Function(FnBody {
            item: fn_item_id(21, 3),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U8,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: OPT_OPT_U32,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U8,
                        },
                        value: Rvalue::Discriminant(Place {
                            local: LocalId(1),
                            projection: Vec::new(),
                            ty: OPT_OPT_U32,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![OPT_OPT_U32],
                result: U8,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let disc_origins = make_origins(disc_path, &disc_body);

        let disc_item = mires_object::item::JsItem::new_jir(
            JsName::new("disc_outer$h2".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_repr::ops::disc_outer".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: disc_body,
                origins: disc_origins,
            }),
        );
        let work_item = mires_object::item::JsItem::new_jir(
            JsName::new("repr_work$h1".to_owned()),
            ItemKind::Fn,
            BTreeSet::from([JsName::new("disc_outer$h2".to_owned())]),
            Vec::new(),
            Linkage::internal(),
            "crate_repr::ops::repr_work".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: work_body,
                origins: work_origins,
            }),
        );
        let entry_item = mires_object::item::JsItem::new_jir(
            JsName::new("repr_entry".to_owned()),
            ItemKind::Fn,
            BTreeSet::from([JsName::new("repr_work$h1".to_owned())]),
            Vec::new(),
            Linkage::exported(JsName::new("repr_entry".to_owned())),
            "crate_repr::ops::repr_entry".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: entry_body,
                origins: entry_origins,
            }),
        );
        write_object(
            &[entry_item, work_item, disc_item],
            "crate_repr",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let other_spec = TestFnSpec {
        crate_name: "crate_other",
        crate_id: 22,
        local_hash: 1,
        sym: "other_entry",
        debug_path: "crate_other::api::bump",
    };
    let other_v1 = make_add_const_obj(
        other_spec,
        3,
        InlineHint::Never,
        Linkage::exported(JsName::new("other_entry".to_owned())),
    );
    let other_v2 = make_add_const_obj(
        other_spec,
        17,
        InlineHint::Never,
        Linkage::exported(JsName::new("other_entry".to_owned())),
    );

    let repr_o = dir.join("repr.o");
    let other_o = dir.join("other.o");
    fs::write(&repr_o, &repr_bytes).expect("write repr.o");
    fs::write(&other_o, &other_v1).expect("write other.o");

    let link_to = |out_name: &str, cdir: Option<PathBuf>| -> String {
        let out_js = dir.join(out_name);
        let manifest = Manifest {
            version: MANIFEST_VERSION,
            crate_name: "crate_repr".to_owned(),
            objects: vec![repr_o.clone(), other_o.clone()],
            sources: Vec::new(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_js.clone()),
            rlibs: Vec::new(),
            opts: release_fast_opts(cdir),
        };
        assert_eq!(crate::link::run(&manifest), 0);
        fs::read_to_string(&out_js).expect("read linked js")
    };

    let uncached_js = link_to("uncached.js", None);
    let cold_js = link_to("cold.js", Some(cache_dir.clone()));
    let warm_js = link_to("warm.js", Some(cache_dir.clone()));
    assert_eq!(uncached_js, cold_js, "enum/pod uncached != cold");
    assert_eq!(cold_js, warm_js, "enum/pod cold != warm");
    assert!(
        cold_js.contains("$sn"),
        "expected SentinelNiche `$sn` sentinel in emitted JS:\n{cold_js}"
    );

    // Verify via `lane::run` that warm build hits BOTH `repr/` and `parts/` caches with ZERO decoding.
    let dcx_warm = Sink::new();
    let (mut warm_table, warm_reach) = read_items_table(&[&repr_bytes, &other_v1]);
    let warm_run = crate::link::compile::run(
        &dcx_warm,
        &mut warm_table,
        &warm_reach,
        &release_fast_opts(Some(cache_dir.clone())),
    );
    assert_eq!(dcx_warm.errors(), 0);
    assert_eq!(warm_run.witnesses_failed(), 0);
    assert_eq!(warm_run.declined_count(), 0);
    assert!(
        warm_table.contains_key("$sn"),
        "Stage 3 splice must install `$sn` sentinel item even on 100%-warm hit"
    );
    assert!(
        warm_table["repr_work$h1"].jir.body().is_none(),
        "warm ThinLTO hit must keep internal item `repr_work$h1` undecoded (both repr/ and parts/ cached)"
    );

    // Edit unrelated `crate_other` -> v2: `crate_repr` MUST stay undecoded (repr/ + parts/ hit!)
    // and final JS MUST match fresh cold v2 bit-for-bit!
    fs::write(&other_o, &other_v2).expect("write other v2");
    let dcx_v2 = Sink::new();
    let (mut v2_table, v2_reach) = read_items_table(&[&repr_bytes, &other_v2]);
    let v2_run = crate::link::compile::run(
        &dcx_v2,
        &mut v2_table,
        &v2_reach,
        &release_fast_opts(Some(cache_dir.clone())),
    );
    assert_eq!(dcx_v2.errors(), 0);
    assert_eq!(v2_run.witnesses_failed(), 0);
    assert_eq!(v2_run.declined_count(), 0);
    assert!(
        v2_table["repr_work$h1"].jir.body().is_none(),
        "unrelated edit must hit both repr/ and parts/ caches for untouched internal `repr_work$h1`"
    );
    assert!(
        v2_table.contains_key("$sn"),
        "Stage 3 splice must retain `$sn` sentinel item when `crate_repr` is a cache HIT"
    );
    assert!(
        v2_table["other_entry"].jir.body().is_some(),
        "edited crate_other must be decoded and re-lowered"
    );

    let warm_v2_js = link_to("warm_v2.js", Some(cache_dir));
    let cold_v2_js = link_to("cold_v2.js", Some(dir.join("fresh_v2")));
    assert_eq!(
        warm_v2_js, cold_v2_js,
        "enum/pod warm HIT + unrelated sibling MISS != fresh cold v2"
    );

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds a two-crate JIR-S fixture to test end-to-end Stage 1 precise fat_str and warm caching"
)]
fn thin_lto_stage1_precise_fat_str_end_to_end() {
    use mires_object::jir::semantic::{CastKind, RawPointerKind};
    use mires_object::jir::types::PointerForm;

    const U8: TypeId = TypeId(11);
    const USIZE: TypeId = TypeId(12);
    const PTR_U8: TypeId = TypeId(13);

    let dir = temp_dir("precise_fat_str");
    let cache_dir = dir.join("cache");

    // Non-std internal function `byte_ptr_addr$h1` with syntactic `HAS_STR_PROV_SINK`
    // (`&raw const local_u8 as usize`) that never observes `&str` provenance, called by
    // exported root `user_entry`.
    let sink_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
                }),
                ..JsFacts::plain(U8)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: USIZE,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(USIZE)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: PTR_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(PTR_U8)
            },
        });
        let path = interns.intern_str("crate_user::ops::byte_ptr_addr");
        let body = Body::Function(FnBody {
            item: fn_item_id(31, 1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: USIZE,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U8,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: PTR_U8,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: U8,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: 5,
                                    width: IntWidth::W8,
                                }),
                                ty: U8,
                            }),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: PTR_U8,
                            },
                            value: Rvalue::RawPointer {
                                kind: RawPointerKind::Const,
                                place: Place {
                                    local: LocalId(1),
                                    projection: Vec::new(),
                                    ty: U8,
                                },
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: USIZE,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                value: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(2),
                                        projection: Vec::new(),
                                        ty: PTR_U8,
                                    }),
                                    ty: PTR_U8,
                                },
                                result: USIZE,
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: USIZE,
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let origins = make_origins(path, &body);
        let item = mires_object::item::JsItem::new_jir(
            JsName::new("byte_ptr_addr$h1".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_user::ops::byte_ptr_addr".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[item],
            "crate_user",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };
    let entry_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: USIZE,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(USIZE)
            },
        });
        let path = interns.intern_str("crate_entry::api::user_entry");
        let sink_link = interns.intern_str("byte_ptr_addr$h1");
        let body = Body::Function(FnBody {
            item: fn_item_id(32, 1),
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: USIZE,
            }]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(31, 1),
                            link_name: sink_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: Vec::new(),
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: USIZE,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: USIZE,
                abi: AbiSignature::default(),
            },
        });
        let origins = make_origins(path, &body);
        let sym = JsName::new("user_entry".to_owned());
        let item = mires_object::item::JsItem::new_jir(
            sym.clone(),
            ItemKind::Fn,
            BTreeSet::from([JsName::new("byte_ptr_addr$h1".to_owned())]),
            Vec::new(),
            Linkage::exported(sym),
            "crate_entry::api::user_entry".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[item],
            "crate_entry",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let opts = release_fast_opts(Some(cache_dir));

    let dcx_cold = Sink::new();
    let (mut cold_table, reach) = read_items_table(&[&entry_bytes, &sink_bytes]);
    let cold_run = crate::link::compile::run(&dcx_cold, &mut cold_table, &reach, &opts);
    assert_eq!(dcx_cold.errors(), 0);
    assert_eq!(cold_run.witnesses_failed(), 0);
    assert!(
        !cold_run.fat_str(),
        "ThinLTO Stage 1 must prove fat_str=false on non-&str syntactic sink"
    );

    let dcx_warm = Sink::new();
    let (mut warm_table, warm_reach) = read_items_table(&[&entry_bytes, &sink_bytes]);
    let warm_run = crate::link::compile::run(&dcx_warm, &mut warm_table, &warm_reach, &opts);
    assert_eq!(dcx_warm.errors(), 0);
    assert!(!warm_run.fat_str());
    assert!(
        warm_table["byte_ptr_addr$h1"].jir.body().is_none(),
        "warm ThinLTO build must hit strprov hint, repr/, and parts/ without decoding internal sink"
    );

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

const ABI_BOOL: TypeId = TypeId(40);
const ABI_PAIR: TypeId = TypeId(41);
const ABI_RES: TypeId = TypeId(42);
const ABI_RES_DEF: DefinitionId = DefinitionId {
    crate_id: 41,
    local_hash: 900,
};

fn make_abi_test_interns() -> Interns {
    use mires_object::jir::types::{
        AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, NominalAbi,
        PinnedBoundary, VariantDescriptor, WireEnumRepr,
    };
    let mut interns = Interns::new();
    interns.intern_type(u32_desc());
    interns.intern_type(TypeDescriptor {
        id: ABI_BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, NonZeroU64::new(1).expect("non-zero")),
        js: JsFacts::plain(ABI_BOOL),
    });
    interns.intern_type(TypeDescriptor {
        id: ABI_PAIR,
        name: None,
        kind: TypeKind::Tuple(vec![U32, U32]),
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: U32,
                    offset: 4,
                },
            ])),
            ..JsFacts::plain(ABI_PAIR)
        },
    });
    let ok_name = interns.intern_str("Ok");
    let err_name = interns.intern_str("Err");
    let f0_name = interns.intern_str("0");
    interns.intern_type(TypeDescriptor {
        id: ABI_RES,
        name: None,
        kind: TypeKind::Adt {
            def: ABI_RES_DEF,
            args: vec![U32, U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: ok_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: U32,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: err_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: U32,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero"))
            .with_drop(DropKind::Structural),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(ABI_RES)
        },
    });
    interns
}

fn make_pair_swap_fn_body(item: ItemId, addend: u32) -> Body {
    use mires_object::jir::semantic::{AggregateKind, Projection};
    let field = |local: u32, idx: u32| Operand {
        kind: OperandKind::Copy(Place {
            local: LocalId(local),
            projection: vec![Projection::Field {
                field: FieldIdx(idx),
                ty: U32,
            }],
            ty: U32,
        }),
        ty: U32,
    };
    Body::Function(FnBody {
        item,
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: ABI_PAIR,
            },
            Local {
                role: LocalRole::Argument,
                ty: ABI_PAIR,
            },
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            },
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: field(1, 1),
                            right: const_u32(addend),
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(3),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: field(1, 0),
                            right: const_u32(1),
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: ABI_PAIR,
                        },
                        value: Rvalue::Aggregate {
                            kind: AggregateKind::Tuple,
                            result: ABI_PAIR,
                            operands: vec![copy_local(2), copy_local(3)],
                        },
                    },
                },
            ],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![ABI_PAIR],
            result: ABI_PAIR,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::Never,
            },
        },
    })
}

fn make_sentinel_try_fn_body(item: ItemId) -> Body {
    use mires_object::jir::semantic::AggregateKind;
    Body::Function(FnBody {
        item,
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: ABI_RES,
            },
            Local {
                role: LocalRole::Argument,
                ty: U32,
            },
            Local {
                role: LocalRole::Temporary,
                ty: ABI_BOOL,
            },
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            },
        ]),
        blocks: IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: ABI_BOOL,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Lt,
                            left: copy_local(1),
                            right: const_u32(100),
                        },
                    },
                }],
                terminator: Terminator::Switch {
                    discriminant: Operand {
                        kind: OperandKind::Copy(Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: ABI_BOOL,
                        }),
                        ty: ABI_BOOL,
                    },
                    targets: vec![(0, BlockId(2))],
                    otherwise: BlockId(1),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(1),
                                right: const_u32(5),
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: ABI_RES,
                            },
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Adt {
                                    definition: ABI_RES_DEF,
                                    variant: VariantIdx(0),
                                    active_field: None,
                                },
                                result: ABI_RES,
                                operands: vec![copy_local(3)],
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: ABI_RES,
                        },
                        value: Rvalue::Aggregate {
                            kind: AggregateKind::Adt {
                                definition: ABI_RES_DEF,
                                variant: VariantIdx(1),
                                active_field: None,
                            },
                            result: ABI_RES,
                            operands: vec![copy_local(1)],
                        },
                    },
                }],
                terminator: Terminator::Return,
            },
        ]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![U32],
            result: ABI_RES,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::Never,
            },
        },
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "builds a multi-function JIR fixture for partition-local ABI flat end-to-end testing"
)]
fn make_abi_crate_a_obj() -> Vec<u8> {
    use mires_object::jir::semantic::{AggregateKind, Projection};
    let mut interns = make_abi_test_interns();
    let local_path = interns.intern_str("crate_abi_a::ops::local_pair_swap");
    let shared_path = interns.intern_str("crate_abi_a::ops::shared_pair_swap");
    let try_path = interns.intern_str("crate_abi_a::ops::local_try");
    let entry_path = interns.intern_str("crate_abi_a::ops::entry_a");
    let local_link = interns.intern_str("local_pair_swap$h1");
    let shared_link = interns.intern_str("shared_pair_swap$h1");
    let try_link = interns.intern_str("local_try$h1");

    let local_id = fn_item_id(41, 1);
    let shared_id = fn_item_id(41, 2);
    let try_id = fn_item_id(41, 3);
    let entry_id = fn_item_id(41, 4);

    let local_body = make_pair_swap_fn_body(local_id, 2);
    let shared_body = make_pair_swap_fn_body(shared_id, 3);
    let try_body = make_sentinel_try_fn_body(try_id);

    // `entry_a(n: u32, a: u32, b: u32) -> u32`: loops `i = 0..n` calling `local_pair_swap$h1`,
    // `shared_pair_swap$h1`, and `local_try$h1` and reading their fields so all three are hot
    // and pass `LocalAbiScreener`.
    let field = |local: u32, idx: u32| Operand {
        kind: OperandKind::Copy(Place {
            local: LocalId(local),
            projection: vec![Projection::Field {
                field: FieldIdx(idx),
                ty: U32,
            }],
            ty: U32,
        }),
        ty: U32,
    };
    let variant_field = |local: u32, variant: u32| Operand {
        kind: OperandKind::Copy(Place {
            local: LocalId(local),
            projection: vec![
                Projection::Downcast {
                    variant: VariantIdx(variant),
                },
                Projection::Field {
                    field: FieldIdx(0),
                    ty: U32,
                },
            ],
            ty: U32,
        }),
        ty: U32,
    };
    let entry_body = Body::Function(FnBody {
        item: entry_id,
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: U32,
            }, // 0: return
            Local {
                role: LocalRole::Argument,
                ty: U32,
            }, // 1: n
            Local {
                role: LocalRole::Argument,
                ty: U32,
            }, // 2: a
            Local {
                role: LocalRole::Argument,
                ty: U32,
            }, // 3: b
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            }, // 4: i
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            }, // 5: acc
            Local {
                role: LocalRole::Temporary,
                ty: ABI_BOOL,
            }, // 6: cond
            Local {
                role: LocalRole::Temporary,
                ty: ABI_PAIR,
            }, // 7: pair_in
            Local {
                role: LocalRole::Temporary,
                ty: ABI_PAIR,
            }, // 8: pair_local
            Local {
                role: LocalRole::Temporary,
                ty: ABI_PAIR,
            }, // 9: pair_shared
            Local {
                role: LocalRole::Temporary,
                ty: ABI_RES,
            }, // 10: res
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            }, // 11: discr
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            }, // 12: val
        ]),
        blocks: IndexVec::from(vec![
            // bb0: i = 0; acc = 0; goto bb1
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(4),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(const_u32(0)),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(5),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(const_u32(0)),
                        },
                    },
                ],
                terminator: Terminator::Goto(BlockId(1)),
            },
            // bb1: cond = i < n; switch cond -> bb2 / bb8
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(6),
                            projection: Vec::new(),
                            ty: ABI_BOOL,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Lt,
                            left: copy_local(4),
                            right: copy_local(1),
                        },
                    },
                }],
                terminator: Terminator::Switch {
                    discriminant: Operand {
                        kind: OperandKind::Copy(Place {
                            local: LocalId(6),
                            projection: Vec::new(),
                            ty: ABI_BOOL,
                        }),
                        ty: ABI_BOOL,
                    },
                    targets: vec![(0, BlockId(8))],
                    otherwise: BlockId(2),
                },
            },
            // bb2: pair_in = (a, b); pair_local = local_pair_swap(pair_in) -> bb3
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(7),
                            projection: Vec::new(),
                            ty: ABI_PAIR,
                        },
                        value: Rvalue::Aggregate {
                            kind: AggregateKind::Tuple,
                            result: ABI_PAIR,
                            operands: vec![copy_local(2), copy_local(3)],
                        },
                    },
                }],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: local_id,
                        link_name: local_link,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![Operand {
                        kind: OperandKind::Move(Place {
                            local: LocalId(7),
                            projection: Vec::new(),
                            ty: ABI_PAIR,
                        }),
                        ty: ABI_PAIR,
                    }],
                    destination: Place {
                        local: LocalId(8),
                        projection: Vec::new(),
                        ty: ABI_PAIR,
                    },
                    target: Some(BlockId(3)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            // bb3: pair_shared = shared_pair_swap(pair_local) -> bb4
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: shared_id,
                        link_name: shared_link,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![Operand {
                        kind: OperandKind::Move(Place {
                            local: LocalId(8),
                            projection: Vec::new(),
                            ty: ABI_PAIR,
                        }),
                        ty: ABI_PAIR,
                    }],
                    destination: Place {
                        local: LocalId(9),
                        projection: Vec::new(),
                        ty: ABI_PAIR,
                    },
                    target: Some(BlockId(4)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            // bb4: a = pair_shared.0; b = pair_shared.1; res = local_try(a) -> bb5
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(field(9, 0)),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(field(9, 1)),
                        },
                    },
                ],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: try_id,
                        link_name: try_link,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![copy_local(2)],
                    destination: Place {
                        local: LocalId(10),
                        projection: Vec::new(),
                        ty: ABI_RES,
                    },
                    target: Some(BlockId(5)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            // bb5: discr = discriminant(res); switch discr -> 0: bb6, otherwise: bb7
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(11),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Discriminant(Place {
                            local: LocalId(10),
                            projection: Vec::new(),
                            ty: ABI_RES,
                        }),
                    },
                }],
                terminator: Terminator::Switch {
                    discriminant: copy_local(11),
                    targets: vec![(0, BlockId(6))],
                    otherwise: BlockId(7),
                },
            },
            // bb6: Ok(v): acc += v + b; i += 1; goto bb1
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(12),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: variant_field(10, 0),
                                right: copy_local(3),
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(5),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(5),
                                right: copy_local(12),
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(4),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(4),
                                right: const_u32(1),
                            },
                        },
                    },
                ],
                terminator: Terminator::Goto(BlockId(1)),
            },
            // bb7: Err(e): acc += e; i += 1; goto bb1
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(5),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(5),
                                right: variant_field(10, 1),
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(4),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(4),
                                right: const_u32(1),
                            },
                        },
                    },
                ],
                terminator: Terminator::Goto(BlockId(1)),
            },
            // bb8: return acc
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(copy_local(5)),
                    },
                }],
                terminator: Terminator::Return,
            },
        ]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![U32, U32, U32],
            result: U32,
            abi: AbiSignature {
                parameters: 3,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    });

    let local_origins = make_origins(local_path, &local_body);
    let shared_origins = make_origins(shared_path, &shared_body);
    let try_origins = make_origins(try_path, &try_body);
    let entry_origins = make_origins(entry_path, &entry_body);

    let local_item = mires_object::item::JsItem::new_jir(
        JsName::new("local_pair_swap$h1".to_owned()),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::internal(),
        "crate_abi_a::ops::local_pair_swap".to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem {
            body: local_body,
            origins: local_origins,
        }),
    );
    let shared_item = mires_object::item::JsItem::new_jir(
        JsName::new("shared_pair_swap$h1".to_owned()),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::internal(),
        "crate_abi_a::ops::shared_pair_swap".to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem {
            body: shared_body,
            origins: shared_origins,
        }),
    );
    let try_item = mires_object::item::JsItem::new_jir(
        JsName::new("local_try$h1".to_owned()),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::internal(),
        "crate_abi_a::ops::local_try".to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem {
            body: try_body,
            origins: try_origins,
        }),
    );
    let entry_sym = JsName::new("entry_a".to_owned());
    let entry_item = mires_object::item::JsItem::new_jir(
        entry_sym.clone(),
        ItemKind::Fn,
        BTreeSet::from([
            JsName::new("local_pair_swap$h1".to_owned()),
            JsName::new("shared_pair_swap$h1".to_owned()),
            JsName::new("local_try$h1".to_owned()),
        ]),
        Vec::new(),
        Linkage::exported(entry_sym),
        "crate_abi_a::ops::entry_a".to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem {
            body: entry_body,
            origins: entry_origins,
        }),
    );

    write_object(
        &[local_item, shared_item, try_item, entry_item],
        "crate_abi_a",
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

fn make_abi_crate_b_obj(extra_addend: u32) -> Vec<u8> {
    use mires_object::jir::semantic::{AggregateKind, Projection};
    let mut interns = make_abi_test_interns();
    let path = interns.intern_str("crate_abi_b::api::caller_b");
    let shared_link = interns.intern_str("shared_pair_swap$h1");
    let shared_id = fn_item_id(41, 2);

    let field = |local: u32, idx: u32| Operand {
        kind: OperandKind::Copy(Place {
            local: LocalId(local),
            projection: vec![Projection::Field {
                field: FieldIdx(idx),
                ty: U32,
            }],
            ty: U32,
        }),
        ty: U32,
    };
    let body = Body::Function(FnBody {
        item: fn_item_id(42, 1),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: U32,
            },
            Local {
                role: LocalRole::Argument,
                ty: U32,
            },
            Local {
                role: LocalRole::Argument,
                ty: U32,
            },
            Local {
                role: LocalRole::Temporary,
                ty: ABI_PAIR,
            },
            Local {
                role: LocalRole::Temporary,
                ty: ABI_PAIR,
            },
            Local {
                role: LocalRole::Temporary,
                ty: U32,
            },
        ]),
        blocks: IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(3),
                            projection: Vec::new(),
                            ty: ABI_PAIR,
                        },
                        value: Rvalue::Aggregate {
                            kind: AggregateKind::Tuple,
                            result: ABI_PAIR,
                            operands: vec![copy_local(1), copy_local(2)],
                        },
                    },
                }],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: shared_id,
                        link_name: shared_link,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![Operand {
                        kind: OperandKind::Move(Place {
                            local: LocalId(3),
                            projection: Vec::new(),
                            ty: ABI_PAIR,
                        }),
                        ty: ABI_PAIR,
                    }],
                    destination: Place {
                        local: LocalId(4),
                        projection: Vec::new(),
                        ty: ABI_PAIR,
                    },
                    target: Some(BlockId(1)),
                    unwind: Unwind::Unreachable,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(5),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: field(4, 0),
                                right: field(4, 1),
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(5),
                                right: const_u32(extra_addend),
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            },
        ]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![U32, U32],
            result: U32,
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    });
    let origins = make_origins(path, &body);
    let sym = JsName::new("caller_b".to_owned());
    let item = mires_object::item::JsItem::new_jir(
        sym.clone(),
        ItemKind::Fn,
        BTreeSet::from([JsName::new("shared_pair_swap$h1".to_owned())]),
        Vec::new(),
        Linkage::exported(sym),
        "crate_abi_b::api::caller_b".to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
    );
    write_object(
        &[item],
        "crate_abi_b",
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

#[test]
fn thin_lto_partition_local_abi_flat_spills_sentinel_clones_and_warm_cache() {
    let dir = temp_dir("abi_flat");
    let cache_dir = dir.join("cache");
    let crate_a_bytes = make_abi_crate_a_obj();
    let crate_b_v1_bytes = make_abi_crate_b_obj(10);
    let crate_b_v2_bytes = make_abi_crate_b_obj(77);
    let opts = crate_coalesced_partition_only_opts(Some(cache_dir));

    // 1. Cold build.
    let dcx_cold = Sink::new();
    let (mut cold_table, cold_reach) = read_items_table(&[&crate_a_bytes, &crate_b_v1_bytes]);
    let cold_run = crate::link::compile::run(&dcx_cold, &mut cold_table, &cold_reach, &opts);
    assert_eq!(dcx_cold.errors(), 0);
    assert_eq!(cold_run.witnesses_failed(), 0);
    assert!(cold_run.added_items());

    // Local-only `local_pair_swap$h1` is flattened in-place (uses `$r1`, no `$n1` clone).
    assert!(
        !cold_table.contains_key("local_pair_swap$h1$n1"),
        "local-only callee should be flattened in-place without a clone"
    );
    assert!(
        cold_table["local_pair_swap$h1"].refs.contains("$r1"),
        "local-only pair callee should write spill register $r1: {}",
        cold_table["local_pair_swap$h1"].js
    );

    // Cross-partition `shared_pair_swap$h1` keeps its canonical body for `caller_b` AND
    // gets a partition-private flat clone `shared_pair_swap$h1$n1` called by `entry_a`.
    assert!(
        !cold_table["shared_pair_swap$h1"].refs.contains("$r1"),
        "shared callee canonical body must stay baseline for cross-partition callers: {}",
        cold_table["shared_pair_swap$h1"].js
    );
    assert!(
        cold_table.contains_key("shared_pair_swap$h1$n1"),
        "shared callee should get a partition-private flat clone for in-partition callers"
    );
    assert!(
        cold_table["shared_pair_swap$h1$n1"].refs.contains("$r1"),
        "shared callee flat clone should write spill register $r1: {}",
        cold_table["shared_pair_swap$h1$n1"].js
    );
    assert!(
        cold_table["entry_a"]
            .refs
            .contains("shared_pair_swap$h1$n1"),
        "in-partition caller should retarget to private flat clone"
    );
    assert!(
        cold_table["caller_b"].refs.contains("shared_pair_swap$h1")
            && !cold_table["caller_b"]
                .refs
                .contains("shared_pair_swap$h1$n1"),
        "cross-partition caller must call canonical baseline body"
    );

    // Local-only sentinel callee uses `$se`, and Stage 3 synthesized global `$r1` and `$se`.
    assert!(
        cold_table["local_try$h1"].refs.contains("$se"),
        "local sentinel callee should emit sentinel error token $se: {}",
        cold_table["local_try$h1"].js
    );
    assert!(
        cold_table.contains_key("$r1"),
        "Stage 3 must synthesize global spill register $r1"
    );
    assert!(
        cold_table.contains_key("$se"),
        "Stage 3 must synthesize global sentinel error token $se"
    );

    // 2. 100%-warm cache hit build: zero decoding, bit-identical JS, `$r1`/`$se`/`$n1` restored.
    let dcx_warm = Sink::new();
    let (mut warm_table, warm_reach) = read_items_table(&[&crate_a_bytes, &crate_b_v1_bytes]);
    let warm_run = crate::link::compile::run(&dcx_warm, &mut warm_table, &warm_reach, &opts);
    assert_eq!(dcx_warm.errors(), 0);
    assert_eq!(warm_run.witnesses_failed(), 0);
    assert!(warm_run.added_items());
    for name in ["local_pair_swap$h1", "shared_pair_swap$h1", "local_try$h1"] {
        assert!(
            warm_table[name].jir.body().is_none(),
            "100%-warm hit must not decode internal item `{name}`"
        );
    }
    assert_eq!(
        cold_table.keys().collect::<Vec<_>>(),
        warm_table.keys().collect::<Vec<_>>(),
        "warm build must restore exact same item set including $r1, $se, and private ABI clones"
    );
    for (name, cold_item) in &cold_table {
        assert_eq!(
            cold_item.js,
            warm_table[name].js,
            "cold vs warm JS must be bit-identical for `{}`",
            name.as_str()
        );
        assert_eq!(
            cold_item.refs,
            warm_table[name].refs,
            "cold vs warm refs must match for `{}`",
            name.as_str()
        );
    }

    // 3. Partial-warm build (edit `crate_b` only): `crate_a` hits cache and global `$r1`/`$se`
    //    plus private clone remain intact.
    let dcx_partial = Sink::new();
    let (mut partial_table, partial_reach) = read_items_table(&[&crate_a_bytes, &crate_b_v2_bytes]);
    let partial_run =
        crate::link::compile::run(&dcx_partial, &mut partial_table, &partial_reach, &opts);
    assert_eq!(dcx_partial.errors(), 0);
    assert_eq!(partial_run.witnesses_failed(), 0);
    assert!(
        partial_table["local_pair_swap$h1"].jir.body().is_none(),
        "editing crate_b must not invalidate crate_a's flat-ABI cached partition"
    );
    assert!(partial_table.contains_key("$r1"));
    assert!(partial_table.contains_key("$se"));
    assert!(partial_table.contains_key("shared_pair_swap$h1$n1"));
    assert_eq!(
        partial_table["entry_a"].js, cold_table["entry_a"].js,
        "cached crate_a entry must remain bit-identical across unrelated crate_b edit"
    );

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

const HOIST_USIZE: TypeId = TypeId(50);
const HOIST_ARR4: TypeId = TypeId(51);

fn make_hoist_lut_obj(
    crate_name: &str,
    crate_id: u64,
    sym: &str,
    debug_path: &str,
    lut1: [u32; 4],
    lut2: Option<[u32; 4]>,
    addend: u32,
) -> Vec<u8> {
    use mires_object::jir::semantic::{AggregateKind, Projection};
    let mut interns = Interns::new();
    interns.intern_type(u32_desc());
    interns.intern_type(TypeDescriptor {
        id: HOIST_USIZE,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(HOIST_USIZE)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: HOIST_ARR4,
        name: None,
        kind: TypeKind::Array {
            element: U32,
            length: 4,
        },
        layout: LayoutFacts::sized(16, NonZeroU64::new(4).expect("non-zero")),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(HOIST_ARR4)
        },
    });
    let path_id = interns.intern_str(debug_path);

    let mut locals = vec![
        Local {
            role: LocalRole::Return,
            ty: U32,
        }, // 0
        Local {
            role: LocalRole::Argument,
            ty: HOIST_USIZE,
        }, // 1: idx
        Local {
            role: LocalRole::Temporary,
            ty: HOIST_ARR4,
        }, // 2: arr1
        Local {
            role: LocalRole::Temporary,
            ty: U32,
        }, // 3: v1
    ];
    let mut stmts = vec![
        Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: LocalId(2),
                    projection: Vec::new(),
                    ty: HOIST_ARR4,
                },
                value: Rvalue::Aggregate {
                    kind: AggregateKind::Array(U32),
                    result: HOIST_ARR4,
                    operands: lut1.into_iter().map(const_u32).collect(),
                },
            },
        },
        Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: LocalId(3),
                    projection: Vec::new(),
                    ty: U32,
                },
                value: Rvalue::Use(Operand {
                    kind: OperandKind::Copy(Place {
                        local: LocalId(2),
                        projection: vec![Projection::Index(LocalId(1))],
                        ty: U32,
                    }),
                    ty: U32,
                }),
            },
        },
    ];

    let acc_local = if let Some(lut2) = lut2 {
        locals.push(Local {
            role: LocalRole::Temporary,
            ty: HOIST_ARR4,
        }); // 4: arr2
        locals.push(Local {
            role: LocalRole::Temporary,
            ty: U32,
        }); // 5: v2
        locals.push(Local {
            role: LocalRole::Temporary,
            ty: U32,
        }); // 6: sum
        stmts.push(Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: LocalId(4),
                    projection: Vec::new(),
                    ty: HOIST_ARR4,
                },
                value: Rvalue::Aggregate {
                    kind: AggregateKind::Array(U32),
                    result: HOIST_ARR4,
                    operands: lut2.into_iter().map(const_u32).collect(),
                },
            },
        });
        stmts.push(Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: LocalId(5),
                    projection: Vec::new(),
                    ty: U32,
                },
                value: Rvalue::Use(Operand {
                    kind: OperandKind::Copy(Place {
                        local: LocalId(4),
                        projection: vec![Projection::Index(LocalId(1))],
                        ty: U32,
                    }),
                    ty: U32,
                }),
            },
        });
        stmts.push(Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: LocalId(6),
                    projection: Vec::new(),
                    ty: U32,
                },
                value: Rvalue::Binary {
                    op: BinaryOp::Add,
                    left: copy_local(3),
                    right: copy_local(5),
                },
            },
        });
        6
    } else {
        3
    };

    stmts.push(Statement {
        kind: StatementKind::Assign {
            destination: Place {
                local: LocalId(0),
                projection: Vec::new(),
                ty: U32,
            },
            value: Rvalue::Binary {
                op: BinaryOp::Add,
                left: copy_local(acc_local),
                right: const_u32(addend),
            },
        },
    });

    let body = Body::Function(FnBody {
        item: fn_item_id(crate_id, 1),
        locals: IndexVec::from(locals),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: stmts,
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![HOIST_USIZE],
            result: U32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    });
    let origins = make_origins(path_id, &body);
    let js_sym = JsName::new(sym.to_owned());
    let item = mires_object::item::JsItem::new_jir(
        js_sym.clone(),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::rooted(js_sym),
        debug_path.to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
    );
    write_object(
        &[item],
        crate_name,
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

#[test]
fn thin_lto_partition_scoped_hoist_consts_dedup_warm_and_partial_hit() {
    let dir = temp_dir("hoist_consts");
    let cache_dir = dir.join("cache");
    let cold_v2_cache = dir.join("cache_v2_cold");

    let shared_lut = [10, 20, 30, 40];
    let unique_lut = [50, 60, 70, 80];
    let p1_bytes = make_hoist_lut_obj(
        "crate_hp1",
        51,
        "p1_lookup",
        "crate_hp1::lut::p1_lookup",
        shared_lut,
        Some(unique_lut),
        1,
    );
    let p2_v1_bytes = make_hoist_lut_obj(
        "crate_hp2",
        52,
        "p2_lookup",
        "crate_hp2::lut::p2_lookup",
        shared_lut,
        None,
        2,
    );
    let p2_v2_bytes = make_hoist_lut_obj(
        "crate_hp2",
        52,
        "p2_lookup",
        "crate_hp2::lut::p2_lookup",
        shared_lut,
        None,
        99,
    );

    let opts = release_fast_opts(Some(cache_dir));

    // 1. Cold build: both partitions hoist `shared_lut` to the exact same content-hashed
    //    `$ht_h*`/`$hc_h*` binding, deduplicated to ONE table item, plus `unique_lut` for p1.
    let dcx_cold = Sink::new();
    let (mut cold_table, cold_reach) = read_items_table(&[&p1_bytes, &p2_v1_bytes]);
    let cold_run = crate::link::compile::run(&dcx_cold, &mut cold_table, &cold_reach, &opts);
    assert_eq!(dcx_cold.errors(), 0);
    assert_eq!(cold_run.witnesses_failed(), 0);
    assert!(cold_run.added_items());

    let hoisted_names: Vec<JsName> = cold_table
        .keys()
        .filter(|k| super::is_partition_hoist_name(k.as_str()))
        .cloned()
        .collect();
    assert_eq!(
        hoisted_names.len(),
        2,
        "expected exactly 2 deduplicated partition-hoisted constants (shared + unique), got {hoisted_names:?}"
    );
    let shared_ref = cold_table["p2_lookup"]
        .refs
        .iter()
        .find(|r| super::is_partition_hoist_name(r.as_str()))
        .expect("p2_lookup must reference content-hashed shared LUT")
        .clone();
    assert!(
        cold_table["p1_lookup"].refs.contains(&shared_ref),
        "p1_lookup and p2_lookup must deduplicate identical LUT onto `{}`",
        shared_ref.as_str()
    );

    // 2. 100%-warm cache hit build: zero decoding and all hoisted constants restored cleanly.
    let dcx_warm = Sink::new();
    let (mut warm_table, warm_reach) = read_items_table(&[&p1_bytes, &p2_v1_bytes]);
    let warm_run = crate::link::compile::run(&dcx_warm, &mut warm_table, &warm_reach, &opts);
    assert_eq!(dcx_warm.errors(), 0);
    assert_eq!(warm_run.witnesses_failed(), 0);
    assert!(warm_run.added_items());
    assert!(warm_table["p1_lookup"].jir.body().is_none());
    assert!(warm_table["p2_lookup"].jir.body().is_none());
    assert_eq!(
        cold_table.keys().collect::<Vec<_>>(),
        warm_table.keys().collect::<Vec<_>>(),
        "100%-warm hit must restore every hoisted constant item into table"
    );
    for (name, cold_item) in &cold_table {
        assert_eq!(
            cold_item.js,
            warm_table[name].js,
            "cold vs warm JS must be bit-identical for `{}`",
            name.as_str()
        );
    }

    // 3. Partial-warm build (p1 hits cache, p2 misses after addend edit): p2 must STILL hash
    //    `shared_lut` to the exact same `shared_ref` name (no `_1` collision!) and match a
    //    fresh cold build bit-for-bit.
    let dcx_partial = Sink::new();
    let (mut partial_table, partial_reach) = read_items_table(&[&p1_bytes, &p2_v2_bytes]);
    let partial_run =
        crate::link::compile::run(&dcx_partial, &mut partial_table, &partial_reach, &opts);
    assert_eq!(dcx_partial.errors(), 0);
    assert_eq!(partial_run.witnesses_failed(), 0);
    assert!(
        partial_table["p1_lookup"].jir.body().is_none(),
        "p1_lookup must stay a warm cache hit when only p2_lookup changes"
    );
    assert!(
        partial_table["p2_lookup"].refs.contains(&shared_ref),
        "edited miss partition must reuse `{}` without shifting to `_1`",
        shared_ref.as_str()
    );
    let partial_hoisted: Vec<JsName> = partial_table
        .keys()
        .filter(|k| super::is_partition_hoist_name(k.as_str()))
        .cloned()
        .collect();
    assert_eq!(partial_hoisted, hoisted_names);

    let opts_cold_v2 = release_fast_opts(Some(cold_v2_cache));
    let dcx_cold_v2 = Sink::new();
    let (mut cold_v2_table, cold_v2_reach) = read_items_table(&[&p1_bytes, &p2_v2_bytes]);
    let cold_v2_run = crate::link::compile::run(
        &dcx_cold_v2,
        &mut cold_v2_table,
        &cold_v2_reach,
        &opts_cold_v2,
    );
    assert_eq!(dcx_cold_v2.errors(), 0);
    assert_eq!(cold_v2_run.witnesses_failed(), 0);
    assert_eq!(
        partial_table.keys().collect::<Vec<_>>(),
        cold_v2_table.keys().collect::<Vec<_>>()
    );
    for (name, item) in &cold_v2_table {
        assert_eq!(
            item.js,
            partial_table[name].js,
            "partial-warm vs fresh-cold JS must be bit-identical for `{}`",
            name.as_str()
        );
    }

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

fn make_sole_chain_node(
    crate_name: &str,
    crate_id: u64,
    sym: &str,
    debug_path: &str,
    seed: u32,
    callee: Option<(u64, &str)>,
    linkage: Linkage,
) -> Vec<u8> {
    let mut interns = Interns::new();
    interns.intern_type(u32_desc());
    let path_id = interns.intern_str(debug_path);

    let rounds = 10u32;
    let mut locals = vec![
        Local {
            role: LocalRole::Return,
            ty: U32,
        },
        Local {
            role: LocalRole::Argument,
            ty: U32,
        },
    ];
    for _ in 0..rounds {
        locals.push(Local {
            role: LocalRole::Temporary,
            ty: U32,
        });
    }
    let call_res_local = LocalId(2 + rounds);
    if callee.is_some() {
        locals.push(Local {
            role: LocalRole::Temporary,
            ty: U32,
        });
    }

    let mut stmts = Vec::new();
    let mut cur = 1u32;
    for step in 0..rounds {
        let dst = 2 + step;
        let op = match step % 3 {
            0 => BinaryOp::BitXor,
            1 => BinaryOp::Mul,
            _ => BinaryOp::Add,
        };
        stmts.push(Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: LocalId(dst),
                    projection: Vec::new(),
                    ty: U32,
                },
                value: Rvalue::Binary {
                    op,
                    left: copy_local(cur),
                    right: const_u32(seed.wrapping_add(step * 17 + 3)),
                },
            },
        });
        cur = dst;
    }

    let mut refs = BTreeSet::new();
    let blocks = if let Some((callee_crate, callee_sym)) = callee {
        refs.insert(JsName::new(callee_sym.to_owned()));
        let callee_link = interns.intern_str(callee_sym);
        IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: stmts,
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: fn_item_id(callee_crate, 1),
                        link_name: callee_link,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![copy_local(cur)],
                    destination: Place {
                        local: call_res_local,
                        projection: Vec::new(),
                        ty: U32,
                    },
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::BitXor,
                            left: copy_local(call_res_local.0),
                            right: const_u32(seed ^ 0x55),
                        },
                    },
                }],
                terminator: Terminator::Return,
            },
        ])
    } else {
        stmts.push(Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: U32,
                },
                value: Rvalue::Binary {
                    op: BinaryOp::BitXor,
                    left: copy_local(cur),
                    right: const_u32(seed ^ 0xaa),
                },
            },
        });
        IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: stmts,
            terminator: Terminator::Return,
        }])
    };

    let body = Body::Function(FnBody {
        item: fn_item_id(crate_id, 1),
        locals: IndexVec::from(locals),
        blocks,
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![U32],
            result: U32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    });
    let origins = make_origins(path_id, &body);
    let js_item = mires_object::item::JsItem::new_jir(
        JsName::new(sym.to_owned()),
        ItemKind::Fn,
        refs,
        Vec::new(),
        linkage,
        debug_path.to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
    );
    write_object(
        &[js_item],
        crate_name,
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

#[test]
fn thin_lto_cross_partition_two_hop_sole_caller_inlines_and_revokes_on_second_caller() {
    let dir = temp_dir("two_hop_sole");
    let cache_dir = dir.join("cache");

    // Build medium-sized (~300B+) u32 mixer functions that exceed `general_max_bytes` (160B),
    // `pure_leaf_max_bytes` (256B), and `SHARED_CALLEE_FOOTPRINT` (96B) so they only qualify
    // for cross-partition import and `ReleaseSize` inlining via global sole-caller credit.
    let app_bytes = make_sole_chain_node(
        "crate_app",
        101,
        "app_entry",
        "crate_app::api::entry",
        11,
        Some((102, "mid_step$h2")),
        Linkage::exported(JsName::new("app_entry".to_owned())),
    );
    let mid_bytes = make_sole_chain_node(
        "crate_mid",
        102,
        "mid_step$h2",
        "crate_mid::pipe::step",
        23,
        Some((103, "leaf_step$h3")),
        Linkage::internal(),
    );
    let leaf_bytes = make_sole_chain_node(
        "crate_leaf",
        103,
        "leaf_step$h3",
        "crate_leaf::core::leaf",
        37,
        None,
        Linkage::internal(),
    );
    let other_bytes = make_sole_chain_node(
        "crate_other",
        104,
        "other_entry",
        "crate_other::api::other",
        59,
        Some((103, "leaf_step$h3")),
        Linkage::exported(JsName::new("other_entry".to_owned())),
    );

    let app_o = dir.join("app.o");
    let mid_o = dir.join("mid.o");
    let leaf_o = dir.join("leaf.o");
    let other_o = dir.join("other.o");
    fs::write(&app_o, &app_bytes).expect("write app.o");
    fs::write(&mid_o, &mid_bytes).expect("write mid.o");
    fs::write(&leaf_o, &leaf_bytes).expect("write leaf.o");
    fs::write(&other_o, &other_bytes).expect("write other.o");

    let size_thin_opts = |cdir: Option<PathBuf>| -> Opts {
        let mut raw = RawOpts::default();
        raw.apply_profile(Profile::ReleaseSize);
        raw.thin_lto = mires_object::opts::ThinLtoMode::On;
        raw.runtime = mires_object::opts::RuntimeMode::None;
        raw.minify = mires_object::opts::MinifyMode::Off;
        raw.cache_dir = cdir;
        let opts = raw.validate().expect("valid ReleaseSize ThinLTO opts");
        assert!(opts.use_thin_lto());
        opts
    };

    let link_js = |out_name: &str, objects: Vec<PathBuf>, cdir: Option<PathBuf>| -> String {
        let out_js = dir.join(out_name);
        let manifest = Manifest {
            version: MANIFEST_VERSION,
            crate_name: "crate_app".to_owned(),
            objects,
            sources: Vec::new(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_js.clone()),
            rlibs: Vec::new(),
            opts: size_thin_opts(cdir),
        };
        assert_eq!(crate::link::run(&manifest), 0);
        fs::read_to_string(&out_js).expect("read linked js")
    };

    // 1. Unique 2-hop chain `app_entry -> mid_step$h2 -> leaf_step$h3`: BOTH cross-partition
    //    callees must inline into `app_entry` in `ReleaseSize` and match cold == warm.
    let cold_js = link_js(
        "chain_cold.js",
        vec![app_o.clone(), mid_o.clone(), leaf_o.clone()],
        Some(cache_dir.clone()),
    );
    let warm_js = link_js(
        "chain_warm.js",
        vec![app_o.clone(), mid_o.clone(), leaf_o.clone()],
        Some(cache_dir.clone()),
    );
    assert_eq!(
        cold_js, warm_js,
        "cold vs warm 2-hop sole-caller JS must match"
    );
    assert!(
        !cold_js.contains("mid_step$h2("),
        "expected cross-partition sole-caller mid_step$h2 to inline into app_entry:\n{cold_js}"
    );
    assert!(
        !cold_js.contains("leaf_step$h3("),
        "expected 2-hop transitive sole-caller leaf_step$h3 to inline into app_entry:\n{cold_js}"
    );

    // 2. Adding a second exported caller to `leaf_step$h3` revokes its sole-caller credit:
    //    `mid_step$h2` still inlines into `app_entry`, while shared `leaf_step$h3` stays a call!
    let shared_js = link_js(
        "chain_shared.js",
        vec![app_o, mid_o, leaf_o, other_o],
        Some(cache_dir),
    );
    assert!(
        !shared_js.contains("mid_step$h2("),
        "mid_step$h2 remains sole-caller of app_entry and must still inline:\n{shared_js}"
    );
    assert!(
        shared_js.contains("leaf_step$h3("),
        "shared leaf_step$h3 must NOT get sole-caller credit in ReleaseSize:\n{shared_js}"
    );

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

#[test]
fn direct_import_calls_excludes_local_and_unreachable_edges() {
    use mires_jir_ssa::repr::{
        BlockTarget, CallLikeThrowingOpKind, FuncBuilder, OpKind, RCallee, RTerm,
    };
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{CallSemantic, Signature};

    let mut interns = Interns::new();
    interns.intern_type(u32_desc());
    let imp_direct = interns.intern_str("imp_direct$h1");
    let imp_invoke = interns.intern_str("imp_invoke$h2");
    let local_callee = interns.intern_str("local_fn$h3");
    let ext_unimported = interns.intern_str("ext_other$h4");
    let imp_dead = interns.intern_str("imp_dead$h5");

    let sig = Signature {
        arguments: vec![U32],
        result: U32,
        abi: AbiSignature::default(),
    };
    let mut b = FuncBuilder::new(fn_item_id(10, 1), sig);
    let p0 = b.param(U32, OriginId(0));
    let cont = b.block();
    let unwind = b.block();
    let dead = b.block();

    let r1 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: fn_item_id(11, 1),
                link_name: imp_direct,
            },
            args: vec![p0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        U32,
        OriginId(0),
    );
    let r2 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: fn_item_id(12, 1),
                link_name: local_callee,
            },
            args: vec![r1],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        U32,
        OriginId(0),
    );
    let r3 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: fn_item_id(13, 1),
                link_name: ext_unimported,
            },
            args: vec![r2],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        U32,
        OriginId(0),
    );
    let inv_res = b.invoke_op(
        FuncBuilder::ENTRY,
        CallLikeThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: fn_item_id(14, 1),
                link_name: imp_invoke,
            },
            args: vec![r3],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        U32,
        OriginId(0),
        BlockTarget {
            block: cont,
            args: Vec::new(),
        },
        BlockTarget {
            block: unwind,
            args: Vec::new(),
        },
    );
    b.terminate(cont, RTerm::Return(Some(inv_res)));
    b.terminate(unwind, RTerm::Unreachable);

    let dead_res = b.op(
        dead,
        OpKind::Call {
            callee: RCallee::Direct {
                item: fn_item_id(15, 1),
                link_name: imp_dead,
            },
            args: vec![p0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        U32,
        OriginId(0),
    );
    b.terminate(dead, RTerm::Return(Some(dead_res)));

    let func = b.finish();
    let own_fn_set: BTreeSet<JsName> = [JsName::new("local_fn$h3".to_owned())].into();
    let inline_imports: BTreeSet<JsName> = [
        JsName::new("imp_direct$h1".to_owned()),
        JsName::new("imp_invoke$h2".to_owned()),
        JsName::new("local_fn$h3".to_owned()),
        JsName::new("imp_dead$h5".to_owned()),
    ]
    .into();

    let got = super::direct_import_calls(&func, &interns, &inline_imports, &own_fn_set);
    let expected: BTreeSet<JsName> = [
        JsName::new("imp_direct$h1".to_owned()),
        JsName::new("imp_invoke$h2".to_owned()),
    ]
    .into();
    assert_eq!(got, expected);
}

#[test]
fn post_abi_windowed_fallback_captures_changed_callees_and_callers() {
    use std::borrow::Cow;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RCallee, RTerm};
    use mires_object::jir::summary::ItemSummary;

    use crate::item::{ItemMap, LinkJir};

    let mut interns = Interns::new();
    interns.intern_type(u32_desc());
    let sym_callee = interns.intern_str("callee");
    let sym_canonical = interns.intern_str("canonical");
    let sym_other = interns.intern_str("other");
    let shared_interns = Arc::new(interns);

    let mk_fn = |item_hash: u64, target_item: ItemId, target_sym| {
        let sig = Signature {
            arguments: vec![U32],
            result: U32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(fn_item_id(item_hash, 1), sig);
        let p0 = b.param(U32, OriginId(0));
        let res = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: target_item,
                    link_name: target_sym,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
        b.finish()
            .into_verified_with_interns::<PreAbi>(&shared_interns)
            .expect("valid test func")
            .into_abi_rewritten_unchanged()
    };

    let mk_leaf = |item_hash: u64| {
        let sig = Signature {
            arguments: vec![U32],
            result: U32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(fn_item_id(item_hash, 1), sig);
        let p0 = b.param(U32, OriginId(0));
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
        b.finish()
            .into_verified_with_interns::<PreAbi>(&shared_interns)
            .expect("valid leaf func")
            .into_abi_rewritten_unchanged()
    };

    let mk_table_item = |name: &str| LinkItem {
        name: JsName::new(name.to_owned()),
        kind: ItemKind::Fn,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: name.to_owned(),
        crate_name: "test".to_owned(),
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        synthesized: None,
        jir: LinkJir::SummaryOnly {
            summary: Arc::new(ItemSummary::synthetic_available(
                JsName::new(name.to_owned()),
                None,
            )),
            linked_interns: Some(Arc::clone(&shared_interns)),
        },
    };

    let n_callee = JsName::new("callee".to_owned());
    let n_clone = JsName::new("canonical$n1".to_owned());
    let n_caller_direct = JsName::new("caller_direct".to_owned());
    let n_caller_retarget = JsName::new("caller_retarget".to_owned());
    let n_unrelated = JsName::new("unrelated".to_owned());
    let canonical_id = fn_item_id(50, 1);

    let mut table = BTreeMap::new();
    for name in [
        "callee",
        "canonical$n1",
        "caller_direct",
        "caller_retarget",
        "unrelated",
    ] {
        table.insert(JsName::new(name.to_owned()), mk_table_item(name));
    }

    let mut funcs: super::AbiRewrittenFuncMap = BTreeMap::new();
    funcs.insert(n_callee.clone(), Ok(mk_leaf(1)));
    funcs.insert(n_clone.clone(), Ok(mk_leaf(2)));
    funcs.insert(
        n_caller_direct.clone(),
        Ok(mk_fn(3, fn_item_id(1, 1), sym_callee)),
    );
    funcs.insert(
        n_caller_retarget.clone(),
        Ok(mk_fn(4, canonical_id, sym_canonical)),
    );
    funcs.insert(
        n_unrelated.clone(),
        Ok(mk_fn(5, fn_item_id(99, 1), sym_other)),
    );

    let pre_abi: BTreeMap<JsName, u64> = [(n_callee.clone(), 0b01)].into();
    let post_abi: BTreeMap<JsName, u64> =
        [(n_callee.clone(), 0b10), (n_clone.clone(), 0b01)].into();
    let changed = super::collect_changed_windowed_targets(&pre_abi, &post_abi);
    assert!(changed.contains(&n_callee));
    assert!(changed.contains(&n_clone));

    let mut retarget_map: crate::lower::CallRetargets = BTreeMap::new();
    retarget_map.insert(canonical_id, n_clone.clone());

    let fallback = super::collect_windowed_fallback_funcs(
        &table,
        &funcs,
        &changed,
        |_| false,
        |caller| {
            if caller == &n_caller_retarget {
                Cow::Borrowed(&retarget_map)
            } else {
                Cow::Borrowed(crate::lower::EMPTY_CALL_RETARGETS)
            }
        },
    );
    assert!(fallback.contains_key(&n_callee));
    assert!(fallback.contains_key(&n_clone));
    assert!(fallback.contains_key(&n_caller_direct));
    assert!(fallback.contains_key(&n_caller_retarget));
    assert!(!fallback.contains_key(&n_unrelated));
}

#[test]
fn persistable_batch_enforces_facade_parity_and_zero_witness_failures() {
    use super::persist_gate::{PersistAnalysisSnapshot, PersistCheckInput, PersistableBatch};
    use super::MissMode;
    use crate::analysis::byte_views::ByteViewMode;
    use crate::analysis::heap::HeapPlan;
    use crate::link::thin_lto::stage1::WholeProgramB1Passes;

    let base_heap = HeapPlan::test_unregistered();
    fn make_input<'a>(stage1: &'a HeapPlan, post_o: &'a HeapPlan) -> PersistCheckInput<'a> {
        PersistCheckInput {
            stage1: PersistAnalysisSnapshot {
                heap: stage1,
                byte_views: ByteViewMode::DirectInline,
                plain_box_only: true,
                has_int_to_ptr: false,
            },
            post_o: PersistAnalysisSnapshot {
                heap: post_o,
                byte_views: ByteViewMode::DirectInline,
                plain_box_only: true,
                has_int_to_ptr: false,
            },
            miss_mode: MissMode::Incremental,
            erased_cast_changed: false,
            str_region_speculative: false,
            witnesses_failed: 0,
        }
    }

    assert!(
        PersistableBatch::try_new(make_input(&base_heap, &base_heap)).is_some(),
        "matching facade + zero witness failures must construct PersistableBatch"
    );

    let mut witness_fail = make_input(&base_heap, &base_heap);
    witness_fail.witnesses_failed = 1;
    assert!(
        PersistableBatch::try_new(witness_fail).is_none(),
        "any post-O witness failure must reject PersistableBatch"
    );

    let mut drifted_utf16 = base_heap.clone();
    drifted_utf16.set_utf16_str_enabled(true);
    assert!(
        PersistableBatch::try_new(make_input(&base_heap, &drifted_utf16)).is_none(),
        "utf16_str_enabled drift must reject PersistableBatch"
    );

    let mut drifted_fat_str = base_heap.clone();
    drifted_fat_str.set_fat_str(true);
    assert!(
        PersistableBatch::try_new(make_input(&base_heap, &drifted_fat_str)).is_none(),
        "fat_str drift must reject PersistableBatch"
    );

    let mut ext_diff = base_heap.clone();
    let ext = crate::analysis::heap::HeapPlanExt {
        isolated_raw_alloc_needs_byte_slice_ref: true,
        ..Default::default()
    };
    ext_diff.set_ext(ext);
    assert!(
        PersistableBatch::try_new(make_input(&base_heap, &ext_diff)).is_none(),
        "ext drift must reject PersistableBatch outside MissMode::WholeProgramB1"
    );
    let mut b1_input = make_input(&base_heap, &ext_diff);
    b1_input.miss_mode = MissMode::WholeProgramB1(WholeProgramB1Passes::default());
    assert!(
        PersistableBatch::try_new(b1_input).is_some(),
        "ext-only drift is permitted under MissMode::WholeProgramB1"
    );

    let mut inc_spec_str = make_input(&base_heap, &base_heap);
    inc_spec_str.str_region_speculative = true;
    assert!(
        PersistableBatch::try_new(inc_spec_str).is_none(),
        "speculative string region must still reject PersistableBatch under MissMode::Incremental"
    );

    let mut b1_spec_str = make_input(&base_heap, &base_heap);
    b1_spec_str.miss_mode = MissMode::WholeProgramB1(WholeProgramB1Passes::default());
    b1_spec_str.str_region_speculative = true;
    assert!(
        PersistableBatch::try_new(b1_spec_str).is_some(),
        "speculative string region is persistable under MissMode::WholeProgramB1"
    );

    let mut b1_post_o_upgrades = make_input(&base_heap, &drifted_utf16);
    b1_post_o_upgrades.miss_mode = MissMode::WholeProgramB1(WholeProgramB1Passes::default());
    b1_post_o_upgrades.post_o.byte_views = ByteViewMode::RawByteDerefs;
    b1_post_o_upgrades.erased_cast_changed = true;
    b1_post_o_upgrades.str_region_speculative = true;
    assert!(
        PersistableBatch::try_new(b1_post_o_upgrades).is_some(),
        "deterministic post-O B1 upgrades are persistable under MissMode::WholeProgramB1"
    );

    let mut b1_witness_fail = make_input(&base_heap, &drifted_utf16);
    b1_witness_fail.miss_mode = MissMode::WholeProgramB1(WholeProgramB1Passes::default());
    b1_witness_fail.witnesses_failed = 1;
    assert!(
        PersistableBatch::try_new(b1_witness_fail).is_none(),
        "post-O witness failure must still reject PersistableBatch under MissMode::WholeProgramB1"
    );
}

#[test]
fn miss_mode_and_group_abi_encode_invariants() {
    use super::{GroupAbi, MissGroupKind, MissMode};
    use crate::link::compile::LaneStrategy;
    use crate::link::partition::PartIdx;
    use crate::link::thin_lto::stage1::{B1StrRegionPlan, WholeProgramB1Passes};
    use mires_object::index_vec::Idx;

    let passes = WholeProgramB1Passes {
        native_types: true,
        str_region: B1StrRegionPlan::FatRegion,
        soa: false,
    };
    assert!(!MissMode::Incremental.is_whole_program());
    assert_eq!(MissMode::Incremental.passes(), None);
    assert_eq!(
        MissMode::Incremental.strategy(),
        LaneStrategy::ThinLtoIncremental
    );

    let wp = MissMode::WholeProgramB1(passes);
    assert!(wp.is_whole_program());
    assert_eq!(wp.passes(), Some(passes));
    assert_eq!(wp.strategy(), LaneStrategy::ThinLtoWholeProgramB1);

    assert_eq!(
        MissGroupKind::CachedPartition(PartIdx::new(3)).part_idx(),
        Some(PartIdx::new(3))
    );
    assert_eq!(MissGroupKind::ExtraUncached.part_idx(), None);

    let baseline = GroupAbi::Baseline;
    assert!(!baseline.is_speculative());
    assert!(baseline.plan().is_none());
    assert!(baseline.clones().is_empty());
}

#[test]
fn release_fast_persists_stage2_cache_with_native_type_candidate_and_hits_on_rebuild() {
    use mires_object::item::AllocatorProvider;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, NominalAbi, PinnedBoundary,
        StructCandidate, StructMeta,
    };

    let dir = temp_dir("release_fast_cache_hit");
    let cache_dir = dir.join("cache");

    // Construct a two-partition program where partition 1 touches a `Vec` native-type
    // candidate (which previously forced `WholeProgramB1` + speculative `HostStrRegion`, causing
    // `PersistableBatch::try_new` to return `None` and 0% Stage-2 cache hits on `ReleaseFast`).
    let build_native_candidate_obj =
        |crate_name: &str, crate_id: u64, sym: &str, val: u32| -> Vec<u8> {
            let mut interns = Interns::default();
            let str_adt_ty = TypeId(20);
            interns.types.insert(u32_desc());
            let mut fields = IndexVec::new();
            fields.push(FieldDescriptor {
                key: FieldKey::Name(interns.strings.intern("len".to_owned())),
                ty: U32,
                offset: 0,
            });
            let str_desc = TypeDescriptor {
                id: str_adt_ty,
                name: Some(interns.strings.intern("alloc::vec::Vec".to_owned())),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 900,
                        local_hash: 1,
                    },
                    kind: AdtKind::Struct {
                        name: interns.strings.intern("Vec".to_owned()),
                        fields,
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(str_adt_ty),
            };
            interns.types.insert(str_desc);

            let entry_path = interns.strings.intern(format!("{crate_name}::{sym}"));
            let mut locals = IndexVec::new();
            locals.push(Local {
                ty: U32,
                role: LocalRole::Return,
            });
            locals.push(Local {
                ty: str_adt_ty,
                role: LocalRole::Argument,
            });
            let mut blocks = IndexVec::new();
            blocks.push(BasicBlock {
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::Scalar {
                                bits: u128::from(val),
                                width: IntWidth::W32,
                            }),
                            ty: U32,
                        }),
                    },
                }],
                terminator: Terminator::Return,
                cleanup: false,
            });
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                locals,
                blocks,
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![str_adt_ty],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            });
            let origins = make_origins(entry_path, &body);
            let js_item = mires_object::item::JsItem::new_jir(
                JsName::new(sym.to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::rooted(JsName::new(sym.to_owned())),
                format!("{crate_name}::{sym}"),
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[js_item],
                crate_name,
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

    let p1_bytes = build_native_candidate_obj("crate_str_a", 71, "entry_a", 10);
    let p2_v1_bytes = build_native_candidate_obj("crate_str_b", 72, "entry_b", 20);
    let p2_v2_bytes = build_native_candidate_obj("crate_str_b", 72, "entry_b", 99);
    let opts = release_fast_opts(Some(cache_dir.clone()));

    // 1. Cold `ReleaseFast` build must persist `.part` files into `cache_dir/parts/`.
    let dcx_cold = Sink::new();
    let (mut cold_table, cold_reach) = read_items_table(&[&p1_bytes, &p2_v1_bytes]);
    for item in cold_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let _cold_run = crate::link::compile::run(&dcx_cold, &mut cold_table, &cold_reach, &opts);
    assert_eq!(dcx_cold.errors(), 0);
    let parts_dir = cache_dir.join("parts");
    let part_count = std::fs::read_dir(&parts_dir)
        .expect("ReleaseFast must create cache parts dir")
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("part"))
        .count();
    assert_eq!(
        part_count, 2,
        "ReleaseFast must persist both partitions to disk cache, found {part_count}"
    );

    // 2. Warm rebuild on identical inputs: 100% Stage-2 cache hit (zero bodies decoded) and
    //    bit-identical JS output.
    let dcx_warm = Sink::new();
    let (mut warm_table, warm_reach) = read_items_table(&[&p1_bytes, &p2_v1_bytes]);
    for item in warm_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let _warm_run = crate::link::compile::run(&dcx_warm, &mut warm_table, &warm_reach, &opts);
    assert_eq!(dcx_warm.errors(), 0);
    assert!(
        warm_table["entry_a"].jir.body().is_none() && warm_table["entry_b"].jir.body().is_none(),
        "warm ReleaseFast rebuild must hit Stage-2 cache without decoding bodies"
    );
    assert_eq!(warm_table["entry_a"].js, cold_table["entry_a"].js);
    assert_eq!(warm_table["entry_b"].js, cold_table["entry_b"].js);

    // 3. 1-partition edit: with a `Vec` native-type candidate, `ReleaseFast` enters `WholeProgram`
    //    B1 just like `ReleaseSpeed`/`ReleaseSize`, rebuilding cleanly and matching a fresh cold
    //    v2 build bit-for-bit.
    let dcx_edit = Sink::new();
    let (mut edit_table, edit_reach) = read_items_table(&[&p1_bytes, &p2_v2_bytes]);
    for item in edit_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let _edit_run = crate::link::compile::run(&dcx_edit, &mut edit_table, &edit_reach, &opts);
    assert_eq!(dcx_edit.errors(), 0);
    let dcx_cold_v2 = Sink::new();
    let (mut cold_v2_table, cold_v2_reach) = read_items_table(&[&p1_bytes, &p2_v2_bytes]);
    for item in cold_v2_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let _cold_v2_run = crate::link::compile::run(
        &dcx_cold_v2,
        &mut cold_v2_table,
        &cold_v2_reach,
        &release_fast_opts(None),
    );
    assert_eq!(dcx_cold_v2.errors(), 0);
    assert_eq!(edit_table["entry_a"].js, cold_v2_table["entry_a"].js);
    assert_eq!(edit_table["entry_b"].js, cold_v2_table["entry_b"].js);
    assert_ne!(edit_table["entry_b"].js, cold_table["entry_b"].js);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end WholeProgramB1 cache test covering HostUtf16Whole, HostUtf16Partition ($h2b), and fail-closed invalidation"
)]
fn whole_program_b1_persists_and_restores_host_utf16_whole_partition_and_fails_closed() {
    use mires_object::item::AllocatorProvider;
    use mires_object::jir::semantic::StandardOperation;

    const USIZE: TypeId = TypeId(30);
    const STR_TY: TypeId = TypeId(31);
    const REF_STR: TypeId = TypeId(32);

    let build_str_interns = || {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        interns.intern_type(TypeDescriptor {
            id: USIZE,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(USIZE)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: STR_TY,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unknown(false),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(STR_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts::plain(REF_STR),
        });
        interns
    };

    let build_str_caller_obj = |crate_name: &str,
                                crate_id: u64,
                                sym: &str,
                                callee_crate_id: u64,
                                callee_sym: &str|
     -> Vec<u8> {
        let mut interns = build_str_interns();
        let path_id = interns.intern_str(&format!("{crate_name}::{sym}"));
        let callee_link = interns.intern_str(callee_sym);
        let body = Body::Function(FnBody {
            item: fn_item_id(crate_id, 1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: REF_STR,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: REF_STR,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(callee_crate_id, 1),
                            link_name: callee_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: REF_STR,
                            }),
                            ty: REF_STR,
                        }],
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: REF_STR,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![REF_STR],
                result: REF_STR,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_origins(path_id, &body);
        let js_item = mires_object::item::JsItem::new_jir(
            JsName::new(sym.to_owned()),
            ItemKind::Fn,
            BTreeSet::from([JsName::new(callee_sym.to_owned())]),
            Vec::new(),
            Linkage::exported(JsName::new(sym.to_owned())),
            format!("{crate_name}::{sym}"),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        )
        .with_allocator_provider(AllocatorProvider::Default);
        write_object(
            &[js_item],
            crate_name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let build_str_id_obj = |crate_name: &str, crate_id: u64, sym: &str| -> Vec<u8> {
        let mut interns = build_str_interns();
        let path_id = interns.intern_str(&format!("{crate_name}::{sym}"));
        let body = Body::Function(FnBody {
            item: fn_item_id(crate_id, 1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: REF_STR,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: REF_STR,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: REF_STR,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: REF_STR,
                            }),
                            ty: REF_STR,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![REF_STR],
                result: REF_STR,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let origins = make_origins(path_id, &body);
        let js_item = mires_object::item::JsItem::new_jir(
            JsName::new(sym.to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            format!("{crate_name}::{sym}"),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        )
        .with_allocator_provider(AllocatorProvider::Default);
        write_object(
            &[js_item],
            crate_name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    // Bytes-requiring callee calling `StrByteAt` (forces `bytes_helper` into `Bytes` while
    // `host_entry` remains `HostUtf16` and calls `bytes_helper$h2b`).
    let build_bytes_helper_obj = |crate_name: &str, crate_id: u64, sym: &str| -> Vec<u8> {
        let mut interns = build_str_interns();
        let path_id = interns.intern_str(&format!("{crate_name}::{sym}"));
        let byte_at_sym = "str_byte_at_prim$h1";
        let byte_at_link = interns.intern_str(byte_at_sym);
        let byte_at_path = interns.intern_str("core::str::byte_at_prim");

        let byte_at_body = Body::Function(FnBody {
            item: fn_item_id(crate_id, 2),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: REF_STR,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: USIZE,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(const_u32(65)),
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Standard(StandardOperation::StrByteAt),
            signature: Signature {
                arguments: vec![REF_STR, USIZE],
                result: U32,
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let byte_at_origins = make_origins(byte_at_path, &byte_at_body);
        let byte_at_item = mires_object::item::JsItem::new_jir(
            JsName::new(byte_at_sym.to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "core::str::byte_at_prim".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: byte_at_body,
                origins: byte_at_origins,
            }),
        )
        .with_allocator_provider(AllocatorProvider::Default);

        let helper_body = Body::Function(FnBody {
            item: fn_item_id(crate_id, 1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: REF_STR,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: REF_STR,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(crate_id, 2),
                            link_name: byte_at_link,
                        }),
                        semantic: CallSemantic::Standard(StandardOperation::StrByteAt),
                        arguments: vec![
                            Operand {
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(1),
                                    projection: Vec::new(),
                                    ty: REF_STR,
                                }),
                                ty: REF_STR,
                            },
                            Operand {
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: 1,
                                    width: IntWidth::W32,
                                }),
                                ty: USIZE,
                            },
                        ],
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Unreachable,
                        track_caller: CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: REF_STR,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(1),
                                    projection: Vec::new(),
                                    ty: REF_STR,
                                }),
                                ty: REF_STR,
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![REF_STR],
                result: REF_STR,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let helper_origins = make_origins(path_id, &helper_body);
        let helper_item = mires_object::item::JsItem::new_jir(
            JsName::new(sym.to_owned()),
            ItemKind::Fn,
            BTreeSet::from([JsName::new(byte_at_sym.to_owned())]),
            Vec::new(),
            Linkage::internal(),
            format!("{crate_name}::{sym}"),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: helper_body,
                origins: helper_origins,
            }),
        )
        .with_allocator_provider(AllocatorProvider::Default);
        write_object(
            &[helper_item, byte_at_item],
            crate_name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let release_speed_opts = |cdir: Option<PathBuf>| -> Opts {
        let mut raw = RawOpts::default();
        raw.apply_profile(Profile::ReleaseSpeed);
        raw.thin_lto = mires_object::opts::ThinLtoMode::On;
        raw.runtime = mires_object::opts::RuntimeMode::None;
        raw.minify = mires_object::opts::MinifyMode::Off;
        raw.cache_dir = cdir;
        let opts = raw.validate().expect("valid ReleaseSpeed ThinLTO opts");
        assert!(opts.use_thin_lto());
        opts
    };

    let dir = temp_dir("b1_host_str_cache");

    // -----------------------------------------------------------------------
    // Scenario 1: `HostUtf16Whole` in `ReleaseSpeed` (`WholeProgramB1`).
    // -----------------------------------------------------------------------
    let whole_cache = dir.join("cache_whole");
    let whole_caller_bytes =
        build_str_caller_obj("crate_w_a", 201, "whole_entry", 202, "str_id$h1");
    let whole_id_bytes = build_str_id_obj("crate_w_b", 202, "str_id$h1");
    let whole_opts = release_speed_opts(Some(whole_cache.clone()));

    let dcx_w_cold = Sink::new();
    let (mut w_cold_table, w_cold_reach) =
        read_items_table(&[&whole_caller_bytes, &whole_id_bytes]);
    for item in w_cold_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let w_cold_run =
        crate::link::compile::run(&dcx_w_cold, &mut w_cold_table, &w_cold_reach, &whole_opts);
    assert_eq!(dcx_w_cold.errors(), 0);
    assert!(
        matches!(
            w_cold_run.host_str_mode(),
            crate::link::compile::LaneHostStrMode::WholeProgram
        ),
        "expected HostUtf16Whole on pure &str ReleaseSpeed fixture, got {:?}",
        w_cold_run.host_str_mode()
    );
    let b1_files: Vec<PathBuf> = fs::read_dir(whole_cache.join("b1"))
        .expect("WholeProgramB1 must create cache/b1 dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("b1"))
        .collect();
    assert_eq!(b1_files.len(), 1, "expected exactly 1 persisted .b1 meta");

    let dcx_w_warm = Sink::new();
    let (mut w_warm_table, w_warm_reach) =
        read_items_table(&[&whole_caller_bytes, &whole_id_bytes]);
    for item in w_warm_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let w_warm_run =
        crate::link::compile::run(&dcx_w_warm, &mut w_warm_table, &w_warm_reach, &whole_opts);
    assert_eq!(dcx_w_warm.errors(), 0);
    assert!(
        matches!(
            w_warm_run.host_str_mode(),
            crate::link::compile::LaneHostStrMode::WholeProgram
        ),
        "warm WholeProgramB1 hit must restore LaneHostStrMode::WholeProgram, got {:?}",
        w_warm_run.host_str_mode()
    );
    assert!(
        w_warm_table["str_id$h1"].jir.body().is_none(),
        "warm WholeProgramB1 hit must not decode internal partition body"
    );
    assert_eq!(
        w_warm_table["whole_entry"].js,
        w_cold_table["whole_entry"].js
    );
    assert_eq!(w_warm_table["str_id$h1"].js, w_cold_table["str_id$h1"].js);

    // -----------------------------------------------------------------------
    // Scenario 2: `HostUtf16Partition` with `$h2b` adapter + full link JS parity
    //             + fail-closed corruption/missing-meta/digest-mismatch recovery.
    // -----------------------------------------------------------------------
    let part_cache = dir.join("cache_part");
    let part_caller_bytes =
        build_str_caller_obj("crate_p_a", 211, "host_entry", 212, "bytes_helper$h1");
    let part_helper_bytes = build_bytes_helper_obj("crate_p_b", 212, "bytes_helper$h1");
    let part_opts = release_speed_opts(Some(part_cache.clone()));

    let dcx_p_cold = Sink::new();
    let (mut p_cold_table, p_cold_reach) =
        read_items_table(&[&part_caller_bytes, &part_helper_bytes]);
    for item in p_cold_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let p_cold_run =
        crate::link::compile::run(&dcx_p_cold, &mut p_cold_table, &p_cold_reach, &part_opts);
    assert_eq!(dcx_p_cold.errors(), 0);
    let cold_host_items = match p_cold_run.host_str_mode() {
        crate::link::compile::LaneHostStrMode::Partitioned(items) => items.clone(),
        other => panic!("expected HostUtf16Partition on mixed Host/Bytes fixture, got {other:?}"),
    };
    assert!(
        cold_host_items.contains(&JsName::new("host_entry".to_owned())),
        "expected host_entry in HostUtf16 partition"
    );
    assert!(
        !cold_host_items.contains(&JsName::new("bytes_helper$h1".to_owned())),
        "expected bytes_helper$h1 in Bytes partition"
    );
    let adapter_name = JsName::new("bytes_helper$h1$h2b".to_owned());
    assert!(
        p_cold_table.contains_key(&adapter_name),
        "expected synthesized `$h2b` adapter in cold table"
    );

    // Warm hit via `compile::run`: 100% cache hit, zero internal decode, exact `$h2b` adapter &
    // `host_str_mode` restored!
    let dcx_p_warm = Sink::new();
    let (mut p_warm_table, p_warm_reach) =
        read_items_table(&[&part_caller_bytes, &part_helper_bytes]);
    for item in p_warm_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let p_warm_run =
        crate::link::compile::run(&dcx_p_warm, &mut p_warm_table, &p_warm_reach, &part_opts);
    assert_eq!(dcx_p_warm.errors(), 0);
    match p_warm_run.host_str_mode() {
        crate::link::compile::LaneHostStrMode::Partitioned(items) => {
            assert_eq!(items, &cold_host_items);
        }
        other => panic!("warm hit must restore LaneHostStrMode::Partitioned, got {other:?}"),
    }
    assert!(
        p_warm_table["bytes_helper$h1"].jir.body().is_none(),
        "warm WholeProgramB1 HostUtf16Partition hit must not decode internal bytes_helper$h1"
    );
    assert!(
        p_warm_table.contains_key(&adapter_name),
        "warm hit must restore `$h2b` adapter from ProgramB1Meta.extra_items"
    );
    assert_eq!(
        p_warm_table[&adapter_name].js,
        p_cold_table[&adapter_name].js
    );
    assert_eq!(p_warm_table["host_entry"].js, p_cold_table["host_entry"].js);
    assert_eq!(
        p_warm_table["bytes_helper$h1"].js,
        p_cold_table["bytes_helper$h1"].js
    );
    assert_eq!(
        p_warm_run.witnesses_recorded(),
        p_cold_run.witnesses_recorded()
    );

    // Full end-to-end `link::run` parity (including export facades!) cold vs warm vs uncached.
    let caller_o = dir.join("part_caller.o");
    let helper_o = dir.join("part_helper.o");
    fs::write(&caller_o, &part_caller_bytes).expect("write part_caller.o");
    fs::write(&helper_o, &part_helper_bytes).expect("write part_helper.o");
    let link_part = |out_name: &str, cdir: Option<PathBuf>| -> String {
        let out_js = dir.join(out_name);
        let manifest = Manifest {
            version: MANIFEST_VERSION,
            crate_name: "crate_p_a".to_owned(),
            objects: vec![caller_o.clone(), helper_o.clone()],
            sources: Vec::new(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_js.clone()),
            rlibs: Vec::new(),
            opts: release_speed_opts(cdir),
        };
        assert_eq!(crate::link::run(&manifest), 0);
        fs::read_to_string(&out_js).expect("read linked js")
    };
    let link_cache = dir.join("cache_link_part");
    let uncached_js = link_part("uncached_part.js", None);
    let cold_js = link_part("cold_part.js", Some(link_cache.clone()));
    let warm_js = link_part("warm_part.js", Some(link_cache));
    assert_eq!(uncached_js, cold_js, "HostUtf16Partition uncached != cold");
    assert_eq!(cold_js, warm_js, "HostUtf16Partition cold != warm");
    assert!(
        warm_js.contains("bytes_helper$h1$h2b"),
        "expected `$h2b` adapter in warm linked JS:\n{warm_js}"
    );

    // Fail-closed test A: corrupting `b1/*.b1` falls back cleanly as a miss and recovers.
    let part_b1_path = fs::read_dir(part_cache.join("b1"))
        .expect("read b1 dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("b1"))
        .expect("b1 file exists");
    fs::write(&part_b1_path, b"corrupt-b1-meta").expect("corrupt b1 file");
    let dcx_corrupt = Sink::new();
    let (mut p_corrupt_table, p_corrupt_reach) =
        read_items_table(&[&part_caller_bytes, &part_helper_bytes]);
    for item in p_corrupt_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let _ = crate::link::compile::run(
        &dcx_corrupt,
        &mut p_corrupt_table,
        &p_corrupt_reach,
        &part_opts,
    );
    assert_eq!(dcx_corrupt.errors(), 0);
    assert!(
        p_corrupt_table["bytes_helper$h1"].jir.body().is_some(),
        "corrupted ProgramB1Meta must fail closed as a cache miss"
    );
    assert_eq!(
        p_corrupt_table["host_entry"].js,
        p_cold_table["host_entry"].js
    );

    // Fail-closed test B: valid `ProgramB1Meta` with mismatched `str_region_digest` misses `.part`
    // lookups cleanly and falls back to full recompile.
    let cache_handle = crate::link::partition::cache::PartitionCache::new(part_cache.clone());
    let b1_stem = part_b1_path
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("b1 stem");
    let parsed_raw = u128::from_str_radix(b1_stem, 16).expect("hex key");
    let b1_key =
        crate::link::partition::cache::ProgramB1Key::from_hash(mires_object::jir::hash::Hash128 {
            hi: (parsed_raw >> 64) as u64,
            lo: parsed_raw as u64,
        });
    let mut bad_digest_meta = cache_handle
        .read_b1_meta(b1_key)
        .expect("recovered b1 meta must be readable");
    bad_digest_meta.str_region_digest =
        mires_object::jir::hash::Hash128::of(b"mismatched-str-region-digest");
    cache_handle
        .write_b1_meta(&bad_digest_meta)
        .expect("overwrite with mismatched digest");
    let dcx_mismatch = Sink::new();
    let (mut p_mis_table, p_mis_reach) =
        read_items_table(&[&part_caller_bytes, &part_helper_bytes]);
    for item in p_mis_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let _ = crate::link::compile::run(&dcx_mismatch, &mut p_mis_table, &p_mis_reach, &part_opts);
    assert_eq!(dcx_mismatch.errors(), 0);
    assert!(
        p_mis_table["bytes_helper$h1"].jir.body().is_some(),
        "mismatched str_region_digest must miss .part lookup and fail closed"
    );
    assert_eq!(p_mis_table["host_entry"].js, p_cold_table["host_entry"].js);

    // Fail-closed test C: removing `b1/*.b1` forces a clean miss even though `.part` files exist.
    fs::remove_file(&part_b1_path).expect("remove b1 file");
    let dcx_missing = Sink::new();
    let (mut p_miss_table, p_miss_reach) =
        read_items_table(&[&part_caller_bytes, &part_helper_bytes]);
    let _ = crate::link::compile::run(&dcx_missing, &mut p_miss_table, &p_miss_reach, &part_opts);
    assert_eq!(dcx_missing.errors(), 0);
    assert!(
        p_miss_table["bytes_helper$h1"].jir.body().is_some(),
        "missing ProgramB1Meta must fail closed as a cache miss"
    );
    assert_eq!(p_miss_table["host_entry"].js, p_cold_table["host_entry"].js);

    // Fail-closed test D: deleting ONE `.part` file while `b1/*.b1` remains valid enforces
    // all-or-nothing fallback across every partition and recovers cleanly.
    let one_part_path = fs::read_dir(part_cache.join("parts"))
        .expect("read parts dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("part"))
        .expect("at least one .part file exists");
    fs::remove_file(&one_part_path).expect("remove one .part file");
    let dcx_partial = Sink::new();
    let (mut p_partial_table, p_partial_reach) =
        read_items_table(&[&part_caller_bytes, &part_helper_bytes]);
    let _ = crate::link::compile::run(
        &dcx_partial,
        &mut p_partial_table,
        &p_partial_reach,
        &part_opts,
    );
    assert_eq!(dcx_partial.errors(), 0);
    assert!(
        p_partial_table["bytes_helper$h1"].jir.body().is_some(),
        "deleting any .part file under WholeProgramB1 must fall back all-or-nothing"
    );
    assert_eq!(
        p_partial_table["host_entry"].js,
        p_cold_table["host_entry"].js
    );

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

#[test]
fn thin_lto_opts_hash_tracks_sorted_roots_deterministically() {
    use crate::link::partition::opts_hash_with_env;

    let env = crate::env::LinkEnv::default();
    let hash = |opts: &Opts| opts_hash_with_env(opts, &env);

    let a_only = Opts::default().with_roots(vec!["foo".to_owned()]);
    let ab = Opts::default().with_roots(vec!["foo".to_owned(), "bar".to_owned()]);
    let ba = Opts::default().with_roots(vec!["bar".to_owned(), "foo".to_owned()]);
    let ab_dup =
        Opts::default().with_roots(vec!["foo".to_owned(), "bar".to_owned(), "foo".to_owned()]);

    assert_ne!(
        hash(&a_only),
        hash(&ab),
        "adding an extra root must invalidate ThinLTO/B1 cache keys"
    );
    assert_eq!(
        hash(&ab),
        hash(&ba),
        "root order must not spuriously bust cache keys"
    );
    assert_eq!(hash(&ab), hash(&ab_dup));
}

fn make_app_leaf_item(
    local_hash: u64,
    sym: &str,
    path: &str,
    addend: u32,
    ins: &mut Interns,
) -> mires_object::item::JsItem {
    let path_id = ins.intern_str(path);
    let body = Body::Function(FnBody {
        item: fn_item_id(10, local_hash),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: U32,
            },
            Local {
                role: LocalRole::Argument,
                ty: U32,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: U32,
                    },
                    value: Rvalue::Binary {
                        op: BinaryOp::Add,
                        left: copy_local(1),
                        right: const_u32(addend),
                    },
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![U32],
            result: U32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::Always,
            },
        },
    });
    let origins = make_origins(path_id, &body);
    mires_object::item::JsItem::new_jir(
        JsName::new(sym.to_owned()),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::internal(),
        path.to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
    )
}

fn make_multi_fn_app_obj(leaf_a_addend: u32, leaf_b_addend: u32, dep_sym: &str) -> Vec<u8> {
    let mut interns = Interns::new();
    interns.intern_type(u32_desc());
    let leaf_a_link = interns.intern_str("leaf_a$h1");
    let leaf_b_link = interns.intern_str("leaf_b$h1");
    let dep_link = interns.intern_str(dep_sym);

    let mk_caller = |local_hash: u64,
                     sym: &str,
                     path: &str,
                     callee: DirectItemRef,
                     callee_name: &str,
                     extra_callee: Option<(DirectItemRef, &str)>,
                     ins: &mut Interns| {
        let path_id = ins.intern_str(path);
        let mut refs = BTreeSet::from([JsName::new(callee_name.to_owned())]);
        let (locals, blocks) = if let Some((c2, c2_name)) = extra_callee {
            refs.insert(JsName::new(c2_name.to_owned()));
            (
                IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    },
                ]),
                IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(callee),
                            arguments: vec![copy_local(1)],
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        }),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(c2),
                            arguments: vec![copy_local(2)],
                            destination: Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId(2)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        }),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Use(copy_local(3)),
                            },
                        }],
                        terminator: Terminator::Return,
                    },
                ]),
            )
        } else {
            (
                IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    },
                ]),
                IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(callee),
                            arguments: vec![copy_local(1)],
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        }),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Use(copy_local(2)),
                            },
                        }],
                        terminator: Terminator::Return,
                    },
                ]),
            )
        };
        let body = Body::Function(FnBody {
            item: fn_item_id(10, local_hash),
            locals,
            blocks,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_origins(path_id, &body);
        let name = JsName::new(sym.to_owned());
        mires_object::item::JsItem::new_jir(
            name.clone(),
            ItemKind::Fn,
            refs,
            Vec::new(),
            Linkage::exported(name),
            path.to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        )
    };

    let leaf_a = make_app_leaf_item(
        1,
        "leaf_a$h1",
        "crate_app::leaf_a",
        leaf_a_addend,
        &mut interns,
    );
    let leaf_b = make_app_leaf_item(
        2,
        "leaf_b$h1",
        "crate_app::leaf_b",
        leaf_b_addend,
        &mut interns,
    );
    let entry_a = mk_caller(
        3,
        "app_entry_a",
        "crate_app::app_entry_a",
        DirectItemRef {
            item: fn_item_id(10, 1),
            link_name: leaf_a_link,
        },
        "leaf_a$h1",
        None,
        &mut interns,
    );
    let entry_b = mk_caller(
        4,
        "app_entry_b",
        "crate_app::app_entry_b",
        DirectItemRef {
            item: fn_item_id(10, 2),
            link_name: leaf_b_link,
        },
        "leaf_b$h1",
        Some((
            DirectItemRef {
                item: fn_item_id(20, 1),
                link_name: dep_link,
            },
            dep_sym,
        )),
        &mut interns,
    );

    write_object(
        &[leaf_a, leaf_b, entry_a, entry_b],
        "crate_app",
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

#[test]
fn daemon_ram_ir_caches_whole_program_b1_leaf_edit_hits_all_three_and_matches_uncached() {
    use crate::daemon::LinkCaches;

    for profile in [Profile::ReleaseSpeed, Profile::ReleaseSize] {
        let tag = match profile {
            Profile::ReleaseSpeed => "ram_ir_speed",
            Profile::ReleaseSize => "ram_ir_size",
            _ => unreachable!(),
        };
        let dir = temp_dir(tag);
        let dep_o = dir.join("dep.o");
        let app_o = dir.join("app.o");

        // Untouched dependency crate with flat-ABI pair swap + ordinary helper.
        let dep_abi_bytes = make_abi_crate_a_obj();
        let dep_extra_bytes = make_add_const_obj(
            TestFnSpec {
                crate_name: "crate_dep",
                crate_id: 20,
                local_hash: 1,
                sym: "dep_add$h1",
                debug_path: "crate_dep::dep_add",
            },
            13,
            InlineHint::None,
            Linkage::exported(JsName::new("dep_add$h1".to_owned())),
        );
        let dep_abi_o = dir.join("dep_abi.o");
        fs::write(&dep_abi_o, &dep_abi_bytes).expect("write dep_abi.o");
        fs::write(&dep_o, &dep_extra_bytes).expect("write dep.o");

        let app_v1_bytes = make_multi_fn_app_obj(7, 21, "dep_add$h1");
        let app_v2_bytes = make_multi_fn_app_obj(99, 21, "dep_add$h1");
        fs::write(&app_o, &app_v1_bytes).expect("write app v1");

        let cache_dir = dir.join("cache");
        let make_opts = |prof: Profile, cdir: Option<PathBuf>| {
            let mut raw = RawOpts::default();
            raw.apply_profile(prof);
            raw.runtime = mires_object::opts::RuntimeMode::None;
            raw.cache_dir = cdir;
            raw.validate().expect("valid profile opts")
        };
        let opts = make_opts(profile, Some(cache_dir.clone()));
        let uncached_opts = make_opts(profile, None);

        let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
            let out_js = dir.join(out_name);
            let manifest = Manifest {
                version: MANIFEST_VERSION,
                crate_name: "crate_app".to_owned(),
                objects: vec![dep_abi_o.clone(), dep_o.clone(), app_o.clone()],
                sources: Vec::new(),
                crate_type: "cdylib".to_owned(),
                output: Some(out_js.clone()),
                rlibs: Vec::new(),
                opts: o.clone(),
            };
            assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
            fs::read_to_string(&out_js).expect("read linked js")
        };

        let caches = LinkCaches::new();

        // 1. Cold build populates all 3 daemon-RAM IR caches.
        let cold_v1 = link_with("cold_v1.js", &opts, Some(&caches));
        let uncached_v1 = link_with("uncached_v1.js", &uncached_opts, None);
        assert_eq!(cold_v1, uncached_v1, "{tag}: cold != uncached v1");
        assert!(caches.pre_abi_fns.len() > 0, "{tag}: pre_abi_fns populated");
        assert!(
            caches.phase_o_parts.len() > 0,
            "{tag}: phase_o_parts populated"
        );
        assert!(caches.part_abis.len() > 0, "{tag}: part_abis populated");

        // 2. 1-line edit to `leaf_a$h1` (7 -> 99) inside `crate_app`:
        //    - Unchanged functions (`leaf_b$h1`, `app_entry_a`, `app_entry_b`, all of `crate_dep`
        //      & `crate_abi_a`) hit `pre_abi_fns`!
        //    - Untouched dependency partitions hit `phase_o_parts` in full AND `part_abis`!
        //    - Edited `crate_app` partition takes dirty-closure incremental Phase O (`partial_hits`)!
        //    - Output JS is 100% bit-for-bit identical to uncached cold v2 AND never serves stale `7`!
        fs::write(&app_o, &app_v2_bytes).expect("write app v2");
        let warm_v2 = link_with("warm_v2.js", &opts, Some(&caches));
        let uncached_v2 = link_with("uncached_v2.js", &uncached_opts, None);
        assert_eq!(
            warm_v2, uncached_v2,
            "{tag}: warm 1-line edit JS must be bit-for-bit identical to uncached cold v2"
        );
        assert_ne!(
            cold_v1, warm_v2,
            "{tag}: editing leaf_a$h1 must invalidate its caller app_entry_a and change emitted JS"
        );
        assert!(
            warm_v2.contains("99"),
            "{tag}: app_entry_a must inline updated leaf_a$h1 constant 99:\n{warm_v2}"
        );

        let pre_stats = caches.pre_abi_fns.stats();
        let po_stats = caches.phase_o_parts.stats();
        let abi_stats = caches.part_abis.stats();
        assert!(
            pre_stats.hits > 0,
            "{tag}: expected PreAbiFuncMemCache hits on 1-line edit, got {pre_stats:?}"
        );
        assert!(
            po_stats.hits > 0,
            "{tag}: expected full PhaseOMemCache hits for untouched crates, got {po_stats:?}"
        );
        assert!(
            po_stats.partial_hits > 0,
            "{tag}: expected dirty-closure PhaseOMemCache partial hit on edited crate_app, got {po_stats:?}"
        );
        assert!(
            abi_stats.hits > 0,
            "{tag}: expected PartitionAbiMemCache hits for untouched crates, got {abi_stats:?}"
        );

        // 3. Editing cross-crate inline dependency invalidates callers cleanly.
        let dep_extra_v2 = make_add_const_obj(
            TestFnSpec {
                crate_name: "crate_dep",
                crate_id: 20,
                local_hash: 1,
                sym: "dep_add$h1",
                debug_path: "crate_dep::dep_add",
            },
            55,
            InlineHint::Always,
            Linkage::exported(JsName::new("dep_add$h1".to_owned())),
        );
        fs::write(&dep_o, &dep_extra_v2).expect("write dep v2");
        let warm_v3 = link_with("warm_v3.js", &opts, Some(&caches));
        let uncached_v3 = link_with("uncached_v3.js", &uncached_opts, None);
        assert_eq!(
            warm_v3, uncached_v3,
            "{tag}: cross-crate callee edit must match uncached v3 bit-for-bit"
        );
        assert!(
            warm_v3.contains("55"),
            "{tag}: updated dep_add$h1 constant 55 must appear in linked JS:\n{warm_v3}"
        );

        // 4. Switching profile opts on the same `LinkCaches` misses cleanly and matches uncached.
        let alt_profile = match profile {
            Profile::ReleaseSpeed => Profile::ReleaseSize,
            Profile::ReleaseSize => Profile::ReleaseSpeed,
            _ => unreachable!(),
        };
        let alt_opts = make_opts(alt_profile, Some(cache_dir));
        let alt_uncached_opts = make_opts(alt_profile, None);
        let warm_alt = link_with("warm_alt.js", &alt_opts, Some(&caches));
        let uncached_alt = link_with("uncached_alt.js", &alt_uncached_opts, None);
        assert_eq!(
            warm_alt, uncached_alt,
            "{tag}: profile change must invalidate cleanly and match uncached"
        );

        // 5. Telemetry/report bypass gate neither reads nor populates RAM IR caches.
        caches.clear();
        assert_eq!(caches.pre_abi_fns.len(), 0);
        assert_eq!(caches.phase_o_parts.len(), 0);
        assert_eq!(caches.part_abis.len(), 0);
        let report_opts = opts.with_optimization_report(Some(
            dir.join("opt-report.json").to_string_lossy().into_owned(),
        ));
        let report_js = link_with("report.js", &report_opts, Some(&caches));
        assert_eq!(report_js, uncached_v3);
        assert_eq!(
            caches.pre_abi_fns.len(),
            0,
            "telemetry bypass must not populate pre_abi_fns"
        );
        assert_eq!(
            caches.phase_o_parts.len(),
            0,
            "telemetry bypass must not populate phase_o_parts"
        );
        assert_eq!(
            caches.part_abis.len(),
            0,
            "telemetry bypass must not populate part_abis"
        );

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }
}

#[test]
fn daemon_ram_ir_caches_sole_referrer_and_enum_repr_changes_invalidate_cleanly() {
    use crate::daemon::LinkCaches;

    let dir = temp_dir("ram_ir_sole_and_enum");
    let helper_o = dir.join("helper.o");
    let app_o = dir.join("app.o");

    // 1. Sole-referrer revocation: build 1 has 1 caller of `sole_h$h1`; build 2 adds a 2nd caller.
    let helper_bytes = make_add_const_obj(
        TestFnSpec {
            crate_name: "crate_sole",
            crate_id: 30,
            local_hash: 1,
            sym: "sole_h$h1",
            debug_path: "crate_sole::sole_h",
        },
        17,
        InlineHint::None,
        Linkage::internal(),
    );
    let mk_sole_callers = |two_callers: bool| -> Vec<u8> {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let h_link = interns.intern_str("sole_h$h1");
        let mk_c = |lh: u64, sym: &str, path: &str, ins: &mut Interns| {
            let pid = ins.intern_str(path);
            let body = Body::Function(FnBody {
                item: fn_item_id(30, lh),
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                ]),
                blocks: IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: fn_item_id(30, 1),
                                link_name: h_link,
                            }),
                            arguments: vec![copy_local(1)],
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        }),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                    },
                ]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            });
            let origins = make_origins(pid, &body);
            let name = JsName::new(sym.to_owned());
            mires_object::item::JsItem::new_jir(
                name.clone(),
                ItemKind::Fn,
                BTreeSet::from([JsName::new("sole_h$h1".to_owned())]),
                Vec::new(),
                Linkage::exported(name),
                path.to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            )
        };
        let mut items = vec![mk_c(
            2,
            "caller_one",
            "crate_sole::caller_one",
            &mut interns,
        )];
        if two_callers {
            items.push(mk_c(
                3,
                "caller_two",
                "crate_sole::caller_two",
                &mut interns,
            ));
        }
        write_object(
            &items,
            "crate_sole",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    fs::write(&helper_o, &helper_bytes).expect("write helper.o");
    fs::write(&app_o, mk_sole_callers(false)).expect("write app 1-caller");
    let opts = {
        let mut raw = RawOpts::default();
        raw.apply_profile(Profile::ReleaseSpeed);
        raw.runtime = mires_object::opts::RuntimeMode::None;
        raw.cache_dir = None;
        raw.validate().expect("valid ReleaseSpeed opts")
    };
    let caches = LinkCaches::new();

    let run_link = |out_name: &str, objs: Vec<PathBuf>, c: Option<&LinkCaches>| -> String {
        let out_js = dir.join(out_name);
        let manifest = Manifest {
            version: MANIFEST_VERSION,
            crate_name: "crate_sole".to_owned(),
            objects: objs,
            sources: Vec::new(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_js.clone()),
            rlibs: Vec::new(),
            opts: opts.clone(),
        };
        assert_eq!(crate::link::run_with_caches(&manifest, None, c), 0);
        fs::read_to_string(&out_js).expect("read js")
    };

    let v1_warm = run_link(
        "sole_v1_warm.js",
        vec![helper_o.clone(), app_o.clone()],
        Some(&caches),
    );
    let v1_uncached = run_link(
        "sole_v1_uncached.js",
        vec![helper_o.clone(), app_o.clone()],
        None,
    );
    assert_eq!(v1_warm, v1_uncached);

    fs::write(&app_o, mk_sole_callers(true)).expect("write app 2-callers");
    let v2_warm = run_link(
        "sole_v2_warm.js",
        vec![helper_o.clone(), app_o.clone()],
        Some(&caches),
    );
    let v2_uncached = run_link("sole_v2_uncached.js", vec![helper_o, app_o], None);
    assert_eq!(
        v2_warm, v2_uncached,
        "revoking sole_referrer must invalidate cleanly and match uncached v2 bit-for-bit"
    );

    // 2. Enum-repr change (same crate, adding an exported function exposing enum across boundary
    //    changes `EnumReprPlan` for that type): verify `PreAbiFuncMemCache` + `PhaseOMemCache` +
    //    `PartitionAbiMemCache` invalidate cleanly and match uncached bit-for-bit.
    let repr_work_o = dir.join("repr_work.o");
    let repr_expose_o = dir.join("repr_expose.o");
    let (enum_internal_bytes, enum_boundary_bytes) = make_enum_repr_pair_objs();
    fs::write(&repr_work_o, &enum_internal_bytes).expect("write repr_work.o");
    fs::write(&repr_expose_o, &enum_boundary_bytes).expect("write repr_expose.o");

    let enum_v1_warm = run_link("enum_v1_warm.js", vec![repr_work_o.clone()], Some(&caches));
    let enum_v1_uncached = run_link("enum_v1_uncached.js", vec![repr_work_o.clone()], None);
    assert_eq!(enum_v1_warm, enum_v1_uncached);

    let enum_v2_warm = run_link(
        "enum_v2_warm.js",
        vec![repr_work_o.clone(), repr_expose_o.clone()],
        Some(&caches),
    );
    let enum_v2_uncached = run_link(
        "enum_v2_uncached.js",
        vec![repr_work_o, repr_expose_o],
        None,
    );
    assert_eq!(
        enum_v2_warm, enum_v2_uncached,
        "changing EnumReprPlan must invalidate PreAbi/PhaseO/PartAbi caches and match uncached"
    );

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

fn make_enum_repr_pair_objs() -> (Vec<u8>, Vec<u8>) {
    use mires_object::jir::types::{
        AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, NominalAbi,
        PinnedBoundary, VariantDescriptor, WireEnumRepr,
    };

    const OPT_U32: TypeId = TypeId(77);
    let mk_opt_desc = |ins: &mut Interns| -> TypeDescriptor {
        let none_name = ins.intern_str("None");
        let some_name = ins.intern_str("Some");
        let f0 = ins.intern_str("_0");
        TypeDescriptor {
            id: OPT_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 40,
                    local_hash: 77,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: none_name,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_name,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(f0),
                                ty: U32,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: true,
                        boundary_kind: EnumBoundaryKind::None,
                    },
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(OPT_U32)
            },
        }
    };

    // Object 1: internal enum producer + exported u32 wrapper (`OPT_U32` stays internal -> IntTag/NullNiche eligible).
    let mut ins1 = Interns::new();
    ins1.intern_type(u32_desc());
    let opt1 = mk_opt_desc(&mut ins1);
    ins1.intern_type(opt1);
    let p1 = ins1.intern_str("crate_enum::wrap_u32");
    let body1 = Body::Function(FnBody {
        item: fn_item_id(40, 1),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: U32,
            },
            Local {
                role: LocalRole::Argument,
                ty: U32,
            },
            Local {
                role: LocalRole::Temporary,
                ty: OPT_U32,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: OPT_U32,
                        },
                        value: Rvalue::Aggregate {
                            kind: mires_object::jir::semantic::AggregateKind::Adt {
                                definition: DefinitionId {
                                    crate_id: 40,
                                    local_hash: 77,
                                },
                                variant: VariantIdx(1),
                                active_field: None,
                            },
                            result: OPT_U32,
                            operands: vec![copy_local(1)],
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(2),
                                projection: vec![
                                    mires_object::jir::semantic::Projection::Downcast {
                                        variant: VariantIdx(1),
                                    },
                                    mires_object::jir::semantic::Projection::Field {
                                        field: FieldIdx(0),
                                        ty: U32,
                                    },
                                ],
                                ty: U32,
                            }),
                            ty: U32,
                        }),
                    },
                },
            ],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![U32],
            result: U32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    });
    let orig1 = make_origins(p1, &body1);
    let item1 = mires_object::item::JsItem::new_jir(
        JsName::new("wrap_u32".to_owned()),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::exported(JsName::new("wrap_u32".to_owned())),
        "crate_enum::wrap_u32".to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem {
            body: body1,
            origins: orig1,
        }),
    );
    let obj1 = write_object(
        &[item1],
        "crate_enum",
        &ObjectIdentity::default(),
        ins1,
        &BTreeMap::new(),
    );

    // Object 2: exported function taking/returning `OPT_U32` directly (exposes `OPT_U32` to JS boundary!).
    let mut ins2 = Interns::new();
    ins2.intern_type(u32_desc());
    let opt2 = mk_opt_desc(&mut ins2);
    ins2.intern_type(opt2);
    let p2 = ins2.intern_str("crate_enum_ext::expose_opt");
    let body2 = Body::Function(FnBody {
        item: fn_item_id(41, 1),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: OPT_U32,
            },
            Local {
                role: LocalRole::Argument,
                ty: OPT_U32,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: OPT_U32,
                    },
                    value: Rvalue::Use(Operand {
                        kind: OperandKind::Move(Place {
                            local: LocalId(1),
                            projection: Vec::new(),
                            ty: OPT_U32,
                        }),
                        ty: OPT_U32,
                    }),
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![OPT_U32],
            result: OPT_U32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    });
    let orig2 = make_origins(p2, &body2);
    let item2 = mires_object::item::JsItem::new_jir(
        JsName::new("expose_opt".to_owned()),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::exported(JsName::new("expose_opt".to_owned())),
        "crate_enum_ext::expose_opt".to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem {
            body: body2,
            origins: orig2,
        }),
    );
    let obj2 = write_object(
        &[item2],
        "crate_enum_ext",
        &ObjectIdentity::default(),
        ins2,
        &BTreeMap::new(),
    );

    (obj1, obj2)
}

fn make_unreachable_switch_fn_item(
    crate_id: u64,
    local_hash: u64,
    sym: &str,
    path: &str,
    k0: u32,
    k1: u32,
    interns: &mut Interns,
) -> mires_object::item::JsItem {
    let path_id = interns.intern_str(path);
    let body = Body::Function(FnBody {
        item: fn_item_id(crate_id, local_hash),
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: U32,
            },
            Local {
                role: LocalRole::Argument,
                ty: U32,
            },
        ]),
        blocks: IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Switch {
                    discriminant: copy_local(1),
                    targets: vec![(0, BlockId(1)), (1, BlockId(2))],
                    otherwise: BlockId(3),
                },
            },
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: copy_local(1),
                            right: const_u32(k0),
                        },
                    },
                }],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: copy_local(1),
                            right: const_u32(k1),
                        },
                    },
                }],
                terminator: Terminator::Return,
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Unreachable,
            },
        ]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![U32],
            result: U32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    });
    let origins = make_origins(path_id, &body);
    let name = JsName::new(sym.to_owned());
    mires_object::item::JsItem::new_jir(
        name.clone(),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::exported(name),
        path.to_owned(),
        mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
    )
}

fn make_mixed_streamed_and_retained_dep_obj() -> Vec<u8> {
    let mut interns = Interns::new();
    interns.intern_type(u32_desc());
    // Two functions with `Terminator::Unreachable` force `HoistPreScan::Retain` AND trigger
    // `hoist_consts::run_sparse` unreachable-throw outlining (`$hu_*`) so both
    // `FnLowerMemCache` (`Retained`) and `PrepareApplyMemCache` are exercised on warm rebuilds!
    let ret_a = make_unreachable_switch_fn_item(
        21,
        1,
        "dep_ret_a$h1",
        "crate_dep_mix::dep_ret_a",
        11,
        22,
        &mut interns,
    );
    let ret_b = make_unreachable_switch_fn_item(
        21,
        2,
        "dep_ret_b$h1",
        "crate_dep_mix::dep_ret_b",
        33,
        44,
        &mut interns,
    );
    // Ordinary arithmetic function stays hoist-free (`HoistPreScan::Skip` -> `Streamed`)!
    let stream_a = {
        let path_id = interns.intern_str("crate_dep_mix::dep_stream_a");
        let body = Body::Function(FnBody {
            item: fn_item_id(21, 3),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: copy_local(1),
                            right: const_u32(77),
                        },
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_origins(path_id, &body);
        let name = JsName::new("dep_stream_a$h1".to_owned());
        mires_object::item::JsItem::new_jir(
            name.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(name),
            "crate_dep_mix::dep_stream_a".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        )
    };
    write_object(
        &[ret_a, ret_b, stream_a],
        "crate_dep_mix",
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

#[test]
fn daemon_wave2c_caches_whole_program_b1_hits_opt_streamed_retained_prepare_apply_and_matches_uncached(
) {
    use crate::daemon::LinkCaches;

    for profile in [Profile::ReleaseSpeed, Profile::ReleaseSize] {
        let tag = match profile {
            Profile::ReleaseSpeed => "wave2c_speed",
            Profile::ReleaseSize => "wave2c_size",
            _ => unreachable!(),
        };
        let dir = temp_dir(tag);
        let dep_mix_o = dir.join("dep_mix.o");
        let dep_add_o = dir.join("dep_add.o");
        let app_o = dir.join("app.o");

        fs::write(&dep_mix_o, make_mixed_streamed_and_retained_dep_obj()).expect("write dep_mix.o");
        fs::write(
            &dep_add_o,
            make_add_const_obj(
                TestFnSpec {
                    crate_name: "crate_dep",
                    crate_id: 20,
                    local_hash: 1,
                    sym: "dep_add$h1",
                    debug_path: "crate_dep::dep_add",
                },
                13,
                InlineHint::None,
                Linkage::exported(JsName::new("dep_add$h1".to_owned())),
            ),
        )
        .expect("write dep_add.o");
        fs::write(&app_o, make_multi_fn_app_obj(7, 21, "dep_add$h1")).expect("write app v1");

        let make_opts = |prof: Profile, cdir: Option<PathBuf>| {
            let mut raw = RawOpts::default();
            raw.apply_profile(prof);
            raw.runtime = mires_object::opts::RuntimeMode::None;
            raw.cache_dir = cdir;
            raw.validate().expect("valid opts")
        };
        let cache_dir = dir.join("cache");
        let opts = make_opts(profile, Some(cache_dir.clone()));
        let uncached_opts = make_opts(profile, None);

        let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
            let out_js = dir.join(out_name);
            let manifest = Manifest {
                version: MANIFEST_VERSION,
                crate_name: "crate_app".to_owned(),
                objects: vec![dep_mix_o.clone(), dep_add_o.clone(), app_o.clone()],
                sources: Vec::new(),
                crate_type: "cdylib".to_owned(),
                output: Some(out_js.clone()),
                rlibs: Vec::new(),
                opts: o.clone(),
            };
            assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
            fs::read_to_string(&out_js).expect("read js")
        };

        let caches = LinkCaches::new();

        // 1. Cold build populates `opt_fns`, `fn_lowers`, and `prepare_applies` with exact parity.
        let cold_v1 = link_with("cold_v1.js", &opts, Some(&caches));
        let uncached_v1 = link_with("uncached_v1.js", &uncached_opts, None);
        assert_eq!(cold_v1, uncached_v1, "{tag}: cold v1 != uncached v1");
        assert!(caches.opt_fns.len() > 0, "{tag}: opt_fns populated");
        assert!(caches.fn_lowers.len() > 0, "{tag}: fn_lowers populated");
        assert!(
            caches.prepare_applies.len() > 0,
            "{tag}: prepare_applies populated for retained unreachable-switch items"
        );

        // 2. 1-line leaf edit (`leaf_a$h1`: 7 -> 99) forces WholeProgramB1 miss re-link while
        //    untouched functions across `crate_dep_mix`, `crate_dep`, and `crate_app` hit ALL
        //    THREE Wave 2C caches (`opt_fns`, `fn_lowers` BOTH `Streamed` AND `Retained`, AND
        //    `prepare_applies`) with 100% bit-for-bit parity against an uncached cold build!
        fs::write(&app_o, make_multi_fn_app_obj(99, 21, "dep_add$h1")).expect("write app v2");
        let warm_v2 = link_with("warm_v2.js", &opts, Some(&caches));
        let uncached_v2 = link_with("uncached_v2.js", &uncached_opts, None);
        assert_eq!(
            warm_v2, uncached_v2,
            "{tag}: warm Wave 2C 1-line edit JS must be 100% bit-for-bit identical to uncached v2"
        );
        assert_ne!(
            cold_v1, warm_v2,
            "{tag}: 1-line leaf edit must update output"
        );
        assert!(warm_v2.contains("99"), "{tag}: updated constant 99 missing");

        let opt_stats = caches.opt_fns.stats();
        let lower_stats = caches.fn_lowers.stats();
        let pa_stats = caches.prepare_applies.stats();
        assert!(
            opt_stats.hits > 0,
            "{tag}: expected OptFuncMemCache hits on warm leaf edit, got {opt_stats:?}"
        );
        assert!(
            lower_stats.streamed_hits > 0,
            "{tag}: expected FnLowerMemCache Streamed hits on warm leaf edit, got {lower_stats:?}"
        );
        assert!(
            lower_stats.retained_hits > 0,
            "{tag}: expected FnLowerMemCache Retained hits on warm leaf edit, got {lower_stats:?}"
        );
        assert!(
            pa_stats.hits > 0,
            "{tag}: expected PrepareApplyMemCache hits on warm leaf edit, got {pa_stats:?}"
        );

        // 3. Profile switch on the same `LinkCaches` invalidates cleanly with bit-for-bit parity.
        let alt_profile = match profile {
            Profile::ReleaseSpeed => Profile::ReleaseSize,
            Profile::ReleaseSize => Profile::ReleaseSpeed,
            _ => unreachable!(),
        };
        let alt_opts = make_opts(alt_profile, Some(cache_dir));
        let alt_uncached_opts = make_opts(alt_profile, None);
        let warm_alt = link_with("warm_alt.js", &alt_opts, Some(&caches));
        let uncached_alt = link_with("uncached_alt.js", &alt_uncached_opts, None);
        assert_eq!(
            warm_alt, uncached_alt,
            "{tag}: profile change must invalidate Wave 2C caches cleanly"
        );

        // 4. `LinkCaches::clear()` empties all 3 Wave 2C caches, and telemetry bypass
        //    (`optimization_report`) neither reads nor populates them.
        caches.clear();
        assert_eq!(caches.opt_fns.len(), 0);
        assert_eq!(caches.fn_lowers.len(), 0);
        assert_eq!(caches.prepare_applies.len(), 0);

        let report_opts = opts.with_optimization_report(Some(
            dir.join("wave2c-report.json")
                .to_string_lossy()
                .into_owned(),
        ));
        let report_js = link_with("report.js", &report_opts, Some(&caches));
        assert_eq!(report_js, uncached_v2);
        assert_eq!(
            caches.opt_fns.len(),
            0,
            "{tag}: optimization_report must not populate opt_fns"
        );
        assert_eq!(
            caches.fn_lowers.len(),
            0,
            "{tag}: optimization_report must not populate fn_lowers"
        );
        assert_eq!(
            caches.prepare_applies.len(),
            0,
            "{tag}: optimization_report must not populate prepare_applies"
        );

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end incremental test constructing >1024 padding items to trigger !allow_skip_s3_decode and shifted CGU StrIds"
)]
fn scoped_redecode_of_evicted_fn_removes_stale_prebuilt_func_and_matches_cold_across_str_id_shift()
{
    use crate::daemon::LinkCaches;

    let dir = temp_dir("scoped_redecode_evicted");
    let cache_dir = dir.join("cache");
    let pad_o = dir.join("pad.o");
    let leaf_o = dir.join("leaf.o");
    let app_o = dir.join("app.o");

    // 1,050 tiny exported functions in `crate_pad` guarantee `table.len() > 1024` AND
    // `approx_work_count * 8 < table.len()` when only `crate_app` (2 items) misses in
    // `PartitionOnly` mode, forcing `!allow_skip_s3_decode` to run in Stage 2!
    let pad_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let mut items = Vec::with_capacity(1_050);
        for i in 0..1_050u64 {
            let sym = format!("pad_fn_{i:04}$h1");
            let path = format!("crate_pad::pad_fn_{i:04}");
            let path_id = interns.intern_str(&path);
            let body = Body::Function(FnBody {
                item: fn_item_id(30, i + 1),
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(1),
                                right: const_u32(i as u32),
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Never,
                    },
                },
            });
            let origins = make_origins(path_id, &body);
            let name = JsName::new(sym);
            items.push(mires_object::item::JsItem::new_jir(
                name.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(name),
                path,
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            ));
        }
        write_object(
            &items,
            "crate_pad",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };
    fs::write(&pad_o, pad_bytes).expect("write pad.o");

    // Two distinct non-inlined callees in `crate_leaf`: `target_a$h1` (+111) and `target_b$h1` (+222).
    let leaf_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let mk_target = |local_hash: u64, sym: &str, add: u32, ins: &mut Interns| {
            let path = format!("crate_leaf::{sym}");
            let path_id = ins.intern_str(&path);
            let body = Body::Function(FnBody {
                item: fn_item_id(31, local_hash),
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(1),
                                right: const_u32(add),
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Never,
                    },
                },
            });
            let origins = make_origins(path_id, &body);
            let name = JsName::new(sym.to_owned());
            mires_object::item::JsItem::new_jir(
                name.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(name),
                path,
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            )
        };
        let a = mk_target(1, "target_a$h1", 111, &mut interns);
        let b = mk_target(2, "target_b$h1", 222, &mut interns);
        write_object(
            &[a, b],
            "crate_leaf",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };
    fs::write(&leaf_o, leaf_bytes).expect("write leaf.o");

    // `crate_app` holds TWO functions in the same CGU:
    // - `untouched_caller$h1` ALWAYS calls `target_a$h1`.
    // - `edited_sibling$h1` changes from v1 -> v2, AND in v2 we swap the interning order of
    //   `"target_b$h1"` vs `"target_a$h1"` so `target_a$h1`'s old `StrId` now points to
    //   `"target_b$h1"`! If `!allow_skip_s3_decode` failed to remove `untouched_caller$h1` from
    //   `prebuilt_funcs`, the stale v1 `VerifiedFunc<PreAbi>` would emit a call to `target_b$h1`!
    let build_app = |sibling_add: u32, swap_str_ids: bool| -> Vec<u8> {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let (target_a_sym, target_b_sym) = if swap_str_ids {
            let b = interns.intern_str("target_b$h1");
            let a = interns.intern_str("target_a$h1");
            (a, b)
        } else {
            let a = interns.intern_str("target_a$h1");
            let b = interns.intern_str("target_b$h1");
            (a, b)
        };
        let _ = target_b_sym;

        let untouched_path = interns.intern_str("crate_app::untouched_caller");
        let untouched_body = Body::Function(FnBody {
            item: fn_item_id(32, 1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(31, 1),
                            link_name: target_a_sym,
                        }),
                        arguments: vec![copy_local(1)],
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let untouched_origins = make_origins(untouched_path, &untouched_body);
        let untouched_name = JsName::new("untouched_caller$h1".to_owned());
        let untouched_item = mires_object::item::JsItem::new_jir(
            untouched_name.clone(),
            ItemKind::Fn,
            BTreeSet::from([JsName::new("target_a$h1".to_owned())]),
            Vec::new(),
            Linkage::exported(untouched_name),
            "crate_app::untouched_caller".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: untouched_body,
                origins: untouched_origins,
            }),
        );

        let edited_path = interns.intern_str("crate_app::edited_sibling");
        let edited_body = Body::Function(FnBody {
            item: fn_item_id(32, 2),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: copy_local(1),
                            right: const_u32(sibling_add),
                        },
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let edited_origins = make_origins(edited_path, &edited_body);
        let edited_name = JsName::new("edited_sibling$h1".to_owned());
        let edited_item = mires_object::item::JsItem::new_jir(
            edited_name.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(edited_name),
            "crate_app::edited_sibling".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: edited_body,
                origins: edited_origins,
            }),
        );

        // Include 8 extra untouched sibling functions in `crate_app` so `crate_app` has >= 8 items
        // (engaging Stage 1a `REPR_MICRO_SHARD_MIN_ITEMS`), keeping `untouched_caller$h1` in an
        // untouched micro-shard so Stage 1a leaves it `LinkJir::Encoded` and Stage 1c hydrates it
        // from `PreAbiFuncMemCache` into `LinkJir::EvictedFn` + `prebuilt_funcs`!
        let mut app_items = vec![untouched_item, edited_item];
        for i in 0..8u64 {
            let sym = format!("app_pad_{i}$h1");
            let path = format!("crate_app::app_pad_{i}");
            let path_id = interns.intern_str(&path);
            let body = Body::Function(FnBody {
                item: fn_item_id(32, 100 + i),
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(1),
                                right: const_u32(i as u32 + 1),
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Never,
                    },
                },
            });
            let origins = make_origins(path_id, &body);
            let name = JsName::new(sym);
            app_items.push(mires_object::item::JsItem::new_jir(
                name.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(name),
                path,
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            ));
        }

        write_object(
            &app_items,
            "crate_app",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let make_opts = |cdir: Option<PathBuf>| {
        let mut raw = RawOpts::default();
        raw.apply_profile(Profile::ReleaseFast);
        raw.runtime = mires_object::opts::RuntimeMode::None;
        raw.cache_dir = cdir;
        raw.validate().expect("valid ReleaseFast opts")
    };
    let warm_opts = make_opts(Some(cache_dir.clone()));
    let cold_opts = make_opts(None);
    let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
        let out_js = dir.join(out_name);
        let manifest = Manifest {
            version: MANIFEST_VERSION,
            crate_name: "crate_app".to_owned(),
            objects: vec![pad_o.clone(), leaf_o.clone(), app_o.clone()],
            sources: Vec::new(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_js.clone()),
            rlibs: Vec::new(),
            opts: o.clone(),
        };
        assert_eq!(crate::link::run_with_caches(&manifest, None, caches), 0);
        fs::read_to_string(&out_js).expect("read js")
    };

    let caches = LinkCaches::new();
    // 1. Cold v1 populates disk `.part` cache for all 3 crates + daemon `pre_abi_fns` RAM cache.
    fs::write(&app_o, build_app(5, false)).expect("write app v1");
    let warm_v1 = link_with("warm_v1.js", &warm_opts, Some(&caches));
    let cold_v1 = link_with("cold_v1.js", &cold_opts, None);
    assert_eq!(warm_v1, cold_v1);
    assert!(
        caches.pre_abi_fns.len() > 0,
        "Run 1 must populate PreAbiFuncMemCache"
    );

    // Ensure `untouched_caller$h1` and `edited_sibling$h1` lie in distinct Stage 1a repr
    // micro-shards (`Hash128::of(name) & 63`).
    assert_ne!(
        mires_object::jir::hash::Hash128::of(b"untouched_caller$h1").lo & 63,
        mires_object::jir::hash::Hash128::of(b"edited_sibling$h1").lo & 63,
        "fixture requires untouched_caller and edited_sibling in distinct repr micro-shards"
    );

    // 2. Warm v2 edits `edited_sibling$h1` and swaps `StrId`s for `target_a$h1`/`target_b$h1`.
    //    Clear `item_heap_facts` while retaining `phase_c_analyses` (Stage 1a repr micro-shards)
    //    and `pre_abi_fns` so Stage 1c hydrates `untouched_caller$h1` directly into
    //    `LinkJir::EvictedFn` + `prebuilt_funcs` (carrying v1's old `StrId`s!). Then Stage 2
    //    hits `crate_pad` (1,050 items) and `crate_leaf` from disk cache, misses ONLY `crate_app`
    //    (10 items -> `10 * 8 < 1062` -> `!allow_skip_s3_decode`!), re-decodes
    //    `untouched_caller$h1` with v2's shifted `Interns`, and MUST remove its stale entry from
    //    `prebuilt_funcs` so it calls `target_a$h1` and matches cold v2 bit-for-bit!
    caches.item_heap_facts.clear();
    let app_v2 = build_app(9, true);
    // Non-vacuity proof: verify Stage 1 leaves `untouched_caller$h1` hydrated as
    // `LinkJir::EvictedFn` with a cached entry in `plan.prebuilt_funcs` (carrying v1's `StrId`s)!
    {
        let pad_bytes_check = fs::read(&pad_o).expect("read pad.o");
        let leaf_bytes_check = fs::read(&leaf_o).expect("read leaf.o");
        let dcx_s1 = Sink::new();
        let (mut s1_table, s1_reach) =
            read_items_table(&[&pad_bytes_check, &leaf_bytes_check, &app_v2]);
        let part_cache = crate::link::partition::cache::PartitionCache::new(cache_dir);
        let plan = crate::link::thin_lto::stage1::solve_stage1_with_cgu(
            &mut s1_table,
            crate::link::thin_lto::stage1::Stage1RunInput {
                dcx: &dcx_s1,
                reachable: &s1_reach,
                opts: &warm_opts,
                devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
                bigint_prefix: None,
                cgu_map: &crate::link::partition::CguPartitionMap::default(),
                cache: Some(&part_cache),
                ram_caches: Some(&caches),
            },
            &NoopStage1Lowerer,
        );
        assert!(
            matches!(
                s1_table["untouched_caller$h1"].jir,
                crate::item::LinkJir::EvictedFn { .. }
            ),
            "Stage 1c must hydrate untouched_caller$h1 into LinkJir::EvictedFn from PreAbiFuncMemCache"
        );
        assert!(
            plan.prebuilt_funcs.contains_key("untouched_caller$h1"),
            "Stage 1c must populate plan.prebuilt_funcs for EvictedFn untouched_caller$h1"
        );
        assert_eq!(
            plan.b1_plan,
            crate::link::thin_lto::stage1::ThinLtoB1Plan::PartitionOnly,
            "fixture must stay in PartitionOnly so Stage 2 runs !allow_skip_s3_decode"
        );
        // Re-clear `item_heap_facts` so the real end-to-end Run 2 below exercises the exact same
        // Stage 1c `EvictedFn` hydration path!
        caches.item_heap_facts.clear();
    }
    fs::write(&app_o, &app_v2).expect("write app v2");
    let warm_v2 = link_with("warm_v2.js", &warm_opts, Some(&caches));
    let cold_v2 = link_with("cold_v2.js", &cold_opts, None);
    assert_eq!(
        warm_v2, cold_v2,
        "scoped re-decode of EvictedFn across shifted StrIds must match cold v2 bit-for-bit"
    );
    // Double-check `untouched_caller$h1` actually calls `target_a$h1` (not swapped `target_b$h1`)!
    assert!(
        warm_v2.contains("target_a$h1"),
        "re-decoded untouched_caller must still call target_a$h1"
    );

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

#[test]
fn partition_only_partial_hit_preserves_pre_splice_s2_refs_for_hit_inline_imports_and_matches_cold()
{
    let dir = temp_dir("part_only_pre_splice_refs");
    let cache_dir = dir.join("cache");
    let leaf_o = dir.join("leaf.o");
    let mid_o = dir.join("mid.o");
    let app_o = dir.join("app.o");

    // `crate_leaf`: tiny `InlineHint::Always` leaf (`x + 7`).
    let leaf_bytes = make_add_const_obj(
        TestFnSpec {
            crate_name: "crate_leaf",
            crate_id: 40,
            local_hash: 1,
            sym: "leaf_callee$h1",
            debug_path: "crate_leaf::leaf_callee",
        },
        7,
        InlineHint::Always,
        Linkage::exported(JsName::new("leaf_callee$h1".to_owned())),
    );
    fs::write(&leaf_o, &leaf_bytes).expect("write leaf.o");

    // `crate_mid`: `InlineHint::Always` wrapper calling `leaf_callee$h1` and adding 10.
    // When `crate_mid` is lowered on Run 1, `leaf_callee$h1` is inlined into `mid_inline$h1`,
    // so `crate_mid`'s cached `item_cache.refs` DROPS `leaf_callee$h1`!
    let mid_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let leaf_sym = interns.intern_str("leaf_callee$h1");
        let path_id = interns.intern_str("crate_mid::mid_inline");
        let body = Body::Function(FnBody {
            item: fn_item_id(41, 1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(40, 1),
                            link_name: leaf_sym,
                        }),
                        arguments: vec![copy_local(1)],
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(2),
                                right: const_u32(10),
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Always,
                },
            },
        });
        let origins = make_origins(path_id, &body);
        let name = JsName::new("mid_inline$h1".to_owned());
        let js_item = mires_object::item::JsItem::new_jir(
            name.clone(),
            ItemKind::Fn,
            BTreeSet::from([JsName::new("leaf_callee$h1".to_owned())]),
            Vec::new(),
            Linkage::exported(name),
            "crate_mid::mid_inline".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_mid",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };
    fs::write(&mid_o, &mid_bytes).expect("write mid.o");

    let build_app = |extra_add: u32| -> Vec<u8> {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let mid_sym = interns.intern_str("mid_inline$h1");
        let path_id = interns.intern_str("crate_app::app_entry");
        let body = Body::Function(FnBody {
            item: fn_item_id(42, 1),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: fn_item_id(41, 1),
                            link_name: mid_sym,
                        }),
                        arguments: vec![copy_local(1)],
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(2),
                                right: const_u32(extra_add),
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_origins(path_id, &body);
        let name = JsName::new("app_entry$h1".to_owned());
        let js_item = mires_object::item::JsItem::new_jir(
            name.clone(),
            ItemKind::Fn,
            BTreeSet::from([JsName::new("mid_inline$h1".to_owned())]),
            Vec::new(),
            Linkage::exported(name),
            "crate_app::app_entry".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_app",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let make_opts = |cdir: Option<PathBuf>| {
        let mut raw = RawOpts::default();
        raw.apply_profile(Profile::ReleaseFast);
        raw.runtime = mires_object::opts::RuntimeMode::None;
        raw.cache_dir = cdir;
        raw.validate().expect("valid ReleaseFast opts")
    };
    let warm_opts = make_opts(Some(cache_dir));
    let cold_opts = make_opts(None);
    let link_with = |out_name: &str, o: &Opts| -> String {
        let out_js = dir.join(out_name);
        let manifest = Manifest {
            version: MANIFEST_VERSION,
            crate_name: "crate_app".to_owned(),
            objects: vec![leaf_o.clone(), mid_o.clone(), app_o.clone()],
            sources: Vec::new(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_js.clone()),
            rlibs: Vec::new(),
            opts: o.clone(),
        };
        assert_eq!(crate::link::run_with_caches(&manifest, None, None), 0);
        fs::read_to_string(&out_js).expect("read js")
    };

    // 1. Cold v1 populates `.part` cache for all 3 crates.
    let app_v1 = build_app(1);
    fs::write(&app_o, &app_v1).expect("write app v1");
    let warm_v1 = link_with("warm_v1.js", &warm_opts);
    let cold_v1 = link_with("cold_v1.js", &cold_opts);
    assert_eq!(warm_v1, cold_v1);

    // 2. Warm v2 edits ONLY `crate_app`: `crate_mid` hits `.part` cache (post-lowering
    //    `item_cache.refs` dropped `leaf_callee$h1`!) while `crate_app` misses and imports
    //    `mid_inline$h1`. `PreSpliceHitRefsGuard` restores pre-splice S2 refs during miss
    //    lowering so `leaf_callee$h1` is still decoded/indexed, then restores post-lowering refs.
    let app_v2 = build_app(99);
    fs::write(&app_o, &app_v2).expect("write app v2");
    let warm_v2 = link_with("warm_v2.js", &warm_opts);
    let cold_v2 = link_with("cold_v2.js", &cold_opts);
    assert_eq!(
        warm_v2, cold_v2,
        "PartitionOnly partial hit must match cold v2 bit-for-bit"
    );

    // Verify post-compile table state directly: `mid_inline$h1` hit cache AND its post-lowering
    // `refs` were restored on guard drop (without leaking pre-splice `leaf_callee$h1`).
    let dcx_check = Sink::new();
    let (mut warm_table, warm_reach) = read_items_table(&[&leaf_bytes, &mid_bytes, &app_v2]);
    let _run = crate::link::compile::run(&dcx_check, &mut warm_table, &warm_reach, &warm_opts);
    assert_eq!(dcx_check.errors(), 0);
    assert!(
        !warm_table["mid_inline$h1"].refs.contains("leaf_callee$h1"),
        "PreSpliceHitRefsGuard must swap post-lowering cached refs back onto hit items after miss lowering"
    );

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end 2-run incremental Static newtype-erasure test hitting Stage 1a repr and Stage 1c item_heap_facts"
)]
fn incremental_rebuild_with_cached_stage1_static_newtype_aggregate_specializes_and_matches_cold() {
    use crate::daemon::LinkCaches;
    use mires_object::jir::semantic::{ConstTree, StaticBody};
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, NominalAbi, PinnedBoundary, StructMeta,
    };

    const WRAP_TY: TypeId = TypeId(20);

    let dir = temp_dir("static_newtype_agg");
    let cache_dir = dir.join("cache");
    let app_o = dir.join("app.o");

    // Build a crate CGU with:
    // - `struct Wrap(u32)` (erased by `enum_repr.newtype_erasures` to `Integer(u32)`),
    // - an untouched `Static` `MY_WRAP_STATIC` initialized with `ConstTree::Aggregate([Scalar(42)])`,
    // - an exported `app_entry$h1` referencing `MY_WRAP_STATIC` whose return constant changes v1 -> v2.
    let build_app = |entry_add: u32| -> Vec<u8> {
        let mut interns = Interns::new();
        interns.intern_type(u32_desc());
        let wrap_name = interns.intern_str("Wrap");
        let f0_name = interns.intern_str("0");
        let mut wrap_js = JsFacts::plain(WRAP_TY);
        wrap_js.is_indirect = true;
        wrap_js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id: WRAP_TY,
            name: Some(wrap_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 50,
                    local_hash: 100,
                },
                kind: AdtKind::Struct {
                    name: wrap_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f0_name),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: wrap_js,
        });

        let static_path = interns.intern_str("crate_app::MY_WRAP_STATIC");
        let static_body = Body::Static(StaticBody {
            item: fn_item_id(50, 1),
            ty: WRAP_TY,
            init: ConstTree::Aggregate(vec![ConstTree::Scalar {
                bits: 42,
                width: IntWidth::W32,
            }]),
            mutable: false,
        });
        let static_origins = OriginTable::empty(static_path);
        let static_name = JsName::new("MY_WRAP_STATIC$h1".to_owned());
        let static_item = mires_object::item::JsItem::new_jir(
            static_name,
            ItemKind::Static,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_app::MY_WRAP_STATIC".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: static_body,
                origins: static_origins,
            }),
        );

        let entry_path = interns.intern_str("crate_app::app_entry");
        let entry_body = Body::Function(FnBody {
            item: fn_item_id(50, 2),
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Binary {
                            op: BinaryOp::Add,
                            left: copy_local(1),
                            right: const_u32(entry_add),
                        },
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let entry_origins = make_origins(entry_path, &entry_body);
        let entry_name = JsName::new("app_entry$h1".to_owned());
        let entry_item = mires_object::item::JsItem::new_jir(
            entry_name.clone(),
            ItemKind::Fn,
            BTreeSet::from([JsName::new("MY_WRAP_STATIC$h1".to_owned())]),
            Vec::new(),
            Linkage::exported(entry_name),
            "crate_app::app_entry".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: entry_body,
                origins: entry_origins,
            }),
        );

        // Include 8 extra untouched helper functions in `crate_app` so `crate_app` has >= 8 items
        // (engaging Stage 1a `REPR_MICRO_SHARD_MIN_ITEMS`), keeping `MY_WRAP_STATIC$h1` in an
        // untouched Stage 1a micro-shard AND hitting Stage 1c `item_heap_facts` so it stays
        // `LinkJir::Encoded { linked_interns: None }` through ALL of Stage 1 on Run 2!
        let mut items = vec![static_item, entry_item];
        for i in 0..8u64 {
            let sym = format!("static_pad_{i}$h1");
            let path = format!("crate_app::static_pad_{i}");
            let path_id = interns.intern_str(&path);
            let body = Body::Function(FnBody {
                item: fn_item_id(50, 200 + i),
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_local(1),
                                right: const_u32(i as u32 + 1),
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Never,
                    },
                },
            });
            let origins = make_origins(path_id, &body);
            let name = JsName::new(sym);
            items.push(mires_object::item::JsItem::new_jir(
                name.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(name),
                path,
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            ));
        }

        write_object(
            &items,
            "crate_app",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let make_opts = |cdir: Option<PathBuf>| {
        let mut raw = RawOpts::default();
        raw.apply_profile(Profile::ReleaseFast);
        raw.runtime = mires_object::opts::RuntimeMode::None;
        raw.cache_dir = cdir;
        raw.validate().expect("valid ReleaseFast opts")
    };
    let warm_opts = make_opts(Some(cache_dir.clone()));
    let cold_opts = make_opts(None);
    let link_with = |out_name: &str, o: &Opts, caches: Option<&LinkCaches>| -> String {
        let out_js = dir.join(out_name);
        let manifest = Manifest {
            version: MANIFEST_VERSION,
            crate_name: "crate_app".to_owned(),
            objects: vec![app_o.clone()],
            sources: Vec::new(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_js.clone()),
            rlibs: Vec::new(),
            opts: o.clone(),
        };
        assert_eq!(
            crate::link::run_with_caches(&manifest, None, caches),
            0,
            "link `{out_name}` must succeed without constant aggregate/Integer type mismatch"
        );
        fs::read_to_string(&out_js).expect("read js")
    };

    let caches = LinkCaches::new();

    // 1. Cold v1: erases `Wrap(u32)` -> `Integer(u32)` and populates BOTH Stage 1a repr cache
    //    and Stage 1c `item_heap_facts` cache for `MY_WRAP_STATIC$h1`.
    let v1_bytes = build_app(10);
    fs::write(&app_o, &v1_bytes).expect("write app v1");
    let warm_v1 = link_with("warm_v1.js", &warm_opts, Some(&caches));
    let cold_v1 = link_with("cold_v1.js", &cold_opts, None);
    assert_eq!(warm_v1, cold_v1);
    assert!(
        caches.item_heap_facts.len() > 0,
        "Run 1 must populate item_heap_facts RAM cache"
    );

    // Confirm Stage 1 actually erased `Wrap(u32)` into `enum_repr.newtype_erasures` and that
    // `MY_WRAP_STATIC$h1` lowered to a plain integer scalar (`42`) rather than an aggregate object!
    {
        let dcx = Sink::new();
        let (mut check_table, check_reach) = read_items_table(&[&v1_bytes]);
        let _ = crate::link::compile::run(&dcx, &mut check_table, &check_reach, &cold_opts);
        assert_eq!(dcx.errors(), 0);
        let static_js = &check_table["MY_WRAP_STATIC$h1"].js;
        assert!(
            static_js.contains("42") && !static_js.contains('{'),
            "Wrap(u32) must be newtype-erased so MY_WRAP_STATIC$h1 lowers to scalar 42, got: {static_js}"
        );
    }

    // Ensure `MY_WRAP_STATIC$h1` and `app_entry$h1` sit in distinct Stage 1a repr micro-shards!
    assert_ne!(
        mires_object::jir::hash::Hash128::of(b"MY_WRAP_STATIC$h1").lo & 63,
        mires_object::jir::hash::Hash128::of(b"app_entry$h1").lo & 63,
        "fixture requires MY_WRAP_STATIC and app_entry in distinct repr micro-shards"
    );

    // 2. Warm v2: edit ONLY `app_entry$h1` (`10 -> 20`). `MY_WRAP_STATIC$h1` hits BOTH Stage 1a
    //    repr micro-shard AND Stage 1c `item_heap_facts`, staying `LinkJir::Encoded` throughout
    //    Stage 1. Stage 1c MUST NOT specialize or insert it into `specialized_items`; Stage 2
    //    MUST decode and specialize BOTH its `linked_interns` AND its `ConstTree::Aggregate`,
    //    lowering cleanly and matching cold v2 bit-for-bit!
    let v2_bytes = build_app(20);
    // Non-vacuity proof: run Stage 1 directly against warm `caches` and assert `MY_WRAP_STATIC$h1`
    // stayed `LinkJir::Encoded { linked_interns: None }` AND was NOT added to `specialized_items`!
    {
        let dcx_s1 = Sink::new();
        let (mut s1_table, s1_reach) = read_items_table(&[&v2_bytes]);
        let part_cache = crate::link::partition::cache::PartitionCache::new(cache_dir.clone());
        let plan = crate::link::thin_lto::stage1::solve_stage1_with_cgu(
            &mut s1_table,
            crate::link::thin_lto::stage1::Stage1RunInput {
                dcx: &dcx_s1,
                reachable: &s1_reach,
                opts: &warm_opts,
                devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
                bigint_prefix: None,
                cgu_map: &crate::link::partition::CguPartitionMap::default(),
                cache: Some(&part_cache),
                ram_caches: Some(&caches),
            },
            &NoopStage1Lowerer,
        );
        assert!(
            plan.enum_repr.newtype_erasures.contains_key(&WRAP_TY),
            "Stage 1 must erase Wrap(u32) -> u32"
        );
        assert!(
            matches!(
                s1_table["MY_WRAP_STATIC$h1"].jir,
                crate::item::LinkJir::Encoded {
                    linked_interns: None,
                    ..
                }
            ),
            "MY_WRAP_STATIC$h1 must stay undecoded LinkJir::Encoded {{ linked_interns: None }} after Stage 1"
        );
        assert!(
            !plan.specialized_items.contains("MY_WRAP_STATIC$h1"),
            "undecoded LinkJir::Encoded Static MUST NOT be inserted into specialized_items in Stage 1"
        );
    }
    fs::write(&app_o, &v2_bytes).expect("write app v2");
    let warm_v2 = link_with("warm_v2.js", &warm_opts, Some(&caches));
    let cold_v2 = link_with("cold_v2.js", &cold_opts, None);
    assert_eq!(
        warm_v2, cold_v2,
        "incremental Static newtype-erased rebuild must match cold v2 bit-for-bit"
    );

    // Also verify on a direct table run with warm `caches` that `MY_WRAP_STATIC$h1` lowers with
    // zero errors and matches cold `MY_WRAP_STATIC$h1` JS!
    {
        let dcx_w = Sink::new();
        let (mut w_table, w_reach) = read_items_table(&[&v2_bytes]);
        let _ = crate::link::compile::run_thin_lto_lane(
            &dcx_w,
            &mut w_table,
            &w_reach,
            &warm_opts,
            crate::link::DevirtWorldPolicy::WholeProgram,
            Some(&cache_dir),
            &crate::link::partition::CguPartitionMap::default(),
            Some(&caches),
        );
        assert_eq!(dcx_w.errors(), 0);
        assert!(
            w_table["MY_WRAP_STATIC$h1"].js.contains("42")
                && !w_table["MY_WRAP_STATIC$h1"].js.contains('{'),
            "warm MY_WRAP_STATIC$h1 must lower to scalar 42, got: {}",
            w_table["MY_WRAP_STATIC$h1"].js
        );
    }

    fs::remove_dir_all(&dir).expect("clean temp dir");
}

struct NoopStage1Lowerer;

impl super::ThinLtoLowerer for NoopStage1Lowerer {
    fn probe_stage1_fat_str(
        &self,
        _input: super::ThinLtoStrProvProbeInput<'_>,
    ) -> Option<Vec<BTreeSet<JsName>>> {
        None
    }

    fn analyze_stage1_fat_str(
        &self,
        _table: &BTreeMap<JsName, LinkItem>,
        _live: &BTreeSet<JsName>,
        _offered_names: &[JsName],
        _fold_unused_panic_hook: bool,
        _opts: &Opts,
        _prebuilt_funcs: &mut super::PreAbiFuncMap,
    ) -> super::ThinLtoStrProvAnalysis {
        super::ThinLtoStrProvAnalysis {
            fat_str: false,
            string_provenance_observed: false,
            witnesses: Vec::new(),
        }
    }

    fn build_indexes(
        &self,
        _input: super::ThinLtoIndexInput<'_>,
    ) -> (
        crate::lower::js::host::ItemIndex,
        crate::lower::js::host::DropGlueIndex,
        crate::lower::js::unsize::VtableIndex,
        crate::lower::js::host::VecOobAssertIndex,
    ) {
        unreachable!("NoopStage1Lowerer is only used for Stage 1 probes")
    }

    fn build_funcs(
        &self,
        _table: &BTreeMap<JsName, LinkItem>,
        _names: &[JsName],
        _env: &super::ThinLtoLowerEnv<'_>,
    ) -> super::PreAbiFuncMap {
        unreachable!("NoopStage1Lowerer is only used for Stage 1 probes")
    }

    fn screen_partition_abi(
        &self,
        _table: &BTreeMap<JsName, LinkItem>,
        _funcs: &super::PreAbiFuncMap,
        _env: &super::ThinLtoLowerEnv<'_>,
        _candidate: &crate::plan::abi_flat::AbiPlan,
    ) -> crate::plan::abi_flat::AbiPlan {
        unreachable!("NoopStage1Lowerer is only used for Stage 1 probes")
    }

    fn lower_miss_batch(
        &self,
        _input: super::ThinLtoLowerBatchInput<'_>,
    ) -> super::ThinLtoLowerBatchOutput {
        unreachable!("NoopStage1Lowerer is only used for Stage 1 probes")
    }
}
