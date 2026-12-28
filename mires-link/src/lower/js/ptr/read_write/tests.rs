use std::num::NonZeroU64;

use mires_jir_ssa::repr::{
    BlockTarget, Carrier, Func, Op, OpKind, Proj, RBlock, RBlockId, RTerm, Root, SwitchCase,
    ValueDef, ValueId,
};
use mires_jsast::jsast::{self, Expr, Stmt};
use mires_object::index_vec::IndexVec;
use mires_object::item::{ItemSummary, JsName};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody, ItemId,
    Signature,
};
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
    TypeDescriptor, TypeId, TypeKind,
};
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::{HeapPlan, World2Mode};
use crate::lower::js::{host, shim_call, unsize, JsCx};
use crate::lower::plan::Plan;
use crate::lower::LowerInput;
use crate::opts::{OptimizerConfig, Opts, Profile};

fn mk_desc(
    id: u128,
    kind: TypeKind,
    size: u64,
    pointer_form: Option<PointerForm>,
) -> TypeDescriptor {
    let tid = TypeId(id);
    let int = match kind {
        TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
        _ => None,
    };
    TypeDescriptor {
        id: tid,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            peeled: tid,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: false,
            shape: if let Some(__v) = int {
                mires_object::jir::types::JsShape::Int(__v)
            } else if let Some(__v) = pointer_form {
                mires_object::jir::types::JsShape::Pointer(__v)
            } else {
                mires_object::jir::types::JsShape::Plain
            },
            is_freeze: false,
        },
    }
}

fn mk_struct_desc(
    id: u128,
    hash: u64,
    name: StrId,
    fields: Vec<(StrId, TypeId, u64)>,
    size: u64,
) -> TypeDescriptor {
    let tid = TypeId(id);
    let field_descs: Vec<FieldDescriptor> = fields
        .into_iter()
        .map(|(fname, ty, offset)| FieldDescriptor {
            key: FieldKey::Name(fname),
            ty,
            offset,
        })
        .collect();
    TypeDescriptor {
        id: tid,
        name: Some(name),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 42,
                local_hash: hash,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name,
                fields: mires_object::index_vec::IndexVec::from(field_descs),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: false,
            peeled: tid,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    }
}

fn vdef(ty: TypeId) -> ValueDef {
    ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    }
}

fn mk_op(result: Option<u32>, kind: OpKind) -> Op {
    Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    }
}

fn abi(parameters: u16) -> AbiSignature {
    AbiSignature {
        parameters,
        ..AbiSignature::default()
    }
}

fn const_i32(n: i32) -> OpKind {
    OpKind::Const(ConstTree::Scalar {
        bits: (n as u32) as u128,
        width: mires_object::jir::types::IntWidth::W32,
    })
}

fn const_u32(n: u32) -> OpKind {
    OpKind::Const(ConstTree::Scalar {
        bits: u128::from(n),
        width: mires_object::jir::types::IntWidth::W32,
    })
}

fn lower_test_fn(
    interns: &Interns,
    opts: &Opts,
    heap: Option<&HeapPlan>,
    name: &str,
    func: &Func,
) -> String {
    let body = Body::Function(FnBody {
        item: func.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let summary = ItemSummary::synthetic_available(JsName::from(name), None);
    let js_name = JsName::new(name.to_owned());
    let items = host::ItemIndex::new();
    let vtables = unsize::VtableIndex::new();
    let _plans_1 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: ByteViewPlan::RawByteDerefs,
        heap: heap.unwrap_or(&crate::analysis::heap::DEFAULT_HEAP_PLAN),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns,
        table: &interns.types,
        opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_1,
        ascii: None,
    };
    let verified = func
        .clone()
        .into_verified::<crate::jir::repr::AnyStage>(input.table)
        .expect("valid test func");
    jsast::stmt_to_string(
        &crate::lower::lower_func_probe(&input, &verified)
            .expect("lower")
            .decl,
    )
}

fn run_node_script(script: &str) {
    let out = test_node::run(test_node::Node::Stdin(script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout),
    );
}

struct OffsetChainFixture {
    interns: Interns,
    sym_read: StrId,
    sym_write: StrId,
    sym_arith_off: StrId,
    t_unit: TypeId,
    t_u16: TypeId,
    t_i16: TypeId,
    t_u32: TypeId,
    t_i32: TypeId,
    t_u64: TypeId,
    t_i64: TypeId,
    t_ptr_u8: TypeId,
    t_ptr_u32: TypeId,
    t_ptr_u64: TypeId,
}

impl OffsetChainFixture {
    fn new() -> Self {
        let mut interns = Interns::new();
        let sym_read = interns.intern_str("read_via_copy");
        let sym_write = interns.intern_str("write_via_move");
        let sym_arith_off = interns.intern_str("arith_offset");

        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_u16 = TypeId(3);
        let t_i16 = TypeId(4);
        let t_u32 = TypeId(5);
        let t_i32 = TypeId(6);
        let t_u64 = TypeId(7);
        let t_i64 = TypeId(8);
        let t_ptr_u8 = TypeId(9);
        let t_ptr_u32 = TypeId(12);
        let t_ptr_u64 = TypeId(14);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, None));
        for (id, signed, width, size) in [
            (2, false, IntWidth::W8, 1),
            (3, false, IntWidth::W16, 2),
            (4, true, IntWidth::W16, 2),
            (5, false, IntWidth::W32, 4),
            (6, true, IntWidth::W32, 4),
            (7, false, IntWidth::W64, 8),
            (8, true, IntWidth::W64, 8),
        ] {
            interns
                .types
                .insert(mk_desc(id, TypeKind::Integer { signed, width }, size, None));
        }
        for (id, pointee) in [
            (9, t_u8),
            (10, t_u16),
            (11, t_i16),
            (12, t_u32),
            (13, t_i32),
            (14, t_u64),
            (15, t_i64),
        ] {
            interns.types.insert(mk_desc(
                id,
                TypeKind::RawPointer {
                    pointee,
                    mutable: true,
                },
                4,
                Some(PointerForm::Slot),
            ));
        }

        Self {
            interns,
            sym_read,
            sym_write,
            sym_arith_off,
            t_unit,
            t_u16,
            t_i16,
            t_u32,
            t_i32,
            t_u64,
            t_i64,
            t_ptr_u8,
            t_ptr_u32,
            t_ptr_u64,
        }
    }

    fn build_bucket_read(&self) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 41,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![self.t_ptr_u8, self.t_i32],
                result: self.t_u32,
                abi: abi(2),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(self.t_ptr_u8),
                vdef(self.t_i32),
                vdef(self.t_ptr_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_i32),
                vdef(self.t_ptr_u32),
                vdef(self.t_u32),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: self.t_ptr_u8,
                            to: self.t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(2),
                            r: ValueId(1),
                            ty: self.t_ptr_u32,
                        },
                    ),
                    mk_op(Some(4), const_i32(-1)),
                    mk_op(
                        Some(5),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(4),
                            ty: self.t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(6),
                        OpKind::Intrinsic {
                            name: self.sym_read,
                            types: vec![self.t_u32],
                            fallback: None,
                            args: vec![ValueId(5)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(6))),
            }]),
        }
    }

    fn build_bucket_write(&self) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 41,
                    local_hash: 2,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![self.t_ptr_u8, self.t_i32, self.t_u32],
                result: self.t_unit,
                abi: abi(3),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(self.t_ptr_u8),
                vdef(self.t_i32),
                vdef(self.t_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_i32),
                vdef(self.t_ptr_u32),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: self.t_ptr_u8,
                            to: self.t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(1),
                            ty: self.t_ptr_u32,
                        },
                    ),
                    mk_op(Some(5), const_i32(-1)),
                    mk_op(
                        Some(6),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(4),
                            r: ValueId(5),
                            ty: self.t_ptr_u32,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: self.sym_write,
                            types: vec![self.t_u32],
                            fallback: None,
                            args: vec![ValueId(6), ValueId(2)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Return(None),
            }]),
        }
    }

    fn build_named_cast_rw(&self) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 41,
                    local_hash: 3,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![self.t_ptr_u8, self.t_i32, self.t_i32],
                result: self.t_u32,
                abi: abi(3),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(self.t_ptr_u8),
                vdef(self.t_i32),
                vdef(self.t_i32),
                vdef(self.t_ptr_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_i32),
                vdef(self.t_ptr_u32),
                vdef(self.t_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_i32),
                vdef(self.t_ptr_u32),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: self.t_ptr_u8,
                            to: self.t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(1),
                            ty: self.t_ptr_u32,
                        },
                    ),
                    mk_op(Some(5), const_i32(-1)),
                    mk_op(
                        Some(6),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(4),
                            r: ValueId(5),
                            ty: self.t_ptr_u32,
                        },
                    ),
                    mk_op(Some(7), OpKind::Deref(ValueId(6))),
                    mk_op(
                        Some(8),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(2),
                            ty: self.t_ptr_u32,
                        },
                    ),
                    mk_op(Some(9), const_i32(-1)),
                    mk_op(
                        Some(10),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(8),
                            r: ValueId(9),
                            ty: self.t_ptr_u32,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(10),
                            v: ValueId(7),
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(7))),
            }]),
        }
    }

    fn build_wrap_u64(&self) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 41,
                    local_hash: 4,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![self.t_ptr_u8, self.t_i32],
                result: self.t_u64,
                abi: abi(2),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(self.t_ptr_u8),
                vdef(self.t_i32),
                vdef(self.t_ptr_u64),
                vdef(self.t_ptr_u64),
                vdef(self.t_u64),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: self.t_ptr_u8,
                            to: self.t_ptr_u64,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::Intrinsic {
                            name: self.sym_arith_off,
                            types: vec![self.t_u64],
                            fallback: None,
                            args: vec![ValueId(2), ValueId(1)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(Some(4), OpKind::Deref(ValueId(3))),
                ],
                term: RTerm::Return(Some(ValueId(4))),
            }]),
        }
    }

    fn build_named_offset_rw(&self) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 41,
                    local_hash: 5,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![self.t_ptr_u8, self.t_i32, self.t_u32],
                result: self.t_u32,
                abi: abi(3),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(self.t_ptr_u8),
                vdef(self.t_i32),
                vdef(self.t_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_u32),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: vec![
                    mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: self.t_ptr_u8,
                            to: self.t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(3),
                            r: ValueId(1),
                            ty: self.t_ptr_u32,
                        },
                    ),
                    mk_op(Some(5), OpKind::Deref(ValueId(4))),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(4),
                            v: ValueId(2),
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(5))),
            }]),
        }
    }
}

#[test]
fn unscale_scalar_ptroffset_chains_fuse_inline_and_named_casts_in_node() {
    let f = OffsetChainFixture::new();
    let opts = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));

    let f_bucket_read = f.build_bucket_read();
    let f_bucket_write = f.build_bucket_write();
    let f_named_cast_rw = f.build_named_cast_rw();
    let f_wrap_u64 = f.build_wrap_u64();
    let f_named_offset_rw = f.build_named_offset_rw();

    let summary = ItemSummary::synthetic_available(JsName::from("offset_ast_test"), None);
    let plan = Plan::default();
    let proxy_free_plans = crate::lower::WholeProgramPlans {
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &f_bucket_read,
        &plan,
        &f.interns.types,
        &f.interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &proxy_free_plans,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let mk_unscale = |width: f64, kind: &str| {
        shim_call(
            ShimHelper::UnscaleScalar,
            vec![
                jsast::id("p"),
                jsast::num(width),
                jsast::arrow(vec![], jsast::num(0)),
                jsast::string(kind),
            ],
        )
    };
    let off_ptr = |cx: &mut JsCx<'_>, pointee: TypeId, width: f64, kind: &str, d: Expr| {
        cx.ptr_add(pointee, mk_unscale(width, kind), d)
    };
    let p_i16 = off_ptr(&mut cx, f.t_i16, 2.0, "i16", jsast::id("d"));
    let r_i16 = jsast::expr_to_string(&cx.slot_element_read_scalar(p_i16));
    let p_u16 = off_ptr(&mut cx, f.t_u16, 2.0, "u16", jsast::id("d"));
    let r_u16 = jsast::expr_to_string(&cx.slot_element_read_scalar(p_u16));
    let p_i32 = off_ptr(&mut cx, f.t_i32, 4.0, "i32", jsast::id("d"));
    let r_i32 = jsast::expr_to_string(&cx.slot_element_read_scalar(p_i32));
    let p_i64 = off_ptr(&mut cx, f.t_i64, 8.0, "i64", jsast::id("d"));
    let r_i64 = jsast::expr_to_string(&cx.slot_element_read_scalar(p_i64));
    let p_wrap_u64 = cx.ptr_wrapping_add(f.t_u64, mk_unscale(8.0, "u64"), jsast::id("d"));
    let r_wrap_u64 = jsast::expr_to_string(&cx.slot_element_read_scalar(p_wrap_u64));
    assert!(
        r_wrap_u64.contains("<< 24") && r_wrap_u64.contains("__rt.offset("),
        "inline wrapping u64 load must inline LE load with __rt.offset fallback:\n{r_wrap_u64}"
    );
    let pw_i16 = off_ptr(&mut cx, f.t_i16, 2.0, "i16", jsast::id("d"));
    let w_i16 = jsast::stmt_to_string(&Stmt::Block(
        cx.try_inline_unscale_scalar_write(f.t_i16, &pw_i16, &jsast::id("val"))
            .expect("i16 offset write"),
    ));
    let pw_i64 = off_ptr(&mut cx, f.t_i64, 8.0, "i64", jsast::id("d"));
    let w_i64 = jsast::stmt_to_string(&Stmt::Block(
        cx.try_inline_unscale_scalar_write(f.t_i64, &pw_i64, &jsast::id("val"))
            .expect("i64 offset write"),
    ));
    let cx_temps = cx.temps().join(", ");

    let js_bucket_read = lower_test_fn(&f.interns, &opts, None, "bucket_read", &f_bucket_read);
    let js_bucket_write = lower_test_fn(&f.interns, &opts, None, "bucket_write", &f_bucket_write);
    let js_named_cast_rw =
        lower_test_fn(&f.interns, &opts, None, "named_cast_rw", &f_named_cast_rw);
    let js_wrap_u64 = lower_test_fn(&f.interns, &opts, None, "wrap_u64", &f_wrap_u64);
    let js_named_offset_rw = lower_test_fn(
        &f.interns,
        &opts,
        None,
        "named_offset_rw",
        &f_named_offset_rw,
    );

    assert!(
        js_bucket_read.contains("<< 24") && js_bucket_read.contains("Uint8Array"),
        "bucket_read must inline LE u32 load:\n{js_bucket_read}"
    );
    assert!(
        js_bucket_write.contains(">>> 24") && js_bucket_write.contains("Uint8Array"),
        "bucket_write must inline LE u32 store:\n{js_bucket_write}"
    );
    assert!(
        js_named_cast_rw.contains("<< 24") && js_named_cast_rw.contains(">>> 24"),
        "named_cast_rw must inline both read and write through non-inline cast:\n{js_named_cast_rw}"
    );
    assert!(
        js_named_offset_rw.contains("<< 24") && js_named_offset_rw.contains(">>> 24"),
        "named_offset_rw must inline both read and write through non-inline offset:\n{js_named_offset_rw}"
    );
    assert!(
        js_wrap_u64.contains("__rt.offset("),
        "non-inline arith_offset must preserve __rt.offset semantics:\n{js_wrap_u64}"
    );

    let script = format!(
        "{shim}\n\
         let unscaleCalls = 0;\n\
         const origUnscale = __rt.unscale_scalar;\n\
         __rt.unscale_scalar = (...args) => {{ unscaleCalls++; return origUnscale(...args); }};\n\
         let {cx_temps};\n\
         {js_bucket_read}\n\
         {js_bucket_write}\n\
         {js_named_cast_rw}\n\
         {js_wrap_u64}\n\
         {js_named_offset_rw}\n\
         const readI16 = (p, d) => {r_i16};\n\
         const readU16 = (p, d) => {r_u16};\n\
         const readI32 = (p, d) => {r_i32};\n\
         const readI64 = (p, d) => {r_i64};\n\
         const readWrapU64 = (p, d) => {r_wrap_u64};\n\
         const writeI16 = (p, d, val) => {w_i16};\n\
         const writeI64 = (p, d, val) => {w_i64};\n\
         const buf = new Uint8Array(24);\n\
         const ctrl = {{ $b: buf, $o: 16 }};\n\
         unscaleCalls = 0;\n\
         bucket_write(ctrl, 0, 0x11223344);\n\
         bucket_write(ctrl, -1, 0x55667788);\n\
         bucket_write(ctrl, -2, 0x99aabbcc);\n\
         bucket_write(ctrl, -3, 0xddeeff00);\n\
         if (bucket_read(ctrl, 0) !== 0x11223344) throw new Error('bucket 0');\n\
         if (bucket_read(ctrl, -1) !== 0x55667788) throw new Error('bucket 1');\n\
         if (bucket_read(ctrl, -2) !== 0x99aabbcc) throw new Error('bucket 2');\n\
         if (bucket_read(ctrl, -3) !== 0xddeeff00) throw new Error('bucket 3');\n\
         const copied = named_cast_rw(ctrl, -2, 0);\n\
         if (copied !== 0x99aabbcc) throw new Error('named_cast_rw ret');\n\
         if (bucket_read(ctrl, 0) !== 0x99aabbcc) throw new Error('named_cast_rw write');\n\
         const oldVal = named_offset_rw({{ $b: buf, $o: 16 }}, -1, 0x12345678);\n\
         if (oldVal !== 0x99aabbcc || bucket_read(ctrl, 0) !== 0x12345678) throw new Error('named_offset_rw');\n\
         const u64buf = new Uint8Array(24);\n\
         writeI64({{ $b: u64buf, $o: 8 }}, 1, -0x0123456789abcdefn);\n\
         if (readI64({{ $b: u64buf, $o: 16 }}, 0) !== -0x0123456789abcdefn) throw new Error('i64');\n\
         if (readWrapU64({{ $b: u64buf, $o: 8 }}, 1) !== BigInt.asUintN(64, -0x0123456789abcdefn)) throw new Error('readWrapU64');\n\
         writeI16({{ $b: u64buf, $o: 6 }}, -2, -2);\n\
         if (readI16({{ $b: u64buf, $o: 6 }}, -2) !== -2) throw new Error('i16 neg');\n\
         if (readU16({{ $b: u64buf, $o: 6 }}, -2) !== 0xfffe) throw new Error('u16 neg');\n\
         if (readI32({{ $b: buf, $o: 16 }}, -1) !== (0x12345678 | 0)) throw new Error('i32 neg');\n\
         if (unscaleCalls !== 0) throw new Error('expected 0 unscale_scalar calls on hot path, got ' + unscaleCalls);\n\
         if (wrap_u64({{ $b: u64buf, $o: 8 }}, 1) !== BigInt.asUintN(64, -0x0123456789abcdefn)) throw new Error('wrap_u64');\n\
         unscaleCalls = 0;\n\
         const u32src = new Uint32Array([0xaaaa1111, 0xbbbb2222, 0xcccc3333]);\n\
         const scaledEnd = __rt.scale_scalar({{ $b: u32src, $o: 3 }}, 4, 'u32');\n\
         if (bucket_read(scaledEnd, 0) !== 0xcccc3333) throw new Error('scaled fast 0');\n\
         if (bucket_read(scaledEnd, -2) !== 0xaaaa1111) throw new Error('scaled fast -2');\n\
         bucket_write(scaledEnd, -1, 0xdeadbeef);\n\
         if (u32src[1] !== 0xdeadbeef) throw new Error('scaled fast write');\n\
         if (unscaleCalls !== 0) throw new Error('expected 0 unscale_scalar on scale_scalar TA, got ' + unscaleCalls);\n\
         const u32arr = [0x1111aaaa, 0x2222bbbb, 0x3333cccc];\n\
         const scaledArrEnd = __rt.scale({{ $b: u32arr, $o: 3 }}, 4);\n\
         if (bucket_read(scaledArrEnd, 0) !== 0x3333cccc) throw new Error('scaled fallback 0');\n\
         if (bucket_read(scaledArrEnd, -2) !== 0x1111aaaa) throw new Error('scaled fallback -2');\n\
         bucket_write(scaledArrEnd, -1, 0xfeedface);\n\
         if (u32arr[1] !== 0xfeedface) throw new Error('scaled write fallback');\n\
         if (unscaleCalls < 3) throw new Error('expected fallback calls, got ' + unscaleCalls);\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    run_node_script(&script);
}

struct DeferredStructFixture {
    interns: Interns,
    sym_offset_from: StrId,
    t_u32: TypeId,
    t_i32: TypeId,
    t_ptr_u8: TypeId,
    t_ptr_u32: TypeId,
    t_ptr_const_u32: TypeId,
    t_ref_u32: TypeId,
    t_ref_mut_u32: TypeId,
    t_cursor: TypeId,
    t_range: TypeId,
    t_iter: TypeId,
    t_table: TypeId,
    t_ref_table: TypeId,
    t_ref_mut_table: TypeId,
    t_ref_mut_range: TypeId,
    t_ref_mut_cursor: TypeId,
}

impl DeferredStructFixture {
    fn new() -> Self {
        let mut interns = Interns::new();
        let sym_offset_from = interns.intern_str("ptr_offset_from");
        let sym_ptr = interns.intern_str("ptr");
        let sym_count = interns.intern_str("count");
        let sym_cur = interns.intern_str("cur");
        let sym_range = interns.intern_str("range");
        let sym_rem = interns.intern_str("rem");
        let sym_ctrl = interns.intern_str("ctrl");
        let sym_cursor = interns.intern_str("Cursor");
        let sym_range_ty = interns.intern_str("Range");
        let sym_iter_ty = interns.intern_str("Iter");
        let sym_table_ty = interns.intern_str("Table");

        let t_u8 = TypeId(2);
        let t_u32 = TypeId(5);
        let t_i32 = TypeId(6);
        let t_ptr_u8 = TypeId(9);
        let t_ptr_u32 = TypeId(12);
        let t_ptr_const_u32 = TypeId(16);
        let t_ref_u32 = TypeId(17);
        let t_ref_mut_u32 = TypeId(18);
        let t_cursor = TypeId(19);
        let t_range = TypeId(20);
        let t_iter = TypeId(21);
        let t_table = TypeId(22);
        let t_ref_table = TypeId(23);
        let t_ref_mut_table = TypeId(24);
        let t_ref_mut_range = TypeId(25);
        let t_ref_mut_cursor = TypeId(26);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, None));
        for (id, signed, width, size) in [
            (2, false, IntWidth::W8, 1),
            (5, false, IntWidth::W32, 4),
            (6, true, IntWidth::W32, 4),
        ] {
            interns
                .types
                .insert(mk_desc(id, TypeKind::Integer { signed, width }, size, None));
        }
        for (id, kind, pf) in [
            (
                9,
                TypeKind::RawPointer {
                    pointee: t_u8,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                12,
                TypeKind::RawPointer {
                    pointee: t_u32,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                16,
                TypeKind::RawPointer {
                    pointee: t_u32,
                    mutable: false,
                },
                PointerForm::Slot,
            ),
            (
                17,
                TypeKind::Reference {
                    pointee: t_u32,
                    mutable: false,
                },
                PointerForm::Slot,
            ),
            (
                18,
                TypeKind::Reference {
                    pointee: t_u32,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                23,
                TypeKind::Reference {
                    pointee: t_table,
                    mutable: false,
                },
                PointerForm::Thin,
            ),
            (
                24,
                TypeKind::Reference {
                    pointee: t_table,
                    mutable: true,
                },
                PointerForm::Thin,
            ),
            (
                25,
                TypeKind::Reference {
                    pointee: t_range,
                    mutable: true,
                },
                PointerForm::Thin,
            ),
            (
                26,
                TypeKind::Reference {
                    pointee: t_cursor,
                    mutable: true,
                },
                PointerForm::Thin,
            ),
        ] {
            interns.types.insert(mk_desc(id, kind, 4, Some(pf)));
        }
        interns.types.insert(mk_struct_desc(
            19,
            101,
            sym_cursor,
            vec![(sym_ptr, t_ptr_u32, 0)],
            4,
        ));
        interns.types.insert(mk_struct_desc(
            20,
            102,
            sym_range_ty,
            vec![(sym_count, t_u32, 0), (sym_cur, t_cursor, 4)],
            8,
        ));
        interns.types.insert(mk_struct_desc(
            21,
            103,
            sym_iter_ty,
            vec![(sym_range, t_range, 0), (sym_rem, t_u32, 8)],
            12,
        ));
        interns.types.insert(mk_struct_desc(
            22,
            104,
            sym_table_ty,
            vec![(sym_ctrl, t_ptr_u8, 0)],
            4,
        ));

        Self {
            interns,
            sym_offset_from,
            t_u32,
            t_i32,
            t_ptr_u8,
            t_ptr_u32,
            t_ptr_const_u32,
            t_ref_u32,
            t_ref_mut_u32,
            t_cursor,
            t_range,
            t_iter,
            t_table,
            t_ref_table,
            t_ref_mut_table,
            t_ref_mut_range,
            t_ref_mut_cursor,
        }
    }

    fn build_clone_iter(&self) -> Func {
        let field = |base: u32, field: u32| OpKind::Field {
            base: ValueId(base),
            variant: None,
            field,
        };
        let agg = |ty: TypeId, fields: Vec<u32>| OpKind::Aggregate {
            ty,
            variant: 0,
            active_field: None,
            fields: fields.into_iter().map(ValueId).collect(),
        };
        let off = |l: u32, r: u32| OpKind::Binary {
            op: BinaryOp::Offset,
            l: ValueId(l),
            r: ValueId(r),
            ty: self.t_ptr_u32,
        };
        let transmute = |v: u32, from: TypeId, to: TypeId| OpKind::Cast {
            kind: CastKind::Transmute,
            v: ValueId(v),
            from,
            to,
        };
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 42,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![self.t_ref_mut_table, self.t_ref_table, self.t_i32],
                result: self.t_u32,
                abi: abi(3),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(self.t_ref_mut_table),
                vdef(self.t_ref_table),
                vdef(self.t_i32),
                vdef(self.t_table),
                vdef(self.t_ptr_u8),
                vdef(self.t_ptr_u32),
                vdef(self.t_cursor),
                vdef(self.t_u32),
                vdef(self.t_range),
                vdef(self.t_iter),
                vdef(self.t_ref_mut_range),
                vdef(self.t_range),
                vdef(self.t_cursor),
                vdef(self.t_ptr_u32),
                vdef(self.t_i32),
                vdef(self.t_ptr_u32),
                vdef(self.t_cursor),
                vdef(self.t_ref_mut_cursor),
                vdef(self.t_range),
                vdef(self.t_cursor),
                vdef(self.t_ptr_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_table),
                vdef(self.t_ptr_u8),
                vdef(self.t_ptr_const_u32),
                vdef(self.t_ptr_const_u32),
                vdef(self.t_i32),
                vdef(self.t_i32),
                vdef(self.t_ptr_u32),
                vdef(self.t_ref_u32),
                vdef(self.t_u32),
                vdef(self.t_table),
                vdef(self.t_ptr_u8),
                vdef(self.t_ptr_u32),
                vdef(self.t_i32),
                vdef(self.t_i32),
                vdef(self.t_ptr_u32),
                vdef(self.t_i32),
                vdef(self.t_ptr_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_ref_mut_u32),
            ]),
            blocks: IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1), ValueId(2)],
                    plain_ops: vec![
                        mk_op(Some(3), OpKind::Deref(ValueId(1))),
                        mk_op(Some(4), field(3, 0)),
                        mk_op(Some(5), transmute(4, self.t_ptr_u8, self.t_ptr_u32)),
                        mk_op(Some(6), agg(self.t_cursor, vec![5])),
                        mk_op(Some(7), const_u32(0)),
                        mk_op(Some(8), agg(self.t_range, vec![7, 6])),
                        mk_op(Some(9), agg(self.t_iter, vec![8, 7])),
                        mk_op(
                            Some(10),
                            OpKind::BorrowView {
                                root: Root::Value(ValueId(9)),
                                path: vec![Proj::Field {
                                    field: 0,
                                    ty: self.t_range,
                                }],
                                mutable: true,
                            },
                        ),
                        mk_op(Some(11), OpKind::Deref(ValueId(10))),
                        mk_op(Some(12), field(11, 1)),
                        mk_op(Some(13), field(12, 0)),
                        mk_op(Some(14), const_i32(-1)),
                        mk_op(Some(15), off(13, 14)),
                        mk_op(Some(16), agg(self.t_cursor, vec![15])),
                        mk_op(
                            Some(17),
                            OpKind::BorrowView {
                                root: Root::Value(ValueId(10)),
                                path: vec![
                                    Proj::Deref,
                                    Proj::Field {
                                        field: 1,
                                        ty: self.t_cursor,
                                    },
                                ],
                                mutable: true,
                            },
                        ),
                        mk_op(
                            None,
                            OpKind::StoreThrough {
                                ptr: ValueId(17),
                                v: ValueId(16),
                            },
                        ),
                        mk_op(Some(18), OpKind::Deref(ValueId(10))),
                        mk_op(Some(19), field(18, 1)),
                        mk_op(Some(20), field(19, 0)),
                        mk_op(Some(21), off(20, 2)),
                        mk_op(Some(22), OpKind::Deref(ValueId(1))),
                        mk_op(Some(23), field(22, 0)),
                        mk_op(Some(24), transmute(23, self.t_ptr_u8, self.t_ptr_const_u32)),
                        mk_op(
                            Some(25),
                            transmute(21, self.t_ptr_u32, self.t_ptr_const_u32),
                        ),
                        mk_op(
                            Some(26),
                            OpKind::Intrinsic {
                                name: self.sym_offset_from,
                                types: vec![self.t_u32],
                                fallback: None,
                                args: vec![ValueId(24), ValueId(25)],
                                track_caller: CallerLocation::None,
                            },
                        ),
                        mk_op(Some(27), const_i32(-1)),
                        mk_op(Some(28), off(21, 27)),
                        mk_op(
                            Some(29),
                            OpKind::BorrowView {
                                root: Root::Value(ValueId(28)),
                                path: vec![Proj::Deref],
                                mutable: false,
                            },
                        ),
                        mk_op(Some(30), OpKind::Deref(ValueId(29))),
                        mk_op(Some(31), OpKind::Deref(ValueId(0))),
                        mk_op(Some(32), field(31, 0)),
                        mk_op(Some(33), transmute(32, self.t_ptr_u8, self.t_ptr_u32)),
                        mk_op(Some(34), const_i32(0)),
                        mk_op(
                            Some(35),
                            OpKind::Binary {
                                op: BinaryOp::Sub,
                                l: ValueId(34),
                                r: ValueId(26),
                                ty: self.t_i32,
                            },
                        ),
                        mk_op(Some(36), off(33, 35)),
                        mk_op(Some(37), const_i32(-1)),
                        mk_op(Some(38), off(36, 37)),
                    ],
                    term: RTerm::Goto(BlockTarget {
                        block: RBlockId(1),
                        args: vec![ValueId(38)],
                    }),
                },
                RBlock {
                    params: vec![ValueId(39)],
                    plain_ops: vec![
                        mk_op(
                            Some(40),
                            OpKind::BorrowView {
                                root: Root::Value(ValueId(39)),
                                path: vec![Proj::Deref],
                                mutable: true,
                            },
                        ),
                        mk_op(
                            None,
                            OpKind::StoreThrough {
                                ptr: ValueId(40),
                                v: ValueId(30),
                            },
                        ),
                    ],
                    term: RTerm::Return(Some(ValueId(30))),
                },
            ]),
        }
    }

    fn build_open_phi(&self) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 42,
                    local_hash: 2,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![self.t_u32, self.t_ptr_u8, self.t_ptr_u32],
                result: self.t_u32,
                abi: abi(3),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(self.t_u32),
                vdef(self.t_ptr_u8),
                vdef(self.t_ptr_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_u32),
            ]),
            blocks: IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1), ValueId(2)],
                    plain_ops: vec![mk_op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: self.t_ptr_u8,
                            to: self.t_ptr_u32,
                        },
                    )],
                    term: RTerm::Switch {
                        scrut: ValueId(0),
                        scrut_ty: self.t_u32,
                        cases: vec![SwitchCase {
                            value: 0,
                            target: BlockTarget {
                                block: RBlockId(1),
                                args: vec![ValueId(2)],
                            },
                        }],
                        default: BlockTarget {
                            block: RBlockId(1),
                            args: vec![ValueId(3)],
                        },
                    },
                },
                RBlock {
                    params: vec![ValueId(4)],
                    plain_ops: vec![mk_op(Some(5), OpKind::Deref(ValueId(4)))],
                    term: RTerm::Return(Some(ValueId(5))),
                },
            ]),
        }
    }

    fn build_diff_origin_offset_from(&self) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 42,
                    local_hash: 3,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![self.t_ref_table, self.t_ref_table],
                result: self.t_i32,
                abi: abi(2),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(self.t_ref_table),
                vdef(self.t_ref_table),
                vdef(self.t_table),
                vdef(self.t_ptr_u8),
                vdef(self.t_ptr_const_u32),
                vdef(self.t_table),
                vdef(self.t_ptr_u8),
                vdef(self.t_ptr_const_u32),
                vdef(self.t_u32),
                vdef(self.t_i32),
                vdef(self.t_i32),
                vdef(self.t_i32),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(Some(2), OpKind::Deref(ValueId(0))),
                    mk_op(
                        Some(3),
                        OpKind::Field {
                            base: ValueId(2),
                            variant: None,
                            field: 0,
                        },
                    ),
                    mk_op(
                        Some(4),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(3),
                            from: self.t_ptr_u8,
                            to: self.t_ptr_const_u32,
                        },
                    ),
                    mk_op(Some(5), OpKind::Deref(ValueId(1))),
                    mk_op(
                        Some(6),
                        OpKind::Field {
                            base: ValueId(5),
                            variant: None,
                            field: 0,
                        },
                    ),
                    mk_op(
                        Some(7),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(6),
                            from: self.t_ptr_u8,
                            to: self.t_ptr_const_u32,
                        },
                    ),
                    mk_op(Some(8), OpKind::Deref(ValueId(4))),
                    mk_op(
                        Some(9),
                        OpKind::Intrinsic {
                            name: self.sym_offset_from,
                            types: vec![self.t_u32],
                            fallback: None,
                            args: vec![ValueId(4), ValueId(7)],
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(
                        Some(10),
                        OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: ValueId(8),
                            from: self.t_u32,
                            to: self.t_i32,
                        },
                    ),
                    mk_op(
                        Some(11),
                        OpKind::Binary {
                            op: BinaryOp::Add,
                            l: ValueId(9),
                            r: ValueId(10),
                            ty: self.t_i32,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(11))),
            }]),
        }
    }

    fn build_polluted_container_store(&self) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 42,
                    local_hash: 4,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![self.t_ptr_u8, self.t_ptr_u32],
                result: self.t_u32,
                abi: abi(2),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(self.t_ptr_u8),
                vdef(self.t_ptr_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_cursor),
                vdef(self.t_u32),
                vdef(self.t_range),
                vdef(self.t_ref_mut_cursor),
                vdef(self.t_cursor),
                vdef(self.t_cursor),
                vdef(self.t_ptr_u32),
                vdef(self.t_ptr_u32),
                vdef(self.t_u32),
                vdef(self.t_u32),
                vdef(self.t_u32),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![
                    mk_op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(0),
                            from: self.t_ptr_u8,
                            to: self.t_ptr_u32,
                        },
                    ),
                    mk_op(
                        Some(3),
                        OpKind::Aggregate {
                            ty: self.t_cursor,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(2)],
                        },
                    ),
                    mk_op(Some(4), const_u32(0)),
                    mk_op(
                        Some(5),
                        OpKind::Aggregate {
                            ty: self.t_range,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(4), ValueId(3)],
                        },
                    ),
                    mk_op(
                        Some(6),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(5)),
                            path: vec![Proj::Field {
                                field: 1,
                                ty: self.t_cursor,
                            }],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(7),
                        OpKind::Aggregate {
                            ty: self.t_cursor,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(1)],
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(6),
                            v: ValueId(7),
                        },
                    ),
                    mk_op(
                        Some(8),
                        OpKind::Field {
                            base: ValueId(5),
                            variant: None,
                            field: 1,
                        },
                    ),
                    mk_op(
                        Some(9),
                        OpKind::Field {
                            base: ValueId(8),
                            variant: None,
                            field: 0,
                        },
                    ),
                    mk_op(
                        Some(10),
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: ValueId(9),
                            r: ValueId(4),
                            ty: self.t_ptr_u32,
                        },
                    ),
                    mk_op(Some(11), OpKind::Deref(ValueId(9))),
                    mk_op(Some(12), OpKind::Deref(ValueId(10))),
                    mk_op(
                        Some(13),
                        OpKind::Binary {
                            op: BinaryOp::Add,
                            l: ValueId(11),
                            r: ValueId(12),
                            ty: self.t_u32,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(13))),
            }]),
        }
    }
}

#[test]
fn deferred_unscale_scalar_local_struct_phi_offset_from_and_fail_closed_in_node() {
    let f = DeferredStructFixture::new();
    let opts = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));

    let js_clone_iter = lower_test_fn(&f.interns, &opts, None, "clone_iter", &f.build_clone_iter());
    let js_open_phi = lower_test_fn(&f.interns, &opts, None, "open_phi", &f.build_open_phi());
    let js_diff_origin = lower_test_fn(
        &f.interns,
        &opts,
        None,
        "diff_origin",
        &f.build_diff_origin_offset_from(),
    );
    let js_polluted = lower_test_fn(
        &f.interns,
        &opts,
        None,
        "polluted_store",
        &f.build_polluted_container_store(),
    );

    assert!(
        js_clone_iter.contains("<< 24") && js_clone_iter.contains(">>> 24"),
        "clone_iter must inline both LE read and LE write:\n{js_clone_iter}"
    );
    assert!(
        !js_open_phi.contains("<< 24"),
        "open_phi mixing non-deferred param must NOT defer unscale_scalar:\n{js_open_phi}"
    );
    assert!(
        !js_diff_origin.contains("<< 24"),
        "diff_origin ptr_offset_from on distinct byte pointers must NOT defer:\n{js_diff_origin}"
    );
    assert!(
        !js_polluted.contains("<< 24"),
        "polluted_store overwriting tracked local struct field with non-deferred ptr must NOT defer:\n{js_polluted}"
    );

    let script = format!(
        "{shim}\n\
         let unscaleCalls = 0;\n\
         const origUnscale = __rt.unscale_scalar;\n\
         __rt.unscale_scalar = (...args) => {{ unscaleCalls++; return origUnscale(...args); }};\n\
         {js_clone_iter}\n\
         {js_open_phi}\n\
         {js_diff_origin}\n\
         {js_polluted}\n\
         const srcBuf = new Uint8Array(24);\n\
         const dstBuf = new Uint8Array(24);\n\
         const dv = new DataView(srcBuf.buffer);\n\
         dv.setUint32(0, 0x11223344, true);\n\
         dv.setUint32(4, 0x55667788, true);\n\
         dv.setUint32(8, 0x99aabbcc, true);\n\
         dv.setUint32(12, 0xddeeff00, true);\n\
         const a = {{ ctrl: {{ $b: dstBuf, $o: 16 }} }};\n\
         const b = {{ ctrl: {{ $b: srcBuf, $o: 16 }} }};\n\
         unscaleCalls = 0;\n\
         const got = clone_iter(a, b, -1);\n\
         if (got !== 0x55667788) throw new Error('clone_iter ret: ' + got.toString(16));\n\
         const dstDv = new DataView(dstBuf.buffer);\n\
         if (dstDv.getUint32(4, true) !== 0x55667788) throw new Error('clone_iter dst: ' + dstDv.getUint32(4, true).toString(16));\n\
         if (unscaleCalls !== 0) throw new Error('expected 0 unscale_scalar calls in clone_iter, got ' + unscaleCalls);\n\
         const srcArr = [0x11110000, 0x22220000, 0x33330000, 0x44440000];\n\
         const dstArr = [0, 0, 0, 0];\n\
         const aScaled = {{ ctrl: __rt.scale({{ $b: dstArr, $o: 4 }}, 4) }};\n\
         const bScaled = {{ ctrl: __rt.scale({{ $b: srcArr, $o: 4 }}, 4) }};\n\
         const gotScaled = clone_iter(aScaled, bScaled, -1);\n\
         if (gotScaled !== 0x22220000 || dstArr[1] !== 0x22220000) throw new Error('clone_iter scaled fallback');\n\
         const rawU32 = {{ $b: new Uint32Array([0xabcdef01]), $o: 0 }};\n\
         if (open_phi(0, {{ $b: srcBuf, $o: 0 }}, rawU32) !== 0xabcdef01) throw new Error('open_phi raw');\n\
         if (open_phi(1, {{ $b: srcBuf, $o: 0 }}, rawU32) !== 0x11223344) throw new Error('open_phi cast');\n\
         const t0 = {{ ctrl: {{ $b: srcBuf, $o: 12 }} }};\n\
         const t1 = {{ ctrl: {{ $b: srcBuf, $o: 4 }} }};\n\
         const diffRes = diff_origin(t0, t1);\n\
         if (diffRes !== ((0xddeeff00 | 0) + 2 | 0)) throw new Error('diff_origin: ' + diffRes);\n\
         if (polluted_store({{ $b: srcBuf, $o: 0 }}, rawU32) !== ((0xabcdef01 + 0xabcdef01) >>> 0)) throw new Error('polluted_store');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    run_node_script(&script);
}

fn build_mixed_straddling_fixture() -> (Interns, Func) {
    let mut interns = Interns::new();
    let t_u8 = TypeId(1);
    let t_u32 = TypeId(2);
    let t_isize = TypeId(3);
    let t_ptr_u8 = TypeId(4);
    let t_ptr_u32 = TypeId(5);
    let mut u8_desc = mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        None,
    );
    u8_desc.js.byte_element = true;
    interns.intern_type(u8_desc);
    interns.intern_type(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        None,
    ));
    interns.intern_type(mk_desc(
        3,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        None,
    ));
    interns.intern_type(mk_desc(
        4,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: true,
        },
        4,
        Some(PointerForm::Slot),
    ));
    interns.intern_type(mk_desc(
        5,
        TypeKind::RawPointer {
            pointee: t_u32,
            mutable: true,
        },
        4,
        Some(PointerForm::Slot),
    ));
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 1,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_ptr_u8, t_isize, t_u32],
            result: t_u32,
            abi: abi(3),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ptr_u8),
            vdef(t_isize),
            vdef(t_u32),
            vdef(t_ptr_u32),
            vdef(t_ptr_u32),
            vdef(t_u32),
            vdef(t_ptr_u32),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: vec![
                mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_u8,
                        to: t_ptr_u32,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(3),
                        r: ValueId(1),
                        ty: t_ptr_u32,
                    },
                ),
                mk_op(Some(5), OpKind::Deref(ValueId(4))),
                mk_op(
                    Some(6),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(3),
                        r: ValueId(1),
                        ty: t_ptr_u32,
                    },
                ),
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(6),
                        v: ValueId(2),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(5))),
        }]),
    };
    (interns, func)
}

#[test]
fn mixed_straddling_unscale_scalar_read_write_and_deferred_execute_in_node() {
    let (interns, func) = build_mixed_straddling_fixture();
    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let heap = HeapPlan::default().with_world2_mode(World2Mode::Active { all_raw: true });
    let js_src = lower_test_fn(&interns, &opts, Some(&heap), "swap_bucket_w2", &func);
    assert!(
        js_src.contains("<< 24") && js_src.contains(">>> 24"),
        "MixedStraddling deferred unscale_scalar must inline LE read & write:\n{js_src}"
    );
    assert!(
        js_src.contains("typeof") && js_src.contains("\"number\""),
        "MixedStraddling must emit World-2 number guard on slow path:\n{js_src}"
    );

    let script = format!(
        "{shim}\n\
         let unscaleCalls = 0;\n\
         const origUnscale = __rt.unscale_scalar;\n\
         __rt.unscale_scalar = (...args) => {{ unscaleCalls++; return origUnscale(...args); }};\n\
         const w2Mem = new ArrayBuffer(256);\n\
         __rt._w2_u32 = new Uint32Array(w2Mem);\n\
         __rt._w2_i32 = new Int32Array(w2Mem);\n\
         __rt._w2_u8 = new Uint8Array(w2Mem);\n\
         __rt._w2_dv = new DataView(w2Mem);\n\
         {js_src}\n\
         const buf = new Uint8Array(24);\n\
         const dv = new DataView(buf.buffer);\n\
         dv.setUint32(8, 0x11223344, true);\n\
         dv.setUint32(12, 0x55667788, true);\n\
         const ctrl = {{ $b: buf, $o: 16 }};\n\
         unscaleCalls = 0;\n\
         const old1 = swap_bucket_w2(ctrl, -1, 0xaabbccdd);\n\
         const old2 = swap_bucket_w2(ctrl, -2, 0xdeadbeef);\n\
         if (old1 !== 0x55667788 || dv.getUint32(12, true) !== 0xaabbccdd) throw new Error('W1 -1 mismatch');\n\
         if (old2 !== 0x11223344 || dv.getUint32(8, true) !== 0xdeadbeef) throw new Error('W1 -2 mismatch');\n\
         if (unscaleCalls !== 0) throw new Error('expected 0 unscale_scalar calls on W1 Uint8Array, got ' + unscaleCalls);\n\
         __rt._w2_u32[15] = 0x13579bdf;\n\
         unscaleCalls = 0;\n\
         const oldW2 = swap_bucket_w2(0x80000040, -1, 0x2468ace0);\n\
         if (oldW2 !== 0x13579bdf || __rt._w2_u32[15] !== 0x2468ace0) throw new Error('W2 -1 mismatch: ' + oldW2.toString(16));\n\
         if (unscaleCalls !== 0) throw new Error('expected 0 unscale_scalar calls on W2 number ptr, got ' + unscaleCalls);\n\
         const arr = [0x10, 0x20, 0x30, 0x40];\n\
         const scaledCtrl = __rt.scale({{ $b: arr, $o: 4 }}, 4);\n\
         const oldScaled = swap_bucket_w2(scaledCtrl, -1, 0x99);\n\
         if (oldScaled !== 0x40 || arr[3] !== 0x99) throw new Error('scaled fallback mismatch');\n\
         if (unscaleCalls === 0) throw new Error('expected scaled fallback to invoke unscale_scalar');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    run_node_script(&script);
}

#[test]
fn world2_i64_u64_read_write_inlines_aligned_and_unaligned_without_shim_calls() {
    let mut interns = Interns::default();
    let t_u64 = TypeId(1);
    let t_i64 = TypeId(2);
    let t_ptr_u64 = TypeId(3);
    let t_ptr_i64 = TypeId(4);
    interns.intern_type(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        None,
    ));
    interns.intern_type(mk_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W64,
        },
        8,
        None,
    ));
    interns.intern_type(mk_desc(
        3,
        TypeKind::RawPointer {
            pointee: t_u64,
            mutable: true,
        },
        4,
        Some(PointerForm::Slot),
    ));
    interns.intern_type(mk_desc(
        4,
        TypeKind::RawPointer {
            pointee: t_i64,
            mutable: true,
        },
        4,
        Some(PointerForm::Slot),
    ));
    let mk_rw_fn = |local_hash: u64, val_ty: TypeId, ptr_ty: TypeId| Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ptr_ty, val_ty],
            result: val_ty,
            abi: abi(2),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(ptr_ty), vdef(val_ty), vdef(val_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(0),
                        v: ValueId(1),
                    },
                ),
                mk_op(Some(2), OpKind::Deref(ValueId(0))),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    let f_u64 = mk_rw_fn(10, t_u64, t_ptr_u64);
    let f_i64 = mk_rw_fn(11, t_i64, t_ptr_i64);
    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let heap = HeapPlan::default().with_world2_mode(World2Mode::Active { all_raw: true });
    let js_u64 = lower_test_fn(&interns, &opts, Some(&heap), "rw_u64", &f_u64);
    let js_i64 = lower_test_fn(&interns, &opts, Some(&heap), "rw_i64", &f_i64);

    for (label, js) in [("u64", &js_u64), ("i64", &js_i64)] {
        assert!(
            js.contains("__rt._w2_i32[")
                && js.contains("__rt._w2_dv.getInt32(")
                && js.contains("__rt._w2_dv.setInt32("),
            "{label} World-2 read/write must inline aligned _w2_i32 and unaligned _w2_dv:\n{js}"
        );
        assert!(
            !js.contains("__rt.w2_load_u64(")
                && !js.contains("__rt.w2_load_i64(")
                && !js.contains("__rt.w2_store_i64("),
            "{label} World-2 read/write must not call w2_load_*/w2_store_i64 shims:\n{js}"
        );
    }

    let script = format!(
        "{shim}\n\
         const w2Mem = new ArrayBuffer(256);\n\
         __rt._w2_i32 = new Int32Array(w2Mem);\n\
         __rt._w2_u32 = new Uint32Array(w2Mem);\n\
         __rt._w2_u8 = new Uint8Array(w2Mem);\n\
         __rt._w2_dv = new DataView(w2Mem);\n\
         {js_u64}\n\
         {js_i64}\n\
         for (const delta of [0, 1, 2, 3, 4]) {{\n\
           const p = (0x80000040 + delta) >>> 0;\n\
           const uIn = 0xfedcba9876543210n;\n\
           if (rw_u64(p, uIn) !== uIn) throw new Error('u64 mismatch at +' + delta);\n\
           const uMax = 0xffffffffffffffffn;\n\
           if (rw_u64(p, uMax) !== uMax) throw new Error('u64 max mismatch at +' + delta);\n\
           const iNeg = -0x0123456789abcdef0n;\n\
           if (rw_i64(p, iNeg) !== iNeg) throw new Error('i64 neg mismatch at +' + delta);\n\
           const iMin = -0x8000000000000000n;\n\
           if (rw_i64(p, iMin) !== iMin) throw new Error('i64 min mismatch at +' + delta);\n\
         }}\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    run_node_script(&script);
}
