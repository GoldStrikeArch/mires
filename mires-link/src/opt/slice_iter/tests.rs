#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block slice-iterator fixtures inline"
)]

use super::*;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{BlockTarget, FuncBuilder, RAssertMessage, SwitchCase};
use crate::jir::semantic::{AbiSignature, CastKind, DefinitionId, ItemId, Signature, UnaryOp};
use crate::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
    PinnedBoundary, StructMeta, TypeDescriptor,
};
use crate::jir::StrId;

const BOOL: TypeId = TypeId(1);
const U8: TypeId = TypeId(2);
const USIZE: TypeId = TypeId(3);
const ZST: TypeId = TypeId(4);
const SLICE: TypeId = TypeId(5);
const REF_SLICE: TypeId = TypeId(6);
const RAW_U8: TypeId = TypeId(7);
const REF_U8: TypeId = TypeId(8);
const ISIZE: TypeId = TypeId(14);
const U32: TypeId = TypeId(15);
const SLICE_U32: TypeId = TypeId(16);
const REF_SLICE_U32: TypeId = TypeId(17);
const RAW_U32: TypeId = TypeId(18);
const REF_U32: TypeId = TypeId(19);
const NON_NULL_U8: TypeId = TypeId(22);
const O: OriginId = OriginId(1);

fn js(id: TypeId, int: Option<IntFacts>, indirect: bool) -> JsFacts {
    JsFacts {
        is_indirect: indirect,
        needs_clone: indirect,
        byte_element: id == U8,
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(id)
    }
}

fn field(ty: TypeId, index: u32) -> FieldDescriptor {
    FieldDescriptor {
        key: FieldKey::Index(index),
        ty,
        offset: 0,
    }
}

fn scalar(id: TypeId, kind: TypeKind, int: Option<IntFacts>) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::unknown(true),
        js: js(id, int, false),
    }
}

fn aggregate_type(
    id: TypeId,
    args: Vec<TypeId>,
    fields: Vec<FieldDescriptor>,
    iterator: IteratorIdentity,
) -> TypeDescriptor {
    let indirect = !fields.is_empty();
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: id.0 as u64,
            },
            args,
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(fields),
                meta: StructMeta {
                    iterator,
                    ..Default::default()
                },
            },
        },
        layout: LayoutFacts::unknown(true),
        js: js(id, None, indirect),
    }
}

fn table() -> TypeTable {
    let number = |bits: u32| {
        Some(IntFacts {
            signed: false,
            width: mires_object::jir::types::IntWidth::from_bits(bits).unwrap(),
        })
    };
    let mut table = TypeTable::new();
    table.insert(scalar(BOOL, TypeKind::Bool, None));
    table.insert(scalar(
        U8,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        number(8),
    ));
    table.insert(scalar(
        USIZE,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        number(32),
    ));
    table.insert(scalar(
        ISIZE,
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        },
        Some(IntFacts {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        }),
    ));
    table.insert(scalar(
        U32,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        number(32),
    ));
    let mut zst = scalar(ZST, TypeKind::Tuple(Vec::new()), None);
    zst.layout = LayoutFacts::zst();
    table.insert(zst);
    table.insert(scalar(SLICE, TypeKind::Slice(U8), None));
    table.insert(scalar(
        REF_SLICE,
        TypeKind::Reference {
            pointee: SLICE,
            mutable: false,
        },
        None,
    ));
    table.insert(scalar(
        RAW_U8,
        TypeKind::RawPointer {
            pointee: U8,
            mutable: false,
        },
        None,
    ));
    table.insert(scalar(
        REF_U8,
        TypeKind::Reference {
            pointee: U8,
            mutable: false,
        },
        None,
    ));
    table.insert(scalar(SLICE_U32, TypeKind::Slice(U32), None));
    table.insert(scalar(
        REF_SLICE_U32,
        TypeKind::Reference {
            pointee: SLICE_U32,
            mutable: false,
        },
        None,
    ));
    table.insert(scalar(
        RAW_U32,
        TypeKind::RawPointer {
            pointee: U32,
            mutable: false,
        },
        None,
    ));
    table.insert(scalar(
        REF_U32,
        TypeKind::Reference {
            pointee: U32,
            mutable: false,
        },
        None,
    ));
    let mut non_null_u8 = aggregate_type(
        NON_NULL_U8,
        vec![U8],
        vec![field(ZST, 0), field(RAW_U8, 1)],
        IteratorIdentity::None,
    );
    non_null_u8.js.peeled = RAW_U8;
    table.insert(non_null_u8);
    table
}

fn constant(builder: &mut FuncBuilder, block: RBlockId, bits: u128) -> ValueId {
    builder.op(
        block,
        OpKind::Const(ConstTree::Scalar {
            bits,
            width: IntWidth::W32,
        }),
        USIZE,
        O,
    )
}

#[test]
fn complete_rewrite_regions_and_preheaders_cannot_overlap() {
    let mut occupied = BTreeSet::new();
    let b = |id| RBlockId(id);
    assert!(reserve_region(
        &BTreeSet::from([b(1), b(2), b(3)]),
        b(0),
        &mut occupied
    ));
    assert!(!reserve_region(
        &BTreeSet::from([b(3), b(4)]),
        b(5),
        &mut occupied
    ));
    assert!(!reserve_region(
        &BTreeSet::from([b(6), b(7)]),
        b(2),
        &mut occupied
    ));
    assert!(reserve_region(
        &BTreeSet::from([b(8), b(9)]),
        b(10),
        &mut occupied
    ));
}

fn build_scalarized_slice_loop(
    elem_ty: TypeId,
    slice_ref_ty: TypeId,
    raw_ty: TypeId,
    ref_ty: TypeId,
    with_enumerate: bool,
) -> (Func, TypeTable) {
    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 42,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![slice_ref_ty],
            result: USIZE,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let header = builder.block();
    let body = builder.block();
    let exit = builder.block();

    let source = builder.param(slice_ref_ty, O);
    let length = builder.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: source,
            ty: slice_ref_ty,
        },
        USIZE,
        O,
    );
    let raw = builder.op(
        entry,
        OpKind::RawView {
            root: Root::Value(source),
            path: vec![Proj::Deref],
            mutable: false,
        },
        raw_ty,
        O,
    );
    let end = builder.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: raw,
            r: length,
            ty: raw_ty,
        },
        raw_ty,
        O,
    );
    let sum_init = constant(&mut builder, entry, 0);
    let mut entry_args = vec![sum_init, raw];
    if with_enumerate {
        let idx_init = constant(&mut builder, entry, 0);
        entry_args.push(idx_init);
    }
    builder.terminate(entry, RTerm::Goto(BlockTarget::new(header, entry_args)));

    let sum_param = builder.block_param(header, USIZE, O);
    let ptr_param = builder.block_param(header, raw_ty, O);
    let idx_param = with_enumerate.then(|| builder.block_param(header, USIZE, O));
    let eq = builder.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: ptr_param,
            r: end,
            ty: raw_ty,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header,
        RTerm::Switch {
            scrut: eq,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, body)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = constant(&mut builder, body, 1);
    let next_ptr = builder.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: ptr_param,
            r: one,
            ty: raw_ty,
        },
        raw_ty,
        O,
    );
    let item_ref = builder.op(
        body,
        OpKind::BorrowView {
            root: Root::Value(ptr_param),
            path: vec![Proj::Deref],
            mutable: false,
        },
        ref_ty,
        O,
    );
    let elem = builder.op(body, OpKind::Deref(item_ref), elem_ty, O);
    let elem_u = if elem_ty != USIZE {
        builder.op(
            body,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: elem,
                from: elem_ty,
                to: USIZE,
            },
            USIZE,
            O,
        )
    } else {
        elem
    };
    let mut next_sum = builder.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_param,
            r: elem_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    let back_args = if let Some(idx_p) = idx_param {
        next_sum = builder.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: next_sum,
                r: idx_p,
                ty: USIZE,
            },
            USIZE,
            O,
        );
        let idx_one = constant(&mut builder, body, 1);
        let next_idx = builder.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx_p,
                r: idx_one,
                ty: USIZE,
            },
            USIZE,
            O,
        );
        let ovf = builder.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: next_idx,
                r: idx_p,
                ty: USIZE,
            },
            BOOL,
            O,
        );
        let checked = builder.op(body, OpKind::Copy(ovf), BOOL, O);
        builder.effect(
            body,
            OpKind::Assert {
                cond: checked,
                expected: false,
                msg: RAssertMessage::Overflow {
                    op: BinaryOp::Add,
                    left: idx_p,
                    right: idx_one,
                },
                track_caller: CallerLocation::None,
            },
            O,
        );
        vec![next_sum, next_ptr, next_idx]
    } else {
        vec![next_sum, next_ptr]
    };
    builder.terminate(body, RTerm::Goto(BlockTarget::new(header, back_args)));
    builder.terminate(exit, RTerm::Return(Some(sum_param)));
    (builder.finish(), table())
}

#[test]
fn scalarized_plain_slice_iter_u8_lowers_to_smi_i32_cursor() {
    let (mut func, table) = build_scalarized_slice_loop(U8, REF_SLICE, RAW_U8, REF_U8, false);
    let loops = run(&mut func, &table);
    assert_eq!(loops.len(), 1);
    let header = loops[0].header;
    let expected_cursor = loops[0].cursor;
    let expected_adapter = loops[0].adapter;
    let expected_cursor_ty = loops[0].cursor_ty;
    let expected_byte_ty = loops[0].byte_ty;
    assert_eq!(expected_adapter, IteratorIdentity::Slice);
    assert_eq!(expected_cursor_ty, ISIZE);
    assert_eq!(expected_byte_ty, U8);
    assert_eq!(
        func.blocks[header].params.as_slice(),
        &[func.blocks[header].params[0], expected_cursor]
    );
    crate::opt::dce::run(&mut func, &table);
    func.verify(&table).expect("Func::verify");
}

#[test]
fn scalarized_plain_slice_iter_u32_lowers_to_smi_i32_cursor() {
    let (mut func, table) =
        build_scalarized_slice_loop(U32, REF_SLICE_U32, RAW_U32, REF_U32, false);
    let loops = run(&mut func, &table);
    assert_eq!(loops.len(), 1);
    assert_eq!(loops[0].adapter, IteratorIdentity::Slice);
    assert_eq!(loops[0].cursor_ty, ISIZE);
    assert_eq!(loops[0].byte_ty, U32);
    crate::opt::dce::run(&mut func, &table);
    func.verify(&table).expect("Func::verify");
}

#[test]
fn scalarized_enumerate_slice_iter_u8_lowers_to_smi_i32_cursor() {
    let (mut func, table) = build_scalarized_slice_loop(U8, REF_SLICE, RAW_U8, REF_U8, true);
    let loops = run(&mut func, &table);
    assert_eq!(loops.len(), 1);
    let loop_ = &loops[0];
    assert_eq!(loop_.adapter, IteratorIdentity::Enumerate);
    assert_eq!(loop_.cursor_ty, ISIZE);
    assert!(matches!(
        func.blocks[loop_.direct].plain_ops[0].kind,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v,
            from: ISIZE,
            to: USIZE,
        } if v == loop_.body_cursor
    ));
    crate::opt::dce::run(&mut func, &table);
    func.verify(&table).expect("Func::verify");
}

#[test]
fn scalarized_slice_loop_using_ptr_param_inside_body_is_declined() {
    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 100,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![REF_SLICE],
            result: USIZE,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let header = builder.block();
    let body = builder.block();
    let exit = builder.block();

    let source = builder.param(REF_SLICE, O);
    let length = builder.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: source,
            ty: REF_SLICE,
        },
        USIZE,
        O,
    );
    let raw = builder.op(
        entry,
        OpKind::RawView {
            root: Root::Value(source),
            path: vec![Proj::Deref],
            mutable: false,
        },
        RAW_U8,
        O,
    );
    let end = builder.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: raw,
            r: length,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let sum_init = constant(&mut builder, entry, 0);
    builder.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header, vec![sum_init, raw])),
    );

    let sum_param = builder.block_param(header, USIZE, O);
    let ptr_param = builder.block_param(header, RAW_U8, O);
    let eq = builder.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: ptr_param,
            r: end,
            ty: RAW_U8,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header,
        RTerm::Switch {
            scrut: eq,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, body)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = constant(&mut builder, body, 1);
    let next_ptr = builder.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: ptr_param,
            r: one,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let item_ref = builder.op(
        body,
        OpKind::BorrowView {
            root: Root::Value(ptr_param),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    let elem = builder.op(body, OpKind::Deref(item_ref), U8, O);
    let elem_u = builder.op(
        body,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: elem,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    // Extra read of `ptr_param` inside `body` (`ptr_param == end`).
    let extra_cmp = builder.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: ptr_param,
            r: end,
            ty: RAW_U8,
        },
        BOOL,
        O,
    );
    builder.effect(
        body,
        OpKind::Assert {
            cond: extra_cmp,
            expected: false,
            msg: crate::jir::repr::RAssertMessage::MisalignedPointer {
                required: ptr_param,
                found: end,
            },
            track_caller: CallerLocation::None,
        },
        O,
    );
    let next_sum = builder.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_param,
            r: elem_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        body,
        RTerm::Goto(BlockTarget::new(header, vec![next_sum, next_ptr])),
    );
    builder.terminate(exit, RTerm::Return(Some(sum_param)));

    let mut func = builder.finish();
    let tbl = table();
    func.verify(&tbl).expect("pre-pass Func::verify");
    let loops = run(&mut func, &tbl);
    assert!(loops.is_empty());
    func.verify(&tbl).expect("declined Func::verify");
}

#[test]
fn scalarized_slice_driver_bypass_pass_item_ref_clears_driver_term() {
    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 101,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![REF_SLICE],
            result: USIZE,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let header = builder.block();
    let driver = builder.block();
    let body = builder.block();
    let exit = builder.block();

    let source = builder.param(REF_SLICE, O);
    let length = builder.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: source,
            ty: REF_SLICE,
        },
        USIZE,
        O,
    );
    let raw = builder.op(
        entry,
        OpKind::RawView {
            root: Root::Value(source),
            path: vec![Proj::Deref],
            mutable: false,
        },
        RAW_U8,
        O,
    );
    let end = builder.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: raw,
            r: length,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let sum_init = constant(&mut builder, entry, 0);
    builder.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header, vec![sum_init, raw])),
    );

    let sum_param = builder.block_param(header, USIZE, O);
    let ptr_param = builder.block_param(header, RAW_U8, O);
    let eq = builder.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: ptr_param,
            r: end,
            ty: RAW_U8,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header,
        RTerm::Switch {
            scrut: eq,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, driver)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = constant(&mut builder, driver, 1);
    let next_ptr = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: ptr_param,
            r: one,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let item_ref = builder.op(
        driver,
        OpKind::BorrowView {
            root: Root::Value(ptr_param),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    builder.terminate(driver, RTerm::Goto(BlockTarget::new(body, vec![item_ref])));

    let item_param = builder.block_param(body, REF_U8, O);
    let elem = builder.op(body, OpKind::Deref(item_param), U8, O);
    let elem_u = builder.op(
        body,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: elem,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let next_sum = builder.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_param,
            r: elem_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        body,
        RTerm::Goto(BlockTarget::new(header, vec![next_sum, next_ptr])),
    );
    builder.terminate(exit, RTerm::Return(Some(sum_param)));

    let mut func = builder.finish();
    let tbl = table();
    func.verify(&tbl).expect("pre-pass Func::verify");
    let loops = run(&mut func, &tbl);
    assert_eq!(loops.len(), 1);
    assert_eq!(func.blocks[driver].term, RTerm::Unreachable);
    crate::opt::dce::run_with(
        &mut func,
        &tbl,
        &crate::opt::dce::Options {
            no_deletions: true,
            ..Default::default()
        },
        &mut Vec::new(),
    );
    func.verify(&tbl).expect("post-dce Func::verify");
}

#[test]
fn scalarized_slice_two_loops_sharing_raw_end_compact_under_no_deletions() {
    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 102,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![REF_SLICE],
            result: USIZE,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let header1 = builder.block();
    let body1 = builder.block();
    let between = builder.block();
    let header2 = builder.block();
    let body2 = builder.block();
    let exit = builder.block();

    let source = builder.param(REF_SLICE, O);
    let length = builder.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: source,
            ty: REF_SLICE,
        },
        USIZE,
        O,
    );
    let raw = builder.op(
        entry,
        OpKind::RawView {
            root: Root::Value(source),
            path: vec![Proj::Deref],
            mutable: false,
        },
        RAW_U8,
        O,
    );
    let end = builder.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: raw,
            r: length,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let init1 = constant(&mut builder, entry, 0);
    builder.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header1, vec![init1, raw])),
    );

    let sum1 = builder.block_param(header1, USIZE, O);
    let ptr1 = builder.block_param(header1, RAW_U8, O);
    let eq1 = builder.op(
        header1,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: ptr1,
            r: end,
            ty: RAW_U8,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header1,
        RTerm::Switch {
            scrut: eq1,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, body1)],
            default: BlockTarget::bare(between),
        },
    );
    let one1 = constant(&mut builder, body1, 1);
    let next_ptr1 = builder.op(
        body1,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: ptr1,
            r: one1,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let ref1 = builder.op(
        body1,
        OpKind::BorrowView {
            root: Root::Value(ptr1),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    let elem1 = builder.op(body1, OpKind::Deref(ref1), U8, O);
    let elem1_u = builder.op(
        body1,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: elem1,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let next_sum1 = builder.op(
        body1,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum1,
            r: elem1_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        body1,
        RTerm::Goto(BlockTarget::new(header1, vec![next_sum1, next_ptr1])),
    );

    builder.terminate(
        between,
        RTerm::Goto(BlockTarget::new(header2, vec![sum1, raw])),
    );

    let sum2 = builder.block_param(header2, USIZE, O);
    let ptr2 = builder.block_param(header2, RAW_U8, O);
    let eq2 = builder.op(
        header2,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: ptr2,
            r: end,
            ty: RAW_U8,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header2,
        RTerm::Switch {
            scrut: eq2,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, body2)],
            default: BlockTarget::bare(exit),
        },
    );
    let one2 = constant(&mut builder, body2, 1);
    let next_ptr2 = builder.op(
        body2,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: ptr2,
            r: one2,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let ref2 = builder.op(
        body2,
        OpKind::BorrowView {
            root: Root::Value(ptr2),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    let elem2 = builder.op(body2, OpKind::Deref(ref2), U8, O);
    let elem2_u = builder.op(
        body2,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: elem2,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let next_sum2 = builder.op(
        body2,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum2,
            r: elem2_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        body2,
        RTerm::Goto(BlockTarget::new(header2, vec![next_sum2, next_ptr2])),
    );
    builder.terminate(exit, RTerm::Return(Some(sum2)));

    let mut func = builder.finish();
    let tbl = table();
    func.verify(&tbl).expect("pre-pass Func::verify");
    let loops = run(&mut func, &tbl);
    assert_eq!(loops.len(), 2);
    crate::opt::dce::run_with(
        &mut func,
        &tbl,
        &crate::opt::dce::Options {
            no_deletions: true,
            ..Default::default()
        },
        &mut Vec::new(),
    );
    func.verify(&tbl).expect("post-dce Func::verify");
}

#[test]
fn scalarized_loop_with_raw_parts_header_copies_and_multi_field_nonnull_lowers() {
    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 103,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![RAW_U8, USIZE],
            result: USIZE,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let header = builder.block();
    let driver = builder.block();
    let body = builder.block();
    let exit = builder.block();

    let buf_ptr = builder.param(RAW_U8, O);
    let slice_len = builder.param(USIZE, O);
    let source = builder.op(
        entry,
        OpKind::Call {
            callee: RCallee::Runtime {
                member: StrId(0),
                sysroot: true,
            },
            args: vec![buf_ptr, slice_len],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::RawParts,
        },
        REF_SLICE,
        O,
    );
    let raw = builder.op(
        entry,
        OpKind::RawView {
            root: Root::Value(source),
            path: vec![Proj::Deref],
            mutable: false,
        },
        RAW_U8,
        O,
    );
    let zst_entry = builder.op(entry, OpKind::Const(ConstTree::Unit), ZST, O);
    let init_nn = builder.op(
        entry,
        OpKind::Aggregate {
            ty: NON_NULL_U8,
            variant: 0,
            active_field: None,
            fields: vec![zst_entry, raw],
        },
        NON_NULL_U8,
        O,
    );
    let end = builder.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: raw,
            r: slice_len,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let sum_init = constant(&mut builder, entry, 0);
    builder.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header, vec![sum_init, init_nn])),
    );

    let sum_param = builder.block_param(header, USIZE, O);
    let nn_param = builder.block_param(header, NON_NULL_U8, O);
    let k = builder.op(
        header,
        OpKind::Field {
            base: nn_param,
            variant: None,
            field: 1,
        },
        RAW_U8,
        O,
    );
    let e = builder.op(header, OpKind::Copy(k), RAW_U8, O);
    let eq = builder.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: e,
            r: end,
            ty: RAW_U8,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header,
        RTerm::Switch {
            scrut: eq,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, driver)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = constant(&mut builder, driver, 1);
    let next_ptr = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: e,
            r: one,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let zst_driver = builder.op(driver, OpKind::Const(ConstTree::Unit), ZST, O);
    let next_nn = builder.op(
        driver,
        OpKind::Aggregate {
            ty: NON_NULL_U8,
            variant: 0,
            active_field: None,
            fields: vec![zst_driver, next_ptr],
        },
        NON_NULL_U8,
        O,
    );
    let item_ref = builder.op(
        driver,
        OpKind::BorrowView {
            root: Root::Value(k),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    builder.terminate(driver, RTerm::Goto(BlockTarget::new(body, vec![item_ref])));

    let item_param = builder.block_param(body, REF_U8, O);
    let elem = builder.op(body, OpKind::Deref(item_param), U8, O);
    let elem_u = builder.op(
        body,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: elem,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let next_sum = builder.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_param,
            r: elem_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        body,
        RTerm::Goto(BlockTarget::new(header, vec![next_sum, next_nn])),
    );
    builder.terminate(exit, RTerm::Return(Some(sum_param)));

    let mut func = builder.finish();
    let tbl = table();
    func.verify(&tbl).expect("pre-pass Func::verify");
    let loops = run(&mut func, &tbl);
    assert_eq!(loops.len(), 1);
    assert_eq!(loops[0].cursor_ty, ISIZE);
    assert_eq!(func.blocks[driver].term, RTerm::Unreachable);
    crate::opt::dce::run(&mut func, &tbl);
    func.verify(&tbl).expect("post-dce Func::verify");
}

#[test]
fn scalarized_loop_with_invariant_end_param_and_slice_view_source_lowers() {
    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 104,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![RAW_U8, USIZE],
            result: USIZE,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let ptr_arg = builder.param(RAW_U8, O);
    let len_arg = builder.param(USIZE, O);
    let header = builder.block();
    let driver = builder.block();
    let exit = builder.block();

    let slice = builder.op(
        entry,
        OpKind::SliceView {
            ptr: ptr_arg,
            len: len_arg,
        },
        REF_SLICE,
        O,
    );
    // Simulate rustc's direct PtrToPtr from SliceView (&[u8]) to *const u8 without RawView.
    let start_ptr = builder.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: slice,
            from: REF_SLICE,
            to: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let end_ptr = builder.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: start_ptr,
            r: len_arg,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let zero = builder.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        USIZE,
        O,
    );
    builder.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header, vec![zero, start_ptr, end_ptr])),
    );

    let sum_param = builder.block_param(header, USIZE, O);
    let cur_param = builder.block_param(header, RAW_U8, O);
    let end_param = builder.block_param(header, RAW_U8, O);
    let cur_copy = builder.op(header, OpKind::Copy(cur_param), RAW_U8, O);
    let end_copy = builder.op(header, OpKind::Copy(end_param), RAW_U8, O);
    let done = builder.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: cur_copy,
            r: end_copy,
            ty: RAW_U8,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header,
        RTerm::Switch {
            scrut: done,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, driver)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = builder.op(
        driver,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        USIZE,
        O,
    );
    let next_ptr = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: cur_copy,
            r: one,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let item_ref = builder.op(
        driver,
        OpKind::BorrowView {
            root: Root::Value(cur_param),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    let item = builder.op(driver, OpKind::Deref(item_ref), U8, O);
    let item_u = builder.op(
        driver,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: item,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let next_sum = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_param,
            r: item_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        driver,
        RTerm::Goto(BlockTarget::new(
            header,
            vec![next_sum, next_ptr, end_param],
        )),
    );
    builder.terminate(exit, RTerm::Return(Some(sum_param)));

    let mut func = builder.finish();
    let tbl = table();
    func.verify(&tbl).expect("pre-pass Func::verify");
    let loops = run(&mut func, &tbl);
    assert_eq!(loops.len(), 1);
    assert_eq!(loops[0].cursor_ty, ISIZE);
    assert_eq!(func.blocks[header].params.len(), 2);
    crate::opt::dce::run(&mut func, &tbl);
    func.verify(&tbl).expect("post-dce Func::verify");
}

fn base_scalarized_sig() -> Signature {
    Signature {
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
        arguments: vec![RAW_U8, USIZE],
        result: USIZE,
    }
}

#[test]
fn scalarized_truncated_int_cast_u8_compare_does_not_lower() {
    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 105,
            },
            instantiation: 0,
        },
        base_scalarized_sig(),
    );
    let entry = FuncBuilder::ENTRY;
    let ptr_arg = builder.param(RAW_U8, O);
    let len_arg = builder.param(USIZE, O);
    let header = builder.block();
    let driver = builder.block();
    let exit = builder.block();

    let slice = builder.op(
        entry,
        OpKind::SliceView {
            ptr: ptr_arg,
            len: len_arg,
        },
        REF_SLICE,
        O,
    );
    let raw = builder.op(
        entry,
        OpKind::RawView {
            root: Root::Value(slice),
            path: vec![Proj::Deref],
            mutable: false,
        },
        RAW_U8,
        O,
    );
    let end = builder.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: raw,
            r: len_arg,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let zero = constant(&mut builder, entry, 0);
    builder.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header, vec![zero, raw])),
    );

    let sum_param = builder.block_param(header, USIZE, O);
    let cur_param = builder.block_param(header, RAW_U8, O);
    let cur_addr = builder.op(
        header,
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v: cur_param,
            from: RAW_U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let cur_u8 = builder.op(
        header,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: cur_addr,
            from: USIZE,
            to: U8,
        },
        U8,
        O,
    );
    let end_addr = builder.op(
        header,
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v: end,
            from: RAW_U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let end_u8 = builder.op(
        header,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: end_addr,
            from: USIZE,
            to: U8,
        },
        U8,
        O,
    );
    let done = builder.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: cur_u8,
            r: end_u8,
            ty: U8,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header,
        RTerm::Switch {
            scrut: done,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, driver)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = constant(&mut builder, driver, 1);
    let next_ptr = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: cur_param,
            r: one,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let item_ref = builder.op(
        driver,
        OpKind::BorrowView {
            root: Root::Value(cur_param),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    let item = builder.op(driver, OpKind::Deref(item_ref), U8, O);
    let item_u = builder.op(
        driver,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: item,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let next_sum = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_param,
            r: item_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        driver,
        RTerm::Goto(BlockTarget::new(header, vec![next_sum, next_ptr])),
    );
    builder.terminate(exit, RTerm::Return(Some(sum_param)));

    let mut func = builder.finish();
    let tbl = table();
    func.verify(&tbl).expect("pre-pass Func::verify");
    assert!(run(&mut func, &tbl).is_empty());
}

#[test]
fn scalarized_wrong_stride_zst_ptr_offset_does_not_lower() {
    const RAW_ZST: TypeId = TypeId(23);
    let mut tbl = table();
    tbl.insert(scalar(
        RAW_ZST,
        TypeKind::RawPointer {
            pointee: ZST,
            mutable: false,
        },
        None,
    ));

    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 106,
            },
            instantiation: 0,
        },
        base_scalarized_sig(),
    );
    let entry = FuncBuilder::ENTRY;
    let ptr_arg = builder.param(RAW_U8, O);
    let len_arg = builder.param(USIZE, O);
    let header = builder.block();
    let driver = builder.block();
    let exit = builder.block();

    let slice = builder.op(
        entry,
        OpKind::SliceView {
            ptr: ptr_arg,
            len: len_arg,
        },
        REF_SLICE,
        O,
    );
    let raw_u8 = builder.op(
        entry,
        OpKind::RawView {
            root: Root::Value(slice),
            path: vec![Proj::Deref],
            mutable: false,
        },
        RAW_U8,
        O,
    );
    let start_u = builder.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: raw_u8,
            from: RAW_U8,
            to: RAW_ZST,
        },
        RAW_ZST,
        O,
    );
    let end_u = builder.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: start_u,
            r: len_arg,
            ty: RAW_ZST,
        },
        RAW_ZST,
        O,
    );
    let zero = constant(&mut builder, entry, 0);
    builder.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header, vec![zero, start_u])),
    );

    let sum_param = builder.block_param(header, USIZE, O);
    let cur_param = builder.block_param(header, RAW_ZST, O);
    let done = builder.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: cur_param,
            r: end_u,
            ty: RAW_ZST,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header,
        RTerm::Switch {
            scrut: done,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, driver)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = constant(&mut builder, driver, 1);
    let next_u = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: cur_param,
            r: one,
            ty: RAW_ZST,
        },
        RAW_ZST,
        O,
    );
    let cur_u8 = builder.op(
        driver,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: cur_param,
            from: RAW_ZST,
            to: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let item_ref = builder.op(
        driver,
        OpKind::BorrowView {
            root: Root::Value(cur_u8),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    let item = builder.op(driver, OpKind::Deref(item_ref), U8, O);
    let item_u = builder.op(
        driver,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: item,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let next_sum = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_param,
            r: item_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        driver,
        RTerm::Goto(BlockTarget::new(header, vec![next_sum, next_u])),
    );
    builder.terminate(exit, RTerm::Return(Some(sum_param)));

    let mut func = builder.finish();
    func.verify(&tbl).expect("pre-pass Func::verify");
    assert!(run(&mut func, &tbl).is_empty());
}

#[test]
fn transparent_unsized_bytes_wrapper_does_not_lower() {
    const BYTES: TypeId = TypeId(23);
    const REF_BYTES: TypeId = TypeId(24);
    const RAW_BYTES: TypeId = TypeId(25);
    let mut tbl = table();
    let mut bytes_desc = aggregate_type(
        BYTES,
        Vec::new(),
        vec![field(SLICE, 0)],
        IteratorIdentity::None,
    );
    bytes_desc.layout = LayoutFacts::unknown(false);
    bytes_desc.js.peeled = SLICE;
    tbl.insert(bytes_desc);
    let mut ref_bytes = scalar(
        REF_BYTES,
        TypeKind::Reference {
            pointee: BYTES,
            mutable: false,
        },
        None,
    );
    ref_bytes.js.peeled = REF_SLICE;
    tbl.insert(ref_bytes);
    tbl.insert(scalar(
        RAW_BYTES,
        TypeKind::RawPointer {
            pointee: BYTES,
            mutable: false,
        },
        None,
    ));

    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 107,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![REF_BYTES, USIZE],
            result: USIZE,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let bytes_ref = builder.param(REF_BYTES, O);
    let len_arg = builder.param(USIZE, O);
    let header = builder.block();
    let driver = builder.block();
    let exit = builder.block();

    let raw_bytes = builder.op(
        entry,
        OpKind::RawView {
            root: Root::Value(bytes_ref),
            path: vec![Proj::Deref],
            mutable: false,
        },
        RAW_BYTES,
        O,
    );
    let raw_u8 = builder.op(
        entry,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: raw_bytes,
            from: RAW_BYTES,
            to: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let end = builder.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: raw_u8,
            r: len_arg,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let zero = constant(&mut builder, entry, 0);
    builder.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header, vec![zero, raw_u8])),
    );

    let sum_param = builder.block_param(header, USIZE, O);
    let cur_param = builder.block_param(header, RAW_U8, O);
    let done = builder.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: cur_param,
            r: end,
            ty: RAW_U8,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header,
        RTerm::Switch {
            scrut: done,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, driver)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = constant(&mut builder, driver, 1);
    let next_ptr = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: cur_param,
            r: one,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let item_ref = builder.op(
        driver,
        OpKind::BorrowView {
            root: Root::Value(cur_param),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    let item = builder.op(driver, OpKind::Deref(item_ref), U8, O);
    let item_u = builder.op(
        driver,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: item,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let next_sum = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_param,
            r: item_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        driver,
        RTerm::Goto(BlockTarget::new(header, vec![next_sum, next_ptr])),
    );
    builder.terminate(exit, RTerm::Return(Some(sum_param)));

    let mut func = builder.finish();
    func.verify(&tbl).expect("pre-pass Func::verify");
    assert!(run(&mut func, &tbl).is_empty());
}

#[test]
fn direct_call_with_raw_parts_semantic_does_not_match_source_length() {
    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 108,
            },
            instantiation: 0,
        },
        base_scalarized_sig(),
    );
    let entry = FuncBuilder::ENTRY;
    let ptr_arg = builder.param(RAW_U8, O);
    let len_arg = builder.param(USIZE, O);
    let header = builder.block();
    let driver = builder.block();
    let exit = builder.block();

    let source = builder.op(
        entry,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 777,
                    },
                    instantiation: 0,
                },
                link_name: StrId(1),
            },
            args: vec![ptr_arg, len_arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::RawParts,
        },
        REF_SLICE,
        O,
    );
    let raw = builder.op(
        entry,
        OpKind::RawView {
            root: Root::Value(source),
            path: vec![Proj::Deref],
            mutable: false,
        },
        RAW_U8,
        O,
    );
    let end = builder.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: raw,
            r: len_arg,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let zero = constant(&mut builder, entry, 0);
    builder.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header, vec![zero, raw])),
    );

    let sum_param = builder.block_param(header, USIZE, O);
    let cur_param = builder.block_param(header, RAW_U8, O);
    let done = builder.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: cur_param,
            r: end,
            ty: RAW_U8,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header,
        RTerm::Switch {
            scrut: done,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, driver)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = constant(&mut builder, driver, 1);
    let next_ptr = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: cur_param,
            r: one,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let item_ref = builder.op(
        driver,
        OpKind::BorrowView {
            root: Root::Value(cur_param),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    let item = builder.op(driver, OpKind::Deref(item_ref), U8, O);
    let item_u = builder.op(
        driver,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: item,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let next_sum = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_param,
            r: item_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        driver,
        RTerm::Goto(BlockTarget::new(header, vec![next_sum, next_ptr])),
    );
    builder.terminate(exit, RTerm::Return(Some(sum_param)));

    let mut func = builder.finish();
    let tbl = table();
    func.verify(&tbl).expect("pre-pass Func::verify");
    assert!(run(&mut func, &tbl).is_empty());
}

#[test]
fn scalarized_spliced_iter_new_single_edge_lowers() {
    let tbl = table();
    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 109,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![RAW_U8, USIZE],
            result: USIZE,
        },
    );
    let b_new = FuncBuilder::ENTRY;
    let ptr_arg = builder.param(RAW_U8, O);
    let len_arg = builder.param(USIZE, O);
    let b_after_new = builder.block();
    let start_param_after = builder.block_param(b_after_new, RAW_U8, O);
    let end_param_after = builder.block_param(b_after_new, RAW_U8, O);
    let preheader = builder.block();
    let header = builder.block();
    let sum_param = builder.block_param(header, USIZE, O);
    let cur_param = builder.block_param(header, RAW_U8, O);
    let driver = builder.block();
    let exit = builder.block();

    // Spliced `Iter::new` computes `raw`, `end = Offset(raw, len)`, wraps `PtrToPtr`,
    // and passes them via a single-edge continuation to `b_after_new`.
    let slice = builder.op(
        b_new,
        OpKind::SliceView {
            ptr: ptr_arg,
            len: len_arg,
        },
        REF_SLICE,
        O,
    );
    let start_raw = builder.op(
        b_new,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: slice,
            from: REF_SLICE,
            to: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let end_raw = builder.op(
        b_new,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: start_raw,
            r: len_arg,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let end_cast = builder.op(
        b_new,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: end_raw,
            from: RAW_U8,
            to: RAW_U8,
        },
        RAW_U8,
        O,
    );
    builder.terminate(
        b_new,
        RTerm::Goto(BlockTarget::new(b_after_new, vec![start_raw, end_cast])),
    );

    // `b_after_new` forwards via `Goto(preheader, [])`.
    builder.terminate(b_after_new, RTerm::Goto(BlockTarget::bare(preheader)));

    let zero = constant(&mut builder, preheader, 0);
    builder.terminate(
        preheader,
        RTerm::Goto(BlockTarget::new(header, vec![zero, start_param_after])),
    );

    let done = builder.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: cur_param,
            r: end_param_after,
            ty: RAW_U8,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header,
        RTerm::Switch {
            scrut: done,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, driver)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = constant(&mut builder, driver, 1);
    let next_ptr = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: cur_param,
            r: one,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let item_ref = builder.op(
        driver,
        OpKind::BorrowView {
            root: Root::Value(cur_param),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    let item = builder.op(driver, OpKind::Deref(item_ref), U8, O);
    let item_u = builder.op(
        driver,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: item,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let next_sum = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_param,
            r: item_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        driver,
        RTerm::Goto(BlockTarget::new(header, vec![next_sum, next_ptr])),
    );
    builder.terminate(exit, RTerm::Return(Some(sum_param)));

    let mut func = builder.finish();
    func.verify(&tbl).expect("pre-pass Func::verify");
    let loops = run(&mut func, &tbl);
    assert_eq!(loops.len(), 1);
    assert_eq!(loops[0].cursor_ty, ISIZE);
    crate::opt::dce::run(&mut func, &tbl);
    func.verify(&tbl).expect("post-dce Func::verify");
}

#[derive(Clone, Copy)]
enum ParamSourceKind {
    RefSlice,
    MutRefSlice,
    StrCast,
    RawPartsSysrootTrue,
    RawPartsSysrootFalse,
    RawPartsInsideLoop,
}

fn run_scalarized_source_case(kind: ParamSourceKind) -> (Func, TypeTable, Vec<SliceIteratorLoop>) {
    use crate::jir::semantic::CallSemantic;

    const STR: TypeId = TypeId(23);
    const REF_STR: TypeId = TypeId(24);
    const MUT_REF_SLICE: TypeId = TypeId(25);

    let mut tbl = table();
    tbl.insert(scalar(STR, TypeKind::Str, None));
    tbl.insert(scalar(
        REF_STR,
        TypeKind::Reference {
            pointee: STR,
            mutable: false,
        },
        None,
    ));
    tbl.insert(scalar(
        MUT_REF_SLICE,
        TypeKind::Reference {
            pointee: SLICE,
            mutable: true,
        },
        None,
    ));

    let (arg_tys, param_count) = match kind {
        ParamSourceKind::RefSlice => (vec![REF_SLICE], 1),
        ParamSourceKind::MutRefSlice => (vec![MUT_REF_SLICE], 1),
        ParamSourceKind::StrCast => (vec![REF_STR], 1),
        ParamSourceKind::RawPartsSysrootTrue
        | ParamSourceKind::RawPartsSysrootFalse
        | ParamSourceKind::RawPartsInsideLoop => (vec![RAW_U8, USIZE], 2),
    };

    let mut builder = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 320,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: param_count,
                ..AbiSignature::default()
            },
            arguments: arg_tys.clone(),
            result: USIZE,
        },
    );
    let entry = FuncBuilder::ENTRY;
    let header = builder.block();
    let sum_param = builder.block_param(header, USIZE, O);
    let cur_param = builder.block_param(header, RAW_U8, O);
    let driver = builder.block();
    let exit = builder.block();

    let (raw_pre, end_pre, raw_ptr_opt, raw_len_opt) = match kind {
        ParamSourceKind::RefSlice | ParamSourceKind::MutRefSlice => {
            let slice = builder.param(arg_tys[0], O);
            let len = builder.op(
                entry,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: slice,
                    ty: arg_tys[0],
                },
                USIZE,
                O,
            );
            let start_raw = builder.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: slice,
                    from: arg_tys[0],
                    to: RAW_U8,
                },
                RAW_U8,
                O,
            );
            let end_raw = builder.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: start_raw,
                    r: len,
                    ty: RAW_U8,
                },
                RAW_U8,
                O,
            );
            (start_raw, end_raw, None, None)
        }
        ParamSourceKind::StrCast => {
            let s = builder.param(REF_STR, O);
            let len = builder.op(
                entry,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: s,
                    ty: REF_STR,
                },
                USIZE,
                O,
            );
            let slice = builder.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from: REF_STR,
                    to: REF_SLICE,
                },
                REF_SLICE,
                O,
            );
            let start_raw = builder.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: slice,
                    from: REF_SLICE,
                    to: RAW_U8,
                },
                RAW_U8,
                O,
            );
            let end_raw = builder.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: start_raw,
                    r: len,
                    ty: RAW_U8,
                },
                RAW_U8,
                O,
            );
            (start_raw, end_raw, None, None)
        }
        ParamSourceKind::RawPartsSysrootTrue | ParamSourceKind::RawPartsSysrootFalse => {
            let ptr_arg = builder.param(RAW_U8, O);
            let len_arg = builder.param(USIZE, O);
            let slice = builder.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Runtime {
                        member: StrId(0),
                        sysroot: matches!(kind, ParamSourceKind::RawPartsSysrootTrue),
                    },
                    args: vec![ptr_arg, len_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::RawParts,
                },
                REF_SLICE,
                O,
            );
            let start_raw = builder.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: slice,
                    from: REF_SLICE,
                    to: RAW_U8,
                },
                RAW_U8,
                O,
            );
            let end_raw = builder.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: start_raw,
                    r: len_arg,
                    ty: RAW_U8,
                },
                RAW_U8,
                O,
            );
            (start_raw, end_raw, None, None)
        }
        ParamSourceKind::RawPartsInsideLoop => {
            let ptr_arg = builder.param(RAW_U8, O);
            let len_arg = builder.param(USIZE, O);
            let end_raw = builder.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ptr_arg,
                    r: len_arg,
                    ty: RAW_U8,
                },
                RAW_U8,
                O,
            );
            (ptr_arg, end_raw, Some(ptr_arg), Some(len_arg))
        }
    };

    let zero = constant(&mut builder, entry, 0);
    builder.terminate(
        entry,
        RTerm::Goto(BlockTarget::new(header, vec![zero, raw_pre])),
    );

    if let (Some(p), Some(l)) = (raw_ptr_opt, raw_len_opt) {
        let _in_loop_src = builder.op(
            header,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: StrId(0),
                    sysroot: true,
                },
                args: vec![p, l],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::RawParts,
            },
            REF_SLICE,
            O,
        );
    }

    let done = builder.op(
        header,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: cur_param,
            r: end_pre,
            ty: RAW_U8,
        },
        BOOL,
        O,
    );
    builder.terminate(
        header,
        RTerm::Switch {
            scrut: done,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, driver)],
            default: BlockTarget::bare(exit),
        },
    );

    let one = constant(&mut builder, driver, 1);
    let next_ptr = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Offset,
            l: cur_param,
            r: one,
            ty: RAW_U8,
        },
        RAW_U8,
        O,
    );
    let item_ref = builder.op(
        driver,
        OpKind::BorrowView {
            root: Root::Value(cur_param),
            path: vec![Proj::Deref],
            mutable: false,
        },
        REF_U8,
        O,
    );
    let item = builder.op(driver, OpKind::Deref(item_ref), U8, O);
    let item_u = builder.op(
        driver,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: item,
            from: U8,
            to: USIZE,
        },
        USIZE,
        O,
    );
    let next_sum = builder.op(
        driver,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: sum_param,
            r: item_u,
            ty: USIZE,
        },
        USIZE,
        O,
    );
    builder.terminate(
        driver,
        RTerm::Goto(BlockTarget::new(header, vec![next_sum, next_ptr])),
    );
    builder.terminate(exit, RTerm::Return(Some(sum_param)));

    let mut func = builder.finish();
    func.verify(&tbl).expect("pre-pass Func::verify");
    let loops = run(&mut func, &tbl);
    (func, tbl, loops)
}

#[test]
fn scalarized_ref_slice_str_cast_and_raw_parts_sources_lower_and_reject_unsafe() {
    for (label, kind) in [
        ("ref_slice_param", ParamSourceKind::RefSlice),
        ("str_cast", ParamSourceKind::StrCast),
        (
            "raw_parts_sysroot_true",
            ParamSourceKind::RawPartsSysrootTrue,
        ),
    ] {
        let (mut func, tbl, loops) = run_scalarized_source_case(kind);
        assert_eq!(loops.len(), 1, "{label} must lower to scalarized loop");
        assert_eq!(loops[0].cursor_ty, ISIZE);
        crate::opt::dce::run(&mut func, &tbl);
        func.verify(&tbl).expect("post-dce Func::verify");
    }

    for (label, kind) in [
        ("mut_ref_slice", ParamSourceKind::MutRefSlice),
        (
            "raw_parts_sysroot_false",
            ParamSourceKind::RawPartsSysrootFalse,
        ),
        ("raw_parts_inside_loop", ParamSourceKind::RawPartsInsideLoop),
    ] {
        let (_func, _tbl, loops) = run_scalarized_source_case(kind);
        assert!(loops.is_empty(), "{label} must NOT lower");
    }
}

#[test]
fn translation_validation_slice_iter_lowering_preserves_semantics() {
    let (before, tbl) = build_scalarized_slice_loop(U8, REF_SLICE, RAW_U8, REF_U8, false);
    before.verify(&tbl).expect("pre verify");
    let mut after = before.clone();
    let loops = run(&mut after, &tbl);
    assert_eq!(loops.len(), 1);
    let witnesses = vec![loops[0].to_witness()];
    crate::opt::witness::check_anchored(&witnesses, &after, &tbl)
        .expect("SliceCursorLoop witness must verify before DCE");
    crate::opt::dce::run(&mut after, &tbl);
    after.verify(&tbl).expect("post verify");

    let mut interns = crate::jir::interns::Interns::new();
    for desc in tbl.iter() {
        interns.intern_type(desc.clone());
    }
    const ARR_U8: TypeId = TypeId(99);
    interns.intern_type(TypeDescriptor {
        id: ARR_U8,
        name: None,
        kind: TypeKind::Array {
            element: U8,
            length: 4,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(ARR_U8),
    });

    let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
        Err(mires_interp::Trap::Hook("unexpected".to_owned()))
    };
    let hooks = mires_interp::Hooks::new(&hook);
    let mk_slice_case = |bytes: &'static [u8]| -> mires_interp::InputCase {
        Box::new(move |heap| {
            let fields = bytes
                .iter()
                .map(|&b| {
                    mires_interp::Value::from_int(u128::from(b), mires_interp::IntWidth::W8, false)
                })
                .collect();
            let id = heap.alloc(mires_interp::Value::Aggregate {
                ty: ARR_U8,
                variant: 0,
                fields,
            });
            vec![mires_interp::Value::Slice {
                buf: mires_interp::Location::root(id),
                off: 0,
                len: bytes.len() as u64,
            }]
        })
    };
    let cases = vec![
        mk_slice_case(&[]),
        mk_slice_case(&[42]),
        mk_slice_case(&[1, 2, 3, 4]),
        mk_slice_case(&[10, 20, 255, 7]),
    ];
    mires_interp::compare_funcs(&before, &after, &interns.types, &interns, &hooks, &cases)
        .expect("slice_iter cursor lowering must preserve observable JIR-R semantics");
}

#[test]
fn scalarized_slice_any_parameterized_exit_lowers_and_rejects_tainted_exit_arg() {
    let tbl = table();
    let build_any = |leak_ptr_in_exit_arg: bool| -> Func {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: if leak_ptr_in_exit_arg { 402 } else { 401 },
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![REF_SLICE, U8],
                result: if leak_ptr_in_exit_arg { RAW_U8 } else { BOOL },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE, O);
        let target = b.param(U8, O);
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE,
            },
            USIZE,
            O,
        );
        let start_raw = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: slice,
                from: REF_SLICE,
                to: RAW_U8,
            },
            RAW_U8,
            O,
        );
        let end_raw = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: start_raw,
                r: len,
                ty: RAW_U8,
            },
            RAW_U8,
            O,
        );
        let header = b.block();
        let cur = b.block_param(header, RAW_U8, O);
        let body = b.block();
        let exit = b.block();
        let res_param = b.block_param(exit, if leak_ptr_in_exit_arg { RAW_U8 } else { BOOL }, O);

        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![start_raw])),
        );

        let at_end = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: cur,
                r: end_raw,
                ty: RAW_U8,
            },
            BOOL,
            O,
        );
        let c_false = b.op(
            header,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            BOOL,
            O,
        );
        let exit_arg = if leak_ptr_in_exit_arg { cur } else { c_false };
        b.terminate(
            header,
            RTerm::Switch {
                scrut: at_end,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::new(exit, vec![exit_arg]),
                }],
                default: BlockTarget::bare(body),
            },
        );

        let one = constant(&mut b, body, 1);
        let next_ptr = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: cur,
                r: one,
                ty: RAW_U8,
            },
            RAW_U8,
            O,
        );
        let item_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(cur),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let byte = b.op(body, OpKind::Deref(item_ref), U8, O);
        let matched = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: byte,
                r: target,
                ty: U8,
            },
            BOOL,
            O,
        );
        let c_true = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            BOOL,
            O,
        );
        let found_arg = if leak_ptr_in_exit_arg {
            next_ptr
        } else {
            c_true
        };
        b.terminate(
            body,
            RTerm::Switch {
                scrut: matched,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::new(exit, vec![found_arg]),
                }],
                default: BlockTarget::new(header, vec![next_ptr]),
            },
        );
        b.terminate(exit, RTerm::Return(Some(res_param)));
        b.finish()
    };

    // 1. Positive: `Iter::any`-shaped parameterized exit lowers cleanly, verifies witness, and
    //    preserves exact JIR-R semantics under `mires_interp::compare_funcs`!
    let before = build_any(false);
    before.verify(&tbl).expect("pre verify");
    let mut after = before.clone();
    let loops = run(&mut after, &tbl);
    assert_eq!(
        loops.len(),
        1,
        "Iter::any loop with parameterized exit_target must lower to SMI cursor"
    );
    let witnesses = vec![loops[0].to_witness()];
    crate::opt::witness::check_anchored(&witnesses, &after, &tbl)
        .expect("SliceCursorLoop witness verifies for parameterized exit");
    crate::opt::dce::run(&mut after, &tbl);
    after.verify(&tbl).expect("post verify");

    let mut interns = crate::jir::interns::Interns::new();
    for desc in tbl.iter() {
        interns.intern_type(desc.clone());
    }
    const ARR_U8: TypeId = TypeId(99);
    interns.intern_type(TypeDescriptor {
        id: ARR_U8,
        name: None,
        kind: TypeKind::Array {
            element: U8,
            length: 4,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(ARR_U8),
    });
    let hook = |_: &mires_object::jir::semantic::DirectItemRef, _: Vec<mires_interp::Value>| {
        Err(mires_interp::Trap::Hook("unexpected".to_owned()))
    };
    let hooks = mires_interp::Hooks::new(&hook);
    let mk_case = |bytes: &'static [u8], tgt: u8| -> mires_interp::InputCase {
        Box::new(move |heap| {
            let fields = bytes
                .iter()
                .map(|&b| {
                    mires_interp::Value::from_int(u128::from(b), mires_interp::IntWidth::W8, false)
                })
                .collect();
            let id = heap.alloc(mires_interp::Value::Aggregate {
                ty: ARR_U8,
                variant: 0,
                fields,
            });
            vec![
                mires_interp::Value::Slice {
                    buf: mires_interp::Location::root(id),
                    off: 0,
                    len: bytes.len() as u64,
                },
                mires_interp::Value::from_int(u128::from(tgt), mires_interp::IntWidth::W8, false),
            ]
        })
    };
    let cases = vec![
        mk_case(&[], 42),
        mk_case(&[1, 2, 3, 4], 3),
        mk_case(&[1, 2, 3, 4], 9),
        mk_case(&[42], 42),
    ];
    mires_interp::compare_funcs(&before, &after, &interns.types, &interns, &hooks, &cases)
        .expect("Iter::any cursor lowering must preserve exact JIR-R semantics");

    // 2. Negative: passing tainted cursor pointer in `exit_target.args` must refuse lowering!
    let mut bad = build_any(true);
    bad.verify(&tbl).expect("bad pre verify");
    let bad_loops = run(&mut bad, &tbl);
    assert!(
        bad_loops.is_empty(),
        "tainted cursor pointer in exit_target.args must fail closed"
    );
}

#[test]
fn scalarized_slice_loop_with_switch_preheader_and_invoke_backedge_lowers_and_fails_closed() {
    use crate::jir::repr::InvokeOp;
    use crate::jir::semantic::DropGlue;

    let tbl = table();
    let build_loop = |escape_in_unwind: bool| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: if escape_in_unwind { 7702 } else { 7701 },
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![REF_SLICE, BOOL],
                result: USIZE,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let driver = b.block();
        let call_bb = b.block();
        let unwind_bb = b.block();
        let exit = b.block();

        let slice = b.param(REF_SLICE, O);
        let run_flag = b.param(BOOL, O);
        let raw = b.op(
            entry,
            OpKind::RawView {
                root: Root::Value(slice),
                path: vec![Proj::Deref],
                mutable: false,
            },
            RAW_U8,
            O,
        );
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE,
            },
            USIZE,
            O,
        );
        let end = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: raw,
                r: len,
                ty: RAW_U8,
            },
            RAW_U8,
            O,
        );
        let zero = constant(&mut b, entry, 0);
        // Guarded `Switch` preheader directly entering `header` on arm 1!
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: run_flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(
                    1,
                    BlockTarget::new(header, vec![raw, zero]),
                )],
                default: BlockTarget::new(exit, vec![zero]),
            },
        );

        let cur_param = b.block_param(header, RAW_U8, O);
        let acc_param = b.block_param(header, USIZE, O);
        b.effect(
            header,
            OpKind::Drop {
                root: Root::Value(cur_param),
                path: vec![Proj::Deref],
                glue: DropGlue::None,
            },
            O,
        );
        let is_eq = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: cur_param,
                r: end,
                ty: RAW_U8,
            },
            BOOL,
            O,
        );
        let not_done = b.op(
            header,
            OpKind::Unary {
                op: UnaryOp::Not,
                v: is_eq,
                ty: BOOL,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: not_done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, driver)],
                default: BlockTarget::new(exit, vec![acc_param]),
            },
        );

        let one = constant(&mut b, driver, 1);
        let next_ptr = b.op(
            driver,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: cur_param,
                r: one,
                ty: RAW_U8,
            },
            RAW_U8,
            O,
        );
        let item_ref = b.op(
            driver,
            OpKind::BorrowView {
                root: Root::Value(cur_param),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let byte = b.op(driver, OpKind::Deref(item_ref), U8, O);
        let thresh = b.op(
            driver,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W8,
            }),
            U8,
            O,
        );
        let keep = b.op(
            driver,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: byte,
                r: thresh,
                ty: U8,
            },
            BOOL,
            O,
        );
        // Filter branch: skipped elements loop directly back; matching elements invoke a callee
        // whose `normal` edge is an `RTerm::Invoke` backedge to `header`!
        b.terminate(
            driver,
            RTerm::Switch {
                scrut: keep,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, call_bb)],
                default: BlockTarget::new(header, vec![next_ptr, acc_param]),
            },
        );

        let next_acc = b.value(USIZE, O);
        let invoke_op = InvokeOp::try_from_op(Op {
            result: Some(next_acc),
            origin: O,
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 888,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(1),
                },
                args: vec![item_ref, acc_param],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        })
        .expect("valid invoke op");
        let after_call = b.block();
        b.terminate(
            call_bb,
            RTerm::Invoke {
                op: Box::new(invoke_op),
                normal: BlockTarget::bare(after_call),
                unwind: BlockTarget::new(
                    unwind_bb,
                    if escape_in_unwind {
                        vec![cur_param]
                    } else {
                        Vec::new()
                    },
                ),
            },
        );
        b.terminate(
            after_call,
            RTerm::Goto(BlockTarget::new(header, vec![next_ptr, next_acc])),
        );
        if escape_in_unwind {
            let escaped = b.block_param(unwind_bb, RAW_U8, O);
            b.terminate(unwind_bb, RTerm::Throw(Some(escaped)));
        } else {
            b.terminate(unwind_bb, RTerm::Throw(None));
        }

        let res_param = b.block_param(exit, USIZE, O);
        b.terminate(exit, RTerm::Return(Some(res_param)));
        b.finish()
    };

    // Positive: Switch preheader + negated header + Invoke backedge lowers cleanly and passes
    // SliceCursorLoop witness verification!
    let mut good = build_loop(false);
    good.verify(&tbl).expect("good pre verify");
    let loops = run(&mut good, &tbl);
    assert_eq!(
        loops.len(),
        1,
        "Switch-preheader + Invoke-backedge slice loop must lower to SMI cursor"
    );
    let witnesses = vec![loops[0].to_witness()];
    crate::opt::witness::check_anchored(&witnesses, &good, &tbl)
        .expect("SliceCursorLoop witness must verify after Switch preheader split");
    crate::opt::dce::run(&mut good, &tbl);
    good.verify(&tbl).expect("good post verify");

    // Negative (fail-closed): tainted cursor pointer escaping on Invoke unwind edge MUST refuse!
    let mut bad = build_loop(true);
    bad.verify(&tbl).expect("bad pre verify");
    assert!(
        run(&mut bad, &tbl).is_empty(),
        "Invoke unwind edge escaping cursor pointer must fail closed"
    );
}
