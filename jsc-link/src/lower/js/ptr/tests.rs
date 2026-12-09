use std::collections::BTreeMap;

use mires_jir_ssa::repr::{Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, UnOp};
use mires_jsast::ptr;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, DefinitionId, StandardOperation, UnaryOp,
};
use rcgjs_object::jir::types::{
    AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeId,
    TypeKind, TypeTable, VariantDescriptor,
};

use super::super::shim_call;
use super::cast_aggregate::fold_single_field_pod_elem_view_with;
use super::use_index::is_alloc_impl_link_name;
use super::*;

fn make_struct_desc(
    id: u128,
    size: u64,
    fields: Vec<FieldDescriptor>,
    name: rcgjs_object::jir::interns::StrId,
) -> TypeDescriptor {
    TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: id as u64,
            },
            args: Vec::new(),
            kind: rcgjs_object::jir::types::AdtKind::Struct {
                name,
                fields: fields.clone(),
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
        },
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.min(4)).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: TypeId(id),
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields,
        },
    }
}

fn make_usize_desc(id: u128) -> TypeDescriptor {
    TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: TypeId(id),
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    }
}

#[test]
fn simplify_addr_zero_eq_handles_null_usize_max_dangling_and_executes_in_node() {
    let addr_u32 =
        |p: Expr, sz: f64| jsast::u32_wrap(shim_call(ShimHelper::Addr, vec![p, jsast::num(sz)]));
    let addr_i32 = |p: Expr, sz: f64| {
        jsast::binary(
            BinOp::BitOr,
            shim_call(ShimHelper::Addr, vec![p, jsast::num(sz)]),
            jsast::num(0.0),
        )
    };

    // 1. C === 0 -> __rt.ptr_is_null(p)
    let eq0 = simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(0.0))
        .expect("C=0 must simplify");
    assert_eq!(jsast::expr_to_string(&eq0), "__rt.ptr_is_null(p)");

    // 2. C === 4294967295 (usize::MAX in Weak::is_dangling) -> zero-mint guard
    let eq_max =
        simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(4_294_967_295.0))
            .expect("usize::MAX must simplify");
    let eq_max_js = jsast::expr_to_string(&eq_max);
    assert!(eq_max_js.contains("typeof p === \"number\""), "{eq_max_js}");
    assert!(
        eq_max_js.contains("__rt.ptr_align_mask(p, 1, 15) === 15"),
        "{eq_max_js}"
    );

    // 3. Signed `| 0` with `-1` -> zero-mint guard
    let eq_neg1 = simplify_addr_zero_eq(
        &addr_i32(jsast::id("p"), 1.0),
        &jsast::unary(UnOp::Neg, jsast::num(1.0)),
    )
    .expect("i32 -1 must simplify");
    let eq_neg1_js = jsast::expr_to_string(&eq_neg1);
    assert!(eq_neg1_js.contains("(p | 0) === -1"), "{eq_neg1_js}");
    assert!(
        eq_neg1_js.contains("__rt.ptr_align_mask(p, 1, 15) === 15"),
        "{eq_neg1_js}"
    );

    // 4. Dangling alignments C = 4 (non-16-aligned) and C = 16 (16-aligned < 4096)
    let eq4 = simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 4.0), &jsast::num(4.0))
        .expect("C=4 must simplify");
    let eq4_js = jsast::expr_to_string(&eq4);
    assert!(
        eq4_js.contains("__rt.ptr_align_mask(p, 4, 15) === 4"),
        "{eq4_js}"
    );

    let eq16 = simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 16.0), &jsast::num(16.0))
        .expect("C=16 must simplify");
    let eq16_js = jsast::expr_to_string(&eq16);
    assert!(eq16_js.contains("ArrayBuffer.isView"), "{eq16_js}");
    assert!(
        !eq16_js.contains("__rt._"),
        "must not reference private __rt._* state: {eq16_js}"
    );

    // 5. Real heap-aligned constants >= 4096 must NOT simplify.
    assert!(simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(4096.0)).is_none());
    assert!(simplify_addr_zero_eq(&addr_u32(jsast::id("p"), 1.0), &jsast::num(8192.0)).is_none());

    // 6. Non-duplicable impure pointer must NOT simplify for non-zero constants.
    assert!(simplify_addr_zero_eq(
        &addr_u32(jsast::call(jsast::id("impure"), Vec::new()), 1.0),
        &jsast::num(4_294_967_295.0),
    )
    .is_none());

    // 7. Execute all generated expressions in Node against runtime/shim.js and verify
    //    exact equivalence AND zero `_addr_mint` on live pointers.
    let script = format!(
        "{shim}\n\
         const checkMax = (p) => {eq_max_js};\n\
         const checkNeg1 = (p) => {eq_neg1_js};\n\
         const check4 = (p) => {eq4_js};\n\
         const check16 = (p) => {eq16_js};\n\
         const rcInner = {{ strong: 1, weak: 1 }};\n\
         const liveSlot = {{ $b: [rcInner], $o: 0 }};\n\
         const live16 = {{ $b: new Uint8Array(32), $o: 0 }};\n\
         if (checkMax(liveSlot) !== false) throw new Error('liveSlot max');\n\
         if (checkMax(rcInner) !== false) throw new Error('rcInner max');\n\
         if (checkNeg1(liveSlot) !== false) throw new Error('liveSlot neg1');\n\
         if (check4(liveSlot) !== false) throw new Error('liveSlot 4');\n\
         if (check16(live16) !== false) throw new Error('live16 16');\n\
         if (__rt._addrs.has(liveSlot.$b) || __rt._addrs.has(rcInner) || __rt._addrs.has(live16.$b)) {{\n\
           throw new Error('live pointer must NOT mint');\n\
         }}\n\
         if (checkMax(4294967295) !== true || checkMax(-1) !== true) throw new Error('num max');\n\
         if (checkMax(null) !== false || checkMax(undefined) !== false) throw new Error('nullish max');\n\
         if (checkMax({{ $b: 4294967295, $o: 0 }}) !== true) throw new Error('num-buf max');\n\
         if (checkMax({{ $pr: 4294967295 }}) !== true) throw new Error('pr max');\n\
         if (checkNeg1(-1) !== true || checkNeg1(4294967295) !== true) throw new Error('num neg1');\n\
         if (check4(4) !== true || check4(__rt._dangling(4)) !== true) throw new Error('dangling 4');\n\
         if (check16(16) !== true || check16(__rt._dangling(16)) !== true) throw new Error('dangling 16');\n\
         if (check16(__rt.box(__rt._dangling(16).$b)) !== true) throw new Error('boxed dangling 16');\n\
         const interior = {{ $b: new Uint8Array(32), $o: 15 }};\n\
         if (checkMax(interior) !== false) throw new Error('interior max');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn lower_unwindow_folds_field_slots_and_windows_and_preserves_array_slices() {
    // 1. Owned field slot `{ $b: x, $o: "buf", $f: 1 }` -> `{ $b: x.buf, $o: 0 }`
    let owned = JsCx::lower_unwindow(
        WindowSlotExpr::from_expr(ptr::owned_field_slot(jsast::id("x"), jsast::string("buf"))),
        16,
    );
    assert_eq!(
        jsast::expr_to_string(owned.as_expr()),
        "{ $b: x.buf, $o: 0 }"
    );

    // 2. String-keyed field slot `{ $b: x, $o: "buf" }` -> `{ $b: x.buf, $o: 0 }`
    let field = JsCx::lower_unwindow(
        WindowSlotExpr::from_expr(ptr::slot(jsast::id("x"), jsast::string("buf"))),
        16,
    );
    assert_eq!(
        jsast::expr_to_string(field.as_expr()),
        "{ $b: x.buf, $o: 0 }"
    );

    // 3. Owned tuple field slot `{ $b: tup, $o: 0, $f: 1 }` -> `{ $b: tup[0], $o: 0 }`
    let tup_field = JsCx::lower_unwindow(
        WindowSlotExpr::from_expr(ptr::owned_field_slot(jsast::id("tup"), jsast::num(0.0))),
        4,
    );
    assert_eq!(
        jsast::expr_to_string(tup_field.as_expr()),
        "{ $b: tup[0], $o: 0 }"
    );

    // 4. Window slot `{ $b: arr, $o: 2, $w: 4 }` -> `{ $b: arr, $o: 2 }`
    let win = JsCx::lower_unwindow(WindowSlotExpr::new(jsast::id("arr"), jsast::num(2.0), 4), 4);
    assert_eq!(jsast::expr_to_string(win.as_expr()), "{ $b: arr, $o: 2 }");

    // 5. Negative: numeric slice-of-arrays slot `{ $b: mat, $o: 0 }` (no `$f: 1`) MUST keep `__rt.unwindow`.
    let mat = JsCx::lower_unwindow(
        WindowSlotExpr::from_expr(ptr::slot(jsast::id("mat"), jsast::num(0.0))),
        4,
    );
    assert_eq!(
        jsast::expr_to_string(mat.as_expr()),
        "__rt.unwindow({ $b: mat, $o: 0 }, 4)"
    );

    // 6. Negative: bare identifier `p` MUST keep `__rt.unwindow`.
    let ident = JsCx::lower_unwindow(WindowSlotExpr::from_expr(jsast::id("p")), 4);
    assert_eq!(
        jsast::expr_to_string(ident.as_expr()),
        "__rt.unwindow(p, 4)"
    );
}

#[test]
fn single_field_pod_elem_view_folding_matches_runtime_shim_in_node() {
    let mut interns = Interns::new();
    let usize_id = TypeId(1);
    let cell_id = TypeId(2);
    let atomic_id = TypeId(3);
    let pair_id = TypeId(4);
    let k_zero = interns.intern_str("_0");
    let k_v = interns.intern_str("v");
    let k_a = interns.intern_str("a");
    let k_b = interns.intern_str("b");
    let n_cell = interns.intern_str("UnsafeCell");
    let n_atomic = interns.intern_str("AtomicUsize");
    let n_pair = interns.intern_str("Pair");

    let table = TypeTable::from(vec![
        make_usize_desc(usize_id.0),
        make_struct_desc(
            cell_id.0,
            4,
            vec![FieldDescriptor {
                key: FieldKey::Name(k_zero),
                ty: usize_id,
                offset: 0,
            }],
            n_cell,
        ),
        make_struct_desc(
            atomic_id.0,
            4,
            vec![FieldDescriptor {
                key: FieldKey::Name(k_v),
                ty: cell_id,
                offset: 0,
            }],
            n_atomic,
        ),
        make_struct_desc(
            pair_id.0,
            8,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(k_a),
                    ty: usize_id,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(k_b),
                    ty: usize_id,
                    offset: 4,
                },
            ],
            n_pair,
        ),
    ]);

    // Verify `classify_pod_elem_dag` recognizes count == 1 for UnsafeCell & AtomicUsize,
    // and count == 2 for Pair.
    let (c_cell, dag_cell) =
        super::super::pod_codec::classify_pod_elem_dag(&table, &interns, cell_id, usize_id, true)
            .expect("UnsafeCell<usize> DAG");
    assert_eq!(c_cell, 1);
    let (c_atomic, dag_atomic) =
        super::super::pod_codec::classify_pod_elem_dag(&table, &interns, atomic_id, usize_id, true)
            .expect("AtomicUsize DAG");
    assert_eq!(c_atomic, 1);
    let (c_pair, _) =
        super::super::pod_codec::classify_pod_elem_dag(&table, &interns, pair_id, usize_id, true)
            .expect("Pair DAG");
    assert_eq!(c_pair, 2);

    // Verify `single_field_struct_chain_for` and `fold_single_field_pod_elem_view` via
    // direct end-to-end execution of the generated AST expressions in Node.
    let mut next_t = 0usize;
    let mut alloc_t = || {
        let n = format!("$t{next_t}");
        next_t += 1;
        n
    };
    let slot_cell = ptr::owned_field_slot(jsast::id("a"), jsast::string("v"));
    let folded_cell = fold_single_field_pod_elem_view_with(
        &table,
        &interns,
        cell_id,
        usize_id,
        &slot_cell,
        &dag_cell,
        &mut alloc_t,
    )
    .expect("UnsafeCell field slot must fold");
    let slot_atomic = ptr::owned_field_slot(jsast::id("s"), jsast::string("cnt"));
    let folded_atomic = fold_single_field_pod_elem_view_with(
        &table,
        &interns,
        atomic_id,
        usize_id,
        &slot_atomic,
        &dag_atomic,
        &mut alloc_t,
    )
    .expect("AtomicUsize field slot must fold");
    let folded_ident = fold_single_field_pod_elem_view_with(
        &table,
        &interns,
        cell_id,
        usize_id,
        &jsast::id("p"),
        &dag_cell,
        &mut alloc_t,
    )
    .expect("Ident pointer must fold");
    assert!(
        fold_single_field_pod_elem_view_with(
            &table,
            &interns,
            pair_id,
            usize_id,
            &jsast::id("p"),
            &dag_cell,
            &mut alloc_t,
        )
        .is_none(),
        "2-field Pair must NOT fold as single-field chain"
    );

    let cell_js = jsast::expr_to_string(&folded_cell);
    let atomic_js = jsast::expr_to_string(&folded_atomic);
    let ident_js = jsast::expr_to_string(&folded_ident);
    let dag_cell_js = jsast::expr_to_string(&dag_cell);
    let dag_atomic_js = jsast::expr_to_string(&dag_atomic);
    let script = format!(
        "{shim}\n\
         let $t0, $t1, $t2, $t3, $t4;\n\
         const foldCell = (a) => {cell_js};\n\
         const foldAtomic = (s) => {atomic_js};\n\
         const foldIdent = (p) => {ident_js};\n\
         const cellU = {{ _0: 7 }};\n\
         const atomicU = {{ v: cellU }};\n\
         const v1 = foldCell(atomicU);\n\
         if (__rt._pod_elem_view_of !== null) throw new Error('must not allocate Proxy');\n\
         if (v1.$b[v1.$o] !== 7) throw new Error('cell read');\n\
         v1.$b[v1.$o] = 99;\n\
         if (cellU._0 !== 99) throw new Error('cell write');\n\
         const pU = {{ $b: atomicU, $o: 'v', $f: 1 }};\n\
         if (!__rt.ptr_eq(v1, pU) || __rt.addr(v1, 4) !== __rt.addr(pU, 4)) throw new Error('cell provenance');\n\
         const shared = {{ cnt: {{ v: {{ _0: 5 }} }} }};\n\
         const v2 = foldAtomic(shared);\n\
         if (__rt._pod_elem_view_of !== null) throw new Error('2-level must not allocate Proxy');\n\
         v2.$b[v2.$o] = 123;\n\
         if (shared.cnt.v._0 !== 123) throw new Error('2-level write');\n\
         if (!__rt.ptr_eq(v2, {{ $b: shared, $o: 'cnt', $f: 1 }})) throw new Error('2-level ptr_eq');\n\
         if (__rt.pod_unelem_view(v2, 1, {dag_atomic_js}).$b !== shared) throw new Error('2-level unelem');\n\
         const v3 = foldIdent(pU);\n\
         if (v3.$b[v3.$o] !== 99 || __rt.pod_unelem_view(v3, 1, {dag_cell_js}) !== pU) throw new Error('ident fold');\n\
         // Uninitialized field falls back cleanly to pod_elem_view.\n\
         const uninit = {{ v: undefined }};\n\
         const vu = foldCell(uninit);\n\
         vu.$b[vu.$o] = 55;\n\
         if (uninit.v._0 !== 55) throw new Error('uninit fallback');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

fn mk_scalar_type_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
    let int = match kind {
        TypeKind::Integer { signed, width } => {
            Some(rcgjs_object::jir::types::IntFacts { signed, width })
        }
        _ => None,
    };
    let is_indirect = matches!(kind, TypeKind::Array { .. });
    let is_unsized = matches!(kind, TypeKind::Slice(_));
    let byte_element = matches!(
        kind,
        TypeKind::Integer {
            width: rcgjs_object::jir::types::IntWidth::W8,
            ..
        }
    );
    let align = std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap();
    let layout = if is_unsized {
        LayoutFacts::unsized_layout(0, align)
    } else {
        LayoutFacts::sized(size, align)
    };
    TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind,
        layout,
        js: JsFacts {
            int,
            is_indirect,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: TypeId(id),
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element,
            fields: Vec::new(),
        },
    }
}

fn mk_test_summary(name: &str) -> crate::lower::js::ItemSummary {
    crate::lower::js::ItemSummary::synthetic_available(rcgjs_object::item::JsName::from(name), None)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained MIR fixture covering windowed chunk slice, array_ref, and fail-closed escapes"
)]
fn build_fat_windowed_chunk_slice_and_fail_closed_escapes() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::plan::Plan;
    use crate::opts::{Opts, Profile};
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RBlockId, RTerm, ValueDef};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};

    let interns = Interns::new();
    let t_u8 = TypeId(1);
    let t_usize = TypeId(2);
    let t_arr16 = TypeId(3);
    let t_slice_arr16 = TypeId(4);
    let t_raw_arr16 = TypeId(5);
    let t_ref_arr16 = TypeId(6);
    let t_ref_slice_arr16 = TypeId(7);
    let t_unit = TypeId(8);

    let mut table = TypeTable::new();
    table.insert(mk_scalar_type_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W8,
        },
        1,
    ));
    table.insert(mk_scalar_type_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        3,
        TypeKind::Array {
            element: t_u8,
            length: 16,
        },
        16,
    ));
    table.insert(mk_scalar_type_desc(4, TypeKind::Slice(t_arr16), 0));
    table.insert(mk_scalar_type_desc(
        5,
        TypeKind::RawPointer {
            pointee: t_arr16,
            mutable: false,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        6,
        TypeKind::Reference {
            pointee: t_arr16,
            mutable: false,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        7,
        TypeKind::Reference {
            pointee: t_slice_arr16,
            mutable: false,
        },
        8,
    ));
    table.insert(mk_scalar_type_desc(8, TypeKind::Tuple(Vec::new()), 0));

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 42,
        },
        instantiation: 1,
    };
    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
    let summary = mk_test_summary("chunk_test");
    let plan = Plan::default();
    let clean_bv = ByteViewPlan::ProxyFreeElideScalar;

    // 1. Non-escaping chunk slice: SliceView -> PtrMetadata + Cast(*const [u8; 16]) -> Offset -> BorrowView([Deref]).
    let func_ok = Func {
        item,
        sig: Signature {
            arguments: vec![t_raw_arr16, t_usize],
            result: t_usize,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_raw_arr16),
            vdef(t_usize),
            vdef(t_ref_slice_arr16),
            vdef(t_usize),
            vdef(t_raw_arr16),
            vdef(t_raw_arr16),
            vdef(t_ref_arr16),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::SliceView {
                        ptr: ValueId(0),
                        len: ValueId(1),
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: ValueId(2),
                        ty: t_usize,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: t_ref_slice_arr16,
                        to: t_raw_arr16,
                    },
                ),
                mk_op(
                    Some(5),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(4),
                        r: ValueId(1),
                        ty: t_raw_arr16,
                    },
                ),
                mk_op(
                    Some(6),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(5)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(3))),
        }]),
    };
    let mut cx_ok = JsCx::new(&func_ok, &plan, &table, &interns, &opts, &summary, None);
    cx_ok.env.byte_views = clean_bv;
    let win_data = ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16);
    let fat_ok = cx_ok
        .build_fat(
            t_slice_arr16,
            false,
            Some(t_raw_arr16),
            win_data.clone(),
            jsast::id("n"),
        )
        .expect("build_fat ok");
    let fat_ok_js = jsast::expr_to_string(&fat_ok);
    assert_eq!(
        fat_ok_js, "{ $b: buf, $o: off, $l: n, $w: 16 }",
        "non-escaping chunk slice must avoid __rt.chunk_slice Proxy: {fat_ok_js}"
    );
    // 1b. Sequence-wrapped window slot `(tmp = x, { $b, $o, $w })` (e.g. from inlined `sfp`)
    //     must also stay windowed rather than falling back to `__rt.chunk_slice`.
    let seq_win_data = Expr::Seq(vec![
        jsast::assign(jsast::AssignTarget::ident("tmp"), jsast::id("x")),
        win_data.clone(),
    ]);
    let fat_seq = cx_ok
        .build_fat(
            t_slice_arr16,
            false,
            Some(t_raw_arr16),
            seq_win_data,
            jsast::id("n"),
        )
        .expect("build_fat seq");
    let fat_seq_js = jsast::expr_to_string(&fat_seq);
    assert!(
        !fat_seq_js.contains("__rt.chunk_slice(") && fat_seq_js.contains("$w: 16"),
        "sequence-wrapped non-escaping chunk slice must stay windowed: {fat_seq_js}"
    );

    // 2. Fail-closed: returning the chunk slice MUST keep `__rt.chunk_slice`.
    let mut func_escape = func_ok.clone();
    func_escape.sig.result = t_ref_slice_arr16;
    func_escape.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(2)));
    let mut cx_esc = JsCx::new(&func_escape, &plan, &table, &interns, &opts, &summary, None);
    cx_esc.env.byte_views = clean_bv;
    let fat_esc = cx_esc
        .build_fat(
            t_slice_arr16,
            false,
            Some(t_raw_arr16),
            win_data.clone(),
            jsast::id("n"),
        )
        .expect("build_fat esc");
    assert!(
        jsast::expr_to_string(&fat_esc).contains("__rt.chunk_slice("),
        "escaping chunk slice MUST fall back to __rt.chunk_slice"
    );

    // 3. Fail-closed: direct `Proj::Index` on chunk slice MUST keep `__rt.chunk_slice`.
    let mut func_idx = func_ok;
    func_idx.blocks[RBlockId(0)].plain_ops[4] = mk_op(
        Some(6),
        OpKind::BorrowView {
            root: Root::Value(ValueId(2)),
            path: vec![Proj::Deref, Proj::Index(ValueId(1))],
            mutable: false,
        },
    );
    let mut cx_idx = JsCx::new(&func_idx, &plan, &table, &interns, &opts, &summary, None);
    cx_idx.env.byte_views = clean_bv;
    let fat_idx = cx_idx
        .build_fat(
            t_slice_arr16,
            false,
            Some(t_raw_arr16),
            win_data,
            jsast::id("n"),
        )
        .expect("build_fat idx");
    assert!(
        jsast::expr_to_string(&fat_idx).contains("__rt.chunk_slice("),
        "direct Proj::Index on chunk slice MUST fall back to __rt.chunk_slice"
    );

    // 4. `raw_array_to_ref` emits `subarray` fast path for identity-free `&[u8; 16]` and
    //    falls back to `__rt.array_ref` when `&[u8; 16]` escapes to `Return`.
    let func_arr_local = Func {
        item,
        sig: Signature {
            arguments: vec![t_raw_arr16],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_raw_arr16), vdef(t_ref_arr16)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![mk_op(
                Some(1),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
            )],
            term: RTerm::Return(None),
        }]),
    };
    let mut cx_arr = JsCx::new(
        &func_arr_local,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        None,
    );
    cx_arr.env.byte_views = clean_bv;
    let ref_fast = cx_arr.raw_array_to_ref(
        t_arr16,
        t_u8,
        16,
        ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16),
    );
    let ref_fast_js = jsast::expr_to_string(&ref_fast);
    assert!(
        ref_fast_js.contains("buf.subarray(off, off + 16)"),
        "identity-free &[u8; 16] must emit subarray fast path: {ref_fast_js}"
    );

    let mut func_arr_esc = func_arr_local;
    func_arr_esc.sig.result = t_ref_arr16;
    func_arr_esc.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(1)));
    let mut cx_arr_esc = JsCx::new(
        &func_arr_esc,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        None,
    );
    cx_arr_esc.env.byte_views = clean_bv;
    let ref_esc = cx_arr_esc.raw_array_to_ref(
        t_arr16,
        t_u8,
        16,
        ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16),
    );
    assert!(
        jsast::expr_to_string(&ref_esc).starts_with("__rt.array_ref("),
        "escaping &[u8; 16] must keep __rt.array_ref"
    );
}

#[test]
fn inline_unscale_scalar_read_write_and_array_overwrite_execute_in_node() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::plan::Plan;
    use crate::opts::{Opts, Profile};
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};

    let interns = Interns::new();
    let t_u8 = TypeId(1);
    let t_u16 = TypeId(2);
    let t_i16 = TypeId(3);
    let t_u32 = TypeId(4);
    let t_i32 = TypeId(5);
    let t_u64 = TypeId(6);
    let t_i64 = TypeId(7);
    let t_arr16 = TypeId(8);
    let t_unit = TypeId(9);

    let mut table = TypeTable::new();
    table.insert(mk_scalar_type_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W8,
        },
        1,
    ));
    table.insert(mk_scalar_type_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W16,
        },
        2,
    ));
    table.insert(mk_scalar_type_desc(
        3,
        TypeKind::Integer {
            signed: true,
            width: rcgjs_object::jir::types::IntWidth::W16,
        },
        2,
    ));
    table.insert(mk_scalar_type_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        5,
        TypeKind::Integer {
            signed: true,
            width: rcgjs_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        6,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W64,
        },
        8,
    ));
    table.insert(mk_scalar_type_desc(
        7,
        TypeKind::Integer {
            signed: true,
            width: rcgjs_object::jir::types::IntWidth::W64,
        },
        8,
    ));
    table.insert(mk_scalar_type_desc(
        8,
        TypeKind::Array {
            element: t_u8,
            length: 16,
        },
        16,
    ));
    table.insert(mk_scalar_type_desc(9, TypeKind::Tuple(Vec::new()), 0));

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 77,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![],
            plain_ops: vec![],
            term: RTerm::Return(None),
        }]),
    };
    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
    let summary = mk_test_summary("unscale_test");
    let plan = Plan::default();
    let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);
    cx.env.byte_views = ByteViewPlan::ProxyFreeElideScalar;

    let unscale_call = |width: f64, kind: &str| {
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
    let r_u16 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(2.0, "u16")));
    let r_i16 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(2.0, "i16")));
    let r_u32 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(4.0, "u32")));
    let r_i32 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(4.0, "i32")));
    let r_u64 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(8.0, "u64")));
    let r_i64 = jsast::expr_to_string(&cx.slot_element_read_scalar(unscale_call(8.0, "i64")));
    // Fail-closed: non-integer kind `"f32"` or mismatched width must NOT inline.
    assert!(cx
        .try_inline_unscale_scalar_read_from_ast(&unscale_call(4.0, "f32"))
        .is_none());
    assert!(cx
        .try_inline_unscale_scalar_read_from_ast(&unscale_call(2.0, "u32"))
        .is_none());

    let w_u32_stmts = cx
        .try_inline_unscale_scalar_write(t_u32, &unscale_call(4.0, "u32"), &jsast::id("val"))
        .expect("u32 write");
    let w_u64_stmts = cx
        .try_inline_unscale_scalar_write(t_u64, &unscale_call(8.0, "u64"), &jsast::id("val"))
        .expect("u64 write");
    let w_u32 = jsast::stmt_to_string(&Stmt::Block(w_u32_stmts));
    let w_u64 = jsast::stmt_to_string(&Stmt::Block(w_u64_stmts));

    // `overwrite_indirect` on `[u8; 16]` strips `.slice()` and emits `ArrayBuffer.isView` + `.set`.
    let slice_src = jsast::method_call(jsast::id("src"), "slice", vec![]);
    let ov_stmts = cx
        .overwrite_indirect(t_arr16, jsast::id("dst"), slice_src)
        .expect("overwrite [u8; 16]");
    let ov_js = jsast::stmt_to_string(&Stmt::Block(ov_stmts));
    assert!(
        ov_js.contains("dst.set(src)"),
        "must strip .slice(): {ov_js}"
    );
    assert!(!ov_js.contains("__rt.overwrite"), "{ov_js}");

    // Verify unused types still bind cleanly (`t_u16`, `t_i16`, `t_i32`, `t_i64`).
    assert!(cx
        .try_inline_unscale_scalar_write(t_u16, &unscale_call(2.0, "u16"), &jsast::id("val"))
        .is_some());
    assert!(cx
        .try_inline_unscale_scalar_write(t_i16, &unscale_call(2.0, "i16"), &jsast::id("val"))
        .is_some());
    assert!(cx
        .try_inline_unscale_scalar_write(t_i32, &unscale_call(4.0, "i32"), &jsast::id("val"))
        .is_some());
    assert!(cx
        .try_inline_unscale_scalar_write(t_i64, &unscale_call(8.0, "i64"), &jsast::id("val"))
        .is_some());

    let temps = cx.temps().join(", ");
    let script = format!(
        "{shim}\n\
         let {temps};\n\
         const readU16 = (p) => {r_u16};\n\
         const readI16 = (p) => {r_i16};\n\
         const readU32 = (p) => {r_u32};\n\
         const readI32 = (p) => {r_i32};\n\
         const readU64 = (p) => {r_u64};\n\
         const readI64 = (p) => {r_i64};\n\
         const writeU32 = (p, val) => {w_u32};\n\
         const writeU64 = (p, val) => {w_u64};\n\
         const copy16 = (dst, src) => {ov_js};\n\
         const u8 = new Uint8Array([0, 0, 0, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0xfe, 0xff]);\n\
         const p3 = {{ $b: u8, $o: 3 }};\n\
         if (readU16(p3) !== 0x3210) throw new Error('u16');\n\
         if (readI16({{ $b: u8, $o: 11 }}) !== -2) throw new Error('i16');\n\
         if (readU32(p3) !== 0x76543210) throw new Error('u32');\n\
         if (readI32({{ $b: u8, $o: 7 }}) !== -19088744) throw new Error('i32');\n\
         if (readU64(p3) !== 0xfedcba9876543210n) throw new Error('u64');\n\
         if (readI64(p3) !== BigInt.asIntN(64, 0xfedcba9876543210n)) throw new Error('i64');\n\
         // Scaled byte view falls back cleanly to __rt.unscale_scalar.\n\
         const u32src = new Uint32Array([0x11223344, 0x55667788]);\n\
         const scaled = __rt.scale_scalar({{ $b: u32src, $o: 0 }}, 4, 'u32');\n\
         if (readU32(scaled) !== 0x11223344) throw new Error('scaled u32 fallback');\n\
         const plainArr = [0xfe, 0xff, 0xff, 0xff];\n\
         if (readI32({{ $b: plainArr, $o: 0 }}) !== -2) throw new Error('plain arr i32');\n\
         if (readU32({{ $b: plainArr, $o: 0 }}) !== 0xfffffffe) throw new Error('plain arr u32');\n\
         const out = new Uint8Array(12);\n\
         writeU32({{ $b: out, $o: 1 }}, 0xdeadbeef);\n\
         if (readU32({{ $b: out, $o: 1 }}) !== 0xdeadbeef) throw new Error('write u32');\n\
         writeU64({{ $b: out, $o: 2 }}, 0xfedcba9876543210n);\n\
         if (readU64({{ $b: out, $o: 2 }}) !== 0xfedcba9876543210n) throw new Error('write u64');\n\
         const s16 = new Uint8Array(16).map((_, i) => i + 1);\n\
         const d16 = new Uint8Array(16);\n\
         copy16(d16, s16);\n\
         if (d16[0] !== 1 || d16[15] !== 16) throw new Error('copy16 ta');\n\
         const dArr = new Array(16).fill(0);\n\
         copy16(dArr, s16);\n\
         if (dArr[0] !== 1 || dArr[15] !== 16) throw new Error('copy16 arr');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn v7_track_7a_zero_ptr_wrapping_add_alloc_impl_name_and_slot_struct_put() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::JsCx;
    use crate::lower::plan::Plan;
    use crate::opts::{Opts, Profile};
    use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RTerm, ValueDef, ValueId};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::semantic::{AbiSignature, ConstTree, ItemId, Signature};
    use rcgjs_object::jir::types::FieldKey;

    // 1. Strict authentication of `is_alloc_impl_link_name`.
    assert!(is_alloc_impl_link_name(
        "alloc$alloc$impl_1_alloc_impl$h0123456789abcdef"
    ));
    assert!(is_alloc_impl_link_name(
        "alloc$alloc$impl_2_alloc_impl_runtime$h0123456789abcdef$n1"
    ));
    assert!(!is_alloc_impl_link_name(
        "user$alloc$impl_1_alloc_impl$h0123456789abcdef"
    ));
    assert!(!is_alloc_impl_link_name(
        "alloc$alloc$impl_1_dealloc$h0123456789abcdef"
    ));
    assert!(!is_alloc_impl_link_name(
        "alloc$alloc$impl_abc_alloc_impl$h0123456789abcdef"
    ));

    // 2. Build types: u8, u32, unit, and plain 2-field struct `Pair { a: u32, b: u32 }`.
    let mut interns = Interns::new();
    let pair_name = interns.intern_str("Pair");
    let fa = interns.intern_str("a");
    let fb = interns.intern_str("b");
    let t_u8 = TypeId(1);
    let t_u32 = TypeId(2);
    let t_unit = TypeId(3);
    let t_pair = TypeId(4);
    let t_ptr_u8 = TypeId(5);
    let mut u8_desc = make_usize_desc(1);
    u8_desc.kind = TypeKind::Integer {
        signed: false,
        width: rcgjs_object::jir::types::IntWidth::W8,
    };
    u8_desc.layout = LayoutFacts::sized(1, std::num::NonZeroU64::MIN);
    u8_desc.js.int = Some(rcgjs_object::jir::types::IntFacts {
        signed: false,
        width: rcgjs_object::jir::types::IntWidth::W8,
    });
    u8_desc.js.byte_element = true;
    interns.types.insert(u8_desc);
    let mut u32_desc = make_usize_desc(2);
    u32_desc.js.int = Some(rcgjs_object::jir::types::IntFacts {
        signed: false,
        width: rcgjs_object::jir::types::IntWidth::W32,
    });
    interns.types.insert(u32_desc);
    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(vec![]),
        layout: LayoutFacts::zst(),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_unit,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    interns.types.insert(make_struct_desc(
        4,
        8,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(fa),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(fb),
                ty: t_u32,
                offset: 4,
            },
        ],
        pair_name,
    ));
    interns.types.insert(TypeDescriptor {
        id: t_ptr_u8,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_u8,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ptr_u8,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });

    // v0: u32 count param, v1: Const(0) null ptr
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 88,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_u32],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            ValueDef {
                ty: t_u32,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_ptr_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            }],
            term: RTerm::Return(None),
        }]),
    };
    let mut plan = Plan::default();
    plan.names.insert(ValueId(0), "cnt".to_owned());
    plan.names.insert(ValueId(1), "nullp".to_owned());
    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
    let summary = mk_test_summary("ptr_7a");
    let mut raw_field_projected_defs = std::collections::BTreeSet::new();
    raw_field_projected_defs.insert(DefinitionId {
        crate_id: 1,
        local_hash: 4,
    });
    let heap = HeapPlan {
        non_rc_raw_alloc_reachable: true,
        all_adts_boxed: false,
        raw_field_projected_defs,
        ..HeapPlan::default()
    };
    let mut cx = JsCx::new(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        None,
    )
    .with_heap(Some(&heap));
    cx.env.byte_views = ByteViewPlan::ProxyFreeElideScalar;

    // 3. `ptr_wrapping_add` folds both literal 0 and proven-zero SSA Ident for u8 (size 1) and u32 (size 4).
    let fold_u8_lit = cx.ptr_wrapping_add(t_u8, jsast::num(0), jsast::id("cnt"));
    assert_eq!(jsast::expr_to_string(&fold_u8_lit), "cnt");
    let fold_u8_ssa = cx.ptr_wrapping_add(t_u8, jsast::id("nullp"), jsast::id("cnt"));
    assert_eq!(jsast::expr_to_string(&fold_u8_ssa), "cnt");
    let fold_u32_ssa = cx.ptr_wrapping_add(t_u32, jsast::id("nullp"), jsast::id("cnt"));
    assert_eq!(jsast::expr_to_string(&fold_u32_ssa), "cnt * 4");
    let non_zero = cx.ptr_wrapping_add(t_u8, jsast::id("live_ptr"), jsast::id("cnt"));
    assert!(jsast::expr_to_string(&non_zero).contains("__rt.offset("));

    // 4. `write_indirect` inlines slot struct store for fixed-shape plain struct without calling `_put`.
    let slot_stmts = cx
        .write_indirect(
            t_pair,
            jsast::index(jsast::id("buf"), jsast::id("off")),
            jsast::object_of(vec![("a", jsast::id("va")), ("b", jsast::id("vb"))]),
        )
        .expect("inline slot struct put");
    let slot_js = jsast::stmt_to_string(&Stmt::Block(slot_stmts));
    assert!(
        !slot_js.contains("__rt._put") && !slot_js.contains("__rt.overwrite"),
        "fixed-shape plain struct slot put should inline:\n{slot_js}"
    );

    // 5. Execute inlined slot store + shim fast paths (`_put`, `resolve_addr`, `slice_from_parts`, `byte_slice_ref`, `_retype`) in Node.
    let temps = cx.temps().join(", ");
    let temps_decl = if temps.is_empty() {
        String::new()
    } else {
        format!("let {temps};\n")
    };
    let script = format!(
        "{shim}\n\
         {temps_decl}\
         const storePair = (buf, off, va, vb) => {slot_js};\n\
         const arr = [undefined];\n\
         storePair(arr, 0, 10, 20);\n\
         const firstRef = arr[0];\n\
         if (firstRef.a !== 10 || firstRef.b !== 20) throw new Error('empty slot store');\n\
         storePair(arr, 0, 30, 40);\n\
         if (arr[0] !== firstRef || firstRef.a !== 30 || firstRef.b !== 40) throw new Error('in-place overwrite failed');\n\
         // _put fast paths: primitive & heap === false.\n\
         const b = [{{ x: 1 }}];\n\
         const orig = b[0];\n\
         __rt._put(b, 0, {{ x: 9 }}, false);\n\
         if (b[0] !== orig || orig.x !== 9) throw new Error('_put heap=false overwrite');\n\
         __rt._put(b, 1, 77);\n\
         if (b[1] !== 77) throw new Error('_put primitive');\n\
         // resolve_addr empty-table fast return.\n\
         if (__rt.resolve_addr(8192, 4) !== 8192) throw new Error('resolve_addr empty');\n\
         // slice_from_parts / byte_slice_ref fast path when _bv === null.\n\
         const raw = new Uint8Array([5, 6, 7]);\n\
         const sp = __rt.slice_from_parts({{ $b: raw, $o: 1 }}, 2);\n\
         if (sp.$b !== raw || sp.$o !== 1 || sp.$l !== 2) throw new Error('sfp');\n\
         const bs = __rt.byte_slice_ref({{ $b: raw, $o: 0, $l: 3 }});\n\
         if (bs.$b !== raw || bs.$l !== 3) throw new Error('bsr');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn inline_overwrite_uniform_int_tag_skips_zst_and_allows_12_keys() {
    use crate::lower::plan::Plan;
    use crate::opts::{Opts, Profile};
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};

    let mut interns = Interns::new();
    let t_u32 = TypeId(1);
    let t_zst = TypeId(2);
    let t_enum12 = TypeId(3);

    let mut table = TypeTable::new();
    table.insert(mk_scalar_type_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    let mut zst_d = mk_scalar_type_desc(2, TypeKind::Tuple(Vec::new()), 0);
    zst_d.layout = LayoutFacts::zst();
    table.insert(zst_d);

    // 2-variant IntTag enum with 12 non-ZST payload keys + 1 ZST field `_z`.
    let v0_name = interns.intern_str("Full");
    let v1_name = interns.intern_str("Empty");
    let mut v0_fields = Vec::new();
    for i in 0..12 {
        let k = interns.intern_str(&format!("k{i}"));
        v0_fields.push(FieldDescriptor {
            key: FieldKey::Name(k),
            ty: t_u32,
            offset: 4 + (i * 4) as u64,
        });
    }
    v0_fields.push(FieldDescriptor {
        key: FieldKey::Name(interns.intern_str("_z")),
        ty: t_zst,
        offset: 52,
    });
    table.insert(TypeDescriptor {
        id: t_enum12,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 88,
            },
            args: Vec::new(),
            kind: rcgjs_object::jir::types::AdtKind::Enum {
                variants: vec![
                    VariantDescriptor {
                        name: v0_name,
                        fields: v0_fields,
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: v1_name,
                        fields: Vec::new(),
                        logical_discr: 1,
                    },
                ],
                tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
        },
        layout: LayoutFacts::sized(56, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_enum12,
            unsized_tail: None,
            enum_repr: Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    table.set_specialized_enum_repr(
        t_enum12,
        rcgjs_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
    );

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 89,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![],
            result: t_zst,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![],
            plain_ops: vec![],
            term: RTerm::Return(None),
        }]),
    };
    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
    let summary = mk_test_summary("overwrite_12");
    let plan = Plan::default();
    let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);

    // Literal overwrite with a dead `_z: undefined` entry still inlines cleanly, writes TAG + k0..k11, and skips `_z`.
    let stmts = cx
        .try_inline_overwrite(
            t_enum12,
            jsast::id("dst"),
            jsast::object_of(vec![("TAG", jsast::num(1)), ("_z", jsast::undefined())]),
        )
        .expect("12-key IntTag enum must inline overwrite");
    let rendered = jsast::program_to_string(&stmts);
    assert!(rendered.contains("dst.TAG = 1;"), "{rendered}");
    assert!(rendered.contains("dst.k0 = undefined;"), "{rendered}");
    assert!(rendered.contains("dst.k11 = undefined;"), "{rendered}");
    assert!(
        !rendered.contains("dst._z"),
        "must skip ZST field: {rendered}"
    );
}

#[test]
fn duplicable_rejects_repeated_key_with_effectful_object_property() {
    let effect_obj = jsast::object_of(vec![
        ("a", jsast::call(jsast::id("side_effect"), vec![])),
        ("z", jsast::num(1)),
    ]);
    assert!(
        duplicable(&effect_obj, &["a"]),
        "single read of effectful property with droppable siblings may fold"
    );
    assert!(
        !duplicable(&effect_obj, &["a", "a"]),
        "repeated read of effectful property must not duplicate side_effect()"
    );
    let pure_obj = jsast::object_of(vec![("a", jsast::id("x")), ("z", jsast::num(1))]);
    assert!(
        duplicable(&pure_obj, &["a", "a"]),
        "repeated read of droppable property stays duplicable"
    );
}

#[test]
fn typed_pointer_carriers_are_zero_cost_and_build_canonical_forms() {
    assert_eq!(std::mem::size_of::<SlotExpr>(), std::mem::size_of::<Expr>());
    assert_eq!(
        std::mem::size_of::<ScaledSlotExpr>(),
        std::mem::size_of::<Expr>()
    );
    assert_eq!(
        std::mem::size_of::<WindowSlotExpr>(),
        std::mem::size_of::<Expr>()
    );
    assert_eq!(
        std::mem::size_of::<FatSliceExpr>(),
        std::mem::size_of::<Expr>()
    );
    assert_eq!(
        std::mem::size_of::<RawPtrExpr>(),
        std::mem::size_of::<Expr>()
    );
    assert_eq!(std::mem::size_of::<RefExpr>(), std::mem::size_of::<Expr>());

    let slot = SlotExpr::new(jsast::id("buf"), jsast::num(2));
    assert_eq!(jsast::expr_to_string(slot.as_expr()), "{ $b: buf, $o: 2 }");

    let scaled: ScaledSlotExpr = slot.scale(4, None, None);
    assert_eq!(
        jsast::expr_to_string(scaled.as_expr()),
        "__rt.scale({ $b: buf, $o: 2 }, 4)"
    );
    let unscaled: SlotExpr = scaled.unscale(4, jsast::null(), None, None);
    assert_eq!(
        jsast::expr_to_string(unscaled.as_expr()),
        "__rt.unscale(__rt.scale({ $b: buf, $o: 2 }, 4), 4, null)"
    );

    let win = WindowSlotExpr::new(jsast::id("buf"), jsast::num(0), 8);
    assert_eq!(
        jsast::expr_to_string(win.as_expr()),
        "{ $b: buf, $o: 0, $w: 8 }"
    );
    let unwound: SlotExpr = win.unwindow(8);
    assert_eq!(
        jsast::expr_to_string(unwound.as_expr()),
        "{ $b: buf, $o: 0 }"
    );

    let slice = FatSliceExpr::new(jsast::id("buf"), jsast::num(1), jsast::num(5));
    assert_eq!(
        jsast::expr_to_string(slice.as_expr()),
        "{ $b: buf, $o: 1, $l: 5 }"
    );
    assert_eq!(
        jsast::expr_to_string(&slice.eq(FatSliceExpr::from_expr(jsast::id("other")))),
        "__rt.slice_ptr_eq({ $b: buf, $o: 1, $l: 5 }, other)"
    );

    let raw_ref = RefExpr::from_expr(jsast::id("obj")).into_raw_indirect();
    assert_eq!(jsast::expr_to_string(raw_ref.as_expr()), "__rt.box(obj)");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers owned-field read_array, per-value/nested chunk slices, identity-free array_ref, and non-byte slice_from_parts inlining"
)]
fn phase1d_read_array_chunk_slice_array_ref_and_non_byte_sfp() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::place::JsPlace;
    use crate::lower::plan::Plan;
    use crate::opts::{Opts, Profile};
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RBlockId, RTerm, ValueDef};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use rcgjs_object::jir::types::{FieldDescriptor, TransparentField};

    let mut interns = Interns::new();
    let wrap_name = interns.intern_str("WrapArr16");
    let copy_no_sym = interns.intern_str("copy_nonoverlapping");
    let copy_sym = interns.intern_str("copy");

    let t_u8 = TypeId(1);
    let t_usize = TypeId(2);
    let t_arr16 = TypeId(3);
    let t_wrap_arr16 = TypeId(4);
    let t_slice_arr16 = TypeId(5);
    let t_slice_wrap16 = TypeId(6);
    let t_raw_arr16 = TypeId(7);
    let t_raw_wrap16 = TypeId(8);
    let t_ref_arr16 = TypeId(9);
    let t_ref_slice_arr16 = TypeId(10);
    let t_ref_slice_wrap16 = TypeId(11);
    let t_raw_u8 = TypeId(12);
    let t_slice_u8 = TypeId(13);
    let t_ref_slice_u8 = TypeId(14);
    let t_slice_u32 = TypeId(15);
    let t_raw_u32 = TypeId(16);
    let t_unit = TypeId(17);

    let mut table = TypeTable::new();
    table.insert(mk_scalar_type_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    ));
    table.insert(mk_scalar_type_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        3,
        TypeKind::Array {
            element: t_u8,
            length: 16,
        },
        16,
    ));
    let mut wrap_desc = mk_scalar_type_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 700,
            },
            args: Vec::new(),
            kind: AdtKind::Struct {
                name: wrap_name,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_arr16,
                    offset: 0,
                }],
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
        },
        16,
    );
    wrap_desc.js.peeled = t_arr16;
    wrap_desc.js.transparent = Some(TransparentField {
        field: 0,
        ty: t_arr16,
    });
    table.insert(wrap_desc);
    table.insert(mk_scalar_type_desc(5, TypeKind::Slice(t_arr16), 0));
    table.insert(mk_scalar_type_desc(6, TypeKind::Slice(t_wrap_arr16), 0));
    table.insert(mk_scalar_type_desc(
        7,
        TypeKind::RawPointer {
            pointee: t_arr16,
            mutable: false,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        8,
        TypeKind::RawPointer {
            pointee: t_wrap_arr16,
            mutable: false,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        9,
        TypeKind::Reference {
            pointee: t_arr16,
            mutable: false,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        10,
        TypeKind::Reference {
            pointee: t_slice_arr16,
            mutable: false,
        },
        8,
    ));
    table.insert(mk_scalar_type_desc(
        11,
        TypeKind::Reference {
            pointee: t_slice_wrap16,
            mutable: false,
        },
        8,
    ));
    table.insert(mk_scalar_type_desc(
        12,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: false,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(13, TypeKind::Slice(t_u8), 0));
    table.insert(mk_scalar_type_desc(
        14,
        TypeKind::Reference {
            pointee: t_slice_u8,
            mutable: false,
        },
        8,
    ));
    table.insert(mk_scalar_type_desc(15, TypeKind::Slice(t_usize), 0));
    table.insert(mk_scalar_type_desc(
        16,
        TypeKind::RawPointer {
            pointee: t_usize,
            mutable: false,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(17, TypeKind::Tuple(Vec::new()), 0));

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 701,
        },
        instantiation: 1,
    };
    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
    let summary = mk_test_summary("phase1d");
    let plan = Plan::default();
    let clean_bv = ByteViewPlan::ProxyFreeElideScalar;

    // 1. OwnedField `read_array` + `place.rs::read_place(JsPlace::Array)` inlining.
    let dummy_func = Func {
        item,
        sig: Signature {
            arguments: vec![t_raw_arr16, t_usize],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_raw_arr16), vdef(t_usize)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };
    let clean_heap = crate::analysis::heap::HeapPlan {
        non_rc_raw_alloc_reachable: false,
        ..crate::analysis::heap::HeapPlan::default()
    };
    let mut cx = JsCx::with_plans(
        &dummy_func,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        crate::lower::js::ProgramPlans {
            byte_views: clean_bv,
            heap: Some(&clean_heap),
            ..crate::lower::js::ProgramPlans::default()
        },
    );
    let win_place = JsPlace::Array {
        pointer: ptr::window_slot(jsast::id("buf"), jsast::id("off"), 4),
        element: t_u8,
        length: 4,
        pod_flat: None,
    };
    assert_eq!(
        jsast::expr_to_string(&cx.read_place(&win_place)),
        "[buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]"
    );
    // OwnedField works even under RawByteDerefs + raw_alloc: small scalar expands for SROA,
    // large returns prop directly.
    let mut cx_dirty = JsCx::new(&dummy_func, &plan, &table, &interns, &opts, &summary, None);
    cx_dirty.env.byte_views = ByteViewPlan::RawByteDerefs;
    let owned_small = JsPlace::Array {
        pointer: ptr::owned_field_slot(jsast::id("s"), jsast::string("seeds")),
        element: t_u8,
        length: 4,
        pod_flat: None,
    };
    assert_eq!(
        jsast::expr_to_string(&cx_dirty.read_place(&owned_small)),
        "[s.seeds[0], s.seeds[1], s.seeds[2], s.seeds[3]]"
    );
    let owned_large = JsPlace::Array {
        pointer: ptr::owned_field_slot(jsast::id("s"), jsast::string("block")),
        element: t_u8,
        length: 64,
        pod_flat: None,
    };
    assert_eq!(
        jsast::expr_to_string(&cx_dirty.read_place(&owned_large)),
        "s.block"
    );

    // 2. Per-SSA-value chunk slice windowing + nested SliceView through transparent WrapArr16.
    //    v0 (param *const u8) -> v1 (Cast *const [u8; 16], window slot)
    //    v3 (non-escaping outer chunk slice) -> v4 (Cast *const [u8; 16])
    //       -> v5 (Cast *const WrapArr16) -> v6 (nested SliceView &[WrapArr16])
    //       -> v7 (Cast *const WrapArr16) -> v8 (BorrowView [Deref, Field(0), ConstantIndex(2)])
    //    v9 (escaping second chunk slice of the same type returned from fn) MUST NOT poison v3/v6!
    let func_per_val = Func {
        item,
        sig: Signature {
            arguments: vec![t_raw_u8, t_usize],
            result: t_ref_slice_arr16,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_raw_u8),           // 0: *const u8
            vdef(t_usize),            // 1: len
            vdef(t_raw_arr16),        // 2: Cast(*const u8 -> *const [u8; 16])
            vdef(t_ref_slice_arr16),  // 3: non-escaping outer chunk slice
            vdef(t_raw_arr16),        // 4
            vdef(t_raw_wrap16),       // 5
            vdef(t_ref_slice_wrap16), // 6: nested chunk slice of transparent WrapArr16
            vdef(t_raw_wrap16),       // 7
            vdef(t_raw_u8),           // 8
            vdef(t_ref_slice_arr16),  // 9: escaping chunk slice
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_raw_u8,
                        to: t_raw_arr16,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::SliceView {
                        ptr: ValueId(2),
                        len: ValueId(1),
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: t_ref_slice_arr16,
                        to: t_raw_arr16,
                    },
                ),
                mk_op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(4),
                        from: t_raw_arr16,
                        to: t_raw_wrap16,
                    },
                ),
                mk_op(
                    Some(6),
                    OpKind::SliceView {
                        ptr: ValueId(5),
                        len: ValueId(1),
                    },
                ),
                mk_op(
                    Some(7),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(6),
                        from: t_ref_slice_wrap16,
                        to: t_raw_wrap16,
                    },
                ),
                mk_op(
                    Some(8),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(7)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: t_arr16,
                            },
                            Proj::ConstantIndex {
                                offset: 2,
                                min_length: 16,
                                from_end: false,
                            },
                        ],
                        mutable: false,
                    },
                ),
                mk_op(
                    Some(9),
                    OpKind::SliceView {
                        ptr: ValueId(2),
                        len: ValueId(1),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(9))),
        }]),
    };
    let mut cx_pv = JsCx::new(
        &func_per_val,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        None,
    );
    cx_pv.env.byte_views = clean_bv;
    let win16 = ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16);
    let fat_v3 = cx_pv
        .build_fat_for_value(
            Some(ValueId(3)),
            Some(ValueId(2)),
            t_slice_arr16,
            false,
            Some(t_raw_arr16),
            win16.clone(),
            jsast::id("n"),
        )
        .expect("v3");
    assert_eq!(
        jsast::expr_to_string(&fat_v3),
        "{ $b: buf, $o: off, $l: n, $w: 16 }",
        "non-escaping v3 must stay windowed despite escaping v9 of same type"
    );
    let fat_v6 = cx_pv
        .build_fat_for_value(
            Some(ValueId(6)),
            Some(ValueId(5)),
            t_slice_wrap16,
            false,
            Some(t_raw_wrap16),
            jsast::id("v5"),
            jsast::id("n"),
        )
        .expect("v6");
    assert_eq!(
        jsast::expr_to_string(&fat_v6),
        "{ $b: v5.$b, $o: v5.$o, $l: n, $w: 16 }",
        "nested SliceView of transparent WrapArr16 with proven windowed ptr must preserve $w without __rt.chunk_slice"
    );
    let fat_v9 = cx_pv
        .build_fat_for_value(
            Some(ValueId(9)),
            Some(ValueId(2)),
            t_slice_arr16,
            false,
            Some(t_raw_arr16),
            win16,
            jsast::id("n"),
        )
        .expect("v9");
    assert!(
        jsast::expr_to_string(&fat_v9).contains("__rt.chunk_slice("),
        "escaping v9 MUST still call __rt.chunk_slice"
    );

    // 3. Identity-free `array_ref`: accepts SliceView + RawView + Cast(PtrToPtr) + Offset + copy_nonoverlapping,
    //    but rejects overlapping `copy`.
    let func_id_free = Func {
        item,
        sig: Signature {
            arguments: vec![t_raw_arr16, t_raw_u8, t_usize],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_raw_arr16),    // 0
            vdef(t_raw_u8),       // 1: dst
            vdef(t_usize),        // 2: n
            vdef(t_ref_arr16),    // 3: BorrowView([Deref]) -> &[u8; 16]
            vdef(t_ref_slice_u8), // 4: Cast PointerCoercion -> &[u8]
            vdef(t_raw_u8),       // 5: Cast PtrToPtr -> *const u8
            vdef(t_raw_u8),       // 6: Binary(Offset)
            vdef(t_ref_slice_u8), // 7: SliceView
            vdef(t_raw_u8),       // 8: RawView([Deref, ConstantIndex(0)])
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: vec![
                mk_op(
                    Some(3),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(3),
                        from: t_ref_arr16,
                        to: t_ref_slice_u8,
                    },
                ),
                mk_op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(4),
                        from: t_ref_slice_u8,
                        to: t_raw_u8,
                    },
                ),
                mk_op(
                    Some(6),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(5),
                        r: ValueId(2),
                        ty: t_raw_u8,
                    },
                ),
                mk_op(
                    Some(7),
                    OpKind::SliceView {
                        ptr: ValueId(6),
                        len: ValueId(2),
                    },
                ),
                mk_op(
                    Some(8),
                    OpKind::RawView {
                        root: Root::Value(ValueId(7)),
                        path: vec![
                            Proj::Deref,
                            Proj::ConstantIndex {
                                offset: 0,
                                min_length: 1,
                                from_end: false,
                            },
                        ],
                        mutable: false,
                    },
                ),
                mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: copy_no_sym,
                        types: vec![t_u8],
                        args: vec![ValueId(8), ValueId(1), ValueId(2)],
                        fallback: None,
                        track_caller: rcgjs_object::jir::origin::CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };
    let mut cx_if = JsCx::new(
        &func_id_free,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        None,
    );
    cx_if.env.byte_views = clean_bv;
    let sub_fast = cx_if.raw_array_to_ref(
        t_arr16,
        t_u8,
        16,
        ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16),
    );
    assert!(
        jsast::expr_to_string(&sub_fast).contains("buf.subarray(off, off + 16)"),
        "identity-free SliceView/RawView/Offset/copy_nonoverlapping must emit subarray fast path"
    );

    // Negative: overlapping `copy` MUST keep `__rt.array_ref`.
    let mut func_overlap = func_id_free;
    func_overlap.blocks[RBlockId(0)].plain_ops[6] = mk_op(
        None,
        OpKind::Intrinsic {
            name: copy_sym,
            types: vec![t_u8],
            args: vec![ValueId(8), ValueId(1), ValueId(2)],
            fallback: None,
            track_caller: rcgjs_object::jir::origin::CallerLocation::None,
        },
    );
    let mut cx_ov = JsCx::new(
        &func_overlap,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        None,
    );
    cx_ov.env.byte_views = clean_bv;
    let ref_ov = cx_ov.raw_array_to_ref(
        t_arr16,
        t_u8,
        16,
        ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16),
    );
    assert!(
        jsast::expr_to_string(&ref_ov).starts_with("__rt.array_ref("),
        "overlapping copy MUST NOT bypass __rt.array_ref"
    );

    // 4. Non-byte `slice_from_parts` inlining on proven object slot literals & nested unwrap.
    let mut cx_sfp = JsCx::new(&dummy_func, &plan, &table, &interns, &opts, &summary, None);
    cx_sfp.env.byte_views = ByteViewPlan::RawByteDerefs;
    let vec_slot = ptr::slot(jsast::member(jsast::id("v"), "buf"), jsast::num(0));
    let inlined_vec = cx_sfp
        .build_fat(
            t_slice_u32,
            false,
            Some(t_raw_u32),
            vec_slot,
            jsast::id("n"),
        )
        .expect("vec slice");
    assert_eq!(
        jsast::expr_to_string(&inlined_vec),
        "{ $b: v.buf, $o: 0, $l: n }"
    );
    let nested_sfp = shim_call(
        ShimHelper::SliceFromParts,
        vec![jsast::id("raw_p"), jsast::id("n")],
    );
    let unwrapped = cx_sfp
        .build_fat(
            t_slice_u32,
            false,
            Some(t_raw_u32),
            nested_sfp,
            jsast::id("n"),
        )
        .expect("nested sfp");
    assert_eq!(
        jsast::expr_to_string(&unwrapped),
        "__rt.slice_from_parts(raw_p, n)"
    );
    // Negative: dangling numeric `$b` or string `$o` must keep `__rt.slice_from_parts`.
    let field_slot = ptr::slot(jsast::id("obj"), jsast::string("f"));
    let kept_field = cx_sfp
        .build_fat(
            t_slice_u32,
            false,
            Some(t_raw_u32),
            field_slot,
            jsast::num(1),
        )
        .expect("field slice");
    assert!(
        jsast::expr_to_string(&kept_field).contains("__rt.slice_from_parts("),
        "string-keyed field slot MUST keep __rt.slice_from_parts"
    );
}

#[test]
fn interprocedural_windowed_chunk_slice_call_and_abi_flat_fail_closed() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::ProgramPlans;
    use crate::lower::plan::Plan;
    use crate::lower::ActiveAbi;
    use crate::opts::{Opts, Profile};
    use crate::plan::abi_flat::{AbiPlan, FlatParam, FlatReturnMode, FlatSig};
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::JsName;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};

    let mut interns = Interns::new();
    let callee_sym = interns.intern_str("sha2$compress_blocks");
    let t_u8 = TypeId(1);
    let t_usize = TypeId(2);
    let t_arr16 = TypeId(3);
    let t_slice_arr16 = TypeId(4);
    let t_raw_arr16 = TypeId(5);
    let t_ref_slice_arr16 = TypeId(6);
    let t_unit = TypeId(7);

    let mut table = TypeTable::new();
    table.insert(mk_scalar_type_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    ));
    table.insert(mk_scalar_type_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        3,
        TypeKind::Array {
            element: t_u8,
            length: 16,
        },
        16,
    ));
    table.insert(mk_scalar_type_desc(4, TypeKind::Slice(t_arr16), 0));
    table.insert(mk_scalar_type_desc(
        5,
        TypeKind::RawPointer {
            pointee: t_arr16,
            mutable: false,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        6,
        TypeKind::Reference {
            pointee: t_slice_arr16,
            mutable: false,
        },
        8,
    ));
    table.insert(mk_scalar_type_desc(7, TypeKind::Tuple(Vec::new()), 0));

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };
    let caller_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 100,
        },
        instantiation: 1,
    };
    let callee_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 200,
        },
        instantiation: 1,
    };
    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
    let summary = mk_test_summary("chunk_caller");
    let plan = Plan::default();
    let win_data = ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16);

    let build_func_with_semantic = |semantic: CallSemantic| Func {
        item: caller_item,
        sig: Signature {
            arguments: vec![t_raw_arr16, t_usize],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_raw_arr16),
            vdef(t_usize),
            vdef(t_ref_slice_arr16),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::SliceView {
                        ptr: ValueId(0),
                        len: ValueId(1),
                    },
                ),
                mk_op(
                    None,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: callee_item,
                            link_name: callee_sym,
                        },
                        args: vec![ValueId(1), ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    let run_case =
        |func: &Func, win_map: Option<&BTreeMap<JsName, u64>>, abi: Option<&AbiPlan>| -> String {
            let mut cx = JsCx::with_plans(
                func,
                &plan,
                &table,
                &interns,
                &opts,
                &summary,
                ProgramPlans {
                    byte_views: ByteViewPlan::ProxyFreeElideScalar,
                    windowed_chunk_slice_params: win_map,
                    active_abi: abi.map(ActiveAbi::new),
                    ..ProgramPlans::for_opts(&opts)
                },
            );
            let expr = cx
                .build_fat_for_value(
                    Some(ValueId(2)),
                    Some(ValueId(0)),
                    t_slice_arr16,
                    false,
                    Some(t_raw_arr16),
                    win_data.clone(),
                    jsast::id("n"),
                )
                .expect("build_fat");
            jsast::expr_to_string(&expr)
        };

    let func_ord = build_func_with_semantic(CallSemantic::Ordinary);

    // 1. Positive: callee param 1 proven windowed-safe & unflattened -> zero Proxy!
    let mut ok_map = BTreeMap::new();
    ok_map.insert(JsName::new("sha2$compress_blocks".to_owned()), 1u64 << 1);
    let ok_js = run_case(&func_ord, Some(&ok_map), None);
    assert_eq!(
        ok_js, "{ $b: buf, $o: off, $l: n, $w: 16 }",
        "inter-procedural windowed chunk slice call must emit windowed object without Proxy: {ok_js}"
    );

    // 2. Adversarial: empty/missing map MUST fall back to `__rt.chunk_slice`.
    let empty_js = run_case(&func_ord, None, None);
    assert!(
        empty_js.contains("__rt.chunk_slice("),
        "unknown callee MUST fall back to __rt.chunk_slice: {empty_js}"
    );

    // 3. Adversarial: wrong param bit (bit 0 instead of bit 1) MUST fall back.
    let mut wrong_bit_map = BTreeMap::new();
    wrong_bit_map.insert(JsName::new("sha2$compress_blocks".to_owned()), 1u64 << 0);
    let wrong_bit_js = run_case(&func_ord, Some(&wrong_bit_map), None);
    assert!(
        wrong_bit_js.contains("__rt.chunk_slice("),
        "mismatched param bit MUST fall back to __rt.chunk_slice: {wrong_bit_js}"
    );

    // 4. Adversarial: non-Ordinary semantic (`Standard`) MUST fall back.
    let func_std = build_func_with_semantic(CallSemantic::Standard(StandardOperation::SliceSort));
    let std_js = run_case(&func_std, Some(&ok_map), None);
    assert!(
        std_js.contains("__rt.chunk_slice("),
        "non-Ordinary call semantic MUST fall back to __rt.chunk_slice: {std_js}"
    );

    // 5. Adversarial: `abi_flat` flattened param 1 into a 3-lane slice (stripping `$w`)
    //    MUST fall back to `__rt.chunk_slice`.
    let flat_sig = FlatSig::from_parts(
        vec![
            None,
            Some(FlatParam::slice(
                t_ref_slice_arr16,
                vec![t_ref_slice_arr16, t_usize, t_usize],
            )),
        ],
        FlatReturnMode::Canonical,
    );
    let flat_abi = AbiPlan::for_target_test(
        callee_item,
        JsName::new("sha2$compress_blocks".to_owned()),
        flat_sig,
    );
    let flat_js = run_case(&func_ord, Some(&ok_map), Some(&flat_abi));
    assert!(
        flat_js.contains("__rt.chunk_slice("),
        "abi_flat-flattened chunk slice param MUST fall back to __rt.chunk_slice: {flat_js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "positive and negative Pass 4 branch-guarded PtrToInt sinking fixtures"
)]
fn ptr_to_int_pass4_sinks_branch_guarded_tagged_pointer_and_rejects_unsafe_cases() {
    use mires_jir_ssa::repr::{
        BlockTarget, Carrier, Func, RBlock, RBlockId, RTerm, SwitchCase, ValueDef,
    };
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::semantic::{AbiSignature, ConstTree, ItemId, Signature};
    use rcgjs_object::jir::types::PointerForm;

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let ptr_u32 = TypeId(2);
    let bool_ty = TypeId(3);
    let mut u32_desc = make_usize_desc(1);
    u32_desc.js.int = Some(rcgjs_object::jir::types::IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.intern_type(u32_desc);
    interns.intern_type(TypeDescriptor {
        id: ptr_u32,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: u32_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: ptr_u32,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: Some(PointerForm::Slot),
            byte_element: false,
            fields: Vec::new(),
        },
    });
    interns.intern_type(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: bool_ty,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<ValueId>, kind: OpKind| Op {
        result,
        origin: OriginId(0),
        kind,
    };
    let c_u32 = |v: u128| OpKind::Const(ConstTree::Scalar { bits: v, bytes: 4 });
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: 401,
        },
        instantiation: 1,
    };

    // Case 1 (positive): `v = p as usize; m = v & 1; switch (m) { 0 => arm0(return 0), _ => arm1(return v >> 1) }`
    let f_sink = Func {
        item,
        sig: Signature {
            arguments: vec![ptr_u32],
            result: u32_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(ptr_u32), // v0: p
            vdef(u32_ty),  // v1: addr = p as usize
            vdef(u32_ty),  // v2: const 1
            vdef(u32_ty),  // v3: v1 & 1
            vdef(u32_ty),  // v4: const 0 (arm0)
            vdef(u32_ty),  // v5: const 1 (arm1 shift)
            vdef(u32_ty),  // v6: v1 >> 1 (arm1)
        ]),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(
                        Some(ValueId(1)),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(0),
                            from: ptr_u32,
                            to: u32_ty,
                        },
                    ),
                    mk_op(Some(ValueId(2)), c_u32(1)),
                    mk_op(
                        Some(ValueId(3)),
                        OpKind::Binary {
                            op: BinaryOp::BitAnd,
                            l: ValueId(1),
                            r: ValueId(2),
                            ty: u32_ty,
                        },
                    ),
                ],
                term: RTerm::Switch {
                    scrut: ValueId(3),
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase::new(0, BlockTarget::bare(RBlockId(1)))],
                    default: BlockTarget::bare(RBlockId(2)),
                },
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![mk_op(Some(ValueId(4)), c_u32(0))],
                term: RTerm::Return(Some(ValueId(4))),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    mk_op(Some(ValueId(5)), c_u32(1)),
                    mk_op(
                        Some(ValueId(6)),
                        OpKind::Binary {
                            op: BinaryOp::Shr,
                            l: ValueId(1),
                            r: ValueId(5),
                            ty: u32_ty,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(6))),
            },
        ]),
    };

    let opts = crate::opts::Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(rcgjs_object::opts::Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
    let run_p2i = |interns: &Interns, f: &Func| {
        let plan = crate::lower::fuse::plan(f, None, &interns.types, interns, &opts);
        let mut defs = IndexVec::from_elem(None, f.values.len());
        for (bi, blk) in f.blocks.iter().enumerate() {
            for (oi, op) in blk.all_ops().enumerate() {
                if let Some(r) = op.result {
                    defs[r] = Some((bi as u32, oi as u32));
                }
            }
        }
        let empty_bv = BTreeMap::new();
        let empty_cp = BTreeMap::new();
        super::ptr_to_int::analyze_ptr_to_int(
            f,
            &plan,
            &interns.types,
            interns,
            &defs,
            &empty_bv,
            &empty_cp,
        )
    };
    let analysis = run_p2i(&interns, &f_sink);
    assert!(
        analysis.sunk_addrs.contains_key(&ValueId(1)),
        "branch-guarded tagged pointer PtrToInt must sink into the single using arm"
    );
    assert!(
        matches!(
            analysis.roots.get(&ValueId(1)),
            Some(super::ptr_to_int::PtrToIntRootPlan::Deferred(_))
        ),
        "root must be marked Deferred when sunk"
    );

    // Case 2 (negative): `v1` used in BOTH arms -> must NOT sink.
    let mut f_both = f_sink.clone();
    f_both.blocks[RBlockId(1)].plain_ops = vec![mk_op(
        Some(ValueId(4)),
        OpKind::Binary {
            op: BinaryOp::Add,
            l: ValueId(1),
            r: ValueId(2),
            ty: u32_ty,
        },
    )];
    let analysis_both = run_p2i(&interns, &f_both);
    assert!(
        !analysis_both.sunk_addrs.contains_key(&ValueId(1)),
        "PtrToInt used in both arms must NOT sink"
    );

    // Case 3 (negative): mutating call in `root_blk` after `PtrToInt` -> must NOT sink.
    let mut f_mut = f_sink;
    let unit_ty = TypeId(4);
    interns.intern_type(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: unit_ty,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    f_mut.blocks[RBlockId(0)].plain_ops.insert(
        1,
        mk_op(
            None,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 999,
                        },
                        instantiation: 1,
                    },
                    link_name: interns.intern_str("side_effect"),
                },
                semantic: CallSemantic::Ordinary,
                args: Vec::new(),
                track_caller: rcgjs_object::jir::origin::CallerLocation::None,
            },
        ),
    );
    let analysis_mut = run_p2i(&interns, &f_mut);
    assert!(
        !analysis_mut.sunk_addrs.contains_key(&ValueId(1)),
        "PtrToInt followed by mutating call in root_blk must NOT sink"
    );
}

#[test]
fn outer1_array_wrap_cast_avoids_pod_unelem_view_and_read_byte_unwraps_offset_cond() {
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{ItemSummary, JsName};
    use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use rcgjs_object::jir::types::PointerForm;

    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let arr4 = TypeId(2);
    let arr1_arr4 = TypeId(3);
    let ptr_arr4 = TypeId(4);
    let ptr_arr1_arr4 = TypeId(5);
    let unit_ty = TypeId(6);
    interns.intern_type(TypeDescriptor {
        id: u8_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: u8_ty,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: true,
            fields: Vec::new(),
        },
    });
    interns.intern_type(TypeDescriptor {
        id: arr4,
        name: None,
        kind: TypeKind::Array {
            element: u8_ty,
            length: 4,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: arr4,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    interns.intern_type(TypeDescriptor {
        id: arr1_arr4,
        name: None,
        kind: TypeKind::Array {
            element: arr4,
            length: 1,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: arr1_arr4,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    for (id, pt) in [(ptr_arr4, arr4), (ptr_arr1_arr4, arr1_arr4)] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: pt,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: Some(PointerForm::Slot),
                byte_element: false,
                fields: Vec::new(),
            },
        });
    }
    interns.intern_type(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: unit_ty,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 402,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: Vec::new(),
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };
    let opts = crate::opts::Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(rcgjs_object::opts::Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
    let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
    let mut cx = super::super::JsCx::with_plans(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        super::super::ProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
            ..super::super::ProgramPlans::default()
        },
    );

    // 1. `[u8; 4] -> [[u8; 4]; 1]` must NOT emit `pod_unelem_view`.
    let cast_expr = cx
        .cast_pointer(arr4, arr1_arr4, jsast::id("p"))
        .expect("cast ok");
    let cast_js = jsast::expr_to_string(&cast_expr);
    assert!(
        !cast_js.contains("pod_unelem_view"),
        "outer-1 array wrap [u8; 4] -> [[u8; 4]; 1] must never emit pod_unelem_view: {cast_js}"
    );

    // 2. `deref_read(u8, i === 0 ? p : { $b: p.$b, $o: p.$o + i })` unwraps to `read_byte_at`.
    let plain_cond = jsast::cond(
        jsast::binary(BinOp::StrictEq, jsast::id("i"), jsast::num(0)),
        jsast::id("p"),
        ptr::slot(
            ptr::slot_buf(jsast::id("p")),
            jsast::binary(BinOp::Add, ptr::slot_off(jsast::id("p")), jsast::id("i")),
        ),
    );
    let rb_plain = jsast::expr_to_string(&cx.deref_read(u8_ty, plain_cond));
    assert_eq!(rb_plain, "__rt.read_byte_at(p.$b, p.$o + i)");

    // 3. Scaled offset cond guards `$s === undefined` to use `read_byte_at` on the unscaled path.
    let scaled_cond = jsast::cond(
        jsast::binary(BinOp::StrictEq, jsast::id("i"), jsast::num(0)),
        jsast::id("p"),
        jsast::object_of(vec![
            (ptr::BUF, ptr::slot_buf(jsast::id("p"))),
            (
                ptr::OFF,
                jsast::binary(BinOp::Add, ptr::slot_off(jsast::id("p")), jsast::id("i")),
            ),
            (ptr::SCALE, ptr::slot_scale(jsast::id("p"))),
        ]),
    );
    let rb_scaled = jsast::expr_to_string(&cx.deref_read(u8_ty, scaled_cond));
    assert!(
        rb_scaled.contains("p.$s === undefined ? __rt.read_byte_at(p.$b, p.$o + i)"),
        "scaled offset cond must guard with read_byte_at fast path: {rb_scaled}"
    );
}

#[test]
fn compute_erased_cast_targets_elides_unreachable_note_prefix() {
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{ItemSummary, JsName};
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use rcgjs_object::jir::types::PointerForm;

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let inner_name = interns.intern_str("Inner");
    let outer_name = interns.intern_str("Outer");
    let f_x = interns.intern_str("x");
    let f_in = interns.intern_str("inner");
    let f_y = interns.intern_str("y");
    let inner_ty = TypeId(2);
    let outer_ty = TypeId(3);
    let unit_ty = TypeId(4);
    let ptr_unit = TypeId(5);
    let ptr_inner = TypeId(6);
    let ptr_outer = TypeId(7);

    interns.intern_type(make_usize_desc(1));
    interns.intern_type(make_struct_desc(
        2,
        4,
        vec![FieldDescriptor {
            key: FieldKey::Name(f_x),
            ty: u32_ty,
            offset: 0,
        }],
        inner_name,
    ));
    interns.intern_type(make_struct_desc(
        3,
        8,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_in),
                ty: inner_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_y),
                ty: u32_ty,
                offset: 4,
            },
        ],
        outer_name,
    ));
    interns.intern_type(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: unit_ty,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    for (id, pt) in [
        (ptr_unit, unit_ty),
        (ptr_inner, inner_ty),
        (ptr_outer, outer_ty),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: pt,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: Some(PointerForm::Slot),
                byte_element: false,
                fields: Vec::new(),
            },
        });
    }

    let f_with_zst_cast = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 403,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ptr_unit],
            result: ptr_inner,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            ValueDef {
                ty: ptr_unit,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ptr_inner,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: ptr_unit,
                    to: ptr_inner,
                },
            }],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };

    let targets =
        super::compute_erased_cast_targets(&interns.types, [&f_with_zst_cast].into_iter());
    assert!(targets.contains(&inner_ty));
    let empty_targets = std::collections::BTreeSet::new();

    let opts = crate::opts::Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
    let plan = crate::lower::fuse::plan(&f_with_zst_cast, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);

    let run = |targets_opt: Option<&std::collections::BTreeSet<TypeId>>| {
        let mut cx = super::super::JsCx::with_plans(
            &f_with_zst_cast,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            super::super::ProgramPlans {
                byte_views: crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
                ..super::super::ProgramPlans::default()
            },
        );
        cx.set_erased_cast_targets(targets_opt);
        jsast::expr_to_string(&cx.cast_pointer(outer_ty, unit_ty, jsast::id("p")).unwrap())
    };

    let js_with = run(Some(&targets));
    let js_without = run(Some(&empty_targets));
    assert!(
        js_with.contains("note_prefix"),
        "target in erased_cast_targets must keep note_prefix: {js_with}"
    );
    assert!(
        !js_without.contains("note_prefix"),
        "empty erased_cast_targets must elide note_prefix: {js_without}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end fixture verifying PodFlat pointer casts, FlatSub places, and Proxy elision"
)]
fn pod_flat_pointer_casts_and_flat_sub_places_avoid_proxies() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::place::JsPlace;
    use crate::lower::js::{JsCx, ProgramPlans};
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
    use mires_jir_ssa::repr::{Carrier, CellDef, CellId, Func, RBlock, RTerm, ValueDef};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{ItemSummary, JsName};
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use rcgjs_object::jir::types::PointerForm;

    let mut interns = Interns::new();
    let f_a = interns.intern_str("a");
    let f_b = interns.intern_str("b");
    let f_h = interns.intern_str("h");
    let f_rest = interns.intern_str("rest");
    let s_inner4 = interns.intern_str("Inner4");
    let s_outer16 = interns.intern_str("Outer16");

    let t_u8 = TypeId(1);
    let t_arr3 = TypeId(2);
    let t_arr12 = TypeId(3);
    let t_arr16 = TypeId(4);
    let t_inner4 = TypeId(5);
    let t_outer16 = TypeId(6);
    let t_slice_outer16 = TypeId(7);
    let t_slice_arr16 = TypeId(8);
    let t_ref_outer16 = TypeId(9);

    interns.intern_type(TypeDescriptor {
        id: t_u8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: Some(rcgjs_object::jir::types::IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_u8,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: true,
            fields: Vec::new(),
        },
    });
    for (id, len) in [(t_arr3, 3u64), (t_arr12, 12u64), (t_arr16, 16u64)] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Array {
                element: t_u8,
                length: len,
            },
            layout: LayoutFacts::sized(len, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
    }
    let mut inner4_desc = make_struct_desc(
        t_inner4.0,
        4,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: t_u8,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_b),
                ty: t_arr3,
                offset: 1,
            },
        ],
        s_inner4,
    );
    inner4_desc.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap());
    inner4_desc.js.needs_clone = true;
    interns.intern_type(inner4_desc);

    let mut outer16_desc = make_struct_desc(
        t_outer16.0,
        16,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_h),
                ty: t_inner4,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_rest),
                ty: t_arr12,
                offset: 4,
            },
        ],
        s_outer16,
    );
    outer16_desc.layout = LayoutFacts::sized(16, std::num::NonZeroU64::new(1).unwrap());
    outer16_desc.js.needs_clone = true;
    interns.intern_type(outer16_desc);

    for (id, elem) in [(t_slice_outer16, t_outer16), (t_slice_arr16, t_arr16)] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Slice(elem),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                int: None,
                is_indirect: true,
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
        });
    }
    interns.intern_type(TypeDescriptor {
        id: t_ref_outer16,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_outer16,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ref_outer16,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: Some(PointerForm::Thin),
            byte_element: false,
            fields: Vec::new(),
        },
    });

    let mut layouts = BTreeMap::new();
    layouts.insert(
        t_inner4,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 4,
            depth: 2,
            fields: vec![
                PodFlatFieldKind::ByteLeaf { offset: 0 },
                PodFlatFieldKind::SubBytes {
                    offset: 1,
                    len: 3,
                    ty: t_arr3,
                },
            ],
            nested_pod_flat: Vec::new(),
        },
    );
    layouts.insert(
        t_outer16,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 16,
            depth: 3,
            fields: vec![
                PodFlatFieldKind::SubBytes {
                    offset: 0,
                    len: 4,
                    ty: t_inner4,
                },
                PodFlatFieldKind::SubBytes {
                    offset: 4,
                    len: 12,
                    ty: t_arr12,
                },
            ],
            nested_pod_flat: vec![t_inner4],
        },
    );
    let pod_flat = PodFlatPlan::from_layouts(layouts);

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 410,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_ref_outer16],
            result: t_u8,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::from(vec![CellDef {
            ty: t_outer16,
            boxed: false,
            origin: OriginId(0),
        }]),
        values: IndexVec::from(vec![ValueDef {
            ty: t_ref_outer16,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        }]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };
    let opts = crate::opts::Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
    let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("pod_flat_test"), None);
    let clean_heap = crate::analysis::heap::HeapPlan {
        any_boxed: false,
        non_rc_raw_alloc_reachable: false,
        ..crate::analysis::heap::HeapPlan::default()
    };
    let mut cx = JsCx::with_plans(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        ProgramPlans {
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: Some(&clean_heap),
            pod_flat: Some(&pod_flat),
            ..ProgramPlans::default()
        },
    );

    // 1. *const Outer16 <-> *const [u8; 16] is a zero-cost identity cast.
    assert_eq!(
        jsast::expr_to_string(&cx.cast_pointer(t_outer16, t_arr16, jsast::id("p")).unwrap()),
        "p"
    );
    assert_eq!(
        jsast::expr_to_string(&cx.cast_pointer(t_arr16, t_outer16, jsast::id("p")).unwrap()),
        "p"
    );

    // 2. *const [Outer16] -> *const [[u8; 16]] is a zero-Proxy identity cast.
    assert_eq!(
        jsast::expr_to_string(
            &cx.cast_pointer(t_slice_outer16, t_slice_arr16, jsast::id("s"))
                .unwrap()
        ),
        "s"
    );

    // 3. *const Outer16 -> *const u8 uses unwindow (NOT pod_byte_view), and folds local cell box.
    let to_u8 = jsast::expr_to_string(&cx.cast_pointer(t_outer16, t_u8, jsast::id("p")).unwrap());
    assert!(to_u8.contains("__rt.unwindow(p, 16)"), "{to_u8}");
    assert!(!to_u8.contains("pod_byte_view"), "{to_u8}");
    let cell_name = plan.cell_names[&CellId(0)].clone();
    let local_to_u8 = jsast::expr_to_string(
        &cx.cast_pointer(
            t_outer16,
            t_u8,
            shim_call(ShimHelper::Box, vec![jsast::id(cell_name.clone())]),
        )
        .unwrap(),
    );
    assert_eq!(local_to_u8, format!("{{ $b: {cell_name}, $o: 0 }}"));

    // 4. *const u8 -> *const Outer16 emits a window slot (NOT pod_unbyte_view).
    let from_u8 = jsast::expr_to_string(&cx.cast_pointer(t_u8, t_outer16, jsast::id("p")).unwrap());
    assert!(from_u8.contains("$w: 16"), "{from_u8}");
    assert!(!from_u8.contains("pod_unbyte_view"), "{from_u8}");

    // 5. Chained projections through Outer16 -> h (Inner4) -> b ([u8; 3]) -> [2] collapse to base[3].
    let leaf_walk = cx
        .walk_place(
            &Root::Cell(CellId(0)),
            &[
                Proj::Field {
                    field: 0,
                    ty: t_inner4,
                },
                Proj::Field {
                    field: 1,
                    ty: t_arr3,
                },
                Proj::ConstantIndex {
                    offset: 2,
                    min_length: 3,
                    from_end: false,
                },
            ],
        )
        .unwrap();
    assert_eq!(
        jsast::expr_to_string(&cx.read_place(&leaf_walk.place)),
        format!("{cell_name}[3]")
    );

    // 6. SubBytes field (`outer.h`) clones via `.slice` on load (NEVER `.subarray`), aliases via
    //    `array_ref`/`subarray` on borrow, and aliases via `{ $b, $o, $w }` on raw view.
    let sub_walk = cx
        .walk_place(
            &Root::Cell(CellId(0)),
            &[Proj::Field {
                field: 0,
                ty: t_inner4,
            }],
        )
        .unwrap();
    assert!(matches!(sub_walk.place, JsPlace::FlatSub { width: 4, .. }));
    let sub_load = jsast::expr_to_string(&cx.read_place(&sub_walk.place));
    assert!(sub_load.contains(".slice(0, 4)"), "{sub_load}");
    assert!(!sub_load.contains(".subarray("), "{sub_load}");
    assert!(
        sub_load.contains("new Uint8Array("),
        "loading PodFlat FlatSub must coerce non-views to Uint8Array: {sub_load}"
    );
    let sub_raw = jsast::expr_to_string(
        &cx.raw_view(
            &Root::Cell(CellId(0)),
            &[Proj::Field {
                field: 0,
                ty: t_inner4,
            }],
            false,
        )
        .unwrap(),
    );
    assert_eq!(sub_raw, format!("{{ $b: {cell_name}, $o: 0, $w: 4 }}"));

    // 7. deref_read on a window slot of PodFlat coerces to Uint8Array (never plain JS Array).
    let win_read = jsast::expr_to_string(&cx.deref_read(
        t_outer16,
        ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16),
    ));
    assert!(win_read.contains(".slice(off, off + 16)"), "{win_read}");
    assert!(win_read.contains("new Uint8Array("), "{win_read}");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end fixture contrasting non-arithmetic vs arithmetic offset-0 struct pointer casts"
)]
fn non_arithmetic_offset0_struct_cast_elides_pod_elem_view_while_arithmetic_keeps_it() {
    use crate::lower::js::{JsCx, ProgramPlans};
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{ItemSummary, JsName};
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use rcgjs_object::jir::types::PointerForm;

    let mut interns = Interns::new();
    let f_val = interns.intern_str("value");
    let f_strong = interns.intern_str("strong");
    let f_weak = interns.intern_str("weak");
    let f_a = interns.intern_str("a");
    let f_b = interns.intern_str("b");
    let s_uc = interns.intern_str("UnsafeCell");
    let s_cell = interns.intern_str("Cell");
    let s_rc = interns.intern_str("RcInner");
    let s_pair = interns.intern_str("Pair");

    let t_usize = TypeId(1);
    let t_unit = TypeId(2);
    let t_uc = TypeId(3);
    let t_cell = TypeId(4);
    let t_rc = TypeId(5);
    let t_pair = TypeId(6);
    let t_ptr_usize = TypeId(10);
    let t_ptr_uc = TypeId(11);
    let t_ptr_cell = TypeId(12);
    let t_ptr_rc = TypeId(13);
    let t_ptr_pair = TypeId(14);
    let t_slice_usize = TypeId(15);
    let t_ptr_slice_usize = TypeId(16);

    interns.intern_type(make_usize_desc(t_usize.0));
    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_unit,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    interns.intern_type(make_struct_desc(
        t_uc.0,
        4,
        vec![FieldDescriptor {
            key: FieldKey::Name(f_val),
            ty: t_usize,
            offset: 0,
        }],
        s_uc,
    ));
    interns.intern_type(make_struct_desc(
        t_cell.0,
        4,
        vec![FieldDescriptor {
            key: FieldKey::Name(f_val),
            ty: t_uc,
            offset: 0,
        }],
        s_cell,
    ));
    interns.intern_type(make_struct_desc(
        t_rc.0,
        8,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_strong),
                ty: t_cell,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_weak),
                ty: t_cell,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_val),
                ty: t_unit,
                offset: 8,
            },
        ],
        s_rc,
    ));
    interns.intern_type(make_struct_desc(
        t_pair.0,
        8,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: t_usize,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_b),
                ty: t_usize,
                offset: 4,
            },
        ],
        s_pair,
    ));
    interns.intern_type(TypeDescriptor {
        id: t_slice_usize,
        name: None,
        kind: TypeKind::Slice(t_usize),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_slice_usize,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    for (id, pt, form) in [
        (t_ptr_usize, t_usize, PointerForm::Slot),
        (t_ptr_uc, t_uc, PointerForm::Slot),
        (t_ptr_cell, t_cell, PointerForm::Slot),
        (t_ptr_rc, t_rc, PointerForm::Slot),
        (t_ptr_pair, t_pair, PointerForm::Slot),
        (t_ptr_slice_usize, t_slice_usize, PointerForm::FatSlice),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: pt,
                mutable: true,
            },
            layout: LayoutFacts::sized(
                if form == PointerForm::FatSlice { 8 } else { 4 },
                std::num::NonZeroU64::new(4).unwrap(),
            ),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: Some(form),
                byte_element: false,
                fields: Vec::new(),
            },
        });
    }

    let mk_op = |res: Option<u32>, kind: OpKind| Op {
        result: res.map(ValueId),
        origin: OriginId(0),
        kind,
    };
    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let opts = crate::opts::Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
    let summary = ItemSummary::synthetic_available(JsName::from("offset0_test"), None);
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: 411,
        },
        instantiation: 1,
    };

    let lower_cast = |func: &Func, from: TypeId, to: TypeId, val: Expr| {
        let plan = crate::lower::fuse::plan(func, None, &interns.types, &interns, &opts);
        let mut cx = JsCx::with_plans(
            func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans::default(),
        );
        jsast::expr_to_string(&cx.cast_pointer(from, to, val).unwrap())
    };

    // 1. Read-only `*const RcInner<()> -> *const Cell<usize>` + Deref: zero pod_elem_view!
    let f_ro = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_rc],
            result: t_cell,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_rc), vdef(t_ptr_cell), vdef(t_cell)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_rc,
                        to: t_ptr_cell,
                    },
                ),
                mk_op(Some(2), OpKind::Deref(ValueId(1))),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };
    let ro_box = lower_cast(
        &f_ro,
        t_rc,
        t_cell,
        shim_call(ShimHelper::Box, vec![jsast::id("rc")]),
    );
    assert_eq!(ro_box, "{ $b: rc, $o: \"strong\" }");
    let ro_ptr = lower_cast(&f_ro, t_rc, t_cell, jsast::id("p"));
    assert!(!ro_ptr.contains("pod_elem_view"), "{ro_ptr}");
    assert!(ro_ptr.contains("$o: \"strong\""), "{ro_ptr}");

    // 2. Cell::set (`*const UnsafeCell<usize> -> *mut usize` + StoreThrough) on `__rt.box(uc)`:
    //    folds directly to `{ $b: uc, $o: "value" }` with zero box & zero pod_elem_view!
    let f_cell_set = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_uc, t_usize],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_uc), vdef(t_usize), vdef(t_ptr_usize)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_uc,
                        to: t_ptr_usize,
                    },
                ),
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(2),
                        v: ValueId(1),
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };
    let cell_set_box = lower_cast(
        &f_cell_set,
        t_uc,
        t_usize,
        shim_call(ShimHelper::Box, vec![jsast::id("uc")]),
    );
    assert_eq!(cell_set_box, "{ $b: uc, $o: \"value\" }");

    // 3. Arithmetic `*const Pair -> *const usize` followed by `Offset` MUST keep `pod_elem_view`!
    let f_arith = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_pair, t_usize],
            result: t_usize,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ptr_pair),
            vdef(t_usize),
            vdef(t_ptr_usize),
            vdef(t_ptr_usize),
            vdef(t_usize),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_pair,
                        to: t_ptr_usize,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(2),
                        r: ValueId(1),
                        ty: t_ptr_usize,
                    },
                ),
                mk_op(Some(4), OpKind::Deref(ValueId(3))),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };
    let arith_js = lower_cast(&f_arith, t_pair, t_usize, jsast::id("p"));
    assert!(
        arith_js.contains("pod_elem_view"),
        "arithmetic offset cast must keep pod_elem_view: {arith_js}"
    );

    // 4. Slice construction (`SliceView`) on `*const Pair -> *const usize` MUST keep `pod_elem_view`!
    let f_slice = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_pair, t_usize],
            result: t_ptr_slice_usize,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ptr_pair),
            vdef(t_usize),
            vdef(t_ptr_usize),
            vdef(t_ptr_slice_usize),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_pair,
                        to: t_ptr_usize,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::SliceView {
                        ptr: ValueId(2),
                        len: ValueId(1),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(3))),
        }]),
    };
    let slice_js = lower_cast(&f_slice, t_pair, t_usize, jsast::id("p"));
    assert!(
        slice_js.contains("pod_elem_view"),
        "slice-building cast must keep pod_elem_view: {slice_js}"
    );

    // 5. Escaping cast (`Return`) MUST keep `pod_elem_view`!
    let f_escape = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_pair],
            result: t_ptr_usize,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_pair), vdef(t_ptr_usize)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![mk_op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: t_ptr_pair,
                    to: t_ptr_usize,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    let escape_js = lower_cast(&f_escape, t_pair, t_usize, jsast::id("p"));
    assert!(
        escape_js.contains("pod_elem_view"),
        "escaping cast must keep pod_elem_view: {escape_js}"
    );

    // 6. Chained cast `*const RcInner<()> -> *const Cell<usize> -> *const usize` followed by `Offset`
    //    MUST keep `pod_elem_view` on BOTH casts!
    let f_chained_arith = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_rc, t_usize],
            result: t_usize,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ptr_rc),
            vdef(t_usize),
            vdef(t_ptr_cell),
            vdef(t_ptr_usize),
            vdef(t_ptr_usize),
            vdef(t_usize),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_rc,
                        to: t_ptr_cell,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: t_ptr_cell,
                        to: t_ptr_usize,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(3),
                        r: ValueId(1),
                        ty: t_ptr_usize,
                    },
                ),
                mk_op(Some(5), OpKind::Deref(ValueId(4))),
            ],
            term: RTerm::Return(Some(ValueId(5))),
        }]),
    };
    let chained_outer_js = lower_cast(&f_chained_arith, t_rc, t_cell, jsast::id("p"));
    assert!(
        chained_outer_js.contains("pod_elem_view"),
        "outer cast feeding chained arithmetic must keep pod_elem_view: {chained_outer_js}"
    );
}

#[test]
fn dealloc_only_maybe_uninit_mixed_struct_cast_elides_pod_byte_view() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::ProgramPlans;
    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, ValueDef, ValueId,
    };
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::JsName;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, ItemId, Signature,
    };
    use rcgjs_object::jir::types::{
        AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
        PointerForm, TransparentField, TypeDescriptor, TypeKind,
    };
    use rcgjs_object::jir::ItemSummary;

    let mut interns = Interns::new();
    let t_u8 = TypeId(10);
    let t_usize = TypeId(11);
    let t_ptr_u8 = TypeId(12);
    let t_shared = TypeId(13);
    let t_maybe_shared = TypeId(14);
    let t_ptr_maybe = TypeId(15);
    let t_unit = TypeId(16);

    let f_buf = interns.intern_str("buf");
    let f_cap = interns.intern_str("cap");
    let f_ref_cnt = interns.intern_str("ref_cnt");
    let f_val = interns.intern_str("value");
    let s_shared = interns.intern_str("Shared");
    let s_maybe = interns.intern_str("MaybeUninit");
    let s_dealloc = interns.intern_str("dealloc");

    interns.intern_type(TypeDescriptor {
        id: t_u8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: Some(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_u8,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: true,
            fields: Vec::new(),
        },
    });
    interns.intern_type(make_usize_desc(t_usize.0));
    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_unit,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    let mk_ptr = |id: TypeId, pointee: TypeId| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::RawPointer {
            pointee,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: Some(PointerForm::Slot),
            byte_element: false,
            fields: Vec::new(),
        },
    };
    interns.intern_type(mk_ptr(t_ptr_u8, t_u8));
    interns.intern_type(mk_ptr(t_ptr_maybe, t_maybe_shared));

    let shared_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(f_buf),
            ty: t_ptr_u8,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_cap),
            ty: t_usize,
            offset: 4,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_ref_cnt),
            ty: t_usize,
            offset: 8,
        },
    ];
    interns.intern_type(make_struct_desc(t_shared.0, 12, shared_fields, s_shared));
    interns.intern_type(TypeDescriptor {
        id: t_maybe_shared,
        name: Some(s_maybe),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 2,
            },
            args: Vec::new(),
            kind: AdtKind::Union {
                name: s_maybe,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Name(f_val),
                    ty: t_shared,
                    offset: 0,
                }],
            },
            meta: AdtMeta::default(),
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: true,
            transparent: Some(TransparentField {
                field: 0,
                ty: t_shared,
            }),
            peeled: t_shared,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });

    let item = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 99,
        },
        instantiation: 0,
    };
    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let func = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_maybe, t_usize, t_usize],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ptr_maybe),
            vdef(t_usize),
            vdef(t_usize),
            vdef(t_ptr_u8),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: vec![
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_maybe,
                        to: t_ptr_u8,
                    },
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Runtime {
                            member: s_dealloc,
                            sysroot: false,
                        },
                        args: vec![ValueId(3), ValueId(1), ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::GlobalAllocator,
                    },
                },
            ],
            term: RTerm::Return(None),
        }]),
    };

    let opts = crate::opts::Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
    let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("dealloc_maybe_shared"), None);
    let mut cx = JsCx::with_plans(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        ProgramPlans {
            byte_views: ByteViewPlan::RawByteDerefs,
            ..ProgramPlans::default()
        },
    );
    let js = jsast::expr_to_string(
        &cx.cast_pointer(t_maybe_shared, t_u8, jsast::id("p"))
            .unwrap(),
    );
    assert_eq!(
        js, "p",
        "dealloc-only *mut MaybeUninit<Shared> -> *mut u8 must elide uninit_cast and pod_byte_view"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies PodFlat SubBytes OpKind::Field aliasing in write-free windows and fail-closed copying across writes/escapes"
)]
fn pod_flat_subbytes_field_aliases_in_write_free_window_and_copies_across_writes() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{JsCx, ProgramPlans};
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
    use mires_jir_ssa::repr::{
        Carrier, CellDef, CellId, Func, Op, OpKind, Proj, RBlock, RTerm, Root, ValueDef, ValueId,
    };
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{ItemSummary, JsName};
    use rcgjs_object::jir::origin::OriginId;
    use rcgjs_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use rcgjs_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
        TypeDescriptor, TypeKind,
    };
    use rcgjs_object::jir::{DefinitionId, Interns};

    let mut interns = Interns::default();
    let s_bc = interns.intern_str("ByteClasses");
    let t_u8 = TypeId(1);
    let t_usize = TypeId(2);
    let t_arr256 = TypeId(3);
    let t_bc = TypeId(4);
    let t_ref_u8 = TypeId(5);

    interns.intern_type(TypeDescriptor {
        id: t_u8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: Some(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_u8,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: true,
            fields: Vec::new(),
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_usize,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: Some(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_usize,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_arr256,
        name: None,
        kind: TypeKind::Array {
            element: t_u8,
            length: 256,
        },
        layout: LayoutFacts::sized(256, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_arr256,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    let mut bc_desc = make_struct_desc(
        t_bc.0,
        256,
        vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_arr256,
            offset: 0,
        }],
        s_bc,
    );
    bc_desc.layout = LayoutFacts::sized(256, std::num::NonZeroU64::new(1).unwrap());
    bc_desc.js.needs_clone = true;
    interns.intern_type(bc_desc);
    interns.intern_type(TypeDescriptor {
        id: t_ref_u8,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_u8,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ref_u8,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: Some(PointerForm::Thin),
            byte_element: false,
            fields: Vec::new(),
        },
    });

    let mut layouts = BTreeMap::new();
    layouts.insert(
        t_bc,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 256,
            depth: 2,
            fields: vec![PodFlatFieldKind::SubBytes {
                offset: 0,
                len: 256,
                ty: t_arr256,
            }],
            nested_pod_flat: Vec::new(),
        },
    );
    let pod_flat = PodFlatPlan::from_layouts(layouts);
    let opts = crate::opts::Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
    let mk_item = |h| ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: h,
        },
        instantiation: 0,
    };
    let lower_block_js = |name: &str, func: &Func| -> String {
        let plan = crate::lower::fuse::plan(func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let mut cx = JsCx::with_plans(
            func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            ProgramPlans {
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                pod_flat: Some(&pod_flat),
                ..ProgramPlans::default()
            },
        );
        let mut out = String::new();
        let blk = &func.blocks[mires_jir_ssa::repr::RBlockId(0)];
        for op in &blk.plain_ops {
            for stmt in cx.op_stmts(op).expect("op_stmts") {
                out.push_str(&jsast::stmt_to_string(&stmt));
                out.push('\n');
            }
        }
        if let RTerm::Return(Some(v)) = blk.term {
            out.push_str("return ");
            out.push_str(&jsast::expr_to_string(&cx.expr_of(v).expect("ret expr")));
            out.push_str(";\n");
        }
        out
    };

    // Case 1: write-free same-block index read (`bc.0[idx]`) must emit zero `.slice(`.
    let func_fast = Func {
        item: mk_item(1),
        sig: Signature {
            arguments: vec![t_bc, t_usize],
            result: t_u8,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            ValueDef {
                ty: t_bc,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_usize,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_arr256,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_ref_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::Index(ValueId(1))],
                        mutable: false,
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };
    let js_fast = lower_block_js("bc_get_fast", &func_fast);
    assert!(
        !js_fast.contains(".slice("),
        "write-free PodFlat SubBytes index read must not copy via .slice(): {js_fast}"
    );

    // Case 2: intervening memory write (`CellStore`) between `Field` and `Index` must fail closed.
    let func_write = Func {
        item: mk_item(2),
        sig: Signature {
            arguments: vec![t_bc, t_usize],
            result: t_u8,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            ValueDef {
                ty: t_bc,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_usize,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_arr256,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_ref_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        cells: IndexVec::from(vec![CellDef {
            ty: t_usize,
            boxed: false,
            origin: OriginId(0),
        }]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op::effect(OriginId(0), OpKind::CellAlloc(CellId(0))),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(1),
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::Index(ValueId(1))],
                        mutable: false,
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };
    let js_write = lower_block_js("bc_get_write", &func_write);
    assert!(
        js_write.contains(".slice(0, 256)"),
        "intervening write must fail closed to .slice(0, 256): {js_write}"
    );

    // Case 3: escaping `SubBytes` field returned directly must fail closed to `.slice(0, 256)`.
    let func_escape = Func {
        item: mk_item(3),
        sig: Signature {
            arguments: vec![t_bc],
            result: t_arr256,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            ValueDef {
                ty: t_bc,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: t_arr256,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::Field {
                    base: ValueId(0),
                    variant: None,
                    field: 0,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    let js_escape = lower_block_js("bc_get_escape", &func_escape);
    assert!(
        js_escape.contains(".slice(0, 256)"),
        "escaping PodFlat SubBytes return must fail closed to .slice(0, 256): {js_escape}"
    );
}
