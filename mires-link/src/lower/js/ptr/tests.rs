use std::collections::BTreeMap;

use mires_jir_ssa::repr::{Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_jsast::ptr;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, DefinitionId, StandardOperation, UnaryOp,
};
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
    TypeTable, VariantDescriptor,
};

use super::super::shim_call;
use super::cast_aggregate::fold_single_field_pod_elem_view_with;
use super::use_index::is_alloc_impl_link_name;
use super::*;

fn make_struct_desc(
    id: u128,
    size: u64,
    fields: Vec<FieldDescriptor>,
    name: mires_object::jir::interns::StrId,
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
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name,
                fields: mires_object::index_vec::IndexVec::from(fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.min(4)).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: TypeId(id),
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    }
}

fn make_usize_desc(id: u128) -> TypeDescriptor {
    TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: TypeId(id),
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
            Some(mires_object::jir::types::IntFacts { signed, width })
        }
        _ => None,
    };
    let is_indirect = matches!(kind, TypeKind::Array { .. });
    let is_unsized = matches!(kind, TypeKind::Slice(_));
    let byte_element = matches!(
        kind,
        TypeKind::Integer {
            width: mires_object::jir::types::IntWidth::W8,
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
            is_indirect,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: TypeId(id),
            byte_element,
            shape: match int {
                Some(i) => mires_object::jir::types::JsShape::Int(i),
                None => mires_object::jir::types::JsShape::Plain,
            },
            is_freeze: false,
        },
    }
}

fn mk_test_summary(name: &str) -> crate::lower::js::ItemSummary {
    crate::lower::js::ItemSummary::synthetic_available(mires_object::item::JsName::from(name), None)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained MIR fixture covering windowed chunk slice, array_ref, and fail-closed escapes"
)]
fn build_fat_windowed_chunk_slice_and_fail_closed_escapes() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::plan::Plan;
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RBlockId, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};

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
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
    ));
    table.insert(mk_scalar_type_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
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
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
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
    let clean_bv_plans = crate::lower::WholeProgramPlans {
        byte_views: clean_bv,
        ..crate::lower::WholeProgramPlans::default()
    };
    let clean_bv_cfg = crate::lower::js::TestLowerConfig {
        plans: &clean_bv_plans,
        ..crate::lower::js::TestLowerConfig::default()
    };
    let mut cx_ok = JsCx::for_test(
        &func_ok,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        clean_bv_cfg,
    );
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
    let mut cx_esc = JsCx::for_test(
        &func_escape,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        clean_bv_cfg,
    );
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
    let mut cx_idx = JsCx::for_test(
        &func_idx,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        clean_bv_cfg,
    );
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
    let mut cx_arr = JsCx::for_test(
        &func_arr_local,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        clean_bv_cfg,
    );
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
    let ref_zero_off = cx_arr.raw_array_to_ref(
        t_arr16,
        t_u8,
        16,
        ptr::window_slot(jsast::id("buf"), jsast::num(0), 16),
    );
    let ref_zero_off_js = jsast::expr_to_string(&ref_zero_off);
    assert!(
        ref_zero_off_js.contains("buf.subarray(0, 16)")
            && !ref_zero_off_js.contains("typeof 0")
            && !ref_zero_off_js.contains("0 >= 0"),
        "constant non-negative offset in raw_array_to_ref must omit typeof/ge guards: {ref_zero_off_js}"
    );

    let mut func_arr_esc = func_arr_local;
    func_arr_esc.sig.result = t_ref_arr16;
    func_arr_esc.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(1)));
    let mut cx_arr_esc = JsCx::for_test(
        &func_arr_esc,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        clean_bv_cfg,
    );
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
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};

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
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
    ));
    table.insert(mk_scalar_type_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W16,
        },
        2,
    ));
    table.insert(mk_scalar_type_desc(
        3,
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W16,
        },
        2,
    ));
    table.insert(mk_scalar_type_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        5,
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    table.insert(mk_scalar_type_desc(
        6,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
    ));
    table.insert(mk_scalar_type_desc(
        7,
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W64,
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
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let summary = mk_test_summary("unscale_test");
    let plan = Plan::default();
    let proxy_free_plans = crate::lower::WholeProgramPlans {
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &proxy_free_plans,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );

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

    // `overwrite_indirect` on `[u8; 16]` with a fresh `new Uint8Array(16)` fills in place without
    // allocating a temporary `Uint8Array`; mismatched length fails closed to `.set`.
    let zero_ta = jsast::new(jsast::id("Uint8Array"), vec![jsast::num(16)]);
    let ov_zero_stmts = cx
        .overwrite_indirect(t_arr16, jsast::id("dst"), zero_ta)
        .expect("overwrite [u8; 16] with new Uint8Array(16)");
    let ov_zero_js = jsast::stmt_to_string(&Stmt::Block(ov_zero_stmts));
    assert!(
        ov_zero_js.contains("dst.fill(0, 0, 16)")
            && !ov_zero_js.contains("new Uint8Array(16)")
            && ov_zero_js.contains("dst[")
            && ov_zero_js.contains("= 0;"),
        "overwrite with fresh zero-init Uint8Array(16) must emit in-place fill(0, 0, 16):\n{ov_zero_js}"
    );
    let bad_len_ta = jsast::new(jsast::id("Uint8Array"), vec![jsast::num(8)]);
    let ov_bad_stmts = cx
        .overwrite_indirect(t_arr16, jsast::id("dst"), bad_len_ta)
        .expect("overwrite [u8; 16] with mismatched new Uint8Array(8)");
    let ov_bad_js = jsast::stmt_to_string(&Stmt::Block(ov_bad_stmts));
    assert!(
        !ov_bad_js.contains(".fill(") && ov_bad_js.contains("new Uint8Array(8)"),
        "mismatched-length new Uint8Array(8) must not rewrite to .fill:\n{ov_bad_js}"
    );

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
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RTerm, ValueDef, ValueId};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ConstTree, ItemId, Signature};
    use mires_object::jir::types::FieldKey;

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
        width: mires_object::jir::types::IntWidth::W8,
    };
    u8_desc.layout = LayoutFacts::sized(1, std::num::NonZeroU64::MIN);
    u8_desc.js.shape = mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W8,
    });
    u8_desc.js.byte_element = true;
    interns.types.insert(u8_desc);
    let mut u32_desc = make_usize_desc(2);
    u32_desc.js.shape =
        mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        });
    interns.types.insert(u32_desc);
    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(vec![]),
        layout: LayoutFacts::zst(),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_unit,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ptr_u8,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
            }],
            term: RTerm::Return(None),
        }]),
    };
    let mut plan = Plan::default();
    plan.names.insert(ValueId(0), "cnt".to_owned());
    plan.names.insert(ValueId(1), "nullp".to_owned());
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let summary = mk_test_summary("ptr_7a");
    let mut raw_field_projected_defs = std::collections::BTreeSet::new();
    raw_field_projected_defs.insert(DefinitionId {
        crate_id: 1,
        local_hash: 4,
    });
    let heap = HeapPlan::default()
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General)
        .with_boxed_defs(crate::analysis::heap::TrackedSet::empty())
        .with_raw_field_projected_defs(raw_field_projected_defs);
    let plans_heap = crate::lower::WholeProgramPlans {
        heap: &heap,
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &plans_heap,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );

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
            super::IndirectDest::slot_index(jsast::id("buf"), jsast::id("off")),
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
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};

    let mut interns = Interns::new();
    let t_u32 = TypeId(1);
    let t_zst = TypeId(2);
    let t_enum12 = TypeId(3);

    let mut table = TypeTable::new();
    table.insert(mk_scalar_type_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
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
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: v0_name,
                        fields: mires_object::index_vec::IndexVec::from(v0_fields),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: v1_name,
                        fields: mires_object::index_vec::IndexVec::new(),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(56, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_enum12,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Enum(
                mires_object::jir::types::WireEnumRepr::Tag { fieldless: false },
            ),
            is_freeze: false,
        },
    });
    table.set_specialized_enum_repr(
        t_enum12,
        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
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
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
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
    assert!(rendered.contains("dst.k0 = 0;"), "{rendered}");
    assert!(rendered.contains("dst.k11 = 0;"), "{rendered}");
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
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RBlockId, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::types::{FieldDescriptor, TransparentField};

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
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: wrap_name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_arr16,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        16,
    );
    wrap_desc.js.peeled = t_arr16;
    wrap_desc.js.transparent = Some(TransparentField {
        field: mires_object::jir::types::FieldIdx(0),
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
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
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
    let clean_heap = crate::analysis::heap::HeapPlan::default()
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
    let _plans_1 = crate::lower::WholeProgramPlans {
        byte_views: clean_bv,
        heap: &clean_heap,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &dummy_func,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_1,
            ..crate::lower::js::TestLowerConfig::default()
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
    let raw_bv_plans = crate::lower::WholeProgramPlans {
        byte_views: ByteViewPlan::RawByteDerefs,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx_dirty = JsCx::for_test(
        &dummy_func,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &raw_bv_plans,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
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
    let clean_bv_plans = crate::lower::WholeProgramPlans {
        byte_views: clean_bv,
        ..crate::lower::WholeProgramPlans::default()
    };
    let clean_bv_cfg = crate::lower::js::TestLowerConfig {
        plans: &clean_bv_plans,
        ..crate::lower::js::TestLowerConfig::default()
    };
    let mut cx_pv = JsCx::for_test(
        &func_per_val,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        clean_bv_cfg,
    );
    let win16 = ptr::window_slot(jsast::id("buf"), jsast::id("off"), 16);
    let fat_v3 = cx_pv
        .build_fat_for_value(
            JsCx::fat_ptr_spec(t_slice_arr16, false, win16.clone(), jsast::id("n"))
                .with_data_ty(Some(t_raw_arr16))
                .with_result_val(Some(ValueId(3)))
                .with_data_val(Some(ValueId(2))),
        )
        .expect("v3");
    assert_eq!(
        jsast::expr_to_string(&fat_v3),
        "{ $b: buf, $o: off, $l: n, $w: 16 }",
        "non-escaping v3 must stay windowed despite escaping v9 of same type"
    );
    let fat_v6 = cx_pv
        .build_fat_for_value(
            JsCx::fat_ptr_spec(t_slice_wrap16, false, jsast::id("v5"), jsast::id("n"))
                .with_data_ty(Some(t_raw_wrap16))
                .with_result_val(Some(ValueId(6)))
                .with_data_val(Some(ValueId(5))),
        )
        .expect("v6");
    assert_eq!(
        jsast::expr_to_string(&fat_v6),
        "{ $b: v5.$b, $o: v5.$o, $l: n, $w: 16 }",
        "nested SliceView of transparent WrapArr16 with proven windowed ptr must preserve $w without __rt.chunk_slice"
    );
    let fat_v9 = cx_pv
        .build_fat_for_value(
            JsCx::fat_ptr_spec(t_slice_arr16, false, win16, jsast::id("n"))
                .with_data_ty(Some(t_raw_arr16))
                .with_result_val(Some(ValueId(9)))
                .with_data_val(Some(ValueId(2))),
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
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };
    let mut cx_if = JsCx::for_test(
        &func_id_free,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        clean_bv_cfg,
    );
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
            track_caller: mires_object::jir::origin::CallerLocation::None,
        },
    );
    let mut cx_ov = JsCx::for_test(
        &func_overlap,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        clean_bv_cfg,
    );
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
    let mut cx_sfp = JsCx::for_test(
        &dummy_func,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &raw_bv_plans,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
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
    use crate::lower::plan::Plan;
    use crate::lower::ActiveAbi;
    use crate::opts::Profile;
    use crate::plan::abi_flat::{AbiPlan, FlatParam, FlatReturnMode, FlatSig};
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};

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
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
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
            let _plans_2 = crate::lower::WholeProgramPlans {
                byte_views: ByteViewPlan::ProxyFreeElideScalar,
                windowed_chunk_slice_params: win_map,
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                func,
                &plan,
                &table,
                &interns,
                &opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &_plans_2,
                    phase: crate::lower::LoweringPhase::Final {
                        abi: abi.map(ActiveAbi::new),
                        bigints: None,
                    },
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let expr = cx
                .build_fat_for_value(
                    JsCx::fat_ptr_spec(t_slice_arr16, false, win_data.clone(), jsast::id("n"))
                        .with_data_ty(Some(t_raw_arr16))
                        .with_result_val(Some(ValueId(2)))
                        .with_data_val(Some(ValueId(0))),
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

    // 6. Positive: `FlatParamKind::Aggregate` unpacked slice at post-ABI arg 1 preserves `$w` -> zero Proxy!
    let agg_sig = FlatSig::from_parts(
        vec![Some(FlatParam::aggregate(
            t_ref_slice_arr16,
            vec![t_usize, t_ref_slice_arr16],
            vec![0, 1],
            crate::plan::abi_flat::ParamAccess::ByValue,
        ))],
        FlatReturnMode::Canonical,
    );
    let agg_abi = AbiPlan::for_target_test(
        callee_item,
        JsName::new("sha2$compress_blocks".to_owned()),
        agg_sig,
    );
    let agg_js = run_case(&func_ord, Some(&ok_map), Some(&agg_abi));
    assert_eq!(
        agg_js, "{ $b: buf, $o: off, $l: n, $w: 16 }",
        "FlatParamKind::Aggregate unpacked chunk slice param must preserve windowed lowering: {agg_js}"
    );
}

#[test]
fn ptr_to_int_pass4_sinks_branch_guarded_tagged_pointer_and_rejects_unsafe_cases() {
    use mires_jir_ssa::repr::{
        BlockTarget, Carrier, Func, RBlock, RBlockId, RTerm, SwitchCase, ValueDef,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ConstTree, ItemId, Signature};
    use mires_object::jir::types::PointerForm;

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let ptr_u32 = TypeId(2);
    let bool_ty = TypeId(3);
    let mut u32_desc = make_usize_desc(1);
    u32_desc.js.shape =
        mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: ptr_u32,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: bool_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
    let c_u32 = |v: u128| {
        OpKind::Const(ConstTree::Scalar {
            bits: v,
            width: mires_object::jir::types::IntWidth::W32,
        })
    };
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

    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(mires_object::opts::Profile::ReleaseSpeed));
    let run_p2i = |interns: &Interns, f: &Func| {
        let plan = crate::lower::fuse::plan_raw(f, None, &interns.types, interns, &opts);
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
        super::ptr_to_int::analyze_ptr_to_int(&super::ptr_to_int::PtrToIntInputs {
            func: f,
            plan: &plan,
            table: &interns.types,
            interns,
            defs: &defs,
            byte_views: &empty_bv,
            carried_pairs: &empty_cp,
            byte_views_plan: crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
        })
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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: unit_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
                track_caller: mires_object::jir::origin::CallerLocation::None,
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
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::types::PointerForm;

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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: u8_ty,
            byte_element: true,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: arr4,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: arr1_arr4,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
                is_freeze: false,
            },
        });
    }
    interns.intern_type(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: unit_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(mires_object::opts::Profile::ReleaseSpeed));
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);
    let _plans_3 = crate::lower::WholeProgramPlans {
        byte_views: crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = super::super::JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_3,
            ..crate::lower::js::TestLowerConfig::default()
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
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::types::PointerForm;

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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: unit_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
                is_freeze: false,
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

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan =
        crate::lower::fuse::plan_raw(&f_with_zst_cast, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("test_fn"), None);

    let run = |targets_opt: Option<&std::collections::BTreeSet<TypeId>>| {
        let _plans_4 = crate::lower::WholeProgramPlans {
            byte_views: crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
            erased_cast_info: (targets_opt).map_or(
                crate::lower::js::ErasedCastInfo::Conservative,
                crate::lower::js::ErasedCastInfo::TargetsOnly,
            ),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = super::super::JsCx::for_test(
            &f_with_zst_cast,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_4,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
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
    use crate::lower::js::JsCx;
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
    use mires_jir_ssa::repr::{Carrier, CellDef, CellId, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::types::PointerForm;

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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_u8,
            byte_element: true,
            shape: mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            is_freeze: false,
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
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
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
                is_indirect: true,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ref_outer16,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Thin),
            is_freeze: false,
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
            preserve_identity: false,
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
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("pod_flat_test"), None);
    let clean_heap = crate::analysis::heap::HeapPlan::default()
        .with_no_boxes()
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
    let _plans_5 = crate::lower::WholeProgramPlans {
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        heap: &clean_heap,
        pod_flat: Some(&pod_flat),
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_5,
            ..crate::lower::js::TestLowerConfig::default()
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
    use crate::lower::js::JsCx;
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::types::PointerForm;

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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_unit,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_slice_usize,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(form),
                is_freeze: false,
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
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let summary = ItemSummary::synthetic_available(JsName::from("offset0_test"), None);
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: 411,
        },
        instantiation: 1,
    };

    let lower_cast = |func: &Func, from: TypeId, to: TypeId, val: Expr| {
        let plan = crate::lower::fuse::plan_raw(func, None, &interns.types, &interns, &opts);
        let mut cx = JsCx::for_test(
            func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig::default(),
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
    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, ValueDef, ValueId,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
        TransparentField, TypeDescriptor, TypeKind,
    };
    use mires_object::jir::ItemSummary;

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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_u8,
            byte_element: true,
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            is_freeze: false,
        },
    });
    interns.intern_type(make_usize_desc(t_usize.0));
    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_unit,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            is_freeze: false,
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
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Union {
                name: s_maybe,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_val),
                    ty: t_shared,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: true,
            transparent: Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: t_shared,
            }),
            peeled: t_shared,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("dealloc_maybe_shared"), None);
    let _plans_7 = crate::lower::WholeProgramPlans {
        byte_views: ByteViewPlan::RawByteDerefs,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_7,
            ..crate::lower::js::TestLowerConfig::default()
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
    use crate::lower::js::JsCx;
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
    use mires_jir_ssa::repr::{
        Carrier, CellDef, CellId, Func, Op, OpKind, Proj, RBlock, RTerm, Root, ValueDef, ValueId,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
        TypeDescriptor, TypeKind,
    };
    use mires_object::jir::{DefinitionId, Interns};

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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_u8,
            byte_element: true,
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            is_freeze: false,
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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_usize,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            is_freeze: false,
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
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_arr256,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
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
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ref_u8,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Thin),
            is_freeze: false,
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
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let mk_item = |h| ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: h,
        },
        instantiation: 0,
    };
    let lower_block_js = |name: &str, func: &Func| -> String {
        let plan = crate::lower::fuse::plan_raw(func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let _plans_8 = crate::lower::WholeProgramPlans {
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            pod_flat: Some(&pod_flat),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_8,
                ..crate::lower::js::TestLowerConfig::default()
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
            preserve_identity: false,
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

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers positive SSA/cell/ref/owned-field unwindow_cx cases and fail-closed raw/union/any_boxed guards"
)]
fn unwindow_cx_folds_ssa_pod_flat_and_safe_ref() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
    use mires_jir_ssa::repr::{Carrier, CellDef, CellId, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{IntFacts, PointerForm};

    let mut interns = Interns::new();
    let t_u8 = TypeId(1);
    let t_arr64 = TypeId(2);
    let t_pf64 = TypeId(3);
    let t_ref_arr64 = TypeId(4);
    let t_ref_pf64 = TypeId(5);
    let t_raw_arr64 = TypeId(6);
    let t_raw_pf64 = TypeId(7);
    let t_mu_arr64 = TypeId(8);
    let t_ref_mu_arr64 = TypeId(9);
    let t_holder = TypeId(10);
    let t_ref_holder = TypeId(11);
    let t_unit = TypeId(12);

    let sym_pf = interns.intern_str("Block64");
    let sym_holder = interns.intern_str("Holder");
    let sym_bytes = interns.intern_str("bytes");
    let sym_buf = interns.intern_str("buf");

    let mk_basic = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| {
        let int = match &kind {
            TypeKind::Integer { signed, width } => Some(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => None,
        };
        let pointer_form = match &kind {
            TypeKind::RawPointer { .. } => Some(PointerForm::Slot),
            TypeKind::Reference { .. } => Some(PointerForm::Thin),
            _ => None,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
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
    };

    interns.intern_type(mk_basic(
        t_u8,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.intern_type(mk_basic(
        t_arr64,
        TypeKind::Array {
            element: t_u8,
            length: 64,
        },
        64,
        true,
    ));
    interns.intern_type(make_struct_desc(
        t_pf64.0,
        64,
        vec![FieldDescriptor {
            key: FieldKey::Name(sym_bytes),
            ty: t_arr64,
            offset: 0,
        }],
        sym_pf,
    ));
    interns.intern_type(mk_basic(
        t_ref_arr64,
        TypeKind::Reference {
            pointee: t_arr64,
            mutable: false,
        },
        4,
        false,
    ));
    interns.intern_type(mk_basic(
        t_ref_pf64,
        TypeKind::Reference {
            pointee: t_pf64,
            mutable: false,
        },
        4,
        false,
    ));
    interns.intern_type(mk_basic(
        t_raw_arr64,
        TypeKind::RawPointer {
            pointee: t_arr64,
            mutable: false,
        },
        4,
        false,
    ));
    interns.intern_type(mk_basic(
        t_raw_pf64,
        TypeKind::RawPointer {
            pointee: t_pf64,
            mutable: false,
        },
        4,
        false,
    ));
    let mut mu_desc = mk_basic(
        t_mu_arr64,
        TypeKind::Array {
            element: t_u8,
            length: 64,
        },
        64,
        false,
    );
    mu_desc.js.peeled = t_arr64;
    mu_desc.js.crosses_transparent_union = true;
    interns.intern_type(mu_desc);
    interns.intern_type(mk_basic(
        t_ref_mu_arr64,
        TypeKind::Reference {
            pointee: t_mu_arr64,
            mutable: false,
        },
        4,
        false,
    ));
    interns.intern_type(make_struct_desc(
        t_holder.0,
        64,
        vec![FieldDescriptor {
            key: FieldKey::Name(sym_buf),
            ty: t_pf64,
            offset: 0,
        }],
        sym_holder,
    ));
    interns.intern_type(mk_basic(
        t_ref_holder,
        TypeKind::Reference {
            pointee: t_holder,
            mutable: false,
        },
        4,
        false,
    ));
    interns.intern_type(mk_basic(t_unit, TypeKind::Tuple(Vec::new()), 0, false));

    let mut layouts = BTreeMap::new();
    layouts.insert(
        t_pf64,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 64,
            depth: 2,
            fields: vec![PodFlatFieldKind::SubBytes {
                offset: 0,
                len: 64,
                ty: t_arr64,
            }],
            nested_pod_flat: Vec::new(),
        },
    );
    let pod_flat = PodFlatPlan::from_layouts(layouts);

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    // v0: PodFlat64, v1: &PodFlat64, v2: &[u8; 64], v3: *const [u8; 64],
    // v4: MaybeUninit<[u8; 64]>, v5: &MaybeUninit<[u8; 64]>, v6: &Holder,
    // v7: unfused RawView(&raw const v6.buf) (used twice so fuse.rs keeps it named)
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 701,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![
                t_pf64,
                t_ref_pf64,
                t_ref_arr64,
                t_raw_arr64,
                t_mu_arr64,
                t_ref_mu_arr64,
                t_ref_holder,
            ],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::from(vec![CellDef {
            ty: t_pf64,
            boxed: false,
            preserve_identity: false,
            origin: OriginId(0),
        }]),
        values: IndexVec::from(vec![
            vdef(t_pf64),
            vdef(t_ref_pf64),
            vdef(t_ref_arr64),
            vdef(t_raw_arr64),
            vdef(t_mu_arr64),
            vdef(t_ref_mu_arr64),
            vdef(t_ref_holder),
            vdef(t_raw_pf64),
            vdef(t_raw_pf64),
            vdef(t_raw_pf64),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![
                ValueId(0),
                ValueId(1),
                ValueId(2),
                ValueId(3),
                ValueId(4),
                ValueId(5),
                ValueId(6),
            ],
            plain_ops: vec![
                Op::value(
                    ValueId(7),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(6)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: t_pf64,
                            },
                        ],
                        mutable: false,
                    },
                ),
                Op::value(ValueId(8), OriginId(0), OpKind::Copy(ValueId(7))),
                Op::value(ValueId(9), OriginId(0), OpKind::Copy(ValueId(7))),
            ],
            term: RTerm::Return(None),
        }]),
    };

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("unwindow_test"), None);
    let v_name = |i: u32| plan.names[&ValueId(i)].clone();
    let c0_name = plan.cell_names[&CellId(0)].clone();

    let clean_heap = HeapPlan::default().with_no_boxes();
    let _plans_9 = crate::lower::WholeProgramPlans {
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        heap: &clean_heap,
        pod_flat: Some(&pod_flat),
        ..crate::lower::WholeProgramPlans::default()
    };
    let cx_clean = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_9,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );

    // 1. Owned SSA PodFlat, safe &PodFlat, safe &[u8; 64], and unboxed cell fold to { $b, $o: 0 }.
    for name in [v_name(0), v_name(1), v_name(2), c0_name.clone()] {
        let bare = cx_clean.lower_unwindow_cx(WindowSlotExpr::from_expr(jsast::id(&name)), 64);
        assert_eq!(
            jsast::expr_to_string(bare.as_expr()),
            format!("{{ $b: {name}, $o: 0 }}")
        );
        let boxed = cx_clean.lower_unwindow_cx(
            WindowSlotExpr::from_expr(shim_call(ShimHelper::Box, vec![jsast::id(&name)])),
            64,
        );
        assert_eq!(
            jsast::expr_to_string(boxed.as_expr()),
            format!("{{ $b: {name}, $o: 0 }}")
        );
    }

    // 2. Unfused owned-field RawView ident (`v7 = &raw const v6.buf`) folds directly without unwindow.
    let v7_name = v_name(7);
    let v6_name = v_name(6);
    let raw_field_unwound =
        cx_clean.lower_unwindow_cx(WindowSlotExpr::from_expr(jsast::id(&v7_name)), 64);
    assert_eq!(
        jsast::expr_to_string(raw_field_unwound.as_expr()),
        format!("{{ $b: {v6_name}.buf, $o: 0 }}")
    );

    // 3. Fail-closed: raw `*const [u8; 64]`, transparent union `MaybeUninit<[u8; 64]>`, and
    //    `&MaybeUninit<[u8; 64]>` MUST preserve `__rt.unwindow`.
    for name in [v_name(3), v_name(4), v_name(5)] {
        let kept = cx_clean.lower_unwindow_cx(WindowSlotExpr::from_expr(jsast::id(&name)), 64);
        assert_eq!(
            jsast::expr_to_string(kept.as_expr()),
            format!("__rt.unwindow({name}, 64)")
        );
    }

    // 4. Fail-closed: `any_boxed = true` MUST reject bare SSA/cell/ref folding.
    let boxed_heap = HeapPlan::default();
    let _plans_10 = crate::lower::WholeProgramPlans {
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        heap: &boxed_heap,
        pod_flat: Some(&pod_flat),
        ..crate::lower::WholeProgramPlans::default()
    };
    let cx_boxed = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_10,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    for name in [v_name(0), v_name(1), v_name(2), c0_name] {
        let kept = cx_boxed.lower_unwindow_cx(WindowSlotExpr::from_expr(jsast::id(&name)), 64);
        assert_eq!(
            jsast::expr_to_string(kept.as_expr()),
            format!("__rt.unwindow({name}, 64)")
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers positive safe PodFlat ref / offset subslice sfp inlining and fail-closed raw/unscale guards"
)]
fn non_byte_sfp_inlines_offset_subslice_of_safe_pod_flat_ref() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::analysis::heap::HeapPlan;
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{IntFacts, PointerForm};

    let mut interns = Interns::new();
    let t_u8 = TypeId(1);
    let t_u32 = TypeId(2);
    let t_usize = TypeId(3);
    let t_arr64 = TypeId(4);
    let t_pf64 = TypeId(5);
    let t_ref_pf64 = TypeId(6);
    let t_raw_pf64 = TypeId(7);
    let t_raw_arr64 = TypeId(8);
    let t_raw_u8 = TypeId(9);
    let t_raw_u32 = TypeId(10);
    let t_slice_u8 = TypeId(11);
    let t_slice_u32 = TypeId(12);
    let t_unit = TypeId(13);

    let sym_pf = interns.intern_str("Block64");
    let sym_bytes = interns.intern_str("bytes");

    let mk = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| {
        let int = match &kind {
            TypeKind::Integer { signed, width } => Some(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => None,
        };
        let pointer_form = match &kind {
            TypeKind::RawPointer { .. } => Some(PointerForm::Slot),
            TypeKind::Reference { .. } => Some(PointerForm::Thin),
            _ => None,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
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
    };

    interns.intern_type(mk(
        t_u8,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.intern_type(mk(
        t_u32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.intern_type(mk(
        t_usize,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.intern_type(mk(
        t_arr64,
        TypeKind::Array {
            element: t_u8,
            length: 64,
        },
        64,
        true,
    ));
    interns.intern_type(make_struct_desc(
        t_pf64.0,
        64,
        vec![FieldDescriptor {
            key: FieldKey::Name(sym_bytes),
            ty: t_arr64,
            offset: 0,
        }],
        sym_pf,
    ));
    interns.intern_type(mk(
        t_ref_pf64,
        TypeKind::Reference {
            pointee: t_pf64,
            mutable: false,
        },
        4,
        false,
    ));
    interns.intern_type(mk(
        t_raw_pf64,
        TypeKind::RawPointer {
            pointee: t_pf64,
            mutable: false,
        },
        4,
        false,
    ));
    interns.intern_type(mk(
        t_raw_arr64,
        TypeKind::RawPointer {
            pointee: t_arr64,
            mutable: false,
        },
        4,
        false,
    ));
    interns.intern_type(mk(
        t_raw_u8,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: false,
        },
        4,
        false,
    ));
    interns.intern_type(mk(
        t_raw_u32,
        TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        4,
        false,
    ));
    interns.intern_type(mk(t_slice_u8, TypeKind::Slice(t_u8), 0, true));
    interns.intern_type(mk(t_slice_u32, TypeKind::Slice(t_u32), 0, true));
    interns.intern_type(mk(t_unit, TypeKind::Tuple(Vec::new()), 0, false));

    let mut layouts = BTreeMap::new();
    layouts.insert(
        t_pf64,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 64,
            depth: 2,
            fields: vec![PodFlatFieldKind::SubBytes {
                offset: 0,
                len: 64,
                ty: t_arr64,
            }],
            nested_pod_flat: Vec::new(),
        },
    );
    let pod_flat = PodFlatPlan::from_layouts(layouts);

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    // v0: &PodFlat64, v1: usize (off), v2: usize (len), v3: *const [u8; 64] (raw!)
    // v4 = RawView(v0, [Deref]) -> *const PodFlat64
    // v5 = Cast(PtrToPtr, v4, *const PodFlat64 -> *const u8)
    // v6 = Binary(Offset, v5, v1) -> *const u8
    // v7 = Cast(PtrToPtr, v3, *const [u8; 64] -> *const u8) [raw ptr param!]
    // v8 = Cast(PtrToPtr, v5, *const u8 -> *const u32) [cross-width unscale!]
    // Duplicate copies keep v5..v8 unfused so plan.names has unique SSA names for each.
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 702,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![t_ref_pf64, t_usize, t_usize, t_raw_arr64],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_pf64),  // 0
            vdef(t_usize),     // 1
            vdef(t_usize),     // 2
            vdef(t_raw_arr64), // 3
            vdef(t_raw_pf64),  // 4
            vdef(t_raw_u8),    // 5
            vdef(t_raw_u8),    // 6
            vdef(t_raw_u8),    // 7
            vdef(t_raw_u32),   // 8
            vdef(t_raw_u8),    // 9
            vdef(t_raw_u8),    // 10
            vdef(t_raw_u8),    // 11
            vdef(t_raw_u8),    // 12
            vdef(t_raw_u8),    // 13
            vdef(t_raw_u8),    // 14
            vdef(t_raw_u32),   // 15
            vdef(t_raw_u32),   // 16
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3)],
            plain_ops: vec![
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(4),
                        from: t_raw_pf64,
                        to: t_raw_u8,
                    },
                ),
                Op::value(
                    ValueId(6),
                    OriginId(0),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(5),
                        r: ValueId(1),
                        ty: t_raw_u8,
                    },
                ),
                Op::value(
                    ValueId(7),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: t_raw_arr64,
                        to: t_raw_u8,
                    },
                ),
                Op::value(
                    ValueId(8),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(5),
                        from: t_raw_u8,
                        to: t_raw_u32,
                    },
                ),
                Op::value(ValueId(9), OriginId(0), OpKind::Copy(ValueId(5))),
                Op::value(ValueId(10), OriginId(0), OpKind::Copy(ValueId(5))),
                Op::value(ValueId(11), OriginId(0), OpKind::Copy(ValueId(6))),
                Op::value(ValueId(12), OriginId(0), OpKind::Copy(ValueId(6))),
                Op::value(ValueId(13), OriginId(0), OpKind::Copy(ValueId(7))),
                Op::value(ValueId(14), OriginId(0), OpKind::Copy(ValueId(7))),
                Op::value(ValueId(15), OriginId(0), OpKind::Copy(ValueId(8))),
                Op::value(ValueId(16), OriginId(0), OpKind::Copy(ValueId(8))),
            ],
            term: RTerm::Return(None),
        }]),
    };

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("sfp_pod_flat"), None);
    let heap = HeapPlan::default()
        .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
        .with_no_boxes();
    let _plans_11 = crate::lower::WholeProgramPlans {
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        heap: &heap,
        pod_flat: Some(&pod_flat),
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_11,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );

    let v0 = plan.names[&ValueId(0)].clone();
    let v1 = plan.names[&ValueId(1)].clone();
    let v2 = plan.names[&ValueId(2)].clone();
    let v5 = plan.names[&ValueId(5)].clone();
    let v6 = plan.names[&ValueId(6)].clone();
    let v7 = plan.names[&ValueId(7)].clone();
    let v8 = plan.names[&ValueId(8)].clone();

    // 1. Slot directly over safe `&PodFlat64` param inlines with zero `__rt.sfp`.
    let direct = cx
        .build_fat(
            t_slice_u8,
            false,
            Some(t_raw_u8),
            ptr::slot(jsast::id(&v0), jsast::id(&v1)),
            jsast::id(&v2),
        )
        .expect("direct safe ref slot");
    assert_eq!(
        jsast::expr_to_string(&direct),
        format!("{{ $b: {v0}, $o: {v1}, $l: {v2} }}")
    );

    // 2. Offset slot `{ $b: v5.$b, $o: v5.$o + off }` from `RawView -> PtrToPtr` inlines directly.
    let offset_slot = ptr::slot(
        ptr::slot_buf(jsast::id(&v5)),
        jsast::binary(BinOp::Add, ptr::slot_off(jsast::id(&v5)), jsast::id(&v1)),
    );
    let inlined_off = cx
        .build_fat(
            t_slice_u8,
            false,
            Some(t_raw_u8),
            offset_slot,
            jsast::id(&v2),
        )
        .expect("offset slot");
    assert_eq!(
        jsast::expr_to_string(&inlined_off),
        format!("{{ $b: {v5}.$b, $o: {v5}.$o + {v1}, $l: {v2} }}")
    );

    // 3. Unfused `Binary(Offset)` ident `v6` and `{ $b: v6.$b, $o: v6.$o }` inline directly.
    let inlined_v6 = cx
        .build_fat(
            t_slice_u8,
            false,
            Some(t_raw_u8),
            jsast::id(&v6),
            jsast::id(&v2),
        )
        .expect("unfused offset ident");
    assert_eq!(
        jsast::expr_to_string(&inlined_v6),
        format!("{{ $b: {v6}.$b, $o: {v6}.$o, $l: {v2} }}")
    );

    // 4. Fail-closed: `PtrToPtr` from arbitrary raw pointer `*const [u8; 64]` param (`v7`)
    //    MUST keep `__rt.sfp` (could be dangling/null).
    let raw_kept = cx
        .build_fat(
            t_slice_u8,
            false,
            Some(t_raw_u8),
            ptr::slot(ptr::slot_buf(jsast::id(&v7)), ptr::slot_off(jsast::id(&v7))),
            jsast::id(&v2),
        )
        .expect("raw ptr param sfp");
    assert!(
        jsast::expr_to_string(&raw_kept).contains("__rt.sfp("),
        "raw pointer param cast MUST keep __rt.sfp: {}",
        jsast::expr_to_string(&raw_kept)
    );

    // 5. Fail-closed: cross-width `PtrToPtr` (`*const u8 -> *const u32`, `v8`) MUST keep
    //    `__rt.sfp` so `_unscale_refuse_of` is never bypassed.
    let unscale_kept = cx
        .build_fat(
            t_slice_u32,
            false,
            Some(t_raw_u32),
            ptr::slot(ptr::slot_buf(jsast::id(&v8)), ptr::slot_off(jsast::id(&v8))),
            jsast::id(&v2),
        )
        .expect("unscale cast sfp");
    assert!(
        jsast::expr_to_string(&unscale_kept).contains("__rt.sfp("),
        "cross-width unscaling PtrToPtr MUST keep __rt.sfp: {}",
        jsast::expr_to_string(&unscale_kept)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies PodFlat read_via_copy / deref_write TA fast paths and raw_byte_derefs fail-closed guard"
)]
fn pod_flat_read_via_copy_and_deref_write_inline_ta_fast_path() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{IntFacts, PointerForm};

    let mut interns = Interns::new();
    let t_u8 = TypeId(1);
    let t_arr16 = TypeId(2);
    let t_pf16 = TypeId(3);
    let t_raw_u8 = TypeId(4);
    let t_raw_pf16 = TypeId(5);
    let t_unit = TypeId(6);

    let sym_pf = interns.intern_str("Block16");
    let sym_bytes = interns.intern_str("bytes");
    let sym_read_via_copy = interns.intern_str("read_via_copy");
    let sym_write_via_move = interns.intern_str("write_via_move");

    let mk = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| {
        let int = match &kind {
            TypeKind::Integer { signed, width } => Some(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => None,
        };
        let pointer_form = match &kind {
            TypeKind::RawPointer { .. } => Some(PointerForm::Slot),
            _ => None,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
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
    };

    interns.intern_type(mk(
        t_u8,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.intern_type(mk(
        t_arr16,
        TypeKind::Array {
            element: t_u8,
            length: 16,
        },
        16,
        true,
    ));
    let mut pf_desc = make_struct_desc(
        t_pf16.0,
        16,
        vec![FieldDescriptor {
            key: FieldKey::Name(sym_bytes),
            ty: t_arr16,
            offset: 0,
        }],
        sym_pf,
    );
    pf_desc.js.needs_clone = true;
    interns.intern_type(pf_desc);
    interns.intern_type(mk(
        t_raw_u8,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: false,
        },
        4,
        false,
    ));
    interns.intern_type(mk(
        t_raw_pf16,
        TypeKind::RawPointer {
            pointee: t_pf16,
            mutable: true,
        },
        4,
        false,
    ));
    interns.intern_type(mk(t_unit, TypeKind::Tuple(Vec::new()), 0, false));

    let mut layouts = BTreeMap::new();
    layouts.insert(
        t_pf16,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 16,
            depth: 2,
            fields: vec![PodFlatFieldKind::SubBytes {
                offset: 0,
                len: 16,
                ty: t_arr16,
            }],
            nested_pod_flat: Vec::new(),
        },
    );
    let pod_flat = PodFlatPlan::from_layouts(layouts);

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    // v0: *const u8, v1: *mut PodFlat16 (polymorphic param), v2: PodFlat16 (value),
    // v3: *mut PodFlat16 = Cast(PtrToPtr, v0) [proven window slot],
    // v4: read_via_copy(v3), v5: read_via_copy(v1), write_via_move(v1, v2)
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 703,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![t_raw_u8, t_raw_pf16, t_pf16],
            result: t_pf16,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_raw_u8),   // 0
            vdef(t_raw_pf16), // 1
            vdef(t_pf16),     // 2
            vdef(t_raw_pf16), // 3
            vdef(t_pf16),     // 4
            vdef(t_pf16),     // 5
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: vec![
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_raw_u8,
                        to: t_raw_pf16,
                    },
                ),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::Intrinsic {
                        name: sym_read_via_copy,
                        types: vec![t_pf16],
                        args: vec![ValueId(3)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                ),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::Intrinsic {
                        name: sym_read_via_copy,
                        types: vec![t_pf16],
                        args: vec![ValueId(1)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::Intrinsic {
                        name: sym_write_via_move,
                        types: vec![t_pf16],
                        args: vec![ValueId(1), ValueId(2)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(5))),
        }]),
    };

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("pod_flat_rw_fast"), None);

    let lower_with = |byte_views: ByteViewPlan| -> (Vec<String>, Option<String>) {
        let _plans_12 = crate::lower::WholeProgramPlans {
            byte_views,
            pod_flat: Some(&pod_flat),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_12,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let owned_slot = cx
            .deref_read_copy_pod_flat(
                t_pf16,
                ptr::owned_field_slot(jsast::id("holder"), jsast::string("blk")),
            )
            .map(|e| jsast::expr_to_string(&e));
        let mut per_op = Vec::new();
        for op in &func.blocks[mires_jir_ssa::repr::RBlockId(0)].plain_ops {
            let mut s = String::new();
            for stmt in cx.op_stmts(op).expect("op_stmts") {
                s.push_str(&jsast::stmt_to_string(&stmt));
                s.push('\n');
            }
            per_op.push(s);
        }
        (per_op, owned_slot)
    };

    // 1. Proxy-free (`raw_byte_derefs == false`): inline TypedArray slice & set fast paths!
    let (fast_ops, owned_opt) = lower_with(ByteViewPlan::ProxyFreeElideScalar);
    let proven_read_js = &fast_ops[1];
    let poly_read_js = &fast_ops[2];
    let write_js = &fast_ops[3];
    assert!(
        owned_opt.is_none(),
        "owned field slot must return None from deref_read_copy_pod_flat: {owned_opt:?}"
    );
    // Proven window slot `v4 = read_via_copy(v3)`: single `.slice(off, off + 16)`, no redundant outer `.slice()` or `__rt.read_array`.
    assert!(
        proven_read_js.contains(".slice(")
            && !proven_read_js.contains(").slice()")
            && !proven_read_js.contains("__rt.read_array("),
        "proven window slot read_via_copy must inline single TA slice without outer clone or read_array:\n{proven_read_js}"
    );
    // Runtime-polymorphic `v5 = read_via_copy(v1)`: guarded TypedArray slice + read_array fallback.
    let v1 = plan.names[&ValueId(1)].clone();
    let v2 = plan.names[&ValueId(2)].clone();
    assert!(
        poly_read_js.contains(&format!(
            "ArrayBuffer.isView({v1}.$b) && {v1}.$b.constructor === Uint8Array"
        )),
        "polymorphic PodFlat read_via_copy must guard TypedArray constructor:\n{poly_read_js}"
    );
    assert!(
        poly_read_js.contains(&format!("{v1}.$b.slice({v1}.$o, {v1}.$o + 16)")),
        "polymorphic PodFlat read_via_copy must inline TA slice fast path:\n{poly_read_js}"
    );
    assert!(
        poly_read_js.contains(&format!("__rt.read_array({v1}, 16)")),
        "polymorphic PodFlat read_via_copy must keep __rt.read_array fallback:\n{poly_read_js}"
    );
    // Guarded `deref_write` / `write_via_move(v1, v2)`: checks `$w !== 0` & `v !== undefined`, uses `.set(v, off)`.
    assert!(
        write_js.contains(&format!("{v1}.$w !== 0"))
            && write_js.contains(&format!("{v2} !== undefined")),
        "PodFlat deref_write must guard `$w !== 0` and `v !== undefined`:\n{write_js}"
    );
    assert!(
        write_js.contains(&format!("{v1}.$b.set({v2}, {v1}.$o);")),
        "PodFlat deref_write must inline TA .set(v, off) fast path:\n{write_js}"
    );
    assert!(
        write_js.contains(&format!("__rt.write_array({v1}, {v2});")),
        "PodFlat deref_write must keep __rt.write_array fallback:\n{write_js}"
    );

    // 2. Fail-closed (`raw_byte_derefs == true`): must NOT emit inline TA slice/set fast paths.
    let (slow_ops, _) = lower_with(ByteViewPlan::RawByteDerefs);
    assert!(
        !slow_ops[3].contains(".set("),
        "raw_byte_derefs == true MUST fail closed for PodFlat deref_write:\n{}",
        slow_ops[3]
    );
    assert!(
        !slow_ops[2].contains(&format!("{v1}.$b.slice(")),
        "raw_byte_derefs == true MUST fail closed for PodFlat read_via_copy:\n{}",
        slow_ops[2]
    );
    assert!(
        slow_ops[3].contains(&format!("__rt.write_array({v1}, {v2});")),
        "raw_byte_derefs == true must keep __rt.write_array:\n{}",
        slow_ops[3]
    );
}

#[test]
fn element_expr_rereads_non_duplicable_slice_base_once() {
    use crate::lower::js::JsCx;
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::types::PointerForm;

    let interns = Interns::new();
    let t_u32 = TypeId(1);
    let t_slice_u32 = TypeId(2);
    let t_ref_slice_u32 = TypeId(3);
    let t_arr4 = TypeId(4);
    let t_ptr_arr4 = TypeId(5);
    let t_unit = TypeId(6);

    let mut table = TypeTable::new();
    table.insert(make_usize_desc(t_u32.0));
    table.insert(mk_scalar_type_desc(
        t_slice_u32.0,
        TypeKind::Slice(t_u32),
        0,
    ));
    table.insert(TypeDescriptor {
        id: t_ref_slice_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_slice_u32,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ref_slice_u32,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice),
            is_freeze: false,
        },
    });
    table.insert(mk_scalar_type_desc(
        t_arr4.0,
        TypeKind::Array {
            element: t_u32,
            length: 4,
        },
        16,
    ));
    table.insert(TypeDescriptor {
        id: t_ptr_arr4,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_arr4,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ptr_arr4,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            is_freeze: false,
        },
    });
    table.insert(mk_scalar_type_desc(
        t_unit.0,
        TypeKind::Tuple(Vec::new()),
        0,
    ));

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 501,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_ref_slice_u32, t_u32, t_ptr_arr4],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ref_slice_u32), vdef(t_u32), vdef(t_ptr_arr4)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&func, None, &table, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("slice_reread_test"), None);

    // 1. Direct `element_expr` on a non-duplicable slice call evaluates the call exactly once.
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig::default(),
    );
    let impure_slice = jsast::call(jsast::id("get_slice"), Vec::new());
    let elem = cx.element_expr(t_slice_u32, impure_slice.clone(), jsast::id("i"));
    let elem_js = jsast::expr_to_string(&elem);
    assert_eq!(
        elem_js.matches("get_slice()").count(),
        1,
        "element_expr must evaluate non-duplicable slice base once: {elem_js}"
    );
    assert!(
        elem_js.contains(".$b)[") && elem_js.contains(".$o + i"),
        "expected sequenced temp buf/off indexing, got: {elem_js}"
    );

    // 2. `step_index` and `step_constant_index { from_end: true }` on a non-duplicable slice
    //    expression evaluate `get_slice()` once (not 2x or 3x) and remain writable & addressable.
    cx.bind_expr(ValueId(0), impure_slice);
    cx.bind_expr(ValueId(1), jsast::id("i"));
    let idx_walk = cx
        .walk_place(
            &Root::Value(ValueId(0)),
            &[Proj::Deref, Proj::Index(ValueId(1))],
        )
        .expect("walk Index");
    let idx_read = jsast::expr_to_string(&cx.read_place(&idx_walk.place));
    assert_eq!(
        idx_read.matches("get_slice()").count(),
        1,
        "Index on non-duplicable slice must evaluate base once: {idx_read}"
    );

    let from_end_path = [
        Proj::Deref,
        Proj::ConstantIndex {
            offset: 1,
            min_length: 1,
            from_end: true,
        },
    ];
    let fe_walk = cx
        .walk_place(&Root::Value(ValueId(0)), &from_end_path)
        .expect("walk ConstantIndex from_end");
    let fe_read = jsast::expr_to_string(&cx.read_place(&fe_walk.place));
    assert_eq!(
        fe_read.matches("get_slice()").count(),
        1,
        "ConstantIndex(from_end=true) on non-duplicable slice must evaluate base once (not 3x): {fe_read}"
    );
    assert!(
        fe_read.contains(".$l - 1"),
        "expected length-relative offset in ConstantIndex(from_end=true): {fe_read}"
    );
    let fe_write_stmts = cx
        .write_place(fe_walk.place, t_u32, jsast::num(99.0))
        .expect("write ConstantIndex from_end");
    let fe_write = jsast::stmt_to_string(&fe_write_stmts[0]);
    assert_eq!(
        fe_write.matches("get_slice()").count(),
        1,
        "write_place on ConstantIndex(from_end=true) must evaluate base once: {fe_write}"
    );
    let fe_borrow = cx
        .borrow_view(&Root::Value(ValueId(0)), &from_end_path, false)
        .expect("borrow ConstantIndex from_end");
    let fe_borrow_js = jsast::expr_to_string(&fe_borrow);
    assert_eq!(
        fe_borrow_js.matches("get_slice()").count(),
        1,
        "borrow_view on ConstantIndex(from_end=true) must evaluate base once: {fe_borrow_js}"
    );

    // 3. `unwindow_element` and `step_subslice` route through `lower_unwindow_cx`:
    //    a window slot folds away `__rt.unwindow`, while an arbitrary pointer passes `length`.
    cx.bind_expr(
        ValueId(2),
        ptr::window_slot(jsast::id("buf"), jsast::num(2.0), 4),
    );
    let win_idx = cx
        .walk_place(
            &Root::Value(ValueId(2)),
            &[Proj::Deref, Proj::Index(ValueId(1))],
        )
        .expect("window array Index");
    let win_idx_js = jsast::expr_to_string(&cx.read_place(&win_idx.place));
    assert!(
        !win_idx_js.contains("__rt.unwindow"),
        "window slot array Index must fold away __rt.unwindow: {win_idx_js}"
    );
    let win_sub = cx
        .borrow_view(
            &Root::Value(ValueId(2)),
            &[
                Proj::Deref,
                Proj::Subslice {
                    from: 1,
                    to: 3,
                    from_end: false,
                },
            ],
            false,
        )
        .expect("window array Subslice");
    let win_sub_js = jsast::expr_to_string(&win_sub);
    assert!(
        !win_sub_js.contains("__rt.unwindow"),
        "window slot array Subslice must fold away __rt.unwindow: {win_sub_js}"
    );

    cx.bind_expr(ValueId(2), jsast::id("raw_arr"));
    let raw_idx = cx
        .walk_place(
            &Root::Value(ValueId(2)),
            &[Proj::Deref, Proj::Index(ValueId(1))],
        )
        .expect("raw array Index");
    let raw_idx_js = jsast::expr_to_string(&cx.read_place(&raw_idx.place));
    assert!(
        raw_idx_js.contains("__rt.unwindow(raw_arr, 4)"),
        "arbitrary raw array Index must pass length to __rt.unwindow: {raw_idx_js}"
    );
    let raw_sub = cx
        .borrow_view(
            &Root::Value(ValueId(2)),
            &[
                Proj::Deref,
                Proj::Subslice {
                    from: 1,
                    to: 3,
                    from_end: false,
                },
            ],
            false,
        )
        .expect("raw array Subslice");
    let raw_sub_js = jsast::expr_to_string(&raw_sub);
    assert!(
        raw_sub_js.contains("__rt.unwindow(raw_arr, 4)"),
        "arbitrary raw array Subslice must pass length to __rt.unwindow: {raw_sub_js}"
    );
}

#[test]
fn raw_view_local_deref_only_skips_pod_elem_view() {
    use crate::lower::js::ptr::cast_aggregate::FieldRawViewMode;
    use crate::lower::js::JsCx;
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::types::PointerForm;

    let mut interns = Interns::new();
    let f_a = interns.intern_str("a");
    let f_b = interns.intern_str("b");
    let s_pair = interns.intern_str("Pair");

    let t_u32 = TypeId(1);
    let t_pair = TypeId(2);
    let t_ref_pair = TypeId(3);
    let t_ptr_u32 = TypeId(4);

    interns.intern_type(make_usize_desc(t_u32.0));
    interns.intern_type(make_struct_desc(
        t_pair.0,
        8,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_b),
                ty: t_u32,
                offset: 4,
            },
        ],
        s_pair,
    ));
    interns.intern_type(TypeDescriptor {
        id: t_ref_pair,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_pair,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ref_pair,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Thin),
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_ptr_u32,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ptr_u32,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            is_freeze: false,
        },
    });

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let path = vec![
        Proj::Deref,
        Proj::Field {
            field: 0,
            ty: t_u32,
        },
    ];
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 502,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_ref_pair],
            result: t_u32,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ref_pair), vdef(t_ptr_u32), vdef(t_u32)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: path.clone(),
                        mutable: false,
                    },
                ),
                Op::value(ValueId(2), OriginId(0), OpKind::Deref(ValueId(1))),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("raw_view_local"), None);
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig::default(),
    );

    assert_eq!(
        cx.field_raw_view_mode(ValueId(1)),
        FieldRawViewMode::SingleElementOnly {
            elide_field_ptr: true,
        }
    );
    let skipped = cx
        .raw_view_for(Some(ValueId(1)), &Root::Value(ValueId(0)), &path, false)
        .expect("raw_view_for");
    let skipped_js = jsast::expr_to_string(&skipped);
    assert!(
        !skipped_js.contains("pod_elem_view") && skipped_js.contains("$o: \"a\""),
        "local deref-only field RawView must skip pod_elem_view: {skipped_js}"
    );
    // Conservative `raw_view` without a `ValueId` still preserves `pod_elem_view`.
    let conservative = cx
        .raw_view(&Root::Value(ValueId(0)), &path, false)
        .expect("raw_view");
    assert!(
        jsast::expr_to_string(&conservative).contains("__rt.pod_elem_view("),
        "raw_view(None) must stay conservative and keep pod_elem_view"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Offset, SliceView, and Eq fail-closed field RawView fixtures"
)]
fn raw_view_with_offset_keeps_pod_elem_view() {
    use crate::lower::js::ptr::cast_aggregate::FieldRawViewMode;
    use crate::lower::js::JsCx;
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ConstTree, ItemId, Signature};
    use mires_object::jir::types::PointerForm;

    let mut interns = Interns::new();
    let f_a = interns.intern_str("a");
    let f_b = interns.intern_str("b");
    let s_pair = interns.intern_str("Pair");

    let t_u32 = TypeId(1);
    let t_pair = TypeId(2);
    let t_ref_pair = TypeId(3);
    let t_ptr_u32 = TypeId(4);
    let t_slice_u32 = TypeId(5);
    let t_ptr_slice_u32 = TypeId(6);
    let t_bool = TypeId(7);

    interns.intern_type(make_usize_desc(t_u32.0));
    interns.intern_type(make_struct_desc(
        t_pair.0,
        8,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_b),
                ty: t_u32,
                offset: 4,
            },
        ],
        s_pair,
    ));
    interns.intern_type(TypeDescriptor {
        id: t_ref_pair,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_pair,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ref_pair,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Thin),
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_ptr_u32,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ptr_u32,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            is_freeze: false,
        },
    });
    interns.intern_type(mk_scalar_type_desc(
        t_slice_u32.0,
        TypeKind::Slice(t_u32),
        0,
    ));
    interns.intern_type(TypeDescriptor {
        id: t_ptr_slice_u32,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_slice_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ptr_slice_u32,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice),
            is_freeze: false,
        },
    });
    interns.intern_type(mk_scalar_type_desc(t_bool.0, TypeKind::Bool, 1));

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let path = vec![
        Proj::Deref,
        Proj::Field {
            field: 0,
            ty: t_u32,
        },
    ];
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let summary = ItemSummary::synthetic_available(JsName::from("raw_view_offset"), None);
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: 503,
        },
        instantiation: 1,
    };

    // 1. BinaryOp::Offset on field RawView MUST keep pod_elem_view.
    let f_offset = Func {
        item,
        sig: Signature {
            arguments: vec![t_ref_pair],
            result: t_u32,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_pair),
            vdef(t_ptr_u32),
            vdef(t_u32),
            vdef(t_ptr_u32),
            vdef(t_u32),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: path.clone(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(1),
                        r: ValueId(2),
                        ty: t_ptr_u32,
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };
    let plan_off = crate::lower::fuse::plan_raw(&f_offset, None, &interns.types, &interns, &opts);
    let mut cx_off = JsCx::for_test(
        &f_offset,
        &plan_off,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig::default(),
    );
    assert_eq!(
        cx_off.field_raw_view_mode(ValueId(1)),
        FieldRawViewMode::General
    );
    let off_js = jsast::expr_to_string(
        &cx_off
            .raw_view_for(Some(ValueId(1)), &Root::Value(ValueId(0)), &path, false)
            .expect("raw_view_for offset"),
    );
    assert!(
        off_js.contains("__rt.pod_elem_view("),
        "field RawView feeding Offset must keep pod_elem_view: {off_js}"
    );

    // 2. SliceView and pointer Eq comparison on field RawView MUST also fail closed.
    let f_slice = Func {
        item,
        sig: Signature {
            arguments: vec![t_ref_pair],
            result: t_ptr_slice_u32,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_pair),
            vdef(t_ptr_u32),
            vdef(t_u32),
            vdef(t_ptr_slice_u32),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: path.clone(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 2,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::SliceView {
                        ptr: ValueId(1),
                        len: ValueId(2),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(3))),
        }]),
    };
    let plan_slice = crate::lower::fuse::plan_raw(&f_slice, None, &interns.types, &interns, &opts);
    let mut cx_slice = JsCx::for_test(
        &f_slice,
        &plan_slice,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig::default(),
    );
    assert_eq!(
        cx_slice.field_raw_view_mode(ValueId(1)),
        FieldRawViewMode::General
    );

    let f_eq = Func {
        item,
        sig: Signature {
            arguments: vec![t_ref_pair, t_ptr_u32],
            result: t_bool,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_pair),
            vdef(t_ptr_u32),
            vdef(t_ptr_u32),
            vdef(t_bool),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path,
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(2),
                        r: ValueId(1),
                        ty: t_ptr_u32,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(3))),
        }]),
    };
    let plan_eq = crate::lower::fuse::plan_raw(&f_eq, None, &interns.types, &interns, &opts);
    let mut cx_eq = JsCx::for_test(
        &f_eq,
        &plan_eq,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig::default(),
    );
    assert_eq!(
        cx_eq.field_raw_view_mode(ValueId(2)),
        FieldRawViewMode::General
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers field_ptr elision positive cases and throwing-op/CFG/escape/raw-byte negative guards"
)]
fn raw_view_non_zero_field_local_deref_elides_field_ptr() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::ptr::cast_aggregate::FieldRawViewMode;
    use crate::lower::js::JsCx;
    use mires_jir_ssa::repr::{
        BlockTarget, Carrier, Func, RBlock, RBlockId, RTerm, SwitchCase, ValueDef,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, ConstTree, ItemId, Signature};
    use mires_object::jir::types::PointerForm;

    let mut interns = Interns::new();
    let f_tag = interns.intern_str("tag");
    let f_val = interns.intern_str("val");
    let f_extra = interns.intern_str("extra");
    let s_hdr = interns.intern_str("Header");
    let panic_sym = interns.intern_str("may_panic");

    let t_u8 = TypeId(1);
    let t_u32 = TypeId(2);
    let t_hdr = TypeId(3);
    let t_ptr_hdr = TypeId(4);
    let t_ptr_u32 = TypeId(5);
    let t_ptr_u8 = TypeId(6);
    let t_bool = TypeId(7);
    let t_unit = TypeId(8);

    interns.intern_type(mk_scalar_type_desc(
        t_u8.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    ));
    interns.intern_type(make_usize_desc(t_u32.0));
    interns.intern_type(make_struct_desc(
        t_hdr.0,
        12,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_tag),
                ty: t_u8,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_val),
                ty: t_u32,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_extra),
                ty: t_u8,
                offset: 8,
            },
        ],
        s_hdr,
    ));
    for (id, pt) in [(t_ptr_hdr, t_hdr), (t_ptr_u32, t_u32), (t_ptr_u8, t_u8)] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: pt,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
                is_freeze: false,
            },
        });
    }
    interns.intern_type(mk_scalar_type_desc(t_bool.0, TypeKind::Bool, 1));
    interns.intern_type(mk_scalar_type_desc(
        t_unit.0,
        TypeKind::Tuple(Vec::new()),
        0,
    ));

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let val_path = vec![
        Proj::Deref,
        Proj::Field {
            field: 1,
            ty: t_u32,
        },
    ];
    let extra_path = vec![Proj::Deref, Proj::Field { field: 2, ty: t_u8 }];
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let summary = ItemSummary::synthetic_available(JsName::from("field_ptr_test"), None);
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: 504,
        },
        instantiation: 1,
    };
    let panic_item = ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: 505,
        },
        instantiation: 1,
    };

    let lower_raw_view = |func: &Func, rv_val: ValueId, path: &[Proj], bv: ByteViewPlan| {
        let plan = crate::lower::fuse::plan_raw(func, None, &interns.types, &interns, &opts);
        let _plans_18 = crate::lower::WholeProgramPlans {
            byte_views: bv,
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_18,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let mode = cx.field_raw_view_mode(rv_val);
        let expr = cx
            .raw_view_for(Some(rv_val), &Root::Value(ValueId(0)), path, true)
            .expect("raw_view_for");
        (mode, jsast::expr_to_string(&expr))
    };

    // 1. Same-block unconditional direct deref: MUST elide `__rt.field_ptr`.
    let f_elide = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_hdr],
            result: t_u32,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_hdr), vdef(t_ptr_u32), vdef(t_u32)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: val_path.clone(),
                        mutable: true,
                    },
                ),
                Op::value(ValueId(2), OriginId(0), OpKind::Deref(ValueId(1))),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };
    let (mode_elide, js_elide) =
        lower_raw_view(&f_elide, ValueId(1), &val_path, ByteViewPlan::RawByteDerefs);
    assert_eq!(
        mode_elide,
        FieldRawViewMode::SingleElementOnly {
            elide_field_ptr: true,
        }
    );
    assert!(
        !js_elide.contains("__rt.field_ptr(") && js_elide.contains("$o: \"val\""),
        "same-block unconditional deref must elide __rt.field_ptr: {js_elide}"
    );

    // 2. Non-inline multi-use in same block (Deref + StoreThrough, zero throwing ops between):
    //    MUST still elide `__rt.field_ptr`.
    let f_multi = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_hdr],
            result: t_u32,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ptr_hdr),
            vdef(t_ptr_u32),
            vdef(t_u32),
            vdef(t_u32),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: val_path.clone(),
                        mutable: true,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 7,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                Op::value(ValueId(3), OriginId(0), OpKind::Deref(ValueId(1))),
                Op::effect(
                    OriginId(0),
                    OpKind::StoreThrough {
                        ptr: ValueId(1),
                        v: ValueId(2),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(3))),
        }]),
    };
    let (mode_multi, js_multi) =
        lower_raw_view(&f_multi, ValueId(1), &val_path, ByteViewPlan::RawByteDerefs);
    assert_eq!(
        mode_multi,
        FieldRawViewMode::SingleElementOnly {
            elide_field_ptr: true,
        }
    );
    assert!(
        !js_multi.contains("__rt.field_ptr("),
        "non-inline same-block deref with pure ops in between must elide field_ptr: {js_multi}"
    );

    // 3. Intervening potentially-throwing `Call` between `RawView` and `Deref`:
    //    MUST preserve `__rt.field_ptr` (cannot deref parent before the call may panic).
    let f_call = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_hdr],
            result: t_u32,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ptr_hdr),
            vdef(t_ptr_u32),
            vdef(t_ptr_u32),
            vdef(t_u32),
            vdef(t_u32),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: val_path.clone(),
                        mutable: true,
                    },
                ),
                Op::value(ValueId(2), OriginId(0), OpKind::Copy(ValueId(1))),
                Op::effect(
                    OriginId(0),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: panic_item,
                            link_name: panic_sym,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(ValueId(3), OriginId(0), OpKind::Deref(ValueId(2))),
                Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(2))),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };
    let (mode_call, js_call) =
        lower_raw_view(&f_call, ValueId(1), &val_path, ByteViewPlan::RawByteDerefs);
    assert_eq!(
        mode_call,
        FieldRawViewMode::SingleElementOnly {
            elide_field_ptr: false,
        }
    );
    assert!(
        js_call.contains("__rt.field_ptr("),
        "intervening throwing call MUST preserve __rt.field_ptr: {js_call}"
    );

    // 4. Conditional CFG branch before deref: MUST preserve `__rt.field_ptr`.
    let f_cfg = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_hdr, t_bool],
            result: t_u32,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ptr_hdr),
            vdef(t_bool),
            vdef(t_ptr_u32),
            vdef(t_u32),
            vdef(t_u32),
        ]),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: val_path.clone(),
                        mutable: true,
                    },
                )],
                term: RTerm::Switch {
                    scrut: ValueId(1),
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase::bare(1, RBlockId(1))],
                    default: BlockTarget::bare(RBlockId(2)),
                },
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Deref(ValueId(2)),
                )],
                term: RTerm::Return(Some(ValueId(3))),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                )],
                term: RTerm::Return(Some(ValueId(4))),
            },
        ]),
    };
    let (mode_cfg, js_cfg) =
        lower_raw_view(&f_cfg, ValueId(2), &val_path, ByteViewPlan::RawByteDerefs);
    assert_eq!(
        mode_cfg,
        FieldRawViewMode::SingleElementOnly {
            elide_field_ptr: false,
        }
    );
    assert!(
        js_cfg.contains("__rt.field_ptr("),
        "conditional CFG deref MUST preserve __rt.field_ptr: {js_cfg}"
    );

    // 5. Escaping to Return: MUST return General and preserve `__rt.field_ptr`.
    let f_esc = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_hdr],
            result: t_ptr_u32,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_hdr), vdef(t_ptr_u32)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::RawView {
                    root: Root::Value(ValueId(0)),
                    path: val_path.clone(),
                    mutable: true,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    let (mode_esc, js_esc) =
        lower_raw_view(&f_esc, ValueId(1), &val_path, ByteViewPlan::RawByteDerefs);
    assert_eq!(mode_esc, FieldRawViewMode::General);
    assert!(
        js_esc.contains("__rt.field_ptr("),
        "escaping field RawView MUST preserve __rt.field_ptr: {js_esc}"
    );

    // 6. 1-byte field (`extra: u8`): preserves `__rt.field_ptr` under `RawByteDerefs` (mode 2
    //    needs `_field_view`), and elides under `ProxyFreeElideScalar`.
    let f_byte = Func {
        item,
        sig: Signature {
            arguments: vec![t_ptr_hdr],
            result: t_u8,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_hdr), vdef(t_ptr_u8), vdef(t_u8)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: extra_path.clone(),
                        mutable: true,
                    },
                ),
                Op::value(ValueId(2), OriginId(0), OpKind::Deref(ValueId(1))),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };
    let (_, js_byte_raw) = lower_raw_view(
        &f_byte,
        ValueId(1),
        &extra_path,
        ByteViewPlan::RawByteDerefs,
    );
    assert!(
        js_byte_raw.contains("__rt.field_ptr("),
        "1-byte field under RawByteDerefs must keep __rt.field_ptr: {js_byte_raw}"
    );
    let (_, js_byte_clean) = lower_raw_view(
        &f_byte,
        ValueId(1),
        &extra_path,
        ByteViewPlan::ProxyFreeElideScalar,
    );
    assert!(
        !js_byte_clean.contains("__rt.field_ptr("),
        "1-byte field under ProxyFreeElideScalar must elide __rt.field_ptr: {js_byte_clean}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end fixture testing compute_erased_cast_facts coupled fixpoint and pod_elem_view elision"
)]
fn compute_erased_cast_facts_non_arith_zst_elides_pod_elem_view() {
    use crate::lower::js::ptr::cast_aggregate::{compute_erased_cast_facts, FieldRawViewMode};
    use crate::lower::js::JsCx;
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::types::PointerForm;

    let mut interns = Interns::new();
    let f_a = interns.intern_str("a");
    let f_b = interns.intern_str("b");
    let s_pair = interns.intern_str("Pair");
    let fmt_sym = interns.intern_str("display_u32");

    let t_u32 = TypeId(1);
    let t_pair = TypeId(2);
    let t_unit = TypeId(3);
    let t_ref_u32 = TypeId(4);
    let t_ref_pair = TypeId(5);
    let t_ptr_u32 = TypeId(6);
    let t_ptr_unit = TypeId(7);

    interns.intern_type(make_usize_desc(t_u32.0));
    interns.intern_type(make_struct_desc(
        t_pair.0,
        8,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_b),
                ty: t_u32,
                offset: 4,
            },
        ],
        s_pair,
    ));
    interns.intern_type(mk_scalar_type_desc(
        t_unit.0,
        TypeKind::Tuple(Vec::new()),
        0,
    ));
    for (id, pt, form) in [
        (t_ref_u32, t_u32, PointerForm::Slot),
        (t_ref_pair, t_pair, PointerForm::Thin),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: pt,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(form),
                is_freeze: false,
            },
        });
    }
    for (id, pt) in [(t_ptr_u32, t_u32), (t_ptr_unit, t_unit)] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: pt,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
                is_freeze: false,
            },
        });
    }

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let field_path = vec![
        Proj::Deref,
        Proj::Field {
            field: 0,
            ty: t_u32,
        },
    ];
    let mk_item = |h| ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: h,
        },
        instantiation: 1,
    };

    // 1. Producer: takes `&Pair`, takes `&raw const (*pair).a`, erases `*const u32 -> *const ()`.
    let f_produce = Func {
        item: mk_item(601),
        sig: Signature {
            arguments: vec![t_ref_pair],
            result: t_ptr_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ref_pair), vdef(t_ptr_u32), vdef(t_ptr_unit)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: field_path.clone(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: t_ptr_u32,
                        to: t_ptr_unit,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    // 2. Safe-ref erasure helper (`Argument::new_display(&u32)`): `&u32 -> *const u32 -> *const ()`.
    let f_ref_erase = Func {
        item: mk_item(602),
        sig: Signature {
            arguments: vec![t_ref_u32],
            result: t_ptr_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ref_u32), vdef(t_ptr_u32), vdef(t_ptr_unit)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: t_ref_u32,
                        to: t_ptr_u32,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: t_ptr_u32,
                        to: t_ptr_unit,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    // 3. Consumer trampoline (`fmt::Display::fmt`): `*const () -> *const u32 -> &u32 -> Call`.
    let f_consume = Func {
        item: mk_item(603),
        sig: Signature {
            arguments: vec![t_ptr_unit],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_unit), vdef(t_ptr_u32), vdef(t_ref_u32)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_unit,
                        to: t_ptr_u32,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(1)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(604),
                            link_name: fmt_sym,
                        },
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    let all = [
        (&f_produce, &interns),
        (&f_ref_erase, &interns),
        (&f_consume, &interns),
    ];
    let facts = compute_erased_cast_facts(&all, true);
    assert!(
        facts.erased_cast_targets.contains(&t_u32),
        "erased_cast_targets must record u32"
    );
    assert!(
        facts.non_arith_zst_erasers.contains(&t_unit),
        "non-arithmetic () eraser must be proven safe: {facts:?}"
    );

    // `allow_non_arith_zst == false` must fail closed to an empty `non_arith_zst_erasers` set.
    let disabled = compute_erased_cast_facts(&all, false);
    assert!(disabled.erased_cast_targets.contains(&t_u32));
    assert!(disabled.non_arith_zst_erasers.is_empty());

    // Lower `f_produce` with `facts` attached: skips `pod_elem_view`, keeps `__rt.erase`.
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&f_produce, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("zst_erase_test"), None);
    let _plans_19 = crate::lower::WholeProgramPlans {
        erased_cast_info: (Some(&facts)).map_or(
            crate::lower::js::ErasedCastInfo::Conservative,
            crate::lower::js::ErasedCastInfo::Facts,
        ),
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &f_produce,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_19,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    assert_eq!(
        cx.field_raw_view_mode(ValueId(1)),
        FieldRawViewMode::SingleElementOnly {
            elide_field_ptr: false,
        }
    );
    let rv = cx
        .raw_view_for(
            Some(ValueId(1)),
            &Root::Value(ValueId(0)),
            &field_path,
            false,
        )
        .expect("raw_view_for");
    let rv_js = jsast::expr_to_string(&rv);
    assert!(
        !rv_js.contains("pod_elem_view") && rv_js.contains("$o: \"a\""),
        "field RawView erased through proven non-arith ZST must skip pod_elem_view: {rv_js}"
    );
    let erased = cx
        .cast_pointer(t_u32, t_unit, rv)
        .expect("cast_pointer erase");
    let erased_js = jsast::expr_to_string(&erased);
    assert!(
        erased_js.contains("__rt.erase("),
        "__rt.erase must stay intact when pod_elem_view is elided: {erased_js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies disqualification on ZST arithmetic, ref_to_arith_raw taint, ptr Eq, and Z2->Z1 edges"
)]
fn compute_erased_cast_facts_disqualifies_arith_zst_and_ref_to_arith_raw() {
    use crate::lower::js::ptr::cast_aggregate::{compute_erased_cast_facts, FieldRawViewMode};
    use crate::lower::js::JsCx;
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, ConstTree, ItemId, Signature};
    use mires_object::jir::types::PointerForm;

    let mut interns = Interns::new();
    let f_a = interns.intern_str("a");
    let f_b = interns.intern_str("b");
    let s_pair = interns.intern_str("Pair");
    let s_zst2 = interns.intern_str("MarkerZst");
    let fmt_sym = interns.intern_str("display_u32");

    let t_u32 = TypeId(1);
    let t_pair = TypeId(2);
    let t_unit = TypeId(3);
    let t_zst2 = TypeId(4);
    let t_ref_u32 = TypeId(5);
    let t_ref_pair = TypeId(6);
    let t_ptr_u32 = TypeId(7);
    let t_ptr_unit = TypeId(8);
    let t_ptr_zst2 = TypeId(9);
    let t_bool = TypeId(10);

    interns.intern_type(make_usize_desc(t_u32.0));
    interns.intern_type(make_struct_desc(
        t_pair.0,
        8,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_b),
                ty: t_u32,
                offset: 4,
            },
        ],
        s_pair,
    ));
    interns.intern_type(mk_scalar_type_desc(
        t_unit.0,
        TypeKind::Tuple(Vec::new()),
        0,
    ));
    interns.intern_type(TypeDescriptor {
        id: t_zst2,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 700,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_zst2,
                fields: mires_object::index_vec::IndexVec::new(),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::zst(),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_zst2,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    for (id, pt, form) in [
        (t_ref_u32, t_u32, PointerForm::Slot),
        (t_ref_pair, t_pair, PointerForm::Thin),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: pt,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(form),
                is_freeze: false,
            },
        });
    }
    for (id, pt) in [
        (t_ptr_u32, t_u32),
        (t_ptr_unit, t_unit),
        (t_ptr_zst2, t_zst2),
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
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
                is_freeze: false,
            },
        });
    }
    interns.intern_type(mk_scalar_type_desc(t_bool.0, TypeKind::Bool, 1));

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let field_path = vec![
        Proj::Deref,
        Proj::Field {
            field: 0,
            ty: t_u32,
        },
    ];
    let mk_item = |h| ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: h,
        },
        instantiation: 1,
    };

    let f_produce = Func {
        item: mk_item(701),
        sig: Signature {
            arguments: vec![t_ref_pair],
            result: t_ptr_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ref_pair), vdef(t_ptr_u32), vdef(t_ptr_unit)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: field_path.clone(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: t_ptr_u32,
                        to: t_ptr_unit,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    let f_consume = Func {
        item: mk_item(702),
        sig: Signature {
            arguments: vec![t_ptr_unit],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_unit), vdef(t_ptr_u32), vdef(t_ref_u32)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_unit,
                        to: t_ptr_u32,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(1)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(703),
                            link_name: fmt_sym,
                        },
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    // 1. Direct arithmetic (`BinaryOp::Offset`) on `*const ()` disqualifies `()`.
    let f_zst_arith = Func {
        item: mk_item(704),
        sig: Signature {
            arguments: vec![t_ptr_unit],
            result: t_ptr_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_unit), vdef(t_u32), vdef(t_ptr_unit)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(0),
                        r: ValueId(1),
                        ty: t_ptr_unit,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };
    let facts_arith = compute_erased_cast_facts(
        &[
            (&f_produce, &interns),
            (&f_consume, &interns),
            (&f_zst_arith, &interns),
        ],
        true,
    );
    assert!(
        !facts_arith.non_arith_zst_erasers.contains(&t_unit),
        "BinaryOp::Offset on *const () must disqualify (): {facts_arith:?}"
    );

    // 2. Safe reference `&u32` converted to arithmetic raw pointer (`ref_to_arith_raw_types`)
    //    disqualifies `()` because `f_consume` escapes `&u32`.
    let f_ref_arith = Func {
        item: mk_item(705),
        sig: Signature {
            arguments: vec![t_ref_u32],
            result: t_u32,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_u32),
            vdef(t_ptr_u32),
            vdef(t_u32),
            vdef(t_ptr_u32),
            vdef(t_u32),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(1),
                        r: ValueId(2),
                        ty: t_ptr_u32,
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };
    let facts_ref_arith = compute_erased_cast_facts(
        &[
            (&f_produce, &interns),
            (&f_consume, &interns),
            (&f_ref_arith, &interns),
        ],
        true,
    );
    assert!(
        !facts_ref_arith.non_arith_zst_erasers.contains(&t_unit),
        "ref_to_arith_raw_types taint on &u32 must disqualify (): {facts_ref_arith:?}"
    );

    // 3. Pointer `Eq` comparison on `*const ()` disqualifies `()`.
    let f_zst_eq = Func {
        item: mk_item(706),
        sig: Signature {
            arguments: vec![t_ptr_unit, t_ptr_unit],
            result: t_bool,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_unit), vdef(t_ptr_unit), vdef(t_bool)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![Op::value(
                ValueId(2),
                OriginId(0),
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: ValueId(0),
                    r: ValueId(1),
                    ty: t_ptr_unit,
                },
            )],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };
    let facts_eq = compute_erased_cast_facts(
        &[
            (&f_produce, &interns),
            (&f_consume, &interns),
            (&f_zst_eq, &interns),
        ],
        true,
    );
    assert!(
        !facts_eq.non_arith_zst_erasers.contains(&t_unit),
        "pointer Eq on *const () must disqualify (): {facts_eq:?}"
    );

    // 4. Cross-ZST cast `*const () -> *const MarkerZst` propagates `MarkerZst`'s disqualification
    //    backwards to `()`.
    let f_cross_zst = Func {
        item: mk_item(707),
        sig: Signature {
            arguments: vec![t_ptr_unit],
            result: t_ptr_zst2,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_unit), vdef(t_ptr_zst2)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: t_ptr_unit,
                    to: t_ptr_zst2,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    let f_zst2_eq = Func {
        item: mk_item(708),
        sig: Signature {
            arguments: vec![t_ptr_zst2, t_ptr_zst2],
            result: t_bool,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_zst2), vdef(t_ptr_zst2), vdef(t_bool)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![Op::value(
                ValueId(2),
                OriginId(0),
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: ValueId(0),
                    r: ValueId(1),
                    ty: t_ptr_zst2,
                },
            )],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };
    let facts_cross = compute_erased_cast_facts(
        &[
            (&f_produce, &interns),
            (&f_consume, &interns),
            (&f_cross_zst, &interns),
            (&f_zst2_eq, &interns),
        ],
        true,
    );
    assert!(
        !facts_cross.non_arith_zst_erasers.contains(&t_unit)
            && !facts_cross.non_arith_zst_erasers.contains(&t_zst2),
        "disqualification must propagate backwards along Z2 -> Z1 cast edges: {facts_cross:?}"
    );

    // 5. Lowering `f_produce` with disqualified facts MUST keep `__rt.pod_elem_view`.
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&f_produce, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("zst_disqual_test"), None);
    let _plans_20 = crate::lower::WholeProgramPlans {
        erased_cast_info: (Some(&facts_eq)).map_or(
            crate::lower::js::ErasedCastInfo::Conservative,
            crate::lower::js::ErasedCastInfo::Facts,
        ),
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &f_produce,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_20,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    assert_eq!(
        cx.field_raw_view_mode(ValueId(1)),
        FieldRawViewMode::General
    );
    let rv_js = jsast::expr_to_string(
        &cx.raw_view_for(
            Some(ValueId(1)),
            &Root::Value(ValueId(0)),
            &field_path,
            false,
        )
        .expect("raw_view_for"),
    );
    assert!(
        rv_js.contains("__rt.pod_elem_view("),
        "disqualified ZST eraser must keep __rt.pod_elem_view: {rv_js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end fixture testing field-scoped safe_erased_adt_fields with globally disqualified (), unrelated &u64 arithmetic, and 8 fail-closed negatives"
)]
fn compute_erased_cast_facts_safe_erased_adt_field_elides_pod_elem_view_despite_disqualified_unit_zst(
) {
    use crate::lower::js::ptr::cast_aggregate::{compute_erased_cast_facts, FieldRawViewMode};
    use crate::lower::js::JsCx;
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RBlockId, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, ConstTree, DirectItemRef, ItemId, Signature};
    use mires_object::jir::types::{
        EnumTagLayout, PointerForm, SigAbi, SigDescriptor, TransparentField, WireEnumRepr,
    };

    let mut interns = Interns::new();
    let f_line = interns.intern_str("line");
    let f_col = interns.intern_str("col");
    let f_ptr = interns.intern_str("pointer");
    let f_val = interns.intern_str("value");
    let f_cb = interns.intern_str("cb");
    let s_loc = interns.intern_str("Loc");
    let s_nonnull = interns.intern_str("NonNullUnit");
    let v_bound = interns.intern_str("Bound");
    let v_empty = interns.intern_str("Empty");
    let sym_fmt_safe = interns.intern_str("fmt_u64_safe");
    let sym_fmt_arith = interns.intern_str("fmt_u64_arith");

    let t_u64 = TypeId(1);
    let t_usize = TypeId(2);
    let t_bool = TypeId(3);
    let t_unit = TypeId(4);
    let t_loc = TypeId(5);
    let t_ref_u64 = TypeId(6);
    let t_ref_loc = TypeId(7);
    let t_ptr_u64 = TypeId(8);
    let t_ptr_unit = TypeId(9);
    let t_nonnull_unit = TypeId(10);
    let t_fn_ref = TypeId(11);
    let t_fn_erased = TypeId(12);
    let t_fndef_safe = TypeId(13);
    let t_fndef_arith = TypeId(14);
    let t_carrier = TypeId(15);
    let t_ref_carrier = TypeId(16);
    let t_ptr_carrier = TypeId(17);
    let t_ref_nonnull_unit = TypeId(18);
    let t_ref_fn_erased = TypeId(19);

    let mk_item = |h| ItemId {
        definition: DefinitionId {
            crate_id: 11,
            local_hash: h,
        },
        instantiation: 1,
    };
    let item_fmt_safe = mk_item(801);
    let item_fmt_arith = mk_item(802);

    interns.intern_type(mk_scalar_type_desc(
        t_u64.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
    ));
    interns.intern_type(make_usize_desc(t_usize.0));
    interns.intern_type(mk_scalar_type_desc(t_bool.0, TypeKind::Bool, 1));
    interns.intern_type(mk_scalar_type_desc(
        t_unit.0,
        TypeKind::Tuple(Vec::new()),
        0,
    ));
    interns.intern_type(make_struct_desc(
        t_loc.0,
        16,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_line),
                ty: t_u64,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_col),
                ty: t_u64,
                offset: 8,
            },
        ],
        s_loc,
    ));
    for (id, pt, form) in [
        (t_ref_u64, t_u64, PointerForm::Slot),
        (t_ref_loc, t_loc, PointerForm::Thin),
        (t_ref_carrier, t_carrier, PointerForm::Thin),
        (t_ref_nonnull_unit, t_nonnull_unit, PointerForm::Slot),
        (t_ref_fn_erased, t_fn_erased, PointerForm::Slot),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: pt,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(form),
                is_freeze: false,
            },
        });
    }
    for (id, pt) in [
        (t_ptr_u64, t_u64),
        (t_ptr_unit, t_unit),
        (t_ptr_carrier, t_carrier),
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
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
                is_freeze: false,
            },
        });
    }
    let nn_field = FieldDescriptor {
        key: FieldKey::Name(f_ptr),
        ty: t_ptr_unit,
        offset: 0,
    };
    interns.intern_type(TypeDescriptor {
        id: t_nonnull_unit,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 11,
                local_hash: 10,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_nonnull,
                fields: mires_object::index_vec::IndexVec::from(vec![nn_field]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: t_ptr_unit,
            }),
            peeled: t_ptr_unit,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });

    let sig_ref = interns.intern_sig(SigDescriptor {
        inputs: vec![t_ref_u64],
        output: t_u64,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let sig_erased = interns.intern_sig(SigDescriptor {
        inputs: vec![t_nonnull_unit],
        output: t_u64,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    interns.intern_type(mk_scalar_type_desc(
        t_fn_ref.0,
        TypeKind::FnPtr { sig: sig_ref },
        4,
    ));
    interns.intern_type(mk_scalar_type_desc(
        t_fn_erased.0,
        TypeKind::FnPtr { sig: sig_erased },
        4,
    ));
    interns.intern_type(TypeDescriptor {
        id: t_fndef_safe,
        name: None,
        kind: TypeKind::FnDef {
            def: item_fmt_safe.definition,
            sig: sig_ref,
            instance: Some(DirectItemRef {
                item: item_fmt_safe,
                link_name: sym_fmt_safe,
            }),
        },
        layout: LayoutFacts::zst(),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_fndef_safe,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_fndef_arith,
        name: None,
        kind: TypeKind::FnDef {
            def: item_fmt_arith.definition,
            sig: sig_ref,
            instance: Some(DirectItemRef {
                item: item_fmt_arith,
                link_name: sym_fmt_arith,
            }),
        },
        layout: LayoutFacts::zst(),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_fndef_arith,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let bound_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(f_val),
            ty: t_nonnull_unit,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_cb),
            ty: t_fn_erased,
            offset: 4,
        },
    ];
    interns.intern_type(TypeDescriptor {
        id: t_carrier,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 11,
                local_hash: 15,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_bound,
                        logical_discr: 0,
                        fields: mires_object::index_vec::IndexVec::from(bound_fields),
                    },
                    VariantDescriptor {
                        name: v_empty,
                        logical_discr: 1,
                        fields: mires_object::index_vec::IndexVec::new(),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_carrier,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            is_freeze: false,
        },
    });

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let field_path = vec![
        Proj::Deref,
        Proj::Field {
            field: 0,
            ty: t_u64,
        },
    ];

    // 1. Disqualifies `()` globally via `PointerExposeProvenance` (mirrors `Weak::is_dangling`).
    let f_dangling = Func {
        item: mk_item(810),
        sig: Signature {
            arguments: vec![t_ptr_unit],
            result: t_usize,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_unit), vdef(t_usize)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(0),
                    from: t_ptr_unit,
                    to: t_usize,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };

    // 2. Unrelated `&u64` raw pointer arithmetic elsewhere in the program (taints `u64` globally).
    let f_unrelated_u64_arith = Func {
        item: mk_item(811),
        sig: Signature {
            arguments: vec![t_ref_u64],
            result: t_u64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_u64),
            vdef(t_ptr_u64),
            vdef(t_usize),
            vdef(t_ptr_u64),
            vdef(t_u64),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(1),
                        r: ValueId(2),
                        ty: t_ptr_u64,
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };

    // 3. Safe formatter `fn(&u64) -> u64`: only derefs `*self`.
    let f_fmt_safe = Func {
        item: item_fmt_safe,
        sig: Signature {
            arguments: vec![t_ref_u64],
            result: t_u64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ref_u64), vdef(t_u64)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::Deref(ValueId(0)),
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };

    // 4. Producer: `&raw const (*loc).line -> *const () -> NonNullUnit`, paired with transmuted
    //    `f_fmt_safe` inside `ErasedCarrier::Bound`.
    let f_produce = Func {
        item: mk_item(812),
        sig: Signature {
            arguments: vec![t_ref_loc],
            result: t_carrier,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_loc),
            vdef(t_ptr_u64),
            vdef(t_ptr_unit),
            vdef(t_nonnull_unit),
            vdef(t_fndef_safe),
            vdef(t_fn_ref),
            vdef(t_fn_erased),
            vdef(t_carrier),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: field_path.clone(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: t_ptr_u64,
                        to: t_ptr_unit,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: t_nonnull_unit,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(2)],
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Const(ConstTree::Unit)),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(4),
                        from: t_fndef_safe,
                        to: t_fn_ref,
                    },
                ),
                Op::value(
                    ValueId(6),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(5),
                        from: t_fn_ref,
                        to: t_fn_erased,
                    },
                ),
                Op::value(
                    ValueId(7),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: t_carrier,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3), ValueId(6)],
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(7))),
        }]),
    };

    // 5. Dispatcher: reads `value` and `cb` from `&ErasedCarrier` (via two distinct `Deref`s of
    //    the immutable reference) and invokes `(cb)(value)`.
    let f_dispatch = Func {
        item: mk_item(813),
        sig: Signature {
            arguments: vec![t_ref_carrier],
            result: t_u64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_carrier),
            vdef(t_carrier),
            vdef(t_nonnull_unit),
            vdef(t_carrier),
            vdef(t_fn_erased),
            vdef(t_u64),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(ValueId(1), OriginId(0), OpKind::Deref(ValueId(0))),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(1),
                        variant: Some(0),
                        field: 0,
                    },
                ),
                Op::value(ValueId(3), OriginId(0), OpKind::Deref(ValueId(0))),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(3),
                        variant: Some(0),
                        field: 1,
                    },
                ),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::Call {
                        callee: RCallee::Indirect {
                            function: ValueId(4),
                            signature: t_fn_erased,
                        },
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(5))),
        }]),
    };

    // 5b. Mirrors `Arguments::as_str` (`transmute(*const Carrier -> usize)`) + `ptr::addr`
    //     (`cast::<()>() -> transmute::<usize>()`) — must NOT falsely disqualify `ErasedCarrier`.
    let f_carrier_addr = Func {
        item: mk_item(814),
        sig: Signature {
            arguments: vec![t_ptr_carrier],
            result: t_usize,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ptr_carrier),
            vdef(t_usize),
            vdef(t_ptr_unit),
            vdef(t_usize),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: t_ptr_carrier,
                        to: t_usize,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_carrier,
                        to: t_ptr_unit,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(2),
                        from: t_ptr_unit,
                        to: t_usize,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(3))),
        }]),
    };

    // 5c. Mirrors `args.add(i).as_ref()` (`BorrowView(raw_ptr, [Deref], false)`) followed by
    //     immutable field borrows + `Deref` + indirect call.
    let f_dispatch_raw = Func {
        item: mk_item(815),
        sig: Signature {
            arguments: vec![t_ptr_carrier],
            result: t_u64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ptr_carrier),
            vdef(t_ref_carrier),
            vdef(t_ref_nonnull_unit),
            vdef(t_nonnull_unit),
            vdef(t_ref_fn_erased),
            vdef(t_fn_erased),
            vdef(t_u64),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(1)),
                        path: vec![
                            Proj::Deref,
                            Proj::Downcast { variant: 0 },
                            Proj::Field {
                                field: 0,
                                ty: t_nonnull_unit,
                            },
                        ],
                        mutable: false,
                    },
                ),
                Op::value(ValueId(3), OriginId(0), OpKind::Deref(ValueId(2))),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(1)),
                        path: vec![
                            Proj::Deref,
                            Proj::Downcast { variant: 0 },
                            Proj::Field {
                                field: 1,
                                ty: t_fn_erased,
                            },
                        ],
                        mutable: false,
                    },
                ),
                Op::value(ValueId(5), OriginId(0), OpKind::Deref(ValueId(4))),
                Op::value(
                    ValueId(6),
                    OriginId(0),
                    OpKind::Call {
                        callee: RCallee::Indirect {
                            function: ValueId(5),
                            signature: t_fn_erased,
                        },
                        args: vec![ValueId(3)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(6))),
        }]),
    };

    let base_program = [
        (&f_dangling, &interns),
        (&f_unrelated_u64_arith, &interns),
        (&f_fmt_safe, &interns),
        (&f_produce, &interns),
        (&f_dispatch, &interns),
        (&f_carrier_addr, &interns),
        (&f_dispatch_raw, &interns),
    ];
    let facts = compute_erased_cast_facts(&base_program, true);
    assert!(
        !facts.non_arith_zst_erasers.contains(&t_unit),
        "() MUST remain globally disqualified due to PointerExposeProvenance: {facts:?}"
    );
    assert!(
        facts.safe_erased_adt_fields.contains(&(t_carrier, 0, 0)),
        "ErasedCarrier::Bound.value MUST be proven safe despite disqualified () and unrelated &u64 arithmetic: {facts:?}"
    );
    // Exercise the parallel chunked `crate::par::map` path (> 32 functions) and verify exact
    // determinism against the small sequential program.
    let padding_funcs: Vec<Func> = (0u64..40)
        .map(|k| Func {
            item: mk_item(900 + k),
            sig: Signature {
                arguments: vec![t_usize, t_usize],
                result: t_usize,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![vdef(t_usize), vdef(t_usize), vdef(t_usize)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: ValueId(0),
                        r: ValueId(1),
                        ty: t_usize,
                    },
                )],
                term: RTerm::Return(Some(ValueId(2))),
            }]),
        })
        .collect();
    let mut big_program: Vec<(&Func, &Interns)> = base_program.to_vec();
    for f in &padding_funcs {
        big_program.push((f, &interns));
    }
    assert_eq!(
        compute_erased_cast_facts(&big_program, true),
        facts,
        "chunked parallel compute_erased_cast_facts must match sequential result bit-for-bit"
    );
    let disabled = compute_erased_cast_facts(&base_program, false);
    assert!(
        disabled.safe_erased_adt_fields.is_empty(),
        "allow_non_arith_zst == false must fail closed"
    );

    // Lower `f_produce`: `pod_elem_view` is elided, `__rt.erase(` is preserved.
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let plan = crate::lower::fuse::plan_raw(&f_produce, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("safe_adt_field_ok"), None);
    let _plans_21 = crate::lower::WholeProgramPlans {
        erased_cast_info: (Some(&facts)).map_or(
            crate::lower::js::ErasedCastInfo::Conservative,
            crate::lower::js::ErasedCastInfo::Facts,
        ),
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &f_produce,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_21,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    assert_eq!(
        cx.field_raw_view_mode(ValueId(1)),
        FieldRawViewMode::SingleElementOnly {
            elide_field_ptr: false,
        }
    );
    let rv = cx
        .raw_view_for(
            Some(ValueId(1)),
            &Root::Value(ValueId(0)),
            &field_path,
            false,
        )
        .expect("raw_view_for");
    let rv_js = jsast::expr_to_string(&rv);
    assert!(
        !rv_js.contains("pod_elem_view") && rv_js.contains("$o: \"line\""),
        "safe erased ADT field must elide pod_elem_view: {rv_js}"
    );
    let erased_js = jsast::expr_to_string(
        &cx.cast_pointer(t_u64, t_unit, rv)
            .expect("cast_pointer erase"),
    );
    assert!(
        erased_js.contains("__rt.erase("),
        "__rt.erase must remain intact: {erased_js}"
    );

    // Helper verifying that adding an adversarial function disqualifies `(t_carrier, 0, 0)`.
    let assert_disqualified = |extra: &[(&Func, &Interns)], label: &str| {
        let mut prog = base_program.to_vec();
        prog.extend_from_slice(extra);
        let bad = compute_erased_cast_facts(&prog, true);
        assert!(
            !bad.safe_erased_adt_fields.contains(&(t_carrier, 0, 0)),
            "{label}: expected (ErasedCarrier, 0, 0) to be disqualified: {bad:?}"
        );
        let _plans_22 = crate::lower::WholeProgramPlans {
            erased_cast_info: (Some(&bad)).map_or(
                crate::lower::js::ErasedCastInfo::Conservative,
                crate::lower::js::ErasedCastInfo::Facts,
            ),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx_bad = JsCx::for_test(
            &f_produce,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_22,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert_eq!(
            cx_bad.field_raw_view_mode(ValueId(1)),
            FieldRawViewMode::General,
            "{label}: disqualified field must stay General"
        );
    };

    // Neg 1: Reading `value` and comparing with `BinaryOp::Eq`.
    let f_neg_eq = Func {
        item: mk_item(820),
        sig: Signature {
            arguments: vec![t_carrier, t_ptr_unit],
            result: t_bool,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_carrier),
            vdef(t_ptr_unit),
            vdef(t_nonnull_unit),
            vdef(t_ptr_unit),
            vdef(t_bool),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: Some(0),
                        field: 0,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(2),
                        variant: None,
                        field: 0,
                    },
                ),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(3),
                        r: ValueId(1),
                        ty: t_ptr_unit,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };
    assert_disqualified(&[(&f_neg_eq, &interns)], "neg_eq");

    // Neg 2: Reading `value` and escaping via `Return`.
    let f_neg_escape = Func {
        item: mk_item(821),
        sig: Signature {
            arguments: vec![t_carrier],
            result: t_nonnull_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_carrier), vdef(t_nonnull_unit)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::Field {
                    base: ValueId(0),
                    variant: Some(0),
                    field: 0,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    assert_disqualified(&[(&f_neg_escape, &interns)], "neg_escape");

    // Neg 3: Calling `b.cb(a.value)` with mismatched carrier instances.
    let f_neg_mismatch = Func {
        item: mk_item(822),
        sig: Signature {
            arguments: vec![t_carrier, t_carrier],
            result: t_u64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_carrier),
            vdef(t_carrier),
            vdef(t_nonnull_unit),
            vdef(t_fn_erased),
            vdef(t_u64),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: Some(0),
                        field: 0,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Field {
                        base: ValueId(1),
                        variant: Some(0),
                        field: 1,
                    },
                ),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::Call {
                        callee: RCallee::Indirect {
                            function: ValueId(3),
                            signature: t_fn_erased,
                        },
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };
    assert_disqualified(&[(&f_neg_mismatch, &interns)], "neg_mismatch");

    // Neg 4: Paired with an arithmetic formatter `f_fmt_arith` (does `Offset` on its `&u64` param).
    let f_fmt_arith = Func {
        item: item_fmt_arith,
        sig: Signature {
            arguments: vec![t_ref_u64],
            result: t_u64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_u64),
            vdef(t_ptr_u64),
            vdef(t_usize),
            vdef(t_ptr_u64),
            vdef(t_u64),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(1),
                        r: ValueId(2),
                        ty: t_ptr_u64,
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };
    let f_pair_arith = Func {
        item: mk_item(823),
        sig: Signature {
            arguments: vec![t_nonnull_unit],
            result: t_carrier,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_nonnull_unit),
            vdef(t_fndef_arith),
            vdef(t_fn_ref),
            vdef(t_fn_erased),
            vdef(t_carrier),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(ValueId(1), OriginId(0), OpKind::Const(ConstTree::Unit)),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(1),
                        from: t_fndef_arith,
                        to: t_fn_ref,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(2),
                        from: t_fn_ref,
                        to: t_fn_erased,
                    },
                ),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: t_carrier,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(0), ValueId(3)],
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };
    {
        // Per-callee safety isolates `f_fmt_safe` from `f_fmt_arith`: whole-field
        // `safe_erased_adt_fields` stays empty (fail-closed for dynamic fn ptrs), `f_fmt_arith`
        // is excluded from `safe_erased_adt_callees`, while `f_fmt_safe` remains safe.
        let mut prog = base_program.to_vec();
        prog.extend_from_slice(&[(&f_fmt_arith, &interns), (&f_pair_arith, &interns)]);
        let bad = compute_erased_cast_facts(&prog, true);
        assert!(
            !bad.safe_erased_adt_fields.contains(&(t_carrier, 0, 0)),
            "neg_arith_formatter: whole-field must be disqualified: {bad:?}"
        );
        assert!(
            !bad.safe_erased_adt_callees
                .contains(&((t_carrier, 0, 0), item_fmt_arith)),
            "neg_arith_formatter: arithmetic formatter must be disqualified: {bad:?}"
        );
        assert!(
            bad.safe_erased_adt_callees
                .contains(&((t_carrier, 0, 0), item_fmt_safe)),
            "neg_arith_formatter: safe concrete sibling formatter stays isolated: {bad:?}"
        );
        let _plans_23 = crate::lower::WholeProgramPlans {
            erased_cast_info: (Some(&bad)).map_or(
                crate::lower::js::ErasedCastInfo::Conservative,
                crate::lower::js::ErasedCastInfo::Facts,
            ),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx_safe = JsCx::for_test(
            &f_produce,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_23,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert_eq!(
            cx_safe.field_raw_view_mode(ValueId(1)),
            FieldRawViewMode::SingleElementOnly {
                elide_field_ptr: false,
            },
            "neg_arith_formatter: safe concrete producer still elides pod_elem_view"
        );
        // A producer pairing a field raw-view with `f_fmt_arith` must stay `General`.
        let mut f_produce_arith = f_produce.clone();
        f_produce_arith.item = mk_item(827);
        f_produce_arith.values[ValueId(4)].ty = t_fndef_arith;
        if let OpKind::Cast { from, .. } =
            &mut f_produce_arith.blocks[RBlockId(0)].plain_ops[4].kind
        {
            *from = t_fndef_arith;
        }
        let plan_arith =
            crate::lower::fuse::plan_raw(&f_produce_arith, None, &interns.types, &interns, &opts);
        let _plans_24 = crate::lower::WholeProgramPlans {
            erased_cast_info: (Some(&bad)).map_or(
                crate::lower::js::ErasedCastInfo::Conservative,
                crate::lower::js::ErasedCastInfo::Facts,
            ),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx_arith = JsCx::for_test(
            &f_produce_arith,
            &plan_arith,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_24,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        assert_eq!(
            cx_arith.field_raw_view_mode(ValueId(1)),
            FieldRawViewMode::General,
            "neg_arith_formatter: producer paired with arithmetic formatter must stay General"
        );
    }

    // Neg 5: Unknown dynamic `FnPtr` stored into `cb`.
    let f_neg_dyn_fn = Func {
        item: mk_item(824),
        sig: Signature {
            arguments: vec![t_nonnull_unit, t_fn_erased],
            result: t_carrier,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_nonnull_unit),
            vdef(t_fn_erased),
            vdef(t_carrier),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![Op::value(
                ValueId(2),
                OriginId(0),
                OpKind::Aggregate {
                    ty: t_carrier,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(0), ValueId(1)],
                },
            )],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };
    assert_disqualified(&[(&f_neg_dyn_fn, &interns)], "neg_dyn_fn");

    // Neg 6: Mutation via `SetField` on `cb`.
    let f_neg_set_field = Func {
        item: mk_item(825),
        sig: Signature {
            arguments: vec![t_carrier, t_fn_erased],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_carrier), vdef(t_fn_erased)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![Op::effect(
                OriginId(0),
                OpKind::SetField {
                    base: ValueId(0),
                    variant: Some(0),
                    field: 1,
                    v: ValueId(1),
                },
            )],
            term: RTerm::Return(None),
        }]),
    };
    assert_disqualified(&[(&f_neg_set_field, &interns)], "neg_set_field");

    // Neg 7: Raw pointer punning `*const ErasedCarrier -> *const u64` must disqualify.
    let f_neg_pun = Func {
        item: mk_item(826),
        sig: Signature {
            arguments: vec![t_ptr_carrier],
            result: t_ptr_u64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ptr_carrier), vdef(t_ptr_u64)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op::value(
                ValueId(1),
                OriginId(0),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: t_ptr_carrier,
                    to: t_ptr_u64,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    assert_disqualified(&[(&f_neg_pun, &interns)], "neg_ptr_pun");

    // Neg 8: Local escape at caller site (`*const ()` ALSO exposed via `PointerExposeProvenance`)
    // MUST stay `FieldRawViewMode::General` even when `(t_carrier, 0, 0)` IS in `safe_erased_adt_fields`.
    let mut f_produce_local_escape = f_produce;
    f_produce_local_escape.values.push(vdef(t_usize));
    f_produce_local_escape.blocks[RBlockId(0)]
        .plain_ops
        .push(Op::value(
            ValueId(8),
            OriginId(0),
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: ValueId(2),
                from: t_ptr_unit,
                to: t_usize,
            },
        ));
    let plan_esc = crate::lower::fuse::plan_raw(
        &f_produce_local_escape,
        None,
        &interns.types,
        &interns,
        &opts,
    );
    let _plans_25 = crate::lower::WholeProgramPlans {
        erased_cast_info: (Some(&facts)).map_or(
            crate::lower::js::ErasedCastInfo::Conservative,
            crate::lower::js::ErasedCastInfo::Facts,
        ),
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx_local_esc = JsCx::for_test(
        &f_produce_local_escape,
        &plan_esc,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_25,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    assert_eq!(
        cx_local_esc.field_raw_view_mode(ValueId(1)),
        FieldRawViewMode::General,
        "local escape of erased ZST pointer must stay General"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end positive and fail-closed tests for OddTagOnly aligned pointer PtrToInt lowering"
)]
fn ptr_to_int_odd_tag_only_eliminates_addr_for_even_aligned_and_fails_closed() {
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        BlockTarget, Carrier, Func, RBlock, RBlockId, RTerm, SwitchCase, ValueDef,
    };
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, ConstTree, FnBody, ItemId, Signature,
    };
    use mires_object::jir::types::{FieldDescriptor, FieldKey, IntFacts, PointerForm};

    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize};
    use crate::lower::{LowerInput, StrWireRepr};

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let i32_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let arg_ty = TypeId(4); // size=8, align=4 (like core::fmt::rt::Argument)
    let ptr_arg_ty = TypeId(5);
    let args_holder_ty = TypeId(6); // struct { args: *const Arg }
    let ref_holder_ty = TypeId(7);
    let u8_ty = TypeId(8);
    let ptr_u8_ty = TypeId(9); // stride=1, align=1 -> MUST reject
    let packed2_ty = TypeId(10); // size=2, align=1 -> MUST reject
    let ptr_packed2_ty = TypeId(11);

    let k_args = interns.intern_str("args");
    let n_arg = interns.intern_str("Arg");
    let n_holder = interns.intern_str("Arguments");
    let n_packed = interns.intern_str("Packed2");

    let mut u32_desc = make_usize_desc(u32_ty.0);
    u32_desc.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.intern_type(u32_desc);

    let mut i32_desc = make_usize_desc(i32_ty.0);
    i32_desc.kind = TypeKind::Integer {
        signed: true,
        width: IntWidth::W32,
    };
    i32_desc.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    interns.intern_type(i32_desc);

    interns.intern_type(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: bool_ty,
            byte_element: true,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: arg_ty,
        name: Some(n_arg),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 701,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: n_arg,
                fields: mires_object::index_vec::IndexVec::new(),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: arg_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ptr_arg_ty,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: arg_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: ptr_arg_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: args_holder_ty,
        name: Some(n_holder),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 702,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: n_holder,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(k_args),
                    ty: ptr_arg_ty,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: args_holder_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ref_holder_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: args_holder_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: ref_holder_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Thin),
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: u8_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: u8_ty,
            byte_element: true,
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ptr_u8_ty,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: ptr_u8_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: packed2_ty,
        name: Some(n_packed),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 703,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: n_packed,
                fields: mires_object::index_vec::IndexVec::new(),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(2, NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: packed2_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ptr_packed2_ty,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: packed2_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: ptr_packed2_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            is_freeze: false,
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
    let c_u32 = |v: u128| {
        OpKind::Const(ConstTree::Scalar {
            bits: v,
            width: mires_object::jir::types::IntWidth::W32,
        })
    };
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: 710,
        },
        instantiation: 1,
    };

    // Positive 1: mirrors `rust_begin_unwind` (`e = d.args as usize; if (e & 1) == 1 { return e >> 1 } else { return 0 }`)
    // where `d.args` is an inline `OpKind::Field` read of stride 8, align 4.
    let f_unwind = Func {
        item,
        sig: Signature {
            arguments: vec![args_holder_ty],
            result: u32_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(args_holder_ty), // v0: d
            vdef(ptr_arg_ty),     // v1: d.args (inline Field!)
            vdef(u32_ty),         // v2: e = v1 as usize
            vdef(u32_ty),         // v3: const 1
            vdef(u32_ty),         // v4: e & 1
            vdef(u32_ty),         // v5: const 1
            vdef(bool_ty),        // v6: (e & 1) == 1
            vdef(u32_ty),         // v7: const 0 (even arm)
            vdef(u32_ty),         // v8: const 1 (odd arm)
            vdef(u32_ty),         // v9: e >> 1 (odd arm)
        ]),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    mk_op(
                        Some(ValueId(1)),
                        OpKind::Field {
                            base: ValueId(0),
                            variant: None,
                            field: 0,
                        },
                    ),
                    mk_op(
                        Some(ValueId(2)),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(1),
                            from: ptr_arg_ty,
                            to: u32_ty,
                        },
                    ),
                    mk_op(Some(ValueId(3)), c_u32(1)),
                    mk_op(
                        Some(ValueId(4)),
                        OpKind::Binary {
                            op: BinaryOp::BitAnd,
                            l: ValueId(2),
                            r: ValueId(3),
                            ty: u32_ty,
                        },
                    ),
                    mk_op(Some(ValueId(5)), c_u32(1)),
                    mk_op(
                        Some(ValueId(6)),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(4),
                            r: ValueId(5),
                            ty: u32_ty,
                        },
                    ),
                ],
                term: RTerm::Switch {
                    scrut: ValueId(6),
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::new(1, BlockTarget::bare(RBlockId(2)))],
                    default: BlockTarget::bare(RBlockId(1)),
                },
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![mk_op(Some(ValueId(7)), c_u32(0))],
                term: RTerm::Return(Some(ValueId(7))),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    mk_op(Some(ValueId(8)), c_u32(1)),
                    mk_op(
                        Some(ValueId(9)),
                        OpKind::Binary {
                            op: BinaryOp::Shr,
                            l: ValueId(2),
                            r: ValueId(8),
                            ty: u32_ty,
                        },
                    ),
                ],
                term: RTerm::Return(Some(ValueId(9))),
            },
        ]),
    };

    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(mires_object::opts::Profile::ReleaseSize));
    let run_p2i = |f: &Func, bv: ByteViewPlan| {
        let plan = crate::lower::fuse::plan_raw(f, None, &interns.types, &interns, &opts);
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
        super::ptr_to_int::analyze_ptr_to_int(&super::ptr_to_int::PtrToIntInputs {
            func: f,
            plan: &plan,
            table: &interns.types,
            interns: &interns,
            defs: &defs,
            byte_views: &empty_bv,
            carried_pairs: &empty_cp,
            byte_views_plan: bv,
        })
    };

    let a_unwind = run_p2i(&f_unwind, ByteViewPlan::ProxyFreeElideScalar);
    assert!(
        matches!(
            a_unwind.roots.get(&ValueId(2)),
            Some(super::ptr_to_int::PtrToIntRootPlan::OddTagOnly { signed: false, .. })
        ),
        "stride=8 align=4 inline Field odd-tag PtrToInt must classify as OddTagOnly: {:?}",
        a_unwind.roots
    );

    // Lower `f_unwind` end-to-end and verify ZERO `__rt.addr` / `__rt.ptr_align_mask` + Node run.
    let plan_u = crate::lower::fuse::plan_raw(&f_unwind, None, &interns.types, &interns, &opts);
    let struct_u = crate::lower::structure::structure_raw(&f_unwind, &plan_u, &interns.types)
        .expect("structure");
    let body = Body::Function(FnBody {
        item: f_unwind.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: f_unwind.sig.clone(),
    });
    let js_name = JsName::new("decode_odd_tag".to_owned());
    let summary = ItemSummary::synthetic_available(js_name.clone(), None);
    let _plans_1 = crate::lower::WholeProgramPlans {
        items: host::EMPTY_ITEMS,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables: &unsize::EMPTY_VTABLES,
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        body: crate::item::BodyRef::Decoded(&body),
        table: &interns.types,
        interns: &interns,
        opts: &opts,
        summary: &summary,
        origins: None,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: StrWireRepr::default(),
        origin_object: None,
        plans: &_plans_1,
        ascii: None,
    };
    let lowered = crate::lower::js::function::lower_raw(
        &input,
        &f_unwind,
        &plan_u,
        struct_u.region,
        crate::lower::LoweringPhase::SizeProbe,
    )
    .expect("lower");
    let js = jsast::stmt_to_string(&lowered.decl);
    assert!(
        js.contains("typeof") && !js.contains("__rt.addr") && !js.contains("__rt.ptr_align_mask"),
        "OddTagOnly lowering must emit typeof guard with zero __rt.addr:\n{js}"
    );
    if let Ok(output) = std::process::Command::new("node")
        .arg("-e")
        .arg(format!(
            "{js}\n\
             if (decode_odd_tag({{ args: 35 }}) !== 17) throw new Error('odd35');\n\
             if (decode_odd_tag({{ args: 4 }}) !== 0) throw new Error('even4');\n\
             if (decode_odd_tag({{ args: {{ $b: [{{}}], $o: 0 }} }}) !== 0) throw new Error('live_ptr');\n\
             if (decode_odd_tag({{ args: null }}) !== 0) throw new Error('null');\n\
             if (decode_odd_tag({{ args: undefined }}) !== 0) throw new Error('undef');\n"
        ))
        .output()
    {
        assert!(
            output.status.success(),
            "Node verification failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    // Negative 1: `raw_byte_derefs == true` MUST NOT classify as `OddTagOnly`.
    let a_raw = run_p2i(&f_unwind, ByteViewPlan::RawByteDerefs);
    assert!(
        !matches!(
            a_raw.roots.get(&ValueId(2)),
            Some(super::ptr_to_int::PtrToIntRootPlan::OddTagOnly { .. })
        ),
        "raw_byte_derefs == true must disable OddTagOnly"
    );

    // Negative 2: non-parity use in `even_arm` MUST NOT classify as `OddTagOnly`.
    let mut f_even_use = f_unwind;
    f_even_use.blocks[RBlockId(1)].plain_ops = vec![mk_op(
        Some(ValueId(7)),
        OpKind::Binary {
            op: BinaryOp::Add,
            l: ValueId(2),
            r: ValueId(3),
            ty: u32_ty,
        },
    )];
    let a_even = run_p2i(&f_even_use, ByteViewPlan::ProxyFreeElideScalar);
    assert!(
        !matches!(
            a_even.roots.get(&ValueId(2)),
            Some(super::ptr_to_int::PtrToIntRootPlan::OddTagOnly { .. })
        ),
        "use of PtrToInt in even arm must disable OddTagOnly"
    );

    // Helper for raw-param negative tests (stride == 1 and align == 1).
    let mk_raw_param_fn = |ptr_ty: TypeId| Func {
        item,
        sig: Signature {
            arguments: vec![ptr_ty],
            result: u32_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(ptr_ty),
            vdef(u32_ty),
            vdef(u32_ty),
            vdef(u32_ty),
            vdef(u32_ty),
            vdef(u32_ty),
            vdef(u32_ty),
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
                            from: ptr_ty,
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

    // Negative 3: `stride == 1` (`*const u8`) MUST NOT classify as `OddTagOnly`.
    let f_u8 = mk_raw_param_fn(ptr_u8_ty);
    let a_u8 = run_p2i(&f_u8, ByteViewPlan::ProxyFreeElideScalar);
    assert!(
        !matches!(
            a_u8.roots.get(&ValueId(1)),
            Some(super::ptr_to_int::PtrToIntRootPlan::OddTagOnly { .. })
        ),
        "stride == 1 pointer must NOT classify as OddTagOnly"
    );

    // Negative 4: `size == 2, align == 1` (`*const Packed2`) MUST NOT classify as `OddTagOnly`.
    let f_packed = mk_raw_param_fn(ptr_packed2_ty);
    let a_packed = run_p2i(&f_packed, ByteViewPlan::ProxyFreeElideScalar);
    assert!(
        !matches!(
            a_packed.roots.get(&ValueId(1)),
            Some(super::ptr_to_int::PtrToIntRootPlan::OddTagOnly { .. })
        ),
        "align == 1 pointer (odd dangling/field offset hazard) must NOT classify as OddTagOnly"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end fixture verifying container->field casts, align_to ordering, zombie guards, and Node execution"
)]
fn container_to_nonzero_offset_field_cast_guards_dangling_and_preserves_align_to_and_zombies() {
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable, SourceFact};
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{IntFacts, PointerForm};

    let mut interns = Interns::new();
    let t_usize = TypeId(1);
    let t_u8 = TypeId(2);
    let t_u32 = TypeId(3);
    let t_i32 = TypeId(4);
    let t_str = TypeId(5);
    let t_ref_str = TypeId(6);
    let t_box_ref_str = TypeId(7);
    let t_rc_inner = TypeId(8);
    let t_arc_inner = TypeId(9);
    let t_pair = TypeId(10);
    let t_triple = TypeId(11);
    let t_mixed = TypeId(12);

    interns.intern_type(make_usize_desc(t_usize.0));
    let mk_int = |id: TypeId, signed: bool, width: IntWidth, size: u64| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Integer { signed, width },
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: size == 1,
            shape: mires_object::jir::types::JsShape::Int(IntFacts { signed, width }),
            is_freeze: false,
        },
    };
    interns.intern_type(mk_int(t_u8, false, IntWidth::W8, 1));
    interns.intern_type(mk_int(t_u32, false, IntWidth::W32, 4));
    interns.intern_type(mk_int(t_i32, true, IntWidth::W32, 4));
    interns.intern_type(TypeDescriptor {
        id: t_str,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_str,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_str,
        name: None,
        kind: TypeKind::Reference {
            mutable: false,
            pointee: t_str,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_ref_str,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    // `Box<&str>` peels to a thin raw pointer (`*const &str`), 4 bytes, non-indirect.
    interns.intern_type(TypeDescriptor {
        id: t_box_ref_str,
        name: None,
        kind: TypeKind::RawPointer {
            mutable: false,
            pointee: t_ref_str,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: t_box_ref_str,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            is_freeze: false,
        },
    });

    let s_strong = interns.intern_str("strong");
    let s_weak = interns.intern_str("weak");
    let s_value = interns.intern_str("value");
    let s_data = interns.intern_str("data");
    let s_rc_inner = interns.intern_str("RcInner");
    let s_arc_inner = interns.intern_str("ArcInner");
    let s_a = interns.intern_str("a");
    let s_b = interns.intern_str("b");
    let s_c = interns.intern_str("c");
    let s_pair = interns.intern_str("Pair");
    let s_triple = interns.intern_str("Triple");
    let s_mixed = interns.intern_str("Mixed");

    interns.intern_type(make_struct_desc(
        t_rc_inner.0,
        12,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_strong),
                ty: t_usize,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_weak),
                ty: t_usize,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_value),
                ty: t_box_ref_str,
                offset: 8,
            },
        ],
        s_rc_inner,
    ));
    interns.intern_type(make_struct_desc(
        t_arc_inner.0,
        12,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_strong),
                ty: t_usize,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_weak),
                ty: t_usize,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_data),
                ty: t_box_ref_str,
                offset: 8,
            },
        ],
        s_arc_inner,
    ));
    interns.intern_type(make_struct_desc(
        t_pair.0,
        8,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_a),
                ty: t_i32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_b),
                ty: t_i32,
                offset: 4,
            },
        ],
        s_pair,
    ));
    interns.intern_type(make_struct_desc(
        t_triple.0,
        12,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_a),
                ty: t_i32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_b),
                ty: t_i32,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_c),
                ty: t_i32,
                offset: 8,
            },
        ],
        s_triple,
    ));
    interns.intern_type(make_struct_desc(
        t_mixed.0,
        8,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_a),
                ty: t_u8,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_b),
                ty: t_u32,
                offset: 4,
            },
        ],
        s_mixed,
    ));

    let slice_mod_file = interns.intern_str("library/core/src/slice/mod.rs");
    let slice_fact = interns.intern_source_fact(SourceFact {
        file: slice_mod_file,
        line: 100,
        col: 1,
    });
    let mut origins = OriginTable::empty(slice_mod_file);
    origins.origins.push(Origin {
        kind: OriginKind::Statement,
        source: Some(slice_fact),
        local_name: None,
        inline_stack: Vec::new(),
    });

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 999,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_usize],
            result: t_usize,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![ValueDef {
            ty: t_usize,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        }]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: Vec::new(),
            term: RTerm::Return(Some(ValueId(0))),
        }]),
    };
    let opts = crate::opts::Opts::default();
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("weak_raw_cast"), None);
    let mut cx = JsCx::new(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        Some(&origins),
    );

    // 1. Forward container -> non-zero-offset field casts (`Weak::as_ptr` dangling sentinel arm).
    let rc_fwd = jsast::expr_to_string(
        &cx.cast_pointer(t_rc_inner, t_box_ref_str, jsast::id("p"))
            .unwrap(),
    );
    let arc_fwd = jsast::expr_to_string(
        &cx.cast_pointer(t_arc_inner, t_box_ref_str, jsast::id("p"))
            .unwrap(),
    );
    let rc_rev = jsast::expr_to_string(
        &cx.cast_pointer(t_box_ref_str, t_rc_inner, jsast::id("p"))
            .unwrap(),
    );
    let arc_rev = jsast::expr_to_string(
        &cx.cast_pointer(t_box_ref_str, t_arc_inner, jsast::id("p"))
            .unwrap(),
    );
    assert_eq!(rc_fwd, "__rt.unproject_field(p, [])");
    assert_eq!(arc_fwd, "__rt.unproject_field(p, [])");
    assert_eq!(rc_rev, "__rt.unproject_field(p, [\"value\", 8, 4])");
    assert_eq!(arc_rev, "__rt.unproject_field(p, [\"data\", 8, 4])");
    assert!(
        cx.state.zombies.is_empty(),
        "RcInner/ArcInner <-> Box<&str> casts must not record zombies: {:?}",
        cx.state.zombies
    );

    // 2. Ordering control: inside `core/src/slice/mod.rs`, `Mixed { a: u8, b: u32 } -> u32`
    //    must still lower via `__rt.pod_stride_view` rather than `__rt.unproject_field`.
    cx.at(Some(OriginId(0)));
    let align_to_js =
        jsast::expr_to_string(&cx.cast_pointer(t_mixed, t_u32, jsast::id("p")).unwrap());
    assert!(
        align_to_js.contains("__rt.pod_stride_view("),
        "slice::align_to must keep pod_stride_view: {align_to_js}"
    );
    assert!(
        cx.state.zombies.is_empty(),
        "slice::align_to cast must not record zombies"
    );
    cx.at(None);

    // 3. Negative control: disjoint size-growing struct pun (`Pair -> Triple`) stays a zombie.
    let _ = cx.cast_pointer(t_pair, t_triple, jsast::id("p")).unwrap();
    assert_eq!(
        cx.state.zombies.len(),
        1,
        "Pair -> Triple must stay a compile-time zombie"
    );

    // 4. Node.js runtime verification against `runtime/shim.js`: dangling sentinels round-trip,
    //    live field-back pointers recover their container, and live container casts fail closed.
    let script = format!(
        "{shim}\n\
         const rcFwd = (p) => {rc_fwd};\n\
         const rcRev = (p) => {rc_rev};\n\
         // Weak::new() dangling sentinel (usize::MAX) round-trips cleanly.\n\
         const maxU32 = 4294967295;\n\
         if (rcFwd(maxU32) !== maxU32) throw new Error('max fwd');\n\
         if (rcRev(rcFwd(maxU32)) !== maxU32) throw new Error('max roundtrip');\n\
         if (rcFwd(0) !== 0) throw new Error('null fwd');\n\
         const d4 = rcFwd(4);\n\
         if (typeof d4 !== 'object' || __rt.addr(d4, 4) !== 4) throw new Error('dangling 4');\n\
         // Live Weak::into_raw -> Weak::from_raw path via field_ptr + scale + offset(-8) + unscale.\n\
         const inner = {{ strong: 1, weak: 2, value: {{ $b: ['hello'], $o: 0 }} }};\n\
         const parent = {{ $b: [inner], $o: 0 }};\n\
         const fp = __rt.field_ptr(parent, 'value', 0, 8);\n\
         const scaled = __rt.scale(fp, 4);\n\
         const backed = __rt.unscale(__rt.offset(scaled, -8), 4);\n\
         const recovered = rcRev(backed);\n\
         if (recovered !== parent) throw new Error('live roundtrip failed');\n\
         // Live non-dangling container cast directly to non-zero-offset field MUST fail closed.\n\
         let threw = false;\n\
         try {{\n\
           rcFwd(parent);\n\
         }} catch (e) {{\n\
           if (!__rt.is_abort(e)) throw new Error('expected abort error, got: ' + e);\n\
           threw = true;\n\
         }}\n\
         if (!threw) throw new Error('live container cast did not fail closed');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn ptr_form_unique_ssa_ident_cache_and_indirect_dest_invariants() {
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef, ValueId};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let t_u32 = TypeId(1);
    let t_unit = TypeId(2);
    let t_str = TypeId(3);
    let t_slice_u32 = TypeId(4);
    let t_ref_str = TypeId(5);
    let t_raw_mut_str = TypeId(6);
    let t_ref_slice = TypeId(7);
    let t_raw_u32 = TypeId(8);
    let t_raw_unit = TypeId(9);

    let mk = |id: TypeId, kind: TypeKind, size: u64, form: Option<PointerForm>| {
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).expect("align")),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                peeled: id,
                transparent: None,
                crosses_transparent_union: false,
                byte_element: false,
                shape: if let Some(__v) = int {
                    mires_object::jir::types::JsShape::Int(__v)
                } else if let Some(__v) = form {
                    mires_object::jir::types::JsShape::Pointer(__v)
                } else {
                    mires_object::jir::types::JsShape::Plain
                },
                is_freeze: false,
            },
        }
    };
    interns.types.insert(mk(
        t_u32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        None,
    ));
    interns
        .types
        .insert(mk(t_unit, TypeKind::Tuple(Vec::new()), 0, None));
    interns.types.insert(mk(t_str, TypeKind::Str, 0, None));
    interns
        .types
        .insert(mk(t_slice_u32, TypeKind::Slice(t_u32), 0, None));
    interns.types.insert(mk(
        t_ref_str,
        TypeKind::Reference {
            mutable: false,
            pointee: t_str,
        },
        8,
        Some(PointerForm::Str),
    ));
    interns.types.insert(mk(
        t_raw_mut_str,
        TypeKind::RawPointer {
            mutable: true,
            pointee: t_str,
        },
        8,
        Some(PointerForm::FatSlice),
    ));
    interns.types.insert(mk(
        t_ref_slice,
        TypeKind::Reference {
            mutable: false,
            pointee: t_slice_u32,
        },
        8,
        Some(PointerForm::FatSlice),
    ));
    interns.types.insert(mk(
        t_raw_u32,
        TypeKind::RawPointer {
            mutable: true,
            pointee: t_u32,
        },
        4,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk(
        t_raw_unit,
        TypeKind::RawPointer {
            mutable: false,
            pointee: t_unit,
        },
        4,
        Some(PointerForm::Thin),
    ));

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![t_raw_u32, t_raw_u32, t_raw_u32],
            result: t_unit,
            abi: AbiSignature {
                parameters: 3,
                ..Default::default()
            },
        },
        values: IndexVec::from(vec![
            ValueDef {
                ty: t_raw_u32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: t_raw_u32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: t_raw_u32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };
    let mut plan = crate::lower::plan::Plan::default();
    plan.names.insert(ValueId(0), "unique_p".to_owned());
    plan.names.insert(ValueId(1), "shared_p".to_owned());
    plan.names.insert(ValueId(2), "shared_p".to_owned());
    plan.copy_temps.push("copy_tmp".to_owned());
    let opts = crate::opts::Opts::default();
    let summary = ItemSummary::synthetic_available(JsName::new("ptr_form_test".to_owned()), None);
    let cx = JsCx::new(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        None,
    );

    // 1. PtrForm::of classifies slice, str, thin slot, ZST, and non-pointer types accurately.
    assert_eq!(
        super::PtrForm::of(&cx, t_ref_slice),
        super::PtrForm::FatSlice {
            elem_ty: Some(t_u32)
        }
    );
    assert!(super::PtrForm::of(&cx, t_ref_slice).is_fat());
    assert_eq!(super::PtrForm::of(&cx, t_ref_str), super::PtrForm::ThinStr);
    assert!(!super::PtrForm::of(&cx, t_ref_str).is_fat());
    assert_eq!(
        super::PtrForm::of(&cx, t_raw_mut_str),
        super::PtrForm::FatSlice { elem_ty: None }
    );
    assert_eq!(
        super::PtrForm::of(&cx, t_raw_u32),
        super::PtrForm::Slot { pointee: t_u32 }
    );
    assert_eq!(
        super::PtrForm::of(&cx, t_raw_unit),
        super::PtrForm::Zst { pointee: t_unit }
    );
    assert_eq!(super::PtrForm::of(&cx, t_u32), super::PtrForm::Opaque);

    // 2. O(1) lazy unique_ssa_ident_value cache rejects coalesced names & copy temps.
    assert_eq!(cx.unique_ssa_ident_value("unique_p"), Some(ValueId(0)));
    assert_eq!(cx.unique_ssa_ident_value("shared_p"), None);
    assert_eq!(cx.unique_ssa_ident_value("copy_tmp"), None);
    assert_eq!(cx.unique_ssa_ident_value("missing"), None);

    // 3. IndirectDest::from_slot_target preserves Slot vs Field vs InPlace distinctions.
    assert_eq!(
        super::IndirectDest::from_slot_target(jsast::AssignTarget::index(
            jsast::id("b"),
            jsast::num(0)
        )),
        super::IndirectDest::slot_index(jsast::id("b"), jsast::num(0))
    );
    assert_eq!(
        super::IndirectDest::from_slot_target(jsast::AssignTarget::member(jsast::id("h"), "f")),
        super::IndirectDest::slot_field(jsast::id("h"), "f")
    );
    assert_eq!(
        super::IndirectDest::from_slot_target(jsast::AssignTarget::ident("x")),
        super::IndirectDest::in_place(jsast::id("x"))
    );
}

#[test]
fn build_fat_for_value_nested_dyn_dst_recovers_negative_offset_and_preserves_positive_slot() {
    use mires_jir_ssa::repr::{Carrier, Func, RBlock, RTerm, ValueDef};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature, TraitRefKey};
    use mires_object::jir::types::{AdtKind, NominalAbi, PinnedBoundary, StructMeta};

    use crate::item::JsName;
    use crate::jir::summary::ItemSummary;

    let mut interns = Interns::default();
    let s_inner = interns.intern_str("inner");
    let s_value = interns.intern_str("value");
    let s_refcell = interns.intern_str("RefCell");
    let s_rc_inner = interns.intern_str("RcInner");
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let principal = DefinitionId {
        crate_id: 2,
        local_hash: 500,
    };

    let t_unit = TypeId(1);
    let t_dyn = TypeId(2);
    let t_refcell = TypeId(3);
    let t_rc_inner = TypeId(4);
    let indirect_js = |id: TypeId| {
        let mut f = JsFacts::plain(id);
        f.is_indirect = true;
        f
    };

    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(t_unit),
    });
    interns.intern_type(TypeDescriptor {
        id: t_dyn,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(TraitRefKey::non_generic(principal)),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unsized_layout(0, nz4),
        js: JsFacts::plain(t_dyn),
    });
    let mut refcell_js = indirect_js(t_refcell);
    refcell_js.shape = mires_object::jir::types::JsShape::UnsizedTail(
        mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: t_dyn,
        },
    );
    interns.intern_type(TypeDescriptor {
        id: t_refcell,
        name: Some(s_refcell),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 501,
            },
            args: vec![t_dyn],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_refcell,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_inner),
                    ty: t_dyn,
                    offset: 4,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::unsized_layout(4, nz4),
        js: refcell_js,
    });
    let mut rc_inner_js = indirect_js(t_rc_inner);
    rc_inner_js.shape = mires_object::jir::types::JsShape::UnsizedTail(
        mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: t_refcell,
        },
    );
    interns.intern_type(TypeDescriptor {
        id: t_rc_inner,
        name: Some(s_rc_inner),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 502,
            },
            args: vec![t_refcell],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc_inner,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: t_refcell,
                    offset: 8,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::unsized_layout(8, nz4),
        js: rc_inner_js,
    });

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 503,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: Vec::new(),
            result: t_unit,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![ValueDef {
            ty: t_unit,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        }]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };
    let plan = crate::lower::plan::Plan::default();
    let opts = crate::opts::Opts::default();
    let summary = ItemSummary::synthetic_available(JsName::new("fat_nested_dyn".to_owned()), None);
    let mut cx = JsCx::new(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        None,
    );

    let refcell_expr = cx
        .build_fat_for_value(JsCx::fat_ptr_spec(
            t_refcell,
            false,
            jsast::id("d"),
            jsast::id("m"),
        ))
        .expect("RefCell<dyn Trait> fat pointer build");
    let rc_inner_expr = cx
        .build_fat_for_value(JsCx::fat_ptr_spec(
            t_rc_inner,
            false,
            jsast::id("d"),
            jsast::id("m"),
        ))
        .expect("RcInner<RefCell<dyn Trait>> fat pointer build");
    let refcell_js = jsast::expr_to_string(&refcell_expr);
    let rc_inner_js = jsast::expr_to_string(&rc_inner_expr);
    for (label, js) in [("RefCell", &refcell_js), ("RcInner", &rc_inner_js)] {
        assert!(
            js.contains("__rt.dyn_from_raw($d, $m)") && js.contains("$d.$o < 0"),
            "{label} must guard __rt.dyn_from_raw with $d.$o < 0:\n{js}"
        );
    }

    let script = format!(
        "{shim}\n\
         const buildRc = (d, m) => {rc_inner_js};\n\
         const buildCell = (d, m) => {refcell_js};\n\
         const cell4 = {{ borrow: 0, inner: {{ x: 1 }} }};\n\
         const rc4 = {{ strong: 1, weak: 1, value: cell4 }};\n\
         const slot4 = {{ $b: [rc4], $o: 0 }};\n\
         __rt._track_field(rc4, 'value', 8, 8, slot4);\n\
         const raw4 = __rt.tail_raw({{ $p: cell4, $m: [null, 4, 4] }});\n\
         const sub4 = __rt.offset(raw4.$p, -8, 1);\n\
         const rec4 = buildRc(sub4, raw4.$m);\n\
         if (rec4.$p !== slot4) throw new Error('align4 did not recover parentSlot');\n\
         const cell16 = {{ borrow: 0, inner: {{ x: 2 }} }};\n\
         const rc16 = {{ strong: 1, weak: 1, value: cell16 }};\n\
         const slot16 = {{ $b: [rc16], $o: 0 }};\n\
         __rt._track_field(rc16, 'value', 16, 16, slot16);\n\
         const raw16 = __rt.tail_raw({{ $p: cell16, $m: [null, 16, 16] }});\n\
         const sub16 = __rt.offset(raw16.$p, -16, 1);\n\
         const rec16 = buildRc(sub16, raw16.$m);\n\
         if (rec16.$p !== slot16) throw new Error('align16 did not recover parentSlot');\n\
         const posSlot = __rt.box(cell4);\n\
         const rebuiltPos = buildCell(posSlot, [null, 4, 4]);\n\
         if (rebuiltPos.$p !== posSlot) throw new Error('non-negative slot must not unwrap');\n\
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
