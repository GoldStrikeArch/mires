#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block ByteStr fixtures inline"
)]

use super::convert::{make_link_item, ConvCx, ConvTarget, Mode};
use super::*;

use mires_jsast::ptr;

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::types::{
    FieldDescriptor, FieldKey, PointerForm, RepresentationCandidate, TypeDescriptor, TypeId,
    TypeKind, TypeTable,
};
use crate::jsast::{self, Expr, Stmt};

fn rt(member: &str, args: Vec<Expr>) -> Expr {
    jsast::rt_call(member, args)
}

#[test]
fn a_literal_is_the_string_of_its_bytes() {
    assert_eq!(byte_string("aé😀"), "a\u{c3}\u{a9}\u{f0}\u{9f}\u{98}\u{80}");
}

fn make_desc(id: u128, kind: TypeKind, zst: bool) -> TypeDescriptor {
    use crate::jir::types::{JsFacts, LayoutFacts};
    let mut d = TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind,
        layout: if zst {
            LayoutFacts::zst()
        } else {
            LayoutFacts::sized(8, std::num::NonZeroU64::MIN)
        },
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
    };
    if zst {
        d.js.is_indirect = true;
    }
    d
}

#[test]
fn reaches_str_walks_adt_args_closures_and_coroutines_while_excluding_string() {
    use crate::jir::semantic::DefinitionId;
    let mut interns = Interns::new();
    let def = DefinitionId {
        crate_id: 1,
        local_hash: 1,
    };
    let str_id = TypeId(1);
    let ref_str_id = TypeId(2);
    let u8_id = TypeId(3);
    let phantom_str_id = TypeId(4);
    let string_raw_id = TypeId(5);
    let closure_id = TypeId(6);
    let coro_id = TypeId(7);
    let coro_closure_id = TypeId(8);
    let zst_arr_id = TypeId(9);

    let mut ref_str = make_desc(
        ref_str_id.0,
        TypeKind::Reference {
            pointee: str_id,
            mutable: false,
        },
        false,
    );
    ref_str.js.pointer_form = Some(PointerForm::Str);

    let mut phantom_str = make_desc(
        phantom_str_id.0,
        TypeKind::Adt {
            def,
            args: vec![ref_str_id],
            kind: rcgjs_object::jir::types::AdtKind::Struct {
                name: interns.intern_str("PhantomData"),
                fields: Vec::new(),
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
        },
        true,
    );
    phantom_str.js.fields = Vec::new();

    let string_adt = make_desc(
        string_raw_id.0,
        TypeKind::Adt {
            def,
            args: vec![u8_id],
            kind: rcgjs_object::jir::types::AdtKind::Struct {
                name: interns.intern_str("String"),
                fields: vec![FieldDescriptor {
                    key: FieldKey::Name(interns.intern_str("buf")),
                    ty: u8_id,
                    offset: 0,
                }],
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
        },
        false,
    );

    let closure_d = make_desc(
        closure_id.0,
        TypeKind::Closure {
            def,
            upvars: vec![ref_str_id],
            fn_pointer_shim: None,
        },
        false,
    );

    let coro_d = make_desc(
        coro_id.0,
        TypeKind::Coroutine(rcgjs_object::jir::types::CoroutineDesc {
            def,
            upvars: Vec::new(),
            saved_locals: rcgjs_object::index_vec::IndexVec::from(vec![
                rcgjs_object::jir::types::SavedLocal {
                    key: interns.intern_str("_s0"),
                    ty: ref_str_id,
                },
            ]),
            states: Vec::new(),
        }),
        false,
    );

    let coro_closure_d = make_desc(
        coro_closure_id.0,
        TypeKind::CoroutineClosure {
            def,
            upvars: vec![ref_str_id],
        },
        false,
    );

    let zst_arr_d = make_desc(
        zst_arr_id.0,
        TypeKind::Array {
            element: ref_str_id,
            length: 0,
        },
        true,
    );

    let table = TypeTable::from(vec![
        make_desc(str_id.0, TypeKind::Str, false),
        ref_str,
        make_desc(
            u8_id.0,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            false,
        ),
        phantom_str,
        string_adt,
        closure_d,
        coro_d,
        coro_closure_d,
        zst_arr_d,
    ]);

    assert!(reaches_str(&table, phantom_str_id));
    assert!(!reaches_str(&table, string_raw_id));
    assert!(reaches_str(&table, closure_id));
    assert!(reaches_str(&table, coro_id));
    assert!(reaches_str(&table, coro_closure_id));
    assert!(reaches_str(&table, zst_arr_id));

    // ZST array `[&str; 0]` short-circuits without `.map()`.
    let passed = host_convert(&table, &interns, zst_arr_id, jsast::id("z"), Crossing::Out)
        .expect("zst array must pass");
    assert_eq!(passed, jsast::id("z"));

    // Coroutine value in `js!` is refused.
    assert!(host_convert(&table, &interns, coro_id, jsast::id("g"), Crossing::Out).is_err());

    // Closure value emits a deduplicated helper function call (not inline Object.assign).
    let clo_call = host_convert(&table, &interns, closure_id, jsast::id("c"), Crossing::Out)
        .expect("closure converts");
    assert!(
        matches!(clo_call, Expr::Call(ref f, _) if matches!(&**f, Expr::Ident(n) if n.starts_with("$bstr$out$"))),
        "{clo_call:?}"
    );
}

#[test]
fn depth_cap_allows_64_and_refuses_65_and_refuses_raw_and_union() {
    use crate::jir::semantic::DefinitionId;
    let mut interns = Interns::new();
    let def = DefinitionId {
        crate_id: 2,
        local_hash: 1,
    };
    let str_id = TypeId(1);
    let ref_str_id = TypeId(2);
    let mut ref_str = make_desc(
        ref_str_id.0,
        TypeKind::Reference {
            pointee: str_id,
            mutable: false,
        },
        false,
    );
    ref_str.js.pointer_form = Some(PointerForm::Str);

    let mut descs = vec![make_desc(str_id.0, TypeKind::Str, false), ref_str];
    let mut cur = ref_str_id;
    let f_name = interns.intern_str("_0");
    let s_name = interns.intern_str("Wrap");
    for lvl in 1..=66u128 {
        let id = TypeId(100 + lvl);
        let d = make_desc(
            id.0,
            TypeKind::Adt {
                def,
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: s_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f_name),
                        ty: cur,
                        offset: 0,
                    }],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            false,
        );
        descs.push(d);
        cur = id;
    }
    let d63 = TypeId(163);
    let d64 = TypeId(164);
    let d65 = TypeId(165);
    let raw_pair = TypeId(200);
    let tup = TypeId(201);
    let uni = TypeId(202);
    let u32_id = TypeId(203);

    descs.push(make_desc(
        u32_id.0,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W32,
        },
        false,
    ));
    let mut tup_d = make_desc(tup.0, TypeKind::Tuple(vec![ref_str_id, u32_id]), false);
    tup_d.js.fields = vec![
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty: ref_str_id,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Index(1),
            ty: u32_id,
            offset: 4,
        },
    ];
    descs.push(tup_d);
    descs.push(make_desc(
        raw_pair.0,
        TypeKind::RawPointer {
            pointee: tup,
            mutable: false,
        },
        false,
    ));
    descs.push(make_desc(
        uni.0,
        TypeKind::Adt {
            def,
            args: Vec::new(),
            kind: rcgjs_object::jir::types::AdtKind::Union {
                name: interns.intern_str("U"),
                fields: vec![
                    FieldDescriptor {
                        key: FieldKey::Name(interns.intern_str("a")),
                        ty: ref_str_id,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(interns.intern_str("n")),
                        ty: u32_id,
                        offset: 0,
                    },
                ],
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
        },
        false,
    ));

    let table = TypeTable::from(descs);
    assert!(host_convert(&table, &interns, d63, jsast::id("v"), Crossing::Out).is_ok());
    assert!(host_convert(&table, &interns, d64, jsast::id("v"), Crossing::Out).is_ok());
    assert!(host_convert(&table, &interns, d65, jsast::id("v"), Crossing::Out).is_err());
    assert!(host_convert(&table, &interns, raw_pair, jsast::id("p"), Crossing::Out).is_err());
    assert!(host_convert(&table, &interns, uni, jsast::id("u"), Crossing::Out).is_err());
}

#[test]
fn slot_pointer_and_slice_pointer_emit_distinct_descriptors() {
    let interns = Interns::default();
    let str_id = TypeId(1);
    let ref_str_id = TypeId(2);
    let slot_ref_id = TypeId(3);
    let slice_id = TypeId(4);
    let ref_slice_id = TypeId(5);

    let mut ref_str = make_desc(
        ref_str_id.0,
        TypeKind::Reference {
            pointee: str_id,
            mutable: false,
        },
        false,
    );
    ref_str.js.pointer_form = Some(PointerForm::Str);

    let mut slot_ref = make_desc(
        slot_ref_id.0,
        TypeKind::Reference {
            pointee: ref_str_id,
            mutable: false,
        },
        false,
    );
    slot_ref.js.pointer_form = Some(PointerForm::Slot);

    let slice_desc = make_desc(slice_id.0, TypeKind::Slice(ref_str_id), false);

    let mut ref_slice = make_desc(
        ref_slice_id.0,
        TypeKind::Reference {
            pointee: slice_id,
            mutable: false,
        },
        false,
    );
    ref_slice.js.pointer_form = Some(PointerForm::FatSlice);

    let table = TypeTable::from(vec![
        make_desc(str_id.0, TypeKind::Str, false),
        ref_str,
        slot_ref,
        slice_desc,
        ref_slice,
    ]);

    let mut cx = ConvCx::new(&table, &interns, false, crate::lower::StrWireRepr::Bytes);
    let slot_stmt = cx
        .build_decl(
            &JsName::new("slot_fn".to_owned()),
            ConvTarget::Type(slot_ref_id, Mode::Val),
            Crossing::Out,
        )
        .expect("slot decl");
    let slot_js = make_link_item(JsName::new("slot_fn".to_owned()), slot_stmt).js;
    assert!(
        slot_js.contains("k: \"slot\"") || slot_js.contains("k:\"slot\""),
        "slot JS: {slot_js}"
    );
    assert!(!slot_js.contains("k: \"slice\"") && !slot_js.contains("k:\"slice\""));

    let slice_stmt = cx
        .build_decl(
            &JsName::new("slice_fn".to_owned()),
            ConvTarget::Type(ref_slice_id, Mode::Val),
            Crossing::Out,
        )
        .expect("slice decl");
    let slice_js = make_link_item(JsName::new("slice_fn".to_owned()), slice_stmt).js;
    assert!(
        slice_js.contains("k: \"slice\"") || slice_js.contains("k:\"slice\""),
        "slice JS: {slice_js}"
    );
    assert!(!slice_js.contains("k: \"slot\"") && !slice_js.contains("k:\"slot\""));
}

#[test]
fn mut_str_pointers_are_live_byte_slices_not_bstr() {
    let str_id = TypeId(1);
    let ref_str_id = TypeId(2);
    let mut_str_id = TypeId(3);
    let const_ptr_id = TypeId(4);
    let mut_ptr_id = TypeId(5);
    let tuple_mut_id = TypeId(6);

    let mut ref_str = make_desc(
        ref_str_id.0,
        TypeKind::Reference {
            pointee: str_id,
            mutable: false,
        },
        false,
    );
    ref_str.js.pointer_form = Some(PointerForm::Str);

    let mut mut_str = make_desc(
        mut_str_id.0,
        TypeKind::Reference {
            pointee: str_id,
            mutable: true,
        },
        false,
    );
    mut_str.js.pointer_form = Some(PointerForm::FatSlice);

    let mut const_ptr = make_desc(
        const_ptr_id.0,
        TypeKind::RawPointer {
            pointee: str_id,
            mutable: false,
        },
        false,
    );
    const_ptr.js.pointer_form = Some(PointerForm::FatSlice);

    let mut mut_ptr = make_desc(
        mut_ptr_id.0,
        TypeKind::RawPointer {
            pointee: str_id,
            mutable: true,
        },
        false,
    );
    mut_ptr.js.pointer_form = Some(PointerForm::FatSlice);

    let tuple_mut = make_desc(tuple_mut_id.0, TypeKind::Tuple(vec![mut_str_id]), false);
    let box_str_id = TypeId(7);
    let mut box_str = make_desc(
        box_str_id.0,
        TypeKind::Adt {
            def: crate::jir::DefinitionId {
                crate_id: 1,
                local_hash: 7,
            },
            args: vec![str_id],
            kind: rcgjs_object::jir::types::AdtKind::Struct {
                name: rcgjs_object::jir::StrId(0),
                fields: Vec::new(),
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
        },
        false,
    );
    box_str.adt_meta_mut().unwrap().candidate = RepresentationCandidate::Box;
    box_str.js.peeled = const_ptr_id;
    let tuple_box_id = TypeId(8);
    let tuple_box = make_desc(tuple_box_id.0, TypeKind::Tuple(vec![box_str_id]), false);

    let table = TypeTable::from(vec![
        make_desc(str_id.0, TypeKind::Str, false),
        ref_str,
        mut_str,
        const_ptr,
        mut_ptr,
        tuple_mut,
        box_str,
        tuple_box,
    ]);

    assert!(is_str_pointer(&table, ref_str_id));
    assert!(!is_str_pointer(&table, const_ptr_id));
    assert!(!is_str_pointer(&table, mut_str_id));
    assert!(!is_str_pointer(&table, mut_ptr_id));
    assert!(!is_str_pointer(&table, box_str_id));

    assert!(reaches_str(&table, ref_str_id));
    assert!(!reaches_str(&table, const_ptr_id));
    assert!(!reaches_str(&table, mut_str_id));
    assert!(!reaches_str(&table, mut_ptr_id));
    assert!(!reaches_str(&table, tuple_mut_id));
    assert!(!reaches_str(&table, box_str_id));
    assert!(!reaches_str(&table, tuple_box_id));
}

#[test]
fn folds_bstr_slice_roundtrip_and_elides_readonly_bstr_bytes() {
    // 1. `($t0 = __rt.sfp(__rt.bstr_bytes(s), b), __rt.bstr_of($t0.$b, $t0.$o, $t0.$l))` -> `__rt.bstr_slice(s, 0, b)`.
    let mut roundtrip = jsast::ret(Expr::Seq(vec![
        Expr::Assign(
            jsast::AssignTarget::ident("$t0"),
            Box::new(rt(
                "sfp",
                vec![rt("bstr_bytes", vec![jsast::id("s")]), jsast::id("b")],
            )),
        ),
        rt(
            "bstr_of",
            vec![
                ptr::slot_buf(jsast::id("$t0")),
                ptr::slot_off(jsast::id("$t0")),
                ptr::slot_len(jsast::id("$t0")),
            ],
        ),
    ]));
    rewrite(&mut roundtrip, &crate::opts::Opts::default());
    let printed = jsast::program_to_string(std::slice::from_ref(&roundtrip));
    assert!(printed.contains("__rt.bstr_slice(s, 0, b)"), "{printed}");
    assert!(!printed.contains("bstr_bytes"), "{printed}");
}

#[test]
fn fold_bstr_const_expr_folds_char_empty_const_array_and_u32_slice_offset() {
    let opts = crate::opts::Opts::default();

    // 1. `__rt.bstr_char(10)` -> `"\n"` and non-ASCII `__rt.bstr_char(0xE9)` -> UTF-8 byte string.
    let mut s_nl = jsast::ret(rt("bstr_char", vec![jsast::num(10.0)]));
    rewrite(&mut s_nl, &opts);
    assert_eq!(jsast::stmt_to_string(&s_nl).trim(), "return \"\\n\";");

    let mut s_non_ascii = jsast::ret(rt("bstr_char", vec![jsast::num(0xE9 as f64)]));
    rewrite(&mut s_non_ascii, &opts);
    assert!(
        !jsast::stmt_to_string(&s_non_ascii).contains("bstr_char"),
        "constant bstr_char(0xE9) should fold"
    );
    assert_eq!(s_non_ascii, jsast::ret(jsast::string(byte_string("é"))));

    // 2. `__rt.bstr_of(buf, off, 0)` -> `""` (pure), and impure `buf` NOT folded.
    let mut s_empty = jsast::ret(rt(
        "bstr_of",
        vec![jsast::id("buf"), jsast::id("off"), jsast::num(0.0)],
    ));
    rewrite(&mut s_empty, &opts);
    assert_eq!(jsast::stmt_to_string(&s_empty).trim(), "return \"\";");

    let mut s_impure = jsast::ret(rt(
        "bstr_of",
        vec![
            jsast::call(jsast::id("side_effect"), Vec::new()),
            jsast::num(0.0),
            jsast::num(0.0),
        ],
    ));
    rewrite(&mut s_impure, &opts);
    assert!(
        jsast::stmt_to_string(&s_impure).contains("bstr_of"),
        "impure bstr_of(_, _, 0) must NOT drop side effect"
    );

    // 3. `__rt.bstr_of([72, 105, 10], 0, 3)` -> `"Hi\n"`
    let mut s_arr = jsast::ret(rt(
        "bstr_of",
        vec![
            jsast::array(vec![jsast::num(72.0), jsast::num(105.0), jsast::num(10.0)]),
            jsast::num(0.0),
            jsast::num(3.0),
        ],
    ));
    rewrite(&mut s_arr, &opts);
    assert_eq!(jsast::stmt_to_string(&s_arr).trim(), "return \"Hi\\n\";");

    // 4. `bstr_bytes` slice roundtrip with wrapped `(g.$o + d) >>> 0` offset folds to `__rt.bstr_slice(s, d, d + n)`.
    let mut s_slice = jsast::ret(Expr::Seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident("$t1"),
            rt(
                "sfp",
                vec![
                    Expr::Seq(vec![
                        jsast::assign(
                            jsast::AssignTarget::ident("$t0"),
                            rt("bstr_bytes", vec![jsast::id("s")]),
                        ),
                        ptr::slot(
                            ptr::slot_buf(jsast::id("$t0")),
                            jsast::u32_wrap(jsast::binary(
                                jsast::BinOp::Add,
                                ptr::slot_off(jsast::id("$t0")),
                                jsast::id("d"),
                            )),
                        ),
                    ]),
                    jsast::id("n"),
                ],
            ),
        ),
        rt(
            "bstr_of",
            vec![
                ptr::slot_buf(jsast::id("$t1")),
                ptr::slot_off(jsast::id("$t1")),
                ptr::slot_len(jsast::id("$t1")),
            ],
        ),
    ]));
    rewrite(&mut s_slice, &opts);
    assert_eq!(
        jsast::stmt_to_string(&s_slice).trim(),
        "return __rt.bstr_slice(s, d, d + n);"
    );
}

#[test]
fn fat_str_rewrites_sfp_addr_diff_encode_utf8_and_vtable_remaps() {
    let mut ctx = FatStrOptCtx {
        fast_direct_bytes: true,
        ..FatStrOptCtx::default()
    };
    ctx.register_role("str_sw".to_owned(), FatStrFnRole::StrStartsWith);
    ctx.register_role("enc_utf8".to_owned(), FatStrFnRole::EncodeUtf8);
    ctx.vtable_remaps
        .insert("vt_orig".to_owned(), "vt_orig$fstr".to_owned());

    let mut decl = Stmt::FunctionDecl {
        name: "fat_fn".to_owned(),
        params: vec!["s".to_owned(), "an".to_owned(), "vt_shadow".to_owned()],
        body: vec![
            Stmt::Let(
                "k".to_owned(),
                Some(rt("bstr_bytes", vec![jsast::string("hi")])),
            ),
            // 1. 3-key positive-len `sfp` conditional fold (zero runtime call!)
            Stmt::Let(
                "sl".to_owned(),
                Some(rt(
                    "sfp",
                    vec![
                        jsast::cond(
                            jsast::binary(jsast::BinOp::StrictEq, jsast::id("an"), jsast::num(0)),
                            ptr::fat_slice(jsast::id("k"), jsast::num(0), jsast::num(11)),
                            ptr::slot(jsast::id("k"), jsast::id("an")),
                        ),
                        jsast::num(4),
                    ],
                )),
            ),
            // 2. Inline literal `addr_diff` fold
            Stmt::Let(
                "diff".to_owned(),
                Some(rt(
                    "addr_diff",
                    vec![
                        ptr::slot(ptr::slot_buf(jsast::id("s")), jsast::id("an")),
                        ptr::slot(ptr::slot_buf(jsast::id("s")), ptr::slot_off(jsast::id("s"))),
                    ],
                )),
            ),
            // 3. `encode_utf8('"', new Array(4).fill(0))` + `starts_with` fold
            Stmt::Let(
                "buf".to_owned(),
                Some(jsast::method_call(
                    jsast::new(jsast::id("Array"), vec![jsast::num(4)]),
                    "fill",
                    vec![jsast::num(0)],
                )),
            ),
            Stmt::Let(
                "needle".to_owned(),
                Some(jsast::call(
                    jsast::id("enc_utf8"),
                    vec![
                        jsast::num(34),
                        ptr::fat_slice(jsast::id("buf"), jsast::num(0), jsast::num(4)),
                    ],
                )),
            ),
            Stmt::Let(
                "sw".to_owned(),
                Some(jsast::call(
                    jsast::id("str_sw"),
                    vec![jsast::id("s"), jsast::id("needle")],
                )),
            ),
            // 4. Vtable remapping
            jsast::ret(jsast::array(vec![
                jsast::id("sl"),
                jsast::id("diff"),
                jsast::id("sw"),
                jsast::id("vt_orig"),
            ])),
        ],
    };

    rewrite_fat_str_decl(&mut decl, &ctx);
    let printed = jsast::stmt_to_string(&decl);
    assert!(
        printed.contains("{ $b: k, $o: an, $l: 4 }") && !printed.contains("__rt.sfp("),
        "positive-len conditional sfp must fold unconditionally: {printed}"
    );
    assert!(
        !printed.contains("new Array(4).fill(0)") && !printed.contains("enc_utf8("),
        "constant-char encode_utf8 + starts_with must eliminate scratch array: {printed}"
    );
    assert!(
        printed.contains("s.$l >= 1 && s.$b[s.$o] === 34"),
        "{printed}"
    );
    assert!(printed.contains("vt_orig$fstr"), "{printed}");
}

#[test]
fn fat_str_nstr_temp_fold_across_loc_bytes_str_and_plain_box_rewrite() {
    let mut ctx = FatStrOptCtx::default();
    ctx.register_role("as_str".to_owned(), FatStrFnRole::NstrAsStr);
    ctx.register_role("push_str".to_owned(), FatStrFnRole::NstrPushStr);

    let mut decl = Stmt::FunctionDecl {
        name: "append".to_owned(),
        params: vec!["dst".to_owned(), "src".to_owned(), "obj".to_owned()],
        body: vec![
            Stmt::Let(
                "tmp".to_owned(),
                Some(jsast::call(jsast::id("as_str"), vec![jsast::id("src")])),
            ),
            Stmt::Loc(jsast::Loc {
                file: "test.rs".into(),
                line: 1,
                col: 0,
            }),
            jsast::expr_stmt(jsast::call(
                jsast::id("push_str"),
                vec![jsast::id("dst"), jsast::id("tmp")],
            )),
            Stmt::Let("boxed".to_owned(), Some(rt("box", vec![jsast::id("obj")]))),
            jsast::ret(jsast::id("boxed")),
        ],
    };
    assert!(rewrite_fat_str_decl(&mut decl, &ctx));
    assert!(!rewrite_fat_str_decl(&mut decl, &ctx));
    assert!(rewrite_plain_boxes(&mut decl));
    assert!(!rewrite_plain_boxes(&mut decl));
    let mut untouched = Stmt::FunctionDecl {
        name: "noop".to_owned(),
        params: vec!["x".to_owned()],
        body: vec![jsast::ret(jsast::id("x"))],
    };
    let speed_opts = crate::opts::Opts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..Default::default()
    };
    assert!(!rewrite_with_ascii_statics(
        &mut untouched,
        &speed_opts,
        &std::collections::BTreeSet::new(),
    ));
    let printed = jsast::stmt_to_string(&decl);
    assert!(
        printed.contains("dst.s += src.s") && !printed.contains("as_str("),
        "nstr_as_str temp must fold into push_str across Stmt::Loc: {printed}"
    );
    assert!(
        printed.contains("{ $b: [obj], $o: 0 }") && !printed.contains("__rt.box("),
        "rewrite_plain_boxes must replace __rt.box(obj) with plain 1-slot object: {printed}"
    );
}

#[test]
fn typed_str_carriers_emit_canonical_conversions() {
    let host = HostStrExpr::from_host(jsast::id("h"));
    assert_eq!(
        jsast::stmt_to_string(&jsast::ret(host.encode_to_bytes().into_expr())).trim(),
        "return __rt.bstr_in(h);"
    );
    let host_fat = HostStrExpr::from_host(jsast::id("h"));
    assert_eq!(
        jsast::stmt_to_string(&jsast::ret(host_fat.encode_to_fat_slice().into_expr())).trim(),
        "return __rt.bstr_utf8_bytes(h);"
    );
    let bstr = ByteStrExpr::from_bytes(jsast::id("b"));
    assert_eq!(
        jsast::stmt_to_string(&jsast::ret(bstr.decode_to_host().into_expr())).trim(),
        "return __rt.bstr_out(b);"
    );
    let slice = FatStrSliceExpr::from_slice(jsast::id("s"));
    assert_eq!(
        jsast::stmt_to_string(&jsast::ret(slice.into_byte_str().into_expr())).trim(),
        "return s.$l === 0 ? \"\" : __rt.bstr_of(s.$b, s.$o, s.$l);"
    );
    let slice_host = FatStrSliceExpr::from_slice(jsast::id("s"));
    assert_eq!(
        jsast::stmt_to_string(&jsast::ret(slice_host.decode_to_host().into_expr())).trim(),
        "return __rt.fstr_out(s);"
    );
}
