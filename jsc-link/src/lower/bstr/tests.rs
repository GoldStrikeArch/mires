#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block ByteStr fixtures inline"
)]

use super::convert::{make_link_item, ConvCx, ConvTarget, Mode};
use super::opt::{
    elide_ascii_only_bstr_in, elide_ascii_only_bstr_in_with_statics, elide_known_ascii_bstr_out,
    elide_proven_bstr_sub, elide_readonly_bstr_bytes,
};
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

#[test]
fn the_rewrite_swaps_helpers_and_folds_lengths() {
    let mut stmt = jsast::ret(jsast::binary(
        jsast::BinOp::Add,
        rt(
            "str_len",
            vec![rt(
                "bytes_str",
                vec![jsast::id("b"), jsast::num(0), jsast::num(2)],
            )],
        ),
        rt("str_len", vec![rt("native_str_wf", vec![jsast::id("s")])]),
    ));
    rewrite(&mut stmt, &crate::opts::Opts::default());
    let printed = jsast::program_to_string(std::slice::from_ref(&stmt));
    assert!(
        printed.contains("__rt.bstr_of(b, 0, 2).length"),
        "{printed}"
    );
    assert!(printed.contains("s.length"), "{printed}");
    assert_eq!(leftover_helper(&printed), None, "{printed}");
}

#[test]
fn leftovers_are_found_by_whole_name() {
    assert_eq!(leftover_helper("__rt.str_bytes(s)"), Some("str_bytes"));
    assert_eq!(
        leftover_helper("__rt.str_bytes_mut(s)"),
        Some("str_bytes_mut")
    );
    assert_eq!(leftover_helper("__rt.bstr_bytes(s); __rt.str_lenx"), None);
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

    let mut cx = ConvCx::new(&table, &interns, false, super::StrHostMode::Bytes);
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
fn rewrites_str_case_helpers_and_catches_leftovers() {
    let mut stmt = jsast::ret(jsast::binary(
        jsast::BinOp::Add,
        rt("str_to_lowercase", vec![jsast::id("a")]),
        rt("str_to_uppercase", vec![jsast::id("b")]),
    ));
    rewrite(&mut stmt, &crate::opts::Opts::default());
    let printed = jsast::program_to_string(std::slice::from_ref(&stmt));
    assert!(printed.contains("__rt.bstr_to_lowercase(a)"), "{printed}");
    assert!(printed.contains("__rt.bstr_to_uppercase(b)"), "{printed}");
    assert_eq!(leftover_helper(&printed), None, "{printed}");
    assert_eq!(
        leftover_helper("__rt.str_to_lowercase(s)"),
        Some("str_to_lowercase")
    );
    assert_eq!(
        leftover_helper("__rt.str_to_uppercase(s)"),
        Some("str_to_uppercase")
    );
}

#[test]
fn folds_bstr_slice_roundtrip_and_elides_readonly_bstr_bytes() {
    // 1. `($t0 = __rt.sfp(__rt.bstr_bytes(s), b), __rt.bstr_of($t0.$b, $t0.$o, $t0.$l))` -> `__rt.bstr_slice(s, 0, b)`.
    let mut roundtrip = jsast::ret(Expr::Seq(vec![
        Expr::Assign(
            jsast::AssignTarget::ident("$t0"),
            Box::new(rt(
                "sfp",
                vec![rt("str_bytes", vec![jsast::id("s")]), jsast::id("b")],
            )),
        ),
        rt(
            "bytes_str",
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

    // 2. Read-only `let bv; bv = __rt.bstr_bytes(s); return bv.$b[bv.$o + i];` -> `bv = s; return bv.charCodeAt(i);`.
    let mut body = vec![
        Stmt::Let("bv".to_owned(), None),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("bv"),
            rt("bstr_bytes", vec![jsast::id("s")]),
        ),
        Stmt::Return(Some(Expr::Index(
            Box::new(ptr::slot_buf(jsast::id("bv"))),
            Box::new(Expr::Binary(
                jsast::BinOp::Add,
                Box::new(ptr::slot_off(jsast::id("bv"))),
                Box::new(jsast::id("i")),
            )),
        ))),
    ];
    elide_readonly_bstr_bytes(&mut body);
    let printed_ro = jsast::program_to_string(&body);
    assert!(printed_ro.contains("bv = s;"), "{printed_ro}");
    assert!(printed_ro.contains("bv.charCodeAt(i)"), "{printed_ro}");
    assert!(!printed_ro.contains("bstr_bytes"), "{printed_ro}");
}

fn run_speed_passes(stmt: &mut Stmt) {
    rewrite(stmt, &crate::opts::Opts::default());
    if let Stmt::FunctionDecl { body, .. } = stmt {
        elide_readonly_bstr_bytes(body);
        elide_ascii_only_bstr_in(body);
        let known_ascii = elide_known_ascii_bstr_out(body);
        elide_proven_bstr_sub(body, &known_ascii);
    }
}

#[test]
fn widened_elide_ascii_only_bstr_in_handles_methods_charcodeat_and_cond() {
    let with_speed = run_speed_passes;

    // Positive 1: ASCII startsWith / endsWith / includes / charCodeAt(0) / length === 0.
    let mut f_ok = Stmt::FunctionDecl {
        name: "f_ok".to_owned(),
        params: vec!["s".to_owned()],
        body: vec![
            Stmt::Let("a".to_owned(), Some(rt("bstr_in", vec![jsast::id("s")]))),
            jsast::ret(jsast::binary(
                jsast::BinOp::Or,
                jsast::binary(
                    jsast::BinOp::Or,
                    jsast::method_call(jsast::id("a"), "startsWith", vec![jsast::string("+")]),
                    jsast::method_call(jsast::id("a"), "endsWith", vec![jsast::string("-")]),
                ),
                jsast::binary(
                    jsast::BinOp::Or,
                    jsast::method_call(jsast::id("a"), "includes", vec![jsast::string("0")]),
                    jsast::binary(
                        jsast::BinOp::Or,
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::method_call(jsast::id("a"), "charCodeAt", vec![jsast::num(0)]),
                            jsast::num(45),
                        ),
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::member(jsast::id("a"), "length"),
                            jsast::num(0),
                        ),
                    ),
                ),
            )),
        ],
    };
    with_speed(&mut f_ok);
    let p_ok = jsast::stmt_to_string(&f_ok);
    assert!(!p_ok.contains("bstr_in"), "{p_ok}");

    // Positive 2: Cond arm with bstr_in + ASCII fallback literal, and inline bstr_in unwrap.
    let mut f_cond = Stmt::FunctionDecl {
        name: "f_cond".to_owned(),
        params: vec!["s".to_owned(), "flag".to_owned()],
        body: vec![
            Stmt::Let(
                "a".to_owned(),
                Some(jsast::cond(
                    jsast::id("flag"),
                    rt("bstr_in", vec![jsast::id("s")]),
                    jsast::string("0"),
                )),
            ),
            jsast::ret(jsast::binary(
                jsast::BinOp::Or,
                jsast::binary(jsast::BinOp::StrictEq, jsast::id("a"), jsast::string("1")),
                jsast::binary(
                    jsast::BinOp::Or,
                    jsast::method_call(
                        rt("bstr_in", vec![jsast::id("s")]),
                        "startsWith",
                        vec![jsast::string("abc")],
                    ),
                    jsast::binary(
                        jsast::BinOp::StrictNe,
                        jsast::member(rt("bstr_in", vec![jsast::id("s")]), "length"),
                        jsast::num(0),
                    ),
                ),
            )),
        ],
    };
    with_speed(&mut f_cond);
    let p_cond = jsast::stmt_to_string(&f_cond);
    assert!(!p_cond.contains("bstr_in"), "{p_cond}");

    // Negative cases: length === 1, charCodeAt(1), non-ASCII literal, charCodeAt(0) === 128.
    let negatives = [
        jsast::binary(
            jsast::BinOp::StrictEq,
            jsast::member(jsast::id("a"), "length"),
            jsast::num(1),
        ),
        jsast::binary(
            jsast::BinOp::StrictEq,
            jsast::method_call(jsast::id("a"), "charCodeAt", vec![jsast::num(1)]),
            jsast::num(45),
        ),
        jsast::method_call(
            jsast::id("a"),
            "startsWith",
            vec![jsast::string("\u{00c3}\u{00a9}")],
        ),
        jsast::binary(
            jsast::BinOp::StrictEq,
            jsast::method_call(jsast::id("a"), "charCodeAt", vec![jsast::num(0)]),
            jsast::num(128),
        ),
    ];
    for (idx, ret_expr) in negatives.into_iter().enumerate() {
        let mut f_bad = Stmt::FunctionDecl {
            name: format!("f_bad_{idx}"),
            params: vec!["s".to_owned()],
            body: vec![
                Stmt::Let("a".to_owned(), Some(rt("bstr_in", vec![jsast::id("s")]))),
                jsast::ret(ret_expr),
            ],
        };
        with_speed(&mut f_bad);
        let p_bad = jsast::stmt_to_string(&f_bad);
        assert!(
            p_bad.contains("bstr_in"),
            "negative case {idx} must keep bstr_in: {p_bad}"
        );
    }
}

#[test]
fn elide_known_ascii_bstr_out_tracks_scalar_and_native_string_objects() {
    let with_speed = run_speed_passes;

    // Positive 1: scalar string built from literals, bounded fromCharCode, toString, slice.
    let mut f_scalar = Stmt::FunctionDecl {
        name: "fmt_scalar".to_owned(),
        params: vec!["d".to_owned(), "n".to_owned()],
        body: vec![
            Stmt::Let("s".to_owned(), Some(jsast::string(""))),
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::ident("s"),
                jsast::string("-"),
            )),
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::ident("s"),
                jsast::method_call(
                    jsast::id("String"),
                    "fromCharCode",
                    vec![jsast::binary(
                        jsast::BinOp::UShr,
                        jsast::binary(
                            jsast::BinOp::Add,
                            jsast::num(48),
                            jsast::binary(jsast::BinOp::BitAnd, jsast::id("d"), jsast::num(7)),
                        ),
                        jsast::num(0),
                    )],
                ),
            )),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("s"),
                jsast::binary(
                    jsast::BinOp::Add,
                    jsast::id("s"),
                    jsast::method_call(
                        jsast::binary(jsast::BinOp::BitOr, jsast::id("n"), jsast::num(0)),
                        "toString",
                        Vec::new(),
                    ),
                ),
            ),
            Stmt::Let(
                "t".to_owned(),
                Some(jsast::method_call(
                    jsast::id("s"),
                    "slice",
                    vec![jsast::num(0), jsast::num(2)],
                )),
            ),
            jsast::ret(jsast::array(vec![
                rt("bstr_out", vec![jsast::id("s")]),
                rt("_bstr_is_ascii", vec![jsast::id("s")]),
                rt("bstr_to_lowercase", vec![jsast::id("t")]),
            ])),
        ],
    };
    with_speed(&mut f_scalar);
    let p_scalar = jsast::stmt_to_string(&f_scalar);
    assert!(!p_scalar.contains("bstr_out"), "{p_scalar}");
    assert!(!p_scalar.contains("_bstr_is_ascii"), "{p_scalar}");
    assert!(!p_scalar.contains("bstr_to_lowercase"), "{p_scalar}");
    assert!(p_scalar.contains("t.toLowerCase()"), "{p_scalar}");
    assert!(p_scalar.contains("[s, true,"), "{p_scalar}");

    // Positive 2: local native `{ s, cap }` String object mutated in place.
    let mut f_obj = Stmt::FunctionDecl {
        name: "fmt_obj".to_owned(),
        params: vec!["d".to_owned()],
        body: vec![
            Stmt::Let(
                "o".to_owned(),
                Some(jsast::object_of(vec![
                    ("s", jsast::string("")),
                    ("cap", jsast::num(0)),
                ])),
            ),
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::member(jsast::id("o"), "s"),
                jsast::string("0."),
            )),
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::member(jsast::id("o"), "s"),
                jsast::method_call(
                    jsast::id("String"),
                    "fromCharCode",
                    vec![jsast::binary(
                        jsast::BinOp::Add,
                        jsast::num(48),
                        jsast::binary(jsast::BinOp::Rem, jsast::id("d"), jsast::num(10)),
                    )],
                ),
            )),
            jsast::ret(rt("bstr_out", vec![jsast::member(jsast::id("o"), "s")])),
        ],
    };
    with_speed(&mut f_obj);
    let p_obj = jsast::stmt_to_string(&f_obj);
    assert!(!p_obj.contains("bstr_out"), "{p_obj}");
    assert!(p_obj.contains("return o.s;"), "{p_obj}");

    // Negative 1: non-ASCII concat keeps bstr_out.
    let mut f_non_ascii = Stmt::FunctionDecl {
        name: "non_ascii".to_owned(),
        params: Vec::new(),
        body: vec![
            Stmt::Let("s".to_owned(), Some(jsast::string("a"))),
            jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::ident("s"),
                jsast::string("\u{00c3}\u{00a9}"),
            )),
            jsast::ret(rt("bstr_out", vec![jsast::id("s")])),
        ],
    };
    with_speed(&mut f_non_ascii);
    assert!(
        jsast::stmt_to_string(&f_non_ascii).contains("bstr_out"),
        "{f_non_ascii}"
    );

    // Negative 2: unbounded String.fromCharCode(x) keeps bstr_out.
    let mut f_dyn = Stmt::FunctionDecl {
        name: "dyn_cc".to_owned(),
        params: vec!["x".to_owned()],
        body: vec![
            Stmt::Let(
                "s".to_owned(),
                Some(jsast::method_call(
                    jsast::id("String"),
                    "fromCharCode",
                    vec![jsast::id("x")],
                )),
            ),
            jsast::ret(rt("bstr_out", vec![jsast::id("s")])),
        ],
    };
    with_speed(&mut f_dyn);
    assert!(
        jsast::stmt_to_string(&f_dyn).contains("bstr_out"),
        "{f_dyn}"
    );

    // Negative 3: escaped native `{ s, cap }` object keeps bstr_out.
    let mut f_esc = Stmt::FunctionDecl {
        name: "esc_obj".to_owned(),
        params: vec!["ext".to_owned()],
        body: vec![
            Stmt::Let(
                "o".to_owned(),
                Some(jsast::object_of(vec![
                    ("s", jsast::string("abc")),
                    ("cap", jsast::num(3)),
                ])),
            ),
            jsast::expr_stmt(jsast::call(jsast::id("ext"), vec![jsast::id("o")])),
            jsast::ret(rt("bstr_out", vec![jsast::member(jsast::id("o"), "s")])),
        ],
    };
    with_speed(&mut f_esc);
    assert!(
        jsast::stmt_to_string(&f_esc).contains("bstr_out"),
        "{f_esc}"
    );

    // Negative 4: ungrounded self-cycle keeps bstr_out.
    let mut f_cyc = Stmt::FunctionDecl {
        name: "cyc".to_owned(),
        params: Vec::new(),
        body: vec![
            Stmt::Let("a".to_owned(), None),
            Stmt::Let("b".to_owned(), None),
            jsast::assign_stmt(jsast::AssignTarget::ident("a"), jsast::id("b")),
            jsast::assign_stmt(jsast::AssignTarget::ident("b"), jsast::id("a")),
            jsast::ret(rt("bstr_out", vec![jsast::id("a")])),
        ],
    };
    with_speed(&mut f_cyc);
    assert!(
        jsast::stmt_to_string(&f_cyc).contains("bstr_out"),
        "{f_cyc}"
    );
}

#[test]
fn elide_proven_bstr_sub_folds_guarded_and_loop_invariant_slices_soundly() {
    let with_speed = run_speed_passes;

    // Positive 1: dominating `s.charCodeAt(0) === 35` proves `bstr_sub_from(s, 1)` -> `s.slice(1)`.
    let mut f_prefix = Stmt::FunctionDecl {
        name: "strip_hash".to_owned(),
        params: vec!["s".to_owned()],
        body: vec![
            jsast::if_(
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::method_call(jsast::id("s"), "charCodeAt", vec![jsast::num(0)]),
                    jsast::num(35),
                ),
                vec![jsast::ret(rt(
                    "bstr_sub_from",
                    vec![
                        jsast::id("s"),
                        jsast::num(1),
                        jsast::id("fail"),
                        jsast::id("loc"),
                    ],
                ))],
            ),
            jsast::ret(jsast::id("s")),
        ],
    };
    with_speed(&mut f_prefix);
    let p_prefix = jsast::stmt_to_string(&f_prefix);
    assert!(p_prefix.contains("return s.slice(1);"), "{p_prefix}");
    assert!(!p_prefix.contains("bstr_sub"), "{p_prefix}");

    // Positive 2: `marked` `expand_tabs` loop-invariant `d` + `{ start, end }` range object.
    let mut f_tabs = Stmt::FunctionDecl {
        name: "expand_tabs".to_owned(),
        params: vec!["a".to_owned()],
        body: vec![
            Stmt::Let("d".to_owned(), Some(jsast::num(0))),
            Stmt::Let("c".to_owned(), Some(jsast::num(0))),
            Stmt::Let("out".to_owned(), Some(jsast::string(""))),
            Stmt::LoopForever(vec![jsast::if_else(
                jsast::binary(
                    jsast::BinOp::Lt,
                    jsast::id("c"),
                    jsast::member(jsast::id("a"), "length"),
                ),
                vec![
                    jsast::if_(
                        jsast::binary(
                            jsast::BinOp::StrictEq,
                            jsast::method_call(jsast::id("a"), "charCodeAt", vec![jsast::id("c")]),
                            jsast::num(9),
                        ),
                        vec![
                            jsast::if_(
                                jsast::binary(jsast::BinOp::Gt, jsast::id("c"), jsast::id("d")),
                                vec![
                                    Stmt::Let(
                                        "w".to_owned(),
                                        Some(jsast::object_of(vec![
                                            ("start", jsast::id("d")),
                                            ("end", jsast::id("c")),
                                        ])),
                                    ),
                                    jsast::expr_stmt(jsast::compound_assign(
                                        jsast::CompoundOp::Add,
                                        jsast::AssignTarget::ident("out"),
                                        rt(
                                            "bstr_sub",
                                            vec![
                                                jsast::id("a"),
                                                jsast::member(jsast::id("w"), "start"),
                                                jsast::member(jsast::id("w"), "end"),
                                                jsast::id("fail"),
                                                jsast::id("loc"),
                                            ],
                                        ),
                                    )),
                                ],
                            ),
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("d"),
                                jsast::binary(
                                    jsast::BinOp::UShr,
                                    jsast::binary(jsast::BinOp::Add, jsast::id("c"), jsast::num(1)),
                                    jsast::num(0),
                                ),
                            ),
                        ],
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("c"),
                        jsast::binary(
                            jsast::BinOp::UShr,
                            jsast::binary(jsast::BinOp::Add, jsast::id("c"), jsast::num(1)),
                            jsast::num(0),
                        ),
                    ),
                ],
                vec![Stmt::Break(None)],
            )]),
            jsast::ret(rt(
                "bstr_sub_from",
                vec![
                    jsast::id("a"),
                    jsast::id("d"),
                    jsast::id("fail"),
                    jsast::id("loc"),
                ],
            )),
        ],
    };
    with_speed(&mut f_tabs);
    let p_tabs = jsast::stmt_to_string(&f_tabs);
    assert!(!p_tabs.contains("bstr_sub"), "{p_tabs}");
    assert!(p_tabs.contains("a.slice(w.start, w.end)"), "{p_tabs}");
    assert!(p_tabs.contains("a.slice(d)"), "{p_tabs}");

    // Positive 3: `rtrim_byte` pattern (`c = a.length`, `c > 0 && a.charCodeAt((c - 1) >>> 0) === 32`).
    let mut f_rtrim = Stmt::FunctionDecl {
        name: "rtrim_byte".to_owned(),
        params: vec!["a".to_owned()],
        body: vec![
            Stmt::Let(
                "c".to_owned(),
                Some(jsast::member(jsast::id("a"), "length")),
            ),
            Stmt::LoopForever(vec![jsast::if_else(
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Gt, jsast::id("c"), jsast::num(0)),
                    jsast::binary(
                        jsast::BinOp::StrictEq,
                        jsast::method_call(
                            jsast::id("a"),
                            "charCodeAt",
                            vec![jsast::binary(
                                jsast::BinOp::UShr,
                                jsast::binary(jsast::BinOp::Sub, jsast::id("c"), jsast::num(1)),
                                jsast::num(0),
                            )],
                        ),
                        jsast::num(32),
                    ),
                ),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("c"),
                    jsast::binary(
                        jsast::BinOp::UShr,
                        jsast::binary(jsast::BinOp::Sub, jsast::id("c"), jsast::num(1)),
                        jsast::num(0),
                    ),
                )],
                vec![Stmt::Break(None)],
            )]),
            jsast::ret(rt(
                "bstr_sub_to",
                vec![
                    jsast::id("a"),
                    jsast::id("c"),
                    jsast::id("fail"),
                    jsast::id("loc"),
                ],
            )),
        ],
    };
    with_speed(&mut f_rtrim);
    let p_rtrim = jsast::stmt_to_string(&f_rtrim);
    assert!(!p_rtrim.contains("bstr_sub"), "{p_rtrim}");
    assert!(p_rtrim.contains("a.slice(0, c)"), "{p_rtrim}");

    // Positive 4: trivial `0`/`s.length` and KnownAscii + bounds guard.
    let mut f_triv = Stmt::FunctionDecl {
        name: "triv".to_owned(),
        params: vec!["x".to_owned(), "i".to_owned()],
        body: vec![
            Stmt::Let("s".to_owned(), Some(jsast::string("hello"))),
            jsast::if_(
                jsast::binary(
                    jsast::BinOp::And,
                    jsast::binary(jsast::BinOp::Ge, jsast::id("i"), jsast::num(0)),
                    jsast::binary(
                        jsast::BinOp::Le,
                        jsast::id("i"),
                        jsast::member(jsast::id("s"), "length"),
                    ),
                ),
                vec![jsast::ret(rt(
                    "bstr_sub_from",
                    vec![
                        jsast::id("s"),
                        jsast::id("i"),
                        jsast::id("fail"),
                        jsast::id("loc"),
                    ],
                ))],
            ),
            jsast::ret(jsast::array(vec![
                rt(
                    "bstr_sub_from",
                    vec![
                        jsast::id("x"),
                        jsast::num(0),
                        jsast::id("fail"),
                        jsast::id("loc"),
                    ],
                ),
                rt(
                    "bstr_sub",
                    vec![
                        jsast::id("x"),
                        jsast::num(0),
                        jsast::member(jsast::id("x"), "length"),
                        jsast::id("fail"),
                        jsast::id("loc"),
                    ],
                ),
                rt(
                    "bstr_sub_to",
                    vec![
                        jsast::id("x"),
                        jsast::num(0),
                        jsast::id("fail"),
                        jsast::id("loc"),
                    ],
                ),
            ])),
        ],
    };
    with_speed(&mut f_triv);
    let p_triv = jsast::stmt_to_string(&f_triv);
    assert!(!p_triv.contains("bstr_sub"), "{p_triv}");
    assert!(p_triv.contains("return s.slice(i);"), "{p_triv}");
    assert!(p_triv.contains("[x, x, \"\"]"), "{p_triv}");

    // Negative 1: non-ASCII byte check (128) must NOT fold `bstr_sub_from(s, 1)`.
    let mut f_bad_byte = Stmt::FunctionDecl {
        name: "bad_byte".to_owned(),
        params: vec!["s".to_owned()],
        body: vec![
            jsast::if_(
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::method_call(jsast::id("s"), "charCodeAt", vec![jsast::num(0)]),
                    jsast::num(128),
                ),
                vec![jsast::ret(rt(
                    "bstr_sub_from",
                    vec![
                        jsast::id("s"),
                        jsast::num(1),
                        jsast::id("fail"),
                        jsast::id("loc"),
                    ],
                ))],
            ),
            jsast::ret(jsast::id("s")),
        ],
    };
    with_speed(&mut f_bad_byte);
    assert!(
        jsast::stmt_to_string(&f_bad_byte).contains("bstr_sub_from"),
        "{f_bad_byte}"
    );

    // Negative 2: KnownAscii without proven `a <= b <= s.length` must NOT fold `bstr_sub`.
    let mut f_bad_bounds = Stmt::FunctionDecl {
        name: "bad_bounds".to_owned(),
        params: vec!["a".to_owned(), "b".to_owned()],
        body: vec![
            Stmt::Let("s".to_owned(), Some(jsast::string("hello"))),
            jsast::ret(rt(
                "bstr_sub",
                vec![
                    jsast::id("s"),
                    jsast::id("a"),
                    jsast::id("b"),
                    jsast::id("fail"),
                    jsast::id("loc"),
                ],
            )),
        ],
    };
    with_speed(&mut f_bad_bounds);
    assert!(
        jsast::stmt_to_string(&f_bad_bounds).contains("bstr_sub"),
        "{f_bad_bounds}"
    );

    // Negative 3: u32 wraparound: checking `s.charCodeAt((b + 1) >>> 0) === 93` without
    // proving `b < s.length` must NOT prove `b` is a valid boundary (b could be 0xFFFF_FFFF).
    let mut f_wrap = Stmt::FunctionDecl {
        name: "bad_wrap".to_owned(),
        params: vec!["s".to_owned(), "b".to_owned()],
        body: vec![
            jsast::if_(
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::method_call(
                        jsast::id("s"),
                        "charCodeAt",
                        vec![jsast::binary(
                            jsast::BinOp::UShr,
                            jsast::binary(jsast::BinOp::Add, jsast::id("b"), jsast::num(1)),
                            jsast::num(0),
                        )],
                    ),
                    jsast::num(93),
                ),
                vec![jsast::ret(rt(
                    "bstr_sub_from",
                    vec![
                        jsast::id("s"),
                        jsast::id("b"),
                        jsast::id("fail"),
                        jsast::id("loc"),
                    ],
                ))],
            ),
            jsast::ret(jsast::id("s")),
        ],
    };
    with_speed(&mut f_wrap);
    assert!(
        jsast::stmt_to_string(&f_wrap).contains("bstr_sub_from"),
        "{f_wrap}"
    );
}

#[test]
fn elide_ascii_in_recognizes_hoisted_ascii_statics_and_respects_shadowing() {
    use std::collections::BTreeSet;

    let mut statics = BTreeSet::new();
    statics.insert("$ms$h907f7b9b920376ec".to_owned());
    statics.insert("$ms$bare_ascii".to_owned());

    let speed_opts = crate::opts::Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..Default::default()
    });

    // 1. Local initialized from hoisted static array `$ms$h907f7b9b920376ec[0]` (`"OrExpression"`):
    let mut f_hoisted_local = Stmt::FunctionDecl {
        name: "hoisted_local".to_owned(),
        params: vec!["x".to_owned()],
        body: vec![
            Stmt::Let(
                "f".to_owned(),
                Some(jsast::index(
                    jsast::id("$ms$h907f7b9b920376ec"),
                    jsast::num(0.0),
                )),
            ),
            Stmt::Let("s".to_owned(), Some(rt("bstr_in", vec![jsast::id("x")]))),
            jsast::ret(jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::id("s"),
                jsast::id("f"),
            )),
        ],
    };
    assert!(rewrite_with_ascii_statics(
        &mut f_hoisted_local,
        &speed_opts,
        &statics
    ));
    assert!(!rewrite_with_ascii_statics(
        &mut f_hoisted_local,
        &speed_opts,
        &statics
    ));
    let out1 = jsast::stmt_to_string(&f_hoisted_local);
    assert!(
        !out1.contains("bstr_in"),
        "expected hoisted static array[0] to elide bstr_in:\n{out1}"
    );

    // 2. Direct comparison and method call against `$ms$...[0]` and bare `$ms$bare_ascii`:
    let mut f_direct = Stmt::FunctionDecl {
        name: "hoisted_direct".to_owned(),
        params: vec!["x".to_owned()],
        body: vec![
            Stmt::Let("s".to_owned(), Some(rt("bstr_in", vec![jsast::id("x")]))),
            jsast::ret(jsast::binary(
                jsast::BinOp::Or,
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::id("s"),
                    jsast::index(jsast::id("$ms$h907f7b9b920376ec"), jsast::num(0.0)),
                ),
                jsast::method_call(
                    jsast::id("s"),
                    "startsWith",
                    vec![jsast::id("$ms$bare_ascii")],
                ),
            )),
        ],
    };
    rewrite_with_ascii_statics(&mut f_direct, &speed_opts, &statics);
    let out2 = jsast::stmt_to_string(&f_direct);
    assert!(
        !out2.contains("bstr_in"),
        "expected direct hoisted static eq/startsWith to elide bstr_in:\n{out2}"
    );

    // 3. Inline `__rt.bstr_in(x) === $ms$h907f7b9b920376ec[0]` (no local variable):
    let mut f_inline = Stmt::FunctionDecl {
        name: "hoisted_inline".to_owned(),
        params: vec!["x".to_owned()],
        body: vec![jsast::ret(jsast::binary(
            jsast::BinOp::StrictEq,
            rt("bstr_in", vec![jsast::id("x")]),
            jsast::index(jsast::id("$ms$h907f7b9b920376ec"), jsast::num(0.0)),
        ))],
    };
    rewrite_with_ascii_statics(&mut f_inline, &speed_opts, &statics);
    let out3 = jsast::stmt_to_string(&f_inline);
    assert!(
        !out3.contains("bstr_in"),
        "expected inline hoisted static eq to elide bstr_in:\n{out3}"
    );

    // 4. Negative: unknown static not in `ascii_statics` must NOT elide `bstr_in`.
    let mut f_unknown = Stmt::FunctionDecl {
        name: "unknown_static".to_owned(),
        params: vec!["x".to_owned()],
        body: vec![
            Stmt::Let("s".to_owned(), Some(rt("bstr_in", vec![jsast::id("x")]))),
            jsast::ret(jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::id("s"),
                jsast::index(jsast::id("$ms$non_ascii"), jsast::num(0.0)),
            )),
        ],
    };
    rewrite_with_ascii_statics(&mut f_unknown, &speed_opts, &statics);
    assert!(
        jsast::stmt_to_string(&f_unknown).contains("bstr_in"),
        "unknown static must NOT elide bstr_in"
    );

    // 5. Negative: parameter shadowing a hoisted static name must NOT elide `bstr_in`.
    let mut shadowed_body = vec![
        Stmt::Let("s".to_owned(), Some(rt("bstr_in", vec![jsast::id("x")]))),
        jsast::ret(jsast::binary(
            jsast::BinOp::StrictEq,
            jsast::id("s"),
            jsast::id("$ms$bare_ascii"),
        )),
    ];
    elide_ascii_only_bstr_in_with_statics(
        &mut shadowed_body,
        &["x".to_owned(), "$ms$bare_ascii".to_owned()],
        &statics,
    );
    assert!(
        jsast::program_to_string(&shadowed_body).contains("bstr_in"),
        "shadowed parameter must NOT be treated as hoisted ASCII static"
    );
}

#[test]
fn elide_readonly_bstr_bytes_handles_scalarized_iter_loops_and_rejects_mutations() {
    // 1. Positive: scalarized `str::as_bytes().iter()` loop reading `buf = v.$b; i = v.$o; end = i + v.$l`:
    let mut loop_body = vec![
        Stmt::Let("v".to_owned(), Some(rt("bstr_bytes", vec![jsast::id("s")]))),
        Stmt::Let("buf".to_owned(), Some(ptr::slot_buf(jsast::id("v")))),
        Stmt::Let("i".to_owned(), Some(ptr::slot_off(jsast::id("v")))),
        Stmt::Let(
            "end".to_owned(),
            Some(jsast::u32_wrap(jsast::binary(
                jsast::BinOp::Add,
                jsast::id("i"),
                ptr::slot_len(jsast::id("v")),
            ))),
        ),
        Stmt::Let("acc".to_owned(), Some(jsast::num(0.0))),
        Stmt::While(
            jsast::binary(jsast::BinOp::StrictNe, jsast::id("i"), jsast::id("end")),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("acc"),
                    jsast::binary(
                        jsast::BinOp::Add,
                        jsast::id("acc"),
                        jsast::index(jsast::id("buf"), jsast::id("i")),
                    ),
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("i"),
                    jsast::u32_wrap(jsast::binary(
                        jsast::BinOp::Add,
                        jsast::id("i"),
                        jsast::num(1.0),
                    )),
                ),
            ],
        ),
        jsast::ret(jsast::id("acc")),
    ];
    elide_readonly_bstr_bytes(&mut loop_body);
    let out_loop = jsast::program_to_string(&loop_body);
    assert!(!out_loop.contains("bstr_bytes"), "{out_loop}");
    assert!(out_loop.contains("let v = s;"), "{out_loop}");
    assert!(out_loop.contains("let buf = v;"), "{out_loop}");
    assert!(out_loop.contains("let i = 0;"), "{out_loop}");
    assert!(out_loop.contains("v.length"), "{out_loop}");
    assert!(out_loop.contains("buf.charCodeAt(i)"), "{out_loop}");

    // 2. Negative: mutating `buf[0] = 65` must disqualify both `buf` and `v`.
    let mut mut_body = vec![
        Stmt::Let("v".to_owned(), Some(rt("bstr_bytes", vec![jsast::id("s")]))),
        Stmt::Let("buf".to_owned(), Some(ptr::slot_buf(jsast::id("v")))),
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id("buf"), jsast::num(0.0)),
            jsast::num(65.0),
        ),
        jsast::ret(jsast::index(jsast::id("buf"), jsast::num(0.0))),
    ];
    elide_readonly_bstr_bytes(&mut mut_body);
    assert!(
        jsast::program_to_string(&mut_body).contains("bstr_bytes"),
        "mutating buf alias must NOT elide bstr_bytes"
    );

    // 3. Negative: escaping `buf` to a call must disqualify both `buf` and `v`.
    let mut esc_body = vec![
        Stmt::Let("v".to_owned(), Some(rt("bstr_bytes", vec![jsast::id("s")]))),
        Stmt::Let("buf".to_owned(), Some(ptr::slot_buf(jsast::id("v")))),
        jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("buf")])),
        jsast::ret(jsast::index(jsast::id("buf"), jsast::num(0.0))),
    ];
    elide_readonly_bstr_bytes(&mut esc_body);
    assert!(
        jsast::program_to_string(&esc_body).contains("bstr_bytes"),
        "escaping buf alias must NOT elide bstr_bytes"
    );

    // 4. Negative: mixing `buf` with another non-bstr buffer must disqualify both.
    let mut mix_body = vec![
        Stmt::Let("v".to_owned(), Some(rt("bstr_bytes", vec![jsast::id("s")]))),
        Stmt::Let("buf".to_owned(), Some(ptr::slot_buf(jsast::id("v")))),
        jsast::if_(
            jsast::id("cond"),
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident("buf"),
                jsast::id("other"),
            )],
        ),
        jsast::ret(jsast::index(jsast::id("buf"), jsast::num(0.0))),
    ];
    elide_readonly_bstr_bytes(&mut mix_body);
    assert!(
        jsast::program_to_string(&mix_body).contains("bstr_bytes"),
        "mixed buf alias must NOT elide bstr_bytes"
    );

    // 5. Negative: value-producing assignment `sink(buf = v.$b)` escapes the buffer.
    let mut assign_esc_body = vec![
        Stmt::Let("v".to_owned(), Some(rt("bstr_bytes", vec![jsast::id("s")]))),
        Stmt::Let("buf".to_owned(), None),
        jsast::expr_stmt(jsast::call(
            jsast::id("sink"),
            vec![jsast::assign(
                jsast::AssignTarget::ident("buf"),
                ptr::slot_buf(jsast::id("v")),
            )],
        )),
        jsast::ret(jsast::index(jsast::id("buf"), jsast::num(0.0))),
    ];
    elide_readonly_bstr_bytes(&mut assign_esc_body);
    assert!(
        jsast::program_to_string(&assign_esc_body).contains("bstr_bytes"),
        "value-producing assignment escape must NOT elide bstr_bytes"
    );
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
fn fat_str_rewrites_str_bytes_sfp_addr_diff_encode_utf8_and_vtable_remaps() {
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
            // 1. `str_bytes("hi")` -> `bstr_bytes("hi")`
            Stmt::Let(
                "k".to_owned(),
                Some(rt("str_bytes", vec![jsast::string("hi")])),
            ),
            // 2. `parse_f64(bytes_str(b, o, l))` -> `parse_f64(bstr_of(b, o, l))`
            Stmt::Let(
                "f".to_owned(),
                Some(rt(
                    "parse_f64",
                    vec![rt(
                        "bytes_str",
                        vec![
                            ptr::slot_buf(jsast::id("s")),
                            ptr::slot_off(jsast::id("s")),
                            ptr::slot_len(jsast::id("s")),
                        ],
                    )],
                )),
            ),
            // 3. 3-key positive-len `sfp` conditional fold (zero runtime call!)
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
            // 4. Inline literal `addr_diff` fold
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
            // 5. `encode_utf8('"', new Array(4).fill(0))` + `starts_with` fold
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
            // 6. Vtable remapping
            jsast::ret(jsast::array(vec![
                jsast::id("f"),
                jsast::id("sl"),
                jsast::id("diff"),
                jsast::id("sw"),
                jsast::id("vt_orig"),
            ])),
        ],
    };

    rewrite_fat_str_decl(&mut decl, &ctx);
    let printed = jsast::stmt_to_string(&decl);
    assert!(printed.contains("__rt.bstr_bytes(\"hi\")"), "{printed}");
    assert!(!printed.contains("__rt.str_bytes("), "{printed}");
    assert!(
        printed.contains("__rt.parse_f64(__rt.bstr_of("),
        "{printed}"
    );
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
                file: "test.rs".to_owned(),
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
    let speed_opts = crate::opts::Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..Default::default()
    });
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

    let mut map_stmts = vec![jsast::ret(rt(
        "bytes_str",
        vec![jsast::id("b"), jsast::id("o"), jsast::id("l")],
    ))];
    rewrite_bytes_str_to_bstr_of(&mut map_stmts);
    assert_eq!(
        jsast::stmt_to_string(&map_stmts[0]).trim(),
        "return __rt.bstr_of(b, o, l);"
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
        "return __rt.str_bytes(h);"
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

#[test]
fn elide_readonly_bstr_bytes_handles_read_byte_at_and_scale_guard_ternary() {
    let scaled_slot = |var: &str, off: Expr| {
        jsast::object_of(vec![
            (ptr::BUF, jsast::member(jsast::id(var), ptr::BUF)),
            (ptr::OFF, off),
            (ptr::SCALE, jsast::member(jsast::id(var), ptr::SCALE)),
        ])
    };
    let slice_off_add = |var: &str, idx: Expr| {
        jsast::binary(
            jsast::BinOp::Add,
            jsast::member(jsast::id(var), ptr::OFF),
            idx,
        )
    };
    let read_byte_at = |var: &str, off: Expr, signed: Option<bool>| {
        let mut args = vec![jsast::member(jsast::id(var), ptr::BUF), off];
        if let Some(s) = signed {
            args.push(Expr::Bool(s));
        }
        rt("read_byte_at", args)
    };
    let read_byte = |slot: Expr, signed: Option<bool>| {
        let mut args = vec![slot];
        if let Some(s) = signed {
            args.push(Expr::Bool(s));
        }
        rt("read_byte", args)
    };

    // 1. Positive: direct `read_byte_at` (unsigned, signed, offset-0) + all `$s === undefined`
    //    / `void 0 === $s` / `$s !== undefined` / `i === 0 ? f : ...` ternary forms.
    let mut body = vec![
        Stmt::Let("f".to_owned(), Some(rt("bstr_bytes", vec![jsast::id("s")]))),
        // Direct `__rt.read_byte_at(f.$b, f.$o + i)`
        Stmt::Let(
            "a".to_owned(),
            Some(read_byte_at("f", slice_off_add("f", jsast::id("i")), None)),
        ),
        // Direct signed `__rt.read_byte_at(f.$b, f.$o, true)`
        Stmt::Let(
            "b".to_owned(),
            Some(read_byte_at(
                "f",
                jsast::member(jsast::id("f"), ptr::OFF),
                Some(true),
            )),
        ),
        // Canonical scaled-slot ternary: `f.$s === undefined ? read_byte_at(f.$b, f.$o + i) : read_byte({ $b: f.$b, $o: f.$o + i, $s: f.$s })`
        Stmt::Let(
            "c".to_owned(),
            Some(jsast::cond(
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::member(jsast::id("f"), ptr::SCALE),
                    jsast::undefined(),
                ),
                read_byte_at("f", slice_off_add("f", jsast::id("i")), None),
                read_byte(scaled_slot("f", slice_off_add("f", jsast::id("i"))), None),
            )),
        ),
        // Reversed `void 0 === f.$s` with signed `true` on both branches
        Stmt::Let(
            "d".to_owned(),
            Some(jsast::cond(
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::unary(jsast::UnOp::Void, jsast::num(0.0)),
                    jsast::member(jsast::id("f"), ptr::SCALE),
                ),
                read_byte_at("f", slice_off_add("f", jsast::id("j")), Some(true)),
                read_byte(
                    scaled_slot("f", slice_off_add("f", jsast::id("j"))),
                    Some(true),
                ),
            )),
        ),
        // Negated `f.$s !== undefined` with `k === 0 ? f : { ... }` in scaled branch and `false` signed arg
        Stmt::Let(
            "e".to_owned(),
            Some(jsast::cond(
                jsast::binary(
                    jsast::BinOp::StrictNe,
                    jsast::member(jsast::id("f"), ptr::SCALE),
                    jsast::undefined(),
                ),
                read_byte(
                    jsast::cond(
                        jsast::binary(jsast::BinOp::StrictEq, jsast::id("k"), jsast::num(0.0)),
                        jsast::id("f"),
                        scaled_slot("f", slice_off_add("f", jsast::id("k"))),
                    ),
                    Some(false),
                ),
                read_byte_at("f", slice_off_add("f", jsast::id("k")), Some(false)),
            )),
        ),
        jsast::ret(jsast::array(vec![
            jsast::id("a"),
            jsast::id("b"),
            jsast::id("c"),
            jsast::id("d"),
            jsast::id("e"),
        ])),
    ];
    elide_readonly_bstr_bytes(&mut body);
    let printed = jsast::program_to_string(&body);
    assert!(
        !printed.contains("bstr_bytes")
            && !printed.contains("read_byte")
            && printed.contains("let f = s;")
            && printed.contains("let a = f.charCodeAt(i);")
            && printed.contains("let b = f.charCodeAt(0) << 24 >> 24;")
            && printed.contains("let c = f.charCodeAt(i);")
            && printed.contains("let d = f.charCodeAt(j) << 24 >> 24;")
            && printed.contains("let e = f.charCodeAt(k);"),
        "expected read_byte_at and $s === undefined ternaries to elide bstr_bytes:\n{printed}"
    );

    // 2. Negatives: mismatched signedness, mismatched index, wrong condition slice,
    //    escaping fallback branch, and side-effecting `void side()` must fail closed.
    let negatives = [
        // Mismatched signedness (`true` vs omitted)
        jsast::cond(
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::member(jsast::id("f"), ptr::SCALE),
                jsast::undefined(),
            ),
            read_byte_at("f", slice_off_add("f", jsast::id("i")), Some(true)),
            read_byte(scaled_slot("f", slice_off_add("f", jsast::id("i"))), None),
        ),
        // Mismatched index (`i` vs `j`)
        jsast::cond(
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::member(jsast::id("f"), ptr::SCALE),
                jsast::undefined(),
            ),
            read_byte_at("f", slice_off_add("f", jsast::id("i")), None),
            read_byte(scaled_slot("f", slice_off_add("f", jsast::id("j"))), None),
        ),
        // Escaping else branch
        jsast::cond(
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::member(jsast::id("f"), ptr::SCALE),
                jsast::undefined(),
            ),
            read_byte_at("f", slice_off_add("f", jsast::id("i")), None),
            jsast::call(jsast::id("escape"), vec![jsast::id("f")]),
        ),
        // Side-effecting `void side()` in condition
        jsast::cond(
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::member(jsast::id("f"), ptr::SCALE),
                jsast::unary(jsast::UnOp::Void, jsast::call(jsast::id("side"), vec![])),
            ),
            read_byte_at("f", slice_off_add("f", jsast::id("i")), None),
            read_byte(scaled_slot("f", slice_off_add("f", jsast::id("i"))), None),
        ),
    ];
    for (idx, ret_expr) in negatives.into_iter().enumerate() {
        let mut neg_body = vec![
            Stmt::Let("f".to_owned(), Some(rt("bstr_bytes", vec![jsast::id("s")]))),
            jsast::ret(ret_expr),
        ];
        elide_readonly_bstr_bytes(&mut neg_body);
        let neg_printed = jsast::program_to_string(&neg_body);
        assert!(
            neg_printed.contains("bstr_bytes"),
            "negative case {idx} must NOT elide bstr_bytes:\n{neg_printed}"
        );
    }

    // Condition referencing a different slice `g.$s` must NOT collapse the ternary or elide `g`.
    let mut wrong_cond_body = vec![
        Stmt::Let("f".to_owned(), Some(rt("bstr_bytes", vec![jsast::id("s")]))),
        Stmt::Let("g".to_owned(), Some(rt("bstr_bytes", vec![jsast::id("t")]))),
        jsast::ret(jsast::cond(
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::member(jsast::id("g"), ptr::SCALE),
                jsast::undefined(),
            ),
            read_byte_at("f", slice_off_add("f", jsast::id("i")), None),
            read_byte(scaled_slot("f", slice_off_add("f", jsast::id("i"))), None),
        )),
    ];
    elide_readonly_bstr_bytes(&mut wrong_cond_body);
    let wrong_cond_printed = jsast::program_to_string(&wrong_cond_body);
    assert!(
        wrong_cond_printed.contains("let g = __rt.bstr_bytes(t);")
            && wrong_cond_printed.contains("g.$s === undefined ?"),
        "wrong-slice condition must keep g's bstr_bytes and the conditional check:\n{wrong_cond_printed}"
    );
}
