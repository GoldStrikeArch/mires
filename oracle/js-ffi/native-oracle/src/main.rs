#![forbid(unsafe_code)]
#![deny(warnings)]

//! Native Rust reference oracle for `oracle/js-ffi`.
//!
//! Runs the exact same pure-Rust `ffi_core` and `ffi_chunks` functions natively on the host
//! and prints a canonical JSON digest to stdout for differential comparison against Mires ESM
//! outputs across all profiles and JS engines.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

use ffi_chunks::{alpha_push, alpha_reset, beta_bump, beta_summary, beta_take_drops, ChunkCounter};
use ffi_core::{
    array_and_tuple_parity, big_int_arith, big_ints_parity, box_primitives_and_record,
    btreemap_i32_in_parity, btreemap_i32_return_parity, btreemap_str_in_parity,
    btreemap_str_return_parity, btreeset_i32_parity, btreeset_str_parity, build_tag_bag,
    bytes_slice_parity, bytes_vec_parity, checked_divide, checked_js_error,
    checked_structured_error, clear_drop_log, consume_tracked_box, eval_and_roundtrip_expr,
    float_parity, hashmap_i32_parity, hashmap_str_parity, hashset_i32_parity, hashset_str_parity,
    optional_tail_echo, process_action, raw_add_u32, roundtrip_tree, roundtrip_user,
    small_ints_parity, str_ref_parity, string_parity, take_drop_log, vec_nested_parity, Address,
    BigInts, ExprTree, HttpBucket, Ledger, Priority, SmallInts, StringReport, TrackedNode,
    TreeNode, UserRecord, WorkflowAction,
};

fn j_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn j_bool(b: bool) -> String {
    if b { "true" } else { "false" }.to_owned()
}

fn j_opt<T>(opt: &Option<T>, f: impl FnOnce(&T) -> String) -> String {
    match opt {
        Some(v) => f(v),
        None => "null".to_owned(),
    }
}

fn j_arr(items: &[String]) -> String {
    format!("[{}]", items.join(","))
}

fn j_obj(fields: &[(&str, String)]) -> String {
    let mut parts = Vec::with_capacity(fields.len());
    for (k, v) in fields {
        parts.push(format!("{}:{v}", j_str(k)));
    }
    format!("{{{}}}", parts.join(","))
}

fn j_priority(p: Priority) -> String {
    j_str(match p {
        Priority::Low => "Low",
        Priority::Medium => "Medium",
        Priority::High => "High",
        Priority::Critical => "Critical",
    })
}

fn j_address(a: &Address) -> String {
    j_obj(&[
        ("country", j_str(&a.country_iso)),
        ("postalCode", j_opt(&a.postal_code, |s| j_str(s))),
        ("streetName", j_str(&a.street_name)),
    ])
}

fn j_user(u: &UserRecord) -> String {
    let score_json = match &u.score_result {
        Ok(n) => j_obj(&[("TAG", j_str("Ok")), ("_0", n.to_string())]),
        Err(e) => j_obj(&[("TAG", j_str("Err")), ("_0", j_str(e))]),
    };
    let tags: Vec<String> = u.tags.iter().map(|t| j_str(t)).collect();
    j_obj(&[
        ("backupAddress", j_opt(&u.backup_address, j_address)),
        ("displayName", j_str(&u.display_name)),
        ("homeAddress", j_address(&u.home_address)),
        ("priority", j_priority(u.priority)),
        ("scoreResult", score_json),
        ("tags", j_arr(&tags)),
        ("type", j_str(&u.account_kind)),
        ("userId", u.user_id.to_string()),
    ])
}

fn j_action(a: &WorkflowAction) -> String {
    match a {
        WorkflowAction::Idle => j_obj(&[("TAG", j_str("Idle"))]),
        WorkflowAction::TagCode(c) => j_obj(&[("TAG", j_str("TagCode")), ("_0", c.to_string())]),
        WorkflowAction::RenameField {
            old_name,
            new_name,
            field_key,
            note,
        } => j_obj(&[
            ("TAG", j_str("RenameField")),
            ("key", j_str(field_key)),
            ("newName", j_str(new_name)),
            ("note", j_opt(note, |s| j_str(s))),
            ("oldName", j_str(old_name)),
        ]),
        WorkflowAction::Nested(u) => j_obj(&[("TAG", j_str("Nested")), ("_0", j_user(u))]),
    }
}

fn j_string_report(r: &StringReport) -> String {
    j_obj(&[
        ("byteLen", r.byte_len.to_string()),
        ("charCount", r.char_count.to_string()),
        ("echoed", j_str(&r.echoed)),
        ("reversedChars", j_str(&r.reversed_chars)),
        ("utf8Hex", j_str(&r.utf8_hex)),
    ])
}

fn j_expr_tree(e: &ExprTree) -> String {
    match e {
        ExprTree::Lit(n) => j_obj(&[("TAG", j_str("Lit")), ("_0", n.to_string())]),
        ExprTree::Var(name) => j_obj(&[("TAG", j_str("Var")), ("_0", j_str(name))]),
        ExprTree::Neg(inner) => j_obj(&[("TAG", j_str("Neg")), ("_0", j_expr_tree(inner))]),
        ExprTree::Add(lhs, rhs) => j_obj(&[
            ("TAG", j_str("Add")),
            ("_0", j_expr_tree(lhs)),
            ("_1", j_expr_tree(rhs)),
        ]),
        ExprTree::Let { name, val, body } => j_obj(&[
            ("TAG", j_str("Let")),
            ("body", j_expr_tree(body)),
            ("name", j_str(name)),
            ("val", j_expr_tree(val)),
        ]),
    }
}

fn j_tree_node(n: &TreeNode) -> String {
    let children: Vec<String> = n.children.iter().map(j_tree_node).collect();
    j_obj(&[
        ("children", j_arr(&children)),
        ("label", j_str(&n.label)),
        ("next", j_opt(&n.next, |b| j_tree_node(b))),
    ])
}

fn j_f64_tag(x: f64) -> String {
    if x.is_nan() {
        j_str("NaN")
    } else if x.is_infinite() {
        j_str(if x.is_sign_negative() {
            "-Infinity"
        } else {
            "Infinity"
        })
    } else if x == 0.0 && x.is_sign_negative() {
        j_str("-0")
    } else {
        j_str(&format!("{:016x}", x.to_bits()))
    }
}

fn j_f32_tag(x: f32) -> String {
    if x.is_nan() {
        j_str("NaN")
    } else if x.is_infinite() {
        j_str(if x.is_sign_negative() {
            "-Infinity"
        } else {
            "Infinity"
        })
    } else if x == 0.0 && x.is_sign_negative() {
        j_str("-0")
    } else {
        j_str(&format!("{:08x}", x.to_bits()))
    }
}

fn sample_user(ok_score: bool) -> UserRecord {
    UserRecord {
        user_id: 41,
        display_name: "Ada Lovelace".to_owned(),
        account_kind: "admin".to_owned(),
        priority: Priority::High,
        home_address: Address {
            street_name: "10 Downing".to_owned(),
            postal_code: Some("SW1A".to_owned()),
            country_iso: "gb".to_owned(),
        },
        backup_address: if ok_score {
            Some(Address {
                street_name: "42 Baker".to_owned(),
                postal_code: None,
                country_iso: "uk".to_owned(),
            })
        } else {
            None
        },
        tags: vec!["math".to_owned(), "rust".to_owned()],
        score_result: if ok_score {
            Ok(90)
        } else {
            Err("stale".to_owned())
        },
    }
}

fn main() {
    let mut cases: Vec<(&str, String)> = Vec::new();

    // 1. Structs, Enums, Renaming, Results, Optionals, Raw
    let u_ok = roundtrip_user(sample_user(true));
    let u_err = roundtrip_user(sample_user(false));
    cases.push((
        "structs_roundtrip",
        j_obj(&[("okUser", j_user(&u_ok)), ("errUser", j_user(&u_err))]),
    ));

    let act1 = process_action(WorkflowAction::Idle, HttpBucket::Ok);
    let act2 = process_action(WorkflowAction::TagCode(17), HttpBucket::Redirect);
    let act3 = process_action(
        WorkflowAction::RenameField {
            old_name: "legacy".to_owned(),
            new_name: "modern".to_owned(),
            field_key: "primary_key".to_owned(),
            note: None,
        },
        HttpBucket::ClientErr,
    );
    let act4 = process_action(
        WorkflowAction::Nested(sample_user(true)),
        HttpBucket::ServerErr,
    );
    cases.push((
        "enums_actions",
        j_arr(&[
            j_arr(&[j_action(&act1.0), (act1.1 as u8).to_string()]),
            j_arr(&[j_action(&act2.0), (act2.1 as u8).to_string()]),
            j_arr(&[j_action(&act3.0), (act3.1 as u8).to_string()]),
            j_arr(&[j_action(&act4.0), (act4.1 as u8).to_string()]),
        ]),
    ));

    cases.push((
        "results_and_optionals",
        j_obj(&[
            ("divOk", checked_divide(42, 6).unwrap().to_string()),
            ("divZeroErr", j_str(&checked_divide(1, 0).unwrap_err())),
            (
                "divOverflowErr",
                j_str(&checked_divide(i32::MIN, -1).unwrap_err()),
            ),
            ("jsErrOk", j_str(&checked_js_error("  mires  ").unwrap())),
            (
                "jsErrFail",
                j_str(checked_js_error("   ").unwrap_err().message()),
            ),
            (
                "structErrOk",
                checked_structured_error(200, "fine").unwrap().to_string(),
            ),
            ("structErrFail", {
                let e = checked_structured_error(422, "bad-field").unwrap_err();
                j_obj(&[
                    ("detailMsg", j_str(&e.detail_msg)),
                    ("errorCode", e.error_code.to_string()),
                ])
            }),
            ("opt0", j_str(&optional_tail_echo("a", None, None))),
            ("opt1", j_str(&optional_tail_echo("b", Some(7), None))),
            (
                "opt2",
                j_str(&optional_tail_echo("c", Some(-3), Some(true))),
            ),
            ("rawAdd", raw_add_u32(u32::MAX, 5).to_string()),
        ]),
    ));

    // 2. Class lifecycle & Drop log parity
    clear_drop_log();
    let ledger_digest = {
        let mut l1 = Ledger::new("alpha".to_owned(), 10);
        let t1 = l1.record_entry("init", 5);
        let mut weights = HashMap::new();
        weights.insert("b".to_owned(), 3);
        weights.insert("a".to_owned(), -2);
        let t2 = l1.apply_weights(weights);
        let summary = l1.current_summary();
        let custom = l1.renamed_label();
        let final_rep = l1.into_final_report();

        let l2 = Ledger::from_seed("beta");
        let l2_summary = l2.current_summary();
        drop(l2);

        let drops: Vec<String> = take_drop_log().into_iter().map(|s| j_str(&s)).collect();
        j_obj(&[
            ("combine", Ledger::combine_totals(19, 23).to_string()),
            ("custom", j_str(&custom)),
            ("drops", j_arr(&drops)),
            ("finalRep", j_str(&final_rep)),
            ("l2Summary", j_str(&l2_summary)),
            ("summary", j_str(&summary)),
            ("t1", t1.to_string()),
            ("t2", t2.to_string()),
        ])
    };
    cases.push(("class_ledger", ledger_digest));

    // 5a. Small ints & char parity
    let small_inputs = [
        SmallInts {
            v_i8: i8::MIN,
            v_u8: 0,
            v_i16: i16::MIN,
            v_u16: 0,
            v_i32: i32::MIN,
            v_u32: 0,
            ch: '\0',
        },
        SmallInts {
            v_i8: i8::MAX,
            v_u8: u8::MAX,
            v_i16: i16::MAX,
            v_u16: u16::MAX,
            v_i32: i32::MAX,
            v_u32: u32::MAX,
            ch: '🚀',
        },
        SmallInts {
            v_i8: -1,
            v_u8: 128,
            v_i16: -1,
            v_u16: 32768,
            v_i32: -1,
            v_u32: 0x8000_0000,
            ch: 'Я',
        },
    ];
    let small_out: Vec<String> = small_inputs
        .iter()
        .map(|&inp| {
            let (echo, digest) = small_ints_parity(inp);
            j_obj(&[
                ("ch", (echo.ch as u32).to_string()),
                ("digest", j_str(&digest)),
                ("vI16", echo.v_i16.to_string()),
                ("vI32", echo.v_i32.to_string()),
                ("vI8", echo.v_i8.to_string()),
                ("vU16", echo.v_u16.to_string()),
                ("vU32", echo.v_u32.to_string()),
                ("vU8", echo.v_u8.to_string()),
            ])
        })
        .collect();
    cases.push(("small_ints", j_arr(&small_out)));

    // 5b. BigInts (i64, u64, i128, u128) parity
    let big_inputs = [
        BigInts {
            v_i64: 0,
            v_u64: 0,
            v_i128: 0,
            v_u128: 0,
        },
        BigInts {
            v_i64: -1,
            v_u64: (1u64 << 53) + 1,
            v_i128: -((1i128 << 53) + 1),
            v_u128: (1u128 << 64) + 1,
        },
        BigInts {
            v_i64: i64::MIN,
            v_u64: u64::MAX,
            v_i128: i128::MIN,
            v_u128: u128::MAX,
        },
        BigInts {
            v_i64: i64::MAX,
            v_u64: (1u64 << 63) - 1,
            v_i128: i128::MAX,
            v_u128: (1u128 << 127) - 1,
        },
    ];
    let big_out: Vec<String> = big_inputs
        .iter()
        .map(|&inp| {
            let (echo, digest) = big_ints_parity(inp);
            let arith = big_int_arith(inp.v_i128, inp.v_u128);
            j_obj(&[
                ("arithI128", j_str(&arith.0.to_string())),
                ("arithI64", j_str(&arith.2.to_string())),
                ("arithU128", j_str(&arith.1.to_string())),
                ("arithU64", j_str(&arith.3.to_string())),
                ("digest", j_str(&digest)),
                ("vI128", j_str(&echo.v_i128.to_string())),
                ("vI64", j_str(&echo.v_i64.to_string())),
                ("vU128", j_str(&echo.v_u128.to_string())),
                ("vU64", j_str(&echo.v_u64.to_string())),
            ])
        })
        .collect();
    cases.push(("big_ints", j_arr(&big_out)));

    // 5c. Floats (f32, f64) parity
    let float_inputs: [(f32, f64); 8] = [
        (0.0_f32, 0.0_f64),
        (-0.0_f32, -0.0_f64),
        (f32::NAN, f64::NAN),
        (f32::INFINITY, f64::INFINITY),
        (f32::NEG_INFINITY, f64::NEG_INFINITY),
        (f32::from_bits(1), f64::from_bits(1)), // smallest positive subnormals
        (f32::MAX, f64::MAX),
        (-123.5_f32, -9876543210.125_f64),
    ];
    let float_out: Vec<String> = float_inputs
        .iter()
        .map(|&(x32, x64)| {
            let r = float_parity(x32, x64);
            j_obj(&[
                (
                    "f32Bits",
                    if r.f32_val.is_nan() {
                        j_str("NaN")
                    } else {
                        r.f32_bits.to_string()
                    },
                ),
                ("f32Tag", j_f32_tag(r.f32_val)),
                (
                    "f64Bits",
                    if r.f64_val.is_nan() {
                        j_str("NaN")
                    } else {
                        j_str(&r.f64_bits.to_string())
                    },
                ),
                ("f64IsInfinite", j_bool(r.f64_is_infinite)),
                ("f64IsNan", j_bool(r.f64_is_nan)),
                (
                    "f64IsSignNegative",
                    if r.f64_val.is_nan() {
                        j_str("NaN")
                    } else {
                        j_bool(r.f64_is_sign_negative)
                    },
                ),
                ("f64Tag", j_f64_tag(r.f64_val)),
            ])
        })
        .collect();
    cases.push(("floats", j_arr(&float_out)));

    // 5d. Strings (owned String + &str) parity
    let string_inputs = [
        "",
        "hello world",
        "café naïve résumé",
        "Привет мир",
        "日本語テスト",
        "🚀🔥✨",
        "👨‍👩‍👧‍👦",
        "a\0b\0c",
        "__proto__",
        "constructor",
        "toString",
        "valueOf",
        "$foo",
        "hasOwnProperty",
    ];
    let str_out: Vec<String> = string_inputs
        .iter()
        .map(|&s| {
            let r_owned = string_parity(s.to_owned());
            let r_ref = str_ref_parity(s);
            assert_eq!(r_owned, r_ref);
            j_string_report(&r_owned)
        })
        .collect();
    cases.push(("strings", j_arr(&str_out)));

    // 5e. Collections (Vec<u8>, &[u8], nested Vec, large Vec, array/tuple, HashMap, BTreeMap)
    let small_bytes = vec![0u8, 1, 127, 128, 255];
    let large_bytes: Vec<u8> = (0..2048).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
    let (b_empty, b_empty_len, b_empty_hash) = bytes_vec_parity(Vec::new());
    let (b_small, b_small_len, b_small_hash) = bytes_vec_parity(small_bytes.clone());
    let (b_large, b_large_len, b_large_hash) = bytes_vec_parity(large_bytes.clone());
    let (slice_len, slice_hash) = bytes_slice_parity(&large_bytes);
    cases.push((
        "bytes_collections",
        j_obj(&[
            ("emptyHash", b_empty_hash.to_string()),
            ("emptyLen", b_empty_len.to_string()),
            ("emptyOutLen", b_empty.len().to_string()),
            ("largeHash", b_large_hash.to_string()),
            (
                "largeHead",
                j_arr(
                    &b_large[..8]
                        .iter()
                        .map(|b| b.to_string())
                        .collect::<Vec<_>>(),
                ),
            ),
            ("largeLen", b_large_len.to_string()),
            (
                "largeTail",
                j_arr(
                    &b_large[2040..]
                        .iter()
                        .map(|b| b.to_string())
                        .collect::<Vec<_>>(),
                ),
            ),
            ("sliceHash", slice_hash.to_string()),
            ("sliceLen", slice_len.to_string()),
            ("smallHash", b_small_hash.to_string()),
            ("smallLen", b_small_len.to_string()),
            (
                "smallOut",
                j_arr(&b_small.iter().map(|b| b.to_string()).collect::<Vec<_>>()),
            ),
        ]),
    ));

    let nested_in = vec![vec![], vec![-5, 0, 5], (0..1200).collect::<Vec<i32>>()];
    let (nested_out, nested_sum) = vec_nested_parity(nested_in);
    let (arr_out, tup_out) = array_and_tuple_parity([10, 20, 30, 40], (7, "pair".to_owned(), true));
    cases.push((
        "vec_array_tuple",
        j_obj(&[
            (
                "arrOut",
                j_arr(&arr_out.iter().map(|x| x.to_string()).collect::<Vec<_>>()),
            ),
            (
                "nestedLens",
                j_arr(
                    &nested_out
                        .iter()
                        .map(|r| r.len().to_string())
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "nestedRow1",
                j_arr(
                    &nested_out[1]
                        .iter()
                        .map(|x| x.to_string())
                        .collect::<Vec<_>>(),
                ),
            ),
            ("nestedRow2Tail", nested_out[2][1199].to_string()),
            ("nestedSum", j_str(&nested_sum.to_string())),
            (
                "tupOut",
                j_arr(&[j_bool(tup_out.0), j_str(&tup_out.1), tup_out.2.to_string()]),
            ),
        ]),
    ));

    // HashMap<String, i32> (special JS prototype-method property names; __proto__ is probed separately)
    let mut hm_str = HashMap::new();
    for (k, v) in [
        ("alpha", 10),
        ("constructor", 20),
        ("toString", 30),
        ("valueOf", 40),
        ("$foo", 50),
        ("hasOwnProperty", 60),
    ] {
        hm_str.insert(k.to_owned(), v);
    }
    let (hm_str_out, hm_str_keys, hm_str_sum) = hashmap_str_parity(hm_str, "alpha".to_owned(), 5);
    let hm_str_entries: Vec<String> = hm_str_keys
        .iter()
        .map(|k| j_arr(&[j_str(k), hm_str_out[k].to_string()]))
        .collect();

    // HashMap<i32, String> including 1,050 entries + negative keys
    let mut hm_i32 = HashMap::new();
    hm_i32.insert(-42, "neg".to_owned());
    for i in 0..1050 {
        hm_i32.insert(i, format!("v{i}"));
    }
    let (hm_i32_out, hm_i32_pairs) = hashmap_i32_parity(hm_i32);

    // BTreeMap<String, i32> and BTreeMap<i32, String>
    let mut bt_str = BTreeMap::new();
    for (k, v) in [
        ("zeta", 1),
        ("alpha", 2),
        ("constructor", 3),
        ("toString", 4),
    ] {
        bt_str.insert(k.to_owned(), v);
    }
    let (bt_str_entries, bt_str_sum) = btreemap_str_in_parity(bt_str);

    let mut bt_i32 = BTreeMap::new();
    for (k, v) in [(100, "c"), (-5, "a"), (0, "b")] {
        bt_i32.insert(k, v.to_owned());
    }
    let bt_i32_entries = btreemap_i32_in_parity(bt_i32.clone());

    let mut bt_str_ret_in = BTreeMap::new();
    for (k, v) in [("zeta", 1), ("alpha", 2), ("__proto__", 99)] {
        bt_str_ret_in.insert(k.to_owned(), v);
    }
    let bt_str_ret_out = btreemap_str_return_parity(bt_str_ret_in, "alpha".to_owned(), 8);
    let bt_str_ret_entries: Vec<String> = bt_str_ret_out
        .iter()
        .map(|(k, v)| j_arr(&[j_str(k), v.to_string()]))
        .collect();
    let bt_i32_ret_out = btreemap_i32_return_parity(bt_i32).expect("non-empty btreemap");
    let bt_i32_ret_entries: Vec<String> = bt_i32_ret_out
        .iter()
        .map(|(k, v)| j_arr(&[k.to_string(), j_str(v)]))
        .collect();

    cases.push((
        "maps",
        j_obj(&[
            (
                "btI32",
                j_arr(
                    &bt_i32_entries
                        .iter()
                        .map(|(k, v)| j_arr(&[k.to_string(), j_str(v)]))
                        .collect::<Vec<_>>(),
                ),
            ),
            ("btI32RetEntries", j_arr(&bt_i32_ret_entries)),
            (
                "btStrEntries",
                j_arr(
                    &bt_str_entries
                        .iter()
                        .map(|(k, v)| j_arr(&[j_str(k), v.to_string()]))
                        .collect::<Vec<_>>(),
                ),
            ),
            ("btStrRetEntries", j_arr(&bt_str_ret_entries)),
            ("btStrSum", j_str(&bt_str_sum.to_string())),
            (
                "hmI32First",
                j_arr(&[hm_i32_pairs[0].0.to_string(), j_str(&hm_i32_pairs[0].1)]),
            ),
            (
                "hmI32Last",
                j_arr(&[
                    hm_i32_pairs.last().unwrap().0.to_string(),
                    j_str(&hm_i32_pairs.last().unwrap().1),
                ]),
            ),
            ("hmI32Size", hm_i32_out.len().to_string()),
            ("hmStrEntries", j_arr(&hm_str_entries)),
            ("hmStrSum", j_str(&hm_str_sum.to_string())),
        ]),
    ));

    // 7. Multi-chunk shared state native parity
    alpha_reset();
    let s1 = alpha_push("boot", 10);
    let b1 = beta_bump(5);
    let mut cw = ChunkCounter::new("w1".to_owned(), 7);
    let step = cw.step_both(3);
    let cw_desc = cw.describe();
    drop(cw);
    let s2 = beta_summary();
    let chunk_drops: Vec<String> = beta_take_drops().into_iter().map(|s| j_str(&s)).collect();
    cases.push((
        "chunks_shared_state",
        j_obj(&[
            ("b1", b1.to_string()),
            ("cwDesc", j_str(&cw_desc)),
            ("drops", j_arr(&chunk_drops)),
            ("s1Counter", s1.shared_counter.to_string()),
            ("s2Counter", s2.shared_counter.to_string()),
            ("s2ItemCount", s2.item_count.to_string()),
            (
                "s2Items",
                j_arr(&s2.items.iter().map(|s| j_str(s)).collect::<Vec<_>>()),
            ),
            ("step", j_arr(&[step.0.to_string(), step.1.to_string()])),
        ]),
    ));

    // 8. Recursive Box<T> ADTs, Drop verification, and direct Box round-trips
    let mut deep_expr = ExprTree::Add(
        Box::new(ExprTree::Var("x".to_owned())),
        Box::new(ExprTree::Lit(7)),
    );
    for i in 0..25 {
        deep_expr = if i % 3 == 0 {
            ExprTree::Neg(Box::new(deep_expr))
        } else {
            ExprTree::Add(Box::new(ExprTree::Lit(i + 1)), Box::new(deep_expr))
        };
    }
    let deep_expr = ExprTree::Let {
        name: "x".to_owned(),
        val: Box::new(ExprTree::Lit(5)),
        body: Box::new(deep_expr),
    };
    let (expr_val, expr_echo) = eval_and_roundtrip_expr(deep_expr);

    let sample_tree = TreeNode {
        label: "root".to_owned(),
        next: Some(Box::new(TreeNode {
            label: "next-1".to_owned(),
            next: Some(Box::new(TreeNode {
                label: "next-2".to_owned(),
                next: None,
                children: Vec::new(),
            })),
            children: vec![TreeNode {
                label: "next-1-child".to_owned(),
                next: None,
                children: Vec::new(),
            }],
        })),
        children: vec![
            TreeNode {
                label: "c0".to_owned(),
                next: None,
                children: vec![TreeNode {
                    label: "c0-0".to_owned(),
                    next: None,
                    children: Vec::new(),
                }],
            },
            TreeNode {
                label: "c1".to_owned(),
                next: None,
                children: Vec::new(),
            },
        ],
    };
    let (tree_count, tree_echo) = roundtrip_tree(sample_tree);

    clear_drop_log();
    let tracked = Box::new(TrackedNode {
        tag: "root".to_owned(),
        child: Some(Box::new(TrackedNode {
            tag: "l1".to_owned(),
            child: Some(Box::new(TrackedNode {
                tag: "l2".to_owned(),
                child: Some(Box::new(TrackedNode {
                    tag: "l3".to_owned(),
                    child: Some(Box::new(TrackedNode {
                        tag: "leaf".to_owned(),
                        child: None,
                    })),
                })),
            })),
        })),
    });
    let tracked_count = consume_tracked_box(tracked);
    let tracked_drops: Vec<String> = take_drop_log().into_iter().map(|s| j_str(&s)).collect();

    let (bx_n, bx_s, bx_rec) = box_primitives_and_record(
        Box::new(-17),
        Box::new("hi".to_owned()),
        Box::new(sample_user(true)),
    );
    cases.push((
        "recursive_box_adts",
        j_obj(&[
            ("boxDirectN", bx_n.to_string()),
            ("boxDirectRec", j_user(&bx_rec)),
            ("boxDirectS", j_str(&bx_s)),
            ("exprEcho", j_expr_tree(&expr_echo)),
            ("exprVal", j_str(&expr_val.to_string())),
            ("trackedCount", tracked_count.to_string()),
            ("trackedDrops", j_arr(&tracked_drops)),
            ("treeCount", tree_count.to_string()),
            ("treeEcho", j_tree_node(&tree_echo)),
        ]),
    ));

    // 9. HashSet<T>, BTreeSet<T>, and nested struct HashSet<String> parity
    let mut hs_str_in = HashSet::new();
    for s in ["__proto__", "constructor", "rust🦀", ""] {
        hs_str_in.insert(s.to_owned());
    }
    let mut hs_str_out: Vec<String> = hashset_str_parity(hs_str_in, "extra".to_owned())
        .into_iter()
        .collect();
    hs_str_out.sort();

    let hs_i32_in: HashSet<i32> = [-10, 0, 7, 42].into_iter().collect();
    let mut hs_i32_out: Vec<i32> = hashset_i32_parity(hs_i32_in).into_iter().collect();
    hs_i32_out.sort();

    let mut bt_set_str_in = BTreeSet::new();
    for s in ["zeta", "__proto__", "alpha", "🦀"] {
        bt_set_str_in.insert(s.to_owned());
    }
    let bt_set_str_out: Vec<String> = btreeset_str_parity(bt_set_str_in, "beta".to_owned())
        .expect("non-empty btreeset")
        .into_iter()
        .collect();
    let bt_set_str_empty_err = btreeset_str_parity(BTreeSet::new(), "x".to_owned()).unwrap_err();

    let bt_set_i32_in: BTreeSet<i32> = [50, -5, 0, 12].into_iter().collect();
    let bt_set_i32_out: Vec<i32> = btreeset_i32_parity(bt_set_i32_in).into_iter().collect();

    let bag = build_tag_bag("ada".to_owned(), vec!["ts".to_owned(), "🦀".to_owned()]);
    let mut bag_tags: Vec<String> = bag.tags.into_iter().collect();
    bag_tags.sort();

    cases.push((
        "sets",
        j_obj(&[
            (
                "btI32",
                j_arr(
                    &bt_set_i32_out
                        .iter()
                        .map(|x| x.to_string())
                        .collect::<Vec<_>>(),
                ),
            ),
            (
                "btStr",
                j_arr(&bt_set_str_out.iter().map(|s| j_str(s)).collect::<Vec<_>>()),
            ),
            ("btStrEmptyErr", j_str(&bt_set_str_empty_err)),
            (
                "hsI32",
                j_arr(&hs_i32_out.iter().map(|x| x.to_string()).collect::<Vec<_>>()),
            ),
            (
                "hsStr",
                j_arr(&hs_str_out.iter().map(|s| j_str(s)).collect::<Vec<_>>()),
            ),
            ("tagBagOwner", j_str(&bag.owner)),
            (
                "tagBagTags",
                j_arr(&bag_tags.iter().map(|s| j_str(s)).collect::<Vec<_>>()),
            ),
        ]),
    ));

    println!("{}", j_obj(&cases));
}
