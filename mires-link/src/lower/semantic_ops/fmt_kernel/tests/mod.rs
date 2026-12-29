mod dyn_write;
mod inlined_fmt;

use super::template::{
    decode_template, ALIGN_UNKNOWN, ALTERNATE_FLAG, DEFAULT_FILL, DEFAULT_FLAGS, PRECISION_FLAG,
    SIGN_AWARE_ZERO_PAD_FLAG, SIGN_PLUS_FLAG, WIDTH_FLAG,
};
use super::PlaceholderSpec;

#[test]
fn the_default_template_encoding_decodes_to_v1_pieces() {
    assert_eq!(
        decode_template(b"\x02x=\xc0\0").unwrap(),
        (
            vec!["x=".to_owned(), String::new()],
            vec![PlaceholderSpec::default()]
        )
    );
    assert_eq!(
        decode_template(b"\xc0\x02px\0").unwrap(),
        (
            vec![String::new(), "px".to_owned()],
            vec![PlaceholderSpec::default()]
        )
    );
    assert_eq!(
        decode_template(b"\x05item:\xc0\x01:\xc0\0").unwrap(),
        (
            vec!["item:".to_owned(), ":".to_owned(), String::new()],
            vec![PlaceholderSpec::default(), PlaceholderSpec::default()]
        )
    );
    assert_eq!(
        decode_template(&[0]).unwrap(),
        (vec![String::new()], Vec::new())
    );
    // Truncated or malformed templates decline.
    assert!(decode_template(&[0xc1, 0]).is_none());
    assert!(decode_template(b"\x02x=").is_none());
}

#[test]
fn extended_template_decodes_precision_hex_zero_pad_and_declines_unsupported() {
    // `{:.3}`: header = 0xC0 | 1 (flags) | 4 (precision) = 0xC5
    let mut prec3 = vec![0xc5];
    prec3.extend_from_slice(&(DEFAULT_FILL | ALIGN_UNKNOWN | PRECISION_FLAG).to_le_bytes());
    prec3.extend_from_slice(&3u16.to_le_bytes());
    prec3.push(0);
    assert_eq!(
        decode_template(&prec3).unwrap(),
        (
            vec![String::new(), String::new()],
            vec![PlaceholderSpec {
                precision: Some(3),
                ..PlaceholderSpec::default()
            }]
        )
    );

    // `{:#08x}`: header = 0xC0 | 1 (flags) | 2 (width) = 0xC3
    let mut hex08 = vec![0xc3];
    hex08.extend_from_slice(
        &(DEFAULT_FILL | ALIGN_UNKNOWN | ALTERNATE_FLAG | SIGN_AWARE_ZERO_PAD_FLAG | WIDTH_FLAG)
            .to_le_bytes(),
    );
    hex08.extend_from_slice(&8u16.to_le_bytes());
    hex08.push(0);
    assert_eq!(
        decode_template(&hex08).unwrap(),
        (
            vec![String::new(), String::new()],
            vec![PlaceholderSpec {
                alternate: true,
                zero_pad: true,
                width: Some(8),
                ..PlaceholderSpec::default()
            }]
        )
    );

    // `{:+05}`: sign_plus + zero_pad + width
    let mut dec_plus = vec![0xc3];
    dec_plus.extend_from_slice(
        &(DEFAULT_FILL | ALIGN_UNKNOWN | SIGN_PLUS_FLAG | SIGN_AWARE_ZERO_PAD_FLAG | WIDTH_FLAG)
            .to_le_bytes(),
    );
    dec_plus.extend_from_slice(&5u16.to_le_bytes());
    dec_plus.push(0);
    assert_eq!(
        decode_template(&dec_plus).unwrap(),
        (
            vec![String::new(), String::new()],
            vec![PlaceholderSpec {
                sign_plus: true,
                zero_pad: true,
                width: Some(5),
                ..PlaceholderSpec::default()
            }]
        )
    );

    // Explicit arg_index (bit 3 = 0x08), indirect width (0x10), indirect precision (0x20) decline.
    assert!(decode_template(&[0xc8, 0, 0, 0]).is_none());
    assert!(decode_template(&[0xd2, 0, 0, 0]).is_none());
    assert!(decode_template(&[0xe4, 0, 0, 0]).is_none());

    // Custom fill char declines.
    let mut custom_fill = vec![0xc3];
    custom_fill.extend_from_slice(&('*' as u32 | ALIGN_UNKNOWN | WIDTH_FLAG).to_le_bytes());
    custom_fill.extend_from_slice(&4u16.to_le_bytes());
    custom_fill.push(0);
    assert!(decode_template(&custom_fill).is_none());

    // Explicit alignment (ALIGN_LEFT = 0 << 29) declines.
    let mut explicit_align = vec![0xc3];
    explicit_align.extend_from_slice(&(DEFAULT_FILL | WIDTH_FLAG).to_le_bytes());
    explicit_align.extend_from_slice(&4u16.to_le_bytes());
    explicit_align.push(0);
    assert!(decode_template(&explicit_align).is_none());
}

#[test]
fn decode_template_accepts_elided_zero_precision_and_zero_width() {
    let mut bytes = vec![0xc1];
    bytes.extend_from_slice(&(DEFAULT_FLAGS | PRECISION_FLAG).to_le_bytes());
    bytes.push(0xc1);
    bytes.extend_from_slice(&(DEFAULT_FLAGS | WIDTH_FLAG | PRECISION_FLAG).to_le_bytes());
    bytes.push(0);

    let (pieces, specs) = decode_template(&bytes).expect("elided zero width/precision");
    assert_eq!(pieces, vec!["", "", ""]);
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].width, None);
    assert_eq!(specs[0].precision, Some(0));
    assert_eq!(specs[1].width, Some(0));
    assert_eq!(specs[1].precision, Some(0));
}

struct OverlayFmtSyms {
    new_display: crate::jir::interns::StrId,
    args_new: crate::jir::interns::StrId,
    format: crate::jir::interns::StrId,
}

fn overlay_item_id(local_hash: u64) -> crate::jir::semantic::ItemId {
    crate::jir::semantic::ItemId {
        definition: crate::jir::semantic::DefinitionId {
            crate_id: 1,
            local_hash,
        },
        instantiation: 0,
    }
}

fn build_overlay_fmt_interns() -> (crate::jir::interns::Interns, OverlayFmtSyms) {
    use crate::jir::interns::Interns;
    use crate::jir::semantic::DefinitionId;
    use crate::jir::types::{
        AdtKind, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
        StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::index_vec::IndexVec;

    let mk_td = |id: TypeId, kind: TypeKind, size: u64| {
        let is_indirect = matches!(kind, TypeKind::Adt { .. } | TypeKind::Array { .. });
        let shape = match &kind {
            TypeKind::Integer { signed, width } => JsShape::Int(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => JsShape::Plain,
        };
        let mut js = JsFacts::plain(id);
        js.is_indirect = is_indirect;
        js.needs_clone = is_indirect;
        js.shape = shape;
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js,
        }
    };
    let mk_struct = |hash: u64, name| TypeKind::Adt {
        def: DefinitionId {
            crate_id: 1,
            local_hash: hash,
        },
        args: vec![],
        abi: NominalAbi::Rust,
        boundary: PinnedBoundary::None,
        kind: AdtKind::Struct {
            name,
            fields: IndexVec::new(),
            meta: StructMeta::default(),
        },
    };

    let mut interns = Interns::new();
    let s_str_name = interns.intern_str("String");
    let s_arg_name = interns.intern_str("Argument");
    let s_args_name = interns.intern_str("Arguments");
    let syms = OverlayFmtSyms {
        new_display: interns.intern_str("core$fmt$rt$Argument$new_display$h1"),
        args_new: interns.intern_str("core$fmt$Arguments$new$h1"),
        format: interns.intern_str("alloc$fmt$format$h1"),
    };

    interns
        .types
        .insert(mk_td(TypeId(0), TypeKind::Tuple(vec![]), 0));
    interns.types.insert(mk_td(
        TypeId(1),
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    ));
    interns.types.insert(mk_td(
        TypeId(2),
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
    ));
    interns.types.insert(mk_td(
        TypeId(3),
        TypeKind::Reference {
            pointee: TypeId(2),
            mutable: false,
        },
        4,
    ));
    interns
        .types
        .insert(mk_td(TypeId(4), mk_struct(10, s_arg_name), 8));
    interns.types.insert(mk_td(
        TypeId(5),
        TypeKind::Array {
            element: TypeId(4),
            length: 1,
        },
        8,
    ));
    interns.types.insert(mk_td(
        TypeId(6),
        TypeKind::Reference {
            pointee: TypeId(5),
            mutable: false,
        },
        4,
    ));
    interns.types.insert(mk_td(
        TypeId(7),
        TypeKind::Array {
            element: TypeId(1),
            length: 5,
        },
        5,
    ));
    interns
        .types
        .insert(mk_td(TypeId(8), mk_struct(11, s_args_name), 8));
    let mut string_td = mk_td(TypeId(9), mk_struct(12, s_str_name), 12);
    string_td.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    interns.types.insert(string_td);
    (interns, syms)
}

fn build_overlay_fmt_func(
    fn_item: crate::jir::semantic::ItemId,
    interns: &crate::jir::interns::Interns,
    syms: &OverlayFmtSyms,
) -> crate::jir::repr::VerifiedFunc<crate::jir::repr::PreAbi> {
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{
        Carrier, CellDef, CellId, Func, Op, OpKind, RBlock, RCallee, RTerm, Root, ValueDef, ValueId,
    };
    use crate::jir::semantic::{
        AbiSignature, CallSemantic, ConstTree, Signature, StandardOperation,
    };
    use crate::jir::types::TypeId;
    use mires_object::index_vec::IndexVec;

    let mut vals = Vec::new();
    let mut add = |ty: TypeId| {
        let id = ValueId(vals.len() as u32);
        vals.push(ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        id
    };
    let (v_x, v_ref_x, v_arg) = (add(TypeId(2)), add(TypeId(3)), add(TypeId(4)));
    let (v_arr, v_ref_arr, v_tmpl) = (add(TypeId(5)), add(TypeId(6)), add(TypeId(7)));
    let (v_args, v_res) = (add(TypeId(8)), add(TypeId(9)));
    let op = |result, kind| Op {
        result,
        origin: OriginId(0),
        kind,
    };
    Func {
        item: fn_item,
        sig: Signature {
            arguments: vec![TypeId(2)],
            result: TypeId(9),
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::from(vec![CellDef {
            ty: TypeId(2),
            origin: OriginId(0),
            boxed: false,
            preserve_identity: false,
        }]),
        values: IndexVec::from(vals),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![v_x],
            plain_ops: vec![
                op(None, OpKind::CellAlloc(CellId(0))),
                op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: v_x,
                    },
                ),
                op(
                    Some(v_ref_x),
                    OpKind::BorrowView {
                        root: Root::Cell(CellId(0)),
                        path: vec![],
                        mutable: false,
                    },
                ),
                op(
                    Some(v_arg),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: overlay_item_id(100),
                            link_name: syms.new_display,
                        },
                        args: vec![v_ref_x],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                op(
                    Some(v_arr),
                    OpKind::Aggregate {
                        ty: TypeId(5),
                        variant: 0,
                        active_field: None,
                        fields: vec![v_arg],
                    },
                ),
                op(
                    Some(v_ref_arr),
                    OpKind::BorrowView {
                        root: Root::Value(v_arr),
                        path: vec![],
                        mutable: false,
                    },
                ),
                op(
                    Some(v_tmpl),
                    OpKind::Const(ConstTree::Aggregate(
                        [2u128, b'x' as u128, b'=' as u128, 0xc0, 0]
                            .into_iter()
                            .map(|bits| ConstTree::Scalar {
                                bits,
                                width: crate::jir::types::IntWidth::W8,
                            })
                            .collect(),
                    )),
                ),
                op(
                    Some(v_args),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: overlay_item_id(101),
                            link_name: syms.args_new,
                        },
                        args: vec![v_tmpl, v_ref_arr],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                op(
                    Some(v_res),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: overlay_item_id(102),
                            link_name: syms.format,
                        },
                        args: vec![v_args],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
                    },
                ),
            ],
            term: RTerm::Return(Some(v_res)),
        }]),
    }
    .into_verified::<crate::jir::repr::PreAbi>(&interns.types)
    .expect("verify fmt func")
}

fn build_overlay_fmt_fixture() -> (
    crate::jir::interns::Interns,
    std::collections::BTreeMap<mires_object::item::JsName, crate::item::LinkItem>,
    crate::lower::js::host::ItemIndex,
    crate::jir::repr::VerifiedFunc<crate::jir::repr::PreAbi>,
    crate::jir::repr::VerifiedFunc<crate::jir::repr::PreAbi>,
) {
    use crate::item::{LinkItem, Linkage as ItemLinkage};
    use crate::jir::interns::Interns;
    use crate::jir::semantic::{
        AbiSignature, Body, BodySemantic, FnBody, ItemId, Signature, StandardOperation,
    };
    use crate::jir::types::TypeId;
    use crate::lower::js::host::{ItemEntry, ItemIndex};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemKind, JsName};
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    let (interns, syms) = build_overlay_fmt_interns();
    let mk_link_item = |sym: &str, item_id: ItemId, ins: Interns| {
        let body = Body::Function(FnBody {
            item: item_id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![],
                result: TypeId(0),
                abi: AbiSignature::default(),
            },
        });
        let jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(JsName::from(sym), Some(item_id)),
            body,
            crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
            Arc::new(ins),
        );
        LinkItem {
            name: JsName::new(sym.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: sym.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        }
    };

    let mut table = BTreeMap::new();
    // `fn_post_inline` has stale/empty interns in `table` (simulating pre-inline global table).
    table.insert(
        JsName::new("fn_post_inline".to_owned()),
        mk_link_item("fn_post_inline", overlay_item_id(200), Interns::new()),
    );
    // `fn_table_interns` keeps up-to-date interns directly in `table` (absent from overlay).
    table.insert(
        JsName::new("fn_table_interns".to_owned()),
        mk_link_item("fn_table_interns", overlay_item_id(201), interns.clone()),
    );

    let mut items = ItemIndex::new();
    for (id, sym, std_op, is_core) in [
        (
            overlay_item_id(100),
            "core$fmt$rt$Argument$new_display$h1",
            StandardOperation::FormatArgumentNewDisplay,
            true,
        ),
        (
            overlay_item_id(101),
            "core$fmt$Arguments$new$h1",
            StandardOperation::FormatArgsNew,
            true,
        ),
        (
            overlay_item_id(102),
            "alloc$fmt$format$h1",
            StandardOperation::FormatArgsToString,
            false,
        ),
    ] {
        items.insert(
            id,
            ItemEntry {
                name: sym.to_owned(),
                params: Some(1),
                result: None,
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core,
                is_zst_closure_receiver: false,
                standard: Some(std_op),
            },
        );
    }

    let f_overlay = build_overlay_fmt_func(overlay_item_id(200), &interns, &syms);
    let f_fallback = build_overlay_fmt_func(overlay_item_id(201), &interns, &syms);
    (interns, table, items, f_overlay, f_fallback)
}

#[test]
fn commit_universal_native_string_sites_with_interns_uses_overlay_and_falls_back() {
    use super::{
        commit_universal_native_string_sites, commit_universal_native_string_sites_with_interns,
    };
    use crate::jir::repr::{Carrier, OpKind, RCallee};
    use crate::jir::semantic::{CallSemantic, StandardOperation};
    use mires_object::item::JsName;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    let (interns, table, items, f_overlay, f_fallback) = build_overlay_fmt_fixture();
    let name_overlay = JsName::new("fn_post_inline".to_owned());
    let name_fallback = JsName::new("fn_table_interns".to_owned());
    // `live` contains ONLY the partition functions (NOT stdlib fmt machinery items).
    let live: BTreeSet<JsName> = [name_overlay.clone(), name_fallback.clone()]
        .into_iter()
        .collect();

    // Without overlay, `fn_post_inline` cannot prove against stale `table` interns while
    // `fn_table_interns` commits cleanly.
    let mut funcs_no_overlay = BTreeMap::new();
    funcs_no_overlay.insert(name_overlay.clone(), Ok(f_overlay.clone()));
    funcs_no_overlay.insert(name_fallback.clone(), Ok(f_fallback.clone()));
    let touched_no_overlay = commit_universal_native_string_sites(
        &table,
        &mut funcs_no_overlay,
        &live,
        &BTreeSet::new(),
        &items,
    );
    assert!(!touched_no_overlay.contains(&name_overlay));
    assert!(touched_no_overlay.contains(&name_fallback));

    // With `part_interns` overlay for `fn_post_inline`, BOTH functions commit cleanly without
    // mutating `table`.
    let mut funcs_with_overlay = BTreeMap::new();
    funcs_with_overlay.insert(name_overlay.clone(), Ok(f_overlay));
    funcs_with_overlay.insert(name_fallback.clone(), Ok(f_fallback));
    let mut part_interns = BTreeMap::new();
    part_interns.insert(name_overlay.clone(), Arc::new(interns));

    let touched_overlay = commit_universal_native_string_sites_with_interns(
        &table,
        &mut funcs_with_overlay,
        &live,
        &BTreeSet::new(),
        &items,
        &part_interns,
    );
    assert_eq!(touched_overlay, live);
    for fname in [&name_overlay, &name_fallback] {
        let f = funcs_with_overlay[fname].as_ref().expect("verified func");
        assert!(
            f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| matches!(
                op.kind,
                OpKind::Call {
                    callee: RCallee::Nop,
                    semantic: CallSemantic::Standard(StandardOperation::FormatArgsNew),
                    ..
                }
            )),
            "{fname} must rewrite Arguments::new to RCallee::Nop"
        );
        assert!(
            f.values.iter().any(|val| val.carrier == Carrier::FmtKernel),
            "{fname} must stamp Carrier::FmtKernel"
        );
    }
}
