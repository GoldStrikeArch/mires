//! Unit tests: every supported operation lowered at every legal carrier against its expected
//! spelling, the registry table, and the string and vec `Convert` adapters over a
//! hand-built canonical `String`/`Vec` type tree.

#![allow(
    clippy::too_many_lines,
    reason = "unit tests construct full semantic-op type tables inline"
)]

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::Carrier;
use crate::jir::semantic::{AbiSignature, BodySemantic, InlineHint, Signature, StandardOperation};
use crate::jir::types::{
    EnumMeta, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape,
    LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor, TypeId,
    TypeKind, VariantDescriptor, VariantIdx,
};
use crate::jsast;
use mires_object::index_vec::IndexVec;

use super::*;

const UNIT: TypeId = TypeId(1);
const U8: TypeId = TypeId(2);
const USIZE: TypeId = TypeId(3);
const BOOL: TypeId = TypeId(4);
const CHAR: TypeId = TypeId(5);
const I32: TypeId = TypeId(6);
const F64: TypeId = TypeId(7);
const STR: TypeId = TypeId(8);
const STR_REF: TypeId = TypeId(9);
const STRING: TypeId = TypeId(10);
const STRING_REF: TypeId = TypeId(11);
const STRING_MUT: TypeId = TypeId(12);
const VEC_U8: TypeId = TypeId(13);
const RAW_VEC: TypeId = TypeId(14);
const RAW_VEC_INNER: TypeId = TypeId(15);
const UNIQUE_U8: TypeId = TypeId(16);
const CAP: TypeId = TypeId(17);
const RAW_U8: TypeId = TypeId(18);
const ALLOC_ZST: TypeId = TypeId(19);
const MARKER_ZST: TypeId = TypeId(20);
const FMT_ERROR: TypeId = TypeId(21);
const FMT_RESULT: TypeId = TypeId(22);
const ARGUMENTS: TypeId = TypeId(23);
const ARGUMENT: TypeId = TypeId(24);
const F64_REF: TypeId = TypeId(25);
const I32_REF: TypeId = TypeId(26);
const BOOL_REF: TypeId = TypeId(27);
const CHAR_REF: TypeId = TypeId(28);
const PIECES_REF: TypeId = TypeId(29);
const ARGS_REF: TypeId = TypeId(30);
const U32: TypeId = TypeId(31);
const VEC_U32: TypeId = TypeId(32);
const VEC_U32_REF: TypeId = TypeId(33);
const VEC_U32_MUT: TypeId = TypeId(34);
const SLICE_U32: TypeId = TypeId(35);
const SLICE_REF: TypeId = TypeId(36);
const SLICE_MUT: TypeId = TypeId(37);
const U32_REF: TypeId = TypeId(38);
const U32_MUT: TypeId = TypeId(39);
const DROPPY: TypeId = TypeId(40);
const VEC_DROPPY: TypeId = TypeId(41);
const VEC_DROPPY_MUT: TypeId = TypeId(42);
const OWN_DROP: TypeId = TypeId(43);
const VEC_OWN_DROP: TypeId = TypeId(44);
const VEC_OWN_DROP_MUT: TypeId = TypeId(45);
const VEC_ZST: TypeId = TypeId(46);
const HOLDER: TypeId = TypeId(47);
const BOX_U32: TypeId = TypeId(48);
const BOX_U32_MUT: TypeId = TypeId(49);
const BOX_DROPPY: TypeId = TypeId(50);
const BOX_DROPPY_MUT: TypeId = TypeId(51);
const BOX_OWN_DROP: TypeId = TypeId(52);
const BOX_OWN_DROP_MUT: TypeId = TypeId(53);
const VEC_DROPPY_REF: TypeId = TypeId(54);
const DROPPY_REF: TypeId = TypeId(55);
const OPTION_U32: TypeId = TypeId(90);
const RANGE_USIZE: TypeId = TypeId(91);
const ARR_U32_3: TypeId = TypeId(92);
const BOX_ARR_U32_3: TypeId = TypeId(93);
const RAW_U32_CONST: TypeId = TypeId(94);
const RAW_U32_MUT: TypeId = TypeId(95);
const SLICE_ITER_U32: TypeId = TypeId(96);
const SLICE_ITER_MUT_U32: TypeId = TypeId(97);

fn descriptor(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap()),
        js: JsFacts::plain(id),
    }
}

fn int(id: TypeId, signed: bool, bits: u32) -> TypeDescriptor {
    let width = IntWidth::from_bits(bits).unwrap();
    let mut d = descriptor(
        id,
        TypeKind::Integer { signed, width },
        u64::from(width.bytes()),
    );
    d.js.shape = JsShape::Int(IntFacts { signed, width });
    d.js.byte_element = width == IntWidth::W8 && !signed;
    d
}

fn reference(id: TypeId, pointee: TypeId, mutable: bool) -> TypeDescriptor {
    descriptor(
        id,
        TypeKind::Reference { pointee, mutable },
        4, // The producer's 32-bit pointer target: what the capacity limits derive from.
    )
}

fn def_id(n: u64) -> crate::jir::semantic::DefinitionId {
    crate::jir::semantic::DefinitionId {
        crate_id: 1,
        local_hash: n,
    }
}

fn field(interns: &mut Interns, name: &str, ty: TypeId) -> FieldDescriptor {
    FieldDescriptor {
        key: FieldKey::Name(interns.intern_str(name)),
        ty,
        offset: 0,
    }
}

fn strukt(
    interns: &mut Interns,
    id: TypeId,
    name: &str,
    fields: Vec<FieldDescriptor>,
    size: u64,
) -> TypeDescriptor {
    let mut d = descriptor(
        id,
        TypeKind::Adt {
            def: def_id(id.0 as u64),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: interns.intern_str(name),
                fields: IndexVec::from(fields),
                meta: StructMeta::default(),
            },
        },
        size,
    );
    d.js.is_indirect = true;
    d
}

/// The canonical type tree the string cluster and the adapters read: the primitives, `&str`,
/// the baseline `String { vec: Vec<u8> { buf: RawVec { inner: { ptr, cap, alloc }, _marker },
/// len } }`, and the `Result<(), fmt::Error>` of the `fmt::Write` sinks.
fn table() -> (TypeTable, Interns) {
    let mut interns = Interns::new();
    let mut table = TypeTable::new();
    let put = |d: TypeDescriptor, table: &mut TypeTable| assert!(table.insert(d));

    put(descriptor(UNIT, TypeKind::Tuple(Vec::new()), 0), &mut table);
    put(int(U8, false, 8), &mut table);
    put(int(USIZE, false, 32), &mut table);
    put(descriptor(BOOL, TypeKind::Bool, 1), &mut table);
    put(descriptor(CHAR, TypeKind::Char, 4), &mut table);
    put(int(I32, true, 32), &mut table);
    put(
        descriptor(
            F64,
            TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            8,
        ),
        &mut table,
    );
    let mut str_desc = descriptor(STR, TypeKind::Str, 0);
    str_desc.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    put(str_desc, &mut table);
    put(reference(STR_REF, STR, false), &mut table);
    put(reference(STRING_REF, STRING, false), &mut table);
    put(reference(STRING_MUT, STRING, true), &mut table);
    put(reference(F64_REF, F64, false), &mut table);
    put(reference(I32_REF, I32, false), &mut table);
    put(reference(BOOL_REF, BOOL, false), &mut table);
    put(reference(CHAR_REF, CHAR, false), &mut table);
    put(reference(PIECES_REF, STR_REF, false), &mut table);
    put(reference(ARGS_REF, ARGUMENT, false), &mut table);

    // The raw-parts chain, transparent wrappers peeled the way the producer records them.
    put(
        descriptor(
            RAW_U8,
            TypeKind::RawPointer {
                pointee: U8,
                mutable: false,
            },
            4,
        ),
        &mut table,
    );
    let mut unique = strukt(&mut interns, UNIQUE_U8, "Unique", Vec::new(), 4);
    unique.js.peeled = RAW_U8;
    put(unique, &mut table);
    let mut cap = strukt(&mut interns, CAP, "Cap", Vec::new(), 4);
    cap.js.peeled = USIZE;
    put(cap, &mut table);
    let alloc = strukt(&mut interns, ALLOC_ZST, "Global", Vec::new(), 0);
    put(alloc, &mut table);
    let marker = strukt(&mut interns, MARKER_ZST, "PhantomData", Vec::new(), 0);
    put(marker, &mut table);

    let inner_fields = vec![
        field(&mut interns, "ptr", UNIQUE_U8),
        field(&mut interns, "cap", CAP),
        field(&mut interns, "alloc", ALLOC_ZST),
    ];
    put(
        strukt(&mut interns, RAW_VEC_INNER, "RawVecInner", inner_fields, 8),
        &mut table,
    );
    let raw_vec_fields = vec![
        field(&mut interns, "inner", RAW_VEC_INNER),
        field(&mut interns, "_marker", MARKER_ZST),
    ];
    put(
        strukt(&mut interns, RAW_VEC, "RawVec", raw_vec_fields, 8),
        &mut table,
    );
    let vec_fields = vec![
        field(&mut interns, "buf", RAW_VEC),
        field(&mut interns, "len", USIZE),
    ];
    let mut vec_u8 = strukt(&mut interns, VEC_U8, "Vec", vec_fields, 12);
    if let TypeKind::Adt { args, .. } = &mut vec_u8.kind {
        *args = vec![U8, ALLOC_ZST];
    }
    vec_u8.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
    put(vec_u8, &mut table);
    let string_fields = vec![field(&mut interns, "vec", VEC_U8)];
    let mut string = strukt(&mut interns, STRING, "String", string_fields, 12);
    string.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    put(string, &mut table);

    // `Result<(), fmt::Error>` with its language-item `Ok` marking and direct one-byte tag.
    let fmt_error = strukt(&mut interns, FMT_ERROR, "Error", Vec::new(), 0);
    put(fmt_error, &mut table);
    let ok = VariantDescriptor {
        name: interns.intern_str("Ok"),
        fields: IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: UNIT,
            offset: 0,
        }]),
        logical_discr: 0,
    };
    let err = VariantDescriptor {
        name: interns.intern_str("Err"),
        fields: IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: FMT_ERROR,
            offset: 0,
        }]),
        logical_discr: 1,
    };
    let mut result = descriptor(
        FMT_RESULT,
        TypeKind::Adt {
            def: def_id(FMT_RESULT.0 as u64),
            args: vec![UNIT, FMT_ERROR],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![ok, err]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        1,
    );
    result.js.is_indirect = true;
    put(result, &mut table);

    // Opaque-enough stand-ins for `fmt::Arguments` and `fmt::rt::Argument`.
    put(
        strukt(&mut interns, ARGUMENTS, "Arguments", Vec::new(), 12),
        &mut table,
    );
    put(
        strukt(&mut interns, ARGUMENT, "Argument", Vec::new(), 8),
        &mut table,
    );

    // The vec cluster: `Vec<u32>` over the same raw-parts chain, its references, its slices, and
    // two drop-shaped elements — one structural (needs drop, no destructor of its own) and one
    // with a custom destructor.
    put(int(U32, false, 32), &mut table);
    let vec_of = |interns: &mut Interns, id: TypeId, name: &str, element: TypeId| {
        let fields = vec![field(interns, "buf", RAW_VEC), field(interns, "len", USIZE)];
        let mut vector = strukt(interns, id, name, fields, 12);
        if let TypeKind::Adt { args, .. } = &mut vector.kind {
            *args = vec![element, ALLOC_ZST];
        }
        vector.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
        vector
    };
    put(vec_of(&mut interns, VEC_U32, "Vec", U32), &mut table);
    put(reference(VEC_U32_REF, VEC_U32, false), &mut table);
    put(reference(VEC_U32_MUT, VEC_U32, true), &mut table);
    let mut slice = descriptor(SLICE_U32, TypeKind::Slice(U32), 0);
    slice.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    put(slice, &mut table);
    put(reference(SLICE_REF, SLICE_U32, false), &mut table);
    put(reference(SLICE_MUT, SLICE_U32, true), &mut table);
    put(reference(U32_REF, U32, false), &mut table);
    put(reference(U32_MUT, U32, true), &mut table);

    let mut droppy = strukt(&mut interns, DROPPY, "Droppy", Vec::new(), 12);
    droppy.layout.drop = mires_object::jir::types::DropKind::Structural;
    put(droppy, &mut table);
    let mut vec_droppy = vec_of(&mut interns, VEC_DROPPY, "Vec", DROPPY);
    vec_droppy.layout.drop = mires_object::jir::types::DropKind::Structural;
    put(vec_droppy, &mut table);
    put(reference(VEC_DROPPY_REF, VEC_DROPPY, false), &mut table);
    put(reference(VEC_DROPPY_MUT, VEC_DROPPY, true), &mut table);
    put(reference(DROPPY_REF, DROPPY, false), &mut table);
    let mut own_drop = strukt(&mut interns, OWN_DROP, "OwnDrop", Vec::new(), 12);
    own_drop.layout.drop = mires_object::jir::types::DropKind::Own;
    put(own_drop, &mut table);
    put(
        vec_of(&mut interns, VEC_OWN_DROP, "Vec", OWN_DROP),
        &mut table,
    );
    put(reference(VEC_OWN_DROP_MUT, VEC_OWN_DROP, true), &mut table);
    put(vec_of(&mut interns, VEC_ZST, "Vec", MARKER_ZST), &mut table);

    let box_of = |interns: &mut Interns, id: TypeId, pointee: TypeId| {
        let mut boxed = strukt(interns, id, "Box", Vec::new(), 4);
        if let TypeKind::Adt { args, .. } = &mut boxed.kind {
            *args = vec![pointee, ALLOC_ZST];
        }
        boxed.layout.drop = mires_object::jir::types::DropKind::Own;
        boxed.struct_meta_mut().unwrap().candidate = StructCandidate::Box(HeapAllocator::Global);
        boxed
    };
    put(box_of(&mut interns, BOX_U32, U32), &mut table);
    put(reference(BOX_U32_MUT, BOX_U32, true), &mut table);
    put(box_of(&mut interns, BOX_DROPPY, DROPPY), &mut table);
    put(reference(BOX_DROPPY_MUT, BOX_DROPPY, true), &mut table);
    put(box_of(&mut interns, BOX_OWN_DROP, OWN_DROP), &mut table);
    put(reference(BOX_OWN_DROP_MUT, BOX_OWN_DROP, true), &mut table);
    let holder_fields = vec![
        field(&mut interns, "first", VEC_DROPPY),
        field(&mut interns, "second", DROPPY),
    ];
    let mut holder = strukt(&mut interns, HOLDER, "Holder", holder_fields, 24);
    holder.layout.drop = mires_object::jir::types::DropKind::Structural;
    put(holder, &mut table);

    let none_name = interns.intern_str("None");
    let some_name = interns.intern_str("Some");
    let mut opt_u32 = descriptor(
        OPTION_U32,
        TypeKind::Adt {
            def: crate::jir::semantic::DefinitionId {
                crate_id: 1,
                local_hash: OPTION_U32.0 as u64,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: IndexVec::from(vec![field(&mut interns, "_0", U32)]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
    );
    opt_u32.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    put(opt_u32, &mut table);

    let range_fields = vec![
        field(&mut interns, "start", USIZE),
        field(&mut interns, "end", USIZE),
    ];
    put(
        strukt(&mut interns, RANGE_USIZE, "Range", range_fields, 8),
        &mut table,
    );

    put(
        descriptor(
            ARR_U32_3,
            TypeKind::Array {
                element: U32,
                length: 3,
            },
            12,
        ),
        &mut table,
    );
    put(box_of(&mut interns, BOX_ARR_U32_3, ARR_U32_3), &mut table);
    put(
        descriptor(
            RAW_U32_CONST,
            TypeKind::RawPointer {
                pointee: U32,
                mutable: false,
            },
            4,
        ),
        &mut table,
    );
    put(
        descriptor(
            RAW_U32_MUT,
            TypeKind::RawPointer {
                pointee: U32,
                mutable: true,
            },
            4,
        ),
        &mut table,
    );
    let iter_fields = vec![
        field(&mut interns, "ptr", RAW_U32_CONST),
        field(&mut interns, "end_or_len", RAW_U32_CONST),
        field(&mut interns, "_marker", MARKER_ZST),
    ];
    let mut iter_desc = strukt(&mut interns, SLICE_ITER_U32, "Iter", iter_fields, 8);
    iter_desc.struct_meta_mut().unwrap().iterator = crate::jir::types::IteratorIdentity::Slice;
    put(iter_desc, &mut table);
    let iter_mut_fields = vec![
        field(&mut interns, "ptr", RAW_U32_CONST),
        field(&mut interns, "end_or_len", RAW_U32_MUT),
        field(&mut interns, "_marker", MARKER_ZST),
    ];
    let mut iter_mut_desc = strukt(
        &mut interns,
        SLICE_ITER_MUT_U32,
        "IterMut",
        iter_mut_fields,
        8,
    );
    iter_mut_desc.struct_meta_mut().unwrap().iterator =
        crate::jir::types::IteratorIdentity::SliceMut;
    put(iter_mut_desc, &mut table);

    (table, interns)
}

fn sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
    let parameters = u16::try_from(arguments.len()).unwrap();
    Signature {
        arguments,
        result,
        abi: AbiSignature {
            parameters,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        },
    }
}

/// A native Box keeps the canonical pointer shape. Its compiler glue either returns immediately
/// for a drop-free pointee or invokes the exact structural pointee glue before yielding the
/// allocation to JavaScript GC.
#[test]
fn box_drop_preserves_pointee_glue_without_allocator_machinery() {
    let (table, interns) = table();
    let plain_sig = sig(vec![BOX_U32_MUT], UNIT);
    let plain = LowerCx {
        semantic: BodySemantic::DropGlue {
            ty: BOX_U32,
            loop_bound: crate::jir::semantic::DropGlueLoop::General,
        },
        sig: &plain_sig,
        table: &table,
        interns: &interns,
        element_glue: None,
        native_string_enabled: false,
        native_vec_enabled: false,
        str_repr: crate::lower::StrWireRepr::Bytes,
        utf16_str_enabled: false,
    };
    let plain_rewrite = rewrite(&plain, &[Carrier::NativeBox]).expect("plain Box drop lowers");
    assert_eq!(plain_rewrite.operation, StandardOperation::BoxDrop);
    assert_eq!(
        jsast::stmt_to_string(&jsast::function(
            "f",
            plain_rewrite.parameters,
            plain_rewrite.statements
        ))
        .trim_end(),
        r#"function f($native0) {
  return;
}"#
    );

    let glue = JsName::new("pointee_drop".to_owned());
    let droppy_sig = sig(vec![BOX_DROPPY_MUT], UNIT);
    let droppy = LowerCx {
        semantic: BodySemantic::DropGlue {
            ty: BOX_DROPPY,
            loop_bound: crate::jir::semantic::DropGlueLoop::General,
        },
        sig: &droppy_sig,
        table: &table,
        interns: &interns,
        element_glue: Some(&glue),
        native_string_enabled: false,
        native_vec_enabled: false,
        str_repr: crate::lower::StrWireRepr::Bytes,
        utf16_str_enabled: false,
    };
    let rewrite = rewrite(&droppy, &[Carrier::NativeBox]).expect("structural Box drop lowers");
    assert_eq!(
        jsast::stmt_to_string(&jsast::function(
            "f",
            rewrite.parameters,
            rewrite.statements
        ))
        .trim_end(),
        r#"function f($native0) {
  const $nativeBox = $native0.$b[$native0.$o];
  pointee_drop($nativeBox.$b[$nativeBox.$o]);
  return;
}"#
    );
    assert!(rewrite.item_references.contains(&glue));
}

/// Missing structural glue is a transactional decline, and a custom pointee destructor is never
/// admitted by this carrier.
#[test]
fn box_drop_requires_proven_structural_pointee_glue() {
    let (table, interns) = table();
    let droppy_sig = sig(vec![BOX_DROPPY_MUT], UNIT);
    let droppy = LowerCx {
        semantic: BodySemantic::DropGlue {
            ty: BOX_DROPPY,
            loop_bound: crate::jir::semantic::DropGlueLoop::General,
        },
        sig: &droppy_sig,
        table: &table,
        interns: &interns,
        element_glue: None,
        native_string_enabled: false,
        native_vec_enabled: false,
        str_repr: crate::lower::StrWireRepr::Bytes,
        utf16_str_enabled: false,
    };
    assert_eq!(
        rewrite(&droppy, &[Carrier::NativeBox]).err(),
        Some(SemanticDecline::ElementDropRequired)
    );
    validate(&droppy).expect("validation uses a proof glue name");

    let own_sig = sig(vec![BOX_OWN_DROP_MUT], UNIT);
    let own = LowerCx {
        semantic: BodySemantic::DropGlue {
            ty: BOX_OWN_DROP,
            loop_bound: crate::jir::semantic::DropGlueLoop::General,
        },
        sig: &own_sig,
        table: &table,
        interns: &interns,
        element_glue: None,
        native_string_enabled: false,
        native_vec_enabled: false,
        str_repr: crate::lower::StrWireRepr::Bytes,
        utf16_str_enabled: false,
    };
    assert_eq!(
        rewrite(&own, &[Carrier::NativeBox]).err(),
        Some(SemanticDecline::ElementHasOwnDrop)
    );
}

/// Runs `harness` in Node after the shim and `functions`, failing the test on any throw.
fn run_in_node(functions: &[String], harness: &str) {
    let mut program = include_str!("../../../../runtime/shim.js").to_owned();
    for function in functions {
        program.push_str(function);
        program.push('\n');
    }
    program.push_str(harness);
    let output = test_node::run(test_node::Node::StdinCommonJs(&program))
        .expect("Node is required for emitted format-kernel verification");
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        program
            .lines()
            .rev()
            .take(200)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn universal_native_string_fmt_kernel_lowers_all_kinds_and_int_tag_result() {
    use crate::analysis::heap::HeapPlan;
    use crate::item::{LinkItem, Linkage as ItemLinkage};
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{
        BlockTarget, FuncBuilder, OpKind, Proj, RCallee, RTerm, Root, SwitchCase, ValueId,
    };
    use crate::jir::semantic::{Body, CallSemantic, ConstTree, FnBody, ItemId};
    use crate::jir::summary::ItemSummary;

    use crate::lower::js::host::{ItemEntry, ItemIndex};
    use crate::lower::{lower_func_probe, LowerInput, WholeProgramPlans};
    use crate::opts::Opts;
    use mires_object::object::ItemKind;
    use std::collections::BTreeMap;

    const ORIGIN: OriginId = OriginId(0);
    const ARG_LIST_FMT: TypeId = TypeId(70);
    const ARG_LIST_FMT_REF: TypeId = TypeId(71);
    const TEMPLATE_FMT: TypeId = TypeId(72);
    const ARG_LIST_WR: TypeId = TypeId(73);
    const ARG_LIST_WR_REF: TypeId = TypeId(74);
    const TEMPLATE_WR: TypeId = TypeId(75);
    const WRAPPER: TypeId = TypeId(76);
    const WRAPPER_REF: TypeId = TypeId(77);
    const FMT_RESULT_INT: TypeId = TypeId(78);

    // Template 1 (`format!`):
    // "café={:+05} hex={:08x} HEX={:#08X} f={:.5} s={} ds={} str={} ch={} b={} 🦀"
    let mut tpl_fmt: Vec<u8> = Vec::new();
    let push_lit = |buf: &mut Vec<u8>, s: &str| {
        let bytes = s.as_bytes();
        assert!(bytes.len() <= 0x7f);
        buf.push(bytes.len() as u8);
        buf.extend_from_slice(bytes);
    };
    let push_spec = |buf: &mut Vec<u8>, flags: u32, width: Option<u16>, prec: Option<u16>| {
        let mut hdr = 0xc0u8 | 1;
        if width.is_some() {
            hdr |= 2;
        }
        if prec.is_some() {
            hdr |= 4;
        }
        buf.push(hdr);
        buf.extend_from_slice(&flags.to_le_bytes());
        if let Some(w) = width {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        if let Some(p) = prec {
            buf.extend_from_slice(&p.to_le_bytes());
        }
    };
    const DEFAULT_FLAGS: u32 = (' ' as u32) | (3 << 29);
    const SIGN_PLUS: u32 = 1 << 21;
    const ALTERNATE: u32 = 1 << 23;
    const ZERO_PAD: u32 = 1 << 24;
    const WIDTH: u32 = 1 << 27;
    const PRECISION: u32 = 1 << 28;

    push_lit(&mut tpl_fmt, "café=");
    push_spec(
        &mut tpl_fmt,
        DEFAULT_FLAGS | SIGN_PLUS | ZERO_PAD | WIDTH,
        Some(5),
        None,
    );
    push_lit(&mut tpl_fmt, " hex=");
    push_spec(
        &mut tpl_fmt,
        DEFAULT_FLAGS | ZERO_PAD | WIDTH,
        Some(8),
        None,
    );
    push_lit(&mut tpl_fmt, " HEX=");
    push_spec(
        &mut tpl_fmt,
        DEFAULT_FLAGS | ALTERNATE | ZERO_PAD | WIDTH,
        Some(8),
        None,
    );
    push_lit(&mut tpl_fmt, " f=");
    push_spec(&mut tpl_fmt, DEFAULT_FLAGS | PRECISION, None, Some(5));
    push_lit(&mut tpl_fmt, " s=");
    tpl_fmt.push(0xc0);
    push_lit(&mut tpl_fmt, " ds=");
    tpl_fmt.push(0xc0);
    push_lit(&mut tpl_fmt, " str=");
    tpl_fmt.push(0xc0);
    push_lit(&mut tpl_fmt, " ch=");
    tpl_fmt.push(0xc0);
    push_lit(&mut tpl_fmt, " b=");
    tpl_fmt.push(0xc0);
    push_lit(&mut tpl_fmt, " 🦀");
    tpl_fmt.push(0);

    // Template 2 (`write!` with IntTag Result): "λ={:.5}:{}\n"
    let mut tpl_wr: Vec<u8> = Vec::new();
    push_lit(&mut tpl_wr, "λ=");
    push_spec(&mut tpl_wr, DEFAULT_FLAGS | PRECISION, None, Some(5));
    push_lit(&mut tpl_wr, ":");
    tpl_wr.push(0xc0);
    push_lit(&mut tpl_wr, "\n");
    tpl_wr.push(0);

    let (mut type_table, mut interns) = table();
    // Struct holding a `String` field to exercise `Proj::Field` on `DisplayKind::String`.
    let wrap_fields = vec![field(&mut interns, "label", STRING)];
    type_table.insert(strukt(&mut interns, WRAPPER, "Wrap", wrap_fields, 12));
    type_table.insert(reference(WRAPPER_REF, WRAPPER, false));
    // `Result<(), fmt::Error>` specialized to `EnumRepr::IntTag { fieldless: true }`.
    let mut int_tag_res = type_table.get(FMT_RESULT).unwrap().clone();
    int_tag_res.id = FMT_RESULT_INT;
    int_tag_res.js.peeled = FMT_RESULT_INT;
    int_tag_res.js.is_indirect = false;
    int_tag_res.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: true });
    type_table.insert(int_tag_res);
    type_table.set_specialized_enum_repr(
        FMT_RESULT_INT,
        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: true },
    );

    let mut mk_arr = |id: TypeId, ref_id: TypeId, elem: TypeId, len: usize| {
        let mut arr = descriptor(
            id,
            TypeKind::Array {
                element: elem,
                length: len as u64,
            },
            (8 * len) as u64,
        );
        arr.js.is_indirect = true;
        type_table.insert(arr);
        type_table.insert(reference(ref_id, id, false));
    };
    mk_arr(ARG_LIST_FMT, ARG_LIST_FMT_REF, ARGUMENT, 9);
    mk_arr(ARG_LIST_WR, ARG_LIST_WR_REF, ARGUMENT, 2);
    let mut tpl1_desc = descriptor(
        TEMPLATE_FMT,
        TypeKind::Array {
            element: U8,
            length: tpl_fmt.len() as u64,
        },
        tpl_fmt.len() as u64,
    );
    tpl1_desc.js.is_indirect = true;
    type_table.insert(tpl1_desc);
    let mut tpl2_desc = descriptor(
        TEMPLATE_WR,
        TypeKind::Array {
            element: U8,
            length: tpl_wr.len() as u64,
        },
        tpl_wr.len() as u64,
    );
    tpl2_desc.js.is_indirect = true;
    type_table.insert(tpl2_desc);

    let mut items = ItemIndex::new();
    let mut machinery = |n: u64, link: &str, params: usize, standard: StandardOperation| {
        let id = ItemId {
            definition: def_id(n),
            instantiation: 0,
        };
        items.insert(
            id,
            ItemEntry {
                name: link.to_owned(),
                params: Some(params),
                result: None,
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: Some(standard),
            },
        );
        RCallee::Direct {
            item: id,
            link_name: interns.intern_str(link),
        }
    };
    let disp = machinery(
        501,
        "arg_display",
        1,
        StandardOperation::FormatArgumentNewDisplay,
    );
    let lhex = machinery(
        502,
        "arg_lhex",
        1,
        StandardOperation::FormatArgumentNewLowerHex,
    );
    let uhex = machinery(
        503,
        "arg_uhex",
        1,
        StandardOperation::FormatArgumentNewUpperHex,
    );
    let args_new = machinery(504, "args_new", 2, StandardOperation::FormatArgsNew);
    let fmt_to_s = machinery(
        505,
        "fmt_to_string",
        1,
        StandardOperation::FormatArgsToString,
    );
    let wr_fmt = machinery(506, "write_fmt", 2, StandardOperation::StringFmtWriteFmt);
    let unknown_arg = RCallee::Direct {
        item: ItemId {
            definition: def_id(599),
            instantiation: 0,
        },
        link_name: interns.intern_str("arg_debug"),
    };
    let mk_call = |callee: &RCallee, args: Vec<ValueId>, semantic: CallSemantic| OpKind::Call {
        callee: *callee,
        args,
        track_caller: CallerLocation::None,
        semantic,
    };

    // Function 1: `fmt_all(i, hx, ux, f, wrap, s_ref, st, ch, b) -> String`
    let fmt_item = ItemId {
        definition: def_id(600),
        instantiation: 0,
    };
    let mut b1 = FuncBuilder::new(
        fmt_item,
        sig(
            vec![
                I32,
                U32,
                U32,
                F64,
                WRAPPER_REF,
                STRING_REF,
                STR_REF,
                CHAR,
                BOOL,
            ],
            STRING,
        ),
    );
    let e1 = FuncBuilder::ENTRY;
    let p_i = b1.param(I32, ORIGIN);
    let p_hx = b1.param(U32, ORIGIN);
    let p_ux = b1.param(U32, ORIGIN);
    let p_f = b1.param(F64, ORIGIN);
    let p_wrap = b1.param(WRAPPER_REF, ORIGIN);
    let p_sref = b1.param(STRING_REF, ORIGIN);
    let p_st = b1.param(STR_REF, ORIGIN);
    let p_ch = b1.param(CHAR, ORIGIN);
    let p_b = b1.param(BOOL, ORIGIN);

    let borrow_cell = |fb: &mut FuncBuilder, v: ValueId, ty: TypeId, ref_ty: TypeId| {
        let cell = fb.cell(ty, true, ORIGIN);
        fb.effect(e1, OpKind::CellAlloc(cell), ORIGIN);
        fb.effect(e1, OpKind::CellStore { cell, v }, ORIGIN);
        fb.op(
            e1,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![],
                mutable: false,
            },
            ref_ty,
            ORIGIN,
        )
    };
    let r_i = borrow_cell(&mut b1, p_i, I32, I32_REF);
    let r_hx = borrow_cell(&mut b1, p_hx, U32, U32_REF);
    let r_ux = borrow_cell(&mut b1, p_ux, U32, U32_REF);
    let r_f = borrow_cell(&mut b1, p_f, F64, F64_REF);
    // `String` behind `Proj::Field` (`&(*wrap).label`).
    let r_wrap_str = b1.op(
        e1,
        OpKind::BorrowView {
            root: Root::Value(p_wrap),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: STRING,
                },
            ],
            mutable: false,
        },
        STRING_REF,
        ORIGIN,
    );
    // Direct `&String` parameter without an intermediate `BorrowView`.
    let r_direct_s = p_sref;
    let r_st = borrow_cell(&mut b1, p_st, STR_REF, PIECES_REF);
    let r_ch = borrow_cell(&mut b1, p_ch, CHAR, CHAR_REF);
    let r_b = borrow_cell(&mut b1, p_b, BOOL, BOOL_REF);

    let elems = vec![
        b1.op(
            e1,
            mk_call(&disp, vec![r_i], CallSemantic::Ordinary),
            ARGUMENT,
            ORIGIN,
        ),
        b1.op(
            e1,
            mk_call(&lhex, vec![r_hx], CallSemantic::Ordinary),
            ARGUMENT,
            ORIGIN,
        ),
        b1.op(
            e1,
            mk_call(&uhex, vec![r_ux], CallSemantic::Ordinary),
            ARGUMENT,
            ORIGIN,
        ),
        b1.op(
            e1,
            mk_call(&disp, vec![r_f], CallSemantic::Ordinary),
            ARGUMENT,
            ORIGIN,
        ),
        b1.op(
            e1,
            mk_call(&disp, vec![r_wrap_str], CallSemantic::Ordinary),
            ARGUMENT,
            ORIGIN,
        ),
        b1.op(
            e1,
            mk_call(&disp, vec![r_direct_s], CallSemantic::Ordinary),
            ARGUMENT,
            ORIGIN,
        ),
        b1.op(
            e1,
            mk_call(&disp, vec![r_st], CallSemantic::Ordinary),
            ARGUMENT,
            ORIGIN,
        ),
        b1.op(
            e1,
            mk_call(&disp, vec![r_ch], CallSemantic::Ordinary),
            ARGUMENT,
            ORIGIN,
        ),
        b1.op(
            e1,
            mk_call(&disp, vec![r_b], CallSemantic::Ordinary),
            ARGUMENT,
            ORIGIN,
        ),
    ];
    let list1 = b1.op(
        e1,
        OpKind::Aggregate {
            ty: ARG_LIST_FMT,
            variant: 0,
            active_field: None,
            fields: elems,
        },
        ARG_LIST_FMT,
        ORIGIN,
    );
    let list1_ref = b1.op(
        e1,
        OpKind::BorrowView {
            root: Root::Value(list1),
            path: vec![],
            mutable: false,
        },
        ARG_LIST_FMT_REF,
        ORIGIN,
    );
    let tpl1_v = b1.op(
        e1,
        OpKind::Const(ConstTree::Aggregate(
            tpl_fmt
                .iter()
                .map(|&byte| ConstTree::Scalar {
                    bits: u128::from(byte),
                    width: IntWidth::W8,
                })
                .collect(),
        )),
        TEMPLATE_FMT,
        ORIGIN,
    );
    let args1 = b1.op(
        e1,
        mk_call(&args_new, vec![tpl1_v, list1_ref], CallSemantic::Ordinary),
        ARGUMENTS,
        ORIGIN,
    );
    let out1 = b1.op(
        e1,
        mk_call(&fmt_to_s, vec![args1], CallSemantic::Ordinary),
        STRING,
        ORIGIN,
    );
    b1.terminate(e1, RTerm::Return(Some(out1)));
    let func_fmt = b1.finish();

    // Function 2: `write_int_tag(out: &mut String, x: f64, ch: char) -> Result<(), fmt::Error>`
    // with `EnumRepr::IntTag { fieldless: true }` AND an unrelated unproven `Arguments::new`
    // call in a dead/conditional branch to verify per-site universal commit!
    let wr_item = ItemId {
        definition: def_id(601),
        instantiation: 0,
    };
    let mut b2 = FuncBuilder::new(
        wr_item,
        sig(vec![STRING_MUT, F64, CHAR, BOOL], FMT_RESULT_INT),
    );
    let e2 = FuncBuilder::ENTRY;
    let w_out = b2.param(STRING_MUT, ORIGIN);
    let w_f = b2.param(F64, ORIGIN);
    let w_ch = b2.param(CHAR, ORIGIN);
    let w_flag = b2.param(BOOL, ORIGIN);
    let bb_proven = b2.block();
    let bb_unproven = b2.block();
    b2.terminate(
        e2,
        RTerm::Switch {
            scrut: w_flag,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(1, bb_proven)],
            default: BlockTarget::bare(bb_unproven),
        },
    );
    // Proven arm: `write!(out, "λ={:.5}:{}\n", w_f, w_ch)`
    let c_f = b2.cell(F64, true, ORIGIN);
    let c_ch = b2.cell(CHAR, true, ORIGIN);
    b2.effect(bb_proven, OpKind::CellAlloc(c_f), ORIGIN);
    b2.effect(bb_proven, OpKind::CellStore { cell: c_f, v: w_f }, ORIGIN);
    b2.effect(bb_proven, OpKind::CellAlloc(c_ch), ORIGIN);
    b2.effect(
        bb_proven,
        OpKind::CellStore {
            cell: c_ch,
            v: w_ch,
        },
        ORIGIN,
    );
    let rf2 = b2.op(
        bb_proven,
        OpKind::BorrowView {
            root: Root::Cell(c_f),
            path: vec![],
            mutable: false,
        },
        F64_REF,
        ORIGIN,
    );
    let rch2 = b2.op(
        bb_proven,
        OpKind::BorrowView {
            root: Root::Cell(c_ch),
            path: vec![],
            mutable: false,
        },
        CHAR_REF,
        ORIGIN,
    );
    let a_f2 = b2.op(
        bb_proven,
        mk_call(&disp, vec![rf2], CallSemantic::Ordinary),
        ARGUMENT,
        ORIGIN,
    );
    let a_ch2 = b2.op(
        bb_proven,
        mk_call(&disp, vec![rch2], CallSemantic::Ordinary),
        ARGUMENT,
        ORIGIN,
    );
    let list2 = b2.op(
        bb_proven,
        OpKind::Aggregate {
            ty: ARG_LIST_WR,
            variant: 0,
            active_field: None,
            fields: vec![a_f2, a_ch2],
        },
        ARG_LIST_WR,
        ORIGIN,
    );
    let list2_ref = b2.op(
        bb_proven,
        OpKind::BorrowView {
            root: Root::Value(list2),
            path: vec![],
            mutable: false,
        },
        ARG_LIST_WR_REF,
        ORIGIN,
    );
    let tpl2_v = b2.op(
        bb_proven,
        OpKind::Const(ConstTree::Aggregate(
            tpl_wr
                .iter()
                .map(|&byte| ConstTree::Scalar {
                    bits: u128::from(byte),
                    width: IntWidth::W8,
                })
                .collect(),
        )),
        TEMPLATE_WR,
        ORIGIN,
    );
    let args2 = b2.op(
        bb_proven,
        mk_call(&args_new, vec![tpl2_v, list2_ref], CallSemantic::Ordinary),
        ARGUMENTS,
        ORIGIN,
    );
    let wr_res = b2.op(
        bb_proven,
        mk_call(
            &wr_fmt,
            vec![w_out, args2],
            CallSemantic::Standard(StandardOperation::StringFmtWriteFmt),
        ),
        FMT_RESULT_INT,
        ORIGIN,
    );
    b2.terminate(bb_proven, RTerm::Return(Some(wr_res)));

    // Unproven arm: calls an unrecognized `arg_debug` + `args_new` + `write_fmt`.
    let dbg_arg = b2.op(
        bb_unproven,
        mk_call(&unknown_arg, vec![w_f], CallSemantic::Ordinary),
        ARGUMENT,
        ORIGIN,
    );
    let list_u = b2.op(
        bb_unproven,
        OpKind::Aggregate {
            ty: ARG_LIST_WR,
            variant: 0,
            active_field: None,
            fields: vec![dbg_arg, dbg_arg],
        },
        ARG_LIST_WR,
        ORIGIN,
    );
    let list_u_ref = b2.op(
        bb_unproven,
        OpKind::BorrowView {
            root: Root::Value(list_u),
            path: vec![],
            mutable: false,
        },
        ARG_LIST_WR_REF,
        ORIGIN,
    );
    let tpl_u = b2.op(
        bb_unproven,
        OpKind::Const(ConstTree::Aggregate(
            tpl_wr
                .iter()
                .map(|&byte| ConstTree::Scalar {
                    bits: u128::from(byte),
                    width: IntWidth::W8,
                })
                .collect(),
        )),
        TEMPLATE_WR,
        ORIGIN,
    );
    let args_u = b2.op(
        bb_unproven,
        mk_call(&args_new, vec![tpl_u, list_u_ref], CallSemantic::Ordinary),
        ARGUMENTS,
        ORIGIN,
    );
    let wr_u = b2.op(
        bb_unproven,
        mk_call(
            &wr_fmt,
            vec![w_out, args_u],
            CallSemantic::Standard(StandardOperation::StringFmtWriteFmt),
        ),
        FMT_RESULT_INT,
        ORIGIN,
    );
    b2.terminate(bb_unproven, RTerm::Return(Some(wr_u)));
    let func_wr = b2.finish();

    // Put `type_table` into `interns.types` so `LinkItem::jir::interns()` has the full TypeTable.
    interns.types = type_table;
    let make_link_item = |name: &str, func: &crate::jir::repr::Func| {
        let mut item = LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        let body = Body::Function(FnBody {
            item: func.item,
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(func.item));
        item.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
            std::sync::Arc::new(interns.clone()),
        );
        item
    };

    let n_fmt = JsName::new("fmt_all".to_owned());
    let n_wr = JsName::new("write_int_tag".to_owned());
    let mut link_table = BTreeMap::new();
    link_table.insert(n_fmt.clone(), make_link_item("fmt_all", &func_fmt));
    link_table.insert(n_wr.clone(), make_link_item("write_int_tag", &func_wr));
    let mut funcs = BTreeMap::from([
        (
            n_fmt.clone(),
            Ok(func_fmt
                .into_verified::<crate::jir::repr::PreAbi>(
                    &link_table[&n_fmt].jir.interns().unwrap().types,
                )
                .expect("pre-func fmt_all valid")),
        ),
        (
            n_wr.clone(),
            Ok(func_wr
                .into_verified::<crate::jir::repr::PreAbi>(
                    &link_table[&n_wr].jir.interns().unwrap().types,
                )
                .expect("pre-func write_int_tag valid")),
        ),
    ]);
    let live: BTreeSet<JsName> = [n_fmt.clone(), n_wr.clone()].into_iter().collect();
    let skip = BTreeSet::new();

    let touched = crate::lower::semantic_ops::fmt_kernel::commit_universal_native_string_sites(
        &link_table,
        &mut funcs,
        &live,
        &skip,
        &items,
    );
    assert_eq!(
        touched, live,
        "both functions should commit proven universal format sites"
    );

    let heap = HeapPlan::default()
        .with_native_string(true)
        .with_string_capacity_observed(false);
    let heap_tracked = HeapPlan::default()
        .with_native_string(true)
        .with_string_capacity_observed(true);
    let opts = Opts::default();
    let lower_one = |name: &JsName, heap: &HeapPlan| {
        let li = &link_table[name];
        let func = funcs[name].as_ref().unwrap();
        let li_interns = li.jir.interns().unwrap();
        let plans = WholeProgramPlans {
            items: &items,
            heap,
            ..WholeProgramPlans::default()
        };
        let input = LowerInput {
            name,
            summary: li.jir.summary().unwrap(),
            body: crate::item::BodyRef::Decoded(li.jir.body().unwrap()),
            origins: None,
            origin_object: None,
            interns: li_interns,
            table: &li_interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let lowered = lower_func_probe(&input, func)
            .unwrap_or_else(|d| panic!("universal fmt_kernel declined `{name}`: {d}"));
        jsast::stmt_to_string(&lowered.decl)
    };

    let js_fmt = lower_one(&n_fmt, &heap);
    let js_wr = lower_one(&n_wr, &heap);
    let js_wr_tracked = lower_one(&n_wr, &heap_tracked);
    assert!(
        js_wr_tracked.contains("arg_debug") && js_wr_tracked.contains("__rt.nstr_push("),
        "`write_int_tag` with string_capacity_observed=true should call __rt.nstr_push:\n{js_wr_tracked}"
    );
    for forbidden in [
        "arg_display",
        "arg_lhex",
        "arg_uhex",
        "args_new",
        "fmt_to_string",
        "native_str_wf",
    ] {
        assert!(
            !js_fmt.contains(forbidden),
            "`fmt_all` should not retain `{forbidden}`:\n{js_fmt}"
        );
    }
    assert!(
        js_fmt.contains("fromCharCode") && js_fmt.contains("bstr_char"),
        "`fmt_all` should emit fast ASCII `fromCharCode` + non-ASCII `bstr_char`:\n{js_fmt}"
    );
    assert_eq!(
        js_fmt.matches("fmt_float_fixed").count(),
        1,
        "`fmt_all` must evaluate `fmt_float_fixed` exactly once (no dead Arguments array literal):\n{js_fmt}"
    );
    // In `write_int_tag`, the unproven branch keeps `arg_debug`/`write_fmt`, while the proven
    // branch lowers inline to `out.s += ...` and returns `0` (IntTag Ok).
    assert!(
        js_wr.contains("arg_debug") && js_wr.contains(".s +="),
        "`write_int_tag` should commit the proven site and keep the unproven site:\n{js_wr}"
    );

    run_in_node(
        &[js_fmt, js_wr],
        r#"
const assert = require('node:assert/strict');
function toBstr(utf16) {
  const bytes = new TextEncoder().encode(utf16);
  let out = '';
  for (let i = 0; i < bytes.length; i++) out += String.fromCharCode(bytes[i]);
  return out;
}
function fromBstr(bstr) {
  const bytes = new Uint8Array(bstr.length);
  for (let i = 0; i < bstr.length; i++) bytes[i] = bstr.charCodeAt(i);
  return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
}

// 1) `format!` with ASCII char 'A' (65) and non-ASCII UTF-8 strings/template literals.
const r1 = fmt_all(
  42,
  0xdeadbeef,
  0x0000cafe,
  3.14159265,
  { label: { s: toBstr('héllo'), cap: 6 } },
  { s: toBstr('wörld'), cap: 6 },
  toBstr('naïve'),
  65,
  true,
);
const exp1 = 'café=+0042 hex=deadbeef HEX=0x00CAFE f=3.14159 s=héllo ds=wörld str=naïve ch=A b=true 🦀';
assert.strictEqual(r1.s, toBstr(exp1));
assert.strictEqual(fromBstr(r1.s), exp1);
assert.strictEqual(r1.cap, r1.s.length);

// 2) `format!` with non-ASCII chars ('é' = 0xe9, '🦀' = 0x1f980) and negative int / false.
const r2 = fmt_all(
  -7,
  0x1a,
  0x2b,
  -0.5,
  { label: { s: '', cap: 0 } },
  { s: toBstr('π'), cap: 2 },
  '',
  0x1f980,
  false,
);
const exp2 = 'café=-0007 hex=0000001a HEX=0x00002B f=-0.50000 s= ds=π str= ch=🦀 b=false 🦀';
assert.strictEqual(r2.s, toBstr(exp2));
assert.strictEqual(fromBstr(r2.s), exp2);
assert.strictEqual(r2.cap, r2.s.length);

// 3) `write!` into `{ s, cap }` with `EnumRepr::IntTag { fieldless: true }` returning `0`.
const out = { s: toBstr('init|'), cap: 5 };
const ret1 = write_int_tag(out, 1.25, 0x41, true);
assert.strictEqual(ret1, 0, 'IntTag Ok(()) must return 0');
const ret2 = write_int_tag(out, 2.7182818, 0xe9, true);
assert.strictEqual(ret2, 0, 'IntTag Ok(()) must return 0 on second write');
const expOut = 'init|λ=1.25000:A\nλ=2.71828:é\n';
assert.strictEqual(out.s, toBstr(expOut));
assert.strictEqual(fromBstr(out.s), expOut);
"#,
    );
}

#[test]
fn mir_inlined_arguments_placeholder_aggregates_commit_and_unpoison_string() {
    use crate::analysis::heap::HeapPlan;
    use crate::item::{LinkItem, Linkage as ItemLinkage};
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{Carrier, Func, FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
    use crate::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DirectItemRef, FnBody,
        ItemId, Signature, StandardOperation,
    };
    use crate::jir::summary::ItemSummary;
    use crate::jir::types::{FieldDescriptor, FieldKey, TypeKind, VariantDescriptor};
    use crate::lower::js::host::{ItemEntry, ItemIndex};
    use crate::lower::{lower_func_probe, LowerInput, WholeProgramPlans};
    use crate::opts::Opts;
    use mires_jsast::jsast;
    use mires_object::jir::SigId;
    use mires_object::object::ItemKind;
    use std::collections::{BTreeMap, BTreeSet};

    const ORIGIN: OriginId = OriginId(0);

    const UNIT: TypeId = TypeId(0);
    const U8: TypeId = TypeId(1);
    const U16: TypeId = TypeId(2);
    const U32: TypeId = TypeId(3);
    const F64: TypeId = TypeId(4);
    const STRING: TypeId = TypeId(5);
    const NODE: TypeId = TypeId(6);
    const REF_NODE: TypeId = TypeId(7);
    const REF_STRING: TypeId = TypeId(8);
    const RAW_STRING: TypeId = TypeId(9);
    const REF_U32: TypeId = TypeId(10);
    const RAW_U32: TypeId = TypeId(11);
    const REF_F64: TypeId = TypeId(12);
    const RAW_F64: TypeId = TypeId(13);
    const NONNULL_UNIT: TypeId = TypeId(14);
    const NONNULL_U8: TypeId = TypeId(15);
    const NONNULL_ARG: TypeId = TypeId(16);
    const FN_PTR_FMT: TypeId = TypeId(17);
    const FN_DEF_STR_DISP: TypeId = TypeId(18);
    const FN_DEF_U32_HEX: TypeId = TypeId(19);
    const FN_DEF_F64_DISP: TypeId = TypeId(20);
    const FN_DEF_STR_DEBUG: TypeId = TypeId(21);
    const PHANTOM: TypeId = TypeId(22);
    const ARG_TYPE: TypeId = TypeId(23);
    const ARGUMENT: TypeId = TypeId(24);
    const ARG_ARR_1: TypeId = TypeId(25);
    const REF_ARG_ARR_1: TypeId = TypeId(26);
    const ARG_ARR_2: TypeId = TypeId(27);
    const REF_ARG_ARR_2: TypeId = TypeId(28);
    const ARGUMENTS: TypeId = TypeId(29);
    const TPL_LABEL: TypeId = TypeId(30);
    const TPL_MULTI: TypeId = TypeId(31);
    const TPL_FROM_STR: TypeId = TypeId(32);
    const USIZE: TypeId = TypeId(33);

    let mut interns = Interns::new();
    let label_str = interns.intern_str("label");
    let ty_str = interns.intern_str("ty");
    let value_str = interns.intern_str("value");
    let formatter_str = interns.intern_str("formatter");
    let lifetime_str = interns.intern_str("_lifetime");
    let placeholder_str = interns.intern_str("Placeholder");
    let count_str = interns.intern_str("Count");
    let template_str = interns.intern_str("template");
    let args_str = interns.intern_str("args");
    let arg_struct_str = interns.intern_str("Argument");
    let args_struct_str = interns.intern_str("Arguments");
    let nn_str = interns.intern_str("NonNull");
    let ptr_str = interns.intern_str("pointer");
    let node_str = interns.intern_str("Node");

    let fn_str_disp_link = interns.intern_str("fmt_str_disp");
    let fn_u32_hex_link = interns.intern_str("fmt_u32_hex");
    let fn_f64_disp_link = interns.intern_str("fmt_f64_disp");
    let fn_str_debug_link = interns.intern_str("fmt_str_debug");

    // Templates:
    // 1) "v:{}" -> b"\x02v:\xc0\0"
    let tpl_label = b"\x02v:\xc0\0";
    // 2) "{:#06x}:{:.2}" -> header 0xC3 (flags+width), flags=DEFAULT|ALIGN_UNKNOWN|ALTERNATE|ZERO_PAD|WIDTH, w=6, ":", header 0xC5 (flags+prec), flags=DEFAULT|ALIGN_UNKNOWN|PREC, p=2, 0
    let mut tpl_multi: Vec<u8> = Vec::new();
    tpl_multi.push(0xc3);
    tpl_multi.extend_from_slice(
        &(0x20u32 | (3 << 29) | (1 << 23) | (1 << 24) | (1 << 27)).to_le_bytes(),
    );
    tpl_multi.extend_from_slice(&6u16.to_le_bytes());
    tpl_multi.push(1);
    tpl_multi.push(b':');
    tpl_multi.push(0xc5);
    tpl_multi.extend_from_slice(&(0x20u32 | (3 << 29) | (1 << 28)).to_le_bytes());
    tpl_multi.extend_from_slice(&2u16.to_le_bytes());
    tpl_multi.push(0);

    let mut types = TypeTable::new();
    types.insert(descriptor(UNIT, TypeKind::Tuple(vec![]), 0));
    types.insert(int(U8, false, 8));
    types.insert(int(U16, false, 16));
    types.insert(int(U32, false, 32));
    types.insert(int(USIZE, false, 32));
    types.insert(descriptor(
        F64,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        8,
    ));
    let mut str_desc = descriptor(
        STRING,
        TypeKind::Adt {
            def: def_id(10),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
    );
    str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    str_desc.js.is_indirect = true;
    types.insert(str_desc);

    let mut node_desc = descriptor(
        NODE,
        TypeKind::Adt {
            def: def_id(11),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: node_str,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(label_str),
                    ty: STRING,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        12,
    );
    node_desc.js.is_indirect = true;
    types.insert(node_desc);

    let ins_ref = |types: &mut TypeTable, id: TypeId, pointee: TypeId| {
        types.insert(reference(id, pointee, false));
    };
    let ins_raw = |types: &mut TypeTable, id: TypeId, pointee: TypeId| {
        types.insert(descriptor(
            id,
            TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
            4,
        ));
    };
    ins_ref(&mut types, REF_NODE, NODE);
    ins_ref(&mut types, REF_STRING, STRING);
    ins_raw(&mut types, RAW_STRING, STRING);
    ins_ref(&mut types, REF_U32, U32);
    ins_raw(&mut types, RAW_U32, U32);
    ins_ref(&mut types, REF_F64, F64);
    ins_raw(&mut types, RAW_F64, F64);

    let mut ins_nn = |id: TypeId, def_n: u64, ptr_ty: TypeId| {
        let d = descriptor(
            id,
            TypeKind::Adt {
                def: def_id(def_n),
                args: vec![ptr_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: nn_str,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(ptr_str),
                        ty: ptr_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
        );
        types.insert(d);
    };
    ins_nn(NONNULL_UNIT, 12, RAW_STRING);
    ins_nn(NONNULL_U8, 13, RAW_U32);
    ins_nn(NONNULL_ARG, 14, RAW_U32);

    types.insert(descriptor(FN_PTR_FMT, TypeKind::FnPtr { sig: SigId(0) }, 4));
    let mut ins_fndef = |id: TypeId, def_n: u64, link_name| {
        types.insert(descriptor(
            id,
            TypeKind::FnDef {
                def: def_id(def_n),
                sig: SigId(0),
                instance: Some(DirectItemRef {
                    item: ItemId {
                        definition: def_id(def_n),
                        instantiation: 0,
                    },
                    link_name,
                }),
            },
            0,
        ));
    };
    ins_fndef(FN_DEF_STR_DISP, 201, fn_str_disp_link);
    ins_fndef(FN_DEF_U32_HEX, 202, fn_u32_hex_link);
    ins_fndef(FN_DEF_F64_DISP, 203, fn_f64_disp_link);
    ins_fndef(FN_DEF_STR_DEBUG, 204, fn_str_debug_link);

    types.insert(descriptor(
        PHANTOM,
        TypeKind::Adt {
            def: def_id(15),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        0,
    ));
    let mut arg_type_desc = descriptor(
        ARG_TYPE,
        TypeKind::Adt {
            def: def_id(16),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: placeholder_str,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(value_str),
                                ty: NONNULL_UNIT,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(formatter_str),
                                ty: FN_PTR_FMT,
                                offset: 4,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(lifetime_str),
                                ty: PHANTOM,
                                offset: 8,
                            },
                        ]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: count_str,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U16,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
    );
    arg_type_desc.js.is_indirect = true;
    types.insert(arg_type_desc);

    let mut arg_desc = descriptor(
        ARGUMENT,
        TypeKind::Adt {
            def: def_id(17),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: arg_struct_str,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(ty_str),
                    ty: ARG_TYPE,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
    );
    arg_desc.js.is_indirect = true;
    types.insert(arg_desc);

    let mut arr1_desc = descriptor(
        ARG_ARR_1,
        TypeKind::Array {
            element: ARGUMENT,
            length: 1,
        },
        8,
    );
    arr1_desc.js.is_indirect = true;
    types.insert(arr1_desc);
    ins_ref(&mut types, REF_ARG_ARR_1, ARG_ARR_1);

    let mut arr2_desc = descriptor(
        ARG_ARR_2,
        TypeKind::Array {
            element: ARGUMENT,
            length: 2,
        },
        16,
    );
    arr2_desc.js.is_indirect = true;
    types.insert(arr2_desc);
    ins_ref(&mut types, REF_ARG_ARR_2, ARG_ARR_2);

    let mut args_desc = descriptor(
        ARGUMENTS,
        TypeKind::Adt {
            def: def_id(18),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: args_struct_str,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(template_str),
                        ty: NONNULL_U8,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(args_str),
                        ty: NONNULL_ARG,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
    );
    args_desc.js.is_indirect = true;
    types.insert(args_desc);

    let ins_tpl = |types: &mut TypeTable, id: TypeId, len: usize| {
        let mut d = descriptor(
            id,
            TypeKind::Array {
                element: U8,
                length: len as u64,
            },
            len as u64,
        );
        d.js.is_indirect = true;
        types.insert(d);
    };
    ins_tpl(&mut types, TPL_LABEL, tpl_label.len());
    ins_tpl(&mut types, TPL_MULTI, tpl_multi.len());
    ins_tpl(&mut types, TPL_FROM_STR, 4);

    let fmt_to_s_id = ItemId {
        definition: def_id(505),
        instantiation: 0,
    };
    let fmt_to_s_sym = interns.intern_str("fmt_to_string");
    let mut items = ItemIndex::new();
    items.insert(
        fmt_to_s_id,
        ItemEntry {
            name: "fmt_to_string".to_owned(),
            params: Some(1),
            result: None,
            arguments: Vec::new(),
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: Some(StandardOperation::FormatArgsToString),
        },
    );
    let fmt_to_s = RCallee::Direct {
        item: fmt_to_s_id,
        link_name: fmt_to_s_sym,
    };

    let bytes_const = |bytes: &[u8]| {
        OpKind::Const(ConstTree::Aggregate(
            bytes
                .iter()
                .map(|&b| ConstTree::Scalar {
                    bits: u128::from(b),
                    width: IntWidth::W8,
                })
                .collect(),
        ))
    };

    let build_placeholder_arg = |b: &mut FuncBuilder, ref_val, raw_ty, fn_def_ty| {
        let e = FuncBuilder::ENTRY;
        let raw = b.op(
            e,
            OpKind::RawView {
                root: Root::Value(ref_val),
                path: vec![Proj::Deref],
                mutable: false,
            },
            raw_ty,
            ORIGIN,
        );
        let nn = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: raw,
                from: raw_ty,
                to: NONNULL_UNIT,
            },
            NONNULL_UNIT,
            ORIGIN,
        );
        let fn_unit = b.op(e, OpKind::Const(ConstTree::Unit), fn_def_ty, ORIGIN);
        let fn_ptr = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: fn_unit,
                from: fn_def_ty,
                to: FN_PTR_FMT,
            },
            FN_PTR_FMT,
            ORIGIN,
        );
        let fn_erased = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: fn_ptr,
                from: FN_PTR_FMT,
                to: FN_PTR_FMT,
            },
            FN_PTR_FMT,
            ORIGIN,
        );
        let phantom = b.op(e, OpKind::Const(ConstTree::Unit), PHANTOM, ORIGIN);
        let ph = b.op(
            e,
            OpKind::Aggregate {
                ty: ARG_TYPE,
                variant: 0,
                active_field: None,
                fields: vec![nn, fn_erased, phantom],
            },
            ARG_TYPE,
            ORIGIN,
        );
        b.op(
            e,
            OpKind::Aggregate {
                ty: ARGUMENT,
                variant: 0,
                active_field: None,
                fields: vec![ph],
            },
            ARGUMENT,
            ORIGIN,
        )
    };

    // 1) Proven MIR-inlined `format!("v:{}", node.label)`
    let func_label = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: def_id(600),
                instantiation: 0,
            },
            sig(vec![REF_NODE], STRING),
        );
        let e = FuncBuilder::ENTRY;
        let node_ref = b.param(REF_NODE, ORIGIN);
        let label_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(node_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: STRING,
                    },
                ],
                mutable: false,
            },
            REF_STRING,
            ORIGIN,
        );
        let arg0 = build_placeholder_arg(&mut b, label_ref, RAW_STRING, FN_DEF_STR_DISP);
        let arr = b.op(
            e,
            OpKind::Aggregate {
                ty: ARG_ARR_1,
                variant: 0,
                active_field: None,
                fields: vec![arg0],
            },
            ARG_ARR_1,
            ORIGIN,
        );
        let arr_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![],
                mutable: false,
            },
            REF_ARG_ARR_1,
            ORIGIN,
        );
        let args_nn = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: arr_ref,
                from: REF_ARG_ARR_1,
                to: NONNULL_ARG,
            },
            NONNULL_ARG,
            ORIGIN,
        );
        let tpl = b.op(e, bytes_const(tpl_label), TPL_LABEL, ORIGIN);
        let tpl_nn = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: tpl,
                from: TPL_LABEL,
                to: NONNULL_U8,
            },
            NONNULL_U8,
            ORIGIN,
        );
        let arguments = b.op(
            e,
            OpKind::Aggregate {
                ty: ARGUMENTS,
                variant: 0,
                active_field: None,
                fields: vec![tpl_nn, args_nn],
            },
            ARGUMENTS,
            ORIGIN,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: fmt_to_s,
                args: vec![arguments],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STRING,
            ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    // 2) Proven MIR-inlined multi-arg `format!("{:#06x}:{:.2}", x, f)`
    let func_multi = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: def_id(601),
                instantiation: 0,
            },
            sig(vec![U32, F64], STRING),
        );
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, ORIGIN);
        let f = b.param(F64, ORIGIN);
        let cx = b.cell(U32, true, ORIGIN);
        let cf = b.cell(F64, true, ORIGIN);
        b.effect(e, OpKind::CellAlloc(cx), ORIGIN);
        b.effect(e, OpKind::CellStore { cell: cx, v: x }, ORIGIN);
        b.effect(e, OpKind::CellAlloc(cf), ORIGIN);
        b.effect(e, OpKind::CellStore { cell: cf, v: f }, ORIGIN);
        let rx = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cx),
                path: vec![],
                mutable: false,
            },
            REF_U32,
            ORIGIN,
        );
        let rf = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cf),
                path: vec![],
                mutable: false,
            },
            REF_F64,
            ORIGIN,
        );
        let arg0 = build_placeholder_arg(&mut b, rx, RAW_U32, FN_DEF_U32_HEX);
        let arg1 = build_placeholder_arg(&mut b, rf, RAW_F64, FN_DEF_F64_DISP);
        let arr = b.op(
            e,
            OpKind::Aggregate {
                ty: ARG_ARR_2,
                variant: 0,
                active_field: None,
                fields: vec![arg0, arg1],
            },
            ARG_ARR_2,
            ORIGIN,
        );
        let arr_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![],
                mutable: false,
            },
            REF_ARG_ARR_2,
            ORIGIN,
        );
        let args_nn = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: arr_ref,
                from: REF_ARG_ARR_2,
                to: NONNULL_ARG,
            },
            NONNULL_ARG,
            ORIGIN,
        );
        let tpl = b.op(e, bytes_const(&tpl_multi), TPL_MULTI, ORIGIN);
        let tpl_nn = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: tpl,
                from: TPL_MULTI,
                to: NONNULL_U8,
            },
            NONNULL_U8,
            ORIGIN,
        );
        let arguments = b.op(
            e,
            OpKind::Aggregate {
                ty: ARGUMENTS,
                variant: 0,
                active_field: None,
                fields: vec![tpl_nn, args_nn],
            },
            ARGUMENTS,
            ORIGIN,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: fmt_to_s,
                args: vec![arguments],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STRING,
            ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    // 3) Negative cases: Debug formatter, ArgumentType::Count, and Arguments::from_str scalar args
    let func_debug = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: def_id(602),
                instantiation: 0,
            },
            sig(vec![REF_STRING], STRING),
        );
        let e = FuncBuilder::ENTRY;
        let sref = b.param(REF_STRING, ORIGIN);
        let arg0 = build_placeholder_arg(&mut b, sref, RAW_STRING, FN_DEF_STR_DEBUG);
        let arr = b.op(
            e,
            OpKind::Aggregate {
                ty: ARG_ARR_1,
                variant: 0,
                active_field: None,
                fields: vec![arg0],
            },
            ARG_ARR_1,
            ORIGIN,
        );
        let arr_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![],
                mutable: false,
            },
            REF_ARG_ARR_1,
            ORIGIN,
        );
        let args_nn = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: arr_ref,
                from: REF_ARG_ARR_1,
                to: NONNULL_ARG,
            },
            NONNULL_ARG,
            ORIGIN,
        );
        let tpl = b.op(e, bytes_const(tpl_label), TPL_LABEL, ORIGIN);
        let tpl_nn = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: tpl,
                from: TPL_LABEL,
                to: NONNULL_U8,
            },
            NONNULL_U8,
            ORIGIN,
        );
        let arguments = b.op(
            e,
            OpKind::Aggregate {
                ty: ARGUMENTS,
                variant: 0,
                active_field: None,
                fields: vec![tpl_nn, args_nn],
            },
            ARGUMENTS,
            ORIGIN,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: fmt_to_s,
                args: vec![arguments],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STRING,
            ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    let func_count = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: def_id(603),
                instantiation: 0,
            },
            Signature {
                arguments: vec![],
                result: STRING,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let c16 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W16,
            }),
            U16,
            ORIGIN,
        );
        let cnt = b.op(
            e,
            OpKind::Aggregate {
                ty: ARG_TYPE,
                variant: 1,
                active_field: None,
                fields: vec![c16],
            },
            ARG_TYPE,
            ORIGIN,
        );
        let arg0 = b.op(
            e,
            OpKind::Aggregate {
                ty: ARGUMENT,
                variant: 0,
                active_field: None,
                fields: vec![cnt],
            },
            ARGUMENT,
            ORIGIN,
        );
        let arr = b.op(
            e,
            OpKind::Aggregate {
                ty: ARG_ARR_1,
                variant: 0,
                active_field: None,
                fields: vec![arg0],
            },
            ARG_ARR_1,
            ORIGIN,
        );
        let arr_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![],
                mutable: false,
            },
            REF_ARG_ARR_1,
            ORIGIN,
        );
        let args_nn = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: arr_ref,
                from: REF_ARG_ARR_1,
                to: NONNULL_ARG,
            },
            NONNULL_ARG,
            ORIGIN,
        );
        let tpl = b.op(e, bytes_const(tpl_label), TPL_LABEL, ORIGIN);
        let tpl_nn = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: tpl,
                from: TPL_LABEL,
                to: NONNULL_U8,
            },
            NONNULL_U8,
            ORIGIN,
        );
        let arguments = b.op(
            e,
            OpKind::Aggregate {
                ty: ARGUMENTS,
                variant: 0,
                active_field: None,
                fields: vec![tpl_nn, args_nn],
            },
            ARGUMENTS,
            ORIGIN,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: fmt_to_s,
                args: vec![arguments],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STRING,
            ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    let func_from_str = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: def_id(604),
                instantiation: 0,
            },
            Signature {
                arguments: vec![],
                result: STRING,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        // `Arguments::from_str("hi")` packs `(len << 1) | 1` as a scalar in `args`.
        let scalar_len = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 5,
                width: IntWidth::W32,
            }),
            USIZE,
            ORIGIN,
        );
        let args_nn = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: scalar_len,
                from: USIZE,
                to: NONNULL_ARG,
            },
            NONNULL_ARG,
            ORIGIN,
        );
        let tpl = b.op(e, bytes_const(b"\x02hi\0"), TPL_FROM_STR, ORIGIN);
        let tpl_nn = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: tpl,
                from: TPL_FROM_STR,
                to: NONNULL_U8,
            },
            NONNULL_U8,
            ORIGIN,
        );
        let arguments = b.op(
            e,
            OpKind::Aggregate {
                ty: ARGUMENTS,
                variant: 0,
                active_field: None,
                fields: vec![tpl_nn, args_nn],
            },
            ARGUMENTS,
            ORIGIN,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: fmt_to_s,
                args: vec![arguments],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STRING,
            ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    interns.types = types;
    let make_link_item = |name: &str, debug_path: &str, func: Option<&Func>| {
        let mut item = LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: "app".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        };
        if let Some(func) = func {
            let body = Body::Function(FnBody {
                item: func.item,
                locals: mires_object::index_vec::IndexVec::new(),
                blocks: mires_object::index_vec::IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: func.sig.clone(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(func.item));
            item.jir = crate::item::LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
                std::sync::Arc::new(interns.clone()),
            );
        } else {
            item.jir = crate::item::LinkJir::from_summary_with_interns(
                ItemSummary::synthetic_available(JsName::from(name), None),
                std::sync::Arc::new(interns.clone()),
            );
        }
        item
    };

    let n_label = JsName::new("fmt_label".to_owned());
    let n_multi = JsName::new("fmt_multi".to_owned());
    let n_debug = JsName::new("fmt_debug".to_owned());
    let n_count = JsName::new("fmt_count".to_owned());
    let n_from_str = JsName::new("fmt_from_str".to_owned());

    let mut link_table = BTreeMap::new();
    link_table.insert(
        JsName::new("fmt_str_disp".to_owned()),
        make_link_item(
            "fmt_str_disp",
            "<alloc::string::String as core::fmt::Display>::fmt",
            None,
        ),
    );
    link_table.insert(
        JsName::new("fmt_u32_hex".to_owned()),
        make_link_item("fmt_u32_hex", "<u32 as core::fmt::LowerHex>::fmt", None),
    );
    link_table.insert(
        JsName::new("fmt_f64_disp".to_owned()),
        make_link_item("fmt_f64_disp", "<f64 as core::fmt::Display>::fmt", None),
    );
    link_table.insert(
        JsName::new("fmt_str_debug".to_owned()),
        make_link_item(
            "fmt_str_debug",
            "<alloc::string::String as core::fmt::Debug>::fmt",
            None,
        ),
    );
    link_table.insert(
        n_label.clone(),
        make_link_item("fmt_label", "app::fmt_label", Some(&func_label)),
    );
    link_table.insert(
        n_multi.clone(),
        make_link_item("fmt_multi", "app::fmt_multi", Some(&func_multi)),
    );
    link_table.insert(
        n_debug.clone(),
        make_link_item("fmt_debug", "app::fmt_debug", Some(&func_debug)),
    );
    link_table.insert(
        n_count.clone(),
        make_link_item("fmt_count", "app::fmt_count", Some(&func_count)),
    );
    link_table.insert(
        n_from_str.clone(),
        make_link_item("fmt_from_str", "app::fmt_from_str", Some(&func_from_str)),
    );

    let funcs = BTreeMap::from([
        (n_label.clone(), Ok(func_label)),
        (n_multi.clone(), Ok(func_multi)),
        (n_debug.clone(), Ok(func_debug)),
        (n_count.clone(), Ok(func_count)),
        (n_from_str.clone(), Ok(func_from_str)),
    ]);
    let live: BTreeSet<JsName> = [
        n_label.clone(),
        n_multi.clone(),
        n_debug.clone(),
        n_count.clone(),
        n_from_str.clone(),
    ]
    .into_iter()
    .collect();
    let skip = BTreeSet::new();

    let mut funcs: BTreeMap<
        JsName,
        Result<crate::jir::repr::VerifiedFunc<crate::jir::repr::PreAbi>, _>,
    > = funcs
        .into_iter()
        .map(|(name, res)| {
            let res = res.map(|f| {
                f.into_verified::<crate::jir::repr::PreAbi>(
                    &link_table[&name].jir.interns().unwrap().types,
                )
                .unwrap_or_else(|e| panic!("pre-func `{name}` invalid: {e}"))
            });
            (name, res)
        })
        .collect();
    let touched = crate::lower::semantic_ops::fmt_kernel::commit_universal_native_string_sites(
        &link_table,
        &mut funcs,
        &live,
        &skip,
        &items,
    );
    assert_eq!(
        touched,
        [n_label.clone(), n_multi.clone()].into_iter().collect(),
        "only Display/LowerHex Placeholder sites should commit; Debug/Count/from_str must decline"
    );

    // Dead `RawView`, `Transmute`, `Placeholder`, and `[Argument; N]` array aggregates must be
    // eliminated from committed functions so `String` is NOT poisoned into `heap.boxed_defs`.
    for committed in [&n_label, &n_multi] {
        let f = funcs[committed].as_ref().unwrap();
        for block in &f.blocks {
            for op in block.all_ops() {
                assert!(
                    !matches!(
                        op.kind,
                        OpKind::RawView { .. } | OpKind::Aggregate { .. } | OpKind::Cast { .. }
                    ),
                    "`{committed}` should have zero dead RawView/Aggregate/Cast spine ops left: {op:?}"
                );
            }
        }
    }
    for declined in [&n_debug, &n_count, &n_from_str] {
        let f = funcs[declined].as_ref().unwrap();
        assert!(
            f.values.iter().all(|v| v.carrier == Carrier::Baseline),
            "declined `{declined}` must stay Baseline"
        );
    }

    let heap = HeapPlan::default().with_native_string(true);
    let opts = Opts::default();
    let lower_one = |name: &JsName| {
        let li = &link_table[name];
        let func = funcs[name].as_ref().unwrap();
        let li_interns = li.jir.interns().unwrap();
        let plans = WholeProgramPlans {
            items: &items,
            heap: &heap,
            ..WholeProgramPlans::default()
        };
        let input = LowerInput {
            name,
            summary: li.jir.summary().unwrap(),
            body: crate::item::BodyRef::Decoded(li.jir.body().unwrap()),
            origins: None,
            origin_object: None,
            interns: li_interns,
            table: &li_interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            ascii: None,
        };
        let lowered = lower_func_probe(&input, func)
            .unwrap_or_else(|d| panic!("MIR-inlined fmt_kernel declined `{name}`: {d}"));
        jsast::stmt_to_string(&lowered.decl)
    };

    let js_label = lower_one(&n_label);
    let js_multi = lower_one(&n_multi);
    assert!(
        !js_label.contains("fmt_to_string") && !js_label.contains("fmt_str_disp"),
        "`fmt_label` must inline completely:\n{js_label}"
    );
    assert_eq!(
        js_multi.matches("fmt_float_fixed").count(),
        1,
        "`fmt_multi` must evaluate `fmt_float_fixed` exactly once (zero dead array):\n{js_multi}"
    );
    assert!(
        !js_multi.contains("fmt_to_string") && !js_multi.contains("fmt_u32_hex"),
        "`fmt_multi` must inline completely:\n{js_multi}"
    );

    run_in_node(
        &[js_label, js_multi],
        r#"
const assert = require('node:assert/strict');
const r1 = fmt_label({ label: { s: 'root', cap: 4 } });
assert.strictEqual(r1.s, 'v:root');
assert.strictEqual(r1.cap, 6);
const r2 = fmt_multi(0x2a, 3.14159);
assert.strictEqual(r2.s, '0x002a:3.14');
assert.strictEqual(r2.cap, 11);
"#,
    );
}

#[test]
fn semantic_op_effects_and_helpers_derive_from_canonical_registries() {
    let registered = [
        StandardOperation::BoxDrop,
        StandardOperation::BTreeMapNew,
        StandardOperation::BTreeMapLen,
        StandardOperation::BTreeMapIsEmpty,
        StandardOperation::BTreeMapClear,
        StandardOperation::BTreeMapContainsKey,
        StandardOperation::BTreeMapGet,
        StandardOperation::BTreeMapGetMut,
        StandardOperation::BTreeMapInsert,
        StandardOperation::BTreeMapRemove,
        StandardOperation::BTreeMapDrop,
        StandardOperation::BTreeMapIter,
        StandardOperation::BTreeMapIterNext,
        StandardOperation::BTreeMapIterNextBack,
        StandardOperation::BTreeMapIterSizeHint,
        StandardOperation::BTreeMapIterLen,
        StandardOperation::BTreeMapIterClone,
        StandardOperation::BTreeMapIterDefault,
        StandardOperation::BTreeMapKeys,
        StandardOperation::BTreeMapKeysNext,
        StandardOperation::BTreeMapKeysNextBack,
        StandardOperation::BTreeMapKeysSizeHint,
        StandardOperation::BTreeMapKeysLen,
        StandardOperation::BTreeMapKeysClone,
        StandardOperation::BTreeMapKeysDefault,
        StandardOperation::BTreeMapValues,
        StandardOperation::BTreeMapValuesNext,
        StandardOperation::BTreeMapValuesNextBack,
        StandardOperation::BTreeMapValuesSizeHint,
        StandardOperation::BTreeMapValuesLen,
        StandardOperation::BTreeMapValuesClone,
        StandardOperation::BTreeMapValuesDefault,
        StandardOperation::BTreeMapIntoIter,
        StandardOperation::BTreeMapIntoIterNext,
        StandardOperation::BTreeMapIntoIterNextBack,
        StandardOperation::BTreeMapIntoIterSizeHint,
        StandardOperation::BTreeMapIntoIterLen,
        StandardOperation::BTreeMapIntoIterDrop,
        StandardOperation::BTreeMapIntoIterDefault,
        StandardOperation::BTreeMapClone,
    ];
    for id in registered {
        let op = registry(id).unwrap_or_else(|| panic!("{id:?} must be in semantic_ops::registry"));
        assert_eq!(op.id, id);
        assert_eq!(standard_effect_mask(id), Some(op.effect_mask));
        for helper in op.shim_helpers {
            assert!(!helper.name().is_empty());
        }
    }
}
