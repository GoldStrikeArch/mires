use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Command;

use mires_jir_ssa::repr::Func;
use mires_jsast::jsast::{self, Stmt};
use mires_jsast::ptr;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
use mires_object::jir::types::{
    EnumRepr, FieldDescriptor, FieldIdx, FieldKey, IntFacts, JsFacts, LayoutFacts, NominalAbi,
    PinnedBoundary, PointerForm, TransparentField, TypeDescriptor, TypeId, TypeKind,
    VariantDescriptor, VariantIdx,
};
use mires_runtime::rt_helper::ShimHelper;

use crate::analysis::heap::HeapPlan;

use super::classify::{
    classify, classify_return, CodecHostKind, ConvertMode, MarshalPlan, ReturnPlan,
};
use super::helpers::MarshalEmitter;
use super::{
    build_js_export_wrapper, build_js_export_wrapper_with_checks,
    find_unsupported_nested_collection, format_boundary_export_name, lower_codec_from_js_body,
    lower_codec_to_js_body, lower_export_out_body, lower_marshal_from_js_body,
    lower_marshal_from_js_body_with_checks, lower_marshal_from_json_body, lower_marshal_to_js_body,
    lower_marshal_to_json_body, needs_js_export_wrapper, needs_js_export_wrapper_with_checks,
    needs_js_to_rust, needs_rust_to_js, BoundaryCx, ExportWrapperSpec, FinalizedMarshalPool,
    MarshalRecorder,
};

/// Applies JS↔Rust boundary marshaling to a lowered `BodySemantic::JsExport` function body in
/// place. Test-only helper covering direct body-rewriting semantics.
fn wrap_js_export(
    cx: &BoundaryCx<'_>,
    func: &Func,
    formal_params: &[String],
    body: &mut Vec<Stmt>,
) -> HashSet<String> {
    let mut recorder = MarshalRecorder::new();
    if func.sig.abi.spread.is_none() {
        let in_mode = ConvertMode::export_in(false);
        for &arg_ty in &func.sig.arguments {
            recorder.record_type(cx, arg_ty, in_mode);
        }
    }
    let out_mode = ConvertMode::export_out();
    match classify_return(cx, func.sig.result) {
        ReturnPlan::Result(res) => {
            if !cx.table.is_zst(res.ok_ty) {
                recorder.record_type(cx, res.ok_ty, out_mode);
            }
            if !cx.table.is_zst(res.err_ty) {
                recorder.record_type(cx, res.err_ty, out_mode);
            }
        }
        ReturnPlan::Zst => {}
        ReturnPlan::Value(ty) => recorder.record_type(cx, ty, out_mode),
    }

    let mut pool = recorder.finalize();
    let mut reassigned = HashSet::new();
    {
        let mut emitter = MarshalEmitter::new_wrapper(cx, &mut pool);

        if func.sig.abi.spread.is_none() {
            let mut prelude = Vec::new();
            for (param_name, &arg_ty) in formal_params.iter().zip(&func.sig.arguments) {
                if needs_js_to_rust(cx, arg_ty) {
                    let converted = emitter.js_to_rust(jsast::id(param_name), arg_ty);
                    prelude.push(jsast::assign_stmt(
                        jsast::AssignTarget::ident(param_name),
                        converted,
                    ));
                    reassigned.insert(param_name.clone());
                }
            }
            if !prelude.is_empty() {
                prelude.append(body);
                *body = prelude;
            }
        }

        match classify_return(cx, func.sig.result) {
            ReturnPlan::Result(res) => emitter.rewrite_returns_result(body, &res),
            ReturnPlan::Zst => {}
            ReturnPlan::Value(ret_ty) if needs_rust_to_js(cx, ret_ty) => {
                emitter.rewrite_returns_value(body, ret_ty);
            }
            ReturnPlan::Value(_) => {}
        }
    }

    let helpers = pool.finish();
    if !helpers.is_empty() {
        let mut combined: Vec<Stmt> = helpers.into_iter().map(|(_, stmt)| stmt).collect();
        combined.append(body);
        *body = combined;
    }

    reassigned
}

struct TestTypes {
    interns: Interns,
    next_ty: u128,
    next_def: u64,
}

impl TestTypes {
    fn new() -> Self {
        Self {
            interns: Interns::new(),
            next_ty: 1,
            next_def: 1,
        }
    }

    fn id(&mut self) -> TypeId {
        let id = TypeId(self.next_ty);
        self.next_ty += 1;
        id
    }

    fn def(&mut self) -> DefinitionId {
        let def = DefinitionId {
            crate_id: 1,
            local_hash: self.next_def,
        };
        self.next_def += 1;
        def
    }

    fn insert(&mut self, desc: TypeDescriptor) -> TypeId {
        let id = desc.id;
        self.interns.intern_type(desc);
        id
    }

    fn unit(&mut self) -> TypeId {
        let id = self.id();
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn bool_ty(&mut self) -> TypeId {
        let id = self.id();
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn int(&mut self, signed: bool, bits: u32) -> TypeId {
        let id = self.id();
        let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
        let bytes = u64::from(width.bytes());
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: width == mires_object::jir::types::IntWidth::W8,
                shape: mires_object::jir::types::JsShape::Int(IntFacts { signed, width }),
                is_freeze: false,
            },
        })
    }

    fn split_enum_repr(
        repr: EnumRepr,
    ) -> (
        mires_object::jir::types::WireEnumRepr,
        Option<mires_object::jir::types::SpecializedEnumRepr>,
    ) {
        use mires_object::jir::types::{SpecializedEnumRepr, WireEnumRepr};
        match repr {
            EnumRepr::Wire(w) => (w, None),
            EnumRepr::Specialized(s) => (
                WireEnumRepr::Tag {
                    fieldless: matches!(s, SpecializedEnumRepr::IntTag { fieldless: true }),
                },
                Some(s),
            ),
        }
    }

    fn host_value(&mut self, u32_ty: TypeId) -> TypeId {
        let id = self.id();
        let def = self.def();
        let name = self.interns.intern_str("JsValue");
        let handle = self.interns.intern_str("handle");
        let field = FieldDescriptor {
            key: FieldKey::Name(handle),
            ty: u32_ty,
            offset: 0,
        };
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name,
                    fields: mires_object::index_vec::IndexVec::from(vec![field]),
                    meta: mires_object::jir::types::StructMeta {
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::HostAny,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: u32_ty,
                }),
                peeled: u32_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn str_ref(&mut self) -> TypeId {
        let str_id = self.id();
        self.insert(TypeDescriptor {
            id: str_id,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::default(),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: str_id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        });
        let ref_id = self.id();
        self.insert(TypeDescriptor {
            id: ref_id,
            name: None,
            kind: TypeKind::Reference {
                pointee: str_id,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ref_id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Str),
                is_freeze: false,
            },
        })
    }

    fn slice_ref(&mut self, elem: TypeId) -> TypeId {
        let slice_id = self.id();
        self.insert(TypeDescriptor {
            id: slice_id,
            name: None,
            kind: TypeKind::Slice(elem),
            layout: LayoutFacts::default(),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: slice_id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        });
        let ref_id = self.id();
        self.insert(TypeDescriptor {
            id: ref_id,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_id,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ref_id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice),
                is_freeze: false,
            },
        })
    }

    fn option(&mut self, inner: TypeId, repr: EnumRepr) -> TypeId {
        let id = self.id();
        let def = self.def();
        let s_none = self.interns.intern_str("None");
        let s_some = self.interns.intern_str("Some");
        let s_0 = self.interns.intern_str("_0");
        let (wire_repr, spec_repr) = Self::split_enum_repr(repr);
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![inner],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: mires_object::index_vec::IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_0),
                                    ty: inner,
                                    offset: 0,
                                },
                            ]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta {
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                        ..mires_object::jir::types::EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: !repr.is_null_or_sentinel_niche(),
                needs_clone: !repr.is_null_or_sentinel_niche(),
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Enum(wire_repr),
                is_freeze: false,
            },
        });
        if let Some(spec) = spec_repr {
            self.interns.types.set_specialized_enum_repr(id, spec);
        }
        id
    }

    fn result(&mut self, ok: TypeId, err: TypeId) -> TypeId {
        let id = self.id();
        let def = self.def();
        let s_ok = self.interns.intern_str("Ok");
        let s_err = self.interns.intern_str("Err");
        let s_0 = self.interns.intern_str("_0");
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![ok, err],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_ok,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_0),
                                    ty: ok,
                                    offset: 0,
                                },
                            ]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_err,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_0),
                                    ty: err,
                                    offset: 0,
                                },
                            ]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta {
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Result,
                        ..mires_object::jir::types::EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Enum(
                    mires_object::jir::types::WireEnumRepr::Tag { fieldless: false },
                ),
                is_freeze: false,
            },
        })
    }

    fn vec(&mut self, elem: TypeId, usize_ty: TypeId, unit_ty: TypeId) -> TypeId {
        let ptr_ty = self.id();
        self.insert(TypeDescriptor {
            id: ptr_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: elem,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ptr_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
                is_freeze: false,
            },
        });
        let inner_ty = self.plain_struct(
            "RawVecInner",
            &[("ptr", ptr_ty), ("cap", usize_ty), ("alloc", unit_ty)],
        );
        let raw_ty = self.plain_struct("RawVec", &[("inner", inner_ty), ("_marker", unit_ty)]);
        let id = self.id();
        let def = self.def();
        let s_vec = self.interns.intern_str("Vec");
        let s_buf = self.interns.intern_str("buf");
        let s_len = self.interns.intern_str("len");
        let fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_buf),
                ty: raw_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_len),
                ty: usize_ty,
                offset: 8,
            },
        ];
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![elem],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_vec,
                    fields: mires_object::index_vec::IndexVec::from(fields),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::Vec(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Structural),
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
        })
    }

    fn string(&mut self, u8_ty: TypeId, usize_ty: TypeId, unit_ty: TypeId) -> TypeId {
        let vec_u8 = self.vec(u8_ty, usize_ty, unit_ty);
        let id = self.id();
        let def = self.def();
        let s_string = self.interns.intern_str("String");
        let s_vec = self.interns.intern_str("vec");
        let fields = vec![FieldDescriptor {
            key: FieldKey::Name(s_vec),
            ty: vec_u8,
            offset: 0,
        }];
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_string,
                    fields: mires_object::index_vec::IndexVec::from(fields),
                    meta: mires_object::jir::types::StructMeta {
                        candidate: mires_object::jir::types::StructCandidate::String,
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::String,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Structural),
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
        })
    }

    fn plain_struct(&mut self, name: &str, fields: &[(&str, TypeId)]) -> TypeId {
        let id = self.id();
        let def = self.def();
        let s_name = self.interns.intern_str(name);
        let fds: Vec<FieldDescriptor> = fields
            .iter()
            .enumerate()
            .map(|(i, (fname, fty))| FieldDescriptor {
                key: FieldKey::Name(self.interns.intern_str(fname)),
                ty: *fty,
                offset: (i * 4) as u64,
            })
            .collect();
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_name,
                    fields: mires_object::index_vec::IndexVec::from(fds),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(
                (fields.len().max(1) * 4) as u64,
                std::num::NonZeroU64::new(4).unwrap(),
            ),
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
        })
    }

    fn tuple(&mut self, elems: Vec<TypeId>) -> TypeId {
        let id = self.id();
        let fields: Vec<FieldDescriptor> = elems
            .iter()
            .enumerate()
            .map(|(i, &ty)| FieldDescriptor {
                key: FieldKey::Index(i as u32),
                ty,
                offset: (i * 4) as u64,
            })
            .collect();
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Tuple(elems.clone()),
            layout: LayoutFacts::sized(
                (elems.len().max(1) * 4) as u64,
                std::num::NonZeroU64::new(4).unwrap(),
            ),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::PositionalFields(
                    mires_object::index_vec::IndexVec::from(fields),
                ),
                is_freeze: false,
            },
        })
    }

    fn shared_ref(&mut self, pointee: TypeId, form: PointerForm) -> TypeId {
        self.reference(pointee, form, false)
    }

    fn reference(&mut self, pointee: TypeId, form: PointerForm, mutable: bool) -> TypeId {
        let id = self.id();
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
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
        })
    }

    fn raw_mut_ptr(&mut self, pointee: TypeId) -> TypeId {
        let id = self.id();
        self.insert(TypeDescriptor {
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
        })
    }

    fn typed_promise(&mut self, inner: TypeId, u32_ty: TypeId) -> TypeId {
        let promise_ty = self.host_value(u32_ty);
        let id = self.id();
        let def = self.def();
        let name = self.interns.intern_str("TypedPromise");
        let inner_key = self.interns.intern_str("inner");
        let field = FieldDescriptor {
            key: FieldKey::Name(inner_key),
            ty: promise_ty,
            offset: 0,
        };
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![inner],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name,
                    fields: mires_object::index_vec::IndexVec::from(vec![field]),
                    meta: mires_object::jir::types::StructMeta {
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::TypedPromise,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: promise_ty,
                }),
                peeled: u32_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn map_entries(
        &mut self,
        variant_name: &str,
        key_ty: TypeId,
        val_ty: TypeId,
        usize_ty: TypeId,
        unit_ty: TypeId,
    ) -> TypeId {
        let pair_ty = self.tuple(vec![key_ty, val_ty]);
        let vec_ty = self.vec(pair_ty, usize_ty, unit_ty);
        let id = self.id();
        let def = self.def();
        let v_name = self.interns.intern_str(variant_name);
        let field = FieldDescriptor {
            key: FieldKey::Transparent,
            ty: vec_ty,
            offset: 0,
        };
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![key_ty, val_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: v_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![field]),
                    meta: mires_object::jir::types::StructMeta {
                        boundary_kind:
                            mires_object::jir::types::StructBoundaryKind::JsBTreeMapEntries,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Structural),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: vec_ty,
                }),
                peeled: vec_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn std_hash_map(
        &mut self,
        key_ty: TypeId,
        val_ty: TypeId,
        u8_ty: TypeId,
        u32_ty: TypeId,
        usize_ty: TypeId,
        unit_ty: TypeId,
    ) -> TypeId {
        let ctrl_vec = self.vec(u8_ty, usize_ty, unit_ty);
        let slots_vec = self.vec(u32_ty, usize_ty, unit_ty);
        let hashes_vec = self.vec(u32_ty, usize_ty, unit_ty);
        let keys_vec = self.vec(key_ty, usize_ty, unit_ty);
        let vals_vec = self.vec(val_ty, usize_ty, unit_ty);
        let id = self.id();
        let def = self.def();
        let s_hm = self.interns.intern_str("HashMap");
        let s_ctrl = self.interns.intern_str("ctrl");
        let s_slots = self.interns.intern_str("slots");
        let s_hashes = self.interns.intern_str("hashes");
        let s_keys = self.interns.intern_str("keys");
        let s_vals = self.interns.intern_str("vals");
        let s_tombs = self.interns.intern_str("tombstones");
        let s_hb = self.interns.intern_str("hash_builder");
        let fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_ctrl),
                ty: ctrl_vec,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_slots),
                ty: slots_vec,
                offset: 12,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_hashes),
                ty: hashes_vec,
                offset: 24,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_keys),
                ty: keys_vec,
                offset: 36,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_vals),
                ty: vals_vec,
                offset: 48,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_tombs),
                ty: usize_ty,
                offset: 60,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_hb),
                ty: unit_ty,
                offset: 64,
            },
        ];
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![key_ty, val_ty, unit_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_hm,
                    fields: mires_object::index_vec::IndexVec::from(fields),
                    meta: mires_object::jir::types::StructMeta {
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::StdHashMap,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(64, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Structural),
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
        })
    }

    fn mires_js_hash_map(&mut self, key_ty: TypeId, val_ty: TypeId, u32_ty: TypeId) -> TypeId {
        let raw_map = self.host_value(u32_ty);
        let id = self.id();
        let def = self.def();
        let s_hm = self.interns.intern_str("HashMap");
        let s_raw = self.interns.intern_str("raw");
        let field = FieldDescriptor {
            key: FieldKey::Name(s_raw),
            ty: raw_map,
            offset: 0,
        };
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![key_ty, val_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_hm,
                    fields: mires_object::index_vec::IndexVec::from(vec![field]),
                    meta: mires_object::jir::types::StructMeta {
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::HostHashMap,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: raw_map,
                }),
                peeled: u32_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn box_ty(&mut self, inner: TypeId) -> TypeId {
        let ptr_ty = self.raw_mut_ptr(inner);
        let id = self.id();
        let def = self.def();
        let s_box = self.interns.intern_str("Box");
        let field = FieldDescriptor {
            key: FieldKey::Transparent,
            ty: ptr_ty,
            offset: 0,
        };
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![inner],
                abi: NominalAbi::Transparent,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_box,
                    fields: mires_object::index_vec::IndexVec::from(vec![field]),
                    meta: mires_object::jir::types::StructMeta {
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::Box(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Structural),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: ptr_ty,
                }),
                peeled: ptr_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
                is_freeze: false,
            },
        })
    }

    fn set_entries(
        &mut self,
        variant_name: &str,
        elem_ty: TypeId,
        usize_ty: TypeId,
        unit_ty: TypeId,
    ) -> TypeId {
        let vec_ty = self.vec(elem_ty, usize_ty, unit_ty);
        let id = self.id();
        let def = self.def();
        let v_name = self.interns.intern_str(variant_name);
        let field = FieldDescriptor {
            key: FieldKey::Transparent,
            ty: vec_ty,
            offset: 0,
        };
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![elem_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: v_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![field]),
                    meta: mires_object::jir::types::StructMeta {
                        boundary_kind:
                            mires_object::jir::types::StructBoundaryKind::JsBTreeSetEntries,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Structural),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: vec_ty,
                }),
                peeled: vec_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn std_hash_set(
        &mut self,
        elem_ty: TypeId,
        u8_ty: TypeId,
        u32_ty: TypeId,
        usize_ty: TypeId,
        unit_ty: TypeId,
    ) -> TypeId {
        let map_ty = self.std_hash_map(elem_ty, unit_ty, u8_ty, u32_ty, usize_ty, unit_ty);
        let id = self.id();
        let def = self.def();
        let s_hs = self.interns.intern_str("HashSet");
        let s_map = self.interns.intern_str("map");
        let field = FieldDescriptor {
            key: FieldKey::Name(s_map),
            ty: map_ty,
            offset: 0,
        };
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![elem_ty, unit_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_hs,
                    fields: mires_object::index_vec::IndexVec::from(vec![field]),
                    meta: mires_object::jir::types::StructMeta {
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::StdHashSet,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Structural),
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
        })
    }

    fn mires_js_hash_set(&mut self, elem_ty: TypeId, u32_ty: TypeId) -> TypeId {
        let raw_map = self.host_value(u32_ty);
        let id = self.id();
        let def = self.def();
        let s_hs = self.interns.intern_str("HashSet");
        let s_raw = self.interns.intern_str("raw");
        let field = FieldDescriptor {
            key: FieldKey::Name(s_raw),
            ty: raw_map,
            offset: 0,
        };
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![elem_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_hs,
                    fields: mires_object::index_vec::IndexVec::from(vec![field]),
                    meta: mires_object::jir::types::StructMeta {
                        boundary_kind: mires_object::jir::types::StructBoundaryKind::HostHashSet,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: raw_map,
                }),
                peeled: u32_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn mires_js_map_entry(&mut self, val_ty: TypeId, opt_ty: TypeId) -> TypeId {
        let cell_id = self.id();
        let cell_def = self.def();
        let s_cell = self.interns.intern_str("Cell");
        let cell_field = FieldDescriptor {
            key: FieldKey::Transparent,
            ty: opt_ty,
            offset: 0,
        };
        self.insert(TypeDescriptor {
            id: cell_id,
            name: None,
            kind: TypeKind::Adt {
                def: cell_def,
                args: vec![opt_ty],
                abi: NominalAbi::Transparent,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_cell,
                    fields: mires_object::index_vec::IndexVec::from(vec![cell_field]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: Some(TransparentField {
                    field: mires_object::jir::types::FieldIdx(0),
                    ty: opt_ty,
                }),
                peeled: opt_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        });

        let entry_id = self.id();
        let entry_def = self.def();
        let s_entry = self.interns.intern_str("MapEntry");
        let s_value = self.interns.intern_str("value");
        let entry_field = FieldDescriptor {
            key: FieldKey::Name(s_value),
            ty: cell_id,
            offset: 0,
        };
        self.insert(TypeDescriptor {
            id: entry_id,
            name: None,
            kind: TypeKind::Adt {
                def: entry_def,
                args: vec![val_ty],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_entry,
                    fields: mires_object::index_vec::IndexVec::from(vec![entry_field]),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: entry_id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }
}

fn dummy_func(args: Vec<TypeId>, result: TypeId) -> Func {
    Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: args.clone(),
            result,
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
        },
        values: mires_object::index_vec::IndexVec::new(),
        cells: mires_object::index_vec::IndexVec::new(),
        blocks: mires_object::index_vec::IndexVec::new(),
    }
}

fn shim_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("runtime")
        .join("shim.js")
}

fn run_node_script(script: &str) {
    let full = format!(
        "const fs = require('fs');\n\
         eval(fs.readFileSync({}, 'utf8'));\n\
         const assert = require('assert');\n\
         {script}\n",
        serde_json::to_string(&shim_path().display().to_string()).expect("path json"),
    );
    let mut child = Command::new("node")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("node executable must be available");
    std::io::Write::write_all(child.stdin.as_mut().expect("piped stdin"), full.as_bytes())
        .expect("write node script");
    let out = child
        .wait_with_output()
        .expect("node executable must finish");
    assert!(
        out.status.success(),
        "node failed:\n--- script ---\n{script}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn identity_types_emit_zero_wrapper_overhead() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let b = tt.bool_ty();
    let i32_ty = tt.int(true, 32);
    let u32_ty = tt.int(false, 32);
    let js_val = tt.host_value(u32_ty);
    let str_ref = tt.str_ref();
    let point = tt.plain_struct("Point", &[("x", i32_ty), ("y", i32_ty)]);
    let heap = HeapPlan::default();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    for ty in [unit, b, i32_ty, js_val, point] {
        assert!(!needs_js_to_rust(&cx, ty));
        assert!(!needs_rust_to_js(&cx, ty));
    }
    assert!(needs_js_to_rust(&cx, str_ref));
    assert!(needs_rust_to_js(&cx, str_ref));

    let func = dummy_func(vec![i32_ty, js_val, point], i32_ty);
    let orig_body = vec![jsast::ret(jsast::id("a"))];
    let mut body = orig_body.clone();
    let params = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
    let reassigned = wrap_js_export(&cx, &func, &params, &mut body);
    assert!(reassigned.is_empty());
    assert_eq!(body, orig_body);
}

#[test]
fn option_tagged_and_niche_roundtrip_in_node() {
    let mut tt = TestTypes::new();
    let i32_ty = tt.int(true, 32);
    let opt_tagged = tt.option(
        i32_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let opt_niche = tt.option(
        i32_ty,
        EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        }),
    );
    let heap = HeapPlan::default();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    // Tagged Option<i32>: JS undefined/null <-> { TAG: "None" }, 42 <-> { TAG: "Some", _0: 42 }
    let f_tagged = dummy_func(vec![opt_tagged], opt_tagged);
    let mut body_tagged = vec![
        jsast::if_(
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::member(jsast::id("x"), "TAG"),
                jsast::string("Some"),
            ),
            vec![jsast::ret(jsast::object_of(vec![
                ("TAG", jsast::string("Some")),
                (
                    "_0",
                    jsast::binary(
                        jsast::BinOp::Add,
                        jsast::member(jsast::id("x"), "_0"),
                        jsast::num(1),
                    ),
                ),
            ]))],
        ),
        jsast::ret(jsast::object_of(vec![("TAG", jsast::string("None"))])),
    ];
    wrap_js_export(&cx, &f_tagged, &["x".to_owned()], &mut body_tagged);
    let decl_tagged = jsast::function("inc_tagged", vec!["x".to_owned()], body_tagged);

    // NullNiche Option<i32>: JS undefined/null <-> null, 42 <-> 42
    let f_niche = dummy_func(vec![opt_niche], opt_niche);
    let mut body_niche = vec![
        jsast::if_(
            jsast::binary(jsast::BinOp::StrictEq, jsast::id("x"), jsast::null()),
            vec![jsast::ret(jsast::null())],
        ),
        jsast::ret(jsast::binary(
            jsast::BinOp::Add,
            jsast::id("x"),
            jsast::num(10),
        )),
    ];
    wrap_js_export(&cx, &f_niche, &["x".to_owned()], &mut body_niche);
    let decl_niche = jsast::function("inc_niche", vec!["x".to_owned()], body_niche);

    let js = format!(
        "{}\n{}\n\
         assert.strictEqual(inc_tagged(undefined), undefined);\n\
         assert.strictEqual(inc_tagged(null), undefined);\n\
         assert.strictEqual(inc_tagged(41), 42);\n\
         assert.strictEqual(inc_tagged(0), 1);\n\
         assert.strictEqual(inc_niche(undefined), undefined);\n\
         assert.strictEqual(inc_niche(null), undefined);\n\
         assert.strictEqual(inc_niche(5), 15);\n",
        jsast::stmt_to_string(&decl_tagged),
        jsast::stmt_to_string(&decl_niche),
    );
    run_node_script(&js);
}

#[test]
fn result_ok_and_err_throw_in_node() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let bool_ty = tt.bool_ty();
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let res_ty = tt.result(str_ty, str_ty);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    let func = dummy_func(vec![bool_ty, str_ty], res_ty);
    let mut body = vec![
        jsast::if_(
            jsast::id("ok"),
            vec![jsast::ret(jsast::object_of(vec![
                ("TAG", jsast::string("Ok")),
                ("_0", jsast::id("msg")),
            ]))],
        ),
        jsast::ret(jsast::object_of(vec![
            ("TAG", jsast::string("Err")),
            ("_0", jsast::id("msg")),
        ])),
    ];
    wrap_js_export(&cx, &func, &["ok".to_owned(), "msg".to_owned()], &mut body);
    let decl = jsast::function(
        "check_result",
        vec!["ok".to_owned(), "msg".to_owned()],
        body,
    );

    let js = format!(
        "{}\n\
         assert.strictEqual(check_result(true, 'héllo 🚀'), 'héllo 🚀');\n\
         assert.throws(() => check_result(false, 'boom 💥'), (err) => {{\n\
           assert.ok(err instanceof Error);\n\
           assert.strictEqual(err.message, 'boom 💥');\n\
           return true;\n\
         }});\n",
        jsast::stmt_to_string(&decl),
    );
    run_node_script(&js);
}

#[test]
fn string_native_and_rawvec_and_bstr_roundtrip_in_node() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);

    let configs = [
        ("echo_native", HeapPlan::test_unregistered(), true),
        (
            "echo_nvec_utf16",
            HeapPlan::test_unregistered().with_native_string(false),
            false,
        ),
        ("echo_rawvec_utf16", HeapPlan::default(), false),
        ("echo_rawvec_bstr", HeapPlan::default(), true),
    ];

    let mut decls = String::new();
    let mut checks = String::new();
    for (name, heap, bstr) in configs {
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap,
            str_repr: crate::lower::StrWireRepr::from_fat(!bstr),
        };
        let func = dummy_func(vec![str_ty], str_ty);
        let mut body = vec![jsast::ret(jsast::id("s"))];
        wrap_js_export(&cx, &func, &["s".to_owned()], &mut body);
        let decl = jsast::function(name, vec!["s".to_owned()], body);
        decls.push_str(&jsast::stmt_to_string(&decl));
        decls.push('\n');
        checks.push_str(&format!(
            "for (const t of ['', 'ascii', 'café', 'こんにちは🌍']) {{\n\
               assert.strictEqual({name}(t), t, '{name}: ' + t);\n\
             }}\n"
        ));
    }

    // Also test RawVec dealloc on an incoming String to prove `_register` keeps `_blocks` valid.
    let raw_heap = HeapPlan::default();
    let cx_raw = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &raw_heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let f_drop = dummy_func(vec![str_ty], unit);
    let mut b_drop = vec![
        jsast::expr_stmt(jsast::rt_call(
            ShimHelper::Dealloc.name(),
            vec![
                jsast::member(
                    jsast::member(
                        jsast::member(jsast::member(jsast::id("s"), "vec"), "buf"),
                        "inner",
                    ),
                    "ptr",
                ),
                jsast::member(jsast::member(jsast::id("s"), "vec"), "len"),
                jsast::num(1),
            ],
        )),
        jsast::ret_void(),
    ];
    wrap_js_export(&cx_raw, &f_drop, &["s".to_owned()], &mut b_drop);
    decls.push_str(&jsast::stmt_to_string(&jsast::function(
        "drop_raw_string",
        vec!["s".to_owned()],
        b_drop,
    )));
    checks.push_str("drop_raw_string('hello world');\n");

    run_node_script(&format!("{decls}\n{checks}"));
}

#[test]
fn vec_i32_and_vec_string_native_and_rawvec_in_node() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let vec_i32 = tt.vec(i32_ty, usize_ty, unit);
    let vec_str = tt.vec(str_ty, usize_ty, unit);

    let native_heap = HeapPlan::test_unregistered();
    let raw_heap = HeapPlan::default();

    let make_echo = |name: &str, ty: TypeId, heap: &HeapPlan, bstr: bool| -> Stmt {
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap,
            str_repr: crate::lower::StrWireRepr::from_fat(!bstr),
        };
        let func = dummy_func(vec![ty], ty);
        let mut body = vec![jsast::ret(jsast::id("v"))];
        wrap_js_export(&cx, &func, &["v".to_owned()], &mut body);
        jsast::function(name, vec!["v".to_owned()], body)
    };

    let d1 = make_echo("vec_i32_native", vec_i32, &native_heap, true);
    let d2 = make_echo("vec_i32_raw", vec_i32, &raw_heap, false);
    let d3 = make_echo("vec_str_native", vec_str, &native_heap, true);
    let d4 = make_echo("vec_str_raw", vec_str, &raw_heap, false);

    // Also test `&[i32]` slice param conversion.
    let slice_i32 = tt.slice_ref(i32_ty);
    let cx_slice = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &native_heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let f_slice = dummy_func(vec![slice_i32], i32_ty);
    let mut b_slice = vec![jsast::ret(jsast::binary(
        jsast::BinOp::Add,
        ptr::slot_len(jsast::id("xs")),
        ptr::slot_element(jsast::id("xs")),
    ))];
    let reassigned = wrap_js_export(&cx_slice, &f_slice, &["xs".to_owned()], &mut b_slice);
    assert!(reassigned.contains("xs"));
    let d5 = jsast::function("slice_check", vec!["xs".to_owned()], b_slice);

    let js = format!(
        "{}\n{}\n{}\n{}\n{}\n\
         assert.deepStrictEqual(vec_i32_native([]), []);\n\
         assert.deepStrictEqual(vec_i32_native([1, -2, 3]), [1, -2, 3]);\n\
         assert.ok(Array.isArray(vec_i32_native([1, 2])));\n\
         assert.deepStrictEqual(vec_i32_raw([]), []);\n\
         assert.deepStrictEqual(vec_i32_raw([10, 20, 30]), [10, 20, 30]);\n\
         assert.deepStrictEqual(vec_str_native(['a', 'héllo', '🦀']), ['a', 'héllo', '🦀']);\n\
         assert.deepStrictEqual(vec_str_raw(['x', 'über', '']), ['x', 'über', '']);\n\
         assert.strictEqual(slice_check([100, 200, 300]), 103);\n",
        jsast::stmt_to_string(&d1),
        jsast::stmt_to_string(&d2),
        jsast::stmt_to_string(&d3),
        jsast::stmt_to_string(&d4),
        jsast::stmt_to_string(&d5),
    );
    run_node_script(&js);
}

#[test]
fn parse_options_struct_with_optional_bools_roundtrip_in_node() {
    let mut tt = TestTypes::new();
    let bool_ty = tt.bool_ty();
    let i32_ty = tt.int(true, 32);
    let opt_bool = tt.option(
        bool_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let opts_struct = tt.plain_struct("ParseOptions", &[("gfm", opt_bool), ("breaks", opt_bool)]);

    let heap = HeapPlan::default();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    assert!(needs_js_to_rust(&cx, opts_struct));
    assert!(needs_rust_to_js(&cx, opts_struct));

    let func = dummy_func(vec![opts_struct], opts_struct);
    let mut body = vec![jsast::ret(jsast::id("opts"))];
    wrap_js_export(&cx, &func, &["opts".to_owned()], &mut body);
    let decl = jsast::function("echo_opts", vec!["opts".to_owned()], body);

    // Also inspect the marshaled Rust shape directly via a helper that reads `.gfm.TAG`.
    let f_inspect = dummy_func(vec![opts_struct], i32_ty);
    let mut b_inspect = vec![jsast::ret(jsast::binary(
        jsast::BinOp::Add,
        jsast::cond(
            jsast::binary(
                jsast::BinOp::And,
                jsast::binary(
                    jsast::BinOp::StrictEq,
                    jsast::member(jsast::member(jsast::id("opts"), "gfm"), "TAG"),
                    jsast::string("Some"),
                ),
                jsast::member(jsast::member(jsast::id("opts"), "gfm"), "_0"),
            ),
            jsast::num(1),
            jsast::num(0),
        ),
        jsast::cond(
            jsast::binary(
                jsast::BinOp::StrictEq,
                jsast::member(jsast::member(jsast::id("opts"), "breaks"), "TAG"),
                jsast::string("None"),
            ),
            jsast::num(10),
            jsast::num(0),
        ),
    ))];
    wrap_js_export(&cx, &f_inspect, &["opts".to_owned()], &mut b_inspect);
    let d_inspect = jsast::function("inspect_opts", vec!["opts".to_owned()], b_inspect);

    let js = format!(
        "{}\n{}\n\
         assert.deepStrictEqual(echo_opts({{ gfm: true }}), {{ gfm: true, breaks: undefined }});\n\
         assert.deepStrictEqual(echo_opts({{ gfm: false, breaks: true }}), {{ gfm: false, breaks: true }});\n\
         assert.deepStrictEqual(echo_opts(undefined), {{ gfm: undefined, breaks: undefined }});\n\
         assert.strictEqual(inspect_opts({{ gfm: true }}), 11);\n\
         assert.strictEqual(inspect_opts({{ gfm: false, breaks: false }}), 0);\n",
        jsast::stmt_to_string(&decl),
        jsast::stmt_to_string(&d_inspect),
    );
    run_node_script(&js);
}

#[test]
fn structured_result_error_and_payload_enum_roundtrip_in_node() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let usize_ty = tt.int(false, 32);
    let bool_ty = tt.bool_ty();
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let opt_bool = tt.option(
        bool_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );

    // Structured error `{ message: String, line: i32 }`, plus `Result<(), i32>`.
    let err_struct = tt.plain_struct("ParseError", &[("message", str_ty), ("line", i32_ty)]);
    let res_struct_err = tt.result(unit, err_struct);
    let res_int_err = tt.result(unit, i32_ty);

    // Tagged payload enum `Action { Empty, Rename(String), SetFlag { flag: Option<bool> } }`.
    let action_id = tt.id();
    let action_def = tt.def();
    let s_empty = tt.interns.intern_str("Empty");
    let s_rename = tt.interns.intern_str("Rename");
    let s_set_flag = tt.interns.intern_str("SetFlag");
    let s_0 = tt.interns.intern_str("_0");
    let s_flag = tt.interns.intern_str("flag");
    tt.insert(TypeDescriptor {
        id: action_id,
        name: None,
        kind: TypeKind::Adt {
            def: action_def,
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_empty,
                        fields: mires_object::index_vec::IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_rename,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: str_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                    VariantDescriptor {
                        name: s_set_flag,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_flag),
                            ty: opt_bool,
                            offset: 0,
                        }]),
                        logical_discr: 2,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: action_id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Enum(
                mires_object::jir::types::WireEnumRepr::Tag { fieldless: false },
            ),
            is_freeze: false,
        },
    });

    // SentinelNiche Option<i32>
    tt.interns.types.set_sentinel_none(Some("$sn".to_owned()));
    let opt_sentinel = tt.option(
        i32_ty,
        EnumRepr::Specialized(
            mires_object::jir::types::SpecializedEnumRepr::SentinelNiche {
                none_variant: mires_object::jir::types::VariantIdx(0),
                some_variant: mires_object::jir::types::VariantIdx(1),
                some_field: mires_object::jir::types::FieldIdx(0),
            },
        ),
    );

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    let f_struct_err = dummy_func(vec![bool_ty, err_struct], res_struct_err);
    let mut b_struct_err = vec![
        jsast::if_(
            jsast::id("ok"),
            vec![jsast::ret(jsast::object_of(vec![
                ("TAG", jsast::string("Ok")),
                ("_0", jsast::undefined()),
            ]))],
        ),
        jsast::ret(jsast::object_of(vec![
            ("TAG", jsast::string("Err")),
            ("_0", jsast::id("err")),
        ])),
    ];
    wrap_js_export(
        &cx,
        &f_struct_err,
        &["ok".to_owned(), "err".to_owned()],
        &mut b_struct_err,
    );
    let d_struct_err = jsast::function(
        "check_struct_err",
        vec!["ok".to_owned(), "err".to_owned()],
        b_struct_err,
    );

    let f_int_err = dummy_func(vec![bool_ty, i32_ty], res_int_err);
    let mut b_int_err = vec![
        jsast::if_(
            jsast::id("ok"),
            vec![jsast::ret(jsast::object_of(vec![
                ("TAG", jsast::string("Ok")),
                ("_0", jsast::undefined()),
            ]))],
        ),
        jsast::ret(jsast::object_of(vec![
            ("TAG", jsast::string("Err")),
            ("_0", jsast::id("code")),
        ])),
    ];
    wrap_js_export(
        &cx,
        &f_int_err,
        &["ok".to_owned(), "code".to_owned()],
        &mut b_int_err,
    );
    let d_int_err = jsast::function(
        "check_int_err",
        vec!["ok".to_owned(), "code".to_owned()],
        b_int_err,
    );

    let f_action = dummy_func(vec![action_id], action_id);
    let mut b_action = vec![jsast::ret(jsast::id("a"))];
    wrap_js_export(&cx, &f_action, &["a".to_owned()], &mut b_action);
    let d_action = jsast::function("echo_action", vec!["a".to_owned()], b_action);

    let f_sentinel = dummy_func(vec![opt_sentinel], opt_sentinel);
    let mut b_sentinel = vec![
        jsast::if_(
            jsast::binary(jsast::BinOp::StrictEq, jsast::id("x"), jsast::id("$sn")),
            vec![jsast::ret(jsast::id("$sn"))],
        ),
        jsast::ret(jsast::binary(
            jsast::BinOp::Add,
            jsast::id("x"),
            jsast::num(1),
        )),
    ];
    wrap_js_export(&cx, &f_sentinel, &["x".to_owned()], &mut b_sentinel);
    let d_sentinel = jsast::function("inc_sentinel", vec!["x".to_owned()], b_sentinel);

    let js = format!(
        "const $sn = {{}};\n{}\n{}\n{}\n{}\n\
         assert.strictEqual(check_struct_err(true, {{ message: 'unused', line: 0 }}), undefined);\n\
         assert.throws(() => check_struct_err(false, {{ message: 'bad token', line: 7 }}), (e) => {{\n\
           assert.ok(e instanceof Error);\n\
           assert.strictEqual(e.message, 'bad token');\n\
           assert.deepStrictEqual(e.cause, {{ message: 'bad token', line: 7 }});\n\
           return true;\n\
         }});\n\
         assert.strictEqual(check_int_err(true, 0), undefined);\n\
         assert.throws(() => check_int_err(false, 404), (e) => {{\n\
           assert.ok(e instanceof Error);\n\
           assert.strictEqual(e.message, '404');\n\
           assert.strictEqual(e.cause, 404);\n\
           return true;\n\
         }});\n\
         assert.deepStrictEqual(echo_action({{ TAG: 'Empty' }}), {{ TAG: 'Empty' }});\n\
         assert.deepStrictEqual(echo_action({{ TAG: 'Rename', _0: 'café' }}), {{ TAG: 'Rename', _0: 'café' }});\n\
         assert.deepStrictEqual(echo_action({{ TAG: 'SetFlag', flag: true }}), {{ TAG: 'SetFlag', flag: true }});\n\
         assert.deepStrictEqual(echo_action({{ TAG: 'SetFlag' }}), {{ TAG: 'SetFlag', flag: undefined }});\n\
         assert.strictEqual(inc_sentinel(undefined), undefined);\n\
         assert.strictEqual(inc_sentinel(null), undefined);\n\
         assert.strictEqual(inc_sentinel(9), 10);\n",
        jsast::stmt_to_string(&d_struct_err),
        jsast::stmt_to_string(&d_int_err),
        jsast::stmt_to_string(&d_action),
        jsast::stmt_to_string(&d_sentinel),
    );
    run_node_script(&js);
}

#[test]
fn export_out_body_handles_unit_plain_and_result_in_node() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let u32_ty = tt.int(false, 32);
    let i32_ty = tt.int(true, 32);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let res_str = tt.result(str_ty, str_ty);
    let promise_str = tt.typed_promise(str_ty, u32_ty);
    let raw_ptr = tt.raw_mut_ptr(i32_ty);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    // TypedPromise and raw *mut T are identity at the JS export boundary.
    assert!(!needs_rust_to_js(&cx, promise_str));
    assert!(!needs_js_to_rust(&cx, raw_ptr));
    assert!(!needs_rust_to_js(&cx, raw_ptr));

    let unit_fn = jsast::function(
        "out_unit",
        vec!["$p0".to_owned()],
        lower_export_out_body(&cx, "$p0", unit),
    );
    let str_fn = jsast::function(
        "out_str",
        vec!["$p0".to_owned()],
        lower_export_out_body(&cx, "$p0", str_ty),
    );
    let res_fn = jsast::function(
        "out_res",
        vec!["$p0".to_owned()],
        lower_export_out_body(&cx, "$p0", res_str),
    );
    let id_fn = jsast::function(
        "out_i32",
        vec!["$p0".to_owned()],
        lower_export_out_body(&cx, "$p0", i32_ty),
    );

    let js = format!(
        "{}\n{}\n{}\n{}\n\
         const mkStr = (s) => {{ const b = __rt.bstr_in(s); return {{ s: b, cap: b.length }}; }};\n\
         assert.strictEqual(out_unit(123), undefined);\n\
         assert.strictEqual(out_i32(42), 42);\n\
         assert.strictEqual(out_str(mkStr('async 🦀')), 'async 🦀');\n\
         assert.strictEqual(out_res({{ TAG: 'Ok', _0: mkStr('done') }}), 'done');\n\
         assert.throws(() => out_res({{ TAG: 'Err', _0: mkStr('async fail') }}), (e) => {{\n\
           assert.ok(e instanceof Error);\n\
           assert.strictEqual(e.message, 'async fail');\n\
           return true;\n\
         }});\n",
        jsast::stmt_to_string(&unit_fn),
        jsast::stmt_to_string(&str_fn),
        jsast::stmt_to_string(&res_fn),
        jsast::stmt_to_string(&id_fn),
    );
    run_node_script(&js);
}

#[test]
fn map_entries_and_hashmap_marshaling_in_node() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);

    let entries_str_i32 = tt.map_entries("JsMapEntries", str_ty, i32_ty, usize_ty, unit);
    let entries_i32_str = tt.map_entries("JsBTreeMapEntries", i32_ty, str_ty, usize_ty, unit);
    let hm_str_u32_tag = tt.std_hash_map(str_ty, u32_ty, u8_ty, u32_ty, usize_ty, unit);
    let hm_i32_str_int = tt.std_hash_map(i32_ty, str_ty, u8_ty, u32_ty, usize_ty, unit);
    let report_struct = tt.plain_struct("Report", &[("counts", hm_str_u32_tag), ("total", u32_ty)]);
    let host_hm_str = tt.mires_js_hash_map(str_ty, str_ty, u32_ty);
    let host_hm_i32 = tt.mires_js_hash_map(i32_ty, i32_ty, u32_ty);
    let _opt_str = tt.option(
        str_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let optional_map = tt.option(
        hm_str_u32_tag,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let missing = |ty| super::missing_entry_carrier(&tt.interns.types, &tt.interns, ty);
    assert_eq!(missing(hm_str_u32_tag), Some("HashMap"));
    assert_eq!(missing(optional_map), Some("HashMap"));
    assert_eq!(missing(entries_str_i32), None);
    assert_eq!(missing(host_hm_str), None);

    let native_heap = HeapPlan::test_unregistered();
    let raw_heap = HeapPlan::default();

    let cx_native = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &native_heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let cx_raw = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &raw_heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    assert!(needs_js_to_rust(&cx_native, entries_str_i32));
    assert!(needs_js_to_rust(&cx_native, entries_i32_str));
    assert!(needs_rust_to_js(&cx_native, hm_str_u32_tag));
    assert!(!needs_js_to_rust(&cx_native, hm_str_u32_tag));
    assert!(needs_rust_to_js(&cx_native, report_struct));
    assert!(needs_rust_to_js(&cx_native, host_hm_str));
    assert!(needs_rust_to_js(&cx_native, host_hm_i32));

    // 1. JsMapEntries<String, i32> input (native Vec + native String) -> returns raw Vec for inspection
    let f_in_str = dummy_func(vec![entries_str_i32], unit);
    let mut b_in_str = vec![jsast::ret(jsast::id("m"))];
    wrap_js_export(&cx_native, &f_in_str, &["m".to_owned()], &mut b_in_str);
    let d_in_str = jsast::function("in_str_map_native", vec!["m".to_owned()], b_in_str);

    // 2. JsMapEntries<String, i32> input (RawVec mode)
    let mut b_in_raw = vec![jsast::ret(jsast::id("m"))];
    wrap_js_export(&cx_raw, &f_in_str, &["m".to_owned()], &mut b_in_raw);
    let d_in_raw = jsast::function("in_str_map_raw", vec!["m".to_owned()], b_in_raw);

    // 3. JsBTreeMapEntries<i32, String> input (native Vec)
    let f_in_i32 = dummy_func(vec![entries_i32_str], unit);
    let mut b_in_i32 = vec![jsast::ret(jsast::id("m"))];
    wrap_js_export(&cx_native, &f_in_i32, &["m".to_owned()], &mut b_in_i32);
    let d_in_i32 = jsast::function("in_i32_map", vec!["m".to_owned()], b_in_i32);

    // 4. mires-std HashMap<String, u32> nested inside Report struct (native Vec + Tag)
    let f_rep = dummy_func(Vec::new(), report_struct);
    let mut b_rep = vec![jsast::ret(jsast::id("r"))];
    wrap_js_export(&cx_native, &f_rep, &[], &mut b_rep);
    let d_rep = jsast::function("out_report_native", vec!["r".to_owned()], b_rep);

    // 5. mires-std HashMap<i32, String> (RawVec + IntTag)
    let f_hm_i32 = dummy_func(Vec::new(), hm_i32_str_int);
    let mut b_hm_i32 = vec![jsast::ret(jsast::id("m"))];
    wrap_js_export(&cx_raw, &f_hm_i32, &[], &mut b_hm_i32);
    let d_hm_i32 = jsast::function("out_hm_i32_raw", vec!["m".to_owned()], b_hm_i32);

    let f_host_str = dummy_func(Vec::new(), host_hm_str);
    let mut b_host_str = vec![jsast::ret(jsast::id("m"))];
    wrap_js_export(&cx_native, &f_host_str, &[], &mut b_host_str);
    let d_host_str = jsast::function("out_host_hm_str", vec!["m".to_owned()], b_host_str);

    let f_host_i32 = dummy_func(Vec::new(), host_hm_i32);
    let mut b_host_i32 = vec![jsast::ret(jsast::id("m"))];
    wrap_js_export(&cx_native, &f_host_i32, &[], &mut b_host_i32);
    let d_host_i32 = jsast::function("out_host_hm_i32", vec!["m".to_owned()], b_host_i32);

    let js = format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n\
         const mkNStr = (s) => {{ const b = __rt.bstr_in(s); return {{ s: b, cap: b.length }}; }};\n\
         const mkRawStr = (s) => {{\n\
           const b = __rt.bstr_bytes_mut(__rt.bstr_in(s));\n\
           const ptr = b.$l === 0 ? 1 : __rt._register(b.$b, b.$l, false);\n\
           return {{ vec: {{ buf: {{ inner: {{ ptr, cap: b.$l, alloc: undefined }}, _marker: undefined }}, len: b.$l }} }};\n\
         }};\n\
         // JsMapEntries<String, i32> from plain object, JS Map, and null\n\
         const vObj = in_str_map_native({{ a: 1, 'café': 2 }});\n\
         assert.strictEqual(vObj.len, 2);\n\
         assert.strictEqual(__rt.bstr_out(vObj.buf[0][0].s), 'a');\n\
         assert.strictEqual(vObj.buf[0][1], 1);\n\
         assert.strictEqual(__rt.bstr_out(vObj.buf[1][0].s), 'café');\n\
         assert.strictEqual(vObj.buf[1][1], 2);\n\
         const vMap = in_str_map_native(new Map([['k', 99]]));\n\
         assert.strictEqual(vMap.len, 1);\n\
         assert.strictEqual(__rt.bstr_out(vMap.buf[0][0].s), 'k');\n\
         assert.strictEqual(vMap.buf[0][1], 99);\n\
         assert.strictEqual(in_str_map_native(undefined).len, 0);\n\
         const vRaw = in_str_map_raw({{ hi: 7 }});\n\
         assert.strictEqual(vRaw.len, 1);\n\
         const rEntry = vRaw.buf.inner.ptr.$b[vRaw.buf.inner.ptr.$o];\n\
         assert.strictEqual(rEntry[1], 7);\n\
         // JsBTreeMapEntries<i32, String> from JS Map and entries array\n\
         const bMap = in_i32_map(new Map([[10, 'ten'], [20, 'twenty']]));\n\
         assert.strictEqual(bMap.len, 2);\n\
         assert.strictEqual(bMap.buf[0][0], 10);\n\
         assert.strictEqual(__rt.bstr_out(bMap.buf[0][1].s), 'ten');\n\
         const bArr = in_i32_map([[3, 'three']]);\n\
         assert.strictEqual(bArr.len, 1);\n\
         assert.strictEqual(bArr.buf[0][0], 3);\n\
         // Report {{ counts: HashMap<String, u32>, total: u32 }} (native Vec dense SoA)\n\
         const rep = out_report_native({{\n\
           counts: {{\n\
             ctrl: {{ buf: new Uint8Array(0), len: 0 }},\n\
             slots: {{ buf: new Uint32Array(0), len: 0 }},\n\
             hashes: {{ buf: new Uint32Array(0), len: 0 }},\n\
             keys: {{ buf: [mkNStr('rust'), mkNStr('js')], len: 2 }},\n\
             vals: {{ buf: new Uint32Array([3, 5]), len: 2 }},\n\
             tombstones: 1, hash_builder: undefined\n\
           }},\n\
           total: 8\n\
         }});\n\
         assert.deepStrictEqual(rep, {{ counts: {{ rust: 3, js: 5 }}, total: 8 }});\n\
         // Empty HashMap\n\
         assert.deepStrictEqual(out_report_native({{\n\
           counts: {{\n\
             ctrl: {{ buf: new Uint8Array(0), len: 0 }},\n\
             slots: {{ buf: new Uint32Array(0), len: 0 }},\n\
             hashes: {{ buf: new Uint32Array(0), len: 0 }},\n\
             keys: {{ buf: [], len: 0 }},\n\
             vals: {{ buf: new Uint32Array(0), len: 0 }},\n\
             tombstones: 0, hash_builder: undefined\n\
           }},\n\
           total: 0\n\
         }}), {{ counts: {{}}, total: 0 }});\n\
         // mires-std HashMap<i32, String> (RawVec dense SoA)\n\
         const rawKeys = [7, 9];\n\
         const rawVals = [mkRawStr('seven'), mkRawStr('nine')];\n\
         const outMap = out_hm_i32_raw({{\n\
           keys: {{ buf: {{ inner: {{ ptr: {{ $b: rawKeys, $o: 0 }}, cap: 2, alloc: undefined }}, _marker: undefined }}, len: 2 }},\n\
           vals: {{ buf: {{ inner: {{ ptr: {{ $b: rawVals, $o: 0 }}, cap: 2, alloc: undefined }}, _marker: undefined }}, len: 2 }},\n\
           tombstones: 1, hash_builder: undefined\n\
         }});\n\
         assert.ok(outMap instanceof Map);\n\
         assert.strictEqual(outMap.size, 2);\n\
         assert.strictEqual(outMap.get(7), 'seven');\n\
         assert.strictEqual(outMap.get(9), 'nine');\n\
         const emptyRawMap = out_hm_i32_raw({{\n\
           keys: {{ buf: {{ inner: {{ ptr: 8, cap: 0, alloc: undefined }}, _marker: undefined }}, len: 0 }},\n\
           vals: {{ buf: {{ inner: {{ ptr: 8, cap: 0, alloc: undefined }}, _marker: undefined }}, len: 0 }},\n\
           tombstones: 0, hash_builder: undefined\n\
         }});\n\
         assert.ok(emptyRawMap instanceof Map && emptyRawMap.size === 0);\n\
         // mires::collections::HashMap<String, String> (with Option<String> Tag in TypeTable)\n\
         const hostStr = new Map([\n\
           [__rt.bstr_in('greeting'), {{ value: {{ TAG: 'Some', _0: mkNStr('héllo') }} }}],\n\
           [__rt.bstr_in('dead'), {{ value: {{ TAG: 'None' }} }}],\n\
         ]);\n\
         assert.deepStrictEqual(out_host_hm_str(hostStr), {{ greeting: 'héllo' }});\n\
         // mires::collections::HashMap<i32, i32> (dynamic MapEntry unwrap: Tag + NullNiche)\n\
         const hostI32 = new Map([\n\
           [1, {{ value: {{ TAG: 'Some', _0: 100 }} }}],\n\
           [2, {{ value: 200 }}],\n\
           [3, {{ value: null }}],\n\
         ]);\n\
         const outHostI32 = out_host_hm_i32(hostI32);\n\
         assert.ok(outHostI32 instanceof Map);\n\
         assert.strictEqual(outHostI32.size, 2);\n\
         assert.strictEqual(outHostI32.get(1), 100);\n\
         assert.strictEqual(outHostI32.get(2), 200);\n",
        jsast::stmt_to_string(&d_in_str),
        jsast::stmt_to_string(&d_in_raw),
        jsast::stmt_to_string(&d_in_i32),
        jsast::stmt_to_string(&d_rep),
        jsast::stmt_to_string(&d_hm_i32),
        jsast::stmt_to_string(&d_host_str),
        jsast::stmt_to_string(&d_host_i32),
    );
    run_node_script(&js);
}

#[test]
fn lower_item_short_circuits_js_export_out_and_collects_rt_refs() {
    use mires_object::item::JsName;
    use mires_object::jir::semantic::{
        BasicBlock, BlockId, Body, BodySemantic, Call, CallSemantic, Callee, DirectItemRef, FnBody,
        Local, LocalId, LocalRole, Place, Terminator, Unwind,
    };

    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let js_val = tt.host_value(u32_ty);
    let dummy_callee = tt.interns.intern_str("never_emit_dummy_callee");

    // Dummy MIR body calls `never_emit_dummy_callee` (simulating `ManuallyDrop::new` +
    // `JsValue::undefined()`). `BodySemantic::JsExportOut` MUST short-circuit before lowering
    // this MIR so `never_emit_dummy_callee` is absent from both JS and `refs`, while `__rt`
    // (needed for `bstr_out` / `bytes_str`) IS recorded in `refs`.
    let body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            instantiation: 1,
        },
        locals: mires_object::index_vec::IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: js_val,
            },
            Local {
                role: LocalRole::Argument,
                ty: str_ty,
            },
        ]),
        blocks: mires_object::index_vec::IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 100,
                            },
                            instantiation: 1,
                        },
                        link_name: dummy_callee,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: Vec::new(),
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: js_val,
                    },
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ]),
        semantic: BodySemantic::JsExportOut,
        signature: Signature {
            arguments: vec![str_ty],
            result: js_val,
            abi: AbiSignature {
                parameters: 1,
                inline: mires_object::jir::semantic::InlineHint::Never,
                ..AbiSignature::default()
            },
        },
    });

    let heap = HeapPlan::test_unregistered();
    let opts = crate::opts::Opts::default();
    let name = JsName::new("__mires_export_out$h0123456789abcdef".to_owned());
    let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
        name.clone(),
        Some(body.item()),
    )
    .with_abi(Some(body.as_fn().unwrap().signature.abi));
    let _plans_1 = crate::lower::WholeProgramPlans {
        items: crate::lower::js::host::EMPTY_ITEMS,
        drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
        vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        heap: &heap,
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let _phase_1 = crate::lower::LoweringPhase::Final {
        abi: None,
        bigints: None,
    };
    let input = crate::lower::LowerInput {
        name: &name,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        table: &tt.interns.types,
        interns: &tt.interns,
        opts: &opts,
        summary: &summary,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_1,
        ascii: None,
    };
    let lowered = crate::lower::lower_item(&input, _phase_1).expect("JsExportOut lowers cleanly");
    let printed = jsast::stmt_to_string(&lowered.decl);
    assert!(
        !printed.contains("never_emit_dummy_callee"),
        "dummy MIR body must be bypassed:\n{printed}"
    );
    assert!(
        !lowered.refs.contains("never_emit_dummy_callee"),
        "dummy callee must not appear in refs: {:?}",
        lowered.refs
    );
    assert!(
        lowered.refs.contains("__rt"),
        "marshaled return must record `__rt` in refs: {:?}",
        lowered.refs
    );
    assert!(
        printed.contains("__rt.bstr_out($p0.s)"),
        "expected native String conversion in body:\n{printed}"
    );
}

#[test]
fn separate_js_export_wrapper_skips_identity_and_wraps_marshaled_signatures() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let usize_ty = tt.int(false, 32);
    let i32_ty = tt.int(true, 32);
    let bool_ty = tt.bool_ty();
    let str_ref = tt.str_ref();
    let string_ty = tt.string(u8_ty, usize_ty, unit);
    let vec_i32 = tt.vec(i32_ty, usize_ty, unit);
    let opt_string = tt.option(
        string_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let res_vec_str = tt.result(vec_i32, string_ty);

    let heap_default = HeapPlan::default();
    let heap_native = HeapPlan::test_unregistered();
    let cx_default = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap_default,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let cx_bstr = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap_native,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    // Pure primitive signature emits zero wrapper (None).
    let prim_sig = Signature {
        arguments: vec![i32_ty],
        result: bool_ty,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    assert!(!needs_js_export_wrapper(&cx_default, &prim_sig));
    assert!(
        build_js_export_wrapper(&cx_default, "prim_fn", "prim_fn$rs", &prim_sig, None).is_none()
    );

    // Under ByteStr, a `&str` parameter requires one thin wrapper with `__rt.bstr_in`.
    let id_sig = Signature {
        arguments: vec![i32_ty, str_ref],
        result: bool_ty,
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
    };
    assert!(needs_js_export_wrapper(&cx_bstr, &id_sig));
    let bstr_id_decl = build_js_export_wrapper(&cx_bstr, "id_fn", "id_fn$rs", &id_sig, None)
        .expect("bstr wrapper emitted");
    let bstr_id_js = jsast::stmt_to_string(&bstr_id_decl);
    assert!(
        bstr_id_js.contains("function id_fn(a0, a1)"),
        "{bstr_id_js}"
    );
    assert!(
        bstr_id_js.contains("id_fn$rs(a0, __rt.bstr_in(a1))"),
        "{bstr_id_js}"
    );

    // `fn render_markdown(&str) -> String` (npm-markdown shape):
    // Default heap converts `&str` via `bstr_in` and return `String` via `bstr_out(bstr_of(...))`.
    let md_sig = Signature {
        arguments: vec![str_ref],
        result: string_ty,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let md_default = jsast::stmt_to_string(
        &build_js_export_wrapper(
            &cx_default,
            "render_markdown",
            "render_markdown$rs",
            &md_sig,
            None,
        )
        .expect("default wrapper"),
    );
    assert!(md_default.contains("__rt.bstr_in(a0)"), "{md_default}");
    assert!(md_default.contains("__rt.bstr_of"), "{md_default}");
    assert!(md_default.contains("__rt.bstr_out"), "{md_default}");

    // Under `bstr + native_string`, one wrapper does BOTH `bstr_in` and `bstr_out` with zero UTF-16 helpers.
    let md_bstr = jsast::stmt_to_string(
        &build_js_export_wrapper(
            &cx_bstr,
            "render_markdown",
            "render_markdown$rs",
            &md_sig,
            None,
        )
        .expect("bstr wrapper"),
    );
    assert!(
        md_bstr.contains("__rt.bstr_out(render_markdown$rs(__rt.bstr_in(a0)).s)"),
        "{md_bstr}"
    );
    assert!(!md_bstr.contains("str_bytes"), "{md_bstr}");
    assert!(!md_bstr.contains("bytes_str"), "{md_bstr}");

    // Complex `fn(Option<String>) -> Result<Vec<i32>, String>` wrapper unwraps Ok / throws Err.
    let complex_sig = Signature {
        arguments: vec![opt_string],
        result: res_vec_str,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let complex_js = jsast::stmt_to_string(
        &build_js_export_wrapper(
            &cx_bstr,
            "parse_items",
            "parse_items$rs",
            &complex_sig,
            None,
        )
        .expect("complex wrapper"),
    );
    assert!(complex_js.contains("parse_items$rs("), "{complex_js}");
    assert!(complex_js.contains("throw "), "{complex_js}");
}

#[test]
fn box_and_recursive_expr_tree_depth_25_roundtrip_in_node() {
    let mut tt = TestTypes::new();
    let i32_ty = tt.int(true, 32);
    let unit_ty = tt.unit();
    let box_unit = tt.box_ty(unit_ty);

    // Self-recursive `enum ExprTree { Lit(i32), Neg(Box<ExprTree>), Add(Box<ExprTree>, Box<ExprTree>) }`.
    let expr_id = tt.id();
    let expr_def = tt.def();
    let box_expr = tt.box_ty(expr_id);
    let s_lit = tt.interns.intern_str("Lit");
    let s_neg = tt.interns.intern_str("Neg");
    let s_add = tt.interns.intern_str("Add");
    let s_0 = tt.interns.intern_str("_0");
    let s_1 = tt.interns.intern_str("_1");
    tt.insert(TypeDescriptor {
        id: expr_id,
        name: None,
        kind: TypeKind::Adt {
            def: expr_def,
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_lit,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: i32_ty,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_neg,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: box_expr,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                    VariantDescriptor {
                        name: s_add,
                        fields: mires_object::index_vec::IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: box_expr,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_1),
                                ty: box_expr,
                                offset: 4,
                            },
                        ]),
                        logical_discr: 2,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(mires_object::jir::types::DropKind::Structural),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: expr_id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Enum(
                mires_object::jir::types::WireEnumRepr::Tag { fieldless: false },
            ),
            is_freeze: false,
        },
    });

    let sig = Signature {
        arguments: vec![expr_id],
        result: expr_id,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let zst_sig = Signature {
        arguments: vec![box_unit],
        result: box_unit,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };

    let mut script = String::new();
    for (label, typed_heap) in [("typed", true), ("raw", false)] {
        let heap = if typed_heap {
            HeapPlan::test_unregistered()
        } else {
            HeapPlan::default()
        };
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap,
            str_repr: crate::lower::StrWireRepr::Bytes,
        };
        let mut recorder = MarshalRecorder::new();
        recorder.record_signature(&cx, &sig);
        recorder.record_signature(&cx, &zst_sig);
        let mut pool = recorder.finalize();
        let export_name = format!("roundtrip_{label}");
        let inner_name = format!("inner_{label}");
        let decl = pool
            .build_export_wrapper(&cx, &export_name, &inner_name, &sig, None)
            .expect("recursive ExprTree wrapper emitted");
        let zst_name = format!("zst_{label}");
        let zst_inner = format!("zst_inner_{label}");
        let zst_decl = pool
            .build_export_wrapper(&cx, &zst_name, &zst_inner, &zst_sig, None)
            .expect("Box<()> wrapper emitted");
        let helpers = pool.finish();
        assert!(
            helpers.iter().any(|(n, _)| n.starts_with("$m_in_")),
            "expected recursive JS->Rust helper for ExprTree ({label})"
        );
        assert!(
            helpers.iter().any(|(n, _)| n.starts_with("$m_out_")),
            "expected recursive Rust->JS helper for ExprTree ({label})"
        );
        let mut helpers_js = String::new();
        for (_, h) in &helpers {
            helpers_js.push_str(&jsast::stmt_to_string(h));
            helpers_js.push('\n');
        }
        script.push_str(&format!(
            "(() => {{\n\
             {helpers_js}\n\
             function {inner_name}(e) {{\n\
               // Verify internal Box<ExprTree> representation: slot {{$b, $o}} and (in raw mode) _blocks entry.\n\
               function checkBox(p) {{\n\
                 assert.strictEqual(typeof p, 'object');\n\
                 assert.ok(Array.isArray(p.$b));\n\
                 assert.strictEqual(p.$o, 0);\n\
                 if (!{typed_heap}) {{\n\
                   const meta = __rt._blocks.get(p.$b);\n\
                   assert.ok(meta, 'raw mode Box must be registered in __rt._blocks');\n\
                   assert.strictEqual(meta.es, 12);\n\
                   assert.strictEqual(meta.fresh, false);\n\
                 }}\n\
               }}\n\
               let cur = e;\n\
               let depth = 0;\n\
               while (cur.TAG !== 'Lit') {{\n\
                 depth++;\n\
                 if (cur.TAG === 'Neg') {{ checkBox(cur._0); cur = cur._0.$b[cur._0.$o]; }}\n\
                 else if (cur.TAG === 'Add') {{ checkBox(cur._0); checkBox(cur._1); cur = cur._1.$b[cur._1.$o]; }}\n\
               }}\n\
               assert.strictEqual(depth, 26);\n\
               return e;\n\
             }}\n\
             function {zst_inner}(p) {{ assert.strictEqual(p, 1); return p; }}\n\
             {}\n\
             {}\n\
             let tree = {{ TAG: 'Lit', _0: 7 }};\n\
             for (let i = 0; i < 26; i++) {{\n\
               tree = (i % 2 === 0)\n\
                 ? {{ TAG: 'Neg', _0: tree }}\n\
                 : {{ TAG: 'Add', _0: {{ TAG: 'Lit', _0: i }}, _1: tree }};\n\
             }}\n\
             const out = {export_name}(tree);\n\
             assert.deepStrictEqual(out, tree);\n\
             assert.strictEqual({zst_name}(undefined), undefined);\n\
             }})();\n",
            jsast::stmt_to_string(&decl),
            jsast::stmt_to_string(&zst_decl),
        ));
    }
    run_node_script(&script);
}

#[test]
fn set_entries_std_hashset_and_host_hashset_roundtrip_in_node() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let u32_ty = tt.int(false, 32);
    let i32_ty = tt.int(true, 32);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);

    let js_set_str = tt.set_entries("JsSetEntries", str_ty, usize_ty, unit);
    let js_bset_i32 = tt.set_entries("JsBTreeSetEntries", i32_ty, usize_ty, unit);
    let std_hs_str = tt.std_hash_set(str_ty, u8_ty, u32_ty, usize_ty, unit);
    let tag_bag = tt.plain_struct("TagBag", &[("owner", str_ty), ("tags", std_hs_str)]);
    let host_hs_str = tt.mires_js_hash_set(str_ty, u32_ty);

    let heap_native = HeapPlan::test_unregistered();
    let cx_bstr = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap_native,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    let set_str_sig = Signature {
        arguments: vec![js_set_str],
        result: js_set_str,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let set_i32_sig = Signature {
        arguments: vec![js_bset_i32],
        result: js_bset_i32,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let bag_sig = Signature {
        arguments: Vec::new(),
        result: tag_bag,
        abi: AbiSignature::default(),
    };
    let host_sig = Signature {
        arguments: Vec::new(),
        result: host_hs_str,
        abi: AbiSignature::default(),
    };

    let d_str = build_js_export_wrapper(&cx_bstr, "echo_set_str", "id_rs", &set_str_sig, None)
        .expect("set_str wrapper");
    let d_i32 = build_js_export_wrapper(&cx_bstr, "echo_set_i32", "id_rs", &set_i32_sig, None)
        .expect("set_i32 wrapper");
    let d_bag = build_js_export_wrapper(&cx_bstr, "get_bag", "bag_rs", &bag_sig, None)
        .expect("bag wrapper");
    let d_host = build_js_export_wrapper(&cx_bstr, "get_host_set", "host_rs", &host_sig, None)
        .expect("host_set wrapper");

    let js = format!(
        "function id_rs(x) {{ return x; }}\n\
         function bag_rs() {{\n\
           return {{\n\
             owner: {{ s: __rt.bstr_in('alice'), cap: 5 }},\n\
             tags: {{\n\
               map: {{\n\
                 keys: {{\n\
                   buf: [\n\
                     {{ s: __rt.bstr_in('__proto__'), cap: 9 }},\n\
                     {{ s: __rt.bstr_in('rust🦀'), cap: 8 }}\n\
                   ],\n\
                   len: 2\n\
                 }},\n\
                 vals: {{ buf: [], len: 2 }},\n\
                 tombstones: 1, hash_builder: undefined\n\
               }}\n\
             }}\n\
           }};\n\
         }}\n\
         function host_rs() {{\n\
           const m = new Map();\n\
           m.set(__rt.bstr_in('alpha'), true);\n\
           m.set(__rt.bstr_in('βeta'), true);\n\
           return m;\n\
         }}\n\
         {}\n{}\n{}\n{}\n\
         const s1 = echo_set_str(new Set(['__proto__', 'hello 🌍']));\n\
         assert.ok(s1 instanceof Set);\n\
         assert.deepStrictEqual(Array.from(s1), ['__proto__', 'hello 🌍']);\n\
         const s1Arr = echo_set_str(['from-array']);\n\
         assert.deepStrictEqual(Array.from(s1Arr), ['from-array']);\n\
         assert.strictEqual(echo_set_str(null).size, 0);\n\
         const s2 = echo_set_i32(new Set([-5, 0, 42]));\n\
         assert.ok(s2 instanceof Set);\n\
         assert.deepStrictEqual(Array.from(s2), [-5, 0, 42]);\n\
         const bag = get_bag();\n\
         assert.strictEqual(bag.owner, 'alice');\n\
         assert.ok(bag.tags instanceof Set);\n\
         assert.deepStrictEqual(Array.from(bag.tags), ['__proto__', 'rust🦀']);\n\
         const hs = get_host_set();\n\
         assert.ok(hs instanceof Set);\n\
         assert.deepStrictEqual(Array.from(hs), ['alpha', 'βeta']);\n",
        jsast::stmt_to_string(&d_str),
        jsast::stmt_to_string(&d_i32),
        jsast::stmt_to_string(&d_bag),
        jsast::stmt_to_string(&d_host),
    );
    run_node_script(&js);
}

#[test]
fn shared_marshal_pool_deduplicates_helpers_across_exports() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let vec_str = tt.vec(str_ty, usize_ty, unit);
    let user = tt.plain_struct("UserRecord", &[("name", str_ty), ("tags", vec_str)]);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let sig = Signature {
        arguments: vec![user],
        result: user,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };

    let mut recorder = MarshalRecorder::new();
    recorder.record_signature(&cx, &sig);
    recorder.record_signature(&cx, &sig);
    recorder.record_signature(&cx, &sig);
    let mut pool = recorder.finalize();
    let w1 = pool
        .build_export_wrapper(&cx, "export_a", "id_rs", &sig, None)
        .expect("export_a");
    let w2 = pool
        .build_export_wrapper(&cx, "export_b", "id_rs", &sig, None)
        .expect("export_b");
    let w3 = pool
        .build_export_wrapper(&cx, "export_c", "id_rs", &sig, None)
        .expect("export_c");
    let helpers = pool.finish();
    let in_helpers: Vec<_> = helpers
        .iter()
        .filter(|(n, _)| n.starts_with("$m_in_"))
        .collect();
    let out_helpers: Vec<_> = helpers
        .iter()
        .filter(|(n, _)| n.starts_with("$m_out_"))
        .collect();
    // `UserRecord` (shared across 3 exports) + `String` (shared across `name` and `tags`) ->
    // 2 JS->Rust helpers total across all 3 exports; 1 Rust->JS helper (`UserRecord`, since
    // native `String` Rust->JS is a tiny inline `__rt.bstr_out(v.s)`).
    assert_eq!(
        in_helpers.len(),
        2,
        "JS->Rust helpers deduplicated across all 3 exports"
    );
    assert_eq!(
        out_helpers.len(),
        1,
        "Rust->JS helper deduplicated across all 3 exports"
    );

    let w1_js = jsast::stmt_to_string(&w1);
    let w2_js = jsast::stmt_to_string(&w2);
    let w3_js = jsast::stmt_to_string(&w3);
    for w_js in [&w1_js, &w2_js, &w3_js] {
        assert!(w_js.contains("$m_in_0("), "{w_js}");
        assert!(w_js.contains("$m_out_0("), "{w_js}");
    }

    let mut script = String::from("function id_rs(x) { return x; }\n");
    for (_, h) in &helpers {
        script.push_str(&jsast::stmt_to_string(h));
        script.push('\n');
    }
    script.push_str(&w1_js);
    script.push('\n');
    script.push_str(&w2_js);
    script.push('\n');
    script.push_str(&w3_js);
    script.push_str(
        "\nconst input = { name: 'ada', tags: ['a', 'b'] };\n\
         assert.deepStrictEqual(export_a(input), input);\n\
         assert.deepStrictEqual(export_b(input), input);\n\
         assert.deepStrictEqual(export_c(input), input);\n",
    );
    run_node_script(&script);
}

#[test]
fn marshal_plan_unifies_classification_across_directions_and_modes() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let str_ref = tt.str_ref();
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let vec_i32 = tt.vec(i32_ty, usize_ty, unit);
    let slice_i32 = tt.slice_ref(i32_ty);
    let box_i32 = tt.box_ty(i32_ty);
    let opt_i32 = tt.option(
        i32_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let map_entries = tt.map_entries("JsMapEntries", str_ty, i32_ty, usize_ty, unit);
    let set_entries = tt.set_entries("JsSetEntries", str_ty, usize_ty, unit);
    let std_hm = tt.std_hash_map(str_ty, u32_ty, u8_ty, u32_ty, usize_ty, unit);
    let std_hs = tt.std_hash_set(str_ty, u8_ty, u32_ty, usize_ty, unit);
    let host_hm = tt.mires_js_hash_map(str_ty, i32_ty, u32_ty);
    let host_hm_zst = tt.mires_js_hash_map(str_ty, unit, u32_ty);
    let host_hs = tt.mires_js_hash_set(str_ty, u32_ty);
    let id_struct = tt.plain_struct("Point", &[("x", i32_ty), ("y", i32_ty)]);
    let conv_struct = tt.plain_struct("Named", &[("name", str_ty), ("id", i32_ty)]);
    let nested_res_id = tt.result(i32_ty, u32_ty);
    let nested_res_conv = tt.result(str_ty, i32_ty);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    let in_bstr = ConvertMode::export_in(false);
    let out_bstr = ConvertMode::export_out();

    assert!(classify(&cx, unit, in_bstr).1.is_identity());
    assert!(classify(&cx, id_struct, in_bstr).1.is_identity());
    assert!(matches!(
        classify(&cx, str_ref, in_bstr).1,
        MarshalPlan::StrRef
    ));
    assert!(matches!(
        classify(&cx, str_ty, in_bstr).1,
        MarshalPlan::String { .. }
    ));
    assert!(matches!(
        classify(&cx, vec_i32, in_bstr).1,
        MarshalPlan::Vec { .. }
    ));
    assert!(matches!(
        classify(&cx, slice_i32, in_bstr).1,
        MarshalPlan::Slice { .. }
    ));
    assert!(matches!(
        classify(&cx, box_i32, in_bstr).1,
        MarshalPlan::Box(_)
    ));
    assert!(matches!(
        classify(&cx, opt_i32, in_bstr).1,
        MarshalPlan::Option(_)
    ));
    assert!(matches!(
        classify(&cx, map_entries, in_bstr).1,
        MarshalPlan::MapEntries(_)
    ));
    assert!(matches!(
        classify(&cx, set_entries, in_bstr).1,
        MarshalPlan::SetEntries(_)
    ));
    // Rust→JS-only `mires-std` maps/sets are Identity in JsToRust and active in RustToJs.
    for ty in [std_hm, std_hs] {
        assert!(classify(&cx, ty, in_bstr).1.is_identity());
    }
    assert!(matches!(
        classify(&cx, std_hm, out_bstr).1,
        MarshalPlan::StdHashMap(_)
    ));
    assert!(matches!(
        classify(&cx, std_hs, out_bstr).1,
        MarshalPlan::StdHashSet(_)
    ));
    assert!(matches!(
        classify(&cx, host_hm, in_bstr).1,
        MarshalPlan::HostHashMap(_)
    ));
    assert!(matches!(
        classify(&cx, host_hs, in_bstr).1,
        MarshalPlan::HostHashSet(_)
    ));
    assert!(matches!(
        classify(&cx, host_hm, out_bstr).1,
        MarshalPlan::HostHashMap(_)
    ));
    assert!(matches!(
        classify(&cx, host_hs, out_bstr).1,
        MarshalPlan::HostHashSet(_)
    ));
    assert_eq!(
        classify(&cx, host_hm, in_bstr).1.child_types(&cx, in_bstr),
        vec![i32_ty]
    );
    assert!(classify(&cx, host_hm_zst, in_bstr)
        .1
        .child_types(&cx, in_bstr)
        .is_empty());
    assert!(classify(&cx, host_hs, in_bstr)
        .1
        .child_types(&cx, in_bstr)
        .is_empty());
    assert!(matches!(
        classify(&cx, conv_struct, in_bstr).1,
        MarshalPlan::Struct { .. }
    ));
    // Non-top-level Result<T, E> falls through to Enum classification.
    assert!(classify(&cx, nested_res_id, in_bstr).1.is_identity());
    assert!(matches!(
        classify(&cx, nested_res_conv, in_bstr).1,
        MarshalPlan::EnumTagged { .. }
    ));
    // Top-level ReturnPlan always captures Result<T, E> even when payloads are identity.
    assert!(matches!(
        classify_return(&cx, nested_res_id),
        ReturnPlan::Result(_)
    ));
    assert!(matches!(classify_return(&cx, unit), ReturnPlan::Zst));
    assert!(matches!(classify_return(&cx, str_ty), ReturnPlan::Value(_)));

    // Verify hoisting policy matches native_string / typed_heap settings.
    assert!(classify(&cx, str_ty, in_bstr)
        .1
        .is_worth_hoisting(&cx, in_bstr));
    assert!(!classify(&cx, str_ty, out_bstr)
        .1
        .is_worth_hoisting(&cx, out_bstr));
    assert!(!classify(&cx, box_i32, in_bstr)
        .1
        .is_worth_hoisting(&cx, in_bstr));
    assert!(!classify(&cx, opt_i32, in_bstr)
        .1
        .is_worth_hoisting(&cx, in_bstr));
    assert!(classify(&cx, host_hm, in_bstr)
        .1
        .is_worth_hoisting(&cx, in_bstr));
    assert!(classify(&cx, host_hs, in_bstr)
        .1
        .is_worth_hoisting(&cx, in_bstr));
}

#[test]
fn host_hashmap_string_string_js_to_rust_and_roundtrip_in_node() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let host_hm = tt.mires_js_hash_map(str_ty, str_ty, u32_ty);
    let opt_str = tt.option(
        str_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let _entry = tt.mires_js_map_entry(str_ty, opt_str);

    let sig = Signature {
        arguments: vec![host_hm],
        result: host_hm,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let modes = [
        ("bstr", HeapPlan::test_unregistered(), true, false),
        (
            "fat_str",
            HeapPlan::test_unregistered().with_native_string(false),
            false,
            true,
        ),
    ];

    let mut script = String::new();
    for (label, heap, bstr, fat_str) in modes {
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap,
            str_repr: crate::lower::StrWireRepr::from_fat(fat_str),
        };
        assert!(needs_js_to_rust(&cx, host_hm));
        assert!(needs_rust_to_js(&cx, host_hm));
        let fn_name = format!("echo_hm_{label}");
        let inner_name = format!("inner_hm_{label}");
        let decl = build_js_export_wrapper(&cx, &fn_name, &inner_name, &sig, None)
            .expect("host_hm wrapper");
        let decl_js = jsast::stmt_to_string(&decl);
        if bstr {
            assert!(decl_js.contains("__rt.bstr_in($eb_p4[0])"), "{decl_js}");
        } else {
            assert!(!decl_js.contains("__rt.bstr_in($eb_p4[0])"), "{decl_js}");
        }
        script.push_str(&format!(
            "(() => {{\n\
             function {inner_name}(m) {{\n\
               assert.ok(m instanceof Map, '{label}: inner must receive host Map');\n\
               for (const [k, entry] of m.entries()) {{\n\
                 assert.strictEqual(typeof k, 'string');\n\
                 assert.strictEqual(typeof entry, 'object');\n\
                 assert.strictEqual(entry.value.TAG, 'Some');\n\
               }}\n\
               if (m.size > 0 && {bstr}) {{\n\
                 assert.ok(m.has(__rt.bstr_in('café')) || m.has(__rt.bstr_in('__proto__')) || m.has(__rt.bstr_in('k')));\n\
               }} else if (m.size > 0) {{\n\
                 assert.ok(m.has('café') || m.has('__proto__') || m.has('k'));\n\
               }}\n\
               return m;\n\
             }}\n\
             {decl_js}\n\
             // Plain JS object input\n\
             assert.deepStrictEqual({fn_name}({{ 'café': 'héllo 🦀', a: 'ok' }}), {{ 'café': 'héllo 🦀', a: 'ok' }});\n\
             // JS Map input\n\
             assert.deepStrictEqual({fn_name}(new Map([['k', 'v'], ['café', 'latte']])), {{ k: 'v', 'café': 'latte' }});\n\
             // __proto__ via JSON.parse and via Map without prototype pollution\n\
             const protoObj = JSON.parse('{{\"__proto__\":\"polluted\",\"café\":\"ok\"}}');\n\
             const outProto = {fn_name}(protoObj);\n\
             assert.strictEqual(Object.getPrototypeOf(outProto), Object.prototype);\n\
             assert.strictEqual(({{}}).polluted, undefined);\n\
             assert.strictEqual(Object.prototype.hasOwnProperty.call(outProto, '__proto__'), true);\n\
             assert.strictEqual(outProto['__proto__'], 'polluted');\n\
             assert.strictEqual(outProto['café'], 'ok');\n\
             const outProtoMap = {fn_name}(new Map([['__proto__', 'safe']]));\n\
             assert.strictEqual(Object.prototype.hasOwnProperty.call(outProtoMap, '__proto__'), true);\n\
             assert.strictEqual(outProtoMap['__proto__'], 'safe');\n\
             // null / undefined -> empty Map -> {{}}\n\
             assert.deepStrictEqual({fn_name}(null), {{}});\n\
             assert.deepStrictEqual({fn_name}(undefined), {{}});\n\
             }})();\n"
        ));
    }
    run_node_script(&script);
}

#[test]
fn host_hashmap_i32_struct_null_niche_and_cross_cgu_fallback_in_node() {
    let heap = HeapPlan::test_unregistered();

    // Case A: local TypeTable has `MapEntry<Item>` with `NullNiche` `Option<Item>`.
    let mut tt_niche = TestTypes::new();
    let u8_a = tt_niche.int(false, 8);
    let i32_a = tt_niche.int(true, 32);
    let u32_a = tt_niche.int(false, 32);
    let usize_a = tt_niche.int(false, 32);
    let unit_a = tt_niche.unit();
    let str_a = tt_niche.string(u8_a, usize_a, unit_a);
    let item_a = tt_niche.plain_struct("Item", &[("label", str_a), ("count", i32_a)]);
    let opt_item_niche = tt_niche.option(
        item_a,
        EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        }),
    );
    let _entry_a = tt_niche.mires_js_map_entry(item_a, opt_item_niche);
    let hm_niche = tt_niche.mires_js_hash_map(i32_a, item_a, u32_a);
    let cx_niche = BoundaryCx {
        table: &tt_niche.interns.types,
        interns: &tt_niche.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let sig_niche = Signature {
        arguments: vec![hm_niche],
        result: hm_niche,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let decl_niche =
        build_js_export_wrapper(&cx_niche, "echo_niche", "inner_niche", &sig_niche, None)
            .expect("niche wrapper");

    // Case B: cross-CGU fallback — NO `MapEntry` and NO `Option` in local TypeTable.
    let mut tt_fb = TestTypes::new();
    let u8_b = tt_fb.int(false, 8);
    let i32_b = tt_fb.int(true, 32);
    let u32_b = tt_fb.int(false, 32);
    let usize_b = tt_fb.int(false, 32);
    let unit_b = tt_fb.unit();
    let str_b = tt_fb.string(u8_b, usize_b, unit_b);
    let item_b = tt_fb.plain_struct("Item", &[("label", str_b), ("count", i32_b)]);
    let hm_fb = tt_fb.mires_js_hash_map(i32_b, item_b, u32_b);
    let hm_zst = tt_fb.mires_js_hash_map(i32_b, unit_b, u32_b);
    let cx_fb = BoundaryCx {
        table: &tt_fb.interns.types,
        interns: &tt_fb.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let sig_fb = Signature {
        arguments: vec![hm_fb],
        result: hm_fb,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let sig_zst = Signature {
        arguments: vec![hm_zst],
        result: hm_zst,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let decl_fb = build_js_export_wrapper(&cx_fb, "echo_fb", "inner_fb", &sig_fb, None)
        .expect("fallback wrapper");
    let decl_zst = build_js_export_wrapper(&cx_fb, "echo_zst", "inner_zst", &sig_zst, None)
        .expect("zst wrapper");

    let js = format!(
        "function inner_niche(m) {{\n\
           assert.ok(m instanceof Map);\n\
           if (m.has(1)) {{\n\
             const e = m.get(1);\n\
             assert.strictEqual(e.value.TAG, undefined, 'NullNiche stores payload directly');\n\
             assert.strictEqual(__rt.bstr_out(e.value.label.s), 'one');\n\
             assert.strictEqual(e.value.count, 10);\n\
           }}\n\
           return m;\n\
         }}\n\
         function inner_fb(m) {{\n\
           assert.ok(m instanceof Map);\n\
           if (m.has(1)) {{\n\
             const e = m.get(1);\n\
             assert.strictEqual(e.value.TAG, 'Some', 'fallback wraps in baseline Tag Some');\n\
             assert.strictEqual(__rt.bstr_out(e.value._0.label.s), 'one');\n\
             assert.strictEqual(e.value._0.count, 10);\n\
           }}\n\
           return m;\n\
         }}\n\
         function inner_zst(m) {{\n\
           assert.ok(m instanceof Map);\n\
           if (m.has(7)) {{\n\
             assert.deepStrictEqual(m.get(7), {{ value: {{ TAG: 'Some', _0: undefined }} }});\n\
           }}\n\
           return m;\n\
         }}\n\
         {}\n{}\n{}\n\
         const inp = new Map([[1, {{ label: 'one', count: 10 }}], [2, {{ label: 'twö', count: -5 }}]]);\n\
         for (const fn of [echo_niche, echo_fb]) {{\n\
           const out = fn(inp);\n\
           assert.ok(out instanceof Map && out.size === 2);\n\
           assert.deepStrictEqual(out.get(1), {{ label: 'one', count: 10 }});\n\
           assert.deepStrictEqual(out.get(2), {{ label: 'twö', count: -5 }});\n\
           // Iterable of [k, v] pairs\n\
           const fromIter = fn([[3, {{ label: 'three', count: 30 }}]]);\n\
           assert.ok(fromIter instanceof Map && fromIter.size === 1);\n\
           assert.deepStrictEqual(fromIter.get(3), {{ label: 'three', count: 30 }});\n\
           // null / undefined -> empty Map\n\
           assert.strictEqual(fn(null).size, 0);\n\
           assert.strictEqual(fn(undefined).size, 0);\n\
         }}\n\
         const outZst = echo_zst(new Map([[7, undefined]]));\n\
         assert.ok(outZst instanceof Map && outZst.size === 1 && outZst.has(7));\n\
         assert.strictEqual(outZst.get(7), undefined);\n",
        jsast::stmt_to_string(&decl_niche),
        jsast::stmt_to_string(&decl_fb),
        jsast::stmt_to_string(&decl_zst),
    );
    run_node_script(&js);
}

#[test]
fn host_hashset_string_and_i32_js_to_rust_in_node() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let hs_str = tt.mires_js_hash_set(str_ty, u32_ty);
    let hs_i32 = tt.mires_js_hash_set(i32_ty, u32_ty);

    let sig_str = Signature {
        arguments: vec![hs_str],
        result: hs_str,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let sig_i32 = Signature {
        arguments: vec![hs_i32],
        result: hs_i32,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let heap = HeapPlan::test_unregistered();

    let mut script = String::new();
    for (label, bstr, fat_str) in [("bstr", true, false), ("fat_str", false, true)] {
        let cx = BoundaryCx {
            table: &tt.interns.types,
            interns: &tt.interns,
            heap: &heap,
            str_repr: crate::lower::StrWireRepr::from_fat(fat_str),
        };
        assert!(needs_js_to_rust(&cx, hs_str));
        assert!(needs_js_to_rust(&cx, hs_i32));
        let d_str = build_js_export_wrapper(
            &cx,
            &format!("echo_set_str_{label}"),
            &format!("inner_set_str_{label}"),
            &sig_str,
            None,
        )
        .expect("hs_str wrapper");
        let d_i32 = build_js_export_wrapper(
            &cx,
            &format!("echo_set_i32_{label}"),
            &format!("inner_set_i32_{label}"),
            &sig_i32,
            None,
        )
        .expect("hs_i32 wrapper");
        let d_str_js = jsast::stmt_to_string(&d_str);
        if bstr {
            assert!(d_str_js.contains("__rt.bstr_in("), "{d_str_js}");
        } else {
            assert!(!d_str_js.contains("__rt.bstr_in("), "{d_str_js}");
        }
        script.push_str(&format!(
            "(() => {{\n\
             function inner_set_str_{label}(m) {{\n\
               assert.ok(m instanceof Map);\n\
               for (const [k, v] of m.entries()) {{\n\
                 assert.strictEqual(typeof k, 'string');\n\
                 assert.strictEqual(v, true);\n\
               }}\n\
               if (m.size > 0 && {bstr}) {{\n\
                 assert.ok(m.has(__rt.bstr_in('βeta')) || m.has(__rt.bstr_in('dup')));\n\
               }} else if (m.size > 0) {{\n\
                 assert.ok(m.has('βeta') || m.has('dup'));\n\
               }}\n\
               return m;\n\
             }}\n\
             function inner_set_i32_{label}(m) {{\n\
               assert.ok(m instanceof Map);\n\
               for (const [k, v] of m.entries()) {{\n\
                 assert.strictEqual(typeof k, 'number');\n\
                 assert.strictEqual(v, true);\n\
               }}\n\
               return m;\n\
             }}\n\
             {d_str_js}\n{}\n\
             const sOut = echo_set_str_{label}(new Set(['alpha', 'βeta', '__proto__']));\n\
             assert.ok(sOut instanceof Set);\n\
             assert.deepStrictEqual(Array.from(sOut), ['alpha', 'βeta', '__proto__']);\n\
             const sArr = echo_set_str_{label}(['dup', 'dup']);\n\
             assert.deepStrictEqual(Array.from(sArr), ['dup']);\n\
             assert.strictEqual(echo_set_str_{label}(null).size, 0);\n\
             assert.strictEqual(echo_set_str_{label}(undefined).size, 0);\n\
             const iOut = echo_set_i32_{label}(new Set([-7, 0, 42]));\n\
             assert.ok(iOut instanceof Set);\n\
             assert.deepStrictEqual(Array.from(iOut), [-7, 0, 42]);\n\
             assert.strictEqual(echo_set_i32_{label}(null).size, 0);\n\
             assert.strictEqual(echo_set_i32_{label}(undefined).size, 0);\n\
             }})();\n",
            jsast::stmt_to_string(&d_i32),
        ));
    }
    run_node_script(&script);
}

#[test]
fn host_hashmap_and_hashset_nested_in_struct_option_and_hoisted_pool_in_node() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let hm_str_i32 = tt.mires_js_hash_map(str_ty, i32_ty, u32_ty);
    let opt_i32 = tt.option(
        i32_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let _entry_i32 = tt.mires_js_map_entry(i32_ty, opt_i32);
    let hs_str = tt.mires_js_hash_set(str_ty, u32_ty);

    let config = tt.plain_struct("Config", &[("map", hm_str_i32), ("set", hs_str)]);
    let opt_hm = tt.option(
        hm_str_i32,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    assert!(needs_js_to_rust(&cx, config));
    assert!(needs_rust_to_js(&cx, config));
    assert!(needs_js_to_rust(&cx, opt_hm));
    assert!(needs_rust_to_js(&cx, opt_hm));

    let cfg_sig = Signature {
        arguments: vec![config],
        result: config,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let opt_sig = Signature {
        arguments: vec![opt_hm],
        result: opt_hm,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let set_pair_sig = Signature {
        arguments: vec![hs_str, hs_str],
        result: hs_str,
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
    };

    let mut recorder = MarshalRecorder::new();
    recorder.record_signature(&cx, &cfg_sig);
    recorder.record_signature(&cx, &opt_sig);
    recorder.record_signature(&cx, &set_pair_sig);

    let mut pool = recorder.finalize();
    let w_cfg = pool
        .build_export_wrapper(&cx, "echo_cfg", "id_rs", &cfg_sig, None)
        .expect("cfg wrapper");
    let w_opt = pool
        .build_export_wrapper(&cx, "echo_opt_hm", "id_rs", &opt_sig, None)
        .expect("opt_hm wrapper");
    let w_set = pool
        .build_export_wrapper(&cx, "first_set", "first_rs", &set_pair_sig, None)
        .expect("set_pair wrapper");

    let helpers = pool.finish();
    let in_helpers: Vec<_> = helpers
        .iter()
        .filter(|(n, _)| n.starts_with("$m_in_"))
        .collect();
    let out_helpers: Vec<_> = helpers
        .iter()
        .filter(|(n, _)| n.starts_with("$m_out_"))
        .collect();
    // Both `HostHashMap<String, i32>` (used in `Config` and `Option<HostHashMap>`) and
    // `HostHashSet<String>` (used in `Config` and `first_set`) are hoisted in both directions.
    assert_eq!(
        in_helpers.len(),
        2,
        "expected 2 hoisted JS->Rust helpers: {in_helpers:?}"
    );
    assert_eq!(
        out_helpers.len(),
        2,
        "expected 2 hoisted Rust->JS helpers: {out_helpers:?}"
    );

    let mut script = String::from(
        "function id_rs(x) { return x; }\n\
         function first_rs(a, b) {\n\
           assert.ok(a instanceof Map && b instanceof Map);\n\
           return a;\n\
         }\n",
    );
    for (_, h) in &helpers {
        script.push_str(&jsast::stmt_to_string(h));
        script.push('\n');
    }
    script.push_str(&jsast::stmt_to_string(&w_cfg));
    script.push('\n');
    script.push_str(&jsast::stmt_to_string(&w_opt));
    script.push('\n');
    script.push_str(&jsast::stmt_to_string(&w_set));
    script.push_str(
        "\nconst c = echo_cfg({ map: { a: 1, b: 2 }, set: new Set(['x', 'y']) });\n\
         assert.deepStrictEqual(c.map, { a: 1, b: 2 });\n\
         assert.ok(c.set instanceof Set && Array.from(c.set).join(',') === 'x,y');\n\
         const cNull = echo_cfg(null);\n\
         assert.deepStrictEqual(cNull.map, {});\n\
         assert.ok(cNull.set instanceof Set && cNull.set.size === 0);\n\
         assert.strictEqual(echo_opt_hm(null), undefined);\n\
         assert.strictEqual(echo_opt_hm(undefined), undefined);\n\
         assert.deepStrictEqual(echo_opt_hm({ k: 7 }), { k: 7 });\n\
         const fsOut = first_set(new Set(['p', 'q']), new Set(['r']));\n\
         assert.ok(fsOut instanceof Set && Array.from(fsOut).join(',') === 'p,q');\n",
    );
    run_node_script(&script);
}

#[test]
fn marshal_to_js_handles_thin_and_slot_refs_and_preserves_result_in_node() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let usize_ty = tt.int(false, 32);
    let str_ref = tt.str_ref();
    let slice_i32 = tt.slice_ref(i32_ty);
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let vec_i32 = tt.vec(i32_ty, usize_ty, unit);
    let vec_str = tt.vec(str_ty, usize_ty, unit);
    let user_ty = tt.plain_struct("User", &[("name", str_ty), ("scores", vec_i32)]);
    let opt_niche = tt.option(
        i32_ty,
        EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        }),
    );
    let opt_tag = tt.option(
        str_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let res_str_i32 = tt.result(str_ty, i32_ty);
    let box_i32 = tt.box_ty(i32_ty);

    let ref_i32 = tt.shared_ref(i32_ty, PointerForm::Slot);
    let ref_unit = tt.shared_ref(unit, PointerForm::Slot);
    let ref_opt_niche = tt.shared_ref(opt_niche, PointerForm::Slot);
    let ref_box_i32 = tt.shared_ref(box_i32, PointerForm::Slot);
    let ref_str_ref = tt.shared_ref(str_ref, PointerForm::Slot);
    let ref_opt_tag = tt.shared_ref(opt_tag, PointerForm::Thin);
    let ref_res_thin = tt.shared_ref(res_str_i32, PointerForm::Thin);
    let ref_res_slot = tt.shared_ref(res_str_i32, PointerForm::Slot);
    let ref_str = tt.shared_ref(str_ty, PointerForm::Thin);
    let ref_vec = tt.shared_ref(vec_str, PointerForm::Thin);
    let ref_user = tt.shared_ref(user_ty, PointerForm::Thin);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    let emit_fn = |name: &str, ty: TypeId| -> String {
        let body = lower_marshal_to_js_body(&cx, "$p0", ty);
        jsast::stmt_to_string(&jsast::function(name, vec!["$p0".to_owned()], body))
    };

    let fn_i32 = emit_fn("tojs_i32", ref_i32);
    let fn_unit = emit_fn("tojs_unit", ref_unit);
    let fn_opt_niche = emit_fn("tojs_opt_niche", ref_opt_niche);
    let fn_box = emit_fn("tojs_box", ref_box_i32);
    let fn_str_ref = emit_fn("tojs_str_ref", str_ref);
    let fn_ref_str_ref = emit_fn("tojs_ref_str_ref", ref_str_ref);
    let fn_slice = emit_fn("tojs_slice", slice_i32);
    let fn_opt_tag = emit_fn("tojs_opt_tag", ref_opt_tag);
    let fn_res_thin = emit_fn("tojs_res_thin", ref_res_thin);
    let fn_res_slot = emit_fn("tojs_res_slot", ref_res_slot);
    let fn_str = emit_fn("tojs_str", ref_str);
    let fn_vec = emit_fn("tojs_vec", ref_vec);
    let fn_user = emit_fn("tojs_user", ref_user);

    assert!(fn_i32.contains("$p0.$b[$p0.$o]"), "{fn_i32}");
    assert!(fn_unit.contains("return undefined;"), "{fn_unit}");
    assert!(!fn_unit.contains("$b"), "ZST ref must not deref: {fn_unit}");
    assert!(
        !fn_res_thin.contains("throw "),
        "marshal_to_js must NOT throw on Result::Err:\n{fn_res_thin}"
    );
    assert!(
        !fn_res_slot.contains("throw "),
        "marshal_to_js must NOT throw on Result::Err:\n{fn_res_slot}"
    );

    let js = format!(
        "{fn_i32}\n{fn_unit}\n{fn_opt_niche}\n{fn_box}\n{fn_str_ref}\n{fn_ref_str_ref}\n\
         {fn_slice}\n{fn_opt_tag}\n{fn_res_thin}\n{fn_res_slot}\n{fn_str}\n{fn_vec}\n{fn_user}\n\
         const mkStr = (s) => {{ const b = __rt.bstr_in(s); return {{ s: b, cap: b.length }}; }};\n\
         assert.strictEqual(tojs_i32({{ $b: [42], $o: 0 }}), 42);\n\
         assert.strictEqual(tojs_unit(1), undefined);\n\
         assert.strictEqual(tojs_opt_niche({{ $b: [null], $o: 0 }}), undefined);\n\
         assert.strictEqual(tojs_opt_niche({{ $b: [7], $o: 0 }}), 7);\n\
         assert.strictEqual(tojs_box({{ $b: [{{ $b: [99], $o: 0 }}], $o: 0 }}), 99);\n\
         assert.strictEqual(tojs_str_ref(__rt.bstr_in('héllo')), 'héllo');\n\
         assert.strictEqual(tojs_ref_str_ref({{ $b: [__rt.bstr_in('wörld')], $o: 0 }}), 'wörld');\n\
         assert.deepStrictEqual(tojs_slice({{ $b: new Int32Array([3, 4, 5]), $o: 1, $l: 2 }}), [4, 5]);\n\
         assert.strictEqual(tojs_opt_tag({{ TAG: 'None' }}), undefined);\n\
         assert.strictEqual(tojs_opt_tag({{ TAG: 'Some', _0: mkStr('hi') }}), 'hi');\n\
         assert.deepStrictEqual(tojs_res_thin({{ TAG: 'Ok', _0: mkStr('good') }}), {{ TAG: 'Ok', _0: 'good' }});\n\
         assert.deepStrictEqual(tojs_res_thin({{ TAG: 'Err', _0: 500 }}), {{ TAG: 'Err', _0: 500 }});\n\
         assert.deepStrictEqual(tojs_res_slot({{ $b: [{{ TAG: 'Ok', _0: mkStr('slot') }}], $o: 0 }}), {{ TAG: 'Ok', _0: 'slot' }});\n\
         assert.strictEqual(tojs_str(mkStr('rust')), 'rust');\n\
         assert.deepStrictEqual(tojs_vec({{ buf: [mkStr('a'), mkStr('b')], len: 2 }}), ['a', 'b']);\n\
         assert.deepStrictEqual(\n\
           tojs_user({{ name: mkStr('Ada'), scores: {{ buf: new Int32Array([10, 20]), len: 2 }} }}),\n\
           {{ name: 'Ada', scores: [10, 20] }}\n\
         );\n"
    );
    run_node_script(&js);
}

#[test]
fn marshal_from_js_roundtrips_structs_vec_string_option_result_and_cyclic_box_in_node() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let usize_ty = tt.int(false, 32);
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let vec_i32 = tt.vec(i32_ty, usize_ty, unit);
    let vec_str = tt.vec(str_ty, usize_ty, unit);
    let opt_str = tt.option(
        str_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let res_str_vec = tt.result(str_ty, vec_i32);
    let record_ty = tt.plain_struct(
        "Record",
        &[
            ("title", str_ty),
            ("tags", vec_str),
            ("note", opt_str),
            ("status", res_str_vec),
        ],
    );
    let ref_record = tt.shared_ref(record_ty, PointerForm::Thin);

    // Cyclic struct `struct Node { label: String, next: Option<Box<Node>> }`.
    let node_id = tt.id();
    let node_def = tt.def();
    let box_node = tt.box_ty(node_id);
    let opt_box_node = tt.option(
        box_node,
        EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        }),
    );
    let s_node = tt.interns.intern_str("Node");
    let s_label = tt.interns.intern_str("label");
    let s_next = tt.interns.intern_str("next");
    let node_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_label),
            ty: str_ty,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_next),
            ty: opt_box_node,
            offset: 12,
        },
    ];
    tt.insert(TypeDescriptor {
        id: node_id,
        name: None,
        kind: TypeKind::Adt {
            def: node_def,
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_node,
                fields: mires_object::index_vec::IndexVec::from(node_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(mires_object::jir::types::DropKind::Structural),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: node_id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let ref_node = tt.shared_ref(node_id, PointerForm::Thin);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    let fn_unit_in = jsast::stmt_to_string(&jsast::function(
        "fromjs_unit",
        vec!["$p0".to_owned()],
        lower_marshal_from_js_body(&cx, "$p0", unit),
    ));
    let fn_i32_in = jsast::stmt_to_string(&jsast::function(
        "fromjs_i32",
        vec!["$p0".to_owned()],
        lower_marshal_from_js_body(&cx, "$p0", i32_ty),
    ));
    let fn_rec_in = jsast::stmt_to_string(&jsast::function(
        "fromjs_record",
        vec!["$p0".to_owned()],
        lower_marshal_from_js_body(&cx, "$p0", record_ty),
    ));
    let fn_rec_out = jsast::stmt_to_string(&jsast::function(
        "tojs_record",
        vec!["$p0".to_owned()],
        lower_marshal_to_js_body(&cx, "$p0", ref_record),
    ));
    let fn_node_in = jsast::stmt_to_string(&jsast::function(
        "fromjs_node",
        vec!["$p0".to_owned()],
        lower_marshal_from_js_body(&cx, "$p0", node_id),
    ));
    let fn_node_out = jsast::stmt_to_string(&jsast::function(
        "tojs_node",
        vec!["$p0".to_owned()],
        lower_marshal_to_js_body(&cx, "$p0", ref_node),
    ));

    let fn_i32_in_unchecked = jsast::stmt_to_string(&jsast::function(
        "fromjs_i32_unchecked",
        vec!["$p0".to_owned()],
        lower_marshal_from_js_body_with_checks(&cx, "$p0", i32_ty, false),
    ));

    assert!(fn_unit_in.contains("return undefined;"), "{fn_unit_in}");
    assert!(
        fn_i32_in.contains("TypeError"),
        "default lower_marshal_from_js_body validates boundary types:\n{fn_i32_in}"
    );
    assert!(
        fn_i32_in_unchecked.contains("return $p0;"),
        "{fn_i32_in_unchecked}"
    );
    assert!(
        fn_node_in.contains("function $m_in_0("),
        "cyclic Box ADT must hoist $m_in_0 helper:\n{fn_node_in}"
    );
    assert!(
        fn_node_out.contains("function $m_out_0("),
        "cyclic Box ADT must hoist $m_out_0 helper:\n{fn_node_out}"
    );

    let js = format!(
        "{fn_unit_in}\n{fn_i32_in}\n{fn_rec_in}\n{fn_rec_out}\n{fn_node_in}\n{fn_node_out}\n\
         assert.strictEqual(fromjs_unit(123), undefined);\n\
         assert.strictEqual(fromjs_i32(-17), -17);\n\
         const recOk = {{ title: 'α', tags: ['one', 'twö'], note: 'memo', status: {{ TAG: 'Ok', _0: 'done' }} }};\n\
         const rustRecOk = fromjs_record(recOk);\n\
         assert.strictEqual(__rt.bstr_out(rustRecOk.title.s), 'α');\n\
         assert.strictEqual(rustRecOk.tags.len, 2);\n\
         assert.strictEqual(rustRecOk.note.TAG, 'Some');\n\
         assert.strictEqual(rustRecOk.status.TAG, 'Ok');\n\
         assert.deepStrictEqual(tojs_record(rustRecOk), recOk);\n\
         const recErr = {{ title: 'β', tags: [], note: undefined, status: {{ TAG: 'Err', _0: [4, 5] }} }};\n\
         const rustRecErr = fromjs_record(recErr);\n\
         assert.strictEqual(rustRecErr.note.TAG, 'None');\n\
         assert.strictEqual(rustRecErr.status.TAG, 'Err');\n\
         assert.ok(rustRecErr.status._0.buf instanceof Int32Array);\n\
         assert.deepStrictEqual(tojs_record(rustRecErr), recErr);\n\
         // Depth-15 cyclic linked list via Box<Node>\n\
         let list = {{ label: 'leaf', next: undefined }};\n\
         for (let i = 14; i >= 0; i--) list = {{ label: 'n' + i, next: list }};\n\
         const rustList = fromjs_node(list);\n\
         assert.strictEqual(__rt.bstr_out(rustList.label.s), 'n0');\n\
         assert.strictEqual(rustList.next.$o, 0);\n\
         assert.deepStrictEqual(tojs_node(rustList), list);\n"
    );
    run_node_script(&js);
}

#[test]
fn body_semantic_js_marshal_to_js_and_from_js_bypass_dummy_mir_in_lower_item() {
    use mires_object::item::JsName;
    use mires_object::jir::semantic::{
        BasicBlock, BlockId, Body, BodySemantic, Call, CallSemantic, Callee, DirectItemRef, FnBody,
        Local, LocalId, LocalRole, Place, Terminator, Unwind,
    };

    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let payload_ty = tt.plain_struct("Payload", &[("msg", str_ty), ("code", i32_ty)]);
    let ref_payload = tt.shared_ref(payload_ty, PointerForm::Thin);
    let ref_i32 = tt.shared_ref(i32_ty, PointerForm::Slot);
    let js_val = tt.host_value(u32_ty);
    let dummy_callee = tt.interns.intern_str("never_emit_marshal_dummy");

    let make_body = |semantic: BodySemantic, arg_ty: TypeId, ret_ty: TypeId, hash: u64| -> Body {
        Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 1,
            },
            locals: mires_object::index_vec::IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: ret_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: arg_ty,
                },
            ]),
            blocks: mires_object::index_vec::IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 200,
                                },
                                instantiation: 1,
                            },
                            link_name: dummy_callee,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: Vec::new(),
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: ret_ty,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
            semantic,
            signature: Signature {
                arguments: vec![arg_ty],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 1,
                    inline: mires_object::jir::semantic::InlineHint::Never,
                    ..AbiSignature::default()
                },
            },
        })
    };

    let heap = HeapPlan::test_unregistered();
    let opts = crate::opts::Opts::default();

    let lower_case = |fn_name: &str, body: &Body| {
        let name = JsName::new(fn_name.to_owned());
        let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
            name.clone(),
            Some(body.item()),
        )
        .with_abi(Some(body.as_fn().unwrap().signature.abi));
        let _plans_2 = crate::lower::WholeProgramPlans {
            items: crate::lower::js::host::EMPTY_ITEMS,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let _phase_2 = crate::lower::LoweringPhase::Final {
            abi: None,
            bigints: None,
        };
        let input = crate::lower::LowerInput {
            name: &name,
            body: crate::item::BodyRef::Decoded(body),
            origins: None,
            table: &tt.interns.types,
            interns: &tt.interns,
            opts: &opts,
            summary: &summary,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_2,
            ascii: None,
        };
        crate::lower::lower_item(&input, _phase_2).expect("marshal intrinsic lowers cleanly")
    };

    let tojs_struct = lower_case(
        "__mires_marshal_to_js$struct",
        &make_body(BodySemantic::JsMarshalToJs, ref_payload, js_val, 101),
    );
    let tojs_struct_js = jsast::stmt_to_string(&tojs_struct.decl);
    assert!(
        !tojs_struct_js.contains("never_emit_marshal_dummy"),
        "{tojs_struct_js}"
    );
    assert!(!tojs_struct.refs.contains("never_emit_marshal_dummy"));
    assert!(tojs_struct.refs.contains("__rt"), "{:?}", tojs_struct.refs);
    assert!(
        tojs_struct_js.contains("__rt.bstr_out($p0.msg.s)"),
        "{tojs_struct_js}"
    );

    let tojs_slot = lower_case(
        "__mires_marshal_to_js$i32",
        &make_body(BodySemantic::JsMarshalToJs, ref_i32, js_val, 102),
    );
    let tojs_slot_js = jsast::stmt_to_string(&tojs_slot.decl);
    assert!(
        tojs_slot_js.contains("return $p0.$b[$p0.$o];"),
        "{tojs_slot_js}"
    );
    assert!(tojs_slot.refs.is_empty(), "{:?}", tojs_slot.refs);

    let fromjs_struct = lower_case(
        "__mires_marshal_from_js$struct",
        &make_body(BodySemantic::JsMarshalFromJs, js_val, payload_ty, 103),
    );
    let fromjs_struct_js = jsast::stmt_to_string(&fromjs_struct.decl);
    assert!(
        !fromjs_struct_js.contains("never_emit_marshal_dummy"),
        "{fromjs_struct_js}"
    );
    assert!(!fromjs_struct.refs.contains("never_emit_marshal_dummy"));
    assert!(
        fromjs_struct.refs.contains("__rt"),
        "{:?}",
        fromjs_struct.refs
    );
    assert!(
        fromjs_struct_js.contains("__rt.bstr_in("),
        "{fromjs_struct_js}"
    );
}

impl TestTypes {
    fn float_ty(&mut self, bits: u32) -> TypeId {
        let id = self.id();
        let width = mires_object::jir::types::FloatWidth::from_bits(bits).unwrap();
        let bytes = u64::from(width.bytes());
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Float(width),
            layout: LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn char_ty(&mut self) -> TypeId {
        let id = self.id();
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Char,
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn array_ty(&mut self, element: TypeId, length: u64) -> TypeId {
        let id = self.id();
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Array { element, length },
            layout: LayoutFacts::sized(length * 4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::PositionalFields(
                    mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: element,
                        offset: 0,
                    }]),
                ),
                is_freeze: false,
            },
        })
    }

    fn unit_struct(&mut self, name: &str) -> TypeId {
        let id = self.id();
        let def = self.def();
        let s_name = self.interns.intern_str(name);
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_name,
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
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn tagged_enum(
        &mut self,
        repr: EnumRepr,
        tag_key: Option<&str>,
        variants: &[(&str, &[(&str, TypeId)])],
    ) -> TypeId {
        let id = self.id();
        let def = self.def();
        let tag_key = tag_key.map(|t| self.interns.intern_str(t));
        let fieldless = repr.is_primitive();
        let vds: Vec<_> = variants
            .iter()
            .enumerate()
            .map(|(v_idx, (vname, fields))| VariantDescriptor {
                name: self.interns.intern_str(vname),
                fields: mires_object::index_vec::IndexVec::from(
                    fields
                        .iter()
                        .enumerate()
                        .map(|(f_idx, (fname, fty))| FieldDescriptor {
                            key: FieldKey::Name(self.interns.intern_str(fname)),
                            ty: *fty,
                            offset: (f_idx * 4) as u64,
                        })
                        .collect::<Vec<_>>(),
                ),
                logical_discr: v_idx as i128,
            })
            .collect();
        let (wire_repr, spec_repr) = Self::split_enum_repr(repr);
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vds),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: !fieldless,
                needs_clone: !fieldless,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Enum(wire_repr),
                is_freeze: false,
            },
        });
        if let Some(spec) = spec_repr {
            self.interns.types.set_specialized_enum_repr(id, spec);
        }
        id
    }

    fn host_kind(
        &mut self,
        kind: mires_object::jir::types::StructBoundaryKind,
        u32_ty: TypeId,
    ) -> TypeId {
        let id = self.id();
        let def = self.def();
        let name = self.interns.intern_str("HostHandle");
        let handle = self.interns.intern_str("handle");
        let field = FieldDescriptor {
            key: FieldKey::Name(handle),
            ty: u32_ty,
            offset: 0,
        };
        self.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name,
                    fields: mires_object::index_vec::IndexVec::from(vec![field]),
                    meta: mires_object::jir::types::StructMeta {
                        boundary_kind: kind,
                        ..mires_object::jir::types::StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: u32_ty,
                }),
                peeled: u32_ty,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        })
    }

    fn default_ref(&mut self, link: &str, hash: u64) -> mires_object::jir::semantic::DirectItemRef {
        mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: hash,
                },
                instantiation: 1,
            },
            link_name: self.interns.intern_str(link),
        }
    }
}

#[test]
fn export_schema_renames_skip_default_and_skip_if_none_in_export_style_node() {
    use mires_object::jir::types::{ExportFieldDefault, ExportFieldPolicy, ExportSchema};

    let mut tt = TestTypes::new();
    let u32_ty = tt.int(false, 32);
    let opt_u32 = tt.option(
        u32_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );

    let cfg_ty = tt.plain_struct(
        "ExportConfig",
        &[
            ("view_width", u32_ty),
            ("retries", u32_ty),
            ("coupon_code", opt_u32),
            ("local_cache", u32_ty),
        ],
    );
    let def_retries = tt.default_ref("default_retries_fn", 1);
    let def_cache = tt.default_ref("default_cache_fn", 2);
    let k_width = tt.interns.intern_str("view-width");
    let k_coupon = tt.interns.intern_str("couponCode");
    tt.interns.intern_export_schema(
        cfg_ty,
        ExportSchema::try_new(
            Vec::new(),
            vec![
                (
                    VariantIdx(0),
                    FieldIdx(0),
                    ExportFieldPolicy::Wire {
                        rename: Some(k_width),
                        default: ExportFieldDefault::Required,
                        skip_if_none: false,
                    },
                ),
                (
                    VariantIdx(0),
                    FieldIdx(1),
                    ExportFieldPolicy::Wire {
                        rename: None,
                        default: ExportFieldDefault::Default(Some(def_retries)),
                        skip_if_none: false,
                    },
                ),
                (
                    VariantIdx(0),
                    FieldIdx(2),
                    ExportFieldPolicy::Wire {
                        rename: Some(k_coupon),
                        default: ExportFieldDefault::Required,
                        skip_if_none: true,
                    },
                ),
                (
                    VariantIdx(0),
                    FieldIdx(3),
                    ExportFieldPolicy::Omit {
                        default_fn: Some(def_cache),
                    },
                ),
            ],
        )
        .unwrap(),
    );

    let theme_ty = tt.tagged_enum(
        EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
            fieldless: true,
        }),
        None,
        &[("DarkMode", &[]), ("LightMode", &[])],
    );
    let v_dark = tt.interns.intern_str("dark-mode");
    let v_light = tt.interns.intern_str("light-mode");
    tt.interns.intern_export_schema(
        theme_ty,
        ExportSchema::try_new(
            vec![(VariantIdx(0), v_dark), (VariantIdx(1), v_light)],
            Vec::new(),
        )
        .unwrap(),
    );

    let ev_ty = tt.tagged_enum(
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
        Some("type"),
        &[
            ("PingPong", &[]),
            (
                "ResizeView",
                &[
                    ("view_width", u32_ty),
                    ("note", opt_u32),
                    ("hidden", u32_ty),
                ],
            ),
        ],
    );
    let v_ping = tt.interns.intern_str("ping-pong");
    let v_resize = tt.interns.intern_str("resize-view");
    let k_ev_width = tt.interns.intern_str("view-width");
    tt.interns.intern_export_schema(
        ev_ty,
        ExportSchema::try_new(
            vec![(VariantIdx(0), v_ping), (VariantIdx(1), v_resize)],
            vec![
                (
                    VariantIdx(1),
                    FieldIdx(0),
                    ExportFieldPolicy::Wire {
                        rename: Some(k_ev_width),
                        default: ExportFieldDefault::Required,
                        skip_if_none: false,
                    },
                ),
                (
                    VariantIdx(1),
                    FieldIdx(1),
                    ExportFieldPolicy::Wire {
                        rename: None,
                        default: ExportFieldDefault::Required,
                        skip_if_none: true,
                    },
                ),
                (
                    VariantIdx(1),
                    FieldIdx(2),
                    ExportFieldPolicy::Omit {
                        default_fn: Some(def_cache),
                    },
                ),
            ],
        )
        .unwrap(),
    );

    let heap = HeapPlan::default();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    assert!(needs_js_to_rust(&cx, cfg_ty));
    assert!(needs_rust_to_js(&cx, cfg_ty));
    assert!(needs_js_to_rust(&cx, theme_ty));
    assert!(needs_rust_to_js(&cx, theme_ty));
    assert!(needs_js_to_rust(&cx, ev_ty));
    assert!(needs_rust_to_js(&cx, ev_ty));

    let cfg_sig = Signature {
        arguments: vec![cfg_ty],
        result: cfg_ty,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let theme_sig = Signature {
        arguments: vec![theme_ty],
        result: theme_ty,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let ev_sig = Signature {
        arguments: vec![ev_ty],
        result: ev_ty,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };

    let cfg_w = jsast::stmt_to_string(
        &build_js_export_wrapper(&cx, "roundtrip_cfg", "inner_cfg", &cfg_sig, None).unwrap(),
    );
    let theme_w = jsast::stmt_to_string(
        &build_js_export_wrapper(&cx, "roundtrip_theme", "inner_theme", &theme_sig, None).unwrap(),
    );
    let ev_w = jsast::stmt_to_string(
        &build_js_export_wrapper(&cx, "roundtrip_ev", "inner_ev", &ev_sig, None).unwrap(),
    );

    let script = format!(
        r#"
        const observed = [];
        function default_retries_fn() {{ return 7; }}
        function default_cache_fn() {{ return 99; }}
        function inner_cfg(c) {{ observed.push(c); return c; }}
        function inner_theme(t) {{ observed.push(t); return t; }}
        function inner_ev(e) {{ observed.push(e); return e; }}
        {cfg_w}
        {theme_w}
        {ev_w}

        // Absent `retries` defaults to 7, `local_cache` skipped on wire & populated via default_cache_fn,
        // `couponCode` omitted on output when None (`hasOwnProperty` === false).
        const out1 = roundtrip_cfg({{ "view-width": 800, local_cache: 12345 }});
        assert.deepStrictEqual(out1, {{ "view-width": 800, retries: 7 }});
        assert.strictEqual(Object.prototype.hasOwnProperty.call(out1, "couponCode"), false);
        assert.strictEqual(Object.prototype.hasOwnProperty.call(out1, "local_cache"), false);
        assert.deepStrictEqual(observed[0], {{
          view_width: 800,
          retries: 7,
          coupon_code: {{ TAG: "None" }},
          local_cache: 99,
        }});

        const out2 = roundtrip_cfg({{ "view-width": 640, retries: 3, couponCode: 42 }});
        assert.deepStrictEqual(out2, {{ "view-width": 640, retries: 3, couponCode: 42 }});
        assert.strictEqual(Object.prototype.hasOwnProperty.call(out2, "couponCode"), true);

        assert.strictEqual(roundtrip_theme("dark-mode"), "dark-mode");
        assert.strictEqual(roundtrip_theme("light-mode"), "light-mode");
        assert.strictEqual(observed[2], 0);
        assert.strictEqual(observed[3], 1);

        assert.deepStrictEqual(roundtrip_ev({{ type: "ping-pong" }}), {{ type: "ping-pong" }});
        const evOut = roundtrip_ev({{ type: "resize-view", "view-width": 1920 }});
        assert.deepStrictEqual(evOut, {{ type: "resize-view", "view-width": 1920 }});
        assert.strictEqual(Object.prototype.hasOwnProperty.call(evOut, "note"), false);
        assert.strictEqual(Object.prototype.hasOwnProperty.call(evOut, "hidden"), false);
        assert.deepStrictEqual(observed[5], {{
          TAG: "ResizeView",
          view_width: 1920,
          note: {{ TAG: "None" }},
          hidden: 99,
        }});
        "#
    );
    run_node_script(&script);
}

fn build_order_request_codec_fixture(
    tt: &mut TestTypes,
) -> (TypeId, TypeId, TypeId, TypeId, TypeId) {
    use mires_object::jir::types::{ExportFieldDefault, ExportFieldPolicy, ExportSchema};

    let unit = tt.unit();
    let unit_tag = tt.unit_struct("UnitTag");
    let bool_t = tt.bool_ty();
    let u8_ty = tt.int(false, 8);
    let i8_ty = tt.int(true, 8);
    let i32_ty = tt.int(true, 32);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let i64_ty = tt.int(true, 64);
    let u64_ty = tt.int(false, 64);
    let f32_ty = tt.float_ty(32);
    let f64_ty = tt.float_ty(64);
    let char_t = tt.char_ty();
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let decode_err = tt.plain_struct("JsDecodeError", &[("message", str_ty)]);
    let opt_str = tt.option(
        str_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let vec_u32 = tt.vec(u32_ty, usize_ty, unit);
    let arr_i32 = tt.array_ty(i32_ty, 2);
    let tup_is = tt.tuple(vec![i32_ty, str_ty]);
    let box_u64 = tt.box_ty(u64_ty);
    let opt_i32_entry = tt.option(
        i32_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let _map_entry = tt.mires_js_map_entry(i32_ty, opt_i32_entry);
    let host_map = tt.mires_js_hash_map(str_ty, i32_ty, u32_ty);

    let user_id = tt.plain_struct("UserId", &[("_0", u64_ty)]);
    let coords = tt.plain_struct("Coords", &[("_0", i32_ty), ("_1", i32_ty)]);
    let order = tt.plain_struct(
        "OrderRequest",
        &[
            ("item_name", str_ty),
            ("quantity", u32_ty),
            ("coupon_code", opt_str),
            ("priority", i32_ty),
            ("local_only", usize_ty),
            ("order_id", u64_ty),
            ("signed_delta", i64_ty),
            ("flag", bool_t),
            ("glyph", char_t),
            ("small", i8_ty),
            ("ratio32", f32_ty),
            ("ratio64", f64_ty),
            ("nums", vec_u32),
            ("arr", arr_i32),
            ("pair", tup_is),
            ("boxed", box_u64),
            ("scores", host_map),
            ("meta", user_id),
            ("pos", coords),
            ("tag", unit_tag),
        ],
    );
    let def_i32 = tt.default_ref("def_i32", 10);
    let def_usize = tt.default_ref("def_usize", 11);
    let def_opt = tt.default_ref("def_opt", 12);
    let k_item = tt.interns.intern_str("itemName");
    let k_qty = tt.interns.intern_str("qty");
    let k_coupon = tt.interns.intern_str("couponCode");
    let _k_local = tt.interns.intern_str("localOnly");
    let k_oid = tt.interns.intern_str("orderId");
    let k_delta = tt.interns.intern_str("signedDelta");
    tt.interns.intern_export_schema(
        order,
        ExportSchema::try_new(
            Vec::new(),
            vec![
                (
                    VariantIdx(0),
                    FieldIdx(0),
                    ExportFieldPolicy::Wire {
                        rename: Some(k_item),
                        default: ExportFieldDefault::Required,
                        skip_if_none: false,
                    },
                ),
                (
                    VariantIdx(0),
                    FieldIdx(1),
                    ExportFieldPolicy::Wire {
                        rename: Some(k_qty),
                        default: ExportFieldDefault::Required,
                        skip_if_none: false,
                    },
                ),
                (
                    VariantIdx(0),
                    FieldIdx(2),
                    ExportFieldPolicy::Wire {
                        rename: Some(k_coupon),
                        default: ExportFieldDefault::Default(Some(def_opt)),
                        skip_if_none: true,
                    },
                ),
                (
                    VariantIdx(0),
                    FieldIdx(3),
                    ExportFieldPolicy::Wire {
                        rename: None,
                        default: ExportFieldDefault::Default(Some(def_i32)),
                        skip_if_none: false,
                    },
                ),
                (
                    VariantIdx(0),
                    FieldIdx(4),
                    ExportFieldPolicy::Omit {
                        default_fn: Some(def_usize),
                    },
                ),
                (
                    VariantIdx(0),
                    FieldIdx(5),
                    ExportFieldPolicy::Wire {
                        rename: Some(k_oid),
                        default: ExportFieldDefault::Required,
                        skip_if_none: false,
                    },
                ),
                (
                    VariantIdx(0),
                    FieldIdx(6),
                    ExportFieldPolicy::Wire {
                        rename: Some(k_delta),
                        default: ExportFieldDefault::Required,
                        skip_if_none: false,
                    },
                ),
            ],
        )
        .unwrap(),
    );
    (order, vec_u32, unit_tag, decode_err, u32_ty)
}

#[test]
fn json_codec_primitives_containers_structs_and_error_paths_in_node() {
    let mut tt = TestTypes::new();
    let (order, vec_u32, unit_tag, decode_err, u32_ty) = build_order_request_codec_fixture(&mut tt);
    let js_str = tt.host_kind(
        mires_object::jir::types::StructBoundaryKind::JsString,
        u32_ty,
    );
    let js_obj = tt.host_kind(
        mires_object::jir::types::StructBoundaryKind::JsObject,
        u32_ty,
    );
    let js_arr = tt.host_kind(
        mires_object::jir::types::StructBoundaryKind::JsArray,
        u32_ty,
    );
    let host_bundle = tt.plain_struct("HostBundle", &[("s", js_str), ("o", js_obj), ("a", js_arr)]);

    let ref_order = tt.shared_ref(order, PointerForm::Thin);
    let ref_unit_tag = tt.shared_ref(unit_tag, PointerForm::Slot);
    let res_order = tt.result(order, decode_err);
    let res_vec = tt.result(vec_u32, decode_err);
    let res_unit_tag = tt.result(unit_tag, decode_err);
    let res_host = tt.result(host_bundle, decode_err);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    let fns = [
        jsast::function(
            "order_to_js",
            vec!["$p0".to_owned()],
            lower_codec_to_js_body(&cx, "$p0", ref_order),
        ),
        jsast::function(
            "order_from_js",
            vec!["$p0".to_owned()],
            lower_codec_from_js_body(&cx, "$p0", res_order).unwrap(),
        ),
        jsast::function(
            "vec_from_js",
            vec!["$p0".to_owned()],
            lower_codec_from_js_body(&cx, "$p0", res_vec).unwrap(),
        ),
        jsast::function(
            "unit_to_js",
            vec!["$p0".to_owned()],
            lower_codec_to_js_body(&cx, "$p0", ref_unit_tag),
        ),
        jsast::function(
            "unit_from_js",
            vec!["$p0".to_owned()],
            lower_codec_from_js_body(&cx, "$p0", res_unit_tag).unwrap(),
        ),
        jsast::function(
            "host_from_js",
            vec!["$p0".to_owned()],
            lower_codec_from_js_body(&cx, "$p0", res_host).unwrap(),
        ),
    ];
    let code: String = fns.iter().map(jsast::stmt_to_string).collect();

    let script = format!(
        r#"
        function def_i32() {{ return 0; }}
        function def_usize() {{ return 0; }}
        function def_opt() {{ return {{ TAG: "None" }}; }}
        function errMsg(res) {{
          assert.strictEqual(res.TAG, "Err");
          return __rt.bstr_out(res._0.message.s);
        }}
        {code}

        // UnitTag roundtrip -> null
        assert.strictEqual(unit_to_js({{ $b: [undefined], $o: 0 }}), null);
        assert.deepStrictEqual(unit_from_js(null), {{ TAG: "Ok", _0: undefined }});
        assert.deepStrictEqual(unit_from_js(undefined), {{ TAG: "Ok", _0: undefined }});
        assert.strictEqual(errMsg(unit_from_js(123)), "expected null or undefined");

        // Full OrderRequest decode -> encode -> JSON.stringify roundtrip
        const input = {{
          itemName: "Keyboard",
          qty: 2,
          orderId: 9007199254740991,
          signedDelta: -42,
          flag: true,
          glyph: "🦀",
          small: -128,
          ratio32: 1.5,
          ratio64: 3.25,
          nums: [10, 20],
          arr: [-3, 9],
          pair: [7, "ok"],
          boxed: 88n,
          scores: {{ a: 10, b: 25 }},
          meta: 42,
          pos: [-3, 9],
          tag: null,
        }};
        const decoded = order_from_js(input);
        assert.strictEqual(decoded.TAG, "Ok");
        const rust = decoded._0;
        assert.strictEqual(rust.priority, 0);
        assert.strictEqual(rust.local_only, 0);
        assert.strictEqual(rust.order_id, 9007199254740991n);
        assert.strictEqual(rust.signed_delta, -42n);
        assert.strictEqual(rust.glyph, 0x1F980);
        assert.strictEqual(rust.boxed.$b[rust.boxed.$o], 88n);
        assert.strictEqual(rust.meta._0, 42n);
        assert.deepStrictEqual(rust.pos, {{ _0: -3, _1: 9 }});

        const encoded = order_to_js(rust);
        assert.strictEqual(Object.prototype.hasOwnProperty.call(encoded, "couponCode"), false);
        assert.strictEqual(Object.prototype.hasOwnProperty.call(encoded, "localOnly"), false);
        assert.strictEqual(typeof encoded.orderId, "number");
        assert.strictEqual(typeof encoded.signedDelta, "number");
        assert.strictEqual(typeof encoded.boxed, "number");
        assert.strictEqual(typeof encoded.meta, "number");
        // JSON.stringify must succeed (no BigInt anywhere in encoded output!)
        const json = JSON.stringify(encoded);
        const reparsed = JSON.parse(json);
        assert.deepStrictEqual(reparsed, {{
          itemName: "Keyboard",
          qty: 2,
          priority: 0,
          orderId: 9007199254740991,
          signedDelta: -42,
          flag: true,
          glyph: "🦀",
          small: -128,
          ratio32: 1.5,
          ratio64: 3.25,
          nums: [10, 20],
          arr: [-3, 9],
          pair: [7, "ok"],
          boxed: 88,
          scores: {{ a: 10, b: 25 }},
          meta: 42,
          pos: [-3, 9],
          tag: null,
        }});

        // Exact error paths
        assert.strictEqual(errMsg(vec_from_js([1, "bad"])), "[1]: expected number for u32");
        assert.strictEqual(errMsg(vec_from_js("nope")), "expected array");
        assert.strictEqual(errMsg(order_from_js([])), "expected object");
        assert.strictEqual(errMsg(order_from_js({{ ...input, qty: -1 }})), "qty: expected number for u32");
        assert.strictEqual(errMsg(order_from_js({{ ...input, small: 200 }})), "small: expected number for i8");
        assert.strictEqual(errMsg(order_from_js({{ ...input, orderId: -1 }})), "orderId: expected non-negative integer for u64");
        assert.strictEqual(errMsg(order_from_js({{ ...input, glyph: "ab" }})), "glyph: expected single-character string");
        assert.strictEqual(errMsg(order_from_js({{ ...input, glyph: "\uD800" }})), "glyph: expected single-character string");
        assert.strictEqual(errMsg(order_from_js({{ ...input, scores: {{ ok: 1, bad: "x" }} }})), "scores: bad: expected number for i32");
        assert.strictEqual(errMsg(order_from_js({{ ...input, pos: [1] }})), "pos: expected 2-element array");
        assert.strictEqual(errMsg(order_from_js({{ ...input, pair: [1, 2] }})), "pair: [1]: expected string");
        const missingQty = {{ ...input }};
        delete missingQty.qty;
        assert.strictEqual(errMsg(order_from_js(missingQty)), "missing field `qty`");

        // Host handles check
        assert.strictEqual(host_from_js({{ s: "hi", o: {{}}, a: [] }}).TAG, "Ok");
        assert.strictEqual(errMsg(host_from_js({{ s: 1, o: {{}}, a: [] }})), "s: expected string");
        assert.strictEqual(errMsg(host_from_js({{ s: "hi", o: [], a: [] }})), "o: expected object");
        assert.strictEqual(errMsg(host_from_js({{ s: "hi", o: {{}}, a: {{}} }})), "a: expected array");
        "#
    );
    run_node_script(&script);
}

fn build_recursive_node_codec_ty(tt: &mut TestTypes, str_ty: TypeId) -> TypeId {
    let node_id = tt.id();
    let box_node = tt.box_ty(node_id);
    let opt_box_node = tt.option(
        box_node,
        EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: mires_object::jir::types::VariantIdx(0),
            some_variant: mires_object::jir::types::VariantIdx(1),
        }),
    );
    let node_def = tt.def();
    let node_name = tt.interns.intern_str("Node");
    let k_label = tt.interns.intern_str("label");
    let k_next = tt.interns.intern_str("next");
    let node_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(k_label),
            ty: str_ty,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(k_next),
            ty: opt_box_node,
            offset: 8,
        },
    ];
    tt.insert(TypeDescriptor {
        id: node_id,
        name: None,
        kind: TypeKind::Adt {
            def: node_def,
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: node_name,
                fields: mires_object::index_vec::IndexVec::from(node_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: node_id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    })
}

#[test]
fn json_codec_enums_result_and_recursive_types_in_node() {
    use mires_object::jir::types::{ExportFieldDefault, ExportFieldPolicy, ExportSchema};

    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let opt_str = tt.option(
        str_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let decode_err = tt.plain_struct("JsDecodeError", &[("message", str_ty)]);

    // Externally tagged enum `Action`
    let action = tt.tagged_enum(
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
        None,
        &[
            ("Reset", &[]),
            ("SetCount", &[("_0", i32_ty)]),
            ("Move", &[("_0", i32_ty), ("_1", i32_ty)]),
            ("Submit", &[("user_name", str_ty)]),
        ],
    );
    let v_reset = tt.interns.intern_str("reset");
    let v_set = tt.interns.intern_str("setCount");
    let v_move = tt.interns.intern_str("move");
    let v_submit = tt.interns.intern_str("submit");
    let k_uname = tt.interns.intern_str("userName");
    tt.interns.intern_export_schema(
        action,
        ExportSchema::try_new(
            vec![
                (VariantIdx(0), v_reset),
                (VariantIdx(1), v_set),
                (VariantIdx(2), v_move),
                (VariantIdx(3), v_submit),
            ],
            vec![(
                VariantIdx(3),
                FieldIdx(0),
                ExportFieldPolicy::Wire {
                    rename: Some(k_uname),
                    default: ExportFieldDefault::Required,
                    skip_if_none: false,
                },
            )],
        )
        .unwrap(),
    );

    // Internally tagged enum `UiEvent`
    let ui_ev = tt.tagged_enum(
        EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
            fieldless: false,
        }),
        Some("type"),
        &[
            ("PingPong", &[]),
            ("ResizeView", &[("view_width", u32_ty), ("label", opt_str)]),
        ],
    );
    let v_ping = tt.interns.intern_str("ping-pong");
    let v_resize = tt.interns.intern_str("resize-view");
    let k_vw = tt.interns.intern_str("viewWidth");
    tt.interns.intern_export_schema(
        ui_ev,
        ExportSchema::try_new(
            vec![(VariantIdx(0), v_ping), (VariantIdx(1), v_resize)],
            vec![
                (
                    VariantIdx(1),
                    FieldIdx(0),
                    ExportFieldPolicy::Wire {
                        rename: Some(k_vw),
                        default: ExportFieldDefault::Required,
                        skip_if_none: false,
                    },
                ),
                (
                    VariantIdx(1),
                    FieldIdx(1),
                    ExportFieldPolicy::Wire {
                        rename: None,
                        default: ExportFieldDefault::Required,
                        skip_if_none: true,
                    },
                ),
            ],
        )
        .unwrap(),
    );

    // Fieldless enum `Status`
    let status = tt.tagged_enum(
        EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
            fieldless: true,
        }),
        None,
        &[("Active", &[]), ("Archived", &[])],
    );
    let v_active = tt.interns.intern_str("active");
    let v_archived = tt.interns.intern_str("archived");
    tt.interns.intern_export_schema(
        status,
        ExportSchema::try_new(
            vec![(VariantIdx(0), v_active), (VariantIdx(1), v_archived)],
            Vec::new(),
        )
        .unwrap(),
    );

    // `Result<u32, String>`
    let res_val = tt.result(u32_ty, str_ty);

    // Recursive `Node { label: String, next: Option<Box<Node>> }`
    let node_id = build_recursive_node_codec_ty(&mut tt, str_ty);

    let ref_action = tt.shared_ref(action, PointerForm::Thin);
    let ref_ui = tt.shared_ref(ui_ev, PointerForm::Thin);
    let ref_status = tt.shared_ref(status, PointerForm::Slot);
    let ref_res_val = tt.shared_ref(res_val, PointerForm::Thin);
    let ref_node = tt.shared_ref(node_id, PointerForm::Thin);

    let r_action = tt.result(action, decode_err);
    let r_ui = tt.result(ui_ev, decode_err);
    let r_status = tt.result(status, decode_err);
    let r_res_val = tt.result(res_val, decode_err);
    let r_node = tt.result(node_id, decode_err);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    let fns = [
        jsast::function(
            "action_to_js",
            vec!["$p0".to_owned()],
            lower_codec_to_js_body(&cx, "$p0", ref_action),
        ),
        jsast::function(
            "action_from_js",
            vec!["$p0".to_owned()],
            lower_codec_from_js_body(&cx, "$p0", r_action).unwrap(),
        ),
        jsast::function(
            "ui_to_js",
            vec!["$p0".to_owned()],
            lower_codec_to_js_body(&cx, "$p0", ref_ui),
        ),
        jsast::function(
            "ui_from_js",
            vec!["$p0".to_owned()],
            lower_codec_from_js_body(&cx, "$p0", r_ui).unwrap(),
        ),
        jsast::function(
            "status_to_js",
            vec!["$p0".to_owned()],
            lower_codec_to_js_body(&cx, "$p0", ref_status),
        ),
        jsast::function(
            "status_from_js",
            vec!["$p0".to_owned()],
            lower_codec_from_js_body(&cx, "$p0", r_status).unwrap(),
        ),
        jsast::function(
            "res_to_js",
            vec!["$p0".to_owned()],
            lower_codec_to_js_body(&cx, "$p0", ref_res_val),
        ),
        jsast::function(
            "res_from_js",
            vec!["$p0".to_owned()],
            lower_codec_from_js_body(&cx, "$p0", r_res_val).unwrap(),
        ),
        jsast::function(
            "node_to_js",
            vec!["$p0".to_owned()],
            lower_codec_to_js_body(&cx, "$p0", ref_node),
        ),
        jsast::function(
            "node_from_js",
            vec!["$p0".to_owned()],
            lower_codec_from_js_body(&cx, "$p0", r_node).unwrap(),
        ),
    ];
    let code: String = fns.iter().map(jsast::stmt_to_string).collect();

    let script = format!(
        r#"
        function errMsg(res) {{
          assert.strictEqual(res.TAG, "Err");
          return __rt.bstr_out(res._0.message.s);
        }}
        {code}

        // Externally tagged Action
        for (const wire of [
          "reset",
          {{ setCount: 12 }},
          {{ move: [4, -8] }},
          {{ submit: {{ userName: "ada" }} }},
        ]) {{
          const dec = action_from_js(wire);
          assert.strictEqual(dec.TAG, "Ok");
          assert.deepStrictEqual(action_to_js(dec._0), wire);
        }}
        assert.strictEqual(errMsg(action_from_js("bogus")), "unknown variant `bogus`");
        assert.strictEqual(errMsg(action_from_js({{}})), "expected single-key object for enum");
        assert.strictEqual(errMsg(action_from_js({{ move: [4, "x"] }})), "move: [1]: expected number for i32");
        assert.strictEqual(errMsg(action_from_js({{ submit: {{ userName: 99 }} }})), "submit: userName: expected string");

        // Internally tagged UiEvent
        const pDec = ui_from_js({{ type: "ping-pong" }});
        assert.deepStrictEqual(pDec, {{ TAG: "Ok", _0: {{ TAG: 0 }} }});
        assert.deepStrictEqual(ui_to_js(pDec._0), {{ type: "ping-pong" }});

        const rDec = ui_from_js({{ type: "resize-view", viewWidth: 1280 }});
        assert.strictEqual(rDec.TAG, "Ok");
        const rOut = ui_to_js(rDec._0);
        assert.deepStrictEqual(rOut, {{ type: "resize-view", viewWidth: 1280 }});
        assert.strictEqual(Object.prototype.hasOwnProperty.call(rOut, "label"), false);

        const rLbl = ui_from_js({{ type: "resize-view", viewWidth: 1280, label: "main" }});
        assert.strictEqual(rLbl.TAG, "Ok");
        assert.deepStrictEqual(ui_to_js(rLbl._0), {{ type: "resize-view", viewWidth: 1280, label: "main" }});
        assert.strictEqual(errMsg(ui_from_js({{ type: "nope" }})), "unknown variant `nope`");
        assert.strictEqual(errMsg(ui_from_js({{ type: 42 }})), "type: expected string tag `type`");

        // Fieldless Status
        assert.deepStrictEqual(status_from_js("active"), {{ TAG: "Ok", _0: 0 }});
        assert.deepStrictEqual(status_from_js("archived"), {{ TAG: "Ok", _0: 1 }});
        assert.strictEqual(status_to_js({{ $b: [0], $o: 0 }}), "active");
        assert.strictEqual(status_to_js({{ $b: [1], $o: 0 }}), "archived");
        assert.strictEqual(errMsg(status_from_js("bad")), "unknown variant `bad`");
        assert.strictEqual(errMsg(status_from_js(123)), "expected string");

        // Result<u32, String>
        const rOk = res_from_js({{ Ok: 77 }});
        assert.strictEqual(rOk.TAG, "Ok");
        assert.deepStrictEqual(res_to_js(rOk._0), {{ Ok: 77 }});
        const rErr = res_from_js({{ Err: "nope" }});
        assert.strictEqual(rErr.TAG, "Ok");
        assert.deepStrictEqual(res_to_js(rErr._0), {{ Err: "nope" }});

        // Recursive Node depth 15 + nested error path
        let tree = {{ label: "leaf", next: null }};
        for (let i = 14; i >= 0; i--) tree = {{ label: "n" + i, next: tree }};
        const rustTree = node_from_js(tree);
        assert.strictEqual(rustTree.TAG, "Ok");
        assert.deepStrictEqual(node_to_js(rustTree._0), tree);
        assert.strictEqual(
          errMsg(node_from_js({{ label: "a", next: {{ label: "b", next: {{ label: 123 }} }} }})),
          "next: next: label: expected string"
        );
        "#
    );
    run_node_script(&script);
}

#[test]
fn body_semantic_js_codec_to_js_and_from_js_lower_via_lower_item_and_collect_default_fn_refs() {
    use mires_object::item::JsName;
    use mires_object::jir::semantic::{
        BasicBlock, BlockId, Body, BodySemantic, Call, CallSemantic, Callee, DirectItemRef, FnBody,
        Local, LocalId, LocalRole, Place, Terminator, Unwind,
    };
    use mires_object::jir::types::{ExportFieldDefault, ExportFieldPolicy, ExportSchema};

    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let decode_err = tt.plain_struct("JsDecodeError", &[("message", str_ty)]);
    let item_ty = tt.plain_struct(
        "Item",
        &[("name", str_ty), ("count", u32_ty), ("cached", usize_ty)],
    );
    let def_count = tt.default_ref("core__default__u32__default$h1", 50);
    let def_cached = tt.default_ref("core__default__usize__default$h2", 51);
    tt.interns.intern_export_schema(
        item_ty,
        ExportSchema::try_new(
            Vec::new(),
            vec![
                (
                    VariantIdx(0),
                    FieldIdx(1),
                    ExportFieldPolicy::Wire {
                        rename: None,
                        default: ExportFieldDefault::Default(Some(def_count)),
                        skip_if_none: false,
                    },
                ),
                (
                    VariantIdx(0),
                    FieldIdx(2),
                    ExportFieldPolicy::Omit {
                        default_fn: Some(def_cached),
                    },
                ),
            ],
        )
        .unwrap(),
    );
    let ref_item = tt.shared_ref(item_ty, PointerForm::Thin);
    let js_val = tt.host_value(u32_ty);
    let res_item = tt.result(item_ty, decode_err);
    let dummy_callee = tt.interns.intern_str("never_emit_codec_fallback");

    let make_body = |semantic: BodySemantic, arg_ty: TypeId, ret_ty: TypeId, hash: u64| -> Body {
        Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 1,
            },
            locals: mires_object::index_vec::IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: ret_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: arg_ty,
                },
            ]),
            blocks: mires_object::index_vec::IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 201,
                                },
                                instantiation: 1,
                            },
                            link_name: dummy_callee,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: Vec::new(),
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: ret_ty,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
            semantic,
            signature: Signature {
                arguments: vec![arg_ty],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 1,
                    inline: mires_object::jir::semantic::InlineHint::Never,
                    ..AbiSignature::default()
                },
            },
        })
    };

    let heap = HeapPlan::test_unregistered();

    for optimizer in [
        mires_object::opts::OptimizerConfig::default(),
        mires_object::opts::OptimizerConfig::on(),
    ] {
        let opts = crate::opts::Opts::default().with_optimizer(optimizer);
        let lower_one = |fn_name: &str, body: &Body| {
            let name = JsName::new(fn_name.to_owned());
            let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
                name.clone(),
                Some(body.item()),
            )
            .with_abi(Some(body.as_fn().unwrap().signature.abi));
            let _plans_3 = crate::lower::WholeProgramPlans {
                items: crate::lower::js::host::EMPTY_ITEMS,
                drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
                vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
                byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
                heap: &heap,
                track_panic_unwind: false,
                ..crate::lower::WholeProgramPlans::default()
            };
            let _phase_3 = crate::lower::LoweringPhase::Final {
                abi: None,
                bigints: None,
            };
            let input = crate::lower::LowerInput {
                name: &name,
                body: crate::item::BodyRef::Decoded(body),
                origins: None,
                table: &tt.interns.types,
                interns: &tt.interns,
                opts: &opts,
                summary: &summary,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                origin_object: None,
                plans: &_plans_3,
                ascii: None,
            };
            crate::lower::lower_item(&input, _phase_3).expect("codec item lowers cleanly")
        };

        let tojs = lower_one(
            "item_to_js",
            &make_body(BodySemantic::JsCodecToJs, ref_item, js_val, 301),
        );
        let fromjs = lower_one(
            "item_from_js",
            &make_body(BodySemantic::JsCodecFromJs, js_val, res_item, 302),
        );

        let tojs_src = jsast::stmt_to_string(&tojs.decl);
        let fromjs_src = jsast::stmt_to_string(&fromjs.decl);
        assert!(
            !tojs_src.contains("never_emit_codec_fallback"),
            "{tojs_src}"
        );
        assert!(
            !fromjs_src.contains("never_emit_codec_fallback"),
            "{fromjs_src}"
        );
        assert!(tojs.refs.contains("__rt"), "{:?}", tojs.refs);
        assert!(fromjs.refs.contains("__rt"), "{:?}", fromjs.refs);
        assert!(
            fromjs.refs.contains("core__default__u32__default$h1"),
            "{:?}",
            fromjs.refs
        );
        assert!(
            fromjs.refs.contains("core__default__usize__default$h2"),
            "{:?}",
            fromjs.refs
        );

        let script = format!(
            r#"
            function core__default__u32__default$h1() {{ return 5; }}
            function core__default__usize__default$h2() {{ return 99; }}
            {tojs_src}
            {fromjs_src}
            const ok = item_from_js({{ name: "widget" }});
            assert.strictEqual(ok.TAG, "Ok");
            assert.strictEqual(ok._0.count, 5);
            assert.strictEqual(ok._0.cached, 99);
            assert.deepStrictEqual(item_to_js(ok._0), {{ name: "widget", count: 5 }});
            const err = item_from_js({{ name: 123 }});
            assert.strictEqual(err.TAG, "Err");
            assert.strictEqual(__rt.bstr_out(err._0.message.s), "name: expected string");
            "#
        );
        run_node_script(&script);
    }
}

#[test]
fn boundary_checks_guards_primitives_collections_and_host_types_in_node() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let bool_ty = tt.bool_ty();
    let i8_ty = tt.int(true, 8);
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let i64_ty = tt.int(true, 64);
    let u64_ty = tt.int(false, 64);
    let f32_ty = tt.float_ty(32);
    let f64_ty = tt.float_ty(64);
    let char_ty = tt.char_ty();
    let str_ref = tt.str_ref();
    let string_ty = tt.string(u8_ty, usize_ty, unit);
    let vec_i32 = tt.vec(i32_ty, usize_ty, unit);
    let vec_u8 = tt.vec(u8_ty, usize_ty, unit);
    let slice_i32 = tt.slice_ref(i32_ty);
    let slice_u8 = tt.slice_ref(u8_ty);
    let tup_ty = tt.tuple(vec![i32_ty, bool_ty]);
    let arr_ty = tt.array_ty(i32_ty, 3);
    let opt_i32 = tt.option(
        i32_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let js_any = tt.host_value(u32_ty);
    let js_opaque = tt.host_kind(mires_object::jir::types::StructBoundaryKind::Opaque, u32_ty);
    let js_hostbox = tt.host_kind(
        mires_object::jir::types::StructBoundaryKind::HostBox,
        u32_ty,
    );
    let js_str = tt.host_kind(
        mires_object::jir::types::StructBoundaryKind::JsString,
        u32_ty,
    );
    let js_obj = tt.host_kind(
        mires_object::jir::types::StructBoundaryKind::JsObject,
        u32_ty,
    );
    let js_arr = tt.host_kind(
        mires_object::jir::types::StructBoundaryKind::JsArray,
        u32_ty,
    );
    let js_u8arr = tt.host_kind(
        mires_object::jir::types::StructBoundaryKind::JsUint8Array,
        u32_ty,
    );
    let js_fn = tt.host_kind(mires_object::jir::types::StructBoundaryKind::JsFn, u32_ty);

    let heap_native = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap_native,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let cx_utf16_raw = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &HeapPlan::default(),
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    // Unchecked mode keeps zero-wrapper identity fast paths; checked mode skips pure-identity
    // HostAny/Opaque/HostBox/0-arg exports.
    let add_sig = mk_sig(vec![i32_ty, i32_ty], i32_ty);
    let host_sig = mk_sig(vec![js_str, js_obj, js_arr, js_u8arr, js_fn], unit);
    let passthrough_sig = mk_sig(vec![js_any, js_opaque, js_hostbox], i32_ty);
    let noop_sig = mk_sig(Vec::new(), unit);
    assert!(!needs_js_export_wrapper_with_checks(&cx, &add_sig, false));
    assert!(
        build_js_export_wrapper_with_checks(&cx, "add", "add$rs", &add_sig, None, false).is_none()
    );
    assert!(!needs_js_export_wrapper_with_checks(&cx, &host_sig, false));
    assert!(!needs_js_export_wrapper_with_checks(
        &cx,
        &passthrough_sig,
        true
    ));
    assert!(!needs_js_export_wrapper_with_checks(&cx, &noop_sig, true));
    assert!(needs_js_export_wrapper_with_checks(&cx, &add_sig, true));
    assert!(needs_js_export_wrapper_with_checks(&cx, &host_sig, true));

    let specs: Vec<(&str, &str, Signature)> = vec![
        ("fn_add", "inner_add", add_sig),
        ("fn_bool", "inner_id", mk_sig(vec![bool_ty], bool_ty)),
        ("fn_small", "inner_pair", mk_sig(vec![i8_ty, u8_ty], unit)),
        ("fn_big", "inner_pair", mk_sig(vec![i64_ty, u64_ty], i64_ty)),
        (
            "fn_float",
            "inner_pair",
            mk_sig(vec![f32_ty, f64_ty], f64_ty),
        ),
        ("fn_char", "inner_id", mk_sig(vec![char_ty], char_ty)),
        ("fn_str", "inner_id", mk_sig(vec![str_ref], str_ref)),
        ("fn_string", "inner_id", mk_sig(vec![string_ty], string_ty)),
        ("fn_vec_i32", "inner_id", mk_sig(vec![vec_i32], unit)),
        ("fn_vec_u8", "inner_id", mk_sig(vec![vec_u8], unit)),
        ("fn_slice_i32", "inner_id", mk_sig(vec![slice_i32], unit)),
        ("fn_slice_u8", "inner_id", mk_sig(vec![slice_u8], unit)),
        ("fn_tup", "inner_id", mk_sig(vec![tup_ty], unit)),
        ("fn_arr", "inner_id", mk_sig(vec![arr_ty], unit)),
        ("fn_opt", "inner_id", mk_sig(vec![opt_i32], opt_i32)),
        ("fn_host", "inner_5", host_sig),
    ];
    let mut recorder = MarshalRecorder::new().with_boundary_checks(true);
    for (_, _, sig) in &specs {
        recorder.record_signature(&cx, sig);
    }
    let mut pool = recorder.finalize();
    let decls: Vec<Stmt> = specs
        .iter()
        .map(|(name, inner, sig)| {
            pool.build_export_wrapper(&cx, name, inner, sig, None)
                .unwrap_or_else(|| panic!("expected checked wrapper for {name}"))
        })
        .collect();
    let mut all_stmts: Vec<Stmt> = pool.finish().into_iter().map(|(_, s)| s).collect();
    all_stmts.extend(decls);

    let raw_vec_u8_decl = build_js_export_wrapper_with_checks(
        &cx_utf16_raw,
        "fn_raw_vec_u8",
        "inner_id",
        &mk_sig(vec![vec_u8], unit),
        None,
        true,
    )
    .expect("checked raw Vec<u8> wrapper");
    let raw_vec_src = jsast::stmt_to_string(&raw_vec_u8_decl);
    let program_src = jsast::program_to_string(&all_stmts);

    let script = format!(
        r#"
        const __rt = {{
          bstr_in(s) {{ return s; }},
          bstr_out(s) {{ return s; }},
          _blocks: new Map(),
          _register(buf, size) {{
            const meta = {{ buf, size, fresh: true }};
            __rt._blocks.set(buf, meta);
            return {{ $b: buf, $o: 0 }};
          }},
        }};
        let lastSeen = null;
        function inner_add(a, b) {{ return (a + b) | 0; }}
        function inner_id(x) {{ lastSeen = x; return x; }}
        function inner_pair(a, b) {{ lastSeen = [a, b]; return b; }}
        function inner_5(a, b, c, d, e) {{ lastSeen = [a, b, c, d, e]; }}
        {program_src}
        {raw_vec_src}

        function assertTypeError(fn, label) {{
          assert.throws(fn, (err) => err instanceof TypeError, `expected TypeError for ${{label}}`);
        }}

        assert.strictEqual(fn_add(10, 32), 42);
        assert.strictEqual(fn_add(-2147483648, 0), -2147483648);
        assertTypeError(() => fn_add("abc", 1), "i32 string");
        assertTypeError(() => fn_add(1.5, 1), "i32 float");
        assertTypeError(() => fn_add(NaN, 1), "i32 NaN");
        assertTypeError(() => fn_add(2147483648, 0), "i32 overflow");
        assertTypeError(() => fn_add(1n, 0), "i32 bigint");

        assert.strictEqual(fn_bool(true), true);
        assert.strictEqual(fn_bool(false), false);
        assertTypeError(() => fn_bool(1), "bool number");
        assertTypeError(() => fn_bool("true"), "bool string");

        fn_small(-128, 255);
        fn_small(127, 0);
        assertTypeError(() => fn_small(128, 0), "i8 overflow");
        assertTypeError(() => fn_small(0, -1), "u8 negative");
        assertTypeError(() => fn_small(0, 256), "u8 overflow");

        assert.strictEqual(fn_big(-(1n << 63n), (1n << 64n) - 1n), (1n << 64n) - 1n);
        assertTypeError(() => fn_big(42, 0n), "i64 number rejected");
        assertTypeError(() => fn_big(0n, -1n), "u64 negative bigint");
        assertTypeError(() => fn_big(0n, 1n << 64n), "u64 overflow bigint");

        assert.ok(Object.is(fn_float(-0, -0), -0));
        assert.ok(Number.isNaN(fn_float(NaN, NaN)));
        assert.strictEqual(fn_float(Infinity, -Infinity), -Infinity);
        assertTypeError(() => fn_float("1.5", 0), "f32 string");
        assertTypeError(() => fn_float(0, null), "f64 null");

        assert.strictEqual(fn_char("\u{{1f680}}"), "\u{{1f680}}");
        assert.strictEqual(fn_char("\0"), "\0");
        assert.strictEqual(fn_char("a"), "a");
        assertTypeError(() => fn_char(0x1f680), "char number rejected");
        assertTypeError(() => fn_char(""), "char empty string");
        assertTypeError(() => fn_char("ab"), "char multi-char string");
        assertTypeError(() => fn_char("\ud800"), "char lone surrogate");

        assert.strictEqual(fn_str("hello"), "hello");
        assert.strictEqual(fn_string("world"), "world");
        assertTypeError(() => fn_str(123), "&str number");
        assertTypeError(() => fn_string(123), "String number");

        fn_vec_i32([1, -2, 3]);
        assert.deepStrictEqual(Array.from(lastSeen.buf), [1, -2, 3]);
        assertTypeError(() => fn_vec_i32({{}}), "Vec<i32> object");
        assertTypeError(() => fn_vec_i32([1, "bad"]), "Vec<i32> bad elem");
        fn_slice_i32([4, 5]);
        assert.strictEqual(lastSeen.$l, 2);
        assertTypeError(() => fn_slice_i32("nope"), "&[i32] string");
        assertTypeError(() => fn_slice_i32([1.5]), "&[i32] float elem");

        fn_vec_u8(new Uint8Array([0, 128, 255]));
        assert.ok(lastSeen.buf instanceof Uint8Array);
        assert.deepStrictEqual(Array.from(lastSeen.buf), [0, 128, 255]);
        fn_vec_u8([1, 2, 3]);
        assert.deepStrictEqual(Array.from(lastSeen.buf), [1, 2, 3]);
        assertTypeError(() => fn_vec_u8({{}}), "Vec<u8> object");
        assertTypeError(() => fn_vec_u8([0, 256]), "Vec<u8> overflow elem");
        fn_slice_u8(new Uint8Array([9, 8]));
        assert.ok(lastSeen.$b instanceof Uint8Array);
        fn_slice_u8([7, 6]);
        assert.deepStrictEqual(lastSeen.$b, [7, 6]);
        assertTypeError(() => fn_slice_u8({{}}), "&[u8] object");
        assertTypeError(() => fn_slice_u8([-1]), "&[u8] negative elem");

        fn_raw_vec_u8(new Uint8Array([10, 20]));
        assert.ok(Array.isArray(lastSeen.buf.inner.ptr.$b), "raw Vec<u8> must use plain Array");
        assert.deepStrictEqual(lastSeen.buf.inner.ptr.$b, [10, 20]);
        assertTypeError(() => fn_raw_vec_u8("bad"), "raw Vec<u8> string");

        fn_tup([7, true]);
        assert.deepStrictEqual(lastSeen, [7, true]);
        assertTypeError(() => fn_tup([7]), "tuple short");
        assertTypeError(() => fn_tup([7, "yes"]), "tuple bad elem");
        assertTypeError(() => fn_tup({{}}), "tuple object");
        fn_arr([1, 2, 3]);
        assert.deepStrictEqual(lastSeen, [1, 2, 3]);
        assertTypeError(() => fn_arr([1, 2]), "array wrong len");
        assertTypeError(() => fn_arr([1, "x", 3]), "array bad elem");

        assert.strictEqual(fn_opt(null), undefined);
        assert.strictEqual(fn_opt(undefined), undefined);
        assert.strictEqual(fn_opt(99), 99);
        assertTypeError(() => fn_opt("99"), "Option<i32> bad inner");

        fn_host("s", {{ a: 1 }}, [1], new Uint8Array([1]), () => 0);
        assertTypeError(() => fn_host(1, {{}}, [], new Uint8Array(), () => 0), "JsString");
        assertTypeError(() => fn_host("s", [], [], new Uint8Array(), () => 0), "JsObject array");
        assertTypeError(() => fn_host("s", {{}}, {{}}, new Uint8Array(), () => 0), "JsArray obj");
        assertTypeError(() => fn_host("s", {{}}, [], [1], () => 0), "JsUint8Array arr");
        assertTypeError(() => fn_host("s", {{}}, [], new Uint8Array(), 42), "JsFn number");
        "#
    );
    run_node_script(&script);
}

#[test]
fn boundary_checks_guards_structs_and_enums_in_node() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let usize_ty = tt.int(false, 32);
    let string_ty = tt.string(u8_ty, usize_ty, unit);
    let opt_str = tt.option(
        string_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let point_ty = tt.plain_struct("Point", &[("x", i32_ty), ("label", opt_str)]);
    let flat_point_ty = tt.plain_struct("FlatPoint", &[("x", i32_ty), ("y", i32_ty)]);
    let tagged_ev = tt.tagged_enum(
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
        None,
        &[("Idle", &[]), ("Set", &[("val", i32_ty)])],
    );
    let custom_ev = tt.tagged_enum(
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
        Some("kind"),
        &[("Off", &[]), ("On", &[("level", u8_ty)])],
    );
    let fieldless_str = tt.tagged_enum(
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: true }),
        None,
        &[("Low", &[]), ("High", &[])],
    );
    let fieldless_num = tt.tagged_enum(
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Number {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        }),
        None,
        &[("Zero", &[]), ("One", &[])],
    );

    let heap_native = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap_native,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    let flat_pt_sig = mk_sig(vec![flat_point_ty], flat_point_ty);
    let tagged_sig = mk_sig(vec![tagged_ev], tagged_ev);
    assert!(!needs_js_export_wrapper_with_checks(
        &cx,
        &flat_pt_sig,
        false
    ));
    assert!(!needs_js_export_wrapper_with_checks(
        &cx,
        &tagged_sig,
        false
    ));
    assert!(needs_js_export_wrapper_with_checks(&cx, &flat_pt_sig, true));
    assert!(needs_js_export_wrapper_with_checks(&cx, &tagged_sig, true));

    let specs: Vec<(&str, &str, Signature)> = vec![
        ("fn_point", "inner_id", mk_sig(vec![point_ty], unit)),
        ("fn_flat_pt", "inner_id", flat_pt_sig),
        ("fn_tagged", "inner_id", tagged_sig),
        ("fn_custom", "inner_id", mk_sig(vec![custom_ev], custom_ev)),
        (
            "fn_fstr",
            "inner_id",
            mk_sig(vec![fieldless_str], fieldless_str),
        ),
        (
            "fn_fnum",
            "inner_id",
            mk_sig(vec![fieldless_num], fieldless_num),
        ),
    ];
    let mut recorder = MarshalRecorder::new().with_boundary_checks(true);
    for (_, _, sig) in &specs {
        recorder.record_signature(&cx, sig);
    }
    let mut pool = recorder.finalize();
    let decls: Vec<Stmt> = specs
        .iter()
        .map(|(name, inner, sig)| {
            pool.build_export_wrapper(&cx, name, inner, sig, None)
                .unwrap_or_else(|| panic!("expected checked wrapper for {name}"))
        })
        .collect();
    let mut all_stmts: Vec<Stmt> = pool.finish().into_iter().map(|(_, s)| s).collect();
    all_stmts.extend(decls);
    let program_src = jsast::program_to_string(&all_stmts);

    let script = format!(
        r#"
        const __rt = {{
          bstr_in(s) {{ return s; }},
          bstr_out(s) {{ return s; }},
        }};
        function inner_id(x) {{ return x; }}
        {program_src}

        function assertTypeError(fn, label) {{
          assert.throws(fn, (err) => err instanceof TypeError, `expected TypeError for ${{label}}`);
        }}

        fn_point({{ x: 5, label: "ok" }});
        fn_point({{ x: 5 }});
        fn_point({{ x: 5, label: null }});
        assertTypeError(() => fn_point(null), "struct null");
        assertTypeError(() => fn_point(undefined), "struct undefined");
        assertTypeError(() => fn_point([]), "struct array");
        assertTypeError(() => fn_point({{ x: "5" }}), "struct bad field");
        assertTypeError(() => fn_point({{ x: 5, label: 123 }}), "struct bad opt field");
        assert.deepStrictEqual(fn_flat_pt({{ x: 1, y: 2 }}), {{ x: 1, y: 2 }});
        assertTypeError(() => fn_flat_pt({{ x: 1 }}), "flat struct missing field");

        assert.deepStrictEqual(fn_tagged({{ TAG: "Idle" }}), {{ TAG: "Idle" }});
        assert.deepStrictEqual(fn_tagged({{ TAG: "Set", val: 12 }}), {{ TAG: "Set", val: 12 }});
        assertTypeError(() => fn_tagged(null), "tagged enum null");
        assertTypeError(() => fn_tagged({{ TAG: "Bogus" }}), "tagged enum unknown variant");
        assertTypeError(() => fn_tagged({{ TAG: 0 }}), "tagged enum non-string tag");
        assertTypeError(() => fn_tagged({{ TAG: "Set", val: "no" }}), "tagged enum bad payload");

        assert.deepStrictEqual(fn_custom({{ kind: "Off" }}), {{ kind: "Off" }});
        assert.deepStrictEqual(fn_custom({{ kind: "On", level: 200 }}), {{ kind: "On", level: 200 }});
        assertTypeError(() => fn_custom({{ kind: "Nope" }}), "custom tag unknown variant");
        assertTypeError(() => fn_custom({{ kind: "On", level: 300 }}), "custom tag bad u8");

        assert.strictEqual(fn_fstr("Low"), "Low");
        assertTypeError(() => fn_fstr("Medium"), "fieldless string unknown");
        assertTypeError(() => fn_fstr(0), "fieldless string number");
        assert.strictEqual(fn_fnum(0), 0);
        assert.strictEqual(fn_fnum(1), 1);
        assertTypeError(() => fn_fnum(2), "fieldless number unknown");
        assertTypeError(() => fn_fnum("Zero"), "fieldless number string");
        "#
    );
    run_node_script(&script);
}

#[test]
fn v7_track_7a_export_boundary_loop_marshaling_and_iife_free_box_option_in_node() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let usize_ty = tt.int(false, 32);
    let string_ty = tt.string(u8_ty, usize_ty, unit);
    let vec_str_ty = tt.vec(string_ty, usize_ty, unit);
    let set_i32_ty = tt.set_entries("SetI32", i32_ty, usize_ty, unit);
    let set_str_ty = tt.set_entries("SetStr", string_ty, usize_ty, unit);
    let map_str_i32_ty = tt.map_entries("MapStrI32", string_ty, i32_ty, usize_ty, unit);
    let map_i32_str_ty = tt.map_entries("MapI32Str", i32_ty, string_ty, usize_ty, unit);
    let box_str_ty = tt.box_ty(string_ty);
    let opt_box_str_ty = tt.option(
        box_str_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let node_ty = tt.plain_struct(
        "BoxHolder",
        &[("boxed", box_str_ty), ("optBox", opt_box_str_ty)],
    );

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    let mut recorder = MarshalRecorder::new();
    let cases = [
        ("rt_vec_str", mk_sig(vec![vec_str_ty], vec_str_ty)),
        ("rt_set_i32", mk_sig(vec![set_i32_ty], set_i32_ty)),
        ("rt_set_str", mk_sig(vec![set_str_ty], set_str_ty)),
        (
            "rt_map_str_i32",
            mk_sig(vec![map_str_i32_ty], map_str_i32_ty),
        ),
        (
            "rt_map_i32_str",
            mk_sig(vec![map_i32_str_ty], map_i32_str_ty),
        ),
        ("rt_node", mk_sig(vec![node_ty], node_ty)),
    ];
    for (_, sig) in &cases {
        recorder.record_signature(&cx, sig);
    }

    let mut pool = recorder.finalize();
    let mut stmts = Vec::new();
    let mut wrappers = Vec::new();
    for (name, sig) in &cases {
        let inner = format!("__inner_{name}");
        stmts.push(jsast::function(
            inner.clone(),
            vec!["a".to_owned()],
            vec![jsast::ret(jsast::id("a"))],
        ));
        let wrapper = pool
            .build_export_wrapper(&cx, name, &inner, sig, None)
            .expect("wrapper stmt");
        wrappers.push(wrapper);
    }
    let helpers: Vec<Stmt> = pool.finish().into_iter().map(|(_, s)| s).collect();
    let helpers_js: String = helpers.iter().map(jsast::stmt_to_string).collect();
    let wrappers_js: String = wrappers.iter().map(jsast::stmt_to_string).collect();
    let all_js = format!("{helpers_js}\n{wrappers_js}");

    // Structural assertions: zero `.map(` / `Object.entries` on native Vec/Set/Map inputs,
    // and zero per-field IIFE wrappers on `Box`/`Option<Box>` Rust→JS outputs.
    assert!(
        !all_js.contains(".map(") && !all_js.contains("Object.entries("),
        "native Vec/Set/Map JS→Rust must use direct loops without .map/Object.entries:\n{all_js}"
    );
    assert!(
        all_js.contains("Set.prototype.isPrototypeOf(")
            && all_js.contains("Map.prototype.isPrototypeOf("),
        "expected Set/Map fast paths:\n{all_js}"
    );
    assert!(
        !all_js.contains("=> __rt.bstr_out("),
        "expected IIFE-free Box/Option Rust→JS unwrapping:\n{all_js}"
    );

    let mut program = Vec::new();
    program.extend(helpers);
    program.extend(stmts);
    program.extend(wrappers);
    let program_src: String = program.iter().map(jsast::stmt_to_string).collect();

    let script = format!(
        r#"
        {program_src}

        // Vec<String> empty & non-empty roundtrip.
        assert.deepStrictEqual(rt_vec_str([]), []);
        assert.deepStrictEqual(rt_vec_str(["alpha", "βeta"]), ["alpha", "βeta"]);

        // Set<i32> & Set<String>: Set, Array, generator iterable, empty, null/undefined.
        assert.deepStrictEqual([...rt_set_i32(new Set([3, 1, 4]))], [3, 1, 4]);
        assert.deepStrictEqual([...rt_set_i32([9, 8])], [9, 8]);
        assert.deepStrictEqual([...rt_set_i32((function*() {{ yield 7; yield 6; }})())], [7, 6]);
        assert.deepStrictEqual([...rt_set_i32(new Set())], []);
        assert.deepStrictEqual([...rt_set_i32(null)], []);
        assert.deepStrictEqual([...rt_set_str(new Set(["rust", "js"]))], ["rust", "js"]);
        assert.deepStrictEqual([...rt_set_str(undefined)], []);

        // String-keyed Map: plain object (including own "__proto__"), Map, empty, null.
        const protoObj = Object.defineProperty({{ a: 1 }}, "__proto__", {{
          value: 42, enumerable: true, writable: true, configurable: true
        }});
        const outProto = rt_map_str_i32(protoObj);
        assert.strictEqual(outProto.a, 1);
        assert.strictEqual(Object.getOwnPropertyDescriptor(outProto, "__proto__").value, 42);
        assert.deepStrictEqual(rt_map_str_i32(new Map([["k", 7]])), {{ k: 7 }});
        assert.deepStrictEqual(rt_map_str_i32({{}}), {{}});
        assert.deepStrictEqual(rt_map_str_i32(null), {{}});

        // Non-string-keyed Map: Map, array of pairs, empty, undefined.
        assert.deepStrictEqual([...rt_map_i32_str(new Map([[1, "one"], [2, "two"]]))], [[1, "one"], [2, "two"]]);
        assert.deepStrictEqual([...rt_map_i32_str([[5, "five"]])], [[5, "five"]]);
        assert.deepStrictEqual([...rt_map_i32_str(new Map())], []);
        assert.deepStrictEqual([...rt_map_i32_str(undefined)], []);

        // Box<String> & Option<Box<String>> IIFE-free Rust→JS roundtrip.
        assert.deepStrictEqual(rt_node({{ boxed: "hi", optBox: "there" }}), {{ boxed: "hi", optBox: "there" }});
        assert.deepStrictEqual(rt_node({{ boxed: "only" }}), {{ boxed: "only", optBox: undefined }});
        "#
    );
    run_node_script(&script);
}

#[test]
fn marshal_recorder_typestate_and_transparent_disposable_callback() {
    let mut tt = TestTypes::new();
    let u8_ty = tt.int(false, 8);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let str_ty = tt.string(u8_ty, usize_ty, unit);

    // Transparent `DisposableCallback` (single JS function handle, no `active: bool` wrapper).
    let cb_ty = tt.id();
    let cb_name = tt.interns.intern_str("DisposableCallback");
    let func_name = tt.interns.intern_str("func");
    let js_fn_ty = tt.host_kind(mires_object::jir::types::StructBoundaryKind::JsFn, usize_ty);
    tt.interns.intern_type(TypeDescriptor {
        id: cb_ty,
        name: Some(cb_name),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: cb_ty.0 as u64,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: cb_name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(func_name),
                    ty: js_fn_ty,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta {
                    boundary_kind: mires_object::jir::types::StructBoundaryKind::DisposableCallback,
                    ..mires_object::jir::types::StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: js_fn_ty,
            }),
            peeled: js_fn_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });

    let heap = HeapPlan::default().with_native_string(true);
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    // Unchecked Export: DisposableCallback is pure Identity in both directions.
    assert!(classify(&cx, cb_ty, ConvertMode::export_in(false))
        .1
        .is_identity());
    assert!(classify(&cx, cb_ty, ConvertMode::export_out())
        .1
        .is_identity());
    // Checked Export input: validates `typeof v === "function"`.
    assert!(matches!(
        classify(&cx, cb_ty, ConvertMode::export_in(true)).1,
        MarshalPlan::CodecHostCheck(CodecHostKind::Fn)
    ));

    // Move-consumed typestate: MarshalRecorder -> finalize() -> FinalizedMarshalPool -> finish().
    let sig = Signature {
        arguments: vec![str_ty, cb_ty],
        result: cb_ty,
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
    };
    let mut recorder = MarshalRecorder::new().with_boundary_checks(true);
    recorder.record_signature(&cx, &sig);
    recorder.record_signature(&cx, &sig);
    let mut pool = recorder.finalize();
    let w1 = pool
        .build_export_wrapper(&cx, "reg_a", "reg_a$rs", &sig, None)
        .expect("wrapper a");
    let w2 = pool
        .build_export_wrapper(&cx, "reg_b", "reg_b$rs", &sig, None)
        .expect("wrapper b");
    let helpers = pool.finish();
    assert!(!helpers.is_empty(), "shared inputs must hoist");
    let helpers_js: String = helpers
        .iter()
        .map(|(_, stmt)| jsast::stmt_to_string(stmt))
        .collect::<Vec<_>>()
        .join("\n");
    let w1_js = jsast::stmt_to_string(&w1);
    let w2_js = jsast::stmt_to_string(&w2);
    assert!(
        helpers_js.contains("expected function"),
        "checked DisposableCallback helper must validate function type:\n{helpers_js}"
    );
    assert!(
        w1_js.contains("$m_in_0(") && w1_js.contains("$m_in_1("),
        "{w1_js}"
    );
    assert!(
        w2_js.contains("$m_in_0(") && w2_js.contains("$m_in_1("),
        "{w2_js}"
    );
}

#[test]
fn marshal_recorder_two_phase_typestate_respects_reserved_names_and_empty_finish() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let usize_ty = tt.int(false, 32);
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let rec_ty = tt.plain_struct("Record", &[("a", str_ty), ("b", str_ty)]);
    let heap = HeapPlan::default().with_native_string(true);
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    // Empty recorder transitions cleanly through finalize() -> finish() with zero helpers.
    let empty_pool: FinalizedMarshalPool = MarshalRecorder::new().finalize();
    assert!(!empty_pool.boundary_checks());
    assert!(empty_pool.finish().is_empty());

    // Reserved names `$m_in_0` / `$m_out_0` are skipped deterministically during Phase 2 emission.
    let sig = Signature {
        arguments: vec![rec_ty],
        result: rec_ty,
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
    };
    let mut recorder =
        MarshalRecorder::with_reserved(["$m_in_0".to_owned(), "$m_out_0".to_owned()]);
    recorder.record_signature(&cx, &sig);
    recorder.record_signature(&cx, &sig);
    let mut pool: FinalizedMarshalPool = recorder.finalize();
    let w1 = pool
        .build_export_wrapper(&cx, "exp1", "exp1$rs", &sig, None)
        .expect("wrapper 1");
    let w2 = pool
        .build_export_wrapper(&cx, "exp2", "exp2$rs", &sig, None)
        .expect("wrapper 2");
    let helpers = pool.finish();
    let names: Vec<&str> = helpers.iter().map(|(name, _)| name.as_str()).collect();
    assert!(
        !names.contains(&"$m_in_0") && !names.contains(&"$m_out_0"),
        "reserved helper names must never be allocated: {names:?}"
    );
    assert!(
        names.contains(&"$m_in_1") && names.contains(&"$m_out_1"),
        "expected next available helper slots after reserved names: {names:?}"
    );
    let w1_js = jsast::stmt_to_string(&w1);
    let w2_js = jsast::stmt_to_string(&w2);
    assert!(
        w1_js.contains("$m_in_1(") && w1_js.contains("$m_out_1("),
        "{w1_js}"
    );
    assert!(
        w2_js.contains("$m_in_1(") && w2_js.contains("$m_out_1("),
        "{w2_js}"
    );
}

#[test]
fn blk_registered_export_boundary_keeps_blk_register_for_box_and_vec() {
    let mut tt = TestTypes::new();
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let unit = tt.unit();
    let box_u32 = tt.box_ty(u32_ty);
    let vec_u32 = tt.vec(u32_ty, usize_ty, unit);

    let blk_heap = HeapPlan::default()
        .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::BlkRegistered)
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
    assert!(blk_heap.has_typed_heap());
    assert!(blk_heap.is_blk_registered_typed_heap());
    assert!(!blk_heap.is_unregistered_typed_heap());

    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &blk_heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let sig = Signature {
        arguments: vec![box_u32, vec_u32],
        result: unit,
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
    };
    let wrapper = build_js_export_wrapper(&cx, "take_blk", "take_blk$rs", &sig, None)
        .expect("Box + Vec wrapper");
    let js = jsast::stmt_to_string(&wrapper);
    assert!(
        js.contains("__rt._register("),
        "BlkRegistered export boundary must register Box/Vec buffers in _blocks:\n{js}"
    );
    assert!(
        !js.contains("__rt.t_box_new_tracked("),
        "BlkRegistered export boundary must not emit unregistered t_box_new_tracked:\n{js}"
    );
}

#[test]
fn export_vec_u8_uint8array_json_codec_array_char_tuple_struct_and_field_error_paths() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let u32_ty = tt.int(false, 32);
    let usize_ty = tt.int(false, 32);
    let char_ty = tt.char_ty();
    let vec_u8 = tt.vec(u8_ty, usize_ty, unit);
    let slice_u8 = tt.slice_ref(u8_ty);
    let ref_vec_u8 = tt.shared_ref(vec_u8, PointerForm::Thin);
    let pt_ty = tt.plain_struct("Pt", &[("_0", i32_ty), ("_1", i32_ty)]);
    let newtype_ty = tt.plain_struct("UserId", &[("_0", u32_ty)]);
    let item_ty = tt.plain_struct("Item", &[("age", u32_ty)]);
    let vec_items = tt.vec(item_ty, usize_ty, unit);
    let user_ty = tt.plain_struct("User", &[("items", vec_items)]);
    let payload_ty = tt.plain_struct(
        "Payload",
        &[("bytes", vec_u8), ("ch", char_ty), ("pt", pt_ty)],
    );
    let ref_payload = tt.shared_ref(payload_ty, PointerForm::Thin);
    let json_ref_payload = tt.plain_struct("__MiresJsonRef", &[("_0", ref_payload)]);
    let ref_json_ref_payload = tt.shared_ref(json_ref_payload, PointerForm::Thin);
    let json_owned_payload = tt.plain_struct("__MiresJsonOwned", &[("_0", payload_ty)]);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    // Unchecked export still converts tuple structs and Vec<u8> output to Uint8Array.
    let mut recorder = MarshalRecorder::new().with_boundary_checks(true);
    let sig_vec_u8 = mk_sig(vec![vec_u8], vec_u8);
    let sig_slice_u8 = mk_sig(vec![slice_u8], slice_u8);
    let sig_pt = mk_sig(vec![pt_ty], pt_ty);
    let sig_nt = mk_sig(vec![newtype_ty], newtype_ty);
    let sig_user = mk_sig(vec![user_ty], unit);
    recorder.record_signature(&cx, &sig_vec_u8);
    recorder.record_signature(&cx, &sig_slice_u8);
    recorder.record_signature(&cx, &sig_pt);
    recorder.record_signature(&cx, &sig_nt);
    recorder.record_signature(&cx, &sig_user);
    recorder.record_signature_with_checks(&cx, &sig_pt, false);

    let mut pool = recorder.finalize();
    let w_vec_u8 = pool
        .build_export_wrapper(&cx, "rt_vec_u8", "inner_id", &sig_vec_u8, None)
        .expect("Vec<u8> wrapper");
    let w_slice_u8 = pool
        .build_export_wrapper(&cx, "rt_slice_u8", "inner_id", &sig_slice_u8, None)
        .expect("&[u8] wrapper");
    let w_pt = pool
        .build_export_wrapper(&cx, "rt_pt", "inner_id", &sig_pt, None)
        .expect("tuple struct wrapper");
    let w_pt_unchecked = pool
        .build_export_wrapper_named_with_checks(
            &cx,
            ExportWrapperSpec {
                export_name: "rt_pt_unchecked",
                inner_name: "inner_id",
                sig: &sig_pt,
                param_names: None,
                loc_arg: None,
                boundary_checks: false,
            },
        )
        .expect("unchecked tuple struct wrapper");
    let w_nt = pool
        .build_export_wrapper(&cx, "rt_nt", "inner_id", &sig_nt, None)
        .expect("newtype wrapper");
    let w_user = pool
        .build_export_wrapper(&cx, "check_user", "inner_id", &sig_user, None)
        .expect("checked user wrapper");

    let fn_json_out = jsast::function(
        "to_json_payload",
        vec!["$p0".to_owned()],
        lower_marshal_to_js_body(&cx, "$p0", ref_json_ref_payload),
    );
    let fn_json_in = jsast::function(
        "from_json_payload",
        vec!["$p0".to_owned()],
        lower_marshal_from_js_body(&cx, "$p0", json_owned_payload),
    );
    let fn_json_direct = jsast::function(
        "to_json_vec_u8",
        vec!["$p0".to_owned()],
        lower_marshal_to_json_body(&cx, "$p0", ref_vec_u8),
    );
    let fn_json_direct_in = jsast::function(
        "from_json_vec_u8",
        vec!["$p0".to_owned()],
        lower_marshal_from_json_body(&cx, "$p0", vec_u8),
    );

    let mut stmts: Vec<Stmt> = pool.finish().into_iter().map(|(_, s)| s).collect();
    stmts.extend([
        w_vec_u8,
        w_slice_u8,
        w_pt,
        w_pt_unchecked,
        w_nt,
        w_user,
        fn_json_out,
        fn_json_in,
        fn_json_direct,
        fn_json_direct_in,
    ]);
    let program_src = jsast::program_to_string(&stmts);

    let script = format!(
        r#"
        function inner_id(x) {{ return x; }}
        {program_src}

        // Vec<u8> and &[u8] return detached Uint8Array on JS export boundaries.
        const u8In = new Uint8Array([1, 2, 255]);
        const u8Out = rt_vec_u8(u8In);
        assert.ok(u8Out instanceof Uint8Array, "Vec<u8> output must be Uint8Array");
        assert.deepStrictEqual(Array.from(u8Out), [1, 2, 255]);
        const u8FromArr = rt_vec_u8([4, 5]);
        assert.ok(u8FromArr instanceof Uint8Array);
        assert.deepStrictEqual(Array.from(u8FromArr), [4, 5]);

        const sliceOut = rt_slice_u8(new Uint8Array([9, 8, 7]));
        assert.ok(sliceOut instanceof Uint8Array, "&[u8] output must be Uint8Array");
        assert.deepStrictEqual(Array.from(sliceOut), [9, 8, 7]);

        // JSON mode emits plain JSON array for Vec<u8> (so JSON.stringify produces [1,2], not {{"0":1}}).
        const rustPayload = from_json_payload({{ bytes: [1, 2], ch: "λ", pt: [10, 20] }})._0;
        const jsonVal = to_json_payload({{ _0: rustPayload }});
        assert.ok(Array.isArray(jsonVal.bytes), "JSON mode Vec<u8> must be plain Array");
        assert.strictEqual(JSON.stringify(jsonVal), '{{"bytes":[1,2],"ch":"λ","pt":[10,20]}}');
        const rustVec = from_json_vec_u8([3, 4]);
        assert.strictEqual(JSON.stringify(to_json_vec_u8(rustVec)), "[3,4]");

        // Tuple struct marshals as [a, b], 1-field newtype unwraps cleanly.
        assert.deepStrictEqual(rt_pt([3, 4]), [3, 4]);
        assert.deepStrictEqual(rt_pt_unchecked([5, 6]), [5, 6]);
        assert.strictEqual(rt_nt(42), 42);
        assert.throws(() => rt_pt([3]), TypeError);

        // Nested checked struct reports full field + array index error path.
        assert.throws(
          () => check_user({{ items: [{{ age: 10 }}, {{ age: -5 }}] }}),
          (err) => err instanceof TypeError && err.message.includes("items: [1]: age:")
        );
        "#
    );
    run_node_script(&script);
}

#[test]
fn mutable_export_arguments_are_rejected_after_alias_resolution() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let i32_ty = tt.int(true, 32);
    let shared = tt.shared_ref(i32_ty, PointerForm::Slot);
    let exclusive = tt.reference(i32_ty, PointerForm::Slot, true);
    let nested = tt.plain_struct("Inputs", &[("output", exclusive)]);
    let heap = HeapPlan::default();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let check = |ty| {
        find_unsupported_nested_collection(
            &cx,
            &Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![ty],
                result: unit,
            },
        )
    };
    assert_eq!(check(shared), None);
    for ty in [exclusive, nested] {
        let reason = check(ty).expect("mutable input must fail closed");
        assert!(reason.contains("take an owned value"), "{reason}");
    }
    let ret_reason = find_unsupported_nested_collection(
        &cx,
        &Signature {
            abi: AbiSignature::default(),
            arguments: vec![],
            result: exclusive,
        },
    )
    .expect("mutable return must fail closed");
    assert!(ret_reason.contains("return an owned value"), "{ret_reason}");

    // `check_marshal_input_ty` (used by `marshal_from_js` / React props) must also reject
    // nested std collections and `&mut T`, not just top-level aliased collections.
    let u8_ty = tt.int(false, 8);
    let u32_ty = tt.int(false, 32);
    let hm_ty = tt.std_hash_map(i32_ty, i32_ty, u8_ty, u32_ty, u32_ty, unit);
    let vec_hm = tt.vec(hm_ty, u32_ty, unit);
    let cx2 = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let nested_map_err =
        super::check_marshal_input_ty(&cx2, vec_hm).expect("nested Vec<HashMap> prop must fail");
    assert!(nested_map_err.contains("HashMap"), "{nested_map_err}");
    let mut_ref_err =
        super::check_marshal_input_ty(&cx2, exclusive).expect("&mut T prop must fail");
    assert!(mut_ref_err.contains("take an owned value"), "{mut_ref_err}");

    // Nested unsupported types INSIDE directly-named maps (`JsMapEntries` / `JsBTreeMapEntries`
    // / `HostHashMap`) must also be rejected recursively rather than stopping at the outer wrapper.
    let bt_ty = tt.id();
    let bt_def = tt.def();
    let bt_name = tt.interns.intern_str("BTreeMap");
    tt.insert(TypeDescriptor {
        id: bt_ty,
        name: None,
        kind: TypeKind::Adt {
            def: bt_def,
            args: vec![i32_ty, i32_ty],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: bt_name,
                fields: mires_object::index_vec::IndexVec::new(),
                meta: mires_object::jir::types::StructMeta {
                    boundary_kind: mires_object::jir::types::StructBoundaryKind::BTreeMap(
                        mires_object::jir::types::HeapAllocator::Global,
                    ),
                    ..mires_object::jir::types::StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            crosses_transparent_union: false,
            transparent: None,
            peeled: bt_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let nested_in_hm = tt.map_entries("JsMapEntries", i32_ty, hm_ty, u32_ty, unit);
    let mut_in_hm = tt.map_entries("JsMapEntries", i32_ty, exclusive, u32_ty, unit);
    let nested_out_bt = tt.map_entries("JsBTreeMapEntries", i32_ty, bt_ty, u32_ty, unit);
    let mut_in_host_hm = tt.mires_js_hash_map(i32_ty, exclusive, u32_ty);
    let vec_bt = tt.vec(bt_ty, u32_ty, unit);
    let res_mut = tt.result(exclusive, i32_ty);
    let ref_bt = tt.shared_ref(bt_ty, PointerForm::Thin);
    let ref_hm = tt.shared_ref(hm_ty, PointerForm::Thin);
    let cx3 = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let in_hm_err = super::check_marshal_input_ty(&cx3, nested_in_hm)
        .expect("HashMap<K, HashMap<...>> input must fail");
    assert!(in_hm_err.contains("HashMap"), "{in_hm_err}");
    let mut_hm_err =
        super::check_marshal_input_ty(&cx3, mut_in_hm).expect("HashMap<K, &mut T> input must fail");
    assert!(mut_hm_err.contains("take an owned value"), "{mut_hm_err}");
    let host_hm_mut_err = super::check_marshal_input_ty(&cx3, mut_in_host_hm)
        .expect("mires::collections::HashMap<K, &mut T> input must fail");
    assert!(
        host_hm_mut_err.contains("take an owned value"),
        "{host_hm_mut_err}"
    );
    let out_bt_err = find_unsupported_nested_collection(
        &cx3,
        &Signature {
            abi: AbiSignature::default(),
            arguments: vec![],
            result: nested_out_bt,
        },
    )
    .expect("BTreeMap<K, BTreeMap<...>> return must fail");
    assert!(out_bt_err.contains("BTreeMap"), "{out_bt_err}");

    // Async export return validation (`check_export_out_ty`) and `marshal_to_js` output validation
    // (`check_marshal_output_ty`) must enforce the same `&mut T` and nested-collection rules.
    let async_mut_err =
        super::check_export_out_ty(&cx3, exclusive).expect("async fn -> &mut T must fail");
    assert!(
        async_mut_err.contains("return an owned value"),
        "{async_mut_err}"
    );
    let async_res_mut_err =
        super::check_export_out_ty(&cx3, res_mut).expect("async fn -> Result<&mut T, E> must fail");
    assert!(
        async_res_mut_err.contains("return an owned value"),
        "{async_res_mut_err}"
    );
    let async_vec_bt_err =
        super::check_export_out_ty(&cx3, vec_bt).expect("async fn -> Vec<BTreeMap<...>> must fail");
    assert!(async_vec_bt_err.contains("BTreeMap"), "{async_vec_bt_err}");
    let marshal_bt_err =
        super::check_marshal_output_ty(&cx3, ref_bt).expect("marshal_to_js(&BTreeMap) must fail");
    assert!(marshal_bt_err.contains("BTreeMap"), "{marshal_bt_err}");
    assert_eq!(super::check_marshal_output_ty(&cx3, ref_hm), None);
}

#[test]
fn unsupported_export_boundary_types_fail_closed() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let i32_ty = tt.int(true, 32);
    let raw_ptr = tt.raw_mut_ptr(i32_ty);

    let mk_arg_sig = |arg: TypeId| Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![arg],
        result: unit,
    };

    // 1. Raw pointer directly
    let heap = HeapPlan::default();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let err = find_unsupported_nested_collection(&cx, &mk_arg_sig(raw_ptr))
        .expect("raw pointer must fail closed at #[js_export]");
    assert!(err.contains("raw pointer"), "{err}");

    // 2. Interior-mutability / smart pointer ADT (e.g. std::rc::Rc / core::cell::RefCell)
    let rc_ty = tt.id();
    let rc_def = tt.def();
    let rc_name = tt.interns.intern_str("Rc");
    let ptr_key = tt.interns.intern_str("ptr");
    let rc_fields = vec![FieldDescriptor {
        key: FieldKey::Name(ptr_key),
        ty: raw_ptr,
        offset: 0,
    }];
    let rc_full_name = tt.interns.intern_str("alloc::rc::Rc<i32>");
    tt.insert(TypeDescriptor {
        id: rc_ty,
        name: Some(rc_full_name),
        kind: TypeKind::Adt {
            def: rc_def,
            args: vec![i32_ty],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: rc_name,
                fields: mires_object::index_vec::IndexVec::from(rc_fields),
                meta: mires_object::jir::types::StructMeta {
                    candidate: mires_object::jir::types::StructCandidate::Rc(
                        mires_object::jir::types::HeapAllocator::Global,
                    ),
                    ..mires_object::jir::types::StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: rc_ty,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let cx2 = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let rc_err = find_unsupported_nested_collection(&cx2, &mk_arg_sig(rc_ty))
        .expect("Rc<T> must fail closed at #[js_export]");
    assert!(rc_err.contains("HostBox"), "{rc_err}");

    // 3. Struct wrapping NonNull/raw pointer + PhantomData-only fields
    let phantom_ty = tt.plain_struct("PhantomData", &[]);
    let wrapper_ty = tt.plain_struct(
        "MyPtrWrapper",
        &[("ptr", raw_ptr), ("_marker", phantom_ty), ("alloc", unit)],
    );
    let cx3 = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let wrap_err = find_unsupported_nested_collection(&cx3, &mk_arg_sig(wrapper_ty))
        .expect("raw-pointer wrapper must fail closed");
    assert!(wrap_err.contains("HostBox"), "{wrap_err}");

    // 4. Trait objects (`Box<dyn Trait>`, `Box<dyn Fn()>`, `&dyn Trait`) fail closed with guidance
    let dyn_trait = tt.id();
    let trait_def = tt.def();
    let dyn_trait_name = tt.interns.intern_str("dyn MyTrait");
    tt.insert(TypeDescriptor {
        id: dyn_trait,
        name: Some(dyn_trait_name),
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_def,
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: dyn_trait,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let box_dyn_trait = tt.box_ty(dyn_trait);

    let dyn_fn = tt.id();
    let fn_trait_def = tt.def();
    let dyn_fn_name = tt.interns.intern_str("dyn core::ops::Fn()");
    tt.insert(TypeDescriptor {
        id: dyn_fn,
        name: Some(dyn_fn_name),
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                fn_trait_def,
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: dyn_fn,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let box_dyn_fn = tt.box_ty(dyn_fn);

    // 5. Function pointer (`fn(i32) -> i32`) fails closed with JsCallback/HostBox guidance
    let fn_sig_id = tt
        .interns
        .intern_sig(mires_object::jir::types::SigDescriptor {
            inputs: vec![i32_ty],
            output: i32_ty,
            abi: mires_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: true,
        });
    let fn_ptr = tt.id();
    let fn_ptr_name = tt.interns.intern_str("fn(i32) -> i32");
    tt.insert(TypeDescriptor {
        id: fn_ptr,
        name: Some(fn_ptr_name),
        kind: TypeKind::FnPtr { sig: fn_sig_id },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: fn_ptr,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });

    // 6. Unsized `Box<str>` and `Box<[u8]>` remain accepted (not rejected as trait objects).
    let str_unsized = tt.id();
    tt.insert(TypeDescriptor {
        id: str_unsized,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: str_unsized,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let box_str = tt.box_ty(str_unsized);
    let u8_ty = tt.int(false, 8);
    let slice_u8_unsized = tt.id();
    tt.insert(TypeDescriptor {
        id: slice_u8_unsized,
        name: None,
        kind: TypeKind::Slice(u8_ty),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: slice_u8_unsized,
            byte_element: true,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let box_slice_u8 = tt.box_ty(slice_u8_unsized);

    let cx4 = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    let dyn_trait_err = find_unsupported_nested_collection(&cx4, &mk_arg_sig(box_dyn_trait))
        .expect("Box<dyn Trait> must fail closed at #[js_export]");
    assert!(dyn_trait_err.contains("trait object"), "{dyn_trait_err}");
    assert!(dyn_trait_err.contains("HostBox"), "{dyn_trait_err}");
    assert!(dyn_trait_err.contains("JsCallback"), "{dyn_trait_err}");

    let dyn_fn_err = find_unsupported_nested_collection(&cx4, &mk_arg_sig(box_dyn_fn))
        .expect("Box<dyn Fn()> must fail closed at #[js_export]");
    assert!(dyn_fn_err.contains("trait object"), "{dyn_fn_err}");
    assert!(dyn_fn_err.contains("HostBox"), "{dyn_fn_err}");
    assert!(dyn_fn_err.contains("JsCallback"), "{dyn_fn_err}");

    let fn_ptr_err = find_unsupported_nested_collection(&cx4, &mk_arg_sig(fn_ptr))
        .expect("fn(i32) -> i32 must fail closed at #[js_export]");
    assert!(fn_ptr_err.contains("function pointer"), "{fn_ptr_err}");
    assert!(fn_ptr_err.contains("JsCallback"), "{fn_ptr_err}");
    assert!(fn_ptr_err.contains("HostBox"), "{fn_ptr_err}");

    assert_eq!(
        find_unsupported_nested_collection(&cx4, &mk_arg_sig(box_str)),
        None,
        "Box<str> must not be rejected by trait-object/fn-ptr validation"
    );
    assert_eq!(
        find_unsupported_nested_collection(&cx4, &mk_arg_sig(box_slice_u8)),
        None,
        "Box<[u8]> must not be rejected by trait-object/fn-ptr validation"
    );
}

#[test]
fn class_export_boundary_errors_demangle_constructor_and_member_names() {
    assert_eq!(
        format_boundary_export_name("__mires_cls$Counter$new"),
        "new Counter"
    );
    assert_eq!(
        format_boundary_export_name("__mires_cls$Counter$__static_ctor$fromZero"),
        "Counter.fromZero"
    );
    assert_eq!(
        format_boundary_export_name("__mires_cls$Counter$__get$count"),
        "Counter.count"
    );
    assert_eq!(
        format_boundary_export_name("__mires_cls$Counter$__set$count"),
        "Counter.count"
    );
    assert_eq!(
        format_boundary_export_name("__mires_cls$Counter$add"),
        "Counter.add"
    );
    assert_eq!(
        format_boundary_export_name("__mires_cls$Counter$__take$intoInner"),
        "Counter.intoInner"
    );
    assert_eq!(
        format_boundary_export_name("__mires_cls$Counter$__static$version"),
        "Counter.version"
    );
    assert_eq!(format_boundary_export_name("__mires_default$App"), "App");
    assert_eq!(
        format_boundary_export_name("__mires_cls$19$__mires_default$App$new"),
        "new App"
    );
    assert_eq!(format_boundary_export_name("greet"), "greet");

    let mut tt = TestTypes::new();
    let i32_ty = tt.int(true, 32);
    let unit = tt.unit();
    let sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![i32_ty],
        result: unit,
    };
    let heap = HeapPlan::default();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    let mut recorder = MarshalRecorder::new().with_boundary_checks(true);
    recorder.record_signature(&cx, &sig);
    let mut pool = recorder.finalize();
    let param_names = vec!["start".to_owned()];
    let wrapper = pool
        .build_export_wrapper_named_with_checks(
            &cx,
            ExportWrapperSpec {
                export_name: "__mires_cls$Counter$new",
                inner_name: "inner_ctor",
                sig: &sig,
                param_names: Some(param_names.as_slice()),
                loc_arg: None,
                boundary_checks: true,
            },
        )
        .expect("checked constructor wrapper");
    let mut stmts: Vec<Stmt> = pool.finish().into_iter().map(|(_, s)| s).collect();
    stmts.push(wrapper);
    let program_src = jsast::program_to_string(&stmts);

    let script = format!(
        r#"
        function inner_ctor(x) {{ return x; }}
        {program_src}
        assert.throws(
          () => __mires_cls$Counter$new("bad"),
          (err) => err instanceof TypeError && err.message.startsWith("new Counter(start): ")
        );
        "#
    );
    run_node_script(&script);
}

#[test]
fn json_wire_roundtrip_u64_and_data_carrying_enum_in_node() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let usize_ty = tt.int(false, 32);
    let u64_ty = tt.int(false, 64);
    let i32_ty = tt.int(true, 32);
    let str_ty = tt.string(u8_ty, usize_ty, unit);
    let event_ty = tt.tagged_enum(
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
        None,
        &[
            ("Idle", &[]),
            ("Loaded", &[("label", str_ty), ("count", i32_ty)]),
        ],
    );
    let envelope_ty = tt.plain_struct("Envelope", &[("id", u64_ty), ("event", event_ty)]);
    let ref_envelope = tt.shared_ref(envelope_ty, PointerForm::Thin);
    let json_ref_envelope = tt.plain_struct("__MiresJsonRef", &[("_0", ref_envelope)]);
    let ref_json_ref_envelope = tt.shared_ref(json_ref_envelope, PointerForm::Thin);
    let json_owned_envelope = tt.plain_struct("__MiresJsonOwned", &[("_0", envelope_ty)]);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::HostUtf16,
    };

    let fn_to_json = jsast::function(
        "to_json_envelope",
        vec!["$p0".to_owned()],
        lower_marshal_to_json_body(&cx, "$p0", ref_envelope),
    );
    let fn_from_json = jsast::function(
        "from_json_envelope",
        vec!["$p0".to_owned()],
        lower_marshal_from_json_body(&cx, "$p0", envelope_ty),
    );
    let fn_via_ref = jsast::function(
        "marshal_to_json_js_envelope",
        vec!["$p0".to_owned()],
        lower_marshal_to_js_body(&cx, "$p0", ref_json_ref_envelope),
    );
    let fn_via_owned = jsast::function(
        "marshal_from_js_json_envelope",
        vec!["$p0".to_owned()],
        lower_marshal_from_js_body(&cx, "$p0", json_owned_envelope),
    );
    let program_src =
        jsast::program_to_string(&[fn_to_json, fn_from_json, fn_via_ref, fn_via_owned]);

    let script = format!(
        r#"
        {program_src}

        const original = {{
          id: 9007199254740991n,
          event: {{ TAG: "Loaded", label: {{ s: "ok", cap: 2 }}, count: 42 }},
        }};
        const wireText = JSON.stringify(to_json_envelope(original));
        const parsed = JSON.parse(wireText);
        assert.strictEqual(typeof parsed.id, "number");
        assert.strictEqual(parsed.id, 9007199254740991);
        assert.deepStrictEqual(parsed.event, {{ Loaded: {{ label: "ok", count: 42 }} }});

        const roundTripped = from_json_envelope(parsed);
        assert.strictEqual(roundTripped.id, 9007199254740991n);
        assert.strictEqual(roundTripped.event.TAG, "Loaded");
        assert.strictEqual(roundTripped.event.label.s, "ok");
        assert.strictEqual(roundTripped.event.count, 42);

        // Also verify the exact `marshal_to_json_js` -> `JSON.stringify`/`JSON.parse` ->
        // `marshal_from_js_json` path used by `mires-web` `RequestInit::body_json` & `Response::json`.
        const fetchWire = JSON.parse(JSON.stringify(marshal_to_json_js_envelope({{ _0: original }})));
        const fetchDecoded = marshal_from_js_json_envelope(fetchWire)._0;
        assert.strictEqual(fetchDecoded.id, 9007199254740991n);
        assert.strictEqual(fetchDecoded.event.TAG, "Loaded");
        assert.strictEqual(fetchDecoded.event.label.s, "ok");
        assert.strictEqual(fetchDecoded.event.count, 42);

        const idleOrig = {{ id: 0n, event: {{ TAG: "Idle" }} }};
        const idleParsed = JSON.parse(JSON.stringify(to_json_envelope(idleOrig)));
        assert.strictEqual(idleParsed.event, "Idle");
        const idleBack = from_json_envelope(idleParsed);
        assert.strictEqual(idleBack.id, 0n);
        assert.deepStrictEqual(idleBack.event, {{ TAG: "Idle" }});
        "#
    );
    run_node_script(&script);
}

#[test]
fn f32_scalar_slice_and_vec_boundaries_apply_fround_in_node() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let usize_ty = tt.int(false, 32);
    let f32_ty = tt.float_ty(32);
    let f64_ty = tt.float_ty(64);
    let slice_f32 = tt.slice_ref(f32_ty);
    let vec_f32 = tt.vec(f32_ty, usize_ty, unit);

    let heap_native = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap_native,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let heap_raw = HeapPlan::default();
    let cx_raw = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap_raw,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    let f32_in_sig = mk_sig(vec![f32_ty], f32_ty);
    let f64_in_sig = mk_sig(vec![f64_ty], f64_ty);
    let f32_out_only_sig = mk_sig(Vec::new(), f32_ty);

    // `f32` JS→Rust always requires narrowing (checked or unchecked); `f32` Rust→JS and unchecked
    // `f64` remain zero-wrapper identity.
    assert!(needs_js_to_rust(&cx, f32_ty));
    assert!(!needs_rust_to_js(&cx, f32_ty));
    assert!(!needs_js_to_rust(&cx, f64_ty));
    assert!(!needs_rust_to_js(&cx, f64_ty));
    assert!(needs_js_export_wrapper_with_checks(&cx, &f32_in_sig, true));
    assert!(needs_js_export_wrapper_with_checks(&cx, &f32_in_sig, false));
    assert!(needs_js_export_wrapper_with_checks(&cx, &f64_in_sig, true));
    assert!(!needs_js_export_wrapper_with_checks(
        &cx,
        &f64_in_sig,
        false
    ));
    assert!(!needs_js_export_wrapper_with_checks(
        &cx,
        &f32_out_only_sig,
        true
    ));
    assert!(!needs_js_export_wrapper_with_checks(
        &cx,
        &f32_out_only_sig,
        false
    ));

    let wrap = |boundary: &BoundaryCx<'_>, name: &str, inner: &str, sig: &Signature, checked| {
        build_js_export_wrapper_with_checks(boundary, name, inner, sig, None, checked)
            .unwrap_or_else(|| panic!("expected wrapper for {name}"))
    };

    let checked_f32_decl = wrap(&cx, "fn_f32_checked", "inner_id", &f32_in_sig, true);
    let checked_f64_decl = wrap(&cx, "fn_f64_checked", "inner_id", &f64_in_sig, true);
    let unchecked_f32_decl = wrap(&cx, "fn_f32_unchecked", "inner_id", &f32_in_sig, false);
    let checked_f32_src = jsast::stmt_to_string(&checked_f32_decl);
    let checked_f64_src = jsast::stmt_to_string(&checked_f64_decl);
    let unchecked_f32_src = jsast::stmt_to_string(&unchecked_f32_decl);
    assert!(checked_f32_src.contains("Math.fround"), "{checked_f32_src}");
    assert!(
        checked_f32_src.contains("expected number for f32"),
        "{checked_f32_src}"
    );
    assert!(
        !checked_f64_src.contains("Math.fround"),
        "f64 boundary must never emit Math.fround:\n{checked_f64_src}"
    );
    assert!(
        checked_f64_src.contains("expected number for f64"),
        "{checked_f64_src}"
    );
    assert!(
        unchecked_f32_src.contains("Math.fround") && !unchecked_f32_src.contains("TypeError"),
        "unchecked f32 must narrow via Math.fround without TypeError:\n{unchecked_f32_src}"
    );

    let slice_sig = mk_sig(vec![slice_f32], unit);
    let vec_sig = mk_sig(vec![vec_f32], unit);
    let slice_f32_checked = wrap(
        &cx,
        "fn_slice_f32_checked",
        "inner_capture",
        &slice_sig,
        true,
    );
    let slice_f32_unchecked = wrap(
        &cx,
        "fn_slice_f32_unchecked",
        "inner_capture",
        &slice_sig,
        false,
    );
    let vec_f32_checked = wrap(&cx, "fn_vec_f32_checked", "inner_capture", &vec_sig, true);
    let vec_f32_unchecked = wrap(
        &cx,
        "fn_vec_f32_unchecked",
        "inner_capture",
        &vec_sig,
        false,
    );
    let vec_f32_unchecked_src = jsast::stmt_to_string(&vec_f32_unchecked);
    assert!(
        vec_f32_unchecked_src.contains("new Float32Array(")
            && !vec_f32_unchecked_src.contains("Math.fround"),
        "unchecked native Vec<f32> should use direct Float32Array constructor:\n{vec_f32_unchecked_src}"
    );
    let raw_vec_f32_checked = wrap(
        &cx_raw,
        "fn_raw_vec_f32_checked",
        "inner_capture",
        &vec_sig,
        true,
    );
    let raw_vec_f32_unchecked = wrap(
        &cx_raw,
        "fn_raw_vec_f32_unchecked",
        "inner_capture",
        &vec_sig,
        false,
    );

    let program_src = jsast::program_to_string(&[
        checked_f32_decl,
        checked_f64_decl,
        unchecked_f32_decl,
        slice_f32_checked,
        slice_f32_unchecked,
        vec_f32_checked,
        vec_f32_unchecked,
        raw_vec_f32_checked,
        raw_vec_f32_unchecked,
    ]);

    let script = format!(
        r#"
        const __rt = {{
          _blocks: new Map(),
          _register(buf, size) {{
            const meta = {{ buf, size, fresh: true }};
            __rt._blocks.set(buf, meta);
            return {{ $b: buf, $o: 0 }};
          }},
        }};
        let lastSeen = null;
        function inner_id(x) {{ return x; }}
        function inner_capture(x) {{ lastSeen = x; }}
        {program_src}

        // 1. Checked & unchecked scalar f32 narrow to IEEE-754 binary32; f64 keeps full precision.
        for (const fn of [fn_f32_checked, fn_f32_unchecked]) {{
          assert.strictEqual(fn(1.00000001), 1);
          assert.strictEqual(fn(16777217), 16777216);
          assert.ok(Object.is(fn(-0), -0));
          assert.ok(Object.is(fn(0), 0));
          assert.ok(Number.isNaN(fn(NaN)));
          assert.strictEqual(fn(Infinity), Infinity);
          assert.strictEqual(fn(-Infinity), -Infinity);
          assert.strictEqual(fn(1e40), Infinity);
          assert.strictEqual(fn(-1e40), -Infinity);
          assert.ok(Object.is(fn(1e-50), 0));
          assert.ok(Object.is(fn(-1e-50), -0));
        }}
        assert.strictEqual(fn_f64_checked(1.00000001), 1.00000001);
        assert.strictEqual(fn_f64_checked(16777217), 16777217);
        assert.strictEqual(fn_f64_checked(1e40), 1e40);
        assert.ok(Object.is(fn_f64_checked(-0), -0));
        assert.throws(
          () => fn_f32_checked("1.5"),
          (err) => err instanceof TypeError && err.message.includes("expected number for f32")
        );
        assert.throws(
          () => fn_f64_checked(null),
          (err) => err instanceof TypeError && err.message.includes("expected number for f64")
        );

        // 2. &[f32]: plain number[] rounds elements; Float32Array stays zero-copy in both modes.
        const f32Typed = new Float32Array([1.5, -2.25]);
        for (const fn of [fn_slice_f32_checked, fn_slice_f32_unchecked]) {{
          fn([1.00000001, 16777217, -0]);
          assert.strictEqual(lastSeen.$l, 3);
          assert.strictEqual(lastSeen.$b[0], 1);
          assert.strictEqual(lastSeen.$b[1], 16777216);
          assert.ok(Object.is(lastSeen.$b[2], -0));

          fn(f32Typed);
          assert.strictEqual(lastSeen.$b, f32Typed, "Float32Array fast path must be zero-copy");
          assert.strictEqual(lastSeen.$o, 0);
          assert.strictEqual(lastSeen.$l, 2);
        }}
        assert.throws(
          () => fn_slice_f32_checked([1.0, "bad"]),
          (err) => err instanceof TypeError && err.message.includes("expected number for f32")
        );
        assert.throws(
          () => fn_slice_f32_checked({{}}),
          (err) => err instanceof TypeError && err.message.includes("expected array or Float32Array")
        );

        // 3. Vec<f32> (native Float32Array and non-native RawVec plain JS Array).
        for (const fn of [fn_vec_f32_checked, fn_vec_f32_unchecked]) {{
          fn([1.00000001, 16777217, -0]);
          assert.ok(lastSeen.buf instanceof Float32Array);
          assert.strictEqual(lastSeen.len, 3);
          assert.strictEqual(lastSeen.buf[0], 1);
          assert.strictEqual(lastSeen.buf[1], 16777216);
          assert.ok(Object.is(lastSeen.buf[2], -0));
        }}
        fn_vec_f32_unchecked(f32Typed);
        assert.ok(lastSeen.buf instanceof Float32Array);
        assert.notStrictEqual(lastSeen.buf, f32Typed);
        assert.deepStrictEqual(Array.from(lastSeen.buf), [1.5, -2.25]);
        assert.throws(
          () => fn_vec_f32_checked([1.0, "bad"]),
          (err) => err instanceof TypeError && err.message.includes("[1]: expected number for f32")
        );
        for (const fn of [fn_raw_vec_f32_checked, fn_raw_vec_f32_unchecked]) {{
          fn([1.00000001, 16777217, -0]);
          const buf = lastSeen.buf.inner.ptr.$b;
          assert.ok(Array.isArray(buf), "RawVec debug buffer must be plain JS Array");
          assert.strictEqual(buf[0], 1);
          assert.strictEqual(buf[1], 16777216);
          assert.ok(Object.is(buf[2], -0));
        }}
        "#
    );
    run_node_script(&script);
}

#[test]
fn f32_aggregates_props_and_callbacks_apply_fround_in_node() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let i32_ty = tt.int(true, 32);
    let f32_ty = tt.float_ty(32);
    let f64_ty = tt.float_ty(64);
    let arr_f32 = tt.array_ty(f32_ty, 2);
    let tup_f32_f64 = tt.tuple(vec![f32_ty, f64_ty]);
    let opt_f32 = tt.option(
        f32_ty,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let res_f32_i32 = tt.result(f32_ty, i32_ty);
    let sample_struct = tt.plain_struct("Sample", &[("ratio", f32_ty), ("exact", f64_ty)]);

    let heap_native = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap_native,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let wrap_one = |name: &str, arg_ty: TypeId, checked: bool| {
        let sig = Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![arg_ty],
            result: unit,
        };
        build_js_export_wrapper_with_checks(&cx, name, "inner_capture", &sig, None, checked)
            .unwrap_or_else(|| panic!("expected wrapper for {name}"))
    };

    // `BodySemantic::JsMarshalFromJs` backs React `export_decode_prop(_named)` and `JsCallback`
    // return/argument marshaling in both checked and unchecked modes.
    let fromjs_f32_checked = jsast::function(
        "fromjs_f32_checked",
        vec!["$p0".to_owned()],
        lower_marshal_from_js_body_with_checks(&cx, "$p0", f32_ty, true),
    );
    let fromjs_f32_unchecked = jsast::function(
        "fromjs_f32_unchecked",
        vec!["$p0".to_owned()],
        lower_marshal_from_js_body_with_checks(&cx, "$p0", f32_ty, false),
    );
    let fromjs_f64_checked = jsast::function(
        "fromjs_f64_checked",
        vec!["$p0".to_owned()],
        lower_marshal_from_js_body_with_checks(&cx, "$p0", f64_ty, true),
    );
    let fromjs_f64_unchecked = jsast::function(
        "fromjs_f64_unchecked",
        vec!["$p0".to_owned()],
        lower_marshal_from_js_body_with_checks(&cx, "$p0", f64_ty, false),
    );
    let fromjs_f32_unchecked_src = jsast::stmt_to_string(&fromjs_f32_unchecked);
    let fromjs_f64_checked_src = jsast::stmt_to_string(&fromjs_f64_checked);
    let fromjs_f64_unchecked_src = jsast::stmt_to_string(&fromjs_f64_unchecked);
    assert!(
        fromjs_f32_unchecked_src.contains("return Math.fround($p0);"),
        "{fromjs_f32_unchecked_src}"
    );
    assert!(
        !fromjs_f64_checked_src.contains("Math.fround"),
        "{fromjs_f64_checked_src}"
    );
    assert!(
        fromjs_f64_unchecked_src.contains("return $p0;")
            && !fromjs_f64_unchecked_src.contains("Math.fround"),
        "{fromjs_f64_unchecked_src}"
    );

    let program_src = jsast::program_to_string(&[
        wrap_one("fn_arr_f32_checked", arr_f32, true),
        wrap_one("fn_arr_f32_unchecked", arr_f32, false),
        wrap_one("fn_struct_checked", sample_struct, true),
        wrap_one("fn_struct_unchecked", sample_struct, false),
        wrap_one("fn_tup_checked", tup_f32_f64, true),
        wrap_one("fn_tup_unchecked", tup_f32_f64, false),
        wrap_one("fn_opt_checked", opt_f32, true),
        wrap_one("fn_opt_unchecked", opt_f32, false),
        wrap_one("fn_res_checked", res_f32_i32, true),
        wrap_one("fn_res_unchecked", res_f32_i32, false),
        fromjs_f32_checked,
        fromjs_f32_unchecked,
        fromjs_f64_checked,
        fromjs_f64_unchecked,
    ]);

    let script = format!(
        r#"
        let lastSeen = null;
        function inner_capture(x) {{ lastSeen = x; }}
        {program_src}

        // 1. [f32; 2], struct, tuple, Option<f32>, Result<f32, i32> inputs (checked & unchecked).
        for (const fn of [fn_arr_f32_checked, fn_arr_f32_unchecked]) {{
          fn([1.00000001, 16777217]);
          assert.deepStrictEqual(lastSeen, [1, 16777216]);
        }}
        for (const fn of [fn_struct_checked, fn_struct_unchecked]) {{
          fn({{ ratio: 1.00000001, exact: 1.00000001 }});
          assert.strictEqual(lastSeen.ratio, 1);
          assert.strictEqual(lastSeen.exact, 1.00000001);
        }}
        assert.throws(
          () => fn_struct_checked({{ ratio: "nope", exact: 1.0 }}),
          (err) => err instanceof TypeError && err.message.includes("ratio: expected number for f32")
        );
        for (const fn of [fn_tup_checked, fn_tup_unchecked]) {{
          fn([1.00000001, 1.00000001]);
          assert.deepStrictEqual(lastSeen, [1, 1.00000001]);
        }}
        for (const fn of [fn_opt_checked, fn_opt_unchecked]) {{
          fn(1.00000001);
          assert.deepStrictEqual(lastSeen, {{ TAG: "Some", _0: 1 }});
          fn(null);
          assert.deepStrictEqual(lastSeen, {{ TAG: "None" }});
          fn(undefined);
          assert.deepStrictEqual(lastSeen, {{ TAG: "None" }});
        }}
        for (const fn of [fn_res_checked, fn_res_unchecked]) {{
          fn({{ TAG: "Ok", _0: 1.00000001 }});
          assert.deepStrictEqual(lastSeen, {{ TAG: "Ok", _0: 1 }});
          fn({{ TAG: "Err", _0: 7 }});
          assert.deepStrictEqual(lastSeen, {{ TAG: "Err", _0: 7 }});
        }}

        // 2. React export_decode_prop / JsCallback return decoding via marshal_from_js.
        const jsCallback = () => 1.00000001;
        for (const fn of [fromjs_f32_checked, fromjs_f32_unchecked]) {{
          assert.strictEqual(fn(jsCallback()), 1);
          assert.strictEqual(fn(16777217), 16777216);
          assert.ok(Object.is(fn(-0), -0));
          assert.ok(Number.isNaN(fn(NaN)));
          assert.strictEqual(fn(1e40), Infinity);
        }}
        for (const fn of [fromjs_f64_checked, fromjs_f64_unchecked]) {{
          assert.strictEqual(fn(jsCallback()), 1.00000001);
          assert.strictEqual(fn(16777217), 16777217);
        }}
        assert.throws(
          () => fromjs_f32_checked("bad"),
          (err) => err instanceof TypeError && err.message.includes("expected number for f32")
        );
        "#
    );
    run_node_script(&script);
}

#[test]
fn fixed_size_f32_and_f64_arrays_normalize_to_plain_js_arrays_in_node() {
    let mut tt = TestTypes::new();
    let f32_ty = tt.float_ty(32);
    let f64_ty = tt.float_ty(64);
    let arr_f32_4 = tt.array_ty(f32_ty, 4);
    let arr_f64_8 = tt.array_ty(f64_ty, 8);
    let arr_f64_2 = tt.array_ty(f64_ty, 2);
    let ref_thin_f32_4 = tt.shared_ref(arr_f32_4, PointerForm::Thin);
    let ref_slot_f32_4 = tt.shared_ref(arr_f32_4, PointerForm::Slot);
    let ref_thin_f64_8 = tt.shared_ref(arr_f64_8, PointerForm::Thin);
    let ref_thin_f64_2 = tt.shared_ref(arr_f64_2, PointerForm::Thin);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    for arr_ty in [arr_f32_4, arr_f64_8, arr_f64_2] {
        assert!(needs_rust_to_js(&cx, arr_ty));
        let out_sig = mk_sig(Vec::new(), arr_ty);
        assert!(needs_js_export_wrapper_with_checks(&cx, &out_sig, false));
        assert!(needs_js_export_wrapper_with_checks(&cx, &out_sig, true));
    }
    assert!(needs_js_to_rust(&cx, arr_f32_4));
    assert!(!needs_js_to_rust(&cx, arr_f64_8));
    assert!(!needs_js_to_rust(&cx, arr_f64_2));

    let wrap = |name: &str, inner: &str, sig: &Signature, checked: bool| {
        build_js_export_wrapper_with_checks(&cx, name, inner, sig, None, checked)
            .unwrap_or_else(|| panic!("expected wrapper for {name}"))
    };

    let diag_sig = mk_sig(vec![f32_ty], arr_f32_4);
    let first4_sig = mk_sig(vec![arr_f32_4], f32_ty);
    let diag_unchecked = wrap("diagonal_unchecked", "inner_diagonal", &diag_sig, false);
    let diag_src = jsast::stmt_to_string(&diag_unchecked);
    assert!(
        diag_src.contains("Array.from(") && !diag_src.contains(".slice("),
        "expected Array.from normalization for [f32; 4]:\n{diag_src}"
    );

    let stmts = vec![
        wrap("diagonal_checked", "inner_diagonal", &diag_sig, true),
        diag_unchecked,
        wrap("first4_checked", "inner_first4", &first4_sig, true),
        wrap("first4_unchecked", "inner_first4", &first4_sig, false),
        wrap(
            "f64_8_checked",
            "inner_id",
            &mk_sig(vec![arr_f64_8], arr_f64_8),
            true,
        ),
        wrap(
            "f64_8_out_unchecked",
            "inner_ret_f64_8",
            &mk_sig(vec![], arr_f64_8),
            false,
        ),
        wrap(
            "f64_2_checked",
            "inner_id",
            &mk_sig(vec![arr_f64_2], arr_f64_2),
            true,
        ),
        wrap(
            "f64_2_out_unchecked",
            "inner_ret_f64_2",
            &mk_sig(vec![], arr_f64_2),
            false,
        ),
        jsast::function(
            "async_out_f32_4",
            vec!["$p0".to_owned()],
            lower_export_out_body(&cx, "$p0", arr_f32_4),
        ),
        jsast::function(
            "tojs_thin_f32_4",
            vec!["$p0".to_owned()],
            lower_marshal_to_js_body(&cx, "$p0", ref_thin_f32_4),
        ),
        jsast::function(
            "tojs_slot_f32_4",
            vec!["$p0".to_owned()],
            lower_marshal_to_js_body(&cx, "$p0", ref_slot_f32_4),
        ),
        jsast::function(
            "tojson_f32_4",
            vec!["$p0".to_owned()],
            lower_marshal_to_json_body(&cx, "$p0", ref_thin_f32_4),
        ),
        jsast::function(
            "fromjson_f32_4",
            vec!["$p0".to_owned()],
            lower_marshal_from_json_body(&cx, "$p0", arr_f32_4),
        ),
        jsast::function(
            "tojson_f64_8",
            vec!["$p0".to_owned()],
            lower_marshal_to_json_body(&cx, "$p0", ref_thin_f64_8),
        ),
        jsast::function(
            "tojson_f64_2",
            vec!["$p0".to_owned()],
            lower_marshal_to_json_body(&cx, "$p0", ref_thin_f64_2),
        ),
    ];
    let program_src = jsast::program_to_string(&stmts);

    let script = format!(
        r#"
        const __rt = {{
          read_array(p, n) {{
            const held = p.$b[p.$o];
            if ((Array.isArray(held) || ArrayBuffer.isView(held)) && held.length === n) return held;
            return Array.prototype.slice.call(p.$b, p.$o, p.$o + n);
          }},
        }};
        let lastDiagBuf = null;
        let lastFirst4Arg = null;
        const backedF64_8 = new Float64Array([1.00000001, 16777217, -0, 3.5, -4.25, 0, Infinity, -Infinity]);
        const backedF64_2_plain = [1.00000001, 16777217];

        function inner_diagonal(v) {{
          lastDiagBuf = new Float32Array(4).fill(v);
          return lastDiagBuf;
        }}
        function inner_first4(values) {{
          lastFirst4Arg = values;
          return values[0];
        }}
        function inner_id(x) {{ return x; }}
        function inner_ret_f64_8() {{ return backedF64_8; }}
        function inner_ret_f64_2() {{ return backedF64_2_plain; }}

        {program_src}

        for (const [diag, first4] of [
          [diagonal_checked, first4_checked],
          [diagonal_unchecked, first4_unchecked],
        ]) {{
          const values = diag(2);
          assert.strictEqual(Array.isArray(values), true);
          assert.strictEqual(values instanceof Float32Array, false);
          assert.deepStrictEqual(values, [2, 2, 2, 2]);
          assert.deepStrictEqual(values.map((n) => n.toFixed(2)), ["2.00", "2.00", "2.00", "2.00"]);
          assert.strictEqual(JSON.stringify(values), "[2,2,2,2]");
          assert.strictEqual(first4(values), 2);
          assert.strictEqual(values.push(5), 5);
          values[0] = 99;
          assert.strictEqual(lastDiagBuf[0], 2, "mutating returned JS array must not mutate Float32Array");

          assert.strictEqual(first4([1.00000001, 16777217, -0, 2]), 1);
          assert.strictEqual(Array.isArray(lastFirst4Arg), true);
          assert.strictEqual(lastFirst4Arg[0], 1);
          assert.strictEqual(lastFirst4Arg[1], 16777216);
          assert.ok(Object.is(lastFirst4Arg[2], -0));
        }}

        assert.throws(
          () => first4_checked(new Float32Array([1, 2, 3, 4])),
          (e) => e instanceof TypeError && e.message.includes("expected 4-element array")
        );
        assert.throws(
          () => first4_checked([1, 2, 3]),
          (e) => e instanceof TypeError && e.message.includes("expected 4-element array")
        );
        assert.throws(
          () => first4_checked([1, "bad", 3, 4]),
          (e) => e instanceof TypeError && e.message.includes("[1]: expected number for f32")
        );

        const rawF32 = new Float32Array([1.5, -2.25, 3, 4]);
        for (const out of [
          async_out_f32_4(rawF32),
          tojs_thin_f32_4(rawF32),
          tojs_slot_f32_4({{ $b: [rawF32], $o: 0 }}),
          tojson_f32_4(rawF32),
        ]) {{
          assert.strictEqual(Array.isArray(out), true);
          assert.deepStrictEqual(out, [1.5, -2.25, 3, 4]);
          assert.strictEqual(JSON.stringify(out), "[1.5,-2.25,3,4]");
          out[0] = 77;
          assert.strictEqual(rawF32[0], 1.5);
        }}
        const decodedF32 = fromjson_f32_4([1.00000001, 16777217, -0, 2]);
        assert.strictEqual(Array.isArray(decodedF32), true);
        assert.deepStrictEqual(decodedF32, [1, 16777216, -0, 2]);
        assert.ok(Object.is(decodedF32[2], -0));

        const f64Out8 = f64_8_out_unchecked();
        assert.strictEqual(Array.isArray(f64Out8), true);
        assert.strictEqual(f64Out8 instanceof Float64Array, false);
        assert.strictEqual(f64Out8[0], 1.00000001);
        assert.strictEqual(f64Out8[1], 16777217);
        assert.ok(Object.is(f64Out8[2], -0));
        f64Out8[0] = 0;
        assert.strictEqual(backedF64_8[0], 1.00000001);
        const f64Checked8 = f64_8_checked([1.00000001, 16777217, -0, 3, 4, 5, 6, 7]);
        assert.strictEqual(Array.isArray(f64Checked8), true);
        assert.strictEqual(f64Checked8[0], 1.00000001);
        assert.strictEqual(f64Checked8[1], 16777217);
        assert.strictEqual(JSON.stringify(tojson_f64_8(new Float64Array([1, 2, 3, 4, 5, 6, 7, 8]))), "[1,2,3,4,5,6,7,8]");

        const f64Out2 = f64_2_out_unchecked();
        assert.strictEqual(Array.isArray(f64Out2), true);
        assert.notStrictEqual(f64Out2, backedF64_2_plain, "plain JS Array output must be detached");
        assert.deepStrictEqual(f64Out2, [1.00000001, 16777217]);
        f64Out2[0] = 0;
        assert.strictEqual(backedF64_2_plain[0], 1.00000001);
        assert.deepStrictEqual(f64_2_checked([1.00000001, 16777217]), [1.00000001, 16777217]);
        assert.strictEqual(JSON.stringify(tojson_f64_2(new Float64Array([1.5, 2.5]))), "[1.5,2.5]");
        assert.strictEqual(JSON.stringify(tojson_f64_2([1.5, 2.5])), "[1.5,2.5]");
        "#
    );
    run_node_script(&script);
}

#[test]
fn fixed_size_int_bool_and_char_arrays_normalize_to_plain_js_arrays_in_node() {
    let mut tt = TestTypes::new();
    let bool_ty = tt.bool_ty();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let i64_ty = tt.int(true, 64);
    let u64_ty = tt.int(false, 64);
    let char_ty = tt.char_ty();

    let arr_i32_4 = tt.array_ty(i32_ty, 4);
    let arr_u8_4 = tt.array_ty(u8_ty, 4);
    let arr_bool_4 = tt.array_ty(bool_ty, 4);
    let arr_i64_2 = tt.array_ty(i64_ty, 2);
    let arr_u64_2 = tt.array_ty(u64_ty, 2);
    let arr_char_2 = tt.array_ty(char_ty, 2);

    let ref_thin_i32_4 = tt.shared_ref(arr_i32_4, PointerForm::Thin);
    let ref_thin_u8_4 = tt.shared_ref(arr_u8_4, PointerForm::Thin);
    let ref_thin_i64_2 = tt.shared_ref(arr_i64_2, PointerForm::Thin);
    let ref_thin_char_2 = tt.shared_ref(arr_char_2, PointerForm::Thin);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    for arr_ty in [
        arr_i32_4, arr_u8_4, arr_bool_4, arr_i64_2, arr_u64_2, arr_char_2,
    ] {
        assert!(needs_rust_to_js(&cx, arr_ty));
    }
    assert!(needs_js_to_rust(&cx, arr_char_2));
    for arr_ty in [arr_i32_4, arr_u8_4, arr_bool_4, arr_i64_2, arr_u64_2] {
        assert!(!needs_js_to_rust(&cx, arr_ty));
    }

    let wrap = |name: &str, inner: &str, sig: &Signature, checked: bool| {
        build_js_export_wrapper_with_checks(&cx, name, inner, sig, None, checked)
            .unwrap_or_else(|| panic!("expected wrapper for {name}"))
    };

    let stmts = vec![
        wrap(
            "i32_4_checked",
            "inner_i32_4",
            &mk_sig(vec![arr_i32_4], arr_i32_4),
            true,
        ),
        wrap(
            "i32_4_out_unchecked",
            "inner_ret_i32_4",
            &mk_sig(vec![], arr_i32_4),
            false,
        ),
        wrap(
            "u8_4_checked",
            "inner_u8_4",
            &mk_sig(vec![arr_u8_4], arr_u8_4),
            true,
        ),
        wrap(
            "u8_4_out_unchecked",
            "inner_ret_u8_4",
            &mk_sig(vec![], arr_u8_4),
            false,
        ),
        wrap(
            "bool_4_checked",
            "inner_id",
            &mk_sig(vec![arr_bool_4], arr_bool_4),
            true,
        ),
        wrap(
            "bool_4_out_unchecked",
            "inner_id",
            &mk_sig(vec![arr_bool_4], arr_bool_4),
            false,
        ),
        wrap(
            "i64_2_checked",
            "inner_i64_2",
            &mk_sig(vec![arr_i64_2], arr_i64_2),
            true,
        ),
        wrap(
            "i64_2_out_unchecked",
            "inner_ret_i64_2",
            &mk_sig(vec![], arr_i64_2),
            false,
        ),
        wrap(
            "u64_2_checked",
            "inner_u64_2",
            &mk_sig(vec![arr_u64_2], arr_u64_2),
            true,
        ),
        wrap(
            "char_2_checked",
            "inner_char_2",
            &mk_sig(vec![arr_char_2], arr_char_2),
            true,
        ),
        wrap(
            "char_2_unchecked",
            "inner_char_2",
            &mk_sig(vec![arr_char_2], arr_char_2),
            false,
        ),
        jsast::function(
            "tojson_i32_4",
            vec!["$p0".to_owned()],
            lower_marshal_to_json_body(&cx, "$p0", ref_thin_i32_4),
        ),
        jsast::function(
            "tojson_u8_4",
            vec!["$p0".to_owned()],
            lower_marshal_to_json_body(&cx, "$p0", ref_thin_u8_4),
        ),
        jsast::function(
            "tojson_i64_2",
            vec!["$p0".to_owned()],
            lower_marshal_to_json_body(&cx, "$p0", ref_thin_i64_2),
        ),
        jsast::function(
            "fromjson_i64_2",
            vec!["$p0".to_owned()],
            lower_marshal_from_json_body(&cx, "$p0", arr_i64_2),
        ),
        jsast::function(
            "tojson_char_2",
            vec!["$p0".to_owned()],
            lower_marshal_to_json_body(&cx, "$p0", ref_thin_char_2),
        ),
        jsast::function(
            "fromjson_char_2",
            vec!["$p0".to_owned()],
            lower_marshal_from_json_body(&cx, "$p0", arr_char_2),
        ),
    ];
    let program_src = jsast::program_to_string(&stmts);

    let script = format!(
        r#"
        const backedI32_4 = new Int32Array([-2147483648, -1, 0, 2147483647]);
        const backedU8_4 = new Uint8Array([0, 1, 128, 255]);
        const backedI64_2 = new BigInt64Array([-9007199254740991n, 42n]);

        function inner_id(x) {{ return x; }}
        function inner_i32_4(x) {{ return new Int32Array(x); }}
        function inner_ret_i32_4() {{ return backedI32_4; }}
        function inner_u8_4(x) {{ return new Uint8Array(x); }}
        function inner_ret_u8_4() {{ return backedU8_4; }}
        function inner_i64_2(x) {{ return new BigInt64Array(x); }}
        function inner_ret_i64_2() {{ return backedI64_2; }}
        function inner_u64_2(x) {{ return new BigUint64Array(x); }}
        function inner_char_2(x) {{ return new Uint32Array(x); }}

        {program_src}

        for (const out of [
          i32_4_out_unchecked(),
          i32_4_checked([-2147483648, -1, 0, 2147483647]),
          tojson_i32_4(backedI32_4),
        ]) {{
          assert.strictEqual(Array.isArray(out), true);
          assert.strictEqual(out instanceof Int32Array, false);
          assert.deepStrictEqual(out, [-2147483648, -1, 0, 2147483647]);
          assert.strictEqual(JSON.stringify(out), "[-2147483648,-1,0,2147483647]");
          out[0] = 0;
          assert.strictEqual(backedI32_4[0], -2147483648);
        }}

        for (const out of [
          u8_4_out_unchecked(),
          u8_4_checked([0, 1, 128, 255]),
          tojson_u8_4(backedU8_4),
        ]) {{
          assert.strictEqual(Array.isArray(out), true);
          assert.strictEqual(out instanceof Uint8Array, false);
          assert.deepStrictEqual(out, [0, 1, 128, 255]);
          assert.strictEqual(JSON.stringify(out), "[0,1,128,255]");
          out[0] = 99;
          assert.strictEqual(backedU8_4[0], 0);
        }}
        assert.throws(() => u8_4_checked([0, 1, 2, 256]), TypeError);

        const boolSrc = [true, false, true, false];
        for (const out of [bool_4_checked(boolSrc), bool_4_out_unchecked(boolSrc)]) {{
          assert.strictEqual(Array.isArray(out), true);
          assert.notStrictEqual(out, boolSrc);
          assert.deepStrictEqual(out, [true, false, true, false]);
        }}

        for (const out of [i64_2_out_unchecked(), i64_2_checked([-9007199254740991n, 42n])]) {{
          assert.strictEqual(Array.isArray(out), true);
          assert.deepStrictEqual(out, [-9007199254740991n, 42n]);
        }}
        const u64Out = u64_2_checked([0n, 18446744073709551615n]);
        assert.strictEqual(Array.isArray(u64Out), true);
        assert.deepStrictEqual(u64Out, [0n, 18446744073709551615n]);
        const i64JsonOut = tojson_i64_2(backedI64_2);
        assert.strictEqual(Array.isArray(i64JsonOut), true);
        assert.deepStrictEqual(i64JsonOut, [-9007199254740991, 42]);
        assert.deepStrictEqual(fromjson_i64_2([-5, 42n]), [-5n, 42n]);

        for (const fn of [char_2_checked, char_2_unchecked]) {{
          const out = fn(["A", "\u{{1f680}}"]);
          assert.strictEqual(Array.isArray(out), true);
          assert.deepStrictEqual(out, ["A", "\u{{1f680}}"]);
        }}
        const charJsonOut = tojson_char_2(new Uint32Array([65, 0x1f680]));
        assert.strictEqual(Array.isArray(charJsonOut), true);
        assert.deepStrictEqual(charJsonOut, ["A", "\u{{1f680}}"]);
        assert.deepStrictEqual(fromjson_char_2(["A", "\u{{1f680}}"]), [65, 0x1f680]);
        "#
    );
    run_node_script(&script);
}

#[test]
fn nested_and_composite_fixed_arrays_normalize_in_checked_unchecked_and_json_modes_in_node() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let u8_ty = tt.int(false, 8);
    let i32_ty = tt.int(true, 32);
    let usize_ty = tt.int(false, 32);
    let f32_ty = tt.float_ty(32);
    let string_ty = tt.string(u8_ty, usize_ty, unit);

    let arr_str_2 = tt.array_ty(string_ty, 2);
    let arr_f32_2 = tt.array_ty(f32_ty, 2);
    let mat_2x2 = tt.array_ty(arr_f32_2, 2);
    let arr_f32_4 = tt.array_ty(f32_ty, 4);
    let holder_ty = tt.plain_struct("Holder", &[("arr", arr_f32_4), ("tag", i32_ty)]);
    let opt_arr_f32_4 = tt.option(
        arr_f32_4,
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false }),
    );
    let vec_arr_f32_4 = tt.vec(arr_f32_4, usize_ty, unit);

    let ref_arr_str_2 = tt.shared_ref(arr_str_2, PointerForm::Thin);
    let ref_mat_2x2 = tt.shared_ref(mat_2x2, PointerForm::Thin);
    let ref_holder = tt.shared_ref(holder_ty, PointerForm::Thin);
    let ref_opt_arr = tt.shared_ref(opt_arr_f32_4, PointerForm::Thin);
    let ref_vec_arr = tt.shared_ref(vec_arr_f32_4, PointerForm::Thin);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::HostUtf16,
    };
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    for ty in [arr_str_2, mat_2x2, holder_ty, opt_arr_f32_4, vec_arr_f32_4] {
        assert!(needs_rust_to_js(&cx, ty));
        assert!(needs_js_to_rust(&cx, ty));
    }
    let out_export = ConvertMode::export_out();
    assert!(!classify(&cx, arr_f32_4, out_export)
        .1
        .is_worth_hoisting(&cx, out_export));
    assert!(classify(&cx, arr_str_2, out_export)
        .1
        .is_worth_hoisting(&cx, out_export));
    assert!(classify(&cx, mat_2x2, out_export)
        .1
        .is_worth_hoisting(&cx, out_export));

    let wrap = |name: &str, inner: &str, sig: &Signature, checked: bool| {
        build_js_export_wrapper_with_checks(&cx, name, inner, sig, None, checked)
            .unwrap_or_else(|| panic!("expected wrapper for {name}"))
    };
    let to_json_fn = |name: &str, ty: TypeId| {
        jsast::function(
            name,
            vec!["$p0".to_owned()],
            lower_marshal_to_json_body(&cx, "$p0", ty),
        )
    };
    let from_json_fn = |name: &str, ty: TypeId| {
        jsast::function(
            name,
            vec!["$p0".to_owned()],
            lower_marshal_from_json_body(&cx, "$p0", ty),
        )
    };

    let stmts = vec![
        wrap(
            "str_arr_checked",
            "inner_id",
            &mk_sig(vec![arr_str_2], arr_str_2),
            true,
        ),
        wrap(
            "str_arr_unchecked",
            "inner_id",
            &mk_sig(vec![arr_str_2], arr_str_2),
            false,
        ),
        wrap(
            "mat_checked",
            "inner_mat",
            &mk_sig(vec![mat_2x2], mat_2x2),
            true,
        ),
        wrap(
            "mat_unchecked",
            "inner_mat",
            &mk_sig(vec![mat_2x2], mat_2x2),
            false,
        ),
        wrap(
            "holder_checked",
            "inner_holder",
            &mk_sig(vec![holder_ty], holder_ty),
            true,
        ),
        wrap(
            "holder_unchecked",
            "inner_holder",
            &mk_sig(vec![holder_ty], holder_ty),
            false,
        ),
        wrap(
            "opt_arr_checked",
            "inner_opt_arr",
            &mk_sig(vec![opt_arr_f32_4], opt_arr_f32_4),
            true,
        ),
        wrap(
            "opt_arr_unchecked",
            "inner_opt_arr",
            &mk_sig(vec![opt_arr_f32_4], opt_arr_f32_4),
            false,
        ),
        wrap(
            "vec_arr_checked",
            "inner_vec_arr",
            &mk_sig(vec![vec_arr_f32_4], vec_arr_f32_4),
            true,
        ),
        wrap(
            "vec_arr_unchecked",
            "inner_vec_arr",
            &mk_sig(vec![vec_arr_f32_4], vec_arr_f32_4),
            false,
        ),
        to_json_fn("tojson_str_arr", ref_arr_str_2),
        from_json_fn("fromjson_str_arr", arr_str_2),
        to_json_fn("tojson_mat", ref_mat_2x2),
        from_json_fn("fromjson_mat", mat_2x2),
        to_json_fn("tojson_holder", ref_holder),
        from_json_fn("fromjson_holder", holder_ty),
        to_json_fn("tojson_opt_arr", ref_opt_arr),
        from_json_fn("fromjson_opt_arr", opt_arr_f32_4),
        to_json_fn("tojson_vec_arr", ref_vec_arr),
        from_json_fn("fromjson_vec_arr", vec_arr_f32_4),
    ];
    let program_src = jsast::program_to_string(&stmts);

    let script = format!(
        r#"
        const __rt = {{
          hstr_in(s) {{ return s; }},
        }};
        let lastInnerMat = null;
        let lastInnerHolder = null;
        let lastInnerVec = null;

        function inner_id(x) {{ return x; }}
        function inner_mat(m) {{
          lastInnerMat = [new Float32Array(m[0]), new Float32Array(m[1])];
          return lastInnerMat;
        }}
        function inner_holder(h) {{
          lastInnerHolder = {{ arr: new Float32Array(h.arr), tag: h.tag }};
          return lastInnerHolder;
        }}
        function inner_opt_arr(o) {{
          if (o.TAG === "None") return o;
          return {{ TAG: "Some", _0: new Float32Array(o._0) }};
        }}
        function inner_vec_arr(v) {{
          const buf = Array.from({{ length: v.len }}, (_, i) => new Float32Array(v.buf[i]));
          lastInnerVec = {{ buf, len: v.len }};
          return lastInnerVec;
        }}

        {program_src}

        for (const fn of [str_arr_checked, str_arr_unchecked]) {{
          const out = fn(["hello", "world"]);
          assert.strictEqual(Array.isArray(out), true);
          assert.deepStrictEqual(out, ["hello", "world"]);
        }}
        assert.throws(
          () => str_arr_checked(["ok", 42]),
          (e) => e instanceof TypeError && e.message.includes("[1]: expected string")
        );
        assert.deepStrictEqual(tojson_str_arr(fromjson_str_arr(["alpha", "beta"])), ["alpha", "beta"]);

        for (const fn of [mat_checked, mat_unchecked]) {{
          const out = fn([[1.00000001, 2], [16777217, -0]]);
          assert.strictEqual(Array.isArray(out) && Array.isArray(out[0]) && Array.isArray(out[1]), true);
          assert.strictEqual(out[0] instanceof Float32Array, false);
          assert.deepStrictEqual(out, [[1, 2], [16777216, -0]]);
          assert.ok(Object.is(out[1][1], -0));
          assert.strictEqual(JSON.stringify(out), "[[1,2],[16777216,0]]");
          out[0][0] = 99;
          assert.strictEqual(lastInnerMat[0][0], 1);
        }}
        assert.throws(
          () => mat_checked([[1, 2], ["bad", 4]]),
          (e) => e instanceof TypeError && e.message.includes("[1]: [0]: expected number for f32")
        );
        const matRust = fromjson_mat([[1.00000001, 2], [3, 4]]);
        const matJson = tojson_mat([new Float32Array(matRust[0]), new Float32Array(matRust[1])]);
        assert.strictEqual(Array.isArray(matJson) && Array.isArray(matJson[0]), true);
        assert.strictEqual(JSON.stringify(matJson), "[[1,2],[3,4]]");

        for (const fn of [holder_checked, holder_unchecked]) {{
          const out = fn({{ arr: [1.00000001, 16777217, 3, 4], tag: 7 }});
          assert.strictEqual(Array.isArray(out.arr), true);
          assert.strictEqual(out.arr instanceof Float32Array, false);
          assert.deepStrictEqual(out, {{ arr: [1, 16777216, 3, 4], tag: 7 }});
          assert.strictEqual(JSON.stringify(out), '{{"arr":[1,16777216,3,4],"tag":7}}');
          out.arr[0] = 99;
          assert.strictEqual(lastInnerHolder.arr[0], 1);
        }}
        assert.throws(
          () => holder_checked({{ arr: [1, 2, "x", 4], tag: 7 }}),
          (e) => e instanceof TypeError && e.message.includes("arr: [2]: expected number for f32")
        );
        const holderRust = fromjson_holder({{ arr: [1.00000001, 2, 3, 4], tag: 9 }});
        const holderJson = tojson_holder({{ arr: new Float32Array(holderRust.arr), tag: holderRust.tag }});
        assert.strictEqual(Array.isArray(holderJson.arr), true);
        assert.strictEqual(JSON.stringify(holderJson), '{{"arr":[1,2,3,4],"tag":9}}');

        for (const fn of [opt_arr_checked, opt_arr_unchecked]) {{
          assert.strictEqual(fn(undefined), undefined);
          assert.strictEqual(fn(null), undefined);
          const out = fn([1.00000001, 2, 3, 4]);
          assert.strictEqual(Array.isArray(out), true);
          assert.deepStrictEqual(out, [1, 2, 3, 4]);
        }}
        assert.strictEqual(tojson_opt_arr({{ TAG: "None" }}), null);
        const optSomeJson = tojson_opt_arr({{ TAG: "Some", _0: new Float32Array([5, 6, 7, 8]) }});
        assert.strictEqual(Array.isArray(optSomeJson), true);
        assert.strictEqual(JSON.stringify(optSomeJson), "[5,6,7,8]");
        assert.deepStrictEqual(fromjson_opt_arr(null), {{ TAG: "None" }});
        assert.deepStrictEqual(fromjson_opt_arr([1.00000001, 2, 3, 4]), {{ TAG: "Some", _0: [1, 2, 3, 4] }});

        for (const fn of [vec_arr_checked, vec_arr_unchecked]) {{
          const out = fn([[1.00000001, 2, 3, 4], [16777217, 6, 7, 8]]);
          assert.strictEqual(Array.isArray(out) && Array.isArray(out[0]) && Array.isArray(out[1]), true);
          assert.deepStrictEqual(out, [[1, 2, 3, 4], [16777216, 6, 7, 8]]);
          assert.strictEqual(JSON.stringify(out), "[[1,2,3,4],[16777216,6,7,8]]");
          out[0][0] = 99;
          assert.strictEqual(lastInnerVec.buf[0][0], 1);
        }}
        const vecRust = fromjson_vec_arr([[1.00000001, 2, 3, 4]]);
        const vecJson = tojson_vec_arr({{ buf: [new Float32Array(vecRust.buf[0])], len: 1 }});
        assert.strictEqual(Array.isArray(vecJson[0]), true);
        assert.strictEqual(JSON.stringify(vecJson), "[[1,2,3,4]]");
        "#
    );
    run_node_script(&script);
}

#[test]
fn zst_fixed_arrays_in_json_codec_emit_arrays_and_validate_in_node() {
    let mut tt = TestTypes::new();
    let unit = tt.unit();
    let i32_ty = tt.int(true, 32);
    let f32_ty = tt.float_ty(32);

    let mut mk_zst_array = |element: TypeId, length: u64| {
        let id = tt.id();
        tt.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Array { element, length },
            layout: LayoutFacts::zst(),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        });
        id
    };
    let arr_unit_3 = mk_zst_array(unit, 3);
    let arr_f32_0 = mk_zst_array(f32_ty, 0);
    let zst_holder_ty = tt.plain_struct(
        "ZstHolder",
        &[("units", arr_unit_3), ("empty", arr_f32_0), ("n", i32_ty)],
    );
    let ref_unit_3 = tt.shared_ref(arr_unit_3, PointerForm::Thin);
    let ref_f32_0 = tt.shared_ref(arr_f32_0, PointerForm::Thin);
    let ref_zst_holder = tt.shared_ref(zst_holder_ty, PointerForm::Thin);

    let heap = HeapPlan::test_unregistered();
    let cx = BoundaryCx {
        table: &tt.interns.types,
        interns: &tt.interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::HostUtf16,
    };

    let stmts = vec![
        jsast::function(
            "tojson_unit_3",
            vec!["$p0".to_owned()],
            lower_marshal_to_json_body(&cx, "$p0", ref_unit_3),
        ),
        jsast::function(
            "fromjson_unit_3",
            vec!["$p0".to_owned()],
            lower_marshal_from_json_body(&cx, "$p0", arr_unit_3),
        ),
        jsast::function(
            "tojson_f32_0",
            vec!["$p0".to_owned()],
            lower_marshal_to_json_body(&cx, "$p0", ref_f32_0),
        ),
        jsast::function(
            "fromjson_f32_0",
            vec!["$p0".to_owned()],
            lower_marshal_from_json_body(&cx, "$p0", arr_f32_0),
        ),
        jsast::function(
            "tojson_zst_holder",
            vec!["$p0".to_owned()],
            lower_marshal_to_json_body(&cx, "$p0", ref_zst_holder),
        ),
        jsast::function(
            "fromjson_zst_holder",
            vec!["$p0".to_owned()],
            lower_marshal_from_json_body(&cx, "$p0", zst_holder_ty),
        ),
    ];
    let program_src = jsast::program_to_string(&stmts);

    let script = format!(
        r#"
        {program_src}

        assert.deepStrictEqual(tojson_unit_3(undefined), [null, null, null]);
        assert.deepStrictEqual(fromjson_unit_3([null, undefined, null]), [undefined, undefined, undefined]);
        assert.throws(
          () => fromjson_unit_3([null, 1, null]),
          (e) => e instanceof TypeError && e.message.includes("[1]: expected null or undefined")
        );

        assert.deepStrictEqual(tojson_f32_0(undefined), []);
        assert.deepStrictEqual(fromjson_f32_0([]), []);
        assert.throws(
          () => fromjson_f32_0([1]),
          (e) => e instanceof TypeError && e.message.includes("expected 0-element array")
        );

        assert.deepStrictEqual(
          tojson_zst_holder({{ units: undefined, empty: undefined, n: 5 }}),
          {{ units: [null, null, null], empty: [], n: 5 }}
        );
        assert.deepStrictEqual(
          fromjson_zst_holder({{ units: [null, null, null], empty: [], n: 5 }}),
          {{ units: [undefined, undefined, undefined], empty: [], n: 5 }}
        );
        "#
    );
    run_node_script(&script);
}

#[test]
fn export_boundary_respects_per_type_vec_disqualification() {
    use std::collections::BTreeSet;
    use std::num::NonZeroU64;

    use mires_object::index_vec::IndexVec;
    use mires_object::jir::types::{AdtKind, HeapAllocator, IntWidth, StructCandidate, StructMeta};

    let mut interns = Interns::default();
    let nz1 = NonZeroU64::new(1).expect("nz1");
    let nz4 = NonZeroU64::new(4).expect("nz4");
    let u8_ty = TypeId(0);
    let i32_ty = TypeId(1);
    let vec_u8 = TypeId(2);
    let vec_i32 = TypeId(3);
    let s_vec = interns.intern_str("Vec");

    interns.intern_type(TypeDescriptor {
        id: u8_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, nz1),
        js: JsFacts::plain(u8_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: i32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(i32_ty),
    });
    for (id, elem) in [(vec_u8, u8_ty), (vec_i32, i32_ty)] {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..Default::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js,
        });
    }

    let heap = HeapPlan::default()
        .with_native_vec(true)
        .with_vec_internally_accessed(BTreeSet::from([vec_u8]));
    let cx = BoundaryCx {
        table: &interns.types,
        interns: &interns,
        heap: &heap,
        str_repr: crate::lower::StrWireRepr::Bytes,
    };

    assert!(!cx.is_native_vec(vec_u8, true));
    assert!(cx.is_native_vec(vec_i32, true));
    assert!(!cx.is_native_vec(vec_i32, false));
    assert!(!cx.string_uses_native_vec(Some(vec_u8)));
    assert!(!cx.string_uses_native_vec(None));
    assert!(cx.string_uses_native_vec(Some(vec_i32)));
}
