//! Single authoritative whole-program representation decision for `alloc::vec::Vec<T, Global>`.
//!
//! Eliminates cross-pass plan drift between [`HeapPlan`] (`native_vec`, per-type disqualifications,
//! `Utf16StrPlan`, `packed_arr_vec_types`, `smi_arr_vec_types`, `bare_arr_vec_types`) and
//! [`SoaPlan`] by enforcing one strict precedence order in one place:
//!
//! 1. Non-`Vec<T, Global>`, `native_vec` disabled, missing extended facts, or per-type
//!    disqualified in `HeapPlan` -> [`VecTier::Baseline`] / [`VecRepr::Baseline`].
//! 2. Selected by [`SoaPlan`] -> [`VecTier::Soa`] / [`VecRepr::Soa`] (never bare-array, never
//!    flat `NativeVec`, even when `HeapPlan::bare_arr_vec_types` also contains `Vec<T, Global>`).
//! 3. Eligible flat universal `NativeVec` -> [`VecTier::Native`] / [`VecRepr::Native`].

use mires_jir_ssa::repr::TypedArrayKind;
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{TypeId, TypeTable};

use crate::analysis::heap::{global_vec_elem_ty, is_direct_global_vec_ty, HeapPlan};
use crate::analysis::utf16_str::is_u16_ty;
use crate::lower::js::ast_util::TypedArrayKindExt;
use crate::lower::js::value;
use crate::plan::soa_vec::{SoaLayout, SoaPlan};

/// Exhaustive backing storage representation for a flat (non-SoA) universal `NativeVec`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeVecStorage {
    /// Zero-sized element (`{ buf: undefined, len }`, capacity = `u32::MAX`).
    Zst,
    /// Lossless UTF-16 JS `string` backing (`Utf16StrPlan`: `{ buf: string, len }`, `buf.length === len`).
    Utf16Str,
    /// Numeric ES2018 TypedArray (`{ buf: new <TA>(cap), len }`; never needs drop or tracking).
    TypedArray(TypedArrayKind),
    /// Plain JavaScript `Array` (`{ buf, len }` or bare JS `Array` `arr` when `bare == true`).
    JsArray {
        /// Packed-array invariant (`buf.length === len`, grows via `.push`, shrinks via `.length`).
        packed: bool,
        /// Wrapper-erased bare JS `Array` (`arr` directly instead of `{ buf: arr, len }`; implies `packed`).
        bare: bool,
        /// Whether indirect slot pointees require `__rt.nv_box_track_*` registration.
        tracked: bool,
        /// Whether popped elements require clearing the vacated slot to `undefined` for GC.
        needs_drop: bool,
    },
}

impl NativeVecStorage {
    /// Whether this flat `NativeVec` erases its `{ buf, len }` wrapper to a bare JS `Array`.
    #[inline]
    #[must_use]
    pub const fn is_bare_array(self) -> bool {
        matches!(self, Self::JsArray { bare: true, .. })
    }
}

/// Container-tier decision for a `Vec<T, Global>` when `&Interns` is not needed.
///
/// Shares the exact precedence of [`VecRepr`] (`Baseline` -> `Soa` -> `Native`), making
/// conflicting states such as `Soa && bare` unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VecTier<'a> {
    /// Non-`Vec<T, Global>`, `native_vec` disabled, or per-type disqualified in [`HeapPlan`].
    Baseline,
    /// Structure-of-Arrays (SoA) `Vec<T, Global>` (`{ buf: SoaCols, len }`; never bare-array).
    Soa {
        vec_ty: TypeId,
        elem_ty: TypeId,
        layout: &'a SoaLayout,
    },
    /// Flat universal `NativeVec` (`{ buf, len }`, or bare JS `Array` when `bare == true`).
    Native {
        vec_ty: TypeId,
        elem_ty: TypeId,
        /// Element is zero-sized (`{ buf: undefined, len }`).
        zst: bool,
        /// Element is `u16` under active `Utf16StrPlan` (`{ buf: string, len }`).
        utf16_str: bool,
        /// Promoted dense `PACKED_SMI_ELEMENTS` JS `Array` (`Vec<i32>` / `Vec<u32>`).
        smi: bool,
        /// Dense `PACKED_ELEMENTS` or `PACKED_SMI_ELEMENTS` JS `Array` (`buf.length === len`).
        packed: bool,
        /// Wrapper-erased bare JS `Array` (`arr`, `.length`; implies `packed`).
        bare: bool,
    },
}

impl<'a> VecTier<'a> {
    /// Resolves the authoritative container tier for `vec_ty`, peeling transparent wrappers.
    #[must_use]
    pub fn resolve(
        table: &TypeTable,
        heap: &HeapPlan,
        soa: Option<&'a SoaPlan>,
        vec_ty: TypeId,
    ) -> Self {
        let Some(elem_ty) = global_vec_elem_ty(table, vec_ty) else {
            return Self::Baseline;
        };
        Self::resolve_parts(table, heap, soa, table.peeled(vec_ty), elem_ty)
    }

    /// Resolves the authoritative container tier strictly for a direct (unpeeled)
    /// `alloc::vec::Vec<T, Global>`. Transparent newtypes wrapping `Vec<T, Global>` return
    /// [`Self::Baseline`].
    #[must_use]
    pub fn resolve_direct(
        table: &TypeTable,
        heap: &HeapPlan,
        soa: Option<&'a SoaPlan>,
        ty: TypeId,
    ) -> Self {
        if !is_direct_global_vec_ty(table, ty) {
            return Self::Baseline;
        }
        let Some(elem_ty) = global_vec_elem_ty(table, ty) else {
            return Self::Baseline;
        };
        Self::resolve_parts(table, heap, soa, ty, elem_ty)
    }

    fn resolve_parts(
        table: &TypeTable,
        heap: &HeapPlan,
        soa: Option<&'a SoaPlan>,
        peeled_vec_ty: TypeId,
        elem_ty: TypeId,
    ) -> Self {
        if !heap.is_native_vec_ty(table, peeled_vec_ty) {
            return Self::Baseline;
        }
        if let Some(layout) = soa.and_then(|s| s.get(table, elem_ty)) {
            return Self::Soa {
                vec_ty: peeled_vec_ty,
                elem_ty,
                layout,
            };
        }
        let zst = table.is_zst(elem_ty);
        let utf16_str = !zst && heap.utf16_str_enabled() && is_u16_ty(table, elem_ty);
        let smi = !zst && !utf16_str && heap.is_smi_arr_vec(table, peeled_vec_ty);
        let packed = !zst && !utf16_str && (smi || heap.is_packed_arr_vec(table, peeled_vec_ty));
        let bare = packed && heap.is_bare_arr_vec(table, peeled_vec_ty);
        Self::Native {
            vec_ty: peeled_vec_ty,
            elem_ty,
            zst,
            utf16_str,
            smi,
            packed,
            bare,
        }
    }

    /// True iff this type uses baseline Rust `RawVec` (or is not a `Vec<T, Global>`).
    #[inline]
    #[must_use]
    pub const fn is_baseline(self) -> bool {
        matches!(self, Self::Baseline)
    }

    /// True iff this type uses flat (non-SoA) universal `NativeVec`.
    #[inline]
    #[must_use]
    pub const fn is_native(self) -> bool {
        matches!(self, Self::Native { .. })
    }

    /// True iff this type uses Structure-of-Arrays (SoA) lowering.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub const fn is_soa(self) -> bool {
        matches!(self, Self::Soa { .. })
    }

    /// True iff this type uses either flat `NativeVec` or `Soa` (anything other than baseline).
    #[inline]
    #[must_use]
    pub const fn is_native_or_soa(self) -> bool {
        !self.is_baseline()
    }

    /// True iff this `Vec<T, Global>` is represented as a bare JS `Array` (`arr`, `.length`).
    ///
    /// Always `false` for [`Self::Baseline`] and [`Self::Soa`].
    #[inline]
    #[must_use]
    pub const fn is_bare_array(self) -> bool {
        matches!(self, Self::Native { bare: true, .. })
    }

    /// True iff this `Vec<T, Global>` is represented as a packed JS `Array` (`buf.length === len`).
    ///
    /// Always `false` for [`Self::Baseline`] and [`Self::Soa`].
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub const fn is_packed_array(self) -> bool {
        matches!(self, Self::Native { packed: true, .. })
    }

    /// True iff this `Vec<T, Global>` is a wrapped `{ buf, len }` flat `NativeVec` (never bare,
    /// never SoA, never Baseline).
    #[inline]
    #[must_use]
    pub const fn is_wrapped_native(self) -> bool {
        matches!(self, Self::Native { bare: false, .. })
    }

    /// Property name holding the element count on a JS value of this `Vec` tier (`Some("length")`
    /// for bare arrays, `Some("len")` for wrapped flat `NativeVec` and `Soa`, `None` for baseline).
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub const fn len_prop(self) -> Option<&'static str> {
        match self {
            Self::Baseline => None,
            Self::Native { bare: true, .. } => Some("length"),
            Self::Soa { .. } | Self::Native { bare: false, .. } => Some("len"),
        }
    }
}

/// Full authoritative representation decision for a `Vec<T, Global>`, including the resolved
/// [`NativeVecStorage`] for flat `NativeVec` vectors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VecRepr<'a> {
    /// Non-`Vec<T, Global>`, `native_vec` disabled, or per-type disqualified in [`HeapPlan`].
    Baseline,
    /// Structure-of-Arrays (SoA) `Vec<T, Global>` (`{ buf: SoaCols, len }`).
    Soa {
        vec_ty: TypeId,
        elem_ty: TypeId,
        layout: &'a SoaLayout,
    },
    /// Flat universal `NativeVec` with its resolved [`NativeVecStorage`].
    Native {
        vec_ty: TypeId,
        elem_ty: TypeId,
        storage: NativeVecStorage,
    },
}

impl<'a> VecRepr<'a> {
    /// Resolves the full authoritative representation for `vec_ty`, peeling transparent wrappers.
    #[must_use]
    pub fn resolve(
        table: &TypeTable,
        interns: &Interns,
        heap: &HeapPlan,
        soa: Option<&'a SoaPlan>,
        vec_ty: TypeId,
    ) -> Self {
        Self::from_tier(
            table,
            interns,
            heap,
            VecTier::resolve(table, heap, soa, vec_ty),
        )
    }

    /// Resolves the full authoritative representation strictly for a direct (unpeeled)
    /// `alloc::vec::Vec<T, Global>`.
    #[cfg(test)]
    #[must_use]
    pub fn resolve_direct(
        table: &TypeTable,
        interns: &Interns,
        heap: &HeapPlan,
        soa: Option<&'a SoaPlan>,
        ty: TypeId,
    ) -> Self {
        Self::from_tier(
            table,
            interns,
            heap,
            VecTier::resolve_direct(table, heap, soa, ty),
        )
    }

    fn from_tier(table: &TypeTable, interns: &Interns, heap: &HeapPlan, tier: VecTier<'a>) -> Self {
        match tier {
            VecTier::Baseline => Self::Baseline,
            VecTier::Soa {
                vec_ty,
                elem_ty,
                layout,
            } => Self::Soa {
                vec_ty,
                elem_ty,
                layout,
            },
            VecTier::Native {
                vec_ty,
                elem_ty,
                zst,
                utf16_str,
                smi,
                packed,
                bare,
            } => {
                let Some(elem_desc) = table.get(elem_ty) else {
                    return Self::Baseline;
                };
                let storage = if zst {
                    NativeVecStorage::Zst
                } else if utf16_str {
                    NativeVecStorage::Utf16Str
                } else if smi {
                    // Promoted recursive/Rc-ADT `Vec<i32>` / `Vec<u32>`: dense `PACKED_SMI_ELEMENTS`
                    // JS `Array` (no `new Array(n)`, grows via `.push`, clones via `.slice()`).
                    NativeVecStorage::JsArray {
                        packed: true,
                        bare,
                        tracked: false,
                        needs_drop: false,
                    }
                } else if let Some(kind) =
                    TypedArrayKind::from_native_vec_elem(table, interns, elem_ty)
                {
                    NativeVecStorage::TypedArray(kind)
                } else {
                    let peeled_elem = table.peeled(elem_ty);
                    let tracked = heap.needs_box_tracking(table, elem_ty)
                        && table.is_indirect(peeled_elem)
                        && value::is_slot_pointee(table, peeled_elem);
                    NativeVecStorage::JsArray {
                        packed,
                        bare,
                        tracked,
                        needs_drop: elem_desc.layout.needs_drop(),
                    }
                };
                Self::Native {
                    vec_ty,
                    elem_ty,
                    storage,
                }
            }
        }
    }

    /// Overrides [`NativeVecStorage::Utf16Str`] with `TypedArray(TypedArrayKind::U16)` when a
    /// specific operation consumes or produces a `TypedArray`-backed `Vec<u16>`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub const fn with_u16_typed_array_override(self) -> Self {
        match self {
            Self::Native {
                vec_ty,
                elem_ty,
                storage: NativeVecStorage::Utf16Str,
            } => Self::Native {
                vec_ty,
                elem_ty,
                storage: NativeVecStorage::TypedArray(TypedArrayKind::U16),
            },
            other => other,
        }
    }

    /// True iff this type uses Structure-of-Arrays (SoA) lowering.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub const fn is_soa(self) -> bool {
        matches!(self, Self::Soa { .. })
    }

    /// Returns the flat [`NativeVecStorage`] when [`Self::Native`], else `None`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub const fn native_storage(self) -> Option<NativeVecStorage> {
        match self {
            Self::Native { storage, .. } => Some(storage),
            Self::Baseline | Self::Soa { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroU64;

    use mires_object::index_vec::{Idx, IndexVec};
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntWidth, JsFacts,
        LayoutFacts, NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TransparentField,
        TypeDescriptor, TypeId, TypeKind,
    };

    use super::*;
    use crate::plan::soa_vec::{
        SoaAggregate, SoaAggregateKind, SoaChild, SoaChildKind, SoaColIdx, SoaField, SoaFieldKey,
        SoaFields, SoaScalar,
    };

    struct VecFixture {
        interns: Interns,
        u8_ty: TypeId,
        u16_ty: TypeId,
        i32_ty: TypeId,
        zst_ty: TypeId,
        pair_ty: TypeId,
        vec_u8: TypeId,
        vec_u16: TypeId,
        vec_i32: TypeId,
        vec_zst: TypeId,
        vec_pair: TypeId,
        vec_custom: TypeId,
        transparent_vec_u8: TypeId,
    }

    fn make_vec_fixture() -> VecFixture {
        let mut interns = Interns::default();
        let nz1 = NonZeroU64::new(1).expect("nz1");
        let nz2 = NonZeroU64::new(2).expect("nz2");
        let nz4 = NonZeroU64::new(4).expect("nz4");
        let nz8 = NonZeroU64::new(8).expect("nz8");

        let u8_ty = TypeId(0);
        let u16_ty = TypeId(1);
        let i32_ty = TypeId(2);
        let zst_ty = TypeId(3);
        let pair_ty = TypeId(4);
        let vec_u8 = TypeId(5);
        let vec_u16 = TypeId(6);
        let vec_i32 = TypeId(7);
        let vec_zst = TypeId(8);
        let vec_pair = TypeId(9);
        let vec_custom = TypeId(10);
        let transparent_vec_u8 = TypeId(11);

        let s_pair = interns.intern_str("Pair");
        let s_x = interns.intern_str("x");
        let s_y = interns.intern_str("y");
        let s_vec = interns.intern_str("Vec");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_wrap = interns.intern_str("Wrap");
        let s_0 = interns.intern_str("0");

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
            id: u16_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            layout: LayoutFacts::sized(2, nz2),
            js: JsFacts::plain(u16_ty),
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
        interns.intern_type(TypeDescriptor {
            id: zst_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(zst_ty),
        });

        let mut pair_js = JsFacts::plain(pair_ty);
        pair_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: pair_ty,
            name: Some(s_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_pair,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: i32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_y),
                            ty: i32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: pair_js,
        });

        let mut push_vec = |id: TypeId, elem: TypeId, alloc: HeapAllocator| {
            let mut vec_js = JsFacts::plain(id);
            vec_js.is_indirect = true;
            interns.intern_type(TypeDescriptor {
                id,
                name: Some(s_vec),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 2,
                    },
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_buf),
                                ty: i32_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_len),
                                ty: i32_ty,
                                offset: 4,
                            },
                        ]),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(alloc),
                            ..Default::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, nz4),
                js: vec_js,
            });
        };

        push_vec(vec_u8, u8_ty, HeapAllocator::Global);
        push_vec(vec_u16, u16_ty, HeapAllocator::Global);
        push_vec(vec_i32, i32_ty, HeapAllocator::Global);
        push_vec(vec_zst, zst_ty, HeapAllocator::Global);
        push_vec(vec_pair, pair_ty, HeapAllocator::Global);
        push_vec(vec_custom, u8_ty, HeapAllocator::Custom);

        let mut wrap_js = JsFacts::plain(transparent_vec_u8);
        wrap_js.is_indirect = true;
        wrap_js.peeled = vec_u8;
        wrap_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: vec_u8,
        });
        interns.intern_type(TypeDescriptor {
            id: transparent_vec_u8,
            name: Some(s_wrap),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_0),
                        ty: vec_u8,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, nz8),
            js: wrap_js,
        });

        VecFixture {
            interns,
            u8_ty,
            u16_ty,
            i32_ty,
            zst_ty,
            pair_ty,
            vec_u8,
            vec_u16,
            vec_i32,
            vec_zst,
            vec_pair,
            vec_custom,
            transparent_vec_u8,
        }
    }

    fn make_pair_soa_plan(pair_ty: TypeId, i32_ty: TypeId) -> SoaPlan {
        let mut field_to_child = BTreeMap::new();
        field_to_child.insert(0, 0);
        field_to_child.insert(1, 1);
        let layout = SoaLayout {
            elem_ty: pair_ty,
            root: SoaAggregate {
                ty: pair_ty,
                kind: SoaAggregateKind::Struct,
                children: vec![
                    SoaChild {
                        field_idx: 0,
                        key: SoaFieldKey::StructProp("x".to_owned()),
                        ty: i32_ty,
                        kind: SoaChildKind::Leaf {
                            col_idx: SoaColIdx::new(0),
                        },
                    },
                    SoaChild {
                        field_idx: 1,
                        key: SoaFieldKey::StructProp("y".to_owned()),
                        ty: i32_ty,
                        kind: SoaChildKind::Leaf {
                            col_idx: SoaColIdx::new(1),
                        },
                    },
                ],
                field_to_child,
            },
            fields: SoaFields::from(vec![
                SoaField {
                    field_path: vec![0],
                    col_name: "f0".to_owned(),
                    ty: i32_ty,
                    scalar: SoaScalar::I32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
                SoaField {
                    field_path: vec![1],
                    col_name: "f1".to_owned(),
                    ty: i32_ty,
                    scalar: SoaScalar::I32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
            ]),
            elem_size: NonZeroU64::new(8).expect("nz8"),
            min_cap: 4,
            max_elems: 268_435_455,
            id: 0,
            empty_name: JsName::new("$__mires_soa_e0".to_owned()),
            alloc_name: JsName::new("$__mires_soa_alloc_0".to_owned()),
            zeroed_name: JsName::new("$__mires_soa_zero_0".to_owned()),
            grow_name: JsName::new("$__mires_soa_grow_0".to_owned()),
            reserve_name: JsName::new("$__mires_soa_res_0".to_owned()),
            try_reserve_name: JsName::new("$__mires_soa_try_0".to_owned()),
            shrink_name: JsName::new("$__mires_soa_shr_0".to_owned()),
            copy_name: JsName::new("$__mires_soa_copy_0".to_owned()),
        };
        let mut layouts = BTreeMap::new();
        layouts.insert(pair_ty, layout);
        SoaPlan::from_layouts_for_test(layouts)
    }

    #[test]
    fn baseline_for_non_vec_custom_alloc_disabled_or_disqualified() {
        let f = make_vec_fixture();
        let types = &f.interns.types;
        let soa = make_pair_soa_plan(f.pair_ty, f.i32_ty);

        let disabled = HeapPlan::default();
        assert_eq!(
            VecRepr::resolve(types, &f.interns, &disabled, Some(&soa), f.vec_u8),
            VecRepr::Baseline
        );
        assert_eq!(
            VecRepr::resolve(types, &f.interns, &disabled, Some(&soa), f.vec_pair),
            VecRepr::Baseline
        );

        let enabled = HeapPlan::default()
            .with_native_vec(true)
            .with_vec_internally_accessed(BTreeSet::from([f.vec_pair, f.vec_u8]));
        assert_eq!(
            VecRepr::resolve(types, &f.interns, &enabled, Some(&soa), f.i32_ty),
            VecRepr::Baseline
        );
        assert_eq!(
            VecRepr::resolve(types, &f.interns, &enabled, Some(&soa), f.vec_custom),
            VecRepr::Baseline
        );
        // Per-type disqualification MUST beat SoaPlan and native_vec_enabled.
        assert_eq!(
            VecRepr::resolve(types, &f.interns, &enabled, Some(&soa), f.vec_pair),
            VecRepr::Baseline
        );
        assert_eq!(
            VecRepr::resolve(types, &f.interns, &enabled, None, f.vec_u8),
            VecRepr::Baseline
        );
        assert!(!enabled.all_global_vecs_are_native());
        // Sibling Vec<i32> remains eligible.
        assert_eq!(
            VecRepr::resolve(types, &f.interns, &enabled, Some(&soa), f.vec_i32),
            VecRepr::Native {
                vec_ty: f.vec_i32,
                elem_ty: f.i32_ty,
                storage: NativeVecStorage::TypedArray(TypedArrayKind::I32),
            }
        );
    }

    #[test]
    fn soa_strictly_precedes_bare_and_packed_arr_vec() {
        let f = make_vec_fixture();
        let types = &f.interns.types;
        let soa = make_pair_soa_plan(f.pair_ty, f.i32_ty);

        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_packed_arr_vec_types(BTreeSet::from([f.vec_pair]))
            .with_bare_arr_vec_types(BTreeSet::from([f.vec_pair]));

        // Even when `HeapPlan::bare_arr_vec_types` contains `vec_pair`, `SoaPlan` wins:
        // bare-array is structurally impossible on `VecTier::Soa` / `VecRepr::Soa`.
        let tier = VecTier::resolve(types, &heap, Some(&soa), f.vec_pair);
        assert!(tier.is_soa());
        assert!(!tier.is_native());
        assert!(!tier.is_bare_array());
        assert!(!tier.is_packed_array());
        assert_eq!(tier.len_prop(), Some("len"));

        let repr = VecRepr::resolve(types, &f.interns, &heap, Some(&soa), f.vec_pair);
        assert!(repr.is_soa());
        assert!(repr.native_storage().is_none());

        // Without `SoaPlan`, the same `HeapPlan` resolves to bare packed `JsArray`.
        let flat_tier = VecTier::resolve(types, &heap, None, f.vec_pair);
        assert!(flat_tier.is_native());
        assert!(flat_tier.is_bare_array());
        assert!(flat_tier.is_packed_array());
        assert_eq!(flat_tier.len_prop(), Some("length"));

        let flat_repr = VecRepr::resolve(types, &f.interns, &heap, None, f.vec_pair);
        assert_eq!(
            flat_repr,
            VecRepr::Native {
                vec_ty: f.vec_pair,
                elem_ty: f.pair_ty,
                storage: NativeVecStorage::JsArray {
                    packed: true,
                    bare: true,
                    tracked: true,
                    needs_drop: false,
                },
            }
        );

        // With no boxes tracked, `tracked` flips to `false`.
        let untracked_heap = heap.with_no_boxes();
        assert_eq!(
            VecRepr::resolve(types, &f.interns, &untracked_heap, None, f.vec_pair),
            VecRepr::Native {
                vec_ty: f.vec_pair,
                elem_ty: f.pair_ty,
                storage: NativeVecStorage::JsArray {
                    packed: true,
                    bare: true,
                    tracked: false,
                    needs_drop: false,
                },
            }
        );
    }

    #[test]
    fn zst_utf16_smi_typed_array_and_direct_vs_peeled() {
        let f = make_vec_fixture();
        let types = &f.interns.types;
        let heap = HeapPlan::default()
            .with_native_vec(true)
            .with_utf16_str(true)
            .with_smi_arr_vec_types(BTreeSet::from([f.vec_i32]))
            .with_bare_arr_vec_types(BTreeSet::from([f.vec_i32]));

        assert!(heap.all_global_vecs_are_native());

        assert_eq!(
            VecRepr::resolve(types, &f.interns, &heap, None, f.vec_zst),
            VecRepr::Native {
                vec_ty: f.vec_zst,
                elem_ty: f.zst_ty,
                storage: NativeVecStorage::Zst,
            }
        );

        let u16_repr = VecRepr::resolve(types, &f.interns, &heap, None, f.vec_u16);
        assert_eq!(
            u16_repr,
            VecRepr::Native {
                vec_ty: f.vec_u16,
                elem_ty: f.u16_ty,
                storage: NativeVecStorage::Utf16Str,
            }
        );
        assert_eq!(
            u16_repr.with_u16_typed_array_override(),
            VecRepr::Native {
                vec_ty: f.vec_u16,
                elem_ty: f.u16_ty,
                storage: NativeVecStorage::TypedArray(TypedArrayKind::U16),
            }
        );

        assert_eq!(
            VecRepr::resolve(types, &f.interns, &heap, None, f.vec_i32),
            VecRepr::Native {
                vec_ty: f.vec_i32,
                elem_ty: f.i32_ty,
                storage: NativeVecStorage::JsArray {
                    packed: true,
                    bare: true,
                    tracked: false,
                    needs_drop: false,
                },
            }
        );

        // Transparent wrapper peels under `resolve`, stays `Baseline` under `resolve_direct`.
        assert_eq!(
            VecRepr::resolve(types, &f.interns, &heap, None, f.transparent_vec_u8),
            VecRepr::Native {
                vec_ty: f.vec_u8,
                elem_ty: f.u8_ty,
                storage: NativeVecStorage::TypedArray(TypedArrayKind::U8),
            }
        );
        assert_eq!(
            VecRepr::resolve_direct(types, &f.interns, &heap, None, f.transparent_vec_u8),
            VecRepr::Baseline
        );
    }
}
