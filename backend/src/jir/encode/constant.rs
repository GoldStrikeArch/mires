//! Constant-value and evaluated-memory decoding into JIR-S [`Constant`] and [`ConstTree`].

use rustc_abi::Size;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_middle::mir;
use rustc_middle::mir::interpret::{
    alloc_range, AllocId, Allocation, ConstAllocation, GlobalAlloc, Scalar,
};
use rustc_middle::ty::print::with_no_trimmed_paths;
use rustc_middle::ty::{self, Ty, TyCtxt};

use mires_object::jir::decline::EncodeDecline;
use mires_object::jir::semantic::{ConstTree, Constant, GlobalReference, NonEmpty, StaticRef};
use mires_object::jir::types::{IntWidth, VariantIdx};

use super::{EncodeCore, FnEncoder};
use crate::const_raw::{PointerMeta, PtrWord, ReadPointer};
use crate::jir::types::{definition_id, type_name};
use crate::value::{typing_env, PeeledOffset};

/// The largest anonymous constant allocation decoded into an owned constant tree (16 MiB).
pub(super) const MAX_CONST_MEMORY_BYTES: u64 = 16 * 1024 * 1024;

/// ZST slices longer than this encode as `ConstTree::SliceAddress` in O(1) space so constants
/// like `&[(); usize::MAX]` avoid materializing billions of `ConstTree::Unit` entries.
const MAX_MATERIALIZED_ZST_SLICE_LEN: u64 = 64;

/// The deepest pointer chain followed while decoding constant memory.
const MAX_CONST_TREE_DEPTH: u32 = 256;

/// Constant-memory slice handed to [`EncodeCore::const_enum_tree`] / [`EncodeCore::const_union_tree`].
struct ConstTreeSlot<'a, 'tcx> {
    allocation: &'a Allocation,
    offset: Size,
    ty: Ty<'tcx>,
    layout: rustc_middle::ty::layout::TyAndLayout<'tcx>,
    depth: u32,
}

impl<'a, 'tcx> FnEncoder<'a, 'tcx> {
    pub(super) fn constant(
        &mut self,
        constant: &mir::ConstOperand<'tcx>,
    ) -> Result<Constant, EncodeDecline> {
        let tcx = self.tcx();
        let konst = self.monomorphize(constant.const_);
        let ty = konst.ty();
        let value = konst
            .eval(tcx, typing_env(), constant.span)
            .map_err(|_| EncodeDecline::ConstantEvaluation { ty: type_name(ty) })?;
        match value {
            mir::ConstValue::ZeroSized => Ok(Constant::ZeroSized),
            mir::ConstValue::Scalar(Scalar::Int(value))
                if crate::const_raw::is_primitive(ty) || crate::const_raw::is_pointer(ty) =>
            {
                Ok(Constant::Scalar {
                    bits: value.to_uint(value.size()),
                    width: scalar_width(value.size(), ty)?,
                })
            }
            // A non-primitive scalar constant (`Option<NonZero<T>>`, `Option<bool>`,
            // `Option<Ordering>`, `None::<&T>`, transparent wrappers, single-field structs,
            // single-scalar tuples/arrays/closures, fieldless enums) holds its memory layout in
            // one register. Decode it through a scratch allocation laid out for `ty`, matching
            // `ConstValue::Indirect` (MIRES-006).
            mir::ConstValue::Scalar(Scalar::Int(value)) => {
                let scratch = crate::const_raw::scratch_alloc(tcx, value, ty)
                    .ok_or_else(|| EncodeDecline::ConstantNoLayout { ty: type_name(ty) })?;
                Ok(Constant::Memory(self.core.const_tree(
                    &scratch,
                    Size::ZERO,
                    ty,
                    0,
                )?))
            }
            // A pointer that is the one scalar of a type around it (`Option<&T>`,
            // `Option<NonNull<T>>`, `Option<fn()>`) decodes from a scratch allocation holding it,
            // provenance included, as that type stored in memory does.
            mir::ConstValue::Scalar(pointer @ Scalar::Ptr(..))
                if !crate::const_raw::is_pointer(ty) =>
            {
                let scratch = crate::const_raw::scratch_pointer_alloc(tcx, pointer, ty)
                    .ok_or_else(|| EncodeDecline::ConstantNoLayout { ty: type_name(ty) })?;
                Ok(Constant::Memory(self.core.const_tree(
                    &scratch,
                    Size::ZERO,
                    ty,
                    0,
                )?))
            }
            mir::ConstValue::Scalar(Scalar::Ptr(pointer, _)) => {
                let (provenance, offset) = pointer.prov_and_relative_offset();
                match tcx.global_alloc(provenance.alloc_id()) {
                    GlobalAlloc::Memory(allocation) => {
                        let pointee = ty.builtin_deref(true).ok_or_else(|| {
                            EncodeDecline::PointerConstantNotReference { ty: type_name(ty) }
                        })?;
                        let allocation = allocation.inner();
                        check_const_memory(allocation)?;
                        Ok(Constant::Memory(self.core.const_memory_pointer(
                            allocation, offset, pointee, None, 0,
                        )?))
                    }
                    GlobalAlloc::Static(def_id) => {
                        let pointee = ty.builtin_deref(true).ok_or_else(|| {
                            EncodeDecline::PointerConstantNotReference { ty: type_name(ty) }
                        })?;
                        if let Some(allocation) = nested_static_memory(tcx, def_id) {
                            let allocation = allocation?;
                            let allocation = allocation.inner();
                            check_const_memory(allocation)?;
                            return Ok(Constant::Memory(
                                self.core
                                    .const_memory_pointer(allocation, offset, pointee, None, 0)?,
                            ));
                        }
                        match self
                            .core
                            .static_pointer_const_tree(def_id, offset, pointee, ty)?
                        {
                            ConstTree::Global { target, offset } => {
                                Ok(Constant::Pointer { target, offset })
                            }
                            other => Ok(Constant::Memory(other)),
                        }
                    }
                    GlobalAlloc::VTable(concrete_ty, dyn_existential) => {
                        Ok(Constant::Memory(self.core.const_vtable_pointer(
                            concrete_ty,
                            dyn_existential.principal(),
                            offset,
                        )?))
                    }
                    _ => Ok(Constant::Pointer {
                        target: self.core.global_reference(provenance.alloc_id())?,
                        offset: offset.bytes(),
                    }),
                }
            }
            mir::ConstValue::Slice { alloc_id, meta }
                if crate::value::peel_transparent(tcx, ty)
                    .builtin_deref(true)
                    .is_some_and(|p| p.is_str()) =>
            {
                let Some(allocation) = global_memory(tcx, alloc_id) else {
                    return Err(EncodeDecline::StringConstantNoMemory);
                };
                let allocation = allocation?;
                let text = crate::const_raw::read_str(allocation.inner(), Size::ZERO, meta)
                    .map_err(|_| EncodeDecline::StringConstantInvalid)?;
                Ok(Constant::String(self.core.types.str(text)))
            }
            mir::ConstValue::Slice { alloc_id, meta } => {
                if let GlobalAlloc::Static(def_id) = tcx.global_alloc(alloc_id) {
                    if !is_nested_static(tcx, def_id) {
                        let pointee = crate::value::peel_transparent(tcx, ty)
                            .builtin_deref(true)
                            .unwrap_or_else(|| ty.peel_refs());
                        let PeeledOffset { ty: peeled, offset } =
                            crate::value::peel_transparent_with_offset(tcx, pointee).map_err(
                                |stop| EncodeDecline::ConstantNoLayout {
                                    ty: type_name(stop.ty()),
                                },
                            )?;
                        if let ty::Slice(element) = peeled.kind() {
                            return Ok(Constant::Memory(
                                self.core
                                    .static_slice_const_tree(def_id, offset, element, meta, ty)?,
                            ));
                        }
                        return Err(EncodeDecline::WideGlobalPointerConstant { ty: type_name(ty) });
                    }
                }
                let Some(allocation) = global_memory(tcx, alloc_id) else {
                    return Err(EncodeDecline::SliceConstantNoMemory);
                };
                let allocation = allocation?;
                let allocation = allocation.inner();
                check_const_memory(allocation)?;
                let pointee = crate::value::peel_transparent(tcx, ty)
                    .builtin_deref(true)
                    .unwrap_or_else(|| ty.peel_refs());
                // A transparent wrapper over the slice (`CStr` over `[c_char]`) is the slice it
                // wraps, at the wrapper's field offset.
                let PeeledOffset { ty: peeled, offset } =
                    crate::value::peel_transparent_with_offset(tcx, pointee).map_err(|stop| {
                        EncodeDecline::ConstantNoLayout {
                            ty: type_name(stop.ty()),
                        }
                    })?;
                if let ty::Slice(element) = peeled.kind() {
                    return Ok(Constant::Memory(
                        self.core
                            .const_slice_tree(allocation, offset, element, meta, 0)?,
                    ));
                }
                if peeled.is_str() {
                    let text = crate::const_raw::read_str(allocation, offset, meta)
                        .map_err(|_| EncodeDecline::StringConstantInvalid)?;
                    return Ok(Constant::Memory(ConstTree::Str(self.core.types.str(text))));
                }
                // `&CStr`-shaped: a struct whose unsized tail takes the length; decode the tail
                // inline into the constant tree.
                if crate::value::unsized_tail_indexed(tcx, pointee).is_some() {
                    return Ok(Constant::Memory(ConstTree::Reference(Box::new(
                        self.core
                            .const_tail_struct(allocation, Size::ZERO, pointee, meta, 0)?,
                    ))));
                }
                Err(EncodeDecline::SliceConstantNonSlicePointee { ty: type_name(ty) })
            }
            mir::ConstValue::Indirect { alloc_id, offset } => {
                let Some(allocation) = global_memory(tcx, alloc_id) else {
                    return Err(EncodeDecline::IndirectConstantNoMemory);
                };
                let allocation = allocation?;
                let allocation = allocation.inner();
                check_const_memory(allocation)?;
                Ok(Constant::Memory(
                    self.core.const_tree(allocation, offset, ty, 0)?,
                ))
            }
        }
    }
}

impl<'a, 'tcx> EncodeCore<'a, 'tcx> {
    /// Decodes the value a pointer into anonymous immutable memory stands for.
    fn const_memory_pointer(
        &mut self,
        allocation: &Allocation,
        offset: Size,
        pointee: Ty<'tcx>,
        meta: Option<u64>,
        depth: u32,
    ) -> Result<ConstTree, EncodeDecline> {
        let PeeledOffset {
            ty: peeled,
            offset: inner_offset,
        } = crate::value::peel_transparent_with_offset(self.tcx(), pointee).map_err(|stop| {
            EncodeDecline::ConstantNoLayout {
                ty: type_name(stop.ty()),
            }
        })?;
        let target_offset = offset + inner_offset;
        if peeled.is_str() {
            let length = meta.ok_or(EncodeDecline::StrConstantNoLength)?;
            let text = crate::const_raw::read_str(allocation, target_offset, length)
                .map_err(|_| EncodeDecline::StringConstantInvalid)?;
            return Ok(ConstTree::Str(self.types.str(text)));
        }
        if let ty::Slice(element) = peeled.kind() {
            let length = meta.ok_or_else(|| EncodeDecline::SliceConstantNoLength {
                pointee: type_name(pointee),
            })?;
            return self.const_slice_tree(allocation, target_offset, element, length, depth);
        }
        if crate::value::unsized_tail_indexed(self.tcx(), pointee).is_some() {
            let length = meta.ok_or_else(|| EncodeDecline::SliceConstantNoLength {
                pointee: type_name(pointee),
            })?;
            return Ok(ConstTree::Reference(Box::new(
                self.const_tail_struct(allocation, offset, pointee, length, depth)?,
            )));
        }
        if meta.is_none() && allocation.len() == 0 {
            let pointee_align = self
                .tcx()
                .layout_of(typing_env().as_query_input(pointee))
                .map_or(1, |l| l.align.bytes().max(1));
            let base = allocation.align.bytes().max(pointee_align).max(1);
            let mask = if self.tcx().data_layout.pointer_size().bits() == 32 {
                u32::MAX as u64
            } else {
                u64::MAX
            };
            return Ok(ConstTree::Address(base.wrapping_add(offset.bytes()) & mask));
        }
        if meta.is_none() {
            if let Some(slot_tree) =
                self.try_const_memory_slot(allocation, offset, pointee, peeled, depth)?
            {
                return Ok(slot_tree);
            }
        }
        Ok(ConstTree::Reference(Box::new(
            self.const_tree(allocation, offset, pointee, depth)?,
        )))
    }

    /// Preserves the full backing constant element array for a thin pointer into a multi-element
    /// anonymous immutable allocation (e.g. `hashbrown`'s `EMPTY_CTRL` pointing at element 0 of
    /// `[Tag::EMPTY; Group::WIDTH]`, or interior/one-past-the-end constant array pointers) as
    /// [`ConstTree::ConstSlot`].
    fn try_const_memory_slot(
        &mut self,
        allocation: &Allocation,
        offset: Size,
        pointee: Ty<'tcx>,
        peeled: Ty<'tcx>,
        depth: u32,
    ) -> Result<Option<ConstTree>, EncodeDecline> {
        let tcx = self.tcx();
        let Ok(layout) = tcx.layout_of(typing_env().as_query_input(pointee)) else {
            return Ok(None);
        };
        let stride = layout.size.bytes();
        let alloc_len = allocation.len() as u64;
        if stride == 0 || alloc_len <= stride || !offset.bytes().is_multiple_of(stride) {
            return Ok(None);
        }
        let valid_len = if allocation
            .init_mask()
            .is_range_initialized(alloc_range(Size::ZERO, allocation.size()))
            .is_ok()
            && alloc_len.is_multiple_of(stride)
        {
            alloc_len
        } else if stride == 1 && crate::const_raw::is_primitive(peeled) {
            // Handle trailing struct alignment padding after a byte array (e.g. `#[repr(C, align)]`
            // wrapping `[u8; 4]` with 4 trailing padding bytes): take the maximal contiguous
            // initialized prefix starting at byte 0.
            let mut end = 0u64;
            while end < alloc_len && allocation.init_mask().get(Size::from_bytes(end)) {
                end += 1;
            }
            if end <= stride {
                return Ok(None);
            }
            end
        } else if alloc_len.is_multiple_of(stride)
            && offset.bytes() > 0
            && offset.bytes() + stride == alloc_len
            && allocation
                .init_mask()
                .is_range_initialized(alloc_range(offset, layout.size))
                .is_ok()
            && (0..offset.bytes()).all(|b| !allocation.init_mask().get(Size::from_bytes(b)))
            && allocation
                .provenance()
                .range_empty(alloc_range(Size::ZERO, offset), &tcx)
        {
            // Leading-padding over-aligned const allocation (e.g. `ThinBox::new_unsize_zst`'s
            // `const_allocate(64, 64)` storing `DynMetadata` at offset 60 so `ptr.add(1)` lands on
            // a 64-byte-aligned address): pad leading slots with `Unit` to preserve full byte span.
            let count = alloc_len / stride;
            if count <= 1 || count > MAX_CONST_MEMORY_BYTES {
                return Ok(None);
            }
            let Ok(index) = u32::try_from(offset.bytes() / stride) else {
                return Ok(None);
            };
            let Ok(elem) = self.const_tree(allocation, offset, pointee, depth) else {
                return Ok(None);
            };
            let mut elements = vec![ConstTree::Unit; index as usize];
            elements.push(elem);
            return Ok(Some(ConstTree::ConstSlot { index, elements }));
        } else {
            return Ok(None);
        };
        if offset.bytes() > valid_len {
            return Ok(None);
        }
        let count = valid_len / stride;
        if count <= 1 || count > MAX_CONST_MEMORY_BYTES {
            return Ok(None);
        }
        // Primitive scalar arrays carry zero pointer provenance; reject if any provenance lives
        // inside the range so a pointer-bearing struct is never misread as raw integers.
        if crate::const_raw::is_primitive(peeled)
            && !allocation
                .provenance()
                .range_empty(alloc_range(Size::ZERO, Size::from_bytes(valid_len)), &tcx)
        {
            return Ok(None);
        }
        let Ok(index) = u32::try_from(offset.bytes() / stride) else {
            return Ok(None);
        };
        let Ok(elements) = self.const_slice(allocation, Size::ZERO, pointee, count, depth) else {
            return Ok(None);
        };
        Ok(Some(ConstTree::ConstSlot { index, elements }))
    }

    /// A struct with an unsized tail (`CStr`, `Path`'s inner) at `offset`: its sized fields
    /// decode as usual and the tail takes `length` from the wide pointer's metadata.
    fn const_tail_struct(
        &mut self,
        allocation: &Allocation,
        offset: Size,
        ty: Ty<'tcx>,
        length: u64,
        depth: u32,
    ) -> Result<ConstTree, EncodeDecline> {
        if depth >= MAX_CONST_TREE_DEPTH {
            return Err(EncodeDecline::ConstantTooDeep);
        }
        let depth = depth + 1;
        let tcx = self.tcx();
        let layout = tcx
            .layout_of(typing_env().as_query_input(ty))
            .map_err(|_| EncodeDecline::ConstantNoLayout { ty: type_name(ty) })?;
        if let Some((index, field_ty)) = crate::value::transparent_field_indexed(tcx, ty) {
            let field_offset = offset + layout.fields.offset(index.as_usize());
            return self.const_tail_struct(allocation, field_offset, field_ty, length, depth);
        }
        let ty::Adt(def, args) = ty.kind() else {
            return Err(EncodeDecline::ConstantUnencodable { ty: type_name(ty) });
        };
        if !def.is_struct() {
            return Err(EncodeDecline::ConstantUnencodable { ty: type_name(ty) });
        }
        let variant = def.non_enum_variant();
        let last = variant.fields.len().checked_sub(1);
        let mut fields = Vec::with_capacity(variant.fields.len());
        for (index, field) in variant.fields.iter_enumerated() {
            let field_ty = tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args));
            let field_offset = offset + layout.fields.offset(index.as_usize());
            let tree = if Some(index.as_usize()) == last && !field_ty.is_sized(tcx, typing_env()) {
                match field_ty.kind() {
                    ty::Str => {
                        let text = crate::const_raw::read_str(allocation, field_offset, length)
                            .map_err(|_| EncodeDecline::StringConstantInvalid)?;
                        ConstTree::Str(self.types.str(text))
                    }
                    ty::Slice(element) => ConstTree::Slice(self.const_slice(
                        allocation,
                        field_offset,
                        element,
                        length,
                        depth,
                    )?),
                    _ => {
                        self.const_tail_struct(allocation, field_offset, field_ty, length, depth)?
                    }
                }
            } else {
                self.const_tree(allocation, field_offset, field_ty, depth)?
            };
            fields.push(tree);
        }
        Ok(ConstTree::Aggregate(fields))
    }

    fn const_slice_tree(
        &mut self,
        allocation: &Allocation,
        offset: Size,
        element: Ty<'tcx>,
        length: u64,
        depth: u32,
    ) -> Result<ConstTree, EncodeDecline> {
        let tcx = self.tcx();
        let layout = tcx
            .layout_of(typing_env().as_query_input(element))
            .map_err(|_| EncodeDecline::SliceElementNoLayout {
                element: type_name(element),
            })?;
        if (length == 0 && allocation.len() == 0)
            || (layout.is_zst() && length > MAX_MATERIALIZED_ZST_SLICE_LEN)
        {
            let base = allocation.align.bytes().max(layout.align.bytes()).max(1);
            let mask = if tcx.data_layout.pointer_size().bits() == 32 {
                u32::MAX as u64
            } else {
                u64::MAX
            };
            return Ok(ConstTree::SliceAddress {
                address: base.wrapping_add(offset.bytes()) & mask,
                length,
            });
        }
        Ok(ConstTree::Slice(
            self.const_slice(allocation, offset, element, length, depth)?,
        ))
    }

    fn const_slice(
        &mut self,
        allocation: &Allocation,
        offset: Size,
        element: Ty<'tcx>,
        length: u64,
        depth: u32,
    ) -> Result<Vec<ConstTree>, EncodeDecline> {
        let tcx = self.tcx();
        if length > MAX_CONST_MEMORY_BYTES {
            return Err(EncodeDecline::SliceConstantTooLong);
        }
        let layout = tcx
            .layout_of(typing_env().as_query_input(element))
            .map_err(|_| EncodeDecline::SliceElementNoLayout {
                element: type_name(element),
            })?;
        let stride = layout.size.bytes();
        let length =
            usize::try_from(length).map_err(|_| EncodeDecline::SliceConstantLengthOverflow)?;
        if !crate::const_raw::slice_fits(allocation, offset, stride, length) {
            return Err(EncodeDecline::SliceConstantOverrun {
                element: type_name(element),
            });
        }
        (0..length)
            .map(|index| {
                self.const_tree(
                    allocation,
                    offset + Size::from_bytes(stride * index as u64),
                    element,
                    depth,
                )
            })
            .collect()
    }

    /// Rebuilds the value of type `ty` stored at `offset` in constant memory as a [`ConstTree`].
    pub(super) fn const_tree(
        &mut self,
        allocation: &Allocation,
        offset: Size,
        ty: Ty<'tcx>,
        depth: u32,
    ) -> Result<ConstTree, EncodeDecline> {
        if depth >= MAX_CONST_TREE_DEPTH {
            return Err(EncodeDecline::ConstantTooDeep);
        }
        let depth = depth + 1;
        let tcx = self.tcx();
        let layout = tcx
            .layout_of(typing_env().as_query_input(ty))
            .map_err(|_| EncodeDecline::ConstantNoLayout { ty: type_name(ty) })?;

        if let Some((index, field_ty)) = crate::value::transparent_field_indexed(tcx, ty) {
            // An all-uninitialized transparent union (`MaybeUninit::<T>::uninit()` folded into
            // `ConstValue::Indirect` by MIR const-prop under `-O`) must not peel into `T` and
            // read uninitialized bytes as raw pointers/vtables/enum tags; encode it as
            // `ConstTree::Unit`, which lowers through `uninit_value(T)` identically to runtime
            // `MaybeUninit::uninit()`.
            if matches!(
                crate::value::peel_pattern(ty).kind(),
                ty::Adt(def, _) if def.is_union()
            ) {
                if layout.is_zst() {
                    return Ok(ConstTree::Unit);
                }
                let size = layout.size.bytes();
                let start = offset.bytes();
                let init_mask = allocation.init_mask();
                let any_init = (0..size).any(|i| init_mask.get(Size::from_bytes(start + i)));
                if !any_init {
                    return Ok(ConstTree::Unit);
                }
            }
            return self.const_tree(
                allocation,
                offset + layout.fields.offset(index.as_usize()),
                field_ty,
                depth,
            );
        }

        match ty.kind() {
            ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Float(_) => {
                let int = crate::const_raw::read_scalar(tcx, allocation, offset, layout.size)
                    .ok_or_else(|| EncodeDecline::ConstantUnreadable { ty: type_name(ty) })?;
                Ok(ConstTree::Scalar {
                    bits: int.to_uint(int.size()),
                    width: scalar_width(int.size(), ty)?,
                })
            }
            ty::Pat(base, _) => self.const_tree(allocation, offset, base, depth),
            ty::Adt(def, args) if def.is_enum() => self.const_enum_tree(
                ConstTreeSlot {
                    allocation,
                    offset,
                    ty,
                    layout,
                    depth,
                },
                def,
                args,
            ),
            ty::Adt(def, args) if def.is_struct() => {
                let variant = def.non_enum_variant();
                let fields = variant
                    .fields
                    .iter_enumerated()
                    .map(|(index, field)| {
                        let field_ty =
                            tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args));
                        self.const_tree(
                            allocation,
                            offset + layout.fields.offset(index.as_usize()),
                            field_ty,
                            depth,
                        )
                    })
                    .collect::<Result<_, _>>()?;
                Ok(ConstTree::Aggregate(fields))
            }
            ty::Tuple(elements) if elements.is_empty() => Ok(ConstTree::Unit),
            ty::Tuple(elements) => {
                let fields = elements
                    .iter()
                    .enumerate()
                    .map(|(index, element)| {
                        self.const_tree(
                            allocation,
                            offset + layout.fields.offset(index),
                            element,
                            depth,
                        )
                    })
                    .collect::<Result<_, _>>()?;
                Ok(ConstTree::Aggregate(fields))
            }
            ty::Array(element, count) => {
                let count = count.try_to_target_usize(tcx).unwrap_or_default() as usize;
                if count == 0 {
                    return Ok(ConstTree::Aggregate(Vec::new()));
                }
                let element_layout = tcx
                    .layout_of(typing_env().as_query_input(element))
                    .map_err(|_| EncodeDecline::ConstantNoLayout {
                        ty: type_name(element),
                    })?;
                if element_layout.is_zst() && count as u64 > MAX_MATERIALIZED_ZST_SLICE_LEN {
                    return Ok(ConstTree::Unit);
                }
                if count as u64 > MAX_CONST_MEMORY_BYTES {
                    return Err(EncodeDecline::ArrayConstantTooLong);
                }
                let stride = element_layout.size.bytes();
                let fields = (0..count)
                    .map(|index| {
                        self.const_tree(
                            allocation,
                            offset + Size::from_bytes(stride * index as u64),
                            element,
                            depth,
                        )
                    })
                    .collect::<Result<_, _>>()?;
                Ok(ConstTree::Aggregate(fields))
            }
            ty::Closure(_, args) => {
                let fields = args
                    .as_closure()
                    .upvar_tys()
                    .iter()
                    .enumerate()
                    .map(|(index, upvar_ty)| {
                        self.const_tree(
                            allocation,
                            offset + layout.fields.offset(index),
                            upvar_ty,
                            depth,
                        )
                    })
                    .collect::<Result<_, _>>()?;
                Ok(ConstTree::Aggregate(fields))
            }
            ty::Ref(..) | ty::RawPtr(..) | ty::FnPtr(..) => {
                self.const_pointer_field(allocation, offset, ty, depth)
            }
            ty::Adt(def, args) if def.is_union() => self.const_union_tree(
                ConstTreeSlot {
                    allocation,
                    offset,
                    ty,
                    layout,
                    depth,
                },
                def,
                args,
            ),
            ty::FnDef(..) => Ok(ConstTree::Unit),
            _ => Err(EncodeDecline::ConstantUnencodable { ty: type_name(ty) }),
        }
    }

    fn const_enum_tree(
        &mut self,
        slot: ConstTreeSlot<'_, 'tcx>,
        def: ty::AdtDef<'tcx>,
        args: ty::GenericArgs<'tcx>,
    ) -> Result<ConstTree, EncodeDecline> {
        let ConstTreeSlot {
            allocation,
            offset,
            ty,
            layout,
            depth,
        } = slot;
        let tcx = self.tcx();
        let variant_index =
            match crate::const_raw::variant_index(tcx, allocation, offset, layout, def) {
                Ok(index) => index,
                Err(crate::const_raw::TagError::NoSuchVariant(bits))
                    if crate::value::direct_tag(tcx, ty).is_some() =>
                {
                    // At `-C opt-level=3`, MIR constant propagation can fold unreachable
                    // `transmute::<usize, Alignment>(non_pow2)` branches into a constant of
                    // a `WireEnumRepr::Number` fieldless enum (`AlignmentEnum`) whose bit
                    // pattern does not match any declared discriminant. Preserve its raw
                    // bits as `ConstTree::Scalar` for link-time `WireEnumRepr::Number` decoding.
                    return Ok(ConstTree::Scalar {
                        bits,
                        width: scalar_width(layout.size, ty)?,
                    });
                }
                Err(_) => {
                    return Err(EncodeDecline::ConstantVariantUnreadable { ty: type_name(ty) });
                }
            };
        let variant = def.variant(variant_index);
        let variant_layout = layout.for_variant(
            &rustc_middle::ty::layout::LayoutCx::new(tcx, typing_env()),
            variant_index,
        );
        let fields = variant
            .fields
            .iter_enumerated()
            .map(|(index, field)| {
                let field_ty = tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args));
                self.const_tree(
                    allocation,
                    offset + variant_layout.fields.offset(index.as_usize()),
                    field_ty,
                    depth,
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(ConstTree::Variant {
            variant: VariantIdx(variant_index.as_u32()),
            fields,
        })
    }

    fn const_union_tree(
        &mut self,
        slot: ConstTreeSlot<'_, 'tcx>,
        def: ty::AdtDef<'tcx>,
        args: ty::GenericArgs<'tcx>,
    ) -> Result<ConstTree, EncodeDecline> {
        let ConstTreeSlot {
            allocation,
            offset,
            ty,
            layout,
            depth,
        } = slot;
        if layout.is_zst() {
            return Ok(ConstTree::Unit);
        }
        let tcx = self.tcx();
        let size = layout.size.bytes();
        let start = offset.bytes();
        let init_mask = allocation.init_mask();
        let any_init = (0..size).any(|i| init_mask.get(Size::from_bytes(start + i)));
        if !any_init {
            // All bytes are uninitialized (e.g. `SearcherKind { empty: () }` folded by
            // MIR const-prop under `-O`): lowers to an empty union object `{}`.
            return Ok(ConstTree::Aggregate(Vec::new()));
        }
        // Decode every union field whose byte range is completely initialized and cleanly
        // decodable (leaving uninitialized fields as `ConstTree::Unit`), verifying that
        // every initialized byte in the union is covered by at least one decoded field.
        let variant = def.non_enum_variant();
        let mut fields = Vec::with_capacity(variant.fields.len());
        let mut max_covered = 0u64;
        for (index, field) in variant.fields.iter_enumerated() {
            let field_ty = tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args));
            let Ok(field_layout) = tcx.layout_of(typing_env().as_query_input(field_ty)) else {
                fields.push(ConstTree::Unit);
                continue;
            };
            if field_layout.is_zst() {
                fields.push(ConstTree::Unit);
                continue;
            }
            let field_offset = offset + layout.fields.offset(index.as_usize());
            let field_size = field_layout.size;
            let field_initialized = init_mask
                .is_range_initialized(alloc_range(field_offset, field_size))
                .is_ok();
            if !field_initialized {
                fields.push(ConstTree::Unit);
                continue;
            }
            if let Ok(tree) = self.const_tree(allocation, field_offset, field_ty, depth) {
                let end = layout.fields.offset(index.as_usize()).bytes() + field_size.bytes();
                max_covered = max_covered.max(end);
                fields.push(tree);
            } else {
                fields.push(ConstTree::Unit);
            }
        }
        let all_covered = (max_covered..size).all(|i| !init_mask.get(Size::from_bytes(start + i)));
        if max_covered > 0 && all_covered {
            Ok(ConstTree::Aggregate(fields))
        } else {
            Err(EncodeDecline::ConstantUnencodable { ty: type_name(ty) })
        }
    }

    /// Decodes a pointer stored inside constant memory.
    fn const_pointer_field(
        &mut self,
        allocation: &Allocation,
        offset: Size,
        ty: Ty<'tcx>,
        depth: u32,
    ) -> Result<ConstTree, EncodeDecline> {
        let tcx = self.tcx();
        let pointee = ty.builtin_deref(true);
        let wide = pointee.is_some_and(|pointee| crate::const_raw::is_wide_pointee(tcx, pointee));
        let (data, meta) = match crate::const_raw::read_pointer(tcx, allocation, offset, wide) {
            ReadPointer::Uninitialized => {
                return Err(EncodeDecline::ConstantUninitialized { ty: type_name(ty) });
            }
            ReadPointer::Thin(data) => (data, None),
            ReadPointer::Wide { data, meta } => (data, Some(meta)),
        };
        if let Some(pointee) = pointee {
            let peeled_pointee = crate::value::peel_transparent(tcx, pointee);
            if matches!(peeled_pointee.kind(), ty::Dynamic(..)) {
                let Some(meta) = meta else {
                    return Err(EncodeDecline::VtablePointerConstant);
                };
                return self.const_dyn_pointer_field(data, meta, ty, depth);
            }
        }
        let meta_len = meta.and_then(PointerMeta::scalar_len);
        let (alloc_id, ptr_offset) = match data {
            PtrWord::BareAddress(ptr_offset) => {
                if wide {
                    if let (Some(pointee), Some(length)) = (pointee, meta_len) {
                        let peeled = crate::value::peel_transparent(tcx, pointee);
                        let address = ptr_offset.bytes();
                        match peeled.kind() {
                            ty::Slice(_) => {
                                return Ok(ConstTree::SliceAddress { address, length });
                            }
                            ty::Str if length == 0 && address != 0 => {
                                return Ok(ConstTree::Str(self.types.str("")));
                            }
                            _ => {
                                let tail =
                                    tcx.struct_tail_for_codegen(peeled, crate::value::typing_env());
                                if tail != peeled && matches!(tail.kind(), ty::Slice(_) | ty::Str) {
                                    return Ok(ConstTree::SliceAddress { address, length });
                                }
                            }
                        }
                    }
                    return Err(EncodeDecline::ConstantAddressNoProvenance { ty: type_name(ty) });
                }
                return Ok(ConstTree::Address(ptr_offset.bytes()));
            }
            PtrWord::Provenance { prov, offset } => (prov.alloc_id(), offset),
        };
        match tcx.global_alloc(alloc_id) {
            GlobalAlloc::Memory(target) => {
                let pointee = pointee.ok_or_else(|| {
                    EncodeDecline::PointerConstantNotReference { ty: type_name(ty) }
                })?;
                let target = target.inner();
                check_const_memory(target)?;
                self.const_memory_pointer(target, ptr_offset, pointee, meta_len, depth)
            }
            GlobalAlloc::VTable(concrete_ty, dyn_existential) => {
                if wide {
                    return Err(EncodeDecline::WideGlobalPointerConstant { ty: type_name(ty) });
                }
                self.const_vtable_pointer(concrete_ty, dyn_existential.principal(), ptr_offset)
            }
            GlobalAlloc::Static(def_id) if is_nested_static(tcx, def_id) => {
                let pointee = pointee.ok_or_else(|| {
                    EncodeDecline::PointerConstantNotReference { ty: type_name(ty) }
                })?;
                let target =
                    nested_static_memory(tcx, def_id).expect("checked is_nested_static")?;
                let target = target.inner();
                check_const_memory(target)?;
                self.const_memory_pointer(target, ptr_offset, pointee, meta_len, depth)
            }
            GlobalAlloc::Static(def_id) if wide => {
                let pointee = pointee.ok_or_else(|| {
                    EncodeDecline::PointerConstantNotReference { ty: type_name(ty) }
                })?;
                let peeled = crate::value::peel_transparent(tcx, pointee);
                if let (Some(length), ty::Slice(element)) = (meta_len, peeled.kind()) {
                    return self.static_slice_const_tree(def_id, ptr_offset, element, length, ty);
                }
                Err(EncodeDecline::WideGlobalPointerConstant { ty: type_name(ty) })
            }
            _ if wide => Err(EncodeDecline::WideGlobalPointerConstant { ty: type_name(ty) }),
            GlobalAlloc::Static(def_id) => {
                let pointee = pointee.ok_or_else(|| {
                    EncodeDecline::PointerConstantNotReference { ty: type_name(ty) }
                })?;
                self.static_pointer_const_tree(def_id, ptr_offset, pointee, ty)
            }
            _ => Ok(ConstTree::Global {
                target: self.global_reference(alloc_id)?,
                offset: ptr_offset.bytes(),
            }),
        }
    }

    /// Encodes a thin pointer to a vtable constant (`GlobalAlloc::VTable`, e.g.
    /// `ptr::metadata::<dyn Trait>(&x)` in `const`, `TypeId::trait_info_of`, or `ThinBox`'s
    /// ZST metadata allocation) as `ConstTree::Dyn { data: Unit, concrete, vtable }`.
    fn const_vtable_pointer(
        &mut self,
        concrete_ty: Ty<'tcx>,
        principal: Option<ty::PolyExistentialTraitRef<'tcx>>,
        offset: Size,
    ) -> Result<ConstTree, EncodeDecline> {
        if offset != Size::ZERO {
            return Err(EncodeDecline::VtablePointerConstant);
        }
        let tcx = self.tcx();
        let principal =
            principal.map(|principal| tcx.instantiate_bound_regions_with_erased(principal));
        self.pending_vtables.push((concrete_ty, principal));
        let vtable_name = self.types.namer.vtable_name(concrete_ty, principal);
        self.extra_refs.insert(vtable_name.clone());
        let vtable = self.types.str(vtable_name.as_str());
        let concrete = self.type_id(concrete_ty)?;
        Ok(ConstTree::Dyn {
            data: Box::new(ConstTree::Unit),
            concrete,
            vtable,
        })
    }

    /// Decodes a fat trait-object pointer (`&dyn Trait` / `*const dyn Trait`) stored inside
    /// constant memory.
    fn const_dyn_pointer_field(
        &mut self,
        data: PtrWord,
        meta: PointerMeta,
        ty: Ty<'tcx>,
        depth: u32,
    ) -> Result<ConstTree, EncodeDecline> {
        let tcx = self.tcx();
        let Some((concrete_ty, principal)) = crate::const_raw::read_vtable(tcx, meta) else {
            return Err(EncodeDecline::VtablePointerConstant);
        };
        self.pending_vtables.push((concrete_ty, principal));
        let vtable_name = self.types.namer.vtable_name(concrete_ty, principal);
        self.extra_refs.insert(vtable_name.clone());
        let vtable = self.types.str(vtable_name.as_str());
        let concrete = self.type_id(concrete_ty)?;
        let data = match data {
            PtrWord::BareAddress(ptr_offset) => ConstTree::Address(ptr_offset.bytes()),
            PtrWord::Provenance {
                prov,
                offset: ptr_offset,
            } => {
                let alloc_id = prov.alloc_id();
                match tcx.global_alloc(alloc_id) {
                    GlobalAlloc::Memory(target) => {
                        let target = target.inner();
                        check_const_memory(target)?;
                        ConstTree::Reference(Box::new(self.const_tree(
                            target,
                            ptr_offset,
                            concrete_ty,
                            depth,
                        )?))
                    }
                    GlobalAlloc::Static(def_id) => {
                        if let Some(target) = nested_static_memory(tcx, def_id) {
                            let target = target?;
                            let target = target.inner();
                            check_const_memory(target)?;
                            ConstTree::Reference(Box::new(self.const_tree(
                                target,
                                ptr_offset,
                                concrete_ty,
                                depth,
                            )?))
                        } else {
                            self.static_pointer_const_tree(def_id, ptr_offset, concrete_ty, ty)?
                        }
                    }
                    _ => {
                        return Err(EncodeDecline::WideGlobalPointerConstant { ty: type_name(ty) });
                    }
                }
            }
        };
        Ok(ConstTree::Dyn {
            data: Box::new(data),
            concrete,
            vtable,
        })
    }

    fn static_ref(&mut self, definition: DefId) -> StaticRef {
        let name = self.types.namer.static_name(definition);
        StaticRef {
            definition: definition_id(self.tcx(), definition),
            link_name: self.types.str(name.as_str()),
        }
    }

    /// Resolves a pointer constant into `static` `def_id` at `offset` for target type `pointee`,
    /// returning `ConstTree::Global` for the whole static, `ConstTree::StaticField` for a valid
    /// struct/tuple/array projection, or declining fail-closed otherwise.
    fn static_pointer_const_tree(
        &mut self,
        def_id: DefId,
        offset: Size,
        pointee: Ty<'tcx>,
        outer_ty: Ty<'tcx>,
    ) -> Result<ConstTree, EncodeDecline> {
        let tcx = self.tcx();
        if !matches!(tcx.def_kind(def_id), DefKind::Static { nested: false, .. })
            || tcx.is_foreign_item(def_id)
        {
            return Err(EncodeDecline::StaticSubPointerConstant {
                ty: type_name(outer_ty),
            });
        }
        let namer = self.types.namer;
        let Some(path) = crate::const_raw::resolve_static_path(
            tcx,
            namer,
            self.types.interns_mut(),
            def_id,
            offset,
            pointee,
        ) else {
            return Err(EncodeDecline::StaticSubPointerConstant {
                ty: type_name(outer_ty),
            });
        };
        let target = self.static_ref(def_id);
        match NonEmpty::from_vec(path) {
            None => Ok(ConstTree::Global {
                target: GlobalReference::Static(target),
                offset: 0,
            }),
            Some(path) => Ok(ConstTree::StaticField { target, path }),
        }
    }

    fn static_slice_const_tree(
        &mut self,
        def_id: DefId,
        offset: Size,
        element_ty: Ty<'tcx>,
        length: u64,
        outer_ty: Ty<'tcx>,
    ) -> Result<ConstTree, EncodeDecline> {
        let tcx = self.tcx();
        if !matches!(tcx.def_kind(def_id), DefKind::Static { nested: false, .. })
            || tcx.is_foreign_item(def_id)
        {
            return Err(EncodeDecline::StaticSubPointerConstant {
                ty: type_name(outer_ty),
            });
        }
        let namer = self.types.namer;
        let Some((path, start)) = crate::const_raw::resolve_static_slice(
            tcx,
            namer,
            self.types.interns_mut(),
            def_id,
            offset,
            element_ty,
            length,
        ) else {
            return Err(EncodeDecline::StaticSubPointerConstant {
                ty: type_name(outer_ty),
            });
        };
        let target = self.static_ref(def_id);
        Ok(ConstTree::StaticSlice {
            target,
            path,
            start,
            length,
        })
    }

    fn global_reference(&mut self, allocation: AllocId) -> Result<GlobalReference, EncodeDecline> {
        let tcx = self.tcx();
        Ok(match tcx.global_alloc(allocation) {
            GlobalAlloc::Function { instance } => {
                GlobalReference::Function(self.direct_item(instance))
            }
            GlobalAlloc::Static(definition) => GlobalReference::Static(self.static_ref(definition)),
            GlobalAlloc::TypeId { ty } => GlobalReference::Type(self.type_id(ty)?),
            GlobalAlloc::Memory(_) => return Err(EncodeDecline::AnonymousPointerConstant),
            GlobalAlloc::VTable(..) => return Err(EncodeDecline::VtablePointerConstantYet),
        })
    }
}

fn is_nested_static(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    matches!(tcx.def_kind(def_id), DefKind::Static { nested: true, .. })
}

/// If `def_id` is a compiler-synthesized nested static allocation
/// (`DefKind::Static { nested: true, .. }`, such as the backing array of
/// `static S: &[T] = &[...]`), returns its evaluated immutable allocation.
///
/// Nested statics have no HIR node, so `tcx.type_of(def_id)` panics (ICEs);
/// decoding immutable nested statics as anonymous constant memory avoids the
/// ICE and preserves the referenced value at the caller's known pointee type.
fn nested_static_memory<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
) -> Option<Result<ConstAllocation<'tcx>, EncodeDecline>> {
    let DefKind::Static {
        nested: true,
        mutability,
        ..
    } = tcx.def_kind(def_id)
    else {
        return None;
    };
    if mutability == rustc_hir::Mutability::Mut {
        return Some(Err(EncodeDecline::MutableConstantMemory));
    }
    Some(
        tcx.eval_static_initializer(def_id)
            .map_err(|_| EncodeDecline::ConstantEvaluation {
                ty: with_no_trimmed_paths!(tcx.def_path_str(def_id)),
            }),
    )
}

fn global_memory<'tcx>(
    tcx: TyCtxt<'tcx>,
    alloc_id: AllocId,
) -> Option<Result<ConstAllocation<'tcx>, EncodeDecline>> {
    match tcx.global_alloc(alloc_id) {
        GlobalAlloc::Memory(allocation) => Some(Ok(allocation)),
        GlobalAlloc::Static(def_id) => nested_static_memory(tcx, def_id),
        _ => None,
    }
}

fn scalar_width(size: Size, ty: Ty<'_>) -> Result<IntWidth, EncodeDecline> {
    u8::try_from(size.bytes())
        .ok()
        .and_then(IntWidth::from_bytes)
        .ok_or_else(|| EncodeDecline::ConstantUnencodable { ty: type_name(ty) })
}

fn check_const_memory(allocation: &Allocation) -> Result<(), EncodeDecline> {
    if allocation.mutability != mir::Mutability::Not {
        return Err(EncodeDecline::MutableConstantMemory);
    }
    if allocation.len() as u64 > MAX_CONST_MEMORY_BYTES {
        return Err(EncodeDecline::ConstantMemoryTooLarge);
    }
    Ok(())
}
