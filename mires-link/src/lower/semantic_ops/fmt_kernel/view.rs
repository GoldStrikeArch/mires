//! Read-only SSA def-chasing view and stdlib formatter path classification.

use std::collections::BTreeMap;

use crate::item::{JsName, LinkItem};
use crate::jir::interns::Interns;
use crate::jir::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, Root, ValueId};
use crate::jir::semantic::{CastKind, ConstTree, DropGlue};
use crate::jir::types::{
    AdtKind, FieldKey, FloatWidth, IntWidth, RepresentationCandidate, TypeId, TypeKind, TypeTable,
    VariantIdx,
};

use super::template::{
    decode_const_from_str_arguments, decode_const_single_literal_template,
    decode_from_str_template, decode_odd_from_str_len, decode_single_literal_template_inner,
    is_arguments_struct_ty, tree_bytes,
};
use super::{ArgFormat, DisplayKind};

/// A read-only view of one function for the def chases, shared by the planner and the emitter.
pub(crate) struct View<'a> {
    pub func: &'a Func,
    pub table: &'a TypeTable,
    pub interns: &'a Interns,
    defs: BTreeMap<ValueId, (RBlockId, usize)>,
}

impl<'a> View<'a> {
    pub fn new(func: &'a Func, table: &'a TypeTable, interns: &'a Interns) -> View<'a> {
        let mut defs = BTreeMap::new();
        for (b, block) in func.blocks.iter_enumerated() {
            for (i, op) in block.all_ops().enumerate() {
                if let Some(result) = op.result {
                    defs.insert(result, (b, i));
                }
            }
        }
        View {
            func,
            table,
            interns,
            defs,
        }
    }

    pub(super) fn def(&self, v: ValueId) -> Option<&'a Op> {
        let (b, i) = *self.defs.get(&v)?;
        self.func.blocks[b].op(i)
    }

    pub(super) fn def_at(&self, v: ValueId) -> Option<(RBlockId, usize)> {
        self.defs.get(&v).copied()
    }

    pub(super) fn ty(&self, v: ValueId) -> Option<TypeId> {
        self.func.ty(v)
    }

    pub(super) fn kind_of(&self, ty: TypeId) -> Option<&'a TypeKind> {
        self.table.get(ty).map(|descriptor| &descriptor.kind)
    }

    /// Through `Copy`/`Move` renames to the value they read.
    pub(super) fn chase_copies(&self, v: ValueId) -> ValueId {
        let mut at = v;
        loop {
            match self.def(at).map(|op| &op.kind) {
                Some(OpKind::Copy(inner) | OpKind::Move(inner)) => at = *inner,
                _ => return at,
            }
        }
    }

    /// Through `Copy`/`Move` and `Field`-of-`Aggregate` (the transparent `Argument` wrapper) to
    /// the underlying value.
    fn chase_ref(&self, v: ValueId) -> ValueId {
        let mut at = v;
        loop {
            match self.def(at).map(|op| &op.kind) {
                Some(OpKind::Copy(inner) | OpKind::Move(inner)) => at = *inner,
                Some(OpKind::Field {
                    base,
                    variant: None,
                    field,
                }) => {
                    let base = self.chase_copies(*base);
                    match self.def(base).map(|op| &op.kind) {
                        Some(OpKind::Aggregate {
                            fields,
                            active_field: None,
                            ..
                        }) if (*field as usize) < fields.len() => at = fields[*field as usize],
                        _ => return at,
                    }
                }
                _ => return at,
            }
        }
    }

    /// Whether `ty` is a single-field struct wrapper (such as `NonNull<T>`).
    ///
    /// Inspects `ty` directly without `table.peeled(ty)` because transparent single-field wrappers
    /// peel to their inner field type (`*const T`, `ArgumentType`, etc.).
    pub(super) fn is_single_field_struct(&self, ty: TypeId) -> bool {
        matches!(
            self.kind_of(ty),
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            }) if fields.len() == 1
        )
    }

    /// The constant bytes a template operand bottoms out in, together with the root `Const`
    /// (or byte-array `Aggregate`) value holding them.
    pub(super) fn const_bytes_root(&self, v: ValueId) -> Option<(ValueId, Vec<u8>)> {
        match self.def(v).map(|op| &op.kind)? {
            OpKind::Const(tree) => Some((v, tree_bytes(tree, self.interns)?)),
            OpKind::Copy(inner) | OpKind::Move(inner) => self.const_bytes_root(*inner),
            OpKind::BorrowView {
                root: Root::Value(inner),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(inner),
                path,
                ..
            } if is_borrow_or_reborrow(path) => self.const_bytes_root(*inner),
            OpKind::Cast {
                kind:
                    CastKind::Transmute
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Subtype,
                v: inner,
                ..
            } => self.const_bytes_root(*inner),
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            } => {
                if fields.len() == 1 && self.is_single_field_struct(*ty) {
                    return self.const_bytes_root(fields[0]);
                }
                let bytes: Option<Vec<u8>> = fields
                    .iter()
                    .map(|field| match self.def(*field).map(|op| &op.kind) {
                        Some(OpKind::Const(ConstTree::Scalar {
                            bits,
                            width: IntWidth::W8,
                        })) => u8::try_from(*bits).ok(),
                        _ => None,
                    })
                    .collect();
                Some((v, bytes?))
            }
            _ => None,
        }
    }

    /// The constant bytes a template operand bottoms out in.
    pub(super) fn const_bytes(&self, v: ValueId) -> Option<Vec<u8>> {
        self.const_bytes_root(v).map(|(_, bytes)| bytes)
    }

    /// The element values of the argument-list operand: `&[new_display; N]` (or MIR-inlined
    /// `NonNull<Argument>` transmuted from `&[Argument; N]`) chased to its array aggregate.
    /// Returns the chain values crossed, for the use-once check.
    pub(super) fn list_elements(&self, v: ValueId) -> Option<(Vec<ValueId>, Vec<ValueId>)> {
        let (elems, spine, cells) = self.list_elements_with_cells(v)?;
        cells.is_empty().then_some((elems, spine))
    }

    /// Like [`Self::list_elements`], also chasing through a single-store, single-borrow `Cell`
    /// (such as a loop-body `[Argument; N]` temporary in `-O0` MIR) and returning any such cells
    /// so `commit` can sweep their dead `CellStore` once `BorrowView` is removed.
    pub(super) fn list_elements_with_cells(
        &self,
        v: ValueId,
    ) -> Option<(Vec<ValueId>, Vec<ValueId>, Vec<CellId>)> {
        let mut spine = Vec::new();
        let mut dead_cells = Vec::new();
        let mut at = v;
        loop {
            spine.push(at);
            match self.def(at).map(|op| &op.kind)? {
                OpKind::Copy(inner) | OpKind::Move(inner) => at = *inner,
                OpKind::BorrowView {
                    root: Root::Value(inner),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(inner),
                    path,
                    ..
                } if is_borrow_or_reborrow(path) => at = *inner,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path,
                    mutable: false,
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    path,
                    mutable: false,
                } if is_borrow_or_reborrow(path) => {
                    let stored = self.unique_cell_store_for_single_borrow(*cell, at)?;
                    dead_cells.push(*cell);
                    at = stored;
                }
                OpKind::Cast {
                    kind:
                        CastKind::Transmute
                        | CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Subtype,
                    v: inner,
                    ..
                } => at = *inner,
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                } => {
                    if fields.len() == 1 && self.is_single_field_struct(*ty) {
                        at = fields[0];
                        continue;
                    }
                    return Some((fields.clone(), spine, dead_cells));
                }
                OpKind::Const(tree) => {
                    // The empty argument list of `format!("literal")` is a constant. Note that
                    // `ConstTree::Scalar` (used by `Arguments::from_str` for `(len << 1) | 1`)
                    // is intentionally rejected here.
                    let empty = match tree {
                        ConstTree::Aggregate(elements) | ConstTree::Slice(elements) => {
                            elements.is_empty()
                        }
                        ConstTree::SliceAddress { length: 0, .. } => true,
                        ConstTree::Reference(inner) => {
                            matches!(
                                inner.as_ref(),
                                ConstTree::Aggregate(e) | ConstTree::Slice(e) if e.is_empty()
                            ) || matches!(
                                inner.as_ref(),
                                ConstTree::Unit | ConstTree::SliceAddress { length: 0, .. }
                            )
                        }
                        ConstTree::Unit => true,
                        _ => false,
                    };
                    return empty.then(|| (Vec::new(), spine, dead_cells));
                }
                _ => return None,
            }
        }
    }

    /// If `cell` has exactly one `CellStore { cell, v }` in `self.func`, is read solely by the
    /// single immutable `BorrowView`/`RawView` defining `borrow_val` in the same block strictly
    /// after that store, and has no other loads, borrows, raw views, or non-`None` drops, returns
    /// the stored value `v`.
    fn unique_cell_store_for_single_borrow(
        &self,
        cell: CellId,
        borrow_val: ValueId,
    ) -> Option<ValueId> {
        let mut store: Option<(RBlockId, usize, ValueId)> = None;
        let mut borrow_loc: Option<(RBlockId, usize)> = None;
        for (b, block) in self.func.blocks.iter_enumerated() {
            for (i, op) in block.all_ops().enumerate() {
                match &op.kind {
                    OpKind::CellAlloc(c) if *c == cell => {}
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue: DropGlue::None,
                        ..
                    } if *c == cell => {}
                    OpKind::CellStore { cell: c, v } if *c == cell => {
                        if store.is_some() || i == block.plain_ops.len() {
                            return None;
                        }
                        store = Some((b, i, *v));
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        mutable: false,
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        path,
                        mutable: false,
                    } if *c == cell => {
                        if borrow_loc.is_some()
                            || op.result != Some(borrow_val)
                            || !is_borrow_or_reborrow(path)
                            || i == block.plain_ops.len()
                        {
                            return None;
                        }
                        borrow_loc = Some((b, i));
                    }
                    OpKind::CellLoad(c) if *c == cell => return None,
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } if *c == cell => return None,
                    _ => {}
                }
            }
        }
        let (sb, si, stored_v) = store?;
        let (bb, bi) = borrow_loc?;
        (sb == bb && si < bi).then_some(stored_v)
    }

    /// Recognizes a MIR-inlined `core::fmt::Arguments { template, args }` struct aggregate,
    /// returning `(template_val, args_val)`. Fails closed if the struct shape or field names
    /// do not match rustc 1.99's `core::fmt::Arguments` layout.
    pub(super) fn inlined_arguments_parts(&self, op: &Op) -> Option<(ValueId, ValueId)> {
        let OpKind::Aggregate {
            ty,
            variant: 0,
            active_field: None,
            fields,
        } = &op.kind
        else {
            return None;
        };
        let [template, list] = fields.as_slice() else {
            return None;
        };
        if !is_arguments_struct_ty(self.table, self.interns, *ty) {
            return None;
        }
        Some((*template, *list))
    }

    pub(super) fn const_from_str_arguments(&self, v: ValueId) -> Option<String> {
        let root = self.chase_copies(v);
        let ty = self.ty(root)?;
        if !is_arguments_struct_ty(self.table, self.interns, ty) {
            return None;
        }
        let OpKind::Const(tree) = &self.def(root)?.kind else {
            return None;
        };
        decode_const_from_str_arguments(tree, self.interns)
    }

    pub(super) fn const_from_str_pair(&self, tpl: ValueId, len: ValueId) -> Option<String> {
        let len_root = self.chase_copies(len);
        let OpKind::Const(len_tree) = &self.def(len_root)?.kind else {
            return None;
        };
        let byte_len = decode_odd_from_str_len(len_tree)?;
        let tpl_root = self.chase_copies(tpl);
        let OpKind::Const(tpl_tree) = &self.def(tpl_root)?.kind else {
            return None;
        };
        decode_from_str_template(tpl_tree, byte_len, self.interns)
    }

    pub(super) fn const_single_literal_template(&self, v: ValueId) -> Option<String> {
        let root = self.chase_copies(v);
        match &self.def(root)?.kind {
            OpKind::Const(tree) => decode_const_single_literal_template(tree, self.interns),
            _ => {
                let bytes = self.const_bytes(root)?;
                decode_single_literal_template_inner(&bytes, false)
            }
        }
    }

    /// Recognizes a MIR-inlined `core::fmt::rt::Argument { ty: ArgumentType::Placeholder {
    /// value, formatter, _lifetime } }` aggregate chain, returning `(format, reference_val,
    /// formatter_self)`. Fails closed on `ArgumentType::Count`, unknown/Debug formatters, or
    /// any unexpected field layout.
    pub(super) fn inlined_argument_parts(
        &self,
        op: &Op,
        link_table: &BTreeMap<JsName, LinkItem>,
        items: &crate::lower::js::host::ItemIndex,
    ) -> Option<(ArgFormat, ValueId, InlinedFormatterSelf)> {
        let OpKind::Aggregate {
            ty: arg_ty,
            variant: 0,
            active_field: None,
            fields: arg_fields,
        } = &op.kind
        else {
            return None;
        };
        let [ty_val] = arg_fields.as_slice() else {
            return None;
        };
        let TypeKind::Adt {
            kind:
                AdtKind::Struct {
                    fields: arg_sfields,
                    ..
                },
            ..
        } = self.kind_of(*arg_ty)?
        else {
            return None;
        };
        let [arg_field] = arg_sfields.as_slice() else {
            return None;
        };
        if !matches!(arg_field.key, FieldKey::Transparent)
            && field_name(self.interns, arg_field.key) != Some("ty")
        {
            return None;
        }

        let ph_op = self.def(self.chase_copies(*ty_val))?;
        let OpKind::Aggregate {
            ty: ph_ty,
            variant,
            active_field: None,
            fields: ph_fields,
        } = &ph_op.kind
        else {
            return None;
        };
        let TypeKind::Adt {
            kind:
                AdtKind::Enum {
                    variants: ph_variants,
                    ..
                },
            ..
        } = self.kind_of(self.table.peeled(*ph_ty))?
        else {
            return None;
        };
        let ph_variant = ph_variants.get(VariantIdx(*variant))?;
        if self.interns.str(ph_variant.name) != Some("Placeholder")
            || ph_fields.len() != ph_variant.fields.len()
        {
            return None;
        }

        let mut value_idx = None;
        let mut formatter_idx = None;
        for (idx, field) in ph_variant.fields.iter().enumerate() {
            match field_name(self.interns, field.key) {
                Some("value") => value_idx = Some(idx),
                Some("formatter") => formatter_idx = Some(idx),
                _ => {
                    // Only ZST markers like `_lifetime: PhantomData<&'a ()>` may accompany
                    // `value` and `formatter`.
                    if !self.table.get(field.ty).is_some_and(|d| d.layout.is_zst()) {
                        return None;
                    }
                }
            }
        }
        let value_val = ph_fields[value_idx?];
        let formatter_val = ph_fields[formatter_idx?];
        let reference = self.peel_placeholder_reference(value_val)?;
        let (format, self_ty) =
            self.classify_inlined_formatter(formatter_val, link_table, items)?;
        Some((format, reference, self_ty))
    }

    /// Peels a `Placeholder.value` (`NonNull<()>`) operand back to the shared `&T` reference (or
    /// direct immutable `&raw const local` `RawView`) that `NonNull::from_ref` erased.
    fn peel_placeholder_reference(&self, v: ValueId) -> Option<ValueId> {
        let mut at = v;
        for _ in 0..16 {
            if matches!(
                self.ty(at).and_then(|ty| self.kind_of(ty)),
                Some(TypeKind::Reference { mutable: false, .. })
            ) {
                return Some(at);
            }
            match self.def(at).map(|op| &op.kind)? {
                OpKind::Copy(inner) | OpKind::Move(inner) => at = *inner,
                OpKind::Cast {
                    kind:
                        CastKind::Transmute
                        | CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Subtype,
                    v: inner,
                    ..
                } => at = *inner,
                OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                } if fields.len() == 1 && self.is_single_field_struct(*ty) => {
                    at = fields[0];
                }
                OpKind::RawView {
                    root: Root::Value(inner),
                    path,
                    mutable: false,
                } if matches!(path.as_slice(), [Proj::Deref]) => {
                    at = *inner;
                }
                OpKind::RawView { mutable: false, .. } => {
                    return Some(at);
                }
                _ => return None,
            }
        }
        None
    }

    /// Verifies a `Placeholder.formatter` function-pointer operand resolves to a known stdlib
    /// `<T as core::fmt::{Display, LowerHex, UpperHex}>::fmt` item, failing closed on `Debug`,
    /// custom user formatters, or indirect/unresolvable function pointers.
    fn classify_inlined_formatter(
        &self,
        v: ValueId,
        link_table: &BTreeMap<JsName, LinkItem>,
        items: &crate::lower::js::host::ItemIndex,
    ) -> Option<(ArgFormat, InlinedFormatterSelf)> {
        let mut at = v;
        for _ in 0..16 {
            let peeled = self.table.peeled(self.ty(at)?);
            if let Some(TypeKind::FnDef {
                instance: Some(instance),
                ..
            }) = self.kind_of(peeled)
            {
                let link_name = self.interns.str(instance.link_name)?;
                let link_item = link_table.get(link_name)?;
                let is_core = items.get(&instance.item).is_none_or(|entry| entry.is_core);
                let is_alloc = link_name.starts_with("alloc$");
                return parse_stdlib_formatter_debug_path(&link_item.debug_path, is_core, is_alloc);
            }
            match self.def(at).map(|op| &op.kind)? {
                OpKind::Copy(inner) | OpKind::Move(inner) => at = *inner,
                OpKind::Cast {
                    kind:
                        CastKind::Transmute
                        | CastKind::PointerCoercion
                        | CastKind::FnPtrToPtr
                        | CastKind::PtrToPtr
                        | CastKind::Subtype,
                    v: inner,
                    ..
                } => at = *inner,
                _ => return None,
            }
        }
        None
    }

    /// The display source of a `new_display` reference operand: the borrowed place, extended by
    /// a deref per intermediate reference, and the proven display kind.
    pub(super) fn display_source(
        &self,
        reference: ValueId,
    ) -> Option<(Root, Vec<Proj>, DisplayKind)> {
        let reference = self.chase_ref(reference);
        let (pointee, root, mut path) = match *self.kind_of(self.ty(reference)?)? {
            TypeKind::Reference {
                pointee,
                mutable: false,
            } => {
                let (root, path) = match self.def(reference).map(|op| &op.kind) {
                    Some(OpKind::BorrowView {
                        root,
                        path,
                        mutable: false,
                    }) => (*root, path.clone()),
                    _ => (Root::Value(reference), vec![Proj::Deref]),
                };
                (pointee, root, path)
            }
            TypeKind::RawPointer {
                pointee,
                mutable: false,
            } => {
                let Some(OpKind::RawView {
                    root,
                    path,
                    mutable: false,
                }) = self.def(reference).map(|op| &op.kind)
                else {
                    return None;
                };
                (pointee, *root, path.clone())
            }
            _ => return None,
        };
        let mut ty = pointee;
        loop {
            let descriptor = self.table.get(ty)?;
            match &descriptor.kind {
                TypeKind::Integer { signed, width } => {
                    return Some((
                        root,
                        path,
                        DisplayKind::Integer {
                            signed: *signed,
                            bits: width.bits(),
                        },
                    ));
                }
                TypeKind::Bool => return Some((root, path, DisplayKind::Bool)),
                TypeKind::Char => return Some((root, path, DisplayKind::Char)),
                TypeKind::Float(FloatWidth::F64) => return Some((root, path, DisplayKind::F64)),
                TypeKind::Float(FloatWidth::F32) => return Some((root, path, DisplayKind::F32)),
                // The place holds the `str` (or the `&str` one deref up): reading it is the host
                // string when reached through a shared `&str`, NOT when dereferencing a `FatSlice`
                // `str` pointer (`&mut str`, `*const str`, `*mut str`, `NonNull<str>`, `Box<str>`).
                TypeKind::Str => {
                    if self.derefs_mut_str(root, &path) {
                        return None;
                    }
                    return Some((root, path, DisplayKind::Str));
                }
                TypeKind::Reference {
                    pointee: inner,
                    mutable: false,
                } => {
                    if matches!(self.kind_of(*inner)?, TypeKind::Str) {
                        return Some((root, path, DisplayKind::Str));
                    }
                    path.push(Proj::Deref);
                    ty = *inner;
                }
                TypeKind::Adt { .. }
                    if descriptor.candidate() == RepresentationCandidate::String =>
                {
                    return Some((root, path, DisplayKind::String));
                }
                _ => return None,
            }
        }
    }

    /// Whether walking `(root, path)` reaches `str` by dereferencing a `FatSlice` `str` pointer
    /// (`&mut str` or any raw `str` pointer `*const str` / `*mut str` / `NonNull<str>` / `Box<str>`).
    fn derefs_mut_str(&self, root: Root, path: &[Proj]) -> bool {
        let mut ty = match root {
            Root::Value(v) => match self.ty(v) {
                Some(ty) => ty,
                None => return true,
            },
            Root::Cell(cell) => match self.func.cells.get(cell) {
                Some(c) => c.ty,
                None => return true,
            },
        };
        for proj in path {
            match proj {
                Proj::Deref => match self.kind_of(ty) {
                    Some(TypeKind::Reference { pointee, mutable }) => {
                        if *mutable && matches!(self.kind_of(*pointee), Some(TypeKind::Str)) {
                            return true;
                        }
                        ty = *pointee;
                    }
                    Some(TypeKind::RawPointer { pointee, .. }) => {
                        if matches!(self.kind_of(*pointee), Some(TypeKind::Str)) {
                            return true;
                        }
                        ty = *pointee;
                    }
                    _ => return true,
                },
                Proj::Field { ty: field_ty, .. } => ty = *field_ty,
                Proj::Downcast { .. } => {}
                _ => return false,
            }
        }
        false
    }
}

pub(super) fn field_name(interns: &Interns, key: FieldKey) -> Option<&str> {
    match key {
        FieldKey::Name(id) => interns.str(id),
        FieldKey::Index(_) | FieldKey::Transparent => None,
    }
}

/// The `Self` type proven on a MIR-inlined `Placeholder.formatter` `<Self as Trait>::fmt` item.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum InlinedFormatterSelf {
    Integer {
        signed: bool,
        bits: Option<u32>,
    },
    Bool,
    Char,
    Str,
    F32,
    F64,
    String,
    /// Core's blanket `impl<T: Display/Hex + ?Sized> Trait for &T` / `&mut T`, which delegates
    /// directly to `T`'s impl (validated separately by `View::display_source`).
    BlanketRef,
}

impl InlinedFormatterSelf {
    pub(super) fn matches(self, kind: DisplayKind) -> bool {
        match (self, kind) {
            (
                InlinedFormatterSelf::Integer {
                    signed: s0,
                    bits: Some(b0),
                },
                DisplayKind::Integer {
                    signed: s1,
                    bits: b1,
                },
            ) => s0 == s1 && b0 == b1,
            (
                InlinedFormatterSelf::Integer {
                    signed: s0,
                    bits: None,
                },
                DisplayKind::Integer {
                    signed: s1,
                    bits: b1 @ (32 | 64),
                },
            ) => s0 == s1 && (b1 == 32 || b1 == 64),
            (InlinedFormatterSelf::Bool, DisplayKind::Bool)
            | (InlinedFormatterSelf::Char, DisplayKind::Char)
            | (InlinedFormatterSelf::Str, DisplayKind::Str)
            | (InlinedFormatterSelf::F32, DisplayKind::F32)
            | (InlinedFormatterSelf::F64, DisplayKind::F64)
            | (InlinedFormatterSelf::String, DisplayKind::String)
            | (InlinedFormatterSelf::BlanketRef, _) => true,
            _ => false,
        }
    }
}

/// Strictly parses a rustc `def_path_str` of a MIR-inlined `core::fmt` formatter function
/// (`<Self as core::fmt::{Display, LowerHex, UpperHex}>::fmt`, `<Self as fmt::...>::fmt`, or
/// `<impl fmt::{Display, LowerHex, UpperHex} for Self>::fmt`). Fails closed on `Debug`, `Octal`,
/// `Binary`, `Pointer`, `LowerExp`, `UpperExp`, user traits, or user types.
pub(super) fn parse_stdlib_formatter_debug_path(
    debug_path: &str,
    is_core: bool,
    is_alloc: bool,
) -> Option<(ArgFormat, InlinedFormatterSelf)> {
    let trimmed = if is_core {
        [
            "core::fmt::num::imp::",
            "std::fmt::num::imp::",
            "fmt::num::imp::",
            "core::fmt::num::",
            "std::fmt::num::",
            "fmt::num::",
            "core::fmt::float::",
            "std::fmt::float::",
            "fmt::float::",
            "core::fmt::",
            "std::fmt::",
            "fmt::",
        ]
        .iter()
        .find_map(|prefix| debug_path.strip_prefix(prefix))
        .unwrap_or(debug_path)
    } else {
        debug_path
    };
    let body = trimmed.strip_prefix('<')?.strip_suffix(">::fmt")?;
    let (raw_self, raw_trait) = if let Some(rest) = body.strip_prefix("impl ") {
        let (tr, ty) = rest.split_once(" for ")?;
        (ty, tr.trim())
    } else {
        let (ty, tr) = body.split_once(" as ")?;
        (ty, tr.trim())
    };
    let format = match raw_trait {
        "core::fmt::Display" | "std::fmt::Display" => ArgFormat::Display,
        "core::fmt::LowerHex" | "std::fmt::LowerHex" => ArgFormat::LowerHex,
        "core::fmt::UpperHex" | "std::fmt::UpperHex" => ArgFormat::UpperHex,
        "fmt::Display" if is_core => ArgFormat::Display,
        "fmt::LowerHex" if is_core => ArgFormat::LowerHex,
        "fmt::UpperHex" if is_core => ArgFormat::UpperHex,
        _ => return None,
    };
    let mut self_ty = raw_self.trim();
    let mut had_ref = false;
    while let Some(rest) = self_ty.strip_prefix('&') {
        had_ref = true;
        let rest = rest.trim_start();
        let rest = if rest.starts_with('\'') {
            rest.split_once(' ')
                .map_or(rest, |(_, tail)| tail)
                .trim_start()
        } else {
            rest
        };
        self_ty = rest.strip_prefix("mut ").unwrap_or(rest).trim_start();
    }
    let kind = match self_ty {
        "str" => InlinedFormatterSelf::Str,
        "bool" => InlinedFormatterSelf::Bool,
        "char" => InlinedFormatterSelf::Char,
        "f32" => InlinedFormatterSelf::F32,
        "f64" => InlinedFormatterSelf::F64,
        "i8" => InlinedFormatterSelf::Integer {
            signed: true,
            bits: Some(8),
        },
        "i16" => InlinedFormatterSelf::Integer {
            signed: true,
            bits: Some(16),
        },
        "i32" => InlinedFormatterSelf::Integer {
            signed: true,
            bits: Some(32),
        },
        "i64" => InlinedFormatterSelf::Integer {
            signed: true,
            bits: Some(64),
        },
        "i128" => InlinedFormatterSelf::Integer {
            signed: true,
            bits: Some(128),
        },
        "isize" => InlinedFormatterSelf::Integer {
            signed: true,
            bits: None,
        },
        "u8" => InlinedFormatterSelf::Integer {
            signed: false,
            bits: Some(8),
        },
        "u16" => InlinedFormatterSelf::Integer {
            signed: false,
            bits: Some(16),
        },
        "u32" => InlinedFormatterSelf::Integer {
            signed: false,
            bits: Some(32),
        },
        "u64" => InlinedFormatterSelf::Integer {
            signed: false,
            bits: Some(64),
        },
        "u128" => InlinedFormatterSelf::Integer {
            signed: false,
            bits: Some(128),
        },
        "usize" => InlinedFormatterSelf::Integer {
            signed: false,
            bits: None,
        },
        "alloc::string::String" | "std::string::String" => InlinedFormatterSelf::String,
        "string::String" if is_alloc => InlinedFormatterSelf::String,
        "T" if had_ref && is_core => InlinedFormatterSelf::BlanketRef,
        _ => return None,
    };
    Some((format, kind))
}

/// MIR simplification can erase `&*v`. For reference arguments, both forms
/// point at the same template or argument list.
pub(super) fn is_borrow_or_reborrow(path: &[Proj]) -> bool {
    matches!(path, [] | [Proj::Deref])
}
