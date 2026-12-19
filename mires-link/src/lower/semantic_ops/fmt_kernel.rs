//! The call-site format kernel: recognition and inline emission of proven `format_args!` sites.
//!
//! A *site* is a consumer call — the linked `alloc::fmt::format` item
//! ([`StandardOperation::FormatArgsToString`]) or the exact `String::write_fmt` op
//! ([`StandardOperation::StringFmtWriteFmt`]) — whose `Arguments` operand is built in the same
//! function by the linked `Arguments::new` item from a constant template and an array of linked
//! `Argument::new_display` calls over proven default-`Display` values. Identity is exact, never
//! shape: every callee resolves through the linked body's `BodySemantic::Standard` tag
//! ([`analyze`]'s resolver), so a user function with the same signature is never mistaken for
//! format machinery (`OPTIMIZER.md`: "the kernel inlines a format site only on exact identity").
//!
//! The planner ([`crate::plan::representation`]) runs [`analyze`] over each pre-commit `Func`:
//! a proven site frees the consumer's edges to the machinery items, prices the machinery the
//! commit would drop, and — when the destination labels native — **marks** the site in band by
//! committing carriers onto the constructor calls' results (`Arguments::new` → the concatenated
//! [`Carrier::FmtKernel`]; each `Argument::new_display` → the argument's host text; each single-use
//! rename between those results and their consumers, [`Site::renames`], → the mark of the value
//! it renames). The marks travel
//! with the `Func` through phase C's optimizer, so [`intercept`] — the emission hook in
//! `lower/js/call/` — needs no side table: a marked constructor call lowers to its text, the
//! consumer call to the concatenation in the native `String` layout, and an *unmarked* machinery
//! call stays a plain call to the baseline item. A marked call the emitter can no longer prove
//! is a `Decline`, never a generic emission — the lane retry then prints the baseline program.
//!
//! Preservation invariants: a producer call feeding a template keeps its emission (only
//! the constructor apparatus is recognized, and every recognized value must be used exactly once
//! along the spine, so a value the rest of the function reads keeps its baseline meaning); a
//! `String` display argument needs a planned native representation, not a runtime test; an
//! identity-proven `format!` machinery call the pipeline cannot prove declines the whole item's
//! format commit ([`Analysis::sites`] comes back empty), so nothing is elided out from under it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use mires_runtime::rt_helper::ShimHelper;

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    Carrier, Func, Op, OpKind, PassResult, Proj, RBlockId, RCallee, Root, ThrowingOpKind,
    ThrowingOpMut, ValueDef, ValueId,
};
use crate::jir::semantic::{
    Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, ItemId, StandardOperation,
    VtableBody, VtableMethod,
};
use crate::jir::types::{
    AdtKind, EnumTagLayout, FieldKey, FloatWidth, RepresentationCandidate, TypeId, TypeKind,
    TypeTable,
};
use crate::jsast::{self, BinOp, Expr, Stmt};
use mires_object::jir::summary::THIN_SUMMARY_FORMAT;

use super::{type_get, SemanticDecline};

/// The operations the kernel consumes or elides at a call site.
pub(crate) fn is_format_machinery(operation: StandardOperation) -> bool {
    matches!(
        operation,
        StandardOperation::FormatArgsNew
            | StandardOperation::FormatArgumentNewDisplay
            | StandardOperation::FormatArgumentNewLowerHex
            | StandardOperation::FormatArgumentNewUpperHex
            | StandardOperation::FormatArgsToString
            | StandardOperation::StringFmtWriteFmt
    )
}

/// Concatenate static template pieces with already-lowered argument texts.
pub(crate) fn concat_format_pieces_with_bytes(
    pieces: &[String],
    texts: &[Expr],
    byte_strings: bool,
) -> Expr {
    let mut parts = Vec::new();
    for (index, piece) in pieces.iter().enumerate() {
        if !piece.is_empty() {
            let lit = if byte_strings {
                jsast::string(crate::lower::bstr::byte_string(piece))
            } else {
                jsast::string(piece)
            };
            parts.push(lit);
        }
        if let Some(text) = texts.get(index) {
            parts.push(text.clone());
        }
    }
    parts
        .into_iter()
        .reduce(|left, right| jsast::binary(BinOp::Add, left, right))
        .unwrap_or_else(|| jsast::string(""))
}

/// Proves the return type is the canonical `Result<(), fmt::Error>` and spells its `Ok` value.
pub(crate) fn write_ok_expr(
    table: &TypeTable,
    interns: &Interns,
    result: TypeId,
) -> Result<Expr, SemanticDecline> {
    let (tag, key) = write_ok_variant(table, interns, result)?;
    if let Some(expr) = crate::lower::js::value::enum_value(
        table,
        interns,
        result,
        0,
        vec![(key.clone(), jsast::undefined())],
    ) {
        return Ok(expr);
    }
    Ok(jsast::object(vec![
        ("TAG".to_owned(), jsast::string(&tag)),
        (key, jsast::undefined()),
    ]))
}

fn write_ok_variant(
    table: &TypeTable,
    interns: &Interns,
    result_ty: TypeId,
) -> Result<(String, String), SemanticDecline> {
    let result = type_get(table, result_ty)?;
    let TypeKind::Adt {
        args,
        kind:
            AdtKind::Enum {
                variants,
                tag_layout: EnumTagLayout::Direct(tag_width),
                result_ok_variant: Some(0),
                ..
            },
        ..
    } = &result.kind
    else {
        return Err(SemanticDecline::WrongReturnType);
    };
    if args.len() != 2 || variants.len() != 2 {
        return Err(SemanticDecline::WrongReturnType);
    }
    let [ok, error] = variants.as_slice() else {
        return Err(SemanticDecline::WrongReturnType);
    };
    let unit = type_get(table, args[0])?;
    let fmt_error = type_get(table, args[1])?;
    let field_tys = |variant: &crate::jir::types::VariantDescriptor| -> Vec<TypeId> {
        variant.fields.iter().map(|field| field.ty).collect()
    };
    if tag_width.truncate(ok.logical_discr as u128) != 0
        || tag_width.truncate(error.logical_discr as u128) != 1
        || field_tys(ok) != [args[0]]
        || field_tys(error) != [args[1]]
        || !matches!(&unit.kind, TypeKind::Tuple(fields) if fields.is_empty())
        || !unit.layout.is_zst()
        || !matches!(
            &fmt_error.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } if fields.is_empty()
        )
        || !fmt_error.layout.is_zst()
        || !result.layout.is_sized()
        || result.layout.is_zst()
    {
        return Err(SemanticDecline::WrongReturnType);
    }
    let tag = interns
        .str(ok.name)
        .ok_or(SemanticDecline::WrongReturnType)?
        .to_owned();
    let key = match ok.fields[0].key {
        crate::jir::types::FieldKey::Name(id) => interns
            .str(id)
            .ok_or(SemanticDecline::WrongReturnType)?
            .to_owned(),
        crate::jir::types::FieldKey::Index(index) => format!("_{index}"),
        crate::jir::types::FieldKey::Transparent => {
            return Err(SemanticDecline::WrongReturnType);
        }
    };
    Ok((tag, key))
}

/// Which `core::fmt::rt::Argument::new_*` constructor built a placeholder argument.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ArgFormat {
    Display,
    LowerHex,
    UpperHex,
}

impl ArgFormat {
    fn standard_op(self) -> StandardOperation {
        match self {
            ArgFormat::Display => StandardOperation::FormatArgumentNewDisplay,
            ArgFormat::LowerHex => StandardOperation::FormatArgumentNewLowerHex,
            ArgFormat::UpperHex => StandardOperation::FormatArgumentNewUpperHex,
        }
    }
}

/// Decoded static formatting options of one template placeholder (`core/src/fmt/mod.rs`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PlaceholderSpec {
    pub sign_plus: bool,
    pub alternate: bool,
    pub zero_pad: bool,
    pub width: Option<u16>,
    pub precision: Option<u16>,
}

impl PlaceholderSpec {
    pub(crate) fn is_default(self) -> bool {
        !self.sign_plus
            && !self.alternate
            && !self.zero_pad
            && self.width.is_none()
            && self.precision.is_none()
    }
}

/// The proven argument value shapes the pipeline recognizes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DisplayKind {
    Integer { signed: bool, bits: u32 },
    Bool,
    Char,
    Str,
    F64,
    F32,
    String,
}

/// One formatted argument of a site.
#[derive(Clone, Debug)]
pub(crate) struct DisplayArg {
    pub format: ArgFormat,
    /// The `Argument::new_*` call's (or MIR-inlined `rt::Argument` aggregate's) result.
    pub value: ValueId,
    /// The `&T` reference operand consumed by the rewritten `FormatArgumentNew*` op.
    pub reference: ValueId,
}

fn supported_arg_spec(format: ArgFormat, kind: DisplayKind, spec: PlaceholderSpec) -> bool {
    match format {
        ArgFormat::Display => {
            if spec.is_default() {
                true
            } else if matches!(kind, DisplayKind::F64 | DisplayKind::F32) {
                !spec.alternate
                    && !spec.zero_pad
                    && spec.width.is_none()
                    && spec.precision.is_some()
            } else if matches!(kind, DisplayKind::Integer { .. }) {
                !spec.alternate && spec.precision.is_none()
            } else {
                false
            }
        }
        ArgFormat::LowerHex | ArgFormat::UpperHex => {
            matches!(kind, DisplayKind::Integer { .. })
                && !spec.sign_plus
                && spec.precision.is_none()
        }
    }
}

fn can_inline_unsigned_hex(signed: bool, bits: u32, spec: PlaceholderSpec) -> bool {
    !signed && bits <= 32 && !spec.alternate && (spec.width.is_none() || spec.zero_pad)
}

/// What the consumer call is, and the value its native labeling is judged by.
#[derive(Clone, Debug)]
pub(crate) enum SiteKind {
    /// `alloc::fmt::format(args) -> String`.
    ToString,
    /// `String::write_fmt(&mut s, args)`: `receiver` is the `&mut String` argument value.
    WriteFmt {
        receiver: ValueId,
        result: Option<ValueId>,
    },
}

/// One proven format site.
#[derive(Clone, Debug)]
pub(crate) struct Site {
    pub kind: SiteKind,
    /// `(block id, op index)` of the consumer call.
    pub consumer: (RBlockId, usize),
    /// `(block id, op index)` of the `Arguments::new` call or MIR-inlined `Arguments` aggregate.
    pub new_call: (RBlockId, usize),
    /// The `Arguments::new` call's (or `Arguments` aggregate's) result.
    pub args_value: ValueId,
    /// Root constant (or byte-array aggregate) value holding the encoded template bytes.
    pub template_value: ValueId,
    /// `(block id, op index)` of each `Argument::new_*` call or MIR-inlined `rt::Argument` aggregate.
    pub display_calls: Vec<(RBlockId, usize)>,
    /// The single-use `Copy`/`Move` renames between a constructor call's result and the operand
    /// that consumes it, each beside the result it renames.
    pub renames: Vec<(ValueId, ValueId)>,
    /// Single-use `OpKind::Deref(BorrowView(Value(args), []))` values peeled between a MIR-inlined
    /// `Arguments` aggregate and a `format_inner` consumer; bypassed by rewriting the consumer's
    /// operand directly to `args_value` and swept once 0-use.
    pub dead_derefs: Vec<ValueId>,
    /// Single-predecessor block parameters peeled while chasing `dead_derefs` across an inlined
    /// `alloc::fmt::format` entry block; removed along with their incoming edge arguments once
    /// 0-use so the original `BorrowView(Value(args), [])` is swept cleanly.
    pub dead_block_params: Vec<(RBlockId, ValueId)>,
    pub args: Vec<DisplayArg>,
    /// The linked machinery items the site's calls resolve to.
    pub callees: BTreeSet<ItemId>,
}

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

    fn def(&self, v: ValueId) -> Option<&'a Op> {
        let (b, i) = *self.defs.get(&v)?;
        self.func.blocks[b].op(i)
    }

    fn def_at(&self, v: ValueId) -> Option<(RBlockId, usize)> {
        self.defs.get(&v).copied()
    }

    fn ty(&self, v: ValueId) -> Option<TypeId> {
        self.func.ty(v)
    }

    fn kind_of(&self, ty: TypeId) -> Option<&'a TypeKind> {
        self.table.get(ty).map(|descriptor| &descriptor.kind)
    }

    /// Through `Copy`/`Move` renames to the value they read.
    fn chase_copies(&self, v: ValueId) -> ValueId {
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
    fn is_single_field_struct(&self, ty: TypeId) -> bool {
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
    fn const_bytes_root(&self, v: ValueId) -> Option<(ValueId, Vec<u8>)> {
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
                        Some(OpKind::Const(ConstTree::Scalar { bits, bytes: 1 })) => {
                            u8::try_from(*bits).ok()
                        }
                        _ => None,
                    })
                    .collect();
                Some((v, bytes?))
            }
            _ => None,
        }
    }

    /// The constant bytes a template operand bottoms out in.
    fn const_bytes(&self, v: ValueId) -> Option<Vec<u8>> {
        self.const_bytes_root(v).map(|(_, bytes)| bytes)
    }

    /// The element values of the argument-list operand: `&[new_display; N]` (or MIR-inlined
    /// `NonNull<Argument>` transmuted from `&[Argument; N]`) chased to its array aggregate.
    /// Returns the chain values crossed, for the use-once check.
    fn list_elements(&self, v: ValueId) -> Option<(Vec<ValueId>, Vec<ValueId>)> {
        let mut spine = Vec::new();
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
                    return Some((fields.clone(), spine));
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
                    return empty.then(|| (Vec::new(), spine));
                }
                _ => return None,
            }
        }
    }

    /// Recognizes a MIR-inlined `core::fmt::Arguments { template, args }` struct aggregate,
    /// returning `(template_val, args_val)`. Fails closed if the struct shape or field names
    /// do not match rustc 1.99's `core::fmt::Arguments` layout.
    fn inlined_arguments_parts(&self, op: &Op) -> Option<(ValueId, ValueId)> {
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

    fn const_from_str_arguments(&self, v: ValueId) -> Option<String> {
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

    fn const_from_str_pair(&self, tpl: ValueId, len: ValueId) -> Option<String> {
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

    fn const_single_literal_template(&self, v: ValueId) -> Option<String> {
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
    fn inlined_argument_parts(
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
        let ph_variant = ph_variants.get(*variant as usize)?;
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
    fn display_source(&self, reference: ValueId) -> Option<(Root, Vec<Proj>, DisplayKind)> {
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

fn field_name(interns: &Interns, key: FieldKey) -> Option<&str> {
    match key {
        FieldKey::Name(id) => interns.str(id),
        FieldKey::Index(_) | FieldKey::Transparent => None,
    }
}

/// The `Self` type proven on a MIR-inlined `Placeholder.formatter` `<Self as Trait>::fmt` item.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum InlinedFormatterSelf {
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
    fn matches(self, kind: DisplayKind) -> bool {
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
fn parse_stdlib_formatter_debug_path(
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

/// A borrow path the template and argument-list chases see through: `&v` itself (`[]`), or the
/// reborrow `&*v` of a reference `v` (`[Deref]`), which names exactly what `v` already points at.
/// Optimized MIR folds the reborrow away (`InstSimplify`); the runtime MIR `js-cleanup=on`
/// prepares without the optimization passes keeps it, so a cleanup build's `Arguments::new`
/// receives its template as `&*template`.
fn is_borrow_or_reborrow(path: &[Proj]) -> bool {
    matches!(path, [] | [Proj::Deref])
}

/// [`ConstTree`] to raw bytes, references peeled.
fn tree_bytes(tree: &ConstTree, interns: &Interns) -> Option<Vec<u8>> {
    match tree {
        ConstTree::Reference(inner) => tree_bytes(inner, interns),
        ConstTree::Scalar { bits, bytes: 1 } => Some(vec![u8::try_from(*bits).ok()?]),
        ConstTree::Str(id) => Some(interns.str(*id)?.as_bytes().to_vec()),
        ConstTree::Aggregate(elements) | ConstTree::Slice(elements) => {
            let mut bytes = Vec::with_capacity(elements.len());
            for element in elements {
                bytes.extend(tree_bytes(element, interns)?);
            }
            Some(bytes)
        }
        ConstTree::Unit => Some(Vec::new()),
        _ => None,
    }
}

/// `FormattingOptions::flags` bit layout (`core/src/fmt/mod.rs:318-345`).
const FILL_MASK: u32 = 0x1f_ffff;
const DEFAULT_FILL: u32 = ' ' as u32;
const SIGN_PLUS_FLAG: u32 = 1 << 21;
const SIGN_MINUS_FLAG: u32 = 1 << 22;
const ALTERNATE_FLAG: u32 = 1 << 23;
const SIGN_AWARE_ZERO_PAD_FLAG: u32 = 1 << 24;
const DEBUG_LOWER_HEX_FLAG: u32 = 1 << 25;
const DEBUG_UPPER_HEX_FLAG: u32 = 1 << 26;
const WIDTH_FLAG: u32 = 1 << 27;
const PRECISION_FLAG: u32 = 1 << 28;
const ALIGN_BITS: u32 = 0b11 << 29;
const ALIGN_UNKNOWN: u32 = 3 << 29;
const DEFAULT_FLAGS: u32 = DEFAULT_FILL | ALIGN_UNKNOWN;
const UNSUPPORTED_FLAGS_MASK: u32 =
    (1 << 31) | SIGN_MINUS_FLAG | DEBUG_LOWER_HEX_FLAG | DEBUG_UPPER_HEX_FLAG;

/// Decodes a Rust 1.99 `format_args!` template byte sequence (`core/src/fmt/mod.rs:662-702`):
/// literal runs length-prefixed (`0x80` for a two-byte length), `0xC0..=0xFF` placeholders,
/// `0x00` terminator. Fails closed (`None`) on any indirect width/precision, explicit `arg_index`,
/// custom fill character, explicit alignment (`<`/`>`/`^`), `-` flag, or debug hex flag.
pub(crate) fn decode_template(bytes: &[u8]) -> Option<(Vec<String>, Vec<PlaceholderSpec>)> {
    let mut pieces = vec![String::new()];
    let mut specs = Vec::new();
    let mut cursor = 0;
    loop {
        let header = *bytes.get(cursor)?;
        cursor += 1;
        match header {
            0 => return (cursor == bytes.len()).then_some((pieces, specs)),
            1..=0x7f => {
                let end = cursor
                    .checked_add(usize::from(header))
                    .filter(|end| *end <= bytes.len())?;
                let text = std::str::from_utf8(&bytes[cursor..end]).ok()?;
                pieces
                    .last_mut()
                    .expect("template starts with a piece")
                    .push_str(text);
                cursor = end;
            }
            0x80 => {
                let length = bytes
                    .get(cursor..cursor + 2)
                    .map(|length| u16::from_le_bytes([length[0], length[1]]) as usize)?;
                cursor += 2;
                let end = cursor
                    .checked_add(length)
                    .filter(|end| *end <= bytes.len())?;
                let text = std::str::from_utf8(&bytes[cursor..end]).ok()?;
                pieces
                    .last_mut()
                    .expect("template starts with a piece")
                    .push_str(text);
                cursor = end;
            }
            0xc0 => {
                specs.push(PlaceholderSpec::default());
                pieces.push(String::new());
            }
            0xc1..=0xff => {
                // Decline explicit `arg_index` (bit 3), indirect width (bit 4), indirect precision (bit 5).
                if header & 0x38 != 0 {
                    return None;
                }
                let flags = if header & 1 != 0 {
                    let raw = bytes.get(cursor..cursor + 4)?;
                    cursor += 4;
                    u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
                } else {
                    DEFAULT_FLAGS
                };
                let width = if header & 2 != 0 {
                    if (flags & WIDTH_FLAG) == 0 {
                        return None;
                    }
                    let raw = bytes.get(cursor..cursor + 2)?;
                    cursor += 2;
                    Some(u16::from_le_bytes([raw[0], raw[1]]))
                } else if (flags & WIDTH_FLAG) != 0 {
                    // `core::fmt::write` initializes `FormattingOptions { width: 0, .. }`, so
                    // rustc elides the 2-byte width payload when `width == 0` while setting
                    // `WIDTH_FLAG` in `flags`.
                    Some(0)
                } else {
                    None
                };
                let precision = if header & 4 != 0 {
                    if (flags & PRECISION_FLAG) == 0 {
                        return None;
                    }
                    let raw = bytes.get(cursor..cursor + 2)?;
                    cursor += 2;
                    Some(u16::from_le_bytes([raw[0], raw[1]]))
                } else if (flags & PRECISION_FLAG) != 0 {
                    // `core::fmt::write` initializes `FormattingOptions { precision: 0, .. }`, so
                    // rustc elides the 2-byte precision payload for `{:.0}` while setting
                    // `PRECISION_FLAG` in `flags`.
                    Some(0)
                } else {
                    None
                };
                if (flags & FILL_MASK) != DEFAULT_FILL
                    || (flags & ALIGN_BITS) != ALIGN_UNKNOWN
                    || (flags & UNSUPPORTED_FLAGS_MASK) != 0
                {
                    return None;
                }
                specs.push(PlaceholderSpec {
                    sign_plus: (flags & SIGN_PLUS_FLAG) != 0,
                    alternate: (flags & ALTERNATE_FLAG) != 0,
                    zero_pad: (flags & SIGN_AWARE_ZERO_PAD_FLAG) != 0,
                    width,
                    precision,
                });
                pieces.push(String::new());
            }
            _ => return None,
        }
    }
}

fn is_arguments_struct_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = table.get(table.peeled(ty)).map(|d| &d.kind)
    else {
        return false;
    };
    let [f0, f1] = fields.as_slice() else {
        return false;
    };
    field_name(interns, f0.key) == Some("template") && field_name(interns, f1.key) == Some("args")
}

/// Decodes a template that makes **exactly one** `write_str` call and has zero placeholders.
///
/// Rejects empty `b"\0"` (0 `write_str` calls), multi-chunk runs (2+ `write_str` calls), and any
/// `0xC0..=0xFF` placeholder so replacing `core::fmt::write` / `Write::write_fmt` with a single
/// `write_str` call preserves exact call count and error-propagation semantics.
fn decode_single_literal_template_inner(bytes: &[u8], allow_trailing: bool) -> Option<String> {
    let header = *bytes.first()?;
    let (start, len) = match header {
        1..=0x7f => (1usize, usize::from(header)),
        0x80 => {
            let raw = bytes.get(1..3)?;
            (3usize, usize::from(u16::from_le_bytes([raw[0], raw[1]])))
        }
        _ => return None,
    };
    if len == 0 {
        return None;
    }
    let end = start.checked_add(len)?;
    if *bytes.get(end)? != 0 {
        return None;
    }
    if !allow_trailing && end + 1 != bytes.len() {
        return None;
    }
    std::str::from_utf8(&bytes[start..end])
        .ok()
        .map(str::to_owned)
}

fn peel_single_const_wrapper(mut tree: &ConstTree) -> &ConstTree {
    for _ in 0..8 {
        match tree {
            ConstTree::Aggregate(elems) if elems.len() == 1 => tree = &elems[0],
            _ => break,
        }
    }
    tree
}

fn decode_odd_from_str_len(tree: &ConstTree) -> Option<usize> {
    let bits = match peel_single_const_wrapper(tree) {
        ConstTree::Address(a) => u128::from(*a),
        ConstTree::Scalar { bits, .. } => *bits,
        _ => return None,
    };
    if (bits & 1) != 1 {
        return None;
    }
    usize::try_from(bits >> 1).ok()
}

fn is_even_empty_args_const(tree: &ConstTree) -> bool {
    match peel_single_const_wrapper(tree) {
        ConstTree::Address(a) => *a != 0 && (*a & 1) == 0,
        ConstTree::Scalar { bits, .. } => *bits != 0 && (*bits & 1) == 0,
        ConstTree::Reference(inner) => {
            matches!(
                inner.as_ref(),
                ConstTree::Aggregate(e) | ConstTree::Slice(e) if e.is_empty()
            ) || matches!(
                inner.as_ref(),
                ConstTree::Unit | ConstTree::SliceAddress { length: 0, .. }
            )
        }
        _ => false,
    }
}

fn decode_from_str_template(tree: &ConstTree, len: usize, interns: &Interns) -> Option<String> {
    let mut cur = tree;
    for _ in 0..8 {
        match cur {
            ConstTree::Reference(inner) => cur = inner,
            ConstTree::Aggregate(elems) if elems.len() == 1 => cur = &elems[0],
            _ => break,
        }
    }
    if len == 0 {
        let valid_empty = match cur {
            ConstTree::Address(a) => *a != 0,
            ConstTree::Scalar { bits, .. } => *bits != 0,
            ConstTree::Str(id) => interns.str(*id) == Some(""),
            ConstTree::Slice(e) | ConstTree::Aggregate(e) => e.is_empty(),
            ConstTree::ConstSlot { index, elements } => (*index as usize) <= elements.len(),
            _ => false,
        };
        return valid_empty.then(String::new);
    }
    match cur {
        ConstTree::ConstSlot { index, elements } => {
            let start = *index as usize;
            let end = start.checked_add(len)?;
            let slice = elements.get(start..end)?;
            let mut bytes = Vec::with_capacity(len);
            for elem in slice {
                bytes.extend(tree_bytes(elem, interns)?);
            }
            if bytes.len() != len {
                return None;
            }
            String::from_utf8(bytes).ok()
        }
        ConstTree::Scalar { bits, bytes: 1 } if len == 1 => {
            let byte = u8::try_from(*bits).ok()?;
            String::from_utf8(vec![byte]).ok()
        }
        ConstTree::Str(id) => {
            let text = interns.str(*id)?;
            (text.len() == len).then(|| text.to_owned())
        }
        ConstTree::Slice(elems) | ConstTree::Aggregate(elems) => {
            let mut bytes = Vec::with_capacity(len);
            for elem in elems {
                bytes.extend(tree_bytes(elem, interns)?);
            }
            if bytes.len() != len {
                return None;
            }
            String::from_utf8(bytes).ok()
        }
        _ => None,
    }
}

fn decode_const_single_literal_template(tree: &ConstTree, interns: &Interns) -> Option<String> {
    let mut cur = tree;
    for _ in 0..8 {
        match cur {
            ConstTree::Reference(inner) => cur = inner,
            ConstTree::Aggregate(elems) if elems.len() == 1 => cur = &elems[0],
            _ => break,
        }
    }
    match cur {
        ConstTree::ConstSlot { index, elements } => {
            let start = *index as usize;
            let tail = elements.get(start..)?;
            let mut bytes = Vec::with_capacity(tail.len());
            for elem in tail {
                bytes.extend(tree_bytes(elem, interns)?);
            }
            decode_single_literal_template_inner(&bytes, true)
        }
        _ => {
            let bytes = tree_bytes(cur, interns)?;
            decode_single_literal_template_inner(&bytes, false)
        }
    }
}

fn decode_const_from_str_arguments(tree: &ConstTree, interns: &Interns) -> Option<String> {
    let ConstTree::Aggregate(fields) = tree else {
        return None;
    };
    let [tpl_tree, args_tree] = fields.as_slice() else {
        return None;
    };
    if let Some(len) = decode_odd_from_str_len(args_tree) {
        return decode_from_str_template(tpl_tree, len, interns);
    }
    if is_even_empty_args_const(args_tree) {
        return decode_const_single_literal_template(tpl_tree, interns);
    }
    None
}

// -- plan-time recognition ---------------------------------------------------------------------

struct ProveCx<'a> {
    view: &'a View<'a>,
    machinery: &'a BTreeMap<(RBlockId, usize), (StandardOperation, ItemId)>,
    used_once: &'a dyn Fn(ValueId) -> bool,
    link_table: &'a BTreeMap<JsName, LinkItem>,
    items: &'a crate::lower::js::host::ItemIndex,
}

fn analyze_universal(
    func: &Func,
    interns: &Interns,
    link_table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
) -> Vec<Site> {
    let view = View::new(func, &interns.types, interns);
    let uses = use_counts(func);
    let used_once = |v: ValueId| uses.get(&v).copied().unwrap_or(0) == 1;
    let resolve = |item: &ItemId| items.get(item).and_then(|entry| entry.standard);

    // Every identity-proven machinery call, by identity.
    let mut machinery: BTreeMap<(RBlockId, usize), (StandardOperation, ItemId)> = BTreeMap::new();
    for (b, block) in func.blocks.iter_enumerated() {
        for (i, op) in block.all_ops().enumerate() {
            let OpKind::Call {
                callee: RCallee::Direct { item, link_name },
                args,
                semantic,
                ..
            } = &op.kind
            else {
                continue;
            };
            let op_id = resolve(item)
                .filter(|op| is_format_machinery(*op))
                .or(match semantic {
                    CallSemantic::Standard(StandardOperation::StringFmtWriteFmt) => {
                        Some(StandardOperation::StringFmtWriteFmt)
                    }
                    CallSemantic::Standard(StandardOperation::FormatArgsToString) => {
                        Some(StandardOperation::FormatArgsToString)
                    }
                    _ => None,
                })
                .or_else(|| {
                    // Under `-O` / `release-speed`, rustc MIR-inlines `#[inline] alloc::fmt::format`
                    // into its callers (leaving `alloc::fmt::format::format_inner`) and monomorphizes
                    // the default trait method `core::fmt::Write::write_fmt::<String>` (whose
                    // `def_path_str` inside `liballoc`/`libcore` omits the crate prefix).
                    let sym = interns.str(*link_name)?;
                    let link_item = link_table.get(sym)?;
                    let is_format_inner = link_item.debug_path
                        == "alloc::fmt::format::format_inner"
                        || (link_item.debug_path == "fmt::format::format_inner"
                            && sym.starts_with("alloc$fmt$format$format_inner$h"));
                    if is_format_inner {
                        let (Some(res), [arg]) = (op.result, args.as_slice()) else {
                            return None;
                        };
                        let res_desc =
                            interns.types.get(interns.types.peeled(func.values[res].ty))?;
                        if res_desc.candidate() != RepresentationCandidate::String {
                            return None;
                        }
                        let arg_desc =
                            interns.types.get(interns.types.peeled(func.values[*arg].ty))?;
                        return matches!(
                            arg_desc.kind,
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. },
                                ..
                            }
                        )
                        .then_some(StandardOperation::FormatArgsToString);
                    }
                    let is_core = items.get(item).is_none_or(|entry| entry.is_core);
                    let is_write_fmt = matches!(
                        link_item.debug_path.as_str(),
                        "core::fmt::Write::write_fmt"
                            | "std::fmt::Write::write_fmt"
                            | "<&mut W as core::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                            | "<&mut W as std::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                            | "<W as core::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                            | "<W as std::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    ) || (is_core
                        && matches!(
                            link_item.debug_path.as_str(),
                            "fmt::Write::write_fmt"
                                | "<&mut W as fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                                | "<W as fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                        )
                        && sym.starts_with("core$fmt$"));
                    if is_write_fmt {
                        let [recv, arg] = args.as_slice() else {
                            return None;
                        };
                        let recv_ty = interns.types.peeled(func.values[*recv].ty);
                        let TypeKind::Reference {
                            pointee,
                            mutable: true,
                        } = *interns.types.get(recv_ty).map(|d| &d.kind)?
                        else {
                            return None;
                        };
                        let recv_desc = interns.types.get(interns.types.peeled(pointee))?;
                        if recv_desc.candidate() != RepresentationCandidate::String {
                            return None;
                        }
                        let arg_desc =
                            interns.types.get(interns.types.peeled(func.values[*arg].ty))?;
                        return matches!(
                            arg_desc.kind,
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. },
                                ..
                            }
                        )
                        .then_some(StandardOperation::StringFmtWriteFmt);
                    }
                    None
                });
            if let Some(operation) = op_id {
                machinery.insert((b, i), (operation, *item));
            }
        }
    }

    let cx = ProveCx {
        view: &view,
        machinery: &machinery,
        used_once: &used_once,
        link_table,
        items,
    };
    let mut sites = Vec::new();
    for (&position, &(operation, item)) in &machinery {
        let consumer_kind = match operation {
            StandardOperation::FormatArgsToString => 0,
            StandardOperation::StringFmtWriteFmt => 1,
            _ => continue,
        };
        let Some(op) = func.blocks[position.0].op(position.1) else {
            continue;
        };
        let OpKind::Call { args, .. } = &op.kind else {
            continue;
        };
        let (kind, arguments_operand) = if consumer_kind == 0 {
            let (Some(_result), [arguments]) = (op.result, args.as_slice()) else {
                continue;
            };
            (SiteKind::ToString, *arguments)
        } else {
            let [receiver, arguments] = args.as_slice() else {
                continue;
            };
            (
                SiteKind::WriteFmt {
                    receiver: *receiver,
                    result: op.result,
                },
                *arguments,
            )
        };
        let Some(mut site) = prove_site(&cx, kind, arguments_operand) else {
            continue;
        };
        site.consumer = position;
        site.callees.insert(item);
        sites.push(site);
    }
    sites
}

fn is_pure_spine_op(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::Cast { .. }
            | OpKind::Field { .. }
    )
}

/// If `param` is a non-entry block parameter with exactly one incoming CFG edge, returns
/// `(block_id, incoming_arg)`.
fn resolve_single_incoming_param(func: &Func, param: ValueId) -> Option<(RBlockId, ValueId)> {
    let mut found: Option<(RBlockId, usize)> = None;
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id.0 == 0 {
            continue;
        }
        if let Some(pos) = block.params.iter().position(|&p| p == param) {
            found = Some((block_id, pos));
            break;
        }
    }
    let (target_blk, pos) = found?;
    let mut incoming: Option<ValueId> = None;
    for block in &func.blocks {
        for (edge_target, args) in block.term.edges() {
            if edge_target == target_blk {
                let arg = *args.get(pos)?;
                if incoming.is_some() || arg == param {
                    return None;
                }
                incoming = Some(arg);
            }
        }
    }
    Some((target_blk, incoming?))
}

/// Collects every pure-op value (and any proven single-use `Deref(BorrowView(Value(args), []))`
/// listed in `dead_derefs` or single-predecessor block params in `dead_block_params`) transitively
/// feeding `roots` so disconnected `Arguments` array, `Placeholder`, `RawView`, `Transmute`, and
/// `Deref(BorrowView)` ops can be swept cleanly after site rewriting.
fn collect_pure_spine_candidates(
    func: &Func,
    roots: &[ValueId],
    dead_derefs: &BTreeSet<ValueId>,
    dead_block_params: &BTreeMap<ValueId, RBlockId>,
) -> BTreeSet<ValueId> {
    let mut defs: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
    for (b, block) in func.blocks.iter_enumerated() {
        for (i, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                defs.insert(res, (b, i));
            }
        }
    }
    let mut candidates = BTreeSet::new();
    let mut seen_params = BTreeSet::new();
    let mut work: Vec<ValueId> = roots.to_vec();
    while let Some(v) = work.pop() {
        if dead_block_params.contains_key(&v) {
            if seen_params.insert(v) {
                if let Some((_, arg)) = resolve_single_incoming_param(func, v) {
                    work.push(arg);
                }
            }
            continue;
        }
        let Some(&(b, i)) = defs.get(&v) else {
            continue;
        };
        let Some(op) = func.blocks[b].op(i) else {
            continue;
        };
        let sweepable = is_pure_spine_op(&op.kind)
            || (dead_derefs.contains(&v) && matches!(op.kind, OpKind::Deref(_)));
        if !sweepable || !candidates.insert(v) {
            continue;
        }
        op.kind.for_each_use(|u| work.push(u));
    }
    candidates
}

/// Deletes unused pure `plain_ops` (plus proven `dead_derefs` and 0-use `dead_block_params`)
/// whose results are in `candidates` until fixpoint, then compacts the deleted values out of
/// `func.values` so `verify_carriers` sees no orphaned `ValueDef`s.
fn sweep_dead_spine_ops(
    func: &mut Func,
    candidates: &BTreeSet<ValueId>,
    dead_derefs: &BTreeSet<ValueId>,
    dead_calls: &BTreeSet<ValueId>,
    dead_block_params: &BTreeMap<ValueId, RBlockId>,
) {
    if candidates.is_empty() && dead_calls.is_empty() && dead_block_params.is_empty() {
        return;
    }
    let mut dead = BTreeSet::new();
    loop {
        let uses = use_counts(func);
        let mut removed_any = false;
        for block in &mut func.blocks {
            block.plain_ops.retain(|op| {
                if let Some(res) = op.result {
                    let sweepable = (candidates.contains(&res)
                        && (is_pure_spine_op(&op.kind)
                            || (dead_derefs.contains(&res)
                                && matches!(op.kind, OpKind::Deref(_)))))
                        || (dead_calls.contains(&res) && matches!(op.kind, OpKind::Call { .. }));
                    if uses.get(&res).copied().unwrap_or(0) == 0 && sweepable {
                        dead.insert(res);
                        removed_any = true;
                        return false;
                    }
                }
                true
            });
        }
        for (&param_val, &blk_id) in dead_block_params {
            if uses.get(&param_val).copied().unwrap_or(0) != 0 {
                continue;
            }
            let Some(pos) = func.blocks[blk_id]
                .params
                .iter()
                .position(|&p| p == param_val)
            else {
                continue;
            };
            func.blocks[blk_id].params.remove(pos);
            for block in &mut func.blocks {
                block.term.edges_mut(|target, args| {
                    if *target == blk_id && pos < args.len() {
                        args.remove(pos);
                    }
                });
            }
            dead.insert(param_val);
            removed_any = true;
        }
        if !removed_any {
            break;
        }
    }
    if !dead.is_empty() {
        crate::lower::ssa::compact_values(func, &dead);
    }
}

/// Marks and rewrites all proven `format!`/`write!` sites directly for universal `NativeString`
/// (`heap.native_string_enabled`).
///
/// Under universal `NativeString` (`js-str=bytes` + `{ s, cap }`), every `String` stays
/// `Carrier::Baseline` universally and every `&str` is already a UTF-8 byte string. Proven sites
/// (both `Arguments::new` call chains and rustc 1.99 MIR-inlined `Arguments`/`Placeholder`
/// aggregates) rewrite their constructor ops into flattened `Callee::Nop` `FormatArgumentNew*`
/// and `FormatArgsNew` calls carrying `Carrier::FmtKernel`, then sweep the now-dead argument
/// array / `Placeholder` / `RawView` / `Transmute` spine ops so neither dead array literals nor
/// stale `&String -> NonNull<()>` raw erasures remain. Each rewritten function is carrier-verified
/// before installation.
///
/// Returns the names of every modified function.
pub(crate) fn commit_universal_native_string_sites<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<crate::jir::repr::VerifiedFunc<S>, Decline>>,
    live: &BTreeSet<JsName>,
    skip: &BTreeSet<JsName>,
    items: &crate::lower::js::host::ItemIndex,
) -> BTreeSet<JsName> {
    commit_universal_native_string_sites_impl(table, funcs, live, skip, items, None)
}

/// Partition-local variant of [`commit_universal_native_string_sites`] that consults
/// `interns_override` (e.g. post-inline `part_interns` not yet written back to `table`) before
/// falling back to `table[name].jir.interns()`.
pub(crate) fn commit_universal_native_string_sites_with_interns<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<crate::jir::repr::VerifiedFunc<S>, Decline>>,
    live: &BTreeSet<JsName>,
    skip: &BTreeSet<JsName>,
    items: &crate::lower::js::host::ItemIndex,
    interns_override: &BTreeMap<JsName, Arc<Interns>>,
) -> BTreeSet<JsName> {
    commit_universal_native_string_sites_impl(
        table,
        funcs,
        live,
        skip,
        items,
        Some(interns_override),
    )
}

struct FmtWriteCha {
    trait_def: DefinitionId,
    write_str_slot: u32,
    write_fmt_slot: u32,
    core_crate_ids: BTreeSet<u64>,
}

struct VtableInfo<'a> {
    concrete: TypeId,
    trait_ref: Option<DefinitionId>,
    methods: Vec<Option<JsName>>,
    interns: Option<&'a Interns>,
    has_trait_vptr: bool,
}

fn collect_core_crate_ids(
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
) -> BTreeSet<u64> {
    let mut ids = BTreeSet::new();
    for (id, entry) in items {
        if entry.is_core {
            ids.insert(id.definition.crate_id);
        }
    }
    for item in table.values() {
        if item.crate_name == "core" {
            if let Some(id) = item.jir.summary().and_then(|s| s.key.item) {
                ids.insert(id.definition.crate_id);
            }
        }
    }
    ids
}

fn is_authenticated_core_item(
    link_item: &LinkItem,
    items: &crate::lower::js::host::ItemIndex,
    core_crate_ids: &BTreeSet<u64>,
) -> bool {
    if let Some(id) = link_item.jir.summary().and_then(|s| s.key.item) {
        if let Some(entry) = items.get(&id) {
            return entry.is_core;
        }
        if core_crate_ids.contains(&id.definition.crate_id) {
            return true;
        }
    }
    link_item.crate_name == "core"
}

fn is_fmt_write_str_item(
    method_item: &LinkItem,
    items: &crate::lower::js::host::ItemIndex,
    core_crate_ids: &BTreeSet<u64>,
) -> bool {
    if method_item
        .jir
        .summary()
        .and_then(|s| s.key.item)
        .and_then(|id| items.get(&id))
        .and_then(|e| e.standard)
        == Some(StandardOperation::StringFmtWriteStr)
    {
        return true;
    }
    let path = method_item.debug_path.as_str();
    path.ends_with("as core::fmt::Write>::write_str")
        || path.ends_with("as std::fmt::Write>::write_str")
        || (is_authenticated_core_item(method_item, items, core_crate_ids)
            && path.ends_with("as fmt::Write>::write_str"))
}

fn is_any_fmt_write_fmt_item(
    method_item: &LinkItem,
    items: &crate::lower::js::host::ItemIndex,
    core_crate_ids: &BTreeSet<u64>,
) -> bool {
    if method_item
        .jir
        .summary()
        .and_then(|s| s.key.item)
        .and_then(|id| items.get(&id))
        .and_then(|e| e.standard)
        == Some(StandardOperation::StringFmtWriteFmt)
    {
        return true;
    }
    let path = method_item.debug_path.as_str();
    matches!(
        path,
        "core::fmt::Write::write_fmt" | "std::fmt::Write::write_fmt"
    ) || path.ends_with("as core::fmt::Write>::write_fmt")
        || path.ends_with("as std::fmt::Write>::write_fmt")
        || (is_authenticated_core_item(method_item, items, core_crate_ids)
            && (path == "fmt::Write::write_fmt" || path.ends_with("as fmt::Write>::write_fmt")))
}

fn is_default_fmt_write_fmt_item(
    method_item: &LinkItem,
    vtable: &VtableInfo<'_>,
    trait_def: DefinitionId,
    items: &crate::lower::js::host::ItemIndex,
    core_crate_ids: &BTreeSet<u64>,
) -> bool {
    if !is_authenticated_core_item(method_item, items, core_crate_ids) {
        return false;
    }
    match method_item.debug_path.as_str() {
        "core::fmt::Write::write_fmt"
        | "std::fmt::Write::write_fmt"
        | "fmt::Write::write_fmt"
        | "<core::fmt::Formatter<'_> as core::fmt::Write>::write_fmt"
        | "<std::fmt::Formatter<'_> as std::fmt::Write>::write_fmt"
        | "<fmt::Formatter<'_> as fmt::Write>::write_fmt"
        | "<core::fmt::Formatter as core::fmt::Write>::write_fmt"
        | "<std::fmt::Formatter as std::fmt::Write>::write_fmt"
        | "<fmt::Formatter as fmt::Write>::write_fmt" => true,
        // `<&mut W as Write>::write_fmt` delegates to `(*self).write_fmt(args)`: safe only when
        // `W` is `dyn fmt::Write` (coinductively covered by the closed world) or `String`
        // (standard default `write_fmt`); fail closed for arbitrary `&mut CustomWriter`.
        "<&mut W as core::fmt::Write>::write_fmt"
        | "<&mut W as std::fmt::Write>::write_fmt"
        | "<&mut W as fmt::Write>::write_fmt" => {
            let Some(vt_interns) = vtable.interns else {
                return false;
            };
            let types = &vt_interns.types;
            let Some(TypeKind::Reference {
                mutable: true,
                pointee,
            }) = types.get(types.peeled(vtable.concrete)).map(|d| &d.kind)
            else {
                return false;
            };
            let Some(inner) = types.get(types.peeled(*pointee)) else {
                return false;
            };
            inner.candidate() == RepresentationCandidate::String
                || matches!(
                    inner.kind,
                    TypeKind::Dynamic {
                        principal: Some(p),
                        ..
                    } if p == trait_def
                )
        }
        _ => false,
    }
}

fn extract_vtable_info<'a>(
    link_item: &'a LinkItem,
    table: &BTreeMap<JsName, LinkItem>,
) -> Option<VtableInfo<'a>> {
    if let Some(vt) = link_item.jir.body().and_then(Body::as_vtable) {
        let vt_interns = link_item.jir.interns()?;
        let mut methods = Vec::with_capacity(vt.methods.len());
        let mut has_trait_vptr = false;
        for entry in &vt.methods {
            match entry {
                VtableMethod::Method(direct) => {
                    let sym = vt_interns.str(direct.link_name)?;
                    methods.push(Some(JsName::new(sym.to_owned())));
                }
                VtableMethod::Vacant => methods.push(None),
                VtableMethod::TraitVPtr(sym_id) => {
                    let sym = vt_interns.str(*sym_id)?;
                    if !table.contains_key(sym) {
                        return None;
                    }
                    has_trait_vptr = true;
                    methods.push(None);
                }
            }
        }
        return Some(VtableInfo {
            concrete: vt.concrete,
            trait_ref: vt.trait_ref,
            methods,
            interns: Some(vt_interns),
            has_trait_vptr,
        });
    }
    let fact = link_item
        .jir
        .summary()
        .and_then(|s| s.thin())
        .filter(|t| t.format == THIN_SUMMARY_FORMAT)
        .and_then(|t| t.vtable_fact.as_ref())?;
    Some(VtableInfo {
        concrete: fact.concrete,
        trait_ref: fact.trait_ref,
        methods: fact.methods.clone(),
        interns: link_item.jir.interns(),
        has_trait_vptr: false,
    })
}

fn type_mentions_dyn_trait(types: &TypeTable, roots: &[TypeId], trait_def: DefinitionId) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = Vec::new();
    for &root in roots {
        if visited.insert(root) {
            stack.push(root);
        }
    }
    while let Some(ty) = stack.pop() {
        let Some(desc) = types.get(ty) else {
            return true;
        };
        let mut push = |child: TypeId| {
            if visited.insert(child) {
                stack.push(child);
            }
        };
        match &desc.kind {
            TypeKind::Dynamic {
                principal: Some(p), ..
            } if *p == trait_def => return true,
            TypeKind::Tuple(elems) => {
                for &elem in elems {
                    push(elem);
                }
            }
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element)
            | TypeKind::Reference {
                pointee: element, ..
            }
            | TypeKind::RawPointer {
                pointee: element, ..
            } => push(*element),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for f in fields {
                        push(f.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            push(f.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &u in upvars {
                    push(u);
                }
            }
            TypeKind::Coroutine(coro) => {
                for saved in &coro.saved_locals {
                    push(saved.ty);
                }
                for &u in &coro.upvars {
                    push(u);
                }
            }
            _ => {}
        }
    }
    false
}

fn verify_fmt_write_vtable_slots(
    vtable: &VtableInfo<'_>,
    trait_def: DefinitionId,
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
    core_crate_ids: &BTreeSet<u64>,
) -> Option<(u32, u32)> {
    if vtable.has_trait_vptr {
        return None;
    }
    let mut write_str_slot = None;
    let mut write_fmt_slot = None;
    for (idx, method_opt) in vtable.methods.iter().enumerate() {
        let Some(method_name) = method_opt else {
            continue;
        };
        let method_item = table.get(method_name)?;
        let abs_slot = VtableBody::HEADER_SLOTS.checked_add(u32::try_from(idx).ok()?)?;
        if is_fmt_write_str_item(method_item, items, core_crate_ids)
            && write_str_slot.replace(abs_slot).is_some()
        {
            return None;
        }
        if is_any_fmt_write_fmt_item(method_item, items, core_crate_ids)
            && (!is_default_fmt_write_fmt_item(
                method_item,
                vtable,
                trait_def,
                items,
                core_crate_ids,
            ) || write_fmt_slot.replace(abs_slot).is_some())
        {
            return None;
        }
    }
    let (ws, wf) = (write_str_slot?, write_fmt_slot?);
    (ws != wf).then_some((ws, wf))
}

fn boundary_exposes_dyn_trait(table: &BTreeMap<JsName, LinkItem>, trait_def: DefinitionId) -> bool {
    for link_item in table.values() {
        let is_export = link_item
            .jir
            .semantic()
            .is_some_and(BodySemantic::is_js_export);
        if !is_export && link_item.kind != ItemKind::Import {
            continue;
        }
        if let Some(thin) = link_item
            .jir
            .summary()
            .and_then(|s| s.thin())
            .filter(|t| t.format == THIN_SUMMARY_FORMAT)
        {
            if thin.dyn_disqualified_traits.contains(&trait_def) {
                return true;
            }
        } else if let Some(Body::Function(fn_body)) = link_item.jir.body() {
            let Some(ins) = link_item.jir.interns() else {
                return true;
            };
            if type_mentions_dyn_trait(&ins.types, &fn_body.signature.arguments, trait_def)
                || type_mentions_dyn_trait(&ins.types, &[fn_body.signature.result], trait_def)
            {
                return true;
            }
        } else if is_export {
            return true;
        }
    }
    false
}

/// Closed-world CHA proving that every linked `core::fmt::Write` vtable resolves its `write_fmt`
/// slot to the standard default `core::fmt::Write::write_fmt` (or an authenticated core delegator
/// over `&mut dyn fmt::Write`/`&mut String`/`Formatter`), and agreeing on uniform
/// `(write_str_slot, write_fmt_slot)`. Fails closed (`None`) on any custom override, incomplete
/// vtable, declined function, or JS-boundary `dyn fmt::Write` exposure.
fn analyze_fmt_write_cha<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<crate::jir::repr::VerifiedFunc<S>, Decline>>,
    items: &crate::lower::js::host::ItemIndex,
) -> Option<FmtWriteCha> {
    if funcs.values().any(Result::is_err) {
        return None;
    }
    let core_crate_ids = collect_core_crate_ids(table, items);
    let mut all_vtables = Vec::new();
    let mut candidate_defs = BTreeSet::new();
    for link_item in table.values() {
        if link_item.kind != ItemKind::Vtable {
            continue;
        }
        let info = extract_vtable_info(link_item, table)?;
        if info.trait_ref.is_none() && !info.methods.is_empty() {
            return None;
        }
        if let Some(def_id) = info.trait_ref {
            for method_name in info.methods.iter().flatten() {
                if let Some(method_item) = table.get(method_name) {
                    let core_fmt_method =
                        is_authenticated_core_item(method_item, items, &core_crate_ids)
                            && (is_any_fmt_write_fmt_item(method_item, items, &core_crate_ids)
                                || is_fmt_write_str_item(method_item, items, &core_crate_ids));
                    if core_fmt_method {
                        candidate_defs.insert(def_id);
                    }
                }
            }
        }
        all_vtables.push(info);
    }
    if candidate_defs.len() != 1 {
        return None;
    }
    let trait_def = *candidate_defs.iter().next()?;
    let mut agreed_slots: Option<(u32, u32)> = None;
    for vtable in &all_vtables {
        if vtable.trait_ref != Some(trait_def) {
            continue;
        }
        let slots =
            verify_fmt_write_vtable_slots(vtable, trait_def, table, items, &core_crate_ids)?;
        match agreed_slots {
            None => agreed_slots = Some(slots),
            Some(prev) if prev != slots => return None,
            Some(_) => {}
        }
    }
    let (write_str_slot, write_fmt_slot) = agreed_slots?;
    if boundary_exposes_dyn_trait(table, trait_def) {
        return None;
    }
    Some(FmtWriteCha {
        trait_def,
        write_str_slot,
        write_fmt_slot,
        core_crate_ids,
    })
}

enum DynWriteLitSource {
    DirectStr {
        str_val: ValueId,
        dead_call: Option<ValueId>,
    },
    ConstArgs {
        const_root: ValueId,
        tree: ConstTree,
    },
    FromStrPair {
        tpl_root: ValueId,
        tpl_tree: ConstTree,
        len_root: ValueId,
        len_tree: ConstTree,
    },
    EncodedTemplate {
        tpl_root: ValueId,
        tpl_const_tree: Option<ConstTree>,
        dead_call: Option<ValueId>,
    },
}

struct DynWriteLitSite {
    consumer: (RBlockId, usize),
    receiver_ty: TypeId,
    receiver_val: ValueId,
    args_operand: ValueId,
    extra_prune: Vec<ValueId>,
    source: DynWriteLitSource,
}

fn is_shared_str_ref_ty(types: &TypeTable, ty: TypeId) -> bool {
    let Some(TypeKind::Reference {
        mutable: false,
        pointee,
    }) = types.get(types.peeled(ty)).map(|d| &d.kind)
    else {
        return false;
    };
    matches!(
        types.get(types.peeled(*pointee)).map(|d| &d.kind),
        Some(TypeKind::Str)
    )
}

fn is_dyn_fmt_write_ty(types: &TypeTable, ty: TypeId, trait_def: DefinitionId) -> bool {
    let peeled = types.peeled(ty);
    !types.is_zst(peeled)
        && matches!(
            types.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Dynamic {
                principal: Some(p),
                ..
            }) if *p == trait_def
        )
}

fn mut_ref_dyn_fmt_write_pointee(
    types: &TypeTable,
    ty: TypeId,
    trait_def: DefinitionId,
) -> Option<TypeId> {
    let TypeKind::Reference {
        mutable: true,
        pointee,
    } = types.get(types.peeled(ty)).map(|d| &d.kind)?
    else {
        return None;
    };
    is_dyn_fmt_write_ty(types, *pointee, trait_def).then_some(*pointee)
}

fn chase_const_ptr_root<'a>(
    view: &'a View<'a>,
    mut at: ValueId,
) -> Option<(ValueId, &'a ConstTree)> {
    for _ in 0..16 {
        match &view.def(at)?.kind {
            OpKind::Const(tree) => return Some((at, tree)),
            OpKind::Copy(u) | OpKind::Move(u) => at = *u,
            OpKind::BorrowView {
                root: Root::Value(u),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(u),
                path,
                ..
            } if is_borrow_or_reborrow(path) => at = *u,
            OpKind::Cast {
                kind:
                    CastKind::Transmute
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Subtype,
                v,
                ..
            } => at = *v,
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            } if fields.len() == 1 && view.is_single_field_struct(*ty) => at = fields[0],
            _ => return None,
        }
    }
    None
}

fn find_single_literal_template_root(
    view: &View<'_>,
    v: ValueId,
) -> Option<(ValueId, Option<ConstTree>)> {
    if let Some((root, tree)) = chase_const_ptr_root(view, v) {
        if decode_const_single_literal_template(tree, view.interns).is_some() {
            return Some((root, Some(tree.clone())));
        }
    }
    let (root, bytes) = view.const_bytes_root(v)?;
    decode_single_literal_template_inner(&bytes, false)?;
    let const_tree = match &view.def(root)?.kind {
        OpKind::Const(tree) => Some(tree.clone()),
        _ => None,
    };
    Some((root, const_tree))
}

fn match_dyn_write_fmt_call(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
    cha: &FmtWriteCha,
    op: &Op,
) -> Option<(TypeId, ValueId, ValueId, Vec<ValueId>)> {
    let OpKind::Call {
        callee,
        args,
        track_caller,
        ..
    } = &op.kind
    else {
        return None;
    };
    if track_caller.is_tracked() {
        return None;
    }
    let [recv, arguments] = args.as_slice() else {
        return None;
    };
    if func.values[*arguments].carrier != Carrier::Baseline {
        return None;
    }
    if let Some(res) = op.result {
        if func.values[res].carrier != Carrier::Baseline
            || write_ok_expr(&interns.types, interns, func.values[res].ty).is_err()
        {
            return None;
        }
    }
    match callee {
        RCallee::Virtual { slot, receiver } if *slot == cha.write_fmt_slot => {
            if !is_dyn_fmt_write_ty(&interns.types, *receiver, cha.trait_def)
                || func.values[*recv].carrier != Carrier::Baseline
            {
                return None;
            }
            mut_ref_dyn_fmt_write_pointee(&interns.types, func.values[*recv].ty, cha.trait_def)?;
            Some((*receiver, *recv, *arguments, Vec::new()))
        }
        RCallee::Direct { link_name, .. } => {
            let sym = interns.str(*link_name)?;
            let link_item = table.get(sym)?;
            if !is_authenticated_core_item(link_item, items, &cha.core_crate_ids) {
                return None;
            }
            let is_write_entry = matches!(
                link_item.debug_path.as_str(),
                "core::fmt::write"
                    | "std::fmt::write"
                    | "fmt::write"
                    | "core::fmt::Write::write_fmt"
                    | "std::fmt::Write::write_fmt"
                    | "fmt::Write::write_fmt"
                    | "<&mut W as core::fmt::Write>::write_fmt"
                    | "<&mut W as std::fmt::Write>::write_fmt"
                    | "<&mut W as fmt::Write>::write_fmt"
                    | "<&mut W as core::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    | "<&mut W as std::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    | "<&mut W as fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    | "<W as core::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    | "<W as std::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    | "<W as fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
            );
            if !is_write_entry {
                return None;
            }
            if let Some(dyn_ty) =
                mut_ref_dyn_fmt_write_pointee(&interns.types, func.values[*recv].ty, cha.trait_def)
            {
                if func.values[*recv].carrier != Carrier::Baseline {
                    return None;
                }
                return Some((dyn_ty, *recv, *arguments, Vec::new()));
            }
            None
        }
        _ => None,
    }
}

fn match_lit_args_call(
    view: &View<'_>,
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
    cha: &FmtWriteCha,
    args_root: ValueId,
    extra_prune: &mut Vec<ValueId>,
) -> Option<DynWriteLitSource> {
    let OpKind::Call {
        callee: RCallee::Direct { item, link_name },
        args,
        track_caller,
        ..
    } = &view.def(args_root)?.kind
    else {
        return None;
    };
    if track_caller.is_tracked() {
        return None;
    }
    let sym = view.interns.str(*link_name)?;
    let link_item = table.get(sym)?;
    let is_core = is_authenticated_core_item(link_item, items, &cha.core_crate_ids);
    if is_core
        && matches!(
            link_item.debug_path.as_str(),
            "core::fmt::Arguments::from_str"
                | "std::fmt::Arguments::from_str"
                | "fmt::Arguments::from_str"
                | "core::fmt::Arguments::from_str_nonconst"
                | "std::fmt::Arguments::from_str_nonconst"
                | "fmt::Arguments::from_str_nonconst"
        )
    {
        let [str_val] = args.as_slice() else {
            return None;
        };
        if !is_shared_str_ref_ty(view.table, view.func.values[*str_val].ty)
            || view.func.values[*str_val].carrier != Carrier::Baseline
        {
            return None;
        }
        return Some(DynWriteLitSource::DirectStr {
            str_val: *str_val,
            dead_call: Some(args_root),
        });
    }
    if is_core
        && matches!(
            link_item.debug_path.as_str(),
            "core::fmt::Arguments::new_const"
                | "std::fmt::Arguments::new_const"
                | "fmt::Arguments::new_const"
        )
    {
        let [pieces] = args.as_slice() else {
            return None;
        };
        let (elems, spine) = view.list_elements(*pieces)?;
        let [str_val] = elems.as_slice() else {
            return None;
        };
        if !is_shared_str_ref_ty(view.table, view.func.values[*str_val].ty)
            || view.func.values[*str_val].carrier != Carrier::Baseline
        {
            return None;
        }
        extra_prune.extend(spine);
        return Some(DynWriteLitSource::DirectStr {
            str_val: *str_val,
            dead_call: Some(args_root),
        });
    }
    let is_args_new = items.get(item).and_then(|e| e.standard)
        == Some(StandardOperation::FormatArgsNew)
        || (is_core
            && matches!(
                link_item.debug_path.as_str(),
                "core::fmt::Arguments::new" | "std::fmt::Arguments::new" | "fmt::Arguments::new"
            ));
    if is_args_new {
        let [tpl, list] = args.as_slice() else {
            return None;
        };
        let (elems, list_spine) = view.list_elements(*list)?;
        if !elems.is_empty() {
            return None;
        }
        let (tpl_root, tpl_const_tree) = find_single_literal_template_root(view, *tpl)?;
        extra_prune.push(*tpl);
        extra_prune.extend(list_spine);
        return Some(DynWriteLitSource::EncodedTemplate {
            tpl_root,
            tpl_const_tree,
            dead_call: Some(args_root),
        });
    }
    None
}

fn match_lit_args_aggregate(
    view: &View<'_>,
    def: &Op,
    extra_prune: &mut Vec<ValueId>,
) -> Option<DynWriteLitSource> {
    let (tpl_val, args_field) = view.inlined_arguments_parts(def)?;
    extra_prune.push(tpl_val);
    extra_prune.push(args_field);
    if let Some((len_root, len_tree)) = chase_const_ptr_root(view, args_field) {
        if let Some(byte_len) = decode_odd_from_str_len(len_tree) {
            let (tpl_root, tpl_tree) = chase_const_ptr_root(view, tpl_val)?;
            if let ConstTree::Str(id) = tpl_tree {
                if is_shared_str_ref_ty(view.table, view.func.values[tpl_root].ty)
                    && view.func.values[tpl_root].carrier == Carrier::Baseline
                    && view.interns.str(*id).is_some_and(|s| s.len() == byte_len)
                {
                    return Some(DynWriteLitSource::DirectStr {
                        str_val: tpl_root,
                        dead_call: None,
                    });
                }
            }
            if decode_from_str_template(tpl_tree, byte_len, view.interns).is_some() {
                return Some(DynWriteLitSource::FromStrPair {
                    tpl_root,
                    tpl_tree: tpl_tree.clone(),
                    len_root,
                    len_tree: len_tree.clone(),
                });
            }
            return None;
        }
    }
    let (elems, list_spine) = view.list_elements(args_field)?;
    if !elems.is_empty() {
        return None;
    }
    let (tpl_root, tpl_const_tree) = find_single_literal_template_root(view, tpl_val)?;
    extra_prune.extend(list_spine);
    Some(DynWriteLitSource::EncodedTemplate {
        tpl_root,
        tpl_const_tree,
        dead_call: None,
    })
}

fn match_zero_placeholder_lit_args(
    view: &View<'_>,
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
    cha: &FmtWriteCha,
    args_operand: ValueId,
) -> Option<(DynWriteLitSource, Vec<ValueId>)> {
    let mut extra_prune = Vec::new();
    let mut args_root = args_operand;
    loop {
        extra_prune.push(args_root);
        match view.def(args_root).map(|op| &op.kind) {
            Some(OpKind::Copy(inner) | OpKind::Move(inner)) => args_root = *inner,
            _ => break,
        }
    }
    let def = view.def(args_root)?;
    let source = match &def.kind {
        OpKind::Call { .. } => {
            match_lit_args_call(view, table, items, cha, args_root, &mut extra_prune)?
        }
        OpKind::Const(tree) => {
            if !is_arguments_struct_ty(view.table, view.interns, view.func.values[args_root].ty)
                || decode_const_from_str_arguments(tree, view.interns).is_none()
            {
                return None;
            }
            DynWriteLitSource::ConstArgs {
                const_root: args_root,
                tree: tree.clone(),
            }
        }
        OpKind::Aggregate { .. } => match_lit_args_aggregate(view, def, &mut extra_prune)?,
        _ => return None,
    };
    Some((source, extra_prune))
}

fn analyze_dyn_write_fmt_literals(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
    cha: &FmtWriteCha,
) -> Vec<DynWriteLitSite> {
    let view = View::new(func, &interns.types, interns);
    let mut sites = Vec::new();
    for (b, block) in func.blocks.iter_enumerated() {
        for (i, op) in block.all_ops().enumerate() {
            let Some((receiver_ty, receiver_val, args_operand, mut extra_prune)) =
                match_dyn_write_fmt_call(func, interns, table, items, cha, op)
            else {
                continue;
            };
            let Some((source, args_prune)) =
                match_zero_placeholder_lit_args(&view, table, items, cha, args_operand)
            else {
                continue;
            };
            extra_prune.extend(args_prune);
            sites.push(DynWriteLitSite {
                consumer: (b, i),
                receiver_ty,
                receiver_val,
                args_operand,
                extra_prune,
                source,
            });
        }
    }
    sites
}

struct DynLitEmitCx<'a> {
    uses: &'a BTreeMap<ValueId, u32>,
    reused_roots: BTreeSet<ValueId>,
}

impl DynLitEmitCx<'_> {
    fn alloc_const(
        &mut self,
        cand: &mut Func,
        ops: &mut Vec<Op>,
        root: ValueId,
        tree: &ConstTree,
        origin: OriginId,
    ) -> ValueId {
        if self.uses.get(&root).copied().unwrap_or(0) == 1 && self.reused_roots.insert(root) {
            return root;
        }
        let ty = cand.values[root].ty;
        let v = cand.values.push(ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin,
        });
        ops.push(Op {
            result: Some(v),
            origin,
            kind: OpKind::Const(tree.clone()),
        });
        v
    }

    fn emit_format_lit(
        &mut self,
        cand: &mut Func,
        ops: &mut Vec<Op>,
        site: &DynWriteLitSite,
        origin: OriginId,
        dead_calls: &mut BTreeSet<ValueId>,
    ) -> Option<ValueId> {
        let push_nop_lit = |cand: &mut Func, ops: &mut Vec<Op>, args: Vec<ValueId>| {
            let v_lit = cand.values.push(ValueDef {
                ty: cand.values[site.args_operand].ty,
                carrier: Carrier::FmtKernel,
                origin,
            });
            ops.push(Op {
                result: Some(v_lit),
                origin,
                kind: OpKind::Call {
                    callee: RCallee::Nop,
                    args,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::FormatArgsNew),
                },
            });
            v_lit
        };
        match &site.source {
            DynWriteLitSource::DirectStr { str_val, dead_call } => {
                if let Some(call_val) = *dead_call {
                    dead_calls.insert(call_val);
                }
                Some(*str_val)
            }
            DynWriteLitSource::ConstArgs { const_root, tree } => {
                let c_val = self.alloc_const(cand, ops, *const_root, tree, origin);
                Some(push_nop_lit(cand, ops, vec![c_val]))
            }
            DynWriteLitSource::FromStrPair {
                tpl_root,
                tpl_tree,
                len_root,
                len_tree,
            } => {
                let t_val = self.alloc_const(cand, ops, *tpl_root, tpl_tree, origin);
                let l_val = self.alloc_const(cand, ops, *len_root, len_tree, origin);
                Some(push_nop_lit(cand, ops, vec![t_val, l_val]))
            }
            DynWriteLitSource::EncodedTemplate {
                tpl_root,
                tpl_const_tree,
                dead_call,
            } => {
                let t_val = if let Some(tree) = tpl_const_tree {
                    self.alloc_const(cand, ops, *tpl_root, tree, origin)
                } else if self.uses.get(tpl_root).copied().unwrap_or(0) == 1
                    && self.reused_roots.insert(*tpl_root)
                {
                    *tpl_root
                } else {
                    return None;
                };
                if let Some(call_val) = *dead_call {
                    dead_calls.insert(call_val);
                }
                Some(push_nop_lit(cand, ops, vec![t_val]))
            }
        }
    }
}

fn apply_dyn_write_fmt_literals(
    candidate: &mut Func,
    orig_func: &Func,
    dyn_sites: &[DynWriteLitSite],
    cha: &FmtWriteCha,
    prune_roots: &mut Vec<ValueId>,
    dead_calls: &mut BTreeSet<ValueId>,
) -> bool {
    if dyn_sites.is_empty() {
        return false;
    }
    let uses = use_counts(orig_func);
    let mut emit_cx = DynLitEmitCx {
        uses: &uses,
        reused_roots: BTreeSet::new(),
    };
    let mut ordered: Vec<&DynWriteLitSite> = dyn_sites.iter().collect();
    // Process in descending `(block, op_idx)` order so inserting plain ops before a consumer never
    // shifts indices of earlier unvisited consumers in the same block.
    ordered.sort_by_key(|a| std::cmp::Reverse((a.consumer.0 .0, a.consumer.1)));

    let mut applied_any = false;
    for site in ordered {
        let (blk, orig_idx) = site.consumer;
        let origin = candidate.blocks[blk]
            .op(orig_idx)
            .map_or(OriginId(0), |op| op.origin);
        let mut inserted_ops = Vec::new();
        let Some(lit_val) =
            emit_cx.emit_format_lit(candidate, &mut inserted_ops, site, origin, dead_calls)
        else {
            continue;
        };
        let shift = inserted_ops.len();
        if shift > 0 {
            candidate.blocks[blk]
                .plain_ops
                .splice(orig_idx..orig_idx, inserted_ops);
        }
        if let Some(mut op) = candidate.blocks[blk].op_mut(orig_idx + shift) {
            op.set_throwing_kind(ThrowingOpKind::Call {
                callee: RCallee::Virtual {
                    slot: cha.write_str_slot,
                    receiver: site.receiver_ty,
                },
                args: vec![site.receiver_val, lit_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            });
            prune_roots.push(site.args_operand);
            prune_roots.extend(site.extra_prune.iter().copied());
            applied_any = true;
        }
    }
    applied_any
}

fn commit_universal_native_string_sites_impl<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<crate::jir::repr::VerifiedFunc<S>, Decline>>,
    live: &BTreeSet<JsName>,
    skip: &BTreeSet<JsName>,
    items: &crate::lower::js::host::ItemIndex,
    interns_override: Option<&BTreeMap<JsName, Arc<Interns>>>,
) -> BTreeSet<JsName> {
    let fmt_write_cha = analyze_fmt_write_cha(table, funcs, items);
    let mut touched = BTreeSet::new();
    for (name, entry) in funcs.iter_mut() {
        if !live.contains(name) || skip.contains(name) {
            continue;
        }
        let Ok(func) = entry else {
            continue;
        };
        let Some(link_item) = table.get(name) else {
            continue;
        };
        if !matches!(
            link_item.jir.semantic(),
            Some(BodySemantic::Ordinary | BodySemantic::JsExport | BodySemantic::JsExportUnchecked)
        ) {
            continue;
        }
        let Some(interns) = interns_override
            .and_then(|overrides| overrides.get(name).map(Arc::as_ref))
            .or_else(|| link_item.jir.interns())
        else {
            continue;
        };
        let sites = analyze_universal(func, interns, table, items);
        let dyn_sites = fmt_write_cha
            .as_ref()
            .map(|cha| analyze_dyn_write_fmt_literals(func, interns, table, items, cha))
            .unwrap_or_default();
        if sites.is_empty() && dyn_sites.is_empty() {
            continue;
        }
        let rewrite_res = func.clone().try_pass(
            &interns.types,
            crate::opt::observed_carriers,
            |candidate| {
                let mut applied_any = false;
                let mut prune_roots = Vec::new();
                let mut dead_derefs = BTreeSet::new();
                let mut dead_calls = BTreeSet::new();
                let mut dead_block_params = BTreeMap::new();
                for site in &sites {
                    if candidate.values[site.args_value].carrier != Carrier::Baseline {
                        continue;
                    }
                    // Pre-check that `write_fmt`'s return type is the canonical
                    // `Result<(), fmt::Error>` so `intercept` can never decline later in Phase C.
                    if let SiteKind::WriteFmt {
                        result: Some(res), ..
                    } = site.kind
                    {
                        let res_ty = candidate.values[res].ty;
                        if write_ok_expr(&interns.types, interns, res_ty).is_err() {
                            continue;
                        }
                    }
                    // Capture pre-rewrite operands of the `Arguments` / `Argument` constructors so
                    // any disconnected array / `Placeholder` / `RawView` / `Transmute` ops are
                    // swept cleanly.
                    if let Some(op) = candidate.blocks[site.new_call.0].op(site.new_call.1) {
                        op.kind.for_each_use(|v| prune_roots.push(v));
                    }
                    for &pos in &site.display_calls {
                        if let Some(op) = candidate.blocks[pos.0].op(pos.1) {
                            op.kind.for_each_use(|v| prune_roots.push(v));
                        }
                    }
                    for &(rename, _) in &site.renames {
                        prune_roots.push(rename);
                    }

                    // Rewrite each argument constructor (`Argument::new_*` call or MIR-inlined
                    // `Argument` aggregate) into a direct `RCallee::Nop` `FormatArgumentNew*`
                    // taking `&T` directly.
                    for (pos, arg) in site.display_calls.iter().zip(&site.args) {
                        if let Some(mut op) = candidate.blocks[pos.0].op_mut(pos.1) {
                            op.set_throwing_kind(ThrowingOpKind::Call {
                                callee: RCallee::Nop,
                                args: vec![arg.reference],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Standard(arg.format.standard_op()),
                            });
                        }
                        candidate.values[arg.value].carrier = Carrier::FmtKernel;
                    }

                    // Rewrite the `Arguments` constructor (`Arguments::new` call or MIR-inlined
                    // `Arguments` aggregate) into a flattened `RCallee::Nop` `FormatArgsNew` taking
                    // `[template_const, arg0, arg1, ...]` directly, bypassing the dead
                    // `[Argument; N]` array.
                    let mut flat_args = Vec::with_capacity(1 + site.args.len());
                    flat_args.push(site.template_value);
                    flat_args.extend(site.args.iter().map(|arg| arg.value));
                    if let Some(mut op) = candidate.blocks[site.new_call.0].op_mut(site.new_call.1)
                    {
                        op.set_throwing_kind(ThrowingOpKind::Call {
                            callee: RCallee::Nop,
                            args: flat_args,
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::FormatArgsNew),
                        });
                    }
                    candidate.values[site.args_value].carrier = Carrier::FmtKernel;

                    // Tag the consumer with its standard op so `prune_invoke` and `intercept`
                    // recognize it directly without requiring `ItemIndex`. When `dead_derefs` were
                    // peeled between `args_value` and the consumer (inlined `format` ->
                    // `format_inner`), wire the consumer directly to `site.args_value` so the
                    // intermediate `Copy`/`Deref`/`BorrowView` chain becomes 0-use and is swept
                    // cleanly.
                    if let Some(mut op) = candidate.blocks[site.consumer.0].op_mut(site.consumer.1)
                    {
                        if let Some(ThrowingOpMut::Call {
                            args: call_args,
                            semantic,
                            ..
                        }) = op.as_throwing_mut()
                        {
                            if !site.dead_derefs.is_empty() {
                                let arg_pos = match site.kind {
                                    SiteKind::ToString => 0,
                                    SiteKind::WriteFmt { .. } => 1,
                                };
                                if let Some(slot) = call_args.get_mut(arg_pos) {
                                    prune_roots.push(*slot);
                                    *slot = site.args_value;
                                }
                                dead_derefs.extend(site.dead_derefs.iter().copied());
                                for &(blk_id, param_val) in &site.dead_block_params {
                                    dead_block_params.insert(param_val, blk_id);
                                }
                            }
                            *semantic = CallSemantic::Standard(match site.kind {
                                SiteKind::ToString => StandardOperation::FormatArgsToString,
                                SiteKind::WriteFmt { .. } => StandardOperation::StringFmtWriteFmt,
                            });
                        }
                    }

                    for &(rename, renamed) in &site.renames {
                        candidate.values[rename].carrier = candidate.values[renamed].carrier;
                    }
                    applied_any = true;
                }
                applied_any |= fmt_write_cha.as_ref().is_some_and(|cha| {
                    apply_dyn_write_fmt_literals(
                        candidate,
                        func,
                        &dyn_sites,
                        cha,
                        &mut prune_roots,
                        &mut dead_calls,
                    )
                });
                if !applied_any {
                    return PassResult::Abort(());
                }
                let prune_candidates = collect_pure_spine_candidates(
                    func,
                    &prune_roots,
                    &dead_derefs,
                    &dead_block_params,
                );
                sweep_dead_spine_ops(
                    candidate,
                    &prune_candidates,
                    &dead_derefs,
                    &dead_calls,
                    &dead_block_params,
                );
                PassResult::Changed(())
            },
            |_| (),
        );
        if let Ok((verified, ())) = rewrite_res {
            *func = verified;
            touched.insert(name.clone());
        }
    }
    touched
}

/// Every value's use count: op operands plus terminator/edge arguments.
fn use_counts(func: &Func) -> BTreeMap<ValueId, u32> {
    let mut uses: BTreeMap<ValueId, u32> = BTreeMap::new();
    for block in &func.blocks {
        block.for_each_use(|v| {
            *uses.entry(v).or_default() += 1;
        });
    }
    uses
}

/// Proves one consumer's `Arguments` construction (both `Arguments::new` calls and rustc 1.99
/// MIR-inlined `core::fmt::Arguments` / `Placeholder` aggregates). `consumer` and consumer
/// `callees` are filled by the caller.
fn prove_site(cx: &ProveCx<'_>, kind: SiteKind, arguments: ValueId) -> Option<Site> {
    let view = cx.view;
    // The Arguments operand, through single-use renames (and MIR-inlined
    // `Deref(BorrowView(Value(args), []))` round-trips) to `Arguments::new` or `Arguments { .. }`.
    let mut spine = vec![arguments];
    let mut chain = Vec::new();
    let mut dead_derefs = Vec::new();
    let mut dead_block_params = Vec::new();
    let mut at = arguments;
    let args_value = loop {
        match view.def(at).map(|op| &op.kind) {
            Some(OpKind::Copy(inner) | OpKind::Move(inner)) => {
                chain.push(at);
                at = *inner;
                spine.push(at);
            }
            Some(OpKind::Deref(ptr)) => {
                // Peel single-use `Copy`/`Move`, single-predecessor block params, and
                // `Field(Aggregate(..))` (left by MIR inlining of `alloc::fmt::format` before
                // post-commit DCE) to reach the underlying `BorrowView(Value(inner), [], mut: false)`.
                let mut p = *ptr;
                let mut found_inner = None;
                for _ in 0..16 {
                    spine.push(p);
                    if let Some(op) = view.def(p) {
                        match &op.kind {
                            OpKind::Copy(inner) | OpKind::Move(inner) => p = *inner,
                            OpKind::Field {
                                base,
                                variant: None,
                                field,
                            } => {
                                let mut b = *base;
                                let mut agg_fields = None;
                                for _ in 0..16 {
                                    spine.push(b);
                                    if let Some(bop) = view.def(b) {
                                        match &bop.kind {
                                            OpKind::Copy(inner) | OpKind::Move(inner) => b = *inner,
                                            OpKind::Aggregate {
                                                active_field: None,
                                                fields,
                                                ..
                                            } => {
                                                agg_fields = Some(fields.as_slice());
                                                break;
                                            }
                                            _ => return None,
                                        }
                                    } else if let Some((blk_id, incoming)) =
                                        resolve_single_incoming_param(view.func, b)
                                    {
                                        dead_block_params.push((blk_id, b));
                                        b = incoming;
                                    } else {
                                        return None;
                                    }
                                }
                                let next = *agg_fields?.get(*field as usize)?;
                                p = next;
                            }
                            OpKind::BorrowView {
                                root: Root::Value(inner),
                                path,
                                mutable: false,
                            } if path.is_empty() => {
                                found_inner = Some(*inner);
                                break;
                            }
                            _ => return None,
                        }
                    } else if let Some((blk_id, incoming)) =
                        resolve_single_incoming_param(view.func, p)
                    {
                        dead_block_params.push((blk_id, p));
                        p = incoming;
                    } else {
                        return None;
                    }
                }
                let inner_args = found_inner?;
                dead_derefs.push(at);
                at = inner_args;
                spine.push(at);
            }
            Some(OpKind::Call { .. } | OpKind::Aggregate { .. }) => break at,
            _ => return None,
        }
    };
    let mut renames: Vec<(ValueId, ValueId)> = if dead_derefs.is_empty() {
        chain
            .into_iter()
            .map(|rename| (rename, args_value))
            .collect()
    } else {
        Vec::new()
    };
    let new_call = view.def_at(args_value)?;
    let new_op = view.func.blocks[new_call.0].op(new_call.1)?;
    let mut callees: BTreeSet<ItemId> = BTreeSet::new();
    let (template, list) = match &new_op.kind {
        OpKind::Call { args: new_args, .. } => {
            let (StandardOperation::FormatArgsNew, new_item) = *cx.machinery.get(&new_call)? else {
                return None;
            };
            let [template, list] = new_args.as_slice() else {
                return None;
            };
            callees.insert(new_item);
            (*template, *list)
        }
        OpKind::Aggregate { .. } => view.inlined_arguments_parts(new_op)?,
        _ => return None,
    };

    let (template_value, template_bytes) = view.const_bytes_root(template)?;
    let (pieces, specs) = decode_template(&template_bytes)?;
    let (elements, list_spine) = view.list_elements(list)?;
    spine.extend(list_spine);
    if specs.len() != elements.len() || pieces.len() != elements.len() + 1 {
        return None;
    }

    let mut args = Vec::with_capacity(elements.len());
    let mut display_calls = Vec::with_capacity(elements.len());
    for (element, &spec) in elements.iter().zip(&specs) {
        let mut at = *element;
        spine.push(at);
        let mut chain = Vec::new();
        let value = loop {
            match view.def(at).map(|op| &op.kind) {
                Some(OpKind::Copy(inner) | OpKind::Move(inner)) => {
                    chain.push(at);
                    at = *inner;
                    spine.push(at);
                }
                Some(OpKind::Call { .. } | OpKind::Aggregate { .. }) => break at,
                _ => return None,
            }
        };
        renames.extend(chain.into_iter().map(|rename| (rename, value)));
        let display_call = view.def_at(value)?;
        let display_op = view.func.blocks[display_call.0].op(display_call.1)?;
        let (format, reference, inlined_self) = match &display_op.kind {
            OpKind::Call {
                args: display_args, ..
            } => {
                let (arg_op, display_item) = *cx.machinery.get(&display_call)?;
                let format = match arg_op {
                    StandardOperation::FormatArgumentNewDisplay => ArgFormat::Display,
                    StandardOperation::FormatArgumentNewLowerHex => ArgFormat::LowerHex,
                    StandardOperation::FormatArgumentNewUpperHex => ArgFormat::UpperHex,
                    _ => return None,
                };
                let [reference] = display_args.as_slice() else {
                    return None;
                };
                callees.insert(display_item);
                (format, *reference, None)
            }
            OpKind::Aggregate { .. } => {
                let (format, reference, self_ty) =
                    view.inlined_argument_parts(display_op, cx.link_table, cx.items)?;
                (format, reference, Some(self_ty))
            }
            _ => return None,
        };
        let (_, _, kind) = view.display_source(reference)?;
        if let Some(self_ty) = inlined_self {
            if !self_ty.matches(kind) {
                return None;
            }
        }
        if !supported_arg_spec(format, kind, spec) {
            return None;
        }
        args.push(DisplayArg {
            format,
            value,
            reference,
        });
        display_calls.push(display_call);
    }
    // Every spine value carries a native text after the commit (or is bypassed when flattened),
    // so anything else reading one would read the wrong shape: each must be used exactly once.
    if !spine.iter().all(|v| (cx.used_once)(*v)) {
        return None;
    }
    // The write_fmt receiver must be the exact `&mut String` the builder contract expects.
    if let SiteKind::WriteFmt { receiver, .. } = kind {
        let recv_ty = view.table.peeled(view.ty(receiver)?);
        let TypeKind::Reference {
            pointee,
            mutable: true,
        } = *view.kind_of(recv_ty)?
        else {
            return None;
        };
        let descriptor = view.table.get(view.table.peeled(pointee))?;
        if descriptor.candidate() != RepresentationCandidate::String {
            return None;
        }
    }
    Some(Site {
        kind,
        consumer: (RBlockId(0), 0),
        new_call,
        args_value,
        template_value,
        display_calls,
        renames,
        dead_derefs,
        dead_block_params,
        args,
        callees,
    })
}

// -- emit-time inlining ------------------------------------------------------------------------

use crate::jir::decline::OpClass;
use crate::lower::js::call::Lowered;
use crate::lower::js::{decline, JsCx, Res};

/// The kernel's emission hook (`lower/js/call.rs`): the inline lowering of a marked format call,
/// `None` for every call the plan did not commit.
///
/// A mark is a committed non-`Baseline` carrier on a constructor call's result — a shape only
/// [`crate::plan::representation`] produces, and only on identity-proven sites — so `off`,
/// `report` and an uncommitted `on` run never reach past the identity check here.
pub(crate) fn intercept(cx: &mut JsCx<'_>, op: &Op) -> Res<Option<Lowered>> {
    let OpKind::Call {
        callee,
        args,
        semantic,
        ..
    } = &op.kind
    else {
        return Ok(None);
    };
    let operation = match callee {
        RCallee::Nop => match semantic {
            CallSemantic::Standard(operation)
                if matches!(
                    operation,
                    StandardOperation::FormatArgsNew
                        | StandardOperation::FormatArgumentNewDisplay
                        | StandardOperation::FormatArgumentNewLowerHex
                        | StandardOperation::FormatArgumentNewUpperHex
                ) =>
            {
                *operation
            }
            _ => return Ok(None),
        },
        RCallee::Direct { item, .. } => match cx.items.get(item).and_then(|entry| entry.standard) {
            Some(operation) if is_format_machinery(operation) => operation,
            // The index may not know the item (a driverless lowering); the consumer identity is
            // also on the call itself.
            _ => match semantic {
                CallSemantic::Standard(
                    operation @ (StandardOperation::FormatArgsToString
                    | StandardOperation::StringFmtWriteFmt),
                ) => *operation,
                _ => return Ok(None),
            },
        },
        _ => return Ok(None),
    };
    let func = cx.func;
    let marked = |v: ValueId| func.values[v].carrier != Carrier::Baseline;
    let view = View::new(func, cx.table, cx.interns);
    match operation {
        StandardOperation::FormatArgumentNewDisplay
        | StandardOperation::FormatArgumentNewLowerHex
        | StandardOperation::FormatArgumentNewUpperHex => {
            let Some(result) = op.result.filter(|result| marked(*result)) else {
                return Ok(None);
            };
            let [reference] = args.as_slice() else {
                return Err(kernel_decline("marked new_argument arity"));
            };
            let Some((root, path, kind)) = view.display_source(*reference) else {
                return Err(kernel_decline("marked new_argument has no proven source"));
            };
            let format = match operation {
                StandardOperation::FormatArgumentNewDisplay => ArgFormat::Display,
                StandardOperation::FormatArgumentNewLowerHex => ArgFormat::LowerHex,
                StandardOperation::FormatArgumentNewUpperHex => ArgFormat::UpperHex,
                _ => unreachable!(),
            };
            let Some(spec) = find_placeholder_spec(&view, cx.items, result) else {
                return Err(kernel_decline(
                    "marked new_argument has no unique Arguments::new consumer",
                ));
            };
            if !supported_arg_spec(format, kind, spec) {
                return Err(kernel_decline(
                    "marked new_argument placeholder spec unsupported",
                ));
            }
            let (stmts, text) = format_text(
                cx,
                root,
                &path,
                kind,
                format,
                spec,
                cx.func.values[result].carrier,
            )?;
            if stmts.is_empty() {
                Ok(Some(Lowered::value(text)))
            } else {
                Ok(Some(Lowered::Value(stmts, text)))
            }
        }
        StandardOperation::FormatArgsNew => {
            let Some(result) = op.result.filter(|result| marked(*result)) else {
                return Ok(None);
            };
            let _ = result;
            if matches!(callee, RCallee::Nop) {
                if let [const_args] = args.as_slice() {
                    if let Some(lit) = view.const_from_str_arguments(*const_args) {
                        if cx.is_fat_str() {
                            return Err(kernel_decline(
                                "marked from_str literal requires byte-string representation",
                            ));
                        }
                        return Ok(Some(Lowered::value(jsast::string(
                            crate::lower::bstr::byte_string(&lit),
                        ))));
                    }
                } else if let [tpl_val, len_val] = args.as_slice() {
                    if !marked(view.chase_copies(*len_val)) {
                        if let Some(lit) = view.const_from_str_pair(*tpl_val, *len_val) {
                            if cx.is_fat_str() {
                                return Err(kernel_decline(
                                    "marked from_str literal requires byte-string representation",
                                ));
                            }
                            return Ok(Some(Lowered::value(jsast::string(
                                crate::lower::bstr::byte_string(&lit),
                            ))));
                        }
                    }
                }
            }
            let (template, elements) = if matches!(callee, RCallee::Nop) {
                let Some((template, rest)) = args.split_first() else {
                    return Err(kernel_decline("marked Arguments::new arity"));
                };
                (*template, rest.to_vec())
            } else {
                let [template, list] = args.as_slice() else {
                    return Err(kernel_decline("marked Arguments::new arity"));
                };
                let Some((elements, _)) = view.list_elements(*list) else {
                    return Err(kernel_decline(
                        "marked Arguments::new has no argument array",
                    ));
                };
                (*template, elements)
            };
            let (pieces, _) = if let Some(decoded) = view
                .const_bytes(template)
                .as_deref()
                .and_then(decode_template)
            {
                decoded
            } else if matches!(callee, RCallee::Nop) && elements.is_empty() {
                let lit = view
                    .const_single_literal_template(template)
                    .ok_or_else(|| {
                        kernel_decline("marked Arguments::new has no constant template")
                    })?;
                if cx.is_fat_str() {
                    return Err(kernel_decline(
                        "marked single-literal template requires byte-string representation",
                    ));
                }
                return Ok(Some(Lowered::value(jsast::string(
                    crate::lower::bstr::byte_string(&lit),
                ))));
            } else {
                return Err(kernel_decline(
                    "marked Arguments::new has no constant template",
                ));
            };
            let mut texts = Vec::with_capacity(elements.len());
            for element in &elements {
                let value = view.chase_copies(*element);
                if !marked(value) {
                    return Err(kernel_decline(
                        "marked Arguments::new reads an unmarked argument",
                    ));
                }
                texts.push(cx.expr_of(value)?);
            }
            if pieces.len() != texts.len() + 1 {
                return Err(kernel_decline("marked format template arity"));
            }
            let byte_strings =
                !cx.is_host_utf16() && (cx.heap().native_string_enabled || cx.bstr_enabled());
            Ok(Some(Lowered::value(concat_format_pieces_with_bytes(
                &pieces,
                &texts,
                byte_strings,
            ))))
        }
        StandardOperation::FormatArgsToString => {
            let [arguments] = args.as_slice() else {
                if args.iter().any(|&a| marked(view.chase_copies(a))) {
                    return Err(kernel_decline("marked format! arity"));
                }
                return Ok(None);
            };
            if !marked(view.chase_copies(*arguments)) {
                return Ok(None);
            }
            let result = op
                .result
                .ok_or_else(|| kernel_decline("marked format! has no destination"))?;
            let text = cx.expr_of(*arguments)?;
            match cx.func.values[result].carrier {
                Carrier::Baseline if cx.heap().native_string_enabled => {
                    let (bind, name) = cx.temp(text);
                    Ok(Some(Lowered::Value(
                        vec![bind],
                        jsast::object_of(vec![
                            ("s", name.clone()),
                            ("cap", jsast::member(name, "length")),
                        ]),
                    )))
                }
                _ => Err(kernel_decline("marked format! destination is not native")),
            }
        }
        StandardOperation::StringFmtWriteFmt => {
            let [receiver, arguments] = args.as_slice() else {
                if args.iter().any(|&a| marked(view.chase_copies(a))) {
                    return Err(kernel_decline("marked write_fmt arity"));
                }
                return Ok(None);
            };
            if !marked(view.chase_copies(*arguments)) {
                return Ok(None);
            }
            let walk = cx.pointee_place(*receiver)?;
            let recv = cx.read_place(&walk.place);
            if !cx.heap().native_string_enabled {
                return Err(kernel_decline(
                    "marked write_fmt requires universal native String",
                ));
            }
            let text = cx.expr_of(*arguments)?;
            let stmts = vec![if cx.heap().string_capacity_observed {
                jsast::expr_stmt(jsast::rt_call(
                    ShimHelper::NstrPush.name(),
                    vec![recv, text],
                ))
            } else {
                jsast::expr_stmt(jsast::compound_assign(
                    jsast::CompoundOp::Add,
                    jsast::AssignTarget::member(recv, "s"),
                    text,
                ))
            }];
            match op.result {
                None => Ok(Some(Lowered::Done(stmts))),
                Some(result) => {
                    let ok =
                        write_ok_expr(cx.table, cx.interns, cx.ty_of(result)?).map_err(|_| {
                            kernel_decline("marked write_fmt result is not Result<(), fmt::Error>")
                        })?;
                    Ok(Some(Lowered::Value(stmts, ok)))
                }
            }
        }
        _ => Ok(None),
    }
}

fn kernel_decline(detail: &str) -> crate::jir::decline::Decline {
    decline(OpClass::Call, format!("format kernel: {detail}"))
}

/// Finds the unique `Arguments::new` call whose element array consumes `arg_result` and returns
/// its decoded [`PlaceholderSpec`] at that element's index. Fails closed (`None`) unless
/// `arg_result` appears in exactly one element of one marked `Arguments::new` call.
fn find_placeholder_spec(
    view: &View<'_>,
    items: &crate::lower::js::host::ItemIndex,
    arg_result: ValueId,
) -> Option<PlaceholderSpec> {
    let mut found: Option<PlaceholderSpec> = None;
    for block in &view.func.blocks {
        for op in block.all_ops() {
            let OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } = &op.kind
            else {
                continue;
            };
            let Some(res) = op.result else {
                continue;
            };
            if view.func.values[res].carrier == Carrier::Baseline {
                continue;
            }
            let (template, elements) = match callee {
                RCallee::Nop
                    if matches!(
                        semantic,
                        CallSemantic::Standard(StandardOperation::FormatArgsNew)
                    ) =>
                {
                    let Some((template, rest)) = args.split_first() else {
                        continue;
                    };
                    (*template, rest.to_vec())
                }
                RCallee::Direct { item, .. }
                    if items.get(item).and_then(|e| e.standard)
                        == Some(StandardOperation::FormatArgsNew) =>
                {
                    let [template, list] = args.as_slice() else {
                        continue;
                    };
                    let Some((elements, _)) = view.list_elements(*list) else {
                        continue;
                    };
                    (*template, elements)
                }
                _ => continue,
            };
            let Some((_, specs)) = view
                .const_bytes(template)
                .as_deref()
                .and_then(decode_template)
            else {
                continue;
            };
            if specs.len() != elements.len() {
                continue;
            }
            for (elem, &spec) in elements.iter().zip(&specs) {
                if view.chase_copies(*elem) == arg_result {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(spec);
                }
            }
        }
    }
    found
}

/// The host text of one formatted argument: the place read, wrapped by its proven kind, format,
/// and placeholder options. `mark` is the committed carrier of the `new_*` result, which for a
/// `String` source records the source's own carrier.
///
/// Every piece a site concatenates is well formed on its own, so the concatenation is exactly
/// the text the baseline `String` decodes from its bytes, and two adjacent pieces can never pair
/// into a scalar the baseline never held. A host `&str` is the one piece that may hold a lone
/// surrogate, so it is taken as Rust holds it (`__rt.native_str_wf`: U+FFFD) where it is read.
/// Everything else is well formed by construction: the template's literal pieces are decoded
/// UTF-8 (`decode_template`), the integer, `bool`, `f64`, and `f32` texts are ASCII, a `char` is
/// one scalar, and a native `String` source's text is itself only ever built from such pieces.
fn format_text(
    cx: &mut JsCx<'_>,
    root: Root,
    path: &[Proj],
    kind: DisplayKind,
    format: ArgFormat,
    spec: PlaceholderSpec,
    mark: Carrier,
) -> Res<(Vec<Stmt>, Expr)> {
    let walk = cx.walk_place(&root, path)?;
    let loaded = cx.read_place(&walk.place);
    let byte_strings =
        !cx.is_host_utf16() && (cx.heap().native_string_enabled || cx.bstr_enabled());
    let mut setup = Vec::new();
    let expr = match (format, kind) {
        (ArgFormat::Display, DisplayKind::Integer { .. }) => {
            if spec.is_default() {
                jsast::call(jsast::id("String"), vec![loaded])
            } else {
                jsast::rt_call(
                    ShimHelper::FmtIntDec.name(),
                    vec![
                        loaded,
                        jsast::num(f64::from(spec.width.unwrap_or(0))),
                        jsast::boolean(spec.zero_pad),
                        jsast::boolean(spec.sign_plus),
                    ],
                )
            }
        }
        (ArgFormat::LowerHex | ArgFormat::UpperHex, DisplayKind::Integer { signed, bits }) => {
            let upper = format == ArgFormat::UpperHex;
            if can_inline_unsigned_hex(signed, bits, spec) {
                let mut expr = jsast::method_call(loaded, "toString", vec![jsast::num(16)]);
                if upper {
                    expr = jsast::method_call(expr, "toUpperCase", Vec::new());
                }
                if let Some(width) = spec.width.filter(|w| *w > 0) {
                    expr = jsast::method_call(
                        expr,
                        "padStart",
                        vec![jsast::num(f64::from(width)), jsast::string("0")],
                    );
                }
                expr
            } else {
                jsast::rt_call(
                    ShimHelper::FmtIntHex.name(),
                    vec![
                        loaded,
                        jsast::num(f64::from(bits)),
                        jsast::boolean(upper),
                        jsast::num(f64::from(spec.width.unwrap_or(0))),
                        jsast::boolean(spec.zero_pad),
                        jsast::boolean(spec.alternate),
                    ],
                )
            }
        }
        (ArgFormat::Display, DisplayKind::Bool) => {
            jsast::cond(loaded, jsast::string("true"), jsast::string("false"))
        }
        (ArgFormat::Display, DisplayKind::Char) => {
            if byte_strings {
                let ch = if matches!(loaded, Expr::Ident(_) | Expr::Num(_)) {
                    loaded
                } else {
                    let (bind, id) = cx.temp(loaded);
                    setup.push(bind);
                    id
                };
                jsast::cond(
                    jsast::binary(BinOp::Lt, ch.clone(), jsast::num(128)),
                    jsast::method_call(jsast::id("String"), "fromCharCode", vec![ch.clone()]),
                    jsast::rt_call(ShimHelper::BstrChar.name(), vec![ch]),
                )
            } else {
                jsast::method_call(jsast::id("String"), "fromCodePoint", vec![loaded])
            }
        }
        // Under `js-str=bytes` / universal `NativeString`, every `&str` is already a well-formed
        // UTF-8 byte string.
        (ArgFormat::Display, DisplayKind::Str) => {
            if byte_strings || cx.is_host_utf16() {
                loaded
            } else {
                return Err(kernel_decline("Str display requires byte-string mode"));
            }
        }
        (ArgFormat::Display, DisplayKind::F64) => match spec.precision {
            Some(prec) => jsast::rt_call(
                ShimHelper::FmtFloatFixed.name(),
                vec![
                    loaded,
                    jsast::num(f64::from(prec)),
                    jsast::boolean(spec.sign_plus),
                ],
            ),
            None => jsast::member(
                jsast::rt_call(ShimHelper::NativeF64ToString.name(), vec![loaded]),
                "text",
            ),
        },
        (ArgFormat::Display, DisplayKind::F32) => match spec.precision {
            Some(prec) => jsast::rt_call(
                ShimHelper::FmtFloatFixed.name(),
                vec![
                    loaded,
                    jsast::num(f64::from(prec)),
                    jsast::boolean(spec.sign_plus),
                ],
            ),
            None => jsast::member(
                jsast::rt_call(ShimHelper::NativeF32ToString.name(), vec![loaded]),
                "text",
            ),
        },
        (ArgFormat::Display, DisplayKind::String) => match mark {
            Carrier::FmtKernel if cx.heap().native_string_enabled => jsast::member(loaded, "s"),
            _ => loaded,
        },
        _ => return Err(kernel_decline("unsupported format/kind combination")),
    };
    Ok((setup, expr))
}

#[cfg(test)]
mod tests {
    use super::{
        decode_template, PlaceholderSpec, ALIGN_UNKNOWN, ALTERNATE_FLAG, DEFAULT_FILL,
        PRECISION_FLAG, SIGN_AWARE_ZERO_PAD_FLAG, SIGN_PLUS_FLAG, WIDTH_FLAG,
    };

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
            &(DEFAULT_FILL
                | ALIGN_UNKNOWN
                | ALTERNATE_FLAG
                | SIGN_AWARE_ZERO_PAD_FLAG
                | WIDTH_FLAG)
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
            &(DEFAULT_FILL
                | ALIGN_UNKNOWN
                | SIGN_PLUS_FLAG
                | SIGN_AWARE_ZERO_PAD_FLAG
                | WIDTH_FLAG)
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
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end JIR fixture covering MIR-inlined format_inner and SpecWriteFmt sites"
    )]
    fn v7_track_7a_parse_stdlib_formatter_paths_and_inlined_format_inner_write_fmt() {
        use super::{
            commit_universal_native_string_sites, parse_stdlib_formatter_debug_path, ArgFormat,
            InlinedFormatterSelf,
        };
        use crate::item::{LinkItem, Linkage as ItemLinkage};
        use crate::jir::interns::Interns;
        use crate::jir::origin::{CallerLocation, OriginId};
        use crate::jir::repr::{
            BlockTarget, Carrier, CellDef, CellId, Func, Op, OpKind, RBlock, RBlockId, RCallee,
            RTerm, Root, ValueDef, ValueId,
        };
        use crate::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId,
            DirectItemRef, FnBody, ItemId, Signature, StandardOperation,
        };
        use crate::jir::types::{
            FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, RepresentationCandidate,
            TransparentField, TypeDescriptor, TypeId, TypeKind, VariantDescriptor,
        };
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use mires_object::index_vec::IndexVec;
        use mires_object::item::{ItemKind, JsName};
        use std::collections::{BTreeMap, BTreeSet};

        // 1. Authenticated stdlib formatter `debug_path` parsing (positive + fail-closed negative).
        assert_eq!(
            parse_stdlib_formatter_debug_path(
                "fmt::num::imp::<impl fmt::Display for i32>::fmt",
                true,
                false
            ),
            Some((
                ArgFormat::Display,
                InlinedFormatterSelf::Integer {
                    signed: true,
                    bits: Some(32)
                }
            ))
        );
        assert_eq!(
            parse_stdlib_formatter_debug_path(
                "fmt::num::<impl fmt::LowerHex for u32>::fmt",
                true,
                false
            ),
            Some((
                ArgFormat::LowerHex,
                InlinedFormatterSelf::Integer {
                    signed: false,
                    bits: Some(32)
                }
            ))
        );
        assert_eq!(
            parse_stdlib_formatter_debug_path(
                "fmt::float::<impl fmt::Display for f64>::fmt",
                true,
                false
            ),
            Some((ArgFormat::Display, InlinedFormatterSelf::F64))
        );
        assert_eq!(
            parse_stdlib_formatter_debug_path("<&T as std::fmt::LowerHex>::fmt", true, false),
            Some((ArgFormat::LowerHex, InlinedFormatterSelf::BlanketRef))
        );
        assert_eq!(
            parse_stdlib_formatter_debug_path(
                "<string::String as core::fmt::Display>::fmt",
                false,
                true
            ),
            Some((ArgFormat::Display, InlinedFormatterSelf::String))
        );
        // Fail-closed rejections: spoofed non-core/non-alloc, Debug, Octal, custom user struct.
        assert_eq!(
            parse_stdlib_formatter_debug_path(
                "fmt::num::imp::<impl fmt::Display for i32>::fmt",
                false,
                false
            ),
            None
        );
        assert_eq!(
            parse_stdlib_formatter_debug_path(
                "<string::String as core::fmt::Display>::fmt",
                false,
                false
            ),
            None
        );
        assert_eq!(
            parse_stdlib_formatter_debug_path("<i32 as core::fmt::Debug>::fmt", true, false),
            None
        );
        assert_eq!(
            parse_stdlib_formatter_debug_path("<u32 as core::fmt::Octal>::fmt", true, false),
            None
        );
        assert_eq!(
            parse_stdlib_formatter_debug_path(
                "<MyUserType as core::fmt::Display>::fmt",
                true,
                false
            ),
            None
        );

        // 2. End-to-end MIR-inlined `format_inner` (with BorrowView -> Aggregate -> Goto ->
        // block_param -> Field(0) -> Deref -> Copy) + MIR-inlined `SpecWriteFmt::spec_write_fmt`
        // (with `RawView(Root::Cell, [], mut: false)` + `<&T as std::fmt::LowerHex>::fmt`).
        let mut interns = Interns::new();
        let s_template = interns.intern_str("template");
        let s_args = interns.intern_str("args");
        let s_ty = interns.intern_str("ty");
        let s_value = interns.intern_str("value");
        let s_formatter = interns.intern_str("formatter");
        let s_placeholder = interns.intern_str("Placeholder");
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_arg_struct = interns.intern_str("Argument");
        let s_args_struct = interns.intern_str("Arguments");
        let s_wrap = interns.intern_str("Wrap");
        let s_string = interns.intern_str("String");
        let s_f0 = interns.intern_str("_0");
        let sym_fmt_i32 = interns.intern_str("core$fmt$num$imp$i32_display$h0123456789abcdef");
        let sym_fmt_hex_ref = interns.intern_str("core$fmt$lowerhex_ref$h0123456789abcdef");
        let sym_format_inner =
            interns.intern_str("alloc$fmt$format$format_inner$h0123456789abcdef");
        let sym_spec_write_fmt =
            interns.intern_str("core$fmt$Write$write_fmt$SpecWriteFmt$h0123456789abcdef");

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        };
        let item_fmt_i32 = mk_item(10);
        let item_fmt_hex_ref = mk_item(11);
        let item_format_inner = mk_item(12);
        let item_spec_write_fmt = mk_item(13);

        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_i32 = TypeId(3);
        let t_ref_i32 = TypeId(4);
        let t_ref_u8 = TypeId(5);
        let t_raw_ref_u8 = TypeId(6);
        let t_raw_unit = TypeId(7);
        let t_fn_i32 = TypeId(8);
        let t_fn_hex = TypeId(9);
        let t_arg_enum = TypeId(10);
        let t_arg = TypeId(11);
        let t_arg_arr = TypeId(12);
        let t_raw_arg = TypeId(13);
        let t_raw_u8 = TypeId(14);
        let t_arguments = TypeId(15);
        let t_ref_arguments = TypeId(16);
        let t_wrap_ref_args = TypeId(17);
        let t_string = TypeId(18);
        let t_mut_ref_string = TypeId(19);
        let t_fmt_error = TypeId(20);
        let t_fmt_result = TypeId(21);

        let mk_td = |id: TypeId, kind: TypeKind, size: u64| {
            let is_indirect = matches!(kind, TypeKind::Adt { .. } | TypeKind::Array { .. });
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(
                    size,
                    std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap(),
                ),
                js: JsFacts {
                    int,
                    is_indirect,
                    needs_clone: is_indirect,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };

        interns
            .types
            .insert(mk_td(t_unit, TypeKind::Tuple(vec![]), 0));
        interns.types.insert(mk_td(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            1,
        ));
        interns.types.insert(mk_td(
            t_i32,
            TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_ref_i32,
            TypeKind::Reference {
                pointee: t_i32,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_ref_u8,
            TypeKind::Reference {
                pointee: t_u8,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_raw_ref_u8,
            TypeKind::RawPointer {
                pointee: t_ref_u8,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_raw_unit,
            TypeKind::RawPointer {
                pointee: t_unit,
                mutable: false,
            },
            4,
        ));
        let sig_i32 = crate::jir::interns::SigId(0);
        let sig_hex = crate::jir::interns::SigId(1);
        interns.types.insert(mk_td(
            t_fn_i32,
            TypeKind::FnDef {
                def: item_fmt_i32.definition,
                sig: sig_i32,
                instance: Some(DirectItemRef {
                    item: item_fmt_i32,
                    link_name: sym_fmt_i32,
                }),
            },
            0,
        ));
        interns.types.insert(mk_td(
            t_fn_hex,
            TypeKind::FnDef {
                def: item_fmt_hex_ref.definition,
                sig: sig_hex,
                instance: Some(DirectItemRef {
                    item: item_fmt_hex_ref,
                    link_name: sym_fmt_hex_ref,
                }),
            },
            0,
        ));
        let mut arg_enum_td = mk_td(
            t_arg_enum,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 50,
                },
                args: vec![],
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: vec![VariantDescriptor {
                        name: s_placeholder,
                        fields: vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_value),
                                ty: t_raw_unit,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_formatter),
                                ty: t_fn_i32,
                                offset: 4,
                            },
                        ],
                        logical_discr: 0,
                    }],
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            8,
        );
        arg_enum_td.js.enum_repr =
            Some(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(arg_enum_td);
        let mut arg_td = mk_td(
            t_arg,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 51,
                },
                args: vec![],
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_arg_struct,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(s_ty),
                        ty: t_arg_enum,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            8,
        );
        // Simulate single-field transparent struct peeling to `t_arg_enum` (the exact rustc 1.99 trap!).
        arg_td.js.transparent = Some(TransparentField {
            field: 0,
            ty: t_arg_enum,
        });
        arg_td.js.peeled = t_arg_enum;
        interns.types.insert(arg_td);
        interns.types.insert(mk_td(
            t_arg_arr,
            TypeKind::Array {
                element: t_arg,
                length: 1,
            },
            8,
        ));
        interns.types.insert(mk_td(
            t_raw_arg,
            TypeKind::RawPointer {
                pointee: t_arg,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_raw_u8,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_arguments,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 52,
                },
                args: vec![],
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_args_struct,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_template),
                            ty: t_raw_u8,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_args),
                            ty: t_raw_arg,
                            offset: 4,
                        },
                    ],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            8,
        ));
        interns.types.insert(mk_td(
            t_ref_arguments,
            TypeKind::Reference {
                pointee: t_arguments,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_wrap_ref_args,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 53,
                },
                args: vec![],
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_wrap,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_ref_arguments,
                        offset: 0,
                    }],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            4,
        ));
        let mut string_td = mk_td(
            t_string,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 54,
                },
                args: vec![],
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_string,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            12,
        );
        string_td.adt_meta_mut().unwrap().candidate = RepresentationCandidate::String;
        interns.types.insert(string_td);
        interns.types.insert(mk_td(
            t_mut_ref_string,
            TypeKind::Reference {
                pointee: t_string,
                mutable: true,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_fmt_error,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 56,
                },
                args: vec![],
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_err,
                    fields: vec![],
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            0,
        ));
        let mut res_td = mk_td(
            t_fmt_result,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 55,
                },
                args: vec![t_unit, t_fmt_error],
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_ok,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_unit,
                                offset: 0,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_err,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_fmt_error,
                                offset: 0,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(
                        mires_object::jir::types::IntWidth::W8,
                    ),
                    result_ok_variant: Some(0),
                    tag_key: None,
                },
                meta: mires_object::jir::types::AdtMeta::default(),
            },
            1,
        );
        res_td.js.enum_repr =
            Some(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(res_td);

        let mk_link_item = |sym: &str, debug_path: &str, item_id: ItemId, ins: Interns| {
            let body = Body::Function(FnBody {
                item: item_id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![],
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
            });
            let jir = crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(sym),
                    Some(item_id),
                ),
                body,
                crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
                std::sync::Arc::new(ins),
            );
            LinkItem {
                name: JsName::new(sym.to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: ItemLinkage::internal(),
                debug_path: debug_path.to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            }
        };

        // Build Function A: MIR-inlined `format!("n={}", x)` -> `format_inner` via Goto block param + Field(0) + Deref + Copy.
        let mut vals_a = Vec::new();
        let mut add_a = |ty: TypeId| {
            let id = ValueId(vals_a.len() as u32);
            vals_a.push(ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            id
        };
        let a_x = add_a(t_i32);
        let a_ref_x = add_a(t_ref_i32);
        let a_erased = add_a(t_raw_unit);
        let a_fn = add_a(t_fn_i32);
        let a_ph = add_a(t_arg_enum);
        let a_arg = add_a(t_arg);
        let a_arr = add_a(t_arg_arr);
        let a_arr_ptr = add_a(t_raw_arg);
        let a_tmpl = add_a(t_raw_u8);
        let a_args = add_a(t_arguments);
        let a_ref_args = add_a(t_ref_arguments);
        let a_wrap = add_a(t_wrap_ref_args);
        let a_bparam = add_a(t_wrap_ref_args);
        let a_fld = add_a(t_ref_arguments);
        let a_deref = add_a(t_arguments);
        let a_copy = add_a(t_arguments);
        let a_res = add_a(t_string);

        let func_a = Func {
            item: mk_item(200),
            sig: Signature {
                arguments: vec![t_i32],
                result: t_string,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::from(vec![CellDef {
                ty: t_i32,
                origin: OriginId(0),
                boxed: false,
            }]),
            values: IndexVec::from(vals_a),
            blocks: IndexVec::from(vec![
                RBlock {
                    params: vec![a_x],
                    plain_ops: vec![
                        Op {
                            result: None,
                            origin: OriginId(0),
                            kind: OpKind::CellAlloc(CellId(0)),
                        },
                        Op {
                            result: None,
                            origin: OriginId(0),
                            kind: OpKind::CellStore {
                                cell: CellId(0),
                                v: a_x,
                            },
                        },
                        Op {
                            result: Some(a_ref_x),
                            origin: OriginId(0),
                            kind: OpKind::BorrowView {
                                root: Root::Cell(CellId(0)),
                                path: vec![],
                                mutable: false,
                            },
                        },
                        Op {
                            result: Some(a_erased),
                            origin: OriginId(0),
                            kind: OpKind::Cast {
                                kind: CastKind::Transmute,
                                v: a_ref_x,
                                from: t_ref_i32,
                                to: t_raw_unit,
                            },
                        },
                        Op {
                            result: Some(a_fn),
                            origin: OriginId(0),
                            kind: OpKind::Const(ConstTree::Unit),
                        },
                        Op {
                            result: Some(a_ph),
                            origin: OriginId(0),
                            kind: OpKind::Aggregate {
                                ty: t_arg_enum,
                                variant: 0,
                                active_field: None,
                                fields: vec![a_erased, a_fn],
                            },
                        },
                        Op {
                            result: Some(a_arg),
                            origin: OriginId(0),
                            kind: OpKind::Aggregate {
                                ty: t_arg,
                                variant: 0,
                                active_field: None,
                                fields: vec![a_ph],
                            },
                        },
                        Op {
                            result: Some(a_arr),
                            origin: OriginId(0),
                            kind: OpKind::Aggregate {
                                ty: t_arg_arr,
                                variant: 0,
                                active_field: None,
                                fields: vec![a_arg],
                            },
                        },
                        Op {
                            result: Some(a_arr_ptr),
                            origin: OriginId(0),
                            kind: OpKind::RawView {
                                root: Root::Value(a_arr),
                                path: vec![],
                                mutable: false,
                            },
                        },
                        Op {
                            result: Some(a_tmpl),
                            origin: OriginId(0),
                            kind: OpKind::Const(ConstTree::Aggregate(vec![
                                ConstTree::Scalar { bits: 2, bytes: 1 },
                                ConstTree::Scalar {
                                    bits: b'n' as u128,
                                    bytes: 1,
                                },
                                ConstTree::Scalar {
                                    bits: b'=' as u128,
                                    bytes: 1,
                                },
                                ConstTree::Scalar {
                                    bits: 0xc0,
                                    bytes: 1,
                                },
                                ConstTree::Scalar { bits: 0, bytes: 1 },
                            ])),
                        },
                        Op {
                            result: Some(a_args),
                            origin: OriginId(0),
                            kind: OpKind::Aggregate {
                                ty: t_arguments,
                                variant: 0,
                                active_field: None,
                                fields: vec![a_tmpl, a_arr_ptr],
                            },
                        },
                        Op {
                            result: Some(a_ref_args),
                            origin: OriginId(0),
                            kind: OpKind::BorrowView {
                                root: Root::Value(a_args),
                                path: vec![],
                                mutable: false,
                            },
                        },
                        Op {
                            result: Some(a_wrap),
                            origin: OriginId(0),
                            kind: OpKind::Aggregate {
                                ty: t_wrap_ref_args,
                                variant: 0,
                                active_field: None,
                                fields: vec![a_ref_args],
                            },
                        },
                    ],
                    term: RTerm::Goto(BlockTarget::new(RBlockId(1), vec![a_wrap])),
                },
                RBlock {
                    params: vec![a_bparam],
                    plain_ops: vec![
                        Op {
                            result: Some(a_fld),
                            origin: OriginId(0),
                            kind: OpKind::Field {
                                base: a_bparam,
                                variant: None,
                                field: 0,
                            },
                        },
                        Op {
                            result: Some(a_deref),
                            origin: OriginId(0),
                            kind: OpKind::Deref(a_fld),
                        },
                        Op {
                            result: Some(a_copy),
                            origin: OriginId(0),
                            kind: OpKind::Copy(a_deref),
                        },
                        Op {
                            result: Some(a_res),
                            origin: OriginId(0),
                            kind: OpKind::Call {
                                callee: RCallee::Direct {
                                    item: item_format_inner,
                                    link_name: sym_format_inner,
                                },
                                args: vec![a_copy],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                        },
                    ],
                    term: RTerm::Return(Some(a_res)),
                },
            ]),
        };

        // Build Function B: MIR-inlined `write!(out, "{byte:02x}")` with `RawView(Root::Cell)` -> `SpecWriteFmt::spec_write_fmt`.
        let mut vals_b = Vec::new();
        let mut add_b = |ty: TypeId| {
            let id = ValueId(vals_b.len() as u32);
            vals_b.push(ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            id
        };
        let b_out = add_b(t_mut_ref_string);
        let b_raw_cell = add_b(t_raw_ref_u8);
        let b_erased = add_b(t_raw_unit);
        let b_fn = add_b(t_fn_hex);
        let b_ph = add_b(t_arg_enum);
        let b_arg = add_b(t_arg);
        let b_arr = add_b(t_arg_arr);
        let b_arr_ptr = add_b(t_raw_arg);
        let b_tmpl = add_b(t_raw_u8);
        let b_args = add_b(t_arguments);
        let b_res = add_b(t_fmt_result);
        let mut tmpl_hex = vec![0xc3u8];
        tmpl_hex.extend_from_slice(
            &(DEFAULT_FILL | ALIGN_UNKNOWN | SIGN_AWARE_ZERO_PAD_FLAG | WIDTH_FLAG).to_le_bytes(),
        );
        tmpl_hex.extend_from_slice(&2u16.to_le_bytes());
        tmpl_hex.push(0);

        let func_b = Func {
            item: mk_item(201),
            sig: Signature {
                arguments: vec![t_mut_ref_string],
                result: t_fmt_result,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            cells: IndexVec::from(vec![CellDef {
                ty: t_ref_u8,
                origin: OriginId(0),
                boxed: false,
            }]),
            values: IndexVec::from(vals_b),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![b_out],
                plain_ops: vec![
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::CellAlloc(CellId(0)),
                    },
                    Op {
                        result: Some(b_raw_cell),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Cell(CellId(0)),
                            path: vec![],
                            mutable: false,
                        },
                    },
                    Op {
                        result: Some(b_erased),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: b_raw_cell,
                            from: t_raw_ref_u8,
                            to: t_raw_unit,
                        },
                    },
                    Op {
                        result: Some(b_fn),
                        origin: OriginId(0),
                        kind: OpKind::Const(ConstTree::Unit),
                    },
                    Op {
                        result: Some(b_ph),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: t_arg_enum,
                            variant: 0,
                            active_field: None,
                            fields: vec![b_erased, b_fn],
                        },
                    },
                    Op {
                        result: Some(b_arg),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: t_arg,
                            variant: 0,
                            active_field: None,
                            fields: vec![b_ph],
                        },
                    },
                    Op {
                        result: Some(b_arr),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: t_arg_arr,
                            variant: 0,
                            active_field: None,
                            fields: vec![b_arg],
                        },
                    },
                    Op {
                        result: Some(b_arr_ptr),
                        origin: OriginId(0),
                        kind: OpKind::RawView {
                            root: Root::Value(b_arr),
                            path: vec![],
                            mutable: false,
                        },
                    },
                    Op {
                        result: Some(b_tmpl),
                        origin: OriginId(0),
                        kind: OpKind::Const(ConstTree::Aggregate(
                            tmpl_hex
                                .into_iter()
                                .map(|b| ConstTree::Scalar {
                                    bits: u128::from(b),
                                    bytes: 1,
                                })
                                .collect(),
                        )),
                    },
                    Op {
                        result: Some(b_args),
                        origin: OriginId(0),
                        kind: OpKind::Aggregate {
                            ty: t_arguments,
                            variant: 0,
                            active_field: None,
                            fields: vec![b_tmpl, b_arr_ptr],
                        },
                    },
                    Op {
                        result: Some(b_res),
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_spec_write_fmt,
                                link_name: sym_spec_write_fmt,
                            },
                            args: vec![b_out, b_args],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    },
                ],
                term: RTerm::Return(Some(b_res)),
            }]),
        };

        let mut table = BTreeMap::new();
        let name_a = JsName::new("fn_format_inner".to_owned());
        let name_b = JsName::new("fn_write_hex".to_owned());
        table.insert(
            name_a.clone(),
            mk_link_item(
                "fn_format_inner",
                "fn_format_inner",
                mk_item(200),
                interns.clone(),
            ),
        );
        table.insert(
            name_b.clone(),
            mk_link_item(
                "fn_write_hex",
                "fn_write_hex",
                mk_item(201),
                interns.clone(),
            ),
        );
        table.insert(
            JsName::new("core$fmt$num$imp$i32_display$h0123456789abcdef".to_owned()),
            mk_link_item(
                "core$fmt$num$imp$i32_display$h0123456789abcdef",
                "fmt::num::imp::<impl fmt::Display for i32>::fmt",
                item_fmt_i32,
                Interns::new(),
            ),
        );
        table.insert(
            JsName::new("core$fmt$lowerhex_ref$h0123456789abcdef".to_owned()),
            mk_link_item(
                "core$fmt$lowerhex_ref$h0123456789abcdef",
                "<&T as std::fmt::LowerHex>::fmt",
                item_fmt_hex_ref,
                Interns::new(),
            ),
        );
        table.insert(
            JsName::new("alloc$fmt$format$format_inner$h0123456789abcdef".to_owned()),
            mk_link_item(
                "alloc$fmt$format$format_inner$h0123456789abcdef",
                "fmt::format::format_inner",
                item_format_inner,
                Interns::new(),
            ),
        );
        table.insert(
            JsName::new("core$fmt$Write$write_fmt$SpecWriteFmt$h0123456789abcdef".to_owned()),
            mk_link_item(
                "core$fmt$Write$write_fmt$SpecWriteFmt$h0123456789abcdef",
                "<&mut W as std::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt",
                item_spec_write_fmt,
                Interns::new(),
            ),
        );

        let mut items = ItemIndex::new();
        for (id, sym, arity, is_core) in [
            (
                item_fmt_i32,
                "core$fmt$num$imp$i32_display$h0123456789abcdef",
                2,
                true,
            ),
            (
                item_fmt_hex_ref,
                "core$fmt$lowerhex_ref$h0123456789abcdef",
                2,
                true,
            ),
            (
                item_format_inner,
                "alloc$fmt$format$format_inner$h0123456789abcdef",
                1,
                false,
            ),
            (
                item_spec_write_fmt,
                "core$fmt$Write$write_fmt$SpecWriteFmt$h0123456789abcdef",
                2,
                true,
            ),
        ] {
            items.insert(
                id,
                ItemEntry {
                    name: sym.to_owned(),
                    params: Some(arity),
                    result: None,
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core,
                    is_zst_closure_receiver: false,
                    standard: None,
                },
            );
        }

        let mut funcs = BTreeMap::new();
        let sites_a = super::analyze_universal(&func_a, &interns, &table, &items);
        let sites_b = super::analyze_universal(&func_b, &interns, &table, &items);
        assert_eq!(
            sites_a.len(),
            1,
            "func_a analyze_universal sites: {sites_a:?}"
        );
        assert_eq!(
            sites_b.len(),
            1,
            "func_b analyze_universal sites: {sites_b:?}"
        );
        let func_a = func_a
            .into_verified::<crate::jir::repr::PreAbi>(&interns.types)
            .expect("func_a pre-commit verify");
        let func_b = func_b
            .into_verified::<crate::jir::repr::PreAbi>(&interns.types)
            .expect("func_b pre-commit verify");
        funcs.insert(name_a.clone(), Ok(func_a));
        funcs.insert(name_b.clone(), Ok(func_b));
        let live: BTreeSet<JsName> = [name_a.clone(), name_b.clone()].into_iter().collect();
        let touched = commit_universal_native_string_sites(
            &table,
            &mut funcs,
            &live,
            &BTreeSet::new(),
            &items,
        );

        assert!(
            touched.contains(&name_a),
            "MIR-inlined format_inner site must commit"
        );
        assert!(
            touched.contains(&name_b),
            "MIR-inlined SpecWriteFmt site must commit"
        );
        let fa = funcs[&name_a].as_ref().expect("fn_format_inner ok");
        assert!(
            fa.blocks[RBlockId(1)].params.is_empty(),
            "dead block param must be swept"
        );
        assert!(
            fa.blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .any(|op| matches!(
                    op.kind,
                    OpKind::Call {
                        semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
                        ..
                    }
                )),
            "format_inner must be tagged FormatArgsToString"
        );
        let fb = funcs[&name_b].as_ref().expect("fn_write_hex ok");
        assert!(
            fb.blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .any(|op| matches!(
                    op.kind,
                    OpKind::Call {
                        semantic: CallSemantic::Standard(StandardOperation::StringFmtWriteFmt),
                        ..
                    }
                )),
            "SpecWriteFmt must be tagged StringFmtWriteFmt"
        );
    }

    #[test]
    fn decode_template_accepts_elided_zero_precision_and_zero_width() {
        let mut bytes = vec![0xc1];
        bytes.extend_from_slice(&(super::DEFAULT_FLAGS | super::PRECISION_FLAG).to_le_bytes());
        bytes.push(0xc1);
        bytes.extend_from_slice(
            &(super::DEFAULT_FLAGS | super::WIDTH_FLAG | super::PRECISION_FLAG).to_le_bytes(),
        );
        bytes.push(0);

        let (pieces, specs) = super::decode_template(&bytes).expect("elided zero width/precision");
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
            IntFacts, IntWidth, JsFacts, LayoutFacts, RepresentationCandidate, TypeDescriptor,
            TypeId, TypeKind,
        };

        let mk_td = |id: TypeId, kind: TypeKind, size: u64| {
            let is_indirect = matches!(kind, TypeKind::Adt { .. } | TypeKind::Array { .. });
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(
                    size,
                    std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap(),
                ),
                js: JsFacts {
                    int,
                    is_indirect,
                    needs_clone: is_indirect,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };
        let mk_struct = |hash: u64, name| TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            args: vec![],
            kind: mires_object::jir::types::AdtKind::Struct {
                name,
                fields: vec![],
            },
            meta: mires_object::jir::types::AdtMeta::default(),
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
        string_td.adt_meta_mut().unwrap().candidate = RepresentationCandidate::String;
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
            Carrier, CellDef, CellId, Func, Op, OpKind, RBlock, RCallee, RTerm, Root, ValueDef,
            ValueId,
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
                                .map(|bits| ConstTree::Scalar { bits, bytes: 1 })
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
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(sym),
                    Some(item_id),
                ),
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

    struct DynWriteFixture {
        interns: crate::jir::interns::Interns,
        table: std::collections::BTreeMap<mires_object::item::JsName, crate::item::LinkItem>,
        items: crate::lower::js::host::ItemIndex,
        trait_def: crate::jir::semantic::DefinitionId,
        t_u8: crate::jir::types::TypeId,
        t_ref_str: crate::jir::types::TypeId,
        t_raw_u8: crate::jir::types::TypeId,
        t_raw_arg: crate::jir::types::TypeId,
        t_arg: crate::jir::types::TypeId,
        t_arg_arr0: crate::jir::types::TypeId,
        t_ref_arg_arr0: crate::jir::types::TypeId,
        t_arg_arr1: crate::jir::types::TypeId,
        t_ref_arg_arr1: crate::jir::types::TypeId,
        t_arguments: crate::jir::types::TypeId,
        t_dyn_write: crate::jir::types::TypeId,
        t_mut_dyn_write: crate::jir::types::TypeId,
        t_custom: crate::jir::types::TypeId,
        t_mut_custom: crate::jir::types::TypeId,
        t_fmt_result: crate::jir::types::TypeId,
        sym_from_str: crate::jir::interns::StrId,
        sym_args_new: crate::jir::interns::StrId,
        sym_core_write: crate::jir::interns::StrId,
        item_from_str: crate::jir::semantic::ItemId,
        item_args_new: crate::jir::semantic::ItemId,
        item_core_write: crate::jir::semantic::ItemId,
    }

    #[expect(
        clippy::too_many_lines,
        reason = "self-contained CHA fixture builder for dyn fmt::Write unit tests"
    )]
    fn build_dyn_write_fixture() -> DynWriteFixture {
        use crate::item::{ItemKind, JsName, LinkItem, LinkJir, Linkage};
        use crate::jir::interns::Interns;
        use crate::jir::origin::OriginTable;
        use crate::jir::semantic::{
            AbiSignature, Body, BodySemantic, DefinitionId, DirectItemRef, FnBody, InlineHint,
            ItemId, Signature, StandardOperation, VtableBody, VtableMethod,
        };
        use crate::jir::summary::{
            ItemSummary, ThinFlags, ThinSummary, ThinVtableFact, THIN_SUMMARY_FORMAT,
        };
        use crate::jir::types::{
            AdtKind, AdtMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth,
            JsFacts, LayoutFacts, RepresentationCandidate, TypeDescriptor, TypeId, TypeKind,
            VariantDescriptor, WireEnumRepr,
        };
        use crate::lower::js::host::{ItemEntry, ItemIndex};
        use mires_object::index_vec::IndexVec;
        use std::collections::{BTreeMap, BTreeSet};
        use std::num::NonZeroU64;
        use std::sync::Arc;

        let mut interns = Interns::new();
        let s_template = interns.intern_str("template");
        let s_args = interns.intern_str("args");
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_f0 = interns.intern_str("0");
        let s_args_struct = interns.intern_str("Arguments");
        let s_arg_struct = interns.intern_str("Argument");
        let s_string = interns.intern_str("String");
        let s_custom = interns.intern_str("CustomWriter");
        let sym_str_write_str = interns.intern_str("alloc$string$String$write_str$h1");
        let sym_str_write_char = interns.intern_str("core$fmt$Write$write_char$h1");
        let sym_default_write_fmt = interns.intern_str("core$fmt$Write$write_fmt$h1");
        let sym_ref_write_str = interns.intern_str("core$fmt$mut_ref_write_str$h1");
        let sym_ref_write_fmt = interns.intern_str("core$fmt$mut_ref_write_fmt$h1");
        let sym_from_str = interns.intern_str("core$fmt$Arguments$from_str$h1");
        let sym_args_new = interns.intern_str("core$fmt$Arguments$new$h1");
        let sym_core_write = interns.intern_str("core$fmt$write$h1");

        let core_crate = 7u64;
        let user_crate = 99u64;
        let trait_def = DefinitionId {
            crate_id: core_crate,
            local_hash: 777,
        };
        let mk_id = |crate_id: u64, local_hash: u64| ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash,
            },
            instantiation: 0,
        };
        let mk_td = |id: TypeId, kind: TypeKind, size: u64| {
            let is_indirect = matches!(kind, TypeKind::Adt { .. } | TypeKind::Array { .. });
            let int = match &kind {
                TypeKind::Integer { signed, width } => Some(IntFacts {
                    signed: *signed,
                    width: *width,
                }),
                _ => None,
            };
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap()),
                js: JsFacts {
                    int,
                    is_indirect,
                    needs_clone: is_indirect,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };

        let t_unit = TypeId(0);
        let t_u8 = TypeId(1);
        let t_str = TypeId(2);
        let t_ref_str = TypeId(3);
        let t_raw_u8 = TypeId(4);
        let t_arg = TypeId(5);
        let t_raw_arg = TypeId(6);
        let t_arg_arr0 = TypeId(7);
        let t_ref_arg_arr0 = TypeId(8);
        let t_arguments = TypeId(9);
        let t_string = TypeId(10);
        let t_dyn_write = TypeId(11);
        let t_mut_dyn_write = TypeId(12);
        let t_fmt_error = TypeId(13);
        let t_fmt_result = TypeId(14);
        let t_custom = TypeId(15);
        let t_mut_custom = TypeId(16);
        let t_arg_arr1 = TypeId(17);
        let t_ref_arg_arr1 = TypeId(18);

        interns
            .types
            .insert(mk_td(t_unit, TypeKind::Tuple(vec![]), 0));
        interns.types.insert(mk_td(
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        ));
        interns.types.insert(TypeDescriptor {
            id: t_str,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_str,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.types.insert(mk_td(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            8,
        ));
        interns.types.insert(mk_td(
            t_raw_u8,
            TypeKind::RawPointer {
                pointee: t_u8,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_arg,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 10,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_arg_struct,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            8,
        ));
        interns.types.insert(mk_td(
            t_raw_arg,
            TypeKind::RawPointer {
                pointee: t_arg,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_arg_arr0,
            TypeKind::Array {
                element: t_arg,
                length: 0,
            },
            0,
        ));
        interns.types.insert(mk_td(
            t_ref_arg_arr0,
            TypeKind::Reference {
                pointee: t_arg_arr0,
                mutable: false,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_arguments,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 11,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_args_struct,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_template),
                            ty: t_raw_u8,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_args),
                            ty: t_raw_arg,
                            offset: 4,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            8,
        ));
        let mut string_td = mk_td(
            t_string,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 12,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_string,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            12,
        );
        string_td.adt_meta_mut().unwrap().candidate = RepresentationCandidate::String;
        interns.types.insert(string_td);
        interns.types.insert(TypeDescriptor {
            id: t_dyn_write,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(trait_def),
                auto: Vec::new(),
            },
            layout: LayoutFacts::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: t_dyn_write,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.types.insert(mk_td(
            t_mut_dyn_write,
            TypeKind::Reference {
                pointee: t_dyn_write,
                mutable: true,
            },
            8,
        ));
        interns.types.insert(mk_td(
            t_fmt_error,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 13,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_err,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            0,
        ));
        let mut res_td = mk_td(
            t_fmt_result,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 14,
                },
                args: vec![t_unit, t_fmt_error],
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: s_ok,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_unit,
                                offset: 0,
                            }],
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_err,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_fmt_error,
                                offset: 0,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: Some(0),
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            1,
        );
        res_td.js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(res_td);
        interns.types.insert(mk_td(
            t_custom,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 20,
                },
                args: vec![],
                kind: AdtKind::Struct {
                    name: s_custom,
                    fields: vec![],
                },
                meta: AdtMeta::default(),
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_mut_custom,
            TypeKind::Reference {
                pointee: t_custom,
                mutable: true,
            },
            4,
        ));
        interns.types.insert(mk_td(
            t_arg_arr1,
            TypeKind::Array {
                element: t_arg,
                length: 1,
            },
            8,
        ));
        interns.types.insert(mk_td(
            t_ref_arg_arr1,
            TypeKind::Reference {
                pointee: t_arg_arr1,
                mutable: false,
            },
            4,
        ));

        let item_str_write_str = mk_id(core_crate, 100);
        let item_str_write_char = mk_id(core_crate, 101);
        let item_default_write_fmt = mk_id(core_crate, 102);
        let item_ref_write_str = mk_id(core_crate, 103);
        let item_ref_write_fmt = mk_id(core_crate, 104);
        let item_custom_write_str = mk_id(user_crate, 105);
        let item_from_str = mk_id(core_crate, 106);
        let item_args_new = mk_id(core_crate, 107);
        let item_core_write = mk_id(core_crate, 108);

        let shared_interns = Arc::new(interns.clone());
        let mk_fn_item = |sym: &str, debug_path: &str, crate_name: &str, item_id: ItemId| {
            let body = Body::Function(FnBody {
                item: item_id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![],
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
            });
            LinkItem {
                name: JsName::new(sym.to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: debug_path.to_owned(),
                crate_name: crate_name.to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(JsName::from(sym), Some(item_id)),
                    body,
                    OriginTable::empty(crate::jir::interns::StrId(0)),
                    Arc::clone(&shared_interns),
                ),
            }
        };

        let mut table = BTreeMap::new();
        for (sym, path, krate, id) in [
            (
                "alloc$string$String$write_str$h1",
                "<alloc::string::String as core::fmt::Write>::write_str",
                "alloc",
                item_str_write_str,
            ),
            (
                "core$fmt$Write$write_char$h1",
                "core::fmt::Write::write_char",
                "core",
                item_str_write_char,
            ),
            (
                "core$fmt$Write$write_fmt$h1",
                "core::fmt::Write::write_fmt",
                "core",
                item_default_write_fmt,
            ),
            (
                "core$fmt$mut_ref_write_str$h1",
                "<&mut W as core::fmt::Write>::write_str",
                "core",
                item_ref_write_str,
            ),
            (
                "core$fmt$mut_ref_write_fmt$h1",
                "<&mut W as core::fmt::Write>::write_fmt",
                "core",
                item_ref_write_fmt,
            ),
            (
                "user$CustomWriter$write_str$h1",
                "<user::CustomWriter as core::fmt::Write>::write_str",
                "user",
                item_custom_write_str,
            ),
            (
                "core$fmt$Arguments$from_str$h1",
                "core::fmt::Arguments::from_str",
                "core",
                item_from_str,
            ),
            (
                "core$fmt$Arguments$new$h1",
                "core::fmt::Arguments::new",
                "core",
                item_args_new,
            ),
            (
                "core$fmt$write$h1",
                "core::fmt::write",
                "core",
                item_core_write,
            ),
        ] {
            table.insert(
                JsName::new(sym.to_owned()),
                mk_fn_item(sym, path, krate, id),
            );
        }

        // Vtable 1: `String as core::fmt::Write` (decoded Body::Vtable).
        let vt_string_id = mk_id(user_crate, 200);
        table.insert(
            JsName::new("vt_string".to_owned()),
            LinkItem {
                name: JsName::new("vt_string".to_owned()),
                kind: ItemKind::Vtable,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "vtable<String as fmt::Write>".to_owned(),
                crate_name: "user".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(JsName::from("vt_string"), Some(vt_string_id))
                        .with_kind(ItemKind::Vtable),
                    Body::Vtable(VtableBody {
                        item: vt_string_id,
                        concrete: t_string,
                        trait_ref: Some(trait_def),
                        drop_in_place: None,
                        size: 12,
                        align: NonZeroU64::new(4).unwrap(),
                        methods: vec![
                            VtableMethod::Method(DirectItemRef {
                                item: item_str_write_str,
                                link_name: sym_str_write_str,
                            }),
                            VtableMethod::Method(DirectItemRef {
                                item: item_str_write_char,
                                link_name: sym_str_write_char,
                            }),
                            VtableMethod::Method(DirectItemRef {
                                item: item_default_write_fmt,
                                link_name: sym_default_write_fmt,
                            }),
                        ],
                    }),
                    OriginTable::empty(crate::jir::interns::StrId(0)),
                    Arc::clone(&shared_interns),
                ),
            },
        );

        // Vtable 2: `&mut dyn fmt::Write as core::fmt::Write` (coinductively safe delegator).
        let vt_mut_dyn_id = mk_id(core_crate, 201);
        table.insert(
            JsName::new("vt_mut_dyn".to_owned()),
            LinkItem {
                name: JsName::new("vt_mut_dyn".to_owned()),
                kind: ItemKind::Vtable,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "vtable<&mut dyn fmt::Write as fmt::Write>".to_owned(),
                crate_name: "core".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(
                        JsName::from("vt_mut_dyn"),
                        Some(vt_mut_dyn_id),
                    )
                    .with_kind(ItemKind::Vtable),
                    Body::Vtable(VtableBody {
                        item: vt_mut_dyn_id,
                        concrete: t_mut_dyn_write,
                        trait_ref: Some(trait_def),
                        drop_in_place: None,
                        size: 8,
                        align: NonZeroU64::new(4).unwrap(),
                        methods: vec![
                            VtableMethod::Method(DirectItemRef {
                                item: item_ref_write_str,
                                link_name: sym_ref_write_str,
                            }),
                            VtableMethod::Method(DirectItemRef {
                                item: item_str_write_char,
                                link_name: sym_str_write_char,
                            }),
                            VtableMethod::Method(DirectItemRef {
                                item: item_ref_write_fmt,
                                link_name: sym_ref_write_fmt,
                            }),
                        ],
                    }),
                    OriginTable::empty(crate::jir::interns::StrId(0)),
                    Arc::clone(&shared_interns),
                ),
            },
        );

        // Vtable 3: `CustomWriter as core::fmt::Write` using ThinVtableFact (summary-only, default write_fmt).
        let vt_custom_id = mk_id(user_crate, 202);
        let thin_vt = ThinSummary {
            format: THIN_SUMMARY_FORMAT,
            flags: ThinFlags::HAS_BOX_OR_UNSIZE,
            inline_hint: InlineHint::None,
            block_count: 0,
            op_count: 0,
            est_bytes: 32,
            param_count: 0,
            call_edges: Vec::new(),
            dyn_disqualified_traits: Vec::new(),
            vtable_fact: Some(ThinVtableFact {
                concrete: t_custom,
                trait_ref: Some(trait_def),
                methods: vec![
                    Some(JsName::new("user$CustomWriter$write_str$h1".to_owned())),
                    Some(JsName::new("core$fmt$Write$write_char$h1".to_owned())),
                    Some(JsName::new("core$fmt$Write$write_fmt$h1".to_owned())),
                ],
            }),
            enum_escape_types: Vec::new(),
            drop_glue_ty: None,
        };
        table.insert(
            JsName::new("vt_custom_thin".to_owned()),
            LinkItem {
                name: JsName::new("vt_custom_thin".to_owned()),
                kind: ItemKind::Vtable,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "vtable<CustomWriter as fmt::Write>".to_owned(),
                crate_name: "user".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_summary(
                    ItemSummary::synthetic_available(
                        JsName::from("vt_custom_thin"),
                        Some(vt_custom_id),
                    )
                    .with_kind(ItemKind::Vtable)
                    .with_thin(Some(thin_vt)),
                ),
            },
        );

        let mut items = ItemIndex::new();
        for (id, sym, is_core, std_op) in [
            (
                item_str_write_str,
                "alloc$string$String$write_str$h1",
                false,
                Some(StandardOperation::StringFmtWriteStr),
            ),
            (
                item_default_write_fmt,
                "core$fmt$Write$write_fmt$h1",
                true,
                None,
            ),
            (
                item_ref_write_fmt,
                "core$fmt$mut_ref_write_fmt$h1",
                true,
                None,
            ),
            (item_from_str, "core$fmt$Arguments$from_str$h1", true, None),
            (
                item_args_new,
                "core$fmt$Arguments$new$h1",
                true,
                Some(StandardOperation::FormatArgsNew),
            ),
            (item_core_write, "core$fmt$write$h1", true, None),
        ] {
            items.insert(
                id,
                ItemEntry {
                    name: sym.to_owned(),
                    params: Some(2),
                    result: None,
                    arguments: Vec::new(),
                    caller_location: false,
                    caller_location_def: None,
                    is_core,
                    is_zst_closure_receiver: false,
                    standard: std_op,
                },
            );
        }

        DynWriteFixture {
            interns,
            table,
            items,
            trait_def,
            t_u8,
            t_ref_str,
            t_raw_u8,
            t_raw_arg,
            t_arg,
            t_arg_arr0,
            t_ref_arg_arr0,
            t_arg_arr1,
            t_ref_arg_arr1,
            t_arguments,
            t_dyn_write,
            t_mut_dyn_write,
            t_custom,
            t_mut_custom,
            t_fmt_result,
            sym_from_str,
            sym_args_new,
            sym_core_write,
            item_from_str,
            item_args_new,
            item_core_write,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "matrix test covering all zero-placeholder dyn fmt::Write rewrite and lowering forms"
    )]
    fn dyn_fmt_write_literal_bypass_rewrites_and_lowers_all_zero_placeholder_forms() {
        use super::commit_universal_native_string_sites;
        use crate::analysis::byte_views::ByteViewPlan;
        use crate::analysis::heap::HeapPlan;
        use crate::item::{BodyRef, ItemKind, JsName, LinkItem, LinkJir, Linkage};
        use crate::jir::origin::{CallerLocation, OriginId, OriginTable};
        use crate::jir::repr::{
            Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, Root, ValueDef, ValueId,
        };
        use crate::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody,
            ItemId, Signature,
        };
        use crate::jir::summary::ItemSummary;
        use crate::lower::{lower_func, LowerInput, LoweringPhase, NestedClone, StrWireRepr};
        use crate::opts::Opts;
        use mires_object::index_vec::IndexVec;
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;

        let mut fx = build_dyn_write_fixture();
        let fn_item = ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 500,
            },
            instantiation: 0,
        };
        let fn_name = JsName::new("emit_yaml_delims".to_owned());
        let o = OriginId(0);
        let op = |result: Option<ValueId>, kind: OpKind| Op {
            result,
            origin: o,
            kind,
        };
        let mut values = IndexVec::new();
        let mut push_val = |ty| {
            values.push(ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: o,
            })
        };
        let v_w = push_val(fx.t_mut_dyn_write);
        let v_s = push_val(fx.t_ref_str);
        // Form A: Arguments::from_str(s) -> Virtual(slot 5)
        let v_args_a = push_val(fx.t_arguments);
        let v_res_a = push_val(fx.t_fmt_result);
        // Form B1: const-folded 1-byte `Arguments::from_str(" ")` -> Virtual(slot 5)
        let v_args_b1 = push_val(fx.t_arguments);
        let v_res_b1 = push_val(fx.t_fmt_result);
        // Form B2: const-folded multi-byte ConstSlot `Arguments::from_str(": ")` -> Virtual(slot 5)
        let v_args_b2 = push_val(fx.t_arguments);
        let v_res_b2 = push_val(fx.t_fmt_result);
        // Form C: MIR-inlined Arguments aggregate (`\n`, odd len 1) -> Direct(core::fmt::write)
        let v_tpl_c = push_val(fx.t_raw_u8);
        let v_len_c = push_val(fx.t_raw_arg);
        let v_args_c = push_val(fx.t_arguments);
        let v_res_c = push_val(fx.t_fmt_result);
        // Form D: 0-placeholder `Arguments::new(b"\x01:\0", &[])` -> Virtual(slot 5)
        let v_tpl_d = push_val(fx.t_raw_u8);
        let v_arr0 = push_val(fx.t_arg_arr0);
        let v_ref_arr0 = push_val(fx.t_ref_arg_arr0);
        let v_args_d = push_val(fx.t_arguments);
        let v_res_d = push_val(fx.t_fmt_result);

        let func = Func {
            item: fn_item,
            sig: Signature {
                arguments: vec![fx.t_mut_dyn_write, fx.t_ref_str],
                result: fx.t_fmt_result,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
            values,
            cells: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![v_w, v_s],
                plain_ops: vec![
                    op(
                        Some(v_args_a),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: fx.item_from_str,
                                link_name: fx.sym_from_str,
                            },
                            args: vec![v_s],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    op(
                        Some(v_res_a),
                        OpKind::Call {
                            callee: RCallee::Virtual {
                                slot: 5,
                                receiver: fx.t_dyn_write,
                            },
                            args: vec![v_w, v_args_a],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    op(
                        Some(v_args_b1),
                        OpKind::Const(ConstTree::Aggregate(vec![
                            ConstTree::Reference(Box::new(ConstTree::Scalar {
                                bits: u128::from(b' '),
                                bytes: 1,
                            })),
                            ConstTree::Address((1 << 1) | 1),
                        ])),
                    ),
                    op(
                        Some(v_res_b1),
                        OpKind::Call {
                            callee: RCallee::Virtual {
                                slot: 5,
                                receiver: fx.t_dyn_write,
                            },
                            args: vec![v_w, v_args_b1],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    op(
                        Some(v_args_b2),
                        OpKind::Const(ConstTree::Aggregate(vec![
                            ConstTree::ConstSlot {
                                index: 0,
                                elements: vec![
                                    ConstTree::Scalar {
                                        bits: u128::from(b':'),
                                        bytes: 1,
                                    },
                                    ConstTree::Scalar {
                                        bits: u128::from(b' '),
                                        bytes: 1,
                                    },
                                ],
                            },
                            ConstTree::Address((2 << 1) | 1),
                        ])),
                    ),
                    op(
                        Some(v_res_b2),
                        OpKind::Call {
                            callee: RCallee::Virtual {
                                slot: 5,
                                receiver: fx.t_dyn_write,
                            },
                            args: vec![v_w, v_args_b2],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    op(
                        Some(v_tpl_c),
                        OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Scalar {
                            bits: u128::from(b'\n'),
                            bytes: 1,
                        }))),
                    ),
                    op(
                        Some(v_len_c),
                        OpKind::Const(ConstTree::Address((1 << 1) | 1)),
                    ),
                    op(
                        Some(v_args_c),
                        OpKind::Aggregate {
                            ty: fx.t_arguments,
                            variant: 0,
                            active_field: None,
                            fields: vec![v_tpl_c, v_len_c],
                        },
                    ),
                    op(
                        Some(v_res_c),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: fx.item_core_write,
                                link_name: fx.sym_core_write,
                            },
                            args: vec![v_w, v_args_c],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    op(
                        Some(v_tpl_d),
                        OpKind::Const(ConstTree::Aggregate(vec![
                            ConstTree::Scalar { bits: 1, bytes: 1 },
                            ConstTree::Scalar {
                                bits: u128::from(b':'),
                                bytes: 1,
                            },
                            ConstTree::Scalar { bits: 0, bytes: 1 },
                        ])),
                    ),
                    op(
                        Some(v_arr0),
                        OpKind::Aggregate {
                            ty: fx.t_arg_arr0,
                            variant: 0,
                            active_field: None,
                            fields: vec![],
                        },
                    ),
                    op(
                        Some(v_ref_arr0),
                        OpKind::BorrowView {
                            root: Root::Value(v_arr0),
                            path: vec![],
                            mutable: false,
                        },
                    ),
                    op(
                        Some(v_args_d),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: fx.item_args_new,
                                link_name: fx.sym_args_new,
                            },
                            args: vec![v_tpl_d, v_ref_arr0],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    op(
                        Some(v_res_d),
                        OpKind::Call {
                            callee: RCallee::Virtual {
                                slot: 5,
                                receiver: fx.t_dyn_write,
                            },
                            args: vec![v_w, v_args_d],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                ],
                term: RTerm::Return(Some(v_res_d)),
            }]),
        }
        .into_verified::<crate::jir::repr::PreAbi>(&fx.interns.types)
        .expect("verify dyn write func");

        let fn_body = Body::Function(FnBody {
            item: fn_item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![fx.t_mut_dyn_write, fx.t_ref_str],
                result: fx.t_fmt_result,
                abi: AbiSignature::default(),
            },
        });
        fx.table.insert(
            fn_name.clone(),
            LinkItem {
                name: fn_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "user::emit_yaml_delims".to_owned(),
                crate_name: "user".to_owned(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(fn_name.clone(), Some(fn_item)),
                    fn_body,
                    OriginTable::empty(crate::jir::interns::StrId(0)),
                    Arc::new(fx.interns.clone()),
                ),
            },
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(fn_name.clone(), Ok(func));
        let live: BTreeSet<JsName> = [fn_name.clone()].into_iter().collect();
        let touched = commit_universal_native_string_sites(
            &fx.table,
            &mut funcs,
            &live,
            &BTreeSet::new(),
            &fx.items,
        );
        assert!(touched.contains(&fn_name));

        let rewritten = funcs[&fn_name].as_ref().expect("verified after rewrite");
        let v_slot3_count = rewritten
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .filter(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        callee: RCallee::Virtual { slot: 3, .. },
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            v_slot3_count, 5,
            "all 5 literal write_fmt/core::fmt::write calls must dispatch directly to write_str slot 3"
        );
        assert!(
            !rewritten.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        callee: RCallee::Virtual { slot: 5, .. } | RCallee::Direct { .. },
                        ..
                    }
                )
            }),
            "no slot-5 write_fmt, core::fmt::write, Arguments::from_str, or Arguments::new calls may remain"
        );

        // Lower to JS and verify direct `w.$m[3](w.$p, ...)` calls with literal strings.
        let heap = HeapPlan {
            native_string_enabled: true,
            ..HeapPlan::default()
        };
        let opts = Opts::default();
        let li = &fx.table[&fn_name];
        let li_interns = li.jir.interns().unwrap();
        let input = LowerInput {
            name: &fn_name,
            summary: li.jir.summary().unwrap(),
            body: BodyRef::Decoded(li.jir.body().unwrap()),
            origins: None,
            interns: li_interns,
            table: &li_interns.types,
            opts: &opts,
            items: &fx.items,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
            phase: LoweringPhase::BuildOnly,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            byte_views: ByteViewPlan::default(),
            heap: Some(&heap),
            nested_clone: NestedClone::default(),
            str_repr: StrWireRepr::Bytes,
            track_panic_unwind: false,
        };
        let lowered = lower_func(&input, rewritten).expect("lower rewritten dyn write_fmt");
        let js = crate::jsast::stmt_to_string(&lowered.decl);
        assert!(
            js.contains(".$m[3]("),
            "expected direct write_str slot 3 call:\n{js}"
        );
        assert!(
            !js.contains(".$m[5]"),
            "must not call write_fmt slot 5:\n{js}"
        );
        assert!(js.contains("\" \""), "expected literal space:\n{js}");
        assert!(js.contains("\": \""), "expected literal colon-space:\n{js}");
        assert!(js.contains("\"\\n\""), "expected literal newline:\n{js}");
        assert!(js.contains("\":\""), "expected literal colon:\n{js}");
        assert!(
            !js.contains("core$fmt$write"),
            "must bypass core::fmt::write:\n{js}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "matrix test verifying fail-closed behavior on overrides, incomplete CHA, and placeholders"
    )]
    fn dyn_fmt_write_literal_bypass_fails_closed_on_overrides_incomplete_cha_and_placeholders() {
        use super::{analyze_fmt_write_cha, commit_universal_native_string_sites};
        use crate::item::{ItemKind, JsName, LinkItem, LinkJir, Linkage};
        use crate::jir::origin::{CallerLocation, OriginId, OriginTable};
        use crate::jir::repr::{
            Carrier, Func, Op, OpKind, RBlock, RCallee, RTerm, Root, ValueDef, ValueId,
        };
        use crate::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, DirectItemRef,
            FnBody, ItemId, Signature, VtableBody, VtableMethod,
        };
        use crate::jir::summary::ItemSummary;
        use mires_object::index_vec::IndexVec;
        use std::collections::{BTreeMap, BTreeSet};
        use std::num::NonZeroU64;
        use std::sync::Arc;

        let empty_funcs: BTreeMap<
            JsName,
            Result<
                crate::jir::repr::VerifiedFunc<crate::jir::repr::PreAbi>,
                crate::jir::decline::Decline,
            >,
        > = BTreeMap::new();

        // 1. Baseline fixture passes CHA with (write_str = 3, write_fmt = 5).
        let base_fx = build_dyn_write_fixture();
        let cha = analyze_fmt_write_cha(&base_fx.table, &empty_funcs, &base_fx.items)
            .expect("baseline CHA must succeed");
        assert_eq!((cha.write_str_slot, cha.write_fmt_slot), (3, 5));

        // 2. Fail closed if ANY live `fmt::Write` vtable overrides `write_fmt`.
        {
            let mut fx = build_dyn_write_fixture();
            let override_id = ItemId {
                definition: DefinitionId {
                    crate_id: 99,
                    local_hash: 901,
                },
                instantiation: 0,
            };
            let override_sym = fx.interns.intern_str("user$CustomWriter$write_fmt$h1");
            let sym_write_str = fx.interns.intern_str("user$CustomWriter$write_str$h1");
            let sym_write_char = fx.interns.intern_str("core$fmt$Write$write_char$h1");
            fx.table.insert(
                JsName::new("user$CustomWriter$write_fmt$h1".to_owned()),
                LinkItem {
                    name: JsName::new("user$CustomWriter$write_fmt$h1".to_owned()),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: "<user::CustomWriter as core::fmt::Write>::write_fmt".to_owned(),
                    crate_name: "user".to_owned(),
                    synthesized: None,
                    map: Default::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir: LinkJir::from_summary(ItemSummary::synthetic_available(
                        JsName::from("user$CustomWriter$write_fmt$h1"),
                        Some(override_id),
                    )),
                },
            );
            let vt_id = ItemId {
                definition: DefinitionId {
                    crate_id: 99,
                    local_hash: 902,
                },
                instantiation: 0,
            };
            fx.table.insert(
                JsName::new("vt_override".to_owned()),
                LinkItem {
                    name: JsName::new("vt_override".to_owned()),
                    kind: ItemKind::Vtable,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: "vtable<CustomWriter override>".to_owned(),
                    crate_name: "user".to_owned(),
                    synthesized: None,
                    map: Default::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir: LinkJir::from_decoded(
                        ItemSummary::synthetic_available(JsName::from("vt_override"), Some(vt_id))
                            .with_kind(ItemKind::Vtable),
                        Body::Vtable(VtableBody {
                            item: vt_id,
                            concrete: fx.t_custom,
                            trait_ref: Some(fx.trait_def),
                            drop_in_place: None,
                            size: 4,
                            align: NonZeroU64::new(4).unwrap(),
                            methods: vec![
                                VtableMethod::Method(DirectItemRef {
                                    item: override_id,
                                    link_name: sym_write_str,
                                }),
                                VtableMethod::Method(DirectItemRef {
                                    item: override_id,
                                    link_name: sym_write_char,
                                }),
                                VtableMethod::Method(DirectItemRef {
                                    item: override_id,
                                    link_name: override_sym,
                                }),
                            ],
                        }),
                        OriginTable::empty(crate::jir::interns::StrId(0)),
                        Arc::new(fx.interns.clone()),
                    ),
                },
            );
            assert!(
                analyze_fmt_write_cha(&fx.table, &empty_funcs, &fx.items).is_none(),
                "CHA must fail closed when any fmt::Write impl overrides write_fmt"
            );
        }

        // 3. Fail closed when any vtable lacks both decoded VtableBody and ThinVtableFact.
        {
            let mut fx = build_dyn_write_fixture();
            fx.table.insert(
                JsName::new("vt_opaque".to_owned()),
                LinkItem {
                    name: JsName::new("vt_opaque".to_owned()),
                    kind: ItemKind::Vtable,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: "opaque vtable".to_owned(),
                    crate_name: "user".to_owned(),
                    synthesized: None,
                    map: Default::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir: LinkJir::Synthesized,
                },
            );
            assert!(
                analyze_fmt_write_cha(&fx.table, &empty_funcs, &fx.items).is_none(),
                "CHA must fail closed on incomplete/synthesized vtable"
            );
        }

        // 4. Fail closed on `&mut CustomWriter` vtable (might delegate to non-vtable custom write_fmt).
        {
            let mut fx = build_dyn_write_fixture();
            let sym_ref_ws = fx.interns.intern_str("core$fmt$mut_ref_write_str$h1");
            let sym_wc = fx.interns.intern_str("core$fmt$Write$write_char$h1");
            let sym_ref_wf = fx.interns.intern_str("core$fmt$mut_ref_write_fmt$h1");
            let vt_id = ItemId {
                definition: DefinitionId {
                    crate_id: 99,
                    local_hash: 903,
                },
                instantiation: 0,
            };
            fx.table.insert(
                JsName::new("vt_mut_custom".to_owned()),
                LinkItem {
                    name: JsName::new("vt_mut_custom".to_owned()),
                    kind: ItemKind::Vtable,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: "vtable<&mut CustomWriter as fmt::Write>".to_owned(),
                    crate_name: "user".to_owned(),
                    synthesized: None,
                    map: Default::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir: LinkJir::from_decoded(
                        ItemSummary::synthetic_available(
                            JsName::from("vt_mut_custom"),
                            Some(vt_id),
                        )
                        .with_kind(ItemKind::Vtable),
                        Body::Vtable(VtableBody {
                            item: vt_id,
                            concrete: fx.t_mut_custom,
                            trait_ref: Some(fx.trait_def),
                            drop_in_place: None,
                            size: 4,
                            align: NonZeroU64::new(4).unwrap(),
                            methods: vec![
                                VtableMethod::Method(DirectItemRef {
                                    item: vt_id,
                                    link_name: sym_ref_ws,
                                }),
                                VtableMethod::Method(DirectItemRef {
                                    item: vt_id,
                                    link_name: sym_wc,
                                }),
                                VtableMethod::Method(DirectItemRef {
                                    item: vt_id,
                                    link_name: sym_ref_wf,
                                }),
                            ],
                        }),
                        OriginTable::empty(crate::jir::interns::StrId(0)),
                        Arc::new(fx.interns.clone()),
                    ),
                },
            );
            assert!(
                analyze_fmt_write_cha(&fx.table, &empty_funcs, &fx.items).is_none(),
                "CHA must fail closed for &mut CustomWriter vtable"
            );
        }

        // 5. Fail closed when a JsExport exposes `&mut dyn fmt::Write`.
        {
            let mut fx = build_dyn_write_fixture();
            let exp_id = ItemId {
                definition: DefinitionId {
                    crate_id: 99,
                    local_hash: 904,
                },
                instantiation: 0,
            };
            fx.table.insert(
                JsName::new("js_export_dyn_write".to_owned()),
                LinkItem {
                    name: JsName::new("js_export_dyn_write".to_owned()),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: "user::js_export_dyn_write".to_owned(),
                    crate_name: "user".to_owned(),
                    synthesized: None,
                    map: Default::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir: LinkJir::from_decoded(
                        ItemSummary::synthetic_available(
                            JsName::from("js_export_dyn_write"),
                            Some(exp_id),
                        ),
                        Body::Function(FnBody {
                            item: exp_id,
                            locals: IndexVec::new(),
                            blocks: IndexVec::new(),
                            semantic: BodySemantic::JsExport,
                            signature: Signature {
                                arguments: vec![fx.t_mut_dyn_write],
                                result: fx.t_fmt_result,
                                abi: AbiSignature::default(),
                            },
                        }),
                        OriginTable::empty(crate::jir::interns::StrId(0)),
                        Arc::new(fx.interns.clone()),
                    ),
                },
            );
            assert!(
                analyze_fmt_write_cha(&fx.table, &empty_funcs, &fx.items).is_none(),
                "CHA must fail closed when a JsExport exposes dyn fmt::Write"
            );
        }

        // 6. Fail closed on >=1 placeholders, empty b"\0" template, multi-chunk template, and
        //    non-canonical return type even when CHA succeeds.
        {
            let mut fx = build_dyn_write_fixture();
            let fn_item = ItemId {
                definition: DefinitionId {
                    crate_id: 99,
                    local_hash: 905,
                },
                instantiation: 0,
            };
            let fn_name = JsName::new("reject_non_single_lit".to_owned());
            let o = OriginId(0);
            let op = |result: Option<ValueId>, kind: OpKind| Op {
                result,
                origin: o,
                kind,
            };
            let mut values = IndexVec::new();
            let mut push_val = |ty| {
                values.push(ValueDef {
                    ty,
                    carrier: Carrier::Baseline,
                    origin: o,
                })
            };
            let v_w = push_val(fx.t_mut_dyn_write);
            let v_arg = push_val(fx.t_arg);
            // Case A: 1 placeholder (`b"\x01x\xc0\0"`)
            let v_tpl_ph = push_val(fx.t_raw_u8);
            let v_arr1 = push_val(fx.t_arg_arr1);
            let v_ref_arr1 = push_val(fx.t_ref_arg_arr1);
            let v_args_ph = push_val(fx.t_arguments);
            let v_res_ph = push_val(fx.t_fmt_result);
            // Case B: empty `b"\0"` template (0 write_str calls, not 1)
            let v_tpl_empty = push_val(fx.t_raw_u8);
            let v_arr0 = push_val(fx.t_arg_arr0);
            let v_ref_arr0 = push_val(fx.t_ref_arg_arr0);
            let v_args_empty = push_val(fx.t_arguments);
            let v_res_empty = push_val(fx.t_fmt_result);
            // Case C: multi-chunk `b"\x01a\x01b\0"` (2 write_str calls)
            let v_tpl_multi = push_val(fx.t_raw_u8);
            let v_args_multi = push_val(fx.t_arguments);
            let v_res_multi = push_val(fx.t_fmt_result);
            // Case D: valid literal, but wrong return type (`u8` instead of `Result<(), fmt::Error>`)
            let v_args_badret = push_val(fx.t_arguments);
            let v_res_badret = push_val(fx.t_u8);

            let func = Func {
                item: fn_item,
                sig: Signature {
                    arguments: vec![fx.t_mut_dyn_write, fx.t_arg],
                    result: fx.t_u8,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
                values,
                cells: IndexVec::new(),
                blocks: IndexVec::from(vec![RBlock {
                    params: vec![v_w, v_arg],
                    plain_ops: vec![
                        op(
                            Some(v_tpl_ph),
                            OpKind::Const(ConstTree::Aggregate(vec![
                                ConstTree::Scalar { bits: 1, bytes: 1 },
                                ConstTree::Scalar {
                                    bits: u128::from(b'x'),
                                    bytes: 1,
                                },
                                ConstTree::Scalar {
                                    bits: 0xc0,
                                    bytes: 1,
                                },
                                ConstTree::Scalar { bits: 0, bytes: 1 },
                            ])),
                        ),
                        op(
                            Some(v_arr1),
                            OpKind::Aggregate {
                                ty: fx.t_arg_arr1,
                                variant: 0,
                                active_field: None,
                                fields: vec![v_arg],
                            },
                        ),
                        op(
                            Some(v_ref_arr1),
                            OpKind::BorrowView {
                                root: Root::Value(v_arr1),
                                path: vec![],
                                mutable: false,
                            },
                        ),
                        op(
                            Some(v_args_ph),
                            OpKind::Call {
                                callee: RCallee::Direct {
                                    item: fx.item_args_new,
                                    link_name: fx.sym_args_new,
                                },
                                args: vec![v_tpl_ph, v_ref_arr1],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                        ),
                        op(
                            Some(v_res_ph),
                            OpKind::Call {
                                callee: RCallee::Virtual {
                                    slot: 5,
                                    receiver: fx.t_dyn_write,
                                },
                                args: vec![v_w, v_args_ph],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                        ),
                        op(
                            Some(v_tpl_empty),
                            OpKind::Const(ConstTree::Aggregate(vec![ConstTree::Scalar {
                                bits: 0,
                                bytes: 1,
                            }])),
                        ),
                        op(
                            Some(v_arr0),
                            OpKind::Aggregate {
                                ty: fx.t_arg_arr0,
                                variant: 0,
                                active_field: None,
                                fields: vec![],
                            },
                        ),
                        op(
                            Some(v_ref_arr0),
                            OpKind::BorrowView {
                                root: Root::Value(v_arr0),
                                path: vec![],
                                mutable: false,
                            },
                        ),
                        op(
                            Some(v_args_empty),
                            OpKind::Call {
                                callee: RCallee::Direct {
                                    item: fx.item_args_new,
                                    link_name: fx.sym_args_new,
                                },
                                args: vec![v_tpl_empty, v_ref_arr0],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                        ),
                        op(
                            Some(v_res_empty),
                            OpKind::Call {
                                callee: RCallee::Virtual {
                                    slot: 5,
                                    receiver: fx.t_dyn_write,
                                },
                                args: vec![v_w, v_args_empty],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                        ),
                        op(
                            Some(v_tpl_multi),
                            OpKind::Const(ConstTree::Aggregate(vec![
                                ConstTree::Scalar { bits: 1, bytes: 1 },
                                ConstTree::Scalar {
                                    bits: u128::from(b'a'),
                                    bytes: 1,
                                },
                                ConstTree::Scalar { bits: 1, bytes: 1 },
                                ConstTree::Scalar {
                                    bits: u128::from(b'b'),
                                    bytes: 1,
                                },
                                ConstTree::Scalar { bits: 0, bytes: 1 },
                            ])),
                        ),
                        op(
                            Some(v_args_multi),
                            OpKind::Call {
                                callee: RCallee::Direct {
                                    item: fx.item_args_new,
                                    link_name: fx.sym_args_new,
                                },
                                args: vec![v_tpl_multi, v_ref_arr0],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                        ),
                        op(
                            Some(v_res_multi),
                            OpKind::Call {
                                callee: RCallee::Virtual {
                                    slot: 5,
                                    receiver: fx.t_dyn_write,
                                },
                                args: vec![v_w, v_args_multi],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                        ),
                        op(
                            Some(v_args_badret),
                            OpKind::Const(ConstTree::Aggregate(vec![
                                ConstTree::Reference(Box::new(ConstTree::Scalar {
                                    bits: u128::from(b' '),
                                    bytes: 1,
                                })),
                                ConstTree::Address((1 << 1) | 1),
                            ])),
                        ),
                        op(
                            Some(v_res_badret),
                            OpKind::Call {
                                callee: RCallee::Virtual {
                                    slot: 5,
                                    receiver: fx.t_dyn_write,
                                },
                                args: vec![v_w, v_args_badret],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                        ),
                    ],
                    term: RTerm::Return(Some(v_res_badret)),
                }]),
            }
            .into_verified::<crate::jir::repr::PreAbi>(&fx.interns.types)
            .expect("verify negative dyn write func");

            fx.table.insert(
                fn_name.clone(),
                LinkItem {
                    name: fn_name.clone(),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: "user::reject_non_single_lit".to_owned(),
                    crate_name: "user".to_owned(),
                    synthesized: None,
                    map: Default::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir: LinkJir::from_decoded(
                        ItemSummary::synthetic_available(fn_name.clone(), Some(fn_item)),
                        Body::Function(FnBody {
                            item: fn_item,
                            locals: IndexVec::new(),
                            blocks: IndexVec::new(),
                            semantic: BodySemantic::Ordinary,
                            signature: Signature {
                                arguments: vec![fx.t_mut_dyn_write, fx.t_arg],
                                result: fx.t_u8,
                                abi: AbiSignature::default(),
                            },
                        }),
                        OriginTable::empty(crate::jir::interns::StrId(0)),
                        Arc::new(fx.interns.clone()),
                    ),
                },
            );
            let mut funcs = BTreeMap::new();
            funcs.insert(fn_name.clone(), Ok(func));
            let live: BTreeSet<JsName> = [fn_name.clone()].into_iter().collect();
            let touched = commit_universal_native_string_sites(
                &fx.table,
                &mut funcs,
                &live,
                &BTreeSet::new(),
                &fx.items,
            );
            assert!(
                !touched.contains(&fn_name),
                "placeholder, empty template, multi-chunk template, and non-Result sites must all fail closed"
            );
        }
    }
}
