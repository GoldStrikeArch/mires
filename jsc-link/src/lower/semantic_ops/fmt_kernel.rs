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
//! [`Carrier::HostString`]; each `Argument::new_display` → the argument's host text; each single-use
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

use jsc_runtime::rt_helper::ShimHelper;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    Carrier, Func, Op, OpKind, PassResult, Proj, RBlockId, RCallee, Root, ThrowingOpKind,
    ThrowingOpMut, ValueId,
};
use crate::jir::semantic::{
    BodySemantic, CallSemantic, CastKind, ConstTree, ItemId, StandardOperation,
};
use crate::jir::types::{
    AdtKind, EnumTagLayout, FieldKey, FloatWidth, RepresentationCandidate, TypeId, TypeKind,
    TypeTable,
};
use crate::jsast::{self, BinOp, Expr, Stmt};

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
        let TypeKind::Adt {
            kind: AdtKind::Struct {
                fields: sfields, ..
            },
            ..
        } = self.kind_of(self.table.peeled(*ty))?
        else {
            return None;
        };
        let [f0, f1] = sfields.as_slice() else {
            return None;
        };
        if field_name(self.interns, f0.key) != Some("template")
            || field_name(self.interns, f1.key) != Some("args")
        {
            return None;
        }
        Some((*template, *list))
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
    dead_block_params: &BTreeMap<ValueId, RBlockId>,
) {
    if candidates.is_empty() && dead_block_params.is_empty() {
        return;
    }
    let mut dead = BTreeSet::new();
    loop {
        let uses = use_counts(func);
        let mut removed_any = false;
        for block in &mut func.blocks {
            block.plain_ops.retain(|op| {
                if let Some(res) = op.result {
                    let sweepable = is_pure_spine_op(&op.kind)
                        || (dead_derefs.contains(&res) && matches!(op.kind, OpKind::Deref(_)));
                    if candidates.contains(&res)
                        && uses.get(&res).copied().unwrap_or(0) == 0
                        && sweepable
                    {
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
/// and `FormatArgsNew` calls carrying `Carrier::HostString`, then sweep the now-dead argument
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

fn commit_universal_native_string_sites_impl<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<crate::jir::repr::VerifiedFunc<S>, Decline>>,
    live: &BTreeSet<JsName>,
    skip: &BTreeSet<JsName>,
    items: &crate::lower::js::host::ItemIndex,
    interns_override: Option<&BTreeMap<JsName, Arc<Interns>>>,
) -> BTreeSet<JsName> {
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
            link_item.jir.body().and_then(|body| body.semantic()),
            Some(BodySemantic::Ordinary | BodySemantic::JsExport)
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
        if sites.is_empty() {
            continue;
        }
        let rewrite_res = func.clone().try_pass(
            &interns.types,
            crate::opt::observed_carriers,
            |candidate| {
                let mut applied_any = false;
                let mut prune_roots = Vec::new();
                let mut dead_derefs = BTreeSet::new();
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
                        candidate.values[arg.value].carrier = Carrier::HostString;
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
                    candidate.values[site.args_value].carrier = Carrier::HostString;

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

use crate::lower::js::call::Lowered;
use crate::lower::js::{decline, JsCx, Res};
use rcgjs_object::jir::decline::OpClass;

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
            let (pieces, _) = view
                .const_bytes(template)
                .as_deref()
                .and_then(decode_template)
                .ok_or_else(|| kernel_decline("marked Arguments::new has no constant template"))?;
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
            let byte_strings = cx.heap().native_string_enabled || cx.bstr_enabled();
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
            let stmts = vec![jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Add,
                jsast::AssignTarget::member(recv, "s"),
                text,
            ))];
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
    let byte_strings = cx.heap().native_string_enabled || cx.bstr_enabled();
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
            if byte_strings {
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
            Carrier::HostString if cx.heap().native_string_enabled => jsast::member(loaded, "s"),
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
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::item::{ItemKind, JsName};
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
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
        ));
        interns.types.insert(mk_td(
            t_i32,
            TypeKind::Integer {
                signed: true,
                width: rcgjs_object::jir::types::IntWidth::W32,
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
                kind: rcgjs_object::jir::types::AdtKind::Enum {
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
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            8,
        );
        arg_enum_td.js.enum_repr =
            Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(arg_enum_td);
        let mut arg_td = mk_td(
            t_arg,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 51,
                },
                args: vec![],
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: s_arg_struct,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(s_ty),
                        ty: t_arg_enum,
                        offset: 0,
                    }],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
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
                kind: rcgjs_object::jir::types::AdtKind::Struct {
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
                meta: rcgjs_object::jir::types::AdtMeta::default(),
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
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: s_wrap,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_ref_arguments,
                        offset: 0,
                    }],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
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
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: s_string,
                    fields: vec![],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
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
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: s_err,
                    fields: vec![],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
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
                kind: rcgjs_object::jir::types::AdtKind::Enum {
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
                    tag_layout: rcgjs_object::jir::types::EnumTagLayout::Direct(
                        rcgjs_object::jir::types::IntWidth::W8,
                    ),
                    result_ok_variant: Some(0),
                    tag_key: None,
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            1,
        );
        res_td.js.enum_repr =
            Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: false });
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
            kind: rcgjs_object::jir::types::AdtKind::Struct {
                name,
                fields: vec![],
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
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
        use rcgjs_object::index_vec::IndexVec;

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
        std::collections::BTreeMap<rcgjs_object::item::JsName, crate::item::LinkItem>,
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
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::item::{ItemKind, JsName};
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
        use rcgjs_object::item::JsName;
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
                f.values
                    .iter()
                    .any(|val| val.carrier == Carrier::HostString),
                "{fname} must stamp Carrier::HostString"
            );
        }
    }
}
