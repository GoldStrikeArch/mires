//! Recognize formatting machinery by its linked `BodySemantic::Standard` identity.
//! Signature or expression shape alone cannot distinguish it from user code.
//!
//! The planner marks single-use constructor chains in the IR. Preserve evaluation of
//! argument producers. If emission cannot justify a marked call, decline the rewrite
//! because its planned carriers may be incompatible with an ordinary call.

mod analyze;
mod commit;
mod dyn_write;
mod emit;
mod template;
mod view;

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use crate::jir::interns::Interns;
use crate::jir::repr::{CellId, RBlockId, ValueId};
use crate::jir::semantic::{ItemId, StandardOperation};
use crate::jir::types::{
    AdtKind, EnumTagLayout, FieldIdx, TypeId, TypeKind, TypeTable, VariantIdx,
};
use crate::jsast::{self, BinOp, Expr};

use super::{type_get, SemanticDecline};

pub(crate) use commit::{
    commit_universal_native_string_sites, commit_universal_native_string_sites_with_interns,
};
pub(crate) use emit::intercept;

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
                result_ok_variant: Some(VariantIdx(0)),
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
    let key = match ok.fields[FieldIdx(0)].key {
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
    pub(super) fn standard_op(self) -> StandardOperation {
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

pub(super) fn supported_arg_spec(
    format: ArgFormat,
    kind: DisplayKind,
    spec: PlaceholderSpec,
) -> bool {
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

pub(super) fn can_inline_unsigned_hex(signed: bool, bits: u32, spec: PlaceholderSpec) -> bool {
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
    /// Single-store, single-borrow cells (e.g. a loop-body `[Argument; N]` array materialized into
    /// a `Cell` when MIR lacks `StorageLive`) whose sole `CellStore` becomes dead once the
    /// flattened `FormatArgsNew` replaces `Arguments::new`.
    pub dead_cells: Vec<CellId>,
    pub args: Vec<DisplayArg>,
    /// The linked machinery items the site's calls resolve to.
    pub callees: BTreeSet<ItemId>,
}
