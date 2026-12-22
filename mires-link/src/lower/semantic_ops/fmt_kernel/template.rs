//! Format template and constant `Arguments` payload decoding.

use crate::jir::interns::Interns;
use crate::jir::semantic::ConstTree;
use crate::jir::types::{AdtKind, IntWidth, TypeId, TypeKind, TypeTable};

use super::view::field_name;
use super::PlaceholderSpec;

/// [`ConstTree`] to raw bytes, references peeled.
pub(super) fn tree_bytes(tree: &ConstTree, interns: &Interns) -> Option<Vec<u8>> {
    match tree {
        ConstTree::Reference(inner) => tree_bytes(inner, interns),
        ConstTree::Scalar {
            bits,
            width: IntWidth::W8,
        } => Some(vec![u8::try_from(*bits).ok()?]),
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
pub(super) const DEFAULT_FILL: u32 = ' ' as u32;
pub(super) const SIGN_PLUS_FLAG: u32 = 1 << 21;
const SIGN_MINUS_FLAG: u32 = 1 << 22;
pub(super) const ALTERNATE_FLAG: u32 = 1 << 23;
pub(super) const SIGN_AWARE_ZERO_PAD_FLAG: u32 = 1 << 24;
const DEBUG_LOWER_HEX_FLAG: u32 = 1 << 25;
const DEBUG_UPPER_HEX_FLAG: u32 = 1 << 26;
pub(super) const WIDTH_FLAG: u32 = 1 << 27;
pub(super) const PRECISION_FLAG: u32 = 1 << 28;
const ALIGN_BITS: u32 = 0b11 << 29;
pub(super) const ALIGN_UNKNOWN: u32 = 3 << 29;
pub(super) const DEFAULT_FLAGS: u32 = DEFAULT_FILL | ALIGN_UNKNOWN;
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

pub(super) fn is_arguments_struct_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> bool {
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
pub(super) fn decode_single_literal_template_inner(
    bytes: &[u8],
    allow_trailing: bool,
) -> Option<String> {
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

pub(super) fn peel_single_const_wrapper(mut tree: &ConstTree) -> &ConstTree {
    for _ in 0..8 {
        match tree {
            ConstTree::Aggregate(elems) if elems.len() == 1 => tree = &elems[0],
            _ => break,
        }
    }
    tree
}

pub(super) fn decode_odd_from_str_len(tree: &ConstTree) -> Option<usize> {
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

pub(super) fn is_even_empty_args_const(tree: &ConstTree) -> bool {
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

pub(super) fn decode_from_str_template(
    tree: &ConstTree,
    len: usize,
    interns: &Interns,
) -> Option<String> {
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
        ConstTree::Scalar {
            bits,
            width: IntWidth::W8,
        } if len == 1 => {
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

pub(super) fn decode_const_single_literal_template(
    tree: &ConstTree,
    interns: &Interns,
) -> Option<String> {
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

pub(super) fn decode_const_from_str_arguments(
    tree: &ConstTree,
    interns: &Interns,
) -> Option<String> {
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
