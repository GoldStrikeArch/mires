//! Byte strings: the canonical runtime representation of a Rust `str`.
//!
//! A Rust `&str` is a JavaScript string whose code unit `i` is byte `i` of its UTF-8 text, so
//! every unit is below 256 and `length` is the Rust byte length (or a `{ $b, $o, $l }` fat UTF-8
//! slice under selective `fat_str` provenance promotion).
//!
//! This module owns:
//! * **representation carriers** — [`HostStrExpr`], [`ByteStrExpr`], [`FatStrSliceExpr`];
//! * **byte-string literals** — [`byte_string`] turns a `&'static str` into the JavaScript string
//!   of its UTF-8 bytes, printed with `\xNN` escapes for non-ASCII code units;
//! * **host crossings** — `__rt.bstr_in`/`__rt.bstr_out` (and `__rt.bstr_utf8_bytes`/`__rt.fstr_out`
//!   for fat slices) wrapped around every Rust↔JS crossing;
//! * **post-lowering ByteStr/fat-str AST optimizations** — [`rewrite`] and
//!   [`rewrite_fat_str_decl`].

mod convert;
pub mod fat_bodies;
mod opt;
#[cfg(test)]
mod tests;

use mires_jsast::ptr;
use mires_runtime::rt_helper::ShimHelper;

use crate::jir::types::{TypeId, TypeTable};
use crate::jsast::{self, BinOp, Expr};

use super::js::value;

#[cfg(test)]
pub use convert::host_convert;
pub use convert::{
    host_convert_carrier_for, host_convert_for, reaches_str, synthesize_converters_for, Crossing,
};
pub use fat_bodies::{
    build_fat_str_fast_op_body, build_fat_str_nstr_bridge_body, fat_slice_to_bstr,
    is_fat_str_bridged_nstr_op,
};
pub use opt::fat_str::{
    rewrite_decl as rewrite_fat_str_decl, rewrite_plain_boxes, FatStrFnRole, FatStrOptCtx,
};
pub use opt::rewrite;

/// Calls a canonical `__rt.<helper>(args...)` shim function from [`ShimHelper`].
#[inline]
pub(super) fn rt_call(helper: ShimHelper, args: Vec<Expr>) -> Expr {
    jsast::rt_call(helper.name(), args)
}

/// References a canonical `__rt.<helper>` member from [`ShimHelper`].
#[inline]
pub(super) fn rt_member_expr(helper: ShimHelper) -> Expr {
    jsast::member(jsast::id("__rt"), helper.name())
}

/// Zero-cost carrier for a JavaScript expression holding a UTF-16 host string (`String`).
///
/// Distinct from [`ByteStrExpr`] (Latin-1 UTF-8 byte string) and [`FatStrSliceExpr`]
/// (`{ $b, $o, $l }` UTF-8 byte slice) so string representations cannot be silently mixed.
#[repr(transparent)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HostStrExpr(Expr);

impl HostStrExpr {
    /// Wraps an expression known to evaluate to a UTF-16 JavaScript host string.
    #[inline]
    pub(crate) fn from_host(expr: Expr) -> Self {
        Self(expr)
    }

    /// Encodes this host string into a Latin-1 byte string (`__rt.bstr_in`).
    ///
    /// A string literal constructed by the compiler itself is already encoded as a byte string.
    #[inline]
    pub(crate) fn encode_to_bytes(self) -> ByteStrExpr {
        match self.0 {
            Expr::Str(_) => ByteStrExpr(self.0),
            value => ByteStrExpr(rt_call(ShimHelper::BstrIn, vec![value])),
        }
    }

    /// Encodes this host string into a `{ $b, $o, $l }` fat UTF-8 byte slice
    /// (`__rt.bstr_utf8_bytes`, or `__rt.bstr_bytes(byte_string(lit))` for a literal).
    #[inline]
    pub(crate) fn encode_to_fat_slice(self) -> FatStrSliceExpr {
        match self.0 {
            Expr::Str(text) => ByteStrExpr::literal(&text).into_fat_slice(),
            value => FatStrSliceExpr(rt_call(ShimHelper::BstrUtf8Bytes, vec![value])),
        }
    }

    /// Ensures this host string is well-formed UTF-16 (`__rt.hstr_in`, replacing lone surrogates
    /// with U+FFFD to match Rust's Unicode scalar invariant).
    #[inline]
    pub(crate) fn sanitize_for_host_utf16(self) -> Self {
        match self.0 {
            Expr::Str(_) => self,
            value => Self(rt_call(ShimHelper::HstrIn, vec![value])),
        }
    }

    /// Encodes this host string into the active Rust `&str` representation.
    #[inline]
    pub(crate) fn encode_for(self, repr: crate::lower::StrWireRepr) -> Expr {
        match repr {
            crate::lower::StrWireRepr::Bytes => self.encode_to_bytes().into_expr(),
            crate::lower::StrWireRepr::FatSlice => self.encode_to_fat_slice().into_expr(),
            crate::lower::StrWireRepr::HostUtf16 => self.sanitize_for_host_utf16().into_expr(),
        }
    }

    /// Unwraps the underlying JS AST expression.
    #[inline]
    pub(crate) fn into_expr(self) -> Expr {
        self.0
    }
}

/// Zero-cost carrier for a JavaScript expression holding a `js-str=bytes` Latin-1 UTF-8 byte
/// string (code units `0..256`, `.length` = Rust UTF-8 byte length).
#[repr(transparent)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ByteStrExpr(Expr);

impl ByteStrExpr {
    /// Wraps an expression known to evaluate to a Latin-1 UTF-8 byte string.
    #[inline]
    pub(crate) fn from_bytes(expr: Expr) -> Self {
        Self(expr)
    }

    /// Encodes a Rust `&str` literal into a Latin-1 byte-string literal.
    #[inline]
    pub(crate) fn literal(text: &str) -> Self {
        Self(jsast::string(byte_string(text)))
    }

    /// Wraps an already byte-encoded Latin-1 string literal (`byte_string(...)` output).
    #[inline]
    pub(crate) fn from_encoded_literal(encoded: impl Into<String>) -> Self {
        Self(jsast::string(encoded))
    }

    /// Builds the empty byte-string literal `""`.
    #[inline]
    pub(crate) fn empty() -> Self {
        Self(jsast::string(""))
    }

    /// Builds `__rt.bstr_char(point)` for one Unicode scalar value.
    #[inline]
    pub(crate) fn from_char(point: Expr) -> Self {
        Self(rt_call(ShimHelper::BstrChar, vec![point]))
    }

    /// Builds `__rt.bstr_of(buf, off, len)` from raw byte-slice components.
    #[inline]
    pub(crate) fn from_slice_parts(buf: Expr, off: Expr, len: Expr) -> Self {
        Self(rt_call(ShimHelper::BstrOf, vec![buf, off, len]))
    }

    /// Extracts the Latin-1 byte-string `.s` field of a universal `NativeString` (`{ s, cap }`).
    #[inline]
    pub(crate) fn from_nstr_field(nstr: Expr) -> Self {
        Self(jsast::member(nstr, "s"))
    }

    /// Decodes this byte string back into a UTF-16 JavaScript host string (`__rt.bstr_out`),
    /// eliding the call for pure-ASCII string literals.
    #[inline]
    pub(crate) fn decode_to_host(self) -> HostStrExpr {
        match self.0 {
            Expr::Str(text) if text.is_ascii() => HostStrExpr(Expr::Str(text)),
            value => HostStrExpr(rt_call(ShimHelper::BstrOut, vec![value])),
        }
    }

    /// Converts this byte string into a `{ $b, $o, $l }` fat UTF-8 byte slice (`__rt.bstr_bytes`).
    #[inline]
    pub(crate) fn into_fat_slice(self) -> FatStrSliceExpr {
        FatStrSliceExpr(rt_call(ShimHelper::BstrBytes, vec![self.0]))
    }

    /// Lowers UTF-8 case folding (`__rt.bstr_to_lowercase` / `__rt.bstr_to_uppercase`).
    #[inline]
    pub(crate) fn into_case(self, uppercase: bool) -> Self {
        let helper = if uppercase {
            ShimHelper::BstrToUppercase
        } else {
            ShimHelper::BstrToLowercase
        };
        Self(rt_call(helper, vec![self.0]))
    }

    /// Borrows the underlying JS AST expression.
    #[inline]
    #[expect(dead_code, reason = "symmetry accessor for representation carriers")]
    pub(crate) fn as_expr(&self) -> &Expr {
        &self.0
    }

    /// Unwraps the underlying JS AST expression.
    #[inline]
    pub(crate) fn into_expr(self) -> Expr {
        self.0
    }
}

/// Zero-cost carrier for a JavaScript expression holding a fat `{ $b, $o, $l }` UTF-8 byte slice
/// (`StrWireRepr::FatSlice`).
#[repr(transparent)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FatStrSliceExpr(Expr);

impl FatStrSliceExpr {
    /// Wraps an expression known to evaluate to a `{ $b, $o, $l }` fat UTF-8 byte slice.
    #[inline]
    pub(crate) fn from_slice(expr: Expr) -> Self {
        Self(expr)
    }

    /// Constructs a `{ $b, $o, $l }` fat slice literal from its components.
    #[inline]
    pub(crate) fn from_parts(buf: Expr, off: Expr, len: Expr) -> Self {
        Self(ptr::fat_slice(buf, off, len))
    }

    /// Reads `self.$b`.
    #[inline]
    pub(crate) fn buf(&self) -> Expr {
        ptr::slot_buf(self.0.clone())
    }

    /// Reads `self.$o`.
    #[inline]
    pub(crate) fn off(&self) -> Expr {
        ptr::slot_off(self.0.clone())
    }

    /// Reads `self.$l`.
    #[inline]
    pub(crate) fn len(&self) -> Expr {
        ptr::slot_len(self.0.clone())
    }

    /// Reads `self.$s`.
    #[inline]
    pub(crate) fn scale(&self) -> Expr {
        ptr::slot_scale(self.0.clone())
    }

    /// Decodes this fat UTF-8 slice into a UTF-16 JavaScript host string (`__rt.fstr_out`).
    #[inline]
    pub(crate) fn decode_to_host(self) -> HostStrExpr {
        HostStrExpr(rt_call(ShimHelper::FstrOut, vec![self.0]))
    }

    /// Converts this fat UTF-8 slice into a `js-str=bytes` Latin-1 byte string:
    /// `s.$l === 0 ? "" : __rt.bstr_of(s.$b, s.$o, s.$l)`.
    #[inline]
    pub(crate) fn into_byte_str(self) -> ByteStrExpr {
        let bstr = ByteStrExpr::from_slice_parts(self.buf(), self.off(), self.len());
        ByteStrExpr(jsast::cond(
            jsast::binary(BinOp::StrictEq, self.len(), jsast::num(0)),
            ByteStrExpr::empty().into_expr(),
            bstr.into_expr(),
        ))
    }

    /// Borrows the underlying JS AST expression.
    #[inline]
    #[expect(dead_code, reason = "symmetry accessor for representation carriers")]
    pub(crate) fn as_expr(&self) -> &Expr {
        &self.0
    }

    /// Unwraps the underlying JS AST expression.
    #[inline]
    pub(crate) fn into_expr(self) -> Expr {
        self.0
    }
}

/// Host text becoming a Rust `&str` under `repr`.
pub fn host_in_for(value: Expr, repr: crate::lower::StrWireRepr) -> Expr {
    HostStrExpr::from_host(value).encode_for(repr)
}

/// Rust `&str` becoming host UTF-16 text under `repr`.
pub fn host_out_for(value: Expr, repr: crate::lower::StrWireRepr) -> Expr {
    match repr {
        crate::lower::StrWireRepr::Bytes => {
            ByteStrExpr::from_bytes(value).decode_to_host().into_expr()
        }
        crate::lower::StrWireRepr::FatSlice => FatStrSliceExpr::from_slice(value)
            .decode_to_host()
            .into_expr(),
        crate::lower::StrWireRepr::HostUtf16 => value,
    }
}

/// The byte string of `text`: one `char` per UTF-8 byte, each below U+0100.
pub fn byte_string(text: &str) -> String {
    text.bytes().map(char::from).collect()
}

/// Whether `ty` is a shared `&str` reference: a value the run time holds as the JavaScript string
/// itself. Mutable `&mut str` and raw `str` pointers (`*const str`, `*mut str`, `NonNull<str>`,
/// `Unique<str>`, `Box<str>`) are live `{ $b, $o, $l }` UTF-8 byte slices (`PointerForm::FatSlice`).
pub fn is_str_pointer(table: &TypeTable, ty: TypeId) -> bool {
    value::is_const_str_ptr(table, ty)
}
