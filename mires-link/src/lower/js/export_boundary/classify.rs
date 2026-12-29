//! Single-source type classification for JS↔Rust export boundary marshaling.
//!
//! Every boundary type is classified once into [`MarshalPlan`] (and top-level returns into
//! [`ReturnPlan`]) so conversion predicates, [`super::MarshalRecorder`] cycle/reuse analysis,
//! JS→Rust emission ([`super::emit_in`]), and Rust→JS emission ([`super::emit_out`]) all
//! exhaustively match on one canonical ADT instead of maintaining parallel type switches.

use std::collections::{BTreeMap, BTreeSet};

use mires_jsast::jsast::{self, Expr};
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, ExportFieldPolicy, FieldDescriptor,
    FieldKey, FloatWidth, PinnedBoundary, PointerForm, TypeDescriptor, TypeId, TypeKind, TypeTable,
    VariantDescriptor,
};

use super::BoundaryCx;
use crate::lower::js::value;

/// Conversion direction across the JS↔Rust export boundary.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Dir {
    JsToRust,
    RustToJs,
}

/// Wire encoding style for JS → Rust input decoding.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum InputStyle {
    /// Default `#[js_export]` / `mires::marshal_from_js` style: zero-wrapper identity for
    /// primitives and unannotated aggregates, `Option::None` ↔ `undefined`, `BigInt` for 64-bit
    /// integers, internal `{ TAG: ... }` (or custom `tag_key`) enums.
    #[default]
    Export,
    /// Dev-mode checked `#[js_export]` input style (`opts.boundary_checks = true`): identical wire
    /// representation to [`Self::Export`], adding JS→Rust runtime type/range guards that throw
    /// `TypeError` on invalid inputs.
    ExportChecked,
    /// `#[derive(FromJs)]` serde-JSON-compatible wire style (`BodySemantic::JsCodecFromJs`).
    JsonCodec,
}

/// Wire encoding style for Rust → JS output encoding.
///
/// Unlike [`InputStyle`], there is no `ExportChecked` variant because runtime boundary checks
/// apply strictly to untrusted JS→Rust inputs.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum OutputStyle {
    /// Default `#[js_export]` / `mires::marshal_to_js` output style.
    #[default]
    Export,
    /// `#[derive(ToJs)]` serde-JSON-compatible wire style (`BodySemantic::JsCodecToJs`).
    JsonCodec,
}

/// Paired JS↔Rust style carried by [`super::helpers::MarshalEmitter`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum EmitterStyle {
    Export { boundary_checks: bool },
    JsonCodec,
}

impl EmitterStyle {
    #[inline]
    pub(super) const fn input_style(self) -> InputStyle {
        match self {
            Self::Export {
                boundary_checks: false,
            } => InputStyle::Export,
            Self::Export {
                boundary_checks: true,
            } => InputStyle::ExportChecked,
            Self::JsonCodec => InputStyle::JsonCodec,
        }
    }

    #[inline]
    pub(super) const fn output_style(self) -> OutputStyle {
        match self {
            Self::Export { .. } => OutputStyle::Export,
            Self::JsonCodec => OutputStyle::JsonCodec,
        }
    }

    #[inline]
    pub(super) const fn input_policy(self) -> InputPolicy {
        self.input_style().input_policy()
    }

    #[inline]
    pub(super) const fn is_json_codec(self) -> bool {
        matches!(self, Self::JsonCodec)
    }

    #[inline]
    pub(super) const fn is_export_checked(self) -> bool {
        matches!(
            self,
            Self::Export {
                boundary_checks: true
            }
        )
    }

    #[inline]
    pub(super) const fn mode_for(self, dir: Dir) -> ConvertMode {
        match dir {
            Dir::JsToRust => ConvertMode::JsToRust(self.input_style()),
            Dir::RustToJs => ConvertMode::RustToJs(self.output_style()),
        }
    }
}

/// Parameterized JS→Rust container and field validation policy derived from [`InputStyle`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct InputPolicy {
    /// Reject mismatched container shapes (`!Array.isArray`, `!is_plain_object`, wrong length, etc.).
    pub(super) check_shape: bool,
    /// Wrap each field / element decode in `try { ... } catch (e) { throw new TypeError("<path>: " + msg); }`.
    pub(super) wrap_field_errors: bool,
    /// Enforce strict JSON-codec semantics (ZSTs decode via `CodecUnit`, missing required fields throw).
    pub(super) strict_codec: bool,
}

impl InputStyle {
    #[inline]
    pub(super) const fn input_policy(self) -> InputPolicy {
        match self {
            Self::Export => InputPolicy {
                check_shape: false,
                wrap_field_errors: false,
                strict_codec: false,
            },
            Self::ExportChecked => InputPolicy {
                check_shape: true,
                wrap_field_errors: true,
                strict_codec: false,
            },
            Self::JsonCodec => InputPolicy {
                check_shape: true,
                wrap_field_errors: true,
                strict_codec: true,
            },
        }
    }
}

/// Canonical `(direction, valid_style)` conversion mode and helper-pool deduplication key.
///
/// Pairing [`InputStyle`] strictly with `JsToRust` and [`OutputStyle`] strictly with `RustToJs`
/// makes impossible combinations like `(RustToJs, ExportChecked)` unrepresentable at compile time.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum ConvertMode {
    JsToRust(InputStyle),
    RustToJs(OutputStyle),
}

impl ConvertMode {
    #[inline]
    pub(super) const fn export_in(boundary_checks: bool) -> Self {
        Self::JsToRust(if boundary_checks {
            InputStyle::ExportChecked
        } else {
            InputStyle::Export
        })
    }

    #[inline]
    pub(super) const fn export_out() -> Self {
        Self::RustToJs(OutputStyle::Export)
    }

    #[inline]
    pub(super) const fn json_codec_in() -> Self {
        Self::JsToRust(InputStyle::JsonCodec)
    }

    #[inline]
    pub(super) const fn json_codec_out() -> Self {
        Self::RustToJs(OutputStyle::JsonCodec)
    }

    #[inline]
    pub(super) const fn dir(self) -> Dir {
        match self {
            Self::JsToRust(_) => Dir::JsToRust,
            Self::RustToJs(_) => Dir::RustToJs,
        }
    }

    #[inline]
    pub(super) const fn is_export(self) -> bool {
        matches!(
            self,
            Self::JsToRust(InputStyle::Export | InputStyle::ExportChecked)
                | Self::RustToJs(OutputStyle::Export)
        )
    }

    #[inline]
    pub(super) const fn is_unchecked_export(self) -> bool {
        matches!(
            self,
            Self::JsToRust(InputStyle::Export) | Self::RustToJs(OutputStyle::Export)
        )
    }

    #[inline]
    pub(super) const fn is_json_codec(self) -> bool {
        matches!(
            self,
            Self::JsToRust(InputStyle::JsonCodec) | Self::RustToJs(OutputStyle::JsonCodec)
        )
    }

    #[inline]
    pub(super) const fn is_export_checked_in(self) -> bool {
        matches!(self, Self::JsToRust(InputStyle::ExportChecked))
    }

    #[inline]
    pub(super) const fn checks_js_inputs(self) -> bool {
        matches!(
            self,
            Self::JsToRust(InputStyle::ExportChecked | InputStyle::JsonCodec)
        )
    }
}

/// Host handle type check emitted on `JsonCodec` or `ExportChecked` input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CodecHostKind {
    String,
    Object,
    Array,
    Uint8Array,
    Fn,
}

/// Canonical classification of a top-level `#[js_export]` or `#[js_export] async` return type.
pub(super) enum ReturnPlan {
    /// Zero-sized return (e.g. `()`), emitted as void / `undefined`.
    Zst,
    /// Top-level `core::result::Result<T, E>`: `Ok(v)` returns converted `v`; `Err(e)` throws a JS
    /// `Error`.
    Result(ResultInfo),
    /// Any other value return, marshaled via [`MarshalPlan`].
    Value(TypeId),
}

/// Canonical classification of how a Rust type crosses the JS↔Rust boundary in a given
/// [`ConvertMode`].
pub(super) enum MarshalPlan<'a> {
    /// Passes across the boundary unchanged (primitives, ZST, host handles, fieldless enums,
    /// identity aggregates, `&str` in UTF-16 mode, or Rust→JS-only `mires-std` maps/sets in
    /// JS→Rust mode).
    Identity,
    /// `&str` (`PointerForm::Str`).
    StrRef,
    /// `alloc::string::String` (`BoundaryKind::String`).
    String { ty: TypeId },
    /// `alloc::vec::Vec<T>` with non-custom allocator (`BoundaryKind::Vec`).
    Vec {
        ty: TypeId,
        elem_ty: TypeId,
        is_global: bool,
    },
    /// `alloc::boxed::Box<T, Global>` with sized pointee (`BoundaryKind::Box`).
    Box(BoxInfo),
    /// `core::option::Option<T>` (`BoundaryKind::Option`).
    Option(OptionInfo),
    /// Immutable fat slice `&[T]` (`PointerForm::FatSlice`).
    Slice { elem_ty: TypeId },
    /// `JsMapEntries<K, V>` / `JsBTreeMapEntries<K, V>`.
    MapEntries(MapEntriesInfo),
    /// `JsSetEntries<T>` / `JsBTreeSetEntries<T>`.
    SetEntries(SetEntriesInfo),
    /// `mires-std` `HashMap<K, V, S>` (Rust→JS only).
    StdHashMap(StdHashMapInfo),
    /// `mires-std` `HashSet<T, S>` (Rust→JS only).
    StdHashSet(StdHashSetInfo),
    /// Host map entries wrap values to preserve address identity.
    HostHashMap(MiresJsHashMapInfo),
    /// Host sets use a map with a dummy value.
    HostHashSet(MiresJsHashSetInfo),
    /// Tuple `(T0, T1, ...)` with at least one converting element (or any non-empty tuple in
    /// `JsonCodec`).
    Tuple(&'a [TypeId]),
    /// Fixed-length array `[T; N]`. Always normalizes to a fresh plain JS `Array` on `RustToJs`
    /// (internal numeric arrays may be backed by a `TypedArray`), and converts/validates on
    /// `JsToRust` when checked, in `JsonCodec`, or when `elem_ty` requires conversion.
    Array { elem_ty: TypeId, length: u64 },
    /// Nominal struct with at least one converting field or an `ExportSchema` (or any non-unit
    /// struct in `JsonCodec`).
    Struct {
        ty: TypeId,
        fields: &'a [FieldDescriptor],
    },
    /// Niche-encoded nominal enum (`NullNiche` / `SentinelNiche`) whose payload requires
    /// conversion.
    EnumNiche { repr: EnumRepr, payload_ty: TypeId },
    /// Fieldless nominal enum carrying an `ExportSchema` variant rename or custom `tag_key` in
    /// `WireStyle::Export`.
    EnumFieldless {
        ty: TypeId,
        repr: EnumRepr,
        variants: &'a [VariantDescriptor],
        js_tag: Option<&'a str>,
    },
    /// Tagged nominal enum (`Tag` / `IntTag`, non-fieldless) where at least one variant has a
    /// converting field (includes non-top-level `Result<T, E>`), where a custom JS discriminant
    /// tag key (`#[js_export(tag = "..")]`) differs from internal `"TAG"`, or where an
    /// `ExportSchema` is attached.
    EnumTagged {
        ty: TypeId,
        repr: EnumRepr,
        variants: &'a [VariantDescriptor],
        js_tag: &'a str,
    },
    /// Nominal enum (including `Result<T, E>`) in `WireStyle::JsonCodec` (internally tagged when
    /// `tag_key` is `Some`, externally tagged when `None`).
    EnumCodec {
        ty: TypeId,
        repr: Option<EnumRepr>,
        variants: &'a [VariantDescriptor],
        tag_key: Option<&'a str>,
    },
    /// `()`, unit struct, or ZST leaf in `WireStyle::JsonCodec` (`null` out, `null`/`undefined` in).
    CodecUnit,
    /// `bool` strict check in `WireStyle::JsonCodec` (`JsToRust`).
    CodecBool,
    /// 8/16/32-bit integer strict range/integer check in `WireStyle::JsonCodec` (`JsToRust`).
    CodecInt {
        signed: bool,
        bits: u32,
        type_label: &'static str,
    },
    /// 64/128-bit integer in `WireStyle::JsonCodec` (`Number(v)` out; `bigint | number` in).
    CodecBigInt { signed: bool, bits: u32 },
    /// `f32`/`f64` strict number check on checked JS→Rust inputs (`ExportChecked` / `JsonCodec`);
    /// also narrows `f32` via `Math.fround`.
    CodecFloat { bits: u32 },
    /// Unchecked `f32` JS→Rust narrowing via `Math.fround` (`InputStyle::Export`).
    F32Narrow,
    /// `char` in `WireStyle::JsonCodec` (`String.fromCodePoint` out; single-scalar string in).
    CodecChar,
    /// `JsString`/`JsObject`/`JsArray`/`JsUint8Array`/`JsFn` runtime validation on checked inputs.
    CodecHostCheck(CodecHostKind),
}

impl MarshalPlan<'_> {
    /// Whether this plan performs no conversion at the boundary.
    #[inline]
    pub(super) fn is_identity(&self) -> bool {
        matches!(self, Self::Identity)
    }

    /// Whether hoisting a non-cyclic type (with `uses >= 2`) into a named helper reduces emitted
    /// code size rather than wrapping an already tiny inline expression.
    pub(super) fn is_worth_hoisting(&self, cx: &BoundaryCx<'_>, mode: ConvertMode) -> bool {
        let dir = mode.dir();
        match self {
            Self::Identity
            | Self::StrRef
            | Self::Option(_)
            | Self::CodecUnit
            | Self::CodecBool
            | Self::F32Narrow => false,
            Self::CodecBigInt { .. }
            | Self::CodecChar
            | Self::CodecInt { .. }
            | Self::CodecFloat { .. }
            | Self::CodecHostCheck(_) => dir == Dir::JsToRust,
            Self::String { .. } => match dir {
                Dir::JsToRust => true,
                Dir::RustToJs => !cx.heap.native_string_enabled(),
            },
            Self::Box(_) => match dir {
                Dir::JsToRust => !cx.heap.has_typed_heap(),
                Dir::RustToJs => false,
            },
            Self::Array { elem_ty, length } => match dir {
                Dir::JsToRust => true,
                Dir::RustToJs => {
                    *length > 0
                        && !cx.table.is_zst(*elem_ty)
                        && needs_conversion(cx, *elem_ty, mode)
                }
            },
            Self::Vec { .. }
            | Self::Slice { .. }
            | Self::MapEntries(_)
            | Self::SetEntries(_)
            | Self::StdHashMap(_)
            | Self::StdHashSet(_)
            | Self::HostHashMap(_)
            | Self::HostHashSet(_)
            | Self::Tuple(_)
            | Self::Struct { .. }
            | Self::EnumNiche { .. }
            | Self::EnumFieldless { .. }
            | Self::EnumTagged { .. }
            | Self::EnumCodec { .. } => true,
        }
    }

    /// Exact child types that converting this plan in `mode` recursively invokes conversion on
    /// (used by [`super::MarshalRecorder`] Pass 1 cycle detection and reuse counting).
    pub(super) fn child_types(&self, cx: &BoundaryCx<'_>, mode: ConvertMode) -> Vec<TypeId> {
        match self {
            Self::Identity
            | Self::StrRef
            | Self::String { .. }
            | Self::EnumFieldless { .. }
            | Self::CodecUnit
            | Self::CodecBool
            | Self::CodecInt { .. }
            | Self::CodecBigInt { .. }
            | Self::CodecFloat { .. }
            | Self::F32Narrow
            | Self::CodecChar
            | Self::CodecHostCheck(_) => Vec::new(),
            Self::HostHashSet(info) => {
                if mode.is_export_checked_in()
                    && !is_string_key_ty(cx.table, info.elem_ty)
                    && !cx.table.is_zst(info.elem_ty)
                {
                    vec![info.elem_ty]
                } else {
                    Vec::new()
                }
            }
            Self::MapEntries(info) => match mode.dir() {
                Dir::JsToRust => vec![info.pair_ty],
                Dir::RustToJs => vec![info.key_ty, info.val_ty],
            },
            Self::SetEntries(info) => vec![info.elem_ty],
            Self::HostHashMap(info) => {
                let mut out = Vec::new();
                if mode.is_export_checked_in()
                    && !is_string_key_ty(cx.table, info.key_ty)
                    && !cx.table.is_zst(info.key_ty)
                {
                    out.push(info.key_ty);
                }
                if !cx.table.is_zst(info.val_ty) {
                    out.push(info.val_ty);
                }
                out
            }
            Self::StdHashMap(info) => vec![info.key_ty, info.val_ty],
            Self::StdHashSet(info) => vec![info.map.key_ty],
            Self::Box(info) => (!info.is_zst)
                .then_some(info.inner_ty)
                .into_iter()
                .collect(),
            Self::Vec { elem_ty, .. } | Self::Slice { elem_ty } | Self::Array { elem_ty, .. } => {
                (!cx.table.is_zst(*elem_ty))
                    .then_some(*elem_ty)
                    .into_iter()
                    .collect()
            }
            Self::Option(opt) => (!cx.table.is_zst(opt.inner_ty))
                .then_some(opt.inner_ty)
                .into_iter()
                .collect(),
            Self::Tuple(elems) => elems
                .iter()
                .copied()
                .filter(|&e| !cx.table.is_zst(e))
                .collect(),
            Self::Struct { ty, fields } => fields
                .iter()
                .enumerate()
                .filter(|(idx, f)| {
                    !field_schema(cx, *ty, 0, *idx as u32).is_omit() && !cx.table.is_zst(f.ty)
                })
                .map(|(_, f)| f.ty)
                .collect(),
            Self::EnumNiche { payload_ty, .. } => (!cx.table.is_zst(*payload_ty))
                .then_some(*payload_ty)
                .into_iter()
                .collect(),
            Self::EnumTagged {
                ty,
                variants,
                js_tag,
                ..
            } => {
                let emit_all = *js_tag != value::TAG
                    || has_export_schema(cx, *ty)
                    || mode.is_export_checked_in();
                let mut out = Vec::new();
                for (v_idx, variant) in variants.iter().enumerate() {
                    let include = emit_all
                        || variant.fields.iter().enumerate().any(|(f_idx, f)| {
                            !field_schema(cx, *ty, v_idx as u32, f_idx as u32).is_omit()
                                && needs_conversion(cx, f.ty, mode)
                        });
                    if include {
                        for (f_idx, field) in variant.fields.iter().enumerate() {
                            if !field_schema(cx, *ty, v_idx as u32, f_idx as u32).is_omit()
                                && !cx.table.is_zst(field.ty)
                            {
                                out.push(field.ty);
                            }
                        }
                    }
                }
                out
            }
            Self::EnumCodec { ty, variants, .. } => {
                let mut out = Vec::new();
                for (v_idx, variant) in variants.iter().enumerate() {
                    for (f_idx, field) in variant.fields.iter().enumerate() {
                        if !field_schema(cx, *ty, v_idx as u32, f_idx as u32).is_omit()
                            && !cx.table.is_zst(field.ty)
                        {
                            out.push(field.ty);
                        }
                    }
                }
                out
            }
        }
    }
}

/// Structural info extracted for `core::option::Option<T>`.
#[derive(Clone, Copy)]
pub(super) struct OptionInfo {
    pub(super) ty: TypeId,
    pub(super) none_idx: u32,
    pub(super) some_idx: u32,
    pub(super) some_field_key: FieldKey,
    pub(super) inner_ty: TypeId,
    pub(super) repr: EnumRepr,
}

/// Structural info extracted for `core::result::Result<T, E>`.
pub(super) struct ResultInfo {
    pub(super) ty: TypeId,
    pub(super) ok_idx: u32,
    pub(super) err_idx: u32,
    pub(super) ok_field_key: FieldKey,
    pub(super) ok_ty: TypeId,
    pub(super) err_field_key: FieldKey,
    pub(super) err_ty: TypeId,
    pub(super) repr: EnumRepr,
}

/// Extracted `RawVec` field keys for non-native `Vec<T>` / `String`.
pub(super) struct RawVecLayout {
    pub(super) buf_key: String,
    pub(super) len_key: String,
    pub(super) vec_extra_keys: Vec<String>,
    pub(super) inner_key: Option<String>,
    pub(super) raw_extra_keys: Vec<String>,
    pub(super) ptr_key: String,
    pub(super) cap_key: String,
    pub(super) inner_extra_keys: Vec<String>,
}

/// Structural info for `JsMapEntries<K, V>` / `JsBTreeMapEntries<K, V>` transparent adapters.
pub(super) struct MapEntriesInfo {
    pub(super) vec_ty: TypeId,
    pub(super) pair_ty: TypeId,
    pub(super) key_ty: TypeId,
    pub(super) val_ty: TypeId,
    pub(super) is_global: bool,
}

/// Structural info for `JsSetEntries<T>` / `JsBTreeSetEntries<T>` transparent adapters.
pub(super) struct SetEntriesInfo {
    pub(super) vec_ty: TypeId,
    pub(super) elem_ty: TypeId,
    pub(super) is_global: bool,
}

/// Structural info for `alloc::boxed::Box<T, Global>` with sized pointee `T`.
pub(super) struct BoxInfo {
    pub(super) inner_ty: TypeId,
    pub(super) is_zst: bool,
    pub(super) elem_size: u64,
    pub(super) elem_align: u64,
    pub(super) array_len: Option<u64>,
}

/// Structural info for `mires-std`'s dense-SoA open-addressing `HashMap<K, V, S>`.
pub(super) struct StdHashMapInfo {
    pub(super) keys_field_key: FieldKey,
    pub(super) keys_vec_ty: TypeId,
    pub(super) keys_is_global: bool,
    pub(super) key_ty: TypeId,
    pub(super) vals_field_key: FieldKey,
    pub(super) vals_vec_ty: TypeId,
    pub(super) vals_is_global: bool,
    pub(super) val_ty: TypeId,
}

/// Structural info for `mires-std`'s `HashSet<T, S>` wrapping `HashMap<T, (), S>`.
pub(super) struct StdHashSetInfo {
    pub(super) map_field_key: FieldKey,
    pub(super) map: StdHashMapInfo,
}

pub(super) struct MiresJsHashMapInfo {
    pub(super) key_ty: TypeId,
    pub(super) val_ty: TypeId,
}

pub(super) struct MiresJsHashSetInfo {
    pub(super) elem_ty: TypeId,
}

/// Classifies a top-level export return type into ZST, `Result<T, E>`, or ordinary value.
pub(super) fn classify_return(cx: &BoundaryCx<'_>, ret_ty: TypeId) -> ReturnPlan {
    if let Some(res) = result_info(cx.table, cx.interns, ret_ty) {
        ReturnPlan::Result(res)
    } else if cx.table.is_zst(ret_ty) {
        ReturnPlan::Zst
    } else {
        ReturnPlan::Value(ret_ty)
    }
}

/// Whether `ty` carries a non-empty `ExportSchema` in `cx.interns.export_schemas`.
pub(super) fn has_export_schema(cx: &BoundaryCx<'_>, ty: TypeId) -> bool {
    cx.interns.export_schema(ty).is_some_and(|s| !s.is_empty())
}

/// JavaScript wire variant tag string for variant `v_idx` of enum `ty`.
pub(super) fn variant_wire_name<'a>(
    cx: &'a BoundaryCx<'a>,
    ty: TypeId,
    v_idx: u32,
    variant: &VariantDescriptor,
) -> &'a str {
    cx.interns
        .export_schema(ty)
        .and_then(|s| s.variant_name(mires_object::jir::types::VariantIdx(v_idx)))
        .and_then(|id| cx.interns.str(id))
        .unwrap_or_else(|| value::variant_name(cx.interns, variant))
}

/// Per-field `ExportFieldPolicy` entry for `(v_idx, f_idx)` on `ty`, or default wire policy.
pub(super) fn field_schema(
    cx: &BoundaryCx<'_>,
    ty: TypeId,
    v_idx: u32,
    f_idx: u32,
) -> ExportFieldPolicy {
    cx.interns
        .export_schema(ty)
        .and_then(|s| {
            s.field(
                mires_object::jir::types::VariantIdx(v_idx),
                mires_object::jir::types::FieldIdx(f_idx),
            )
        })
        .copied()
        .unwrap_or_default()
}

/// JavaScript wire property name for field `(v_idx, f_idx)` on `ty`.
pub(super) fn field_wire_key(
    cx: &BoundaryCx<'_>,
    ty: TypeId,
    v_idx: u32,
    f_idx: u32,
    field: &FieldDescriptor,
) -> Option<String> {
    if let Some(js_name) = field_schema(cx, ty, v_idx, f_idx)
        .rename()
        .and_then(|id| cx.interns.str(id))
    {
        return Some(js_name.to_owned());
    }
    field_key_str(cx.interns, field.key)
}

/// Whether `fields` on `(ty, v_idx)` describe a tuple struct / tuple variant (`_0`, `_1`, ... or
/// an unrenamed single transparent field) rather than named fields.
pub(super) fn is_tuple_fields(
    cx: &BoundaryCx<'_>,
    ty: TypeId,
    v_idx: u32,
    fields: &[FieldDescriptor],
) -> bool {
    if fields.is_empty() {
        return false;
    }
    if fields.len() == 1 && fields[0].key == FieldKey::Transparent {
        return field_schema(cx, ty, v_idx, 0).rename().is_none();
    }
    fields.iter().enumerate().all(|(i, f)| {
        field_schema(cx, ty, v_idx, i as u32).rename().is_none()
            && field_key_str(cx.interns, f.key).as_deref() == Some(format!("_{i}").as_str())
    })
}

/// Classifies `ty` in `mode`, returning `(canonical_key_ty, plan)` where `plan.is_identity()`
/// holds if and only if `!needs_conversion(cx, ty, mode)`.
pub(super) fn classify<'a>(
    cx: &'a BoundaryCx<'a>,
    ty: TypeId,
    mode: ConvertMode,
) -> (TypeId, MarshalPlan<'a>) {
    let key_ty = canonical_key_for(cx, ty, mode.is_json_codec());
    if mode.is_export() && (cx.table.is_zst(ty) || cx.table.is_zst(key_ty)) {
        return (key_ty, MarshalPlan::Identity);
    }
    let plan = classify_node(cx, key_ty, mode);
    let active = match &plan {
        MarshalPlan::Identity => false,
        MarshalPlan::EnumNiche { .. } if mode.is_export() => needs_conversion(cx, key_ty, mode),
        MarshalPlan::Tuple(_)
        | MarshalPlan::Array { .. }
        | MarshalPlan::Struct { .. }
        | MarshalPlan::EnumTagged { .. }
            if mode.is_unchecked_export() =>
        {
            match &plan {
                MarshalPlan::Array { .. } if mode.dir() == Dir::RustToJs => true,
                MarshalPlan::Tuple(elems) if !elems.is_empty() && mode.dir() == Dir::RustToJs => {
                    true
                }
                MarshalPlan::Struct { ty, fields }
                    if has_export_schema(cx, *ty) || is_tuple_fields(cx, *ty, 0, fields) =>
                {
                    true
                }
                MarshalPlan::EnumTagged { ty, js_tag, .. }
                    if *js_tag != value::TAG || has_export_schema(cx, *ty) =>
                {
                    true
                }
                _ => needs_conversion(cx, key_ty, mode),
            }
        }
        _ => true,
    };
    if active {
        (key_ty, plan)
    } else {
        (key_ty, MarshalPlan::Identity)
    }
}

/// Whether `ty` requires non-identity conversion in `mode`, computed via monotone graph
/// reachability over [`MarshalPlan`] with zero depth ceiling (handles arbitrary nesting and cyclic
/// ADTs in O(V+E)).
pub(super) fn needs_conversion(cx: &BoundaryCx<'_>, ty: TypeId, mode: ConvertMode) -> bool {
    let mut visited = BTreeSet::new();
    needs_conversion_inner(cx, ty, mode, &mut visited)
}

fn needs_conversion_inner(
    cx: &BoundaryCx<'_>,
    ty: TypeId,
    mode: ConvertMode,
    visited: &mut BTreeSet<TypeId>,
) -> bool {
    if mode.is_export() && cx.table.is_zst(ty) {
        return false;
    }
    let key_ty = canonical_key_for(cx, ty, mode.is_json_codec());
    if !visited.insert(key_ty) {
        return false;
    }
    let plan = classify_node(cx, key_ty, mode);
    if mode.is_json_codec() {
        return !plan.is_identity();
    }
    if mode.is_export_checked_in() {
        return match plan {
            MarshalPlan::Identity => false,
            MarshalPlan::EnumNiche { payload_ty, .. } => {
                needs_conversion_inner(cx, payload_ty, mode, visited)
            }
            _ => true,
        };
    }
    match plan {
        MarshalPlan::Identity => false,
        MarshalPlan::StrRef
        | MarshalPlan::String { .. }
        | MarshalPlan::Vec { .. }
        | MarshalPlan::Box(_)
        | MarshalPlan::Option(_)
        | MarshalPlan::Slice { .. }
        | MarshalPlan::MapEntries(_)
        | MarshalPlan::SetEntries(_)
        | MarshalPlan::StdHashMap(_)
        | MarshalPlan::StdHashSet(_)
        | MarshalPlan::HostHashMap(_)
        | MarshalPlan::HostHashSet(_)
        | MarshalPlan::EnumFieldless { .. }
        | MarshalPlan::EnumCodec { .. }
        | MarshalPlan::CodecUnit
        | MarshalPlan::CodecBool
        | MarshalPlan::CodecInt { .. }
        | MarshalPlan::CodecBigInt { .. }
        | MarshalPlan::CodecFloat { .. }
        | MarshalPlan::F32Narrow
        | MarshalPlan::CodecChar
        | MarshalPlan::CodecHostCheck(_) => true,
        MarshalPlan::Tuple(elems) => {
            (!elems.is_empty() && mode.dir() == Dir::RustToJs)
                || elems
                    .iter()
                    .any(|&elem| needs_conversion_inner(cx, elem, mode, visited))
        }
        MarshalPlan::Array { elem_ty, .. } => {
            mode.dir() == Dir::RustToJs || needs_conversion_inner(cx, elem_ty, mode, visited)
        }
        MarshalPlan::Struct { ty, fields } => {
            has_export_schema(cx, ty)
                || is_tuple_fields(cx, ty, 0, fields)
                || fields.iter().enumerate().any(|(idx, f)| {
                    !field_schema(cx, ty, 0, idx as u32).is_omit()
                        && needs_conversion_inner(cx, f.ty, mode, visited)
                })
        }
        MarshalPlan::EnumNiche { payload_ty, .. } => {
            needs_conversion_inner(cx, payload_ty, mode, visited)
        }
        MarshalPlan::EnumTagged {
            ty,
            variants,
            js_tag,
            ..
        } => {
            js_tag != value::TAG
                || has_export_schema(cx, ty)
                || variants.iter().enumerate().any(|(v_idx, v)| {
                    v.fields.iter().enumerate().any(|(f_idx, f)| {
                        !field_schema(cx, ty, v_idx as u32, f_idx as u32).is_omit()
                            && needs_conversion_inner(cx, f.ty, mode, visited)
                    })
                })
        }
    }
}

fn int_type_label(interns: &Interns, name: Option<StrId>, signed: bool, bits: u32) -> &'static str {
    if let Some(raw) = name.and_then(|id| interns.str(id)) {
        if raw == "isize" {
            return "isize";
        }
        if raw == "usize" {
            return "usize";
        }
    }
    match (signed, bits) {
        (true, 8) => "i8",
        (true, 16) => "i16",
        (true, 32) => "i32",
        (false, 8) => "u8",
        (false, 16) => "u16",
        _ => "u32",
    }
}

/// Single-node structural classifier for a canonicalized type `key_ty`.
///
/// For leaf and built-in boundary types this directly determines whether conversion occurs; for
/// compound containers (`Tuple`, `Array`, `Struct`, `EnumNiche`, `EnumTagged`) callers combine
/// this with cycle-safe reachability ([`needs_conversion`]) via [`classify`].
fn classify_node<'a>(cx: &'a BoundaryCx<'a>, key_ty: TypeId, mode: ConvertMode) -> MarshalPlan<'a> {
    if mode.is_export() && cx.table.is_zst(key_ty) {
        return MarshalPlan::Identity;
    }
    let Some(desc) = cx.table.get(key_ty) else {
        return MarshalPlan::Identity;
    };
    match desc.boundary_kind() {
        BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries => {
            return map_entries_info(cx.table, key_ty)
                .map_or(MarshalPlan::Identity, MarshalPlan::MapEntries);
        }
        BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries => {
            return set_entries_info(cx.table, key_ty)
                .map_or(MarshalPlan::Identity, MarshalPlan::SetEntries);
        }
        BoundaryKind::HostHashMap => {
            return mires_js_hashmap_info(cx.table, key_ty)
                .map_or(MarshalPlan::Identity, MarshalPlan::HostHashMap);
        }
        BoundaryKind::HostHashSet => {
            return mires_js_hashset_info(cx.table, key_ty)
                .map_or(MarshalPlan::Identity, MarshalPlan::HostHashSet);
        }
        BoundaryKind::StdHashMap => {
            if mode.dir() == Dir::RustToJs {
                if let Some(info) = std_hashmap_info(cx.table, cx.interns, key_ty) {
                    return MarshalPlan::StdHashMap(info);
                }
            }
            return MarshalPlan::Identity;
        }
        BoundaryKind::StdHashSet => {
            if mode.dir() == Dir::RustToJs {
                if let Some(info) = std_hashset_info(cx.table, cx.interns, key_ty) {
                    return MarshalPlan::StdHashSet(info);
                }
            }
            return MarshalPlan::Identity;
        }
        BoundaryKind::String => return MarshalPlan::String { ty: key_ty },
        BoundaryKind::Vec => {
            return vec_elem_and_global(cx.table, key_ty).map_or(
                MarshalPlan::Identity,
                |(elem_ty, is_global)| MarshalPlan::Vec {
                    ty: key_ty,
                    elem_ty,
                    is_global,
                },
            );
        }
        BoundaryKind::Box => {
            return box_info(cx.table, key_ty).map_or(MarshalPlan::Identity, MarshalPlan::Box);
        }
        BoundaryKind::Option => {
            return option_info(cx.table, cx.interns, key_ty)
                .map_or(MarshalPlan::Identity, MarshalPlan::Option);
        }
        BoundaryKind::JsString => {
            return if mode.checks_js_inputs() {
                MarshalPlan::CodecHostCheck(CodecHostKind::String)
            } else {
                MarshalPlan::Identity
            };
        }
        BoundaryKind::JsObject => {
            return if mode.checks_js_inputs() {
                MarshalPlan::CodecHostCheck(CodecHostKind::Object)
            } else {
                MarshalPlan::Identity
            };
        }
        BoundaryKind::JsArray => {
            return if mode.checks_js_inputs() {
                MarshalPlan::CodecHostCheck(CodecHostKind::Array)
            } else {
                MarshalPlan::Identity
            };
        }
        BoundaryKind::JsUint8Array => {
            return if mode.is_export_checked_in() {
                MarshalPlan::CodecHostCheck(CodecHostKind::Uint8Array)
            } else {
                MarshalPlan::Identity
            };
        }
        // `DisposableCallback<Args, Ret>` and `JsCallback<Args, Ret>` are `#[repr(transparent)]`
        // host function handles, crossing the boundary identically to a callable JS function.
        BoundaryKind::JsFn | BoundaryKind::DisposableCallback | BoundaryKind::JsCallback => {
            return if mode.is_export_checked_in() {
                MarshalPlan::CodecHostCheck(CodecHostKind::Fn)
            } else {
                MarshalPlan::Identity
            };
        }
        BoundaryKind::BTreeMap
        | BoundaryKind::BTreeSet
        | BoundaryKind::HostAny
        | BoundaryKind::Promise
        | BoundaryKind::TypedPromise
        | BoundaryKind::Opaque
        | BoundaryKind::HostBox => return MarshalPlan::Identity,
        BoundaryKind::None | BoundaryKind::Result => {}
    }
    if desc.boundary() == PinnedBoundary::Host || desc.js.crosses_transparent_union {
        return MarshalPlan::Identity;
    }
    match &desc.kind {
        TypeKind::Bool if mode.checks_js_inputs() => MarshalPlan::CodecBool,
        TypeKind::Char => MarshalPlan::CodecChar,
        TypeKind::Integer { signed, width }
            if mode.is_json_codec() || mode.is_export_checked_in() =>
        {
            let bits = width.bits();
            if bits > 32 {
                MarshalPlan::CodecBigInt {
                    signed: *signed,
                    bits,
                }
            } else if mode.dir() == Dir::JsToRust {
                MarshalPlan::CodecInt {
                    signed: *signed,
                    bits,
                    type_label: int_type_label(cx.interns, desc.name, *signed, bits),
                }
            } else {
                MarshalPlan::Identity
            }
        }
        TypeKind::Float(width) if mode.checks_js_inputs() => {
            MarshalPlan::CodecFloat { bits: width.bits() }
        }
        TypeKind::Float(FloatWidth::F32) if mode.dir() == Dir::JsToRust => MarshalPlan::F32Narrow,
        TypeKind::Reference {
            pointee,
            mutable: false,
        } => match cx.table.pointer_form(key_ty) {
            Some(PointerForm::FatSlice) => {
                match cx.table.get(cx.table.peeled(*pointee)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(elem)) => MarshalPlan::Slice { elem_ty: *elem },
                    _ => MarshalPlan::Identity,
                }
            }
            Some(PointerForm::Str) => MarshalPlan::StrRef,
            _ => MarshalPlan::Identity,
        },
        TypeKind::Tuple(elems) => {
            if elems.is_empty() {
                if mode.is_json_codec() {
                    MarshalPlan::CodecUnit
                } else {
                    MarshalPlan::Identity
                }
            } else {
                MarshalPlan::Tuple(elems)
            }
        }
        TypeKind::Array { element, length } => MarshalPlan::Array {
            elem_ty: *element,
            length: *length,
        },
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            if !fields.is_empty() {
                MarshalPlan::Struct {
                    ty: key_ty,
                    fields: fields.as_slice(),
                }
            } else if mode.is_json_codec() {
                MarshalPlan::CodecUnit
            } else {
                MarshalPlan::Identity
            }
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => classify_enum_node(cx, key_ty, variants.as_slice(), mode),
        _ if mode.is_json_codec() && cx.table.is_zst(key_ty) => MarshalPlan::CodecUnit,
        _ => MarshalPlan::Identity,
    }
}

fn classify_enum_node<'a>(
    cx: &'a BoundaryCx<'a>,
    key_ty: TypeId,
    variants: &'a [VariantDescriptor],
    mode: ConvertMode,
) -> MarshalPlan<'a> {
    let custom_tag = cx
        .table
        .get(key_ty)
        .and_then(|d| d.tag_key())
        .and_then(|id| cx.interns.str(id))
        .filter(|tag| !tag.is_empty());
    let repr = cx.table.enum_repr(key_ty);
    if matches!(
        repr,
        Some(EnumRepr::Wire(
            mires_object::jir::types::WireEnumRepr::State
        ))
    ) {
        return MarshalPlan::Identity;
    }
    if mode.is_json_codec() {
        return MarshalPlan::EnumCodec {
            ty: key_ty,
            repr,
            variants,
            tag_key: custom_tag,
        };
    }
    let Some(repr) = repr else {
        return MarshalPlan::Identity;
    };
    let has_schema = has_export_schema(cx, key_ty);
    match repr {
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::State)
        | EnumRepr::Specialized(
            mires_object::jir::types::SpecializedEnumRepr::ErrBox { .. }
            | mires_object::jir::types::SpecializedEnumRepr::TypeofUnion(_)
            | mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_),
        ) => MarshalPlan::Identity,
        EnumRepr::Wire(
            mires_object::jir::types::WireEnumRepr::Number { .. }
            | mires_object::jir::types::WireEnumRepr::Tag { fieldless: true },
        )
        | EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
            fieldless: true,
        }) => {
            if has_schema || custom_tag.is_some() || mode.is_export_checked_in() {
                MarshalPlan::EnumFieldless {
                    ty: key_ty,
                    repr,
                    variants,
                    js_tag: custom_tag,
                }
            } else {
                MarshalPlan::Identity
            }
        }
        EnumRepr::Specialized(
            mires_object::jir::types::SpecializedEnumRepr::NullNiche { .. }
            | mires_object::jir::types::SpecializedEnumRepr::SentinelNiche { .. }
            | mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. },
        ) => {
            if has_schema || custom_tag.is_some() {
                return MarshalPlan::EnumTagged {
                    ty: key_ty,
                    repr,
                    variants,
                    js_tag: custom_tag.unwrap_or(value::TAG),
                };
            }
            let Some((_, some_variant, some_field)) = repr.niche_variants() else {
                return MarshalPlan::Identity;
            };
            let Some(payload_ty) = variants
                .get(some_variant.as_usize())
                .and_then(|v| v.fields.get(some_field))
                .map(|f| f.ty)
            else {
                return MarshalPlan::Identity;
            };
            MarshalPlan::EnumNiche { repr, payload_ty }
        }
        EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false })
        | EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
            fieldless: false,
        }) => MarshalPlan::EnumTagged {
            ty: key_ty,
            repr,
            variants,
            js_tag: custom_tag.unwrap_or(value::TAG),
        },
    }
}

/// Whether a transparent wrapper `ty` should be peeled to its inner field type.
pub(super) fn should_peel_transparent(
    cx: &BoundaryCx<'_>,
    ty: TypeId,
    desc: &TypeDescriptor,
    is_json_codec: bool,
) -> bool {
    !(has_export_schema(cx, ty)
        || (is_json_codec
            && matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                }
            )))
}

/// Peels `TypeKind::Pattern`, non-special transparent wrappers (unless carrying an `ExportSchema`
/// or a nominal struct in `JsonCodec`), and immutable `Thin` references to obtain the canonical
/// `TypeId` key for helper lookup.
pub(super) fn canonical_key_for(
    cx: &BoundaryCx<'_>,
    mut ty: TypeId,
    is_json_codec: bool,
) -> TypeId {
    let mut seen = BTreeSet::new();
    while seen.insert(ty) {
        let Some(desc) = cx.table.get(ty) else {
            break;
        };
        if desc.boundary_kind() != BoundaryKind::None
            || desc.boundary() == PinnedBoundary::Host
            || desc.js.crosses_transparent_union
        {
            break;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            ty = inner;
            continue;
        }
        if let Some(transparent) = desc.js.transparent {
            if should_peel_transparent(cx, ty, desc, is_json_codec) {
                ty = transparent.ty;
                continue;
            }
        }
        if let TypeKind::Reference {
            pointee,
            mutable: false,
        } = desc.kind
        {
            if cx.table.pointer_form(ty) == Some(PointerForm::Thin) {
                ty = pointee;
                continue;
            }
        }
        break;
    }
    ty
}

/// Whether `ty` is an ordinary user-defined nominal struct or enum (not a built-in boundary
/// container like `Box`, `Option`, `Vec`, `String`, map, or set).
pub(super) fn is_nominal_adt(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    desc.boundary_kind() == BoundaryKind::None
        && matches!(
            desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                ..
            }
        )
}

pub(super) fn is_u8_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        })
    )
}

pub(super) fn is_str_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Str) => true,
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) => {
            table.pointer_form(peeled) == Some(PointerForm::Str)
                || matches!(
                    table.get(table.peeled(*pointee)).map(|d| &d.kind),
                    Some(TypeKind::Str)
                )
        }
        _ => false,
    }
}

pub(super) fn is_string_key_ty(table: &TypeTable, ty: TypeId) -> bool {
    is_string_ty(table, ty) || is_str_ref_ty(table, ty)
}

fn is_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(ty)
        .is_some_and(|desc| desc.boundary_kind() == BoundaryKind::String)
}

fn struct_adt_args(
    table: &TypeTable,
    ty: TypeId,
    expected_args: usize,
) -> Option<(&TypeDescriptor, &[TypeId])> {
    let desc = table.get(ty)?;
    let TypeKind::Adt {
        args,
        kind: AdtKind::Struct { .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    (args.len() == expected_args).then_some((desc, args.as_slice()))
}

fn enum_variants_and_repr(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(TypeId, &TypeDescriptor, &[VariantDescriptor], EnumRepr)> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    let repr = table.enum_repr(peeled)?;
    Some((peeled, desc, variants.as_slice(), repr))
}

fn find_field_by_name<'a>(
    interns: &Interns,
    fields: &'a [FieldDescriptor],
    name: &str,
) -> Option<&'a FieldDescriptor> {
    fields
        .iter()
        .find(|f| field_key_str(interns, f.key).as_deref() == Some(name))
}

fn map_entries_info(table: &TypeTable, ty: TypeId) -> Option<MapEntriesInfo> {
    let (desc, args) = struct_adt_args(table, ty, 2)?;
    if !matches!(
        desc.boundary_kind(),
        BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries
    ) {
        return None;
    }
    let transparent = desc.js.transparent?;
    let (pair_ty, is_global) = vec_elem_and_global(table, transparent.ty)?;
    Some(MapEntriesInfo {
        vec_ty: transparent.ty,
        pair_ty,
        key_ty: args[0],
        val_ty: args[1],
        is_global,
    })
}

fn set_entries_info(table: &TypeTable, ty: TypeId) -> Option<SetEntriesInfo> {
    let (desc, args) = struct_adt_args(table, ty, 1)?;
    if !matches!(
        desc.boundary_kind(),
        BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries
    ) {
        return None;
    }
    let transparent = desc.js.transparent?;
    let (elem_ty, is_global) = vec_elem_and_global(table, transparent.ty)?;
    let _ = args;
    Some(SetEntriesInfo {
        vec_ty: transparent.ty,
        elem_ty,
        is_global,
    })
}

fn box_info(table: &TypeTable, ty: TypeId) -> Option<BoxInfo> {
    let desc = table.get(ty)?;
    if desc.boundary_kind() != BoundaryKind::Box || desc.allocator() == AllocatorIdentity::Custom {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let inner_ty = *args.first()?;
    let inner_desc = table.get(inner_ty)?;
    if !inner_desc.layout.is_sized() {
        return None;
    }
    let is_zst = inner_desc.layout.is_zst();
    let elem_size = inner_desc.layout.size().unwrap_or(1).max(1);
    let elem_align = inner_desc.layout.align().unwrap_or(1).max(1);
    let array_len = match table.get(table.peeled(inner_ty)).map(|d| &d.kind) {
        Some(TypeKind::Array { length, .. }) => Some(*length),
        _ => None,
    };
    Some(BoxInfo {
        inner_ty,
        is_zst,
        elem_size,
        elem_align,
        array_len,
    })
}

fn mires_js_hashmap_info(table: &TypeTable, ty: TypeId) -> Option<MiresJsHashMapInfo> {
    let (desc, args) = struct_adt_args(table, ty, 2)?;
    if desc.boundary_kind() != BoundaryKind::HostHashMap {
        return None;
    }
    Some(MiresJsHashMapInfo {
        key_ty: args[0],
        val_ty: args[1],
    })
}

fn mires_js_hashset_info(table: &TypeTable, ty: TypeId) -> Option<MiresJsHashSetInfo> {
    let (desc, args) = struct_adt_args(table, ty, 1)?;
    if desc.boundary_kind() != BoundaryKind::HostHashSet {
        return None;
    }
    Some(MiresJsHashSetInfo { elem_ty: args[0] })
}

fn std_hashmap_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<StdHashMapInfo> {
    let peeled = table.peeled(ty);
    if table.get(peeled)?.boundary_kind() != BoundaryKind::StdHashMap {
        return None;
    }
    let fields = struct_fields(table, peeled)?;
    let keys = find_field_by_name(interns, fields, "keys")?;
    let vals = find_field_by_name(interns, fields, "vals")?;
    find_field_by_name(interns, fields, "ctrl")?;
    find_field_by_name(interns, fields, "tombstones")?;
    let (key_ty, keys_is_global) = vec_elem_and_global(table, keys.ty)?;
    let (val_ty, vals_is_global) = vec_elem_and_global(table, vals.ty)?;
    Some(StdHashMapInfo {
        keys_field_key: keys.key,
        keys_vec_ty: keys.ty,
        keys_is_global,
        key_ty,
        vals_field_key: vals.key,
        vals_vec_ty: vals.ty,
        vals_is_global,
        val_ty,
    })
}

fn std_hashset_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<StdHashSetInfo> {
    let peeled = table.peeled(ty);
    if table.get(peeled)?.boundary_kind() != BoundaryKind::StdHashSet {
        return None;
    }
    let fields = struct_fields(table, peeled)?;
    let map_field = find_field_by_name(interns, fields, "map")
        .or_else(|| fields.iter().find(|f| !table.is_zst(f.ty)))?;
    let map = std_hashmap_info(table, interns, map_field.ty)?;
    Some(StdHashSetInfo {
        map_field_key: map_field.key,
        map,
    })
}

/// Avoid scanning the entire type table for each map value type.
pub(super) struct MapEntryOptionIndex {
    map_entry: BTreeMap<TypeId, OptionInfo>,
    fallback: BTreeMap<TypeId, OptionInfo>,
}

impl MapEntryOptionIndex {
    pub(super) fn build(table: &TypeTable, interns: &Interns) -> Self {
        let mut map_entry = BTreeMap::new();
        let mut fallback = BTreeMap::new();
        for desc in table.iter() {
            if desc.boundary() == PinnedBoundary::Host {
                if let TypeKind::Adt {
                    args,
                    kind: AdtKind::Struct { name, fields, .. },
                    ..
                } = &desc.kind
                {
                    if let Some(&val_ty) = args.first() {
                        if interns.str(*name) == Some("MapEntry")
                            && !map_entry.contains_key(&val_ty)
                        {
                            if let Some(opt) =
                                find_field_by_name(interns, fields.as_slice(), "value")
                                    .and_then(|f| option_info(table, interns, f.ty))
                            {
                                map_entry.insert(val_ty, opt);
                            }
                        }
                    }
                }
            }
            if let Some(opt) = option_info(table, interns, desc.id) {
                fallback.entry(opt.inner_ty).or_insert(opt);
            }
        }
        Self {
            map_entry,
            fallback,
        }
    }

    pub(super) fn get(&self, val_ty: TypeId) -> Option<OptionInfo> {
        self.map_entry
            .get(&val_ty)
            .or_else(|| self.fallback.get(&val_ty))
            .copied()
    }
}

fn vec_elem_and_global(table: &TypeTable, ty: TypeId) -> Option<(TypeId, bool)> {
    let desc = table.get(ty)?;
    if desc.boundary_kind() != BoundaryKind::Vec || desc.allocator() == AllocatorIdentity::Custom {
        return None;
    }
    let TypeKind::Adt { args, .. } = &desc.kind else {
        return None;
    };
    let elem = *args.first()?;
    Some((elem, desc.allocator() == AllocatorIdentity::Global))
}

pub(super) fn option_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<OptionInfo> {
    let (peeled, desc, variants, repr) = enum_variants_and_repr(table, ty)?;
    if desc.boundary_kind() != BoundaryKind::Option || variants.len() != 2 {
        return None;
    }
    let mut none_idx = None;
    let mut some_idx = None;
    for (idx, variant) in variants.iter().enumerate() {
        match interns.str(variant.name) {
            Some("None") if variant.fields.is_empty() => none_idx = Some(idx as u32),
            Some("Some") if variant.fields.len() == 1 => some_idx = Some(idx as u32),
            _ => return None,
        }
    }
    let (none_idx, some_idx) = (none_idx?, some_idx?);
    let some_field = variants[some_idx as usize].fields.first()?;
    Some(OptionInfo {
        ty: peeled,
        none_idx,
        some_idx,
        some_field_key: some_field.key,
        inner_ty: some_field.ty,
        repr,
    })
}

pub(super) fn result_info(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<ResultInfo> {
    let (peeled, desc, variants, repr) = enum_variants_and_repr(table, ty)?;
    if desc.boundary_kind() != BoundaryKind::Result || variants.len() != 2 {
        return None;
    }
    let (ok_idx, err_idx) = match desc.result_ok_variant() {
        Some(mires_object::jir::types::VariantIdx(0)) => (0u32, 1u32),
        Some(mires_object::jir::types::VariantIdx(1)) => (1u32, 0u32),
        _ => match (interns.str(variants[0].name), interns.str(variants[1].name)) {
            (Some("Ok"), Some("Err")) => (0u32, 1u32),
            (Some("Err"), Some("Ok")) => (1u32, 0u32),
            _ => return None,
        },
    };
    let ok_field = variants[ok_idx as usize].fields.first()?;
    let err_field = variants[err_idx as usize].fields.first()?;
    Some(ResultInfo {
        ty: peeled,
        ok_idx,
        err_idx,
        ok_field_key: ok_field.key,
        ok_ty: ok_field.ty,
        err_field_key: err_field.key,
        err_ty: err_field.ty,
        repr,
    })
}

pub(super) fn struct_fields(table: &TypeTable, ty: TypeId) -> Option<&[FieldDescriptor]> {
    table.struct_fields(table.peeled(ty))
}

pub(super) fn field_key_str(interns: &Interns, key: FieldKey) -> Option<String> {
    match key {
        FieldKey::Name(id) => interns.str(id).map(str::to_owned),
        FieldKey::Index(i) => Some(format!("_{i}")),
        FieldKey::Transparent => None,
    }
}

/// Extracts `(vec_field_key, vec_ty, extra_zst_keys)` from an `alloc::string::String` descriptor.
pub(super) fn string_vec_field(
    table: &TypeTable,
    interns: &Interns,
    str_ty: TypeId,
) -> (String, Option<TypeId>, Vec<String>) {
    if let Some(fields) = struct_fields(table, str_ty) {
        let mut vec_field = None;
        let mut extras = Vec::new();
        for f in fields {
            let Some(name) = field_key_str(interns, f.key) else {
                continue;
            };
            if vec_field.is_none() && (name == "vec" || !table.is_zst(f.ty)) {
                vec_field = Some((name, f.ty));
            } else {
                extras.push(name);
            }
        }
        if let Some((name, vec_ty)) = vec_field {
            return (name, Some(vec_ty), extras);
        }
    }
    ("vec".to_owned(), None, Vec::new())
}

/// Inspects a `Vec<T>` type descriptor to discover the exact field keys of `Vec`, `RawVec`, and
/// `RawVecInner`, falling back to standard `alloc` names when simplified descriptors are used.
pub(super) fn raw_vec_layout(table: &TypeTable, interns: &Interns, vec_ty: TypeId) -> RawVecLayout {
    let default = || RawVecLayout {
        buf_key: "buf".to_owned(),
        len_key: "len".to_owned(),
        vec_extra_keys: Vec::new(),
        inner_key: Some("inner".to_owned()),
        raw_extra_keys: vec!["_marker".to_owned()],
        ptr_key: "ptr".to_owned(),
        cap_key: "cap".to_owned(),
        inner_extra_keys: vec!["alloc".to_owned()],
    };
    let Some(vec_fields) = struct_fields(table, vec_ty) else {
        return default();
    };
    let mut buf_field = None;
    let mut len_key = None;
    let mut vec_extra_keys = Vec::new();
    for field in vec_fields {
        let Some(name) = field_key_str(interns, field.key) else {
            continue;
        };
        if name == "len" {
            len_key = Some(name);
        } else if name == "buf" {
            buf_field = Some((name, field.ty));
        } else {
            vec_extra_keys.push(name);
        }
    }
    let (Some((buf_key, buf_ty)), Some(len_key)) = (buf_field, len_key) else {
        return default();
    };
    let Some(raw_fields) = struct_fields(table, buf_ty) else {
        return default();
    };
    // Check whether `RawVec` directly holds `{ ptr, cap }` or wraps `inner: RawVecInner`.
    if find_field_by_name(interns, raw_fields, "ptr").is_some() {
        let (ptr_key, cap_key, inner_extra_keys) = extract_ptr_cap_keys(interns, raw_fields);
        return RawVecLayout {
            buf_key,
            len_key,
            vec_extra_keys,
            inner_key: None,
            raw_extra_keys: Vec::new(),
            ptr_key,
            cap_key,
            inner_extra_keys,
        };
    }
    let mut inner_field = None;
    let mut raw_extra_keys = Vec::new();
    for f in raw_fields {
        let Some(name) = field_key_str(interns, f.key) else {
            continue;
        };
        if name == "inner" {
            inner_field = Some((name, f.ty));
        } else {
            raw_extra_keys.push(name);
        }
    }
    let Some((inner_key, inner_ty)) = inner_field else {
        return default();
    };
    let (ptr_key, cap_key, inner_extra_keys) = struct_fields(table, inner_ty)
        .map(|fields| extract_ptr_cap_keys(interns, fields))
        .unwrap_or_else(|| ("ptr".to_owned(), "cap".to_owned(), Vec::new()));
    RawVecLayout {
        buf_key,
        len_key,
        vec_extra_keys,
        inner_key: Some(inner_key),
        raw_extra_keys,
        ptr_key,
        cap_key,
        inner_extra_keys,
    }
}

fn extract_ptr_cap_keys(
    interns: &Interns,
    fields: &[FieldDescriptor],
) -> (String, String, Vec<String>) {
    let mut ptr_key = "ptr".to_owned();
    let mut cap_key = "cap".to_owned();
    let mut extra_keys = Vec::new();
    for f in fields {
        let Some(name) = field_key_str(interns, f.key) else {
            continue;
        };
        if name == "ptr" {
            ptr_key = name;
        } else if name == "cap" {
            cap_key = name;
        } else {
            extra_keys.push(name);
        }
    }
    (ptr_key, cap_key, extra_keys)
}

impl RawVecLayout {
    pub(super) fn build_object(&self, ptr: Expr, cap: Expr, len: Expr) -> Expr {
        let mut inner_entries = vec![(self.ptr_key.clone(), ptr), (self.cap_key.clone(), cap)];
        for key in &self.inner_extra_keys {
            inner_entries.push((key.clone(), jsast::undefined()));
        }
        let inner_obj = jsast::object(inner_entries);
        let buf_obj = match &self.inner_key {
            Some(inner_key) => {
                let mut raw_entries = vec![(inner_key.clone(), inner_obj)];
                for key in &self.raw_extra_keys {
                    raw_entries.push((key.clone(), jsast::undefined()));
                }
                jsast::object(raw_entries)
            }
            None => inner_obj,
        };
        let mut vec_entries = vec![(self.buf_key.clone(), buf_obj), (self.len_key.clone(), len)];
        for key in &self.vec_extra_keys {
            vec_entries.push((key.clone(), jsast::undefined()));
        }
        jsast::object(vec_entries)
    }

    pub(super) fn ptr_expr(&self, vec_expr: Expr) -> Expr {
        let buf = jsast::member(vec_expr, self.buf_key.clone());
        let inner = match &self.inner_key {
            Some(inner_key) => jsast::member(buf, inner_key.clone()),
            None => buf,
        };
        jsast::member(inner, self.ptr_key.clone())
    }

    pub(super) fn len_expr(&self, vec_expr: Expr) -> Expr {
        jsast::member(vec_expr, self.len_key.clone())
    }
}

/// A type alias can hide a collection from the procedural macro. Passing this value through
/// unchanged would expose a JS object to Rust code expecting a hash table or B-tree.
pub(crate) fn missing_entry_carrier(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<&'static str> {
    let input = option_info(table, interns, ty).map_or(ty, |opt| opt.inner_ty);
    match table.get(input)?.boundary_kind() {
        BoundaryKind::StdHashMap => Some("HashMap"),
        BoundaryKind::StdHashSet => Some("HashSet"),
        BoundaryKind::BTreeMap => Some("BTreeMap"),
        BoundaryKind::BTreeSet => Some("BTreeSet"),
        _ => None,
    }
}

/// Validates an incoming JS->Rust value passed to `marshal_from_js` (such as a React prop),
/// catching both aliased top-level std collections that bypassed the proc-macro entry-vector
/// rewrite and nested/unsupported types (`HashMap`/`BTreeMap`/`&mut T`/raw pointers/etc.).
pub(crate) fn check_marshal_input_ty(cx: &BoundaryCx<'_>, ty: TypeId) -> Option<String> {
    if let Some(collection) = missing_entry_carrier(cx.table, cx.interns, ty) {
        return Some(format!(
            "cannot decode a JS value directly into `{collection}`; spell out the collection \
             type on a component prop or decode an entry vector and collect it in Rust"
        ));
    }
    let mut visited = BTreeSet::new();
    check_nested_collection_ty(cx, ty, Dir::JsToRust, &mut visited)
}

/// Validates an outgoing Rust->JS value passed to `BodySemantic::JsExportOut` (`#[js_export]
/// async fn` and async class method returns), matching the return checks performed on sync
/// `#[js_export]` signatures.
pub(crate) fn check_export_out_ty(cx: &BoundaryCx<'_>, value_ty: TypeId) -> Option<String> {
    let mut visited = BTreeSet::new();
    match classify_return(cx, value_ty) {
        ReturnPlan::Result(res) => {
            check_nested_collection_ty(cx, res.ok_ty, Dir::RustToJs, &mut visited)
                .or_else(|| check_nested_collection_ty(cx, res.err_ty, Dir::RustToJs, &mut visited))
        }
        ReturnPlan::Zst => None,
        ReturnPlan::Value(ret_ty) => {
            check_nested_collection_ty(cx, ret_ty, Dir::RustToJs, &mut visited)
        }
    }
}

/// Validates an outgoing Rust->JS value passed to `BodySemantic::JsMarshalToJs`
/// (`mires::marshal_to_js` / `mires::marshal_to_json`), rejecting unsupported boundary types
/// (`&mut T`, `BTreeMap`/`BTreeSet`, raw pointers, `Rc`/`RefCell`, etc.) before lowering.
pub(crate) fn check_marshal_output_ty(cx: &BoundaryCx<'_>, value_ty: TypeId) -> Option<String> {
    let mut visited = BTreeSet::new();
    check_nested_collection_ty(cx, value_ty, Dir::RustToJs, &mut visited)
}

/// Inspects a `#[js_export]` signature for nested `BTreeMap`/`BTreeSet` or incoming nested
/// `std::collections::HashMap`/`HashSet` types that cannot be marshaled in place and would
/// otherwise silently leak internal Rust collection layouts across the JS boundary.
pub(crate) fn find_unsupported_nested_collection(
    cx: &BoundaryCx<'_>,
    sig: &mires_object::jir::semantic::Signature,
) -> Option<String> {
    let mut visited = BTreeSet::new();
    for &arg_ty in &sig.arguments {
        if let Some(msg) = check_nested_collection_ty(cx, arg_ty, Dir::JsToRust, &mut visited) {
            return Some(msg);
        }
    }
    visited.clear();
    match classify_return(cx, sig.result) {
        ReturnPlan::Result(res) => {
            if let Some(msg) =
                check_nested_collection_ty(cx, res.ok_ty, Dir::RustToJs, &mut visited)
            {
                return Some(msg);
            }
            check_nested_collection_ty(cx, res.err_ty, Dir::RustToJs, &mut visited)
        }
        ReturnPlan::Zst => None,
        ReturnPlan::Value(ret_ty) => {
            check_nested_collection_ty(cx, ret_ty, Dir::RustToJs, &mut visited)
        }
    }
}

enum UnsupportedBoundaryReason {
    TraitObject,
    FnPtr,
    Value(&'static str),
}

fn unsupported_boundary_type_reason(
    cx: &BoundaryCx<'_>,
    desc: &TypeDescriptor,
) -> Option<UnsupportedBoundaryReason> {
    use mires_object::jir::types::{NominalAbi, RepresentationCandidate};

    match &desc.kind {
        TypeKind::Dynamic { .. } => return Some(UnsupportedBoundaryReason::TraitObject),
        TypeKind::FnPtr { .. } => return Some(UnsupportedBoundaryReason::FnPtr),
        TypeKind::RawPointer { .. } => {
            return Some(UnsupportedBoundaryReason::Value(
                "raw pointer (`*const T` / `*mut T`)",
            ));
        }
        TypeKind::Adt {
            kind: AdtKind::Union { .. },
            ..
        } if !desc.js.crosses_transparent_union => {
            return Some(UnsupportedBoundaryReason::Value("Rust `union`"));
        }
        _ => {}
    }

    match desc.candidate() {
        RepresentationCandidate::Rc => return Some(UnsupportedBoundaryReason::Value("`Rc<T>`")),
        RepresentationCandidate::Arc => return Some(UnsupportedBoundaryReason::Value("`Arc<T>`")),
        RepresentationCandidate::RefCell => {
            return Some(UnsupportedBoundaryReason::Value("`RefCell<T>`"));
        }
        RepresentationCandidate::RefCellRef => {
            return Some(UnsupportedBoundaryReason::Value("`Ref<T>`"));
        }
        RepresentationCandidate::RefCellRefMut => {
            return Some(UnsupportedBoundaryReason::Value("`RefMut<T>`"));
        }
        RepresentationCandidate::Mutex => {
            return Some(UnsupportedBoundaryReason::Value("`Mutex<T>`"));
        }
        RepresentationCandidate::MutexGuard => {
            return Some(UnsupportedBoundaryReason::Value("`MutexGuard<T>`"));
        }
        RepresentationCandidate::RwLock => {
            return Some(UnsupportedBoundaryReason::Value("`RwLock<T>`"));
        }
        RepresentationCandidate::RwLockReadGuard => {
            return Some(UnsupportedBoundaryReason::Value("`RwLockReadGuard<T>`"));
        }
        RepresentationCandidate::RwLockWriteGuard => {
            return Some(UnsupportedBoundaryReason::Value("`RwLockWriteGuard<T>`"));
        }
        _ => {}
    }

    if let TypeKind::Adt {
        kind: AdtKind::Struct { name, fields, .. },
        ..
    } = &desc.kind
    {
        if let Some(short_name) = cx.interns.str(*name) {
            if desc.abi() == NominalAbi::Transparent
                && matches!(
                    short_name,
                    "UnsafeCell" | "Cell" | "SyncUnsafeCell" | "NonNull" | "Unique"
                )
            {
                return Some(UnsupportedBoundaryReason::Value(match short_name {
                    "UnsafeCell" => "`UnsafeCell<T>`",
                    "Cell" => "`Cell<T>`",
                    "SyncUnsafeCell" => "`SyncUnsafeCell<T>`",
                    "NonNull" => "`NonNull<T>`",
                    _ => "`Unique<T>`",
                }));
            }
            if let Some(full_name) = desc.name.and_then(|id| cx.interns.str(id)) {
                if (full_name.starts_with("core::")
                    || full_name.starts_with("alloc::")
                    || full_name.starts_with("std::")
                    || full_name.starts_with("mires_std::"))
                    && matches!(
                        short_name,
                        "Rc" | "Arc"
                            | "Weak"
                            | "RefCell"
                            | "Cell"
                            | "UnsafeCell"
                            | "SyncUnsafeCell"
                            | "NonNull"
                            | "Unique"
                            | "Mutex"
                            | "RwLock"
                            | "OnceCell"
                            | "LazyCell"
                            | "OnceLock"
                            | "LazyLock"
                    )
                {
                    return Some(UnsupportedBoundaryReason::Value(
                        "std/core interior-mutability or shared-ownership type",
                    ));
                }
            }
            // Reject internal pointer-plus-PhantomData wrappers (e.g. `NonNull`/`Unique`-shaped
            // structs whose only non-ZST field is a raw pointer).
            let mut has_raw_ptr = false;
            let mut has_other_non_zst = false;
            for field in fields {
                if cx.table.is_zst(field.ty) {
                    continue;
                }
                if matches!(
                    cx.table.get(field.ty).map(|d| &d.kind),
                    Some(TypeKind::RawPointer { .. })
                ) {
                    has_raw_ptr = true;
                } else {
                    has_other_non_zst = true;
                }
            }
            if has_raw_ptr && !has_other_non_zst {
                return Some(UnsupportedBoundaryReason::Value(
                    "internal raw-pointer wrapper",
                ));
            }
        }
    }

    None
}

fn format_unsupported_boundary_error(reason: UnsupportedBoundaryReason) -> String {
    match reason {
        UnsupportedBoundaryReason::TraitObject => {
            "cannot marshal trait object (`dyn Trait`) by value across a `#[js_export]` boundary; \
             wrap it in a `#[js_export]` class or `mires::HostBox<T>` instead \
             (or use `mires::JsCallback<Args, Ret>` / `mires::JsFn<Args, Ret>` for callbacks)"
                .to_owned()
        }
        UnsupportedBoundaryReason::FnPtr => {
            "cannot marshal function pointer (`fn(...)`) by value across a `#[js_export]` boundary; \
             use `mires::JsCallback<Args, Ret>` or `mires::JsFn<Args, Ret>` for callbacks \
             (or wrap it in `mires::HostBox<T>`)"
                .to_owned()
        }
        UnsupportedBoundaryReason::Value(label) => format!(
            "cannot marshal {label} by value across a `#[js_export]` boundary; \
             wrap it in a `#[js_export]` class or `mires::HostBox<T>` instead"
        ),
    }
}

fn check_nested_collection_ty(
    cx: &BoundaryCx<'_>,
    ty: TypeId,
    dir: Dir,
    visited: &mut BTreeSet<TypeId>,
) -> Option<String> {
    if !visited.insert(ty) {
        return None;
    }
    let desc = cx.table.get(ty)?;
    match (desc.boundary_kind(), dir) {
        (BoundaryKind::BTreeMap, _) => {
            return Some(
                "nested `BTreeMap` cannot be marshaled across a `#[js_export]` boundary \
                 (use `mires::collections::HashMap`, a top-level parameter/return, or `Vec<(K, V)>`)"
                    .to_owned(),
            );
        }
        (BoundaryKind::BTreeSet, _) => {
            return Some(
                "nested `BTreeSet` cannot be marshaled across a `#[js_export]` boundary \
                 (use `mires::collections::HashSet`, a top-level parameter/return, or `Vec<T>`)"
                    .to_owned(),
            );
        }
        (BoundaryKind::StdHashMap, Dir::JsToRust) => {
            return Some(
                "nested `std::collections::HashMap` cannot be marshaled from JS into Rust across a `#[js_export]` boundary \
                 (use `mires::collections::HashMap`, a top-level parameter, or `Vec<(K, V)>`)"
                    .to_owned(),
            );
        }
        (BoundaryKind::StdHashSet, Dir::JsToRust) => {
            return Some(
                "nested `std::collections::HashSet` cannot be marshaled from JS into Rust across a `#[js_export]` boundary \
                 (use `mires::collections::HashSet`, a top-level parameter, or `Vec<T>`)"
                    .to_owned(),
            );
        }
        (
            BoundaryKind::HostAny
            | BoundaryKind::Opaque
            | BoundaryKind::HostBox
            | BoundaryKind::Promise
            | BoundaryKind::TypedPromise
            | BoundaryKind::JsString
            | BoundaryKind::JsObject
            | BoundaryKind::JsArray
            | BoundaryKind::JsUint8Array
            | BoundaryKind::JsFn
            | BoundaryKind::DisposableCallback
            | BoundaryKind::JsCallback
            | BoundaryKind::String,
            _,
        ) => return None,
        (BoundaryKind::JsMapEntries | BoundaryKind::JsBTreeMapEntries, _) => {
            if let Some(info) = map_entries_info(cx.table, ty) {
                return check_nested_collection_ty(cx, info.key_ty, dir, visited)
                    .or_else(|| check_nested_collection_ty(cx, info.val_ty, dir, visited));
            }
            if let Some((_, args)) = struct_adt_args(cx.table, ty, 2) {
                return check_nested_collection_ty(cx, args[0], dir, visited)
                    .or_else(|| check_nested_collection_ty(cx, args[1], dir, visited));
            }
            return None;
        }
        (BoundaryKind::JsSetEntries | BoundaryKind::JsBTreeSetEntries, _) => {
            if let Some(info) = set_entries_info(cx.table, ty) {
                return check_nested_collection_ty(cx, info.elem_ty, dir, visited);
            }
            if let Some((_, args)) = struct_adt_args(cx.table, ty, 1) {
                return check_nested_collection_ty(cx, args[0], dir, visited);
            }
            return None;
        }
        (BoundaryKind::HostHashMap, _) => {
            if let Some(info) = mires_js_hashmap_info(cx.table, ty) {
                return check_nested_collection_ty(cx, info.key_ty, dir, visited)
                    .or_else(|| check_nested_collection_ty(cx, info.val_ty, dir, visited));
            }
            return None;
        }
        (BoundaryKind::HostHashSet, _) => {
            if let Some(info) = mires_js_hashset_info(cx.table, ty) {
                return check_nested_collection_ty(cx, info.elem_ty, dir, visited);
            }
            return None;
        }
        (BoundaryKind::StdHashMap, Dir::RustToJs) => {
            if let Some(info) = std_hashmap_info(cx.table, cx.interns, ty) {
                return check_nested_collection_ty(cx, info.key_ty, dir, visited)
                    .or_else(|| check_nested_collection_ty(cx, info.val_ty, dir, visited));
            }
            return None;
        }
        (BoundaryKind::StdHashSet, Dir::RustToJs) => {
            if let Some(info) = std_hashset_info(cx.table, cx.interns, ty) {
                return check_nested_collection_ty(cx, info.map.key_ty, dir, visited);
            }
            return None;
        }
        (BoundaryKind::Vec, _) => {
            if let Some((elem_ty, _)) = vec_elem_and_global(cx.table, ty) {
                return check_nested_collection_ty(cx, elem_ty, dir, visited);
            }
            return None;
        }
        (BoundaryKind::Box, _) => {
            if let Some(info) = box_info(cx.table, ty) {
                return check_nested_collection_ty(cx, info.inner_ty, dir, visited);
            }
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&inner_ty) = args.first() {
                    return check_nested_collection_ty(cx, inner_ty, dir, visited);
                }
            }
            return None;
        }
        (BoundaryKind::Option, _) => {
            if let Some(info) = option_info(cx.table, cx.interns, ty) {
                return check_nested_collection_ty(cx, info.inner_ty, dir, visited);
            }
            return None;
        }
        (BoundaryKind::None | BoundaryKind::Result, _) => {}
    }

    if let Some(reason) = unsupported_boundary_type_reason(cx, desc) {
        return Some(format_unsupported_boundary_error(reason));
    }

    match &desc.kind {
        TypeKind::Tuple(elems) => {
            for &elem in elems {
                if let Some(msg) = check_nested_collection_ty(cx, elem, dir, visited) {
                    return Some(msg);
                }
            }
        }
        TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
            return check_nested_collection_ty(cx, *element, dir, visited);
        }
        TypeKind::Reference { mutable: true, .. } => {
            return Some(match dir {
                Dir::JsToRust => {
                    "cannot marshal a mutable reference (`&mut T`) parameter across a `#[js_export]` \
                     boundary; take an owned value and return the updated value instead"
                        .to_owned()
                }
                Dir::RustToJs => {
                    "cannot marshal a mutable reference (`&mut T`) return value across a \
                     `#[js_export]` boundary; return an owned value or expose a class method instead"
                        .to_owned()
                }
            });
        }
        TypeKind::Reference { pointee, .. } => {
            return check_nested_collection_ty(cx, *pointee, dir, visited);
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            for field in fields {
                if let Some(msg) = check_nested_collection_ty(cx, field.ty, dir, visited) {
                    return Some(msg);
                }
            }
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            for variant in variants {
                for field in &variant.fields {
                    if let Some(msg) = check_nested_collection_ty(cx, field.ty, dir, visited) {
                        return Some(msg);
                    }
                }
            }
        }
        _ => {}
    }
    None
}
