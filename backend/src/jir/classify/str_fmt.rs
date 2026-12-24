//! `String`, `str`, `&[u8]`, and `core::fmt` / `ToString` / `FromStr` operation classification.

use rustc_attr_ir::LangItem;
use rustc_hir::def_id::DefId;
use rustc_hir::Mutability;
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_span::sym;

use mires_object::jir::semantic::StandardOperation;
use mires_object::jir::types::RepresentationCandidate;

use crate::value::typing_env;

use super::collections::is_usize_range_index;
use super::AssocCall;

/// Formatting, `Display`/`ToString`, and float `FromStr` operations.
pub(super) fn fmt_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    if call.has_trait_diag("mires_from_str")
        && name == "from_str"
        && call.is_trait_impl()
        && matches!(call.signature.inputs(), [input] if is_shared_str_ref(*input))
    {
        let self_ty = tcx.normalize_erasing_regions(
            typing_env(),
            tcx.type_of(tcx.parent(call.definition))
                .instantiate(tcx, call.arguments),
        );
        match self_ty.kind() {
            ty::Float(ty::FloatTy::F64) => return Some(StandardOperation::F64FromStr),
            ty::Float(ty::FloatTy::F32) => return Some(StandardOperation::F32FromStr),
            _ => {}
        }
    }

    let global_string_result = tcx.lang_items().string().is_some_and(
        |string| matches!(call.signature.output().kind(), ty::Adt(def, _) if def.did() == string),
    );
    if global_string_result
        && (call.has_trait_item_diag("to_string_method") || is_alloc_spec_to_string(call, name))
    {
        if let Some(display) = shared_primitive_display(call.signature.inputs()) {
            return Some(match display {
                PrimitiveDisplay::Integer => StandardOperation::IntToString,
                PrimitiveDisplay::Bool => StandardOperation::BoolToString,
                PrimitiveDisplay::Char => StandardOperation::CharToString,
                PrimitiveDisplay::F64 => StandardOperation::F64SpecToString,
            });
        }
    }

    if call.receiver == Some(RepresentationCandidate::String) {
        if call.has_diag("mires_fmt_write_fmt") {
            return Some(StandardOperation::StringFmtWriteFmt);
        }
        if call.has_trait_diag("FmtWrite") {
            return match name {
                "write_str" => Some(StandardOperation::StringFmtWriteStr),
                "write_char" => Some(StandardOperation::StringFmtWriteChar),
                _ => None,
            };
        }
    }

    None
}

pub(super) fn is_encode_utf16_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(def, _) = ty.kind() else {
        return false;
    };
    let did = def.did();
    tcx.crate_name(did.krate).as_str() == "core"
        && tcx.item_name(did).as_str() == "EncodeUtf16"
        && tcx
            .opt_parent(did)
            .filter(|&m| tcx.opt_item_name(m).is_some_and(|s| s.as_str() == "iter"))
            .and_then(|m| tcx.opt_parent(m))
            .and_then(|gp| tcx.opt_item_name(gp))
            .is_some_and(|s| s.as_str() == "str")
}

pub(super) fn is_str_chars_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(def, _) = ty.kind() else {
        return false;
    };
    let did = def.did();
    tcx.crate_name(did.krate).as_str() == "core"
        && tcx.item_name(did).as_str() == "Chars"
        && tcx
            .opt_parent(did)
            .filter(|&m| tcx.opt_item_name(m).is_some_and(|s| s.as_str() == "iter"))
            .and_then(|m| tcx.opt_parent(m))
            .and_then(|gp| tcx.opt_item_name(gp))
            .is_some_and(|s| s.as_str() == "str")
}

/// `String` inherent methods, trait impls, `String::with_capacity`, `String::from_utf16`,
/// and `str::encode_utf16` / `EncodeUtf16` / `Chars` iterator ops.
pub(super) fn string_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if call.receiver == Some(RepresentationCandidate::String) {
        return string_receiver_op(call, name);
    }
    let tcx = call.tcx;
    if call
        .inherent_owner()
        .is_some_and(|owner| matches!(owner.kind(), ty::Str))
        && name == "encode_utf16"
        && call.signature.inputs().len() == 1
        && is_encode_utf16_ty(tcx, call.result_ty)
    {
        return Some(StandardOperation::StrEncodeUtf16);
    }
    if call
        .receiver_ty
        .is_some_and(|recv| is_encode_utf16_ty(tcx, recv))
        && call.has_trait_diag("Iterator")
    {
        return encode_utf16_iter_op(call, name);
    }
    if call
        .receiver_ty
        .is_some_and(|recv| is_str_chars_ty(tcx, recv))
    {
        return str_chars_op(call, name);
    }
    string_constructor_op(call, name)
}

fn string_receiver_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let lang = call.tcx.lang_items();
    if call.standard_impl() == Some(RepresentationCandidate::String) {
        return match name {
            "len" => Some(StandardOperation::StringLen),
            "capacity" => Some(StandardOperation::StringCapacity),
            "push" => Some(StandardOperation::StringPush),
            "push_str" => Some(StandardOperation::StringPushStr),
            "clear" => Some(StandardOperation::StringClear),
            "as_str" => Some(StandardOperation::StringAsStr),
            "pop"
                if matches!(
                    call.signature.inputs(),
                    [recv] if matches!(recv.kind(), ty::Ref(_, _, Mutability::Mut))
                ) && matches!(
                    call.signature.output().kind(),
                    ty::Adt(def, args)
                        if lang.option_type() == Some(def.did())
                            && args.types().next().is_some_and(|t| matches!(t.kind(), ty::Char))
                ) =>
            {
                Some(StandardOperation::NativeStrPop)
            }
            _ => None,
        };
    }
    if lang.deref_trait() == call.trait_id() && name == "deref" {
        return Some(StandardOperation::StringAsStr);
    }
    if lang.drop_trait() == call.trait_id() && name == "drop" {
        return Some(StandardOperation::StringDrop);
    }
    None
}

fn encode_utf16_iter_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if call.signature.inputs().len() != 1 {
        return None;
    }
    match name {
        "next" => Some(StandardOperation::EncodeUtf16Next),
        "size_hint" => Some(StandardOperation::EncodeUtf16SizeHint),
        "count" => Some(StandardOperation::EncodeUtf16Count),
        _ => None,
    }
}

fn str_chars_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    let tcx = call.tcx;
    if call.has_trait_diag("Iterator") {
        return match name {
            "next" if call.signature.inputs().len() == 1 => Some(StandardOperation::CharsNext),
            "size_hint" if call.signature.inputs().len() == 1 => {
                Some(StandardOperation::CharsSizeHint)
            }
            "count" if call.signature.inputs().len() == 1 => Some(StandardOperation::CharsCount),
            _ => None,
        };
    }
    if call.has_trait_diag("DoubleEndedIterator")
        && name == "next_back"
        && call.signature.inputs().len() == 1
    {
        return Some(StandardOperation::CharsNextBack);
    }
    if call
        .inherent_owner()
        .is_some_and(|o| is_str_chars_ty(tcx, o))
        && name == "as_str"
        && call.signature.inputs().len() == 1
        && is_shared_str_ref(call.result_ty)
    {
        return Some(StandardOperation::CharsAsStr);
    }
    None
}

fn string_constructor_op<'tcx>(call: &AssocCall<'tcx>, name: &str) -> Option<StandardOperation> {
    if call.standard_impl() == Some(RepresentationCandidate::String)
        && matches!(name, "from_utf16" | "from_utf16_lossy")
        && call.signature.inputs().len() == 1
        && matches!(
            call.signature.inputs()[0].kind(),
            ty::Ref(_, inner, Mutability::Not)
                if matches!(inner.kind(), ty::Slice(elem) if matches!(elem.kind(), ty::Uint(ty::UintTy::U16)))
        )
    {
        return Some(if name == "from_utf16" {
            StandardOperation::StrFromUtf16
        } else {
            StandardOperation::StrFromUtf16Lossy
        });
    }

    (call.result_owner == Some(RepresentationCandidate::String)
        && call.standard_impl() == Some(RepresentationCandidate::String)
        && name == "with_capacity")
        .then_some(StandardOperation::StringWithCapacity)
}

fn is_byte_slice(ty: Ty<'_>) -> bool {
    matches!(
        ty.kind(),
        ty::Slice(element) if matches!(element.kind(), ty::Uint(ty::UintTy::U8))
    )
}

fn is_byte_slice_ref(ty: Ty<'_>) -> bool {
    matches!(
        ty.kind(),
        ty::Ref(_, pointee, Mutability::Not) if is_byte_slice(pointee)
    )
}

fn is_byte_slice_ref_ref(ty: Ty<'_>) -> bool {
    matches!(
        ty.kind(),
        ty::Ref(_, pointee, Mutability::Not) if is_byte_slice_ref(pointee)
    )
}

fn is_byte_array_ref(ty: Ty<'_>) -> bool {
    matches!(
        ty.kind(),
        ty::Ref(_, pointee, Mutability::Not)
            if matches!(
                pointee.kind(),
                ty::Array(element, _) if matches!(element.kind(), ty::Uint(ty::UintTy::U8))
            )
    )
}

fn is_byte_ref(ty: Ty<'_>) -> bool {
    matches!(
        ty.kind(),
        ty::Ref(_, pointee, Mutability::Not)
            if matches!(pointee.kind(), ty::Uint(ty::UintTy::U8))
    )
}

fn core_memchr_op<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    if !(tcx.crate_name(definition.krate).as_str() == "core"
        && tcx
            .opt_item_name(definition)
            .is_some_and(|s| s.as_str() == "memchr")
        && tcx.opt_parent(definition).is_some_and(|p| {
            tcx.opt_item_name(p).is_some_and(|s| s.as_str() == "memchr")
                && tcx
                    .opt_parent(p)
                    .and_then(|gp| tcx.opt_item_name(gp))
                    .is_some_and(|s| s.as_str() == "slice")
        }))
    {
        return None;
    }
    let lang = tcx.lang_items();
    let signature = tcx
        .fn_sig(definition)
        .instantiate(tcx, arguments)
        .skip_binder();
    let is_option_usize = matches!(
        signature.output().kind(),
        ty::Adt(def, out_args)
            if lang.option_type() == Some(def.did())
                && out_args
                    .types()
                    .next()
                    .is_some_and(|t| matches!(t.kind(), ty::Uint(ty::UintTy::Usize)))
    );
    (is_option_usize
        && matches!(
            signature.inputs(),
            [needle, haystack]
                if matches!(needle.kind(), ty::Uint(ty::UintTy::U8))
                    && is_byte_slice_ref(*haystack)
        ))
    .then_some(StandardOperation::SliceContainsU8)
}

// A user method with the same spelling may have different semantics. Check
// the defining impl and instantiated signature before tagging the call.
fn byte_slice_op<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    if let Some(op) = core_memchr_op(tcx, definition, arguments) {
        return Some(op);
    }
    let associated = tcx.opt_associated_item(definition)?;
    let trait_id = match associated.container {
        ty::AssocContainer::InherentImpl => None,
        ty::AssocContainer::TraitImpl(Ok(trait_item)) => Some(tcx.parent(trait_item)),
        _ => return None,
    };
    let owner = tcx.normalize_erasing_regions(
        typing_env(),
        tcx.type_of(tcx.parent(definition))
            .instantiate(tcx, arguments),
    );
    let signature = tcx
        .fn_sig(definition)
        .instantiate(tcx, arguments)
        .skip_binder();
    let symbol = associated.name();
    let name = symbol.as_str();
    let lang = tcx.lang_items();
    if trait_id.is_some_and(|tid| {
        tcx.crate_name(tid.krate).as_str() == "core"
            && tcx.item_name(tid).as_str() == "SliceContains"
    }) && matches!(owner.kind(), ty::Uint(ty::UintTy::U8))
        && name == "slice_contains"
        && signature.output().is_bool()
        && matches!(
            signature.inputs(),
            [needle, haystack] if is_byte_ref(*needle) && is_byte_slice_ref(*haystack)
        )
    {
        return Some(StandardOperation::SliceContainsU8);
    }
    if trait_id.is_some()
        && lang.get(LangItem::PartialEq) == trait_id
        && name == "eq"
        && signature.output().is_bool()
        && tcx.crate_name(definition.krate).as_str() == "core"
    {
        let is_slice_side = |ty: Ty<'tcx>| is_byte_slice_ref(ty) || is_byte_slice_ref_ref(ty);
        if matches!(
            signature.inputs(),
            [a, b]
                if (is_slice_side(*a) && is_byte_array_ref(*b))
                    || (is_byte_array_ref(*a) && is_slice_side(*b))
        ) {
            return Some(StandardOperation::SliceStartsWithU8);
        }
    }
    if is_byte_slice(owner) {
        if trait_id.is_some() || !signature.output().is_bool() {
            return None;
        }
        return match (name, signature.inputs()) {
            ("is_ascii", [receiver]) if is_byte_slice_ref(*receiver) => {
                Some(StandardOperation::SliceIsAscii)
            }
            ("contains", [receiver, needle])
                if is_byte_slice_ref(*receiver) && is_byte_ref(*needle) =>
            {
                Some(StandardOperation::SliceContainsU8)
            }
            ("starts_with", [receiver, needle])
                if is_byte_slice_ref(*receiver) && is_byte_slice_ref(*needle) =>
            {
                Some(StandardOperation::SliceStartsWithU8)
            }
            ("ends_with", [receiver, needle])
                if is_byte_slice_ref(*receiver) && is_byte_slice_ref(*needle) =>
            {
                Some(StandardOperation::SliceEndsWithU8)
            }
            _ => None,
        };
    }
    None
}

pub(crate) fn str_op<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    if let Some(diag) = tcx.get_diagnostic_name(definition) {
        match diag.as_str() {
            "mires_str_byte_at" => return Some(StandardOperation::StrByteAt),
            "mires_str_slice_unchecked" => return Some(StandardOperation::StrSliceUnchecked),
            _ => {}
        }
    }
    if let Some(op) = byte_slice_op(tcx, definition, arguments) {
        return Some(op);
    }
    let associated = tcx.opt_associated_item(definition)?;
    let trait_id = match associated.container {
        ty::AssocContainer::InherentImpl => None,
        ty::AssocContainer::TraitImpl(Ok(trait_item)) => Some(tcx.parent(trait_item)),
        _ => return None,
    };
    let owner = tcx.normalize_erasing_regions(
        typing_env(),
        tcx.type_of(tcx.parent(definition))
            .instantiate(tcx, arguments),
    );
    if !owner.is_str() {
        return None;
    }
    let signature = tcx
        .fn_sig(definition)
        .instantiate(tcx, arguments)
        .skip_binder();
    let symbol = associated.name();
    let name = symbol.as_str();
    let [receiver, rest @ ..] = signature.inputs() else {
        return None;
    };
    if !is_shared_str_ref(*receiver) {
        return None;
    }
    match trait_id {
        None => str_inherent_op(tcx, name, rest, signature.output()),
        Some(trait_id) => str_trait_op(tcx, trait_id, name, rest),
    }
}

fn str_inherent_op<'tcx>(
    tcx: TyCtxt<'tcx>,
    name: &str,
    rest: &[Ty<'tcx>],
    output: Ty<'tcx>,
) -> Option<StandardOperation> {
    let lang = tcx.lang_items();
    match (name, rest) {
        ("len", []) => Some(StandardOperation::StrLen),
        ("is_char_boundary", [index]) if matches!(index.kind(), ty::Uint(ty::UintTy::Usize)) => {
            Some(StandardOperation::StrIsCharBoundary)
        }
        ("trim", []) => Some(StandardOperation::StrTrim),
        ("trim_start", []) => Some(StandardOperation::StrTrimStart),
        ("trim_end", []) => Some(StandardOperation::StrTrimEnd),
        ("trim_ascii", []) if is_shared_str_ref(output) => Some(StandardOperation::StrTrimAscii),
        ("trim_ascii_start", []) if is_shared_str_ref(output) => {
            Some(StandardOperation::StrTrimAsciiStart)
        }
        ("trim_ascii_end", []) if is_shared_str_ref(output) => {
            Some(StandardOperation::StrTrimAsciiEnd)
        }
        ("eq_ignore_ascii_case", [other]) if is_shared_str_ref(*other) && output.is_bool() => {
            Some(StandardOperation::StrEqIgnoreAsciiCase)
        }
        ("chars", []) if is_str_chars_ty(tcx, output) => Some(StandardOperation::StrChars),
        ("replace", [pattern, to])
            if (is_shared_str_ref(*pattern) || matches!(pattern.kind(), ty::Char))
                && is_shared_str_ref(*to)
                && lang.string().is_some_and(
                    |s| matches!(output.kind(), ty::Adt(def, _) if def.did() == s),
                ) =>
        {
            Some(StandardOperation::StrReplace)
        }
        ("replacen", [pattern, to, count])
            if (is_shared_str_ref(*pattern) || matches!(pattern.kind(), ty::Char))
                && is_shared_str_ref(*to)
                && matches!(count.kind(), ty::Uint(ty::UintTy::Usize))
                && lang.string().is_some_and(
                    |s| matches!(output.kind(), ty::Adt(def, _) if def.did() == s),
                ) =>
        {
            Some(StandardOperation::StrReplacen)
        }
        ("split_once", [pattern])
            if is_shared_str_ref(*pattern) || matches!(pattern.kind(), ty::Char) =>
        {
            Some(StandardOperation::StrSplitOnce)
        }
        ("rsplit_once", [pattern])
            if is_shared_str_ref(*pattern) || matches!(pattern.kind(), ty::Char) =>
        {
            Some(StandardOperation::StrRsplitOnce)
        }
        ("is_ascii", []) => Some(StandardOperation::StrIsAscii),
        (
            "starts_with" | "ends_with" | "find" | "rfind" | "contains" | "strip_prefix"
            | "strip_suffix",
            [pattern],
        ) if is_shared_str_ref(*pattern) || matches!(pattern.kind(), ty::Char) => {
            Some(match name {
                "starts_with" => StandardOperation::StrStartsWith,
                "ends_with" => StandardOperation::StrEndsWith,
                "find" => StandardOperation::StrFind,
                "rfind" => StandardOperation::StrRFind,
                "contains" => StandardOperation::StrContains,
                "strip_prefix" => StandardOperation::StrStripPrefix,
                _ => StandardOperation::StrStripSuffix,
            })
        }
        ("get", [index]) if is_usize_range_index(tcx, *index) => Some(StandardOperation::StrGet),
        _ => None,
    }
}

fn str_trait_op<'tcx>(
    tcx: TyCtxt<'tcx>,
    trait_id: DefId,
    name: &str,
    rest: &[Ty<'tcx>],
) -> Option<StandardOperation> {
    let lang = tcx.lang_items();
    match (name, rest) {
        ("index", [index])
            if lang.index_trait() == Some(trait_id) && is_usize_range_index(tcx, *index) =>
        {
            Some(StandardOperation::StrIndex)
        }
        ("eq", [other])
            if lang.get(LangItem::PartialEq) == Some(trait_id) && is_shared_str_ref(*other) =>
        {
            Some(StandardOperation::StrEq)
        }
        ("cmp", [other])
            if tcx.get_diagnostic_name(trait_id) == Some(sym::Ord) && is_shared_str_ref(*other) =>
        {
            Some(StandardOperation::StrCmp)
        }
        ("partial_cmp", [other])
            if lang.partial_ord_trait() == Some(trait_id) && is_shared_str_ref(*other) =>
        {
            Some(StandardOperation::StrPartialCmp)
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PrimitiveDisplay {
    Integer,
    Bool,
    Char,
    F64,
}

fn is_alloc_spec_to_string(call: &AssocCall<'_>, name: &str) -> bool {
    if call.has_diag("mires_spec_to_string") {
        return true;
    }
    if name != "spec_to_string" {
        return false;
    }
    let tcx = call.tcx;
    tcx.crate_name(call.definition.krate).as_str() == "alloc"
        && call.trait_id().is_some_and(|trait_id| {
            tcx.crate_name(trait_id.krate).as_str() == "alloc"
                && tcx.item_name(trait_id).as_str() == "SpecToString"
                && super::enclosing_mods_eq(tcx, trait_id, &["string"])
        })
}

fn shared_primitive_display<'tcx>(inputs: &[Ty<'tcx>]) -> Option<PrimitiveDisplay> {
    let [input] = inputs else {
        return None;
    };
    let ty::Ref(_, pointee, Mutability::Not) = input.kind() else {
        return None;
    };
    match pointee.kind() {
        ty::Int(_) | ty::Uint(_) => Some(PrimitiveDisplay::Integer),
        ty::Bool => Some(PrimitiveDisplay::Bool),
        ty::Char => Some(PrimitiveDisplay::Char),
        ty::Float(ty::FloatTy::F64) => Some(PrimitiveDisplay::F64),
        _ => None,
    }
}

pub(super) fn format_to_string_operation<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    if !tcx
        .opt_item_name(definition)
        .is_some_and(|name| name.as_str() == "format")
        || tcx.crate_name(definition.krate).as_str() != "alloc"
    {
        return None;
    }
    let signature = tcx
        .fn_sig(definition)
        .instantiate(tcx, arguments)
        .skip_binder();
    let [input] = signature.inputs() else {
        return None;
    };
    let ty::Adt(result, _) = signature.output().kind() else {
        return None;
    };
    let ty::Adt(arguments_ty, _) = input.kind() else {
        return None;
    };
    (tcx.lang_items().string() == Some(result.did())
        && tcx.is_lang_item(arguments_ty.did(), LangItem::FormatArguments))
    .then_some(StandardOperation::FormatArgsToString)
}

pub(super) fn format_args_item_operation<'tcx>(
    tcx: TyCtxt<'tcx>,
    definition: DefId,
    arguments: ty::GenericArgs<'tcx>,
) -> Option<StandardOperation> {
    let name_sym = tcx.opt_item_name(definition)?;
    let name = name_sym.as_str();
    if name == "new"
        && tcx
            .opt_parent(definition)
            .and_then(|parent| tcx.get_diagnostic_name(parent))
            .is_some_and(|diag| diag.as_str() == "FmtArgumentsNew")
    {
        return Some(StandardOperation::FormatArgsNew);
    }
    if name != "new_display" && name != "new_lower_hex" && name != "new_upper_hex" {
        return None;
    }
    let signature = tcx
        .fn_sig(definition)
        .instantiate(tcx, arguments)
        .skip_binder();
    let is_format_argument = matches!(
        signature.output().kind(),
        ty::Adt(result, _)
            if tcx.is_lang_item(result.did(), LangItem::FormatArgument)
    );
    if !is_format_argument {
        return None;
    }
    let [input] = signature.inputs() else {
        return None;
    };
    match name {
        "new_display" => {
            proven_display_ty(tcx, *input).then_some(StandardOperation::FormatArgumentNewDisplay)
        }
        "new_lower_hex" => {
            proven_int_ty(*input).then_some(StandardOperation::FormatArgumentNewLowerHex)
        }
        "new_upper_hex" => {
            proven_int_ty(*input).then_some(StandardOperation::FormatArgumentNewUpperHex)
        }
        _ => None,
    }
}

fn proven_display_ty<'tcx>(tcx: TyCtxt<'tcx>, mut ty: Ty<'tcx>) -> bool {
    while let ty::Ref(_, pointee, _) = ty.kind() {
        ty = pointee;
    }
    match ty.kind() {
        ty::Str | ty::Char | ty::Bool | ty::Int(_) | ty::Uint(_) => true,
        ty::Float(ty::FloatTy::F32 | ty::FloatTy::F64) => true,
        ty::Adt(definition, _) => tcx.lang_items().string() == Some(definition.did()),
        _ => false,
    }
}

fn proven_int_ty<'tcx>(mut ty: Ty<'tcx>) -> bool {
    while let ty::Ref(_, pointee, _) = ty.kind() {
        ty = pointee;
    }
    matches!(ty.kind(), ty::Int(_) | ty::Uint(_))
}

pub(super) fn is_shared_str_ref(ty: Ty<'_>) -> bool {
    matches!(
        ty.kind(),
        ty::Ref(_, pointee, Mutability::Not) if pointee.is_str()
    )
}
