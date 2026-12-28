//! Derive wire facts while rustc layouts are available. The linker can specialize
//! representations, but it must preserve which places require identity for writes.

use mires_object::jir::interns::Interns;
use mires_object::jir::types::{FieldKey, IntWidth, WireEnumRepr};
use rustc_abi::{FieldIdx, Size, TagEncoding, VariantIdx, Variants, FIRST_VARIANT};
use rustc_middle::ty::{self, AdtDef, Ty, TyCtxt};

use crate::naming::Namer;

/// The typing environment every query in this backend runs in: everything is monomorphic by the
/// time codegen sees it.
pub(crate) fn typing_env<'tcx>() -> ty::TypingEnv<'tcx> {
    ty::TypingEnv::fully_monomorphized()
}

/// Strips the pattern off a pattern type, which is represented exactly like its base type.
///
/// `NonNull<T>` is a struct over `pattern_type!(*const T is !null)`, so real `core` puts a
/// `ty::Pat` in the path of anything that touches a `NonNull` — the caller `Location`'s file name,
/// `fmt::Arguments`, every `Option<&T>` niche. A pattern only restricts which values inhabit the
/// type; it changes neither the layout nor the JavaScript value, so every representation question
/// is asked of the base type.
pub(crate) fn peel_pattern<'tcx>(mut ty: Ty<'tcx>) -> Ty<'tcx> {
    while let ty::Pat(base, _) = ty.kind() {
        ty = base;
    }
    ty
}

pub(crate) fn is_zst<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    match tcx.layout_of(typing_env().as_query_input(ty)) {
        Ok(layout) => layout.is_zst(),
        Err(_) => false,
    }
}

/// The sole non-zero-sized field of a struct or union, together with its index, or `None` if it
/// has zero or multiple non-ZST fields.
pub(crate) fn single_non_zst_field<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: AdtDef<'tcx>,
    args: ty::GenericArgs<'tcx>,
) -> Option<(FieldIdx, Ty<'tcx>)> {
    let mut live = def
        .non_enum_variant()
        .fields
        .iter_enumerated()
        .filter_map(|(index, field)| {
            let field_ty = tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args));
            (!is_zst(tcx, field_ty)).then_some((index, field_ty))
        });
    let field = live.next()?;
    if live.next().is_some() {
        return None;
    }
    Some(field)
}

/// The field a **transparent** aggregate is represented as, together with its index.
///
/// Two shapes qualify, for the same reason: the aggregate holds exactly its field's bits, so it
/// *is* the field rather than an object wrapping it.
///
/// * A **union** with exactly one non-zero-sized field. `MaybeUninit<T>` is its `ManuallyDrop<T>`
///   rather than an object with a `value` key, and `MaybeUninit::uninit()` — which names the zero
///   sized arm — is `undefined`.
/// * A **`repr(transparent)` struct**, whose one non-1-ZST field the representation is guaranteed
///   to be. `NonNull<T>` is the pointer inside it, `ManuallyDrop<T>` is its `T`, and `NonZero<u32>`
///   is a number.
/// * A **`Box<T, A>`** whose allocator is zero sized, which is every `Box` in a program with one
///   global allocator. A box *is* the pointer it owns: `Box::new` allocates, casts and writes, and
///   a `Box<[T]>` or a `Box<dyn Trait>` is exactly the fat pointer that names the allocation. Rust
///   does not call a box `repr(transparent)`, because a box is a language item rather than a
///   library type, but it holds nothing else.
///
/// The struct half is what makes a buffer of them a buffer of what they wrap: `core::fmt` builds
/// its digit buffer out of `[MaybeUninit<u8>; N]`, which is a union over `ManuallyDrop<u8>` over
/// `MaybeDangling<u8>` — two `repr(transparent)` structs — and hands it to
/// `str::from_utf8_unchecked` as bytes. Wrapper objects where bytes are owed is a silent
/// miscompilation rather than a rejection.
///
/// An ordinary newtype keeps its object form: a struct is transparent when it *says* it is, or when
/// [its layout leaves it no room to differ](layout_identical_newtype). The field count alone is
/// never enough.
pub(crate) fn transparent_field_indexed<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
) -> Option<(FieldIdx, Ty<'tcx>)> {
    let peeled = peel_pattern(ty);
    let ty::Adt(def, args) = peeled.kind() else {
        return None;
    };
    if !def.is_union() && !def.is_struct() {
        return None;
    }
    let field = single_non_zst_field(tcx, def, args)?;
    let qualifies = def.is_union()
        || def.repr().transparent()
        || def.is_box()
        || tcx.is_lang_item(def.did(), rustc_attr_ir::LangItem::DynMetadata)
        || layout_identical_newtype(tcx, peeled, def, field.0, field.1);
    qualifies.then_some(field)
}

/// Whether a **packed newtype** holds exactly its field's bytes, and so is that field here.
///
/// `#[repr(packed)] struct W<T>(T)` differs from a `repr(transparent)` one in a single respect: its
/// alignment is 1 rather than the field's. This model has no alignment at all -- a value is a
/// JavaScript value, not bytes at an address -- so once the size and the field offset match, there
/// is nothing left for the wrapper to be that its field is not.
///
/// `core::ptr::Unaligned<T>` is why this exists. `read_unaligned` casts a `*const T` to a
/// `*const Unaligned<T>`, reads it, and transmutes the wrapper away; `write_unaligned` wraps and
/// writes. Both are the identity here, but only because construction, field reads, cloning and the
/// pointer cast all agree that the wrapper *is* the field. Answering the pointer cast alone would
/// leave `write_unaligned` storing a wrapper object into a place the rest of the program reads as a
/// number, which is a silent wrong answer rather than a rejection.
///
/// The check is deliberately narrow. `pack` is what separates this from every ordinary newtype: a
/// plain `struct Meters(f64)` is layout-identical to its field too, and keeps its object form,
/// because nothing about it says the two are interchangeable.
fn layout_identical_newtype<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    def: AdtDef<'tcx>,
    index: FieldIdx,
    field_ty: Ty<'tcx>,
) -> bool {
    if def.repr().pack.is_none() {
        return false;
    }
    let (Ok(layout), Ok(field_layout)) = (
        tcx.layout_of(typing_env().as_query_input(ty)),
        tcx.layout_of(typing_env().as_query_input(field_ty)),
    ) else {
        return false;
    };
    layout.is_sized()
        && field_layout.is_sized()
        && layout.size == field_layout.size
        && layout.fields.offset(index.as_usize()) == Size::ZERO
}

/// The field a [transparent aggregate](transparent_field_indexed) is represented as, if it has one.
pub(crate) fn transparent_field<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    transparent_field_indexed(tcx, ty).map(|(_, field_ty)| field_ty)
}

/// Unsizing a record preserves the base of the entire record and derives
/// metadata from its tail. This also applies through transparent wrappers.
pub(crate) fn unsized_tail_indexed<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
) -> Option<(FieldIdx, Ty<'tcx>)> {
    unsized_tail_indexed_peeled(tcx, peel_transparent(tcx, ty))
}

/// [`unsized_tail_indexed`] when `peeled` has already passed through [`peel_transparent`].
pub(crate) fn unsized_tail_indexed_peeled<'tcx>(
    tcx: TyCtxt<'tcx>,
    peeled: Ty<'tcx>,
) -> Option<(FieldIdx, Ty<'tcx>)> {
    let ty::Adt(def, args) = peeled.kind() else {
        return None;
    };
    if !def.is_struct() {
        return None;
    }
    let variant = def.non_enum_variant();
    let index = variant.fields.next_index().index().checked_sub(1)?;
    let index = FieldIdx::from_usize(index);
    let tail = tcx.normalize_erasing_regions(typing_env(), variant.fields[index].ty(tcx, args));
    (!tail.is_sized(tcx, typing_env())).then_some((index, tail))
}

/// The [unsized tail](unsized_tail_indexed) of a struct that has one.
pub(crate) fn unsized_tail<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<Ty<'tcx>> {
    unsized_tail_indexed(tcx, ty).map(|(_, tail)| tail)
}

/// The key an enum object carries its variant name under.
///
/// Out of reach of a Rust field of the same name: [`Namer::field_name`] escapes a field literally
/// called `TAG`, so a struct variant can never collide with it.
pub(crate) const TAG: &str = "TAG";

/// The width and the signedness of a [`WireEnumRepr::Number`] enum's discriminant.
///
/// `None` unless `ty` is a fieldless enum with an integer `repr` whose layout stores the
/// discriminant as itself.
///
/// A **niche** encoding is excluded on purpose. It spells a variant as a spare bit pattern of some
/// other type, and the number that stands for a variant is then not the variant's discriminant;
/// nothing here may guess which.
///
/// The type is asked in the shape its JavaScript value has, so a transparent wrapper around such an
/// enum answers the way the enum does. `core::mem::Alignment` is exactly that wrapper.
pub(crate) fn direct_tag<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<(IntWidth, bool)> {
    direct_tag_peeled(tcx, peel_transparent(tcx, ty))
}

/// [`direct_tag`] when `peeled` has already passed through [`peel_transparent`].
pub(crate) fn direct_tag_peeled<'tcx>(
    tcx: TyCtxt<'tcx>,
    peeled: Ty<'tcx>,
) -> Option<(IntWidth, bool)> {
    let ty::Adt(def, _) = peeled.kind() else {
        return None;
    };
    if !def.is_enum()
        || def
            .variants()
            .iter()
            .any(|variant| !variant.fields.is_empty())
    {
        return None;
    }
    // Without an integer `repr` the discriminants are the compiler's own numbering, and a variant
    // is spelled by name instead.
    let int_repr = def.repr().int?;
    let layout = tcx.layout_of(typing_env().as_query_input(peeled)).ok()?;
    match layout.variants {
        Variants::Multiple {
            tag,
            tag_encoding: TagEncoding::Direct,
            ..
        } => match tag.primitive() {
            rustc_abi::Primitive::Int(integer, signedness) => {
                let width = IntWidth::from_bits(integer.size().bits() as u32)?;
                Some((width, signedness.is_signed()))
            }
            rustc_abi::Primitive::Bool => Some((IntWidth::W8, false)),
            _ => None,
        },
        Variants::Single { .. } if def.variants().len() == 1 && !layout.is_zst() => {
            // A 1-variant fieldless `#[repr(int)]` enum (e.g. `#[repr(u8)] enum One { A = 42 }`)
            // is laid out as `Variants::Single` with `int_repr`'s non-zero integer size rather
            // than `Variants::Multiple`; represent it directly as its discriminant number.
            let (size, signedness) = match int_repr {
                rustc_abi::IntegerType::Fixed(integer, signedness) => (integer.size(), signedness),
                rustc_abi::IntegerType::Pointer(signedness) => {
                    (tcx.data_layout.pointer_size(), signedness)
                }
            };
            let width = IntWidth::from_bits(size.bits() as u32)?;
            (layout.size == size).then_some((width, signedness.is_signed()))
        }
        _ => None,
    }
}

/// How `ty`'s variants are told apart in JIR-S, or `None` when `ty` is not an enum.
///
/// The type is asked in the shape its JavaScript value has, so a transparent wrapper around an enum
/// answers the way the enum does.
pub(crate) fn jir_enum_repr<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<WireEnumRepr> {
    jir_enum_repr_peeled(tcx, peel_transparent(tcx, ty))
}

/// [`jir_enum_repr`] when `peeled` has already passed through [`peel_transparent`].
pub(crate) fn jir_enum_repr_peeled<'tcx>(
    tcx: TyCtxt<'tcx>,
    peeled: Ty<'tcx>,
) -> Option<WireEnumRepr> {
    // A coroutine is an enum over its states; see [`WireEnumRepr::State`].
    if let ty::Coroutine(..) = peeled.kind() {
        return Some(WireEnumRepr::State);
    }
    let ty::Adt(def, _) = peeled.kind() else {
        return None;
    };
    if !def.is_enum() {
        return None;
    }
    if let Some((width, signed)) = direct_tag_peeled(tcx, peeled) {
        return Some(WireEnumRepr::Number { width, signed });
    }
    let fieldless = def
        .variants()
        .iter()
        .all(|variant| variant.fields.is_empty());
    Some(WireEnumRepr::Tag { fieldless })
}

/// Whether values of `ty` are an enum whose JavaScript value is a **primitive**: a number or a
/// string, with no object and so no identity.
///
/// Zero sized enums are excluded: their value is `undefined`, which every part of this model
/// already treats as an aggregate with nothing in it.
pub(crate) fn is_primitive_enum<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    jir_enum_repr(tcx, ty).is_some_and(WireEnumRepr::is_primitive) && !is_zst(tcx, ty)
}

/// Maximum transparent-wrapper nesting depth peeled by [`peel_transparent`] and its relatives.
///
/// The bound is belt and braces — a type cannot contain itself by value — and keeps a malformed
/// type from spinning here.
const MAX_TRANSPARENT_DEPTH: usize = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PeelUnions {
    Allow,
    StopAtUnion,
}

/// Outcome of offset-free transparent-wrapper peeling.
struct PeelOutcome<'tcx> {
    first: Option<(FieldIdx, Ty<'tcx>)>,
    ty: Ty<'tcx>,
    hit_union: bool,
}

/// Single-pass transparent-wrapper summary for [`crate::jir::types`] so `describe_type` does not
/// repeat transparent peeling across `transparent`, `peeled`, `crosses_transparent_union`,
/// `is_indirect`, `needs_clone`, `is_byte_element`, and `jir_enum_repr`.
#[derive(Clone, Copy)]
pub(crate) struct TransparentSummary<'tcx> {
    pub(crate) first: Option<(FieldIdx, Ty<'tcx>)>,
    pub(crate) peeled: Ty<'tcx>,
    pub(crate) crosses_union: bool,
}

fn peel_transparent_no_offset<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    unions: PeelUnions,
) -> PeelOutcome<'tcx> {
    let mut ty = peel_pattern(ty);
    let mut first = None;
    let mut hit_union = false;
    for step in 0..MAX_TRANSPARENT_DEPTH {
        if matches!(ty.kind(), ty::Adt(def, _) if def.is_union()) {
            hit_union = true;
            if unions == PeelUnions::StopAtUnion {
                break;
            }
        }
        let Some((idx, field_ty)) = transparent_field_indexed(tcx, ty) else {
            break;
        };
        if step == 0 {
            first = Some((idx, field_ty));
        }
        ty = peel_pattern(field_ty);
    }
    PeelOutcome {
        first,
        ty,
        hit_union,
    }
}

/// Computes the first transparent field, fully peeled type, and whether any peeled layer was a
/// `union` in a single pass.
pub(crate) fn peel_transparent_summary<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
) -> TransparentSummary<'tcx> {
    let outcome = peel_transparent_no_offset(tcx, ty, PeelUnions::Allow);
    TransparentSummary {
        first: outcome.first,
        peeled: outcome.ty,
        crosses_union: outcome.hit_union,
    }
}

/// Result of peeling transparent wrappers while accumulating each wrapper's field byte offset.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PeeledOffset<'tcx> {
    pub(crate) ty: Ty<'tcx>,
    pub(crate) offset: Size,
}

/// Why offset-tracking transparent-wrapper peeling stopped before finishing.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PeelStop<'tcx> {
    /// Encountered a `union` wrapper while union-crossing was disallowed.
    Union(Ty<'tcx>),
    /// Computing the wrapper's layout failed, so its field offset is unknown.
    LayoutFailed(Ty<'tcx>),
    /// Accumulating the wrapper's field byte offset overflowed `u64`.
    OffsetOverflow(Ty<'tcx>),
}

impl<'tcx> PeelStop<'tcx> {
    /// The type at which peeling stopped.
    pub(crate) fn ty(self) -> Ty<'tcx> {
        match self {
            Self::Union(ty) | Self::LayoutFailed(ty) | Self::OffsetOverflow(ty) => ty,
        }
    }
}

fn peel_transparent_with_offset_core<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    unions: PeelUnions,
) -> Result<PeeledOffset<'tcx>, PeelStop<'tcx>> {
    let mut ty = peel_pattern(ty);
    let mut offset = Size::ZERO;
    for _ in 0..MAX_TRANSPARENT_DEPTH {
        if matches!(ty.kind(), ty::Adt(def, _) if def.is_union())
            && unions == PeelUnions::StopAtUnion
        {
            return Err(PeelStop::Union(ty));
        }
        let Some((index, field_ty)) = transparent_field_indexed(tcx, ty) else {
            break;
        };
        let Ok(layout) = tcx.layout_of(typing_env().as_query_input(ty)) else {
            return Err(PeelStop::LayoutFailed(ty));
        };
        let Some(sum) = offset
            .bytes()
            .checked_add(layout.fields.offset(index.as_usize()).bytes())
        else {
            return Err(PeelStop::OffsetOverflow(ty));
        };
        offset = Size::from_bytes(sum);
        ty = peel_pattern(field_ty);
    }
    Ok(PeeledOffset { ty, offset })
}

/// Whether a **union** is among the transparent wrappers `ty` peels down through.
///
/// The two halves of [`transparent_field_indexed`] agree on the value and differ on one thing: a
/// union's value may be *nothing at all*. `MaybeUninit::uninit()` is `undefined`, so anything that
/// has to cope with an uninitialized value — the directness rule below, and the clone — asks this
/// rather than whether a wrapper was peeled.
pub(crate) fn crosses_transparent_union<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    peel_transparent_no_offset(tcx, ty, PeelUnions::StopAtUnion).hit_union
}

/// `ty` with every [transparent wrapper](transparent_field_indexed) and outer `ty::Pat` peeled off:
/// the type whose JavaScript representation a value of `ty` actually has.
pub(crate) fn peel_transparent<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Ty<'tcx> {
    peel_transparent_no_offset(tcx, ty, PeelUnions::Allow).ty
}

/// `ty` with every transparent wrapper (and outer `ty::Pat`) peeled off, together with the byte
/// offset of the remaining value inside a value of `ty`.
///
/// Returns `Err(PeelStop)` if computing any wrapper's layout or field offset fails, so layout
/// failures can never be silently dropped.
pub(crate) fn peel_transparent_with_offset<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
) -> Result<PeeledOffset<'tcx>, PeelStop<'tcx>> {
    peel_transparent_with_offset_core(tcx, ty, PeelUnions::Allow)
}

/// Peels patterns and ONLY non-union transparent wrappers (`#[repr(transparent)]` structs,
/// `UnsafeCell`, `Cell`, `ManuallyDrop`, `NonNull`, `Box`, packed single-field newtypes), stopping
/// at any `union` (`MaybeUninit<T>`, user 1-live-field unions) so callers never silently cross a
/// union boundary.
pub(crate) fn peel_non_union_transparent<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Ty<'tcx> {
    peel_transparent_no_offset(tcx, ty, PeelUnions::StopAtUnion).ty
}

/// Peels patterns and non-union transparent wrappers while subtracting each peeled wrapper's
/// field offset from `rem_offset`. Returns `None` if a union boundary, layout failure, or
/// underflowing offset is hit.
pub(crate) fn peel_non_union_transparent_at<'tcx>(
    tcx: TyCtxt<'tcx>,
    ty: Ty<'tcx>,
    rem_offset: Size,
) -> Option<PeeledOffset<'tcx>> {
    let peeled = peel_transparent_with_offset_core(tcx, ty, PeelUnions::StopAtUnion).ok()?;
    let rem = rem_offset.bytes().checked_sub(peeled.offset.bytes())?;
    Some(PeeledOffset {
        ty: peeled.ty,
        offset: Size::from_bytes(rem),
    })
}

/// Indirect values provide the identity of their own storage. A direct value
/// needs a slot when borrowed. In particular, assigning through `&mut &mut T`
/// must replace the pointer and leave both pointees untouched. A transparent
/// union like `MaybeUninit<T>` also needs a slot because it may start empty.
pub(crate) fn is_indirect<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    if crosses_transparent_union(tcx, ty) {
        return false;
    }
    if is_primitive_enum(tcx, ty) {
        return false;
    }
    !matches!(
        peel_transparent(tcx, ty).kind(),
        ty::Int(_)
            | ty::Uint(_)
            | ty::Float(_)
            | ty::Bool
            | ty::Char
            | ty::FnPtr(..)
            | ty::Ref(..)
            | ty::RawPtr(..)
    )
}

/// The variant a field projection reads from: the downcast one for an enum, the only one
/// otherwise.
pub(crate) fn variant_def<'tcx>(
    def: ty::AdtDef<'tcx>,
    variant: Option<VariantIdx>,
) -> &'tcx ty::VariantDef {
    if def.is_enum() {
        def.variant(variant.unwrap_or(FIRST_VARIANT))
    } else {
        def.non_enum_variant()
    }
}

/// Where to find field `field` of a place of type `base_ty` (already downcast to `variant`),
/// interned directly as a JIR-S [`FieldKey`].
pub(crate) fn field_key<'tcx>(
    tcx: TyCtxt<'tcx>,
    namer: &Namer<'tcx>,
    interns: &mut Interns,
    base_ty: Ty<'tcx>,
    variant: Option<VariantIdx>,
    field: FieldIdx,
) -> Option<FieldKey> {
    // Every zero-sized value is the one JavaScript value `undefined`, including an all-ZST
    // aggregate after rustc has inlined or constant-folded its constructor. A field projection
    // must preserve that representation instead of inventing an object-shaped `.field` read.
    if is_zst(tcx, base_ty) {
        return Some(FieldKey::Transparent);
    }
    // A transparent wrapper is its field, whichever field is named: a union's payload arm is the
    // value itself, and its zero sized arm is the `undefined` an uninitialized value is. A
    // `repr(transparent)` struct has one field that is not a 1-ZST, and reading a 1-ZST field
    // gives `undefined` either way.
    if transparent_field(tcx, base_ty).is_some() {
        return Some(FieldKey::Transparent);
    }
    match base_ty.kind() {
        ty::Adt(def, _) => {
            let name =
                namer.adt_field_name(def.did(), def.is_enum(), variant_def(def, variant), field);
            Some(FieldKey::Name(interns.intern_str(&name)))
        }
        ty::Tuple(_) | ty::Closure(..) | ty::CoroutineClosure(..) => {
            Some(FieldKey::Index(field.as_u32()))
        }
        ty::Coroutine(def_id, args) => {
            coroutine_field_key(tcx, interns, def_id, args, variant, field)
        }
        _ => None,
    }
}

/// Where a coroutine keeps field `field` of state `variant`.
///
/// A coroutine's one JavaScript object holds TWO field spaces, and they must not collide:
///
/// * with no state downcast, the field is an **upvar** -- the layout's prefix, exactly a closure's
///   captures, so an index is right and matches what [`ty::Closure`] gets;
/// * inside a state, the field is a **saved local**, and its storage is SHARED between every state
///   that holds it across a suspension. Its identity is therefore the `CoroutineSavedLocal` the
///   layout names it by, NOT the per-state field index: two states that both hold one local can
///   list it at different indices, and naming it by the index would make one local read as another
///   after a resume. That is a silent wrong answer rather than a rejection, which is why the saved
///   locals get a key space of their own.
fn coroutine_field_key<'tcx>(
    tcx: TyCtxt<'tcx>,
    interns: &mut Interns,
    def_id: rustc_hir::def_id::DefId,
    args: ty::GenericArgs<'tcx>,
    variant: Option<VariantIdx>,
    field: FieldIdx,
) -> Option<FieldKey> {
    let Some(variant) = variant else {
        return Some(FieldKey::Index(field.as_u32()));
    };
    let layout = tcx.coroutine_layout(def_id, args).ok()?;
    let saved = layout.variant_fields.get(variant)?.get(field)?;
    Some(FieldKey::Name(
        interns.intern_str(&format!("$s{}", saved.as_usize())),
    ))
}

/// The signedness and width of an integer type, or `None` if `ty` is not an integer.
///
/// `isize`/`usize` report the target's pointer width, read off `tcx.data_layout` rather than
/// assumed: on `wasm32-unknown-unknown` that is 32, and everything downstream — masking, casts,
/// switch case values — follows from it.
pub(crate) fn int_info<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> Option<(bool, IntWidth)> {
    let pointer_bits = tcx.data_layout.pointer_size().bits() as u32;
    let width = |bits: Option<u64>| IntWidth::from_bits(bits.map_or(pointer_bits, |w| w as u32));
    match ty.kind() {
        ty::Int(int_ty) => Some((true, width(int_ty.bit_width())?)),
        ty::Uint(uint_ty) => Some((false, width(uint_ty.bit_width())?)),
        _ => None,
    }
}

/// Reinterprets the low `bits` bits of a raw bit pattern as an integer of that signedness.
///
/// MIR stores every integer scalar — a constant, a `SwitchInt` case value — as an unsigned bit
/// pattern, so `-1i64` arrives as `18446744073709551615`. This is the one place that puts the sign
/// back.
pub(crate) fn resign(signed: bool, width: IntWidth, raw: u128) -> i128 {
    let bits = width.bits();
    if signed && bits < 128 && (raw >> (bits - 1)) & 1 == 1 {
        (raw as i128).wrapping_sub(1i128 << bits)
    } else {
        raw as i128
    }
}

/// Whether a raw pointer to `pointee` is a `{ buf, off }` slot record.
pub(crate) fn is_slot_pointee<'tcx>(tcx: TyCtxt<'tcx>, pointee: Ty<'tcx>) -> bool {
    let pointee = peel_pattern(pointee);
    if matches!(pointee.kind(), ty::Str) {
        return false;
    }
    match tcx.layout_of(typing_env().as_query_input(pointee)) {
        Ok(layout) => layout.is_sized() && !layout.is_zst(),
        Err(_) => false,
    }
}

/// Whether a value of pointer type `pointer_ty` is a `{ buf, off }` slot record.
pub(crate) fn is_slot<'tcx>(tcx: TyCtxt<'tcx>, pointer_ty: Ty<'tcx>) -> bool {
    match peel_transparent(tcx, pointer_ty).kind() {
        ty::Ref(_, pointee, _) => !is_indirect(tcx, pointee) && is_slot_pointee(tcx, pointee),
        ty::RawPtr(pointee, _) => is_slot_pointee(tcx, pointee),
        _ => false,
    }
}
