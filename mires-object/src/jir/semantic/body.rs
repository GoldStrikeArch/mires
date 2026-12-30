//! JIR-S top-level item bodies: functions, statics, vtables, signatures, and body semantics.

use std::num::NonZeroU64;

use serde::{Deserialize, Serialize};

use super::super::interns::StrId;
use super::{
    BlockId, BlockTable, ConstTree, DefinitionId, DirectItemRef, ItemId, Local, LocalId,
    LocalTable, StandardOperation, Statement, Terminator, TypeId,
};

/// An executable function CFG, a typed `static` with its initializer, or a vtable.
///
/// Semantic content only. `Statement` indices, source facts, and names live in the origin table.
/// Separating [`FnBody`], [`StaticBody`], and [`VtableBody`] into distinct variants makes
/// function-only metadata (`signature`, `semantic`, `locals`, `blocks`) unrepresentable on
/// statics and vtables:
///
/// ```compile_fail,E0560
/// use mires_object::jir::semantic::{
///     BodySemantic, ConstTree, DefinitionId, ItemId, StaticBody, TypeId,
/// };
///
/// let _ = StaticBody {
///     item: ItemId {
///         definition: DefinitionId { crate_id: 0, local_hash: 0 },
///         instantiation: 0,
///     },
///     ty: TypeId(1),
///     init: ConstTree::Unit,
///     mutable: false,
///     semantic: BodySemantic::Ordinary,
/// };
/// ```
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Body {
    /// Append-only: postcard serializes this enum by index.
    Function(FnBody),
    Static(StaticBody),
    Vtable(VtableBody),
}

/// An executable function body: identity, semantic classification, signature, locals, and CFG.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FnBody {
    pub item: ItemId,
    pub semantic: BodySemantic,
    pub signature: Signature,
    /// Indexed by [`LocalId`].
    pub locals: LocalTable,
    /// Indexed by [`BlockId`].
    pub blocks: BlockTable,
}

/// A `static` with its evaluated initializer decoded into a constant tree.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StaticBody {
    pub item: ItemId,
    /// The static's monomorphic Rust type.
    pub ty: TypeId,
    pub init: ConstTree,
    pub mutable: bool,
}

/// The vtable of `concrete as dyn trait_ref`: a structured 3-slot header (`drop_in_place`,
/// `size`, `align`) followed by trailing method / vacant / supertrait-vptr slots in rustc's
/// `tcx.vtable_entries` order (slots `3..`).
///
/// `trait_ref` is `None` for a `dyn Send`-shaped object, whose vtable has only the three header
/// slots (`methods` is empty). Keeping the 3-slot header in typed fields makes omitting/reordering
/// the header or encoding a zero alignment unrepresentable at compile time.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct VtableBody {
    pub item: ItemId,
    pub concrete: TypeId,
    pub trait_ref: Option<super::TraitRefKey>,
    /// Slot 0: the drop glue of the concrete type, or `None` (`null`) when it needs none or its
    /// glue is empty (empty glue is not emitted as an item, so naming it would dangle).
    pub drop_in_place: Option<DirectItemRef>,
    /// Slot 1: the concrete type's size in bytes.
    pub size: u64,
    /// Slot 2: the concrete type's ABI alignment in bytes (always non-zero).
    pub align: NonZeroU64,
    /// Slots `3..`: method pointers, vacant slots, and supertrait vtable pointers in rustc's own
    /// order after the 3-slot header.
    pub methods: Vec<VtableMethod>,
}

impl VtableBody {
    /// Number of fixed header slots preceding [`Self::methods`] (`drop_in_place`, `size`, `align`).
    pub const HEADER_SLOTS: u32 = 3;

    /// Returns the principal trait's [`DefinitionId`], if any.
    #[must_use]
    pub const fn trait_def(&self) -> Option<DefinitionId> {
        match self.trait_ref {
            Some(key) => Some(key.def),
            None => None,
        }
    }

    /// Returns the trailing slot entry at absolute vtable slot `slot` (`slot >= 3`).
    #[must_use]
    pub fn method_at_slot(&self, slot: u32) -> Option<&VtableMethod> {
        let index = slot.checked_sub(Self::HEADER_SLOTS)?;
        self.methods.get(index as usize)
    }

    /// Iterates over `(absolute_slot, &VtableMethod)` for slots `3..`.
    pub fn enumerated_methods(&self) -> impl Iterator<Item = (u32, &VtableMethod)> + '_ {
        self.methods
            .iter()
            .enumerate()
            .map(|(index, entry)| (Self::HEADER_SLOTS + index as u32, entry))
    }
}

/// One trailing slot of a vtable array after the 3-slot header (slots `3..`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum VtableMethod {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// An already resolved method instance (a default method reached through `dyn` is the
    /// trait's own body with `Self = dyn Trait`; never re-resolve it).
    Method(DirectItemRef),
    /// A method the trait object cannot dispatch; the slot only keeps the numbering right.
    Vacant,
    /// A supertrait vtable for upcasting: the link name of that vtable item.
    TraitVPtr(StrId),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Signature {
    pub arguments: Vec<TypeId>,
    pub result: TypeId,
    pub abi: AbiSignature,
}

/// Rust `#[inline(...)]` attribute carried on a function's [`AbiSignature`].
#[derive(
    Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize,
)]
pub enum InlineHint {
    /// Append-only: postcard serializes this enum by index.
    #[default]
    None,
    /// `#[inline(never)]`.
    Never,
    /// `#[inline]`.
    Hint,
    /// `#[inline(always)]` or `#[rustc_force_inline]`.
    Always,
}

impl InlineHint {
    pub const fn is_never(self) -> bool {
        matches!(self, Self::Never)
    }

    pub const fn is_hint(self) -> bool {
        matches!(self, Self::Hint)
    }

    pub const fn is_always(self) -> bool {
        matches!(self, Self::Always)
    }

    pub const fn wants_inline(self) -> bool {
        matches!(self, Self::Hint | Self::Always)
    }
}

/// The JavaScript parameter shape MIR lowering gives this Rust body.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct AbiSignature {
    /// The JavaScript parameter count: MIR arguments, with a spread tuple counted as its arity
    /// and the caller `Location` counted when `caller_location` is set.
    pub parameters: u16,
    pub spread: Option<SpreadArgument>,
    /// Whether the body takes a trailing caller `Location` (`#[track_caller]`).
    pub caller_location: bool,
    /// Rust `#[inline(...)]` hint on this item.
    pub inline: InlineHint,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpreadArgument {
    pub local: LocalId,
    pub arity: u16,
}

/// Whether a compiler-generated `DropGlue` targets a standard bounded container iterator/guard
/// whose drop loop is statically known to terminate (`alloc::vec::into_iter::{IntoIter, DropGuard}`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum DropGlueLoop {
    /// Append-only: postcard serializes this enum by index.
    #[default]
    General,
    /// Bounded standard-library iterator/guard drop glue (`alloc::vec::into_iter::{IntoIter, DropGuard}`).
    BoundedStd,
}

/// A body identity established from rustc definitions rather than paths or JavaScript names.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum BodySemantic {
    /// Append-only: postcard serializes this enum by index.
    Ordinary,
    Standard(StandardOperation),
    DropGlue {
        ty: TypeId,
        loop_bound: DropGlueLoop,
    },
    /// The crate graph's `#[panic_handler]` (`LangItem::PanicImpl`).
    PanicImpl,
    /// A function exported with `#[js_export]` (`link_section = "mires.export.v1"`), eligible for
    /// automatic JS↔Rust boundary marshaling.
    JsExport,
    /// An internal return-marshaling helper emitted for `#[js_export] async fn`
    /// (`link_section = "mires.export.out.v1"`), lowered directly to Rust→JS value conversion.
    JsExportOut,
    /// Compiler-driven `Rust -> JsValue` marshaling intrinsic
    /// (`link_section = "mires.export.tojs.v1"`), lowered through `MarshalPool` without
    /// unwrapping `Result<T, E>` to a JS throw.
    JsMarshalToJs,
    /// Compiler-driven `JsValue -> Rust` marshaling intrinsic
    /// (`link_section = "mires.export.fromjs.v1"`), lowered through `MarshalPool`.
    JsMarshalFromJs,
    /// Compiler-driven `#[derive(ToJs)]` codec intrinsic (`link_section = "mires.codec.tojs.v1"`),
    /// lowered through `MarshalPool` using JSON/serde-compatible wire conventions.
    JsCodecToJs,
    /// Compiler-driven `#[derive(FromJs)]` codec intrinsic (`link_section = "mires.codec.fromjs.v1"`),
    /// lowered through `MarshalPool` using JSON/serde-compatible wire conventions.
    JsCodecFromJs,
    /// A standard-library `Drop::drop` implementation inside `alloc::vec` or `alloc::raw_vec`
    /// (`RawVec::drop`, `vec::into_iter::{IntoIter, DropGuard}::drop`, etc.), established from
    /// rustc's `LangItem::Drop` + `alloc` crate/module identity rather than symbol substrings.
    StdContainerDrop,
    /// A function exported with `#[js_export(unchecked)]`
    /// (`link_section = "mires.export.unchecked.v1"`), marshaled across the JS↔Rust boundary
    /// without emitting runtime JS input type-validation guards.
    JsExportUnchecked,
}

impl BodySemantic {
    /// Whether this body is a marshaled `#[js_export]` function (checked or unchecked).
    #[inline]
    #[must_use]
    pub const fn is_js_export(self) -> bool {
        matches!(self, Self::JsExport | Self::JsExportUnchecked)
    }

    /// Whether this body is an explicitly unchecked `#[js_export(unchecked)]` function.
    #[inline]
    #[must_use]
    pub const fn is_js_export_unchecked(self) -> bool {
        matches!(self, Self::JsExportUnchecked)
    }

    /// Constructs an ordinary [`Self::DropGlue`] for `ty`.
    #[inline]
    #[must_use]
    pub const fn drop_glue(ty: TypeId) -> Self {
        Self::DropGlue {
            ty,
            loop_bound: DropGlueLoop::General,
        }
    }

    /// Returns the dropped [`TypeId`] if this body is a compiler-generated `DropGlue`.
    #[inline]
    #[must_use]
    pub const fn drop_glue_ty(self) -> Option<TypeId> {
        match self {
            Self::DropGlue { ty, .. } => Some(ty),
            _ => None,
        }
    }

    /// Whether this body is a bounded standard-library iterator/guard `DropGlue`.
    #[inline]
    #[must_use]
    pub const fn is_bounded_drop_glue(self) -> bool {
        matches!(
            self,
            Self::DropGlue {
                loop_bound: DropGlueLoop::BoundedStd,
                ..
            }
        )
    }
}

/// One MIR basic block stored at its [`BlockId`] position inside [`FnBody::blocks`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BasicBlock {
    pub cleanup: bool,
    pub statements: Vec<Statement>,
    pub terminator: Terminator,
}

impl Body {
    /// Stable monomorphic [`ItemId`] of this function, static, or vtable body.
    #[inline]
    #[must_use]
    pub const fn item(&self) -> ItemId {
        match self {
            Self::Function(body) => body.item,
            Self::Static(body) => body.item,
            Self::Vtable(body) => body.item,
        }
    }

    /// Mutable access to this body's [`ItemId`].
    #[inline]
    pub fn item_mut(&mut self) -> &mut ItemId {
        match self {
            Self::Function(body) => &mut body.item,
            Self::Static(body) => &mut body.item,
            Self::Vtable(body) => &mut body.item,
        }
    }

    /// Human-readable kind tag (`"function"`, `"static"`, or `"vtable"`).
    #[inline]
    #[must_use]
    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::Function(_) => "function",
            Self::Static(_) => "static",
            Self::Vtable(_) => "vtable",
        }
    }

    /// Whether this body is an executable function.
    #[inline]
    #[must_use]
    pub const fn is_function(&self) -> bool {
        matches!(self, Self::Function(_))
    }

    /// Whether this body is a `static`.
    #[inline]
    #[must_use]
    pub const fn is_static(&self) -> bool {
        matches!(self, Self::Static(_))
    }

    /// Whether this body is a vtable.
    #[inline]
    #[must_use]
    pub const fn is_vtable(&self) -> bool {
        matches!(self, Self::Vtable(_))
    }

    /// Borrows the [`FnBody`] when this body is a function.
    #[inline]
    #[must_use]
    pub const fn as_fn(&self) -> Option<&FnBody> {
        match self {
            Self::Function(body) => Some(body),
            Self::Static(_) | Self::Vtable(_) => None,
        }
    }

    /// Mutably borrows the [`FnBody`] when this body is a function.
    #[inline]
    pub fn as_fn_mut(&mut self) -> Option<&mut FnBody> {
        match self {
            Self::Function(body) => Some(body),
            Self::Static(_) | Self::Vtable(_) => None,
        }
    }

    /// Borrows the [`StaticBody`] when this body is a `static`.
    #[inline]
    #[must_use]
    pub const fn as_static(&self) -> Option<&StaticBody> {
        match self {
            Self::Static(body) => Some(body),
            Self::Function(_) | Self::Vtable(_) => None,
        }
    }

    /// Mutably borrows the [`StaticBody`] when this body is a `static`.
    #[inline]
    pub fn as_static_mut(&mut self) -> Option<&mut StaticBody> {
        match self {
            Self::Static(body) => Some(body),
            Self::Function(_) | Self::Vtable(_) => None,
        }
    }

    /// Borrows the [`VtableBody`] when this body is a vtable.
    #[inline]
    #[must_use]
    pub const fn as_vtable(&self) -> Option<&VtableBody> {
        match self {
            Self::Vtable(body) => Some(body),
            Self::Function(_) | Self::Static(_) => None,
        }
    }

    /// Mutably borrows the [`VtableBody`] when this body is a vtable.
    #[inline]
    pub fn as_vtable_mut(&mut self) -> Option<&mut VtableBody> {
        match self {
            Self::Vtable(body) => Some(body),
            Self::Function(_) | Self::Static(_) => None,
        }
    }

    /// Returns the function's semantic classification, or `None` for statics and vtables.
    #[inline]
    #[must_use]
    pub const fn semantic(&self) -> Option<BodySemantic> {
        match self {
            Self::Function(body) => Some(body.semantic),
            Self::Static(_) | Self::Vtable(_) => None,
        }
    }

    /// Returns the function's locals slice, or an empty slice for statics/vtables.
    pub fn function_locals(&self) -> &[Local] {
        match self {
            Self::Function(body) => body.locals.as_slice(),
            Self::Static(_) | Self::Vtable(_) => &[],
        }
    }

    /// Returns the function's basic blocks slice, or an empty slice for statics/vtables.
    pub fn function_blocks(&self) -> &[BasicBlock] {
        match self {
            Self::Function(body) => body.blocks.as_slice(),
            Self::Static(_) | Self::Vtable(_) => &[],
        }
    }

    /// Returns a mutable reference to the function's basic blocks, if this body is a function.
    pub fn function_blocks_mut(&mut self) -> Option<&mut BlockTable> {
        match self {
            Self::Function(body) => Some(&mut body.blocks),
            Self::Static(_) | Self::Vtable(_) => None,
        }
    }

    /// Every statement in block-major order, the order `OriginTable::statements` uses.
    pub fn statements(&self) -> impl Iterator<Item = (BlockId, usize, &Statement)> + '_ {
        self.as_fn().into_iter().flat_map(|func| {
            func.blocks.iter_enumerated().flat_map(|(block_id, block)| {
                block
                    .statements
                    .iter()
                    .enumerate()
                    .map(move |(index, statement)| (block_id, index, statement))
            })
        })
    }

    /// The number of statements across all blocks.
    pub fn statement_count(&self) -> usize {
        self.function_blocks()
            .iter()
            .map(|block| block.statements.len())
            .sum()
    }
}
