//! Core linker-wide vocabulary types replacing raw `bool`s, untagged parameter bitmasks, and
//! repeated multi-argument context tuples across analyses and optimization passes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::marker::PhantomData;

use crate::analysis::heap::HeapPlan;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::Func;
use crate::jir::TypeTable;
use crate::lower::js::host::ItemIndex;
use crate::opts::Opts;

/// Integer signedness replacing raw `signed: bool` parameters and return values.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Signedness {
    Signed,
    Unsigned,
}

impl Signedness {
    /// Converts a raw `signed: bool` into [`Signedness`].
    #[inline]
    pub const fn from_bool(signed: bool) -> Self {
        if signed {
            Self::Signed
        } else {
            Self::Unsigned
        }
    }

    /// Whether this represents a signed integer type.
    #[inline]
    pub const fn is_signed(self) -> bool {
        matches!(self, Self::Signed)
    }
}

/// Reference or pointer mutability replacing raw `mutable: bool` flags.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Mutability {
    Shared,
    Mutable,
}

impl Mutability {
    /// Converts a raw `mutable: bool` into [`Mutability`].
    #[inline]
    pub const fn from_bool(mutable: bool) -> Self {
        if mutable {
            Self::Mutable
        } else {
            Self::Shared
        }
    }

    /// Whether this represents a mutable borrow or pointer.
    #[inline]
    pub const fn is_mut(self) -> bool {
        matches!(self, Self::Mutable)
    }
}

/// Phantom tag marking a [`ParamMask`] indexed by pre-ABI function parameters.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PreAbiParam;

/// Phantom tag marking a [`ParamMask`] indexed by post-ABI flattened parameters.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "phantom tag staged for post-ABI parameter masks")
)]
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PostAbiParam;

/// 64-bit parameter-index bitset tagged by ABI phase (`PreAbiParam` vs `PostAbiParam`).
///
/// Prevents accidentally combining pre-ABI parameter masks with post-ABI flattened argument slots.
#[derive(Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ParamMask<Tag>(u64, PhantomData<fn() -> Tag>);

impl<Tag> Clone for ParamMask<Tag> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<Tag> Copy for ParamMask<Tag> {}

impl<Tag> Default for ParamMask<Tag> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<Tag> fmt::Debug for ParamMask<Tag> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ParamMask({:#x})", self.0)
    }
}

impl<Tag> ParamMask<Tag> {
    /// Empty parameter bitset.
    #[inline]
    pub const fn empty() -> Self {
        Self(0, PhantomData)
    }

    /// Constructs a [`ParamMask`] from a raw 64-bit mask.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "raw bitmask constructor for serialized partition summaries"
        )
    )]
    #[inline]
    pub const fn from_raw(bits: u64) -> Self {
        Self(bits, PhantomData)
    }

    /// Underlying 64-bit mask.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "raw bitmask accessor for serialized partition summaries"
        )
    )]
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Sets bit `idx` if `idx < 64` (indices `>= 64` are ignored).
    #[inline]
    pub fn set(&mut self, idx: usize) {
        if idx < 64 {
            self.0 |= 1u64 << idx;
        }
    }

    /// Clears bit `idx` if `idx < 64`.
    #[inline]
    pub fn clear(&mut self, idx: usize) {
        if idx < 64 {
            self.0 &= !(1u64 << idx);
        }
    }

    /// Whether bit `idx` is set (`false` for `idx >= 64`).
    #[inline]
    pub const fn contains(self, idx: usize) -> bool {
        idx < 64 && (self.0 & (1u64 << idx)) != 0
    }

    /// Whether no parameter bits are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Bitwise intersection of two parameter masks in the same ABI phase.
    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0, PhantomData)
    }

    /// Bitwise union of two parameter masks in the same ABI phase.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "set-algebra union paired with intersect()")
    )]
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0, PhantomData)
    }
}

/// Borrowed type-table and string-interner bundle for one compilation unit.
#[derive(Clone, Copy)]
pub struct Types<'a> {
    pub table: &'a TypeTable,
    pub interns: &'a Interns,
}

impl<'a> Types<'a> {
    /// Builds [`Types`] directly from an [`Interns`] bundle.
    #[inline]
    pub const fn from_interns(interns: &'a Interns) -> Self {
        Self {
            table: &interns.types,
            interns,
        }
    }
}

/// Borrowed view of one function alongside its link name and type/intern tables.
#[derive(Clone, Copy)]
pub struct FnView<'a> {
    pub name: &'a JsName,
    pub func: &'a Func,
    pub types: Types<'a>,
}

impl<'a> FnView<'a> {
    /// Constructs a [`FnView`] from its name, SSA body, and type tables.
    #[inline]
    pub const fn new(name: &'a JsName, func: &'a Func, types: Types<'a>) -> Self {
        Self { name, func, types }
    }
}

/// Borrowed whole-program context bundle shared by post-SSA analyses and plans.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "whole-program view bundle staged for Phase 3 pass-signature migrations"
    )
)]
pub struct ProgramView<'a, F> {
    pub items: &'a BTreeMap<JsName, LinkItem>,
    pub funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub index: &'a ItemIndex,
    pub live: &'a BTreeSet<JsName>,
    pub opts: &'a Opts,
    pub heap: &'a HeapPlan,
}

impl<F> Clone for ProgramView<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> Copy for ProgramView<'_, F> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature, TypeId};

    #[test]
    fn signedness_and_mutability_round_trip() {
        assert_eq!(Signedness::from_bool(true), Signedness::Signed);
        assert_eq!(Signedness::from_bool(false), Signedness::Unsigned);
        assert!(Signedness::Signed.is_signed());
        assert!(!Signedness::Unsigned.is_signed());

        assert_eq!(Mutability::from_bool(true), Mutability::Mutable);
        assert_eq!(Mutability::from_bool(false), Mutability::Shared);
        assert!(Mutability::Mutable.is_mut());
        assert!(!Mutability::Shared.is_mut());
    }

    #[test]
    fn param_mask_operations_and_bounds() {
        let mut pre = ParamMask::<PreAbiParam>::empty();
        assert!(pre.is_empty());
        assert_eq!(pre.raw(), 0);
        pre.set(0);
        pre.set(5);
        pre.set(63);
        pre.set(64); // out of range: ignored
        assert!(!pre.is_empty());
        assert!(pre.contains(0));
        assert!(pre.contains(5));
        assert!(pre.contains(63));
        assert!(!pre.contains(1));
        assert!(!pre.contains(64));

        let mut other = ParamMask::<PreAbiParam>::from_raw(0b10_0010);
        assert!(other.contains(1));
        assert!(other.contains(5));
        assert_eq!(pre.intersect(other).raw(), 1u64 << 5);
        assert_eq!(pre.union(other).raw(), pre.raw() | other.raw());

        other.clear(5);
        assert!(!other.contains(5));
        other.clear(100);
        assert_eq!(other.raw(), 1u64 << 1);

        let post = ParamMask::<PostAbiParam>::from_raw(0b11);
        assert_eq!(post.raw(), 3);
        assert!(post.contains(0));
        assert!(post.contains(1));
        assert_eq!(format!("{post:?}"), "ParamMask(0x3)");
    }

    #[test]
    fn types_fn_view_and_program_view_are_copy() {
        let interns = Interns::new();
        let types = Types::from_interns(&interns);
        let types_copy = types;
        assert_eq!(types.table.len(), types_copy.table.len());

        let name = JsName::new("sample_fn".to_owned());
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let mut builder = FuncBuilder::new(
            item_id,
            Signature {
                arguments: Vec::new(),
                result: TypeId(0),
                abi: AbiSignature::default(),
            },
        );
        builder.terminate(FuncBuilder::ENTRY, crate::jir::repr::RTerm::Return(None));
        let func = builder.finish();
        let view = FnView::new(&name, &func, types);
        let view_copy = view;
        assert_eq!(view.name, view_copy.name);
        assert_eq!(view.func.blocks.len(), view_copy.func.blocks.len());

        let items = BTreeMap::new();
        let funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let index = ItemIndex::default();
        let live = BTreeSet::new();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let prog = ProgramView {
            items: &items,
            funcs: &funcs,
            index: &index,
            live: &live,
            opts: &opts,
            heap: &heap,
        };
        let prog_copy = prog;
        assert!(prog.items.is_empty());
        assert!(prog_copy.funcs.is_empty());
        assert!(prog_copy.index.is_empty());
        assert!(prog_copy.live.is_empty());
        assert!(!prog_copy.opts.is_optimized());
        assert!(!prog_copy.heap.native_vec_enabled());
    }
}
