//! Whole-program per-connected-component pointer-world and byte-view partitioning.
//!
//! Partitions pointer values across reachable functions, ADT fields, statics, indirect signatures,
//! and vtable slots into connected components so unrelated World-1 managed pointer graphs stay
//! `World1Managed` + `ProxyFreeElideScalar` even when raw allocators, byte reinterpretation, or
//! World-2 linear allocations live in other components.
//!
//! Both monolithic linking and ThinLTO Stage 1 emit identical canonical
//! [`PtrWorldPartitionSummary`] graphs and run the exact same [`solve_ptr_world`] solver.

#![deny(clippy::wildcard_enum_match_arm)]

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{CellId, Func, ValueId};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{DefinitionId, ItemId};
use mires_object::jir::types::{AdtKind, IntWidth, TypeId, TypeKind, TypeTable};

use crate::analysis::byte_views::ByteViewMode;
use crate::analysis::heap::{HeapPlan, World2Mode};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;

mod graph;
mod solve;
#[cfg(test)]
mod tests;
pub mod verify;

pub(crate) use graph::{
    const_slot_static_hash, encode_w2_static_bytes, field_node_for_type, is_byte_scalar_ty,
    static_name_hash, static_path_w2_byte_offset, w2_byte_array_shape,
};
pub use graph::{
    extract_partition_ptr_world, extract_single_item_ptr_world, PtrItemLookup, PtrSkipContext,
};
#[expect(
    unused_imports,
    reason = "coordinator hooks should_auto_enable_world2 into analysis/heap/mod.rs post-Stage 1"
)]
pub use solve::should_auto_enable_world2;
pub use solve::solve_ptr_world;
pub use verify::verify_ptr_world_plan;

pub(crate) fn is_raw_alloc_shim_name(name: &str) -> bool {
    crate::analysis::heap::is_raw_alloc_shim_name(name)
}

/// Dense index of a solved connected component in [`PtrWorldPlan`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PtrComponentId(pub u32);

impl Idx for PtrComponentId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("PtrComponentId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Dense index of a canonical [`PtrNode`] during union-find solving.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PtrNodeId(pub u32);

impl Idx for PtrNodeId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("PtrNodeId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Parameter or return slot of an indirect signature or virtual dispatch slot.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum IndirectSlot {
    Param(u16),
    Ret,
}

/// Canonical cross-crate pointer carrier node.
///
/// Contains zero crate-local `TypeId`/`SigId`/`ValueId` indices so per-partition ThinLTO
/// summaries merge identically to monolithic whole-program extraction.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PtrNode {
    FnParam {
        item: ItemId,
        param_idx: u16,
    },
    FnRet {
        item: ItemId,
    },
    /// Pointee slot carried inside a pointer/reference parameter (e.g. `&mut *mut T`).
    ParamPointee {
        item: ItemId,
        param_idx: u16,
    },
    /// Pointee slot carried inside a pointer/reference return value.
    RetPointee {
        item: ItemId,
    },
    AdtField {
        def: DefinitionId,
        type_hash: u128,
        variant: Option<u32>,
        field: u32,
    },
    /// Structural-hash-keyed element/field of a tuple, closure, array, or anonymous aggregate.
    AnonField {
        type_hash: u128,
        field: u32,
    },
    /// Fallback slot for doubly-indirect pointer loads/stores through an unknown target.
    IndirectPointee {
        pointee_hash: u128,
    },
    Static {
        name_hash: u128,
    },
    AllocSite {
        item: ItemId,
        block: u32,
        op_idx: u32,
    },
    /// Purely function-local equivalence class with non-trivial flags (never escapes the item).
    LocalClass {
        item: ItemId,
        local_id: u32,
    },
    IndirectSig {
        sig_hash: u128,
        slot: IndirectSlot,
    },
    DynVtableSlot {
        trait_def: Option<DefinitionId>,
        vtable_slot: u32,
        slot: IndirectSlot,
    },
    /// External/host/foreign/fallback escape sink (fail-closed).
    OpaqueExternal,
}

/// Per-component pointer representation world.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PtrWorldKind {
    /// Pure World-1 JS-managed pointers (`{ $b, $o }`, bare objects/arrays); zero raw-alloc
    /// `_blk` or World-2 integer-tag overhead.
    World1Managed,
    /// Pure World-2 fixed-length linear `ArrayBuffer` heap (`[0x80000000, 0xFFFFFFFF]`):
    /// direct `w2_alloc`/`w2_dealloc` + direct inline `_w2` loads/stores with zero world-tag guard.
    World2Linear,
    /// Straddling component that may carry raw heap blocks and/or mixed World-1/World-2 pointers.
    MixedStraddling {
        needs_w2_guard: bool,
        needs_blk_check: bool,
    },
}

impl PtrWorldKind {
    #[inline]
    pub const fn is_world1_managed(self) -> bool {
        matches!(self, Self::World1Managed)
    }

    #[inline]
    pub const fn is_world2_linear(self) -> bool {
        matches!(self, Self::World2Linear)
    }

    #[inline]
    pub const fn needs_w2_guard(self) -> bool {
        matches!(
            self,
            Self::MixedStraddling {
                needs_w2_guard: true,
                ..
            }
        )
    }

    /// Least upper bound of two pointer worlds (sound conservative join for merged locals).
    #[inline]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::World1Managed, Self::World1Managed) => Self::World1Managed,
            (Self::World2Linear, Self::World2Linear) => Self::World2Linear,
            (Self::World2Linear, Self::World1Managed)
            | (Self::World1Managed, Self::World2Linear) => Self::MixedStraddling {
                needs_w2_guard: true,
                needs_blk_check: false,
            },
            (
                Self::World2Linear,
                Self::MixedStraddling {
                    needs_blk_check, ..
                },
            )
            | (
                Self::MixedStraddling {
                    needs_blk_check, ..
                },
                Self::World2Linear,
            ) => Self::MixedStraddling {
                needs_w2_guard: true,
                needs_blk_check,
            },
            (Self::World1Managed, m @ Self::MixedStraddling { .. })
            | (m @ Self::MixedStraddling { .. }, Self::World1Managed) => m,
            (
                Self::MixedStraddling {
                    needs_w2_guard: g1,
                    needs_blk_check: b1,
                },
                Self::MixedStraddling {
                    needs_w2_guard: g2,
                    needs_blk_check: b2,
                },
            ) => Self::MixedStraddling {
                needs_w2_guard: g1 || g2,
                needs_blk_check: b1 || b2,
            },
        }
    }

    /// Whether a value of world `self` may soundly flow into a consumer expecting `target`.
    #[inline]
    pub const fn flows_into(self, target: Self) -> bool {
        match (self, target) {
            (Self::World1Managed, Self::World1Managed | Self::MixedStraddling { .. }) => true,
            (Self::World2Linear, Self::World2Linear) => true,
            (
                Self::World2Linear,
                Self::MixedStraddling {
                    needs_w2_guard: true,
                    ..
                },
            ) => true,
            (
                Self::MixedStraddling {
                    needs_w2_guard: g1,
                    needs_blk_check: b1,
                },
                Self::MixedStraddling {
                    needs_w2_guard: g2,
                    needs_blk_check: b2,
                },
            ) => (!g1 || g2) && (!b1 || b2),
            _ => false,
        }
    }
}

/// Ordered per-component byte-view policy lattice:
/// `ProxyFreeElideScalar < DirectInline < RawByteDerefs`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ComponentByteView {
    #[default]
    ProxyFreeElideScalar,
    DirectInline,
    RawByteDerefs,
}

impl ComponentByteView {
    #[inline]
    pub const fn from_mode(mode: ByteViewMode) -> Self {
        match mode {
            ByteViewMode::ProxyFreeElideScalar => Self::ProxyFreeElideScalar,
            ByteViewMode::DirectInline => Self::DirectInline,
            ByteViewMode::RawByteDerefs => Self::RawByteDerefs,
        }
    }

    #[inline]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::RawByteDerefs, _) | (_, Self::RawByteDerefs) => Self::RawByteDerefs,
            (Self::DirectInline, _) | (_, Self::DirectInline) => Self::DirectInline,
            (Self::ProxyFreeElideScalar, Self::ProxyFreeElideScalar) => Self::ProxyFreeElideScalar,
        }
    }

    #[inline]
    pub const fn clamp_max(self, max: Self) -> Self {
        match (self, max) {
            (_, Self::ProxyFreeElideScalar) => Self::ProxyFreeElideScalar,
            (Self::RawByteDerefs, Self::DirectInline) => Self::DirectInline,
            _ => self,
        }
    }

    #[inline]
    pub const fn raw_byte_derefs(self) -> bool {
        matches!(self, Self::RawByteDerefs)
    }

    #[inline]
    pub const fn elide_scale_scalar(self) -> bool {
        matches!(self, Self::ProxyFreeElideScalar)
    }
}

/// Monotonic OR/max-joinable raw evidence collected per component before classification.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ComponentFlags {
    bits: u16,
    pub byte_view: ComponentByteView,
}

impl ComponentFlags {
    pub const MAY_BE_RAW_ALLOC: u16 = 1 << 0;
    pub const HAS_INT_TO_PTR: u16 = 1 << 1;
    pub const HAS_W2_DEMAND: u16 = 1 << 2;
    pub const HAS_W1_SOURCE: u16 = 1 << 3;
    pub const HAS_NON_LINEAR_POINTEE: u16 = 1 << 4;
    pub const HAS_UNSUPPORTED_W2_OP: u16 = 1 << 5;
    pub const HAS_BLK_RAW_ALLOC: u16 = 1 << 6;
    pub const TOUCHES_RAW_BYTES: u16 = 1 << 7;
    pub const TOUCHES_U16_PTR: u16 = 1 << 8;
    // Wire bits 9..=10 carry `ComponentByteView` (`0..=2`).
    pub const HAS_BYTE_DEREF: u16 = 1 << 11;
    pub const HAS_NON_NUMERIC_RAW_U8_POINTEE: u16 = 1 << 12;
    pub const HAS_BYTE_TO_WIDE_CAST: u16 = 1 << 13;
    /// Marks a `PtrNode::Static` that was verified as an immutable, indirect, pure-scalar
    /// byte-encodable static or `ConstTree::ConstSlot` eligible for `__rt.w2_static`. Any
    /// `PtrNode::Static` lacking this flag forces `HAS_W1_SOURCE` during solving.
    pub const W2_ELIGIBLE_STATIC: u16 = 1 << 14;

    const VALID_FLAG_BITS: u16 = Self::MAY_BE_RAW_ALLOC
        | Self::HAS_INT_TO_PTR
        | Self::HAS_W2_DEMAND
        | Self::HAS_W1_SOURCE
        | Self::HAS_NON_LINEAR_POINTEE
        | Self::HAS_UNSUPPORTED_W2_OP
        | Self::HAS_BLK_RAW_ALLOC
        | Self::TOUCHES_RAW_BYTES
        | Self::TOUCHES_U16_PTR
        | Self::HAS_BYTE_DEREF
        | Self::HAS_NON_NUMERIC_RAW_U8_POINTEE
        | Self::HAS_BYTE_TO_WIDE_CAST
        | Self::W2_ELIGIBLE_STATIC;

    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self {
            bits: bits & Self::VALID_FLAG_BITS,
            byte_view: ComponentByteView::ProxyFreeElideScalar,
        }
    }

    #[inline]
    pub const fn has(self, mask: u16) -> bool {
        (self.bits & mask) != 0
    }

    #[inline]
    pub fn set(&mut self, mask: u16) {
        self.bits |= mask;
    }

    #[inline]
    pub fn set_if(&mut self, mask: u16, cond: bool) {
        if cond {
            self.bits |= mask;
        }
    }

    #[inline]
    pub fn join_byte_view(&mut self, bv: ComponentByteView) {
        self.byte_view = self.byte_view.join(bv);
    }

    #[inline]
    pub const fn encode_wire(self) -> u16 {
        self.bits | ((self.byte_view as u8 as u16) << 9)
    }

    #[inline]
    pub const fn decode_wire(wire: u16) -> Option<Self> {
        let byte_view = match (wire >> 9) & 0x3 {
            0 => ComponentByteView::ProxyFreeElideScalar,
            1 => ComponentByteView::DirectInline,
            2 => ComponentByteView::RawByteDerefs,
            _ => return None,
        };
        Some(Self {
            bits: wire & Self::VALID_FLAG_BITS,
            byte_view,
        })
    }

    #[inline]
    pub fn join_in_place(&mut self, other: Self) {
        self.bits |= other.bits;
        self.byte_view = self.byte_view.join(other.byte_view);
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.bits == 0 && matches!(self.byte_view, ComponentByteView::ProxyFreeElideScalar)
    }
}

/// Solved per-component summary queried by lowering and planners.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "public per-component pointer summary constructed and queried directly by lower/"
)]
pub struct ComponentSummary {
    pub world: PtrWorldKind,
    pub byte_view: ComponentByteView,
    pub may_be_raw_alloc: bool,
    pub has_int_to_ptr: bool,
    pub touches_raw_bytes: bool,
    /// True iff this non-`World2Linear` raw-allocation component only ever touches numeric
    /// scalar/byte pointees (never JS objects, bools, or pointers), so raw allocations can be
    /// backed by a byte-granular `Uint8Array` (`alloc_raw_u8` / `alloc_raw_u8_zeroed`) to avoid
    /// `_arr_scalar_proxy` Proxies while staying 100% compatible with World-1 byte slices/statics.
    pub scalar_only_raw_alloc: bool,
}

impl ComponentSummary {
    #[inline]
    pub const fn pure_world1() -> Self {
        Self {
            world: PtrWorldKind::World1Managed,
            byte_view: ComponentByteView::ProxyFreeElideScalar,
            may_be_raw_alloc: false,
            has_int_to_ptr: false,
            touches_raw_bytes: false,
            scalar_only_raw_alloc: false,
        }
    }

    #[inline]
    pub const fn conservative(
        global_byte_view: ComponentByteView,
        raw_alloc: bool,
        int_to_ptr: bool,
        world2_active: bool,
    ) -> Self {
        let world = if raw_alloc || (world2_active && int_to_ptr) {
            PtrWorldKind::MixedStraddling {
                needs_w2_guard: world2_active,
                needs_blk_check: raw_alloc,
            }
        } else {
            PtrWorldKind::World1Managed
        };
        Self {
            world,
            byte_view: global_byte_view,
            may_be_raw_alloc: raw_alloc,
            has_int_to_ptr: int_to_ptr,
            touches_raw_bytes: raw_alloc || int_to_ptr || !global_byte_view.elide_scale_scalar(),
            scalar_only_raw_alloc: false,
        }
    }

    #[inline]
    pub const fn join(self, other: Self) -> Self {
        Self {
            world: self.world.join(other.world),
            byte_view: self.byte_view.join(other.byte_view),
            may_be_raw_alloc: self.may_be_raw_alloc || other.may_be_raw_alloc,
            has_int_to_ptr: self.has_int_to_ptr || other.has_int_to_ptr,
            touches_raw_bytes: self.touches_raw_bytes || other.touches_raw_bytes,
            scalar_only_raw_alloc: self.scalar_only_raw_alloc && other.scalar_only_raw_alloc,
        }
    }

    #[inline]
    pub const fn flows_into(self, target: Self) -> bool {
        self.world.flows_into(target.world)
            && (self.byte_view as u8) <= (target.byte_view as u8)
            && (!self.may_be_raw_alloc || target.may_be_raw_alloc)
            && (!self.has_int_to_ptr || target.has_int_to_ptr)
            && (!self.touches_raw_bytes || target.touches_raw_bytes)
            && (!self.scalar_only_raw_alloc || target.scalar_only_raw_alloc)
    }
}

/// Whole-program solver knobs passed into [`solve_ptr_world`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PtrWorldSolveConfig {
    flags: u8,
    pub world2_mode: World2Mode,
    pub global_byte_view: ComponentByteView,
}

impl PtrWorldSolveConfig {
    const DEFAULT_ALLOCATOR: u8 = 1 << 0;
    const OPTIMIZED: u8 = 1 << 1;
    const GLOBAL_RAW_ALLOC_REACHABLE: u8 = 1 << 2;
    const GLOBAL_HAS_INT_TO_PTR: u8 = 1 << 3;

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "const config constructor mirroring independent whole-program mode flags"
    )]
    pub const fn from_modes(
        default_allocator: bool,
        optimized: bool,
        world2_mode: World2Mode,
        global_byte_view: ByteViewMode,
        global_raw_alloc_reachable: bool,
        global_has_int_to_ptr: bool,
    ) -> Self {
        let mut flags = 0u8;
        if default_allocator {
            flags |= Self::DEFAULT_ALLOCATOR;
        }
        if optimized {
            flags |= Self::OPTIMIZED;
        }
        if global_raw_alloc_reachable {
            flags |= Self::GLOBAL_RAW_ALLOC_REACHABLE;
        }
        if global_has_int_to_ptr {
            flags |= Self::GLOBAL_HAS_INT_TO_PTR;
        }
        Self {
            flags,
            world2_mode,
            global_byte_view: ComponentByteView::from_mode(global_byte_view),
        }
    }

    #[inline]
    pub const fn default_allocator(self) -> bool {
        (self.flags & Self::DEFAULT_ALLOCATOR) != 0
    }

    #[inline]
    pub const fn optimized(self) -> bool {
        (self.flags & Self::OPTIMIZED) != 0
    }

    #[inline]
    pub const fn global_raw_alloc_reachable(self) -> bool {
        (self.flags & Self::GLOBAL_RAW_ALLOC_REACHABLE) != 0
    }

    #[inline]
    pub const fn global_has_int_to_ptr(self) -> bool {
        (self.flags & Self::GLOBAL_HAS_INT_TO_PTR) != 0
    }
}

/// Canonical, deterministic, postcard-serializable per-partition pointer-world graph summary.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PtrWorldPartitionSummary {
    /// Undirected canonical pointer-flow edges `(min(a, b), max(a, b))`.
    pub edges: BTreeSet<(PtrNode, PtrNode)>,
    /// Local evidence flags attached to canonical nodes.
    pub node_flags: BTreeMap<PtrNode, ComponentFlags>,
    /// Struct definitions whose address (or a by-value embedded child's address) flows into the
    /// mapped canonical nodes, for per-struct `smi_u32_fields` / `split_i64_fields` filtering.
    pub struct_ptr_nodes: BTreeMap<DefinitionId, BTreeSet<PtrNode>>,
    /// Per-item `(param_count, touched_ptr_nodes)` for post-`abi_flat` item-level fallback summaries.
    pub item_nodes: BTreeMap<ItemId, (u16, BTreeSet<PtrNode>)>,
    /// Vtable method bindings `(trait_def, vtable_slot, method_item)` resolved against whole-program
    /// pointer-carrying `FnParam`/`FnRet` nodes inside [`solve_ptr_world`] (zero sibling decoding).
    pub vtable_methods: BTreeSet<(Option<DefinitionId>, u32, ItemId)>,
    /// Directed `(outer_ptr, inner_ptr)` dependencies where a thin raw pointer `inner_ptr` is
    /// loaded/stored through `outer_ptr`: `outer_ptr` may only stay `World2Linear` if `inner_ptr`
    /// is also `World2Linear` (never store a World-1 JS object into a World-2 32-bit slot).
    pub stored_ptr_deps: BTreeSet<(PtrNode, PtrNode)>,
    /// Whether any unreachable-body / JS fallback item forces opaque conservative taint.
    pub has_opaque_fallback: bool,
}

impl PtrWorldPartitionSummary {
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
            && self.node_flags.is_empty()
            && self.struct_ptr_nodes.is_empty()
            && self.item_nodes.is_empty()
            && self.vtable_methods.is_empty()
            && self.stored_ptr_deps.is_empty()
            && !self.has_opaque_fallback
    }
    pub fn add_edge(&mut self, a: PtrNode, b: PtrNode) {
        if a == b {
            return;
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        self.edges.insert(pair);
    }

    pub fn add_stored_ptr_dep(&mut self, outer: PtrNode, inner: PtrNode) {
        self.stored_ptr_deps.insert((outer, inner));
    }

    pub fn add_flags(&mut self, node: PtrNode, flags: ComponentFlags) {
        if flags.is_empty() && !matches!(node, PtrNode::AllocSite { .. } | PtrNode::OpaqueExternal)
        {
            return;
        }
        self.node_flags
            .entry(node)
            .or_default()
            .join_in_place(flags);
    }

    pub fn record_struct_node(&mut self, def: DefinitionId, node: PtrNode) {
        self.struct_ptr_nodes.entry(def).or_default().insert(node);
    }

    pub fn record_item_node(&mut self, item: ItemId, param_count: u16, node: PtrNode) {
        let entry = self
            .item_nodes
            .entry(item)
            .or_insert_with(|| (param_count, BTreeSet::new()));
        if entry.0 == 0 && param_count > 0 {
            entry.0 = param_count;
        }
        entry.1.insert(node);
    }

    pub fn record_item(&mut self, item: ItemId, param_count: u16) {
        self.item_nodes
            .entry(item)
            .or_insert_with(|| (param_count, BTreeSet::new()));
    }

    pub fn merge(&mut self, other: &Self) {
        self.edges.extend(other.edges.iter().copied());
        for (&node, &flags) in &other.node_flags {
            self.node_flags
                .entry(node)
                .or_default()
                .join_in_place(flags);
        }
        for (&def, nodes) in &other.struct_ptr_nodes {
            self.struct_ptr_nodes
                .entry(def)
                .or_default()
                .extend(nodes.iter().copied());
        }
        for (&item, (pc, nodes)) in &other.item_nodes {
            let entry = self
                .item_nodes
                .entry(item)
                .or_insert_with(|| (*pc, BTreeSet::new()));
            if entry.0 == 0 && *pc > 0 {
                entry.0 = *pc;
            }
            entry.1.extend(nodes.iter().copied());
        }
        self.vtable_methods
            .extend(other.vtable_methods.iter().copied());
        self.stored_ptr_deps
            .extend(other.stored_ptr_deps.iter().copied());
        self.has_opaque_fallback |= other.has_opaque_fallback;
    }

    /// Merges a collection of partition summaries deterministically.
    #[cfg(test)]
    pub fn merge_all<'a>(parts: impl IntoIterator<Item = &'a Self>) -> Self {
        let mut out = Self::default();
        for part in parts {
            out.merge(part);
        }
        out
    }

    /// Encodes this summary into deterministic postcard tuple bytes (no direct `serde` dep).
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let enc_node = |n: PtrNode| -> (u8, u64, u64, u128, u32, u32) {
            match n {
                PtrNode::FnParam { item, param_idx } => (
                    0,
                    item.definition.crate_id,
                    item.definition.local_hash,
                    item.instantiation,
                    u32::from(param_idx),
                    0,
                ),
                PtrNode::FnRet { item } => (
                    1,
                    item.definition.crate_id,
                    item.definition.local_hash,
                    item.instantiation,
                    0,
                    0,
                ),
                PtrNode::ParamPointee { item, param_idx } => (
                    2,
                    item.definition.crate_id,
                    item.definition.local_hash,
                    item.instantiation,
                    u32::from(param_idx),
                    0,
                ),
                PtrNode::RetPointee { item } => (
                    3,
                    item.definition.crate_id,
                    item.definition.local_hash,
                    item.instantiation,
                    0,
                    0,
                ),
                PtrNode::AdtField {
                    def,
                    type_hash,
                    variant,
                    field,
                } => (
                    4,
                    def.crate_id,
                    def.local_hash,
                    type_hash,
                    variant.unwrap_or(u32::MAX),
                    field,
                ),
                PtrNode::AnonField { type_hash, field } => (5, 0, 0, type_hash, field, 0),
                PtrNode::IndirectPointee { pointee_hash } => (6, 0, 0, pointee_hash, 0, 0),
                PtrNode::Static { name_hash } => (7, 0, 0, name_hash, 0, 0),
                PtrNode::AllocSite {
                    item,
                    block,
                    op_idx,
                } => (
                    8,
                    item.definition.crate_id,
                    item.definition.local_hash,
                    item.instantiation,
                    block,
                    op_idx,
                ),
                PtrNode::LocalClass { item, local_id } => (
                    9,
                    item.definition.crate_id,
                    item.definition.local_hash,
                    item.instantiation,
                    local_id,
                    0,
                ),
                PtrNode::IndirectSig { sig_hash, slot } => {
                    let (st, si) = match slot {
                        IndirectSlot::Param(i) => (1u32, u32::from(i)),
                        IndirectSlot::Ret => (0u32, 0u32),
                    };
                    (10, 0, 0, sig_hash, st, si)
                }
                PtrNode::DynVtableSlot {
                    trait_def,
                    vtable_slot,
                    slot,
                } => {
                    let (tag, cid, lh) = match trait_def {
                        Some(d) => (11u8, d.crate_id, d.local_hash),
                        None => (12u8, 0, 0),
                    };
                    let packed = match slot {
                        IndirectSlot::Ret => u32::MAX,
                        IndirectSlot::Param(i) => u32::from(i),
                    };
                    (tag, cid, lh, 0, vtable_slot, packed)
                }
                PtrNode::OpaqueExternal => (13, 0, 0, 0, 0, 0),
            }
        };
        let mut node_pool: Vec<PtrNode> = Vec::new();
        let mut node_idx: BTreeMap<PtrNode, u32> = BTreeMap::new();
        let mut intern = |n: PtrNode| -> u32 {
            if let Some(&id) = node_idx.get(&n) {
                return id;
            }
            let id = node_pool.len() as u32;
            node_pool.push(n);
            node_idx.insert(n, id);
            id
        };
        let edges: Vec<(u32, u32)> = self
            .edges
            .iter()
            .map(|&(a, b)| (intern(a), intern(b)))
            .collect();
        let flags: Vec<(u32, u16)> = self
            .node_flags
            .iter()
            .map(|(&n, &f)| (intern(n), f.encode_wire()))
            .collect();
        let structs: Vec<(u64, u64, Vec<u32>)> = self
            .struct_ptr_nodes
            .iter()
            .map(|(&d, ns)| {
                (
                    d.crate_id,
                    d.local_hash,
                    ns.iter().map(|&n| intern(n)).collect(),
                )
            })
            .collect();
        let items: Vec<(u64, u64, u128, u16, Vec<u32>)> = self
            .item_nodes
            .iter()
            .map(|(&it, (pc, ns))| {
                (
                    it.definition.crate_id,
                    it.definition.local_hash,
                    it.instantiation,
                    *pc,
                    ns.iter().map(|&n| intern(n)).collect(),
                )
            })
            .collect();
        type WireVtableMethod = (Option<(u64, u64)>, u32, u64, u64, u128);
        let vtables_wire: Vec<WireVtableMethod> = self
            .vtable_methods
            .iter()
            .map(|&(td, slot, it)| {
                (
                    td.map(|d| (d.crate_id, d.local_hash)),
                    slot,
                    it.definition.crate_id,
                    it.definition.local_hash,
                    it.instantiation,
                )
            })
            .collect();
        let stored_deps_wire: Vec<(u32, u32)> = self
            .stored_ptr_deps
            .iter()
            .map(|&(o, i)| (intern(o), intern(i)))
            .collect();
        let nodes_wire: Vec<(u8, u64, u64, u128, u32, u32)> =
            node_pool.into_iter().map(enc_node).collect();
        let wire = (
            nodes_wire,
            edges,
            flags,
            structs,
            items,
            vtables_wire,
            stored_deps_wire,
            self.has_opaque_fallback,
        );
        postcard::to_allocvec(&wire)
            .expect("invariant: PtrWorldPartitionSummary postcard serialization is infallible")
    }

    /// Decodes a [`PtrWorldPartitionSummary`] from postcard tuple bytes, failing closed on corruption.
    pub fn from_wire_bytes(bytes: &[u8]) -> Option<Self> {
        type WireNode = (u8, u64, u64, u128, u32, u32);
        type WireVtableMethod = (Option<(u64, u64)>, u32, u64, u64, u128);
        type WireSummary = (
            Vec<WireNode>,
            Vec<(u32, u32)>,
            Vec<(u32, u16)>,
            Vec<(u64, u64, Vec<u32>)>,
            Vec<(u64, u64, u128, u16, Vec<u32>)>,
            Vec<WireVtableMethod>,
            Vec<(u32, u32)>,
            bool,
        );
        let (
            (
                nodes_wire,
                edges_raw,
                flags_raw,
                structs_raw,
                items_raw,
                vtables_raw,
                stored_deps_raw,
                has_opaque_fallback,
            ),
            rest,
        ) = postcard::take_from_bytes::<WireSummary>(bytes).ok()?;
        if !rest.is_empty() {
            return None;
        }
        let mk_item = |cid: u64, lh: u64, inst: u128| ItemId {
            definition: DefinitionId {
                crate_id: cid,
                local_hash: lh,
            },
            instantiation: inst,
        };
        let mut nodes = Vec::with_capacity(nodes_wire.len());
        for (tag, a, b, inst, c, d) in nodes_wire {
            let n = match tag {
                0 => PtrNode::FnParam {
                    item: mk_item(a, b, inst),
                    param_idx: u16::try_from(c).ok()?,
                },
                1 => PtrNode::FnRet {
                    item: mk_item(a, b, inst),
                },
                2 => PtrNode::ParamPointee {
                    item: mk_item(a, b, inst),
                    param_idx: u16::try_from(c).ok()?,
                },
                3 => PtrNode::RetPointee {
                    item: mk_item(a, b, inst),
                },
                4 => PtrNode::AdtField {
                    def: DefinitionId {
                        crate_id: a,
                        local_hash: b,
                    },
                    type_hash: inst,
                    variant: (c != u32::MAX).then_some(c),
                    field: d,
                },
                5 => PtrNode::AnonField {
                    type_hash: inst,
                    field: c,
                },
                6 => PtrNode::IndirectPointee { pointee_hash: inst },
                7 => PtrNode::Static { name_hash: inst },
                8 => PtrNode::AllocSite {
                    item: mk_item(a, b, inst),
                    block: c,
                    op_idx: d,
                },
                9 => PtrNode::LocalClass {
                    item: mk_item(a, b, inst),
                    local_id: c,
                },
                10 => PtrNode::IndirectSig {
                    sig_hash: inst,
                    slot: match c {
                        0 => IndirectSlot::Ret,
                        1 => IndirectSlot::Param(u16::try_from(d).ok()?),
                        _ => return None,
                    },
                },
                11 | 12 => PtrNode::DynVtableSlot {
                    trait_def: (tag == 11).then_some(DefinitionId {
                        crate_id: a,
                        local_hash: b,
                    }),
                    vtable_slot: c,
                    slot: if d == u32::MAX {
                        IndirectSlot::Ret
                    } else {
                        IndirectSlot::Param(u16::try_from(d).ok()?)
                    },
                },
                13 => PtrNode::OpaqueExternal,
                _ => return None,
            };
            nodes.push(n);
        }
        let get = |idx: u32| nodes.get(idx as usize).copied();
        let mut out = Self {
            has_opaque_fallback,
            ..Self::default()
        };
        for (ia, ib) in edges_raw {
            out.add_edge(get(ia)?, get(ib)?);
        }
        for (ni, bits) in flags_raw {
            out.add_flags(get(ni)?, ComponentFlags::decode_wire(bits)?);
        }
        for (io, ii) in stored_deps_raw {
            out.add_stored_ptr_dep(get(io)?, get(ii)?);
        }
        for (cid, lh, ns) in structs_raw {
            let def = DefinitionId {
                crate_id: cid,
                local_hash: lh,
            };
            for ni in ns {
                out.record_struct_node(def, get(ni)?);
            }
        }
        for (cid, lh, inst, pc, ns) in items_raw {
            let item = mk_item(cid, lh, inst);
            out.record_item(item, pc);
            for ni in ns {
                out.record_item_node(item, pc, get(ni)?);
            }
        }
        for (td, slot, cid, lh, inst) in vtables_raw {
            let trait_def = td.map(|(tcid, tlh)| DefinitionId {
                crate_id: tcid,
                local_hash: tlh,
            });
            out.vtable_methods
                .insert((trait_def, slot, mk_item(cid, lh, inst)));
        }
        Some(out)
    }
}

/// Whole-program solved per-component pointer-world plan.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PtrWorldPlan {
    pub components: IndexVec<PtrComponentId, ComponentSummary>,
    pub node_to_component: BTreeMap<PtrNode, PtrComponentId>,
    /// Per-item `(pre_abi_flat_param_count, item_join_summary)` for known reachable items.
    pub item_summaries: BTreeMap<ItemId, (u16, ComponentSummary)>,
    /// Struct definitions whose pointer (or enclosing struct pointer) escapes into a raw-byte /
    /// non-World-1 component and therefore must be excluded from `smi_u32_fields` / `split_i64_fields`.
    pub escaped_raw_byte_structs: BTreeSet<DefinitionId>,
    /// Whether every component touching a `u16` pointer is `World1Managed` + `ProxyFreeElideScalar`.
    pub u16_pure_world1: bool,
    /// Whether at least one component qualified for `PtrWorldKind::World2Linear`.
    pub any_world2_linear: bool,
    pub opaque_component: PtrComponentId,
    pub config: PtrWorldSolveConfig,
}

impl PtrWorldPlan {
    #[inline]
    pub fn opaque_summary(&self) -> ComponentSummary {
        self.components[self.opaque_component]
    }

    #[cfg(test)]
    #[inline]
    pub fn component_of(&self, node: &PtrNode) -> Option<PtrComponentId> {
        self.node_to_component.get(node).copied()
    }

    #[inline]
    pub fn node_summary(&self, node: &PtrNode) -> Option<ComponentSummary> {
        self.node_to_component
            .get(node)
            .map(|&cid| self.components[cid])
    }

    /// Whether struct `def` has any pointer reaching a `RawByteDerefs` / raw-byte / non-World-1
    /// component (used to filter `smi_u32_fields` and `split_i64_fields` per struct instead of
    /// wiping them program-wide).
    #[inline]
    pub fn struct_escapes_to_raw_byte_derefs(&self, def: DefinitionId) -> bool {
        self.escaped_raw_byte_structs.contains(&def)
    }

    /// Whether every `u16`-pointer component in the program is `World1Managed` +
    /// `ProxyFreeElideScalar`.
    #[inline]
    pub fn u16_component_is_pure_world1(&self) -> bool {
        self.u16_pure_world1
    }

    /// Whether connected component `cid` may carry raw-allocated, World-2 linear, or
    /// non-World-1 pointers (fails closed on out-of-range IDs).
    #[inline]
    pub fn component_has_raw_alloc(&self, cid: PtrComponentId) -> bool {
        self.components
            .get(cid)
            .is_none_or(|cs| cs.may_be_raw_alloc || !cs.world.is_world1_managed())
    }

    /// Whether canonical [`PtrNode`] `node` is proven free of raw allocations, World-2 linear
    /// components, and mixed-straddling components.
    ///
    /// A node absent from `node_to_component` never carried a pointer in any reachable function.
    #[inline]
    pub fn node_is_free_of_raw_alloc(&self, node: &PtrNode) -> bool {
        self.node_to_component
            .get(node)
            .is_none_or(|&cid| !self.component_has_raw_alloc(cid))
    }

    /// Whether ADT (struct/enum/union) or synthetic tuple `def` is proven not to escape into
    /// any raw-alloc, raw-byte, World-2, or opaque component.
    #[inline]
    pub fn adt_def_is_free_of_raw_alloc(&self, def: DefinitionId) -> bool {
        !self.escaped_raw_byte_structs.contains(&def)
    }

    /// Fast path: `true` iff no component in the solved pointer graph has raw allocations or
    /// non-World-1 pointers.
    #[inline]
    pub fn all_components_free_of_raw_alloc(&self) -> bool {
        !self.config.global_raw_alloc_reachable()
            && !self.any_world2_linear
            && self
                .components
                .iter()
                .all(|cs| !cs.may_be_raw_alloc && cs.world.is_world1_managed())
    }

    /// Component-scoped raw-allocation isolation check for `ty`: returns `true` iff `ty` (and
    /// every aggregate, `Vec<E, Global>`, `Box<P, Global>`, slice, array, or reference reachable
    /// inside `ty`) has zero pointer-graph overlap with any raw-alloc, World-2, raw-byte, or
    /// opaque component.
    ///
    /// Fails closed (`false`) on raw pointers, unions, opaques, closures, `dyn Trait`, `str`,
    /// bare non-`u16` primitives, or exceeded traversal depth whenever any raw-alloc/non-World-1
    /// component exists in the program.
    pub fn type_is_free_of_raw_alloc(&self, table: &TypeTable, ty: TypeId) -> bool {
        if self.all_components_free_of_raw_alloc() {
            return true;
        }
        let mut stack: Vec<(TypeId, bool)> = vec![(ty, false)];
        let mut visited: BTreeSet<(TypeId, bool)> = BTreeSet::new();
        let mut steps: usize = 0;
        while let Some((cur, inside_agg)) = stack.pop() {
            if !visited.insert((cur, inside_agg)) {
                continue;
            }
            steps += 1;
            if steps > 256 {
                return false;
            }
            // Handle `Vec<E, Global>` and `Box<P, Global>` BEFORE peeling so we do not conflate
            // distinct monomorphizations through shared `alloc::vec::Vec` / `alloc::boxed::Box`
            // `DefinitionId`s or transparent raw-pointer peels.
            if crate::analysis::heap::is_direct_global_vec_ty(table, cur) {
                let Some(desc) = table.get(cur) else {
                    return false;
                };
                if let TypeKind::Adt {
                    def,
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } = &desc.kind
                {
                    let th = graph::type_structural_hash(table, cur);
                    for fi in 0..fields.len() {
                        let node = PtrNode::AdtField {
                            def: *def,
                            type_hash: th,
                            variant: None,
                            field: fi as u32,
                        };
                        if !self.node_is_free_of_raw_alloc(&node) {
                            return false;
                        }
                    }
                }
                let Some(elem) = crate::analysis::heap::global_vec_elem_ty(table, cur) else {
                    return false;
                };
                stack.push((elem, false));
                continue;
            }
            if crate::analysis::heap::is_global_box_ty(table, cur) {
                let Some(TypeKind::Adt { args, .. }) = table.get(cur).map(|d| &d.kind) else {
                    return false;
                };
                let Some(&pointee) = args.first() else {
                    return false;
                };
                stack.push((pointee, false));
                continue;
            }

            let p = table.peeled(cur);
            if table.is_zst(p) {
                continue;
            }
            let Some(desc) = table.get(p) else {
                return false;
            };
            match &desc.kind {
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W16,
                } => {
                    if !inside_agg && !self.u16_pure_world1 {
                        return false;
                    }
                }
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Never => {
                    if !inside_agg {
                        return false;
                    }
                }
                TypeKind::Adt { def, kind, .. } => match kind {
                    AdtKind::Struct { fields, .. } => {
                        if !self.adt_def_is_free_of_raw_alloc(*def) {
                            return false;
                        }
                        let th = graph::type_structural_hash(table, p);
                        for (fi, f) in fields.iter().enumerate() {
                            let node = PtrNode::AdtField {
                                def: *def,
                                type_hash: th,
                                variant: None,
                                field: fi as u32,
                            };
                            if !self.node_is_free_of_raw_alloc(&node) {
                                return false;
                            }
                            stack.push((f.ty, true));
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        if !self.adt_def_is_free_of_raw_alloc(*def) {
                            return false;
                        }
                        let th = graph::type_structural_hash(table, p);
                        for (vi, v) in variants.iter().enumerate() {
                            for (fi, f) in v.fields.iter().enumerate() {
                                let node = PtrNode::AdtField {
                                    def: *def,
                                    type_hash: th,
                                    variant: Some(vi as u32),
                                    field: fi as u32,
                                };
                                if !self.node_is_free_of_raw_alloc(&node) {
                                    return false;
                                }
                                stack.push((f.ty, true));
                            }
                        }
                    }
                    AdtKind::Union { .. } | AdtKind::Opaque => return false,
                },
                TypeKind::Tuple(elems) => {
                    if elems.is_empty() {
                        continue;
                    }
                    let tdef = graph::ptr_world_tuple_def(table, p);
                    if !self.adt_def_is_free_of_raw_alloc(tdef) {
                        return false;
                    }
                    let th = graph::type_structural_hash(table, p);
                    for (fi, &e) in elems.iter().enumerate() {
                        let node = PtrNode::AnonField {
                            type_hash: th,
                            field: fi as u32,
                        };
                        if !self.node_is_free_of_raw_alloc(&node) {
                            return false;
                        }
                        stack.push((e, true));
                    }
                }
                TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                    let node = PtrNode::AnonField {
                        type_hash: graph::type_structural_hash(table, p),
                        field: 0,
                    };
                    if !self.node_is_free_of_raw_alloc(&node) {
                        return false;
                    }
                    stack.push((*element, inside_agg));
                }
                TypeKind::Reference { pointee, .. } => {
                    stack.push((*pointee, false));
                }
                TypeKind::RawPointer { .. }
                | TypeKind::Str
                | TypeKind::Opaque
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Closure { .. }
                | TypeKind::Coroutine(_)
                | TypeKind::CoroutineClosure { .. }
                | TypeKind::Foreign(_)
                | TypeKind::Pattern(_) => return false,
            }
        }
        true
    }

    /// Whether any component qualified for direct `World2Linear` allocation and loads/stores.
    #[cfg(test)]
    #[inline]
    pub const fn any_world2_linear(&self) -> bool {
        self.any_world2_linear
    }

    /// Whether whole-program pointer-world solving proved at least one `World2Linear` component
    /// that can automatically activate `World2Mode::Active { all_raw: false }`.
    #[inline]
    pub const fn should_auto_enable_world2(&self) -> bool {
        solve::should_auto_enable_world2(self)
    }

    /// Resolves per-`ValueId` and per-raw-alloc-site summaries for a single (possibly post-Phase-O
    /// or post-`abi_flat`) function during Phase C lowering.
    pub fn resolve_func<I: PtrItemLookup>(
        &self,
        item: ItemId,
        func: &Func,
        interns: &Interns,
        items: &I,
        heap: &HeapPlan,
    ) -> FnPtrWorld {
        graph::resolve_func_ptr_world(self, item, func, interns, items, heap)
    }

    /// Narrow deterministic hash of ONLY the partition-relevant slice of this [`PtrWorldPlan`],
    /// so unrelated partitions adding disconnected pointer components never bust this partition's
    /// ThinLTO cache key.
    pub fn update_partition_hash<'a>(
        &self,
        h: &mut mires_object::jir::hash::Hasher128,
        item_summaries: impl IntoIterator<Item = &'a PtrWorldPartitionSummary>,
        referenced_adt_defs: &[DefinitionId],
    ) {
        fn hash_summary(h: &mut mires_object::jir::hash::Hasher128, c: ComponentSummary) {
            let wtag: u8 = match c.world {
                PtrWorldKind::World1Managed => 0,
                PtrWorldKind::World2Linear => 1,
                PtrWorldKind::MixedStraddling {
                    needs_w2_guard,
                    needs_blk_check,
                } => 2 | (u8::from(needs_w2_guard) << 2) | (u8::from(needs_blk_check) << 3),
            };
            h.write(&[
                wtag,
                c.byte_view as u8,
                u8::from(c.may_be_raw_alloc),
                u8::from(c.has_int_to_ptr),
                u8::from(c.touches_raw_bytes),
                u8::from(c.scalar_only_raw_alloc),
            ]);
        }

        let mut nodes: BTreeSet<PtrNode> = BTreeSet::new();
        let mut items: BTreeSet<ItemId> = BTreeSet::new();
        for s in item_summaries {
            for &(a, b) in &s.edges {
                nodes.insert(a);
                nodes.insert(b);
            }
            for &(o, i) in &s.stored_ptr_deps {
                nodes.insert(o);
                nodes.insert(i);
            }
            for &n in s.node_flags.keys() {
                nodes.insert(n);
            }
            for ns in s.struct_ptr_nodes.values() {
                nodes.extend(ns.iter().copied());
            }
            for (&id, (_, ns)) in &s.item_nodes {
                items.insert(id);
                nodes.extend(ns.iter().copied());
            }
        }
        h.write(&[u8::from(self.u16_pure_world1)]);
        h.write(&(nodes.len() as u32).to_le_bytes());
        for node in nodes {
            if let Some(s) = self.node_summary(&node) {
                h.write(&[1]);
                hash_summary(h, s);
            } else {
                h.write(&[0]);
            }
        }
        h.write(&(items.len() as u32).to_le_bytes());
        for id in items {
            if let Some(&(pc, sum)) = self.item_summaries.get(&id) {
                h.write(&[1]);
                h.write(&pc.to_le_bytes());
                hash_summary(h, sum);
            } else {
                h.write(&[0]);
                hash_summary(h, self.opaque_summary());
            }
        }
        if !self.escaped_raw_byte_structs.is_empty() {
            let mut sorted_defs: Vec<DefinitionId> = referenced_adt_defs.to_vec();
            sorted_defs.sort_unstable();
            sorted_defs.dedup();
            for def in sorted_defs {
                if self.escaped_raw_byte_structs.contains(&def) {
                    h.write(&[1]);
                    h.write(&def.crate_id.to_le_bytes());
                    h.write(&def.local_hash.to_le_bytes());
                }
            }
        }
        h.write(&[0xFF]);
    }
}

/// Per-function resolved pointer-world lookup table attached to `JsCx` during Phase C lowering.
#[derive(Clone, Debug)]
pub struct FnPtrWorld {
    val_summaries: IndexVec<ValueId, ComponentSummary>,
    cell_summaries: IndexVec<CellId, ComponentSummary>,
    func_join: ComponentSummary,
    default_summary: ComponentSummary,
}

impl FnPtrWorld {
    #[inline]
    pub fn summary_of(&self, v: ValueId) -> ComponentSummary {
        self.val_summaries
            .get(v)
            .copied()
            .unwrap_or(self.default_summary)
    }

    #[inline]
    pub fn cell_summary_of(&self, c: CellId) -> ComponentSummary {
        self.cell_summaries
            .get(c)
            .copied()
            .unwrap_or(self.default_summary)
    }

    #[inline]
    pub fn func_join(&self) -> ComponentSummary {
        self.func_join
    }
}

/// Runs the whole-program monolithic pointer-world analysis over reachable items.
pub fn analyze_ptr_world<F: Borrow<Func>>(
    items: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    reachable: &BTreeSet<JsName>,
    roots: &BTreeSet<JsName>,
    skip: &PtrSkipContext<'_>,
    config: PtrWorldSolveConfig,
) -> PtrWorldPlan {
    let summary = extract_partition_ptr_world(items, funcs, reachable, roots, skip);
    solve_ptr_world(&summary, config)
}

/// Helper checking whether `MIRES_WITNESS_CHECK` is enabled in the environment.
pub fn witness_check_enabled() -> bool {
    crate::env::knob_enabled(crate::env::EnvKnob::WitnessCheck)
}

pub(crate) fn is_vec_op_for_heap(op: mires_object::jir::semantic::StandardOperation) -> bool {
    graph::is_vec_std_op(op)
}
