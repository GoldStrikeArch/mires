//! Strongly typed local union-find over a function's values, cells, and canonical [`PtrNode`]s.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{CellId, ValueId};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::jir::semantic::DefinitionId;

use super::super::{ComponentFlags, PtrNode};

/// Dense index into [`LocalUf`] covering values (`0..val_len`), cells
/// (`val_len..val_len + cell_len`), and dynamically interned canonical [`PtrNode`]s.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) struct LocalNodeId(u32);

impl Idx for LocalNodeId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("LocalNodeId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

struct LocalUfSlot {
    parent: LocalNodeId,
    flags: ComponentFlags,
    nodes: Vec<PtrNode>,
    structs: BTreeSet<DefinitionId>,
}

/// Local iterative union-find over a function's `ValueId`s + `CellId`s + canonical `PtrNode`s.
pub(super) struct LocalUf {
    slots: IndexVec<LocalNodeId, LocalUfSlot>,
    node_id: BTreeMap<PtrNode, LocalNodeId>,
    val_len: usize,
    cell_len: usize,
}

impl LocalUf {
    pub(super) fn new(num_vals: usize, num_cells: usize) -> Self {
        let total = num_vals + num_cells;
        let slots = IndexVec::from_fn(total, |id| LocalUfSlot {
            parent: id,
            flags: ComponentFlags::default(),
            nodes: Vec::new(),
            structs: BTreeSet::new(),
        });
        Self {
            slots,
            node_id: BTreeMap::new(),
            val_len: num_vals,
            cell_len: num_cells,
        }
    }

    #[inline]
    pub(super) fn indices(
        &self,
    ) -> impl DoubleEndedIterator<Item = LocalNodeId> + ExactSizeIterator {
        self.slots.indices()
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(super) fn val(&self, v: ValueId) -> LocalNodeId {
        debug_assert!(v.index() < self.val_len);
        LocalNodeId::new(v.index())
    }

    #[inline]
    pub(super) fn cell(&self, c: CellId) -> LocalNodeId {
        debug_assert!(c.index() < self.cell_len);
        LocalNodeId::new(self.val_len + c.index())
    }

    pub(super) fn canonical(&mut self, node: PtrNode) -> LocalNodeId {
        if let Some(&id) = self.node_id.get(&node) {
            return id;
        }
        let id = self.slots.next_idx();
        let pushed = self.slots.push(LocalUfSlot {
            parent: id,
            flags: ComponentFlags::default(),
            nodes: vec![node],
            structs: BTreeSet::new(),
        });
        debug_assert_eq!(id, pushed);
        self.node_id.insert(node, id);
        id
    }

    pub(super) fn find(&mut self, mut x: LocalNodeId) -> LocalNodeId {
        while self.slots[x].parent != x {
            let p = self.slots[x].parent;
            let gp = self.slots[p].parent;
            self.slots[x].parent = gp;
            x = gp;
        }
        x
    }

    pub(super) fn union(&mut self, a: LocalNodeId, b: LocalNodeId) -> LocalNodeId {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return ra;
        }
        let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.slots[drop].parent = keep;
        let df = self.slots[drop].flags;
        self.slots[keep].flags.join_in_place(df);
        let dn = std::mem::take(&mut self.slots[drop].nodes);
        self.slots[keep].nodes.extend(dn);
        let ds = std::mem::take(&mut self.slots[drop].structs);
        self.slots[keep].structs.extend(ds);
        keep
    }

    pub(super) fn add_flag(&mut self, x: LocalNodeId, f: impl FnOnce(&mut ComponentFlags)) {
        let r = self.find(x);
        f(&mut self.slots[r].flags);
    }

    pub(super) fn add_struct(&mut self, x: LocalNodeId, def: DefinitionId) {
        let r = self.find(x);
        self.slots[r].structs.insert(def);
    }

    pub(super) fn link_node(&mut self, x: LocalNodeId, node: PtrNode) {
        let nid = self.canonical(node);
        self.union(x, nid);
    }

    #[inline]
    pub(super) fn flags_of(&self, root: LocalNodeId) -> ComponentFlags {
        self.slots[root].flags
    }

    #[inline]
    pub(super) fn nodes_of(&self, root: LocalNodeId) -> &[PtrNode] {
        &self.slots[root].nodes
    }

    pub(super) fn take_class_data(
        &mut self,
        root: LocalNodeId,
    ) -> (ComponentFlags, Vec<PtrNode>, BTreeSet<DefinitionId>) {
        let slot = &mut self.slots[root];
        (
            slot.flags,
            std::mem::take(&mut slot.nodes),
            std::mem::take(&mut slot.structs),
        )
    }
}

/// Identifies what canonical/local slot a pointer value points INTO (for 1-level pointee tracking
/// of `&mut self.field` / `&mut local_cell` / `FnParam` without merging unrelated `&mut *mut u8`).
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum PointeeTarget {
    LocalCell(CellId),
    LocalValue(ValueId),
    Node(PtrNode),
}

impl PointeeTarget {
    pub(super) fn link_node(self, uf: &mut LocalUf, node: PtrNode) {
        match self {
            Self::LocalCell(c) => uf.link_node(uf.cell(c), node),
            Self::LocalValue(v) => uf.link_node(uf.val(v), node),
            Self::Node(n) => {
                let a = uf.canonical(n);
                let b = uf.canonical(node);
                uf.union(a, b);
            }
        }
    }

    pub(super) fn uf_id(self, uf: &mut LocalUf) -> LocalNodeId {
        match self {
            Self::LocalCell(c) => uf.cell(c),
            Self::LocalValue(v) => uf.val(v),
            Self::Node(n) => uf.canonical(n),
        }
    }
}
