//! `system.ts` of alien-signals: nodes, links and the walks that never call user code.
//!
//! The original's nodes and links point at each other. Here both live in slot arenas and refer to
//! each other by typed index, which is what safe Rust signal libraries do. Freed slots are reused.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::num::NonZeroU32;
use core::ops::{Index, IndexMut};

use crate::runtime::Runtime;

pub type Getter<'a> = Box<dyn FnMut(&mut Runtime<'a>) -> i32 + 'a>;
pub type Cleanup<'a> = Box<dyn FnOnce(&mut Runtime<'a>) + 'a>;
pub type EffectFn<'a> = Box<dyn FnMut(&mut Runtime<'a>) -> Option<Cleanup<'a>> + 'a>;

pub const MUTABLE: u8 = 1;
pub const WATCHING: u8 = 2;
pub const RECURSED_CHECK: u8 = 4;
pub const RECURSED: u8 = 8;
pub const DIRTY: u8 = 16;
pub const PENDING: u8 = 32;
pub const HAS_CHILD_EFFECT: u8 = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct NodeId(NonZeroU32);

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct LinkId(NonZeroU32);

/// The callback fields are `None` while the callback runs: it is moved out for the call, because it
/// gets the whole runtime as `&mut`.
pub enum Kind<'a> {
    Signal {
        current: i32,
        pending: i32,
    },
    Computed {
        value: i32,
        getter: Option<Getter<'a>>,
    },
    Effect {
        run: Option<EffectFn<'a>>,
        cleanup: Option<Cleanup<'a>>,
    },
    Scope,
    Vacant,
}

pub struct Node<'a> {
    pub flags: u8,
    pub deps: Option<LinkId>,
    pub deps_tail: Option<LinkId>,
    pub subs: Option<LinkId>,
    pub subs_tail: Option<LinkId>,
    pub kind: Kind<'a>,
    /// Counts the reuses of the slot, so that a queue entry or a handle can tell it is stale.
    generation: u32,
}

#[derive(Clone, Copy)]
pub struct Link {
    pub version: u32,
    pub dep: NodeId,
    pub sub: NodeId,
    pub prev_sub: Option<LinkId>,
    pub next_sub: Option<LinkId>,
    pub prev_dep: Option<LinkId>,
    pub next_dep: Option<LinkId>,
}

/// A node and the generation it was created in.
#[derive(Clone, Copy)]
pub struct NodeKey {
    pub id: NodeId,
    generation: u32,
}

/// Slot `i` holds id `i + 1`, so `Option<NodeId>` and `Option<LinkId>` are plain integers.
#[derive(Default)]
pub struct Nodes<'a> {
    slots: Vec<Node<'a>>,
    free: Vec<NodeId>,
}

#[derive(Default)]
pub struct Links {
    slots: Vec<Link>,
    free: Vec<LinkId>,
}

fn next_id(len: usize) -> NonZeroU32 {
    u32::try_from(len)
        .ok()
        .and_then(|len| NonZeroU32::MIN.checked_add(len))
        .expect("arena is full")
}

impl<'a> Index<NodeId> for Nodes<'a> {
    type Output = Node<'a>;
    #[inline]
    fn index(&self, id: NodeId) -> &Node<'a> {
        &self.slots[id.0.get() as usize - 1]
    }
}

impl<'a> IndexMut<NodeId> for Nodes<'a> {
    #[inline]
    fn index_mut(&mut self, id: NodeId) -> &mut Node<'a> {
        &mut self.slots[id.0.get() as usize - 1]
    }
}

impl Index<LinkId> for Links {
    type Output = Link;
    #[inline]
    fn index(&self, id: LinkId) -> &Link {
        &self.slots[id.0.get() as usize - 1]
    }
}

impl IndexMut<LinkId> for Links {
    #[inline]
    fn index_mut(&mut self, id: LinkId) -> &mut Link {
        &mut self.slots[id.0.get() as usize - 1]
    }
}

impl<'a> Nodes<'a> {
    pub fn insert(&mut self, kind: Kind<'a>, flags: u8) -> NodeId {
        let mut node = Node {
            flags,
            deps: None,
            deps_tail: None,
            subs: None,
            subs_tail: None,
            kind,
            generation: 0,
        };
        if let Some(id) = self.free.pop() {
            node.generation = self[id].generation;
            self[id] = node;
            id
        } else {
            let id = NodeId(next_id(self.slots.len()));
            self.slots.push(node);
            id
        }
    }

    /// Drops the callbacks of a disposed effect or scope and makes its slot reusable.
    pub fn remove(&mut self, id: NodeId) {
        let node = &mut self[id];
        node.kind = Kind::Vacant;
        node.generation = node.generation.wrapping_add(1);
        self.free.push(id);
    }

    pub fn key(&self, id: NodeId) -> NodeKey {
        NodeKey {
            id,
            generation: self[id].generation,
        }
    }

    /// The node of `key`, unless it has been removed.
    pub fn resolve(&self, key: NodeKey) -> Option<NodeId> {
        (self[key.id].generation == key.generation).then_some(key.id)
    }
}

impl Links {
    fn insert(&mut self, link: Link) -> LinkId {
        if let Some(id) = self.free.pop() {
            self[id] = link;
            id
        } else {
            let id = LinkId(next_id(self.slots.len()));
            self.slots.push(link);
            id
        }
    }

    pub fn remove(&mut self, id: LinkId) {
        self.free.push(id);
    }
}

/// The nodes, their links and the queue of notified effects.
#[derive(Default)]
pub struct Graph<'a> {
    pub nodes: Nodes<'a>,
    pub links: Links,
    pub queued: Vec<NodeKey>,
    /// The stack of `propagate`, empty between calls. The original allocates a cell per entry; a new
    /// `Vec` per call would allocate a buffer, so the buffer is kept.
    siblings: Vec<Option<LinkId>>,
}

impl Graph<'_> {
    /// Queues an effect after its watching ancestors.
    fn notify(&mut self, mut effect: NodeId) {
        let first_inserted = self.queued.len();
        loop {
            self.queued.push(self.nodes.key(effect));
            let node = &mut self.nodes[effect];
            node.flags &= !WATCHING;
            let Some(sub) = node.subs else { break };
            effect = self.links[sub].sub;
            if self.nodes[effect].flags & WATCHING == 0 {
                break;
            }
        }
        self.queued[first_inserted..].reverse();
    }

    pub fn link(&mut self, dep: NodeId, sub: NodeId, version: u32) {
        let prev_dep = self.nodes[sub].deps_tail;
        let next_dep = match prev_dep {
            Some(prev) => {
                let prev = &self.links[prev];
                if prev.dep == dep {
                    return;
                }
                prev.next_dep
            }
            None => self.nodes[sub].deps,
        };
        if let Some(next) = next_dep {
            let link = &mut self.links[next];
            if link.dep == dep {
                link.version = version;
                self.nodes[sub].deps_tail = next_dep;
                return;
            }
        }
        let prev_sub = self.nodes[dep].subs_tail;
        if let Some(prev) = prev_sub {
            let prev = &self.links[prev];
            if prev.version == version && prev.sub == sub {
                return;
            }
        }
        let new_link = Some(self.links.insert(Link {
            version,
            dep,
            sub,
            prev_dep,
            next_dep,
            prev_sub,
            next_sub: None,
        }));
        self.nodes[sub].deps_tail = new_link;
        self.nodes[dep].subs_tail = new_link;
        if let Some(next) = next_dep {
            self.links[next].prev_dep = new_link;
        }
        match prev_dep {
            Some(prev) => self.links[prev].next_dep = new_link,
            None => self.nodes[sub].deps = new_link,
        }
        match prev_sub {
            Some(prev) => self.links[prev].next_sub = new_link,
            None => self.nodes[dep].subs = new_link,
        }
    }

    pub fn propagate(&mut self, mut link: LinkId, inner_write: bool) {
        let mut next = self.links[link].next_sub;

        'top: loop {
            let sub_id = self.links[link].sub;
            let sub = &mut self.nodes[sub_id];
            let mut flags = sub.flags;

            if flags & (RECURSED_CHECK | RECURSED | DIRTY | PENDING) == 0 {
                sub.flags = if inner_write {
                    flags | PENDING | RECURSED
                } else {
                    flags | PENDING
                };
            } else if flags & (RECURSED_CHECK | RECURSED) == 0 {
                flags = 0;
            } else if flags & RECURSED_CHECK == 0 {
                sub.flags = (flags & !RECURSED) | PENDING;
            } else if flags & (DIRTY | PENDING) == 0 && self.is_valid_link(link, sub_id) {
                self.nodes[sub_id].flags = flags | RECURSED | PENDING;
                flags &= MUTABLE;
            } else {
                flags = 0;
            }

            if flags & WATCHING != 0 {
                self.notify(sub_id);
            }

            if flags & MUTABLE != 0 {
                if let Some(sub_subs) = self.nodes[sub_id].subs {
                    link = sub_subs;
                    let next_sub = self.links[link].next_sub;
                    if next_sub.is_some() {
                        self.siblings.push(next);
                        next = next_sub;
                    }
                    continue;
                }
            }

            if let Some(sibling) = next {
                link = sibling;
                next = self.links[link].next_sub;
                continue;
            }

            while let Some(value) = self.siblings.pop() {
                if let Some(sibling) = value {
                    link = sibling;
                    next = self.links[link].next_sub;
                    continue 'top;
                }
            }

            break;
        }
    }

    pub fn shallow_propagate(&mut self, first: Option<LinkId>) {
        let mut cursor = first;
        while let Some(link) = cursor {
            let Link {
                sub: sub_id,
                next_sub,
                ..
            } = self.links[link];
            let sub = &mut self.nodes[sub_id];
            let flags = sub.flags;
            if flags & (PENDING | DIRTY) == PENDING {
                sub.flags = flags | DIRTY;
                if flags & (WATCHING | RECURSED_CHECK) == WATCHING {
                    self.notify(sub_id);
                }
            }
            cursor = next_sub;
        }
    }

    fn is_valid_link(&self, check_link: LinkId, sub: NodeId) -> bool {
        let mut cursor = self.nodes[sub].deps_tail;
        while let Some(link) = cursor {
            if link == check_link {
                return true;
            }
            cursor = self.links[link].prev_dep;
        }
        false
    }
}
