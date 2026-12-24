//! `index.ts` of alien-signals, with `unlink` and `checkDirty` of `system.ts`, which call back into it.
//!
//! The original's module state is a [`Runtime`] value that every callback receives as `&mut`, so
//! there is no interior mutability. Signals and computeds live as long as the runtime; effects and
//! scopes are freed when they are disposed. A panic aborts, so nothing stands for `finally`.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::graph::{
    Cleanup, Graph, Kind, Link, LinkId, NodeId, NodeKey, DIRTY, HAS_CHILD_EFFECT, MUTABLE, PENDING,
    RECURSED_CHECK, WATCHING,
};

#[derive(Default)]
pub struct Runtime<'a> {
    graph: Graph<'a>,
    cycle: u32,
    run_depth: u32,
    batch_depth: u32,
    notify_index: usize,
    active_sub: Option<NodeId>,
    /// The stacks of the `check_dirty` calls in progress, one above the other: a getter can start a
    /// nested check.
    parents: Vec<LinkId>,
}

#[derive(Clone, Copy)]
pub struct Signal(NodeId);

#[derive(Clone, Copy)]
pub struct Computed(NodeId);

/// Disposes the effect or scope it was returned for. Dropping it does nothing, as in the original.
/// Disposing twice does nothing.
pub struct Disposer(NodeKey);

impl Signal {
    pub fn get(self, rt: &mut Runtime<'_>) -> i32 {
        rt.read_signal(self.0)
    }

    pub fn set(self, rt: &mut Runtime<'_>, value: i32) {
        rt.write_signal(self.0, value);
    }
}

impl Computed {
    pub fn get(self, rt: &mut Runtime<'_>) -> i32 {
        rt.read_computed(self.0)
    }
}

impl Disposer {
    pub fn dispose(&self, rt: &mut Runtime<'_>) {
        if let Some(node) = rt.graph.nodes.resolve(self.0) {
            rt.dispose_node(node);
        }
    }
}

impl<'a> Runtime<'a> {
    pub fn signal(&mut self, value: i32) -> Signal {
        Signal(self.graph.nodes.insert(
            Kind::Signal {
                current: value,
                pending: value,
            },
            MUTABLE,
        ))
    }

    pub fn computed(&mut self, getter: impl FnMut(&mut Self) -> i32 + 'a) -> Computed {
        let getter = Some(Box::new(getter) as Box<_>);
        Computed(
            self.graph
                .nodes
                .insert(Kind::Computed { value: 0, getter }, 0),
        )
    }

    pub fn effect(&mut self, run: impl FnMut(&mut Self) -> Option<Cleanup<'a>> + 'a) -> Disposer {
        let run = Some(Box::new(run) as Box<_>);
        let e = self.graph.nodes.insert(
            Kind::Effect { run, cleanup: None },
            WATCHING | RECURSED_CHECK,
        );
        let key = self.graph.nodes.key(e);
        let prev_sub = self.adopt(e);
        self.call_effect(e);
        self.end_tracking(e, prev_sub);
        self.free_if_disposed(e);
        Disposer(key)
    }

    pub fn effect_scope(&mut self, run: impl FnOnce(&mut Self)) -> Disposer {
        let e = self.graph.nodes.insert(Kind::Scope, MUTABLE);
        let key = self.graph.nodes.key(e);
        let prev_sub = self.adopt(e);
        run(self);
        self.active_sub = prev_sub;
        Disposer(key)
    }

    pub fn start_batch(&mut self) {
        self.batch_depth += 1;
    }

    pub fn end_batch(&mut self) {
        self.batch_depth -= 1;
        if self.batch_depth == 0 {
            self.flush();
        }
    }

    /// Makes `child` the active subscriber, links it to the previous one and returns that.
    fn adopt(&mut self, child: NodeId) -> Option<NodeId> {
        let prev_sub = self.active_sub.replace(child);
        if let Some(parent) = prev_sub {
            self.graph.link(child, parent, 0);
            self.graph.nodes[parent].flags |= HAS_CHILD_EFFECT;
        }
        prev_sub
    }

    fn unlink(&mut self, link: LinkId, sub: NodeId) {
        if let Some(dep) = self.detach(link, sub) {
            self.unwatched(dep);
        }
    }

    /// Removes the link from both lists and frees it. Returns its dependency if that has no
    /// subscriber left.
    fn detach(&mut self, link: LinkId, sub: NodeId) -> Option<NodeId> {
        let graph = &mut self.graph;
        let Link {
            dep,
            prev_dep,
            next_dep,
            next_sub,
            prev_sub,
            ..
        } = graph.links[link];
        match next_dep {
            Some(next) => graph.links[next].prev_dep = prev_dep,
            None => graph.nodes[sub].deps_tail = prev_dep,
        }
        match prev_dep {
            Some(prev) => graph.links[prev].next_dep = next_dep,
            None => graph.nodes[sub].deps = next_dep,
        }
        match next_sub {
            Some(next) => graph.links[next].prev_sub = prev_sub,
            None => graph.nodes[dep].subs_tail = prev_sub,
        }
        graph.links.remove(link);
        match prev_sub {
            Some(prev) => {
                graph.links[prev].next_sub = next_sub;
                None
            }
            None => {
                graph.nodes[dep].subs = next_sub;
                next_sub.is_none().then_some(dep)
            }
        }
    }

    fn unwatched(&mut self, id: NodeId) {
        let node = &mut self.graph.nodes[id];
        match node.kind {
            Kind::Computed { .. } => {
                if node.deps_tail.is_some() {
                    node.flags = MUTABLE | DIRTY;
                    self.dispose_all_deps_in_reverse(id);
                }
            }
            Kind::Effect { .. } | Kind::Scope => self.dispose_node(id),
            Kind::Signal { .. } | Kind::Vacant => {}
        }
    }

    fn update(&mut self, id: NodeId) -> bool {
        let node = &mut self.graph.nodes[id];
        match node.kind {
            Kind::Computed { .. } => self.update_computed(id),
            Kind::Signal { .. } => self.update_signal(id),
            Kind::Effect { .. } | Kind::Scope | Kind::Vacant => {
                node.flags = MUTABLE;
                true
            }
        }
    }

    /// The original reads `subs` before the update. The getter may free that link and reuse its slot
    /// here, so it is read afterwards.
    fn update_and_shallow_propagate(&mut self, id: NodeId) -> bool {
        if !self.update(id) {
            return false;
        }
        let subs = self.graph.nodes[id].subs;
        if subs.is_some_and(|subs| self.graph.links[subs].next_sub.is_some()) {
            self.graph.shallow_propagate(subs);
        }
        true
    }

    fn check_dirty(&mut self, mut link: LinkId, mut sub: NodeId) -> bool {
        let base = self.parents.len();
        let mut dirty = false;

        'top: loop {
            let dep = self.graph.links[link].dep;
            let flags = self.graph.nodes[dep].flags;

            if self.graph.nodes[sub].flags & DIRTY != 0 {
                dirty = true;
            } else if flags & (MUTABLE | DIRTY) == MUTABLE | DIRTY {
                if self.update_and_shallow_propagate(dep) {
                    dirty = true;
                }
            } else if flags & (MUTABLE | PENDING) == MUTABLE | PENDING {
                if let Some(deps) = self.graph.nodes[dep].deps {
                    self.parents.push(link);
                    link = deps;
                    sub = dep;
                    continue;
                }
            }

            if !dirty {
                if let Some(next_dep) = self.graph.links[link].next_dep {
                    link = next_dep;
                    continue;
                }
            }

            while self.parents.len() > base {
                let Some(parent) = self.parents.pop() else {
                    break;
                };
                link = parent;
                if dirty {
                    if self.update_and_shallow_propagate(sub) {
                        sub = self.graph.links[link].sub;
                        continue;
                    }
                    dirty = false;
                } else {
                    self.graph.nodes[sub].flags &= !PENDING;
                }
                let Link {
                    sub: link_sub,
                    next_dep,
                    ..
                } = self.graph.links[link];
                sub = link_sub;
                if let Some(next_dep) = next_dep {
                    link = next_dep;
                    continue 'top;
                }
            }

            return dirty && self.graph.nodes[sub].flags != 0;
        }
    }

    fn is_stale(&mut self, id: NodeId, flags: u8) -> bool {
        flags & DIRTY != 0
            || flags & PENDING != 0
                && match self.graph.nodes[id].deps {
                    Some(deps) => self.check_dirty(deps, id),
                    None => false,
                }
    }

    /// The dispose-children-first walk that `updateComputed` and `run` share.
    fn dispose_child_effects(&mut self, id: NodeId) {
        let mut cursor = self.graph.nodes[id].deps_tail;
        while let Some(link) = cursor {
            let Link { dep, prev_dep, .. } = self.graph.links[link];
            if matches!(
                self.graph.nodes[dep].kind,
                Kind::Effect { .. } | Kind::Scope
            ) {
                self.unlink(link, id);
            }
            cursor = prev_dep;
        }
    }

    /// Moves the getter out of the node, calls it, puts it back and stores the value.
    /// Returns whether the value changed.
    fn call_getter(&mut self, id: NodeId) -> bool {
        let Kind::Computed { getter, .. } = &mut self.graph.nodes[id].kind else {
            return false;
        };
        let mut callback = getter
            .take()
            .expect("a computed is not evaluated while it runs");
        let prev_sub = self.active_sub.replace(id);
        let new_value = callback(self);
        self.end_tracking(id, prev_sub);
        let Kind::Computed { value, getter } = &mut self.graph.nodes[id].kind else {
            return false;
        };
        *getter = Some(callback);
        let old_value = core::mem::replace(value, new_value);
        old_value != new_value
    }

    fn update_computed(&mut self, id: NodeId) -> bool {
        if self.graph.nodes[id].flags & HAS_CHILD_EFFECT != 0 {
            self.dispose_child_effects(id);
        }
        let node = &mut self.graph.nodes[id];
        node.deps_tail = None;
        node.flags = MUTABLE | RECURSED_CHECK;
        self.cycle = self.cycle.wrapping_add(1);
        let changed = self.call_getter(id);
        self.purge_deps(id);
        changed
    }

    fn update_signal(&mut self, id: NodeId) -> bool {
        let node = &mut self.graph.nodes[id];
        node.flags = MUTABLE;
        let Kind::Signal { current, pending } = &mut node.kind else {
            return false;
        };
        let old_value = core::mem::replace(current, *pending);
        old_value != *pending
    }

    /// Moves the effect's function out of the node, calls it and puts it back.
    fn call_effect(&mut self, id: NodeId) {
        let Kind::Effect { run, .. } = &mut self.graph.nodes[id].kind else {
            return;
        };
        let mut callback = run.take().expect("an effect does not run inside itself");
        self.run_depth += 1;
        let new_cleanup = callback(self);
        self.run_depth -= 1;
        if let Kind::Effect { run, cleanup } = &mut self.graph.nodes[id].kind {
            *run = Some(callback);
            *cleanup = new_cleanup;
        }
    }

    fn end_tracking(&mut self, id: NodeId, prev_sub: Option<NodeId>) {
        self.active_sub = prev_sub;
        self.graph.nodes[id].flags &= !RECURSED_CHECK;
    }

    /// Frees an effect that its own callback disposed: `dispose_node` leaves a running one alone.
    fn free_if_disposed(&mut self, id: NodeId) {
        if self.graph.nodes[id].flags == 0 {
            self.dispose_all_deps_in_reverse(id);
            self.graph.nodes.remove(id);
        }
    }

    fn run(&mut self, key: NodeKey) {
        // A disposed effect is still in the queue; in the original its cleared flags stop it.
        let Some(e) = self.graph.nodes.resolve(key) else {
            return;
        };
        let flags = self.graph.nodes[e].flags;
        if self.is_stale(e, flags) {
            if flags & HAS_CHILD_EFFECT != 0 {
                self.dispose_child_effects(e);
            }
            if self.run_cleanup(e) && self.graph.nodes.resolve(key).is_none() {
                return; // disposed by its cleanup
            }
            let node = &mut self.graph.nodes[e];
            node.deps_tail = None;
            node.flags = WATCHING | RECURSED_CHECK;
            let prev_sub = self.active_sub.replace(e);
            self.cycle = self.cycle.wrapping_add(1);
            self.call_effect(e);
            self.end_tracking(e, prev_sub);
            self.purge_deps(e);
            self.free_if_disposed(e);
        } else {
            let node = &mut self.graph.nodes[e];
            if node.deps.is_some() {
                node.flags = WATCHING | (flags & HAS_CHILD_EFFECT);
            }
        }
    }

    fn flush(&mut self) {
        while let Some(&key) = self.graph.queued.get(self.notify_index) {
            self.notify_index += 1;
            self.run(key);
        }
        self.notify_index = 0;
        self.graph.queued.clear();
    }

    fn track(&mut self, id: NodeId) {
        if let Some(sub) = self.active_sub {
            self.graph.link(id, sub, self.cycle);
        }
    }

    fn read_computed(&mut self, id: NodeId) -> i32 {
        let flags = self.graph.nodes[id].flags;
        if self.is_stale(id, flags) {
            if self.update_computed(id) {
                let subs = self.graph.nodes[id].subs;
                self.graph.shallow_propagate(subs);
            }
        } else if flags & PENDING != 0 {
            self.graph.nodes[id].flags = flags & !PENDING;
        } else if flags == 0 {
            self.graph.nodes[id].flags = MUTABLE | RECURSED_CHECK;
            self.call_getter(id);
        }
        self.track(id);
        match self.graph.nodes[id].kind {
            Kind::Computed { value, .. } => value,
            _ => unreachable!("a Computed handle names a computed node"),
        }
    }

    fn read_signal(&mut self, id: NodeId) -> i32 {
        if self.graph.nodes[id].flags & DIRTY != 0 && self.update_signal(id) {
            let subs = self.graph.nodes[id].subs;
            self.graph.shallow_propagate(subs);
        }
        self.track(id);
        match self.graph.nodes[id].kind {
            Kind::Signal { current, .. } => current,
            _ => unreachable!("a Signal handle names a signal node"),
        }
    }

    fn write_signal(&mut self, id: NodeId, value: i32) {
        let node = &mut self.graph.nodes[id];
        let Kind::Signal { pending, .. } = &mut node.kind else {
            return;
        };
        if *pending == value {
            return;
        }
        *pending = value;
        node.flags = MUTABLE | DIRTY;
        if let Some(subs) = node.subs {
            self.graph.propagate(subs, self.run_depth != 0);
            if self.batch_depth == 0 {
                self.flush();
            }
        }
    }

    /// Runs and clears the effect's cleanup, if it has one.
    fn run_cleanup(&mut self, id: NodeId) -> bool {
        let Kind::Effect { cleanup, .. } = &mut self.graph.nodes[id].kind else {
            return false;
        };
        let Some(callback) = cleanup.take() else {
            return false;
        };
        let prev_sub = self.active_sub.take();
        callback(self);
        self.active_sub = prev_sub;
        true
    }

    /// `effectScopeOper`, then the cleanup of `effectOper`; frees the slot unless the effect is
    /// running, which `free_if_disposed` then does.
    fn dispose_node(&mut self, id: NodeId) {
        self.graph.nodes[id].flags = 0;
        self.dispose_all_deps_in_reverse(id);
        if let Some(subs) = self.graph.nodes[id].subs {
            let parent = self.graph.links[subs].sub;
            // An effect or scope has one subscriber. `unlink` would find it unwatched and dispose it
            // a second time, which only the original's cleared fields make harmless.
            self.detach(subs, parent);
        }
        self.run_cleanup(id);
        if !matches!(self.graph.nodes[id].kind, Kind::Effect { run: None, .. }) {
            self.graph.nodes.remove(id);
        }
    }

    /// Unlinking the last dependency makes the one before it the tail, so this is the original's
    /// walk along `prevDep`.
    fn dispose_all_deps_in_reverse(&mut self, sub: NodeId) {
        while let Some(tail) = self.graph.nodes[sub].deps_tail {
            self.unlink(tail, sub);
        }
    }

    fn purge_deps(&mut self, sub: NodeId) {
        let node = &self.graph.nodes[sub];
        match node.deps_tail {
            Some(tail) => {
                while let Some(dep) = self.graph.links[tail].next_dep {
                    self.unlink(dep, sub);
                }
            }
            None => {
                while let Some(dep) = self.graph.nodes[sub].deps {
                    self.unlink(dep, sub);
                }
            }
        }
    }
}
