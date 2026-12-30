//! core/interaction: moving an item and pushing the ones it hits.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::collision::{clone_layout, find_item, position_of};
use crate::collision_index::CollisionIndex;
use crate::model::{CompactType, Compactor, Item, Layout, LayoutItem};
use crate::shared::Shared;

#[derive(PartialEq, Eq)]
enum Outcome {
    Moved,
    Overlapped,
    Rejected,
}

/// How a user's moves treat other items.
#[derive(Clone, Copy)]
pub struct MoveRules {
    pub kind: CompactType,
    pub prevent_collision: bool,
    pub allow_overlap: bool,
}

/// Where to move an item; a coordinate that is `None` stays.
#[derive(Clone, Copy)]
struct Target {
    x: Option<f64>,
    y: Option<f64>,
}

/// Moves items of a working layout. Writes go to private copies, made on the first write.
struct DragResolver {
    kind: CompactType,
    slots: Vec<Item>,
    // Both maps are keyed by the address of an item that the other one keeps alive.
    copies: HashMap<*const LayoutItem, Item>,
    /// The item each copy was made from.
    originals: HashMap<*const LayoutItem, Item>,
    index: Option<CollisionIndex>,
}

impl DragResolver {
    fn new(kind: CompactType, slots: Vec<Item>) -> Self {
        Self {
            kind,
            slots,
            copies: HashMap::new(),
            originals: HashMap::new(),
            index: None,
        }
    }

    fn latest(&self, item: &Item) -> Item {
        Rc::clone(self.copies.get(&Rc::as_ptr(item)).unwrap_or(item))
    }

    fn writable(&mut self, item: &Item) -> Item {
        if self.originals.contains_key(&Rc::as_ptr(item)) {
            return Rc::clone(item);
        }
        if let Some(copy) = self.copies.get(&Rc::as_ptr(item)) {
            return Rc::clone(copy);
        }
        let copy = Rc::new(LayoutItem::clone(item));
        self.copies.insert(Rc::as_ptr(item), Rc::clone(&copy));
        self.originals.insert(Rc::as_ptr(&copy), Rc::clone(item));
        if let Some(index) = &mut self.index {
            index.replace(item, &copy, &mut self.slots);
        } else {
            for slot in self.slots.iter_mut().filter(|slot| Rc::ptr_eq(slot, item)) {
                *slot = Rc::clone(&copy);
            }
        }
        copy
    }

    fn index(&mut self) -> &mut CollisionIndex {
        self.index
            .get_or_insert_with(|| CollisionIndex::new(&self.slots, self.kind))
    }

    fn move_item(
        &mut self,
        item: &Item,
        to: Target,
        is_user_action: bool,
        prevent_collision: bool,
        allow_overlap: bool,
    ) -> Outcome {
        let current = self.latest(item);
        let is_there = to.x == Some(current.x.get()) && to.y == Some(current.y.get());
        if current.is_fixed() || is_there {
            return Outcome::Moved;
        }
        let item = self.writable(&current);
        let (old_x, old_y) = (item.x.get(), item.y.get());
        item.x.set(to.x.unwrap_or(old_x));
        item.y.set(to.y.unwrap_or(old_y));
        item.moved.set(true);
        if let Some(index) = &mut self.index {
            index.update(&item);
        }

        let mut collisions = self.index().collisions(&item);
        let moves_back = match self.kind {
            CompactType::Vertical => to.y.is_some_and(|y| old_y >= y),
            CompactType::Horizontal => to.x.is_some_and(|x| old_x >= x),
            CompactType::Free => false,
        };
        if moves_back {
            collisions.reverse();
        }
        if !collisions.is_empty() && allow_overlap {
            return Outcome::Overlapped;
        }
        if !collisions.is_empty() && prevent_collision {
            item.x.set(old_x);
            item.y.set(old_y);
            item.moved.set(false);
            self.index().update(&item);
            return Outcome::Rejected;
        }
        for hit in &collisions {
            let collision = self.latest(hit);
            if collision.moved.get() {
                continue;
            }
            if collision.is_static {
                self.push_away(&collision, &item, is_user_action);
            } else {
                self.push_away(&item, &collision, is_user_action);
            }
        }
        Outcome::Moved
    }

    /// Pushes an item along the compaction axis.
    fn push(&mut self, item: &Item, x: f64, y: f64, prevent_collision: bool) {
        let to = Target {
            x: (self.kind == CompactType::Horizontal).then_some(x),
            y: (self.kind == CompactType::Vertical).then_some(y),
        };
        self.move_item(item, to, false, prevent_collision, false);
    }

    fn push_away(&mut self, collides_with: &Item, item: &Item, is_user_action: bool) {
        let is_horizontal = self.kind == CompactType::Horizontal;
        let is_vertical = self.kind == CompactType::Vertical;
        let prevent_collision = collides_with.is_static;
        let (x, y) = (item.x.get(), item.y.get());
        if is_user_action {
            // Is there room on the other side?
            let (w, h) = (item.w.get(), item.h.get());
            let beside = LayoutItem::new(
                "-1".into(),
                if is_horizontal {
                    (collides_with.x.get() - w).max(0.0)
                } else {
                    x
                },
                if is_vertical {
                    (collides_with.y.get() - h).max(0.0)
                } else {
                    y
                },
                w,
                h,
            );
            let Some(first) = self.index().first(&beside).cloned() else {
                self.push(item, beside.x.get(), beside.y.get(), prevent_collision);
                return;
            };
            if self.kind == CompactType::Free && first.bottom() > collides_with.y.get() {
                let above = self.writable(collides_with);
                let below = self.writable(item);
                above.y.set(below.y.get());
                below.y.set(above.bottom());
                return;
            }
            if is_horizontal && collides_with.right() > first.x.get() {
                self.push(collides_with, x, y, prevent_collision);
                return;
            }
        }
        if is_horizontal || is_vertical {
            self.push(item, x + 1.0, y + 1.0, prevent_collision);
        }
    }
}

/// Unlike `==`, tells 0 and -0 apart.
fn is_same_number(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn is_same_record<T: ?Sized>(a: &Option<Rc<T>>, b: &Option<Rc<T>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Rc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

fn is_shallow_equal(a: &LayoutItem, b: &LayoutItem) -> bool {
    a.i == b.i
        && is_same_number(a.x.get(), b.x.get())
        && is_same_number(a.y.get(), b.y.get())
        && is_same_number(a.w.get(), b.w.get())
        && is_same_number(a.h.get(), b.h.get())
        && a.limits == b.limits
        && a.moved == b.moved
        && a.is_static == b.is_static
        && a.is_draggable == b.is_draggable
        && a.is_resizable == b.is_resizable
        && is_same_record(&a.resize_handles, &b.resize_handles)
        && is_same_record(&a.constraints, &b.constraints)
        && a.is_bounded == b.is_bounded
}

/// Moves an item as the user does. Shares unchanged items with `layout`, which stays as it is, and
/// returns `layout` itself when nothing changed.
pub fn move_without_mutation(
    layout: &Layout,
    item: &Item,
    x: f64,
    y: f64,
    rules: MoveRules,
) -> Layout {
    let entry = match position_of(layout, item) {
        Some(_) => item,
        None => find_item(layout, &item.i).unwrap_or(item),
    };
    if entry.is_fixed() || (entry.y.get() == y && entry.x.get() == x) {
        return Shared::new(layout.to_vec());
    }
    let mut resolver = DragResolver::new(rules.kind, layout.to_vec());
    let to = Target {
        x: Some(x),
        y: Some(y),
    };
    let outcome = resolver.move_item(
        entry,
        to,
        true,
        rules.prevent_collision,
        rules.allow_overlap,
    );
    let mut result = match outcome {
        Outcome::Overlapped => clone_layout(&resolver.slots),
        Outcome::Moved => resolver.slots.clone(),
        Outcome::Rejected => std::mem::take(&mut resolver.slots),
    };
    let mut is_unchanged = outcome == Outcome::Rejected;
    for slot in &mut result {
        if let Some(original) = resolver.originals.get(&Rc::as_ptr(slot)) {
            if is_shallow_equal(slot, original) {
                *slot = Rc::clone(original);
            } else {
                is_unchanged = false;
            }
        }
    }
    if is_unchanged {
        layout.clone()
    } else {
        Shared::new(result)
    }
}

/// A step of a gesture: the layout after the move, the compacted one, and the item in the former.
#[derive(Clone)]
pub struct ResolvedStep {
    pub new_layout: Layout,
    pub compacted: Layout,
    pub moved: Item,
}

/// A horizontal drag resolves every step against the layout it started from, without the item.
pub struct HorizontalDragBase {
    old_layout: Layout,
    old_item: LayoutItem,
    slot: usize,
    cols: f64,
    compactor: Shared<Compactor>,
    rest_compacted: Layout,
    /// The layouts of this drag, by their address.
    owned: RefCell<HashMap<*const Vec<Item>, Layout>>,
}

impl HorizontalDragBase {
    pub fn new(
        layout: &Layout,
        item: &Item,
        compactor: &Shared<Compactor>,
        cols: f64,
    ) -> Option<Self> {
        let is_plain = compactor.kind == CompactType::Horizontal
            && !compactor.allow_overlap
            && !compactor.prevent_collision;
        if !is_plain || item.is_fixed() {
            return None;
        }
        let slot = position_of(layout, item)?;
        let mut rest = layout.to_vec();
        rest.remove(slot);
        Some(Self {
            old_layout: layout.clone(),
            old_item: LayoutItem::clone(item),
            slot,
            cols,
            compactor: compactor.clone(),
            rest_compacted: compactor.compact(&clone_layout(&rest), cols),
            owned: RefCell::new(HashMap::from([(layout.as_ptr(), layout.clone())])),
        })
    }

    pub fn covers(
        &self,
        layout: &Layout,
        item: &LayoutItem,
        compactor: &Compactor,
        cols: f64,
    ) -> bool {
        self.old_item.i == item.i
            && self.cols == cols
            && self.owned.borrow().contains_key(&layout.as_ptr())
            && self.compactor.is_same(compactor)
    }

    pub fn resolve(&self, x: f64, y: f64, compactor: &Compactor, cols: f64) -> ResolvedStep {
        if x == self.old_item.x.get() && y == self.old_item.y.get() {
            return ResolvedStep {
                new_layout: self.old_layout.clone(),
                compacted: self.old_layout.clone(),
                moved: Rc::clone(&self.old_layout[self.slot]),
            };
        }
        let (w, h) = (self.old_item.w.get(), self.old_item.h.get());
        let placed = Rc::new(self.old_item.with_geometry(cols.max(x) + 100.0, y, w, h));
        let mut working = self.rest_compacted.to_vec();
        working.insert(self.slot, Rc::clone(&placed));
        let rules = MoveRules {
            kind: compactor.kind,
            prevent_collision: false,
            allow_overlap: false,
        };
        let new_layout = move_without_mutation(&Shared::new(working), &placed, x, y, rules);
        let compacted = compactor.compact(&clone_layout(&new_layout), cols);
        self.owned
            .borrow_mut()
            .insert(compacted.as_ptr(), compacted.clone());
        let moved = Rc::clone(&new_layout[self.slot]);
        ResolvedStep {
            new_layout,
            compacted,
            moved,
        }
    }
}
