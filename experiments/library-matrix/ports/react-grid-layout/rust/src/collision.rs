//! core/collision, core/geometry and core/layout.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::rc::Rc;

use crate::model::{Item, LayoutItem};

pub fn is_integer(value: f64) -> bool {
    value.is_finite() && value.floor() == value
}

/// Numbers that cannot be compared count as equal.
pub fn order(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

pub fn collides(a: &LayoutItem, b: &LayoutItem) -> bool {
    a.i != b.i
        && a.right() > b.x.get()
        && a.x.get() < b.right()
        && a.bottom() > b.y.get()
        && a.y.get() < b.bottom()
}

/// The direction in which a layout is compacted. "Cross" is the one across it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    Vertical,
    Horizontal,
}

impl Axis {
    pub fn pos(self, item: &LayoutItem) -> f64 {
        match self {
            Self::Vertical => item.y.get(),
            Self::Horizontal => item.x.get(),
        }
    }

    pub fn set_pos(self, item: &LayoutItem, value: f64) {
        match self {
            Self::Vertical => item.y.set(value),
            Self::Horizontal => item.x.set(value),
        }
    }

    pub fn size(self, item: &LayoutItem) -> f64 {
        match self {
            Self::Vertical => item.h.get(),
            Self::Horizontal => item.w.get(),
        }
    }

    pub fn end(self, item: &LayoutItem) -> f64 {
        self.pos(item) + self.size(item)
    }

    pub fn across(self) -> Self {
        match self {
            Self::Vertical => Self::Horizontal,
            Self::Horizontal => Self::Vertical,
        }
    }

    /// Sorts items along the axis.
    pub fn compare(self, a: &LayoutItem, b: &LayoutItem) -> Ordering {
        let across = self.across();
        order(self.pos(a), self.pos(b)).then_with(|| order(across.pos(a), across.pos(b)))
    }
}

pub fn bottom(layout: &[Item]) -> f64 {
    layout.iter().map(|item| item.bottom()).fold(0.0, f64::max)
}

pub fn statics(layout: &[Item]) -> Vec<Item> {
    layout
        .iter()
        .filter(|item| item.is_static)
        .cloned()
        .collect()
}

pub fn clone_layout(layout: &[Item]) -> Vec<Item> {
    layout
        .iter()
        .map(|item| Rc::new(LayoutItem::clone(item)))
        .collect()
}

pub fn find_item<'a>(layout: &'a [Item], id: &str) -> Option<&'a Item> {
    layout.iter().find(|item| *item.i == *id)
}

pub fn all_collisions(layout: &[Item], item: &LayoutItem) -> Vec<Item> {
    layout
        .iter()
        .filter(|other| collides(other, item))
        .cloned()
        .collect()
}

/// The layout with a changed copy of an item, and that copy.
pub fn with_layout_item(
    layout: &[Item],
    id: &str,
    change: impl FnOnce(&LayoutItem) -> LayoutItem,
) -> Option<(Vec<Item>, Item)> {
    let item = Rc::new(change(find_item(layout, id)?));
    let changed = layout
        .iter()
        .map(|other| Rc::clone(if other.i == item.i { &item } else { other }))
        .collect();
    Some((changed, item))
}

pub fn position_of(layout: &[Item], item: &Item) -> Option<usize> {
    layout.iter().position(|other| Rc::ptr_eq(other, item))
}

/// Replaces geometry that is not a number, and `y: Infinity` by the rows below the layout.
pub fn normalize(layout: &[Item], append_at_bottom: bool) -> Cow<'_, [Item]> {
    let finite = |value: f64, fallback: f64| if value.is_finite() { value } else { fallback };
    let mut output = Cow::Borrowed(layout);
    let mut bottom = 0.0_f64;
    let mut append = false;
    for (index, item) in layout.iter().enumerate() {
        let x = finite(item.x.get(), 0.0);
        let y = item.y.get();
        let y = if y == f64::INFINITY {
            y
        } else {
            finite(y, 0.0)
        };
        let w = finite(item.w.get(), 1.0);
        let h = finite(item.h.get(), 1.0);
        if y == f64::INFINITY {
            append = true;
        } else {
            bottom = bottom.max(y + h);
        }
        let is_normal =
            x == item.x.get() && y == item.y.get() && w == item.w.get() && h == item.h.get();
        if !is_normal {
            output.to_mut()[index] = Rc::new(item.with_geometry(x, y, w, h));
        }
    }
    if append && append_at_bottom {
        for item in output.to_mut() {
            if item.y.get() == f64::INFINITY {
                let h = item.h.get();
                *item = Rc::new(item.with_geometry(item.x.get(), bottom, item.w.get(), h));
                bottom += h;
            }
        }
    }
    output
}

fn normalize_in_place(layout: &[Item], append_at_bottom: bool) {
    let normalized = normalize(layout, append_at_bottom);
    for (item, from) in layout.iter().zip(normalized.iter()) {
        if !Rc::ptr_eq(item, from) {
            item.x.set(from.x.get());
            item.y.set(from.y.get());
            item.w.set(from.w.get());
            item.h.set(from.h.get());
        }
    }
}

/// `y + steps`, rounded as if the rows had been added one at a time.
pub fn advance_rows(mut y: f64, mut steps: f64) -> f64 {
    if is_integer(y) || !steps.is_finite() {
        return y + steps;
    }
    if y < 0.0 {
        let first = steps.min((-y).ceil());
        y += first;
        steps -= first;
    }
    while steps > 0.0 {
        if is_integer(y) {
            return y + steps;
        }
        let boundary = if y < 1.0 {
            1.0
        } else {
            2.0_f64.powf(y.log2().floor() + 1.0)
        };
        let within_range = steps.min((boundary - y).ceil() - 1.0).max(0.0);
        y += within_range;
        steps -= within_range;
        if steps > 0.0 {
            y += 1.0;
            steps -= 1.0;
        }
    }
    y
}

/// Moves a static item down until it is free of the items before it.
fn correct_static(item: &LayoutItem, colliders: &[Item]) {
    // Blockers and their order in the layout.
    let mut blockers: Vec<(usize, &Item)> = colliders
        .iter()
        .enumerate()
        .filter(|(_, other)| {
            other.i != item.i && other.right() > item.x.get() && other.x.get() < item.right()
        })
        .collect();
    blockers.sort_by(|(_, a), (_, b)| order(a.y.get(), b.y.get()));
    let mut active: Vec<(usize, &Item)> = Vec::new();
    let mut waiting = blockers.into_iter().peekable();
    loop {
        while let Some(blocker) = waiting.next_if(|(_, other)| item.bottom() > other.y.get()) {
            let slot = active.partition_point(|(order, _)| *order < blocker.0);
            active.insert(slot, blocker);
        }
        while active
            .first()
            .is_some_and(|(_, first)| item.y.get() >= first.bottom())
        {
            active.remove(0);
        }
        let Some((_, first)) = active.first() else {
            return;
        };
        let y = item.y.get();
        item.y
            .set(advance_rows(y, (first.bottom() - y).ceil().max(1.0)));
    }
}

/// Moves the items of a layout into its columns and static items off each other.
pub fn correct_bounds(layout: &[Item], cols: f64) {
    normalize_in_place(layout, false);
    let mut collides_with = statics(layout);
    for item in layout {
        if item.right() > cols {
            item.x.set(cols - item.w.get());
        }
        if item.x.get() < 0.0 {
            item.x.set(0.0);
            item.w.set(cols);
        }
        if item.y.get() == f64::INFINITY {
            let placed = collides_with
                .iter()
                .filter(|other| other.y.get().is_finite());
            item.y.set(bottom(&placed.cloned().collect::<Vec<_>>()));
        }
        if item.is_static {
            correct_static(item, &collides_with);
        } else {
            collides_with.push(Rc::clone(item));
        }
    }
}
