//! react/utils: comparing layouts and keeping one in step with the grid's children.

use std::collections::HashMap;
use std::rc::Rc;

use mires::FromJs;
use mires_react::ReactNode;

use crate::collision::{bottom, correct_bounds};
use crate::constraints::bound_layout;
use crate::model::{Compactor, DataGrid, Item, Layout, LayoutItem, Limits};
use crate::react::{children_to_array, for_each_element, key_of, props_of};
use crate::shared::Shared;

fn is_same_number(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

/// Whether two layouts have the same items, moved or not.
fn is_same_item(a: &Item, b: &Item) -> bool {
    let has_same_constraints = match (&a.constraints, &b.constraints) {
        (Some(a), Some(b)) => Rc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    };
    Rc::ptr_eq(a, b)
        || (a.i == b.i
            && is_same_number(a.x.get(), b.x.get())
            && is_same_number(a.y.get(), b.y.get())
            && is_same_number(a.w.get(), b.w.get())
            && is_same_number(a.h.get(), b.h.get())
            && a.limits == b.limits
            && a.is_static == b.is_static
            && a.is_draggable == b.is_draggable
            && a.is_resizable == b.is_resizable
            && a.resize_handles == b.resize_handles
            && has_same_constraints
            && a.is_bounded == b.is_bounded)
}

fn pairwise(a: &Layout, b: &Layout, is_same: fn(&Item, &Item) -> bool) -> bool {
    a == b || (a.len() == b.len() && a.iter().zip(b.iter()).all(|(a, b)| is_same(a, b)))
}

pub fn is_equal_layout(a: &Layout, b: &Layout) -> bool {
    pairwise(a, b, |a, b| a.moved == b.moved && is_same_item(a, b))
}

pub fn is_same_layout(a: &Layout, b: &Layout) -> bool {
    pairwise(a, b, is_same_item)
}

pub fn is_same_positions(a: &Layout, b: &Layout) -> bool {
    pairwise(a, b, |a, b| {
        a.i == b.i
            && a.x == b.x
            && a.y == b.y
            && a.w == b.w
            && a.h == b.h
            && a.moved == b.moved
            && a.is_static == b.is_static
    })
}

/// Whether the children have the same keys in the same order.
pub fn is_same_children(a: ReactNode, b: ReactNode) -> bool {
    let (a, b) = (children_to_array(a), children_to_array(b));
    a.len() == b.len() && (0..a.len()).all(|n| key_of(a.get(n).read()) == key_of(b.get(n).read()))
}

pub type ItemsById = HashMap<Rc<str>, Item>;

pub fn index_by_id(layout: &[Item]) -> ItemsById {
    let mut items = HashMap::new();
    for item in layout {
        items
            .entry(Rc::clone(&item.i))
            .or_insert_with(|| Rc::clone(item));
    }
    items
}

fn for_each_child(children: ReactNode, mut visit: impl FnMut(&str, Option<DataGrid>)) {
    for_each_element(children, |child| {
        if let Some(key) = key_of(child) {
            let grid = props_of(child).get("data-grid");
            visit(key, Option::<DataGrid>::from_js(grid).ok().flatten());
        }
    });
}

/// The items of `initial` in the order of the children. A child without one is placed by its
/// `data-grid`, or below the others.
pub fn synchronize(
    initial: &Layout,
    children: ReactNode,
    cols: f64,
    max_rows: f64,
    compactor: &Compactor,
) -> Layout {
    let existing = index_by_id(initial);
    let mut layout: Vec<Item> = Vec::new();
    for_each_child(children, |key, grid| {
        let item = match (existing.get(key), grid) {
            (Some(item), _) => Rc::new(LayoutItem::clone(item)),
            (None, Some(grid)) => {
                let item = LayoutItem {
                    limits: grid.limits(),
                    ..LayoutItem::new(key.into(), grid.x, grid.y, grid.w, grid.h)
                };
                Rc::clone(&bound_layout(&Shared::new(vec![Rc::new(item)]), cols, max_rows)[0])
            }
            (None, None) => Rc::new(LayoutItem::new(key.into(), 0.0, bottom(&layout), 1.0, 1.0)),
        };
        layout.push(item);
    });
    correct_bounds(&layout, cols);
    compactor.compact(&layout, cols)
}

/// The current layout within new bounds, with the size limits its items were authored with.
pub fn rebound(
    state: &Layout,
    authored: &Layout,
    children: ReactNode,
    cols: f64,
    max_rows: f64,
) -> Layout {
    let from_props = index_by_id(authored);
    let mut from_children: HashMap<Rc<str>, Limits> = HashMap::new();
    for_each_child(children, |key, grid| {
        if let Some(grid) = grid {
            from_children.insert(key.into(), grid.limits());
        }
    });
    let unbounded = state.iter().map(|item| {
        let limits = from_props.get(&item.i).map(|item| item.limits);
        match limits.or_else(|| from_children.get(&item.i).copied()) {
            Some(limits) => Rc::new(LayoutItem {
                limits,
                ..LayoutItem::clone(item)
            }),
            None => Rc::clone(item),
        }
    });
    bound_layout(&Shared::new(unbounded.collect()), cols, max_rows)
}
