//! core/constraints and core/validation.

use std::fmt;
use std::rc::Rc;

use crate::model::{Geometry, GridCell, GridSize, Handle, Item, Layout, LayoutItem, Limits};
use crate::positions::{clamp, column_width, round};
use crate::shared::Shared;

pub struct ConstraintContext<'a> {
    pub geometry: &'a Geometry,
    pub container_height: &'a dyn Fn() -> f64,
}

/// Limits where an item can be or how large it can become; by default it changes nothing.
pub trait Constraint {
    fn constrain_position(
        &self,
        _item: &LayoutItem,
        cell: GridCell,
        _context: &ConstraintContext,
    ) -> GridCell {
        cell
    }

    fn constrain_size(
        &self,
        _item: &LayoutItem,
        size: GridSize,
        _handle: Handle,
        _context: &ConstraintContext,
    ) -> GridSize {
        size
    }
}

pub type Constraints = Rc<[Rc<dyn Constraint>]>;

pub fn default_constraints() -> Vec<Rc<dyn Constraint>> {
    vec![Rc::new(GridBounds), Rc::new(MinMaxSize)]
}

fn position_within(item: &LayoutItem, cell: GridCell, cols: f64, rows: f64) -> GridCell {
    GridCell {
        x: clamp(cell.x, 0.0, (cols - item.w.get()).max(0.0)),
        y: clamp(cell.y, 0.0, (rows - item.h.get()).max(0.0)),
    }
}

fn size_within(
    item: &LayoutItem,
    size: GridSize,
    handle: Handle,
    cols: f64,
    rows: f64,
) -> GridSize {
    let max_w = if handle.is_west() {
        item.right()
    } else {
        cols - item.x.get()
    };
    let max_h = if handle.is_north() {
        item.bottom()
    } else {
        rows - item.y.get()
    };
    GridSize {
        w: clamp(size.w, 1.0, max_w.max(1.0)),
        h: clamp(size.h, 1.0, max_h.max(1.0)),
    }
}

/// Keeps items within the columns and rows of the grid.
pub struct GridBounds;

impl Constraint for GridBounds {
    fn constrain_position(
        &self,
        item: &LayoutItem,
        cell: GridCell,
        context: &ConstraintContext,
    ) -> GridCell {
        position_within(item, cell, context.geometry.cols, context.geometry.max_rows)
    }

    fn constrain_size(
        &self,
        item: &LayoutItem,
        size: GridSize,
        handle: Handle,
        context: &ConstraintContext,
    ) -> GridSize {
        size_within(
            item,
            size,
            handle,
            context.geometry.cols,
            context.geometry.max_rows,
        )
    }
}

/// Keeps items within the rows that fit the height of the container.
pub struct ContainerBounds;

impl ContainerBounds {
    fn rows(context: &ConstraintContext) -> f64 {
        let geometry = context.geometry;
        let height = (context.container_height)();
        if height > 0.0 {
            ((height + geometry.margin.y) / (geometry.row_height + geometry.margin.y)).floor()
        } else {
            geometry.max_rows
        }
    }
}

impl Constraint for ContainerBounds {
    fn constrain_position(
        &self,
        item: &LayoutItem,
        cell: GridCell,
        context: &ConstraintContext,
    ) -> GridCell {
        position_within(item, cell, context.geometry.cols, Self::rows(context))
    }

    fn constrain_size(
        &self,
        item: &LayoutItem,
        size: GridSize,
        handle: Handle,
        context: &ConstraintContext,
    ) -> GridSize {
        size_within(
            item,
            size,
            handle,
            context.geometry.cols,
            Self::rows(context),
        )
    }
}

pub struct MinMaxSize;

impl Constraint for MinMaxSize {
    fn constrain_size(
        &self,
        item: &LayoutItem,
        size: GridSize,
        _handle: Handle,
        _context: &ConstraintContext,
    ) -> GridSize {
        let Limits {
            min_w,
            max_w,
            min_h,
            max_h,
        } = item.limits;
        GridSize {
            w: clamp(size.w, min_w.unwrap_or(1.0), max_w.unwrap_or(f64::INFINITY)),
            h: clamp(size.h, min_h.unwrap_or(1.0), max_h.unwrap_or(f64::INFINITY)),
        }
    }
}

pub struct AspectRatio(pub f64);

impl Constraint for AspectRatio {
    fn constrain_size(
        &self,
        _item: &LayoutItem,
        size: GridSize,
        _handle: Handle,
        context: &ConstraintContext,
    ) -> GridSize {
        let geometry = context.geometry;
        let margin = &geometry.margin;
        let col_width = column_width(geometry.cols, geometry.container_width, margin.x, 0.0);
        let pixel_height = (col_width * size.w + margin.x * (size.w - 1.0).max(0.0)) / self.0;
        GridSize {
            w: size.w,
            h: round((pixel_height + margin.y) / (geometry.row_height + margin.y)).max(1.0),
        }
    }
}

pub struct SnapToGrid {
    step_x: f64,
    step_y: f64,
}

#[derive(Debug)]
pub struct InvalidStep {
    step_x: f64,
    step_y: f64,
}

impl fmt::Display for InvalidStep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { step_x, step_y } = self;
        write!(
            f,
            "snapToGrid: step values must be positive (got stepX={step_x}, stepY={step_y})"
        )
    }
}

impl std::error::Error for InvalidStep {}

impl SnapToGrid {
    pub fn new(step_x: f64, step_y: f64) -> Result<Self, InvalidStep> {
        if step_x <= 0.0 || step_y <= 0.0 {
            Err(InvalidStep { step_x, step_y })
        } else {
            Ok(Self { step_x, step_y })
        }
    }
}

impl Constraint for SnapToGrid {
    fn constrain_position(
        &self,
        _item: &LayoutItem,
        cell: GridCell,
        _context: &ConstraintContext,
    ) -> GridCell {
        GridCell {
            x: round(cell.x / self.step_x) * self.step_x,
            y: round(cell.y / self.step_y) * self.step_y,
        }
    }
}

/// The constraints of the grid, then those of the item.
fn all_constraints<'a>(
    grid: &'a Constraints,
    item: &'a LayoutItem,
) -> impl Iterator<Item = &'a Rc<dyn Constraint>> {
    grid.iter()
        .chain(item.constraints.iter().flat_map(|own| own.iter()))
}

pub fn apply_position(
    constraints: &Constraints,
    item: &LayoutItem,
    cell: GridCell,
    context: &ConstraintContext,
) -> GridCell {
    all_constraints(constraints, item).fold(cell, |cell, constraint| {
        constraint.constrain_position(item, cell, context)
    })
}

pub fn apply_size(
    constraints: &Constraints,
    item: &LayoutItem,
    size: GridSize,
    handle: Handle,
    context: &ConstraintContext,
) -> GridSize {
    all_constraints(constraints, item).fold(size, |size, constraint| {
        constraint.constrain_size(item, size, handle, context)
    })
}

const MAX_GRID_ROWS: f64 = 10_000.0;

fn bounded(value: f64, lower: f64, upper: f64) -> f64 {
    if value == f64::INFINITY {
        upper
    } else if value.is_finite() {
        clamp(value, lower, upper)
    } else {
        lower
    }
}

fn length(value: f64, upper: f64) -> f64 {
    if value == f64::INFINITY {
        upper
    } else if value.is_finite() && value > 0.0 {
        value.min(upper)
    } else {
        1.0
    }
}

fn minimum(value: f64, upper: f64) -> f64 {
    if value == f64::INFINITY {
        upper
    } else if value.is_finite() {
        value.min(upper)
    } else {
        1.0
    }
}

fn maximum(value: f64, min: Option<f64>) -> f64 {
    let raised = value.max(min.unwrap_or(0.0));
    if raised > 0.0 {
        raised
    } else {
        min.unwrap_or(1.0).max(1.0)
    }
}

fn bound_limits(limits: Limits, width_limit: f64, row_limit: f64) -> Limits {
    let min_w = limits.min_w.map(|min| minimum(min, width_limit));
    let min_h = limits.min_h.map(|min| minimum(min, row_limit));
    Limits {
        min_w,
        max_w: limits.max_w.map(|max| maximum(max, min_w)),
        min_h,
        max_h: limits.max_h.map(|max| maximum(max, min_h)),
    }
}

/// The item within the bounds of the grid, or `None` when it is already.
fn bound_item(item: &LayoutItem, width_limit: f64, row_limit: f64) -> Option<Item> {
    let w = length(item.w.get(), width_limit);
    let h = length(item.h.get(), row_limit);
    let x = bounded(item.x.get(), 0.0, width_limit - w);
    let y = match item.y.get() {
        y if y == f64::INFINITY => y,
        y => bounded(y, 0.0, row_limit),
    };
    let limits = bound_limits(item.limits, width_limit, row_limit);
    let is_within = x == item.x.get()
        && y == item.y.get()
        && w == item.w.get()
        && h == item.h.get()
        && limits == item.limits;
    (!is_within).then(|| {
        Rc::new(LayoutItem {
            limits,
            ..item.with_geometry(x, y, w, h)
        })
    })
}

/// The layout within the bounds of the grid, or the layout itself when it is already.
pub fn bound_layout(layout: &Layout, cols: f64, max_rows: f64) -> Layout {
    let width_limit = if cols.is_finite() { cols.max(1.0) } else { 1.0 };
    let row_limit = if max_rows.is_finite() {
        max_rows.min(MAX_GRID_ROWS).max(1.0)
    } else {
        MAX_GRID_ROWS
    };
    let mut output: Option<Vec<Item>> = None;
    for (index, item) in layout.iter().enumerate() {
        if let Some(bound) = bound_item(item, width_limit, row_limit) {
            output.get_or_insert_with(|| layout.to_vec())[index] = bound;
        }
    }
    output.map_or_else(|| layout.clone(), Shared::new)
}
