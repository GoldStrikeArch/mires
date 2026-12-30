//! The types of react-grid-layout. Grid units are `f64`: `y` may be infinite and authored geometry
//! may be fractional.

use std::cell::Cell;
use std::rc::Rc;

use mires::{FromJs, ToJs};

use crate::constraints::Constraints;
use crate::shared::Shared;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Handle {
    N,
    S,
    E,
    W,
    Ne,
    Nw,
    Se,
    Sw,
}

impl Handle {
    pub fn code(self) -> &'static str {
        match self {
            Self::N => "n",
            Self::S => "s",
            Self::E => "e",
            Self::W => "w",
            Self::Ne => "ne",
            Self::Nw => "nw",
            Self::Se => "se",
            Self::Sw => "sw",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::N => "Resize north",
            Self::S => "Resize south",
            Self::E => "Resize east",
            Self::W => "Resize west",
            Self::Ne => "Resize northeast",
            Self::Nw => "Resize northwest",
            Self::Se => "Resize southeast",
            Self::Sw => "Resize southwest",
        }
    }

    pub fn is_north(self) -> bool {
        matches!(self, Self::N | Self::Ne | Self::Nw)
    }

    pub fn is_south(self) -> bool {
        matches!(self, Self::S | Self::Se | Self::Sw)
    }

    pub fn is_east(self) -> bool {
        matches!(self, Self::E | Self::Ne | Self::Se)
    }

    pub fn is_west(self) -> bool {
        matches!(self, Self::W | Self::Nw | Self::Sw)
    }

    pub fn mirrored(self) -> Self {
        match self {
            Self::N | Self::S => self,
            Self::E => Self::W,
            Self::W => Self::E,
            Self::Ne => Self::Nw,
            Self::Nw => Self::Ne,
            Self::Se => Self::Sw,
            Self::Sw => Self::Se,
        }
    }
}

// Grid units.
#[derive(Clone, Copy, PartialEq)]
pub struct GridCell {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Copy, PartialEq)]
pub struct GridSize {
    pub w: f64,
    pub h: f64,
}

/// The size limits of an item, in grid units.
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Limits {
    pub min_w: Option<f64>,
    pub max_w: Option<f64>,
    pub min_h: Option<f64>,
    pub max_h: Option<f64>,
}

/// An item of a layout. Layouts share their items, and compaction moves the items of its input.
#[derive(Clone)]
pub struct LayoutItem {
    pub i: Rc<str>,
    pub x: Cell<f64>,
    pub y: Cell<f64>,
    pub w: Cell<f64>,
    pub h: Cell<f64>,
    pub limits: Limits,
    pub moved: Cell<bool>,
    pub is_static: bool,
    pub is_draggable: Option<bool>,
    pub is_resizable: Option<bool>,
    pub resize_handles: Option<Rc<Vec<Handle>>>,
    pub constraints: Option<Constraints>,
    pub is_bounded: Option<bool>,
}

pub type Item = Rc<LayoutItem>;

/// Layouts are compared by identity, too.
pub type Layout = Shared<Vec<Item>>;

impl LayoutItem {
    pub fn new(i: Rc<str>, x: f64, y: f64, w: f64, h: f64) -> Self {
        Self {
            i,
            x: Cell::new(x),
            y: Cell::new(y),
            w: Cell::new(w),
            h: Cell::new(h),
            limits: Limits::default(),
            moved: Cell::new(false),
            is_static: false,
            is_draggable: None,
            is_resizable: None,
            resize_handles: None,
            constraints: None,
            is_bounded: None,
        }
    }

    pub fn with_geometry(&self, x: f64, y: f64, w: f64, h: f64) -> Self {
        Self {
            x: Cell::new(x),
            y: Cell::new(y),
            w: Cell::new(w),
            h: Cell::new(h),
            ..self.clone()
        }
    }

    pub fn right(&self) -> f64 {
        self.x.get() + self.w.get()
    }

    pub fn bottom(&self) -> f64 {
        self.y.get() + self.h.get()
    }

    /// Whether nothing can move it: a static item may be draggable all the same.
    pub fn is_fixed(&self) -> bool {
        self.is_static && self.is_draggable != Some(true)
    }
}

/// The `data-grid` prop of a child: a plain object, as an application would write it.
#[derive(Clone, Copy, FromJs, ToJs)]
#[js(rename_all = "camelCase")]
pub struct DataGrid {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub min_w: Option<f64>,
    pub max_w: Option<f64>,
    pub min_h: Option<f64>,
    pub max_h: Option<f64>,
}

impl DataGrid {
    pub fn limits(&self) -> Limits {
        Limits {
            min_w: self.min_w,
            max_w: self.max_w,
            min_h: self.min_h,
            max_h: self.max_h,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CompactType {
    Vertical,
    Horizontal,
    Free,
}

#[derive(Clone, Copy)]
pub struct Compactor {
    pub kind: CompactType,
    pub allow_overlap: bool,
    pub prevent_collision: bool,
    pub compact: fn(&[Item], f64) -> Layout,
}

impl Compactor {
    pub fn is_same(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.allow_overlap == other.allow_overlap
            && self.prevent_collision == other.prevent_collision
            && std::ptr::fn_addr_eq(self.compact, other.compact)
    }

    pub fn compact(&self, layout: &[Item], cols: f64) -> Layout {
        (self.compact)(layout, cols)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Ltr,
    Rtl,
}

/// Horizontal and vertical pixels.
pub struct Spacing {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, PartialEq)]
pub struct Geometry {
    pub cols: f64,
    pub margin: Shared<Spacing>,
    pub max_rows: f64,
    pub row_height: f64,
    pub container_width: f64,
    pub container_padding: Shared<Spacing>,
    pub direction: Direction,
}

// Pixels.
#[derive(Clone, Copy, Default)]
pub struct Point {
    pub left: f64,
    pub top: f64,
}

#[derive(Clone, Copy, PartialEq)]
pub struct Extent {
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Copy, Default)]
pub struct Rect {
    pub left: f64,
    pub top: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(PartialEq)]
pub struct Placeholder {
    pub i: Rc<str>,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Placeholder {
    pub fn of(item: &LayoutItem) -> Self {
        Self {
            i: Rc::clone(&item.i),
            x: item.x.get(),
            y: item.y.get(),
            w: item.w.get(),
            h: item.h.get(),
        }
    }
}
