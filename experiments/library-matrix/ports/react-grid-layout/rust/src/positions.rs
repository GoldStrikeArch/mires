//! core/calculate and core/position: between grid units and pixels.

use std::rc::Rc;

use mires::js_bindings;

use crate::model::{Direction, Extent, Geometry, GridCell, GridSize, Handle, Point, Rect};

js_bindings! {
    /// Rounds halves up. Rust's `round` rounds them away from zero.
    #[js(global, call = "Math.round")]
    pub fn round(value: f64) -> f64;
}

pub fn clamp(value: f64, lower: f64, upper: f64) -> f64 {
    value.min(upper).max(lower)
}

pub fn column_width(cols: f64, container_width: f64, margin: f64, padding: f64) -> f64 {
    (container_width - margin * (cols - 1.0) - padding * 2.0) / cols
}

pub fn units_to_pixels(units: f64, unit_size: f64, margin: f64) -> f64 {
    if units.is_finite() {
        round(unit_size * units + (units - 1.0).max(0.0) * margin)
    } else {
        units
    }
}

/// Where an item starts and how long it is along one axis. A gap between neighbours is always one
/// margin wide, whatever the rounding.
fn resting_span(units: f64, length: f64, unit_size: f64, margin: f64, padding: f64) -> (f64, f64) {
    let start = round((unit_size + margin) * units + padding);
    let size = units_to_pixels(length, unit_size, margin);
    if !length.is_finite() {
        return (start, size);
    }
    let gap = round((unit_size + margin) * (units + length) + padding) - start - size;
    if gap == margin {
        (start, size)
    } else {
        (start, size + (gap - margin))
    }
}

impl Geometry {
    pub fn col_width(&self) -> f64 {
        column_width(
            self.cols,
            self.container_width,
            self.margin.x,
            self.container_padding.x,
        )
    }

    /// Where an item is while nothing moves it.
    pub fn resting_rect(&self, x: f64, y: f64, w: f64, h: f64) -> Rect {
        let (margin, padding) = (&self.margin, &self.container_padding);
        let (left, width) = resting_span(x, w, self.col_width(), margin.x, padding.x);
        let (top, height) = resting_span(y, h, self.row_height, margin.y, padding.y);
        let left = match self.direction {
            Direction::Ltr => left,
            Direction::Rtl => round(self.container_width) - left - width,
        };
        Rect {
            left,
            top,
            width,
            height,
        }
    }

    pub fn item_size(&self, w: f64, h: f64) -> Extent {
        Extent {
            width: units_to_pixels(w, self.col_width(), self.margin.x),
            height: units_to_pixels(h, self.row_height, self.margin.y),
        }
    }

    /// The rect of an item that follows the pointer.
    pub fn dragged_rect(&self, at: Point, w: f64, h: f64) -> Rect {
        let Extent { width, height } = self.item_size(w, h);
        Rect {
            left: round(at.left),
            top: round(at.top),
            width,
            height,
        }
    }

    pub fn cell_at(&self, at: Point, w: f64) -> GridCell {
        let (margin, padding) = (&self.margin, &self.container_padding);
        let col_width = self.col_width();
        let logical_left = match self.direction {
            Direction::Ltr => at.left,
            Direction::Rtl => {
                self.container_width - at.left - units_to_pixels(w, col_width, margin.x)
            }
        };
        GridCell {
            x: round((logical_left - padding.x) / (col_width + margin.x)),
            y: round((at.top - padding.y) / (self.row_height + margin.y)),
        }
    }

    pub fn size_of(&self, rect: Rect) -> GridSize {
        let margin = &self.margin;
        GridSize {
            w: round((rect.width + margin.x) / (self.col_width() + margin.x)).max(1.0),
            h: round((rect.height + margin.y) / (self.row_height + margin.y)).max(1.0),
        }
    }
}

pub fn rounded_rect(rect: Rect) -> Rect {
    Rect {
        left: round(rect.left),
        top: round(rect.top),
        width: round(rect.width),
        height: round(rect.height),
    }
}

pub fn resize_in_direction(
    handle: Handle,
    current: Rect,
    size: Extent,
    container_width: f64,
) -> Rect {
    let Rect {
        mut left, mut top, ..
    } = current;
    let Extent {
        mut width,
        mut height,
    } = size;
    if handle.is_east() {
        if current.left + width > container_width {
            width = current.width;
        }
        left = left.max(0.0);
    } else if handle.is_west() {
        let right = current.left + current.width;
        left = right - width;
        if left < 0.0 {
            left = 0.0;
            width = right;
        }
        top = top.max(0.0);
    }
    if handle.is_north() {
        top = current.top - (height - current.height);
    }
    if handle.is_north() || handle.is_south() {
        if top < 0.0 {
            height = current.height;
        }
        top = top.max(0.0);
    }
    Rect {
        left,
        top,
        width,
        height,
    }
}

/// Inline styles by property name.
pub type ItemStyle = Vec<(&'static str, String)>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StrategyKind {
    Transform,
    Absolute,
}

/// Turns the pointer and its offset in the item into the item's position.
pub type DragPosition = Rc<dyn Fn(Point, Point) -> Point>;

/// How an item gets to its place on the page.
#[derive(Clone)]
pub struct PositionStrategy {
    pub kind: StrategyKind,
    pub calc_style: Rc<dyn Fn(Rect) -> ItemStyle>,
    pub scale: f64,
    pub calc_drag_position: Option<DragPosition>,
}

/// Rust prints -0 with its sign, unlike JavaScript.
fn px(value: f64) -> String {
    format!("{}px", value + 0.0)
}

fn transform_style(rect: Rect) -> ItemStyle {
    let translate = format!("translate({},{})", px(rect.left), px(rect.top));
    vec![
        ("transform", translate.clone()),
        ("WebkitTransform", translate.clone()),
        ("MozTransform", translate.clone()),
        ("msTransform", translate.clone()),
        ("OTransform", translate),
        ("width", px(rect.width)),
        ("height", px(rect.height)),
        ("position", "absolute".to_owned()),
    ]
}

fn top_left_style(rect: Rect) -> ItemStyle {
    vec![
        ("top", px(rect.top)),
        ("left", px(rect.left)),
        ("width", px(rect.width)),
        ("height", px(rect.height)),
        ("position", "absolute".to_owned()),
    ]
}

impl PositionStrategy {
    pub fn transform() -> Self {
        Self {
            kind: StrategyKind::Transform,
            calc_style: Rc::new(transform_style),
            scale: 1.0,
            calc_drag_position: None,
        }
    }

    pub fn absolute() -> Self {
        Self {
            kind: StrategyKind::Absolute,
            calc_style: Rc::new(top_left_style),
            ..Self::transform()
        }
    }

    pub fn scaled(scale: f64) -> Self {
        let drag_position = move |client: Point, offset: Point| Point {
            left: (client.left - offset.left) / scale,
            top: (client.top - offset.top) / scale,
        };
        Self {
            scale,
            calc_drag_position: Some(Rc::new(drag_position)),
            ..Self::transform()
        }
    }
}
