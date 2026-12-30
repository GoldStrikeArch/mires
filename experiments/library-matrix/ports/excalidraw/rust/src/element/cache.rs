use std::cell::{Cell, RefCell};
use std::rc::Rc;

use super::shape::Shape;
use crate::geometry::Bounds;

/// What was computed for a version of an element. The package keeps this in `WeakMap`s by element,
/// which std does not have.
#[derive(Default)]
pub struct Cache {
    pub bounds: Cell<Option<(u32, Bounds)>>,
    pub unrotated_bounds: Cell<Option<(u32, Bounds)>>,
    pub shape: RefCell<Option<(u32, Rc<Shape>)>>,
}

/// A copy of an element is another key for a `WeakMap`, so it starts without cached values.
impl Clone for Cache {
    fn clone(&self) -> Cache {
        Cache::default()
    }
}
