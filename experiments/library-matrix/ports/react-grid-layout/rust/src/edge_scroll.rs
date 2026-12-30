//! react/components/edgeScroll: scrolls the ancestors while the pointer stays near their edges.

use std::cell::{Cell, RefCell};
use std::iter::successors;
use std::rc::Rc;

use mires_web::dom::Element;
use mires_web::timers::{request_animation_frame, AnimationFrameHandle};
use mires_web::window::window;

const THRESHOLD: f64 = 50.0;
const STEP: f64 = 12.0;

struct Sideways {
    element: Element,
    is_rtl: bool,
}

struct Scroller {
    sideways: Vec<Sideways>,
    upright: Vec<Element>,
    last: Cell<(f64, f64)>,
    /// The next step, while running. Dropping it cancels the frame.
    frame: RefCell<Option<AnimationFrameHandle>>,
}

pub struct EdgeScroll(Rc<Scroller>);

fn axis_step(pointer: f64, start: f64, end: f64, scroll: f64, min: f64, max: f64) -> f64 {
    if pointer < start + THRESHOLD && scroll > min {
        -STEP
    } else if pointer > end - THRESHOLD && scroll < max {
        STEP
    } else {
        0.0
    }
}

impl Scroller {
    fn step(self: &Rc<Self>) {
        let (x, y) = self.last.get();
        let across = self
            .sideways
            .iter()
            .find(|it| it.element.scroll_width() > it.element.client_width());
        let down = self
            .upright
            .iter()
            .find(|element| element.scroll_height() > element.client_height());
        if let Some(element) = down {
            let rect = element.bounding_client_rect();
            let range = element.scroll_height() - element.client_height();
            let dy = axis_step(
                y,
                rect.top(),
                rect.bottom(),
                element.scroll_top(),
                0.0,
                range,
            );
            if dy != 0.0 {
                element.set_scroll_top(element.scroll_top() + dy);
            }
        }
        if let Some(Sideways { element, is_rtl }) = across {
            let rect = element.bounding_client_rect();
            let range = element.scroll_width() - element.client_width();
            let (low, high) = if *is_rtl { (-range, 0.0) } else { (0.0, range) };
            let dx = axis_step(
                x,
                rect.left(),
                rect.right(),
                element.scroll_left(),
                low,
                high,
            );
            if dx != 0.0 {
                element.set_scroll_left(element.scroll_left() + dx);
            }
        }
        if self.frame.borrow().is_some() {
            self.schedule();
        }
    }

    fn schedule(self: &Rc<Self>) {
        let scroller = Rc::clone(self);
        let frame = request_animation_frame(move |_| scroller.step());
        self.frame.replace(Some(frame));
    }
}

impl EdgeScroll {
    pub fn new(node: Element) -> Self {
        let mut sideways = Vec::new();
        let mut upright = Vec::new();
        let scrolls = |overflow: String| overflow == "auto" || overflow == "scroll";
        for element in successors(Some(node), |element| element.as_node().parent_element()) {
            let style = window().get_computed_style(element);
            if scrolls(style.get_property("overflow-x")) {
                let is_rtl = style.get_property("direction") == "rtl";
                sideways.push(Sideways { element, is_rtl });
            }
            if scrolls(style.get_property("overflow-y")) {
                upright.push(element);
            }
        }
        Self(Rc::new(Scroller {
            sideways,
            upright,
            last: Cell::default(),
            frame: RefCell::default(),
        }))
    }

    pub fn feed(&self, x: f64, y: f64) {
        let Self(scroller) = self;
        scroller.last.set((x, y));
        let is_idle = scroller.frame.borrow().is_none();
        if is_idle && !(scroller.sideways.is_empty() && scroller.upright.is_empty()) {
            scroller.schedule();
        }
    }
}

impl Drop for EdgeScroll {
    fn drop(&mut self) {
        self.0.frame.take();
    }
}
