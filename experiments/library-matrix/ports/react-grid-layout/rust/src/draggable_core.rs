//! react-draggable's DraggableCore, for the mouse.

use std::cell::{Cell, RefCell};
use std::iter::successors;
use std::rc::Rc;

use mires::JsFn;
use mires_react::prelude::*;
use mires_web::dom::{document, Element as DomElement};
use mires_web::events::{Event, EventListener, EventListenerOptions};

use crate::dom::{is_same_element, offset_parent, PageEvent};
use crate::model::Point;
use crate::react::{clone_element, only_child};

#[derive(Clone, Copy)]
pub struct DragData {
    pub node: DomElement,
    pub delta_x: f64,
    pub delta_y: f64,
}

pub type DragHandler = Rc<dyn Fn(PageEvent, DragData)>;

/// What the component gets. It passes no handlers of an enclosing DraggableCore on.
#[derive(Clone)]
pub struct DragSource {
    pub disabled: bool,
    pub on_start: DragHandler,
    pub on_drag: DragHandler,
    pub on_stop: DragHandler,
    /// A press on an element that matches this selector starts no drag.
    pub cancel: Option<&'static str>,
    pub scale: f64,
    pub node_ref: NodeRef<DomElement>,
    pub child: Element,
}

/// The class component's instance: it lives as long as the component and sees the latest props.
struct Dragging {
    source: RefCell<DragSource>,
    is_mounted: Cell<bool>,
    is_dragging: Cell<bool>,
    last: Cell<Option<Point>>,
    /// Those of the document during a drag. Dropping them removes them.
    listeners: RefCell<Option<[EventListener; 2]>>,
}

type Listener = JsFn<(Event,), ()>;

fn matches_up_to(target: DomElement, selector: &str, base: DomElement) -> bool {
    successors(Some(target), |&element| {
        if is_same_element(element, base) {
            None
        } else {
            element.as_node().parent_element()
        }
    })
    .any(|element| element.matches(selector))
}

fn point_of(event: PageEvent, node: DomElement, scale: f64) -> Point {
    let body = document().body().expect("a page has a body");
    let parent = offset_parent(node).unwrap_or(body);
    let (left, top) = if is_same_element(parent, body) {
        (0.0, 0.0)
    } else {
        let rect = parent.bounding_client_rect();
        (rect.left(), rect.top())
    };
    Point {
        left: (event.client_x() + parent.scroll_left() - left) / scale,
        top: (event.client_y() + parent.scroll_top() - top) / scale,
    }
}

impl Dragging {
    fn source(&self) -> DragSource {
        self.source.borrow().clone()
    }

    fn data_at(&self, point: Point, node: DomElement) -> DragData {
        let from = self.last.get().unwrap_or(point);
        DragData {
            node,
            delta_x: point.left - from.left,
            delta_y: point.top - from.top,
        }
    }

    fn press(&self, event: PageEvent, on_mouse_move: Listener, on_mouse_up: Listener) {
        if event.button() != 0 || event.ctrl_key() {
            return;
        }
        let source = self.source();
        let node = source
            .node_ref
            .current()
            .expect("a mounted item has an element");
        let is_cancelled = source
            .cancel
            .is_some_and(|selector| matches_up_to(event.target(), selector, node));
        if source.disabled || is_cancelled {
            return;
        }
        let point = point_of(event, node, source.scale);
        (source.on_start)(event, self.data_at(point, node));
        if self.is_mounted.get() {
            self.is_dragging.set(true);
            self.last.set(Some(point));
            let listen = |kind, listener| {
                let options = EventListenerOptions::new().capture(true);
                EventListener::attach_fn_with_options(document(), kind, options, listener)
            };
            self.listeners.replace(Some([
                listen("mousemove", on_mouse_move),
                listen("mouseup", on_mouse_up),
            ]));
        }
    }

    fn drag(&self, event: PageEvent) {
        let source = self.source();
        let node = source
            .node_ref
            .current()
            .expect("a mounted item has an element");
        let point = point_of(event, node, source.scale);
        (source.on_drag)(event, self.data_at(point, node));
        if self.is_mounted.get() {
            self.last.set(Some(point));
        } else {
            self.release(event);
        }
    }

    fn release(&self, event: PageEvent) {
        if !self.is_dragging.get() {
            return;
        }
        let source = self.source();
        let node = source
            .node_ref
            .current()
            .expect("a mounted item has an element");
        (source.on_stop)(
            event,
            self.data_at(point_of(event, node, source.scale), node),
        );
        if self.is_mounted.get() {
            self.listeners.take();
            self.is_dragging.set(false);
            self.last.set(None);
        }
    }
}

#[component(render = "react", no_memo)]
pub fn DraggableCore(source: DragSource) -> Element {
    let child = source.child;
    let initial = source.clone();
    let dragging = use_ref(move || Dragging {
        source: RefCell::new(initial),
        is_mounted: Cell::new(false),
        is_dragging: Cell::new(false),
        last: Cell::new(None),
        listeners: RefCell::new(None),
    });
    dragging.with_ref(|it| it.source.replace(source));
    let (on_mouse_down, on_mouse_up) = use_memo(
        move || {
            let on_mouse_move =
                JsFn::new(move |event: Event| dragging.with_ref(|it| it.drag(event.into())));
            let on_mouse_up =
                JsFn::new(move |event: Event| dragging.with_ref(|it| it.release(event.into())));
            let on_mouse_down = JsFn::new(move |event: Event| {
                dragging.with_ref(|it| it.press(event.into(), on_mouse_move, on_mouse_up))
            });
            (on_mouse_down, on_mouse_up)
        },
        (),
    )
    .get();
    use_layout_effect_with_cleanup(
        move || {
            dragging.with_ref(|it| it.is_mounted.set(true));
            Some(Box::new(move || {
                dragging.with_ref(|it| {
                    it.is_mounted.set(false);
                    it.listeners.take();
                });
            }))
        },
        (),
    );
    let props = RestProps::new()
        .with("onMouseDown", on_mouse_down)
        .with("onMouseUp", on_mouse_up);
    clone_element(only_child(child), props)
}
