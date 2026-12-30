//! react/components/GridItem.

use std::collections::HashSet;
use std::rc::Rc;

use mires::js_prop_set;
use mires_react::prelude::*;
use mires_web::dom::Element as DomElement;

use crate::constraints::{apply_position, apply_size, ConstraintContext, Constraints};
use crate::dom::{client_left, client_top, offset_parent, PageEvent};
use crate::draggable_core::{DragData, DragSource, DraggableCore};
use crate::edge_scroll::EdgeScroll;
use crate::model::{Direction, Extent, Geometry, GridCell, GridSize, Handle, Item, Point, Rect};
use crate::positions::{clamp, resize_in_direction, rounded_rect, ItemStyle, PositionStrategy};
use crate::react::{class_of, clone_element, only_child, props_of, BoxedComponent};
use crate::resizable::{
    resizable, DraggableOptions, Phase, RenderHandle, ResizeData, ResizeHandler, ResizeSource,
};
use crate::state::{use_state, SetState};

#[derive(Clone, Copy)]
pub struct Gesture {
    pub event: PageEvent,
    pub node: DomElement,
}

/// An item has been dragged to a cell.
#[derive(Clone)]
pub struct DragStep {
    pub i: Rc<str>,
    pub cell: GridCell,
    pub gesture: Gesture,
}

/// An item has been resized by a handle.
#[derive(Clone)]
pub struct ResizeStep {
    pub i: Rc<str>,
    pub size: GridSize,
    pub handle: Handle,
    pub gesture: Gesture,
}

/// What the grid does with the gestures on its items.
#[derive(Clone, Copy)]
pub struct ItemHandlers {
    pub on_drag_start: Callback<DragStep>,
    pub on_drag: Callback<DragStep>,
    pub on_drag_stop: Callback<DragStep>,
    pub on_resize_start: Callback<ResizeStep>,
    pub on_resize: Callback<ResizeStep>,
    pub on_resize_stop: Callback<ResizeStep>,
}

impl ItemHandlers {
    fn is_same(&self, other: &Self) -> bool {
        is_same_callback(self.on_drag, other.on_drag)
            && is_same_callback(self.on_drag_stop, other.on_drag_stop)
            && is_same_callback(self.on_resize, other.on_resize)
            && is_same_callback(self.on_resize_stop, other.on_resize_stop)
    }
}

fn is_same_callback<T>(a: Callback<T>, b: Callback<T>) -> bool {
    a.into_dep_value().strictly_equals(b.into_dep_value())
}

#[derive(Clone)]
pub struct ItemSource {
    pub geometry: Geometry,
    /// What the constraints see. It may move after the render, unlike the four numbers below.
    pub item: Item,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub class_name: Option<String>,
    /// The placeholder has none.
    pub handlers: Option<ItemHandlers>,
    pub is_draggable: bool,
    pub is_resizable: bool,
    pub is_bounded: bool,
    pub css_transforms: bool,
    pub strategy: PositionStrategy,
    pub drag_threshold: f64,
    pub resize_handles: Rc<Vec<Handle>>,
    pub constraints: Constraints,
    pub child: Element,
}

impl ItemSource {
    fn is_same(&self, other: &Self) -> bool {
        let has_same_handlers = match (&self.handlers, &other.handlers) {
            (Some(a), Some(b)) => a.is_same(b),
            (None, None) => true,
            _ => false,
        };
        (self.x, self.y, self.w, self.h) == (other.x, other.y, other.w, other.h)
            && self.item.limits == other.item.limits
            && self.geometry == other.geometry
            && self
                .child
                .into_value()
                .strictly_equals(other.child.into_value())
            && self.strategy.scale == other.strategy.scale
            && self.is_draggable == other.is_draggable
            && self.is_resizable == other.is_resizable
            && self.is_bounded == other.is_bounded
            && self.css_transforms == other.css_transforms
            && has_same_handlers
    }
}

/// A press that has not moved far enough to be a drag.
#[derive(Clone, Copy)]
struct PendingDrag {
    x: f64,
    y: f64,
    delta_x: f64,
    delta_y: f64,
}

/// Writes styles to an element outside React, and clears the properties that earlier ones set.
#[derive(Default)]
struct StylePainter {
    painted: HashSet<&'static str>,
}

impl StylePainter {
    fn paint(&mut self, element: DomElement, style: &ItemStyle) {
        let target = element.style().as_value();
        for name in &self.painted {
            if style.iter().all(|(other, _)| other != name) {
                js_prop_set(target, name, "".into());
            }
        }
        for (name, value) in style {
            self.painted.insert(name);
            js_prop_set(target, name, value.as_str().into());
        }
    }
}

/// What lives as long as the component.
#[derive(Clone, Copy)]
struct ItemRefs {
    element: NodeRef<DomElement>,
    drag_position: Ref<Point>,
    resize_position: Ref<Rect>,
    /// Set while the element has styles that React does not know.
    painter: Ref<Option<StylePainter>>,
    pending: Ref<Option<PendingDrag>>,
    /// Dropping it stops the scrolling.
    edge_scroll: Ref<Option<EdgeScroll>>,
}

/// One render of the item: what its handlers see.
struct ItemView {
    source: ItemSource,
    dragging: bool,
    set_dragging: SetState<bool>,
    resizing: bool,
    set_resizing: SetState<bool>,
    refs: ItemRefs,
}

impl ItemView {
    fn i(&self) -> Rc<str> {
        Rc::clone(&self.source.item.i)
    }

    /// The handle on the other side when the grid runs from right to left.
    fn logical(&self, handle: Handle) -> Handle {
        match self.source.geometry.direction {
            Direction::Ltr => handle,
            Direction::Rtl => handle.mirrored(),
        }
    }

    fn resting_rect(&self) -> Rect {
        let ItemSource {
            geometry,
            x,
            y,
            w,
            h,
            ..
        } = &self.source;
        geometry.resting_rect(*x, *y, *w, *h)
    }

    fn rect(&self) -> Rect {
        let refs = self.refs;
        if self.dragging && refs.pending.with_ref(Option::is_none) {
            self.source.geometry.dragged_rect(
                refs.drag_position.get(),
                self.source.w,
                self.source.h,
            )
        } else if self.resizing {
            rounded_rect(refs.resize_position.get())
        } else {
            self.resting_rect()
        }
    }

    fn constrained_cell(&self, at: Point) -> GridCell {
        let ItemSource {
            geometry,
            item,
            constraints,
            w,
            ..
        } = &self.source;
        let context = ConstraintContext {
            geometry,
            container_height: &|| 0.0,
        };
        apply_position(constraints, item, geometry.cell_at(at, *w), &context)
    }

    fn constrained_size(&self, size: GridSize, handle: Handle, node: DomElement) -> GridSize {
        let ItemSource {
            geometry,
            item,
            constraints,
            ..
        } = &self.source;
        let context = ConstraintContext {
            geometry,
            container_height: &|| offset_parent(node).map_or(0.0, |parent| parent.client_height()),
        };
        apply_size(constraints, item, size, handle, &context)
    }

    fn paint(&self, rect: Rect) {
        if let Some(element) = self.refs.element.current() {
            let style = (self.source.strategy.calc_style)(rect);
            self.refs
                .painter
                .with_mut(|painter| painter.get_or_insert_default().paint(element, &style));
        }
    }

    /// Runs `send` with the handlers of the grid and a step to the cell at `at`.
    fn send_drag(
        &self,
        send: fn(ItemHandlers) -> Callback<DragStep>,
        at: Point,
        event: PageEvent,
        node: DomElement,
    ) {
        if let Some(handlers) = self.source.handlers {
            let step = DragStep {
                i: self.i(),
                cell: self.constrained_cell(at),
                gesture: Gesture { event, node },
            };
            send(handlers).emit(step);
        }
    }

    fn start_drag(&self, event: PageEvent, node: DomElement) {
        let Some(parent) = self.source.handlers.and(offset_parent(node)) else {
            return;
        };
        let strategy = &self.source.strategy;
        let scale = strategy.scale;
        let parent_rect = parent.bounding_client_rect();
        let rect = node.bounding_client_rect();
        let at = match &strategy.calc_drag_position {
            Some(calc) => {
                let (left, top) = (event.client_x(), event.client_y());
                let offset = Point {
                    left: left - rect.left(),
                    top: top - rect.top(),
                };
                calc(Point { left, top }, offset)
            }
            None => Point {
                left: rect.left() / scale,
                top: rect.top() / scale,
            },
        };
        let position = Point {
            left: at.left - parent_rect.left() / scale + parent.scroll_left() - client_left(parent),
            top: at.top - parent_rect.top() / scale + parent.scroll_top() - client_top(parent),
        };
        self.refs.drag_position.set(position);
        self.refs.edge_scroll.set(Some(EdgeScroll::new(node)));
        self.set_dragging.set(true);
        if self.source.drag_threshold > 0.0 {
            self.refs.pending.set(Some(PendingDrag {
                x: event.client_x(),
                y: event.client_y(),
                delta_x: 0.0,
                delta_y: 0.0,
            }));
        } else {
            self.send_drag(|handlers| handlers.on_drag_start, position, event, node);
        }
    }

    /// Follows the pointer by a distance, once the press has become a drag.
    fn follow(&self, event: PageEvent, data: DragData) {
        let ItemSource {
            geometry,
            w,
            h,
            is_bounded,
            ..
        } = &self.source;
        self.refs.edge_scroll.with_ref(|scroll| {
            if let Some(scroll) = scroll {
                scroll.feed(event.client_x(), event.client_y());
            }
        });
        let from = self.refs.drag_position.get();
        let mut position = Point {
            left: from.left + data.delta_x,
            top: from.top + data.delta_y,
        };
        if let Some(parent) = offset_parent(data.node).filter(|_| *is_bounded) {
            let Extent { width, height } = geometry.item_size(*w, *h);
            position = Point {
                left: clamp(position.left, 0.0, geometry.container_width - width),
                top: clamp(position.top, 0.0, parent.client_height() - height),
            };
        }
        self.refs.drag_position.set(position);
        self.paint(geometry.dragged_rect(position, *w, *h));
        self.send_drag(|handlers| handlers.on_drag, position, event, data.node);
    }

    fn drag(&self, event: PageEvent, data: DragData) {
        if self.source.handlers.is_none() || !self.dragging {
            return;
        }
        let Some(mut press) = self.refs.pending.get() else {
            self.follow(event, data);
            return;
        };
        press.delta_x += data.delta_x;
        press.delta_y += data.delta_y;
        let distance = (event.client_x() - press.x).hypot(event.client_y() - press.y);
        if distance < self.source.drag_threshold {
            self.refs.pending.set(Some(press));
            return;
        }
        self.refs.pending.set(None);
        let Rect { left, top, .. } = self.resting_rect();
        let position = Point { left, top };
        self.refs.drag_position.set(position);
        self.send_drag(
            |handlers| handlers.on_drag_start,
            position,
            event,
            data.node,
        );
        let whole_way = DragData {
            delta_x: press.delta_x,
            delta_y: press.delta_y,
            ..data
        };
        self.follow(event, whole_way);
    }

    fn stop_drag(&self, event: PageEvent, node: DomElement) {
        self.refs.edge_scroll.set(None);
        if self.source.handlers.is_none() || !self.dragging {
            return;
        }
        let was_pending = self.refs.pending.replace(None).is_some();
        let position = self.refs.drag_position.replace(Point::default());
        self.set_dragging.set(false);
        if !was_pending {
            self.send_drag(|handlers| handlers.on_drag_stop, position, event, node);
        }
    }

    fn resize(&self, phase: Phase, event: PageEvent, data: ResizeData) {
        match phase {
            Phase::Start => self.set_resizing.set(true),
            Phase::Resize => {}
            Phase::Stop => {
                self.set_resizing.set(false);
                self.refs.resize_position.set(Rect::default());
            }
        }
        let Some(handlers) = self.source.handlers else {
            return;
        };
        let geometry = &self.source.geometry;
        let rect = resize_in_direction(
            data.handle,
            self.resting_rect(),
            data.size,
            geometry.container_width,
        );
        self.refs.resize_position.set(rect);
        if phase == Phase::Resize && self.resizing {
            self.paint(rounded_rect(rect));
        }
        let handle = self.logical(data.handle);
        let step = ResizeStep {
            i: self.i(),
            size: self.constrained_size(geometry.size_of(rect), handle, data.node),
            handle,
            gesture: Gesture {
                event: event.native(),
                node: data.node,
            },
        };
        match phase {
            Phase::Start => handlers.on_resize_start.emit(step),
            Phase::Resize => handlers.on_resize.emit(step),
            Phase::Stop => handlers.on_resize_stop.emit(step),
        }
    }

    fn resize_by_key(&self, event: PageEvent, side: Handle) {
        let ItemSource {
            item,
            w,
            h,
            is_resizable,
            ..
        } = &self.source;
        let is_plain = !event.default_prevented()
            && !event.ctrl_key()
            && !event.meta_key()
            && !event.alt_key();
        let (across, down) = key_delta(&event.key(), side);
        if !is_resizable
            || self.resizing
            || self.dragging
            || !is_plain
            || (across == 0.0 && down == 0.0)
        {
            return;
        }
        event.prevent_default();
        event.stop_propagation();
        let node = event.current_target();
        let handle = self.logical(side);
        let limits = item.limits;
        let wanted = GridSize {
            w: clamp(
                w + across,
                limits.min_w.unwrap_or(1.0),
                limits.max_w.unwrap_or(f64::INFINITY),
            ),
            h: clamp(
                h + down,
                limits.min_h.unwrap_or(1.0),
                limits.max_h.unwrap_or(f64::INFINITY),
            ),
        };
        let current = GridSize { w: *w, h: *h };
        let size =
            self.constrained_size(wanted, handle, self.refs.element.current().unwrap_or(node));
        if let Some(handlers) = self.source.handlers.filter(|_| size != current) {
            let step = ResizeStep {
                i: self.i(),
                size,
                handle,
                gesture: Gesture {
                    event: event.native(),
                    node,
                },
            };
            handlers.on_resize_start.emit(ResizeStep {
                size: current,
                ..step.clone()
            });
            handlers.on_resize.emit(step.clone());
            handlers.on_resize_stop.emit(step);
        }
    }

    fn handle_element(self: &Rc<Self>, handle: Handle, node_ref: NodeRef<DomElement>) -> Element {
        let ItemSource { item, w, h, .. } = &self.source;
        let limits = item.limits;
        let is_vertical = matches!(handle, Handle::N | Handle::S);
        let orientation = match handle {
            Handle::N | Handle::S => Some("vertical"),
            Handle::E | Handle::W => Some("horizontal"),
            _ => None,
        };
        let (now, min, max) = if is_vertical {
            (*h, limits.min_h, limits.max_h)
        } else {
            (*w, limits.min_w, limits.max_w)
        };
        let view = Rc::clone(self);
        rsx! {
            <span
                ref={node_ref}
                class={format!("react-resizable-handle react-resizable-handle-{}", handle.code())}
                tab_index={0}
                role="slider"
                aria-label={handle.label()}
                aria-orientation={orientation}
                aria-valuemin={min.unwrap_or(1.0)}
                aria-valuemax={max.filter(|max| max.is_finite())}
                aria-valuenow={now}
                aria-valuetext={format!("{w} by {h}")}
                on_key_down={move |event: KeyboardEvent| view.resize_by_key(event.into(), handle)}
            />
        }
    }

    fn content(&self, rect: Rect) -> Element {
        let source = &self.source;
        let child = only_child(source.child);
        let child_props = props_of(child);
        let class_name = classes!(
            "react-grid-item",
            class_of(child_props),
            source.class_name.as_deref(),
            source.item.is_static => "static",
            self.resizing => "resizing",
            source.is_draggable => "react-draggable",
            self.dragging => "react-draggable-dragging",
            source.css_transforms => "cssTransforms",
        );
        let style = RestProps::new();
        style.assign(child_props.get("style"));
        for (name, value) in (source.strategy.calc_style)(rect) {
            style.set(name, value.as_str());
        }
        let props = RestProps::new()
            .with("ref", self.refs.element)
            .with("className", class_name)
            .with("style", style);
        clone_element(child, props)
    }

    fn resize_handler(self: &Rc<Self>, phase: Phase) -> ResizeHandler {
        let view = Rc::clone(self);
        Rc::new(move |event, data| view.resize(phase, event, data))
    }

    fn handle_renderer(self: &Rc<Self>) -> RenderHandle {
        let view = Rc::clone(self);
        Rc::new(move |handle, node_ref| view.handle_element(handle, node_ref))
    }
}

fn key_delta(key: &str, handle: Handle) -> (f64, f64) {
    let across = if handle.is_east() {
        1.0
    } else if handle.is_west() {
        -1.0
    } else {
        0.0
    };
    let down = if handle.is_south() {
        1.0
    } else if handle.is_north() {
        -1.0
    } else {
        0.0
    };
    match key {
        "ArrowRight" => (across, 0.0),
        "ArrowLeft" => (-across, 0.0),
        "ArrowDown" => (0.0, down),
        "ArrowUp" => (0.0, -down),
        _ => (0.0, 0.0),
    }
}

fn render_grid_item(source: ItemSource, _given: RestProps) -> Element {
    let (dragging, set_dragging) = use_state(|| false);
    let (resizing, set_resizing) = use_state(|| false);
    let refs = ItemRefs {
        element: use_typed_dom_ref(),
        drag_position: use_ref(Point::default),
        resize_position: use_ref(Rect::default),
        painter: use_ref(|| None),
        pending: use_ref(|| None),
        edge_scroll: use_ref(|| None),
    };
    use_effect_with_cleanup(
        move || Some(Box::new(move || refs.edge_scroll.set(None))),
        (),
    );

    let limits = source.item.limits;
    let geometry = source.geometry.clone();
    let view = Rc::new(ItemView {
        source,
        dragging,
        set_dragging,
        resizing,
        set_resizing,
        refs,
    });
    let rect = view.rect();
    use_layout_effect(
        move || {
            if dragging && refs.edge_scroll.with_ref(Option::is_none) {
                refs.edge_scroll
                    .set(refs.element.current().map(EdgeScroll::new));
            }
        },
        dragging,
    );
    // Rendering has caught up with the painted style.
    let rendered = Rc::clone(&view);
    use_layout_effect(
        move || {
            if let Some(element) = refs.element.current() {
                if let Some(mut painter) = refs.painter.replace(None) {
                    painter.paint(element, &(rendered.source.strategy.calc_style)(rect));
                }
            }
        },
        EveryRender,
    );
    let use_extent = |w: Option<f64>, h: Option<f64>, default: f64| {
        let (w, h) = (w.unwrap_or(default), h.unwrap_or(default));
        let deps = (
            w,
            h,
            geometry.col_width(),
            geometry.row_height,
            &geometry.margin,
        );
        let geometry = geometry.clone();
        use_memo(move || geometry.item_size(w, h), deps).get()
    };
    let min_constraints = use_extent(limits.min_w, limits.min_h, 1.0);
    let max_constraints = use_extent(limits.max_w, limits.max_h, f64::INFINITY);

    let source = &view.source;
    let is_resizable = source.is_resizable;
    let draggable_options = use_memo(
        move || DraggableOptions {
            disabled: !is_resizable,
        },
        is_resizable,
    );
    let handles = match geometry.direction {
        Direction::Ltr => Rc::clone(&source.resize_handles),
        Direction::Rtl => Rc::new(
            source
                .resize_handles
                .iter()
                .map(|handle| handle.mirrored())
                .collect(),
        ),
    };
    let child = resizable(ResizeSource {
        draggable_options: draggable_options.get(),
        class_name: (!source.is_resizable).then_some("react-resizable-hide"),
        size: Extent {
            width: rect.width,
            height: rect.height,
        },
        min_constraints,
        max_constraints,
        on_resize_start: view.resize_handler(Phase::Start),
        on_resize: view.resize_handler(Phase::Resize),
        on_resize_stop: view.resize_handler(Phase::Stop),
        transform_scale: source.strategy.scale,
        handles,
        render_handle: source.is_resizable.then(|| view.handle_renderer()),
        child: view.content(rect),
    });
    let (on_start, on_drag, on_stop) = (Rc::clone(&view), Rc::clone(&view), Rc::clone(&view));
    let drag = DragSource {
        disabled: !source.is_draggable,
        on_start: Rc::new(move |event, data| on_start.start_drag(event, data.node)),
        on_drag: Rc::new(move |event, data| on_drag.drag(event, data)),
        on_stop: Rc::new(move |event, data| on_stop.stop_drag(event, data.node)),
        cancel: Some(".react-resizable-handle"),
        scale: source.strategy.scale,
        node_ref: refs.element,
        child,
    };
    rsx! { <DraggableCore source={drag} /> }
}

thread_local! {
    static GRID_ITEM: BoxedComponent<ItemSource> = BoxedComponent::memo(render_grid_item, ItemSource::is_same);
}

pub fn grid_item(key: Option<&str>, source: ItemSource) -> Element {
    GRID_ITEM.with(|component| match key {
        Some(key) => component.keyed_element(key, source),
        None => component.element(source),
    })
}
