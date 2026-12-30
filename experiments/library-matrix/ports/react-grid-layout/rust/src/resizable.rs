//! react-resizable's Resizable: handles on a child, each one a DraggableCore.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use mires_react::prelude::*;
use mires_web::dom::{DomRect, Element as DomElement};

use crate::dom::PageEvent;
use crate::draggable_core::{DragData, DragHandler, DragSource, DraggableCore};
use crate::model::{Extent, Handle};
use crate::react::{
    children_to_array, class_of, clone_element, create_dom_ref, props_of, BoxedComponent,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    Start,
    Resize,
    Stop,
}

#[derive(Clone, Copy)]
pub struct ResizeData {
    pub node: DomElement,
    pub size: Extent,
    pub handle: Handle,
}

pub type ResizeHandler = Rc<dyn Fn(PageEvent, ResizeData)>;
pub type RenderHandle = Rc<dyn Fn(Handle, NodeRef<DomElement>) -> Element>;

/// What every handle's `DraggableCore` gets.
#[derive(Clone, Copy)]
pub struct DraggableOptions {
    pub disabled: bool,
}

#[derive(Clone)]
pub struct ResizeSource {
    pub draggable_options: DraggableOptions,
    pub class_name: Option<&'static str>,
    pub size: Extent,
    pub min_constraints: Extent,
    pub max_constraints: Extent,
    pub on_resize_start: ResizeHandler,
    pub on_resize: ResizeHandler,
    pub on_resize_stop: ResizeHandler,
    pub transform_scale: f64,
    pub handles: Rc<Vec<Handle>>,
    pub render_handle: Option<RenderHandle>,
    pub child: Element,
}

struct Resizing {
    source: RefCell<ResizeSource>,
    refs: RefCell<HashMap<Handle, NodeRef<DomElement>>>,
    handlers: RefCell<HashMap<(Phase, Handle), DragHandler>>,
    handle_rect: Cell<Option<DomRect>>,
    size: Cell<Option<Extent>>,
    /// What the constraints have held back so far.
    slack: Cell<(f64, f64)>,
}

impl Resizing {
    fn new(source: ResizeSource) -> Self {
        Self {
            source: RefCell::new(source),
            refs: RefCell::default(),
            handlers: RefCell::default(),
            handle_rect: Cell::new(None),
            size: Cell::new(None),
            slack: Cell::default(),
        }
    }

    fn reset(&self) {
        self.handle_rect.set(None);
        self.size.set(None);
        self.slack.set((0.0, 0.0));
    }

    fn constrained(&self, source: &ResizeSource, width: f64, height: f64) -> Extent {
        let (min, max) = (source.min_constraints, source.max_constraints);
        let (slack_w, slack_h) = self.slack.get();
        let fit = Extent {
            width: (width + slack_w).max(min.width).min(max.width),
            height: (height + slack_h).max(min.height).min(max.height),
        };
        self.slack
            .set((slack_w + width - fit.width, slack_h + height - fit.height));
        fit
    }

    fn resize(&self, phase: Phase, handle: Handle, event: PageEvent, data: DragData) {
        let source = self.source.borrow().clone();
        if phase == Phase::Start {
            self.reset();
        }
        let DragData {
            node,
            mut delta_x,
            mut delta_y,
        } = data;
        if handle.is_west() || handle.is_north() {
            // These handles move with the item's edge.
            let rect = node.bounding_client_rect();
            if let Some(last) = self.handle_rect.replace(Some(rect)) {
                if handle.is_west() {
                    delta_x += rect.left() - last.left();
                }
                if handle.is_north() {
                    delta_y += rect.top() - last.top();
                }
            }
        }
        if handle.is_west() {
            delta_x = -delta_x;
        }
        if handle.is_north() {
            delta_y = -delta_y;
        }
        let changes_width = handle.is_west() || handle.is_east();
        let changes_height = handle.is_north() || handle.is_south();
        let base = self.size.get().unwrap_or(source.size);
        let next = self.constrained(
            &source,
            base.width
                + if changes_width {
                    delta_x / source.transform_scale
                } else {
                    0.0
                },
            base.height
                + if changes_height {
                    delta_y / source.transform_scale
                } else {
                    0.0
                },
        );
        let data = ResizeData {
            node,
            size: next,
            handle,
        };
        match phase {
            Phase::Start => {
                self.size.set(Some(next));
                (source.on_resize_start)(event, data);
            }
            Phase::Resize => {
                self.size.set(Some(next));
                if next != base {
                    (source.on_resize)(event, data);
                }
            }
            Phase::Stop => {
                let size = self.size.get().unwrap_or(next);
                (source.on_resize_stop)(event, ResizeData { size, ..data });
                self.reset();
            }
        }
    }
}

fn handler_of(resizing: Ref<Resizing>, phase: Phase, handle: Handle) -> DragHandler {
    resizing.with_ref(|it| {
        let mut handlers = it.handlers.borrow_mut();
        let handler = handlers.entry((phase, handle)).or_insert_with(|| {
            Rc::new(move |event, data| {
                resizing.with_ref(|it| it.resize(phase, handle, event, data))
            })
        });
        Rc::clone(handler)
    })
}

fn handle_element(resizing: Ref<Resizing>, source: &ResizeSource, handle: Handle) -> Element {
    let node_ref = resizing.with_ref(|it| {
        *it.refs
            .borrow_mut()
            .entry(handle)
            .or_insert_with(create_dom_ref)
    });
    let code = handle.code();
    let child = match &source.render_handle {
        Some(render) => render(handle, node_ref),
        None => rsx! {
            <span ref={node_ref} class={format!("react-resizable-handle react-resizable-handle-{code}")} />
        },
    };
    let drag = DragSource {
        disabled: source.draggable_options.disabled,
        on_start: handler_of(resizing, Phase::Start, handle),
        on_drag: handler_of(resizing, Phase::Resize, handle),
        on_stop: handler_of(resizing, Phase::Stop, handle),
        cancel: None,
        scale: 1.0,
        node_ref,
        child,
    };
    rsx! { <DraggableCore key={format!("resizableHandle-{code}")} source={drag} /> }
}

/// Gets the source and the props that an enclosing DraggableCore gave the element.
fn render_resizable(source: ResizeSource, given: RestProps) -> Element {
    let initial = source.clone();
    let resizing = use_ref(move || Resizing::new(initial));
    resizing.with_ref(|it| it.source.replace(source.clone()));
    use_layout_effect_with_cleanup(
        move || Some(Box::new(move || resizing.with_ref(Resizing::reset))),
        (),
    );
    let child_props = props_of(source.child);
    let mut children = children_to_array(ReactNode::from_value(child_props.get("children")));
    for &handle in source.handles.iter() {
        children.push(handle_element(resizing, &source, handle).into_value());
    }
    let class_name = classes!(class_of(child_props), source.class_name, "react-resizable");
    let props = RestProps::new()
        .with("onMouseDown", given.get("onMouseDown"))
        .with("onMouseUp", given.get("onMouseUp"))
        .with("className", class_name)
        .with("children", children);
    clone_element(source.child, props)
}

thread_local! {
    static RESIZABLE: BoxedComponent<ResizeSource> = BoxedComponent::new(render_resizable);
}

pub fn resizable(source: ResizeSource) -> Element {
    RESIZABLE.with(|component| component.element(source))
}
