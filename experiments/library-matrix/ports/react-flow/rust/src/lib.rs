//! A port of the rendering core of React Flow on `mires-react`, and the driver of
//! libraries/react-flow/reference.mjs: it builds a graph, mounts the application and clicks, drags,
//! pans and edits.

#![forbid(unsafe_code)]

mod changes;
mod components;
mod edges;
mod geometry;
mod hooks;
mod lookups;
mod model;
mod ordered_map;
mod shared;
mod stores;

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use mires::{js_bindings, js_export, js_obj1, JsArray, JsFn, JsObject, JsString, JsValue};
use mires_react::prelude::*;
use mires_web::dom::{document, Element as DomElement};

use changes::{Change, ChangeAction, Changeset};
use components::{App, AppHandle, AppState, Setup};
use hooks::StoresRef;
use model::{
    FlowEdge, FlowNode, HandleKind, NodeData, NodeHandle, Position, Transform, XyPosition,
};
use ordered_map::OrderedMap;
use shared::Shared;
use stores::{Stores, ViewportState};

js_bindings! {
    #[js(get = "seed")]
    fn input_seed(input: JsValue) -> i32;

    #[js(get = "salt")]
    fn input_salt(input: JsValue) -> i32;

    #[js(get = "nodes")]
    fn input_nodes(input: JsValue) -> usize;

    #[js(get = "extraEdges")]
    fn input_extra_edges(input: JsValue) -> usize;

    #[js(get = "width")]
    fn input_width(input: JsValue) -> f64;

    #[js(get = "height")]
    fn input_height(input: JsValue) -> f64;

    #[js(get = "visibleOnly")]
    fn input_visible_only(input: JsValue) -> bool;

    #[js(get = "steps")]
    fn input_steps(input: JsValue) -> usize;

    #[js(get = "ticks")]
    fn input_ticks(input: JsValue) -> usize;

    #[js(get = "script")]
    fn input_script(input: JsValue) -> JsArray<JsString>;

    #[js(get = "detail")]
    fn input_detail(input: JsValue) -> bool;

    #[js(get = "childElementCount")]
    fn child_element_count(element: DomElement) -> usize;

    #[js(get = "style")]
    fn element_style(element: DomElement) -> JsValue;

    #[js(get = "transform")]
    fn style_transform(style: JsValue) -> &'static str;

    #[js(new = "MouseEvent")]
    fn mouse_event(name: &str, init: JsObject) -> JsValue;

    #[js(method = "dispatchEvent")]
    fn dispatch_event(element: DomElement, event: JsValue) -> bool;
}

js_bindings! {
    module = "react-dom";

    #[js(call = "flushSync")]
    fn react_flush_sync(callback: JsFn<(), ()>);
}

fn flush_sync(callback: impl Fn() + 'static) {
    react_flush_sync(JsFn::new(callback));
}

struct Mulberry32(u32);

impl Mulberry32 {
    fn new(seed: i32) -> Self {
        Self(seed as u32)
    }

    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let s = self.0;
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    /// `Math.floor(next() * n)`
    fn below(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }
}

/// The characters of a transform and of a path are ASCII.
fn hash_string(hash: i32, string: &str) -> i32 {
    string.bytes().fold(hash, |hash, byte| {
        hash.wrapping_mul(31).wrapping_add(i32::from(byte))
    })
}

fn query(root: DomElement, selector: &str) -> DomElement {
    root.query_selector(selector)
        .expect("the application renders this element")
}

fn click(element: DomElement) {
    flush_sync(move || {
        dispatch_event(
            element,
            mouse_event("click", js_obj1("bubbles", JsValue::erase(true))),
        );
    });
}

struct Driver {
    random: Mulberry32,
    content: Mulberry32,
    columns: usize,
    ticks: usize,
    stores: Rc<Stores>,
    app: AppHandle,
    node_count: usize,
    edge_count: usize,
    node_layer: DomElement,
    edge_layer: DomElement,
}

fn make_node(i: usize, columns: usize, content: &mut Mulberry32) -> Shared<FlowNode> {
    let width = (100 + content.below(80)) as f64;
    let height = (36 + content.below(20)) as f64;
    let x = ((i % columns) * 220 + content.below(40)) as f64;
    let y = (i / columns * 130 + content.below(40)) as f64;
    let handle = |kind, position, y| NodeHandle {
        id: None,
        kind,
        position,
        x: width / 2.0 - 3.0,
        y,
        width: Some(6.0),
        height: Some(6.0),
    };
    Shared::new(FlowNode {
        id: format!("n{i}"),
        position: XyPosition { x, y },
        data: Rc::new(NodeData {
            label: format!("Node {i}"),
        }),
        width: Some(width),
        height: Some(height),
        handles: Some(Rc::new(vec![
            handle(HandleKind::Target, Position::Top, -3.0),
            handle(HandleKind::Source, Position::Bottom, height - 3.0),
        ])),
        measured: None,
        selected: None,
        dragging: None,
        draggable: None,
        selectable: None,
        connectable: None,
        focusable: None,
        hidden: None,
        parent_id: None,
        z_index: None,
    })
}

fn make_edge(i: usize, source: String, target: String) -> Shared<FlowEdge> {
    Shared::new(FlowEdge {
        id: format!("e{i}"),
        source,
        target,
        source_handle: None,
        target_handle: None,
        selected: None,
        selectable: None,
        focusable: None,
        z_index: None,
        interaction_width: None,
    })
}

fn node_id(node: &Shared<FlowNode>) -> String {
    node.id.clone()
}

impl Driver {
    fn random_child(&mut self, layer: DomElement) -> DomElement {
        let index = self.random.below(child_element_count(layer));
        layer
            .children()
            .get(index)
            .expect("the layer has this child")
    }

    fn app(&self) -> AppState {
        let state = self.app.take().expect("the application is mounted");
        self.app.set(Some(state.clone()));
        state
    }

    fn step(&mut self, op: &str) {
        match op {
            "drag" => self.drag(),
            "select" => {
                if child_element_count(self.node_layer) > 0 {
                    click(self.random_child(self.node_layer));
                }
            }
            "edge" => {
                if child_element_count(self.edge_layer) > 0 {
                    click(query(
                        self.random_child(self.edge_layer),
                        ".react-flow__edge-interaction",
                    ));
                }
            }
            "pan" => self.pan(),
            "zoom" => self.zoom(),
            "label" => self.label(),
            "add" => self.add(),
            "remove" => self.remove(),
            _ => {}
        }
    }

    /// The selected nodes, or a random visible one, follow the pointer.
    fn drag(&mut self) {
        let lookup = Rc::clone(&self.stores.nodes.state().node_lookup);
        let mut items = OrderedMap::new();
        for (id, node) in lookup.borrow().iter() {
            if node.node.selected.unwrap_or(false) {
                items.insert(id.clone(), node.node.position);
            }
        }
        if items.len() == 0 && child_element_count(self.node_layer) > 0 {
            let element = self.random_child(self.node_layer);
            let id = element.get_attribute("data-id").expect("a node has an id");
            let position = lookup.borrow().get(&id).map(|node| node.node.position);
            items.insert(id, position.expect("the node is in the store"));
        }
        for tick in (0..=self.ticks).rev() {
            let dx = self.random.below(21) as f64 - 8.0;
            let dy = self.random.below(17) as f64 - 6.0;
            for position in items.values_mut() {
                position.x += dx;
                position.y += dy;
            }
            let (stores, items) = (Rc::clone(&self.stores), items.clone());
            flush_sync(move || stores.update_node_positions(&items, tick > 0));
        }
    }

    fn set_transform(stores: &Stores, transform: Transform) {
        let state = *stores.viewport.state();
        stores
            .viewport
            .set_state(ViewportState { transform, ..state });
    }

    fn pan(&mut self) {
        for _ in 0..self.ticks {
            let transform = self.stores.viewport.state().transform;
            let next = Transform {
                x: transform.x - self.random.below(60) as f64 + 20.0,
                y: transform.y - self.random.below(40) as f64 + 12.0,
                zoom: transform.zoom,
            };
            let stores = Rc::clone(&self.stores);
            flush_sync(move || Self::set_transform(&stores, next));
        }
    }

    fn zoom(&mut self) {
        let zoom = [0.5, 0.75, 1.0, 1.25][self.random.below(4)];
        let span = (self.columns * 130) as f64 * zoom;
        let next = Transform {
            x: -(self.random.next() * span).floor(),
            y: -(self.random.next() * span).floor(),
            zoom,
        };
        let stores = Rc::clone(&self.stores);
        flush_sync(move || Self::set_transform(&stores, next));
    }

    fn change_nodes(app: &AppState, changes: Changeset<FlowNode>) {
        app.set_nodes
            .update(move |current| Rc::new(changes.apply_to(current)));
    }

    fn label(&mut self) {
        let app = self.app();
        let nodes = app.nodes.get();
        let mut changes = Vec::new();
        for _ in 0..5 {
            if nodes.is_empty() {
                break;
            }
            let id = node_id(&nodes[self.random.below(nodes.len())]);
            let label = format!("Renamed {id} {}", self.content.below(1000));
            changes.push(Change {
                id,
                action: ChangeAction::Data(NodeData { label }),
            });
        }
        let changes = Cell::new(Some(Changeset::new(changes)));
        flush_sync(move || {
            if let Some(changes) = changes.take() {
                Self::change_nodes(&app, changes);
            }
        });
    }

    fn add(&mut self) {
        let app = self.app();
        let nodes = app.nodes.get();
        let mut added = Vec::new();
        let mut edges = Vec::new();
        for _ in 0..5 {
            let node = make_node(self.node_count, self.columns, &mut self.content);
            self.node_count += 1;
            let id = node_id(&node);
            let source = if nodes.is_empty() {
                id.clone()
            } else {
                node_id(&nodes[self.random.below(nodes.len())])
            };
            added.push(Change {
                id: id.clone(),
                action: ChangeAction::Add(node),
            });
            edges.push(make_edge(self.edge_count, source, id));
            self.edge_count += 1;
        }
        let changes = Cell::new(Some((Changeset::new(added), edges)));
        flush_sync(move || {
            if let Some((added, edges)) = changes.take() {
                Self::change_nodes(&app, added);
                app.set_edges.update(move |current| {
                    Rc::new(current.iter().chain(&edges).cloned().collect())
                });
            }
        });
    }

    fn remove(&mut self) {
        let app = self.app();
        let nodes = app.nodes.get();
        if nodes.len() <= 1 {
            return;
        }
        let id = node_id(&nodes[self.random.below(nodes.len())]);
        flush_sync(move || {
            let changes = vec![Change {
                id: id.clone(),
                action: ChangeAction::Remove,
            }];
            Self::change_nodes(&app, Changeset::new(changes));
            let id = id.clone();
            app.set_edges.update(move |current| {
                let is_kept = |edge: &&Shared<FlowEdge>| edge.source != id && edge.target != id;
                Rc::new(current.iter().filter(is_kept).cloned().collect())
            });
        });
    }

    fn row(&mut self, op: &str, viewport: DomElement, hash: &mut i32) -> JsValue {
        let node_total = child_element_count(self.node_layer);
        let edge_total = child_element_count(self.edge_layer);
        if node_total > 0 {
            let node = self.random_child(self.node_layer);
            *hash = hash_string(*hash, style_transform(element_style(node)));
        }
        if edge_total > 0 {
            let path = query(self.random_child(self.edge_layer), "path");
            *hash = hash_string(*hash, &path.get_attribute("d").expect("a path has a shape"));
        }
        let mut row = JsArray::<JsValue>::new();
        row.push(JsValue::erase(op));
        let (nodes, edges) = (self.stores.nodes.state(), self.stores.edges.state());
        row.push(JsValue::erase(nodes.nodes.len()));
        row.push(JsValue::erase(nodes.node_lookup.borrow().len()));
        row.push(JsValue::erase(edges.edges.len()));
        row.push(JsValue::erase(edges.connection_lookup.borrow().len()));
        row.push(JsValue::erase(node_total));
        row.push(JsValue::erase(edge_total));
        row.push(JsValue::erase(style_transform(element_style(viewport))));
        row.push(JsValue::erase(*hash));
        row.as_value()
    }
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let seed = input_seed(input);
    let count = input_nodes(input);
    let mut random = Mulberry32::new(seed);
    let mut content = Mulberry32::new(seed.wrapping_add(input_salt(input)));
    let columns = (count as f64).sqrt().ceil() as usize;
    let nodes: Vec<_> = (0..count)
        .map(|i| make_node(i, columns, &mut content))
        .collect();
    let mut edges = Vec::new();
    for i in 1..count {
        let source = (i - 1).saturating_sub(random.below(columns + 1));
        edges.push(make_edge(
            edges.len(),
            format!("n{source}"),
            format!("n{i}"),
        ));
        if random.below(100) < input_extra_edges(input) {
            edges.push(make_edge(
                edges.len(),
                format!("n{}", random.below(i)),
                format!("n{i}"),
            ));
        }
    }
    let (node_count, edge_count) = (nodes.len(), edges.len());
    let stores = Rc::new(Stores::new(ViewportState {
        transform: Transform {
            x: 0.0,
            y: 0.0,
            zoom: 1.0,
        },
        width: input_width(input),
        height: input_height(input),
    }));
    let app = AppHandle::default();
    let setup = Setup {
        initial_nodes: Rc::new(nodes),
        initial_edges: Rc::new(edges),
        handle: Rc::clone(&app),
        stores: StoresRef::new(Rc::clone(&stores)),
        only_render_visible_elements: input_visible_only(input),
    };
    let page = document();
    let host = page.create_element("div");
    page.body()
        .expect("a page has a body")
        .append_child(host.into());
    let root = Rc::new(RefCell::new(Some(create_root(host))));
    {
        let root = Rc::clone(&root);
        flush_sync(move || {
            if let Some(root) = root.borrow().as_ref() {
                root.render(rsx! { <App setup={setup.clone()} /> });
            }
        });
    }
    let viewport = query(host, ".react-flow__viewport");
    let layer = |index| {
        viewport
            .children()
            .get(index)
            .expect("the viewport has two layers")
    };
    let mut driver = Driver {
        random,
        content,
        columns,
        ticks: input_ticks(input),
        stores,
        app,
        node_count,
        edge_count,
        edge_layer: layer(0),
        node_layer: layer(1),
    };
    let detail = input_detail(input);
    let script = input_script(input);
    let mut out = JsArray::<JsValue>::new();
    let mut hash = 0;
    let mut look = |driver: &mut Driver, op: &str| {
        out.push(driver.row(op, viewport, &mut hash));
        if detail {
            out.push(JsValue::erase(host.inner_html().as_str()));
        }
    };
    look(&mut driver, "mount");
    for step in 0..input_steps(input) {
        let op = script.get(step % script.len()).to_rust_string();
        driver.step(&op);
        look(&mut driver, &op);
    }
    flush_sync(move || {
        if let Some(root) = root.take() {
            root.unmount();
        }
    });
    host.remove();
    out.as_value()
}
