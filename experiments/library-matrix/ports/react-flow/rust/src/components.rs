//! The components of `@xyflow/react` and the controlled application of
//! libraries/react-flow/reference.mjs.
//!
//! `mires-react` has no `memo`: the caller keeps the element of a child whose props are equal, and
//! React skips a child whose element is the same object. So the memoised components of the original
//! have a caller with this cache, and `no_memo` turns the cache off in the callers of `DefaultNode`
//! and `ReactFlow`, which are not memoised. `render = "react"` keeps a component without hooks a
//! React component. `EdgeWrapper` uses React memoization for the Bezier child.

use std::cell::Cell;
use std::rc::Rc;

use mires::{js_bindings, HostBox, JsFn, JsValue};
use mires_react::prelude::*;
use mires_web::dom::Element as DomElement;

use crate::changes::Changeset;
use crate::edges::{bezier_path, edge_position, elevated_edge_z_index, EdgePosition};
use crate::geometry::{node_dimensions, node_has_dimensions};
use crate::hooks::{
    handle_config_context, node_id_context, stores_context, use_edge, use_element,
    use_internal_node, use_option, use_stores, use_visible_edge_ids, use_visible_node_ids,
    HandleConfig, StoresRef,
};
use crate::model::{
    ConnectionMode, EdgeList, HandleKind, NodeData, NodeList, Position, Transform, ZIndexMode,
};
use crate::shared::Shared;
use crate::stores::{
    ConnectionHandle, ConnectionState, OnEdgesChange, OnNodesChange, OptionsState,
};

js_bindings! {
    #[js(get = "style")]
    fn element_style(element: DomElement) -> JsValue;

    #[js(set = "transform")]
    fn set_transform(style: JsValue, value: &str);
}

// components/Handle, components/Nodes/DefaultNode

fn is_handle(handle: Option<&ConnectionHandle>, node_id: &str, kind: HandleKind) -> bool {
    handle.is_some_and(|handle| handle.node_id == node_id && handle.kind == kind)
}

#[component(render = "react", no_memo)]
fn Handle(kind: HandleKind, position: Position, is_connectable: bool) -> Element {
    let stores = use_stores();
    let config =
        HostBox::<HandleConfig>::from_value_unchecked(use_js_context(&handle_config_context()))
            .get_cloned();
    let HandleConfig {
        rf_id,
        no_pan_class_name,
    } = config;
    let node_id = use_js_context(&node_id_context());
    use_element(
        stores,
        |stores| &stores.handle_listeners,
        format!("{node_id}-null-{}", kind.as_str()),
        |stores| stores.connection.state().snapshot(),
    );
    let connection = stores.get().connection.state();
    let ConnectionState {
        from_handle,
        to_handle,
        in_progress,
    } = &*connection;
    let is_end = from_handle
        .as_ref()
        .is_none_or(|handle| handle.kind != kind);
    let class = classes!(
        "react-flow__handle",
        format!("react-flow__handle-{}", position.as_str()),
        "nodrag",
        no_pan_class_name,
        if kind == HandleKind::Target { "target" } else { "source" },
        is_connectable => "connectable",
        "connectablestart",
        "connectableend",
        is_handle(from_handle.as_ref(), &node_id, kind) => "connectingfrom",
        is_handle(to_handle.as_ref(), &node_id, kind) => "connectingto",
        is_connectable && (!*in_progress || is_end) => "connectionindicator",
    );
    rsx! {
        <div
            data-handleid={JsValue::null()}
            data-nodeid={node_id.as_str()}
            data-handlepos={position.as_str()}
            data-id={format!("{rf_id}-{node_id}-null-{}", kind.as_str())}
            class={class}
        />
    }
}

/// The props that React Flow gives a node component.
#[derive(Clone)]
#[expect(dead_code, reason = "the default node reads only two of them")]
struct NodeProps {
    id: String,
    data: Rc<NodeData>,
    kind: &'static str,
    position_absolute_x: f64,
    position_absolute_y: f64,
    selected: bool,
    selectable: bool,
    draggable: bool,
    is_connectable: bool,
    dragging: bool,
    z_index: f64,
    width: f64,
    height: f64,
}

#[component(render = "react")]
fn DefaultNode(props: NodeProps) -> Element {
    let is_connectable = props.is_connectable;
    rsx! {
        <>
            <Handle kind={HandleKind::Target} position={Position::Top} is_connectable={is_connectable} />
            {props.data.label.as_str()}
            <Handle kind={HandleKind::Source} position={Position::Bottom} is_connectable={is_connectable} />
        </>
    }
}

// components/NodeWrapper, container/NodeRenderer

#[component(render = "react", no_memo)]
fn NodeWrapper(
    id: String,
    no_pan_class_name: String,
    rf_id: String,
    nodes_draggable: bool,
    nodes_connectable: bool,
    nodes_focusable: bool,
    elements_selectable: bool,
) -> Element {
    let internal_node = use_internal_node(&id).expect("a rendered node is in the store");
    let stores = use_stores();
    let node_ref = use_typed_dom_ref::<DomElement>();
    let node = &internal_node.node;
    let internals = &internal_node.internals;
    let is_draggable = node.draggable.unwrap_or(nodes_draggable);
    let is_selectable = node.selectable.unwrap_or(elements_selectable);
    let is_connectable = node.connectable.unwrap_or(nodes_connectable);
    let is_focusable = node.focusable.unwrap_or(nodes_focusable);
    let selected = node.selected.unwrap_or(false);
    let dragging = node.dragging.unwrap_or(false);
    let dimensions = node_dimensions(node);
    let position = internals.position_absolute;
    let class = classes!(
        "react-flow__node",
        "react-flow__node-default",
        is_draggable => no_pan_class_name,
        selected => "selected",
        is_selectable => "selectable",
        is_draggable => "draggable",
        dragging => "dragging",
    );
    let style = Style::new()
        .z_index(internals.z)
        .transform(format!("translate({}px,{}px)", position.x, position.y))
        .set(
            "pointerEvents",
            if is_selectable || is_draggable {
                "all"
            } else {
                "none"
            },
        )
        .set(
            "visibility",
            if node_has_dimensions(node) {
                "visible"
            } else {
                "hidden"
            },
        )
        .width(node.width)
        .height(node.height);
    let props = NodeProps {
        id: id.clone(),
        data: Rc::clone(&node.data),
        kind: "default",
        position_absolute_x: position.x,
        position_absolute_y: position.y,
        selected,
        selectable: is_selectable,
        draggable: is_draggable,
        is_connectable,
        dragging,
        z_index: internals.z,
        width: dimensions.width,
        height: dimensions.height,
    };
    let clicked_id = id.clone();
    let on_click = move |_: MouseEvent| {
        let stores = stores.get();
        let selected = {
            let state = stores.nodes.state();
            let lookup = state.node_lookup.borrow();
            lookup.get(&clicked_id).and_then(|node| node.node.selected)
        };
        if is_selectable && !selected.unwrap_or(false) {
            stores.add_selected_nodes(&[clicked_id.clone()]);
        }
    };
    rsx! {
        <div
            class={class}
            ref={node_ref}
            style={style}
            data-id={id.as_str()}
            data-testid={format!("rf__node-{id}")}
            on_click={on_click}
            tab_index={is_focusable.then_some(0)}
            role={is_focusable.then_some("group")}
            aria-roledescription="node"
            aria-describedby={format!("react-flow__node-desc-{rf_id}")}
        >
            {node_id_context().provider(id.clone(), rsx! { <DefaultNode props={props} /> })}
        </div>
    }
}

#[component(render = "react")]
fn NodeRenderer(only_render_visible_elements: bool) -> Element {
    let rf_id = use_option(|s| JsValue::erase(s.rf_id.as_str()));
    let no_pan_class_name = use_option(|s| JsValue::erase(s.no_pan_class_name.as_str()));
    let nodes_draggable = use_option(|s| JsValue::erase(s.nodes_draggable)).read::<bool>();
    let nodes_connectable = use_option(|s| JsValue::erase(s.nodes_connectable)).read::<bool>();
    let nodes_focusable = use_option(|s| JsValue::erase(s.nodes_focusable)).read::<bool>();
    let elements_selectable = use_option(|s| JsValue::erase(s.elements_selectable)).read::<bool>();
    let node_ids = use_visible_node_ids(only_render_visible_elements);
    let rf_id = rf_id.read::<&str>().to_owned();
    let no_pan_class_name = no_pan_class_name.read::<&str>().to_owned();
    let nodes: Vec<Element> = node_ids
        .iter()
        .map(|id| {
            rsx! {
                <NodeWrapper
                    key={id.as_str()}
                    id={id.clone()}
                    no_pan_class_name={no_pan_class_name.clone()}
                    rf_id={rf_id.clone()}
                    nodes_draggable={nodes_draggable}
                    nodes_connectable={nodes_connectable}
                    nodes_focusable={nodes_focusable}
                    elements_selectable={elements_selectable}
                />
            }
        })
        .collect();
    let style = Style::new()
        .position("absolute")
        .width("100%")
        .height("100%")
        .top(0)
        .left(0);
    rsx! { <div class="react-flow__nodes" style={style}>{nodes}</div> }
}

// components/Edges, components/EdgeWrapper, container/EdgeRenderer

/// The props that React Flow gives an edge component.
#[derive(Clone, PartialEq)]
struct EdgeProps {
    id: String,
    source: String,
    target: String,
    selected: Option<bool>,
    selectable: bool,
    position: EdgePosition,
    interaction_width: Option<f64>,
}

#[component(render = "react", no_memo)]
fn BezierEdge(props: EdgeProps) -> Element {
    let path = bezier_path(&props.position, 0.25).path;
    rsx! {
        <>
            <path d={path.as_str()} fill="none" class="react-flow__edge-path" />
            <path
                d={path.as_str()}
                fill="none"
                strokeOpacity={0}
                strokeWidth={props.interaction_width.unwrap_or(20.0)}
                class="react-flow__edge-interaction"
            />
        </>
    }
}

#[component(render = "react")]
fn EdgeWrapper(
    id: String,
    edges_focusable: bool,
    elements_selectable: bool,
    no_pan_class_name: String,
    rf_id: String,
    connection_mode: ConnectionMode,
) -> Element {
    let edge = use_edge(&id).expect("a rendered edge is in the store");
    let edge_ref = use_typed_dom_ref::<DomElement>();
    let stores = use_stores();
    let source_node = use_internal_node(&edge.source);
    let target_node = use_internal_node(&edge.target);
    let deps = (
        source_node.as_ref().map(Shared::snapshot),
        target_node.as_ref().map(Shared::snapshot),
        edge.snapshot(),
        id.as_str(),
        connection_mode == ConnectionMode::Strict,
    );
    let (selected, z_index) = (edge.selected.unwrap_or(false), edge.z_index.unwrap_or(0.0));
    let geometry = use_memo(
        move || {
            let (source, target) = (source_node.as_ref()?, target_node.as_ref()?);
            let position = edge_position(source, target, None, None, connection_mode);
            let z_index =
                elevated_edge_z_index(source, target, selected, z_index, true, ZIndexMode::Basic);
            position.map(|position| (position, z_index))
        },
        deps,
    );
    let is_focusable = edge.focusable.unwrap_or(edges_focusable);
    let is_selectable = edge.selectable.unwrap_or(elements_selectable);
    // Keep the hook unconditional when an endpoint disappears. Compare the primitive
    // props as React.memo would, including the two handle directions.
    let geometry = geometry.get();
    let position = geometry.map(|(position, _)| position);
    let deps = (
        id.as_str(),
        edge.source.as_str(),
        edge.target.as_str(),
        edge.selected,
        is_selectable,
        edge.interaction_width,
        position.map(|p| p.source_x),
        position.map(|p| p.source_y),
        position.map(|p| p.target_x),
        position.map(|p| p.target_y),
        position.map(|p| p.source_position as u8),
        position.map(|p| p.target_position as u8),
    );
    let props = position.map(|position| EdgeProps {
        id: id.clone(),
        source: edge.source.clone(),
        target: edge.target.clone(),
        selected: edge.selected,
        selectable: is_selectable,
        position,
        interaction_width: edge.interaction_width,
    });
    let child = use_memo(
        move || {
            props
                .as_ref()
                .map(|props| rsx! { <BezierEdge props={props.clone()} /> })
        },
        deps,
    );
    let Some((_, z_index)) = geometry else {
        return rsx! { <></> };
    };
    let class = classes!(
        "react-flow__edge",
        "react-flow__edge-default",
        no_pan_class_name,
        edge.selected.unwrap_or(false) => "selected",
        is_selectable => "selectable",
    );
    let clicked_id = id.clone();
    let on_click = move |_: MouseEvent| {
        if is_selectable {
            stores.get().add_selected_edges(&[clicked_id.clone()]);
        }
    };
    rsx! {
        <svg style={Style::new().z_index(z_index)}>
            <g
                class={class}
                on_click={on_click}
                tab_index={is_focusable.then_some(0)}
                role={if is_focusable { "group" } else { "img" }}
                aria-roledescription="edge"
                data-id={id.as_str()}
                data-testid={format!("rf__edge-{id}")}
                aria-label={format!("Edge from {} to {}", edge.source, edge.target)}
                aria-describedby={is_focusable.then(|| format!("react-flow__edge-desc-{rf_id}"))}
                ref={edge_ref}
            >
                {child.get().expect("a positioned edge has a child")}
            </g>
        </svg>
    }
}

#[component(render = "react")]
fn EdgeRenderer(only_render_visible_elements: bool) -> Element {
    let rf_id = use_option(|s| JsValue::erase(s.rf_id.as_str()));
    let no_pan_class_name = use_option(|s| JsValue::erase(s.no_pan_class_name.as_str()));
    let edges_focusable = use_option(|s| JsValue::erase(s.edges_focusable)).read::<bool>();
    let elements_selectable = use_option(|s| JsValue::erase(s.elements_selectable)).read::<bool>();
    let is_strict = use_option(|s| JsValue::erase(s.connection_mode == ConnectionMode::Strict));
    let edge_ids = use_visible_edge_ids(only_render_visible_elements);
    let rf_id = rf_id.read::<&str>().to_owned();
    let no_pan_class_name = no_pan_class_name.read::<&str>().to_owned();
    let connection_mode = if is_strict.read::<bool>() {
        ConnectionMode::Strict
    } else {
        ConnectionMode::Loose
    };
    let edges: Vec<Element> = edge_ids
        .iter()
        .map(|id| {
            rsx! {
                <EdgeWrapper
                    key={id.as_str()}
                    id={id.clone()}
                    edges_focusable={edges_focusable}
                    elements_selectable={elements_selectable}
                    no_pan_class_name={no_pan_class_name.clone()}
                    rf_id={rf_id.clone()}
                    connection_mode={connection_mode}
                />
            }
        })
        .collect();
    rsx! { <div class="react-flow__edges">{edges}</div> }
}

// container/Viewport: writes the transform to the DOM, so panning alone does not render

/// Adding zero turns -0 into 0, which JavaScript prints without the sign.
fn transform_string(transform: Transform) -> String {
    let Transform { x, y, zoom } = transform;
    format!("translate({}px,{}px) scale({zoom})", x + 0.0, y + 0.0)
}

#[component(render = "react", no_memo)]
fn Viewport(children: ReactNode) -> Element {
    let stores = use_stores();
    let viewport_ref = use_typed_dom_ref::<DomElement>();
    let (initial_transform, _) = use_state(move || stores.get().viewport.state().transform);
    use_layout_effect_with_cleanup(
        move || {
            let previous: Cell<Option<Transform>> = Cell::new(None);
            let apply = move || {
                let transform = stores.get().viewport.state().transform;
                let is_same = previous.get().is_some_and(|previous| {
                    transform.x == previous.x
                        && transform.y == previous.y
                        && transform.zoom == previous.zoom
                });
                if is_same {
                    return;
                }
                previous.set(Some(transform));
                if let Some(element) = viewport_ref.current() {
                    set_transform(element_style(element), &transform_string(transform));
                }
            };
            apply();
            let unsubscribe = stores.viewport_subscribe().call1(JsFn::new(apply));
            Some(Box::new(move || unsubscribe.call0()))
        },
        stores.as_value(),
    );
    let style = Style::new().transform(transform_string(initial_transform.get()));
    rsx! { <div ref={viewport_ref} class="react-flow__viewport" style={style}>{children}</div> }
}

// components/StoreUpdater, components/ReactFlowProvider, container/ReactFlow

#[derive(Clone, Default)]
struct PreviousProps {
    nodes: Option<NodeList>,
    edges: Option<EdgeList>,
    on_nodes_change: Option<OnNodesChange>,
    on_edges_change: Option<OnEdgesChange>,
}

fn is_same_callback<T>(callback: Callback<T>, previous: Option<Callback<T>>) -> bool {
    previous.is_some_and(|previous| {
        callback
            .into_dep_value()
            .strictly_equals(previous.into_dep_value())
    })
}

#[component(render = "react", no_memo)]
fn StoreUpdater(
    nodes: State<NodeList>,
    edges: State<EdgeList>,
    on_nodes_change: OnNodesChange,
    on_edges_change: OnEdgesChange,
) -> Element {
    let stores = use_stores();
    let previous = use_ref(PreviousProps::default);
    use_effect(
        move || {
            let stores = stores.get();
            let last = previous.get();
            let (nodes, edges) = (nodes.get(), edges.get());
            if !last.nodes.is_some_and(|last| Rc::ptr_eq(&last, &nodes)) {
                stores.set_nodes(Rc::clone(&nodes));
            }
            if !last.edges.is_some_and(|last| Rc::ptr_eq(&last, &edges)) {
                stores.set_edges(Rc::clone(&edges));
            }
            if !is_same_callback(on_nodes_change, last.on_nodes_change) {
                let mut options = OptionsState::clone(&stores.options.state());
                options.on_nodes_change = Some(on_nodes_change);
                stores.options.set_state(options);
            }
            if !is_same_callback(on_edges_change, last.on_edges_change) {
                let mut options = OptionsState::clone(&stores.options.state());
                options.on_edges_change = Some(on_edges_change);
                stores.options.set_state(options);
            }
            previous.set(PreviousProps {
                nodes: Some(nodes),
                edges: Some(edges),
                on_nodes_change: Some(on_nodes_change),
                on_edges_change: Some(on_edges_change),
            });
        },
        (nodes, edges, on_nodes_change, on_edges_change),
    );
    rsx! { <></> }
}

#[component(render = "react")]
fn GraphView(only_render_visible_elements: bool) -> Element {
    let rf_id = use_option(|s| JsValue::erase(s.rf_id.as_str()));
    let no_pan_class_name = use_option(|s| JsValue::erase(s.no_pan_class_name.as_str()));
    let config = use_memo(
        move || HandleConfig {
            rf_id: rf_id.read::<&str>().to_owned(),
            no_pan_class_name: no_pan_class_name.read::<&str>().to_owned(),
        },
        (rf_id, no_pan_class_name),
    );
    handle_config_context().provider(
        config.into_dep_value(),
        rsx! {
            <Viewport>
                <EdgeRenderer only_render_visible_elements={only_render_visible_elements} />
                <NodeRenderer only_render_visible_elements={only_render_visible_elements} />
            </Viewport>
        },
    )
}

#[component(render = "react")]
fn ReactFlow(
    stores: JsValue,
    nodes: State<NodeList>,
    edges: State<EdgeList>,
    on_nodes_change: OnNodesChange,
    on_edges_change: OnEdgesChange,
    only_render_visible_elements: bool,
) -> Element {
    stores_context().provider(
        stores,
        rsx! {
            <>
                <StoreUpdater
                    nodes={nodes}
                    edges={edges}
                    on_nodes_change={on_nodes_change}
                    on_edges_change={on_edges_change}
                />
                <div class="react-flow">
                    <GraphView only_render_visible_elements={only_render_visible_elements} />
                </div>
            </>
        },
    )
}

/// What the application shows to the driver, as an instance ref would.
#[derive(Clone)]
pub struct AppState {
    pub nodes: State<NodeList>,
    pub set_nodes: StateSetter<NodeList>,
    pub set_edges: StateSetter<EdgeList>,
}

pub type AppHandle = Rc<Cell<Option<AppState>>>;

/// What the driver gives the application.
#[derive(Clone)]
pub struct Setup {
    pub initial_nodes: NodeList,
    pub initial_edges: EdgeList,
    pub handle: AppHandle,
    pub stores: StoresRef,
    pub only_render_visible_elements: bool,
}

/// The application: controlled nodes and edges.
#[component(render = "react", no_memo)]
pub fn App(setup: Setup) -> Element {
    let initial_nodes = Rc::clone(&setup.initial_nodes);
    let initial_edges = Rc::clone(&setup.initial_edges);
    let (nodes, set_nodes) = use_state(move || Rc::clone(&initial_nodes));
    let (edges, set_edges) = use_state(move || Rc::clone(&initial_edges));
    let on_nodes_change = use_callback(
        move |changes: Changeset<_>| {
            set_nodes.update(move |current| Rc::new(changes.apply_to(current)))
        },
        (),
    );
    let on_edges_change = use_callback(
        move |changes: Changeset<_>| {
            set_edges.update(move |current| Rc::new(changes.apply_to(current)))
        },
        (),
    );
    setup.handle.set(Some(AppState {
        nodes,
        set_nodes,
        set_edges,
    }));
    rsx! {
        <ReactFlow
            stores={setup.stores.as_value()}
            nodes={nodes}
            edges={edges}
            on_nodes_change={on_nodes_change}
            on_edges_change={on_edges_change}
            only_render_visible_elements={setup.only_render_visible_elements}
        />
    }
}
