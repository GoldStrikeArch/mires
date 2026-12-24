//! `store/index.ts` and `store/pubsub.ts` of `@xyflow/react`, and zustand's vanilla store.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::collections::HashSet;
use std::rc::Rc;

use mires::JsFn;
use mires_react::Callback;

use crate::changes::{selection_changes, Change, ChangeAction, Changeset};
use crate::lookups::{
    adopt_user_nodes, update_connection_lookup, AdoptOptions, UpdatedIds, INFINITE_EXTENT,
};
use crate::model::{
    ConnectionLookup, ConnectionMode, EdgeList, EdgeLookup, FlowEdge, FlowNode, HandleKind,
    NodeList, NodeLookup, ParentLookup, Transform, XyPosition, ZIndexMode,
};
use crate::ordered_map::OrderedMap;
use crate::shared::Shared;

/// A JS function without arguments: a listener, or the function that removes one.
pub type Listener = JsFn<(), ()>;

/// The listeners of a store by increasing id. As with a JavaScript `Set`, a walk visits a listener
/// that is added meanwhile and skips one that is removed; no borrow is held during a call.
#[derive(Default)]
pub struct Listeners {
    entries: RefCell<Vec<(u32, Listener)>>,
    next_id: Cell<u32>,
}

impl Listeners {
    pub fn add(&self, listener: Listener) -> u32 {
        let id = self.next_id.get();
        self.next_id.set(id + 1);
        self.entries.borrow_mut().push((id, listener));
        id
    }

    pub fn remove(&self, id: u32) {
        let mut entries = self.entries.borrow_mut();
        if let Ok(index) = entries.binary_search_by_key(&id, |entry| entry.0) {
            entries.remove(index);
        }
    }

    fn is_empty(&self) -> bool {
        self.entries.borrow().is_empty()
    }

    /// The first listener whose id is at least `id`.
    fn from_id(&self, id: u32) -> Option<(u32, Listener)> {
        let entries = self.entries.borrow();
        entries
            .get(entries.partition_point(|entry| entry.0 < id))
            .copied()
    }

    fn notify(&self) {
        let mut next = 0;
        while let Some((id, listener)) = self.from_id(next) {
            listener.call0();
            next = id + 1;
        }
    }
}

/// The state is replaced on every `set_state`.
pub struct Store<S> {
    state: RefCell<Shared<S>>,
    pub listeners: Listeners,
}

impl<S> Store<S> {
    fn new(state: S) -> Self {
        Self {
            state: RefCell::new(Shared::new(state)),
            listeners: Listeners::default(),
        }
    }

    pub fn state(&self) -> Shared<S> {
        self.state.borrow().clone()
    }

    pub fn set_state(&self, next: S) {
        *self.state.borrow_mut() = Shared::new(next);
        self.listeners.notify();
    }
}

/// Listeners per element id.
#[derive(Default)]
pub struct PubSub {
    listeners: RefCell<HashMap<String, Rc<Listeners>>>,
}

impl PubSub {
    pub fn add(&self, id: &str, listener: Listener) -> u32 {
        let mut listeners = self.listeners.borrow_mut();
        if let Some(set) = listeners.get(id) {
            return set.add(listener);
        }
        let set = Rc::new(Listeners::default());
        let listener_id = set.add(listener);
        listeners.insert(id.to_owned(), set);
        listener_id
    }

    pub fn remove(&self, id: &str, listener_id: u32) {
        let mut listeners = self.listeners.borrow_mut();
        let Some(set) = listeners.get(id) else {
            return;
        };
        set.remove(listener_id);
        if set.is_empty() {
            listeners.remove(id);
        }
    }

    fn publish(&self, ids: &UpdatedIds) {
        for id in ids.keys() {
            let set = self.listeners.borrow().get(id).cloned();
            if let Some(set) = set {
                set.notify();
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct ViewportState {
    pub transform: Transform,
    pub width: f64,
    pub height: f64,
}

#[derive(Clone)]
pub struct NodesState {
    pub nodes: NodeList,
    pub node_lookup: Rc<RefCell<NodeLookup>>,
    pub parent_lookup: Rc<RefCell<ParentLookup>>,
    pub nodes_initialized: bool,
}

#[derive(Clone)]
pub struct EdgesState {
    pub edges: EdgeList,
    pub edge_lookup: Rc<RefCell<EdgeLookup>>,
    pub connection_lookup: Rc<RefCell<ConnectionLookup>>,
}

/// One end of a connection that is being dragged.
#[derive(Clone)]
pub struct ConnectionHandle {
    pub node_id: String,
    pub kind: HandleKind,
}

#[derive(Clone, Default)]
pub struct ConnectionState {
    pub from_handle: Option<ConnectionHandle>,
    pub to_handle: Option<ConnectionHandle>,
    pub in_progress: bool,
}

pub type OnNodesChange = Callback<Changeset<FlowNode>>;
pub type OnEdgesChange = Callback<Changeset<FlowEdge>>;

#[derive(Clone)]
pub struct OptionsState {
    pub rf_id: String,
    pub no_pan_class_name: String,
    pub nodes_draggable: bool,
    pub nodes_connectable: bool,
    pub elements_selectable: bool,
    pub nodes_focusable: bool,
    pub edges_focusable: bool,
    pub connection_mode: ConnectionMode,
    pub on_nodes_change: Option<OnNodesChange>,
    pub on_edges_change: Option<OnEdgesChange>,
}

/// The five stores, the subscriptions per id and the actions.
pub struct Stores {
    pub viewport: Store<ViewportState>,
    pub nodes: Store<NodesState>,
    pub edges: Store<EdgesState>,
    pub connection: Store<ConnectionState>,
    pub options: Store<OptionsState>,
    pub node_listeners: PubSub,
    pub edge_listeners: PubSub,
    pub handle_listeners: PubSub,
}

impl Stores {
    pub fn new(viewport: ViewportState) -> Self {
        Self {
            viewport: Store::new(viewport),
            nodes: Store::new(NodesState {
                nodes: Rc::new(Vec::new()),
                node_lookup: Rc::new(RefCell::new(OrderedMap::new())),
                parent_lookup: Rc::new(RefCell::new(OrderedMap::new())),
                nodes_initialized: false,
            }),
            edges: Store::new(EdgesState {
                edges: Rc::new(Vec::new()),
                edge_lookup: Rc::new(RefCell::new(OrderedMap::new())),
                connection_lookup: Rc::new(RefCell::new(OrderedMap::new())),
            }),
            connection: Store::new(ConnectionState::default()),
            options: Store::new(OptionsState {
                rf_id: "1".to_owned(),
                no_pan_class_name: "nopan".to_owned(),
                nodes_draggable: true,
                nodes_connectable: true,
                elements_selectable: true,
                nodes_focusable: true,
                edges_focusable: true,
                connection_mode: ConnectionMode::Strict,
                on_nodes_change: None,
                on_edges_change: None,
            }),
            node_listeners: PubSub::default(),
            edge_listeners: PubSub::default(),
            handle_listeners: PubSub::default(),
        }
    }

    fn emit_node_changes(&self, changes: Vec<Change<FlowNode>>) {
        if changes.is_empty() {
            return;
        }
        let callback = self.options.state().on_nodes_change;
        if let Some(callback) = callback {
            callback.emit(Changeset::new(changes));
        }
    }

    fn emit_edge_changes(&self, changes: Vec<Change<FlowEdge>>) {
        if changes.is_empty() {
            return;
        }
        let callback = self.options.state().on_edges_change;
        if let Some(callback) = callback {
            callback.emit(Changeset::new(changes));
        }
    }

    pub fn set_nodes(&self, nodes: NodeList) {
        let state = NodesState::clone(&self.nodes.state());
        let options = AdoptOptions {
            node_origin: Some(XyPosition { x: 0.0, y: 0.0 }),
            node_extent: Some(INFINITE_EXTENT),
            elevate_nodes_on_select: Some(true),
            check_equality: Some(true),
            z_index_mode: Some(ZIndexMode::Basic),
        };
        let adoption = adopt_user_nodes(
            &nodes,
            &mut state.node_lookup.borrow_mut(),
            &mut state.parent_lookup.borrow_mut(),
            &options,
        );
        self.nodes.set_state(NodesState {
            nodes,
            nodes_initialized: adoption.nodes_initialized,
            ..state
        });
        self.node_listeners.publish(&adoption.updated_nodes);
    }

    pub fn set_edges(&self, edges: EdgeList) {
        let state = EdgesState::clone(&self.edges.state());
        let updated_edges = update_connection_lookup(
            &mut state.connection_lookup.borrow_mut(),
            &mut state.edge_lookup.borrow_mut(),
            &edges,
        );
        self.edges.set_state(EdgesState { edges, ..state });
        self.edge_listeners.publish(&updated_edges);
    }

    pub fn update_node_positions(&self, drag_items: &OrderedMap<XyPosition>, dragging: bool) {
        let mut changes = Vec::new();
        for (id, &position) in drag_items.iter() {
            changes.push(Change {
                id: id.clone(),
                action: ChangeAction::Position { position, dragging },
            });
        }
        self.emit_node_changes(changes);
    }

    fn node_selection_changes(&self, ids: &HashSet<String>) -> Vec<Change<FlowNode>> {
        let state = self.nodes.state();
        let lookup = state.node_lookup.borrow();
        selection_changes(
            lookup.iter().map(|(id, node)| (id, node.node.selected)),
            ids,
        )
    }

    fn edge_selection_changes(&self, ids: &HashSet<String>) -> Vec<Change<FlowEdge>> {
        let state = self.edges.state();
        let lookup = state.edge_lookup.borrow();
        selection_changes(lookup.iter().map(|(id, edge)| (id, edge.selected)), ids)
    }

    pub fn add_selected_nodes(&self, ids: &[String]) {
        self.emit_node_changes(self.node_selection_changes(&ids.iter().cloned().collect()));
        self.emit_edge_changes(self.edge_selection_changes(&HashSet::new()));
    }

    pub fn add_selected_edges(&self, ids: &[String]) {
        self.emit_edge_changes(self.edge_selection_changes(&ids.iter().cloned().collect()));
        self.emit_node_changes(self.node_selection_changes(&HashSet::new()));
    }
}
