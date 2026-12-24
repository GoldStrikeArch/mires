//! The contexts and hooks of `@xyflow/react`.
//!
//! `mires_react::use_sync_external_store` makes a new subscribe function on every render, so that
//! React would resubscribe to a store each time, and it compares snapshots with `PartialEq`. The
//! original gives React one subscribe function per store and compares by reference. Hence the direct
//! bindings of the two React hooks.
//!
//! A snapshot stands for a record, so a hook reads the record itself from the store after React has
//! accepted the snapshot; no store changes during a render.

use std::rc::Rc;

use mires::{js_bindings, HostBox, JsArray, JsFn, JsValue};
use mires_react::prelude::*;

use crate::edges::is_edge_visible;
use crate::geometry::nodes_inside;
use crate::model::{FlowEdge, InternalNode, Rect};
use crate::shared::Shared;
use crate::stores::{Listener, Listeners, OptionsState, PubSub, Stores};

pub type Subscribe = JsFn<(Listener,), Listener>;
type GetSnapshot = JsFn<(), JsValue>;

js_bindings! {
    module = "react";

    #[js(call = "useCallback")]
    fn react_use_callback(callback: GetSnapshot, deps: JsArray<JsValue>) -> GetSnapshot;

    #[js(call = "useSyncExternalStore")]
    fn react_use_sync_external_store(
        subscribe: Subscribe,
        get_snapshot: GetSnapshot,
        get_server_snapshot: GetSnapshot,
    ) -> JsValue;
}

/// The stores with one subscribe function per store, so that React subscribes once.
struct StoresEntry {
    stores: Rc<Stores>,
    viewport: Subscribe,
    nodes: Subscribe,
    edges: Subscribe,
    options: Subscribe,
}

/// A handle of the stores that closures can copy. Mires registers a JS function whose closure owns
/// an `Rc` with a `FinalizationRegistry`, and the hooks below make several functions per render.
#[derive(Clone, Copy)]
pub struct StoresRef(JsValue);

impl StoresRef {
    pub fn new(stores: Rc<Stores>) -> Self {
        let subscribe_to = |listeners: fn(&Stores) -> &Listeners| -> Subscribe {
            let stores = Rc::clone(&stores);
            JsFn::new(move |listener: Listener| -> Listener {
                let id = listeners(&stores).add(listener);
                let stores = Rc::clone(&stores);
                JsFn::new(move || listeners(&stores).remove(id))
            })
        };
        let entry = StoresEntry {
            viewport: subscribe_to(|stores| &stores.viewport.listeners),
            nodes: subscribe_to(|stores| &stores.nodes.listeners),
            edges: subscribe_to(|stores| &stores.edges.listeners),
            options: subscribe_to(|stores| &stores.options.listeners),
            stores,
        };
        Self(HostBox::new(entry).as_value())
    }

    fn entry<R>(self, read: impl Fn(&StoresEntry) -> R) -> R {
        HostBox::<StoresEntry>::from_value_unchecked(self.0).with_ref_fn(read)
    }

    pub fn get(self) -> Rc<Stores> {
        self.entry(|entry| Rc::clone(&entry.stores))
    }

    pub fn viewport_subscribe(self) -> Subscribe {
        self.entry(|entry| entry.viewport)
    }

    /// The JS object, which is the value of the context.
    pub fn as_value(self) -> JsValue {
        self.0
    }
}

#[derive(Clone)]
pub struct HandleConfig {
    pub rf_id: String,
    pub no_pan_class_name: String,
}

// The value of a typed `Context` is boxed again in every render of the provider. The stores and the
// configuration keep their identity in contexts of JS values.
thread_local! {
    static STORES: JsContext<JsValue> = create_js_context(JsValue::null());
    static HANDLE_CONFIG: JsContext<JsValue> = create_js_context(JsValue::null());
    static NODE_ID: JsContext<String> = create_js_context(String::new());
}

pub fn stores_context() -> JsContext<JsValue> {
    STORES.with(|context| *context)
}

pub fn handle_config_context() -> JsContext<JsValue> {
    HANDLE_CONFIG.with(|context| *context)
}

pub fn node_id_context() -> JsContext<String> {
    NODE_ID.with(|context| *context)
}

pub fn use_stores() -> StoresRef {
    StoresRef(use_js_context(&stores_context()))
}

/// Subscribes to a store. The snapshot function takes the place of the original's selector, which is
/// new in every render, so that its `useCallback` never returns an earlier function either.
fn use_store(
    stores: StoresRef,
    subscribe: Subscribe,
    select: impl Fn(&Stores) -> JsValue + 'static,
) -> JsValue {
    let select = JsFn::new(move || select(&stores.get()));
    let mut deps = JsArray::new();
    deps.push(subscribe.as_value());
    deps.push(select.as_value());
    let get_snapshot = react_use_callback(select, deps);
    react_use_sync_external_store(subscribe, get_snapshot, get_snapshot)
}

pub fn use_option(select: impl Fn(&OptionsState) -> JsValue + 'static) -> JsValue {
    let stores = use_stores();
    let subscribe = stores.entry(|entry| entry.options);
    use_store(stores, subscribe, move |stores| {
        select(&stores.options.state())
    })
}

/// Subscribes to one element. Both functions are new in every render, as in the original, so that
/// React subscribes again after each.
pub fn use_element(
    stores: StoresRef,
    listeners: fn(&Stores) -> &PubSub,
    id: String,
    get_snapshot: impl Fn(&Stores) -> JsValue + 'static,
) {
    let subscribe = JsFn::new(move |listener: Listener| -> Listener {
        let listener_id = listeners(&stores.get()).add(&id, listener);
        let id = id.clone();
        JsFn::new(move || listeners(&stores.get()).remove(&id, listener_id))
    });
    let get_snapshot = JsFn::new(move || get_snapshot(&stores.get()));
    react_use_sync_external_store(subscribe, get_snapshot, get_snapshot);
}

fn snapshot_of<T>(element: Option<Shared<T>>) -> JsValue {
    element.map_or_else(JsValue::undefined, |element| element.snapshot())
}

fn internal_node(stores: &Stores, id: &str) -> Option<Shared<InternalNode>> {
    stores.nodes.state().node_lookup.borrow().get(id).cloned()
}

fn flow_edge(stores: &Stores, id: &str) -> Option<Shared<FlowEdge>> {
    stores.edges.state().edge_lookup.borrow().get(id).cloned()
}

pub fn use_internal_node(id: &str) -> Option<Shared<InternalNode>> {
    let stores = use_stores();
    let node_id = id.to_owned();
    use_element(
        stores,
        |stores| &stores.node_listeners,
        id.to_owned(),
        move |stores| snapshot_of(internal_node(stores, &node_id)),
    );
    internal_node(&stores.get(), id)
}

pub fn use_edge(id: &str) -> Option<Shared<FlowEdge>> {
    let stores = use_stores();
    let edge_id = id.to_owned();
    use_element(
        stores,
        |stores| &stores.edge_listeners,
        id.to_owned(),
        move |stores| snapshot_of(flow_edge(stores, &edge_id)),
    );
    flow_edge(&stores.get(), id)
}

type Ids = Shared<Vec<String>>;

/// Returns the list of the previous snapshot if the new one is equal.
fn shallow_ids(previous: Ref<Option<Ids>>, next: Vec<String>) -> JsValue {
    if let Some(current) = previous.get() {
        if *current == next {
            return current.snapshot();
        }
    }
    let next = Shared::new(next);
    let snapshot = next.snapshot();
    previous.set(Some(next));
    snapshot
}

fn wanted_snapshot<S>(state: Shared<S>, wanted: bool) -> JsValue {
    if wanted {
        state.snapshot()
    } else {
        JsValue::undefined()
    }
}

pub fn use_visible_node_ids(only_visible: bool) -> Ids {
    let stores = use_stores();
    let (viewport_subscribe, nodes_subscribe) = stores.entry(|entry| (entry.viewport, entry.nodes));
    use_store(stores, viewport_subscribe, move |stores| {
        wanted_snapshot(stores.viewport.state(), only_visible)
    });
    let viewport = *stores.get().viewport.state();
    let previous = use_ref(|| None);
    use_store(stores, nodes_subscribe, move |stores| {
        let state = stores.nodes.state();
        let lookup = state.node_lookup.borrow();
        let ids = if only_visible {
            let rect = Rect {
                x: 0.0,
                y: 0.0,
                width: viewport.width,
                height: viewport.height,
            };
            let nodes = nodes_inside(&lookup, &rect, viewport.transform, true);
            nodes.iter().map(|node| node.node.id.clone()).collect()
        } else {
            lookup.keys().cloned().collect()
        };
        shallow_ids(previous, ids)
    });
    previous
        .get()
        .expect("the snapshot function has stored the list")
}

pub fn use_visible_edge_ids(only_visible: bool) -> Ids {
    let stores = use_stores();
    let (viewport_subscribe, nodes_subscribe) = stores.entry(|entry| (entry.viewport, entry.nodes));
    use_store(stores, viewport_subscribe, move |stores| {
        wanted_snapshot(stores.viewport.state(), only_visible)
    });
    let viewport = *stores.get().viewport.state();
    use_store(stores, nodes_subscribe, move |stores| {
        wanted_snapshot(stores.nodes.state(), only_visible)
    });
    let nodes = stores.get().nodes.state();
    let previous = use_ref(|| None);
    use_store(stores, stores.entry(|entry| entry.edges), move |stores| {
        let state = stores.edges.state();
        let mut ids = Vec::new();
        if only_visible {
            let lookup = nodes.node_lookup.borrow();
            for edge in state.edges.iter() {
                let (Some(source), Some(target)) =
                    (lookup.get(&edge.source), lookup.get(&edge.target))
                else {
                    continue;
                };
                if is_edge_visible(
                    source,
                    target,
                    viewport.width,
                    viewport.height,
                    viewport.transform,
                ) {
                    ids.push(edge.id.clone());
                }
            }
        } else {
            for edge in state.edges.iter() {
                ids.push(edge.id.clone());
            }
        }
        shallow_ids(previous, ids)
    });
    previous
        .get()
        .expect("the snapshot function has stored the list")
}
