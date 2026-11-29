#![forbid(unsafe_code)]
#![deny(warnings)]

//! Attribute-discovered multi-chunk ESM fixture crate for `oracle/js-ffi`.
//!
//! Exports four distinct chunks (`alpha`, `beta`, `counter_widget`, `worker_rpc`) that share
//! live internal Rust state and helpers through an auto-generated shared chunk.

use std::cell::RefCell;

use mires::prelude::*;
use mires::HostHandle;

/// Shared opaque handle exchanged across `alpha` and `beta` chunks.
#[js_opaque]
#[derive(Clone, Copy)]
pub struct ChunkNode(pub HostHandle);

/// Shared summary struct emitted in chunk `.d.mts` files.
#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedSnapshot {
    pub shared_counter: i32,
    pub item_count: u32,
    pub items: Vec<String>,
}

mod shared_state {
    use super::*;

    #[derive(Default)]
    struct Registry {
        counter: i32,
        items: Vec<String>,
        drops: Vec<String>,
    }

    thread_local! {
        static REGISTRY: RefCell<Registry> = RefCell::new(Registry::default());
    }

    pub fn reset() {
        REGISTRY.with(|r| *r.borrow_mut() = Registry::default());
    }

    pub fn push_item(prefix: &str, label: &str, delta: i32) -> SharedSnapshot {
        REGISTRY.with(|r| {
            let mut reg = r.borrow_mut();
            reg.counter = reg.counter.wrapping_add(delta);
            let count = reg.counter;
            reg.items.push(format!("{prefix}:{label}:{count}"));
            snapshot_of(&reg)
        })
    }

    pub fn bump(delta: i32) -> i32 {
        REGISTRY.with(|r| {
            let mut reg = r.borrow_mut();
            reg.counter = reg.counter.wrapping_add(delta);
            reg.counter
        })
    }

    pub fn snapshot() -> SharedSnapshot {
        REGISTRY.with(|r| snapshot_of(&r.borrow()))
    }

    pub fn record_drop(tag: &str) {
        REGISTRY.with(|r| r.borrow_mut().drops.push(tag.to_owned()));
    }

    pub fn take_drops() -> Vec<String> {
        REGISTRY.with(|r| std::mem::take(&mut r.borrow_mut().drops))
    }

    fn snapshot_of(reg: &Registry) -> SharedSnapshot {
        SharedSnapshot {
            shared_counter: reg.counter,
            item_count: reg.items.len() as u32,
            items: reg.items.clone(),
        }
    }
}

/// Resets shared multi-chunk Rust state (exported in chunk `alpha`).
#[js_export(chunk = "alpha", role = "island", rename_all = "camelCase")]
pub fn alpha_reset() {
    shared_state::reset();
}

/// Pushes an entry into shared state from chunk `alpha`.
#[js_export(chunk = "alpha", role = "island", rename_all = "camelCase")]
pub fn alpha_push(label: &str, delta: i32) -> SharedSnapshot {
    shared_state::push_item("alpha", label, delta)
}

/// Echoes an opaque `ChunkNode` along with the current shared counter from chunk `alpha`.
#[js_export(chunk = "alpha", role = "island", rename_all = "camelCase")]
pub fn alpha_echo_node(node: ChunkNode) -> (ChunkNode, i32) {
    (node, shared_state::snapshot().shared_counter)
}

/// Bumps the shared counter from chunk `beta` and returns the new value.
#[js_export(chunk = "beta", role = "island", rename_all = "camelCase")]
pub fn beta_bump(delta: i32) -> i32 {
    shared_state::bump(delta)
}

/// Reads the live shared snapshot from chunk `beta` (reflecting mutations made by `alpha` and `counter_widget`).
#[js_export(chunk = "beta", role = "island", rename_all = "camelCase")]
pub fn beta_summary() -> SharedSnapshot {
    shared_state::snapshot()
}

/// Drains recorded drop events from chunk `beta`.
#[js_export(chunk = "beta", role = "island", rename_all = "camelCase")]
pub fn beta_take_drops() -> Vec<String> {
    shared_state::take_drops()
}

/// Chunked ES6 class that mutates shared state and logs `Drop` into shared state.
#[js_export]
pub struct ChunkCounter {
    name: String,
    local: i32,
}

impl Drop for ChunkCounter {
    fn drop(&mut self) {
        shared_state::record_drop(&format!("ChunkCounter:{}", self.name));
    }
}

#[js_export(chunk = "counter_widget", role = "island", rename_all = "camelCase")]
impl ChunkCounter {
    /// Creates a new `ChunkCounter` in the `counter_widget` chunk.
    pub fn new(name: String, start: i32) -> Self {
        shared_state::bump(start);
        Self { name, local: start }
    }

    /// Increments both the local counter and the shared multi-chunk counter.
    pub fn step_both(&mut self, delta: i32) -> (i32, i32) {
        self.local = self.local.wrapping_add(delta);
        let shared = shared_state::bump(delta);
        (self.local, shared)
    }

    /// Formats the widget's local state.
    pub fn describe(&self) -> String {
        format!("{}:{}", self.name, self.local)
    }
}

/// Async procedure chunk reading live shared state asynchronously.
#[js_export(chunk = "worker_rpc", role = "procedure", rename_all = "camelCase")]
pub async fn rpc_fetch_summary(tag: &str) -> String {
    #[cfg(mires)]
    {
        let _ = Promise::resolve(JsValue::erase(1_i32)).await;
    }
    let snap = shared_state::snapshot();
    format!(
        "{tag}:counter={}:items={}",
        snap.shared_counter, snap.item_count
    )
}
