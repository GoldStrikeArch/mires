#!/usr/bin/env bash
# End-to-end verification of the Mires DX Architecture (Waves 1-4):
#   Wave 1:
#     - Rich `[package.metadata.mires.npm]` (`name`, `side-effects`, `keywords`, `repository`,
#       `peer-dependencies`) + `--message-format=json` `external_imports`
#     - Generic `#[js_opaque(ts = "Signal<T>")]` with concrete TS substitution
#     - `#[js_opaque(ts = "Element", extends = DomNode)]` safe zero-cost `From` upcast
#     - `#[js_export(default)]` on both a free function and an ES6 class (`DefaultCounter`)
#     - `SpawnScope` + `spawn_local_scoped`: owner restored across `.await` + disposal cancels/drops
#   Wave 2:
#     - `HostBox<T>` stored through SolidJS `createSignal`, `with_ref`/`with_mut`/`clone`/`is_alive`/
#       `take`/`drop_now` + deterministic `Drop` tracking
#     - Unified closure bridge: `JsFn::new_once` / `callback_once`, `DisposableCallback`, and
#       `with_scoped_fn_mut` borrowing non-'static stack locals inside `batch(...)`
#     - GC classes with `#[js_export(getter)]` / `#[js_export(setter)]` + unified `tag = "kind"` enum
#     - Compiler-driven `MarshalPool` intrinsics (`marshal_to_js`/`marshal_from_js`/
#       `marshal_to_json`/`marshal_from_json`) on plain unannotated structs
#   Wave 3:
#     - `#[js_interface]` lazy zero-copy JS props views, `#[js(rename = "data-id")]`,
#       `#[js(mutable)]`, and Rust-side getter-capable builder
#     - `#[js(variadic)]` spread calls (`h(tag, props, ...children)`)
#     - `js_init` (runs once at module load) and `js_once` (runs lazily on first call)
#     - `import_chunk` dynamic lazy chunk loading + `.artifacts.json` import mapping
#     - Fast relink (`cargo mires link`)
#     - Strict TypeScript (`tsc --noEmit --strict --module nodenext --moduleResolution nodenext`)
#     - Zero-dependency `packages/vite-plugin-mires` unit suite
#   Wave 4:
#     - 4A: Direct `HostBox`-backed `#[js_export] impl Class` (zero `class_handle` slab, zero
#           `cls_reg`/`cls_unreg`, `TypeError("Illegal invocation")` `instanceof` guards, and
#           defensive `HostBox` handle type guard)
#     - 4B: `MarshalPool` honoring `#[js(default)]` (with custom `Default::default` monomorphization),
#           `#[js(skip)]`, `#[js(skip_serializing_if_none)]`, variant `#[js(rename)]`/`rename_all`,
#           plus `#[derive(ToJs, FromJs)]` convergence (both `MarshalPool` fast path and custom
#           manual `ToJs`/`FromJs` fallback)
#     - 4C: Generic `#[js_interface]` (`ListProps<T>`) + `#[js_interface(extends = BaseWidgetProps)]`
#           with automatic `.d.mts` dependency hoisting, plus direct `HostBox<T>`, `JsObject`, and
#           `DisposableCallback` on `#[js_export]` boundaries & strict `tsc`

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"

if [ ! -x "$cargo_mires" ]; then
	echo "dx-architecture-e2e.sh: missing $cargo_mires (run cargo build --release -p cargo-mires)" >&2
	exit 1
fi

tsc_bin=""
if [ -x "$root/node_modules/.bin/tsc" ]; then
	tsc_bin="$root/node_modules/.bin/tsc"
elif [ -x "$root/../../../node_modules/.bin/tsc" ]; then
	tsc_bin="$root/../../../node_modules/.bin/tsc"
fi

tmp=$(mktemp -d)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

ws="$tmp/dx-workspace"
mock_solid_dir="$tmp/node_modules/mock-solid"
solid_out="$tmp/node_modules/@acme/solid-demo"
default_cls_out="$tmp/default-cls-out"
relink_out_dir="$tmp/relink-out"

mkdir -p \
	"$mock_solid_dir" \
	"$solid_out" \
	"$default_cls_out" \
	"$relink_out_dir" \
	"$ws/solid-demo/src" \
	"$ws/default-cls-demo/src" \
	"$ws/relink-leaf/src"

# ------------------------------------------------------------------------------
# 1. Mock SolidJS reactive runtime (`node_modules/mock-solid`)
# ------------------------------------------------------------------------------
cat >"$mock_solid_dir/package.json" <<'EOF'
{
  "name": "mock-solid",
  "version": "1.0.0",
  "type": "module",
  "exports": {
    ".": {
      "types": "./index.d.ts",
      "import": "./index.mjs"
    }
  }
}
EOF

cat >"$mock_solid_dir/index.mjs" <<'EOF'
let currentOwner = null;
let currentListener = null;
let nextOwnerId = 0;
let batchDepth = 0;
const pendingEffects = new Set();

export const templateStats = {
  created: 0,
  cloned: 0,
  lazyTokens: 0,
};

export function createRoot(fn) {
  const prevOwner = currentOwner;
  const owner = {
    id: ++nextOwnerId,
    cleanups: [],
    disposed: false,
  };
  const dispose = () => {
    if (owner.disposed) return;
    owner.disposed = true;
    const list = owner.cleanups.splice(0);
    for (const cb of list) {
      cb();
    }
  };
  currentOwner = owner;
  try {
    return fn(dispose);
  } finally {
    currentOwner = prevOwner;
  }
}

export function getOwner() {
  return currentOwner;
}

export function runWithOwner(owner, fn) {
  const prevOwner = currentOwner;
  currentOwner = owner;
  try {
    return fn();
  } finally {
    currentOwner = prevOwner;
  }
}

export function onCleanup(fn) {
  if (!currentOwner) return;
  if (currentOwner.disposed) {
    fn();
    return;
  }
  currentOwner.cleanups.push(fn);
}

function flushEffects() {
  while (pendingEffects.size > 0) {
    const queue = Array.from(pendingEffects);
    pendingEffects.clear();
    for (const run of queue) {
      run();
    }
  }
}

export function batch(fn) {
  batchDepth += 1;
  try {
    return fn();
  } finally {
    batchDepth -= 1;
    if (batchDepth === 0) {
      flushEffects();
    }
  }
}

export function createSignal(initial) {
  let value = initial;
  const subscribers = new Set();
  const read = () => {
    if (currentListener) {
      subscribers.add(currentListener);
    }
    return value;
  };
  const write = (next) => {
    value = typeof next === "function" ? next(value) : next;
    for (const sub of Array.from(subscribers)) {
      if (batchDepth > 0) {
        pendingEffects.add(sub);
      } else {
        sub();
      }
    }
    return value;
  };
  return [read, write];
}

export function createEffect(fn) {
  const run = () => {
    const prev = currentListener;
    currentListener = run;
    try {
      fn();
    } finally {
      currentListener = prev;
    }
  };
  run();
}

export function template(html) {
  templateStats.created += 1;
  return Object.freeze({
    html,
    clone() {
      templateStats.cloned += 1;
      return { html, cloneIndex: templateStats.cloned };
    },
  });
}

export function makeLazyToken() {
  templateStats.lazyTokens += 1;
  return { tokenId: templateStats.lazyTokens };
}

// Variadic hyperscript element builder: retains `props` by reference without touching getters.
export function h(tag, props, ...children) {
  return { tag, props, children };
}
EOF

cat >"$mock_solid_dir/index.d.ts" <<'EOF'
export type Signal<T> = [() => T, (next: T) => void];
export type Node = { tag: string };
export type Element = Node & { id: string };

export interface Owner {
  id: number;
  cleanups: Array<() => void>;
  disposed: boolean;
}

export interface TemplateObject {
  readonly html: string;
  clone(): { html: string; cloneIndex: number };
}

export interface HyperscriptElement {
  tag: string;
  props: unknown;
  children: unknown[];
}

export declare const templateStats: {
  created: number;
  cloned: number;
  lazyTokens: number;
};

export declare function createRoot<T>(fn: (dispose: () => void) => T): T;
export declare function getOwner(): Owner | null;
export declare function runWithOwner<T>(owner: Owner | null, fn: () => T): T;
export declare function onCleanup(fn: () => void): void;
export declare function batch<T>(fn: () => T): T;
export declare function createSignal<T>(initial: T): Signal<T>;
export declare function createEffect(fn: () => void): void;
export declare function template(html: string): TemplateObject;
export declare function makeLazyToken(): { tokenId: number };
export declare function h(tag: string, props: unknown, ...children: unknown[]): HyperscriptElement;

declare global {
  type Signal<T> = [() => T, (next: T) => void];
  type Node = { tag: string };
  type Element = Node & { id: string };
}
EOF

# ------------------------------------------------------------------------------
# 2. Rust workspace (`solid-demo`, `default-cls-demo`, `relink-leaf`)
# ------------------------------------------------------------------------------
cat >"$ws/Cargo.toml" <<'EOF'
[workspace]
resolver = "2"
members = ["solid-demo", "default-cls-demo", "relink-leaf"]
EOF

cat >"$ws/relink-leaf/Cargo.toml" <<EOF
[package]
name = "relink-leaf"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
EOF

cat >"$ws/relink-leaf/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
#![deny(warnings)]

use mires::prelude::*;

#[js_export(raw)]
pub fn fast_relink_add(a: i32, b: i32) -> i32 {
    a.wrapping_add(b)
}
EOF

cat >"$ws/default-cls-demo/Cargo.toml" <<EOF
[package]
name = "default-cls-demo"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
relink-leaf = { path = "../relink-leaf" }
EOF

cat >"$ws/default-cls-demo/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
#![deny(warnings)]

use mires::prelude::*;

/// Default-exported stateful counter class verifying `#[js_export(default)] impl`.
#[js_export]
pub struct DefaultCounter {
    count: i32,
}

#[js_export(default, rename_all = "camelCase")]
impl DefaultCounter {
    pub fn new(initial: i32) -> Self {
        Self { count: initial }
    }

    #[js_export(getter)]
    pub fn value(&self) -> i32 {
        self.count
    }

    pub fn increment(&mut self, delta: i32) -> i32 {
        self.count = relink_leaf::fast_relink_add(self.count, delta);
        self.count
    }
}
EOF

cat >"$ws/solid-demo/Cargo.toml" <<EOF
[package]
name = "solid-demo"
version = "0.2.0"
edition = "2021"
description = "Mires DX Architecture Wave 1-3 E2E fixture"
license = "MIT"
publish = false

[dependencies]
mires = { path = "$root/mires" }

[package.metadata.mires.npm]
name = "@acme/solid-demo"
side-effects = false
keywords = ["mires", "solid-js"]
repository = "https://github.com/acme/solid-demo"

[package.metadata.mires.npm.peer-dependencies]
"mock-solid" = ">=1.0.0"
EOF

cat >"$ws/solid-demo/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
#![deny(warnings)]

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::rc::Rc;

use mires::prelude::*;
use mires::{import_chunk, js_init, js_interface, js_once, HostHandle};

// -----------------------------------------------------------------------------
// External bindings to `mock-solid` (bare ESM imports + Wave 3 variadic call)
// -----------------------------------------------------------------------------
js_bindings! {
    module = "mock-solid";

    #[js(call = "createSignal")]
    fn create_signal_raw(initial: JsValue) -> JsValue;

    #[js(call = "batch")]
    fn solid_batch(f: JsFn<(), ()>);

    #[js(call = "getOwner")]
    fn get_owner() -> JsValue;

    #[js(get = "runWithOwner")]
    fn run_with_owner_fn() -> JsFn<(JsValue, JsFn<(), ()>), ()>;

    #[js(get = "onCleanup")]
    fn on_cleanup_fn() -> JsFn<(JsFn<(), ()>,), ()>;

    #[js(call = "template")]
    fn solid_template(html: &str) -> JsValue;

    #[js(call = "makeLazyToken")]
    fn make_lazy_token() -> JsValue;
}

js_bindings! {
    #[js(module = "mock-solid", call = "h", variadic)]
    fn h(tag: &str, props: JsValue, children: &[JsValue]) -> JsValue;
}

// -----------------------------------------------------------------------------
// Wave 1: Generic `#[js_opaque]`, `extends`, `#[js_export(default)]`, `SpawnScope`
// -----------------------------------------------------------------------------
#[js_opaque(ts = "Signal<T>")]
pub struct Signal<T>(HostHandle, PhantomData<T>);

impl<T> Clone for Signal<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Signal<T> {}

#[js_opaque(ts = "Node")]
#[derive(Clone, Copy)]
pub struct DomNode(HostHandle);

#[js_opaque(ts = "Element", extends = DomNode)]
#[derive(Clone, Copy)]
pub struct DomElement(HostHandle);

/// Default-exported greeting function (`#[js_export(default)]`).
#[js_export(default)]
pub fn default_greet(name: &str) -> String {
    format!("hello, {name}!")
}

/// Returns a typed generic opaque `Signal<i32>` (`Signal<number>` in `.d.mts`).
#[js_export(rename_all = "camelCase")]
pub fn create_number_signal(initial: i32) -> Signal<i32> {
    Signal::from_value_unchecked(create_signal_raw(JsValue::erase(initial)))
}

/// Exercises safe zero-cost `#[js_opaque(extends = DomNode)]` upcast (`Element -> Node`).
#[js_export(rename_all = "camelCase")]
pub fn upcast_element(el: DomElement) -> DomNode {
    let n: DomNode = el.into();
    n
}

struct DropGuard {
    drops: Rc<Cell<u32>>,
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        self.drops.set(self.drops.get() + 1);
    }
}

/// Verifies `SpawnScope` + `spawn_local_scoped` restores the reactive owner across `.await`.
#[js_export(rename_all = "camelCase")]
pub fn spawn_scoped_owner_check(gate: Promise, on_done: JsFn<(JsValue, JsValue), ()>) {
    let initial_owner = get_owner();
    let scope = SpawnScope {
        owner: initial_owner,
        run_with_owner: run_with_owner_fn(),
        on_cleanup: Some(on_cleanup_fn()),
        defer: false,
    };
    spawn_local_scoped(
        async move {
            let _ = gate.await;
            let resumed_owner = get_owner();
            on_done.call2(initial_owner, resumed_owner);
        },
        scope,
    );
}

/// Verifies disposing the `createRoot` owner cancels and drops a pending `spawn_local_scoped` future.
#[js_export(rename_all = "camelCase")]
pub fn spawn_scoped_cancel_check(never_resolves: Promise) -> JsFn<(), u32> {
    let drops = Rc::new(Cell::new(0u32));
    let drops_read = Rc::clone(&drops);
    let guard = DropGuard { drops };
    let scope = SpawnScope {
        owner: get_owner(),
        run_with_owner: run_with_owner_fn(),
        on_cleanup: Some(on_cleanup_fn()),
        defer: false,
    };
    spawn_local_scoped(
        async move {
            let _guard = guard;
            let _ = never_resolves.await;
        },
        scope,
    );
    JsFn::new(move || drops_read.get())
}

// -----------------------------------------------------------------------------
// Wave 2: `HostBox<T>`, unified closure bridge, GC class getters/setters,
//         `tag = "kind"` enum, compiler-driven `MarshalPool` intrinsics
// -----------------------------------------------------------------------------
struct TodoState {
    title: String,
    items: Vec<String>,
    drops: Rc<Cell<u32>>,
}

impl Drop for TodoState {
    fn drop(&mut self) {
        self.drops.set(self.drops.get() + 1);
    }
}

/// Stores `HostBox<TodoState>` inside `mock-solid`'s `createSignal` and exercises
/// `with_ref`, `with_mut`, `clone()` identity, `is_alive`, `take`, `drop_now`, and `Drop`.
#[js_export(rename_all = "camelCase")]
pub fn verify_host_box_lifecycle() -> Result<String, JsError> {
    let drops = Rc::new(Cell::new(0u32));
    let box1 = HostBox::new(TodoState {
        title: String::from("Groceries"),
        items: vec![String::from("milk")],
        drops: Rc::clone(&drops),
    });
    let box2 = box1.clone();

    let pair: JsArray<JsValue> = create_signal_raw(box1.as_value())
        .try_read()
        .map_err(|_| JsError::new("createSignal did not return array"))?;
    let sig_get: JsFn<(), JsValue> =
        JsFn::from_value(pair.get(0)).ok_or_else(|| JsError::new("signal getter missing"))?;
    let sig_set: JsFn<(JsValue,), ()> =
        JsFn::from_value(pair.get(1)).ok_or_else(|| JsError::new("signal setter missing"))?;

    let from_signal: HostBox<TodoState> = HostBox::from_value_unchecked(sig_get.call0());
    if !from_signal.as_value().strictly_equals(box2.as_value()) {
        return Err(JsError::new(
            "HostBox clone must share exact JS identity through signal",
        ));
    }

    let initial_title = from_signal.with_ref(|s| s.title.clone());
    box2.with_mut(|s| s.items.push(String::from("eggs")));
    let item_count = box1.with_ref(|s| s.items.len());
    if initial_title != "Groceries" || item_count != 2 || !box1.is_alive() || !box2.is_alive() {
        return Err(JsError::new("HostBox ref/mut/alive check failed"));
    }

    let taken = box1
        .take()
        .ok_or_else(|| JsError::new("HostBox::take returned None"))?;
    if box1.is_alive() || box2.is_alive() || box2.take().is_some() {
        return Err(JsError::new("HostBox should be dead after take()"));
    }
    if drops.get() != 0 {
        return Err(JsError::new("TodoState dropped before taken value dropped"));
    }
    let summary = format!("{}:{}", taken.title, taken.items.join("+"));
    drop(taken);
    if drops.get() != 1 {
        return Err(JsError::new(
            "TodoState Drop count must be 1 after dropping taken value",
        ));
    }

    let box3 = HostBox::new(TodoState {
        title: String::from("Chores"),
        items: vec![String::from("sweep")],
        drops: Rc::clone(&drops),
    });
    sig_set.call1(box3.as_value());
    let from_signal_2: HostBox<TodoState> = HostBox::from_value_unchecked(sig_get.call0());
    if !from_signal_2.is_alive() {
        return Err(JsError::new("second HostBox should be alive"));
    }
    from_signal_2.drop_now();
    if box3.is_alive() || from_signal_2.is_alive() || drops.get() != 2 {
        return Err(JsError::new(
            "HostBox::drop_now must deterministically run Drop once",
        ));
    }
    // Idempotent second drop_now must not increment drops.
    box3.drop_now();
    if drops.get() != 2 {
        return Err(JsError::new("second HostBox::drop_now must be a no-op"));
    }

    Ok(summary)
}

/// Exercises `JsFn::new_once` (runs once, drops captures, throws on second call).
#[js_export(rename_all = "camelCase")]
pub fn make_once_bridge() -> (JsFn<(i32,), i32>, JsFn<(), u32>) {
    let drops = Rc::new(Cell::new(0u32));
    let drops_read = Rc::clone(&drops);
    let guard = DropGuard { drops };
    let once_fn = JsFn::new_once(move |x: i32| {
        let _owned = guard;
        x * 10
    });
    (once_fn, JsFn::new(move || drops_read.get()))
}

/// Exercises `callback_once` (untyped `JsValue` one-shot callback).
#[js_export(rename_all = "camelCase")]
pub fn make_raw_callback_once() -> (JsValue, JsFn<(), u32>) {
    let drops = Rc::new(Cell::new(0u32));
    let drops_read = Rc::clone(&drops);
    let guard = DropGuard { drops };
    let raw_fn = callback_once(move |x: i32| {
        let _owned = guard;
        x + 100
    });
    (raw_fn, JsFn::new(move || drops_read.get()))
}

/// Exercises `DisposableCallback` (callable until `.dispose()`, throws after, deterministic Drop).
#[js_export(rename_all = "camelCase")]
pub fn make_disposable_bridge() -> (JsFn<(i32,), i32>, JsFn<(), ()>, JsFn<(), u32>) {
    let drops = Rc::new(Cell::new(0u32));
    let drops_read = Rc::clone(&drops);
    let guard = DropGuard { drops };
    let mut total = 0i32;
    let disp = DisposableCallback::new_mut(move |delta: i32| {
        let _keep = &guard;
        total += delta;
        total
    });
    let handle = disp.as_fn();
    let slot = Rc::new(RefCell::new(Some(disp)));
    let dispose_fn = JsFn::new_once(move || {
        if let Some(cb) = slot.borrow_mut().take() {
            cb.dispose();
        }
    });
    (handle, dispose_fn, JsFn::new(move || drops_read.get()))
}

/// Exercises `with_scoped_fn_mut` borrowing a non-`'static` local inside `batch(...)`.
#[js_export(rename_all = "camelCase")]
pub fn scoped_batch_sum(values: Vec<i32>) -> i32 {
    let mut sum = 0i32;
    let slice = values.as_slice();
    with_scoped_fn_mut(
        || {
            for &v in slice {
                sum += v;
            }
        },
        |f: JsFn<(), ()>| {
            solid_batch(f);
        },
    );
    sum
}

/// Stateful cart class exercising `#[js_export(getter)]` and `#[js_export(setter)]`.
#[js_export]
pub struct Cart {
    label: String,
    items: Vec<String>,
}

#[js_export(rename_all = "camelCase")]
impl Cart {
    pub fn new(label: String) -> Self {
        Self {
            label,
            items: Vec::new(),
        }
    }

    pub fn push_item(&mut self, item: String) {
        self.items.push(item);
    }

    #[js_export(getter)]
    pub fn item_count(&self) -> usize {
        self.items.len()
    }

    #[js_export(getter)]
    pub fn label(&self) -> String {
        self.label.clone()
    }

    #[js_export(setter)]
    pub fn set_label(&mut self, next: String) {
        self.label = next;
    }
}

/// Enum with unified custom discriminant tag (`tag = "kind"`) and camelCase fields.
#[js_export(tag = "kind", rename_all = "camelCase")]
pub enum UiAction {
    Reset,
    AddItem { item_title: String },
}

#[js_export(rename_all = "camelCase")]
pub fn echo_ui_action(action: UiAction) -> UiAction {
    match action {
        UiAction::Reset => UiAction::Reset,
        UiAction::AddItem { item_title } => UiAction::AddItem {
            item_title: format!("{item_title}!"),
        },
    }
}

/// Plain unannotated struct (NO `#[derive(ToJs, FromJs)]`) for compiler-driven `MarshalPool`.
#[derive(Debug, PartialEq, Eq)]
struct PlainMetrics {
    label: String,
    counts: Vec<i32>,
}

#[js_export(rename_all = "camelCase")]
pub fn verify_marshal_pool() -> Result<String, JsError> {
    let original = PlainMetrics {
        label: String::from("frame"),
        counts: vec![1, 2, 3],
    };
    let as_js = marshal_to_js(&original);
    let from_js: PlainMetrics = marshal_from_js(as_js)?;
    if from_js != original {
        return Err(JsError::new(
            "marshal_to_js / marshal_from_js round-trip mismatch",
        ));
    }
    let json = marshal_to_json(&original)?;
    let from_json: PlainMetrics = marshal_from_json(&json)?;
    if from_json != original {
        return Err(JsError::new(
            "marshal_to_json / marshal_from_json round-trip mismatch",
        ));
    }
    Ok(json)
}

// -----------------------------------------------------------------------------
// Wave 3: `#[js_interface]`, `#[js(variadic)]`, `js_init`, `js_once`, `import_chunk`
// -----------------------------------------------------------------------------
#[js_interface(rename_all = "camelCase")]
pub struct CounterProps {
    pub count: i32,
    pub label: Option<JsString>,
    #[js(rename = "data-id")]
    pub data_id: JsString,
    #[js(mutable)]
    pub step: i32,
}

/// Accepts `CounterProps` lazily without reading any properties eagerly across the boundary.
#[js_export(rename_all = "camelCase")]
pub fn inspect_counter_props_lazy(
    props: CounterProps,
) -> (
    JsFn<(), i32>,
    JsFn<(), JsString>,
    JsFn<(), bool>,
    JsFn<(i32,), ()>,
) {
    let read_count = JsFn::new(move || props.count());
    let read_data_id = JsFn::new(move || props.data_id());
    let has_label = JsFn::new(move || props.label().is_some());
    let write_step = JsFn::new(move |next: i32| props.set_step(next));
    (read_count, read_data_id, has_label, write_step)
}

/// Builds a `CounterProps` object from Rust with a real JS getter via `CounterProps::builder()`.
#[js_export(rename_all = "camelCase")]
pub fn build_counter_props_from_rust(base: i32) -> CounterProps {
    CounterProps::builder()
        .count_getter(move || base * 2)
        .data_id(JsString::new("rust"))
        .step(3)
        .build()
}

/// Exercises `#[js(module = "mock-solid", call = "h", variadic)]`.
#[js_export(rename_all = "camelCase")]
pub fn build_variadic_list(c1: JsValue, c2: JsValue, c3: JsValue) -> JsValue {
    h("ul", JsValue::null(), &[c1, c2, c3])
}

#[js_export(rename_all = "camelCase")]
pub fn build_variadic_empty() -> JsValue {
    h("br", JsValue::null(), &[])
}

/// Exercises `js_init`: hoists `template(...)` to module load so it executes ONCE total.
#[js_export(rename_all = "camelCase")]
pub fn get_card_template() -> JsValue {
    js_init(|| solid_template("<div class='card'></div>"))
}

/// Exercises `js_once`: initializes lazily on first call and caches the exact JS object identity.
#[js_export(rename_all = "camelCase")]
pub fn get_lazy_token() -> JsValue {
    js_once(|| make_lazy_token())
}

/// Code-split lazy island loaded dynamically via `import_chunk("lazy_panel")`.
#[js_export(chunk = "lazy_panel", role = "island")]
pub fn lazy_panel_answer() -> i32 {
    42
}

#[js_export]
pub fn load_panel() -> Promise {
    import_chunk("lazy_panel")
}

// -----------------------------------------------------------------------------
// Wave 4A/4B/4C: HostBox/JsObject/DisposableCallback boundaries, ExportSchema
//                (`default`/`skip`/`skip_serializing_if_none`/variant rename),
//                derived codec + custom manual fallback, generic #[js_interface]
//                + #[js_interface(extends = BaseWidgetProps)]
// -----------------------------------------------------------------------------
#[js_export]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomTimeout {
    pub ms: u32,
}

impl Default for CustomTimeout {
    fn default() -> Self {
        Self { ms: 5000 }
    }
}

#[js_export(rename_all = "camelCase")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterConfig {
    pub query: String,
    #[js(default)]
    pub max_results: u32,
    #[js(default)]
    pub custom_timeout: CustomTimeout,
    #[js(skip)]
    pub internal_epoch: u32,
    #[js(default, skip_serializing_if_none)]
    pub cursor: Option<String>,
}

#[js_export(rename_all = "camelCase")]
pub fn normalize_filter_config(mut cfg: FilterConfig) -> FilterConfig {
    cfg.internal_epoch = 777;
    cfg
}

#[js_export(tag = "type")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PanelEvent {
    #[js(rename = "ping-pong")]
    PingPong,
    #[js(rename = "resize-panel", rename_all = "camelCase")]
    ResizePanel {
        view_width: u32,
        #[js(default)]
        view_height: u32,
        #[js(skip)]
        secret_rev: u32,
    },
}

#[js_export(rename_all = "camelCase")]
pub fn echo_panel_event(ev: PanelEvent) -> PanelEvent {
    match ev {
        PanelEvent::PingPong => PanelEvent::PingPong,
        PanelEvent::ResizePanel {
            view_width,
            view_height,
            secret_rev: _,
        } => PanelEvent::ResizePanel {
            view_width: view_width + 1,
            view_height,
            secret_rev: 99,
        },
    }
}

/// Custom hand-written `ToJs`/`FromJs` type verifying Wave 4B automatic fallback alongside derived
/// types lowered directly through `MarshalPool`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomHex(pub u32);

impl ToJs for CustomHex {
    fn to_js(&self) -> JsValue {
        JsValue::erase(format!("hex:{}", self.0).as_str())
    }
}

impl FromJs for CustomHex {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        let s = String::from_js(value)?;
        let rest = s
            .strip_prefix("hex:")
            .ok_or_else(|| JsDecodeError::new("expected hex: prefix"))?;
        let n = rest
            .parse::<u32>()
            .map_err(|_| JsDecodeError::new("invalid hex integer"))?;
        Ok(Self(n))
    }
}

#[derive(ToJs, FromJs, Debug, Clone, PartialEq, Eq)]
#[js(rename_all = "camelCase")]
pub struct HybridEnvelope<T> {
    pub label: String,
    pub payload: T,
}

#[js_export(rename_all = "camelCase")]
pub fn verify_wave4_codec_convergence() -> Result<String, JsError> {
    // Pure derived type -> lowered directly through MarshalPool (`BodySemantic::JsCodec*`).
    let pure = HybridEnvelope {
        label: String::from("fast"),
        payload: 42_u32,
    };
    let pure_json = to_json_string(&pure)?;
    let pure_back: HybridEnvelope<u32> = from_json_str(&pure_json)?;
    if pure_back != pure {
        return Err(JsError::new("pure HybridEnvelope<u32> round-trip mismatch"));
    }

    // Hybrid derived type containing a custom manual ToJs/FromJs -> automatic Rust fallback!
    let custom = HybridEnvelope {
        label: String::from("custom"),
        payload: CustomHex(99),
    };
    let custom_json = to_json_string(&custom)?;
    if custom_json != r#"{"label":"custom","payload":"hex:99"}"# {
        return Err(JsError::new(format!(
            "unexpected custom codec json: {custom_json}"
        )));
    }
    let custom_back: HybridEnvelope<CustomHex> = from_json_str(&custom_json)?;
    if custom_back != custom {
        return Err(JsError::new(
            "hybrid HybridEnvelope<CustomHex> round-trip mismatch",
        ));
    }
    Ok(pure_json)
}

#[js_interface]
pub struct BaseWidgetProps {
    pub id: JsString,
}

#[js_interface(extends = BaseWidgetProps, rename_all = "camelCase")]
pub struct ListProps<T> {
    pub items: JsArray<T>,
    pub on_select: JsFn<(T,), ()>,
    pub selected: Option<T>,
}

#[js_export(rename_all = "camelCase")]
pub fn inspect_list_props(props: ListProps<JsString>) -> (String, usize, Option<String>) {
    let base: BaseWidgetProps = props.into();
    let id = base.id().to_rust_string();
    let items = props.items();
    let len = items.len();
    if len > 0 {
        props.on_select().call1(items.get(0));
    }
    let selected = props.selected().map(|s| s.to_rust_string());
    (id, len, selected)
}

#[js_export]
pub struct SharedState {
    pub tag: String,
    pub hits: u32,
}

#[js_export(rename_all = "camelCase")]
pub fn create_shared_state(tag: String) -> HostBox<SharedState> {
    HostBox::new(SharedState { tag, hits: 0 })
}

#[js_export(rename_all = "camelCase")]
pub fn bump_shared_state(state: HostBox<SharedState>) -> String {
    state.with_mut(|s| {
        s.hits += 1;
        format!("{}:{}", s.tag, s.hits)
    })
}

#[js_export(rename_all = "camelCase")]
pub fn merge_js_object(obj: JsObject, extra_key: &str, val: i32) -> JsObject {
    let _ = obj.set(extra_key, JsValue::erase(val));
    obj
}

#[js_export(rename_all = "camelCase")]
pub fn make_direct_disposable(factor: i32) -> DisposableCallback<(i32,), i32> {
    DisposableCallback::new_mut(move |x: i32| x * factor)
}
EOF

# ------------------------------------------------------------------------------
# 3. Compile `solid-demo` and `default-cls-demo` with `cargo-mires`
# ------------------------------------------------------------------------------
echo "==> 1. Building solid-demo (--release --runtime external --discover-chunks on --npm --message-format json)"
solid_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p solid-demo \
	--release \
	--runtime external \
	--discover-chunks on \
	--npm \
	--message-format json \
	--out-dir "$solid_out" \
	--target-dir "$tmp/mires-target" \
	--mires-root "$root")

echo "==> 2. Building default-cls-demo (default-exported ES6 class + relink-leaf rlib)"
default_cls_json=$("$cargo_mires" build \
	--manifest-path "$ws/Cargo.toml" \
	-p default-cls-demo \
	--release \
	--message-format json \
	--out-dir "$default_cls_out" \
	--target-dir "$tmp/mires-target" \
	--mires-root "$root")

# ------------------------------------------------------------------------------
# 4. Fast relink verification (`cargo mires link`)
# ------------------------------------------------------------------------------
echo "==> 3. Verifying cargo mires link (--help + live relink of compiled rlib)"
link_help=$("$cargo_mires" link --help)
echo "$link_help" | grep -q -- "--out"
"$cargo_mires" compile --help >/dev/null

relink_rlib=$(find "$tmp/mires-target" -name 'librelink_leaf-*.rlib' | head -n 1)
if [ -z "$relink_rlib" ]; then
	echo "dx-architecture-e2e.sh: missing compiled librelink_leaf-*.rlib under $tmp/mires-target" >&2
	exit 1
fi

relink_args=(--out "$relink_out_dir/relink_leaf.mjs" --rlib "$relink_rlib")
if echo "$link_help" | grep -q -- "--root"; then
	relink_args+=(--root fast_relink_add)
fi
if echo "$link_help" | grep -q -- "--format"; then
	relink_args+=(--format esm)
elif echo "$link_help" | grep -q -- "--modules"; then
	relink_args+=(--modules esm)
fi
if echo "$link_help" | grep -q -- "--mires-root"; then
	relink_args+=(--mires-root "$root")
fi

"$cargo_mires" link "${relink_args[@]}"

# ------------------------------------------------------------------------------
# 5. Live Node.js ESM verification of every Wave 1-3 feature
# ------------------------------------------------------------------------------
echo "==> 4. Executing compiled ES modules live in Node.js against mock-solid"
cat >"$tmp/verify.mjs" <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";

import {
  batch,
  createEffect,
  createRoot,
  createSignal,
  getOwner,
  templateStats,
} from "mock-solid";

const solidBuild = JSON.parse(process.env.SOLID_JSON);
const defaultClsBuild = JSON.parse(process.env.DEFAULT_CLS_JSON);
const relinkPath = process.env.RELINK_OUT;

// -- JSON build report & rich npm package.json checks -------------------------
assert.equal(solidBuild.schema, 1);
assert.equal(solidBuild.package, "solid-demo");
assert.deepEqual(
  solidBuild.external_imports,
  ["mock-solid"],
  "external_imports must report bare specifier mock-solid: " + JSON.stringify(solidBuild.external_imports)
);

const pkgJson = JSON.parse(fs.readFileSync(solidBuild.package_json, "utf8"));
assert.equal(pkgJson.name, "@acme/solid-demo");
assert.equal(pkgJson.version, "0.2.0");
assert.equal(pkgJson.sideEffects, false);
assert.deepEqual(pkgJson.keywords, ["mires", "solid-js"]);
assert.equal(pkgJson.repository, "https://github.com/acme/solid-demo");
assert.deepEqual(pkgJson.peerDependencies, { "mock-solid": ">=1.0.0" });
assert.deepEqual(pkgJson.exports["./lazy_panel"], {
  types: "./lazy_panel.d.mts",
  import: "./lazy_panel.mjs",
});

// Verify `.artifacts.json` lists `"./lazy_panel.mjs": "lazy_panel.mjs"` in `imports`.
const artifactValues = Object.values(solidBuild.manifest?.artifacts ?? {});
assert.ok(
  artifactValues.some((art) => art.imports && art.imports["./lazy_panel.mjs"] === "lazy_panel.mjs"),
  "expected .artifacts.json imports to map './lazy_panel.mjs' -> 'lazy_panel.mjs': " +
    JSON.stringify(solidBuild.manifest)
);

// -- Import `@acme/solid-demo` via package exports & check js_init / js_once --
assert.equal(templateStats.created, 0, "template() must not run before importing solid-demo");
assert.equal(templateStats.lazyTokens, 0);

const solidMod = await import("@acme/solid-demo");

// Wave 3: js_init ran template() ONCE at module load; js_once has NOT run yet!
assert.equal(
  templateStats.created,
  1,
  "js_init must run template(...) exactly ONCE at module load"
);
assert.equal(
  templateStats.lazyTokens,
  0,
  "js_once must NOT run at module load"
);

const tpl1 = solidMod.getCardTemplate();
const tpl2 = solidMod.getCardTemplate();
const tpl3 = solidMod.getCardTemplate();
assert.strictEqual(tpl1, tpl2, "js_init must return identical cached object");
assert.strictEqual(tpl2, tpl3, "js_init must return identical cached object");
assert.equal(tpl1.html, "<div class='card'></div>");
assert.equal(templateStats.created, 1, "js_init must not re-run on subsequent calls");

const tok1 = solidMod.getLazyToken();
assert.equal(templateStats.lazyTokens, 1, "js_once must execute on first call");
const tok2 = solidMod.getLazyToken();
const tok3 = solidMod.getLazyToken();
assert.strictEqual(tok1, tok2, "js_once must return identical cached value");
assert.strictEqual(tok2, tok3, "js_once must return identical cached value");
assert.equal(tok1.tokenId, 1);
assert.equal(templateStats.lazyTokens, 1, "js_once must execute once total");

// -- Wave 1: default export fn, generic Signal<T>, extends upcast, SpawnScope -
assert.equal(solidMod.default("mires"), "hello, mires!");

const [readNum, writeNum] = solidMod.createNumberSignal(10);
const effectLog = [];
createEffect(() => {
  effectLog.push(readNum());
});
assert.deepEqual(effectLog, [10]);
writeNum(20);
assert.deepEqual(effectLog, [10, 20]);
batch(() => {
  writeNum(30);
  writeNum(40);
});
assert.deepEqual(effectLog, [10, 20, 40]);

const fakeEl = { tag: "DIV", id: "hero" };
assert.strictEqual(
  solidMod.upcastElement(fakeEl),
  fakeEl,
  "#[js_opaque(extends = DomNode)] upcast must preserve exact JS identity"
);

// Wave 1: default-exported ES6 class in `default-cls-demo`
const defaultClsMod = await import(defaultClsBuild.program);
const DefaultCounter = defaultClsMod.default;
assert.equal(typeof DefaultCounter, "function");
const dc = new DefaultCounter(5);
assert.equal(dc.value, 5);
assert.equal(dc.increment(7), 12);
assert.equal(dc.value, 12);
dc.free();

// Wave 1: SpawnScope + spawn_local_scoped preserves owner across .await
let resolveGate;
const gate = new Promise((resolve) => {
  resolveGate = resolve;
});
let ownerPair = null;
createRoot(() => {
  solidMod.spawnScopedOwnerCheck(gate, (before, after) => {
    ownerPair = [before, after];
  });
});
assert.equal(getOwner(), null, "owner must be null outside createRoot");
resolveGate(1);
await new Promise((resolve) => setTimeout(resolve, 15));
assert.ok(ownerPair !== null, "spawn_local_scoped task must complete after gate resolves");
assert.ok(ownerPair[0] !== null, "initial reactive owner must be non-null");
assert.strictEqual(
  ownerPair[1],
  ownerPair[0],
  "spawn_local_scoped must restore the exact reactive owner across .await"
);

// Wave 1: SpawnScope + spawn_local_scoped cancels & drops pending future on root disposal
let disposeRoot;
let readCancelDrops;
const neverResolves = new Promise(() => {});
createRoot((dispose) => {
  disposeRoot = dispose;
  readCancelDrops = solidMod.spawnScopedCancelCheck(neverResolves);
});
assert.equal(readCancelDrops(), 0, "pending future must not be dropped before root disposal");
disposeRoot();
assert.equal(
  readCancelDrops(),
  1,
  "disposing createRoot must cancel and drop the pending async future"
);

// -- Wave 2: HostBox<T>, closure bridge, Cart getters/setters, tag="kind", MarshalPool --
assert.equal(solidMod.verifyHostBoxLifecycle(), "Groceries:milk+eggs");

const [onceFn, readOnceDrops] = solidMod.makeOnceBridge();
assert.equal(readOnceDrops(), 0);
assert.equal(onceFn(4), 40);
assert.equal(readOnceDrops(), 1, "JsFn::new_once must drop captures cleanly after single call");
assert.throws(() => onceFn(5), "JsFn::new_once must throw on second call");

const [rawOnceFn, readRawOnceDrops] = solidMod.makeRawCallbackOnce();
assert.equal(readRawOnceDrops(), 0);
assert.equal(rawOnceFn(7), 107);
assert.equal(readRawOnceDrops(), 1, "callback_once must drop captures cleanly after single call");
assert.throws(() => rawOnceFn(8), "callback_once must throw on second call");

const [dispFn, disposeDispFn, readDispDrops] = solidMod.makeDisposableBridge();
assert.equal(dispFn(3), 3);
assert.equal(dispFn(4), 7);
assert.equal(readDispDrops(), 0);
disposeDispFn();
assert.equal(
  readDispDrops(),
  1,
  "DisposableCallback::dispose must deterministically drop captured state"
);
assert.throws(() => dispFn(1), "DisposableCallback must throw when invoked after dispose");

assert.equal(solidMod.scopedBatchSum([3, 7, 11, 21]), 42);

// GC class getters/setters
const cart = new solidMod.Cart("standard");
assert.equal(cart.itemCount, 0);
assert.equal(cart.label, "standard");
cart.pushItem("apple");
cart.pushItem("bread");
assert.equal(cart.itemCount, 2);
cart.label = "vip";
assert.equal(cart.label, "vip");
cart.free();

// Unified custom tag = "kind" enum
assert.deepEqual(solidMod.echoUiAction({ kind: "Reset" }), { kind: "Reset" });
assert.deepEqual(solidMod.echoUiAction({ kind: "AddItem", itemTitle: "bread" }), {
  kind: "AddItem",
  itemTitle: "bread!",
});

// Compiler-driven MarshalPool intrinsics on plain unannotated struct
assert.deepEqual(JSON.parse(solidMod.verifyMarshalPool()), {
  label: "frame",
  counts: [1, 2, 3],
});

// -- Wave 3: #[js_interface], #[js(variadic)], import_chunk -------------------
const [sigCount, setSigCount] = createSignal(7);
let getterHits = 0;
const counterPropsObj = {
  get count() {
    getterHits += 1;
    return sigCount();
  },
  "data-id": "c1",
  step: 2,
};
const [readCount, readDataId, hasLabel, writeStep] =
  solidMod.inspectCounterPropsLazy(counterPropsObj);
assert.equal(getterHits, 0, "passing #[js_interface] must NOT eagerly invoke JS getters");
assert.equal(readCount(), 7);
assert.equal(getterHits, 1, "calling props.count() once must invoke JS getter exactly once");
setSigCount(19);
assert.equal(readCount(), 19, "subsequent props.count() reflects live reactive signal");
assert.equal(getterHits, 2);
assert.equal(readDataId(), "c1");
assert.equal(hasLabel(), false, "omitted optional field must read as None");
writeStep(5);
assert.equal(counterPropsObj.step, 5, "props.set_step(5) must mutate live JS object");

const [, , hasLabelPresent] = solidMod.inspectCounterPropsLazy({
  count: 1,
  label: "ok",
  "data-id": "c2",
  step: 1,
});
assert.equal(hasLabelPresent(), true);

const builtProps = solidMod.buildCounterPropsFromRust(21);
const countDesc = Object.getOwnPropertyDescriptor(builtProps, "count");
assert.ok(
  countDesc && typeof countDesc.get === "function",
  "CounterProps::builder().count_getter(...) must define a real JS getter descriptor"
);
assert.equal(builtProps.count, 42);
assert.equal(builtProps["data-id"], "rust");
assert.equal(builtProps.step, 3);

// Variadic spread call
const c1 = { tag: "li", text: "one" };
const c2 = { tag: "li", text: "two" };
const c3 = { tag: "li", text: "three" };
const ul = solidMod.buildVariadicList(c1, c2, c3);
assert.equal(ul.tag, "ul");
assert.equal(ul.props, null);
assert.equal(ul.children.length, 3);
assert.strictEqual(ul.children[0], c1);
assert.strictEqual(ul.children[1], c2);
assert.strictEqual(ul.children[2], c3);

const br = solidMod.buildVariadicEmpty();
assert.equal(br.tag, "br");
assert.deepEqual(br.children, []);

// Dynamic chunk loading via import_chunk("lazy_panel")
const lazyMod = await solidMod.load_panel();
assert.equal(lazyMod.lazy_panel_answer(), 42);

// Fast relink verification
const relinkMod = await import(relinkPath);
assert.equal(relinkMod.fast_relink_add(19, 23), 42);

// -- Inspect generated `.d.mts` surface ---------------------------------------
const solidDts = fs.readFileSync(solidBuild.dts, "utf8");
assert.ok(solidDts.includes("export default function default_greet("), solidDts);
assert.ok(solidDts.includes("Signal<number>"), "Signal<number> substitution missing:\n" + solidDts);
assert.ok(solidDts.includes("upcastElement(el: Element): Node;"), solidDts);
assert.ok(solidDts.includes("get itemCount(): number;"), solidDts);
assert.ok(solidDts.includes("get label(): string;"), solidDts);
assert.ok(solidDts.includes("set label(next: string);"), solidDts);
assert.ok(!solidDts.includes("set label(next: string): void"), "TS setters must not emit `: void`:\n" + solidDts);
assert.ok(solidDts.includes('kind: "AddItem"'), "custom tag `kind` missing:\n" + solidDts);
assert.ok(solidDts.includes("CounterProps"), "CounterProps interface missing:\n" + solidDts);

const defaultClsDts = fs.readFileSync(defaultClsBuild.dts, "utf8");
assert.ok(
  defaultClsDts.includes("export default class DefaultCounter extends __MiresDisposableBase"),
  defaultClsDts
);

// -- Wave 4A: HostBox-backed classes (no slab/cls_reg) + instanceof/handle guards --
const solidJs = fs.readFileSync(solidBuild.program, "utf8");
const defaultClsJs = fs.readFileSync(defaultClsBuild.program, "utf8");
assert.ok(!solidJs.includes("cls_reg"), "HostBox-backed Cart must not emit cls_reg");
assert.ok(!solidJs.includes("cls_unreg"), "HostBox-backed Cart must not emit cls_unreg");
assert.ok(!solidJs.includes("class_handle"), "HostBox-backed Cart must not pull class_handle slab");
assert.ok(!defaultClsJs.includes("cls_reg"), "HostBox-backed DefaultCounter must not emit cls_reg");
assert.ok(!defaultClsJs.includes("class_handle"), "HostBox-backed DefaultCounter must not pull class_handle slab");

const liveCart = new solidMod.Cart("guarded");
assert.throws(
  () => solidMod.Cart.prototype.pushItem.call({}, "bad"),
  { name: "TypeError", message: /Illegal invocation/ }
);
assert.throws(
  () => solidMod.Cart.prototype.free.call(null),
  { name: "TypeError", message: /Illegal invocation/ }
);
const labelGetter = Object.getOwnPropertyDescriptor(solidMod.Cart.prototype, "label").get;
assert.throws(
  () => labelGetter.call({}),
  { name: "TypeError", message: /Illegal invocation/ }
);
const otherCls = new DefaultCounter(1);
assert.throws(
  () => solidMod.Cart.prototype.pushItem.call(otherCls, "cross-class"),
  { name: "TypeError", message: /Illegal invocation/ }
);
otherCls.free();
liveCart.free();

// -- Wave 4B: ExportSchema (default, skip, skip_serializing_if_none, variant rename) & codec --
const normDefault = solidMod.normalizeFilterConfig({ query: "rust" });
assert.deepEqual(normDefault, {
  query: "rust",
  maxResults: 0,
  customTimeout: { ms: 5000 },
});
assert.equal(
  Object.prototype.hasOwnProperty.call(normDefault, "cursor"),
  false,
  "#[js(skip_serializing_if_none)] must omit cursor when None"
);
assert.equal(
  Object.prototype.hasOwnProperty.call(normDefault, "internalEpoch"),
  false,
  "#[js(skip)] must omit internalEpoch on output"
);

const normFull = solidMod.normalizeFilterConfig({
  query: "mires",
  maxResults: 25,
  customTimeout: { ms: 1200 },
  cursor: "abc",
});
assert.deepEqual(normFull, {
  query: "mires",
  maxResults: 25,
  customTimeout: { ms: 1200 },
  cursor: "abc",
});

assert.deepEqual(solidMod.echoPanelEvent({ type: "ping-pong" }), { type: "ping-pong" });
const resized = solidMod.echoPanelEvent({ type: "resize-panel", viewWidth: 800 });
assert.deepEqual(resized, {
  type: "resize-panel",
  viewWidth: 801,
  viewHeight: 0,
});
assert.equal(Object.prototype.hasOwnProperty.call(resized, "secretRev"), false);

assert.deepEqual(JSON.parse(solidMod.verifyWave4CodecConvergence()), {
  label: "fast",
  payload: 42,
});

// -- Wave 4C: Generic #[js_interface] + extends + direct HostBox/JsObject/DisposableCallback --
const picked = [];
const listOut = solidMod.inspectListProps({
  id: "w-1",
  items: ["alpha", "beta"],
  onSelect: (item) => picked.push(item),
  selected: "beta",
});
assert.deepEqual(listOut, ["w-1", 2, "beta"]);
assert.deepEqual(picked, ["alpha"]);

const shared = solidMod.createSharedState("counter");
assert.equal(solidMod.bumpSharedState(shared), "counter:1");
assert.equal(solidMod.bumpSharedState(shared), "counter:2");
assert.throws(
  () => solidMod.bumpSharedState({}),
  { name: "TypeError", message: /invalid mires HostBox handle/ }
);

const mergedObj = solidMod.mergeJsObject({ a: 1 }, "b", 2);
assert.deepEqual(mergedObj, { a: 1, b: 2 });

const directDisp = solidMod.makeDirectDisposable(3);
assert.equal(directDisp(4), 12);
assert.equal(directDisp(7), 21);
directDisp.dispose();
assert.throws(() => directDisp(1), "disposed DisposableCallback must throw");

// Verify Wave 4 `.d.mts` surface
assert.ok(!solidDts.includes("internalEpoch"), "skipped field must not appear in .d.mts:\n" + solidDts);
assert.ok(solidDts.includes("maxResults?: number"), "default field must be optional in .d.mts:\n" + solidDts);
assert.ok(solidDts.includes('type: "resize-panel"'), "variant rename missing in .d.mts:\n" + solidDts);
assert.ok(solidDts.includes("export type BaseWidgetProps ="), "extends base interface missing in .d.mts:\n" + solidDts);
assert.ok(solidDts.includes("export type ListProps<T> ="), "generic ListProps<T> missing in .d.mts:\n" + solidDts);
assert.ok(solidDts.includes("ListProps<string>"), "ListProps<string> instantiation missing in .d.mts:\n" + solidDts);
assert.ok(solidDts.includes("export type HostBox<T> ="), "HostBox<T> brand alias missing in .d.mts:\n" + solidDts);
assert.ok(solidDts.includes("Record<string, unknown>"), "JsObject Record<string, unknown> missing in .d.mts:\n" + solidDts);
assert.ok(solidDts.includes("dispose(): void"), "DisposableCallback .dispose() missing in .d.mts:\n" + solidDts);

console.log("DX_ARCHITECTURE_E2E_NODE_OK");
EOF

SOLID_JSON="$solid_json" \
DEFAULT_CLS_JSON="$default_cls_json" \
RELINK_OUT="$relink_out_dir/relink_leaf.mjs" \
	node "$tmp/verify.mjs"

# ------------------------------------------------------------------------------
# 6. Strict TypeScript (`tsc --noEmit --strict --module nodenext`) verification
# ------------------------------------------------------------------------------
if [ -n "$tsc_bin" ]; then
	echo "==> 5. Strict TypeScript nodenext verification ($tsc_bin)"
	cat >"$tmp/check.mts" <<'EOF'
import type { Element, Node, Signal } from "mock-solid";
import defaultGreet, {
  Cart,
  buildCounterPropsFromRust,
  bumpSharedState,
  createNumberSignal,
  createSharedState,
  echoPanelEvent,
  echoUiAction,
  inspectCounterPropsLazy,
  inspectListProps,
  load_panel,
  makeDirectDisposable,
  mergeJsObject,
  normalizeFilterConfig,
  upcastElement,
} from "@acme/solid-demo";
import type {
  BaseWidgetProps,
  CounterProps,
  FilterConfig,
  HostBox,
  ListProps,
  PanelEvent,
  SharedState,
  UiAction,
} from "@acme/solid-demo";
import { lazy_panel_answer } from "@acme/solid-demo/lazy_panel";
import DefaultCounter from "./default-cls-out/default_cls_demo.mjs";

const greeting: string = defaultGreet("typescript");

const numSig: Signal<number> = createNumberSignal(10);
const [readNum, writeNum] = numSig;
const currentNum: number = readNum();
writeNum(currentNum + 1);

declare const el: Element;
const node: Node = upcastElement(el);

const cart = new Cart("std");
cart.pushItem("milk");
const itemCount: number = cart.itemCount;
const currentLabel: string = cart.label;
cart.label = "vip";
cart.free();

const resetAction: UiAction = { kind: "Reset" };
const addAction: UiAction = { kind: "AddItem", itemTitle: "bread" };
const echoedAction: UiAction = echoUiAction(addAction);

const propsInput: CounterProps = { count: 1, "data-id": "c1", step: 2 };
const propsWithLabel: CounterProps = { count: 2, label: "hi", "data-id": "c2", step: 3 };
const lazyFns = inspectCounterPropsLazy(propsInput);
const builtProps: CounterProps = buildCounterPropsFromRust(10);
const builtCount: number = builtProps.count;
const builtDataId: string = builtProps["data-id"];
const builtLabel: string | undefined = builtProps.label;
builtProps.step = 9;

const panelPromise: Promise<unknown> = load_panel();
const panelAnswer: number = lazy_panel_answer();

const dc = new DefaultCounter(5);
const dcVal: number = dc.value;
const dcNext: number = dc.increment(3);
dc.free();

// Wave 4B: ExportSchema optional defaults, skipped fields omitted, variant renames
const minFilter: FilterConfig = { query: "rust" };
const normFilter: FilterConfig = normalizeFilterConfig(minFilter);
const pingEv: PanelEvent = { type: "ping-pong" };
const resizeEv: PanelEvent = echoPanelEvent({ type: "resize-panel", viewWidth: 640 });

// Wave 4C: Generic #[js_interface] + extends + HostBox/JsObject/DisposableCallback
const listProps: ListProps<string> = {
  id: "list-1",
  items: ["a", "b"],
  onSelect: (_v: string) => {},
};
const asBase: BaseWidgetProps = listProps;
const listRes: [string, number, string | undefined] = inspectListProps(listProps);
const stateBox: HostBox<SharedState> = createSharedState("s");
const stateMsg: string = bumpSharedState(stateBox);
const merged: Record<string, unknown> = mergeJsObject({ x: 1 }, "y", 2);
const dispCb: ((arg0: number) => number) & { dispose(): void } = makeDirectDisposable(2);
const dispVal: number = dispCb(5);
dispCb.dispose();

export {
  greeting,
  node,
  itemCount,
  currentLabel,
  resetAction,
  echoedAction,
  propsWithLabel,
  lazyFns,
  builtCount,
  builtDataId,
  builtLabel,
  panelPromise,
  panelAnswer,
  dcVal,
  dcNext,
  normFilter,
  pingEv,
  resizeEv,
  asBase,
  listRes,
  stateMsg,
  merged,
  dispVal,
};
EOF
	"$tsc_bin" --noEmit --strict --lib es2022 --module nodenext --moduleResolution nodenext "$tmp/check.mts"
	echo "DX_ARCHITECTURE_E2E_TSC_OK"
else
	echo "warning: tsc not found; skipped TypeScript check" >&2
fi

# ------------------------------------------------------------------------------
# 7. Zero-dependency `vite-plugin-mires` unit suite
# ------------------------------------------------------------------------------
if [ -f "$root/packages/vite-plugin-mires/test.mjs" ]; then
	echo "==> 6. Running packages/vite-plugin-mires unit tests"
	node --test "$root/packages/vite-plugin-mires/test.mjs"
fi

echo "=== DX ARCHITECTURE WAVES 1-4 E2E PASSED ==="
