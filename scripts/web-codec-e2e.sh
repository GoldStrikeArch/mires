#!/usr/bin/env bash
# End-to-end verification of `mires-web` and zero-serde `#[derive(ToJs, FromJs)]` + `spawn_local_catch`:
#   - Compiles a `#![forbid(unsafe_code)]` `#![no_std]` + `alloc` crate with `cargo-mires` (--panic abort)
#   - Executes the compiled ES module in real Node.js against mocked browser Web APIs
#   - Exercises ToJs/FromJs derives (named, camelCase, rename, default, skip, skip_serializing_if_none,
#     generics, newtype, tuple, unit, external enums, internally tagged enums, Result/BTreeMap/u64/i64),
#     JsObject, JSON helpers, spawn_local, spawn_local_catch, DOM, Events + removable EventListener,
#     Canvas 2D, Storage JSON, History typed state, Fetch (post_json/bytes/error_for_status), and Timers (sleep).

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"

if [ ! -x "$cargo_mires" ]; then
	echo "web-codec-e2e.sh: missing $cargo_mires (run 'bash scripts/build.sh --locked' from the repository root)" >&2
	exit 1
fi

tmp=$(mktemp -d)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

crate_dir="$tmp/web-app"
mkdir -p "$crate_dir/src"

cat >"$crate_dir/Cargo.toml" <<EOF
[package]
name = "web-app"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
mires = { path = "$root/mires" }
mires-web = { path = "$root/ecosystem/mires-web" }
EOF

cat >"$crate_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
#![deny(warnings)]

use std::collections::BTreeMap;
use std::rc::Rc;
use std::cell::RefCell;

use mires::prelude::*;
use mires_web::prelude::*;

#[derive(ToJs, FromJs, Debug, Clone, PartialEq, Eq)]
#[js(rename_all = "camelCase")]
pub struct OrderRequest<T> {
    pub item_name: String,
    #[js(rename = "qty")]
    pub quantity: u32,
    #[js(default, skip_serializing_if_none)]
    pub coupon_code: Option<String>,
    #[js(default)]
    pub priority: i32,
    #[js(skip)]
    pub local_only: usize,
    pub order_id: u64,
    pub tags: Vec<String>,
    pub scores: BTreeMap<String, i32>,
    pub pair: (i32, String),
    pub meta: T,
}

#[derive(ToJs, FromJs, Debug, Clone, PartialEq, Eq)]
pub struct UserId(pub u64);

#[derive(ToJs, FromJs, Debug, Clone, PartialEq, Eq)]
pub struct Coords(pub i32, pub i32);

#[derive(ToJs, FromJs, Debug, Clone, PartialEq, Eq)]
pub struct UnitTag;

#[derive(ToJs, FromJs, Debug, Clone, PartialEq, Eq)]
#[js(rename_all = "camelCase")]
pub enum Action {
    Reset,
    SetCount(i32),
    Move(i32, i32),
    #[js(rename_all = "camelCase")]
    Submit {
        user_name: String,
    },
}

#[derive(ToJs, FromJs, Debug, Clone, PartialEq, Eq)]
#[js(tag = "type", rename_all = "kebab-case")]
pub enum UiEvent {
    PingPong,
    #[js(rename_all = "camelCase")]
    ResizeView {
        view_width: u32,
        view_height: u32,
    },
}

#[derive(ToJs, FromJs, Debug, Clone, PartialEq, Eq)]
pub struct RpcResponse {
    pub accepted: bool,
    pub summary: String,
}

#[js_export]
pub fn run_codec_suite() -> Result<String, JsError> {
    let mut scores = BTreeMap::new();
    scores.insert("a".to_string(), 10);
    scores.insert("b".to_string(), 25);

    let req = OrderRequest {
        item_name: "Keyboard".to_string(),
        quantity: 2,
        coupon_code: None,
        priority: 3,
        local_only: 999,
        order_id: 9_007_199_254_740_991,
        tags: vec!["fast".to_string(), "rust".to_string()],
        scores,
        pair: (7, "ok".to_string()),
        meta: UserId(42),
    };

    // skip_serializing_if_none must omit `couponCode`, skip must omit `localOnly`
    let encoded_val = req.to_js();
    let encoded_obj = JsObject::from_js(encoded_val)?;
    if encoded_obj.has_own("couponCode") {
        return Err(JsError::new("couponCode should have been omitted when None"));
    }
    if encoded_obj.has_own("localOnly") {
        return Err(JsError::new("localOnly should have been skipped"));
    }

    let json = to_json_string(&req)?;
    let decoded: OrderRequest<UserId> = from_json_str(&json)?;
    if decoded.local_only != 0
        || decoded.item_name != req.item_name
        || decoded.quantity != 2
        || decoded.order_id != 9_007_199_254_740_991
        || decoded.meta != UserId(42)
        || decoded.pair != (7, "ok".to_string())
        || decoded.scores.get("b") != Some(&25)
    {
        return Err(JsError::new("OrderRequest round-trip mismatch"));
    }

    // Missing `priority` defaults to 0 via `#[js(default)]`
    let minimal = r#"{"itemName":"Mouse","qty":1,"orderId":5,"tags":[],"scores":{},"pair":[1,"x"],"meta":9}"#;
    let decoded_min: OrderRequest<UserId> = from_json_str(minimal)?;
    if decoded_min.priority != 0 || decoded_min.coupon_code.is_some() {
        return Err(JsError::new("default field decoding failed"));
    }

    // Tuple & unit structs
    let c: Coords = from_json_str(&to_json_string(&Coords(-3, 9))?)?;
    if c != Coords(-3, 9) {
        return Err(JsError::new("Coords round-trip failed"));
    }
    let _: UnitTag = from_json_str(&to_json_string(&UnitTag)?)?;

    // Externally-tagged enum (serde_json wire format)
    let actions = vec![
        Action::Reset,
        Action::SetCount(12),
        Action::Move(4, -8),
        Action::Submit {
            user_name: "ada".to_string(),
        },
    ];
    let actions_json = to_json_string(&actions)?;
    let actions_back: Vec<Action> = from_json_str(&actions_json)?;
    if actions_back != actions {
        return Err(JsError::new("Action enum round-trip failed"));
    }

    // Internally-tagged enum
    let events = vec![
        UiEvent::PingPong,
        UiEvent::ResizeView {
            view_width: 1280,
            view_height: 720,
        },
    ];
    let ev_json = to_json_string(&events)?;
    let ev_back: Vec<UiEvent> = from_json_str(&ev_json)?;
    if ev_back != events {
        return Err(JsError::new("UiEvent tagged enum round-trip failed"));
    }

    // Result<T, E> serde-compatible wire shape
    let ok_res: Result<u32, String> = from_json_str(r#"{"Ok":77}"#)?;
    let err_res: Result<u32, String> = from_json_str(r#"{"Err":"nope"}"#)?;
    if ok_res != Ok(77) || err_res != Err("nope".to_string()) {
        return Err(JsError::new("Result decode mismatch"));
    }

    // Error path formatting without core::fmt
    let bad = from_json_str::<Vec<u32>>(r#"[1, "bad"]"#).unwrap_err();
    if bad.message() != "[1]: expected number for u32" {
        return Err(JsError::new(bad.message()));
    }

    Ok("CODEC_OK".to_string())
}

#[js_export]
pub fn run_web_sync_suite() -> Result<String, JsError> {
    // DOM + Events + removable EventListener
    let doc = document();
    let btn = doc.create_element("button");
    btn.set_id("submit-btn");
    btn.set_text_content("Go");
    btn.set_attribute("data-role", "primary");
    btn.class_list().add("active");
    let _ = btn.class_list().toggle_force("busy", true);
    btn.style().set_property("color", "red");

    let clicks = Rc::new(RefCell::new(0_i32));
    let clicks_cb = Rc::clone(&clicks);
    let listener = btn.on("click", move |ev| {
        ev.prevent_default();
        if ev.key() == "Enter" || ev.button() == 0 {
            *clicks_cb.borrow_mut() += 1;
        }
    });
    btn.click();
    btn.click();
    listener.remove();
    btn.click();
    if *clicks.borrow() != 2 {
        return Err(JsError::new("EventListener add/remove count mismatch"));
    }
    if btn.text_content() != "Go"
        || btn.get_attribute("data-role").as_deref() != Some("primary")
        || !btn.class_list().contains("active")
        || !btn.class_list().contains("busy")
    {
        return Err(JsError::new("DOM property/classList check failed"));
    }

    // Canvas 2D
    let canvas = doc.create_element("canvas").as_canvas();
    canvas.set_width(320);
    canvas.set_height(240);
    let ctx = canvas
        .context_2d()
        .ok_or_else(|| JsError::new("missing 2d context"))?;
    ctx.set_fill_style("#0f0");
    ctx.fill_rect(1.0, 2.0, 10.0, 20.0);
    ctx.begin_path();
    ctx.move_to(0.0, 0.0);
    ctx.line_to(10.0, 10.0);
    ctx.stroke();
    let img = ctx.create_image_data(16, 8);
    if img.width() != 16 || img.height() != 8 || canvas.width() != 320 {
        return Err(JsError::new("Canvas 2D check failed"));
    }

    // Storage typed JSON
    let storage = local_storage().ok_or_else(|| JsError::new("missing localStorage"))?;
    let saved = UiEvent::ResizeView {
        view_width: 640,
        view_height: 480,
    };
    storage.set_json("last_event", &saved)?;
    let loaded: Option<UiEvent> = storage.get_json("last_event")?;
    if loaded != Some(saved) {
        return Err(JsError::new("localStorage get_json/set_json mismatch"));
    }

    // History typed state
    let hist = history();
    hist.push_state_typed(&UserId(101), "/orders/101")?;
    let state: Option<UserId> = hist.state_as()?;
    if state != Some(UserId(101)) {
        return Err(JsError::new("history push_state_typed/state_as mismatch"));
    }

    // Timers handle cancel
    let iv = set_interval(1000, || {});
    iv.cancel();
    let now = performance_now();
    if now < 0.0 {
        return Err(JsError::new("performance_now negative"));
    }

    Ok("WEB_SYNC_OK".to_string())
}

#[js_export]
pub async fn run_web_async_suite() -> Result<String, JsError> {
    // Async timer
    sleep(5).await;

    // Fetch post_json (zero-serde!)
    let payload = UiEvent::ResizeView {
        view_width: 800,
        view_height: 600,
    };
    let resp: RpcResponse = post_json("/api/resize", &payload).await?;
    if !resp.accepted || resp.summary != "800x600" {
        return Err(JsError::new("post_json response mismatch"));
    }

    // Fetch raw bytes
    let bin_resp = fetch("/api/bytes").await?.error_for_status().await?;
    let bytes = bin_resp.bytes().await?;
    if bytes != [1_u8, 2, 3, 4] {
        return Err(JsError::new("Response::bytes mismatch"));
    }

    // Fetch error_for_status on 422
    let err_resp = fetch("/api/fail").await?.error_for_status().await;
    match err_resp {
        Ok(_) => return Err(JsError::new("expected HTTP 422 error")),
        Err(e) => {
            if e.message() != "HTTP 422: invalid" {
                return Err(JsError::new(e.message()));
            }
        }
    }

    // spawn_local_catch captures async Err cleanly
    let caught = Rc::new(RefCell::new(String::new()));
    let caught_cb = Rc::clone(&caught);
    spawn_local_catch(
        async {
            sleep(5).await;
            let _ = fetch("/api/fail").await?.error_for_status().await?;
            Ok::<(), JsError>(())
        },
        move |err| {
            *caught_cb.borrow_mut() = err.message().to_string();
        },
    );
    sleep(25).await;
    if caught.borrow().as_str() != "HTTP 422: invalid" {
        return Err(JsError::new("spawn_local_catch did not receive HTTP 422 error"));
    }

    Ok("WEB_ASYNC_OK".to_string())
}
EOF

echo "==> 1. Compiling web-app with cargo-mires (--profile release-speed, default panic=abort)"
out_dir="$tmp/out"
"$cargo_mires" build \
	--manifest-path "$crate_dir/Cargo.toml" \
	--profile release-speed \
	--runtime inline \
	--out-dir "$out_dir" \
	--mires-root "$root"

js_file="$out_dir/web_app.mjs"
ls -lh "$js_file"

echo "==> 2. Running compiled ES module in Node.js against mocked browser Web APIs"
cat >"$tmp/run.mjs" <<'EOF'
// Minimal faithful mocks for browser globals (Document, Element, Canvas 2D, Storage, History, Fetch).
const storageMap = new Map();
globalThis.localStorage = {
  get length() { return storageMap.size; },
  key(i) { return Array.from(storageMap.keys())[i] ?? null; },
  getItem(k) { return storageMap.has(k) ? storageMap.get(k) : null; },
  setItem(k, v) { storageMap.set(String(k), String(v)); },
  removeItem(k) { storageMap.delete(k); },
  clear() { storageMap.clear(); },
};

const historyEntries = [];
globalThis.history = {
  state: null,
  get length() { return historyEntries.length; },
  pushState(state, _unused, url) {
    this.state = state;
    historyEntries.push({ state, url });
  },
  replaceState(state, _unused, url) {
    this.state = state;
    historyEntries[Math.max(0, historyEntries.length - 1)] = { state, url };
  },
  back() {},
  forward() {},
  go() {},
};

const drawLog = [];
function makeElement(tag) {
  const attrs = new Map();
  const classes = new Set();
  const styles = new Map();
  const listeners = new Map();
  const el = {
    tagName: tag.toUpperCase(),
    id: "",
    textContent: "",
    width: 0,
    height: 0,
    getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
    setAttribute(k, v) { attrs.set(k, String(v)); },
    removeAttribute(k) { attrs.delete(k); },
    hasAttribute(k) { return attrs.has(k); },
    classList: {
      add(t) { classes.add(t); },
      remove(t) { classes.delete(t); },
      contains(t) { return classes.has(t); },
      toggle(t, force) {
        const next = force === undefined ? !classes.has(t) : Boolean(force);
        if (next) classes.add(t); else classes.delete(t);
        return next;
      },
      get length() { return classes.size; },
    },
    style: {
      setProperty(k, v) { styles.set(k, String(v)); },
      getPropertyValue(k) { return styles.get(k) ?? ""; },
      removeProperty(k) { const prev = styles.get(k) ?? ""; styles.delete(k); return prev; },
    },
    addEventListener(type, cb) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(cb);
    },
    removeEventListener(type, cb) {
      listeners.get(type)?.delete(cb);
    },
    click() {
      const ev = {
        type: "click",
        button: 0,
        key: "",
        defaultPrevented: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() {},
      };
      for (const cb of [...(listeners.get("click") ?? [])]) cb(ev);
    },
    getContext(kind) {
      if (kind !== "2d") return null;
      return {
        fillStyle: "",
        fillRect(x, y, w, h) { drawLog.push(["fillRect", this.fillStyle, x, y, w, h]); },
        beginPath() { drawLog.push(["beginPath"]); },
        moveTo(x, y) { drawLog.push(["moveTo", x, y]); },
        lineTo(x, y) { drawLog.push(["lineTo", x, y]); },
        stroke() { drawLog.push(["stroke"]); },
        createImageData(w, h) { return { width: w, height: h }; },
      };
    },
  };
  return el;
}

globalThis.document = {
  createElement(tag) { return makeElement(tag); },
  createTextNode(data) { return { nodeType: 3, data }; },
};
globalThis.window = globalThis;

globalThis.fetch = async (url, init) => {
  if (url === "/api/resize") {
    if (init?.method !== "POST") throw new Error("expected POST");
    const body = JSON.parse(init.body);
    if (body.type !== "resize-view") throw new Error("expected tagged enum");
    return {
      ok: true,
      status: 200,
      async json() {
        return { accepted: true, summary: `${body.viewWidth}x${body.viewHeight}` };
      },
    };
  }
  if (url === "/api/bytes") {
    return {
      ok: true,
      status: 200,
      async arrayBuffer() { return new Uint8Array([1, 2, 3, 4]).buffer; },
    };
  }
  if (url === "/api/fail") {
    return {
      ok: false,
      status: 422,
      async text() { return "invalid"; },
    };
  }
  throw new Error("unexpected URL: " + url);
};

const mod = await import(process.argv[2]);
const r1 = mod.runCodecSuite();
if (r1 !== "CODEC_OK") throw new Error("codec suite failed: " + r1);
const r2 = mod.runWebSyncSuite();
if (r2 !== "WEB_SYNC_OK") throw new Error("web sync suite failed: " + r2);
if (drawLog.length !== 5 || drawLog[0][0] !== "fillRect") {
  throw new Error("unexpected canvas drawLog: " + JSON.stringify(drawLog));
}
if (historyEntries.length !== 1 || historyEntries[0].url !== "/orders/101") {
  throw new Error("unexpected historyEntries: " + JSON.stringify(historyEntries));
}
const r3 = await mod.runWebAsyncSuite();
if (r3 !== "WEB_ASYNC_OK") throw new Error("web async suite failed: " + r3);

console.log("WEB_CODEC_E2E_NODE_OK");
EOF

node "$tmp/run.mjs" "$js_file"
echo "=== WEB + CODEC E2E PASSED ==="
