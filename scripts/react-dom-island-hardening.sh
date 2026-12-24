#!/usr/bin/env bash
# Production hardening E2E suite for `mires-react` Direct-DOM islands on real React 19 + happy-dom.
#
# Compiles a self-contained Rust crate (`#![forbid(unsafe_code)]`) with `cargo-mires --release`
# (and verifies `--features browser-dom-only` builds cleanly), bundles it against real React 19
# (in development mode so `<StrictMode>` actually double-invokes mount/unmount/remount effects!)
# using zero-network local `oracle/react-memo/node_modules`, and asserts:
#   1. React `<StrictMode>` double mount -> unmount -> remount (stateless root, stateful root,
#      nested stateful child): zero duplicate DOM nodes, zero blank text/class slots, zero duplicate
#      event listeners, live prop & state updates after remount, clean unmount.
#   2. `hydrateRoot` takeover on pre-populated SSR HTML (generated via `mires_react::ssr::render_to_string`
#      exercising the cold VDOM fallback): zero duplicate nodes, exact DOM, live interactivity.
#   3. Nested stateful child `use_state` updates (`<FormHost>` -> `<FormSection>` -> `<EditableField>`):
#      typing into `<input>` updates child DOM with 0 parent re-renders, and subsequent parent prop
#      updates preserve edited child state.
#   4. SVG dynamic attributes & `viewBox` (both `<svg>` root and nested `<svg>`): exact SVG
#      `namespaceURI`, camelCase `viewBox`, kebab-case `stroke-width`, SVG `class` attribute, and
#      live prop patching.
#   5. Dynamic event handler rebinding: changing props captured by `on_click` updates the handler
#      in-place with 0 duplicate listeners.
#   6. Multi-setter event batching: 2 `StateSetter::update` calls in 1 click coalesce into 1 patch
#      flush (probed derived computation runs once, not twice).
#   7. `RsxChild::If` branch swapping & cleanup: mounts before static trailing sibling with zero
#      HTML comment anchors, cleans up listeners on branch swap, and tracks state across swaps.
#   8. Polluted `Object.prototype` safety across all Direct-DOM runtime structures.

set -euo pipefail
unset CARGO_INCREMENTAL

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"
react_nm="$root/oracle/react-memo/node_modules"

if [ ! -x "$cargo_mires" ]; then
	echo "react-dom-island-hardening.sh: missing $cargo_mires (run bash scripts/build.sh --locked)" >&2
	exit 1
fi

if [ ! -d "$react_nm/react" ] || [ ! -d "$react_nm/happy-dom" ] || [ ! -d "$react_nm/esbuild" ]; then
	echo "react-dom-island-hardening.sh: missing local React 19 / happy-dom / esbuild in $react_nm" >&2
	exit 1
fi

tmp=$(cd -- "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$tmp"' EXIT

crate_dir="$tmp/hardening-crate"
out_dir="$tmp/out"
out_browser_dir="$tmp/out-browser"
target_dir="$tmp/target"
mkdir -p "$crate_dir/src" "$out_dir" "$out_browser_dir"

cat >"$crate_dir/Cargo.toml" <<EOF
[workspace]

[package]
name = "dom-island-hardening"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react", features = ["ssr"] }
mires-web = { path = "$root/ecosystem/mires-web" }
EOF
cp "$root/Cargo.lock" "$crate_dir/Cargo.lock"

cat >"$crate_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use mires::js_bindings;
use mires::prelude::*;
use mires_react::prelude::*;

js_bindings! {
    #[js(call = "__hardeningProbe", global)]
    fn hardening_probe(name: &str);
}

fn probe_u32(name: &str, v: u32) -> u32 {
    hardening_probe(name);
    v
}

fn probe_str(name: &str, v: String) -> String {
    hardening_probe(name);
    v
}

// 1a. Stateless root island for StrictMode double mount/unmount/remount.
#[component(export, island)]
pub fn StrictStateless(label: String, active: bool) -> Element {
    let cls = if active { "pill on" } else { "pill off" };
    rsx! {
        <section class={cls}>
            <h1 class="title">{label}</h1>
            <span class="badge">{if active { "yes" } else { "no" }}</span>
        </section>
    }
}

// 1b. Stateful root island for StrictMode listener dedup & DOM slot reset.
#[component(export, island)]
pub fn StrictStateful(prefix: String) -> Element {
    let (count, set_count) = use_state(|| 0_u32);
    let n = count.get();
    let cls = if n > 0 { "counter live" } else { "counter idle" };
    rsx! {
        <div class={cls}>
            <span class="prefix">{prefix}</span>
            <output class="val">{n}</output>
            <button data-act="inc" on_click={move |_| set_count.update(|v| *v + 1)}>"+"</button>
        </div>
    }
}

// 1c & 3. Nested stateful child inside intermediate section inside form root.
#[component]
fn EditableField(label: String) -> Element {
    let (draft, set_draft) = use_state(|| String::from("Alice"));
    let val = draft.get();
    let mirror = val.clone();
    rsx! {
        <div class="field">
            <label class="field-label">{label}</label>
            <input
                class="field-input"
                value={val}
                on_change={move |e: ChangeEvent| set_draft.set(e.target_value())}
            />
            <span class="field-mirror">{mirror}</span>
        </div>
    }
}

#[component]
fn FormSection(heading: String, field_label: String) -> Element {
    rsx! {
        <fieldset class="section">
            <legend class="section-heading">{heading}</legend>
            <EditableField label={field_label} />
        </fieldset>
    }
}

#[component(export, island)]
pub fn NestedFormHost(title: String, field_label: String) -> Element {
    let traced_title = probe_str("parent_render", title);
    rsx! {
        <form class="host-form">
            <h2 class="form-title">{traced_title}</h2>
            <FormSection heading={String::from("Profile")} field_label={field_label} />
        </form>
    }
}

// 2. SSR + hydrateRoot takeover target.
#[component(export, island)]
pub fn HydrateApp(heading: String) -> Element {
    let (clicks, set_clicks) = use_state(|| 0_u32);
    let n = clicks.get();
    rsx! {
        <section class="hydrate-shell">
            <h2 class="hydrate-heading">{heading}</h2>
            <output class="hydrate-count">{n}</output>
            <button data-act="inc" on_click={move |_| set_clicks.update(|v| *v + 1)}>"bump"</button>
        </section>
    }
}

#[js_export]
pub fn render_hydrate_ssr(heading: String) -> String {
    mires_react::render_to_string(rsx! { <HydrateApp heading={heading} /> })
}

// 2b. Pre-hydration form controls preservation target (input text, checkbox, textarea, select).
#[component(export, island)]
pub fn HydrateFormApp(initial_account: String) -> Element {
    let (account, set_account) = use_state(move || initial_account.clone());
    let (agreed, set_agreed) = use_state(|| false);
    let (bio, set_bio) = use_state(|| String::from("hello"));
    let (plan, set_plan) = use_state(|| String::from("free"));
    let account_val = account.get();
    let account_mirror = account_val.clone();
    let agreed_val = agreed.get();
    let bio_val = bio.get();
    let plan_val = plan.get();
    rsx! {
        <form class="hydrate-form">
            <input
                class="pre-text"
                value={account_val}
                on_change={move |e: ChangeEvent| set_account.set(e.target_value())}
            />
            <input
                class="pre-check"
                r#type="checkbox"
                checked={agreed_val}
                on_change={move |e: ChangeEvent| set_agreed.set(e.target_checked())}
            />
            <textarea
                class="pre-area"
                value={bio_val}
                on_change={move |e: TextAreaChangeEvent| set_bio.set(e.target_value())}
            />
            <select
                class="pre-select"
                value={plan_val}
                on_change={move |e: SelectChangeEvent| set_plan.set(e.target_value())}
            >
                <option value="free">"Free"</option>
                <option value="pro">"Pro"</option>
            </select>
            <output class="pre-mirror">{account_mirror}</output>
            <button data-act="reset" r#type="button" on_click={move |_| set_account.set(String::from("reset"))}>"reset"</button>
        </form>
    }
}

#[js_export]
pub fn render_hydrate_form_ssr(initial_account: String) -> String {
    mires_react::render_to_string(rsx! { <HydrateFormApp initial_account={initial_account} /> })
}

// 4a. Direct `<svg>` root island with dynamic viewBox, stroke-width, and class.
#[component(export, island)]
pub fn SvgRootBoard(vb: String, stroke_w: u32, cls: String, r: u32) -> Element {
    let circle_cls = cls.clone();
    rsx! {
        <svg viewBox={vb} class={cls}>
            <circle cx="50" cy="50" r={r} strokeWidth={stroke_w} class={circle_cls} />
        </svg>
    }
}

// 4b. Nested `<svg>` inside HTML shell with dynamic attributes.
#[component(export, island)]
pub fn SvgNestedBoard(vb: String, stroke_w: u32, cls: String, label: String) -> Element {
    let rect_cls = cls.clone();
    rsx! {
        <figure class="svg-wrap">
            <figcaption>{label}</figcaption>
            <svg viewBox={vb} class={cls}>
                <rect x="4" y="4" width="20" height="20" strokeWidth={stroke_w} class={rect_cls} />
            </svg>
        </figure>
    }
}

// 5. Dynamic event handler rebinding capturing changing scalar prop `step`.
#[component(export, island)]
pub fn DynamicHandler(step: u32) -> Element {
    let (total, set_total) = use_state(|| 0_u32);
    let cur = total.get();
    rsx! {
        <div class="dyn-handler">
            <output class="total">{cur}</output>
            <button data-act="add" on_click={move |_| set_total.update(move |v| *v + step)}>"add"</button>
        </div>
    }
}

// 6. Multi-setter event batching (2 state updates in 1 click -> 1 derived evaluation).
#[component(export, island)]
pub fn BatchedUpdates() -> Element {
    let (a, set_a) = use_state(|| 0_u32);
    let (b, set_b) = use_state(|| 0_u32);
    let cur_a = a.get();
    let cur_b = b.get();
    let combined = probe_u32("combine", cur_a + cur_b);
    rsx! {
        <div class="batched">
            <span class="a">{cur_a}</span>
            <span class="b">{cur_b}</span>
            <output class="sum">{combined}</output>
            <button
                data-act="both"
                on_click={move |_| {
                    set_a.update(|x| *x + 1);
                    set_b.update(|y| *y + 10);
                }}
            >
                "both"
            </button>
        </div>
    }
}

// 7. `RsxChild::If` branch swapping, listener cleanup, and trailing sibling ordering.
#[component(export, island)]
pub fn ConditionalView() -> Element {
    let (mode, set_mode) = use_state(|| true);
    let (clicks, set_clicks) = use_state(|| 0_u32);
    let is_a = mode.get();
    let count = clicks.get();
    rsx! {
        <article class="cond-root">
            <button data-act="toggle" on_click={move |_| set_mode.update(|m| !*m)}>"toggle"</button>
            {if is_a {
                rsx! {
                    <div class="branch-a">
                        <button data-act="inc-a" on_click={move |_| set_clicks.update(|c| *c + 1)}>"A"</button>
                        <span class="val-a">{count}</span>
                    </div>
                }
            } else {
                rsx! {
                    <section class="branch-b">
                        <button data-act="inc-b" on_click={move |_| set_clicks.update(|c| *c + 2)}>"B"</button>
                        <em class="val-b">{count}</em>
                    </section>
                }
            }}
            <footer class="after">"end"</footer>
        </article>
    }
}
EOF

echo "==> Step 1: Building hardening crate with cargo-mires --release"
"$cargo_mires" build \
	--release \
	--manifest-path "$crate_dir/Cargo.toml" \
	--mires-root "$root" \
	--target-dir "$target_dir" \
	--out-dir "$out_dir"

echo "==> Step 2: Bundling compiled Mires output with real React 19 (development mode for StrictMode)"
OUT_MJS="$out_dir/dom_island_hardening.mjs" ENTRY_JS="$tmp/entry.js" BUNDLE_JS="$tmp/bundle.mjs" REACT_NM="$react_nm" \
	node --input-type=module <<'EOF'
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(path.join(process.env.REACT_NM, "esbuild", "package.json"));
const { build } = require("esbuild");

fs.writeFileSync(
  process.env.ENTRY_JS,
  [
    `export * from ${JSON.stringify(process.env.OUT_MJS)};`,
    'export { createElement, StrictMode } from "react";',
    'export { createRoot, hydrateRoot } from "react-dom/client";',
    'export { flushSync } from "react-dom";',
    "",
  ].join("\n"),
);

await build({
  entryPoints: [process.env.ENTRY_JS],
  outfile: process.env.BUNDLE_JS,
  bundle: true,
  format: "esm",
  platform: "browser",
  // Development React 19 so `<StrictMode>` actually runs double mount -> unmount -> remount!
  define: { "process.env.NODE_ENV": '"development"' },
  nodePaths: [process.env.REACT_NM],
  logLevel: "warning",
});
EOF

echo "==> Step 3: Executing real React 19 + happy-dom production hardening assertions"
BUNDLE_JS="$tmp/bundle.mjs" REACT_NM="$react_nm" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import path from "node:path";
import { pathToFileURL } from "node:url";

const { GlobalRegistrator } = await import(
  pathToFileURL(path.join(process.env.REACT_NM, "@happy-dom/global-registrator/lib/index.js")).href
);
GlobalRegistrator.register();

const probes = new Map();
globalThis.__hardeningProbe = (name) => probes.set(name, (probes.get(name) ?? 0) + 1);
const probeCount = (name) => probes.get(name) ?? 0;

const mod = await import(pathToFileURL(process.env.BUNDLE_JS).href);
const {
  createElement,
  StrictMode,
  createRoot,
  hydrateRoot,
  flushSync,
  StrictStateless,
  StrictStateful,
  NestedFormHost,
  HydrateApp,
  renderHydrateSsr,
  HydrateFormApp,
  renderHydrateFormSsr,
  SvgRootBoard,
  SvgNestedBoard,
  DynamicHandler,
  BatchedUpdates,
  ConditionalView,
} = mod;

const COMPONENT_TAGS = new Set([0, 1, 11, 14, 15]);
function countFibers(container) {
  const key = Object.keys(container).find((k) => k.startsWith("__reactContainer$"));
  assert.ok(key, "expected React 19 fiber root on container");
  const root = container[key].stateNode.current;
  let components = 0;
  let total = 0;
  const walk = (fiber) => {
    if (!fiber) return;
    total += 1;
    if (COMPONENT_TAGS.has(fiber.tag)) components += 1;
    walk(fiber.child);
    walk(fiber.sibling);
  };
  walk(root.child);
  return { components, total };
}

function makeContainer() {
  const el = document.createElement("div");
  document.body.appendChild(el);
  return el;
}

function assertDirectDomIsland(container, label) {
  const fibers = countFibers(container);
  assert.equal(
    fibers.components,
    1,
    `${label}: expected Direct-DOM island with 1 component fiber, got ${JSON.stringify(fibers)}`,
  );
  assert.equal(
    fibers.total,
    2,
    `${label}: expected Direct-DOM island with 2 total fibers (component + shell), got ${JSON.stringify(fibers)}`,
  );
}

// ---------------------------------------------------------------------------
// Test 1a: <StrictMode> double mount -> unmount -> remount on stateless root
// ---------------------------------------------------------------------------
{
  const c = makeContainer();
  const root = createRoot(c);
  flushSync(() => {
    root.render(
      createElement(StrictMode, null, createElement(StrictStateless, { label: "Hello", active: true })),
    );
  });
  assert.equal(c.querySelectorAll("section").length, 1, "StrictStateless: no duplicate shell");
  assert.equal(c.querySelectorAll("h1").length, 1, "StrictStateless: no duplicate h1 after StrictMode remount");
  assert.equal(c.querySelector("section").className, "pill on", "StrictStateless: class preserved after remount");
  assert.equal(c.querySelector("h1").textContent, "Hello", "StrictStateless: text preserved after remount");
  assert.equal(c.querySelector(".badge").textContent, "yes", "StrictStateless: dynamic badge text preserved");

  flushSync(() => {
    root.render(
      createElement(StrictMode, null, createElement(StrictStateless, { label: "Updated", active: false })),
    );
  });
  assert.equal(c.querySelector("section").className, "pill off");
  assert.equal(c.querySelector("h1").textContent, "Updated");
  assert.equal(c.querySelector(".badge").textContent, "no");

  flushSync(() => root.unmount());
  assert.equal(c.innerHTML, "");
  c.remove();
  console.log("PASS 1a: StrictMode stateless root");
}

// ---------------------------------------------------------------------------
// Test 1b: <StrictMode> double mount -> unmount -> remount on stateful root
// ---------------------------------------------------------------------------
{
  const c = makeContainer();
  const root = createRoot(c);
  flushSync(() => {
    root.render(createElement(StrictMode, null, createElement(StrictStateful, { prefix: "N=" })));
  });
  assert.equal(c.querySelectorAll("button").length, 1, "StrictStateful: no duplicate button");
  assert.equal(c.querySelector(".prefix").textContent, "N=");
  assert.equal(c.querySelector(".val").textContent, "0");
  assert.equal(c.querySelector("div").className, "counter idle");

  // Single click must increment by +1 (NOT +2 from leaked StrictMode listener).
  c.querySelector('[data-act="inc"]').click();
  assert.equal(c.querySelector(".val").textContent, "1", "StrictStateful: exactly 1 click handler bound");
  assert.equal(c.querySelector("div").className, "counter live");

  // Prop update after StrictMode remount preserves state and patches prefix.
  flushSync(() => {
    root.render(createElement(StrictMode, null, createElement(StrictStateful, { prefix: "Count:" })));
  });
  assert.equal(c.querySelector(".prefix").textContent, "Count:");
  assert.equal(c.querySelector(".val").textContent, "1");

  c.querySelector('[data-act="inc"]').click();
  assert.equal(c.querySelector(".val").textContent, "2");

  flushSync(() => root.unmount());
  assert.equal(c.innerHTML, "");
  c.remove();
  console.log("PASS 1b: StrictMode stateful root");
}

// ---------------------------------------------------------------------------
// Test 1c & 3: <StrictMode> + nested stateful child typing (0 parent renders)
// ---------------------------------------------------------------------------
{
  probes.clear();
  const c = makeContainer();
  const root = createRoot(c);
  flushSync(() => {
    root.render(
      createElement(
        StrictMode,
        null,
        createElement(NestedFormHost, { title: "V1", fieldLabel: "Name" }),
      ),
    );
  });
  assert.equal(c.querySelectorAll("input").length, 1, "NestedFormHost: no duplicate child input");
  assert.equal(c.querySelector(".form-title").textContent, "V1");
  assert.equal(c.querySelector(".field-label").textContent, "Name");
  assert.equal(c.querySelector(".field-input").value, "Alice");
  assert.equal(c.querySelector(".field-mirror").textContent, "Alice");

  const rendersAfterMount = probeCount("parent_render");
  const input = c.querySelector(".field-input");
  input.value = "Bob";
  input.dispatchEvent(new Event("input", { bubbles: true }));
  assert.equal(c.querySelector(".field-mirror").textContent, "Bob", "nested child state updated live");
  assert.equal(
    probeCount("parent_render"),
    rendersAfterMount,
    "typing in nested stateful child must cause 0 parent re-renders",
  );

  // Parent prop update patches heading & label while preserving child's edited state ("Bob").
  flushSync(() => {
    root.render(
      createElement(
        StrictMode,
        null,
        createElement(NestedFormHost, { title: "V2", fieldLabel: "Full Name" }),
      ),
    );
  });
  assert.equal(c.querySelector(".form-title").textContent, "V2");
  assert.equal(c.querySelector(".field-label").textContent, "Full Name");
  assert.equal(c.querySelector(".field-input").value, "Bob", "child input value preserved across parent update");
  assert.equal(c.querySelector(".field-mirror").textContent, "Bob", "child state preserved across parent update");

  flushSync(() => root.unmount());
  assert.equal(c.innerHTML, "");
  c.remove();
  console.log("PASS 1c & 3: StrictMode + nested stateful child (0 parent renders)");
}

// Also verify non-StrictMode fiber count is strictly 1/2 Direct-DOM for NestedFormHost.
{
  const c = makeContainer();
  const root = createRoot(c);
  flushSync(() => {
    root.render(createElement(NestedFormHost, { title: "Direct", fieldLabel: "Email" }));
  });
  assertDirectDomIsland(c, "NestedFormHost");
  flushSync(() => root.unmount());
  c.remove();
}

// ---------------------------------------------------------------------------
// Test 2: hydrateRoot takeover on pre-populated SSR HTML
// ---------------------------------------------------------------------------
{
  const ssrHtml = renderHydrateSsr("Server Title");
  assert.ok(ssrHtml.includes("Server Title"), `expected SSR HTML to contain title, got: ${ssrHtml}`);
  assert.ok(ssrHtml.includes("hydrate-shell"), `expected SSR HTML shell class, got: ${ssrHtml}`);

  const c = makeContainer();
  c.innerHTML = ssrHtml;
  const origH2 = c.querySelector(".hydrate-heading");
  const origBtn = c.querySelector('[data-act="inc"]');
  const recoverableErrors = [];
  let root;
  flushSync(() => {
    root = hydrateRoot(c, createElement(HydrateApp, { heading: "Server Title" }), {
      onRecoverableError(err) {
        recoverableErrors.push(err);
      },
    });
  });

  // Verify zero-warning SSR takeover: 0 recoverable errors, exact DOM, live interactivity.
  assert.equal(
    recoverableErrors.length,
    0,
    `hydrateRoot must emit 0 recoverable hydration notices, got: ${recoverableErrors.map(String).join("; ")}`,
  );
  assert.equal(c.querySelectorAll(".hydrate-shell").length, 1, "hydrateRoot: single shell");
  assert.equal(c.querySelectorAll(".hydrate-heading").length, 1, "hydrateRoot: no duplicated SSR heading");
  assert.ok(
    c.querySelector(".hydrate-heading") === origH2 &&
      c.querySelector('[data-act="inc"]') === origBtn,
    "hydrateRoot: expected in-place adoption of SSR heading and button nodes",
  );
  assert.equal(c.querySelector(".hydrate-heading").textContent, "Server Title");
  assert.equal(c.querySelector(".hydrate-count").textContent, "0");

  c.querySelector('[data-act="inc"]').click();
  assert.equal(c.querySelector(".hydrate-count").textContent, "1", "hydrateRoot: interactive after takeover");

  flushSync(() => {
    root.render(createElement(HydrateApp, { heading: "Client Updated" }));
  });
  assert.equal(c.querySelector(".hydrate-heading").textContent, "Client Updated");
  assert.equal(c.querySelector(".hydrate-count").textContent, "1");

  flushSync(() => root.unmount());
  c.remove();
  console.log(`PASS 2: hydrateRoot SSR takeover (recoverable notices: ${recoverableErrors.length})`);
}

// ---------------------------------------------------------------------------
// Test 2b: Pre-hydration form state preservation (typed text, checkbox, textarea, select, focus)
// ---------------------------------------------------------------------------
{
  const ssrHtml = renderHydrateFormSsr("acme");
  assert.ok(ssrHtml.includes('value="acme"'), `expected SSR form HTML to contain initial value, got: ${ssrHtml}`);

  const c = makeContainer();
  c.innerHTML = ssrHtml;
  const origForm = c.querySelector(".hydrate-form");
  const origInput = c.querySelector(".pre-text");
  const origCheck = c.querySelector(".pre-check");
  const origArea = c.querySelector(".pre-area");
  const origSelect = c.querySelector(".pre-select");

  // Simulate user interacting with SSR form controls BEFORE JS hydrates.
  origInput.focus();
  origInput.value = "typed-before-hydration";
  origCheck.checked = true;
  origArea.value = "edited-bio";
  origSelect.value = "pro";

  const recoverableErrors = [];
  let root;
  flushSync(() => {
    root = hydrateRoot(c, createElement(HydrateFormApp, { initialAccount: "acme" }), {
      onRecoverableError(err) {
        recoverableErrors.push(err);
      },
    });
  });

  assert.equal(
    recoverableErrors.length,
    0,
    `HydrateFormApp: expected 0 recoverable notices, got: ${recoverableErrors.map(String).join("; ")}`,
  );
  assert.ok(c.querySelector(".hydrate-form") === origForm, "HydrateFormApp: form root retained");
  assert.ok(c.querySelector(".pre-text") === origInput, "HydrateFormApp: input node retained");
  assert.ok(c.querySelector(".pre-check") === origCheck, "HydrateFormApp: checkbox node retained");
  assert.ok(c.querySelector(".pre-area") === origArea, "HydrateFormApp: textarea node retained");
  assert.ok(c.querySelector(".pre-select") === origSelect, "HydrateFormApp: select node retained");
  assert.equal(
    document.activeElement,
    origInput,
    "HydrateFormApp: pre-hydration focus preserved",
  );
  assert.equal(
    origInput.value,
    "typed-before-hydration",
    "HydrateFormApp: pre-hydration typed input text must not be clobbered",
  );
  assert.equal(
    origCheck.checked,
    true,
    "HydrateFormApp: pre-hydration checkbox toggle must not be clobbered",
  );
  assert.equal(
    origArea.value,
    "edited-bio",
    "HydrateFormApp: pre-hydration textarea edit must not be clobbered",
  );
  assert.equal(
    origSelect.value,
    "pro",
    "HydrateFormApp: pre-hydration select choice must not be clobbered",
  );

  // Post-hydration live interaction continues seamlessly.
  origInput.value = "typed-before-hydration!";
  origInput.dispatchEvent(new Event("input", { bubbles: true }));
  assert.equal(
    c.querySelector(".pre-mirror").textContent,
    "typed-before-hydration!",
    "HydrateFormApp: post-hydration typing updates state live",
  );

  // Subsequent controlled state update still updates the DOM input value normally.
  c.querySelector('[data-act="reset"]').click();
  assert.equal(origInput.value, "reset", "HydrateFormApp: post-hydration controlled reset updates input");
  assert.equal(c.querySelector(".pre-mirror").textContent, "reset");

  flushSync(() => root.unmount());
  c.remove();
  console.log("PASS 2b: hydrateRoot pre-hydration form input/checkbox/textarea/select + focus preservation");
}

// ---------------------------------------------------------------------------
// Test 4: SVG dynamic attributes & viewBox (both root <svg> and nested <svg>)
// ---------------------------------------------------------------------------
{
  const SVG_NS = "http://www.w3.org/2000/svg";
  const c1 = makeContainer();
  const r1 = createRoot(c1);
  flushSync(() => {
    r1.render(createElement(SvgRootBoard, { vb: "0 0 100 100", strokeW: 2, cls: "s1", r: 10 }));
  });
  assertDirectDomIsland(c1, "SvgRootBoard");
  const svg1 = c1.querySelector("svg");
  const circ1 = c1.querySelector("circle");
  assert.equal(svg1.namespaceURI, SVG_NS, "SvgRootBoard: svg namespaceURI");
  assert.equal(circ1.namespaceURI, SVG_NS, "SvgRootBoard: circle namespaceURI");
  assert.equal(svg1.getAttribute("viewBox"), "0 0 100 100", "SvgRootBoard: camelCase viewBox");
  assert.equal(svg1.getAttribute("class"), "s1", "SvgRootBoard: svg class");
  assert.equal(circ1.getAttribute("stroke-width"), "2", "SvgRootBoard: kebab stroke-width");
  assert.equal(circ1.getAttribute("class"), "s1", "SvgRootBoard: circle class");
  assert.equal(circ1.getAttribute("r"), "10");

  flushSync(() => {
    r1.render(createElement(SvgRootBoard, { vb: "10 10 200 200", strokeW: 5, cls: "s2", r: 25 }));
  });
  assert.equal(svg1.getAttribute("viewBox"), "10 10 200 200");
  assert.equal(svg1.getAttribute("class"), "s2");
  assert.equal(circ1.getAttribute("stroke-width"), "5");
  assert.equal(circ1.getAttribute("class"), "s2");
  assert.equal(circ1.getAttribute("r"), "25");
  flushSync(() => r1.unmount());
  c1.remove();

  const c2 = makeContainer();
  const r2 = createRoot(c2);
  flushSync(() => {
    r2.render(createElement(SvgNestedBoard, { vb: "0 0 50 50", strokeW: 3, cls: "n1", label: "Icon" }));
  });
  assertDirectDomIsland(c2, "SvgNestedBoard");
  const svg2 = c2.querySelector("svg");
  const rect2 = c2.querySelector("rect");
  assert.equal(svg2.namespaceURI, SVG_NS, "SvgNestedBoard: nested svg namespaceURI");
  assert.equal(rect2.namespaceURI, SVG_NS, "SvgNestedBoard: nested rect namespaceURI");
  assert.equal(svg2.getAttribute("viewBox"), "0 0 50 50");
  assert.equal(rect2.getAttribute("stroke-width"), "3");
  assert.equal(rect2.getAttribute("class"), "n1");

  flushSync(() => {
    r2.render(createElement(SvgNestedBoard, { vb: "0 0 80 80", strokeW: 6, cls: "n2", label: "Icon2" }));
  });
  assert.equal(svg2.getAttribute("viewBox"), "0 0 80 80");
  assert.equal(rect2.getAttribute("stroke-width"), "6");
  assert.equal(rect2.getAttribute("class"), "n2");
  assert.equal(c2.querySelector("figcaption").textContent, "Icon2");
  flushSync(() => r2.unmount());
  c2.remove();
  console.log("PASS 4: SVG dynamic attributes & viewBox (root + nested)");
}

// ---------------------------------------------------------------------------
// Test 5: Dynamic event handler rebinding
// ---------------------------------------------------------------------------
{
  const c = makeContainer();
  const root = createRoot(c);
  flushSync(() => {
    root.render(createElement(DynamicHandler, { step: 1 }));
  });
  assertDirectDomIsland(c, "DynamicHandler");
  c.querySelector('[data-act="add"]').click();
  assert.equal(c.querySelector(".total").textContent, "1");

  flushSync(() => {
    root.render(createElement(DynamicHandler, { step: 10 }));
  });
  c.querySelector('[data-act="add"]').click();
  assert.equal(c.querySelector(".total").textContent, "11", "handler rebound to step=10 with 0 duplicate listeners");

  flushSync(() => {
    root.render(createElement(DynamicHandler, { step: 100 }));
  });
  c.querySelector('[data-act="add"]').click();
  assert.equal(c.querySelector(".total").textContent, "111", "handler rebound to step=100");

  flushSync(() => root.unmount());
  c.remove();
  console.log("PASS 5: Dynamic event handler rebinding");
}

// ---------------------------------------------------------------------------
// Test 6: Multi-setter event batching
// ---------------------------------------------------------------------------
{
  probes.clear();
  const c = makeContainer();
  const root = createRoot(c);
  flushSync(() => {
    root.render(createElement(BatchedUpdates));
  });
  assertDirectDomIsland(c, "BatchedUpdates");
  assert.equal(c.querySelector(".sum").textContent, "0");
  const before = probeCount("combine");

  c.querySelector('[data-act="both"]').click();
  assert.equal(c.querySelector(".a").textContent, "1");
  assert.equal(c.querySelector(".b").textContent, "10");
  assert.equal(c.querySelector(".sum").textContent, "11");
  assert.equal(
    probeCount("combine") - before,
    1,
    "2 state updates in 1 event handler must coalesce into 1 derived evaluation",
  );

  flushSync(() => root.unmount());
  c.remove();
  console.log("PASS 6: Multi-setter event batching");
}

// ---------------------------------------------------------------------------
// Test 7: RsxChild::If branch swapping & listener cleanup + zero comments
// ---------------------------------------------------------------------------
{
  const c = makeContainer();
  const root = createRoot(c);
  flushSync(() => {
    root.render(createElement(ConditionalView));
  });
  assertDirectDomIsland(c, "ConditionalView");
  assert.ok(!c.innerHTML.includes("<!--"), `ConditionalView must emit zero HTML comments: ${c.innerHTML}`);
  assert.ok(c.querySelector(".branch-a"), "branch-a initially mounted");
  assert.equal(c.querySelector(".branch-b"), null);
  assert.equal(c.querySelector("article").lastElementChild.className, "after", "trailing sibling stays last");

  c.querySelector('[data-act="inc-a"]').click();
  assert.equal(c.querySelector(".val-a").textContent, "1");

  c.querySelector('[data-act="toggle"]').click();
  assert.equal(c.querySelector(".branch-a"), null, "branch-a removed cleanly");
  assert.ok(c.querySelector(".branch-b"), "branch-b mounted cleanly");
  assert.equal(c.querySelector(".val-b").textContent, "1");
  assert.equal(c.querySelector("article").lastElementChild.className, "after");

  c.querySelector('[data-act="inc-b"]').click();
  assert.equal(c.querySelector(".val-b").textContent, "3");

  c.querySelector('[data-act="toggle"]').click();
  assert.ok(c.querySelector(".branch-a"), "branch-a re-mounted cleanly");
  assert.equal(c.querySelector(".branch-b"), null, "branch-b removed cleanly");
  assert.equal(c.querySelector(".val-a").textContent, "3");
  c.querySelector('[data-act="inc-a"]').click();
  assert.equal(c.querySelector(".val-a").textContent, "4");

  flushSync(() => root.unmount());
  c.remove();
  console.log("PASS 7: RsxChild::If branch swapping & cleanup");
}

// ---------------------------------------------------------------------------
// Test 8: Polluted Object.prototype safety
// ---------------------------------------------------------------------------
{
  Object.defineProperty(Object.prototype, "__miresPollutedKey", {
    value: "polluted",
    enumerable: true,
    configurable: true,
    writable: true,
  });
  try {
    const c = makeContainer();
    const root = createRoot(c);
    flushSync(() => {
      root.render(createElement(ConditionalView));
    });
    c.querySelector('[data-act="toggle"]').click();
    c.querySelector('[data-act="inc-b"]').click();
    assert.equal(c.querySelector(".val-b").textContent, "2");
    assert.ok(!c.innerHTML.includes("__miresPollutedKey"));
    flushSync(() => root.unmount());
    c.remove();
  } finally {
    delete Object.prototype.__miresPollutedKey;
  }
  console.log("PASS 8: Polluted Object.prototype resilience");
}

console.log("=== ALL DIRECT-DOM PRODUCTION HARDENING TESTS PASSED ===");
process.exit(0);
EOF

echo "==> Step 4: Verifying browser-dom-only feature compiles cleanly and eliminates VDOM fallbacks"
node --input-type=module - "$crate_dir/Cargo.toml" <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
const p = process.argv[2];
const s = fs.readFileSync(p, "utf8");
const updated = s.replace('features = ["ssr"]', 'features = ["ssr", "browser-dom-only"]');
assert.notEqual(updated, s, "failed to enable browser-dom-only in temp Cargo.toml");
fs.writeFileSync(p, updated);
EOF
"$cargo_mires" build \
	--release \
	--manifest-path "$crate_dir/Cargo.toml" \
	--mires-root "$root" \
	--target-dir "$target_dir" \
	--out-dir "$out_browser_dir"
node --input-type=module - "$out_dir/dom_island_hardening.mjs" "$out_browser_dir/dom_island_hardening.mjs" <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
const defSize = fs.statSync(process.argv[2]).size;
const brSize = fs.statSync(process.argv[3]).size;
console.log(`Bundle size: default=${(defSize/1024).toFixed(2)} KB -> browser-dom-only=${(brSize/1024).toFixed(2)} KB`);
assert.ok(brSize < defSize, `expected browser-dom-only (${brSize}) < default (${defSize})`);
EOF
