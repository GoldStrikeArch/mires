#!/usr/bin/env bash
# End-to-end React parity verification across `dev`, `release-speed`, and `release-size` profiles.
#
# Catches optimizer-only regressions in `react_memo` and verifies new React ergonomics end-to-end:
#   1. HTML `{...spread}` with reactive state updates (must not freeze in release-speed/release-size)
#   2. HTML >12 props with static prefix + reactive overflow prop/children (same mutation-stability invariant)
#   3. `Option<Callback<MouseEvent>>` passed directly to HTML `on_click` (`Some` and `None`)
#   4. Opt-in `RestProps` (`#[props(html = "button")]` and `#[prop(rest)]`) forwarding Radix `asChild`-style
#      props (`aria-*`, `data-*`, `disabled`, `onPointerEnter`, `ref`) without leaking declared props,
#      plus internal Rust RSX callers using mixed-in HTML setters
#   5. Strict `tsc --noEmit --strict --exactOptionalPropertyTypes` on generated `.d.mts`

set -euo pipefail
unset CARGO_INCREMENTAL

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"
tsc_bin="$root/node_modules/.bin/tsc"

if [ ! -x "$cargo_mires" ]; then
	echo "react-release-parity-e2e.sh: missing $cargo_mires (run 'bash scripts/build.sh --locked')" >&2
	exit 1
fi

if [ ! -x "$tsc_bin" ]; then
	echo "react-release-parity-e2e.sh: missing $tsc_bin (run 'npm ci --ignore-scripts')" >&2
	exit 1
fi

tmp=$(cd -- "$(mktemp -d)" && pwd -P)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

crate_dir="$tmp/parity_crate"
target_dir="$tmp/target"
harness_dir="$tmp/harness"
ts_dir="$tmp/ts-check"
mkdir -p "$crate_dir/src" "$target_dir" "$harness_dir" "$ts_dir"

cat >"$crate_dir/Cargo.toml" <<EOF
[package]
name = "react_release_parity"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react" }
EOF

cp "$root/Cargo.lock" "$crate_dir/Cargo.lock"

cat >"$crate_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use mires::prelude::*;
use mires_react::prelude::*;

/// Repro for release-build `{...spread}` freeze: `obj0()` + `Object.assign` + reactive children.
#[component(export)]
pub fn SpreadCounter(extra: JsObject) -> Element {
    let (count, set_count) = use_state(|| 0_i32);
    let label = format!("count={}", count.get());
    rsx! {
        <button
            {...extra}
            data-testid="spread-btn"
            on_click={move |_| set_count.update(|n| *n + 1)}
        >
            {label}
        </button>
    }
}

/// Wider blast radius of the same bug: >12 HTML props where the first 12 are static and
/// prop 13+ / children are applied via `prop_set` after `obj12`.
#[component(export)]
pub fn ManyPropsCounter() -> Element {
    let (count, set_count) = use_state(|| 0_i32);
    let n = count.get();
    let badge = format!("clicks={n}");
    let dynamic_title = format!("step-{n}");
    rsx! {
        <button
            type="button"
            id="many-btn"
            class="btn"
            name="many"
            role="button"
            lang="en"
            dir="ltr"
            data-a="1"
            data-b="2"
            data-c="3"
            data-d="4"
            data-e="5"
            data-testid="many-btn"
            title={dynamic_title}
            on_click={move |_| set_count.update(|v| *v + 1)}
        >
            {badge}
        </button>
    }
}

/// Verifies `Option<Callback<MouseEvent>>` passed directly to HTML `on_click`.
#[component(export)]
pub fn OptionalClickButton(
    label: String,
    on_click: Option<Callback<MouseEvent>>,
) -> Element {
    rsx! {
        <button type="button" data-testid="opt-click-btn" on_click={on_click}>
            {label}
        </button>
    }
}

/// Opt-in `RestProps` with `#[props(html = "button")]` forwarding Radix `asChild` / `aria-*` / `data-*`.
#[component(export)]
pub fn ActionButton(
    label: String,
    on_press: Option<Callback<String>>,
    #[props(html = "button")] rest: RestProps,
) -> Element {
    let (presses, set_presses) = use_state(|| 0_i32);
    let text = format!("{label}:{}", presses.get());
    let click_label = label.clone();
    rsx! {
        <button
            {...rest}
            type="button"
            on_click={move |_| {
                set_presses.update(|n| *n + 1);
                if let Some(cb) = on_press {
                    cb.emit(click_label.clone());
                }
            }}
        >
            {text}
        </button>
    }
}

/// Opt-in untyped `#[prop(rest)]` forwarding arbitrary attributes.
#[component(export)]
pub fn RestCard(
    heading: String,
    #[prop(rest)] rest: RestProps,
) -> Element {
    rsx! {
        <section {...rest} data-component="rest-card">
            <h2>{heading}</h2>
        </section>
    }
}

/// Internal Rust RSX consumer exercising mixed-in HTML setters on `ActionButton`.
#[component(export)]
pub fn InternalHost(
    disabled: bool,
    on_press: Callback<String>,
) -> Element {
    let extra = JsObject::new();
    extra.set("data-from-spread", "yes");
    rsx! {
        <ActionButton
            label={"Inner".to_string()}
            on_press={on_press}
            aria_label="Inner action"
            disabled={disabled}
            data-testid="inner-action-btn"
            {...extra}
        />
    }
}
EOF

echo "==> Building react_release_parity across dev, release-speed, and release-size"
for profile in dev release-speed release-size; do
	out_dir="$tmp/out-$profile"
	"$cargo_mires" build \
		--manifest-path "$crate_dir/Cargo.toml" \
		--profile "$profile" \
		--message-format json \
		--dts \
		--out-dir "$out_dir" \
		--target-dir "$target_dir" \
		--mires-root "$root" >"$tmp/report-$profile.json"
done

# Zero-network React 19 + persistent `react/compiler-runtime::c(size)` memo cache harness.
cat >"$harness_dir/loader.mjs" <<'EOF'
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

let harnessDir = "";
export function initialize(data) {
  harnessDir = fs.realpathSync(data.harnessDir);
}

const MAP = {
  react: "react.mjs",
  "react/jsx-runtime": "react-jsx-runtime.mjs",
  "react/compiler-runtime": "react-compiler-runtime.mjs",
};

export async function resolve(specifier, context, nextResolve) {
  if (Object.prototype.hasOwnProperty.call(MAP, specifier)) {
    return {
      url: pathToFileURL(path.join(harnessDir, MAP[specifier])).href,
      shortCircuit: true,
    };
  }
  return nextResolve(specifier, context);
}
EOF

cat >"$harness_dir/react.mjs" <<'EOF'
let currentInstance = null;
let hookCursor = 0;

export function __withInstance(instance, fn) {
  const prev = currentInstance;
  const prevCursor = hookCursor;
  currentInstance = instance;
  hookCursor = 0;
  try {
    return fn();
  } finally {
    currentInstance = prev;
    hookCursor = prevCursor;
  }
}

export function __nextHook(init) {
  if (!currentInstance) {
    throw new Error("Hook called outside render");
  }
  const idx = hookCursor++;
  if (idx >= currentInstance.hooks.length) {
    currentInstance.hooks.push(init());
  }
  return currentInstance.hooks[idx];
}

export function useState(initial) {
  const slot = __nextHook(() => ({
    value: typeof initial === "function" ? initial() : initial,
  }));
  const inst = currentInstance;
  const setState = (next) => {
    slot.value = typeof next === "function" ? next(slot.value) : next;
    if (inst.onUpdate) inst.onUpdate();
  };
  return [slot.value, setState];
}

export function useRef(initial) {
  return __nextHook(() => ({ current: initial }));
}

export function useMemo(fn) {
  return fn();
}

export function useCallback(fn) {
  return fn;
}

export function useId() {
  return ":r0:";
}

export function useEffect() {}
export function useLayoutEffect() {}
export const Fragment = Symbol.for("react.fragment");
EOF

cat >"$harness_dir/react-compiler-runtime.mjs" <<'EOF'
import { __nextHook } from "./react.mjs";

const SENTINEL = Symbol.for("react.memo_cache_sentinel");

export function c(size) {
  return __nextHook(() => {
    const arr = new Array(size);
    for (let i = 0; i < size; i += 1) {
      arr[i] = SENTINEL;
    }
    return arr;
  });
}
EOF

cat >"$harness_dir/react-jsx-runtime.mjs" <<'EOF'
export const Fragment = Symbol.for("react.fragment");
const ELEMENT_TYPE = Symbol.for("react.transitional.element");

function makeElement(type, props, key) {
  return {
    $$typeof: ELEMENT_TYPE,
    type,
    key: key === undefined ? null : String(key),
    props: props ?? {},
  };
}

export const jsx = makeElement;
export const jsxs = makeElement;
export const jsxDEV = makeElement;
EOF

echo "==> Running interactive React parity checks across dev, release-speed, and release-size"
TMP_DIR="$tmp" HARNESS_DIR="$harness_dir" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import moduleApi from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const tmpDir = process.env.TMP_DIR;
const harnessDir = process.env.HARNESS_DIR;
moduleApi.register(pathToFileURL(path.join(harnessDir, "loader.mjs")).href, {
  data: { harnessDir },
});

const { __withInstance } = await import("react");

function createTreeRenderer(rootComp) {
  const instances = new Map();
  let latestProps = {};
  let latestTree = null;

  function renderNode(el, pathKey) {
    if (el === null || el === undefined || typeof el === "boolean") return null;
    if (typeof el === "string" || typeof el === "number") return { kind: "text", text: String(el) };
    if (Array.isArray(el)) return el.map((c, i) => renderNode(c, `${pathKey}[${i}]`)).filter(Boolean);
    if (typeof el === "object" && typeof el.type === "function") {
      let inst = instances.get(pathKey);
      if (!inst || inst.type !== el.type) {
        inst = { type: el.type, hooks: [], onUpdate: () => rerender() };
        instances.set(pathKey, inst);
      }
      const rendered = __withInstance(inst, () => el.type(el.props));
      return renderNode(rendered, `${pathKey}>fn`);
    }
    if (typeof el === "object" && typeof el.type === "string") {
      const rawChildren = el.props?.children;
      const children =
        rawChildren === undefined
          ? []
          : Array.isArray(rawChildren)
            ? rawChildren.flatMap((c, i) => {
                const n = renderNode(c, `${pathKey}/${el.type}[${i}]`);
                return Array.isArray(n) ? n : n ? [n] : [];
              })
            : (() => {
                const n = renderNode(rawChildren, `${pathKey}/${el.type}[0]`);
                return Array.isArray(n) ? n : n ? [n] : [];
              })();
      return { kind: "element", tag: el.type, props: el.props ?? {}, children };
    }
    return null;
  }

  function rerender() {
    latestTree = renderNode({ type: rootComp, props: latestProps }, "root");
    return latestTree;
  }

  return {
    render(props) {
      latestProps = props;
      return rerender();
    },
    get tree() {
      return latestTree;
    },
  };
}

function textOf(node) {
  if (!node) return "";
  if (node.kind === "text") return node.text;
  return (node.children ?? []).map(textOf).join("");
}

function byTestId(node, id) {
  const found = [];
  (function walk(cur) {
    if (!cur || cur.kind !== "element") return;
    if (cur.props["data-testid"] === id) found.push(cur);
    for (const c of cur.children) walk(c);
  })(node);
  assert.equal(found.length, 1, `expected 1 element with data-testid="${id}", got ${found.length}`);
  return found[0];
}

for (const profile of ["dev", "release-speed", "release-size"]) {
  const report = JSON.parse(fs.readFileSync(path.join(tmpDir, `report-${profile}.json`), "utf8"));
  const mod = await import(`${pathToFileURL(report.program).href}?profile=${profile}`);

  // 1. HTML `{...spread}` reactivity (must advance 0 -> 1 -> 2 -> 3 across 3 clicks).
  {
    const r = createTreeRenderer(mod.SpreadCounter);
    r.render({ extra: { "data-origin": "spread", title: "initial" } });
    assert.equal(textOf(byTestId(r.tree, "spread-btn")), "count=0", `${profile}: spread initial`);
    assert.equal(byTestId(r.tree, "spread-btn").props["data-origin"], "spread");
    for (let step = 1; step <= 3; step += 1) {
      byTestId(r.tree, "spread-btn").props.onClick({});
      assert.equal(
        textOf(byTestId(r.tree, "spread-btn")),
        `count=${step}`,
        `${profile}: spread element froze at step ${step}`
      );
    }
    // Also verify changing the spread object prop updates attributes on re-render.
    r.render({ extra: { "data-origin": "updated", title: "next" } });
    assert.equal(byTestId(r.tree, "spread-btn").props["data-origin"], "updated", `${profile}: updated spread`);
    assert.equal(textOf(byTestId(r.tree, "spread-btn")), "count=3", `${profile}: preserved state after spread update`);
  }

  // 2. HTML >12 props reactivity (first 12 static + reactive overflow props/children).
  {
    const r = createTreeRenderer(mod.ManyPropsCounter);
    r.render({});
    assert.equal(textOf(byTestId(r.tree, "many-btn")), "clicks=0", `${profile}: >12 props initial`);
    assert.equal(byTestId(r.tree, "many-btn").props.title, "step-0", `${profile}: >12 props initial title`);
    for (let step = 1; step <= 3; step += 1) {
      byTestId(r.tree, "many-btn").props.onClick({});
      assert.equal(
        textOf(byTestId(r.tree, "many-btn")),
        `clicks=${step}`,
        `${profile}: >12 props children froze at step ${step}`
      );
      assert.equal(
        byTestId(r.tree, "many-btn").props.title,
        `step-${step}`,
        `${profile}: >12 props dynamic title froze at step ${step}`
      );
    }
  }

  // 3. `Option<Callback<MouseEvent>>` on HTML `on_click`.
  {
    const r = createTreeRenderer(mod.OptionalClickButton);
    let clicks = 0;
    r.render({ label: "Active", onClick: () => { clicks += 1; } });
    const activeBtn = byTestId(r.tree, "opt-click-btn");
    assert.equal(typeof activeBtn.props.onClick, "function", `${profile}: Some(cb) must bind onClick`);
    activeBtn.props.onClick({});
    assert.equal(clicks, 1, `${profile}: Some(cb) click fired`);

    r.render({ label: "Passive", onClick: undefined });
    const passiveBtn = byTestId(r.tree, "opt-click-btn");
    assert.equal(passiveBtn.props.onClick, undefined, `${profile}: None must emit undefined onClick`);
    assert.equal(textOf(passiveBtn), "Passive");
  }

  // 4. Opt-in `RestProps` (`#[props(html = "button")]`) forwarding Radix asChild / aria-* / data-*.
  {
    const r = createTreeRenderer(mod.ActionButton);
    const pressed = [];
    let pointerEntered = 0;
    const refObj = { current: null };
    r.render({
      label: "Save",
      onPress: (lbl) => pressed.push(lbl),
      "data-testid": "rest-btn",
      "aria-label": "Save document",
      "data-state": "closed",
      disabled: false,
      ref: refObj,
      onPointerEnter: () => { pointerEntered += 1; },
    });
    const btn1 = byTestId(r.tree, "rest-btn");
    assert.equal(textOf(btn1), "Save:0", `${profile}: rest initial text`);
    assert.equal(btn1.props["aria-label"], "Save document", `${profile}: aria-label forwarded`);
    assert.equal(btn1.props["data-state"], "closed", `${profile}: data-state forwarded`);
    assert.equal(btn1.props.disabled, false, `${profile}: disabled forwarded`);
    assert.equal(btn1.props.ref, refObj, `${profile}: ref forwarded`);
    assert.equal("label" in btn1.props, false, `${profile}: declared prop 'label' must not leak into rest`);
    assert.equal("onPress" in btn1.props, false, `${profile}: declared prop 'onPress' must not leak into rest`);
    btn1.props.onPointerEnter({});
    assert.equal(pointerEntered, 1, `${profile}: forwarded onPointerEnter fired`);
    btn1.props.onClick({});
    assert.deepEqual(pressed, ["Save"], `${profile}: declared onPress fired`);
    assert.equal(textOf(byTestId(r.tree, "rest-btn")), "Save:1", `${profile}: rest button updated state`);

    // Update both declared and forwarded rest props.
    r.render({
      label: "Saved",
      onPress: (lbl) => pressed.push(lbl),
      "data-testid": "rest-btn",
      "aria-label": "Saved document",
      "data-state": "open",
      disabled: true,
      ref: refObj,
      onPointerEnter: () => { pointerEntered += 1; },
    });
    const btn2 = byTestId(r.tree, "rest-btn");
    assert.equal(textOf(btn2), "Saved:1", `${profile}: rest updated label`);
    assert.equal(btn2.props["data-state"], "open", `${profile}: rest updated data-state`);
    assert.equal(btn2.props.disabled, true, `${profile}: rest updated disabled`);
  }

  // 5. Opt-in `#[prop(rest)]` forwarding arbitrary attributes.
  {
    const r = createTreeRenderer(mod.RestCard);
    r.render({
      heading: "Summary",
      "data-testid": "rest-card",
      "aria-describedby": "desc-1",
      "data-slot": "card",
    });
    const card = byTestId(r.tree, "rest-card");
    assert.equal(card.props["aria-describedby"], "desc-1", `${profile}: #[prop(rest)] aria-describedby`);
    assert.equal(card.props["data-slot"], "card", `${profile}: #[prop(rest)] data-slot`);
    assert.equal("heading" in card.props, false, `${profile}: declared heading must not leak`);
    assert.equal(textOf(card), "Summary");
  }

  // 6. Internal Rust caller using HTML mixin setters + spread on `ActionButton`.
  {
    const r = createTreeRenderer(mod.InternalHost);
    const pressed = [];
    r.render({ disabled: true, onPress: (lbl) => pressed.push(lbl) });
    const inner = byTestId(r.tree, "inner-action-btn");
    assert.equal(inner.props["aria-label"], "Inner action", `${profile}: Rust mixin aria_label`);
    assert.equal(inner.props.disabled, true, `${profile}: Rust mixin disabled`);
    assert.equal(inner.props["data-from-spread"], "yes", `${profile}: Rust spread into rest`);
    inner.props.onClick({});
    assert.deepEqual(pressed, ["Inner"], `${profile}: Rust internal ActionButton click`);
  }

  console.log(`PARITY_${profile.toUpperCase().replace("-", "_")}_OK`);
}
EOF

echo "==> Type-checking generated .d.mts with tsc --strict --exactOptionalPropertyTypes"
mkdir -p "$ts_dir/node_modules/@types/react"
cat >"$ts_dir/node_modules/@types/react/package.json" <<'EOF'
{
  "name": "@types/react",
  "version": "19.0.0",
  "types": "index.d.ts",
  "exports": {
    ".": { "types": "./index.d.ts" },
    "./jsx-runtime": { "types": "./jsx-runtime.d.ts" }
  }
}
EOF

cat >"$ts_dir/node_modules/@types/react/index.d.ts" <<'EOF'
export type ReactNode = ReactElement<any> | string | number | boolean | null | undefined;
export interface ReactElement<P = any, T = any> {
  type: T;
  props: P;
  key: string | null;
}
export type Ref<T> = ((instance: T | null) => void) | { current: T | null } | null;
export interface RefAttributes<T> {
  ref?: Ref<T> | undefined;
}
export interface HTMLAttributes<T> {
  id?: string | undefined;
  className?: string | undefined;
  title?: string | undefined;
  "aria-label"?: string | undefined;
  "aria-describedby"?: string | undefined;
  onPointerEnter?: ((ev: any) => void) | undefined;
  children?: ReactNode;
}
export interface ButtonHTMLAttributes<T> extends HTMLAttributes<T> {
  disabled?: boolean | undefined;
  type?: "submit" | "reset" | "button" | undefined;
}
export interface SyntheticEvent {
  preventDefault(): void;
}
export interface MouseEvent extends SyntheticEvent {
  button: number;
}
export namespace JSX {
  export interface Element extends ReactElement<any> {}
  export interface IntrinsicAttributes {
    key?: string | number | null;
  }
  export interface IntrinsicElements {
    [elemName: string]: any;
  }
}
EOF

cat >"$ts_dir/node_modules/@types/react/jsx-runtime.d.ts" <<'EOF'
import type { JSX, ReactElement } from "./index.js";
export { JSX };
export declare function jsx(type: any, props: any, key?: any): ReactElement;
export declare function jsxs(type: any, props: any, key?: any): ReactElement;
EOF

cp "$tmp/out-release-speed/react_release_parity.d.mts" "$ts_dir/react_release_parity.d.mts"

cat >"$ts_dir/package.json" <<'EOF'
{
  "name": "parity-ts-check",
  "private": true,
  "type": "module"
}
EOF

cat >"$ts_dir/tsconfig.json" <<'EOF'
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "NodeNext",
    "moduleResolution": "NodeNext",
    "strict": true,
    "exactOptionalPropertyTypes": true,
    "jsx": "react-jsx",
    "noEmit": true
  },
  "include": ["check.tsx", "react_release_parity.d.mts"]
}
EOF

cat >"$ts_dir/check.tsx" <<'EOF'
import {
  ActionButton,
  OptionalClickButton,
  RestCard,
  SpreadCounter,
} from "./react_release_parity.mjs";

const ok1 = (
  <ActionButton
    label="Save"
    aria-label="Save item"
    data-state="open"
    disabled={false}
    ref={{ current: null }}
    onPointerEnter={() => {}}
    onPress={(s: string) => { void s.length; }}
  />
);
const ok2 = <OptionalClickButton label="Run" onClick={undefined} />;
const ok3 = <RestCard heading="Title" data-slot="card" aria-describedby="d1" />;
const ok4 = <SpreadCounter extra={{ id: "s1" }} />;
void ok1;
void ok2;
void ok3;
void ok4;

// @ts-expect-error wrong type for declared `label`
const bad1 = <ActionButton label={42} />;
// @ts-expect-error wrong type for HTML button attribute `disabled`
const bad2 = <ActionButton label="Save" disabled="nope" />;
void bad1;
void bad2;
EOF

"$tsc_bin" -p "$ts_dir/tsconfig.json"
echo "=== REACT RELEASE PARITY E2E (DEV + RELEASE-SPEED + RELEASE-SIZE) PASSED ==="
