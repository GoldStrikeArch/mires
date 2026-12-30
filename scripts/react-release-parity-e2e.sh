#!/usr/bin/env bash
# End-to-end React parity verification across `dev`, `release-fast`, `release-speed`, and `release-size` profiles.
#
# Catches optimizer-only regressions in `react_memo` and verifies React ergonomics end-to-end:
#   1. HTML `{...spread}` with reactive state updates (must not freeze in release-fast/release-speed/release-size)
#   2. HTML >12 props with static prefix + reactive overflow prop/children (same mutation-stability invariant)
#   3. `Option<Callback<MouseEvent>>` passed directly to HTML `on_click` (`Some` and `None`)
#   4. Opt-in `RestProps` (`#[props(html = "button")]` and `#[prop(rest)]`) forwarding Radix `asChild`-style
#      props (`aria-*`, `data-*`, `disabled`, `onPointerEnter`, `ref`) without leaking declared props,
#      plus internal Rust RSX callers using mixed-in HTML setters
#   5. Comprehensive `react_memo` mutation/freeze parity suite (212 components comparing `dev` vs
#      `release-fast`, `release-speed`, and `release-size` step-by-step): `Style::new().set(...)` without spread,
#      conditional/nested/loop spreads, builder chains, mutated `JsObject`/`JsArray` locals,
#      stale event handler closures, >16 children, host-mutated / identity-stable hook objects
#      (`useForm`/`useVirt`/`useStore`/`useSyncExternalStore`/`TanTable*`/`TanVirt*`/`MobView`/`Valtio`/`RhfErrors`),
#      `use_reducer`, `use_effect`, `use_ref` (`PrevHookWith`, `RenderCount`, typed ref handlers,
#      refs in structs/enums/maps/tuples/dyn/fn-ptrs/closures/components), raw `HostBox` (`BoxState`/
#      `BoxMemo`/`BoxAlive`/`BoxRc`/`BoxTls`), `JsRef`, and `Rc`/`Arc`/interior-mutability inside
#      `State`/`Memo`/statics (`StCell`, `StRefCell`, `StAtomic`, `StMutex`, `StRcCell`, `StModel`,
#      `MemoCell`, `StCellRender`, `KidStCell`, `RcMakeMutState`, `RcPtrEq`, `ArcAtomic`, `ArcMutex`, etc.)
#   6. `HostBox<Rc/Arc>` semantic + cross-profile parity suite (`rcbox_*` 7 exported functions)
#   7. Strict `tsc --noEmit --strict --exactOptionalPropertyTypes` on generated `.d.mts` (including
#      `ActionButtonProps` carrying forwarded button attributes)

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

cat >"$crate_dir/host.mjs" <<'EOF'
import { useState, useRef, useEffect, useSyncExternalStore } from "react";

export function mutate(o, n) {
  o["data-n"] = n;
  o.n = undefined;
  o.title = "t" + n;
}
export function useBag(n) {
  useState(0);
  return { title: "b" + n, "data-n": n };
}
export function useStableBag(n) {
  const r = useRef({});
  r.current["data-n"] = n;
  return r.current;
}
export const readBag = (o) => o["data-n"];
export const pushTo = (a, n) => {
  a.push(" ", n);
};

// Zero-network react-hook-form-shaped hook returning a referentially stable object whose
// values/errors/formState mutate in place across renders.
export function useForm(opts) {
  const [, bump] = useState(0);
  const ref = useRef(null);
  if (ref.current === null) {
    const values = { ...(opts?.defaultValues ?? {}) };
    const rules = {};
    const formState = { errors: {}, isDirty: false };
    const notify = () => bump((x) => x + 1);
    ref.current = {
      formState,
      getValues(k) {
        return values[k];
      },
      watch(k) {
        return values[k];
      },
      setValue(k, v, setOpts) {
        values[k] = v;
        if (setOpts?.shouldDirty !== false) {
          formState.isDirty = true;
        }
        if (setOpts?.shouldValidate) {
          const rule = rules[k];
          if (rule?.required && !values[k]) {
            formState.errors[k] = { message: rule.required };
          } else {
            delete formState.errors[k];
          }
        }
        notify();
      },
      register(k, rule) {
        if (rule) rules[k] = rule;
        return { name: k };
      },
      trigger() {
        for (const [k, rule] of Object.entries(rules)) {
          if (rule?.required && !values[k]) {
            formState.errors[k] = { message: rule.required };
          } else {
            delete formState.errors[k];
          }
        }
        formState.isDirty = true;
        notify();
      },
    };
  }
  return ref.current;
}

export function useVirt(n) {
  const r = useRef(null);
  r.current ??= {
    options: { count: 0 },
    getTotalSize() {
      return this.options.count * 10;
    },
  };
  r.current.options = { count: n };
  return r.current;
}

const S = {
  items: ["a"],
  f: null,
  inc() {
    this.items.push("x");
    if (this.f) this.f();
  },
};
export function useStore() {
  const [, f] = useState(0);
  S.f = () => f((x) => x + 1);
  return S;
}

let N = 0;
const L = new Set();
export const ext = () => N;
export const bump = () => {
  N += 1;
  for (const l of [...L]) l();
};
export const useTick = () =>
  useSyncExternalStore(
    (l) => {
      L.add(l);
      return () => L.delete(l);
    },
    () => N
  );

// Zero-network @tanstack/react-table-shaped hook: returns a referentially stable table instance
// whose internal sorting/filter state mutates in place across renders.
const TABLE_DATA = [
  { n: "b", a: 2 },
  { n: "a", a: 3 },
  { n: "c", a: 1 },
];
const TABLE_COLUMNS = [{ accessorKey: "n" }, { accessorKey: "a" }];
export const topts = () => ({ data: TABLE_DATA, columns: TABLE_COLUMNS });

export function useReactTable(opts) {
  const [, rerender] = useState(0);
  const ref = useRef(null);
  if (ref.current === null) {
    const state = { sorting: [], columnFilters: [] };
    const notify = () => rerender((x) => x + 1);
    ref.current = {
      options: opts,
      getState() {
        return state;
      },
      getColumn(id) {
        return {
          id,
          toggleSorting() {
            const cur = state.sorting.find((s) => s.id === id);
            if (!cur) {
              state.sorting = [{ id, desc: false }];
            } else if (!cur.desc) {
              state.sorting = [{ id, desc: true }];
            } else {
              state.sorting = [];
            }
            notify();
          },
          setFilterValue(val) {
            state.columnFilters = state.columnFilters.filter((f) => f.id !== id);
            if (val !== undefined && val !== null && val !== "") {
              state.columnFilters.push({ id, value: val });
            }
            notify();
          },
        };
      },
      getRowModel() {
        let rows = this.options.data.slice();
        for (const f of state.columnFilters) {
          const needle = String(f.value).toLowerCase();
          rows = rows.filter((row) => String(row[f.id] ?? "").toLowerCase().includes(needle));
        }
        if (state.sorting.length > 0) {
          const { id, desc } = state.sorting[0];
          rows.sort((lhs, rhs) => {
            const a = lhs[id];
            const b = rhs[id];
            const cmp = a < b ? -1 : a > b ? 1 : 0;
            return desc ? -cmp : cmp;
          });
        }
        return { rows: rows.map((original, i) => ({ id: String(i), original })) };
      },
    };
  }
  ref.current.options = opts;
  return ref.current;
}

// Zero-network @tanstack/react-virtual-shaped hook: referentially stable virtualizer whose
// options and scroll offset mutate in place and notify subscribers on scroll.
const scrollTops = new Map();
const scrollListeners = new Map();

export function vopts(n, id) {
  return { count: n, id, estimateSize: () => 10, viewportHeight: 50 };
}

export function scroll(id) {
  scrollTops.set(id, (scrollTops.get(id) ?? 0) + 60);
  const listeners = scrollListeners.get(id);
  if (listeners) {
    for (const notify of listeners) notify();
  }
}

export function useVirtualizer(opts) {
  const [, rerender] = useState(0);
  const ref = useRef(null);
  if (ref.current === null) {
    ref.current = {
      options: opts,
      getTotalSize() {
        return this.options.count * this.options.estimateSize();
      },
      getVirtualItems() {
        const scrollTop = scrollTops.get(this.options.id) ?? 0;
        const size = this.options.estimateSize();
        const height = this.options.viewportHeight;
        const start = Math.max(0, Math.floor(scrollTop / size));
        const end = Math.min(this.options.count, Math.ceil((scrollTop + height) / size));
        const items = [];
        for (let index = start; index < end; index += 1) {
          items.push({ index });
        }
        return items;
      },
    };
  }
  ref.current.options = opts;
  useEffect(() => {
    const id = opts.id;
    let set = scrollListeners.get(id);
    if (!set) {
      set = new Set();
      scrollListeners.set(id, set);
    }
    const notify = () => rerender((x) => x + 1);
    set.add(notify);
    return () => {
      set.delete(notify);
      if (set.size === 0) {
        scrollListeners.delete(id);
        scrollTops.delete(id);
      }
    };
  }, [opts.id]);
  return ref.current;
}

// Zero-network MobX-shaped observable singleton keeping one identity across mutations.
const mobListeners = new Set();
let mobVer = 0;
export const mob = {
  c: 0,
  list: ["x"],
  inc() {
    this.c += 1;
    this.list.push("y" + this.c);
    mobVer += 1;
    for (const l of [...mobListeners]) l();
  },
};
export const getMob = () => mob;
export const __subscribeMob = (l) => {
  mobListeners.add(l);
  return () => mobListeners.delete(l);
};
export const __mobVersion = () => mobVer;

// Zero-network Valtio-shaped proxy + useSnapshot external store.
const V = { c: 0, o: { t: "a" } };
const vListeners = new Set();
let vSnap = { c: V.c, o: { t: V.o.t } };
export function useV() {
  return useSyncExternalStore(
    (l) => {
      vListeners.add(l);
      return () => vListeners.delete(l);
    },
    () => vSnap
  );
}
export function incV() {
  V.c += 1;
  V.o.t += "b";
  vSnap = { c: V.c, o: { t: V.o.t } };
  for (const l of [...vListeners]) l();
}

// Radix `@radix-ui/react-slot`-style `SlotTrigger` component supporting `asChild`:
// clones `aria-expanded`, `data-state`, `className`, composed `onClick`, and composed `ref`
// directly onto its single child React element.
function composeSlotRefs(...refs) {
  return (node) => {
    for (const ref of refs) {
      if (typeof ref === "function") {
        ref(node);
      } else if (ref && typeof ref === "object" && "current" in ref) {
        ref.current = node;
      }
    }
  };
}

function mergeSlotProps(slotProps, childProps) {
  const overrideProps = { ...childProps };
  for (const propName of Object.keys(childProps)) {
    const slotVal = slotProps[propName];
    const childVal = childProps[propName];
    if (/^on[A-Z]/.test(propName)) {
      if (typeof slotVal === "function" && typeof childVal === "function") {
        overrideProps[propName] = (...args) => {
          const res = childVal(...args);
          slotVal(...args);
          return res;
        };
      } else if (typeof slotVal === "function") {
        overrideProps[propName] = slotVal;
      }
    } else if (propName === "style") {
      overrideProps[propName] = { ...(slotVal ?? {}), ...(childVal ?? {}) };
    } else if (propName === "className") {
      overrideProps[propName] = [slotVal, childVal].filter(Boolean).join(" ");
    }
  }
  return { ...slotProps, ...overrideProps };
}

export function SlotTrigger({ asChild, children, onSlotClick, slotRef, className, ...rest }) {
  const [open, setOpen] = useState(false);
  const injected = {
    ...rest,
    "aria-expanded": open,
    "data-state": open ? "open" : "closed",
    className: className ?? "radix-slot-trigger",
    onClick: (ev) => {
      setOpen((prev) => !prev);
      if (typeof onSlotClick === "function") onSlotClick(ev);
    },
  };
  if (!asChild) {
    return {
      $$typeof: Symbol.for("react.transitional.element"),
      type: "button",
      key: null,
      ref: slotRef ?? null,
      props: { ...injected, ref: slotRef, children },
    };
  }
  if (!children || typeof children !== "object" || !("type" in children)) {
    return null;
  }
  const childProps = children.props ?? {};
  const childRef = childProps.ref ?? children.ref ?? null;
  const merged = mergeSlotProps(injected, childProps);
  const combinedRef =
    slotRef && childRef ? composeSlotRefs(slotRef, childRef) : (slotRef ?? childRef ?? undefined);
  if (combinedRef !== undefined) {
    merged.ref = combinedRef;
  }
  return {
    ...children,
    ref: combinedRef ?? null,
    props: merged,
  };
}
EOF

cat >"$crate_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
#![allow(non_snake_case, dead_code)]

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap, VecDeque},
    num::NonZeroU32,
    rc::Rc,
    sync::{
        atomic::{AtomicI32, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use mires::prelude::*;
use mires_react::prelude::*;

extern_components! {
    module = "react";
    #[js(name = "Fragment")]
    pub fn Frag(children: ReactNode);
}

extern_components! {
    module = "./host.mjs";
    #[props(html)]
    pub fn SlotTrigger(
        as_child: Option<bool>,
        on_slot_click: Option<Callback<MouseEvent>>,
        slot_ref: Option<JsValue>,
        children: ReactNode,
    );
}

js_bindings! {
    #[js(module = "./host.mjs", call = "mutate")] fn mutate(o: JsObject, n: i32);
    #[js(module = "./host.mjs", call = "useBag")] fn use_bag(n: i32) -> JsObject;
    #[js(module = "./host.mjs", call = "useStableBag")] fn use_stable_bag(n: i32) -> JsObject;
    #[js(module = "./host.mjs", call = "readBag")] fn read_bag(o: JsObject) -> i32;
    #[js(module = "./host.mjs", call = "pushTo")] fn push_to(o: JsValue, n: i32);
    #[js(module = "./host.mjs", call = "useForm")] fn use_form(o: JsValue) -> JsValue;
    #[js(module = "./host.mjs", call = "useVirt")] fn use_virt(n: i32) -> JsValue;
    #[js(module = "./host.mjs", call = "useStore")] fn use_store() -> JsValue;
    #[js(module = "./host.mjs", call = "ext")] fn ext() -> i32;
    #[js(module = "./host.mjs", call = "bump")] fn bump();
    #[js(module = "./host.mjs", call = "useTick")] fn use_tick() -> i32;
    #[js(module = "./host.mjs", call = "useReactTable")] fn use_react_table(o: JsValue) -> JsValue;
    #[js(module = "./host.mjs", call = "topts")] fn topts() -> JsValue;
    #[js(module = "./host.mjs", call = "useVirtualizer")] fn use_virtualizer(o: JsValue) -> JsValue;
    #[js(module = "./host.mjs", call = "vopts")] fn vopts(n: i32, id: &str) -> JsValue;
    #[js(module = "./host.mjs", call = "scroll")] fn scroll(id: &str);
    #[js(module = "./host.mjs", call = "getMob")] fn get_mob() -> JsValue;
    #[js(module = "./host.mjs", call = "useV")] fn use_v() -> JsValue;
    #[js(module = "./host.mjs", call = "incV")] fn inc_v();
    #[js(module = "react", call = "useRef")] fn js_use_ref(o: JsValue) -> JsValue;
}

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

/// Rust component with `#[props(html = "button")] rest: RestProps` invoked directly under a
/// Radix `Slot`-style wrapper (`<SlotTrigger as_child>`) in `rsx!`.
#[component]
pub fn SlotRustBtn(
    label: String,
    on_local_click: Callback<String>,
    #[props(html = "button")] rest: RestProps,
) -> Element {
    let click_label = label.clone();
    let merged = rest
        .merge_class("inner-btn")
        .compose_event("onClick", move |_ev: MouseEvent| {
            on_local_click.emit(click_label.clone());
        });
    rsx! {
        <button {...merged} type="button">
            {label}
        </button>
    }
}

/// Renders `<SlotTrigger as_child><SlotRustBtn .../></SlotTrigger>` directly in `rsx!`.
#[component(export)]
pub fn SlotAsChildHost(
    label: String,
    on_caller_click: Callback<MouseEvent>,
    on_slot_click: Callback<MouseEvent>,
    on_local_click: Callback<String>,
    slot_ref: JsValue,
    child_ref: JsValue,
) -> Element {
    rsx! {
        <SlotTrigger
            as_child={true}
            class="slot-trigger"
            slot_ref={slot_ref}
            on_slot_click={on_slot_click}
        >
            <SlotRustBtn
                label={label}
                on_local_click={on_local_click}
                class="caller-btn"
                data-testid="slot-rust-btn"
                on_click={on_caller_click}
                node_ref={child_ref}
            />
        </SlotTrigger>
    }
}

/// Non-`RestProps` stateful Rust component invoked under `<SlotTrigger as_child>` to verify the
/// dev-only `console.warn` dropped-props diagnostic (and zero warnings in release builds).
#[component]
pub fn NonRestSlotBtn(label: String) -> Element {
    let (renders, _) = use_state(|| 0_i32);
    let text = format!("{label}:{}", renders.get());
    rsx! {
        <button type="button" data-testid="non-rest-slot-btn">
            {text}
        </button>
    }
}

/// Renders `<SlotTrigger as_child><NonRestSlotBtn .../></SlotTrigger>` directly in `rsx!`.
#[component(export)]
pub fn SlotDroppedPropsHost(label: String) -> Element {
    rsx! {
        <SlotTrigger as_child={true} class="slot-dropped">
            <NonRestSlotBtn label={label} />
        </SlotTrigger>
    }
}

macro_rules! parity_case {
    ($name:ident, |$n:ident| $body:expr) => {
        #[component(export)]
        pub fn $name() -> Element {
            let (st, set_n) = use_state(|| 0_i32);
            let $n = st.get();
            let inner = $body;
            rsx! {
                <section>
                    <button type="button" on_click={move |_| set_n.update(|x| *x + 1)}>"+"</button>
                    {inner}
                </section>
            }
        }
    };
}

// Comprehensive reactive-mutation & freeze parity matrix (dev vs release-speed vs release-size).
parity_case!(Plain, |n| rsx! { <p id="x">{n}</p> });
parity_case!(SpreadStatic, |n| rsx! { <p {...js!({ id: "x" })}>{n}</p> });
parity_case!(SpreadDynAttr, |n| rsx! { <p {...js!({ title: #{n} })}>{format!("t{n}")}</p> });
parity_case!(SpreadNested, |n| rsx! { <div {...js!({ id: "x" })}><b><i>{n}</i></b></div> });
parity_case!(SpreadTwice, |n| rsx! { <p {...js!({ id: "a" })} data-n={n} {...js!({ lang: "en" })}>"z"</p> });
parity_case!(SpreadExtern, |n| rsx! { <Frag {...js!({})}>{n}</Frag> });
parity_case!(SpreadHandler, |n| {
    let (o, set_o) = use_state(|| -1_i32);
    rsx! {
        <div>
            <button type="button" class="inner" {...js!({ id: "h" })} on_click={move |_| set_o.set(n)}>"cap"</button>
            <output>{o.get()}</output>
        </div>
    }
});
parity_case!(SpreadForm, |n| rsx! { <form {...js!({ id: "f" })}><input name="q" read_only value={n.to_string()} /><output>{n}</output></form> });
parity_case!(SpreadCond, |n| if n % 2 == 0 { rsx! { <p {...js!({ id: "even" })}>{n}</p> } } else { rsx! { <b {...js!({ id: "odd" })}>{n}</b> } });
parity_case!(SpreadLoop, |n| rsx! { <ul>{(0..=n).map(|i| rsx! { <li key={i} {...js!({ lang: "en" })}>{i * n}</li> }).collect::<Vec<_>>()}</ul> });
parity_case!(Attrs12, |n| rsx! { <p id="x" class="c" lang="en" dir="ltr" role="note" data-a="1" data-b="2" data-c="3" data-d="4" data-e="5" data-f="6" data-g="7">{n}</p> });
parity_case!(Attrs14, |n| rsx! { <p id="x" class="c" lang="en" dir="ltr" role="note" data-a="1" data-b="2" data-c="3" data-d="4" data-e="5" data-f="6" data-g="7" data-h="8" title={format!("t{n}")}>{n}</p> });
parity_case!(Kids17, |n| rsx! { <p><i>"1"</i><i>"2"</i><i>"3"</i><i>"4"</i><i>"5"</i><i>"6"</i><i>"7"</i><i>"8"</i><i>"9"</i><i>"a"</i><i>"b"</i><i>"c"</i><i>"d"</i><i>"e"</i><i>"f"</i><i>"g"</i><i>{n}</i></p> });
parity_case!(ObjSet, |n| { let o = JsObject::new(); o.set("id", "x"); o.set("title", n); rsx! { <p {...o}>"o"</p> } });
parity_case!(ObjHostMutate, |n| { let o = JsObject::new(); mutate(o, n); rsx! { <p {...o}>"m"</p> } });
parity_case!(ObjHostMutateRead, |n| { let o = js!({ k: 1 }); let o: JsObject = JsObject::from_value_unchecked(o); mutate(o, n); rsx! { <p>{read_bag(o)}</p> } });
parity_case!(ObjRawEl, |n| { let o = JsObject::new(); o.set("children", n); create_element_raw("p", o) });
parity_case!(ObjMutAfter, |n| { let o = JsObject::new(); let e = rsx! { <p {...o}>"a"</p> }; o.set("title", n); rsx! { <div {...o}>{e}</div> } });
parity_case!(ArrPush, |n| { let a = js!([1, 2]); push_to(a, n); ReactNode::from_value(a).into_react_node_el() });
parity_case!(HookBag, |n| { let b = use_bag(n); rsx! { <p {...b}>{read_bag(b)}</p> } });
parity_case!(HookStableBag, |n| { let b = use_stable_bag(n); rsx! { <p>{read_bag(b)}</p> } });
parity_case!(StyleDyn, |n| rsx! { <p style={Style::new().set("width", format!("{n}px")).set("color", "red")}>"s"</p> });
parity_case!(StyleObj, |n| { let s = JsObject::new(); mutate(s, n); s.set("height", format!("{n}px").as_str()); rsx! { <p style={Style::from_object(s)}>"s"</p> } });
parity_case!(RustMut, |n| { let mut v = vec![1, 2]; v.push(n); v[0] += n; rsx! { <p>{format!("{v:?}")}</p> } });
parity_case!(HelperEl, |n| helper(js!({ id: "x" }), n));
parity_case!(ChildComp, |n| rsx! { <Child n={n} tag="t" /> });
parity_case!(RestUse, |n| rsx! { <Resty label="L" title={format!("t{n}")} aria-label="al" data-n={n}>{n}</Resty> });
parity_case!(RestWith, |n| { let r = RestProps::new().with("title", n); r.set("lang", "en"); rsx! { <Resty label="W" {...r} /> } });
parity_case!(CloneOpt, |n| { let cb: Option<Callback<MouseEvent>> = None; rsx! { <button type="button" class="z" on_click={cb} {...js!({ id: "x" })}>{n}</button> } });
parity_case!(RhfWatch, |n| { let f = use_form(js!({ defaultValues: { q: "a" } })); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| { js!(#{f}.setValue("q", #{f}.getValues("q") + "z")); }}>"w"</button><output>{js!(#{f}.watch("q"))}</output></div> } });
parity_case!(RhfState, |n| { let f = use_form(js!({ defaultValues: { q: "" } })); let _ = n; rsx! { <form><input {...js!(#{f}.register("q", { required: "req" }))} /><button type="button" class="inner" on_click={move |_| { js!(#{f}.trigger()); }}>"v"</button><output>{js!(#{f}.formState.errors.q?.message ?? "none")}</output><i>{js!(String(#{f}.formState.isDirty))}</i></form> } });
parity_case!(Virt, |n| { let v = use_virt(n); rsx! { <ul>{js!(#{v}.getTotalSize())}"/"{js!(#{v}.options.count)}</ul> } });
parity_case!(Store, |n| { let s = use_store(); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| { js!(#{s}.inc()); }}>"i"</button><p>{js!(#{s}.items.length)}":"{js!(#{s}.items.join(","))}</p></div> } });
parity_case!(ExtRead, |n| { let t = use_tick(); let _ = (n, t); rsx! { <div><button type="button" class="inner" on_click={|_| bump()}>"b"</button><p>{ext()}</p></div> } });
parity_case!(Input, |n| { let (v, set_v) = use_state(|| String::from("a")); let _ = n; rsx! { <div><input value={v.get()} on_change={move |e: ChangeEvent| set_v.set(e.target_value())} {...js!({ name: "q" })} /><button type="button" class="inner" on_click={move |_| set_v.update(|s| format!("{s}b"))}>"t"</button><output>{v.get()}</output></div> } });
parity_case!(Reducer, |n| { let (s, d) = use_reducer(|s: &Vec<i32>, a: &i32| { let mut v = s.clone(); v.push(*a); v }, || vec![0]); rsx! { <div {...js!({ id: "r" })}><button type="button" class="inner" on_click={move |_| d.dispatch(n)}>"d"</button><output>{format!("{:?}", s.get())}</output></div> } });
parity_case!(CallbackChild, |n| { let (o, set_o) = use_state(|| -1); let cb = use_callback(move |x: i32| set_o.set(x + n), n); rsx! { <div><Kid n={n} on_pick={cb} /><output>{o.get()}</output></div> } });
parity_case!(MemoVal, |n| { let m = use_memo(move || (0..=n).map(|x| x * 2).collect::<Vec<_>>(), n); let e = use_memo(move || n / 2, n); rsx! { <p {...js!({ lang: "en" })}>{format!("{:?}", m.get())}{e.get()}</p> } });
parity_case!(MapMut, |n| { let mut h: HashMap<String, i32> = HashMap::new(); for i in 0..=n { *h.entry(format!("k{}", i % 2)).or_default() += i; } let mut k: Vec<_> = h.into_iter().collect(); k.sort(); rsx! { <p {...js!({ lang: "en" })}>{format!("{k:?}")}</p> } });
parity_case!(RcCell, |n| { let r = Rc::new(RefCell::new(String::new())); let r2 = r.clone(); for i in 0..=n { r2.borrow_mut().push_str(&i.to_string()); } rsx! { <p {...js!({ title: #{r.borrow().as_str()} })}>{r.borrow().clone()}</p> } });
parity_case!(ObjArr, |n| { let mut a = JsArray::<JsValue>::new(); for i in 0..=n { a.push(js!(#{i} + "")); } let o = JsObject::new(); o.set("children", a.as_value()); o.set("data-n", n); rsx! { <p {...o} /> } });
parity_case!(Effect, |n| { let (e, set_e) = use_state(|| 0); use_effect(move || set_e.set(n * 10), n); rsx! { <p {...js!({ lang: "en" })}>{e.get()}</p> } });
parity_case!(Attrs13Handler, |n| { let (o, set_o) = use_state(|| -1); rsx! { <div><button type="button" class="inner" id="x" lang="en" dir="ltr" role="button" data-a="1" data-b="2" data-c="3" data-d="4" data-e="5" data-f="6" data-g="7" on_click={move |_| set_o.set(n)}>"h"</button><output>{o.get()}</output></div> } });
parity_case!(CondObj, |n| { let o = JsObject::new(); if n > 1 { o.set("title", "big"); } else { o.set("lang", "en"); } let p = if n % 2 == 0 { o } else { js!({ id: "odd" }).read::<JsObject>() }; rsx! { <p {...p}>"c"</p> } });
parity_case!(Deep, |n| rsx! { <div {...js!({ id: "a" })}><div {...js!({ id: "b" })}><Wrap><b {...js!({ id: "c" })}>{n}</b></Wrap></div></div> });
parity_case!(Fragm, |n| rsx! { <><i {...js!({ id: "a" })}>{n}</i><i>"s"</i></> });
parity_case!(StyleCond, |n| rsx! { <p style={Style::new().set_if(n > 1, "color", "red").set("opacity", if n > 0 { "1" } else { "0.5" })} class={classes!("a", if n > 0 { "b" } else { "c" })}>"s"</p> });

#[inline(never)]
fn helper(o: JsValue, n: i32) -> Element {
    rsx! { <p {...o}><b>{n}</b></p> }
}

trait NodeEl {
    fn into_react_node_el(self) -> Element;
}

impl NodeEl for ReactNode {
    fn into_react_node_el(self) -> Element {
        rsx! { <p>{self}</p> }
    }
}

#[component]
pub fn Child(n: i32, tag: String) -> Element {
    rsx! { <p {...js!({ id: "c" })}>{tag}{n}</p> }
}

#[component]
pub fn Resty(
    label: String,
    #[prop(default = ReactNode::empty())] children: ReactNode,
    #[props(html = "button")] rest: RestProps,
) -> Element {
    rsx! { <button type="button" class="r" {...rest}>{label}{children}</button> }
}

#[component]
pub fn Kid(n: i32, on_pick: Callback<i32>) -> Element {
    rsx! { <button type="button" class="inner" {...js!({ id: "k" })} on_click={move |_| on_pick.emit(100 * n)}>{n}</button> }
}

#[component]
pub fn Wrap(children: ReactNode) -> Element {
    rsx! { <span {...js!({ id: "w" })}>{children}</span> }
}

#[component(export)]
pub fn SharedRc() -> Element {
    let (n, set_n) = use_state(|| 0_i32);
    let log = use_ref(|| Rc::new(RefCell::new(Vec::<i32>::new())));
    let l = log.with_mut(|r| r.clone());
    l.borrow_mut().push(n.get());
    let s = format!("{:?}", l.borrow());
    rsx! {
        <section>
            <button type="button" on_click={move |_| set_n.update(|x| *x + 1)}>"+"</button>
            <p {...js!({ id: "x" })}>{s}</p>
        </section>
    }
}

#[component(export, no_memo)]
pub fn NoMemo() -> Element {
    let (n, set_n) = use_state(|| 0_i32);
    rsx! {
        <section>
            <button type="button" on_click={move |_| set_n.update(|x| *x + 1)}>"+"</button>
            <p {...js!({ id: "x" })}>{n.get()}</p>
        </section>
    }
}

// --- `refs` parity suite (18 components): use_ref reads/writes across renders, custom hooks, and effects.
fn use_previous(v: i32) -> i32 {
    let r = use_ref(|| -1);
    let p = r.get();
    use_effect(move || r.set(v), v);
    p
}
fn use_previous_ref(v: i32) -> i32 {
    let r = use_ref(|| -1);
    let p = r.with_ref(|x| *x);
    use_effect(move || r.set(v), v);
    p
}
#[derive(Clone, Copy)]
pub struct RefPair {
    a: i32,
    b: f64,
}
parity_case!(PrevHookGet, |n| { let p = use_previous(n); rsx! { <p>{n}" was "{p}</p> } });
parity_case!(PrevHookWith, |n| { let p = use_previous_ref(n); rsx! { <p>{n}" was "{p}</p> } });
parity_case!(PrevInlineGet, |n| { let r = use_ref(|| -1); let p = r.get(); use_effect(move || r.set(n), n); rsx! { <p>{n}" was "{p}</p> } });
parity_case!(PrevInlineJsx, |n| { let r = use_ref(|| -1); use_effect(move || r.set(n), n); rsx! { <p>{n}" was "{r.get()}</p> } });
parity_case!(RenderCount, |n| { let r = use_ref(|| 0); r.with_mut(|x| *x += 1); rsx! { <p>{n}" renders "{r.get()}</p> } });
parity_case!(HI32, |n| { let r = use_ref(|| 0); rsx! { <div><button type="button" class="inner" on_click={move |_| r.set(n)}>"h"</button><p>{n}"/"{r.get()}</p></div> } });
parity_case!(HF64, |n| { let r = use_ref(|| 0.5_f64); rsx! { <div><button type="button" class="inner" on_click={move |_| r.set(n as f64 + 0.25)}>"h"</button><p>{n}"/"{r.get()}</p></div> } });
parity_case!(HString, |n| { let r = use_ref(|| String::from("s")); rsx! { <div><button type="button" class="inner" on_click={move |_| r.set(format!("s{n}"))}>"h"</button><p>{n}"/"{r.get()}</p></div> } });
parity_case!(HStringMut, |n| { let r = use_ref(String::new); rsx! { <div><button type="button" class="inner" on_click={move |_| r.with_mut(|s| s.push('x'))}>"h"</button><p>{n}"/"{r.with_ref(|s| s.clone())}</p></div> } });
parity_case!(HVecLen, |n| { let r = use_ref(Vec::<i32>::new); rsx! { <div><button type="button" class="inner" on_click={move |_| r.with_mut(|v| v.push(n))}>"h"</button><p>{n}"/"{r.with_ref(|v| v.len() as i32)}</p></div> } });
parity_case!(HStruct, |n| { let r = use_ref(|| RefPair { a: 0, b: 0.0 }); rsx! { <div><button type="button" class="inner" on_click={move |_| r.set(RefPair { a: n, b: 1.5 })}>"h"</button><p>{n}"/"{r.with_ref(|p| p.a)}{r.get().b}</p></div> } });
parity_case!(HOpt, |n| { let r = use_ref(|| None::<i32>); rsx! { <div><button type="button" class="inner" on_click={move |_| r.set(Some(n))}>"h"</button><p>{n}"/"{r.get().unwrap_or(-1)}</p></div> } });
parity_case!(HBool, |n| { let r = use_ref(|| false); rsx! { <div><button type="button" class="inner" on_click={move |_| r.set(true)}>"h"</button><p>{n}"/"{if r.get() { "yes" } else { "no" }}</p></div> } });
parity_case!(HRc, |n| { let r = use_ref(|| Rc::new(0)); rsx! { <div><button type="button" class="inner" on_click={move |_| r.set(Rc::new(n))}>"h"</button><p>{n}"/"{r.with_ref(|v| **v)}</p></div> } });
parity_case!(HandlerRead, |n| { let r = use_ref(|| 0); let (o, set_o) = use_state(|| -1); rsx! { <div><button type="button" class="inner" on_click={move |_| { r.set(r.get() + n); set_o.set(r.get()); }}>"h"</button><p>{n}"/"{o.get()}</p></div> } });
parity_case!(RcFull, |n| { let (r, set_r) = use_state(|| Rc::new(1)); let old = use_ref(|| Rc::new(1)); let same = old.with_ref(|o| Rc::ptr_eq(o, &r.get())); let (o2, cur) = (old.clone(), r.get()); use_effect(move || o2.set(cur.clone()), n); rsx! { <div><button type="button" class="inner" on_click={move |_| set_r.update(|x| Rc::new(**x))}>"r"</button><output>{n}{format!("{same}")}</output></div> } });
parity_case!(RcNoPtrEq, |n| { let (r, set_r) = use_state(|| Rc::new(1)); let old = use_ref(|| Rc::new(1)); let (o2, cur) = (old.clone(), r.get()); use_effect(move || o2.set(cur.clone()), n); rsx! { <div><button type="button" class="inner" on_click={move |_| set_r.update(|x| Rc::new(**x))}>"r"</button><output>{n}</output></div> } });
parity_case!(RcUpdateOnly, |n| { let (r, set_r) = use_state(|| Rc::new(1)); let v = r.get(); rsx! { <div><button type="button" class="inner" on_click={move |_| set_r.update(|x| Rc::new(**x + 1))}>"r"</button><output>{n}{*v}</output></div> } });

// --- `rcbox` parity suite (7 exported functions): HostBox<Rc/Arc> strong_count, CoW, and Drop semantics.
thread_local! {
    static RCBOX_DROP_LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}
#[derive(Clone)]
struct RcBoxDoc {
    items: Rc<Vec<i32>>,
    name: String,
}
struct RcBoxDrop(i32);
impl Drop for RcBoxDrop {
    fn drop(&mut self) {
        RCBOX_DROP_LOG.with(|l| l.borrow_mut().push(format!("drop{}", self.0)));
    }
}
#[js_export(name = "rcbox_count")]
pub fn rcbox_count() -> String {
    let a = HostBox::new(Rc::new(1));
    let x = a.get_cloned();
    let c = Rc::strong_count(&x);
    drop(x);
    format!("{c} then {}", a.with_ref(|r| Rc::strong_count(r)))
}
#[js_export(name = "rcbox_draft")]
pub fn rcbox_draft() -> String {
    let saved = HostBox::new(Rc::new(vec![1, 2]));
    let mut draft = saved.get_cloned();
    Rc::make_mut(&mut draft).push(99);
    format!("draft {:?}, saved {:?}", draft, saved.get_cloned())
}
#[js_export(name = "rcbox_draft_struct")]
pub fn rcbox_draft_struct() -> String {
    let saved = HostBox::new(RcBoxDoc {
        items: Rc::new(vec![1, 2]),
        name: "a".into(),
    });
    let mut d = saved.get_cloned();
    Rc::make_mut(&mut d.items).push(99);
    d.name.push('!');
    format!(
        "draft {:?} {}, saved {}",
        d.items,
        d.name,
        saved.with_ref(|s| format!("{:?} {}", s.items, s.name))
    )
}
#[js_export(name = "rcbox_get_mut_shared")]
pub fn rcbox_get_mut_shared() -> String {
    let saved = HostBox::new(Rc::new(5));
    let mut d = saved.get_cloned();
    let got = Rc::get_mut(&mut d).is_some();
    format!("get_mut on a shared Rc returned Some: {got}")
}
#[js_export(name = "rcbox_early_drop")]
pub fn rcbox_early_drop() -> String {
    RCBOX_DROP_LOG.with(|l| l.borrow_mut().clear());
    let a = HostBox::new(Rc::new(RcBoxDrop(7)));
    let v = a.get_cloned().0;
    let r = format!(
        "value {v}, dropped while still stored: {:?}",
        RCBOX_DROP_LOG.with(|l| l.borrow().clone())
    );
    let _ = a.with_ref(|x| x.0);
    r
}
#[js_export(name = "rcbox_arc")]
pub fn rcbox_arc() -> String {
    let saved = HostBox::new(Arc::new(vec![1]));
    let mut d = saved.get_cloned();
    Arc::make_mut(&mut d).push(9);
    format!("draft {:?}, saved {:?}", d, saved.get_cloned())
}
#[js_export(name = "rcbox_unwrap_shared")]
pub fn rcbox_unwrap_shared() -> String {
    let saved = HostBox::new(Rc::new(5));
    format!(
        "try_unwrap on a shared Rc is_ok: {}",
        Rc::try_unwrap(saved.get_cloned()).is_ok()
    )
}

// --- `memo3` parity suite (28 components): mutable-identity library patterns + Rc/Arc interior mutability.
#[derive(Clone, PartialEq, Debug)]
pub struct Item {
    id: i32,
    name: Rc<str>,
    tags: Rc<Vec<String>>,
}
#[derive(Clone)]
pub struct Shared {
    v: Rc<Vec<i32>>,
    hits: Rc<Cell<i32>>,
}
parity_case!(TanTable, |n| { let t = use_react_table(topts()); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| { js!(#{t}.getColumn("a").toggleSorting()); }}>"sort"</button><output>{js!(#{t}.getRowModel().rows.map((r) => r.original.n).join(","))}</output></div> } });
parity_case!(TanTableFilter, |n| { let t = use_react_table(topts()); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| { js!(#{t}.getColumn("n").setFilterValue("a")); }}>"f"</button><output {...js!({ lang: "en" })}>{js!(#{t}.getRowModel().rows.length)}{js!(#{t}.getState().columnFilters.length)}</output></div> } });
parity_case!(TanTableProp, |n| { let t = use_react_table(topts()); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| { js!(#{t}.getColumn("a").toggleSorting()); }}>"sort"</button><TBody table={t} /></div> } });
parity_case!(TanVirtCount, |n| { let v = use_virtualizer(vopts(n + 5, "vc")); rsx! { <div id="vc" style={Style::new().set("height", "50px").set("overflow", "auto")}><p>{js!(#{v}.getTotalSize())}</p></div> } });
parity_case!(TanVirtScroll, |n| { let v = use_virtualizer(vopts(100, "vs")); let _ = n; rsx! { <div><button type="button" class="inner" on_click={|_| scroll("vs")}>"s"</button><div id="vs" style={Style::new().set("height", "50px").set("overflow", "auto")}><div style={Style::new().set("height", "1000px")}>{js!(#{v}.getVirtualItems().map((i) => i.index).join(","))}</div></div></div> } });
parity_case!(MobView, |n| { let m = get_mob(); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| { js!(#{m}.inc()); }}>"m"</button><output>{js!(#{m}.c)}":"{js!(#{m}.list.join(","))}</output></div> } });
parity_case!(Valtio, |n| { let v = use_v(); let _ = n; rsx! { <div><button type="button" class="inner" on_click={|_| inc_v()}>"v"</button><output>{js!(#{v}.c)}{js!(#{v}.o.t)}</output></div> } });
parity_case!(RhfErrors, |n| { let f = use_form(js!({ defaultValues: { q: "" }, mode: "onChange" })); let _ = n; rsx! { <form><input {...js!(#{f}.register("q", { required: "need" }))} /><button type="button" class="inner" on_click={move |_| { js!(#{f}.setValue("q", #{f}.getValues("q") ? "" : "x", { shouldValidate: true, shouldDirty: true })); }}>"v"</button><output>{js!(#{f}.formState.isDirty ? "dirty" : "clean")}"|"{js!((#{f}.formState.errors.q || {}).message || "none")}</output></form> } });
parity_case!(RcMakeMutState, |n| { let (r, set_r) = use_state(|| Rc::new(vec![0])); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| set_r.update(|r| { let mut r = r.clone(); Rc::make_mut(&mut r).push(1); r })}>"r"</button><output>{format!("{:?}", r.get())}</output></div> } });
parity_case!(RcRefMakeMut, |n| { let r = use_ref(|| Rc::new(vec![0])); let r2 = r.clone(); let cur = r.get(); rsx! { <div><button type="button" class="inner" on_click={move |_| r2.with_mut(|v| Rc::make_mut(v).push(7))}>"r"</button><output>{n}{format!("{cur:?}")}</output></div> } });
parity_case!(RcRefGetMut, |n| { let r = use_ref(|| Rc::new(vec![0])); let r2 = r.clone(); rsx! { <div><button type="button" class="inner" on_click={move |_| r2.with_mut(|v| { if let Some(v) = Rc::get_mut(v) { v.push(9); } })}>"r"</button><output>{n}{r.with_ref(|v| format!("{v:?}"))}</output></div> } });
parity_case!(RcRenderMut, |n| { let mut rc = Rc::new(Vec::new()); for i in 0..=n { Rc::make_mut(&mut rc).push(i); } let keep = rc.clone(); rsx! { <RcList v={keep} /> } });
parity_case!(RcPropFresh, |n| { let rc = Rc::new(vec![n, n / 2]); rsx! { <RcList v={rc} /> } });
parity_case!(RcPropStable, |n| { let (r, _) = use_state(|| Rc::new(vec![1, 2])); rsx! { <div><RcList v={r.get()} /><i>{n}</i></div> } });
parity_case!(RcCellState, |n| { let (r, _) = use_state(|| Rc::new(Cell::new(0))); let c = r.get(); c.set(c.get() + n); rsx! { <p {...js!({ lang: "en" })}>{c.get()}</p> } });
parity_case!(RcRefCellVec, |n| { let (r, _) = use_state(|| Rc::new(RefCell::new(vec![0]))); let c = r.get(); if n > 0 { c.borrow_mut().push(n); } let s = format!("{:?}", c.borrow()); rsx! { <p>{s}</p> } });
parity_case!(RcStr, |n| { let (r, set_r) = use_state(|| Rc::<str>::from("a")); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| set_r.update(|s| Rc::from(format!("{s}b")))}>"r"</button><output>{r.get().to_string()}</output></div> } });
parity_case!(RcF64, |n| { let x: Rc<f64> = Rc::new(if n % 2 == 0 { 0.0 } else { -0.0 }); let y = Rc::new(if n > 1 { f64::NAN } else { 1.5 }); rsx! { <p>{format!("{:?} {:?}", x, y)}</p> } });
parity_case!(RcItem, |n| { let it = Item { id: n / 2, name: Rc::from(format!("n{}", n / 2)), tags: Rc::new(vec![format!("t{n}")]) }; rsx! { <ItemView item={it.clone()} opt={if n > 1 { Some(it.tags.clone()) } else { None }} /> } });
parity_case!(RcShared, |n| { let (sh, _) = use_state(|| Shared { v: Rc::new(vec![1]), hits: Rc::new(Cell::new(0)) }); let sh = sh.get(); sh.hits.set(sh.hits.get() + 1); let s2 = Shared { v: Rc::new(vec![n]), hits: sh.hits.clone() }; rsx! { <p>{format!("{:?} {:?} {}", sh.v, s2.v, s2.hits.get() > 0)}</p> } });
parity_case!(RcTryUnwrap, |n| { let rc = Rc::new(vec![n]); let v = Rc::try_unwrap(rc).unwrap_or_default(); rsx! { <p>{v[0]}</p> } });
parity_case!(RcPtrEq, |n| { let (r, set_r) = use_state(|| Rc::new(1)); let old = use_ref(|| Rc::new(1)); let same = old.with_ref(|o| Rc::ptr_eq(o, &r.get())); let (o2, cur) = (old.clone(), r.get()); let _ = n; use_effect(move || o2.set(cur.clone()), n); rsx! { <div><button type="button" class="inner" on_click={move |_| set_r.update(|x| Rc::new(**x))}>"r"</button><output>{n}{same}</output></div> } });
parity_case!(ArcAtomic, |n| { let (r, _) = use_state(|| Arc::new(AtomicI32::new(0))); let c = r.get(); if n > 0 { c.fetch_add(n, Ordering::SeqCst); } let v = c.load(Ordering::SeqCst); rsx! { <p {...js!({ lang: "en" })}>{v}</p> } });
parity_case!(ArcMutex, |n| { let (r, _) = use_state(|| Arc::new(Mutex::new(BTreeMap::new()))); let c = r.get(); c.lock().unwrap().insert(n, n * n); let s = format!("{:?}", c.lock().unwrap()); rsx! { <p>{s}</p> } });
parity_case!(RcCtx, |n| { let rc = Rc::new(vec![n]); rsx! { <RcList2 v={rc.clone()} n={rc.len() as i32 + n} /> } });
parity_case!(RcHandler, |n| { let (o, set_o) = use_state(|| -1); let rc = Rc::new(vec![n * 10]); rsx! { <div><button type="button" class="inner" on_click={move |_| set_o.set(rc[0])}>"h"</button><output>{o.get()}</output></div> } });
parity_case!(RcVecRc, |n| { let (r, set_r) = use_state(|| Rc::new(vec![Rc::<str>::from("a")])); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| set_r.update(|r| { let mut v = (**r).clone(); v.push(Rc::from("z")); Rc::new(v) })}>"r"</button><ul>{r.get().iter().enumerate().map(|(i, s)| rsx! { <li key={i as i32}>{s.to_string()}</li> }).collect::<Vec<_>>()}</ul></div> } });
parity_case!(RcUnsized, |n| { let d: Rc<dyn Fn(i32) -> i32> = Rc::new(move |x| x + n); let s: Rc<[i32]> = Rc::from(vec![n, 1]); rsx! { <p>{d(1)}{format!("{s:?}")}</p> } });

#[component]
pub fn RcList(v: Rc<Vec<i32>>) -> Element {
    rsx! { <ul {...js!({ lang: "en" })}>{v.iter().map(|x| rsx! { <li key={*x}>{*x}</li> }).collect::<Vec<_>>()}</ul> }
}

#[component]
pub fn RcList2(v: Rc<Vec<i32>>, n: i32) -> Element {
    rsx! { <p>{format!("{v:?}")}{n}</p> }
}

#[component]
pub fn ItemView(item: Item, #[prop(default)] opt: Option<Rc<Vec<String>>>) -> Element {
    rsx! { <p title={item.name.to_string()}>{item.id}{item.tags.join(",")}{opt.map(|o| o.len() as i32).unwrap_or(-1)}</p> }
}

#[component]
pub fn TBody(table: JsValue) -> Element {
    rsx! { <output>{js!(#{table}.getRowModel().rows.map((r) => r.original.n).join(","))}</output> }
}

// --- `refs2` parity suite (48 components): refs behind structs/enums/maps/dyn/fn-ptrs/components,
//     direct `HostBox` in state/memo/Rc/TLS, raw JS `useRef`, and interior mutability in `State`/`Memo`/TLS/statics.
macro_rules! show_ref_case {
    ($n:expr, $h:expr, $v:expr) => {{
        let h = $h;
        let v = $v;
        let n = $n;
        rsx! { <div><button type="button" class="inner" on_click={move |_| h()}>"h"</button><p>{n}"/"{v}</p></div> }
    }};
}

#[derive(Clone, Copy)]
pub struct Ctl {
    r: Ref<i32>,
    label: i32,
}
impl Ctl {
    fn read(&self) -> i32 {
        self.r.with_ref(|x| *x) + self.label
    }
    fn bump(&self) {
        self.r.with_mut(|x| *x += 1)
    }
}
fn use_ctl() -> Ctl {
    let r = use_ref(|| 0);
    Ctl { r, label: 100 }
}
parity_case!(RefStruct, |n| { let c = use_ctl(); show_ref_case!(n, move || c.bump(), c.r.with_ref(|x| *x)) });
parity_case!(RefStructMethod, |n| { let c = use_ctl(); show_ref_case!(n, move || c.bump(), c.read()) });
parity_case!(RefOption, |n| { let r = use_ref(|| 0); let o = if n >= 0 { Some(r) } else { None }; show_ref_case!(n, move || r.set(n + 1), o.as_ref().map(|r| r.with_ref(|x| *x)).unwrap_or(-1)) });
parity_case!(RefVec, |n| { let a = use_ref(|| 0); let b = use_ref(|| 0); let v = vec![a, b]; show_ref_case!(n, move || { a.set(n + 1); b.set(10) }, v.iter().map(|r| r.with_ref(|x| *x)).sum::<i32>()) });
parity_case!(RefArray, |n| { let a = use_ref(|| 0); let b = use_ref(|| 0); let v = [a, b]; show_ref_case!(n, move || { a.set(n + 1); b.set(10) }, v[(n % 2) as usize].with_ref(|x| *x)) });
parity_case!(RefMap, |n| { let a = use_ref(|| 0); let mut m = BTreeMap::new(); m.insert(1, a); show_ref_case!(n, move || a.set(n + 1), m[&1].with_ref(|x| *x)) });
parity_case!(RefHashMap, |n| { let a = use_ref(|| 0); let mut m = HashMap::new(); m.insert("k", a); show_ref_case!(n, move || a.set(n + 1), m.get("k").map(|r| r.with_ref(|x| *x)).unwrap_or(-1)) });
fn use_pair() -> (i32, Ref<i32>) {
    let r = use_ref(|| 0);
    (7, r)
}
parity_case!(RefTuple, |n| { let (k, r) = use_pair(); show_ref_case!(n, move || r.set(n + 1), r.with_ref(|x| *x) + k) });
trait Src {
    fn read(&self) -> i32;
}
struct RS(Ref<i32>);
impl Src for RS {
    fn read(&self) -> i32 {
        self.0.with_ref(|x| *x)
    }
}
parity_case!(RefDyn, |n| { let r = use_ref(|| 0); let d: Box<dyn Src> = Box::new(RS(r)); show_ref_case!(n, move || r.set(n + 1), d.read()) });
#[inline(never)]
fn read_it(r: &Ref<i32>) -> i32 {
    r.with_ref(|x| *x)
}
parity_case!(RefFnPtr, |n| { let r = use_ref(|| 0); let f: fn(&Ref<i32>) -> i32 = std::hint::black_box(read_it); show_ref_case!(n, move || r.set(n + 1), f(&r)) });
parity_case!(RefRcClosure, |n| { let r = use_ref(|| 0); let f: Rc<dyn Fn() -> i32> = Rc::new(move || r.with_ref(|x| *x)); show_ref_case!(n, move || r.set(n + 1), f()) });
#[inline(never)]
fn d1(r: &Ref<i32>, k: i32) -> i32 {
    d2(r, k + 1)
}
#[inline(never)]
fn d2(r: &Ref<i32>, k: i32) -> i32 {
    d3(r, k + 1)
}
#[inline(never)]
fn d3(r: &Ref<i32>, k: i32) -> i32 {
    d4(r, k + 1)
}
#[inline(never)]
fn d4(r: &Ref<i32>, k: i32) -> i32 {
    d5(r, k + 1)
}
#[inline(never)]
fn d5(r: &Ref<i32>, k: i32) -> i32 {
    d6(r, k + 1)
}
#[inline(never)]
fn d6(r: &Ref<i32>, k: i32) -> i32 {
    r.with_ref(|x| *x) + k
}
parity_case!(RefDeep, |n| { let r = use_ref(|| 0); show_ref_case!(n, move || r.set(n + 1), d1(&r, 0)) });
#[inline(never)]
fn rec(r: &Ref<i32>, k: i32) -> i32 {
    if k == 0 {
        r.with_ref(|x| *x)
    } else {
        rec(r, k - 1) + 1
    }
}
parity_case!(RefRec, |n| { let r = use_ref(|| 0); show_ref_case!(n, move || r.set(n + 1), rec(&r, 3)) });
#[derive(Clone, Copy)]
enum Slot {
    A(Ref<i32>),
    B(i32),
}
parity_case!(RefEnum, |n| { let r = use_ref(|| 0); let s = if n < 100 { Slot::A(r) } else { Slot::B(n) }; show_ref_case!(n, move || r.set(n + 1), match s { Slot::A(r) => r.with_ref(|x| *x), Slot::B(x) => x }) });
parity_case!(RefNested, |n| { let r = use_ref(|| 0); let q = use_ref(move || r); show_ref_case!(n, move || r.set(n + 1), q.with_ref(|q| q.with_ref(|x| *x))) });
parity_case!(RefIf, |n| { let a = use_ref(|| 0); let b = use_ref(|| 50); let q = if n % 2 == 0 { a } else { b }; show_ref_case!(n, move || { a.with_mut(|x| *x += 1); b.with_mut(|x| *x += 1) }, q.with_ref(|x| *x)) });
parity_case!(RefSwapLoop, |n| { let mut a = use_ref(|| 0); let mut b = use_ref(|| 50); let (h1, h2) = (a, b); for _ in 0..n { std::mem::swap(&mut a, &mut b); } show_ref_case!(n, move || { h1.with_mut(|x| *x += 1); h2.with_mut(|x| *x += 1) }, a.with_ref(|x| *x)) });
parity_case!(RefGate, |n| { let r = use_ref(|| 0); show_ref_case!(n, move || r.with_mut(|x| *x += 1), if r.with_ref(|x| *x > 1) { "open" } else { "shut" }) });
parity_case!(RefReplace, |n| { let r = use_ref(|| -1); let old = r.replace(n); rsx! { <p>{n}" was "{old}</p> } });
parity_case!(RefBareP, |n| { let r = use_ref(|| 0); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| r.with_mut(|x| *x += 1)}>"h"</button><p>{r.with_ref(|x| *x)}</p></div> } });
#[component]
pub fn KidRef(r: Ref<i32>) -> Element {
    rsx! { <p>{r.with_ref(|x| *x)}</p> }
}
parity_case!(RefKid, |n| { let r = use_ref(|| 0); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| r.set(n + 1)}>"h"</button><KidRef r={r} /></div> } });
#[component]
pub fn KidCtl(c: Ctl) -> Element {
    rsx! { <p>{c.read()}</p> }
}
parity_case!(RefKidStruct, |n| { let c = use_ctl(); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| c.bump()}>"h"</button><KidCtl c={c} /></div> } });
parity_case!(BoxState, |n| { let (b, _) = use_state(|| HostBox::new(0)); show_ref_case!(n, move || { b.with(|b| b.set(b.get_cloned() + 1)); }, b.with(|b| b.with_ref(|x| *x))) });
parity_case!(BoxMemo, |n| { let b = use_memo(|| HostBox::new(0), ()); show_ref_case!(n, move || { b.with(|b| b.set(n + 1)); }, b.with(|b| b.get_cloned())) });
parity_case!(BoxAlive, |n| { let (b, _) = use_state(|| HostBox::new(0)); show_ref_case!(n, move || b.with(|b| if n == 1 { b.drop_now() }), if b.with(|b| b.is_alive()) { "alive" } else { "gone" }) });
parity_case!(BoxRc, |n| { let (b, _) = use_state(|| Rc::new(HostBox::new(0))); show_ref_case!(n, move || { b.with(|b| b.set(n + 1)); }, b.with(|b| b.with_ref(|x| *x))) });
thread_local! {
    static TB: HostBox<i32> = HostBox::new(0);
    static TC: Cell<i32> = const { Cell::new(0) };
    static TV: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}
static AT: AtomicI32 = AtomicI32::new(0);
parity_case!(BoxTls, |n| show_ref_case!(n, move || { TB.with(|b| b.set(n + 1)); }, TB.with(|b| b.with_ref(|x| *x))));
parity_case!(JsRef, |n| { let r = js_use_ref(js!(0)); let r2 = r; show_ref_case!(n, move || { js!(#{r2}.current++); }, js!(#{r}.current)) });
parity_case!(StCell, |n| { let (s, _) = use_state(|| Cell::new(0)); show_ref_case!(n, move || s.with(|c| c.set(c.get() + 1)), s.with(|c| c.get())) });
parity_case!(StCellBare, |n| { let (s, _) = use_state(|| Cell::new(0)); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| s.with(|c| c.set(c.get() + 1))}>"h"</button><p>{s.with(|c| c.get())}</p></div> } });
parity_case!(StRefCell, |n| { let (s, _) = use_state(|| RefCell::new(vec![0])); show_ref_case!(n, move || s.with(|c| c.borrow_mut().push(n)), s.with(|c| c.borrow().len() as i32)) });
parity_case!(StAtomic, |n| { let (s, _) = use_state(|| AtomicI32::new(0)); show_ref_case!(n, move || { s.with(|c| c.fetch_add(1, Ordering::SeqCst)); }, s.with(|c| c.load(Ordering::SeqCst))) });
parity_case!(StMutex, |n| { let (s, _) = use_state(|| Mutex::new(0)); show_ref_case!(n, move || s.with(|c| *c.lock().unwrap() += 1), s.with(|c| *c.lock().unwrap())) });
parity_case!(StRcCell, |n| { let (s, _) = use_state(|| Rc::new(Cell::new(0))); show_ref_case!(n, move || s.with(|c| c.set(c.get() + 1)), s.with(|c| c.get())) });
parity_case!(StRcCellGet, |n| { let (s, _) = use_state(|| Rc::new(Cell::new(0))); show_ref_case!(n, move || { let c = s.get(); c.set(c.get() + 1) }, s.get().get()) });
parity_case!(StArcMutex, |n| { let (s, _) = use_state(|| Arc::new(Mutex::new(vec![0]))); show_ref_case!(n, move || s.get().lock().unwrap().push(n), s.get().lock().unwrap().len() as i32) });
pub struct CellModel {
    hits: Cell<i32>,
    name: String,
}
parity_case!(StModel, |n| { let (s, _) = use_state(|| CellModel { hits: Cell::new(0), name: "m".into() }); show_ref_case!(n, move || s.with(|m| m.hits.set(m.hits.get() + 1)), s.with(|m| format!("{}{}", m.name, m.hits.get()))) });
parity_case!(MemoCell, |n| { let m = use_memo(|| Cell::new(0), ()); show_ref_case!(n, move || m.with(|c| c.set(c.get() + 1)), m.with(|c| c.get())) });
parity_case!(MemoRcCell, |n| { let m = use_memo(|| Rc::new(RefCell::new(String::new())), ()); show_ref_case!(n, move || m.get().borrow_mut().push('x'), m.get().borrow().clone()) });
parity_case!(StCellRender, |n| { let (s, _) = use_state(|| Cell::new(0)); s.with(|c| c.set(c.get() + 1)); rsx! { <p>{n}" renders "{s.with(|c| c.get())}</p> } });
parity_case!(TlsCell, |n| { let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| TC.with(|c| c.set(c.get() + 1))}>"h"</button><p>{TC.with(|c| c.get())}</p></div> } });
parity_case!(TlsVec, |n| { let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| TV.with(|c| c.borrow_mut().push(n))}>"h"</button><p>{TV.with(|c| c.borrow().len() as i32)}</p></div> } });
parity_case!(StaticAtomic, |n| { let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| { AT.fetch_add(1, Ordering::SeqCst); }}>"h"</button><p>{AT.load(Ordering::SeqCst)}</p></div> } });
parity_case!(RefHoldsRcCell, |n| { let r = use_ref(|| Rc::new(Cell::new(0))); show_ref_case!(n, move || { let c = r.get(); c.set(c.get() + 1) }, r.get().get()) });
#[component]
pub fn KidRcCell(c: Rc<Cell<i32>>) -> Element {
    rsx! { <p>{c.get()}</p> }
}
parity_case!(KidCell, |n| { let (s, _) = use_state(|| Rc::new(Cell::new(0))); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| { let c = s.get(); c.set(c.get() + 1) }}>"h"</button><KidRcCell c={s.get()} /></div> } });
#[component]
pub fn KidRcVec(c: Rc<RefCell<Vec<i32>>>) -> Element {
    rsx! { <p>{format!("{:?}", c.borrow())}</p> }
}
parity_case!(KidVec, |n| { let (s, _) = use_state(|| Rc::new(RefCell::new(vec![0]))); rsx! { <div><button type="button" class="inner" on_click={move |_| s.get().borrow_mut().push(n)}>"h"</button><KidRcVec c={s.get()} /></div> } });
#[component]
pub fn KidArc(c: Arc<Mutex<i32>>) -> Element {
    rsx! { <p>{*c.lock().unwrap()}</p> }
}
parity_case!(KidArcMutex, |n| { let (s, _) = use_state(|| Arc::new(Mutex::new(0))); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| *s.get().lock().unwrap() += 1}>"h"</button><KidArc c={s.get()} /></div> } });
#[component]
pub fn KidState(s: State<Cell<i32>>) -> Element {
    rsx! { <p>{s.with(|c| c.get())}</p> }
}
parity_case!(KidStCell, |n| { let (s, _) = use_state(|| Cell::new(0)); let _ = n; rsx! { <div><button type="button" class="inner" on_click={move |_| s.with(|c| c.set(c.get() + 1))}>"h"</button><KidState s={s} /></div> } });

// --- `r6` parity suite (22 components): helpers reading &[Ref<T>], &[Rc<Cell<T>>], &[HostBox<T>], tuples/options/structs.
#[inline(never)] fn r6_sum(rs: &[Ref<i32>]) -> i32 { rs.iter().map(|r| r.with_ref(|x| *x)).sum() }
#[inline(never)] fn r6_sum_get(rs: &[Ref<i32>]) -> i32 { rs.iter().map(|r| r.get()).sum() }
#[inline(never)] fn r6_sum_idx(rs: &[Ref<i32>]) -> i32 { let mut t = 0; for i in 0..rs.len() { t += rs[i].with_ref(|x| *x); } t }
#[inline(never)] fn r6_sum_for(rs: &[Ref<i32>]) -> i32 { let mut t = 0; for r in rs { t += r.with_ref(|x| *x); } t }
#[inline(never)] fn r6_sum_arr(rs: &[Ref<i32>; 2]) -> i32 { rs[0].with_ref(|x| *x) + rs[1].with_ref(|x| *x) }
#[inline(never)] fn r6_sum_own(rs: [Ref<i32>; 2]) -> i32 { rs.iter().map(|r| r.with_ref(|x| *x)).sum() }
#[inline(never)] fn r6_sum_vec(rs: Vec<Ref<i32>>) -> i32 { rs.into_iter().map(|r| r.with_ref(|x| *x)).sum() }
#[inline(never)] fn r6_sum_it<'a>(rs: impl Iterator<Item = &'a Ref<i32>>) -> i32 { rs.map(|r| r.with_ref(|x| *x)).sum() }
#[inline(never)] fn r6_first(rs: &[Ref<i32>]) -> i32 { rs.first().map(|r| r.with_ref(|x| *x)).unwrap_or(-1) }
#[inline(never)] fn r6_any(rs: &[Ref<String>]) -> bool { rs.iter().any(|r| r.with_ref(|x| x.is_empty())) }
#[inline(never)] fn r6_total(rs: &[(&str, Ref<i32>)]) -> i32 { rs.iter().map(|(k, r)| k.len() as i32 + r.with_ref(|x| *x)).sum() }
#[inline(never)] fn r6_cells(rs: &[Rc<Cell<i32>>]) -> i32 { rs.iter().map(|r| r.get()).sum() }
#[inline(never)] fn r6_boxes(rs: &[HostBox<i32>]) -> i32 { rs.iter().map(|r| r.with_ref(|x| *x)).sum() }
#[inline(never)] fn r6_pair(p: &(Ref<i32>, Ref<i32>)) -> i32 { p.0.with_ref(|x| *x) + p.1.with_ref(|x| *x) }
#[inline(never)] fn r6_opt(p: Option<&Ref<i32>>) -> i32 { p.map(|r| r.with_ref(|x| *x)).unwrap_or(-1) }
struct R6S2 { a: Ref<i32>, b: [Ref<i32>; 2] }
#[inline(never)] fn r6_s2(s: &R6S2) -> i32 { s.a.with_ref(|x| *x) + r6_sum(&s.b) }
#[inline(never)] fn r6_gen_sum<T: Copy + Into<i64> + 'static>(rs: &[Ref<T>]) -> i32 { rs.iter().map(|r| r.with_ref(|x| (*x).into())).sum::<i64>() as i32 }
#[derive(Clone, Copy)] struct R6Field { name: &'static str, value: Ref<String> }
#[inline(never)] fn r6_errors(fs: &[R6Field]) -> Vec<String> { fs.iter().filter(|f| f.value.with_ref(|v| v.is_empty())).map(|f| f.name.to_string()).collect() }

parity_case!(SlIterMap, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r6_sum(&[a, b])) });
parity_case!(SlGet, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r6_sum_get(&[a, b])) });
parity_case!(SlIdx, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r6_sum_idx(&[a, b])) });
parity_case!(SlFor, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r6_sum_for(&[a, b])) });
parity_case!(SlArr, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r6_sum_arr(&[a, b])) });
parity_case!(SlOwn, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r6_sum_own([a, b])) });
parity_case!(SlVecRef, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); let v = vec![a, b]; show_ref_case!(n, move || a.set(n + 1), r6_sum(&v)) });
parity_case!(SlVecOwn, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r6_sum_vec(vec![a, b])) });
parity_case!(SlIterArg, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r6_sum_it([a, b].iter())) });
parity_case!(SlFirst, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r6_first(&[a, b])) });
parity_case!(SlOne, |n| { let a = use_ref(|| 0); show_ref_case!(n, move || a.set(n + 1), r6_sum(std::slice::from_ref(&a))) });
parity_case!(SlAny, |n| { let (a, b) = (use_ref(String::new), use_ref(|| "k".to_string())); show_ref_case!(n, move || a.with_mut(|s| s.push('x')), if r6_any(&[a, b]) { "missing" } else { "ok" }) });
parity_case!(SlTuple, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r6_total(&[("a", a), ("bb", b)])) });
parity_case!(SlInline, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), [a, b].iter().map(|r| r.with_ref(|x| *x)).sum::<i32>()) });
parity_case!(SlCells, |n| { let (s, _) = use_state(|| Rc::new(Cell::new(0))); let (a, b) = (s.get(), s.get()); show_ref_case!(n, move || s.with(|s| s.set(n + 1)), r6_cells(&[a, b])) });
parity_case!(SlBoxes, |n| { let (s, _) = use_state(|| Rc::new([HostBox::new(0), HostBox::new(1)])); let a = s.get(); show_ref_case!(n, move || s.with(|s| { s[0].set(n + 1); }), r6_boxes(&a[..])) });
parity_case!(SlWithMut, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.with_mut(|x| *x += 1), r6_sum(&[a, b])) });
parity_case!(HpPair, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r6_pair(&(a, b))) });
parity_case!(HpOpt, |n| { let a = use_ref(|| 0); show_ref_case!(n, move || a.set(n + 1), r6_opt(Some(&a))) });
parity_case!(HpStruct, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || b.set(n + 1), r6_s2(&R6S2 { a, b: [a, b] })) });
parity_case!(HpGeneric, |n| { let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32)); show_ref_case!(n, move || a.set(n + 1), r6_gen_sum(&[a, b])) });
parity_case!(RealForm, |n| { let (name, mail) = (use_ref(String::new), use_ref(String::new)); let e = r6_errors(&[R6Field { name: "name", value: name }, R6Field { name: "mail", value: mail }]); show_ref_case!(n, move || if n == 1 { name.set("Al".into()) } else { mail.set("a@b".into()) }, e.join("+")) });

// --- `r7` parity suite (12 components): realistic un-annotated ref/NodeRef helpers + `CtlState` positive control.
#[derive(Clone, Copy)] pub struct R7Field { name: &'static str, value: Ref<String>, required: bool }
fn r7_errors(fs: &[R7Field]) -> Vec<String> { let mut out = Vec::new(); for f in fs { let v = f.value.get(); if f.required && v.trim().is_empty() { out.push(format!("{} is required", f.name)); } else if v.len() > 20 { out.push(format!("{} is too long ({})", f.name, v.len())); } } out }
fn r7_filled(fs: &[R7Field]) -> usize { fs.iter().filter(|f| !f.value.with_ref(|v| v.is_empty())).count() }
fn r7_use_fields() -> Vec<R7Field> { vec![R7Field { name: "name", value: use_ref(String::new), required: true }, R7Field { name: "mail", value: use_ref(String::new), required: true }] }
fn r7_fill(fs: &[R7Field], n: i32) { if n == 1 { fs[0].value.set("Al".into()) } else { fs[1].value.set("a@b".into()) } }
fn r7_total(rs: &[Ref<i32>]) -> i32 { rs.iter().map(|r| r.get()).sum() }
fn r7_best(rs: &[Ref<i32>]) -> Option<i32> { rs.iter().map(|r| r.get()).max() }
#[component] pub fn R7Summary(fields: Vec<R7Field>) -> Element { let e = r7_errors(&fields); rsx! { <p>{e.join("+")}</p> } }
struct R7Model { fields: Vec<R7Field> }
impl R7Model {
    fn valid(&self) -> bool { self.fields.iter().all(|f| !f.value.with_ref(|v| v.is_empty())) }
    fn report(&self) -> String { r7_errors(&self.fields).join("+") }
}
fn r7_mounted(rs: &[NodeRef]) -> i32 { rs.iter().filter(|r| r.current().is_some()).count() as i32 }
fn r7_tot_state(rs: &[State<i32>]) -> i32 { rs.iter().map(|r| r.get()).sum() }

parity_case!(FormErrors, |n| { let fs = r7_use_fields(); let e = r7_errors(&fs).join("+"); show_ref_case!(n, move || r7_fill(&fs, n), e) });
parity_case!(FormFilled, |n| { let fs = r7_use_fields(); let e = r7_filled(&fs) as i32; show_ref_case!(n, move || r7_fill(&fs, n), e) });
parity_case!(FormBoth, |n| { let fs = r7_use_fields(); let a = r7_filled(&fs); let e = r7_errors(&fs).len(); let k = fs.len(); show_ref_case!(n, move || r7_fill(&fs, n), format!("{a} of {k} ok, {e} errors")) });
parity_case!(TotalOnce, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r7_total(&[a, b])) });
parity_case!(TotalTwice, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r7_total(&[a, b]) + r7_total(&[b, a, b])) });
parity_case!(BestOf, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); show_ref_case!(n, move || a.set(n + 1), r7_best(&[a, b]).unwrap_or(-1)) });
parity_case!(RsxFor, |n| { let fs = r7_use_fields(); let f2 = fs.clone(); rsx! { <div><button type="button" class="inner" on_click={move |_| r7_fill(&f2, n)}>"h"</button><p>{fs.iter().map(|f| rsx! { <i key={f.name}>{f.value.get()}</i> }).collect::<Vec<_>>()}</p></div> } });
parity_case!(KidFields, |n| { let fs = r7_use_fields(); let f2 = fs.clone(); rsx! { <div><button type="button" class="inner" on_click={move |_| r7_fill(&f2, n)}>"h"</button><R7Summary fields={fs} /></div> } });
parity_case!(ModelValid, |n| { let m = Rc::new(R7Model { fields: r7_use_fields() }); let k = m.clone(); show_ref_case!(n, move || r7_fill(&k.fields, n), format!("{} {}", m.valid(), m.report())) });
parity_case!(NodesMounted, |n| { let (a, b) = (use_dom_ref(), use_dom_ref()); let k = r7_mounted(&[a, b]); rsx! { <div node_ref={a}><p node_ref={b}>{n}"/"{k}</p></div> } });
parity_case!(CtlState, |n| { let (a, sa) = use_state(|| 0); let (b, _) = use_state(|| 1); show_ref_case!(n, move || sa.set(n + 1), r7_tot_state(&[a, b])) });
parity_case!(WkCollect, |n| { let (a, b) = (use_ref(|| 0), use_ref(|| 1)); let vals = [a.get(), b.get()]; show_ref_case!(n, move || a.set(n + 1), vals.iter().sum::<i32>()) });

// --- `r8` parity suite (22 components): -0.0 / NaN / State<f64> Object.is + Rc/Arc CoW + Rc<str> Unicode.
#[inline(never)] fn r8_dbg(x: f64) -> String { format!("{x:?}") }
#[inline(never)] fn r8_dbgv(x: &[f64]) -> String { format!("{x:?}") }
#[inline(never)] fn r8_join(v: &Rc<Vec<i32>>) -> String { v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",") }
#[derive(Clone, PartialEq)] pub struct R8P2 { x: f64, name: Rc<str> }
#[derive(Clone, PartialEq)] pub enum R8Sh { C(f64), N }
fn r8_z(n: i32) -> f64 { if n % 2 == 0 { 0.0 } else { -0.0 } }
#[component] pub fn R8KF(v: f64) -> Element { rsx! { <p>{r8_dbg(v)}</p> } }
#[component] pub fn R8KV(v: Vec<f64>) -> Element { rsx! { <p>{r8_dbgv(&v)}</p> } }
#[component] pub fn R8KRc(v: Rc<Vec<i32>>) -> Element { rsx! { <p>{r8_join(&v)}</p> } }
#[component] pub fn R8KArc(v: Arc<Vec<i32>>) -> Element { rsx! { <p>{v.len() as i32}"/"{v.iter().sum::<i32>()}</p> } }
#[component] pub fn R8KP2(v: R8P2) -> Element { rsx! { <p>{r8_dbg(v.x)}{&*v.name}</p> } }
#[component] pub fn R8KStr(v: Rc<str>, s: &'static str) -> Element { rsx! { <p>{&*v}{s}</p> } }
macro_rules! r8_k { ($h:expr, $kid:expr) => {{ let h = $h; let kid = $kid; rsx! { <div><button type="button" class="inner" on_click={move |_| h()}>"h"</button>{kid}</div> } }} }

parity_case!(NzFmt, |n| { let v = r8_z(n); let s = r8_dbg(v); rsx! { <p>{s}</p> } });
parity_case!(NzState, |n| { let _ = n; let (v, set) = use_state(|| 0.0_f64); let s = r8_dbg(v.get()); r8_k!(move || set.set(-v.get()), rsx! { <p>{s}</p> }) });
parity_case!(NzProp, |n| rsx! { <R8KF v={r8_z(n)} /> });
parity_case!(NzVec, |n| { let v = vec![r8_z(n), 1.0]; let s = r8_dbgv(&v); rsx! { <p>{s}</p> } });
parity_case!(NzVecProp, |n| rsx! { <R8KV v={vec![r8_z(n), 1.0]} /> });
parity_case!(NzStruct, |n| rsx! { <R8KP2 v={R8P2 { x: r8_z(n), name: "a".into() }} /> });
parity_case!(NzEnum, |n| { let v = R8Sh::C(r8_z(n)); let s = match &v { R8Sh::C(x) => r8_dbg(*x), R8Sh::N => String::new() }; rsx! { <p>{s}</p> } });
parity_case!(NzRecip, |n| { let v = r8_z(n); rsx! { <p>{if 1.0 / v > 0.0 { "+inf" } else { "-inf" }}</p> } });
parity_case!(NzMemo, |n| { let v = r8_z(n); let m = use_memo(move || r8_dbg(v), (v,)); rsx! { <p>{m.get()}</p> } });
parity_case!(NanFmt, |n| { let v = if n % 2 == 0 { f64::NAN } else { 1.0 }; rsx! { <p>{r8_dbg(v)}</p> } });
parity_case!(RcMakeMutRef, |n| { let r = use_ref(|| Rc::new(vec![0])); r8_k!(move || r.with_mut(|v| Rc::make_mut(v).push(n)), rsx! { <R8KRc v={r.get()} /> }) });
parity_case!(RcMakeMutRead, |n| { let r = use_ref(|| Rc::new(vec![0])); let s = r8_join(&r.get()); r8_k!(move || r.with_mut(|v| Rc::make_mut(v).push(n)), rsx! { <p>{s}</p> }) });
parity_case!(RcGetMut, |n| { let r = use_ref(|| Rc::new(vec![0])); let s = r.with_ref(|v| v.len() as i32); r8_k!(move || r.with_mut(|v| if let Some(v) = Rc::get_mut(v) { v.push(n) } else { *v = Rc::new(vec![7; 9]) }), rsx! { <p>{s}</p> }) });
parity_case!(RcStateSet, |n| { let (s, set) = use_state(|| Rc::new(vec![0])); r8_k!(move || { let mut v = s.get(); Rc::make_mut(&mut v).push(n); set.set(v) }, rsx! { <R8KRc v={s.get()} /> }) });
parity_case!(RcStateUpdate, |n| { let (s, set) = use_state(|| Rc::new(vec![0])); let t = s.with(r8_join); r8_k!(move || set.update(move |v| { let mut v = v.clone(); Rc::make_mut(&mut v).push(n); v }), rsx! { <p>{t}</p> }) });
parity_case!(RcTryUnwrapState, |n| { let (s, set) = use_state(|| Rc::new(vec![0])); r8_k!(move || { let v = s.get(); let mut o = Rc::try_unwrap(v).unwrap_or_else(|r| (*r).clone()); o.push(n); set.set(Rc::new(o)) }, rsx! { <R8KRc v={s.get()} /> }) });
parity_case!(ArcMakeMutRef, |n| { let r = use_ref(|| Arc::new(vec![0])); r8_k!(move || r.with_mut(|v| Arc::make_mut(v).push(n)), rsx! { <R8KArc v={r.get()} /> }) });
parity_case!(RcFresh, |n| { let v = Rc::new(vec![n / 2]); rsx! { <R8KRc v={v} /> } });
parity_case!(RcLoopMut, |n| { let mut v = Rc::new(vec![]); for i in 0..n { Rc::make_mut(&mut v).push(i); } let s = r8_join(&v); rsx! { <p>{s}</p> } });
parity_case!(RcPairAlias, |n| { let a = Rc::new(vec![1]); let mut b = a.clone(); if n > 1 { Rc::make_mut(&mut b).push(n); } rsx! { <p>{r8_join(&a)}" "{r8_join(&b)}" "{if Rc::ptr_eq(&a, &b) { "same" } else { "diff" }}</p> } });
parity_case!(StrSame, |n| { let v: Rc<str> = format!("k{}", n / 2).into(); rsx! { <R8KStr v={v} s={if n % 2 == 0 { "even" } else { "odd" }} /> } });
parity_case!(StrUnicode, |n| { let v: Rc<str> = ["é", "e\u{301}", "é", "\u{1F600}"][n as usize % 4].into(); rsx! { <p>{v.len() as i32}{&*v}</p> } });

// --- `mret` memo-retention suite (10 components): single-field newtypes, Duration, NonZero, VecDeque, Deep.
macro_rules! mret_case {
    ($name:ident, $init:expr, |$s:ident| $read:expr) => {
        #[component(export)]
        pub fn $name() -> Element {
            let (st, _set) = use_state(|| $init);
            let v = st.with(|$s| $read);
            rsx! { <p>{v}</p> }
        }
    };
}
#[derive(Clone, PartialEq)] pub struct MretUserId(u32);
#[derive(Clone)] pub struct MretEmail(String);
#[derive(Clone)] pub struct MretUser { id: MretUserId, email: MretEmail, age: u32 }
#[derive(Clone)] pub struct MretMeters(f64);
#[derive(Clone)] pub enum MretLoad { Idle, Done(Vec<MretUser>), Err(String) }
#[derive(Clone)] pub struct MretPt { x: f64, y: f64 }
#[derive(Clone)] pub struct MretDeep { a: Vec<Vec<Option<Rc<MretPt>>>> }
fn mret_user() -> MretUser { MretUser { id: MretUserId(1), email: MretEmail("a".into()), age: 3 } }
mret_case!(MNewtype, MretUserId(4), |s| s.0 * 2);
mret_case!(MNewtypeStr, MretEmail("x".into()), |s| s.0.to_uppercase());
mret_case!(MNewtypeF, MretMeters(1.5), |s| s.0 * 2.0);
mret_case!(MUser, mret_user(), |s| format!("{}{}", s.id.0, s.email.0));
mret_case!(MUsers, vec![mret_user()], |s| s.iter().map(|x| x.id.0).sum::<u32>());
mret_case!(MEnum, MretLoad::Done(vec![mret_user()]), |s| match s { MretLoad::Idle => 0, MretLoad::Done(v) => v.len() as i32, MretLoad::Err(_) => -1 });
mret_case!(MDeep, MretDeep { a: vec![vec![None, Some(Rc::new(MretPt { x: 1.0, y: 2.0 }))]] }, |s| s.a.iter().flatten().filter(|x| x.is_some()).count() as i32);
mret_case!(MDeque, VecDeque::from([1, 2]), |s| s.iter().sum::<i32>());
mret_case!(MDuration, Duration::from_millis(1500), |s| s.as_secs_f64());
mret_case!(MNonZero, NonZeroU32::new(4).unwrap(), |s| s.get() + 1);

// --- `r9`/`r10` regressions (13 components): user-named `RawVec`, `Rc::strong_count`/`weak_count`,
//     `CallSemantic::Standard` (`sort_by_key`/`sort_by`/`sort_unstable*`), `VecDeque::retain`
//     passthrough in `release-fast`, and `#[inline(never)]` `std::slice::Iter<'_, NodeRef>`.
struct RawVec<T> { ptr: Cell<i32>, _p: std::marker::PhantomData<T> }
parity_case!(NtNamedRawVec, |n| {
    let (s, _) = use_state(|| RawVec::<u8> { ptr: Cell::new(0), _p: std::marker::PhantomData });
    show_ref_case!(n, move || s.with(|s| s.ptr.set(n + 1)), s.with(|s| s.ptr.get()))
});
parity_case!(NtStrongCount, |n| {
    let (s, _) = use_state(|| Rc::new(5));
    let keep = use_ref(Vec::new);
    show_ref_case!(n, move || { let v = s.get(); keep.with_mut(|k| k.push(v)); }, s.with(|s| Rc::strong_count(s) as i32))
});
parity_case!(NtWeakCount, |n| {
    let (s, _) = use_state(|| Rc::new(5));
    let keep = use_ref(Vec::new);
    show_ref_case!(n, move || { let w = s.with(Rc::downgrade); keep.with_mut(|k| k.push(w)); }, s.with(|s| Rc::weak_count(s) as i32))
});
type R9P = (char, Ref<i32>);
fn r9_names(v: Vec<R9P>) -> String { v.into_iter().map(|(c, _)| c).collect() }
#[inline(never)] fn r9_sort_key(rs: &[R9P]) -> String { let mut v = rs.to_vec(); v.sort_by_key(|(_, r)| -r.get()); r9_names(v) }
#[inline(never)] fn r9_sort_by(rs: &[R9P]) -> String { let mut v = rs.to_vec(); v.sort_by(|x, y| y.1.get().cmp(&x.1.get())); r9_names(v) }
#[inline(never)] fn r9_sort_unst(rs: &[R9P]) -> String { let mut v = rs.to_vec(); v.sort_unstable_by_key(|(_, r)| -r.get()); r9_names(v) }
#[inline(never)] fn r9_sort_cached(rs: &[R9P]) -> String { let mut v = rs.to_vec(); v.sort_by_cached_key(|(_, r)| -r.get()); r9_names(v) }
#[inline(never)] fn r9_sort_order(order: &mut Vec<usize>, w: &[Ref<i32>]) { order.sort_by_key(|&i| -w[i].get()); }
#[derive(Clone)] struct R9Item { id: i32, prio: Rc<Cell<i32>> }
#[inline(never)] fn r9_by_prio(v: &[R9Item]) -> String { let mut v = v.to_vec(); v.sort_by_key(|i| -i.prio.get()); v.iter().map(|i| i.id.to_string()).collect::<Vec<_>>().join(",") }
#[inline(never)] fn r9_sorted_state(ss: &[State<i32>]) -> String { let mut v: Vec<(usize, State<i32>)> = ss.iter().copied().enumerate().collect(); v.sort_by_key(|(_, s)| -s.get()); v.iter().map(|(i, _)| i.to_string()).collect() }
#[inline(never)] fn r9_deque_retain(rs: &[Ref<i32>]) -> i32 { let mut v: VecDeque<Ref<i32>> = rs.iter().copied().collect(); v.retain(|r| r.get() > 1); v.len() as i32 }
#[inline(never)] fn r9_mounted_iter(refs: std::slice::Iter<'_, NodeRef>) -> i32 { refs.filter(|r| r.current().is_some()).count() as i32 }
parity_case!(ItSorted, |n| { let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32)); show_ref_case!(n, move || a.set(n + 1), r9_sort_key(&[('b', b), ('a', a)])) });
parity_case!(SoBy, |n| { let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32)); show_ref_case!(n, move || a.set(n + 1), r9_sort_by(&[('b', b), ('a', a)])) });
parity_case!(SoUnstable, |n| { let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32)); show_ref_case!(n, move || a.set(n + 1), r9_sort_unst(&[('b', b), ('a', a)])) });
parity_case!(SoCached, |n| { let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32)); show_ref_case!(n, move || a.set(n + 1), r9_sort_cached(&[('b', b), ('a', a)])) });
parity_case!(SoInline, |n| { let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32)); let mut v = vec![('b', b), ('a', a)]; v.sort_by_key(|(_, r)| -r.get()); show_ref_case!(n, move || a.set(n + 1), r9_names(v)) });
parity_case!(SoCapture, |n| { let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32)); let mut o = vec![1, 0]; r9_sort_order(&mut o, &[a, b]); show_ref_case!(n, move || a.set(n + 1), format!("{o:?}")) });
parity_case!(SoCells, |n| { let (s, _) = use_state(|| (0..3).map(|id| R9Item { id, prio: Rc::new(Cell::new(0)) }).collect::<Vec<_>>()); let v = s.get(); show_ref_case!(n, move || s.with(|v| v[n as usize % 3].prio.set(n + 1)), r9_by_prio(&v)) });
parity_case!(SoStateCtl, |n| { let (s, set) = use_state(|| 0_i32); let (t, _) = use_state(|| 1_i32); show_ref_case!(n, move || set.set(n + 1), r9_sorted_state(&[s, t])) });
parity_case!(CbDequeRetain, |n| { let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32)); show_ref_case!(n, move || a.set(n + 1), r9_deque_retain(&[a, b])) });
parity_case!(NodesMountedIter, |n| { let (a, b) = (use_dom_ref(), use_dom_ref()); let k = r9_mounted_iter([a, b].iter()); rsx! { <div node_ref={a}><p node_ref={b}>{n}"/"{k}</p></div> } });

// --- `f32` JS->Rust boundary rounding + repeated-render consistency + `-0.0 - 0.0` signed zero.
#[mires::js_export]
pub fn f32_acceptable(value: f32) -> bool {
    value <= 1.0
}

#[mires::js_export]
pub fn f32_threshold(x: f32) -> bool {
    x > 16_777_216.0
}

#[mires::js_export]
pub fn f32_slice_threshold(xs: &[f32]) -> bool {
    xs[0] > 16_777_216.0
}

#[mires::js_export]
pub fn neg_zero_sub() -> f64 {
    -0.0_f64 - 0.0_f64
}

#[component(export)]
pub fn F32Threshold(value: f32, on_check: Callback<f64>) -> Element {
    let status = if value <= 1.0 { "Within limit" } else { "Over limit" };
    rsx! {
        <section>
            <p data-testid="f32-status">{status}</p>
            <button data-testid="f32-read" type="button" on_click={move |_| on_check.emit(value as f64)}>"Read"</button>
        </section>
    }
}

// --- Fixed-size `[T; N]` export/import contract consistency (`diagonal` -> `first4`, `f64`, `u8`).
#[mires::js_export]
pub fn arr_diagonal(v: f32) -> [f32; 4] {
    [v; 4]
}

#[mires::js_export]
pub fn arr_first4(values: [f32; 4]) -> f32 {
    values[0]
}

#[mires::js_export]
pub fn arr_f64_8(v: f64) -> [f64; 8] {
    [v; 8]
}

#[mires::js_export]
pub fn arr_sum8(values: [f64; 8]) -> f64 {
    values.iter().sum()
}

#[mires::js_export]
pub fn arr_u8_4(v: u8) -> [u8; 4] {
    [v, v.wrapping_add(1), v.wrapping_add(2), v.wrapping_add(3)]
}

// --- Element-specific `ChangeEvent`, `TextAreaChangeEvent`, `SelectChangeEvent` contract.
#[component(export)]
pub fn TypedControls(
    on_input: Callback<ChangeEvent>,
    on_area: Callback<TextAreaChangeEvent>,
    on_select: Callback<SelectChangeEvent>,
) -> Element {
    rsx! {
        <form>
            <input type="number" on_change={on_input} />
            <textarea rows={2} on_change={on_area} />
            <select on_change={on_select}>
                <option value="a">"A"</option>
            </select>
        </form>
    }
}

// --- `use_sync_external_store` resubscription across prop changes (`ChatRoom`).
type ChatListeners = Vec<(u32, String, Callback<()>)>;
thread_local! {
    static CHAT_MSGS: RefCell<HashMap<String, Vec<String>>> = RefCell::new(HashMap::new());
    static CHAT_SUBS: RefCell<(u32, ChatListeners)> = RefCell::new((0, Vec::new()));
}
fn chat_subscribe(room: &str, cb: Callback<()>) -> Option<Box<dyn FnOnce()>> {
    let id = CHAT_SUBS.with(|s| {
        let mut s = s.borrow_mut();
        s.0 += 1;
        let id = s.0;
        s.1.push((id, room.to_owned(), cb));
        id
    });
    Some(Box::new(move || {
        CHAT_SUBS.with(|s| s.borrow_mut().1.retain(|x| x.0 != id));
    }))
}
#[mires::js_export]
pub fn chat_reset() {
    CHAT_MSGS.with(|m| m.borrow_mut().clear());
    CHAT_SUBS.with(|s| {
        let mut s = s.borrow_mut();
        s.0 = 0;
        s.1.clear();
    });
}
#[mires::js_export]
pub fn chat_send(room: String, text: String) {
    CHAT_MSGS.with(|m| m.borrow_mut().entry(room.clone()).or_default().push(text));
    let listeners: Vec<Callback<()>> = CHAT_SUBS.with(|s| {
        s.borrow()
            .1
            .iter()
            .filter(|x| x.1 == room)
            .map(|x| x.2)
            .collect()
    });
    for cb in listeners {
        cb.emit(());
    }
}
#[mires::js_export]
pub fn chat_listener_count(room: String) -> i32 {
    CHAT_SUBS.with(|s| s.borrow().1.iter().filter(|x| x.1 == room).count() as i32)
}
#[component(export)]
pub fn ChatRoom(room: String) -> Element {
    let sub_room = room.clone();
    let snap_room = room.clone();
    let msgs = use_sync_external_store(
        move |cb| chat_subscribe(&sub_room, cb),
        move || {
            CHAT_MSGS.with(|m| {
                m.borrow()
                    .get(&snap_room)
                    .cloned()
                    .unwrap_or_default()
            })
        },
        None::<fn() -> Vec<String>>,
    );
    rsx! { <p data-testid="chat-room">{room}": "{msgs.with(|v| v.join(", "))}</p> }
}
EOF

echo "==> Building react_release_parity across dev, release-fast, release-speed, and release-size"
for profile in dev release-fast release-speed release-size; do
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
  "react-dom/server": "react-dom-server.mjs",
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
let pendingEffects = [];

function depsEqual(prev, next) {
  if (!Array.isArray(prev) || !Array.isArray(next) || prev.length !== next.length) {
    return false;
  }
  for (let i = 0; i < prev.length; i += 1) {
    if (!Object.is(prev[i], next[i])) return false;
  }
  return true;
}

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

export function __flushEffects() {
  const batch = pendingEffects;
  pendingEffects = [];
  for (const run of batch) {
    run();
  }
  return batch.length > 0;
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
    const nextVal = typeof next === "function" ? next(slot.value) : next;
    if (!Object.is(nextVal, slot.value)) {
      slot.value = nextVal;
      if (!inst.unmounted && inst.onUpdate) inst.onUpdate();
    }
  };
  return [slot.value, setState];
}

export function useReducer(reducer, initialArg, init) {
  const slot = __nextHook(() => ({
    value: typeof init === "function" ? init(initialArg) : initialArg,
    reducer,
  }));
  slot.reducer = reducer;
  const inst = currentInstance;
  const dispatch = (action) => {
    const nextVal = slot.reducer(slot.value, action);
    if (!Object.is(nextVal, slot.value)) {
      slot.value = nextVal;
      if (!inst.unmounted && inst.onUpdate) inst.onUpdate();
    }
  };
  return [slot.value, dispatch];
}

export function useRef(initial) {
  return __nextHook(() => ({ current: initial }));
}

export function useMemo(fn, deps) {
  const slot = __nextHook(() => ({ init: false, deps: undefined, value: undefined }));
  if (!slot.init || deps === undefined || !depsEqual(slot.deps, deps)) {
    slot.value = fn();
    slot.deps = deps;
    slot.init = true;
  }
  return slot.value;
}

export function useCallback(fn, deps) {
  return useMemo(() => fn, deps);
}

export function useId() {
  return ":r0:";
}

export function useEffect(effect, deps) {
  const slot = __nextHook(() => ({ mounted: false, deps: undefined, cleanup: undefined }));
  const inst = currentInstance;
  if (!slot.mounted || deps === undefined || !depsEqual(slot.deps, deps)) {
    pendingEffects.push(() => {
      if (inst.unmounted) return;
      if (typeof slot.cleanup === "function") {
        slot.cleanup();
      }
      slot.deps = deps;
      slot.mounted = true;
      slot.cleanup = effect();
    });
  }
}

export function useLayoutEffect(effect, deps) {
  useEffect(effect, deps);
}

export function createContext(defaultValue) {
  return { _currentValue: defaultValue, Provider: Symbol.for("react.context.provider") };
}

export function useContext(ctx) {
  __nextHook(() => null);
  return ctx ? ctx._currentValue : undefined;
}

export function useSyncExternalStore(subscribe, getSnapshot) {
  const slot = __nextHook(() => ({ subscribed: false, subscribe: null, unsub: null }));
  const inst = currentInstance;
  if (!slot.subscribed || !Object.is(slot.subscribe, subscribe)) {
    slot.subscribed = true;
    slot.subscribe = subscribe;
    pendingEffects.push(() => {
      if (inst.unmounted) return;
      if (typeof slot.unsub === "function") {
        slot.unsub();
        const idx = inst.cleanups.indexOf(slot.unsub);
        if (idx >= 0) inst.cleanups.splice(idx, 1);
        slot.unsub = null;
      }
      slot.unsub = subscribe(() => {
        if (!inst.unmounted && inst.onUpdate) inst.onUpdate();
      });
      if (typeof slot.unsub === "function") {
        inst.cleanups.push(slot.unsub);
      }
    });
  }
  return getSnapshot();
}

export const Fragment = Symbol.for("react.fragment");
EOF

cat >"$harness_dir/react-dom-server.mjs" <<'EOF'
let ssrCalls = [];

export function __resetSsrCalls() {
  ssrCalls = [];
}

export function __getSsrCalls() {
  return ssrCalls.slice();
}

export function renderToString(el) {
  ssrCalls.push({ kind: "renderToString", el });
  return `<react-ssr>${typeof el?.type === "function" ? el.type.name || "comp" : String(el?.type ?? "")}</react-ssr>`;
}

export function renderToStaticMarkup(el) {
  ssrCalls.push({ kind: "renderToStaticMarkup", el });
  return `<react-static>${typeof el?.type === "function" ? el.type.name || "comp" : String(el?.type ?? "")}</react-static>`;
}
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

echo "==> Running interactive React parity checks across dev, release-fast, release-speed, and release-size"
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

const { __withInstance, __flushEffects, Fragment, useSyncExternalStore } = await import("react");

function cleanupInstance(inst) {
  inst.unmounted = true;
  for (const fn of inst.cleanups ?? []) {
    fn();
  }
  for (const hook of inst.hooks ?? []) {
    if (hook && typeof hook.cleanup === "function") {
      hook.cleanup();
    }
  }
}

function createTreeRenderer(rootComp) {
  const instances = new Map();
  let latestProps = {};
  let latestTree = null;
  let active = false;
  let dirty = false;

  function renderChildren(rawChildren, baseKey) {
    if (rawChildren === undefined || rawChildren === null || typeof rawChildren === "boolean") {
      return [];
    }
    if (Array.isArray(rawChildren)) {
      return rawChildren.flatMap((c, i) => {
        const n = renderNode(c, `${baseKey}[${i}]`);
        return Array.isArray(n) ? n : n ? [n] : [];
      });
    }
    const n = renderNode(rawChildren, `${baseKey}[0]`);
    return Array.isArray(n) ? n : n ? [n] : [];
  }

  function renderNode(el, pathKey) {
    if (el === null || el === undefined || typeof el === "boolean") return null;
    if (typeof el === "string" || typeof el === "number") return { kind: "text", text: String(el) };
    if (Array.isArray(el)) {
      return el.flatMap((c, i) => {
        const n = renderNode(c, `${pathKey}[${i}]`);
        return Array.isArray(n) ? n : n ? [n] : [];
      });
    }
    if (typeof el === "object" && el.type === Fragment) {
      return renderChildren(el.props?.children, `${pathKey}/Fragment`);
    }
    if (typeof el === "object" && typeof el.type === "function") {
      let inst = instances.get(pathKey);
      if (!inst || inst.type !== el.type) {
        if (inst) cleanupInstance(inst);
        inst = {
          type: el.type,
          hooks: [],
          cleanups: [],
          unmounted: false,
          onUpdate: () => rerender(),
        };
        instances.set(pathKey, inst);
      }
      const rendered = __withInstance(inst, () => el.type(el.props));
      return renderNode(rendered, `${pathKey}>fn`);
    }
    if (typeof el === "object" && typeof el.type === "string") {
      const children = renderChildren(el.props?.children, `${pathKey}/${el.type}`);
      const node = {
        kind: "element",
        tag: el.type,
        key: el.key ?? null,
        props: el.props ?? {},
        children,
      };
      if (typeof el.props?.ref === "function") {
        el.props.ref({ tag: el.type });
      } else if (el.props?.ref && typeof el.props.ref === "object" && "current" in el.props.ref) {
        el.props.ref.current = { tag: el.type };
      }
      return node;
    }
    return null;
  }

  function rerender() {
    if (active) {
      dirty = true;
      return latestTree;
    }
    active = true;
    try {
      let passes = 0;
      do {
        dirty = false;
        latestTree = renderNode({ type: rootComp, props: latestProps }, "root");
        __flushEffects();
        passes += 1;
        if (passes > 16) {
          throw new Error("createTreeRenderer exceeded 16 synchronous rerender passes");
        }
      } while (dirty);
    } finally {
      active = false;
    }
    return latestTree;
  }

  return {
    render(props) {
      latestProps = props;
      return rerender();
    },
    unmount() {
      for (const inst of instances.values()) {
        cleanupInstance(inst);
      }
      instances.clear();
    },
    get tree() {
      return latestTree;
    },
  };
}

function textOf(node) {
  if (!node) return "";
  if (Array.isArray(node)) return node.map(textOf).join("");
  if (node.kind === "text") return node.text;
  return (node.children ?? []).map(textOf).join("");
}

function byTestId(node, id) {
  const found = [];
  (function walk(cur) {
    if (!cur) return;
    if (Array.isArray(cur)) {
      for (const item of cur) walk(item);
      return;
    }
    if (cur.kind !== "element") return;
    if (cur.props["data-testid"] === id) found.push(cur);
    for (const c of cur.children) walk(c);
  })(node);
  assert.equal(found.length, 1, `expected 1 element with data-testid="${id}", got ${found.length}`);
  return found[0];
}

function findInnerButton(node) {
  if (!node) return null;
  if (Array.isArray(node)) {
    for (const item of node) {
      const hit = findInnerButton(item);
      if (hit) return hit;
    }
    return null;
  }
  if (node.kind !== "element") return null;
  if (node.tag === "button" && (node.props.className === "inner" || node.props.class === "inner")) {
    return node;
  }
  for (const c of node.children ?? []) {
    const hit = findInnerButton(c);
    if (hit) return hit;
  }
  return null;
}

function serializeValue(val) {
  if (val === undefined) return "undefined";
  if (val === null) return "null";
  if (typeof val === "function") return "[fn]";
  if (typeof val === "symbol") return val.toString();
  if (typeof val !== "object") return JSON.stringify(val);
  if (Array.isArray(val)) return `[${val.map(serializeValue).join(",")}]`;
  const keys = Object.keys(val).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${serializeValue(val[k])}`).join(",")}}`;
}

function serializeNode(node) {
  if (!node) return "";
  if (Array.isArray(node)) return node.map(serializeNode).join("");
  if (node.kind === "text") return node.text;
  const attrs = [];
  if (node.key !== null && node.key !== undefined) {
    attrs.push(`key=${JSON.stringify(node.key)}`);
  }
  for (const k of Object.keys(node.props ?? {}).sort()) {
    if (k === "children") continue;
    attrs.push(`${k}=${serializeValue(node.props[k])}`);
  }
  const open = attrs.length > 0 ? `<${node.tag} ${attrs.join(" ")}>` : `<${node.tag}>`;
  return `${open}${(node.children ?? []).map(serializeNode).join("")}</${node.tag}>`;
}

const PARITY_MATRIX_COMPONENTS = [
  "Plain",
  "SpreadStatic",
  "SpreadDynAttr",
  "SpreadNested",
  "SpreadTwice",
  "SpreadExtern",
  "SpreadHandler",
  "SpreadForm",
  "SpreadCond",
  "SpreadLoop",
  "Attrs12",
  "Attrs14",
  "Kids17",
  "ObjSet",
  "ObjHostMutate",
  "ObjHostMutateRead",
  "ObjRawEl",
  "ObjMutAfter",
  "ArrPush",
  "HookBag",
  "HookStableBag",
  "StyleDyn",
  "StyleObj",
  "RustMut",
  "HelperEl",
  "ChildComp",
  "RestUse",
  "RestWith",
  "CloneOpt",
  "SharedRc",
  "NoMemo",
  "RhfWatch",
  "RhfState",
  "Virt",
  "Store",
  "ExtRead",
  "Input",
  "Reducer",
  "CallbackChild",
  "MemoVal",
  "MapMut",
  "RcCell",
  "ObjArr",
  "Effect",
  "Attrs13Handler",
  "CondObj",
  "Deep",
  "Fragm",
  "StyleCond",
  // `refs` suite (18 components)
  "PrevHookGet",
  "PrevHookWith",
  "PrevInlineGet",
  "PrevInlineJsx",
  "RenderCount",
  "HI32",
  "HF64",
  "HString",
  "HStringMut",
  "HVecLen",
  "HStruct",
  "HOpt",
  "HBool",
  "HRc",
  "HandlerRead",
  "RcFull",
  "RcNoPtrEq",
  "RcUpdateOnly",
  // `memo3` suite (28 components)
  "TanTable",
  "TanTableFilter",
  "TanTableProp",
  "TanVirtCount",
  "TanVirtScroll",
  "MobView",
  "Valtio",
  "RhfErrors",
  "RcMakeMutState",
  "RcRefMakeMut",
  "RcRefGetMut",
  "RcRenderMut",
  "RcPropFresh",
  "RcPropStable",
  "RcCellState",
  "RcRefCellVec",
  "RcStr",
  "RcF64",
  "RcItem",
  "RcShared",
  "RcTryUnwrap",
  "RcPtrEq",
  "ArcAtomic",
  "ArcMutex",
  "RcCtx",
  "RcHandler",
  "RcVecRc",
  "RcUnsized",
  // `refs2` suite (48 components)
  "RefStruct",
  "RefStructMethod",
  "RefOption",
  "RefVec",
  "RefArray",
  "RefMap",
  "RefHashMap",
  "RefTuple",
  "RefDyn",
  "RefFnPtr",
  "RefRcClosure",
  "RefDeep",
  "RefRec",
  "RefEnum",
  "RefNested",
  "RefIf",
  "RefSwapLoop",
  "RefGate",
  "RefReplace",
  "RefBareP",
  "RefKid",
  "RefKidStruct",
  "BoxState",
  "BoxMemo",
  "BoxAlive",
  "BoxRc",
  "BoxTls",
  "JsRef",
  "StCell",
  "StCellBare",
  "StRefCell",
  "StAtomic",
  "StMutex",
  "StRcCell",
  "StRcCellGet",
  "StArcMutex",
  "StModel",
  "MemoCell",
  "MemoRcCell",
  "StCellRender",
  "TlsCell",
  "TlsVec",
  "StaticAtomic",
  "RefHoldsRcCell",
  "KidCell",
  "KidVec",
  "KidArcMutex",
  "KidStCell",
  // `r6` ref-slice / container / Cell-slice / HostBox-slice suite (22 components)
  "SlIterMap",
  "SlGet",
  "SlIdx",
  "SlFor",
  "SlArr",
  "SlOwn",
  "SlVecRef",
  "SlVecOwn",
  "SlIterArg",
  "SlFirst",
  "SlOne",
  "SlAny",
  "SlTuple",
  "SlInline",
  "SlCells",
  "SlBoxes",
  "SlWithMut",
  "HpPair",
  "HpOpt",
  "HpStruct",
  "HpGeneric",
  "RealForm",
  // `r7` realistic ref/NodeRef helper suite + positive controls (12 components)
  "FormErrors",
  "FormFilled",
  "FormBoth",
  "TotalOnce",
  "TotalTwice",
  "BestOf",
  "RsxFor",
  "KidFields",
  "ModelValid",
  "NodesMounted",
  "CtlState",
  "WkCollect",
  // `r8` -0.0 / NaN / State<f64> Object.is + Rc/Arc CoW + Rc<str> suite (22 components)
  "NzFmt",
  "NzState",
  "NzProp",
  "NzVec",
  "NzVecProp",
  "NzStruct",
  "NzEnum",
  "NzRecip",
  "NzMemo",
  "NanFmt",
  "RcMakeMutRef",
  "RcMakeMutRead",
  "RcGetMut",
  "RcStateSet",
  "RcStateUpdate",
  "RcTryUnwrapState",
  "ArcMakeMutRef",
  "RcFresh",
  "RcLoopMut",
  "RcPairAlias",
  "StrSame",
  "StrUnicode",
  // `r9`/`r10` regressions (10 interactive components)
  "NtNamedRawVec",
  "NtStrongCount",
  "NtWeakCount",
  "ItSorted",
  "SoBy",
  "SoUnstable",
  "SoCached",
  "SoInline",
  "SoCapture",
  "SoCells",
  "SoStateCtl",
  "CbDequeRetain",
  "NodesMountedIter",
];

const MRET_CACHE_COMPONENTS = [
  "MNewtype",
  "MNewtypeStr",
  "MNewtypeF",
  "MUser",
  "MUsers",
  "MEnum",
  "MDeep",
  "MDeque",
  "MDuration",
  "MNonZero",
];

const RCBOX_CASES = [
  ["rcbox_count", "2 then 1"],
  ["rcbox_draft", "draft [1, 2, 99], saved [1, 2]"],
  ["rcbox_draft_struct", "draft [1, 2, 99] a!, saved [1, 2] a"],
  ["rcbox_get_mut_shared", "get_mut on a shared Rc returned Some: false"],
  ["rcbox_early_drop", "value 7, dropped while still stored: []"],
  ["rcbox_arc", "draft [1, 9], saved [1]"],
  ["rcbox_unwrap_shared", "try_unwrap on a shared Rc is_ok: false"],
];

const devSnapshots = {};
const devRcbox = {};

for (const profile of ["dev", "release-fast", "release-speed", "release-size"]) {
  const report = JSON.parse(fs.readFileSync(path.join(tmpDir, `report-${profile}.json`), "utf8"));
  const mod = await import(`${pathToFileURL(report.program).href}?profile=${profile}`);
  const hostMod = await import(
    `${pathToFileURL(path.join(path.dirname(report.program), "host.mjs")).href}`
  );
  const wrapMobObserver = (Comp) =>
    function MobObserved(props) {
      useSyncExternalStore(hostMod.__subscribeMob, hostMod.__mobVersion);
      return { type: Comp, props };
    };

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

  // 6b. Radix `Slot` `asChild` directly in `rsx!`: `<SlotTrigger as_child><SlotRustBtn .../></SlotTrigger>`.
  //     Verifies `Slot`-cloned `onClick` (composed with caller `onClick` + `RestProps::compose_event`),
  //     `aria-expanded`, `data-state`, `className`, and composed `ref` ALL arrive on `<button>` in
  //     BOTH dev and release builds.
  {
    const r = createTreeRenderer(mod.SlotAsChildHost);
    const events = [];
    const slotRef = { current: null };
    const childRef = { current: null };
    r.render({
      label: "Menu",
      onCallerClick: () => events.push("caller"),
      onSlotClick: () => events.push("slot"),
      onLocalClick: (lbl) => events.push(`local:${lbl}`),
      slotRef,
      childRef,
    });
    const btn1 = byTestId(r.tree, "slot-rust-btn");
    assert.equal(btn1.tag, "button", `${profile}: Slot asChild rendered <button>`);
    assert.equal(textOf(btn1), "Menu", `${profile}: Slot asChild button text`);
    assert.equal(btn1.props["aria-expanded"], false, `${profile}: Slot aria-expanded initial`);
    assert.equal(btn1.props["data-state"], "closed", `${profile}: Slot data-state initial`);
    assert.equal(
      btn1.props.className,
      "slot-trigger caller-btn inner-btn",
      `${profile}: Slot + caller + RestProps::merge_class className`
    );
    assert.deepEqual(slotRef.current, { tag: "button" }, `${profile}: Slot ref reached <button>`);
    assert.deepEqual(childRef.current, { tag: "button" }, `${profile}: Rust child ref reached <button>`);
    assert.equal(typeof btn1.props.onClick, "function", `${profile}: composed onClick present`);

    btn1.props.onClick({});
    assert.deepEqual(
      events,
      ["caller", "slot", "local:Menu"],
      `${profile}: Slot-cloned onClick composed with caller onClick and RestProps::compose_event`
    );
    const btn2 = byTestId(r.tree, "slot-rust-btn");
    assert.equal(btn2.props["aria-expanded"], true, `${profile}: Slot aria-expanded updated on click`);
    assert.equal(btn2.props["data-state"], "open", `${profile}: Slot data-state updated on click`);
    assert.equal(
      btn2.props.className,
      "slot-trigger caller-btn inner-btn",
      `${profile}: Slot className preserved after state update`
    );
  }

  // 6c. Non-`RestProps` component invoked under `<SlotTrigger as_child>` in `rsx!`:
  //     must emit the `[mires-react]` dropped-props `console.warn` in `dev`, and MUST NOT emit it
  //     in release builds.
  {
    const warnings = [];
    const origWarn = console.warn;
    console.warn = (...args) => {
      warnings.push(args.map(String).join(" "));
    };
    try {
      const r = createTreeRenderer(mod.SlotDroppedPropsHost);
      r.render({ label: "Plain" });
      const btn = byTestId(r.tree, "non-rest-slot-btn");
      assert.equal(textOf(btn), "Plain:0", `${profile}: NonRestSlotBtn rendered`);
    } finally {
      console.warn = origWarn;
    }
    if (profile === "dev") {
      assert.ok(
        warnings.some(
          (w) =>
            w.includes("[mires-react]") &&
            w.includes("NonRestSlotBtn") &&
            w.includes("aria-expanded") &&
            w.includes("data-state") &&
            w.includes("RestProps")
        ),
        `${profile}: expected dev-mode dropped-props console.warn for NonRestSlotBtn, got: ${JSON.stringify(warnings)}`
      );
    } else {
      assert.equal(
        warnings.length,
        0,
        `${profile}: expected zero dropped-props console.warn in release mode, got: ${JSON.stringify(warnings)}`
      );
    }
  }

  // 7. Comprehensive 212-component mutation/freeze parity matrix (step-by-step dev vs optimized).
  for (const name of PARITY_MATRIX_COMPONENTS) {
    const rawComp = mod[name];
    assert.equal(typeof rawComp, "function", `${profile}: missing exported parity component ${name}`);
    const Comp = name.startsWith("Mob") ? wrapMobObserver(rawComp) : rawComp;
    const r = createTreeRenderer(Comp);
    const steps = [];
    const contentTexts = [];
    r.render({});
    for (let step = 0; step < 4; step += 1) {
      if (step > 0) {
        assert.equal(r.tree?.tag, "section", `${profile} ${name}: expected outer <section>`);
        const incBtn = r.tree.children[0];
        assert.equal(incBtn?.tag, "button", `${profile} ${name}: expected primary increment <button>`);
        incBtn.props.onClick({});
        const innerBtn = findInnerButton(r.tree.children.slice(1));
        if (innerBtn) {
          innerBtn.props.onClick({});
        }
      }
      steps.push(serializeNode(r.tree));
      contentTexts.push(textOf(r.tree.children.slice(1)));
    }
    r.unmount();

    if (
      name === "PrevHookGet" ||
      name === "PrevHookWith" ||
      name === "PrevInlineGet" ||
      name === "PrevInlineJsx"
    ) {
      assert.deepEqual(
        contentTexts,
        ["0 was -1", "1 was 0", "2 was 1", "3 was 2"],
        `${profile} ${name}: use_previous ref value did not track previous render`
      );
    }
    if (name === "NzState") {
      assert.deepEqual(
        contentTexts,
        ["h0.0", "h-0.0", "h0.0", "h-0.0"],
        `${profile} NzState: -0.0 -> 0.0 transition froze in optimized build`
      );
    }
    if (name === "NodesMounted" || name === "NodesMountedIter") {
      assert.deepEqual(
        contentTexts,
        ["0/0", "1/2", "2/2", "3/2"],
        `${profile} ${name}: mounted NodeRef count froze`
      );
    }
    if (name === "ItSorted" || name === "SoBy" || name === "SoUnstable" || name === "SoCached" || name === "SoInline") {
      assert.deepEqual(
        contentTexts,
        ["h0/ba", "h1/ba", "h2/ab", "h3/ab"],
        `${profile} ${name}: ref sort froze in optimized build`
      );
    }
    if (name === "NtNamedRawVec") {
      assert.deepEqual(
        contentTexts,
        ["h0/0", "h1/0", "h2/2", "h3/3"],
        `${profile} NtNamedRawVec: user struct RawVec<T> with Cell froze`
      );
    }
    if (name === "NtStrongCount" || name === "NtWeakCount") {
      const expectedCounts = name === "NtStrongCount"
        ? ["h0/1", "h1/1", "h2/2", "h3/3"]
        : ["h0/0", "h1/0", "h2/1", "h3/2"];
      assert.deepEqual(
        contentTexts,
        expectedCounts,
        `${profile} ${name}: Rc refcount observation froze`
      );
    }
    if (name === "CbDequeRetain") {
      assert.deepEqual(
        contentTexts,
        ["h0/0", "h1/0", "h2/1", "h3/1"],
        `${profile} CbDequeRetain: VecDeque::retain over refs froze`
      );
    }

    if (profile === "dev") {
      assert.ok(
        new Set(steps).size > 1,
        `dev ${name}: parity fixture never changed across 4 steps: ${steps[0]}`
      );
      devSnapshots[name] = steps;
    } else {
      const expected = devSnapshots[name];
      for (let step = 0; step < steps.length; step += 1) {
        assert.equal(
          steps[step],
          expected[step],
          `${profile} ${name} diverged from dev at step ${step}`
        );
      }
    }
  }

  // 8. `rcbox` HostBox<Rc/Arc> semantics + cross-profile parity (7 exported functions).
  for (const [fnName, expected] of RCBOX_CASES) {
    const fn = mod[fnName];
    assert.equal(typeof fn, "function", `${profile}: missing exported rcbox function ${fnName}`);
    const actual = fn();
    assert.equal(
      actual,
      expected,
      `${profile} ${fnName}: unexpected HostBox<Rc/Arc> semantics`
    );
    if (profile === "dev") {
      devRcbox[fnName] = actual;
    } else {
      assert.equal(
        actual,
        devRcbox[fnName],
        `${profile} ${fnName}: diverged from dev`
      );
    }
  }

  // 9. `mret` memo-retention parity + emitted cache check (single-field newtypes, Duration, NonZero, VecDeque, Deep)
  //    and `CtlState` positive control.
  {
    const emittedSrc = fs.readFileSync(report.program, "utf8");
    const cAliasMatch = emittedSrc.match(/\bc as ([\w$]+)/);
    const cAlias = cAliasMatch ? cAliasMatch[1] : null;
    const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const slotRe = cAlias ? new RegExp(`${escapeRe(cAlias)}\\((\\d+)\\)`) : null;
    const findBody = (fnName, seen = new Set()) => {
      if (seen.has(fnName)) return "";
      seen.add(fnName);
      const re = new RegExp(
        `(?:^|\\n)(?:export )?(?:const|function|var|let)\\s+${escapeRe(fnName)}(?![\\w$])[\\s\\S]*?(?=\\n(?:export )?(?:const|function|var|let)\\s+|$)`
      );
      const m = emittedSrc.match(re);
      if (!m) {
        const aliasRe = new RegExp(`(?<![\\w$])([\\w$]+)\\s+as\\s+${escapeRe(fnName)}(?![\\w$])`);
        const am = emittedSrc.match(aliasRe);
        return am ? findBody(am[1], seen) : "";
      }
      const body = m[0];
      if (slotRe && slotRe.test(body)) return body;
      const deleg = body.match(/return\s+(?:\/\*#__NOINLINE__\*\/)?([\w$]+)\(/);
      if (deleg && deleg[1] !== cAlias) {
        const inner = findBody(deleg[1], seen);
        if (inner) return inner;
      }
      return body;
    };
    for (const name of MRET_CACHE_COMPONENTS) {
      const Comp = mod[name];
      assert.equal(typeof Comp, "function", `${profile}: missing mret component ${name}`);
      const r = createTreeRenderer(Comp);
      r.render({});
      const snap = serializeNode(r.tree);
      r.unmount();
      if (profile === "dev") {
        devSnapshots[name] = [snap];
      } else {
        assert.equal(snap, devSnapshots[name][0], `${profile} ${name} diverged from dev`);
        assert.ok(slotRe, `${profile}: missing react/compiler-runtime c() import`);
        const body = findBody(name);
        const slotMatch = body.match(slotRe);
        assert.ok(
          slotMatch && Number(slotMatch[1]) >= 2,
          `${profile} ${name}: lost React memo caching (expected c(>=2), got ${slotMatch ? slotMatch[0] : "none"})`
        );
      }
    }
    if (profile === "release-speed") {
      assert.ok(slotRe, "release-speed: missing c() import");
      const ctlBody = findBody("CtlState");
      const slotMatch = ctlBody.match(slotRe);
      assert.ok(
        slotMatch && Number(slotMatch[1]) >= 6,
        `release-speed CtlState: positive control lost slice-helper memoization (got ${slotMatch ? slotMatch[0] : "none"}, body=${ctlBody.slice(0, 200)})`
      );
    }
  }

  // 10. `f32` JS->Rust boundary rounding + repeated React prop render consistency + `-0.0 - 0.0`.
  {
    assert.equal(mod.f32Acceptable(1.00000001), true, `${profile}: f32Acceptable(1.00000001)`);
    assert.equal(mod.f32Threshold(16777217), false, `${profile}: f32Threshold(16777217)`);
    assert.equal(mod.f32Threshold(16777218), true, `${profile}: f32Threshold(16777218)`);
    assert.equal(
      mod.f32SliceThreshold([16777217]),
      false,
      `${profile}: f32SliceThreshold([16777217]) plain array`
    );
    assert.equal(
      mod.f32SliceThreshold(new Float32Array([16777217])),
      false,
      `${profile}: f32SliceThreshold(Float32Array([16777217]))`
    );
    assert.equal(
      Object.is(mod.negZeroSub(), -0),
      true,
      `${profile}: negZeroSub() must preserve -0.0`
    );

    const seen = [];
    const r = createTreeRenderer(mod.F32Threshold);
    const onCheck = (v) => seen.push(v);
    r.render({ value: 1.0, onCheck });
    assert.equal(textOf(byTestId(r.tree, "f32-status")), "Within limit", `${profile}: exact 1.0`);
    // Two consecutive identical renders with 1.00000001 must BOTH agree on 1.0 ("Within limit").
    for (let pass = 1; pass <= 2; pass += 1) {
      r.render({ value: 1.00000001, onCheck });
      assert.equal(
        textOf(byTestId(r.tree, "f32-status")),
        "Within limit",
        `${profile}: F32Threshold render ${pass} must round 1.00000001 to 1.0`
      );
      byTestId(r.tree, "f32-read").props.onClick({});
    }
    r.unmount();
    assert.deepEqual(
      seen,
      [1, 1],
      `${profile}: F32Threshold click callback must report Math.fround(1.00000001) === 1 on both cold and cached renders`
    );
  }

  // 11. Fixed-size `[T; N]` export/import representation consistency (`Array.isArray`, `.map`, `JSON.stringify`, round-trip).
  {
    const vals = mod.arrDiagonal(2);
    assert.equal(Array.isArray(vals), true, `${profile}: arrDiagonal(2) must return a plain JS Array`);
    assert.deepEqual(vals, [2, 2, 2, 2], `${profile}: arrDiagonal(2) contents`);
    assert.deepEqual(
      vals.map((n) => n.toFixed(2)),
      ["2.00", "2.00", "2.00", "2.00"],
      `${profile}: arrDiagonal(2).map(toFixed) must produce strings`
    );
    assert.equal(JSON.stringify(vals), "[2,2,2,2]", `${profile}: JSON.stringify(arrDiagonal(2))`);
    assert.equal(typeof vals.push, "function", `${profile}: arrDiagonal(2) must have .push`);
    assert.equal(mod.arrFirst4(vals), 2, `${profile}: arrFirst4(arrDiagonal(2)) round-trip`);
    assert.equal(
      mod.arrFirst4([1.00000001, 0, 0, 0]),
      1,
      `${profile}: arrFirst4 must narrow f32 elements with Math.fround`
    );

    const vals8 = mod.arrF648(1.5);
    assert.equal(Array.isArray(vals8), true, `${profile}: arrF648(1.5) must return a plain JS Array`);
    assert.equal(mod.arrSum8(vals8), 12, `${profile}: arrSum8(arrF648(1.5)) round-trip`);

    const bytes4 = mod.arrU84(7);
    assert.equal(Array.isArray(bytes4), true, `${profile}: arrU84(7) must return a plain JS Array`);
    assert.deepEqual(bytes4, [7, 8, 9, 10], `${profile}: arrU84(7) contents`);
  }

  // 12. `use_sync_external_store` resubscription when `room` prop changes (`ChatRoom`).
  {
    mod.chatReset();
    const r = createTreeRenderer(mod.ChatRoom);
    r.render({ room: "alpha" });
    assert.equal(textOf(byTestId(r.tree, "chat-room")), "alpha: ", `${profile}: initial alpha room`);
    assert.equal(mod.chatListenerCount("alpha"), 1, `${profile}: subscribed to alpha`);

    mod.chatSend("alpha", "hi");
    assert.equal(textOf(byTestId(r.tree, "chat-room")), "alpha: hi", `${profile}: alpha receives message`);

    r.render({ room: "beta" });
    assert.equal(textOf(byTestId(r.tree, "chat-room")), "beta: ", `${profile}: switched to beta room`);
    assert.equal(mod.chatListenerCount("alpha"), 0, `${profile}: unsubscribed from alpha on room switch`);
    assert.equal(mod.chatListenerCount("beta"), 1, `${profile}: subscribed to beta on room switch`);

    mod.chatSend("beta", "yo");
    assert.equal(textOf(byTestId(r.tree, "chat-room")), "beta: yo", `${profile}: beta receives new message`);

    mod.chatSend("alpha", "late");
    assert.equal(textOf(byTestId(r.tree, "chat-room")), "beta: yo", `${profile}: alpha message does not disturb beta`);
    r.unmount();
    assert.equal(mod.chatListenerCount("beta"), 0, `${profile}: unsubscribed from beta on unmount`);
  }

  console.log(`PARITY_${profile.toUpperCase().replace("-", "_")}_OK`);
}
EOF

echo "==> Building isolated single-component parity crates (sort, VecDeque::retain, NodeRef iter, Box<dyn Trait>)"
iso_specs=(
	"iso_sort|SoKey|h0/ba,h1/ba,h2/ab,h3/ab"
	"iso_deque_retain|CbDequeRetain|h0/0,h1/0,h2/1,h3/1"
	"iso_nodes_iter|NodesMountedIter|0/0,1/2,2/2,3/2"
	"iso_dyn_boxes|DyBoxes|h0/5,h1/5,h2/9,h3/11"
	"iso_dyn_mk|BdMk|h0/3,h1/3,h2/5,h3/6"
	"iso_dyn_two|BdTwo|h0/2,h1/2,h2/22,h3/32"
	"iso_dyn_form|BdForm|h0/false,false,h1/false,false,h2/true,false,h3/true,true"
	"iso_dyn_rules|BdRules|h0/,h1/,h2/a big,h3/a big"
	"iso_list_reorder|Scores|30,10,20,,20,10,30,,30,10,20,,20,10,30,"
	"iso_value_read_too_late|TodoFooter|t1|t2|t3|t4|add|2 left,t1|t2|t3|t4|t5|add|2 left,t1|t2|t3|t4|t5|t6|add|2 left,t1|t2|t3|t4|t5|t6|t7|add|2 left"
)

for spec in "${iso_specs[@]}"; do
	iso_name="${spec%%|*}"
	iso_dir="$tmp/$iso_name"
	mkdir -p "$iso_dir/src"
	cat >"$iso_dir/Cargo.toml" <<EOF
[package]
name = "$iso_name"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react" }
EOF
	cp "$root/Cargo.lock" "$iso_dir/Cargo.lock"
	case "$iso_name" in
		iso_sort)
			cat >"$iso_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires_react::prelude::*;
fn s_key(rs: &[(char, Ref<i32>)]) -> String {
    let mut v = rs.to_vec();
    v.sort_by_key(|(_, r)| -r.get());
    v.into_iter().map(|(c, _)| c).collect()
}
#[component(export)]
pub fn SoKey() -> Element {
    let (st, set) = use_state(|| 0_i32);
    let n = st.get();
    let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32));
    let v = s_key(&[('b', b), ('a', a)]);
    rsx! {
        <section>
            <button type="button" on_click={move |_| set.update(|x| *x + 1)}>"+"</button>
            <div>
                <button type="button" class="inner" on_click={move |_| a.set(n + 1)}>"h"</button>
                <p>{n}"/"{v}</p>
            </div>
        </section>
    }
}
EOF
			;;
		iso_deque_retain)
			cat >"$iso_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use std::collections::VecDeque;
use mires_react::prelude::*;
fn f_deque(rs: &[Ref<i32>]) -> i32 {
    let mut v: VecDeque<Ref<i32>> = rs.iter().copied().collect();
    v.retain(|r| r.get() > 1);
    v.len() as i32
}
#[component(export)]
pub fn CbDequeRetain() -> Element {
    let (st, set) = use_state(|| 0_i32);
    let n = st.get();
    let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32));
    let v = f_deque(&[a, b]);
    rsx! {
        <section>
            <button type="button" on_click={move |_| set.update(|x| *x + 1)}>"+"</button>
            <div>
                <button type="button" class="inner" on_click={move |_| a.set(n + 1)}>"h"</button>
                <p>{n}"/"{v}</p>
            </div>
        </section>
    }
}
EOF
			;;
		iso_nodes_iter)
			cat >"$iso_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires_react::prelude::*;
#[inline(never)]
fn mounted(refs: std::slice::Iter<'_, NodeRef>) -> i32 {
    refs.filter(|r| r.current().is_some()).count() as i32
}
#[component(export)]
pub fn NodesMountedIter() -> Element {
    let (st, set) = use_state(|| 0_i32);
    let n = st.get();
    let (a, b) = (use_dom_ref(), use_dom_ref());
    let k = mounted([a, b].iter());
    rsx! {
        <section>
            <button type="button" on_click={move |_| set.update(|x| *x + 1)}>"+"</button>
            <div node_ref={a}><p node_ref={b}>{n}"/"{k}</p></div>
        </section>
    }
}
EOF
			;;
		iso_dyn_boxes)
			cat >"$iso_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires_react::prelude::*;
trait Val { fn v(&self) -> i32; }
impl Val for Ref<i32> { fn v(&self) -> i32 { self.get() } }
struct Plus(Ref<i32>, i32);
impl Val for Plus { fn v(&self) -> i32 { self.0.with_ref(|x| *x) + self.1 } }
fn sum_box(xs: &[Box<dyn Val>]) -> i32 { let mut t = 0; for x in xs { t += x.v(); } t }
#[component(export)]
pub fn DyBoxes() -> Element {
    let (st, set) = use_state(|| 0_i32);
    let n = st.get();
    let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32));
    let v = sum_box(&[Box::new(a), Box::new(Plus(b, 3)), Box::new(Plus(a, 1))]);
    rsx! {
        <section>
            <button type="button" on_click={move |_| set.update(|x| *x + 1)}>"+"</button>
            <div>
                <button type="button" class="inner" on_click={move |_| a.set(n + 1)}>"h"</button>
                <p>{n}"/"{v}</p>
            </div>
        </section>
    }
}
EOF
			;;
		iso_dyn_mk)
			cat >"$iso_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires_react::prelude::*;
trait Val { fn v(&self) -> i32; }
impl Val for Ref<i32> { fn v(&self) -> i32 { self.get() } }
struct Plus(Ref<i32>, i32);
impl Val for Plus { fn v(&self) -> i32 { self.0.with_ref(|x| *x) + self.1 } }
fn mk_box(r: Ref<i32>, k: i32) -> Box<dyn Val> { if k == 0 { Box::new(r) } else { Box::new(Plus(r, k)) } }
fn sum_box(xs: &[Box<dyn Val>]) -> i32 { let mut t = 0; for x in xs { t += x.v(); } t }
#[component(export)]
pub fn BdMk() -> Element {
    let (st, set) = use_state(|| 0_i32);
    let n = st.get();
    let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32));
    let v = sum_box(&[mk_box(a, 0), mk_box(b, 2)]);
    rsx! {
        <section>
            <button type="button" on_click={move |_| set.update(|x| *x + 1)}>"+"</button>
            <div>
                <button type="button" class="inner" on_click={move |_| a.set(n + 1)}>"h"</button>
                <p>{n}"/"{v}</p>
            </div>
        </section>
    }
}
EOF
			;;
		iso_dyn_two)
			cat >"$iso_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires_react::prelude::*;
trait Val { fn v(&self) -> i32; }
impl Val for Ref<i32> { fn v(&self) -> i32 { self.get() } }
struct Plus(Ref<i32>, i32);
impl Val for Plus { fn v(&self) -> i32 { self.0.with_ref(|x| *x) + self.1 } }
fn sum_two(x: Box<dyn Val>, y: Box<dyn Val>) -> i32 { x.v() * 10 + y.v() }
#[component(export)]
pub fn BdTwo() -> Element {
    let (st, set) = use_state(|| 0_i32);
    let n = st.get();
    let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32));
    let v = sum_two(Box::new(a), Box::new(Plus(b, 1)));
    rsx! {
        <section>
            <button type="button" on_click={move |_| set.update(|x| *x + 1)}>"+"</button>
            <div>
                <button type="button" class="inner" on_click={move |_| a.set(n + 1)}>"h"</button>
                <p>{n}"/"{v}</p>
            </div>
        </section>
    }
}
EOF
			;;
		iso_dyn_form)
			cat >"$iso_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires_react::prelude::*;
trait Field {
    fn dirty(&self) -> bool;
    fn show(&self) -> String { format!("{}", self.dirty()) }
}
struct Txt(Ref<String>);
struct Num { r: Ref<i32>, init: i32 }
impl Field for Txt { fn dirty(&self) -> bool { self.0.with_ref(|s| !s.is_empty()) } }
impl Field for Num { fn dirty(&self) -> bool { self.r.get() != self.init } }
fn dirty(fs: &[Box<dyn Field>]) -> String { fs.iter().map(|f| f.show()).collect::<Vec<_>>().join(",") }
#[component(export)]
pub fn BdForm() -> Element {
    let (st, set) = use_state(|| 0_i32);
    let n = st.get();
    let (t, k) = (use_ref(String::new), use_ref(|| 0_i32));
    let v = dirty(&[Box::new(Txt(t)), Box::new(Num { r: k, init: 0 })]);
    rsx! {
        <section>
            <button type="button" on_click={move |_| set.update(|x| *x + 1)}>"+"</button>
            <div>
                <button type="button" class="inner" on_click={move |_| { t.set("x".into()); if n > 1 { k.set(n); } }}>"h"</button>
                <p>{n}"/"{v}</p>
            </div>
        </section>
    }
}
EOF
			;;
		iso_dyn_rules)
			cat >"$iso_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires_react::prelude::*;
struct Form { rules: Vec<Box<dyn Fn() -> Option<String>>> }
fn errs(f: &Form) -> String { f.rules.iter().filter_map(|r| r()).collect::<Vec<_>>().join(";") }
#[component(export)]
pub fn BdRules() -> Element {
    let (st, set) = use_state(|| 0_i32);
    let n = st.get();
    let (a, b) = (use_ref(|| 0_i32), use_ref(|| 1_i32));
    let v = errs(&Form {
        rules: vec![
            Box::new(move || (a.get() > 1).then(|| "a big".to_owned())),
            Box::new(move || (b.get() > 5).then(|| "b big".to_owned())),
        ],
    });
    rsx! {
        <section>
            <button type="button" on_click={move |_| set.update(|x| *x + 1)}>"+"</button>
            <div>
                <button type="button" class="inner" on_click={move |_| a.set(n + 1)}>"h"</button>
                <p>{n}"/"{v}</p>
            </div>
        </section>
    }
}
EOF
			;;
		iso_list_reorder)
			cat >"$iso_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires_react::prelude::*;
#[component(export)]
pub fn Scores() -> Element {
    let (flipped, set_flipped) = use_state(|| false);
    let (items, _) = use_state(|| vec![30_u32, 10, 20]);
    let mut lis: Vec<Element> = Vec::new();
    for s in items.get() {
        lis.push(rsx! { <li key={s}>{s}","</li> });
    }
    if flipped.get() {
        lis.reverse();
    }
    rsx! {
        <section>
            <button type="button" on_click={move |_| set_flipped.update(|v| !v)}>"flip"</button>
            <ol>{lis}</ol>
        </section>
    }
}
EOF
			;;
		iso_value_read_too_late)
			cat >"$iso_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires_react::prelude::*;
#[derive(Clone, PartialEq)]
pub struct Todo {
    id: u32,
    title: String,
    done: bool,
}
#[component(export)]
pub fn TodoFooter() -> Element {
    let (todos, set) = use_state(|| {
        (1..5_u32)
            .map(|i| Todo {
                id: i,
                title: format!("t{i}|"),
                done: i % 2 == 0,
            })
            .collect::<Vec<_>>()
    });
    let mut list = todos.get();
    let mut rows: Vec<Element> = list
        .iter()
        .map(|t| rsx! { <li key={t.id}>{t.title.clone()}</li> })
        .collect();
    list.retain(|t| !t.done);
    rows.push(rsx! { <li key="add">"add|"</li> });
    rsx! {
        <section>
            <button type="button" on_click={move |_| set.update(|v| {
                let mut v = v.clone();
                let i = v.len() as u32 + 1;
                v.push(Todo { id: i, title: format!("t{i}|"), done: true });
                v
            })}>"+"</button>
            <div>
                <ul>{rows}</ul>
                <p>{list.len() as u32}" left"</p>
            </div>
        </section>
    }
}
EOF
			;;
	esac
	for profile in dev release-fast release-speed release-size; do
		"$cargo_mires" build \
			--manifest-path "$iso_dir/Cargo.toml" \
			--profile "$profile" \
			--message-format json \
			--out-dir "$iso_dir/out-$profile" \
			--target-dir "$target_dir" \
			--mires-root "$root" >"$iso_dir/report-$profile.json"
	done
done

TMP_DIR="$tmp" HARNESS_DIR="$harness_dir" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import moduleApi from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const tmpDir = process.env.TMP_DIR;
const harnessDir = process.env.HARNESS_DIR;
moduleApi.register(pathToFileURL(path.join(harnessDir, "loader.mjs")).href, { data: { harnessDir } });
const { __withInstance, __flushEffects } = await import(pathToFileURL(path.join(harnessDir, "react.mjs")).href);

function createTreeRenderer(rootComp) {
  const instances = new Map();
  let latestTree = null;
  let dirty = false;
  let active = false;
  function cleanup(inst) { inst.unmounted = true; for (const fn of inst.cleanups) fn(); inst.cleanups.length = 0; }
  function renderNode(el, keyPath) {
    if (el === null || el === undefined || typeof el === "boolean") return null;
    if (typeof el === "string" || typeof el === "number") return { kind: "text", text: String(el) };
    if (Array.isArray(el)) return el.map((c, i) => renderNode(c, `${keyPath}[${i}]`));
    if (typeof el.type === "function") {
      let inst = instances.get(keyPath);
      if (!inst) {
        inst = { type: el.type, hooks: [], cleanups: [], unmounted: false, onUpdate() { if (active) dirty = true; else rerender(); } };
        instances.set(keyPath, inst);
      }
      return renderNode(__withInstance(inst, () => el.type(el.props ?? {})), `${keyPath}>0`);
    }
    const rawKids = el.props?.children;
    const kids = rawKids === undefined ? [] : Array.isArray(rawKids) ? rawKids.map((c, i) => renderNode(c, `${keyPath}/${i}`)) : [renderNode(rawKids, `${keyPath}/0`)];
    const node = { kind: "element", tag: el.type, props: el.props ?? {}, children: kids };
    if (el.props?.ref && typeof el.props.ref === "object" && "current" in el.props.ref) {
      el.props.ref.current = { tag: el.type };
    }
    return node;
  }
  function rerender() {
    active = true;
    try {
      let passes = 0;
      do {
        dirty = false;
        latestTree = renderNode({ type: rootComp, props: {} }, "root");
        __flushEffects();
        passes += 1;
        if (passes > 16) throw new Error("exceeded 16 rerender passes");
      } while (dirty);
    } finally {
      active = false;
    }
    return latestTree;
  }
  return {
    render() { return rerender(); },
    unmount() { for (const inst of instances.values()) cleanup(inst); instances.clear(); },
    get tree() { return latestTree; },
  };
}
function textOf(node) {
  if (!node) return "";
  if (Array.isArray(node)) return node.map(textOf).join("");
  return node.kind === "text" ? node.text : (node.children ?? []).map(textOf).join("");
}
function findInnerButton(node) {
  if (!node) return null;
  if (Array.isArray(node)) { for (const x of node) { const h = findInnerButton(x); if (h) return h; } return null; }
  if (node.kind !== "element") return null;
  if (node.tag === "button" && (node.props.className === "inner" || node.props.class === "inner")) return node;
  for (const c of node.children ?? []) { const h = findInnerButton(c); if (h) return h; }
  return null;
}

const ISO_CASES = [
  ["iso_sort", "SoKey", ["h0/ba", "h1/ba", "h2/ab", "h3/ab"]],
  ["iso_deque_retain", "CbDequeRetain", ["h0/0", "h1/0", "h2/1", "h3/1"]],
  ["iso_nodes_iter", "NodesMountedIter", ["0/0", "1/2", "2/2", "3/2"]],
  ["iso_dyn_boxes", "DyBoxes", ["h0/5", "h1/5", "h2/9", "h3/11"]],
  ["iso_dyn_mk", "BdMk", ["h0/3", "h1/3", "h2/5", "h3/6"]],
  ["iso_dyn_two", "BdTwo", ["h0/2", "h1/2", "h2/22", "h3/32"]],
  ["iso_dyn_form", "BdForm", ["h0/false,false", "h1/false,false", "h2/true,false", "h3/true,true"]],
  ["iso_dyn_rules", "BdRules", ["h0/", "h1/", "h2/a big", "h3/a big"]],
  ["iso_list_reorder", "Scores", ["30,10,20,", "20,10,30,", "30,10,20,", "20,10,30,"]],
  [
    "iso_value_read_too_late",
    "TodoFooter",
    [
      "t1|t2|t3|t4|add|2 left",
      "t1|t2|t3|t4|t5|add|2 left",
      "t1|t2|t3|t4|t5|t6|add|2 left",
      "t1|t2|t3|t4|t5|t6|t7|add|2 left",
    ],
  ],
];

for (const [isoName, compName, expected] of ISO_CASES) {
  for (const profile of ["dev", "release-fast", "release-speed", "release-size"]) {
    const report = JSON.parse(fs.readFileSync(path.join(tmpDir, isoName, `report-${profile}.json`), "utf8"));
    const mod = await import(`${pathToFileURL(report.program).href}?iso=${isoName}&profile=${profile}`);
    const r = createTreeRenderer(mod[compName]);
    r.render();
    const texts = [];
    for (let step = 0; step < 4; step += 1) {
      if (step > 0) {
        r.tree.children[0].props.onClick({});
        const innerBtn = findInnerButton(r.tree.children.slice(1));
        if (innerBtn) innerBtn.props.onClick({});
      }
      texts.push(textOf(r.tree.children.slice(1)));
    }
    r.unmount();
    assert.deepEqual(texts, expected, `isolated ${isoName} (${profile}): froze or diverged`);
  }
}
console.log("ISOLATED_PARITY_OK");
EOF

echo "==> Building isolated use_sync_external_store capture-identity crate across all 4 profiles"
sync_id_dir="$tmp/iso_sync_store_identity"
mkdir -p "$sync_id_dir/src"
cat >"$sync_id_dir/Cargo.toml" <<EOF
[package]
name = "iso_sync_store_identity"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react" }
EOF
cp "$root/Cargo.lock" "$sync_id_dir/Cargo.lock"
cat >"$sync_id_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use std::rc::Rc;
use mires::{js_export, JsFn, JsValue};
use mires_react::{use_state, use_sync_external_store, Callback};

fn listen(key: JsValue, notify: Callback<()>) -> Option<Box<dyn FnOnce()>> {
    let sub: JsFn<(JsValue, JsValue), JsValue> = mires::js!(globalThis.__miresSyncListen).read();
    let cb: JsFn<(), ()> = JsFn::new(move || notify.emit(()));
    let unsub: JsFn<(), ()> = sub.call2(key, cb.as_value()).read();
    Some(Box::new(move || unsub.call0()))
}

fn read(key: JsValue) -> i32 {
    let f: JsFn<(JsValue,), i32> = mires::js!(globalThis.__miresSyncRead).read();
    f.call1(key)
}

#[js_export]
pub fn direct(key: JsValue) -> i32 {
    use_sync_external_store(
        move |notify| listen(key, notify),
        move || read(key),
        None::<fn() -> i32>,
    )
    .get()
}

#[js_export]
pub fn stable_rc(key: JsValue) -> i32 {
    let (state, _) = use_state(move || Rc::new(key));
    let shared = state.get();
    let key = *shared;
    use_sync_external_store(
        move |notify| listen(*shared, notify),
        move || read(key),
        None::<fn() -> i32>,
    )
    .get()
}

#[js_export]
pub fn stable_string() -> i32 {
    let sub = String::from("room");
    use_sync_external_store(
        move |notify| listen(JsValue::erase(sub.as_str()), notify),
        || read(JsValue::erase("room")),
        None::<fn() -> i32>,
    )
    .get()
}
EOF

for profile in dev release-fast release-speed release-size; do
	"$cargo_mires" build \
		--manifest-path "$sync_id_dir/Cargo.toml" \
		--profile "$profile" \
		--message-format json \
		--out-dir "$sync_id_dir/out-$profile" \
		--target-dir "$target_dir" \
		--mires-root "$root" >"$sync_id_dir/report-$profile.json"
done

TMP_DIR="$tmp" HARNESS_DIR="$harness_dir" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import moduleApi from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const tmpDir = process.env.TMP_DIR;
const harnessDir = process.env.HARNESS_DIR;
moduleApi.register(pathToFileURL(path.join(harnessDir, "loader.mjs")).href, { data: { harnessDir } });
const { __withInstance, __flushEffects } = await import(pathToFileURL(path.join(harnessDir, "react.mjs")).href);

function mountHook(renderFn) {
  let latest = null;
  let dirty = false;
  let active = false;
  const inst = {
    hooks: [],
    cleanups: [],
    unmounted: false,
    onUpdate() {
      if (active) dirty = true;
      else render();
    },
  };
  function render() {
    active = true;
    try {
      let passes = 0;
      do {
        dirty = false;
        latest = __withInstance(inst, renderFn);
        __flushEffects();
        passes += 1;
        if (passes > 16) throw new Error("exceeded 16 rerender passes");
      } while (dirty);
    } finally {
      active = false;
    }
    return latest;
  }
  return {
    render,
    unmount() {
      inst.unmounted = true;
      for (const fn of inst.cleanups) fn();
      inst.cleanups.length = 0;
    },
    get value() { return latest; },
  };
}

for (const profile of ["dev", "release-fast", "release-speed", "release-size"]) {
  const report = JSON.parse(fs.readFileSync(path.join(tmpDir, "iso_sync_store_identity", `report-${profile}.json`), "utf8"));
  const mod = await import(`${pathToFileURL(report.program).href}?syncid=${profile}`);

  // 1. Connect-notify store with stable Rc capture: must attach ONCE (not loop/resubscribe).
  {
    const key = {};
    let attaches = 0;
    let detaches = 0;
    let value = 0;
    globalThis.__miresSyncRead = () => value;
    globalThis.__miresSyncListen = (k, notify) => {
      assert.equal(k, key, `${profile}: connect-notify store identity changed`);
      if (++attaches <= 4) {
        value += 1;
        notify();
      }
      return () => { detaches += 1; };
    };
    const m = mountHook(() => mod.stableRc(key));
    m.render();
    assert.equal(m.value, 1, `${profile}: stableRc connect-notify rendered value`);
    assert.equal(attaches, 1, `${profile}: stableRc connect-notify must attach once`);
    m.unmount();
    assert.equal(detaches, 1, `${profile}: stableRc connect-notify detach count`);
  }

  // 2. Stable JsValue, stable Rc, stable String, distinct Arrays, and distinct Proxy arrays (0 traps).
  const check = (label, hook, first, last) => {
    let attaches = 0;
    let detaches = 0;
    let traps = 0;
    const listeners = new Map();
    const values = new Map();
    globalThis.__miresSyncListen = (k, f) => {
      attaches += 1;
      listeners.set(k, f);
      return () => {
        detaches += 1;
        listeners.delete(k);
      };
    };
    globalThis.__miresSyncRead = (k) => values.get(k) || 0;
    const makeProxy = () =>
      new Proxy([], {
        ownKeys(target) { traps += 1; return Reflect.ownKeys(target); },
        get(target, k) { traps += 1; return Reflect.get(target, k); },
        getPrototypeOf(target) { traps += 1; return Reflect.getPrototypeOf(target); },
      });
    const firstKey = first === "__PROXY__" ? makeProxy() : first;
    const lastKey = last === "__PROXY__" ? makeProxy() : last;
    let key = firstKey;
    const m = mountHook(() => hook(key));
    for (let i = 0; i < 3; i += 1) m.render();
    const stableAttaches = attaches;
    key = lastKey;
    m.render();
    values.set(lastKey, 9);
    listeners.get(lastKey)?.();
    assert.equal(m.value, 9, `${profile} [${label}]: updated snapshot`);
    assert.equal(listeners.has(lastKey), true, `${profile} [${label}]: subscribed to last key`);
    if (firstKey !== lastKey) {
      assert.equal(listeners.has(firstKey), false, `${profile} [${label}]: unsubscribed from first key`);
    } else {
      assert.equal(stableAttaches, 1, `${profile} [${label}]: unchanged key must keep 1 subscription`);
      assert.equal(attaches, 1, `${profile} [${label}]: total attaches must stay 1`);
    }
    assert.equal(traps, 0, `${profile} [${label}]: capture equality must not invoke Proxy traps`);
    m.unmount();
    assert.equal(attaches, detaches, `${profile} [${label}]: attaches === detaches`);
    assert.equal(listeners.size, 0, `${profile} [${label}]: no leaked listeners`);
  };

  const k1 = {};
  check("stable JsValue", mod.direct, k1, k1);
  const k2 = {};
  check("stable Rc", mod.stableRc, k2, k2);
  check("stable String", () => mod.stableString(), "room", "room");
  check("distinct arrays", mod.direct, [1, 2], [1, 2]);
  check("distinct proxy arrays", mod.direct, "__PROXY__", "__PROXY__");
}
console.log("SYNC_STORE_IDENTITY_PARITY_OK");
EOF

echo "==> Building isolated React regression crates (Unicode State+format/repeat, JsFn getter prop, HostBox total) across all 4 profiles"
iso_r_dir="$tmp/iso_react_regressions"
mkdir -p "$iso_r_dir"
for rcase in r1_unicode_pad r2_unicode_repeat r3_jsfn_getter r4_hostbox_total; do
	rc_dir="$iso_r_dir/$rcase"
	mkdir -p "$rc_dir/src"
	cp "$root/Cargo.lock" "$rc_dir/Cargo.lock"
	cat >"$rc_dir/Cargo.toml" <<EOF
[package]
name = "$rcase"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react" }
EOF
	case "$rcase" in
		r1_unicode_pad)
			cat >"$rc_dir/src/lib.rs" <<'EOF'
use mires_react::prelude::*;
#[component(export)]
pub fn App() -> Element {
    let (name, set_name) = use_state(|| "Zoë".to_string());
    let (n, set_n) = use_state(|| 7u32);
    rsx! { <div>
        <button id="go" on_click={move |_| { set_name.set("Привет".to_string()); set_n.update(|n| n + 1); }}>"next"</button>
        <b>{name.get()}</b><i>{format!("{:>5}", n.get())}</i>
    </div> }
}
EOF
			;;
		r2_unicode_repeat)
			cat >"$rc_dir/src/lib.rs" <<'EOF'
use mires_react::prelude::*;
#[component(export)]
pub fn App() -> Element {
    let (name, set_name) = use_state(|| "£".to_string());
    let (n, set_n) = use_state(|| 7u32);
    rsx! { <div>
        <button id="go" on_click={move |_| { set_name.set("Привет".to_string()); set_n.update(|n| n + 1); }}>"next"</button>
        <b>{name.get()}</b><i>{"-".repeat(n.get() as usize)}</i>
    </div> }
}
EOF
			;;
		r3_jsfn_getter)
			cat >"$rc_dir/host.mjs" <<'EOF'
import { jsx } from "react/jsx-runtime";
export function Readout({ getText }) { return jsx("span", { children: getText() }); }
EOF
			cat >"$rc_dir/src/lib.rs" <<'EOF'
use mires::prelude::*;
use mires_react::prelude::*;
extern_components! { module = "./host.mjs"; pub fn Readout(get_text: JsFn<(), JsValue>); }
#[component(export)]
pub fn App() -> Element {
    let (n, set_n) = use_state(|| 1u32);
    let get_text = JsFn::<(), JsValue>::new(move || JsString::new(&format!("n is {}", n.get())).as_value());
    rsx! { <div>
        <button id="go" on_click={move |_| set_n.update(|n| n + 1)}>"next"</button>
        <b>{n.get()}</b><i><Readout get_text={get_text} /></i>
    </div> }
}
EOF
			;;
		r4_hostbox_total)
			cat >"$rc_dir/src/lib.rs" <<'EOF'
use mires::prelude::*;
use mires_react::prelude::*;
use std::rc::Rc;
struct Cart { amounts: Vec<HostBox<i32>> }
impl Cart { fn total(&self) -> i32 { self.amounts.iter().map(|a| a.with_ref(|n| *n)).sum() } }
#[component(export)]
pub fn App() -> Element {
    let (name, set_name) = use_state(String::new);
    let (cart, _) = use_state(|| Rc::new(Cart { amounts: vec![HostBox::new(0), HostBox::new(1)] }));
    let (clicks, set_clicks) = use_state(|| 0i32);
    let c = cart.get();
    rsx! { <div>
        <input value={name.get()} on_change={move |e: ChangeEvent| set_name.set(e.target_value())} />
        <button id="go" on_click={move |_| { cart.with(|c| c.amounts[0].with_mut(|n| *n += 1)); set_clicks.update(|n| n + 1); }}>"+"</button>
        <b>{clicks.get()}</b><i>{c.total()}</i>
    </div> }
}
EOF
			;;
	esac
	for profile in dev release-fast release-speed release-size; do
		"$cargo_mires" build \
			--manifest-path "$rc_dir/Cargo.toml" \
			--profile "$profile" \
			--no-dev-esm \
			--message-format json \
			--out-dir "$rc_dir/out-$profile" \
			--target-dir "$target_dir" \
			--mires-root "$root" >"$rc_dir/report-$profile.json"
		if [ -f "$rc_dir/host.mjs" ]; then
			cp "$rc_dir/host.mjs" "$rc_dir/out-$profile/host.mjs"
		fi
	done
done

MIRES_ISO_R_DIR="$iso_r_dir" HARNESS_DIR="$harness_dir" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import moduleApi from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const harnessDir = process.env.HARNESS_DIR;
moduleApi.register(pathToFileURL(path.join(harnessDir, "loader.mjs")).href, { data: { harnessDir } });
const { __withInstance, __flushEffects } = await import(pathToFileURL(path.join(harnessDir, "react.mjs")).href);

function createTreeRenderer(rootComp) {
  const instances = new Map();
  let latestTree = null;
  let dirty = false;
  let active = false;
  function cleanup(inst) { inst.unmounted = true; for (const fn of inst.cleanups) fn(); inst.cleanups.length = 0; }
  function renderNode(el, keyPath) {
    if (el === null || el === undefined || typeof el === "boolean") return null;
    if (typeof el === "string" || typeof el === "number") return { kind: "text", text: String(el) };
    if (Array.isArray(el)) return el.map((c, i) => renderNode(c, `${keyPath}[${i}]`));
    if (typeof el.type === "function") {
      let inst = instances.get(keyPath);
      if (!inst) {
        inst = { type: el.type, hooks: [], cleanups: [], unmounted: false, onUpdate() { if (active) dirty = true; else rerender(); } };
        instances.set(keyPath, inst);
      }
      return renderNode(__withInstance(inst, () => el.type(el.props ?? {})), `${keyPath}>0`);
    }
    const rawKids = el.props?.children;
    const kids = rawKids === undefined ? [] : Array.isArray(rawKids) ? rawKids.map((c, i) => renderNode(c, `${keyPath}/${i}`)) : [renderNode(rawKids, `${keyPath}/0`)];
    return { kind: "element", tag: el.type, props: el.props ?? {}, children: kids };
  }
  function rerender() {
    active = true;
    try {
      let passes = 0;
      do {
        dirty = false;
        latestTree = renderNode({ type: rootComp, props: {} }, "root");
        __flushEffects();
        passes += 1;
        if (passes > 16) throw new Error("exceeded 16 rerender passes");
      } while (dirty);
    } finally {
      active = false;
    }
    return latestTree;
  }
  return {
    render() { return rerender(); },
    unmount() { for (const inst of instances.values()) cleanup(inst); instances.clear(); },
    get tree() { return latestTree; },
  };
}
function textOf(node) {
  if (!node) return "";
  if (Array.isArray(node)) return node.map(textOf).join("");
  return node.kind === "text" ? node.text : (node.children ?? []).map(textOf).join("");
}
function findTag(node, pred) {
  if (!node) return null;
  if (Array.isArray(node)) { for (const x of node) { const h = findTag(x, pred); if (h) return h; } return null; }
  if (node.kind !== "element") return null;
  if (pred(node)) return node;
  for (const c of node.children ?? []) { const h = findTag(c, pred); if (h) return h; }
  return null;
}

const cases = [
  ["r1_unicode_pad", "Zoë|    7  Привет|    8  Привет|    9"],
  ["r2_unicode_repeat", "£|-------  Привет|--------  Привет|---------"],
  ["r3_jsfn_getter", "1|n is 1  2|n is 2  3|n is 3"],
  ["r4_hostbox_total", "0|1  1|2  2|3"],
];

const isoDir = process.env.MIRES_ISO_R_DIR;
for (const [name, expected] of cases) {
  for (const profile of ["dev", "release-fast", "release-speed", "release-size"]) {
    const report = JSON.parse(fs.readFileSync(path.join(isoDir, name, `report-${profile}.json`), "utf8"));
    const mod = await import(`${pathToFileURL(report.program).href}?case=${name}&p=${profile}`);
    const r = createTreeRenderer(mod.App);
    const read = () => {
      const b = findTag(r.tree, (n) => n.tag === "b");
      const i = findTag(r.tree, (n) => n.tag === "i");
      return `${textOf(b)}|${textOf(i)}`;
    };
    r.render();
    const out = [read()];
    for (let k = 0; k < 2; k += 1) {
      const btn = findTag(r.tree, (n) => n.tag === "button" && n.props.id === "go");
      assert.ok(btn, `${name} [${profile}]: missing #go button`);
      btn.props.onClick({});
      out.push(read());
    }
    r.unmount();
    assert.equal(out.join("  "), expected, `${name} [${profile}] mismatch`);
  }
}
console.log("ISOLATED_REACT_REGRESSIONS_OK");
EOF

echo "==> Building compiled SSR nested use_id() bailout crate across all 4 profiles"
ssr_dir="$tmp/ssr_nested_id"
mkdir -p "$ssr_dir/src"
cat >"$ssr_dir/Cargo.toml" <<EOF
[package]
name = "ssr_nested_id"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react", features = ["ssr"] }
EOF
cp "$root/Cargo.lock" "$ssr_dir/Cargo.lock"
cat >"$ssr_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
use mires_react::prelude::*;

thread_local! {
    static THEME: Context<String> = create_context(String::from("light"));
    static REGION: JsContext<String> = create_js_context(String::from("US"));
}

#[component]
fn PlainLine() -> Element {
    let id = use_id();
    rsx! { <p id={id}>"Receipt"</p> }
}

#[component(export)]
pub fn PlainReceipt() -> Element {
    rsx! { <section><PlainLine /></section> }
}

#[component]
fn CtxLine() -> Element {
    let id = use_id();
    let theme = THEME.with(|c| use_context(c));
    let region = REGION.with(|c| use_js_context(c));
    let label = format!("{} / {}", theme.with(|t| t.clone()), region);
    rsx! { <p id={id}>{label}</p> }
}

#[component]
fn Localized(region: String) -> Element {
    REGION.with(|c| c.provider(region, rsx! { <CtxLine /> }))
}

#[component]
fn WithTheme(theme: String, region: String) -> Element {
    THEME.with(|c| c.provider(theme, rsx! { <article><CtxLine /><Localized region={region} /></article> }))
}

#[component(export)]
pub fn ProfileCard(title: String, region: String) -> Element {
    let (clicks, set_clicks) = use_state(|| 0_i32);
    let caption = format!("Clicks {}", clicks.get());
    rsx! {
        <section>
            <CtxLine />
            <WithTheme theme={title} region={region} />
            <button type="button" on_click={move |_| set_clicks.update(|x| *x + 1)}>{caption}</button>
        </section>
    }
}

#[mires::js_export]
pub fn plain_html() -> String {
    render_to_string(rsx! { <PlainReceipt /> })
}

#[mires::js_export]
pub fn plain_static_html() -> String {
    render_to_static_markup(rsx! { <PlainReceipt /> })
}

#[mires::js_export]
pub fn profile_html(title: String, region: String) -> String {
    render_to_string(rsx! { <ProfileCard title={title} region={region} /> })
}

#[mires::js_export]
pub fn profile_static_html(title: String, region: String) -> String {
    render_to_static_markup(rsx! { <ProfileCard title={title} region={region} /> })
}
EOF

for profile in dev release-fast release-speed release-size; do
	"$cargo_mires" build \
		--manifest-path "$ssr_dir/Cargo.toml" \
		--profile "$profile" \
		--message-format json \
		--out-dir "$ssr_dir/out-$profile" \
		--target-dir "$target_dir" \
		--mires-root "$root" >"$ssr_dir/report-$profile.json"
done

TMP_DIR="$tmp" HARNESS_DIR="$harness_dir" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import moduleApi from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const tmpDir = process.env.TMP_DIR;
const harnessDir = process.env.HARNESS_DIR;
moduleApi.register(pathToFileURL(path.join(harnessDir, "loader.mjs")).href, { data: { harnessDir } });
const { __resetSsrCalls, __getSsrCalls } = await import("react-dom/server");

for (const profile of ["dev", "release-fast", "release-speed", "release-size"]) {
  const report = JSON.parse(fs.readFileSync(path.join(tmpDir, "ssr_nested_id", `report-${profile}.json`), "utf8"));
  const mod = await import(`${pathToFileURL(report.program).href}?ssr=${profile}`);

  __resetSsrCalls();
  const h1 = mod.plainHtml();
  const h2 = mod.plainStaticHtml();
  const h3 = mod.profileHtml("Mint", "EN");
  const h4 = mod.profileStaticHtml("Mint", "EN");
  const calls = __getSsrCalls();

  assert.ok(h1.startsWith("<react-ssr>"), `${profile}: plainHtml must bail out to renderToString, got ${h1}`);
  assert.ok(h2.startsWith("<react-static>"), `${profile}: plainStaticHtml must bail out to renderToStaticMarkup, got ${h2}`);
  assert.ok(h3.startsWith("<react-ssr>"), `${profile}: profileHtml must bail out to renderToString, got ${h3}`);
  assert.ok(h4.startsWith("<react-static>"), `${profile}: profileStaticHtml must bail out to renderToStaticMarkup, got ${h4}`);
  assert.equal(calls.length, 4, `${profile}: expected 4 delegated react-dom/server calls`);
}
console.log("SSR_NESTED_USE_ID_OK");
EOF

echo "==> Running seeded random nested-enum differential suite across dev, release-fast, release-speed, and release-size"
enum_dir="$tmp/random_enums"
mkdir -p "$enum_dir/src"
cat >"$enum_dir/Cargo.toml" <<'EOF'
[package]
name = "random_enums"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]
EOF
python3 - <<'PY' >"$enum_dir/src/lib.rs"
import random

R = random.Random(20261224)
N = 32
out = []
pool = {
    "i32": ["-1", "0", "7", "i32::MIN"],
    "u8": ["0", "255"],
    "u32": ["0", "1", "u32::MAX"],
    "usize": ["0", "9"],
    "i64": ["-5", "0", "i64::MAX"],
    "u64": ["0", "u64::MAX"],
    "f64": ["0.0", "-0.5", "1e300"],
    "bool": ["true", "false"],
    "char": ["'\\0'", "'z'"],
    "String": ["String::new()", "\"hé\".to_string()"],
    "&'static str": ["\"\"", "\"s\""],
    "Vec<i32>": ["vec![]", "vec![1, 2]"],
    "NonZeroU32": ["NonZeroU32::MIN", "NonZeroU32::MAX"],
    "(i32, bool)": ["(0, true)", "(-1, false)"],
    "Rc<str>": ["Rc::from(\"r\")"],
    "()": ["()"],
    "Ordering": ["Ordering::Less", "Ordering::Equal", "Ordering::Greater"],
    "[u8; 2]": ["[0, 1]"],
    "S": ["S { a: 0, b: None }", "S { a: 3, b: Some(true) }"],
}

for i in range(8):
    n = R.randint(1, 5)
    d = R.random()
    vs = [f"A{j}" for j in range(n)]
    disc = [f" = {j * R.choice([1, 3]) - R.choice([0, 2])}" if d < 0.3 else "" for j in range(n)]
    if len(set(disc)) != n and d < 0.3:
        disc = [f" = {j - 1}" for j in range(n)]
    attr = "#[repr(i8)] " if d < 0.15 else ""
    out.append(f"{attr}#[derive(Clone, Copy, PartialEq, Debug)] pub enum C{i} {{ " + ", ".join(a + b for a, b in zip(vs, disc)) + " }")
    pool[f"C{i}"] = [f"C{i}::{v}" for v in vs]

def gen_ty():
    t = R.choice(list(pool))
    r = R.random()
    v = pool[t]
    if r < 0.15:
        return f"Option<{t}>", ["None"] + [f"Some({x})" for x in v]
    if r < 0.25:
        return f"Box<{t}>", [f"Box::new({x})" for x in v]
    if r < 0.32:
        u = R.choice(list(pool))
        return f"Result<{t}, {u}>", [f"Ok({x})" for x in v] + [f"Err({x})" for x in pool[u]]
    return t, v

tests = []
for i in range(N):
    vs = []
    vals = []
    for j in range(R.randint(2, 5)):
        k = R.choice([0, 1, 1, 1, 1, 2])
        fs = [gen_ty() for _ in range(k)]
        if k == 0:
            vs.append(f"V{j}")
            vals.append(f"E{i}::V{j}")
        else:
            vs.append(f"V{j}(" + ", ".join(f[0] for f in fs) + ")")
            for q in range(max(len(f[1]) for f in fs)):
                vals.append(f"E{i}::V{j}(" + ", ".join(f[1][q % len(f[1])] for f in fs) + ")")
    vals = vals[:14]
    out.append(f"#[derive(Clone, PartialEq, Debug)] pub enum E{i} {{ " + ", ".join(vs) + " }")
    tag = " ".join(f"E{i}::V{j}{'(..)' if '(' in v else ''} => {j}," for j, v in enumerate(vs))
    arms = " ".join((f"{q} => {v}," if q < len(vals) - 1 else f"_ => {v},") for q, v in enumerate(vals))
    out.append(f"#[inline(never)] fn mk{i}(i: usize) -> E{i} {{ match i {{ {arms} }} }}")
    out.append(f"#[inline(never)] fn tag{i}(e: &E{i}) -> i32 {{ match e {{ {tag} }} }}")
    tests.append(
        f"#[test] fn e{i}() {{ "
        f"let v: Vec<E{i}> = (0..{len(vals)}).map(|i| mk{i}(bb(i))).collect(); "
        f"for e in &v {{ println!(\"{i} {{}} {{e:?}}\", tag{i}(e)); }} "
        f"let mut w = v.clone(); w.reverse(); let l = w.len(); "
        f"let old = std::mem::replace(&mut w[0], mk{i}(bb(0))); assert!(old == v[l - 1]); "
        f"let o: Vec<Option<E{i}>> = w.into_iter().map(Some).chain([None]).collect(); "
        f"println!(\"{{o:?}}\"); "
        f"for (a, x) in v.iter().enumerate() {{ for (b, y) in v.iter().enumerate() {{ "
        f"if a == b {{ assert!(x == y); }} else if tag{i}(x) != tag{i}(y) {{ assert!(x != y); }} "
        f"}} }} }}"
    )
    if R.random() < 0.35:
        pool[f"E{i}"] = vals[:5]

print("#![allow(dead_code, unused)]")
print("use std::{cmp::Ordering, hint::black_box as bb, num::NonZeroU32, rc::Rc};")
print("#[derive(Clone, PartialEq, Debug)] pub struct S { a: i32, b: Option<bool> }")
print("\n".join(out))
print("\n".join(tests))
PY

for profile in dev release-fast release-speed release-size; do
	"$cargo_mires" test \
		--manifest-path "$enum_dir/Cargo.toml" \
		--profile "$profile" \
		--diff \
		--target-dir "$target_dir" \
		--mires-root "$root" >/dev/null
done
echo "RANDOM_ENUM_DIFF_OK"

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
export interface SyntheticEvent<T = Element> {
  currentTarget: T;
  preventDefault(): void;
}
export interface MouseEvent<T = Element> extends SyntheticEvent<T> {
  button: number;
}
export interface ChangeEvent<T = Element> extends SyntheticEvent<T> {
  target: T;
}
export interface Element {
  tagName: string;
}
export interface HTMLInputElement extends Element {
  value: string;
  stepUp(): void;
}
export interface HTMLTextAreaElement extends Element {
  value: string;
  rows: number;
}
export interface HTMLSelectElement extends Element {
  value: string;
  selectedIndex: number;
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
  type ActionButtonProps,
  OptionalClickButton,
  RestCard,
  SpreadCounter,
  TypedControls,
  arrDiagonal,
  arrFirst4,
} from "./react_release_parity.mjs";

const p: ActionButtonProps = { label: "Save", disabled: true };
const okProps = <ActionButton {...p} />;
void okProps;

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
const ok5 = (
  <TypedControls
    onInput={(e) => { e.currentTarget.stepUp(); }}
    onArea={(e) => { const _rows: number = e.currentTarget.rows; void _rows; }}
    onSelect={(e) => { const _idx: number = e.currentTarget.selectedIndex; void _idx; }}
  />
);
const diagVals = arrDiagonal(2);
const diagLabels: string[] = diagVals.map((n) => n.toFixed(2));
const diagFirst: number = arrFirst4(diagVals);
void ok1;
void ok2;
void ok3;
void ok4;
void ok5;
void diagLabels;
void diagFirst;

// @ts-expect-error wrong type for declared `label`
const bad1 = <ActionButton label={42} />;
// @ts-expect-error wrong type for HTML button attribute `disabled`
const bad2 = <ActionButton label="Save" disabled="nope" />;
// @ts-expect-error textarea change event must NOT expose HTMLInputElement.stepUp()
const bad3 = <TypedControls onInput={() => {}} onArea={(e) => { e.currentTarget.stepUp(); }} onSelect={() => {}} />;
// @ts-expect-error select change event must NOT expose HTMLInputElement.stepUp()
const bad4 = <TypedControls onInput={() => {}} onArea={() => {}} onSelect={(e) => { e.currentTarget.stepUp(); }} />;
void bad1;
void bad2;
void bad3;
void bad4;
EOF

"$tsc_bin" -p "$ts_dir/tsconfig.json"
echo "=== REACT RELEASE PARITY E2E (DEV + RELEASE-FAST + RELEASE-SPEED + RELEASE-SIZE) PASSED ==="
