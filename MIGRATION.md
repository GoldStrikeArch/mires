# Migration Guide

## Upgrading from 0.2.2 to 0.3.0

Most existing `0.2.2` crates compile without changes. Review the items below if you regenerate `mires-bindgen` output, pass `.into()` to external component `JsValue` props, use non-standard HTML/SVG tags in `rsx!`, or ship Next.js RSC bundles.

### 1. Regenerating `mires-bindgen` bindings

Existing checked-in bindings continue compiling unchanged until you regenerate them (`cargo mires bindgen --sync`). Regenerated `0.3.0` bindings have cleaner defaults:

- **Optional trailing parameters** split into concise defaults and explicit companions: `foo()` alongside `foo_with(opt)` instead of requiring trailing `None` arguments.
- **Default type parameters** collapse on the primary binding, with full generic control preserved on `foo_typed::<...>()`.
- **Overload deduplication** is return-type-aware; hooks like TanStack Query's `use_query` select the general non-`initialData` overload by default, while `use_query_typed::<...>()` preserves full generic control when you need explicit data/error type parameters.
- **Plain values and closures** are accepted directly via `IntoJsArg` / `IntoJsFn` (for example `toast::success("Saved!")` and `<form on_submit={form.handle_submit(|data: form::FieldValues| ...)}>` — annotate the closure parameter with the generated binding type when calling inherent methods on it; closures returning `()`, primitives, `String`/`&str`, `JsString`, `JsObject`, `Promise`, or `TypedPromise<T>` all convert into `JsValue` callback returns automatically, and `JsFn<(JsValue,), Promise>` handlers returned by `form.handle_submit(...)` plug directly into `rsx!` `<form on_submit={...}>`).
- **Typed `query_key` arrays**: TanStack Query's `query_key` option is now typed as `JsArray<JsValue>`, which can be constructed from iterators/slices (e.g. `JsArray::from_iter(...)` / `["items"].into()`) instead of `JsValue::encode(...)`.
- **Function properties (inline & named callback types)**: non-optional function properties on generated `#[js_interface]` types (both inline signatures and named aliases such as `type OnChange = (v: string) => void`) generate both a builder setter field (`on_change(...)`) and a `this`-preserving callable method (`q.refetch()`, `o.open()`, `column.toggle_sorting()`) instead of returning the raw function reference. If existing code read a function property as a value (for example passing `o.open().as_value()` as a callback), calling `o.open()` now invokes it; read the raw function reference with `o.as_object().get("open")` instead.

After regenerating, remove redundant trailing `None` arguments at call sites or switch to `*_with(...)` / `*_typed::<...>()` where you pass optional arguments or explicit type parameters.

### 2. `extern_components!` required `JsValue` props

Required `JsValue` props on `extern_components!` now accept plain Rust values directly via `IntoExternJsProp`:

```rust
// 0.2.2
rsx! { <Line is_animation_active={false.into()} data={my_string.into()} /> }

// 0.3.0
rsx! { <Line is_animation_active={false} data={my_string} /> }
```

If an existing call passes `prop={x.into()}` and Rust reports type inference ambiguity on `.into()`, replace it with `prop={x}` (or `JsValue::from(x)`).

### 3. `#[js_interface]` `decode`, `decode_or_default`, and `from_rust`

`decode`, `decode_or_default`, and `from_rust` are now provided by the `JsInterfaceExt` trait (re-exported in `mires::prelude::*` and `mires_react::prelude::*`) instead of inherent methods, preventing collisions when TypeScript APIs define their own `decode` or `fromRust` methods.

- If you do not import a prelude, add `use mires::JsInterfaceExt;`.
- If an interface also defines an inherent `decode`, `decode_or_default`, or `from_rust` method, call the trait method via UFCS: `<MyIface as JsInterfaceExt>::decode(&val)`.

### 4. RSX HTML/SVG compile-time validation

`rsx!` now validates HTML and SVG tag names and attributes at compile time. For experimental tags, non-standard attributes, or custom DOM events, use the explicit escape hatches:

```rust
rsx! {
    <tag:experimental-el attr:custom-prop="value" on:custom-event={handler} />
}
```

Custom elements (tags containing `-`, such as `<my-widget>`) are exempt from HTML/SVG tag and attribute validation so arbitrary custom attributes work without `attr:` escapes. Note that standard React/HTML global attributes on custom elements now map to their React camelCase prop names (for example `tab_index` -> `tabIndex`, `read_only` -> `readOnly`, `class_name` -> `className`) while non-global custom attributes stay as written; use `attr:tab_index=...` if a custom element expects a literal snake_case attribute name.

### 5. RSX `{...rest}` spread override semantics

Props spread onto HTML/SVG elements in `rsx!` follow JSX last-one-wins ordering: in `<button {...rest} on_click={handler} />`, the explicit `on_click` replaces any `onClick` present in `rest` (matching standard React JSX). If you want both handlers to run, compose them explicitly with `rest.compose_event(...)`:

```rust
let rest = rest.compose_event("onClick", move |ev| handle_click(ev));
rsx! { <button {...rest} /> }
```

### 6. Next.js / RSC `use-client` (`"auto"` vs `true`)

Precedence is strictly: explicit CLI / `withMires({ useClient })` > `Cargo.toml` `[package.metadata.mires].use-client` > Next.js plugin default (`"auto"`) > `"off"`.

- **Next.js plugin default (`withMires()` without `useClient` -> `--use-client-default=auto`, or explicit `use-client = "auto"` in `Cargo.toml`)**: honors any `use-client` setting in `Cargo.toml` first; when unset, runs automatic RSC splitting (`MIRES_RSC_SPLIT=1`) without forcing `"use client";` onto plain Rust Server Component crates (e.g. `word_count()`). Client components and mixed crates are tagged/split automatically while keeping plain Rust exports server-safe.
- **Explicit `use-client = true` / `--use-client` / `useClient: true`**: marks the entire primary module `"use client";` (preserving third-party hook or store wrappers such as `zustand`, `swr`, and `@tanstack/react-query` alongside React components without splitting them into a server barrel), unless a primary export imports `react-dom/server` or all client exports are explicitly isolated into manual `chunk = "..."` modules. Use `use-client = "auto"` instead if Next.js Server Components need to call plain Rust exports from the same package.
- In `"auto"` mode, use `#[js_export(client)]` on third-party hook or store exports in mixed crates so they remain in the client bundle.

### 7. Exported `Callback<(A, B)>`

Exported `Callback<(A, B)>` props continue passing a single JS tuple `[a, b]` by default (unchanged from `0.2.2`). To accept a multi-argument JS callback `(a, b) => ...`, opt in with `#[prop(args(...))]`:

```rust
#[component(export)]
pub fn RangePicker(
    #[prop(args("min", "max"))] on_change: Callback<(i32, i32)>,
) -> Element { /* ... */ }
```

### 8. Rust `#[component]` `Callback<T>` props and `use_effect_with_cleanup`

- **`Callback<T>` props on Rust `#[component]` functions** now accept closures directly in `rsx!` without `Callback::new(...)` (via `IntoComponentCallback`):

```rust
// 0.2.2 (still works)
rsx! { <Counter on_change={Callback::new(move |n| set_count.set(n))} /> }

// 0.3.0
rsx! { <Counter on_change={move |n| set_count.set(n)} /> }
```

  Because closures are now passed directly through a generic conversion trait, closures whose parameter type cannot be inferred from context may need an explicit parameter type annotation (for example `move |n: i32| ...`) or `Callback::new(...)`.

- **`use_effect_with_cleanup` and `use_layout_effect_with_cleanup`** are now generic over the cleanup closure type `C: FnOnce() + 'static` instead of requiring `Option<Box<dyn FnOnce()>>`:

```rust
// 0.2.2 (still works when returning Some(Box::new(...) as Box<dyn FnOnce()>))
use_effect_with_cleanup(|| Some(Box::new(move || cleanup()) as Box<dyn FnOnce()>), deps);

// 0.3.0 (unboxed cleanup closure)
use_effect_with_cleanup(|| Some(move || cleanup()), deps);
```

  If an existing call returns an untyped `None` (for example `use_effect_with_cleanup(|| { setup(); None }, deps)`), Rust can no longer infer `C` — switch to `use_effect` when there is no cleanup, or specify `None::<fn()>` (or `use_effect_with_cleanup::<fn()>(...)`).

### 9. Monorepos, sibling directories, and `@mires/cli`

- **Monorepo / pnpm layouts**: Mires now falls back to bare-import resolution across sibling directories and strict pnpm workspaces with zero extra config (you can still set `[package.metadata.mires].js-dir` or `--js-dir` to pin a specific JS app directory).
- **npm CLI distribution**: `@mires/cli` publishes alongside `0.3.0`; once published, JS/TS projects can install the prebuilt CLI via `npm i -D @mires/cli` followed by `npx cargo-mires setup`.
