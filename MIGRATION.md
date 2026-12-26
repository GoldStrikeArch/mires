# Migration Guide

## Upgrading from 0.2.2 to 0.3.0

Most existing `0.2.2` crates compile without changes. Review the items below if you regenerate `mires-bindgen` output, pass `.into()` to external component `JsValue` props, use non-standard HTML/SVG tags in `rsx!`, or ship Next.js RSC bundles.

### 1. Regenerating `mires-bindgen` bindings

Existing checked-in bindings continue compiling unchanged until you regenerate them (`cargo mires bindgen --sync`). Regenerated `0.3.0` bindings have cleaner defaults:

- **Optional trailing parameters** split into concise defaults and explicit companions: `foo()` alongside `foo_with(opt)` instead of requiring trailing `None` arguments.
- **Default type parameters** collapse on the primary binding, with full generic control preserved on `foo_typed::<...>()`.
- **Overload deduplication** is return-type-aware; hooks like TanStack Query's `use_query` now select the general non-`initialData` overload by default.
- **Plain values and closures** are accepted directly via `IntoJsArg` / `IntoJsFn` (for example `toast::success("Saved!")` and `form.handle_submit(|data: JsObject| ...)` — annotate the closure parameter when calling inherent methods on it; closures returning `()`, primitives, `String`/`&str`, `JsString`, `JsObject`, `Promise`, or `TypedPromise<T>` all convert into `JsValue` callback returns automatically).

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

Custom elements (tags containing `-`, such as `<my-widget>`) preserve raw attribute names as written.

### 5. Next.js / RSC `use-client = true`

- **Mixed crates** (combining plain Rust functions and React components) now automatically split server-safe functions and client components behind `"use client";`.
- Use `#[js_export(client)]` on third-party hook or store exports in mixed crates so they remain in the client bundle.
- **Single-entry** `use-client = true` crates continue emitting `"use client";` unconditionally unless they import `react-dom/server`.

### 6. Exported `Callback<(A, B)>`

Exported `Callback<(A, B)>` props continue passing a single JS tuple `[a, b]` by default (unchanged from `0.2.2`). To accept a multi-argument JS callback `(a, b) => ...`, opt in with `#[prop(args(...))]`:

```rust
#[component(export)]
pub fn RangePicker(
    #[prop(args("min", "max"))] on_change: Callback<(i32, i32)>,
) -> Element { /* ... */ }
```

### 7. Rust `#[component]` `Callback<T>` props

`Callback<T>` props on Rust `#[component]` functions now accept closures directly in `rsx!` without `Callback::new(...)`:

```rust
// 0.2.2 (still works)
rsx! { <Counter on_change={Callback::new(move |n| set_count.set(n))} /> }

// 0.3.0
rsx! { <Counter on_change={move |n| set_count.set(n)} /> }
```

### 8. Monorepos, sibling directories, and `@mires/cli`

- **Monorepo / pnpm layouts**: Mires now falls back to bare-import resolution across sibling directories and strict pnpm workspaces with zero extra config (you can still set `[package.metadata.mires].js-dir` or `--js-dir` to pin a specific JS app directory).
- **npm CLI distribution**: JS/TS projects can install the prebuilt CLI via `npm i -D @mires/cli` followed by `npx cargo-mires setup`.
