# `vite-react-app` — React 19 + Vite in Pure Rust with Mires

A runnable React 19 + Vite application written in 100% `#![forbid(unsafe_code)]` Rust using `mires-react`, `mires-web`, and `vite-plugin-mires` with automatic React Fast Refresh HMR.

## Highlights

- **Pure-Rust domain logic**: `Todo`, `Filter`, `filter_todos`, and `remaining_count` run natively under `cargo test`.
- **Typed `#[component]` + `rsx!`**: Typestate required props, optional `Option<T>` prop omission, `children: ReactNode`, fragments (`<>...</>`), `Callback<T>`, attribute normalization (`class` → `className`, `for` → `htmlFor`, `data-*`, `aria-*`), and typed event handlers.
- **Zero-serialization React 19 hooks**: `Vec<Todo>` stays in Rust inside a `HostBox`-backed `use_state`, alongside `use_memo`, `use_ref`, `use_effect`, `use_id`, and copyable `StateSetter`.
- **Client mount & SSR**: Exports `App`, `mountApp(container)`, and `renderAppHtml()`.
- **React Fast Refresh HMR**: `miresPlugin({ crateDir: ".", reactRefresh: "auto" })` hot-reloads Rust edits while preserving live React state.

## Quickstart

Run the native Rust unit tests:

```bash
cargo test
```

Compile the Rust crate directly to native ES modules, source maps, and TypeScript declarations:

```bash
cargo mires build --dts --source-map
```

Start the Vite dev server with React Fast Refresh HMR:

```bash
npm install
npm run dev
```
