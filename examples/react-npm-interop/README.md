# `examples/react-npm-interop`

Bidirectional React 19 + npm UI showcase combining:

- **npm → Rust `rsx!`:** Real `lucide-react` (`Check`, `Plus`, `Sparkles`, `X`) and `@radix-ui/react-dialog` (`Root`, `Trigger`, `Portal`, `Overlay`, `Content`, `Title`, `Description`, `Close`) bindings generated directly via `cargo mires bindgen --react`.
- **Rust → TSX:** Exported `#[component(export)] pub fn ReleaseNoteModal(...)` with flat props, `Style`, `Callback<ReleaseNote>` (zero-serde `#[js_export]` struct callback), and `children: ReactNode`, consumed in [`src/App.tsx`](src/App.tsx) via `"virtual:mires"` and auto-generated `src/mires-env.d.ts`.
- **Rust `.rs` source maps:** Vite and Node (`node --enable-source-maps`) map stack traces from compiled ESM back to `src/lib.rs`.

## Regenerating npm bindings

After `npm install`, regenerate either binding file with:

```bash
cargo mires bindgen lucide-react --react --include Check,Plus,Sparkles,X -o src/lucide.rs
cargo mires bindgen @radix-ui/react-dialog --react -o src/radix_dialog.rs
```

## Running

```bash
# 1. Native Rust unit tests (stable Rust)
cargo test

# 2. Install JS dependencies and start Vite dev server with React Fast Refresh HMR
npm install
npm run dev

# 3. Typecheck TSX against auto-generated src/mires-env.d.ts & build for production
npm run build
npm run typecheck
```
