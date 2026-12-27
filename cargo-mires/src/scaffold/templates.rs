//! Template file generators for `lib`, `vite-react`, `nextjs`, and `esbuild` scaffolds.

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::{json_escape_str, rel_path, DependencySpecs};

pub(super) fn build_lib_files(pkg: &str, deps: &DependencySpecs) -> BTreeMap<PathBuf, String> {
    let mut files = BTreeMap::new();
    let crate_ident = pkg.replace('-', "_");

    files.insert(
        rel_path(&["Cargo.toml"]),
        format!(
            r#"[package]
name = "{pkg}"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = {mires}

[package.metadata.mires]
format = "esm"
dts = true
npm = true

[lints.rust]
unexpected_cfgs = {{ level = "warn", check-cfg = ['cfg(mires)'] }}
"#,
            mires = deps.mires
        ),
    );

    files.insert(
        rel_path(&["src", "lib.rs"]),
        r#"#![forbid(unsafe_code)]

use mires::prelude::*;

#[js_export]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Greeting {
    pub message: String,
    pub length: usize,
}

#[js_export]
pub fn greet(name: &str) -> Result<Greeting, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("name must not be empty".to_owned());
    }
    let message = format!("Hello, {trimmed}!");
    let length = message.chars().count();
    Ok(Greeting { message, length })
}

#[js_export(name = "mapNames")]
pub fn map_names(names: Vec<String>, format_name: JsCallback<(String,), String>) -> Vec<String> {
    names
        .into_iter()
        .map(|name| format_name.call((name,)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greets_valid_name() {
        let greeting = greet("Mires").expect("valid name should succeed");
        assert_eq!(greeting.message, "Hello, Mires!");
        assert_eq!(greeting.length, 13);
    }

    #[test]
    fn rejects_blank_name() {
        assert!(greet("   ").is_err());
    }
}
"#
        .to_owned(),
    );

    files.insert(rel_path(&[".gitignore"]), "/target\n/dist\n".to_owned());

    files.insert(
        rel_path(&["README.md"]),
        format!(
            r#"# `{pkg}`

Rust library compiled directly to native JavaScript ESM + TypeScript `.d.mts` with Mires.

## Commands

```bash
# Run native Rust unit tests
cargo test

# Run the same Rust tests in Node.js via Mires
cargo mires test

# Build an optimized ES module + .d.mts + package.json into target/mires/
cargo mires build --release --npm

# Smoke test in Node.js
node -e 'import("./target/mires/{crate_ident}.mjs").then(m => console.log(m.greet("Mires")))'
```
"#
        ),
    );

    files
}

pub(super) fn build_vite_react_files(
    pkg: &str,
    deps: &DependencySpecs,
    include_ssr: bool,
) -> BTreeMap<PathBuf, String> {
    let mut files = BTreeMap::new();
    insert_vite_react_rust_files(&mut files, pkg, deps, include_ssr);
    insert_vite_react_web_files(&mut files, pkg, deps);
    files
}

fn insert_vite_react_rust_files(
    files: &mut BTreeMap<PathBuf, String>,
    pkg: &str,
    deps: &DependencySpecs,
    include_ssr: bool,
) {
    files.insert(
        rel_path(&["Cargo.toml"]),
        format!(
            r#"[package]
name = "{pkg}"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = {mires}
mires-react = {mires_react}
mires-web = {mires_web}

[package.metadata.mires]
format = "esm"
dts = true
source-map = true

[lints.rust]
unexpected_cfgs = {{ level = "warn", check-cfg = ['cfg(mires)'] }}
"#,
            mires = deps.mires,
            mires_react = deps.mires_react_spec(include_ssr),
            mires_web = deps.mires_web
        ),
    );

    let ssr_block = if include_ssr {
        r#"
#[js_export(name = "renderGreetingHtml", chunk = "ssr")]
pub fn render_greeting_html(title: &str) -> String {
    render_to_string(rsx! {
        <GreetingCard
            title={title.to_owned()}
            subtitle={Some("Rendered from Rust".to_owned())}
            on_select={Callback::noop()}
        >
            <span>"Zero-serialization React 19 + Rust"</span>
        </GreetingCard>
    })
}
"#
    } else {
        ""
    };

    let mires_prelude = if include_ssr {
        "use mires::prelude::*;\n"
    } else {
        ""
    };

    files.insert(
        rel_path(&["src", "lib.rs"]),
        format!(
            r#"#![forbid(unsafe_code)]

{mires_prelude}use mires_react::prelude::*;

pub fn click_summary(count: i32) -> String {{
    if count == 1 {{
        "Clicked 1 time".to_owned()
    }} else {{
        format!("Clicked {{count}} times")
    }}
}}

#[component(export)]
pub fn GreetingCard(
    title: String,
    subtitle: Option<String>,
    on_select: Callback<String>,
    children: ReactNode,
) -> Element {{
    let (count, set_count) = use_state(|| 0_i32);
    let selected_title = title.clone();
    let card_style = Style::new()
        .set("padding", "1.25rem")
        .set("borderRadius", "12px")
        .set("border", "1px solid #d0d7de")
        .set("maxWidth", "440px");

    rsx! {{
        <section class="greeting-card" style={{card_style}}>
            <h2>{{&title}}</h2>
            if let Some(sub) = subtitle {{
                <p class="subtitle">{{sub}}</p>
            }}
            <div class="card-body">{{children}}</div>
            <div class="card-actions">
                <button type="button" on_click={{move |_| set_count.update(|n| *n + 1)}}>
                    {{click_summary(count.get())}}
                </button>
                <button type="button" on_click={{move |_| on_select.emit(selected_title.clone())}}>
                    "Notify host"
                </button>
            </div>
        </section>
    }}
}}
{ssr_block}
#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn formats_click_summary() {{
        assert_eq!(click_summary(0), "Clicked 0 times");
        assert_eq!(click_summary(1), "Clicked 1 time");
        assert_eq!(click_summary(4), "Clicked 4 times");
    }}
}}
"#
        ),
    );
}

fn insert_vite_react_web_files(
    files: &mut BTreeMap<PathBuf, String>,
    pkg: &str,
    deps: &DependencySpecs,
) {
    let pkg_json_name = json_escape_str(pkg);
    let unplugin_json = json_escape_str(&deps.unplugin_mires);
    files.insert(
        rel_path(&["package.json"]),
        format!(
            r#"{{
  "name": {pkg_json_name},
  "version": "0.1.0",
  "private": true,
  "type": "module",
  "scripts": {{
    "dev": "vite",
    "build": "vite build",
    "typecheck": "cargo mires types && tsc --noEmit",
    "preview": "vite preview"
  }},
  "dependencies": {{
    "react": "^19.0.0",
    "react-dom": "^19.0.0"
  }},
  "devDependencies": {{
    "@types/react": "^19.0.0",
    "@types/react-dom": "^19.0.0",
    "@vitejs/plugin-react": "^6.0.0",
    "typescript": "^5.8.0",
    "unplugin-mires": {unplugin_json},
    "vite": "^8.0.0"
  }}
}}
"#
        ),
    );

    files.insert(
        rel_path(&["tsconfig.json"]),
        r#"{
  "compilerOptions": {
    "target": "ES2022",
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "jsx": "react-jsx",
    "strict": true,
    "noEmit": true,
    "skipLibCheck": true
  },
  "include": ["src"]
}
"#
        .to_owned(),
    );

    let vite_extra = deps.js_plugin_extra_options("      ");
    files.insert(
        rel_path(&["vite.config.ts"]),
        format!(
            r#"import {{ defineConfig }} from "vite";
import react from "@vitejs/plugin-react";
import {{ miresVitePlugin }} from "unplugin-mires/vite";

export default defineConfig({{
  plugins: [
    react(),
    miresVitePlugin({{
      crateDir: ".",
      reactRefresh: "auto",{vite_extra}
    }}),
  ],
}});
"#
        ),
    );

    files.insert(
        rel_path(&["index.html"]),
        format!(
            r#"<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>{pkg} — Mires + React 19</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
"#
        ),
    );

    files.insert(
        rel_path(&["src", "vite-env.d.ts"]),
        "/// <reference types=\"vite/client\" />\n".to_owned(),
    );

    files.insert(
        rel_path(&["src", "App.tsx"]),
        r#"import { useState } from "react";
import { GreetingCard } from "virtual:mires";

export function App() {
  const [lastSelected, setLastSelected] = useState<string | null>(null);

  return (
    <main style={{ fontFamily: "system-ui, sans-serif", padding: "2rem" }}>
      <GreetingCard
        title="Hello from Rust + React 19"
        subtitle="Compiled directly to native ES modules with Mires"
        onSelect={(selected) => setLastSelected(selected)}
      >
        <p>
          {lastSelected
            ? `Last selected from Rust: ${lastSelected}`
            : "Click a button inside the Rust component below."}
        </p>
      </GreetingCard>
    </main>
  );
}
"#
        .to_owned(),
    );

    files.insert(
        rel_path(&["src", "main.tsx"]),
        r##"import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";

const rootEl = document.getElementById("root");
if (!rootEl) {
  throw new Error('Missing "#root" mount element in index.html');
}

createRoot(rootEl).render(
  <StrictMode>
    <App />
  </StrictMode>
);
"##
        .to_owned(),
    );

    files.insert(
        rel_path(&[".gitignore"]),
        "/target\n/dist\n/node_modules\n/src/mires-env.d.ts\n".to_owned(),
    );

    files.insert(
        rel_path(&["README.md"]),
        format!(
            r#"# `{pkg}`

React 19 + TypeScript + Vite application with Rust components compiled by Mires (`unplugin-mires/vite` auto-generates `src/mires-env.d.ts` for `"virtual:mires"`).

## Commands

```bash
# Run native Rust unit tests
cargo test

# Install JS dependencies and start Vite dev server with React Fast Refresh HMR
npm install
npm run dev

# Build for production
npm run build
```
"#
        ),
    );
}

pub(super) fn build_nextjs_files(pkg: &str, deps: &DependencySpecs) -> BTreeMap<PathBuf, String> {
    let mut files = BTreeMap::new();

    files.insert(
        rel_path(&["Cargo.toml"]),
        format!(
            r#"[package]
name = "{pkg}"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = {mires}
mires-react = {mires_react}
mires-web = {mires_web}

[package.metadata.mires]
format = "esm"
dts = true
use-client = "auto"

[lints.rust]
unexpected_cfgs = {{ level = "warn", check-cfg = ['cfg(mires)'] }}
"#,
            mires = deps.mires,
            mires_react = deps.mires_react,
            mires_web = deps.mires_web
        ),
    );

    files.insert(
        rel_path(&["src", "lib.rs"]),
        r#"#![forbid(unsafe_code)]

use mires::prelude::*;
use mires_react::prelude::*;

// Plain Rust exports stay callable from Server Components automatically while
// `#[component(export)]` items are split into a `"use client"` boundary.
// Pass `chunk = "..."` on `#[js_export]` whenever you want explicit bundle splitting.
#[js_export(name = "formatStatus")]
pub fn format_status(count: i32) -> String {
    if count == 1 {
        "1 update from Rust".to_owned()
    } else {
        format!("{count} updates from Rust")
    }
}

#[component(export)]
pub fn CounterPanel(
    title: String,
    initial_count: i32,
    on_change: Callback<i32>,
    children: ReactNode,
) -> Element {
    let (count, set_count) = use_state(move || initial_count);
    let card_style = Style::new()
        .set("padding", "1.25rem")
        .set("borderRadius", "12px")
        .set("border", "1px solid #d0d7de")
        .set("maxWidth", "460px");

    rsx! {
        <section class="counter-panel" style={card_style}>
            <h2>{title}</h2>
            <p>{format_status(count.get())}</p>
            <div class="panel-body">{children}</div>
            <button
                type="button"
                on_click={move |_| {
                    let next = count.get() + 1;
                    set_count.set(next);
                    on_change.emit(next);
                }}
            >
                "Increment"
            </button>
        </section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_status_counts() {
        assert_eq!(format_status(0), "0 updates from Rust");
        assert_eq!(format_status(1), "1 update from Rust");
        assert_eq!(format_status(3), "3 updates from Rust");
    }
}
"#
        .to_owned(),
    );

    let pkg_json_name = json_escape_str(pkg);
    let unplugin_json = json_escape_str(&deps.unplugin_mires);
    files.insert(
        rel_path(&["package.json"]),
        format!(
            r#"{{
  "name": {pkg_json_name},
  "version": "0.1.0",
  "private": true,
  "type": "module",
  "scripts": {{
    "dev": "next dev",
    "dev:webpack": "next dev --webpack",
    "build": "next build",
    "build:webpack": "next build --webpack",
    "start": "next start",
    "typecheck": "cargo mires types && tsc --noEmit"
  }},
  "dependencies": {{
    "next": "^16.0.0",
    "react": "^19.0.0",
    "react-dom": "^19.0.0"
  }},
  "devDependencies": {{
    "@types/node": "^22.0.0",
    "@types/react": "^19.0.0",
    "@types/react-dom": "^19.0.0",
    "typescript": "^5.8.0",
    "unplugin-mires": {unplugin_json}
  }}
}}
"#
        ),
    );

    files.insert(
        rel_path(&["next.config.mjs"]),
        deps.nextjs_config(".", "{ reactStrictMode: true }", false),
    );

    files.insert(
        rel_path(&["tsconfig.json"]),
        r#"{
  "compilerOptions": {
    "target": "ES2022",
    "lib": ["dom", "dom.iterable", "esnext"],
    "allowJs": true,
    "skipLibCheck": true,
    "strict": true,
    "noEmit": true,
    "esModuleInterop": true,
    "module": "esnext",
    "moduleResolution": "bundler",
    "resolveJsonModule": true,
    "isolatedModules": true,
    "jsx": "preserve",
    "incremental": true,
    "plugins": [{ "name": "next" }]
  },
  "include": ["next-env.d.ts", "mires-env.d.ts", "src/mires-env.d.ts", "**/*.ts", "**/*.tsx", ".next/types/**/*.ts"],
  "exclude": ["node_modules"]
}
"#
        .to_owned(),
    );

    files.insert(
        rel_path(&["app", "layout.tsx"]),
        format!(
            r#"import type {{ ReactNode }} from "react";
import {{ formatStatus }} from "virtual:mires";

export const metadata = {{
  title: {title},
  description: "Next.js + Rust React components compiled directly to native ESM with Mires",
}};

export default function RootLayout({{ children }}: {{ children: ReactNode }}) {{
  return (
    <html lang="en">
      <body
        data-initial-status={{formatStatus(0)}}
        style={{{{ fontFamily: "system-ui, sans-serif", margin: 0 }}}}
      >
        {{children}}
      </body>
    </html>
  );
}}
"#,
            title = json_escape_str(&format!("{pkg} — Mires + Next.js"))
        ),
    );

    files.insert(
        rel_path(&["app", "page.tsx"]),
        r#""use client";

import { useState } from "react";
import { CounterPanel, formatStatus } from "virtual:mires";

export default function HomePage() {
  const [latest, setLatest] = useState(0);

  return (
    <main style={{ padding: "2rem" }}>
      <CounterPanel
        title="Next.js + Rust (Mires)"
        initialCount={0}
        onChange={(next) => setLatest(next)}
      >
        <p>Latest callback from Rust: {formatStatus(latest)}</p>
      </CounterPanel>
    </main>
  );
}
"#
        .to_owned(),
    );

    files.insert(
        rel_path(&[".gitignore"]),
        "/target\n/.next\n/node_modules\n/mires-env.d.ts\n/src/mires-env.d.ts\n".to_owned(),
    );

    files.insert(
        rel_path(&["README.md"]),
        format!(
            r#"# `{pkg}`

Next.js App Router + React 19 application powered by Rust components compiled to native ESM via Mires and `unplugin-mires/next` (which auto-generates `mires-env.d.ts` for `"virtual:mires"` and chunk subpaths).

## Client vs Server Modules

- Mires automatically splits React client components (`CounterPanel`) into a `"use client"` boundary while keeping plain Rust exports (`formatStatus`) callable from both Server Components (`app/layout.tsx`) and Client Components (`app/page.tsx`) via `"virtual:mires"`.
- Pass `chunk = "..."` on `#[js_export]` whenever you want explicit bundle splitting (`"virtual:mires/<chunk>"`).
- When packing for npm (`cargo mires build --release --npm --use-client=auto`, or via `use-client = "auto"` in `Cargo.toml`), Mires keeps `"use client";` on React client boundaries while leaving pure Rust exports server-safe. Set `use-client = true` if you want the entire primary module marked `"use client";` (for example, when exporting third-party hook wrappers or client-only event handlers).

## Commands

```bash
# Run native Rust unit tests
cargo test

# Install JS dependencies and start Next.js dev server (Turbopack by default)
npm install
npm run dev
# Or with Webpack:
# npm run dev:webpack

# Build for production (Turbopack by default)
npm run build
# Or with Webpack:
# npm run build:webpack
```
"#
        ),
    );

    files
}

pub(super) fn build_esbuild_files(pkg: &str, deps: &DependencySpecs) -> BTreeMap<PathBuf, String> {
    let mut files = BTreeMap::new();

    files.insert(
        rel_path(&["Cargo.toml"]),
        format!(
            r#"[package]
name = "{pkg}"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = {mires}

[package.metadata.mires]
format = "esm"
dts = true

[lints.rust]
unexpected_cfgs = {{ level = "warn", check-cfg = ['cfg(mires)'] }}
"#,
            mires = deps.mires
        ),
    );

    files.insert(
        rel_path(&["src", "lib.rs"]),
        r#"#![forbid(unsafe_code)]

use mires::prelude::*;

#[js_export]
pub fn greet(name: &str) -> String {
    format!("Hello, {name}!")
}

#[js_export(name = "sumSquares")]
pub fn sum_squares(nums: Vec<i32>) -> i64 {
    nums.into_iter().map(|n| i64::from(n) * i64::from(n)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_greeting_and_sum_squares() {
        assert_eq!(greet("Mires"), "Hello, Mires!");
        assert_eq!(sum_squares(vec![1, 2, 3, 4]), 30);
    }
}
"#
        .to_owned(),
    );

    let pkg_json_name = json_escape_str(pkg);
    let unplugin_json = json_escape_str(&deps.unplugin_mires);
    files.insert(
        rel_path(&["package.json"]),
        format!(
            r#"{{
  "name": {pkg_json_name},
  "version": "0.1.0",
  "private": true,
  "type": "module",
  "scripts": {{
    "build": "node build.mjs",
    "watch": "node build.mjs --watch",
    "start": "node dist/bundle.mjs",
    "typecheck": "cargo mires types && tsc --noEmit"
  }},
  "devDependencies": {{
    "esbuild": "^0.25.0",
    "typescript": "^5.8.0",
    "unplugin-mires": {unplugin_json}
  }}
}}
"#
        ),
    );

    let esbuild_extra = deps.js_plugin_extra_options("      ");
    files.insert(
        rel_path(&["build.mjs"]),
        format!(
            r#"import * as esbuild from "esbuild";
import {{ miresEsbuildPlugin }} from "unplugin-mires/esbuild";

const watch = process.argv.includes("--watch");

const config = {{
  entryPoints: ["src/index.ts"],
  bundle: true,
  format: "esm",
  platform: "node",
  sourcemap: true,
  outfile: "dist/bundle.mjs",
  plugins: [
    miresEsbuildPlugin({{
      crateDir: ".",
      profile: watch ? "dev" : "release-speed",{esbuild_extra}
    }}),
  ],
}};

if (watch) {{
  const ctx = await esbuild.context(config);
  await ctx.watch();
  console.log("Watching Rust and TypeScript sources...");
}} else {{
  await esbuild.build(config);
}}
"#
        ),
    );

    files.insert(
        rel_path(&["src", "index.ts"]),
        r#"import { greet, sumSquares } from "virtual:mires";

export function main() {
  console.log(greet("esbuild + Mires"));
  console.log("sumSquares([1, 2, 3, 4]) =", sumSquares([1, 2, 3, 4]));
}

main();
"#
        .to_owned(),
    );

    files.insert(
        rel_path(&["tsconfig.json"]),
        r#"{
  "compilerOptions": {
    "target": "ES2022",
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "strict": true,
    "noEmit": true,
    "skipLibCheck": true
  },
  "include": ["src"]
}
"#
        .to_owned(),
    );

    files.insert(
        rel_path(&[".gitignore"]),
        "/target\n/dist\n/node_modules\n/src/mires-env.d.ts\n".to_owned(),
    );

    files.insert(
        rel_path(&["README.md"]),
        format!(
            r#"# `{pkg}`

TypeScript + esbuild bundle consuming a Rust crate compiled directly to native ESM via Mires and `unplugin-mires/esbuild` (which auto-generates `src/mires-env.d.ts` for `"virtual:mires"`).

## Commands

```bash
# Run native Rust unit tests
cargo test

# Install JS dependencies, bundle with esbuild, and run in Node
npm install
npm run build
npm start
```
"#
        ),
    );

    files
}
