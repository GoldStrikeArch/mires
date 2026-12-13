//! Project scaffolding for `cargo mires new` and `cargo mires init`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::cli::{ScaffoldCliOptions, ScaffoldMode, ScaffoldTemplate};
use crate::error::{io_err, MiresError, Result};

const DEFAULT_MIRES_CRATE_VERSION: &str = "0.1";
const DEFAULT_UNPLUGIN_MIRES_VERSION: &str = "^0.1.0";

const RUST_KEYWORDS: &[&str] = &[
    "abstract", "as", "async", "await", "become", "box", "break", "const", "continue", "crate",
    "do", "dyn", "else", "enum", "extern", "false", "final", "fn", "for", "gen", "if", "impl",
    "in", "let", "loop", "macro", "match", "mod", "move", "mut", "override", "priv", "pub", "ref",
    "return", "Self", "self", "static", "struct", "super", "trait", "true", "try", "type",
    "typeof", "unsafe", "unsized", "use", "virtual", "where", "while", "yield",
];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScaffoldReport {
    pub root: PathBuf,
    pub package_name: String,
    pub template: ScaffoldTemplate,
    pub created: Vec<PathBuf>,
    pub skipped: Vec<PathBuf>,
}

pub(crate) struct DependencySpecs {
    pub(crate) mires: String,
    pub(crate) mires_react: String,
    pub(crate) mires_web: String,
    pub(crate) mires_build: String,
    pub(crate) unplugin_mires: String,
    pub(crate) mires_root_posix: Option<String>,
    pub(crate) cargo_mires_bin_posix: Option<String>,
}

impl DependencySpecs {
    pub(crate) fn resolve(mires_path: Option<&Path>) -> Result<Self> {
        let Some(raw_root) = mires_path else {
            return Ok(Self {
                mires: format!("\"{DEFAULT_MIRES_CRATE_VERSION}\""),
                mires_react: format!("\"{DEFAULT_MIRES_CRATE_VERSION}\""),
                mires_web: format!("\"{DEFAULT_MIRES_CRATE_VERSION}\""),
                mires_build: format!("\"{DEFAULT_MIRES_CRATE_VERSION}\""),
                unplugin_mires: DEFAULT_UNPLUGIN_MIRES_VERSION.to_owned(),
                mires_root_posix: None,
                cargo_mires_bin_posix: None,
            });
        };

        let abs_root = resolve_mires_root_path(raw_root)?;
        let mires_root_posix = Some(path_to_posix_string(&abs_root));
        let bin_name = if cfg!(windows) {
            "cargo-mires.exe"
        } else {
            "cargo-mires"
        };
        let candidate_bin = abs_root.join("target").join("release").join(bin_name);
        let cargo_mires_bin_posix = candidate_bin
            .is_file()
            .then(|| path_to_posix_string(&candidate_bin));

        Ok(Self {
            mires: toml_path_dep(&abs_root.join("mires")),
            mires_react: toml_path_dep(&abs_root.join("ecosystem").join("mires-react")),
            mires_web: toml_path_dep(&abs_root.join("ecosystem").join("mires-web")),
            mires_build: toml_path_dep(&abs_root.join("mires-build")),
            unplugin_mires: format!(
                "file:{}",
                path_to_posix_string(&abs_root.join("packages").join("unplugin-mires"))
            ),
            mires_root_posix,
            cargo_mires_bin_posix,
        })
    }

    pub(crate) fn js_plugin_extra_options(&self, indent: &str) -> String {
        let mut out = String::new();
        if let Some(root) = &self.mires_root_posix {
            out.push_str(&format!("\n{indent}miresRoot: {},", json_escape_str(root)));
        }
        if let Some(bin) = &self.cargo_mires_bin_posix {
            out.push_str(&format!(
                "\n{indent}cargoMiresBin: {},",
                json_escape_str(bin)
            ));
        }
        out
    }
}

fn resolve_mires_root_path(raw: &Path) -> Result<PathBuf> {
    if let Ok(canon) = fs::canonicalize(raw) {
        return Ok(canon);
    }
    if raw.is_absolute() {
        return Ok(raw.to_path_buf());
    }
    let cwd = env::current_dir().map_err(|err| io_err("failed to read current directory", err))?;
    Ok(normalize_lexical(&cwd.join(raw)))
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn path_to_posix_string(path: &Path) -> String {
    let raw = path.to_string_lossy();
    // Strip Windows extended-length verbatim prefix (`\\?\`) emitted by `fs::canonicalize`
    // so generated Cargo.toml / package.json paths remain readable and portable.
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    stripped.replace('\\', "/")
}

fn toml_path_dep(path: &Path) -> String {
    let posix = path_to_posix_string(path).replace('"', "\\\"");
    format!("{{ path = \"{posix}\" }}")
}

fn json_escape_str(value: &str) -> String {
    serde_json::to_string(value).expect("invariant: serializing Rust &str to JSON cannot fail")
}

/// Validate a Cargo package name for scaffolded projects.
pub fn validate_package_name(name: &str) -> Result<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(MiresError::Cli(
            "package name must not be empty (pass `--name <NAME>`)".to_owned(),
        ));
    }
    let bytes = trimmed.as_bytes();
    if !bytes[0].is_ascii_alphabetic() {
        return Err(MiresError::Cli(format!(
            "invalid package name `{trimmed}`: must start with an ASCII letter (override with `--name <NAME>`)"
        )));
    }
    if bytes.last().is_some_and(|b| matches!(b, b'-' | b'_')) {
        return Err(MiresError::Cli(format!(
            "invalid package name `{trimmed}`: must not end with `-` or `_` (override with `--name <NAME>`)"
        )));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(MiresError::Cli(format!(
            "invalid package name `{trimmed}`: only ASCII letters, digits, `-`, and `_` are allowed (override with `--name <NAME>`)"
        )));
    }
    let crate_ident = trimmed.replace('-', "_");
    if RUST_KEYWORDS.contains(&crate_ident.as_str()) {
        return Err(MiresError::Cli(format!(
            "invalid package name `{trimmed}`: conflicts with Rust keyword `{crate_ident}` (override with `--name <NAME>`)"
        )));
    }
    Ok(trimmed.to_owned())
}

fn derive_package_name(target_dir: &Path, explicit: Option<&str>) -> Result<String> {
    if let Some(name) = explicit {
        return validate_package_name(name);
    }

    let resolved = if target_dir.is_absolute() {
        normalize_lexical(target_dir)
    } else {
        let cwd =
            env::current_dir().map_err(|err| io_err("failed to read current directory", err))?;
        normalize_lexical(&cwd.join(target_dir))
    };

    let raw_name = resolved
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            MiresError::Cli(format!(
                "could not derive a package name from `{}` (pass `--name <NAME>`)",
                target_dir.display()
            ))
        })?;

    validate_package_name(raw_name)
}

/// Execute `cargo mires new` or `cargo mires init` and print a concise summary.
pub fn run(opts: &ScaffoldCliOptions) -> Result<()> {
    let report = scaffold_project(opts)?;
    let verb = match opts.mode {
        ScaffoldMode::New => "Created",
        ScaffoldMode::Init => "Initialized",
    };

    println!(
        "{verb} Mires `{}` project `{}` in {}",
        report.template,
        report.package_name,
        report.root.display()
    );
    for rel in &report.created {
        println!("  create {}", rel.display());
    }
    for rel in &report.skipped {
        println!("  skip   {} (already exists)", rel.display());
    }
    if opts.mode == ScaffoldMode::Init
        && report.skipped.iter().any(|p| p == Path::new("Cargo.toml"))
    {
        eprintln!(
            "warning: existing `Cargo.toml` was skipped; use `cargo mires add` to integrate Mires into an existing crate"
        );
    }

    println!();
    println!("Next steps:");
    if opts.mode == ScaffoldMode::New && opts.path != Path::new(".") {
        println!("  cd {}", opts.path.display());
    }
    match report.template {
        ScaffoldTemplate::Lib => {
            println!("  cargo test");
            println!("  cargo mires test");
            println!("  cargo mires build --release --npm");
        }
        ScaffoldTemplate::ViteReact => {
            println!("  cargo test");
            println!("  npm install");
            println!("  npm run dev");
        }
        ScaffoldTemplate::Fullstack => {
            println!("  cargo test");
            println!("  cargo mires build -p client --release");
            println!("  cargo run -p server");
        }
        ScaffoldTemplate::Nextjs => {
            println!("  cargo test");
            println!("  npm install");
            println!("  npm run dev");
        }
        ScaffoldTemplate::Esbuild => {
            println!("  cargo test");
            println!("  npm install");
            println!("  npm run build");
            println!("  npm start");
        }
    }

    Ok(())
}

/// Materialize template files on disk for `new` or `init` without printing to stdout.
pub fn scaffold_project(opts: &ScaffoldCliOptions) -> Result<ScaffoldReport> {
    let package_name = derive_package_name(&opts.path, opts.name.as_deref())?;
    let deps = DependencySpecs::resolve(opts.mires_path.as_deref())?;

    if opts.path.exists() {
        if !opts.path.is_dir() {
            return Err(MiresError::Cli(format!(
                "destination `{}` already exists and is not a directory",
                opts.path.display()
            )));
        }
        if opts.mode == ScaffoldMode::New && !opts.force {
            let mut entries = fs::read_dir(&opts.path).map_err(|err| {
                io_err(format!("failed to inspect `{}`", opts.path.display()), err)
            })?;
            if entries.next().is_some() {
                return Err(MiresError::Cli(format!(
                    "destination `{}` already exists and is not empty (use `cargo mires init` or pass `--force`)",
                    opts.path.display()
                )));
            }
        }
    } else {
        fs::create_dir_all(&opts.path).map_err(|err| {
            io_err(
                format!("failed to create directory `{}`", opts.path.display()),
                err,
            )
        })?;
    }

    let files = match opts.template {
        ScaffoldTemplate::Lib => build_lib_files(&package_name, &deps),
        ScaffoldTemplate::ViteReact => build_vite_react_files(&package_name, &deps),
        ScaffoldTemplate::Fullstack => build_fullstack_files(&package_name, &deps),
        ScaffoldTemplate::Nextjs => build_nextjs_files(&package_name, &deps),
        ScaffoldTemplate::Esbuild => build_esbuild_files(&package_name, &deps),
    };

    let mut created = Vec::new();
    let mut skipped = Vec::new();

    for (rel_path, contents) in files {
        let dest = opts.path.join(&rel_path);
        if dest.exists() && !opts.force {
            skipped.push(rel_path);
            continue;
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|err| {
                io_err(
                    format!("failed to create directory `{}`", parent.display()),
                    err,
                )
            })?;
        }
        fs::write(&dest, contents)
            .map_err(|err| io_err(format!("failed to write `{}`", dest.display()), err))?;
        created.push(rel_path);
    }

    Ok(ScaffoldReport {
        root: opts.path.clone(),
        package_name,
        template: opts.template,
        created,
        skipped,
    })
}

fn rel_path(parts: &[&str]) -> PathBuf {
    let mut path = PathBuf::new();
    for part in parts {
        path.push(part);
    }
    path
}

fn build_lib_files(pkg: &str, deps: &DependencySpecs) -> BTreeMap<PathBuf, String> {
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

fn build_vite_react_files(pkg: &str, deps: &DependencySpecs) -> BTreeMap<PathBuf, String> {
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
source-map = true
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

pub fn click_summary(count: i32) -> String {
    if count == 1 {
        "Clicked 1 time".to_owned()
    } else {
        format!("Clicked {count} times")
    }
}

#[component(export)]
pub fn GreetingCard(
    title: String,
    subtitle: Option<String>,
    on_select: Callback<String>,
    children: ReactNode,
) -> Element {
    let (count, set_count) = use_state(|| 0_i32);
    let selected_title = title.clone();
    let card_style = Style::new()
        .set("padding", "1.25rem")
        .set("borderRadius", "12px")
        .set("border", "1px solid #d0d7de")
        .set("maxWidth", "440px");

    rsx! {
        <section class="greeting-card" style={card_style}>
            <h2>{&title}</h2>
            if let Some(sub) = subtitle {
                <p class="subtitle">{sub}</p>
            }
            <div class="card-body">{children}</div>
            <div class="card-actions">
                <button type="button" on_click={move |_| set_count.update(|n| *n + 1)}>
                    {click_summary(count.get())}
                </button>
                <button type="button" on_click={move |_| on_select.emit(selected_title.clone())}>
                    "Notify host"
                </button>
            </div>
        </section>
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_click_summary() {
        assert_eq!(click_summary(0), "Clicked 0 times");
        assert_eq!(click_summary(1), "Clicked 1 time");
        assert_eq!(click_summary(4), "Clicked 4 times");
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
    "@vitejs/plugin-react": "^4.3.0",
    "typescript": "^5.6.0",
    "unplugin-mires": {unplugin_json},
    "vite": "^6.0.0"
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

React 19 + TypeScript + Vite application with Rust components compiled by Mires (`vite-plugin-mires` auto-generates `src/mires-env.d.ts` for `"virtual:mires"`).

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

    files
}

fn build_fullstack_files(pkg: &str, deps: &DependencySpecs) -> BTreeMap<PathBuf, String> {
    let mut files = BTreeMap::new();

    files.insert(
        rel_path(&["Cargo.toml"]),
        r#"[workspace]
resolver = "2"
members = ["shared", "client", "server"]
"#
        .to_owned(),
    );

    files.insert(
        rel_path(&["shared", "Cargo.toml"]),
        r#"[package]
name = "shared"
version = "0.1.0"
edition = "2021"
publish = false
"#
        .to_owned(),
    );

    files.insert(
        rel_path(&["shared", "src", "lib.rs"]),
        r#"#![forbid(unsafe_code)]

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Task {
    pub id: u32,
    pub title: String,
    pub done: bool,
}

pub fn validate_title(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("task title must not be empty".to_owned());
    }
    Ok(trimmed.to_owned())
}

pub fn summarize(tasks: &[Task]) -> String {
    let done = tasks.iter().filter(|task| task.done).count();
    format!("{done}/{} completed", tasks.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_and_summarizes_tasks() {
        assert_eq!(validate_title("  Ship Mires  ").unwrap(), "Ship Mires");
        assert!(validate_title("   ").is_err());

        let tasks = vec![
            Task {
                id: 1,
                title: "Build".to_owned(),
                done: true,
            },
            Task {
                id: 2,
                title: "Deploy".to_owned(),
                done: false,
            },
        ];
        assert_eq!(summarize(&tasks), "1/2 completed");
    }
}
"#
        .to_owned(),
    );

    files.insert(
        rel_path(&["client", "Cargo.toml"]),
        format!(
            r#"[package]
name = "client"
version = "0.1.0"
edition = "2021"
publish = false

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
shared = {{ path = "../shared" }}
mires = {mires}

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = true
"#,
            mires = deps.mires
        ),
    );

    files.insert(
        rel_path(&["client", "src", "lib.rs"]),
        r#"#![forbid(unsafe_code)]

use mires::prelude::*;
use shared::{summarize, validate_title, Task};

#[js_export]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsTask {
    pub id: u32,
    pub title: String,
    pub done: bool,
}

impl From<Task> for JsTask {
    fn from(task: Task) -> Self {
        Self {
            id: task.id,
            title: task.title,
            done: task.done,
        }
    }
}

impl From<JsTask> for Task {
    fn from(task: JsTask) -> Self {
        Self {
            id: task.id,
            title: task.title,
            done: task.done,
        }
    }
}

#[js_export(name = "createTask")]
pub fn create_task(id: u32, raw_title: &str) -> Result<JsTask, String> {
    let title = validate_title(raw_title)?;
    Ok(JsTask {
        id,
        title,
        done: false,
    })
}

#[js_export(name = "summarizeTasks")]
pub fn summarize_tasks(tasks: Vec<JsTask>) -> String {
    let domain: Vec<Task> = tasks.into_iter().map(Task::from).collect();
    summarize(&domain)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_and_summarizes_js_tasks() {
        let mut first = create_task(1, "Write Rust").unwrap();
        first.done = true;
        let second = create_task(2, "Run in JS").unwrap();
        assert_eq!(summarize_tasks(vec![first, second]), "1/2 completed");
    }
}
"#
        .to_owned(),
    );

    files.insert(
        rel_path(&["server", "Cargo.toml"]),
        format!(
            r#"[package]
name = "server"
version = "0.1.0"
edition = "2021"
publish = false

[dependencies]
shared = {{ path = "../shared" }}

[build-dependencies]
mires-build = {mires_build}
"#,
            mires_build = deps.mires_build
        ),
    );

    files.insert(
        rel_path(&["server", "build.rs"]),
        r#"//! Compiles `../client` to a JavaScript ES module whenever `cargo-mires` is installed.
//!
//! Set `MIRES_SKIP_BUILD=1` to skip JS compilation during pure native host checks.

use std::env;
use std::path::PathBuf;

fn main() {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    match mires_build::Crate::new("../client")
        .out_dir(out_dir.join("client"))
        .build_if_available()
        .expect("mires-build failed compiling ../client")
    {
        Some(artifacts) => {
            println!(
                "cargo:rustc-env=MIRES_CLIENT_BUNDLE={}",
                artifacts.program.display()
            );
        }
        None => {
            println!("cargo:rustc-env=MIRES_CLIENT_BUNDLE=");
        }
    }
}
"#
        .to_owned(),
    );

    files.insert(
        rel_path(&["server", "src", "main.rs"]),
        format!(
            r#"#![forbid(unsafe_code)]

use shared::{{summarize, Task}};

const CLIENT_BUNDLE_PATH: &str = env!("MIRES_CLIENT_BUNDLE");

fn render_status_line(tasks: &[Task]) -> String {{
    let summary = summarize(tasks);
    if CLIENT_BUNDLE_PATH.is_empty() {{
        format!("{pkg}: {{summary}} (client bundle skipped or cargo-mires not installed)")
    }} else {{
        format!("{pkg}: {{summary}} (client bundle: {{CLIENT_BUNDLE_PATH}})")
    }}
}}

fn main() {{
    let tasks = vec![
        Task {{
            id: 1,
            title: "Share types between Rust server and JS client".to_owned(),
            done: true,
        }},
        Task {{
            id: 2,
            title: "Deploy bundle".to_owned(),
            done: false,
        }},
    ];
    println!("{{}}", render_status_line(&tasks));
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn renders_shared_summary() {{
        let line = render_status_line(&[Task {{
            id: 1,
            title: "Check".to_owned(),
            done: true,
        }}]);
        assert!(line.contains("1/1 completed"));
    }}
}}
"#
        ),
    );

    files.insert(rel_path(&[".gitignore"]), "/target\n/dist\n".to_owned());

    files.insert(
        rel_path(&["README.md"]),
        format!(
            r#"# `{pkg}`

Fullstack Rust workspace sharing domain logic (`shared`) between a native Rust `server` and a Mires-compiled JS `client`.

## Commands

```bash
# Run native unit tests across all crates (works even without cargo-mires installed)
cargo test

# Build the JS client bundle directly
cargo mires build -p client --release

# Run the native server (automatically builds `client` via mires-build in server/build.rs)
cargo run -p server
```
"#
        ),
    );

    files
}

fn build_nextjs_files(pkg: &str, deps: &DependencySpecs) -> BTreeMap<PathBuf, String> {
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
    "dev": "next dev --webpack",
    "build": "next build --webpack",
    "start": "next start",
    "typecheck": "cargo mires types && tsc --noEmit"
  }},
  "dependencies": {{
    "next": "^15.0.0",
    "react": "^19.0.0",
    "react-dom": "^19.0.0"
  }},
  "devDependencies": {{
    "@types/node": "^22.0.0",
    "@types/react": "^19.0.0",
    "@types/react-dom": "^19.0.0",
    "typescript": "^5.6.0",
    "unplugin-mires": {unplugin_json}
  }}
}}
"#
        ),
    );

    let next_extra = deps.js_plugin_extra_options("    ");
    files.insert(
        rel_path(&["next.config.mjs"]),
        format!(
            r#"import {{ withMires }} from "unplugin-mires/next";

// For Next.js Turbopack builds, you can also import `getMiresTurbopackAliases`
// from "unplugin-mires/next" and pass it to `turbopack.resolveAlias`.
export default withMires(
  {{
    reactStrictMode: true,
  }},
  {{
    crateDir: ".",{next_extra}
  }}
);
"#
        ),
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

export const metadata = {{
  title: {title},
  description: "Next.js + Rust React components compiled directly to native ESM with Mires",
}};

export default function RootLayout({{ children }}: {{ children: ReactNode }}) {{
  return (
    <html lang="en">
      <body style={{{{ fontFamily: "system-ui, sans-serif", margin: 0 }}}}>{{children}}</body>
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

Next.js App Router + React 19 application powered by Rust components compiled to native ESM via Mires and `unplugin-mires/next` (which auto-generates `mires-env.d.ts` for `"virtual:mires"`).

## Commands

```bash
# Run native Rust unit tests
cargo test

# Install JS dependencies and start Next.js dev server
npm install
npm run dev

# Build for production
npm run build
```
"#
        ),
    );

    files
}

fn build_esbuild_files(pkg: &str, deps: &DependencySpecs) -> BTreeMap<PathBuf, String> {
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
    "typescript": "^5.6.0",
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "cargo-mires-scaffold-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn validates_package_names() {
        assert_eq!(validate_package_name("my-app").unwrap(), "my-app");
        assert_eq!(validate_package_name("demo_123").unwrap(), "demo_123");
        assert!(validate_package_name("").is_err());
        assert!(validate_package_name("123app").is_err());
        assert!(validate_package_name("-leading").is_err());
        assert!(validate_package_name("trailing-").is_err());
        assert!(validate_package_name("bad space").is_err());
        assert!(validate_package_name("match").is_err());
        assert!(validate_package_name("async").is_err());
    }

    #[test]
    fn scaffolds_all_templates_with_new_and_mires_path() {
        let fake_root = temp_dir("mires-root");
        fs::create_dir_all(&fake_root).unwrap();

        for (template, expected_files) in [
            (
                ScaffoldTemplate::Lib,
                vec![rel_path(&["Cargo.toml"]), rel_path(&["src", "lib.rs"])],
            ),
            (
                ScaffoldTemplate::ViteReact,
                vec![
                    rel_path(&["Cargo.toml"]),
                    rel_path(&["src", "lib.rs"]),
                    rel_path(&["src", "App.tsx"]),
                    rel_path(&["src", "main.tsx"]),
                    rel_path(&["package.json"]),
                    rel_path(&["tsconfig.json"]),
                    rel_path(&["vite.config.ts"]),
                    rel_path(&["index.html"]),
                ],
            ),
            (
                ScaffoldTemplate::Fullstack,
                vec![
                    rel_path(&["Cargo.toml"]),
                    rel_path(&["shared", "src", "lib.rs"]),
                    rel_path(&["client", "src", "lib.rs"]),
                    rel_path(&["server", "build.rs"]),
                    rel_path(&["server", "src", "main.rs"]),
                ],
            ),
            (
                ScaffoldTemplate::Nextjs,
                vec![
                    rel_path(&["Cargo.toml"]),
                    rel_path(&["src", "lib.rs"]),
                    rel_path(&["package.json"]),
                    rel_path(&["next.config.mjs"]),
                    rel_path(&["tsconfig.json"]),
                    rel_path(&["app", "layout.tsx"]),
                    rel_path(&["app", "page.tsx"]),
                ],
            ),
            (
                ScaffoldTemplate::Esbuild,
                vec![
                    rel_path(&["Cargo.toml"]),
                    rel_path(&["src", "lib.rs"]),
                    rel_path(&["package.json"]),
                    rel_path(&["build.mjs"]),
                    rel_path(&["src", "index.ts"]),
                    rel_path(&["tsconfig.json"]),
                ],
            ),
        ] {
            let dest = temp_dir(template.as_str()).join(format!("sample-{}", template.as_str()));
            let report = scaffold_project(&ScaffoldCliOptions {
                mode: ScaffoldMode::New,
                path: dest.clone(),
                name: None,
                template,
                mires_path: Some(fake_root.clone()),
                force: false,
            })
            .unwrap();

            assert_eq!(report.package_name, format!("sample-{}", template.as_str()));
            assert!(report.skipped.is_empty());
            for expected in expected_files {
                assert!(
                    dest.join(&expected).is_file(),
                    "missing {} in template {}",
                    expected.display(),
                    template
                );
            }

            if template == ScaffoldTemplate::ViteReact {
                let pkg_json: serde_json::Value =
                    serde_json::from_str(&fs::read_to_string(dest.join("package.json")).unwrap())
                        .expect("package.json must be valid JSON");
                let unplugin_dep = pkg_json["devDependencies"]["unplugin-mires"]
                    .as_str()
                    .unwrap();
                assert!(unplugin_dep.starts_with("file:"));
                assert!(unplugin_dep.ends_with("/packages/unplugin-mires"));
                let vite_cfg = fs::read_to_string(dest.join("vite.config.ts")).unwrap();
                assert!(vite_cfg.contains("unplugin-mires/vite"));
                assert!(vite_cfg.contains("miresRoot:"));
                let lib_rs = fs::read_to_string(dest.join("src").join("lib.rs")).unwrap();
                assert!(lib_rs.contains("chunk = \"ssr\""));
                let vite_env = fs::read_to_string(dest.join("src").join("vite-env.d.ts")).unwrap();
                assert!(
                    !vite_env.contains("declare module \"virtual:mires\""),
                    "unplugin-mires/vite auto-generates virtual:mires shim"
                );
            }

            if matches!(
                template,
                ScaffoldTemplate::Nextjs | ScaffoldTemplate::Esbuild
            ) {
                let pkg_json: serde_json::Value =
                    serde_json::from_str(&fs::read_to_string(dest.join("package.json")).unwrap())
                        .expect("package.json must be valid JSON");
                let unplugin_dep = pkg_json["devDependencies"]["unplugin-mires"]
                    .as_str()
                    .unwrap();
                assert!(unplugin_dep.starts_with("file:"));
                assert!(unplugin_dep.ends_with("/packages/unplugin-mires"));
            }

            let _ = fs::remove_dir_all(dest.parent().unwrap());
        }

        let _ = fs::remove_dir_all(&fake_root);
    }

    #[test]
    fn new_refuses_non_empty_directory_unless_forced() {
        let dest = temp_dir("non-empty").join("demo-lib");
        fs::create_dir_all(&dest).unwrap();
        fs::write(dest.join("existing.txt"), "keep").unwrap();

        let opts = ScaffoldCliOptions {
            mode: ScaffoldMode::New,
            path: dest.clone(),
            name: None,
            template: ScaffoldTemplate::Lib,
            mires_path: None,
            force: false,
        };
        assert!(scaffold_project(&opts).is_err());

        let forced = ScaffoldCliOptions {
            force: true,
            ..opts
        };
        let report = scaffold_project(&forced).unwrap();
        assert!(!report.created.is_empty());
        assert!(dest.join("Cargo.toml").is_file());

        let _ = fs::remove_dir_all(dest.parent().unwrap());
    }

    #[test]
    fn init_preserves_existing_files_unless_forced() {
        let dest = temp_dir("init-preserve").join("demo-init");
        fs::create_dir_all(dest.join("src")).unwrap();
        let custom_readme = "# Custom README\n";
        fs::write(dest.join("README.md"), custom_readme).unwrap();

        let report = scaffold_project(&ScaffoldCliOptions {
            mode: ScaffoldMode::Init,
            path: dest.clone(),
            name: Some("custom-name".to_owned()),
            template: ScaffoldTemplate::Lib,
            mires_path: None,
            force: false,
        })
        .unwrap();

        assert_eq!(report.package_name, "custom-name");
        assert!(report.skipped.contains(&rel_path(&["README.md"])));
        assert_eq!(
            fs::read_to_string(dest.join("README.md")).unwrap(),
            custom_readme
        );
        assert!(dest.join("Cargo.toml").is_file());
        let cargo_toml = fs::read_to_string(dest.join("Cargo.toml")).unwrap();
        assert!(cargo_toml.contains("name = \"custom-name\""));
        assert!(cargo_toml.contains("mires = \"0.1\""));

        let forced = scaffold_project(&ScaffoldCliOptions {
            mode: ScaffoldMode::Init,
            path: dest.clone(),
            name: Some("custom-name".to_owned()),
            template: ScaffoldTemplate::Lib,
            mires_path: None,
            force: true,
        })
        .unwrap();
        assert!(forced.skipped.is_empty());
        assert_ne!(
            fs::read_to_string(dest.join("README.md")).unwrap(),
            custom_readme
        );

        let _ = fs::remove_dir_all(dest.parent().unwrap());
    }
}
