//! Template file generator for the `fullstack` Rust workspace scaffold.

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::{rel_path, DependencySpecs};

pub(super) fn build_fullstack_files(
    pkg: &str,
    deps: &DependencySpecs,
) -> BTreeMap<PathBuf, String> {
    let mut files = BTreeMap::new();
    insert_fullstack_shared(&mut files, pkg);
    insert_fullstack_client(&mut files, pkg, deps);
    insert_fullstack_server(&mut files, pkg, deps);
    insert_fullstack_docs(&mut files, pkg);
    files
}

fn insert_fullstack_shared(files: &mut BTreeMap<PathBuf, String>, pkg: &str) {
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
        format!(
            r#"[package]
name = "shared"
version = "0.1.0"
edition = "2021"
publish = false
description = "Shared domain types and logic for {pkg}"

[lints.rust]
unexpected_cfgs = {{ level = "warn", check-cfg = ['cfg(mires)'] }}
"#
        ),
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
}

fn insert_fullstack_client(
    files: &mut BTreeMap<PathBuf, String>,
    pkg: &str,
    deps: &DependencySpecs,
) {
    files.insert(
        rel_path(&["client", "Cargo.toml"]),
        format!(
            r#"[package]
name = "client"
version = "0.1.0"
edition = "2021"
publish = false
description = "Browser ES module client for {pkg}"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
shared = {{ path = "../shared" }}
mires = {mires}

[package.metadata.mires]
format = "esm"
runtime = "inline"
dts = true

[lints.rust]
unexpected_cfgs = {{ level = "warn", check-cfg = ['cfg(mires)'] }}
"#,
            mires = deps.mires
        ),
    );

    files.insert(
        rel_path(&["client", "src", "lib.rs"]),
        r#"#![forbid(unsafe_code)]

use mires::prelude::*;
use shared::{summarize, validate_title, Task};

#[js_export(name = "createTask")]
pub fn create_task(id: u32, raw_title: &str) -> Result<Task, String> {
    let title = validate_title(raw_title)?;
    Ok(Task {
        id,
        title,
        done: false,
    })
}

#[js_export(name = "summarizeTasks")]
pub fn summarize_tasks(tasks: Vec<Task>) -> String {
    summarize(&tasks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_and_summarizes_tasks() {
        let mut first = create_task(1, "Write Rust").unwrap();
        first.done = true;
        let second = create_task(2, "Run in JS").unwrap();
        assert_eq!(summarize_tasks(vec![first, second]), "1/2 completed");
    }
}
"#
        .to_owned(),
    );
}

fn insert_fullstack_server(
    files: &mut BTreeMap<PathBuf, String>,
    pkg: &str,
    deps: &DependencySpecs,
) {
    files.insert(
        rel_path(&["server", "Cargo.toml"]),
        format!(
            r#"[package]
name = "server"
version = "0.1.0"
edition = "2021"
publish = false
description = "Native Rust HTTP server for {pkg}"

[dependencies]
shared = {{ path = "../shared" }}

[build-dependencies]
mires-build = {mires_build}

[lints.rust]
unexpected_cfgs = {{ level = "warn", check-cfg = ['cfg(mires)'] }}
"#,
            mires_build = deps.mires_build
        ),
    );

    files.insert(
        rel_path(&["server", "build.rs"]),
        r#"//! Compiles `../client` to a JavaScript ES module and generates `$OUT_DIR/client_assets.rs`
//! whenever `cargo-mires` is installed.
//!
//! Set `MIRES_SKIP_BUILD=1` to skip JS compilation during pure native host checks.

fn main() {
    let _ = mires_build::Crate::new("../client")
        .emit_rust_module("client_assets.rs")
        .build_if_available()
        .expect("mires-build failed compiling ../client");
}
"#
        .to_owned(),
    );

    insert_fullstack_server_main(files, pkg);
}

fn insert_fullstack_server_main(files: &mut BTreeMap<PathBuf, String>, pkg: &str) {
    files.insert(
        rel_path(&["server", "src", "main.rs"]),
        format!(
            r#"#![forbid(unsafe_code)]

use std::env;
use std::io::{{BufRead, BufReader, Write}};
use std::net::{{TcpListener, TcpStream}};

use shared::{{summarize, Task}};

mod client_assets {{
    include!(concat!(env!("OUT_DIR"), "/client_assets.rs"));
}}

const DEFAULT_ADDR: &str = "127.0.0.1:3000";

fn seed_tasks() -> Vec<Task> {{
    vec![
        Task {{
            id: 1,
            title: "Share types between Rust server and JS client".to_owned(),
            done: true,
        }},
        Task {{
            id: 2,
            title: "Serve compiled client.mjs from Rust".to_owned(),
            done: false,
        }},
    ]
}}

fn render_index_html(tasks: &[Task]) -> String {{
    let summary = summarize(tasks);
    let entry_name = client_assets::ENTRY_NAME;
    format!(
        "<!doctype html>\n\
<html lang=\"en\">\n\
  <head>\n\
    <meta charset=\"utf-8\" />\n\
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />\n\
    <title>{pkg} — Fullstack Mires</title>\n\
  </head>\n\
  <body style=\"font-family: system-ui, sans-serif; max-width: 640px; margin: 2rem auto; padding: 0 1rem;\">\n\
    <h1>{pkg}</h1>\n\
    <p>Server summary (Rust): <strong>{{summary}}</strong></p>\n\
    <p id=\"client-status\">Loading compiled Rust ES module ({{entry_name}})...</p>\n\
    <script type=\"module\">\n\
      import {{{{ createTask, summarizeTasks }}}} from \"/{{entry_name}}\";\n\
      const tasks = [\n\
        createTask(1, \"Shared Rust domain types\"),\n\
        createTask(2, \"Zero-serde JS interop\"),\n\
      ];\n\
      tasks[0].done = true;\n\
      document.getElementById(\"client-status\").textContent =\n\
        \"Client summary (Rust -> JS): \" + summarizeTasks(tasks);\n\
    </script>\n\
  </body>\n\
</html>\n"
    )
}}

fn route_request(path: &str, tasks: &[Task]) -> (&'static str, &'static str, Vec<u8>) {{
    let clean = path.split('?').next().unwrap_or(path);
    let entry_route = format!("/{{}}", client_assets::ENTRY_NAME);
    if clean == "/" || clean == "/index.html" {{
        (
            "200 OK",
            "text/html; charset=utf-8",
            render_index_html(tasks).into_bytes(),
        )
    }} else if clean == entry_route || clean == "/client.mjs" {{
        (
            "200 OK",
            "text/javascript; charset=utf-8",
            client_assets::ENTRY_JS.as_bytes().to_vec(),
        )
    }} else if let Some((_, bytes)) = client_assets::FILES
        .iter()
        .find(|(name, _)| clean.trim_start_matches('/') == *name)
    {{
        let content_type = if clean.ends_with(".map") || clean.ends_with(".json") {{
            "application/json; charset=utf-8"
        }} else {{
            "text/javascript; charset=utf-8"
        }};
        ("200 OK", content_type, (*bytes).to_vec())
    }} else if clean == "/health" {{
        ("200 OK", "text/plain; charset=utf-8", b"ok\n".to_vec())
    }} else {{
        (
            "404 Not Found",
            "text/plain; charset=utf-8",
            b"Not Found\n".to_vec(),
        )
    }}
}}

fn handle_connection(mut stream: TcpStream, tasks: &[Task]) {{
    let mut reader = BufReader::new(&stream);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).is_err() {{
        return;
    }}
    let path = request_line.split_whitespace().nth(1).unwrap_or("/");
    let (status, content_type, body) = route_request(path, tasks);
    let header = format!(
        "HTTP/1.1 {{status}}\r\nContent-Type: {{content_type}}\r\nContent-Length: {{}}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(&body);
    let _ = stream.flush();
}}

fn main() {{
    let tasks = seed_tasks();
    if env::args().any(|arg| arg == "--check") {{
        println!(
            "{pkg}: {{}} (embedded {{}} — {{}} bytes)",
            summarize(&tasks),
            client_assets::ENTRY_NAME,
            client_assets::ENTRY_JS.len()
        );
        return;
    }}

    let addr = env::var("BIND_ADDR").unwrap_or_else(|_| DEFAULT_ADDR.to_owned());
    let listener = TcpListener::bind(&addr).unwrap_or_else(|err| {{
        panic!("failed to bind HTTP server on {{addr}}: {{err}}");
    }});
    println!(
        "{pkg} listening on http://{{addr}} (serving / and /{{}})",
        client_assets::ENTRY_NAME
    );
    for stream in listener.incoming().flatten() {{
        handle_connection(stream, &tasks);
    }}
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn renders_html_and_serves_embedded_client_module() {{
        let tasks = seed_tasks();
        let (status, ct, body) = route_request("/", &tasks);
        assert_eq!(status, "200 OK");
        assert!(ct.contains("text/html"));
        let html = String::from_utf8(body).unwrap();
        assert!(html.contains("{pkg}"));
        assert!(html.contains("1/2 completed"));
        assert!(html.contains(client_assets::ENTRY_NAME));

        let (js_status, js_ct, js_body) = route_request("/client.mjs", &tasks);
        assert_eq!(js_status, "200 OK");
        assert!(js_ct.contains("text/javascript"));
        assert_eq!(js_body, client_assets::ENTRY_JS.as_bytes());

        let (miss_status, _, _) = route_request("/does-not-exist", &tasks);
        assert_eq!(miss_status, "404 Not Found");
    }}
}}
"#
        ),
    );
}

fn insert_fullstack_docs(files: &mut BTreeMap<PathBuf, String>, pkg: &str) {
    files.insert(rel_path(&[".gitignore"]), "/target\n/dist\n".to_owned());

    files.insert(
        rel_path(&["README.md"]),
        format!(
            r#"# `{pkg}`

Fullstack Rust workspace sharing domain types (`shared::Task`) directly between a native Rust HTTP `server` and a Mires-compiled JS `client` — with zero wrapper structs or serialization boilerplate.

## Commands

```bash
# Run native unit tests across all crates (works even without cargo-mires installed)
cargo test

# Build the JS client bundle directly
cargo mires build -p client --release

# Verify server + embedded client bundle without starting the HTTP listener
cargo run -p server -- --check

# Start the zero-dependency Rust HTTP server on http://127.0.0.1:3000
cargo run -p server
```
"#
        ),
    );
}
