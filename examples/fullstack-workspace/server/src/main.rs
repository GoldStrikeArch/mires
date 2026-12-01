//! Native Rust server binary sharing the exact same `shared` domain types and
//! validation logic that `client` compiles to JavaScript via `cargo mires`.
//!
//! `build.rs` compiles `../client` automatically via `mires_build::Crate::new("../client")`
//! when `cargo-mires` is available and exposes the emitted path in `MIRES_CLIENT_BUNDLE`
//! (set `MIRES_SKIP_CLIENT_BUILD=1` to skip). You can also build the bundle manually:
//! ```sh
//! cargo mires build -p client --release --out-dir dist
//! ```

use std::path::{Path, PathBuf};

use shared::{filter_tasks, summarize_tasks, validate_title, FilterOptions, Priority, TaskItem};

/// Resolves the path where `cargo mires build -p client` publishes the compiled ES module.
fn client_bundle_path(dist_dir: &Path) -> PathBuf {
    dist_dir.join("client.mjs")
}

/// Resolves the compiled client ES module path, preferring the bundle built by `build.rs`
/// (`MIRES_CLIENT_BUNDLE`) when present on disk and falling back to `dist/client.mjs`.
fn resolve_client_bundle(built_bundle: Option<&str>, dist_dir: &Path) -> PathBuf {
    built_bundle
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_file())
        .unwrap_or_else(|| client_bundle_path(dist_dir))
}

fn seed_tasks() -> Result<Vec<TaskItem>, String> {
    Ok(vec![
        TaskItem {
            id: 1,
            title: validate_title("  Compile Rust client to ESM  ")?,
            done: true,
            priority: Priority::High,
            tags: vec!["rust".to_owned(), "mires".to_owned()],
        },
        TaskItem {
            id: 2,
            title: validate_title("  Serve client.mjs from Rust server  ")?,
            done: false,
            priority: Priority::Medium,
            tags: vec!["rust".to_owned(), "web".to_owned()],
        },
    ])
}

fn main() {
    let tasks = seed_tasks().expect("seed task titles are valid");
    let summary = summarize_tasks(&tasks);
    let pending = filter_tasks(
        &tasks,
        Some(&FilterOptions {
            done: Some(false),
            tag: None,
            min_priority: None,
        }),
    );

    println!(
        "Loaded {} tasks ({} completed, {} pending)",
        summary.total,
        summary.completed,
        pending.len()
    );
    for entry in &summary.by_tag {
        println!("  #{}: {}", entry.tag, entry.count);
    }

    let bundle = resolve_client_bundle(option_env!("MIRES_CLIENT_BUNDLE"), Path::new("dist"));
    if bundle.is_file() {
        println!(
            "Compiled client bundle ready to serve: {}",
            bundle.display()
        );
    } else {
        println!(
            "Tip: run `cargo mires build -p client --release --out-dir dist` to generate {}",
            bundle.display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_uses_shared_validation_and_summary() {
        let tasks = seed_tasks().unwrap();
        let summary = summarize_tasks(&tasks);
        assert_eq!(summary.total, 2);
        assert_eq!(summary.completed, 1);
        assert_eq!(tasks[0].title, "Compile Rust client to ESM");
        assert_eq!(
            client_bundle_path(Path::new("dist")),
            Path::new("dist/client.mjs")
        );
        assert_eq!(
            resolve_client_bundle(None, Path::new("dist")),
            Path::new("dist/client.mjs")
        );
        assert_eq!(
            resolve_client_bundle(Some(""), Path::new("dist")),
            Path::new("dist/client.mjs")
        );
    }
}
