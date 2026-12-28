//! Pure-std file-watching loop for `cargo mires watch`.

use std::collections::BTreeMap;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use sha2::{Digest, Sha256};

use crate::build_cmd::{self, BuildPlan};
use crate::cli::{BuildCliOptions, PanicFmt, PanicMode, Profile};
use crate::daemon_client::{is_daemon_disabled, ENV_DAEMON_SOCK, MAX_UNIX_SOCK_PATH_LEN};
#[cfg(unix)]
use crate::daemon_client::{probe_daemon_ping, send_daemon_shutdown};
use crate::error::Result;
use crate::link;
use crate::metadata;
use crate::sysroot::ToolchainInfo;
use crate::toolchain::{self, ToolchainSource};
use crate::util::canonicalize_clean;

/// Responsive active poll interval (~25ms median edit-detection latency).
const ACTIVE_POLL_INTERVAL: Duration = Duration::from_millis(50);
/// Relaxed poll interval once the workspace has been idle for [`IDLE_BACKOFF_AFTER`].
const IDLE_POLL_INTERVAL: Duration = Duration::from_millis(150);
/// Idle duration before backing off from [`ACTIVE_POLL_INTERVAL`] to [`IDLE_POLL_INTERVAL`].
const IDLE_BACKOFF_AFTER: Duration = Duration::from_secs(5);

fn poll_interval_for_idle(idle_for: Duration) -> Duration {
    if idle_for >= IDLE_BACKOFF_AFTER {
        IDLE_POLL_INTERVAL
    } else {
        ACTIVE_POLL_INTERVAL
    }
}

/// Retained [`ToolchainInfo`] across watch rebuilds so `cargo mires watch` skips re-hashing
/// `mires-link` and `librustc_codegen_mires` on every edit, while invalidating immediately if
/// either binary changes on disk or if sysroot settings (`profile`, `panic`, `panic_fmt`) change.
struct RetainedToolchain {
    info: ToolchainInfo,
    profile: Profile,
    panic: PanicMode,
    panic_fmt: PanicFmt,
    dylib_stamp: FileStamp,
    linker_stamp: FileStamp,
}

impl RetainedToolchain {
    fn capture(ctx: &metadata::PackageContext, info: ToolchainInfo) -> Option<Self> {
        let dylib_stamp = stat_file_stamp(&info.dylib_path)?;
        let linker_stamp = stat_file_stamp(&info.mires_link_path)?;
        Some(Self {
            info,
            profile: ctx.config.profile(),
            panic: ctx.config.panic,
            panic_fmt: ctx.config.panic_fmt,
            dylib_stamp,
            linker_stamp,
        })
    }

    fn matches(&self, ctx: &metadata::PackageContext) -> bool {
        self.profile == ctx.config.profile()
            && self.panic == ctx.config.panic
            && self.panic_fmt == ctx.config.panic_fmt
            && stat_file_stamp(&self.info.dylib_path) == Some(self.dylib_stamp)
            && stat_file_stamp(&self.info.mires_link_path) == Some(self.linker_stamp)
    }
}

/// Maximum watched file size (256 KiB) hashed for same-length/same-mtime edit detection.
/// Manifests (`Cargo.toml`, `Cargo.lock`) are always hashed regardless of size.
const MAX_WATCH_CONTENT_HASH_BYTES: u64 = 256 * 1024;

fn stat_file_stamp(path: &Path) -> Option<FileStamp> {
    let meta = fs::metadata(path).ok()?;
    meta.is_file().then(|| FileStamp {
        len: meta.len(),
        modified: meta.modified().ok(),
        content_sha256: None,
    })
}

fn watched_file_stamp(path: &Path, meta: &fs::Metadata) -> FileStamp {
    let len = meta.len();
    let is_manifest = matches!(
        path.file_name().and_then(|n| n.to_str()),
        Some("Cargo.toml" | "Cargo.lock")
    );
    let content_sha256 = if is_manifest || len <= MAX_WATCH_CONTENT_HASH_BYTES {
        fs::read(path)
            .ok()
            .map(|bytes| Sha256::digest(&bytes).into())
    } else {
        None
    };
    FileStamp {
        len,
        modified: meta.modified().ok(),
        content_sha256,
    }
}

const SKIP_DIRS: [&str; 6] = ["target", "build", ".git", "node_modules", ".hg", ".svn"];

#[cfg(unix)]
const DAEMON_READY_TIMEOUT: Duration = Duration::from_secs(2);
#[cfg(unix)]
const DAEMON_POLL_STEP: Duration = Duration::from_millis(10);
#[cfg(unix)]
const DAEMON_SHUTDOWN_WAIT: Duration = Duration::from_millis(500);

/// Metadata and content-digest stamp used to detect source and manifest edits reliably even
/// when file length and coarse filesystem timestamps (e.g. Windows NTFS ticks or preserved
/// mtimes) do not change.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FileStamp {
    pub len: u64,
    pub modified: Option<SystemTime>,
    pub content_sha256: Option<[u8; 32]>,
}

/// Snapshot of watched `.rs` and `Cargo.toml` files mapped to their metadata stamps.
pub type Snapshot = BTreeMap<PathBuf, FileStamp>;

/// Pre-canonicalized watch configuration reused across polling ticks so `fs::canonicalize`
/// is only called when loading or reloading `Cargo.toml` metadata, never per directory on every tick.
#[derive(Clone, Debug)]
struct WatchState {
    workspace_root: PathBuf,
    roots: Vec<(PathBuf, PathBuf)>,
    canonical_ignores: Vec<PathBuf>,
}

impl WatchState {
    #[cfg(test)]
    fn from_context(ctx: &metadata::PackageContext) -> Self {
        Self::from_context_with_std(ctx, None)
    }

    fn from_context_with_std(ctx: &metadata::PackageContext, mires_std_src: Option<&Path>) -> Self {
        let mut roots = watched_roots(
            &ctx.workspace_root,
            &ctx.package.manifest_dir,
            &ctx.dep_files,
        );
        if let Some(std_src) = mires_std_src {
            let std_canon = canonicalize_clean(std_src);
            if !roots
                .iter()
                .any(|existing| std_canon.starts_with(canonicalize_clean(existing)))
            {
                roots.push(std_canon);
            }
        }
        let ignore_dirs = vec![ctx.config.out_dir.clone(), ctx.target_directory.clone()];
        Self::new(ctx.workspace_root.clone(), &roots, &ignore_dirs)
    }

    fn new(workspace_root: PathBuf, roots: &[PathBuf], ignore_dirs: &[PathBuf]) -> Self {
        let canonical_roots = roots
            .iter()
            .map(|r| {
                let canon = fs::canonicalize(r).unwrap_or_else(|_| r.clone());
                (r.clone(), canon)
            })
            .collect();
        let canonical_ignores = ignore_dirs
            .iter()
            .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.clone()))
            .collect();
        Self {
            workspace_root,
            roots: canonical_roots,
            canonical_ignores,
        }
    }

    fn snapshot(&self) -> Snapshot {
        let mut snapshot = BTreeMap::new();
        for (root, canon_root) in &self.roots {
            scan_dir_iterative(root, canon_root, &self.canonical_ignores, &mut snapshot);
        }
        snapshot
    }
}

/// Locate local `<mires_root>/mires-std/src` when developing against a local Mires checkout
/// (`--mires-root`, `MIRES_ROOT`, or auto-detected sibling source checkout) so editing `mires-std`
/// clears `retained_toolchain` and triggers a sysroot + app rebuild in `cargo mires watch`.
fn resolve_mires_std_src_dir(mires_root_override: Option<&Path>) -> Option<PathBuf> {
    if let Some(root) = mires_root_override {
        let std_src = root.join("mires-std").join("src");
        return std_src.is_dir().then(|| canonicalize_clean(&std_src));
    }
    if let Some(env_root) = env::var_os("MIRES_ROOT").filter(|v| !v.is_empty()) {
        let std_src = PathBuf::from(env_root).join("mires-std").join("src");
        return std_src.is_dir().then(|| canonicalize_clean(&std_src));
    }
    if let Ok(ToolchainSource::SourceCheckout(checkout_root)) =
        toolchain::resolve_toolchain_source(None)
    {
        let std_src = checkout_root.join("mires-std").join("src");
        return std_src.is_dir().then(|| canonicalize_clean(&std_src));
    }
    None
}

struct ReloadOutcome {
    next_snapshot: Snapshot,
    metadata_valid: bool,
}

struct WatchSession {
    ctx: metadata::PackageContext,
    watch_state: WatchState,
    last_snapshot: Snapshot,
    metadata_valid: bool,
    retained_toolchain: Option<RetainedToolchain>,
    mires_std_src: Option<PathBuf>,
}

impl WatchSession {
    fn new(ctx: metadata::PackageContext, mires_std_src: Option<PathBuf>) -> Self {
        let watch_state = WatchState::from_context_with_std(&ctx, mires_std_src.as_deref());
        let last_snapshot = watch_state.snapshot();
        Self {
            ctx,
            watch_state,
            last_snapshot,
            metadata_valid: true,
            retained_toolchain: None,
            mires_std_src,
        }
    }

    /// Process a detected filesystem snapshot change.
    ///
    /// Returns `Some(changed_paths)` when metadata is valid and a rebuild should run, or `None`
    /// when metadata validation failed (keeping previous watch roots for recovery and skipping
    /// `run_once_warm` until a subsequent edit makes metadata valid again).
    fn handle_change(
        &mut self,
        current: Snapshot,
        reload_fn: impl FnOnce() -> Result<metadata::PackageContext>,
        err_out: &mut impl std::io::Write,
    ) -> Option<Vec<PathBuf>> {
        let changed = diff_snapshots(&self.last_snapshot, &current);
        let in_mires_std = |path: &Path| {
            self.mires_std_src
                .as_deref()
                .is_some_and(|dir| canonicalize_clean(path).starts_with(dir))
        };
        let mires_std_changed = changed.iter().any(|path| in_mires_std(path));
        let manifest_changed = changed.iter().any(|path| {
            !in_mires_std(path)
                && matches!(
                    path.file_name().and_then(|n| n.to_str()),
                    Some("Cargo.toml" | "Cargo.lock")
                )
        });
        let structure_changed = changed.iter().any(|path| {
            !in_mires_std(path)
                && self.last_snapshot.contains_key(path) != current.contains_key(path)
        });

        if manifest_changed || mires_std_changed {
            self.retained_toolchain = None;
        }

        if !self.metadata_valid || manifest_changed || structure_changed {
            let was_invalid = !self.metadata_valid;
            let outcome = apply_metadata_reload(
                reload_fn(),
                &mut self.ctx,
                &mut self.watch_state,
                self.mires_std_src.as_deref(),
                current,
                err_out,
            );
            self.last_snapshot = outcome.next_snapshot;
            self.metadata_valid = outcome.metadata_valid;
            if !self.metadata_valid {
                return None;
            }
            if was_invalid {
                self.retained_toolchain = None;
            }
        } else {
            self.last_snapshot = current;
        }

        Some(changed)
    }
}

/// Run an initial build and then poll workspace/crate sources with adaptive backoff (50ms active,
/// 150ms idle), retaining validated `ToolchainInfo` across rebuilds.
pub fn run(opts: &BuildCliOptions) -> Result<()> {
    let ctx = metadata::load_package_context(opts)?;
    let mires_std_src = resolve_mires_std_src_dir(opts.compile.mires_root.as_deref());
    let mut session = WatchSession::new(ctx, mires_std_src);

    let mut daemon = start_watch_daemon(opts, &session.ctx.target_directory);

    run_once_warm(opts, &session.ctx, &mut session.retained_toolchain);
    eprintln!("watching for changes in Rust sources, crate assets, and Cargo manifests (Ctrl-C to stop)...");

    let mut last_activity = Instant::now();
    loop {
        thread::sleep(poll_interval_for_idle(last_activity.elapsed()));
        let current = session.watch_state.snapshot();
        if current == session.last_snapshot {
            continue;
        }
        last_activity = Instant::now();

        let mut stderr = std::io::stderr();
        let Some(changed) = session.handle_change(
            current,
            || metadata::load_package_context(opts),
            &mut stderr,
        ) else {
            continue;
        };

        if let Some(first) = changed.first() {
            let display = first
                .strip_prefix(&session.watch_state.workspace_root)
                .unwrap_or(first)
                .display();
            if changed.len() == 1 {
                eprintln!("\nchange detected in {display}; rebuilding...");
            } else {
                eprintln!(
                    "\nchange detected in {display} (+{} more); rebuilding...",
                    changed.len() - 1
                );
            }
        } else {
            eprintln!("\nchange detected; rebuilding...");
        }
        if let Some(guard) = daemon.as_mut() {
            guard.restart_if_exited(opts.compile.verbose);
        }
        run_once_warm(opts, &session.ctx, &mut session.retained_toolchain);
    }
}

/// Apply a metadata reload result in `cargo mires watch`, unconditionally writing reload errors
/// to `err_out` (never gated on `--verbose`) while keeping previous watch roots intact.
fn apply_metadata_reload(
    reload_result: Result<metadata::PackageContext>,
    ctx: &mut metadata::PackageContext,
    watch_state: &mut WatchState,
    mires_std_src: Option<&Path>,
    current_snapshot: Snapshot,
    err_out: &mut impl std::io::Write,
) -> ReloadOutcome {
    match reload_result {
        Ok(reloaded) => {
            *watch_state = WatchState::from_context_with_std(&reloaded, mires_std_src);
            *ctx = reloaded;
            ReloadOutcome {
                next_snapshot: watch_state.snapshot(),
                metadata_valid: true,
            }
        }
        Err(err) => {
            if writeln!(
                err_out,
                "cargo-mires (watch): keeping previous watch roots after metadata reload error: {err}"
            )
            .is_err()
            {
                // Best-effort diagnostic output; keep watching even if stderr is closed.
            }
            ReloadOutcome {
                next_snapshot: current_snapshot,
                metadata_valid: false,
            }
        }
    }
}

/// Computes the Unix domain socket path for a watch-managed `mires-link --daemon`.
///
/// Prefers `<target_directory>/mires-daemon-<pid>.sock`, falling back to a short deterministic
/// path under the OS temp directory when the target path would exceed Unix `SUN_LEN` limits.
#[must_use]
pub fn daemon_socket_path(target_directory: &Path, pid: u32) -> PathBuf {
    let candidate = target_directory.join(format!("mires-daemon-{pid}.sock"));
    if candidate.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
        return candidate;
    }
    let digest = Sha256::digest(target_directory.to_string_lossy().as_bytes());
    let short_hash = format!(
        "{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    );
    let short_name = format!("mires-d-{pid}-{short_hash}.sock");
    let temp_candidate = env::temp_dir().join(&short_name);
    if temp_candidate.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
        temp_candidate
    } else {
        #[cfg(unix)]
        {
            PathBuf::from("/tmp").join(short_name)
        }
        #[cfg(not(unix))]
        {
            temp_candidate
        }
    }
}

fn start_watch_daemon(opts: &BuildCliOptions, target_directory: &Path) -> Option<DaemonGuard> {
    if is_daemon_disabled() {
        return None;
    }
    if env::var_os(ENV_DAEMON_SOCK).is_some_and(|v| !v.is_empty()) {
        return None;
    }
    if !cfg!(unix) {
        return None;
    }
    let mires_link = match link::resolve_mires_link_bin(
        opts.compile.mires_root.as_deref(),
        opts.compile.verbose,
    ) {
        Ok(path) => path,
        Err(err) => {
            if opts.compile.verbose {
                eprintln!(
                    "cargo-mires (watch): continuing without linker daemon (could not locate mires-link: {err})"
                );
            }
            return None;
        }
    };
    let sock_path = daemon_socket_path(target_directory, std::process::id());
    match DaemonGuard::start(&mires_link, sock_path, opts.compile.verbose) {
        Some(guard) => {
            if opts.compile.verbose {
                eprintln!(
                    "cargo-mires (watch): persistent linker daemon active at {}",
                    guard.socket_path().display()
                );
            }
            Some(guard)
        }
        None => {
            if opts.compile.verbose {
                eprintln!(
                    "cargo-mires (watch): linker daemon failed to start; falling back to per-build linking"
                );
            }
            None
        }
    }
}

/// RAII guard owning a background `mires-link --daemon` process and its `MIRES_DAEMON_SOCK` export.
///
/// Dropping the guard restores `MIRES_DAEMON_SOCK`, requests graceful daemon shutdown (falling
/// back to terminating and reaping the child), and removes any leftover socket file.
pub struct DaemonGuard {
    #[cfg(unix)]
    mires_link: PathBuf,
    #[cfg(unix)]
    child: Option<std::process::Child>,
    socket_path: PathBuf,
    prev_env: Option<OsString>,
    env_installed: bool,
}

impl DaemonGuard {
    /// Returns the socket path managed by this guard.
    #[must_use]
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Spawns `mires-link --daemon --socket <socket_path>`, waits up to 2s for `Ping` readiness,
    /// and sets `MIRES_DAEMON_SOCK` for child `cargo` builds spawned in this single-threaded watch
    /// loop. Returns `None` cleanly on failure or on non-Unix platforms.
    #[cfg(unix)]
    pub fn start(mires_link: &Path, socket_path: PathBuf, verbose: bool) -> Option<Self> {
        let child = spawn_and_wait_daemon(mires_link, &socket_path, verbose)?;
        let prev_env = env::var_os(ENV_DAEMON_SOCK);
        env::set_var(ENV_DAEMON_SOCK, &socket_path);
        Some(Self {
            mires_link: mires_link.to_path_buf(),
            child: Some(child),
            socket_path,
            prev_env,
            env_installed: true,
        })
    }

    #[cfg(not(unix))]
    pub fn start(_mires_link: &Path, _socket_path: PathBuf, _verbose: bool) -> Option<Self> {
        None
    }

    /// Restarts the daemon if it exited unexpectedly between watch rebuilds.
    #[cfg(unix)]
    pub fn restart_if_exited(&mut self, verbose: bool) {
        let exited = match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(Some(_))),
            None => true,
        };
        if !exited {
            return;
        }
        self.child = spawn_and_wait_daemon(&self.mires_link, &self.socket_path, verbose);
        if self.child.is_none() && verbose {
            eprintln!(
                "cargo-mires (watch): linker daemon restart failed; falling back to per-build linking"
            );
        }
    }

    #[cfg(not(unix))]
    pub fn restart_if_exited(&mut self, _verbose: bool) {}
}

impl Drop for DaemonGuard {
    fn drop(&mut self) {
        if self.env_installed {
            match self.prev_env.take() {
                Some(prev) => env::set_var(ENV_DAEMON_SOCK, prev),
                None => env::remove_var(ENV_DAEMON_SOCK),
            }
            self.env_installed = false;
        }
        #[cfg(unix)]
        {
            send_daemon_shutdown(&self.socket_path);
            if let Some(mut child) = self.child.take() {
                let deadline = std::time::Instant::now() + DAEMON_SHUTDOWN_WAIT;
                let mut reaped = false;
                while std::time::Instant::now() < deadline {
                    match child.try_wait() {
                        Ok(Some(_)) => {
                            reaped = true;
                            break;
                        }
                        Ok(None) => thread::sleep(DAEMON_POLL_STEP),
                        Err(_) => break,
                    }
                }
                if !reaped {
                    if child.kill().is_err() {
                        // Child may have exited concurrently right before kill.
                    }
                    if child.wait().is_err() {
                        // Best-effort wait to avoid leaving a zombie process.
                    }
                }
            }
        }
        if self.socket_path.exists() && fs::remove_file(&self.socket_path).is_err() {
            // Best-effort removal if the daemon already unlinked the socket on exit.
        }
    }
}

#[cfg(unix)]
fn spawn_and_wait_daemon(
    mires_link: &Path,
    socket_path: &Path,
    verbose: bool,
) -> Option<std::process::Child> {
    use std::process::{Command, Stdio};
    use std::time::Instant;

    if let Some(parent) = socket_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if fs::create_dir_all(parent).is_err() {
            return None;
        }
    }
    let mut cmd = Command::new(mires_link);
    cmd.arg("--daemon")
        .arg("--socket")
        .arg(socket_path)
        .arg("--watch-parent-stdin")
        .env_remove(ENV_DAEMON_SOCK)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => {
            if verbose {
                eprintln!(
                    "cargo-mires (watch): failed to spawn `{}`: {err}",
                    mires_link.display()
                );
            }
            return None;
        }
    };

    let deadline = Instant::now() + DAEMON_READY_TIMEOUT;
    while Instant::now() < deadline {
        if let Ok(Some(_status)) = child.try_wait() {
            return None;
        }
        if probe_daemon_ping(socket_path) {
            return Some(child);
        }
        thread::sleep(DAEMON_POLL_STEP);
    }

    send_daemon_shutdown(socket_path);
    if child.kill().is_err() {
        // Child may already have exited while timing out.
    }
    if child.wait().is_err() {
        // Best-effort reap after failed readiness probe.
    }
    if socket_path.exists() && fs::remove_file(socket_path).is_err() {
        // Best-effort cleanup of unready socket file.
    }
    None
}

fn run_once_warm(
    opts: &BuildCliOptions,
    ctx: &metadata::PackageContext,
    retained_toolchain: &mut Option<RetainedToolchain>,
) {
    let started = Instant::now();
    let plan = BuildPlan::from_context(opts, ctx.clone());
    let toolchain = match retained_toolchain.as_ref().filter(|tc| tc.matches(ctx)) {
        Some(cached) => cached.info.clone(),
        None => match build_cmd::ensure_toolchain_for_plan(&plan) {
            Ok(fresh) => {
                *retained_toolchain = RetainedToolchain::capture(ctx, fresh.clone());
                fresh
            }
            Err(err) => {
                eprintln!("error: {err}");
                return;
            }
        },
    };
    if let Err(err) = build_cmd::run_build_with_plan(plan, toolchain, started) {
        eprintln!("error: {err}");
    }
}

fn watched_roots(
    workspace_root: &Path,
    manifest_dir: &Path,
    dep_files: &[PathBuf],
) -> Vec<PathBuf> {
    let mut roots = vec![workspace_root.to_path_buf()];
    if !manifest_dir.starts_with(workspace_root) && !roots.iter().any(|r| r == manifest_dir) {
        roots.push(manifest_dir.to_path_buf());
    }
    for dep in dep_files {
        if dep.file_name().and_then(|n| n.to_str()) != Some("Cargo.toml") {
            continue;
        }
        let Some(parent) = dep.parent() else {
            continue;
        };
        if !roots.iter().any(|existing| parent.starts_with(existing)) {
            roots.push(parent.to_path_buf());
        }
    }
    roots
}

/// Iteratively scan `roots` for Rust sources, crate assets, and Cargo manifests, skipping build/VCS dirs.
#[cfg(test)]
pub fn snapshot_files(roots: &[PathBuf], ignore_dirs: &[PathBuf]) -> Snapshot {
    let state = WatchState::new(
        roots.first().cloned().unwrap_or_default(),
        roots,
        ignore_dirs,
    );
    state.snapshot()
}

fn scan_dir_iterative(
    root: &Path,
    canon_root: &Path,
    canon_ignores: &[PathBuf],
    snapshot: &mut Snapshot,
) {
    if is_ignored_dir(root, canon_root, canon_ignores) {
        return;
    }
    let mut stack = vec![(root.to_path_buf(), canon_root.to_path_buf())];
    while let Some((dir, canon_dir)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name();
            let path = dir.join(&name);
            if file_type.is_dir() {
                let canon_child = canon_dir.join(&name);
                if !is_ignored_dir(&path, &canon_child, canon_ignores) {
                    stack.push((path, canon_child));
                }
            } else if file_type.is_file() && is_watched_file(&path) {
                if let Ok(meta) = entry.metadata() {
                    let stamp = watched_file_stamp(&path, &meta);
                    snapshot.insert(path, stamp);
                }
            }
        }
    }
}

fn is_ignored_dir(dir: &Path, canon_dir: &Path, canon_ignores: &[PathBuf]) -> bool {
    if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
        if SKIP_DIRS.contains(&name) {
            return true;
        }
    }
    canon_ignores.iter().any(|ignored| ignored == canon_dir)
}

const WATCHED_ASSET_EXTS: &[&str] = &[
    "js", "mjs", "cjs", "css", "html", "htm", "svg", "json", "txt", "toml", "sql", "wgsl", "glsl",
    "xml", "yml", "yaml", "csv",
];

fn is_watched_file(path: &Path) -> bool {
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if file_name == "Cargo.toml" || file_name == "Cargo.lock" {
        return true;
    }
    if file_name == "mires-env.d.ts"
        || file_name.ends_with(".d.ts")
        || file_name.ends_with(".d.mts")
    {
        return false;
    }
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    if ext == "rs" {
        return true;
    }
    let in_asset_tree = path.components().any(|comp| {
        matches!(
            comp.as_os_str().to_str(),
            Some("src" | "assets" | "static" | "templates")
        )
    });
    in_asset_tree && WATCHED_ASSET_EXTS.contains(&ext)
}

/// Return sorted paths that were added, modified, or removed between two snapshots.
pub fn diff_snapshots(before: &Snapshot, after: &Snapshot) -> Vec<PathBuf> {
    let mut changed = Vec::new();
    for (path, stamp) in after {
        if before.get(path) != Some(stamp) {
            changed.push(path.clone());
        }
    }
    for path in before.keys() {
        if !after.contains_key(path) {
            changed.push(path.clone());
        }
    }
    changed.sort();
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::UNIX_EPOCH;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "cargo-mires-watch-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn snapshot_tracks_rs_and_cargo_toml_and_skips_ignored_dirs() {
        let root = unique_temp_dir("scan");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("target")).unwrap();
        fs::create_dir_all(root.join("node_modules")).unwrap();
        fs::create_dir_all(root.join("dist")).unwrap();

        let cargo_toml = root.join("Cargo.toml");
        let cargo_lock = root.join("Cargo.lock");
        let lib_rs = root.join("src").join("lib.rs");
        let helper_js = root.join("src").join("helper.js");
        let shim_dts = root.join("src").join("mires-env.d.ts");
        let readme = root.join("README.md");
        let target_rs = root.join("target").join("generated.rs");
        let dist_rs = root.join("dist").join("out.rs");

        fs::write(&cargo_toml, "[package]\nname = \"demo\"\n").unwrap();
        fs::write(&cargo_lock, "# lockfile\n").unwrap();
        fs::write(&lib_rs, "pub fn hi() {}\n").unwrap();
        fs::write(&helper_js, "export const x = 1;\n").unwrap();
        fs::write(&shim_dts, "// generated\n").unwrap();
        fs::write(&readme, "# ignore me\n").unwrap();
        fs::write(&target_rs, "fn skip() {}\n").unwrap();
        fs::write(&dist_rs, "fn skip_dist() {}\n").unwrap();

        let snap = snapshot_files(std::slice::from_ref(&root), &[root.join("dist")]);
        assert!(snap.contains_key(&cargo_toml));
        assert!(snap.contains_key(&cargo_lock));
        assert!(snap.contains_key(&lib_rs));
        assert!(snap.contains_key(&helper_js));
        assert!(!snap.contains_key(&shim_dts));
        assert!(!snap.contains_key(&readme));
        assert!(!snap.contains_key(&target_rs));
        assert!(!snap.contains_key(&dist_rs));

        // Modify a tracked file and add a new one
        let extra_rs = root.join("src").join("extra.rs");
        fs::write(&lib_rs, "pub fn hi() -> i32 { 42 }\n").unwrap();
        fs::write(&extra_rs, "pub fn extra() {}\n").unwrap();

        let snap2 = snapshot_files(std::slice::from_ref(&root), &[root.join("dist")]);
        let changed = diff_snapshots(&snap, &snap2);
        assert!(changed.contains(&lib_rs));
        assert!(changed.contains(&extra_rs));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn watched_roots_includes_external_path_dependencies() {
        let ws = PathBuf::from("proj").join("ws");
        let member = ws.join("crates").join("app");
        let external = PathBuf::from("proj").join("shared").join("Cargo.toml");
        let internal = ws.join("crates").join("core").join("Cargo.toml");
        let roots = watched_roots(&ws, &member, &[external, internal]);
        assert_eq!(roots, vec![ws, PathBuf::from("proj").join("shared")]);
    }

    #[test]
    fn adaptive_poll_interval_uses_50ms_active_and_150ms_idle() {
        assert_eq!(
            poll_interval_for_idle(Duration::from_millis(0)),
            Duration::from_millis(50)
        );
        assert_eq!(
            poll_interval_for_idle(Duration::from_secs(4)),
            Duration::from_millis(50)
        );
        assert_eq!(
            poll_interval_for_idle(Duration::from_secs(5)),
            Duration::from_millis(150)
        );
        assert_eq!(
            poll_interval_for_idle(Duration::from_secs(60)),
            Duration::from_millis(150)
        );
    }

    #[test]
    fn retained_toolchain_reuses_unchanged_binaries_and_invalidates_on_edit_or_config_change() {
        use crate::cli::{
            DiscoverChunks, EcmaTarget, MessageFormat, OutputFormat, RuntimeDelivery,
        };
        use crate::metadata::{
            BuildMode, ChunkPlan, PackageContext, PackageInfo, ResolvedBuildConfig, SelectedTarget,
        };
        use crate::sysroot::TargetSpec;

        let root = unique_temp_dir("retained-tc");
        let dylib = root.join("librustc_codegen_mires.dylib");
        let linker = root.join("mires-link");
        fs::write(&dylib, b"dylib-v1").unwrap();
        fs::write(&linker, b"linker-v1").unwrap();

        let mut ctx = PackageContext {
            workspace_root: root.clone(),
            target_directory: root.join("target"),
            package: PackageInfo {
                id: "app 0.1.0".to_owned(),
                name: "app".to_owned(),
                version: "0.1.0".to_owned(),
                description: None,
                license: None,
                repository: None,
                homepage: None,
                keywords: Vec::new(),
                readme: None,
                edition: "2021".to_owned(),
                manifest_path: root.join("Cargo.toml"),
                manifest_dir: root.clone(),
                has_build_script: false,
            },
            target: SelectedTarget::Lib {
                name: "app".to_owned(),
            },
            config: ResolvedBuildConfig {
                mode: BuildMode::Dev {
                    cargo_release: false,
                    dev_esm: false,
                },
                ecma_target: EcmaTarget::Latest,
                format: OutputFormat::Esm,
                runtime: RuntimeDelivery::Inline,
                dts: true,
                source_map: true,
                boundary_checks: true,
                use_client: false,
                npm: None,
                panic: PanicMode::Abort,
                panic_fmt: PanicFmt::Full,
                out_dir: root.join("dist"),
                chunks: ChunkPlan::Enabled {
                    chunks: Vec::new(),
                    discover: DiscoverChunks::Auto,
                    shared_chunk: None,
                },
                cfgs: Vec::new(),
                reexport: Vec::new(),
                message_format: MessageFormat::Human,
            },
            js_dir: None,
            dep_files: Vec::new(),
            workspace_package_dirs: Vec::new(),
        };

        let info = ToolchainInfo {
            channel: "nightly".to_owned(),
            dylib_path: dylib,
            dylib_sha256: mires_config::sha256_bytes(b"dylib-v1"),
            mires_link_path: linker.clone(),
            mires_link_sha256: mires_config::sha256_bytes(b"linker-v1"),
            sysroot_dir: root.join("sysroot"),
            target: TargetSpec::Builtin {
                name: "wasm32-unknown-unknown".to_owned(),
            },
        };

        let retained = RetainedToolchain::capture(&ctx, info).expect("capture retained toolchain");
        assert!(retained.matches(&ctx));

        // Changing panic mode invalidates retained toolchain.
        ctx.config.panic = PanicMode::Unwind;
        assert!(!retained.matches(&ctx));
        ctx.config.panic = PanicMode::Abort;
        assert!(retained.matches(&ctx));

        // Rebuilding mires-link invalidates retained toolchain immediately.
        fs::write(&linker, b"linker-v2-rebuilt").unwrap();
        assert!(!retained.matches(&ctx));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn daemon_socket_path_uses_target_dir_and_bounds_long_paths() {
        let short_target = PathBuf::from("proj").join("target");
        let short_sock = daemon_socket_path(&short_target, 4242);
        assert_eq!(short_sock, short_target.join("mires-daemon-4242.sock"));

        let mut deep = PathBuf::from("a");
        for i in 0..20 {
            deep = deep.join(format!("nested_segment_{i}"));
        }
        let deep_sock = daemon_socket_path(&deep, 4242);
        assert_eq!(deep_sock, daemon_socket_path(&deep, 4242));
        assert!(
            deep_sock.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN,
            "fallback socket path too long ({} bytes): {}",
            deep_sock.as_os_str().len(),
            deep_sock.display()
        );
        assert_eq!(deep_sock.extension().and_then(|e| e.to_str()), Some("sock"));
    }

    #[cfg(unix)]
    #[test]
    fn daemon_guard_probe_and_drop_cleanup_over_unix_socket() {
        use std::io::{Read, Write};
        use std::os::unix::net::UnixListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        use crate::daemon_client::{
            DAEMON_PROTOCOL_VERSION, DAEMON_RESP_PONG_TAG, PING_FRAME, SHUTDOWN_FRAME,
        };

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let sock_name = format!(
            "mires-watch-test-{}-{}.sock",
            std::process::id(),
            nanos % 100_000
        );
        let sock_path = {
            let candidate = env::temp_dir().join(&sock_name);
            if candidate.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
                candidate
            } else {
                PathBuf::from("/tmp").join(sock_name)
            }
        };
        if sock_path.exists() {
            fs::remove_file(&sock_path).expect("remove stale test socket");
        }

        let listener = UnixListener::bind(&sock_path).expect("bind mock daemon socket");
        let saw_shutdown = Arc::new(AtomicBool::new(false));
        let saw_shutdown_bg = Arc::clone(&saw_shutdown);

        let server = thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut frame = [0u8; 6];
                if stream.read_exact(&mut frame).is_err() {
                    continue;
                }
                if frame == PING_FRAME {
                    // Minimal valid Pong response (`version=2`, `WireDaemonResponse::Pong { 0, 0, 0 }`).
                    let pong_payload = [DAEMON_PROTOCOL_VERSION, DAEMON_RESP_PONG_TAG, 0, 0, 0];
                    let len = (pong_payload.len() as u32).to_le_bytes();
                    stream.write_all(&len).expect("write pong len");
                    stream.write_all(&pong_payload).expect("write pong payload");
                    stream.flush().expect("flush pong");
                } else if frame == SHUTDOWN_FRAME {
                    saw_shutdown_bg.store(true, Ordering::SeqCst);
                    let reply = [DAEMON_PROTOCOL_VERSION, 1];
                    let len = (reply.len() as u32).to_le_bytes();
                    if stream.write_all(&len).is_ok()
                        && stream.write_all(&reply).is_ok()
                        && stream.flush().is_err()
                    {
                        // Client may close right after reading shutdown ack.
                    }
                    break;
                }
            }
        });

        assert!(
            probe_daemon_ping(&sock_path),
            "expected Ping probe to succeed"
        );

        let prev_env = env::var_os(ENV_DAEMON_SOCK);
        env::set_var(ENV_DAEMON_SOCK, &sock_path);
        {
            let guard = DaemonGuard {
                mires_link: PathBuf::new(),
                child: None,
                socket_path: sock_path.clone(),
                prev_env: prev_env.clone(),
                env_installed: true,
            };
            assert_eq!(guard.socket_path(), sock_path.as_path());
            assert_eq!(
                env::var_os(ENV_DAEMON_SOCK).as_deref(),
                Some(sock_path.as_os_str())
            );
        }

        server.join().expect("mock daemon thread panicked");
        assert!(
            saw_shutdown.load(Ordering::SeqCst),
            "DaemonGuard::drop should send Shutdown frame"
        );
        assert!(
            !sock_path.exists(),
            "DaemonGuard::drop should remove socket file"
        );
        assert_eq!(
            env::var_os(ENV_DAEMON_SOCK),
            prev_env,
            "DaemonGuard::drop should restore previous MIRES_DAEMON_SOCK"
        );
    }

    #[test]
    fn metadata_reload_error_is_always_reported_without_verbose_and_preserves_roots() {
        use crate::cli::{
            DiscoverChunks, EcmaTarget, MessageFormat, OutputFormat, RuntimeDelivery,
        };
        use crate::error::MiresError;
        use crate::metadata::{
            BuildMode, ChunkPlan, PackageContext, PackageInfo, ResolvedBuildConfig, SelectedTarget,
        };

        let guard =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-reload-err")
                .unwrap();
        let root = guard.path().to_path_buf();
        fs::create_dir_all(root.join("src")).unwrap();
        let lib_rs = root.join("src").join("lib.rs");
        fs::write(&lib_rs, "pub fn hi() {}\n").unwrap();

        let mut ctx = PackageContext {
            workspace_root: root.clone(),
            target_directory: root.join("target"),
            package: PackageInfo {
                id: "app 0.1.0".to_owned(),
                name: "app".to_owned(),
                version: "0.1.0".to_owned(),
                description: None,
                license: None,
                repository: None,
                homepage: None,
                keywords: Vec::new(),
                readme: None,
                edition: "2021".to_owned(),
                manifest_path: root.join("Cargo.toml"),
                manifest_dir: root.clone(),
                has_build_script: false,
            },
            target: SelectedTarget::Lib {
                name: "app".to_owned(),
            },
            config: ResolvedBuildConfig {
                mode: BuildMode::Dev {
                    cargo_release: false,
                    dev_esm: false,
                },
                ecma_target: EcmaTarget::Latest,
                format: OutputFormat::Esm,
                runtime: RuntimeDelivery::Inline,
                dts: true,
                source_map: true,
                boundary_checks: true,
                use_client: false,
                npm: None,
                panic: PanicMode::Abort,
                panic_fmt: PanicFmt::Full,
                out_dir: root.join("dist"),
                chunks: ChunkPlan::Enabled {
                    chunks: Vec::new(),
                    discover: DiscoverChunks::Auto,
                    shared_chunk: None,
                },
                cfgs: Vec::new(),
                reexport: Vec::new(),
                message_format: MessageFormat::Human,
            },
            js_dir: None,
            dep_files: Vec::new(),
            workspace_package_dirs: Vec::new(),
        };
        let mut watch_state = WatchState::from_context(&ctx);
        let current_snapshot = watch_state.snapshot();
        let mut err_buf = Vec::new();

        let outcome = apply_metadata_reload(
            Err(MiresError::Config(
                "failed to parse broken Cargo.toml".to_owned(),
            )),
            &mut ctx,
            &mut watch_state,
            None,
            current_snapshot.clone(),
            &mut err_buf,
        );

        let err_text = String::from_utf8(err_buf).expect("UTF-8 watch diagnostic");
        assert!(
            err_text.contains("metadata reload error")
                && err_text.contains("failed to parse broken Cargo.toml"),
            "expected reload error to be reported unconditionally, got: {err_text:?}"
        );
        assert!(!outcome.metadata_valid);
        assert_eq!(outcome.next_snapshot, current_snapshot);
        assert_eq!(ctx.package.name, "app");
    }

    #[test]
    fn watch_skips_build_while_metadata_invalid_retries_on_next_edit_and_resumes_on_recovery() {
        use crate::cli::{
            DiscoverChunks, EcmaTarget, MessageFormat, OutputFormat, RuntimeDelivery,
        };
        use crate::error::MiresError;
        use crate::metadata::{
            BuildMode, ChunkPlan, PackageContext, PackageInfo, ResolvedBuildConfig, SelectedTarget,
        };

        let guard =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-watch-invalid")
                .unwrap();
        let root = guard.path().to_path_buf();
        fs::create_dir_all(root.join("src")).unwrap();
        let cargo_toml = root.join("Cargo.toml");
        let lib_rs = root.join("src").join("lib.rs");
        fs::write(&cargo_toml, "[package]\nname = \"app\"\n").unwrap();
        fs::write(&lib_rs, "pub fn hi() -> i32 { 1 }\n").unwrap();

        let make_ctx = |version: &str| PackageContext {
            workspace_root: root.clone(),
            target_directory: root.join("target"),
            package: PackageInfo {
                id: format!("app {version}"),
                name: "app".to_owned(),
                version: version.to_owned(),
                description: None,
                license: None,
                repository: None,
                homepage: None,
                keywords: Vec::new(),
                readme: None,
                edition: "2021".to_owned(),
                manifest_path: cargo_toml.clone(),
                manifest_dir: root.clone(),
                has_build_script: false,
            },
            target: SelectedTarget::Lib {
                name: "app".to_owned(),
            },
            config: ResolvedBuildConfig {
                mode: BuildMode::Dev {
                    cargo_release: false,
                    dev_esm: false,
                },
                ecma_target: EcmaTarget::Latest,
                format: OutputFormat::Esm,
                runtime: RuntimeDelivery::Inline,
                dts: true,
                source_map: true,
                boundary_checks: true,
                use_client: false,
                npm: None,
                panic: PanicMode::Abort,
                panic_fmt: PanicFmt::Full,
                out_dir: root.join("dist"),
                chunks: ChunkPlan::Enabled {
                    chunks: Vec::new(),
                    discover: DiscoverChunks::Auto,
                    shared_chunk: None,
                },
                cfgs: Vec::new(),
                reexport: Vec::new(),
                message_format: MessageFormat::Human,
            },
            js_dir: None,
            dep_files: Vec::new(),
            workspace_package_dirs: Vec::new(),
        };

        let mut session = WatchSession::new(make_ctx("0.1.0"), None);
        assert!(session.metadata_valid);

        // 1. Corrupt Cargo.toml with the exact same 23-byte length and preserved mtime (matching
        //    Windows NTFS coarse timestamp ticks and tools that preserve mtime) -> content hash
        //    must detect the edit, reload metadata, skip building (`None`), and stay invalid.
        let orig_mtime = fs::metadata(&cargo_toml).unwrap().modified().unwrap();
        let corrupt = "[package\nbroken = true\n";
        assert_eq!(corrupt.len(), "[package]\nname = \"app\"\n".len());
        fs::write(&cargo_toml, corrupt).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(&cargo_toml)
            .unwrap()
            .set_modified(orig_mtime)
            .unwrap();
        let snap1 = session.watch_state.snapshot();
        let mut err_buf = Vec::new();
        let mut reload_calls = 0usize;
        let res1 = session.handle_change(
            snap1,
            || {
                reload_calls += 1;
                Err(MiresError::Config("invalid Cargo.toml".to_owned()))
            },
            &mut err_buf,
        );
        assert_eq!(reload_calls, 1);
        assert!(
            res1.is_none(),
            "must skip build after metadata reload error"
        );
        assert!(!session.metadata_valid);

        // 2. Subsequent `.rs` edit while metadata is still invalid MUST retry metadata reload and
        //    still refuse to build until metadata validates!
        fs::write(&lib_rs, "pub fn hi() -> i32 { 222 }\n").unwrap();
        let snap2 = session.watch_state.snapshot();
        let res2 = session.handle_change(
            snap2,
            || {
                reload_calls += 1;
                Err(MiresError::Config("still invalid".to_owned()))
            },
            &mut err_buf,
        );
        assert_eq!(reload_calls, 2);
        assert!(
            res2.is_none(),
            "must keep skipping build on source edits while metadata is invalid"
        );
        assert!(!session.metadata_valid);

        // 3. Fix Cargo.toml -> metadata validates -> resumes building with updated context!
        fs::write(
            &cargo_toml,
            "[package]\nname = \"app\"\nversion = \"0.2.0\"\n",
        )
        .unwrap();
        let snap3 = session.watch_state.snapshot();
        let res3 = session.handle_change(
            snap3,
            || {
                reload_calls += 1;
                Ok(make_ctx("0.2.0"))
            },
            &mut err_buf,
        );
        assert_eq!(reload_calls, 3);
        assert!(
            res3.is_some(),
            "must resume building once metadata validates"
        );
        assert!(session.metadata_valid);
        assert_eq!(session.ctx.package.version, "0.2.0");
    }

    #[test]
    fn watch_mires_std_src_edit_clears_retained_toolchain_and_triggers_rebuild() {
        use crate::cli::{
            DiscoverChunks, EcmaTarget, MessageFormat, OutputFormat, RuntimeDelivery,
        };
        use crate::metadata::{
            BuildMode, ChunkPlan, PackageContext, PackageInfo, ResolvedBuildConfig, SelectedTarget,
        };
        use crate::sysroot::TargetSpec;

        let guard =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-watch-std")
                .unwrap();
        let root = guard.path();
        let app_root = root.join("app");
        let mires_root = root.join("mires-checkout");
        let std_src = mires_root.join("mires-std").join("src");
        fs::create_dir_all(app_root.join("src")).unwrap();
        fs::create_dir_all(&std_src).unwrap();
        fs::write(app_root.join("Cargo.toml"), "[package]\nname = \"app\"\n").unwrap();
        fs::write(app_root.join("src").join("lib.rs"), "pub fn hi() {}\n").unwrap();
        let std_lib = std_src.join("lib.rs");
        fs::write(&std_lib, "pub fn std_v1() {}\n").unwrap();

        let dylib = root.join("librustc_codegen_mires.dylib");
        let linker = root.join("mires-link");
        fs::write(&dylib, b"dylib").unwrap();
        fs::write(&linker, b"linker").unwrap();

        let ctx = PackageContext {
            workspace_root: app_root.clone(),
            target_directory: app_root.join("target"),
            package: PackageInfo {
                id: "app 0.1.0".to_owned(),
                name: "app".to_owned(),
                version: "0.1.0".to_owned(),
                description: None,
                license: None,
                repository: None,
                homepage: None,
                keywords: Vec::new(),
                readme: None,
                edition: "2021".to_owned(),
                manifest_path: app_root.join("Cargo.toml"),
                manifest_dir: app_root,
                has_build_script: false,
            },
            target: SelectedTarget::Lib {
                name: "app".to_owned(),
            },
            config: ResolvedBuildConfig {
                mode: BuildMode::Dev {
                    cargo_release: false,
                    dev_esm: false,
                },
                ecma_target: EcmaTarget::Latest,
                format: OutputFormat::Esm,
                runtime: RuntimeDelivery::Inline,
                dts: true,
                source_map: true,
                boundary_checks: true,
                use_client: false,
                npm: None,
                panic: PanicMode::Abort,
                panic_fmt: PanicFmt::Full,
                out_dir: root.join("dist"),
                chunks: ChunkPlan::Enabled {
                    chunks: Vec::new(),
                    discover: DiscoverChunks::Auto,
                    shared_chunk: None,
                },
                cfgs: Vec::new(),
                reexport: Vec::new(),
                message_format: MessageFormat::Human,
            },
            js_dir: None,
            dep_files: Vec::new(),
            workspace_package_dirs: Vec::new(),
        };

        let resolved_std = resolve_mires_std_src_dir(Some(&mires_root));
        assert_eq!(resolved_std, Some(canonicalize_clean(&std_src)));

        let mut session = WatchSession::new(ctx.clone(), resolved_std);
        let tc = ToolchainInfo {
            channel: "nightly".to_owned(),
            dylib_path: dylib,
            dylib_sha256: mires_config::sha256_bytes(b"dylib"),
            mires_link_path: linker,
            mires_link_sha256: mires_config::sha256_bytes(b"linker"),
            sysroot_dir: root.join("sysroot"),
            target: TargetSpec::Builtin {
                name: "wasm32-unknown-unknown".to_owned(),
            },
        };
        session.retained_toolchain = RetainedToolchain::capture(&ctx, tc);
        assert!(session.retained_toolchain.is_some());

        // Editing `<mires_root>/mires-std/src/lib.rs` must be detected, clear `retained_toolchain`,
        // avoid triggering a redundant app metadata reload, and return `Some(changed)` for rebuild!
        fs::write(&std_lib, "pub fn std_v2_changed() {}\n").unwrap();
        let current = session.watch_state.snapshot();
        assert_ne!(current, session.last_snapshot);
        let mut err_buf = Vec::new();
        let mut reload_calls = 0usize;
        let changed = session.handle_change(
            current,
            || {
                reload_calls += 1;
                Ok(ctx.clone())
            },
            &mut err_buf,
        );
        assert_eq!(reload_calls, 0);
        assert!(changed.is_some());
        assert!(
            session.retained_toolchain.is_none(),
            "editing mires-std/src must clear retained_toolchain so sysroot is rebuilt"
        );
    }
}
