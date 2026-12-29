//! Shared Unix-socket client and auto-managed persistent lifecycle for `mires-link --daemon`.

use std::env;
#[cfg(unix)]
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::{Command, Stdio};
#[cfg(unix)]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(unix)]
use std::sync::OnceLock;
#[cfg(unix)]
use std::thread;
#[cfg(unix)]
use std::time::{Duration, Instant};

use mires_config::Sha256Hex;

/// Environment variable consumed by `mires-link` clients to forward links to a running daemon.
pub const ENV_DAEMON_SOCK: &str = "MIRES_DAEMON_SOCK";

/// Environment variable disabling automatic daemon startup in `cargo mires build` / `watch`.
pub const ENV_DAEMON_DISABLE: &str = "MIRES_DAEMON_DISABLE";

/// Safe upper bound below macOS's 104-byte `sockaddr_un.sun_path` limit.
pub(crate) const MAX_UNIX_SOCK_PATH_LEN: usize = 96;

/// Framed `DaemonRequest::Ping` (`len=2`, protocol v2, `WireDaemonRequest::Ping`).
#[cfg(unix)]
pub(crate) const PING_FRAME: [u8; 6] = [0x02, 0x00, 0x00, 0x00, 0x02, 0x00];

/// Framed `DaemonRequest::Shutdown` (`len=2`, protocol v2, `WireDaemonRequest::Shutdown`).
#[cfg(unix)]
pub(crate) const SHUTDOWN_FRAME: [u8; 6] = [0x02, 0x00, 0x00, 0x00, 0x02, 0x01];

#[cfg(unix)]
pub(crate) const DAEMON_PROTOCOL_VERSION: u8 = 2;
#[cfg(unix)]
pub(crate) const DAEMON_RESP_PONG_TAG: u8 = 0;

#[cfg(unix)]
const DAEMON_CONTROL_TIMEOUT: Duration = Duration::from_millis(250);
#[cfg(unix)]
const DAEMON_SIBLING_PROBE_TIMEOUT: Duration = Duration::from_millis(50);
/// Maximum number of idle sibling auto-daemons kept alive in the per-user socket directory when
/// spawning a new daemon for a different target directory (so alternating between two projects
/// stays warm while multi-crate CI suites never accumulate dozens of idle daemons in RAM).
#[cfg(unix)]
const MAX_IDLE_SIBLING_AUTO_DAEMONS: usize = 1;
#[cfg(unix)]
const AUTO_DAEMON_IDLE_TIMEOUT_SECS: u64 = 180;
#[cfg(unix)]
const AUTO_DAEMON_READY_TIMEOUT: Duration = Duration::from_secs(2);
#[cfg(unix)]
const AUTO_DAEMON_POLL_STEP: Duration = Duration::from_millis(5);

/// Returns `true` when `MIRES_DAEMON_DISABLE` is set to a truthy value.
pub(crate) fn is_daemon_disabled() -> bool {
    is_daemon_disabled_value(env::var(ENV_DAEMON_DISABLE).ok().as_deref())
}

fn is_daemon_disabled_value(raw: Option<&str>) -> bool {
    raw.is_some_and(|val| {
        let trimmed = val.trim();
        if trimmed.is_empty() {
            return false;
        }
        mires_config::parse_env_bool(trimmed).unwrap_or(true)
    })
}

/// Determine the current effective Unix UID safely without `unsafe` by creating a private
/// `0600` probe file with `O_CREAT | O_EXCL` and reading `fstat` (`file.metadata().uid()`).
#[cfg(unix)]
fn current_unix_uid() -> Option<u32> {
    static CACHED_UID: OnceLock<u32> = OnceLock::new();
    if let Some(&uid) = CACHED_UID.get() {
        return Some(uid);
    }
    let uid = discover_current_unix_uid()?;
    if CACHED_UID.set(uid).is_err() {
        // Another thread initialized `CACHED_UID` concurrently with the same process UID.
    }
    Some(uid)
}

#[cfg(unix)]
fn discover_current_unix_uid() -> Option<u32> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    static PROBE_SEQ: AtomicU64 = AtomicU64::new(0);
    let mut dirs = Vec::with_capacity(3);
    if let Some(xdg) = env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(xdg));
    }
    dirs.push(env::temp_dir());
    let tmp = PathBuf::from("/tmp");
    if !dirs.contains(&tmp) {
        dirs.push(tmp);
    }

    for dir in dirs {
        if !dir.is_dir() {
            continue;
        }
        let seq = PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
        let probe_path = dir.join(format!(".mires-uid-probe-{}-{seq}", std::process::id()));
        let Ok(file) = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&probe_path)
        else {
            continue;
        };
        let _guard = crate::util::TempFileGuard::new(probe_path);
        if let Ok(meta) = file.metadata() {
            return Some(meta.uid());
        }
    }
    None
}

/// Create (with mode `0700`) and verify a private per-user directory for auto-managed daemon
/// sockets, failing closed (`false`) if the path is a symlink, not a real directory, owned by
/// another UID, or accessible to group/other (`(mode & 0o077) != 0`).
#[cfg(unix)]
fn ensure_private_socket_dir(dir: &Path, expected_uid: u32) -> bool {
    use std::io::ErrorKind;
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};

    match fs::DirBuilder::new().mode(0o700).create(dir) {
        Ok(()) => {}
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
        Err(_) => return false,
    }
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return false;
    };
    !meta.file_type().is_symlink()
        && meta.file_type().is_dir()
        && meta.uid() == expected_uid
        && (meta.permissions().mode() & 0o077) == 0
}

#[cfg(unix)]
fn persistent_daemon_socket_path_with(
    target_dir: &Path,
    mires_link_sha256: &Sha256Hex,
    xdg_runtime_dir: Option<&Path>,
    temp_dir: &Path,
    uid: u32,
) -> PathBuf {
    let canon_target = crate::cargo_config::canonicalize_cargo_config_path(target_dir);
    let hash =
        crate::util::fingerprint(&[&canon_target.to_string_lossy(), mires_link_sha256.as_str()]);
    let file_name = format!("mires-d-{hash}.sock");
    if let Some(xdg) = xdg_runtime_dir.filter(|p| !p.as_os_str().is_empty()) {
        let xdg_candidate = xdg.join("mires").join(&file_name);
        if xdg_candidate.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
            return xdg_candidate;
        }
    }
    let user_dir = format!("mires-{uid}");
    let temp_candidate = temp_dir.join(&user_dir).join(&file_name);
    if temp_candidate.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
        temp_candidate
    } else {
        PathBuf::from("/tmp").join(user_dir).join(file_name)
    }
}

/// Derive a deterministic short Unix socket path inside a private `0700` per-user directory
/// keyed by a fixed-key SHA-256 hash of `(canonical_target_dir, mires_link_sha256)`.
///
/// Rebuilding `mires-link` changes `mires_link_sha256`, automatically switching builds to a
/// fresh daemon socket. Returns `None` if the current UID cannot be verified safely.
#[cfg(unix)]
#[must_use]
pub(crate) fn persistent_daemon_socket_path(
    target_dir: &Path,
    mires_link_sha256: &Sha256Hex,
) -> Option<PathBuf> {
    let uid = current_unix_uid()?;
    let xdg = env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_dir());
    Some(persistent_daemon_socket_path_with(
        target_dir,
        mires_link_sha256,
        xdg.as_deref(),
        &env::temp_dir(),
        uid,
    ))
}

/// Ensure a detached, idle-timed persistent `mires-link --daemon` is listening for
/// `(target_dir, mires_link_sha256)` on Unix.
///
/// Returns `Some(socket_path)` when a daemon is confirmed alive via `Ping`, or `None` when
/// disabled, already configured via `MIRES_DAEMON_SOCK`, on non-Unix platforms, or if private
/// directory validation / startup fails (never fails the build).
#[cfg(unix)]
pub(crate) fn ensure_persistent_daemon(
    target_dir: &Path,
    mires_link_bin: &Path,
    mires_link_sha256: &Sha256Hex,
    verbose: bool,
) -> Option<PathBuf> {
    if is_daemon_disabled() {
        return None;
    }
    if env::var_os(ENV_DAEMON_SOCK).is_some_and(|v| !v.is_empty()) {
        return None;
    }
    let uid = current_unix_uid()?;
    let sock_path = persistent_daemon_socket_path(target_dir, mires_link_sha256)?;
    ensure_persistent_daemon_at(
        &sock_path,
        mires_link_bin,
        AUTO_DAEMON_READY_TIMEOUT,
        uid,
        verbose,
    )
}

#[cfg(not(unix))]
pub(crate) fn ensure_persistent_daemon(
    _target_dir: &Path,
    _mires_link_bin: &Path,
    _mires_link_sha256: &Sha256Hex,
    _verbose: bool,
) -> Option<PathBuf> {
    None
}

#[cfg(unix)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DaemonProbe {
    /// Daemon responded to `Ping` with a valid `Pong`.
    Alive,
    /// Socket accepted our connection (or timed out while queued), meaning a live daemon is
    /// currently busy handling another link request and MUST NOT be unlinked.
    Busy,
    /// Socket refused connections (`ECONNREFUSED`), indicating an orphaned/stale listener.
    DeadRefused,
    /// Socket is absent or closed unexpectedly before responding.
    Dead,
}

#[cfg(unix)]
fn ensure_persistent_daemon_at(
    sock_path: &Path,
    mires_link_bin: &Path,
    ready_timeout: Duration,
    expected_uid: u32,
    verbose: bool,
) -> Option<PathBuf> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    use std::os::unix::process::CommandExt;

    let parent = sock_path.parent().filter(|p| !p.as_os_str().is_empty())?;
    if !ensure_private_socket_dir(parent, expected_uid) {
        if verbose {
            eprintln!(
                "cargo-mires: refusing insecure daemon socket directory `{}`; falling back to local linking",
                parent.display()
            );
        }
        return None;
    }

    match probe_daemon_status(sock_path) {
        DaemonProbe::Alive | DaemonProbe::Busy => return Some(sock_path.to_path_buf()),
        DaemonProbe::DeadRefused => {
            // Re-verify `ConnectionRefused` and exact `(dev, ino)` before unlinking so we can
            // never unlink a live daemon socket concurrently bound by another build.
            if let Ok(meta) = fs::symlink_metadata(sock_path) {
                let removable_kind = !meta.file_type().is_symlink()
                    && (meta.file_type().is_socket() || meta.is_file());
                if removable_kind {
                    let orig_dev = meta.dev();
                    let orig_ino = meta.ino();
                    match probe_daemon_status(sock_path) {
                        DaemonProbe::Alive | DaemonProbe::Busy => {
                            return Some(sock_path.to_path_buf());
                        }
                        DaemonProbe::DeadRefused => {
                            let same_entry = fs::symlink_metadata(sock_path).is_ok_and(|m| {
                                !m.file_type().is_symlink()
                                    && (m.file_type().is_socket() || m.is_file())
                                    && m.dev() == orig_dev
                                    && m.ino() == orig_ino
                            });
                            if same_entry {
                                if let Err(err) = fs::remove_file(sock_path) {
                                    if err.kind() != std::io::ErrorKind::NotFound {
                                        if verbose {
                                            eprintln!(
                                                "cargo-mires: failed to remove stale daemon socket `{}`: {err}",
                                                sock_path.display()
                                            );
                                        }
                                        return None;
                                    }
                                }
                            }
                        }
                        DaemonProbe::Dead => {}
                    }
                }
            }
        }
        // `Dead` includes `NotFound`, transient disconnects while another build is binding a Unix
        // socket, and non-socket regular files left at `sock_path` (`ENOTSOCK`/`EPROTOTYPE`).
        // Never unlink a Unix socket on `Dead` (the spawned daemon's `BoundDaemonServer::bind`
        // performs `(dev, ino)`-verified stale socket recovery), but DO unlink a stale regular
        // file after verifying its `(dev, ino)` so a stray file cannot block daemon startup.
        DaemonProbe::Dead => {
            if let Ok(meta) = fs::symlink_metadata(sock_path) {
                if !meta.file_type().is_symlink() && meta.is_file() {
                    let orig_dev = meta.dev();
                    let orig_ino = meta.ino();
                    let same_regular_file = fs::symlink_metadata(sock_path).is_ok_and(|m| {
                        !m.file_type().is_symlink()
                            && m.is_file()
                            && m.dev() == orig_dev
                            && m.ino() == orig_ino
                    });
                    if same_regular_file {
                        if let Err(err) = fs::remove_file(sock_path) {
                            if err.kind() != std::io::ErrorKind::NotFound {
                                if verbose {
                                    eprintln!(
                                        "cargo-mires: failed to remove stale regular file at daemon socket path `{}`: {err}",
                                        sock_path.display()
                                    );
                                }
                                return None;
                            }
                        }
                    }
                }
            }
        }
    }

    prune_idle_sibling_daemons(parent, sock_path, MAX_IDLE_SIBLING_AUTO_DAEMONS);

    let mut cmd = Command::new(mires_link_bin);
    cmd.arg("--daemon")
        .arg("--socket")
        .arg(sock_path)
        .arg("--idle-timeout")
        .arg(AUTO_DAEMON_IDLE_TIMEOUT_SECS.to_string())
        .env_remove(ENV_DAEMON_SOCK)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0);

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => {
            if verbose {
                eprintln!(
                    "cargo-mires: failed to spawn persistent linker daemon `{}`: {err}",
                    mires_link_bin.display()
                );
            }
            return None;
        }
    };

    let deadline = Instant::now() + ready_timeout;
    loop {
        if matches!(
            probe_daemon_status(sock_path),
            DaemonProbe::Alive | DaemonProbe::Busy
        ) {
            return Some(sock_path.to_path_buf());
        }
        if matches!(child.try_wait(), Ok(Some(_))) {
            // Child exited early (e.g. older `mires-link` rejecting `--idle-timeout`, or a
            // concurrent build won the socket bind race). Check Ping once more before giving up.
            return matches!(
                probe_daemon_status(sock_path),
                DaemonProbe::Alive | DaemonProbe::Busy
            )
            .then(|| sock_path.to_path_buf());
        }
        if Instant::now() >= deadline {
            break;
        }
        thread::sleep(AUTO_DAEMON_POLL_STEP);
    }

    matches!(
        probe_daemon_status(sock_path),
        DaemonProbe::Alive | DaemonProbe::Busy
    )
    .then(|| sock_path.to_path_buf())
}

/// Reap stale socket files and gracefully shut down excess idle sibling auto-daemons in `parent`
/// when spawning a new daemon for `current_sock`. Busy daemons serving concurrent links are never
/// interrupted, and up to `max_other_idle` newest idle siblings stay warm.
#[cfg(unix)]
fn prune_idle_sibling_daemons(parent: &Path, current_sock: &Path, max_other_idle: usize) {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    let current_name = current_sock.file_name();
    let Ok(entries) = fs::read_dir(parent) else {
        return;
    };
    let mut siblings: Vec<(std::time::SystemTime, PathBuf, u64, u64, bool)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if current_name.is_some() && path.file_name() == current_name {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("mires-d-") || !name.ends_with(".sock") {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let is_sock = meta.file_type().is_socket();
        let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        siblings.push((mtime, path, meta.dev(), meta.ino(), is_sock));
    }
    // Sort newest first, with deterministic path tie-breaker.
    siblings.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let mut kept_idle = 0usize;
    for (_, sibling, orig_dev, orig_ino, is_sock) in siblings {
        if !is_sock {
            // Never unlink arbitrary non-socket files.
            continue;
        }
        match probe_daemon_status_with_timeout(&sibling, DAEMON_SIBLING_PROBE_TIMEOUT) {
            DaemonProbe::DeadRefused => {
                // Re-verify `ConnectionRefused` and then `(dev, ino)` immediately before unlinking
                // so a concurrent build replacing a stale socket with a brand-new live listener
                // cannot be unlinked.
                if probe_daemon_status_with_timeout(&sibling, DAEMON_SIBLING_PROBE_TIMEOUT)
                    == DaemonProbe::DeadRefused
                    && fs::symlink_metadata(&sibling).is_ok_and(|m| {
                        m.file_type().is_socket() && m.dev() == orig_dev && m.ino() == orig_ino
                    })
                    && fs::remove_file(&sibling).is_err()
                {
                    // Best-effort cleanup of stale socket file.
                }
            }
            DaemonProbe::Dead => {
                // Transient disconnect or race — do not unlink another worker's socket.
            }
            DaemonProbe::Busy => {
                // Actively serving a concurrent link — never interrupt.
            }
            DaemonProbe::Alive => {
                if kept_idle < max_other_idle {
                    kept_idle += 1;
                } else {
                    let _shut_down = send_daemon_shutdown(&sibling);
                }
            }
        }
    }
}

#[cfg(unix)]
fn probe_daemon_status(socket_path: &Path) -> DaemonProbe {
    probe_daemon_status_with_timeout(socket_path, DAEMON_CONTROL_TIMEOUT)
}

#[cfg(unix)]
fn probe_daemon_status_with_timeout(socket_path: &Path, timeout: Duration) -> DaemonProbe {
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::net::UnixStream;

    let mut stream = match UnixStream::connect(socket_path) {
        Ok(stream) => stream,
        Err(err) => {
            return match err.kind() {
                ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted => {
                    DaemonProbe::Busy
                }
                ErrorKind::ConnectionRefused => DaemonProbe::DeadRefused,
                _ => DaemonProbe::Dead,
            };
        }
    };
    if stream.set_read_timeout(Some(timeout)).is_err()
        || stream.set_write_timeout(Some(timeout)).is_err()
    {
        return DaemonProbe::Busy;
    }
    if let Err(err) = stream.write_all(&PING_FRAME).and_then(|()| stream.flush()) {
        return if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) {
            DaemonProbe::Busy
        } else {
            DaemonProbe::Dead
        };
    }
    let mut len_buf = [0u8; 4];
    if let Err(err) = stream.read_exact(&mut len_buf) {
        return if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) {
            DaemonProbe::Busy
        } else {
            DaemonProbe::Dead
        };
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if !(3..=4096).contains(&len) {
        return DaemonProbe::Dead;
    }
    let mut payload = vec![0u8; len];
    if let Err(err) = stream.read_exact(&mut payload) {
        return if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) {
            DaemonProbe::Busy
        } else {
            DaemonProbe::Dead
        };
    }
    if payload[0] == DAEMON_PROTOCOL_VERSION && payload[1] == DAEMON_RESP_PONG_TAG {
        DaemonProbe::Alive
    } else {
        DaemonProbe::Dead
    }
}

/// Send a framed `Ping` to a `mires-link --daemon` Unix socket and return `true` on valid `Pong`.
#[cfg(unix)]
pub(crate) fn probe_daemon_ping(socket_path: &Path) -> bool {
    probe_daemon_status(socket_path) == DaemonProbe::Alive
}

/// Send a framed `Shutdown` request to a `mires-link --daemon` Unix socket.
#[cfg(unix)]
pub(crate) fn send_daemon_shutdown(socket_path: &Path) -> bool {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;

    let Ok(mut stream) = UnixStream::connect(socket_path) else {
        return false;
    };
    if stream
        .set_read_timeout(Some(DAEMON_CONTROL_TIMEOUT))
        .is_err()
        || stream
            .set_write_timeout(Some(DAEMON_CONTROL_TIMEOUT))
            .is_err()
    {
        return false;
    }
    if stream.write_all(&SHUTDOWN_FRAME).is_err() || stream.flush().is_err() {
        return false;
    }
    let mut len_buf = [0u8; 4];
    if stream.read_exact(&mut len_buf).is_err() {
        // Daemon may close immediately while shutting down.
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daemon_disable_parses_truthy_and_falsy_values() {
        assert!(!is_daemon_disabled_value(None));
        for falsy in ["", "   ", "0", "false", "FALSE", "off", "no", " off "] {
            assert!(!is_daemon_disabled_value(Some(falsy)), "raw={falsy:?}");
        }
        for truthy in ["1", "true", "TRUE", "on", "yes", "custom"] {
            assert!(is_daemon_disabled_value(Some(truthy)), "raw={truthy:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn persistent_socket_path_is_short_deterministic_and_uses_private_user_dir() {
        let sha_a = mires_config::sha256_bytes(b"mires-link-v1");
        let sha_b = mires_config::sha256_bytes(b"mires-link-v2");
        let target_a = PathBuf::from("proj-a").join("target");
        let target_b = PathBuf::from("proj-b").join("target");

        let sock_a1 = persistent_daemon_socket_path(&target_a, &sha_a).expect("socket path");
        let sock_a2 = persistent_daemon_socket_path(&target_a, &sha_a).expect("socket path");
        let sock_b_sha = persistent_daemon_socket_path(&target_a, &sha_b).expect("socket path");
        let sock_b_dir = persistent_daemon_socket_path(&target_b, &sha_a).expect("socket path");

        assert_eq!(sock_a1, sock_a2);
        assert_ne!(sock_a1, sock_b_sha);
        assert_ne!(sock_a1, sock_b_dir);
        assert!(
            sock_a1.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN,
            "socket path too long ({} bytes): {}",
            sock_a1.as_os_str().len(),
            sock_a1.display()
        );
        let file_name = sock_a1.file_name().unwrap().to_str().unwrap();
        assert!(file_name.starts_with("mires-d-"), "{file_name}");
        assert!(file_name.ends_with(".sock"), "{file_name}");
        assert_eq!(file_name.len(), "mires-d-".len() + 16 + ".sock".len());

        // Prefers `$XDG_RUNTIME_DIR/mires` when short enough, else `temp_dir/mires-<uid>`,
        // else `/tmp/mires-<uid>`.
        let xdg_short = Path::new("/run/user/1000");
        let via_xdg = persistent_daemon_socket_path_with(
            &target_a,
            &sha_a,
            Some(xdg_short),
            Path::new("/var/tmp"),
            1000,
        );
        assert_eq!(via_xdg.parent(), Some(xdg_short.join("mires").as_path()));
        assert!(via_xdg.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN);

        let very_long_dir = PathBuf::from(
            "/a/very/long/runtime/directory/exceeding/sun/path/limit/for/unix/sockets",
        );
        let via_temp = persistent_daemon_socket_path_with(
            &target_a,
            &sha_a,
            Some(&very_long_dir),
            Path::new("/var/tmp"),
            1000,
        );
        assert_eq!(
            via_temp.parent(),
            Some(Path::new("/var/tmp").join("mires-1000").as_path())
        );

        let via_tmp_fallback = persistent_daemon_socket_path_with(
            &target_a,
            &sha_a,
            Some(&very_long_dir),
            &very_long_dir,
            1000,
        );
        assert_eq!(
            via_tmp_fallback.parent(),
            Some(Path::new("/tmp").join("mires-1000").as_path())
        );
        assert!(via_tmp_fallback.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN);
    }

    #[cfg(unix)]
    #[test]
    fn private_socket_dir_enforces_0700_owner_and_rejects_symlinks_and_permissive_modes() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let uid = current_unix_uid().expect("discover current unix uid");
        let base =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-priv-dir")
                .unwrap();

        // 1. Newly created directory receives mode `0700` and passes validation.
        let fresh = base.path().join("mires-private");
        assert!(ensure_private_socket_dir(&fresh, uid));
        let mode = fs::symlink_metadata(&fresh).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);

        // 2. Wrong expected UID fails closed!
        assert!(!ensure_private_socket_dir(&fresh, uid.wrapping_add(1)));

        // 3. Permissive mode (`0755` / `0777`) fails closed!
        fs::set_permissions(&fresh, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(!ensure_private_socket_dir(&fresh, uid));
        fs::set_permissions(&fresh, fs::Permissions::from_mode(0o777)).unwrap();
        assert!(!ensure_private_socket_dir(&fresh, uid));
        let sock_in_bad_dir = fresh.join("mires-d-test.sock");
        assert_eq!(
            ensure_persistent_daemon_at(
                &sock_in_bad_dir,
                Path::new("/nonexistent/mires-link"),
                Duration::from_millis(50),
                uid,
                false,
            ),
            None
        );

        // 4. Symlink pointing to a `0700` directory STILL fails closed!
        fs::set_permissions(&fresh, fs::Permissions::from_mode(0o700)).unwrap();
        let link = base.path().join("mires-symlink");
        symlink(&fresh, &link).unwrap();
        assert!(!ensure_private_socket_dir(&link, uid));
    }

    #[cfg(unix)]
    #[test]
    fn ensure_persistent_daemon_reuses_live_socket_and_exits_early_on_spawn_failure() {
        use std::io::{Read, Write};
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        use std::os::unix::net::UnixListener;
        use std::time::{SystemTime, UNIX_EPOCH};

        let uid = current_unix_uid().expect("current unix uid");
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let priv_dir_name = format!("mires-dc-{}-{}", std::process::id(), nanos % 100_000);
        let priv_dir = {
            let candidate = env::temp_dir().join(&priv_dir_name);
            if candidate.join("busy.sock").as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
                candidate
            } else {
                PathBuf::from("/tmp").join(priv_dir_name)
            }
        };
        if priv_dir.exists() {
            fs::remove_dir_all(&priv_dir).unwrap();
        }
        fs::DirBuilder::new().mode(0o700).create(&priv_dir).unwrap();
        let _priv_dir_guard = crate::util::TempDirGuard::new(priv_dir.clone());
        let make_sock = |label: &str| priv_dir.join(format!("{label}.sock"));

        // 1. Live mock daemon is reused immediately via Ping without spawning anything.
        let live_sock = make_sock("live");
        if live_sock.exists() {
            fs::remove_file(&live_sock).unwrap();
        }
        let listener = UnixListener::bind(&live_sock).unwrap();
        let server = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut frame = [0u8; 6];
                if stream.read_exact(&mut frame).is_ok() && frame == PING_FRAME {
                    let pong = [DAEMON_PROTOCOL_VERSION, DAEMON_RESP_PONG_TAG, 0, 0, 0];
                    let len = (pong.len() as u32).to_le_bytes();
                    stream.write_all(&len).expect("write pong len");
                    stream.write_all(&pong).expect("write pong payload");
                    stream.flush().expect("flush pong");
                }
            }
        });

        let nonexistent_bin = Path::new("/nonexistent/mires-link-should-not-spawn");
        let reused = ensure_persistent_daemon_at(
            &live_sock,
            nonexistent_bin,
            Duration::from_millis(150),
            uid,
            false,
        );
        assert_eq!(reused.as_deref(), Some(live_sock.as_path()));
        server.join().unwrap();
        if live_sock.exists() {
            fs::remove_file(&live_sock).unwrap();
        }

        // 2. Fake binary that rejects `--idle-timeout` exits immediately (well under 500ms),
        //    removes any stale socket file, receives exact `--daemon --socket <sock> --idle-timeout 300`
        //    (without `--watch-parent-stdin`), and returns `None` cleanly.
        let tmp = crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-dc-fail")
            .unwrap();
        let args_log = tmp.path().join("spawn-args.txt");
        let failing_bin = tmp.path().join("old-mires-link.sh");
        fs::write(
            &failing_bin,
            format!(
                "#!/bin/sh\nprintf '%s' \"$*\" > '{}'\nexit 2\n",
                args_log.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&failing_bin, fs::Permissions::from_mode(0o755)).unwrap();

        let stale_sock = make_sock("stale");
        fs::write(&stale_sock, b"stale").unwrap();
        let res = ensure_persistent_daemon_at(
            &stale_sock,
            &failing_bin,
            Duration::from_secs(5),
            uid,
            false,
        );
        assert_eq!(res, None);
        assert!(
            !stale_sock.exists(),
            "stale socket file should have been unlinked before spawn"
        );
        let recorded = fs::read_to_string(&args_log).unwrap();
        assert_eq!(
            recorded,
            format!(
                "--daemon --socket {} --idle-timeout {AUTO_DAEMON_IDLE_TIMEOUT_SECS}",
                stale_sock.display()
            )
        );
        assert!(!recorded.contains("--watch-parent-stdin"));

        // 3. Busy daemon (accepts connection, does not respond within `DAEMON_CONTROL_TIMEOUT`)
        //    must be treated as live/busy and MUST NOT unlink the socket or spawn a duplicate.
        let busy_sock = make_sock("busy");
        if busy_sock.exists() {
            fs::remove_file(&busy_sock).unwrap();
        }
        let busy_listener = UnixListener::bind(&busy_sock).unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let busy_server = thread::spawn(move || {
            let _accepted = busy_listener.accept();
            let _ = done_rx.recv_timeout(Duration::from_secs(2));
        });
        let busy_res = ensure_persistent_daemon_at(
            &busy_sock,
            nonexistent_bin,
            Duration::from_millis(150),
            uid,
            false,
        );
        assert_eq!(busy_res.as_deref(), Some(busy_sock.as_path()));
        assert!(
            busy_sock.exists(),
            "busy daemon socket must never be unlinked while serving a link"
        );
        let _ = done_tx.send(());
        busy_server.join().unwrap();
        if busy_sock.exists() {
            fs::remove_file(&busy_sock).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn prune_idle_sibling_daemons_shuts_down_excess_idle_preserves_busy_and_reaps_stale() {
        use std::io::{Read, Write};
        use std::os::unix::fs::DirBuilderExt;
        use std::os::unix::net::UnixListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let priv_dir_name = format!("mires-pr-{}-{}", std::process::id(), nanos % 100_000);
        let priv_dir = {
            let candidate = env::temp_dir().join(&priv_dir_name);
            if candidate.join("mires-d-new.sock").as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
                candidate
            } else {
                PathBuf::from("/tmp").join(&priv_dir_name)
            }
        };
        let _dir_guard = crate::util::TempDirGuard::new(priv_dir.clone());
        fs::DirBuilder::new().mode(0o700).create(&priv_dir).unwrap();

        let old_idle = priv_dir.join("mires-d-a-old.sock");
        let new_idle = priv_dir.join("mires-d-b-new.sock");
        let busy_sock = priv_dir.join("mires-d-c-busy.sock");
        let stale_sock = priv_dir.join("mires-d-d-stale.sock");
        let non_sock_file = priv_dir.join("mires-d-f-nonsock.sock");
        let current_sock = priv_dir.join("mires-d-e-current.sock");
        // Bind and immediately drop a real Unix domain socket to produce a stale `ECONNREFUSED`
        // socket inode, plus a regular file that must never be unlinked.
        drop(UnixListener::bind(&stale_sock).unwrap());
        fs::write(&non_sock_file, b"not-a-socket").unwrap();

        // Spawn two responding mock daemons (`old_idle` created slightly before `new_idle`).
        let spawn_mock_idle = |sock: PathBuf| {
            let listener = UnixListener::bind(&sock).unwrap();
            let got_shutdown = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&got_shutdown);
            let handle = thread::spawn(move || {
                listener.set_nonblocking(false).unwrap();
                for stream in listener.incoming().take(2) {
                    let Ok(mut stream) = stream else { break };
                    let mut hdr = [0u8; 6];
                    if stream.read_exact(&mut hdr).is_err() {
                        break;
                    }
                    if hdr == PING_FRAME {
                        let resp: [u8; 8] = [
                            0x04,
                            0x00,
                            0x00,
                            0x00,
                            DAEMON_PROTOCOL_VERSION,
                            DAEMON_RESP_PONG_TAG,
                            0x00,
                            0x00,
                        ];
                        if stream.write_all(&resp).is_err() {
                            break;
                        }
                    } else if hdr == SHUTDOWN_FRAME {
                        flag.store(true, Ordering::SeqCst);
                        break;
                    }
                }
            });
            (got_shutdown, handle)
        };

        let (old_shutdown, old_handle) = spawn_mock_idle(old_idle);
        thread::sleep(Duration::from_millis(20));
        let (new_shutdown, new_handle) = spawn_mock_idle(new_idle.clone());

        // Spawn a busy mock daemon that holds connections open without replying.
        let busy_listener = UnixListener::bind(&busy_sock).unwrap();
        let (busy_tx, busy_rx) = std::sync::mpsc::channel::<()>();
        let busy_handle = thread::spawn(move || {
            let _accepted = busy_listener.accept();
            assert!(busy_rx.recv_timeout(Duration::from_secs(2)).is_ok());
        });

        prune_idle_sibling_daemons(&priv_dir, &current_sock, 1);

        assert!(!stale_sock.exists(), "dead stale socket must be reaped");
        assert!(
            non_sock_file.exists(),
            "non-socket regular file must never be unlinked"
        );
        assert!(busy_sock.exists(), "busy sibling socket must stay intact");
        assert!(
            !new_shutdown.load(Ordering::SeqCst),
            "newest idle sibling must be preserved"
        );
        assert!(
            old_shutdown.load(Ordering::SeqCst),
            "older excess idle sibling must receive Shutdown"
        );

        // Shut down the remaining mock servers cleanly.
        assert!(send_daemon_shutdown(&new_idle));
        busy_tx.send(()).expect("signal busy mock daemon");
        old_handle.join().unwrap();
        new_handle.join().unwrap();
        busy_handle.join().unwrap();
    }
}
