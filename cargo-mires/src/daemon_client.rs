//! Shared Unix-socket client and auto-managed persistent lifecycle for `mires-link --daemon`.

use std::env;
#[cfg(unix)]
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::{Command, Stdio};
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
const AUTO_DAEMON_IDLE_TIMEOUT_SECS: u64 = 300;
#[cfg(unix)]
const AUTO_DAEMON_READY_TIMEOUT: Duration = Duration::from_millis(150);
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

/// Derive a deterministic short Unix socket path under `std::env::temp_dir()` keyed by a
/// fixed-key SHA-256 hash of `(canonical_target_dir, mires_link_sha256)`.
///
/// Rebuilding `mires-link` changes `mires_link_sha256`, automatically switching builds to a
/// fresh daemon socket.
#[must_use]
pub(crate) fn persistent_daemon_socket_path(
    target_dir: &Path,
    mires_link_sha256: &Sha256Hex,
) -> PathBuf {
    let canon_target = crate::util::canonicalize_clean(target_dir);
    let hash =
        crate::util::fingerprint(&[&canon_target.to_string_lossy(), mires_link_sha256.as_str()]);
    let file_name = format!("mires-d-{hash}.sock");
    let temp_candidate = env::temp_dir().join(&file_name);
    if temp_candidate.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
        temp_candidate
    } else {
        #[cfg(unix)]
        {
            PathBuf::from("/tmp").join(file_name)
        }
        #[cfg(not(unix))]
        {
            temp_candidate
        }
    }
}

/// Ensure a detached, idle-timed persistent `mires-link --daemon` is listening for
/// `(target_dir, mires_link_sha256)` on Unix.
///
/// Returns `Some(socket_path)` when a daemon is confirmed alive via `Ping`, or `None` when
/// disabled, already configured via `MIRES_DAEMON_SOCK`, on non-Unix platforms, or if startup
/// fails (never fails the build).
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
    let sock_path = persistent_daemon_socket_path(target_dir, mires_link_sha256);
    ensure_persistent_daemon_at(
        &sock_path,
        mires_link_bin,
        AUTO_DAEMON_READY_TIMEOUT,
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
    /// Socket is absent, refused connections (stale), or closed before responding.
    Dead,
}

#[cfg(unix)]
fn ensure_persistent_daemon_at(
    sock_path: &Path,
    mires_link_bin: &Path,
    ready_timeout: Duration,
    verbose: bool,
) -> Option<PathBuf> {
    use std::os::unix::process::CommandExt;

    match probe_daemon_status(sock_path) {
        DaemonProbe::Alive | DaemonProbe::Busy => return Some(sock_path.to_path_buf()),
        DaemonProbe::Dead => {}
    }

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

    if let Some(parent) = sock_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if fs::create_dir_all(parent).is_err() {
            return None;
        }
    }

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

#[cfg(unix)]
fn probe_daemon_status(socket_path: &Path) -> DaemonProbe {
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::net::UnixStream;

    let mut stream = match UnixStream::connect(socket_path) {
        Ok(stream) => stream,
        Err(err) => {
            return if matches!(
                err.kind(),
                ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
            ) {
                DaemonProbe::Busy
            } else {
                DaemonProbe::Dead
            };
        }
    };
    if stream
        .set_read_timeout(Some(DAEMON_CONTROL_TIMEOUT))
        .is_err()
        || stream
            .set_write_timeout(Some(DAEMON_CONTROL_TIMEOUT))
            .is_err()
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

    #[test]
    fn persistent_socket_path_is_short_deterministic_and_keys_on_target_and_linker_sha() {
        let sha_a = mires_config::sha256_bytes(b"mires-link-v1");
        let sha_b = mires_config::sha256_bytes(b"mires-link-v2");
        let target_a = PathBuf::from("proj-a").join("target");
        let target_b = PathBuf::from("proj-b").join("target");

        let sock_a1 = persistent_daemon_socket_path(&target_a, &sha_a);
        let sock_a2 = persistent_daemon_socket_path(&target_a, &sha_a);
        let sock_b_sha = persistent_daemon_socket_path(&target_a, &sha_b);
        let sock_b_dir = persistent_daemon_socket_path(&target_b, &sha_a);

        assert_eq!(sock_a1, sock_a2);
        assert_ne!(sock_a1, sock_b_sha);
        assert_ne!(sock_a1, sock_b_dir);
        #[cfg(unix)]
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
    }

    #[cfg(unix)]
    #[test]
    fn ensure_persistent_daemon_reuses_live_socket_and_exits_early_on_spawn_failure() {
        use std::io::{Read, Write};
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::net::UnixListener;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let make_sock = |label: &str| {
            let name = format!(
                "mires-dc-{label}-{}-{}.sock",
                std::process::id(),
                nanos % 100_000
            );
            let candidate = env::temp_dir().join(&name);
            if candidate.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
                candidate
            } else {
                PathBuf::from("/tmp").join(name)
            }
        };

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
        let res =
            ensure_persistent_daemon_at(&stale_sock, &failing_bin, Duration::from_secs(5), false);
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
}
