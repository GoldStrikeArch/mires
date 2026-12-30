//! Filesystem-backed per-key build lock with stale-PID reclamation.

use std::fs;
use std::path::{Path, PathBuf};
#[cfg(any(unix, windows))]
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::error::{io_err, MiresError, Result};

const DEFAULT_KEY_LOCK_TIMEOUT: Duration = Duration::from_secs(600);
const KEY_LOCK_INITIAL_POLL: Duration = Duration::from_millis(50);
const KEY_LOCK_MAX_POLL: Duration = Duration::from_secs(1);
/// Lock directory without a written PID older than this is presumed abandoned mid-creation.
const EMPTY_LOCK_STALE_AGE: Duration = Duration::from_secs(5);
/// Fallback stale-lock threshold when process-liveness checks cannot determine PID status.
const FALLBACK_LOCK_STALE_AGE: Duration = Duration::from_secs(30 * 60);

pub(super) struct KeyLock {
    dir: PathBuf,
}

impl KeyLock {
    pub(super) fn acquire(lock_parent: &Path, key: &str) -> Result<Self> {
        Self::acquire_with_timeout(lock_parent, key, DEFAULT_KEY_LOCK_TIMEOUT)
    }

    pub(super) fn acquire_with_timeout(
        lock_parent: &Path,
        key: &str,
        timeout: Duration,
    ) -> Result<Self> {
        Self::acquire_with_timeout_and_remover(lock_parent, key, timeout, |dir| {
            fs::remove_dir_all(dir)
        })
    }

    pub(super) fn acquire_with_timeout_and_remover<F>(
        lock_parent: &Path,
        key: &str,
        timeout: Duration,
        remove_stale: F,
    ) -> Result<Self>
    where
        F: FnMut(&Path) -> std::io::Result<()>,
    {
        let started = Instant::now();
        Self::acquire_with_hooks(
            lock_parent,
            key,
            timeout,
            remove_stale,
            is_lock_stale,
            || started.elapsed(),
            thread::sleep,
        )
    }

    pub(super) fn acquire_with_hooks<F, S, E, W>(
        lock_parent: &Path,
        key: &str,
        timeout: Duration,
        mut remove_stale: F,
        mut check_stale: S,
        mut elapsed_fn: E,
        mut sleep_fn: W,
    ) -> Result<Self>
    where
        F: FnMut(&Path) -> std::io::Result<()>,
        S: FnMut(&Path, &str) -> bool,
        E: FnMut() -> Duration,
        W: FnMut(Duration),
    {
        fs::create_dir_all(lock_parent)
            .map_err(|err| io_err(format!("failed to create `{}`", lock_parent.display()), err))?;
        let lock_dir = lock_parent.join(key);
        let mut poll = KEY_LOCK_INITIAL_POLL;
        let mut logged_wait = false;

        loop {
            match fs::create_dir(&lock_dir) {
                Ok(()) => {
                    let now_secs = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs();
                    let _ = fs::write(lock_dir.join("pid"), std::process::id().to_string());
                    let _ = fs::write(lock_dir.join("timestamp"), now_secs.to_string());
                    return Ok(Self { dir: lock_dir });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    let owner = fs::read_to_string(lock_dir.join("pid")).unwrap_or_default();
                    let owner_trimmed = owner.trim();
                    let mut stale_remove_err: Option<std::io::Error> = None;
                    if check_stale(&lock_dir, owner_trimmed) {
                        match remove_stale(&lock_dir) {
                            Ok(()) => continue,
                            Err(remove_err)
                                if remove_err.kind() == std::io::ErrorKind::NotFound =>
                            {
                                continue;
                            }
                            Err(remove_err) => {
                                // Removal failed (e.g. permissions or Windows sharing violation):
                                // fall through to timeout enforcement and exponential backoff
                                // instead of busy-spinning forever.
                                stale_remove_err = Some(remove_err);
                            }
                        }
                    }
                    let suffix = if owner_trimmed.is_empty() {
                        String::new()
                    } else {
                        format!(" by pid {owner_trimmed}")
                    };
                    let elapsed = elapsed_fn();
                    if elapsed >= timeout {
                        let detail = stale_remove_err
                            .map(|remove_err| {
                                format!(" (failed to remove stale lock: {remove_err})")
                            })
                            .unwrap_or_default();
                        return Err(MiresError::Toolchain(format!(
                            "timed out after {}s waiting for sysroot `{key}` lock held{suffix}{detail}",
                            timeout.as_secs()
                        )));
                    }
                    if !logged_wait {
                        eprintln!(
                            "cargo-mires: sysroot `{key}` is being built{suffix}; waiting for lock..."
                        );
                        logged_wait = true;
                    }
                    let remaining = timeout.saturating_sub(elapsed);
                    sleep_fn(poll.min(remaining));
                    poll = (poll * 2).min(KEY_LOCK_MAX_POLL);
                }
                Err(err) => {
                    return Err(io_err(
                        format!("failed to acquire sysroot lock `{}`", lock_dir.display()),
                        err,
                    ));
                }
            }
        }
    }
}

impl Drop for KeyLock {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn lock_age(lock_dir: &Path) -> Option<Duration> {
    if let Ok(raw) = fs::read_to_string(lock_dir.join("timestamp")) {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            let created = UNIX_EPOCH + Duration::from_secs(secs);
            return SystemTime::now().duration_since(created).ok();
        }
    }
    let meta = fs::metadata(lock_dir).ok()?;
    let modified = meta.modified().ok()?;
    SystemTime::now().duration_since(modified).ok()
}

fn is_lock_stale(lock_dir: &Path, owner_pid: &str) -> bool {
    if owner_pid.is_empty() {
        return lock_age(lock_dir).is_some_and(|age| age >= EMPTY_LOCK_STALE_AGE);
    }
    if is_pid_stale(owner_pid) {
        return true;
    }
    lock_age(lock_dir).is_some_and(|age| age >= FALLBACK_LOCK_STALE_AGE)
}

#[cfg(unix)]
fn is_pid_stale(pid: &str) -> bool {
    if !pid.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    Command::new("kill")
        .args(["-0", pid])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| !status.success())
}

#[cfg(windows)]
fn is_pid_stale(pid: &str) -> bool {
    if !pid.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let filter = format!("PID eq {pid}");
    let Ok(output) = Command::new("tasklist")
        .args(["/FI", &filter, "/FO", "CSV", "/NH"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
    else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let quoted_pid = format!(",\"{pid}\",");
    !stdout.contains(&quoted_pid)
}

#[cfg(not(any(unix, windows)))]
fn is_pid_stale(_pid: &str) -> bool {
    false
}
