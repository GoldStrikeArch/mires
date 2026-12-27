//! Persistent linker daemon (`mires-link --daemon`) and stamp-validated in-RAM caches.
//!
//! Keeps parsed `.o` / `.rlib` objects (including `core`, `alloc`, `std`, and unchanged
//! dependencies) and lowered partition artifacts warm in memory across consecutive links so
//! `cargo mires watch` and repeated rebuilds skip disk I/O, `ar` parsing, LZ4 decompression, and
//! postcard summary decoding for unchanged inputs.
//!
//! ## Wire Protocol
//!
//! Clients and server exchange length-prefixed binary frames over a Unix domain socket:
//! `u32` little-endian byte length (capped at 64 MiB) followed by a postcard-encoded versioned
//! wire struct tagged with [`DAEMON_PROTOCOL_VERSION`]. Non-Unix targets compile cleanly with
//! fail-safe fallback stubs so `mires-link` executes locally without errors.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use mires_config::{EnvKnob, EnvScope};
use mires_object::manifest::{Manifest, MANIFEST_VERSION};

use crate::item::{read_object, Header, LinkItem, ReadObject};
use crate::link::partition::cache::{
    CachedPartition, ContentKey, FullKey, PartitionMeta, ProgramStrProvHint, StrProvProgramKey,
};
use crate::plan_api::ManifestCliArgs;

/// Environment variable pointing client `mires-link` invocations at a running daemon socket.
pub const ENV_DAEMON_SOCK: &str = crate::env::ENV_DAEMON_SOCK;

/// Environment variable that bypasses the linker daemon when set to `"1"` (or truthy).
pub const ENV_DAEMON_DISABLE: &str = crate::env::ENV_DAEMON_DISABLE;

/// Wire protocol version checked on every request and response frame.
pub const DAEMON_PROTOCOL_VERSION: u32 = 2;

/// Maximum accepted frame payload size (64 MiB) to reject corrupt streams before allocating.
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum number of cached `.o` / `.rlib` files held in [`ObjectFileCache`].
pub(crate) const DEFAULT_MAX_OBJECT_FILES: usize = 512;

/// Default total memory budget (256 MiB) for lowered partitions held in [`PartitionMemCache`].
pub(crate) const DEFAULT_MAX_PARTITION_MEM_BYTES: usize = 256 * 1024 * 1024;

/// Maximum number of compact [`PartitionMeta`] sidecars retained in [`PartitionMemCache`].
const MAX_PARTITION_META_ENTRIES: usize = 4096;

/// Maximum number of whole-program [`ProgramStrProvHint`] entries retained in [`PartitionMemCache`].
const MAX_STRPROV_HINT_ENTRIES: usize = 1024;

/// Per-link env knobs derived from [`EnvKnob::ALL`] (never frozen in process-wide `OnceLock`s,
/// or overridden per link via [`crate::StrictZeroFailuresGuard`]). The daemon swaps these under an
/// RAII restore guard for the duration of each request.
fn per_link_knobs() -> impl Iterator<Item = EnvKnob> {
    EnvKnob::ALL
        .iter()
        .copied()
        .filter(|knob| knob.scope() == EnvScope::PerLink)
}

/// Process-sticky env knobs derived from [`EnvKnob::ALL`] (cached in `OnceLock` or worker pool).
/// Any mismatch between the client's values and the daemon's startup environment fails closed with
/// [`DaemonResponse::FallbackRequired`] so the client runs locally with exact semantics.
fn sticky_knobs() -> impl Iterator<Item = EnvKnob> {
    EnvKnob::ALL
        .iter()
        .copied()
        .filter(|knob| knob.scope() == EnvScope::ProcessSticky)
}

// -------------------------------------------------------------------------------------------
// Protocol types & named serde wire encoding
// -------------------------------------------------------------------------------------------

/// Request sent from a `mires-link` client (or supervisor such as `cargo mires watch`) to the daemon.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DaemonRequest {
    Ping,
    Shutdown,
    RunManifest {
        manifest_path: PathBuf,
        cwd: Option<PathBuf>,
        test_main: Option<String>,
        assert_zero_witness_failures: Option<bool>,
        /// Forwarded env vars affecting linking, caching, or profiling.
        env: BTreeMap<String, String>,
    },
}

/// Response returned by the linker daemon for a single [`DaemonRequest`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DaemonResponse {
    Pong {
        pid: u32,
        cached_files: usize,
        cached_partitions: usize,
    },
    ShuttingDown,
    LinkResult {
        exit_code: u8,
        /// Captured manifest/protocol diagnostics when emitted by the daemon.
        stderr: String,
        /// Optional stdout payload.
        stdout: String,
    },
    /// The daemon cannot honor this request with exact fidelity (e.g., stdout-only output or a
    /// process-sticky env override); the client must execute locally.
    FallbackRequired {
        reason: String,
    },
}

/// Client outcome of attempting to forward a manifest link to the daemon.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DaemonAttempt {
    /// The daemon ran the link to completion.
    Handled {
        exit_code: u8,
        stderr: String,
        stdout: String,
    },
    /// The daemon was disabled, unreachable, or requested local fallback.
    Fallback,
}

#[derive(Serialize, Deserialize)]
struct WireDaemonRequestFrame {
    version: u32,
    payload: WireDaemonRequest,
}

#[derive(Serialize, Deserialize)]
enum WireDaemonRequest {
    Ping,
    Shutdown,
    RunManifest {
        manifest_path: PathBuf,
        cwd: Option<PathBuf>,
        test_main: Option<String>,
        assert_zero_witness_failures: Option<bool>,
        env: BTreeMap<String, String>,
    },
}

#[derive(Serialize, Deserialize)]
struct WireDaemonResponseFrame {
    version: u32,
    payload: WireDaemonResponse,
}

#[derive(Serialize, Deserialize)]
enum WireDaemonResponse {
    Pong {
        pid: u32,
        cached_files: u64,
        cached_partitions: u64,
    },
    ShuttingDown,
    LinkResult {
        exit_code: u8,
        stderr: String,
        stdout: String,
    },
    FallbackRequired {
        reason: String,
    },
}

/// Encodes a [`DaemonRequest`] into a postcard payload.
pub fn encode_request(req: &DaemonRequest) -> io::Result<Vec<u8>> {
    let payload = match req {
        DaemonRequest::Ping => WireDaemonRequest::Ping,
        DaemonRequest::Shutdown => WireDaemonRequest::Shutdown,
        DaemonRequest::RunManifest {
            manifest_path,
            cwd,
            test_main,
            assert_zero_witness_failures,
            env,
        } => WireDaemonRequest::RunManifest {
            manifest_path: manifest_path.clone(),
            cwd: cwd.clone(),
            test_main: test_main.clone(),
            assert_zero_witness_failures: *assert_zero_witness_failures,
            env: env.clone(),
        },
    };
    let wire = WireDaemonRequestFrame {
        version: DAEMON_PROTOCOL_VERSION,
        payload,
    };
    postcard::to_allocvec(&wire)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, format!("encode request: {err}")))
}

/// Decodes a [`DaemonRequest`] from a postcard payload, rejecting trailing bytes or mismatches.
pub fn decode_request(bytes: &[u8]) -> io::Result<DaemonRequest> {
    let (frame, rest) =
        postcard::take_from_bytes::<WireDaemonRequestFrame>(bytes).map_err(|err| {
            io::Error::new(io::ErrorKind::InvalidData, format!("decode request: {err}"))
        })?;
    if !rest.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing bytes in daemon request frame",
        ));
    }
    if frame.version != DAEMON_PROTOCOL_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "daemon protocol version mismatch: got {}, expected {DAEMON_PROTOCOL_VERSION}",
                frame.version
            ),
        ));
    }
    Ok(match frame.payload {
        WireDaemonRequest::Ping => DaemonRequest::Ping,
        WireDaemonRequest::Shutdown => DaemonRequest::Shutdown,
        WireDaemonRequest::RunManifest {
            manifest_path,
            cwd,
            test_main,
            assert_zero_witness_failures,
            env,
        } => DaemonRequest::RunManifest {
            manifest_path,
            cwd,
            test_main,
            assert_zero_witness_failures,
            env,
        },
    })
}

/// Encodes a [`DaemonResponse`] into a postcard payload.
pub fn encode_response(resp: &DaemonResponse) -> io::Result<Vec<u8>> {
    let payload = match resp {
        DaemonResponse::Pong {
            pid,
            cached_files,
            cached_partitions,
        } => WireDaemonResponse::Pong {
            pid: *pid,
            cached_files: *cached_files as u64,
            cached_partitions: *cached_partitions as u64,
        },
        DaemonResponse::ShuttingDown => WireDaemonResponse::ShuttingDown,
        DaemonResponse::LinkResult {
            exit_code,
            stderr,
            stdout,
        } => WireDaemonResponse::LinkResult {
            exit_code: *exit_code,
            stderr: stderr.clone(),
            stdout: stdout.clone(),
        },
        DaemonResponse::FallbackRequired { reason } => WireDaemonResponse::FallbackRequired {
            reason: reason.clone(),
        },
    };
    let wire = WireDaemonResponseFrame {
        version: DAEMON_PROTOCOL_VERSION,
        payload,
    };
    postcard::to_allocvec(&wire).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("encode response: {err}"),
        )
    })
}

/// Decodes a [`DaemonResponse`] from a postcard payload, rejecting trailing bytes or mismatches.
pub fn decode_response(bytes: &[u8]) -> io::Result<DaemonResponse> {
    let (frame, rest) =
        postcard::take_from_bytes::<WireDaemonResponseFrame>(bytes).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("decode response: {err}"),
            )
        })?;
    if !rest.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing bytes in daemon response frame",
        ));
    }
    if frame.version != DAEMON_PROTOCOL_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "daemon protocol version mismatch: got {}, expected {DAEMON_PROTOCOL_VERSION}",
                frame.version
            ),
        ));
    }
    Ok(match frame.payload {
        WireDaemonResponse::Pong {
            pid,
            cached_files,
            cached_partitions,
        } => DaemonResponse::Pong {
            pid,
            cached_files: usize::try_from(cached_files).unwrap_or(usize::MAX),
            cached_partitions: usize::try_from(cached_partitions).unwrap_or(usize::MAX),
        },
        WireDaemonResponse::ShuttingDown => DaemonResponse::ShuttingDown,
        WireDaemonResponse::LinkResult {
            exit_code,
            stderr,
            stdout,
        } => DaemonResponse::LinkResult {
            exit_code,
            stderr,
            stdout,
        },
        WireDaemonResponse::FallbackRequired { reason } => {
            DaemonResponse::FallbackRequired { reason }
        }
    })
}

/// Writes one length-prefixed binary frame (`u32` LE byte length followed by payload).
pub fn write_frame<W: Write>(writer: &mut W, payload: &[u8]) -> io::Result<()> {
    if payload.is_empty() || payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "daemon frame payload size {} is outside 1..={MAX_FRAME_BYTES}",
                payload.len()
            ),
        ));
    }
    let len = u32::try_from(payload.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "daemon frame length overflow"))?;
    writer.write_all(&len.to_le_bytes())?;
    writer.write_all(payload)?;
    writer.flush()
}

/// Reads one length-prefixed binary frame, rejecting zero-length or oversized frames before
/// allocating.
pub fn read_frame<R: Read>(reader: &mut R) -> io::Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid daemon frame length: {len} (max {MAX_FRAME_BYTES})"),
        ));
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

// -------------------------------------------------------------------------------------------
// Stamp-validated in-RAM `ObjectFileCache`
// -------------------------------------------------------------------------------------------

/// Fast `stat`-derived change detector (`~20 µs`) validating cached `.o` / `.rlib` files.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct FileStamp {
    pub(crate) len: u64,
    pub(crate) modified_nanos: u128,
    #[cfg(unix)]
    ino: u64,
}

impl FileStamp {
    pub(crate) fn from_path(path: &Path) -> io::Result<Self> {
        let meta = fs::metadata(path)?;
        Self::from_metadata(&meta)
    }

    pub(crate) fn from_metadata(meta: &fs::Metadata) -> io::Result<Self> {
        let modified = meta.modified()?;
        let modified_nanos = modified
            .duration_since(UNIX_EPOCH)
            .map_err(|err| io::Error::other(format!("file mtime precedes UNIX_EPOCH: {err}")))?
            .as_nanos();
        #[cfg(unix)]
        let ino = {
            use std::os::unix::fs::MetadataExt;
            meta.ino()
        };
        Ok(Self {
            len: meta.len(),
            modified_nanos,
            #[cfg(unix)]
            ino,
        })
    }
}

/// Aggregate hit/miss counters for an in-RAM daemon cache.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct CacheStats {
    pub(crate) entries: usize,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
}

/// Pre-parsed `MIRES` object retained in RAM across links with lazy S7 source caching.
#[derive(Debug)]
pub(crate) struct CachedObject {
    pub(crate) read: Arc<ReadObject>,
    sources: OnceLock<Result<BTreeMap<String, String>, String>>,
}

impl CachedObject {
    pub(crate) fn new(read: Arc<ReadObject>) -> Self {
        Self {
            read,
            sources: OnceLock::new(),
        }
    }

    pub(crate) fn header(&self) -> &Header {
        &self.read.header
    }

    pub(crate) fn items(&self) -> &[LinkItem] {
        &self.read.items
    }

    /// Lazily decodes and caches S7 source texts on first request (zero cost when `source_map` is
    /// off; O(1) reuse on subsequent cache hits).
    pub(crate) fn sources(&self) -> &Result<BTreeMap<String, String>, String> {
        self.sources.get_or_init(|| self.read.sources())
    }
}

/// One parsed `MIRES` object member extracted from an `.rlib` archive, preserving member order.
#[derive(Debug)]
pub(crate) struct CachedRlibMember {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "archive member name retained for diagnostics and tests"
        )
    )]
    pub(crate) member_name: String,
    pub(crate) label: String,
    pub(crate) object: CachedObject,
}

/// Pre-parsed `.rlib` archive retaining all `MIRES` CGU members in exact archive order.
#[derive(Debug)]
pub(crate) struct CachedRlib {
    pub(crate) members: Vec<CachedRlibMember>,
}

// -------------------------------------------------------------------------------------------
// Generic deterministic weight-bounded LRU cache
// -------------------------------------------------------------------------------------------

#[derive(Debug)]
struct LruSlot<V> {
    value: V,
    weight: usize,
    last_used: u64,
}

/// Deterministic, weight-bounded LRU cache backed by `BTreeMap` indices (`O(log N)` lookup, touch,
/// and eviction).
///
/// Supports both count-bounded caches (weight = 1 via [`Self::insert_unit`]) and byte-bounded
/// caches (explicit byte footprint via [`Self::insert`]). Every inserted entry has a minimum
/// weight of `1` so unbounded zero-weight accumulation is impossible.
#[derive(Debug)]
pub(crate) struct BoundedLru<K, V> {
    max_weight: usize,
    total_weight: usize,
    clock: u64,
    entries: BTreeMap<K, LruSlot<V>>,
    /// Deterministic reverse LRU index `(last_used_tick, key)` for O(log N) eviction.
    lru: BTreeMap<(u64, K), ()>,
    hits: u64,
    misses: u64,
}

impl<K: Ord + Clone, V> BoundedLru<K, V> {
    pub(crate) fn new(max_weight: usize) -> Self {
        Self {
            max_weight,
            total_weight: 0,
            clock: 0,
            entries: BTreeMap::new(),
            lru: BTreeMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub(crate) fn get(&mut self, key: &K) -> Option<&V> {
        self.get_if(key, |_| true)
    }

    /// Looks up `key`, returning `Some(&V)` and refreshing its LRU recency only when `predicate`
    /// holds. Counts one hit on success and one miss when absent or rejected by `predicate`.
    pub(crate) fn get_if<F>(&mut self, key: &K, predicate: F) -> Option<&V>
    where
        F: FnOnce(&V) -> bool,
    {
        let old_tick = match self.entries.get(key) {
            Some(slot) if predicate(&slot.value) => slot.last_used,
            _ => {
                self.misses = self.misses.saturating_add(1);
                return None;
            }
        };
        let owned_key = key.clone();
        self.lru.remove(&(old_tick, owned_key.clone()));
        self.clock = self.clock.saturating_add(1);
        let next_tick = self.clock;
        self.lru.insert((next_tick, owned_key), ());
        let slot = self
            .entries
            .get_mut(key)
            .expect("invariant: entry present after predicate check");
        slot.last_used = next_tick;
        self.hits = self.hits.saturating_add(1);
        Some(&slot.value)
    }

    /// Inserts `value` under `key` with `weight` (clamped to `>= 1`), evicting least-recently-used
    /// entries until `total_weight + weight <= max_weight`.
    ///
    /// Returns `false` (and removes any existing entry for `key`) when `weight > max_weight`.
    pub(crate) fn insert(&mut self, key: K, value: V, weight: usize) -> bool {
        let weight = weight.max(1);
        if self.max_weight == 0 || weight > self.max_weight {
            let _ = self.remove(&key);
            return false;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.lru.remove(&(old.last_used, key.clone()));
            self.total_weight = self.total_weight.saturating_sub(old.weight);
        }
        while self.total_weight.saturating_add(weight) > self.max_weight {
            let Some(((_, oldest_key), ())) = self.lru.pop_first() else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest_key) {
                self.total_weight = self.total_weight.saturating_sub(evicted.weight);
            }
        }
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        self.lru.insert((tick, key.clone()), ());
        self.total_weight = self.total_weight.saturating_add(weight);
        self.entries.insert(
            key,
            LruSlot {
                value,
                weight,
                last_used: tick,
            },
        );
        true
    }

    pub(crate) fn insert_unit(&mut self, key: K, value: V) -> bool {
        self.insert(key, value, 1)
    }

    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        let old = self.entries.remove(key)?;
        self.lru.remove(&(old.last_used, key.clone()));
        self.total_weight = self.total_weight.saturating_sub(old.weight);
        Some(old.value)
    }

    #[cfg(test)]
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.total_weight = 0;
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn total_weight(&self) -> usize {
        self.total_weight
    }

    #[cfg(test)]
    pub(crate) fn hits(&self) -> u64 {
        self.hits
    }

    #[cfg(test)]
    pub(crate) fn misses(&self) -> u64 {
        self.misses
    }
}

#[derive(Clone, Debug)]
enum CachedFileKind {
    Object(Option<Arc<CachedObject>>),
    Rlib(Arc<CachedRlib>),
}

#[derive(Debug)]
struct StampedFile {
    stamp: FileStamp,
    value: CachedFileKind,
}

/// Thread-safe, stamp-validated, bounded in-RAM cache for parsed `.o` files and `.rlib` archives.
#[derive(Debug)]
pub(crate) struct ObjectFileCache {
    inner: Mutex<BoundedLru<PathBuf, StampedFile>>,
}

impl Default for ObjectFileCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectFileCache {
    pub(crate) fn new() -> Self {
        Self::with_max_entries(DEFAULT_MAX_OBJECT_FILES)
    }

    pub(crate) fn with_max_entries(max_entries: usize) -> Self {
        Self {
            inner: Mutex::new(BoundedLru::new(max_entries)),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> CacheStats {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        CacheStats {
            entries: guard.len(),
            hits: guard.hits(),
            misses: guard.misses(),
        }
    }

    #[cfg(test)]
    pub(crate) fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Returns a cached standalone `.o` object when its [`FileStamp`] matches, or reads, decodes,
    /// and caches it from disk.
    ///
    /// Returns `Ok(None)` when the file has no `MIRES` object trailer. Errors are never cached.
    pub(crate) fn get_or_load_object(
        &self,
        path: &Path,
        collect_sources: bool,
    ) -> Result<Option<Arc<CachedObject>>, String> {
        let key = normalize_cache_key(path);
        let stamp = match FileStamp::from_path(path) {
            Ok(stamp) => stamp,
            Err(err) => {
                let _ = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&key);
                return Err(format!("error reading `{}`: {err}", path.display()));
            }
        };

        {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = guard.get_if(&key, |slot| {
                slot.stamp == stamp && matches!(slot.value, CachedFileKind::Object(_))
            }) {
                let CachedFileKind::Object(cached) = &entry.value else {
                    unreachable!("predicate verified CachedFileKind::Object");
                };
                let cached = cached.clone();
                drop(guard);
                if collect_sources {
                    if let Some(obj) = cached.as_ref() {
                        let _preloaded = obj.sources();
                    }
                }
                return Ok(cached);
            }
        }

        let bytes =
            fs::read(path).map_err(|err| format!("error reading `{}`: {err}", path.display()))?;
        let parsed = match read_object(&bytes) {
            Ok(Some(read)) => {
                let obj = Arc::new(CachedObject::new(Arc::new(read)));
                if collect_sources {
                    let _preloaded = obj.sources();
                }
                Some(obj)
            }
            Ok(None) => None,
            Err(err) => return Err(format!("`{}`: {err}", path.display())),
        };

        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert_unit(
            key,
            StampedFile {
                stamp,
                value: CachedFileKind::Object(parsed.clone()),
            },
        );
        Ok(parsed)
    }

    /// Returns a cached `.rlib` archive's parsed `MIRES` members in exact archive order when its
    /// [`FileStamp`] matches, or reads, parses, decodes (in parallel across members), and caches
    /// it from disk.
    ///
    /// Parse or I/O errors are never cached so a subsequent rebuild retries fresh.
    pub(crate) fn get_or_load_rlib(
        &self,
        path: &Path,
        collect_sources: bool,
    ) -> Result<Arc<CachedRlib>, String> {
        let key = normalize_cache_key(path);
        let stamp = match FileStamp::from_path(path) {
            Ok(stamp) => stamp,
            Err(err) => {
                let _ = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&key);
                return Err(format!("error reading `{}`: {err}", path.display()));
            }
        };

        {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = guard.get_if(&key, |slot| {
                slot.stamp == stamp && matches!(slot.value, CachedFileKind::Rlib(_))
            }) {
                let CachedFileKind::Rlib(cached) = &entry.value else {
                    unreachable!("predicate verified CachedFileKind::Rlib");
                };
                let cached = Arc::clone(cached);
                drop(guard);
                if collect_sources {
                    for member in &cached.members {
                        let _preloaded = member.object.sources();
                    }
                }
                return Ok(cached);
            }
        }

        let loaded = Arc::new(load_rlib_from_disk(path, collect_sources)?);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert_unit(
            key,
            StampedFile {
                stamp,
                value: CachedFileKind::Rlib(Arc::clone(&loaded)),
            },
        );
        Ok(loaded)
    }
}

fn normalize_cache_key(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

fn load_rlib_from_disk(path: &Path, collect_sources: bool) -> Result<CachedRlib, String> {
    let bytes =
        fs::read(path).map_err(|err| format!("error reading `{}`: {err}", path.display()))?;
    let archive = object::read::archive::ArchiveFile::parse(bytes.as_slice())
        .map_err(|err| format!("`{}` is not a readable archive: {err}", path.display()))?;

    struct RawMember<'a> {
        member_name: String,
        label: String,
        err_prefix: String,
        data: &'a [u8],
    }

    let mut raw_members: Vec<RawMember<'_>> = Vec::new();
    for member in archive.members() {
        let Ok(member) = member else { continue };
        let Ok(data) = member.data(bytes.as_slice()) else {
            continue;
        };
        let member_name = String::from_utf8_lossy(member.name()).into_owned();
        let label = format!("{}({member_name})", path.display());
        let err_prefix = format!("`{}`, member `{member_name}`", path.display());
        raw_members.push(RawMember {
            member_name,
            label,
            err_prefix,
            data,
        });
    }

    enum DecodedSlot {
        Skipped,
        Member(CachedRlibMember),
        Error(String),
    }

    let decode_one = |raw: &RawMember<'_>| match read_object(raw.data) {
        Ok(Some(read)) => {
            let object = CachedObject::new(Arc::new(read));
            if collect_sources {
                let _preloaded = object.sources();
            }
            DecodedSlot::Member(CachedRlibMember {
                member_name: raw.member_name.clone(),
                label: raw.label.clone(),
                object,
            })
        }
        Ok(None) => DecodedSlot::Skipped,
        Err(err) => DecodedSlot::Error(format!("{}: {err}", raw.err_prefix)),
    };

    let decoded_in_order: Vec<DecodedSlot> = if crate::par::num_threads() > 1
        && raw_members.len() > 1
    {
        let mut order: Vec<usize> = (0..raw_members.len()).collect();
        order.sort_by(|&a, &b| {
            raw_members[b]
                .data
                .len()
                .cmp(&raw_members[a].data.len())
                .then_with(|| a.cmp(&b))
        });
        let unordered = crate::par::map(&order, |&idx| (idx, decode_one(&raw_members[idx])));
        let mut ordered: Vec<Option<DecodedSlot>> = (0..raw_members.len()).map(|_| None).collect();
        for (idx, slot) in unordered {
            ordered[idx] = Some(slot);
        }
        ordered
            .into_iter()
            .map(|slot| slot.expect("invariant: each archive member produced one slot"))
            .collect()
    } else {
        raw_members.iter().map(decode_one).collect()
    };

    let mut members = Vec::new();
    for slot in decoded_in_order {
        match slot {
            DecodedSlot::Skipped => {}
            DecodedSlot::Member(member) => members.push(member),
            DecodedSlot::Error(err) => return Err(err),
        }
    }
    Ok(CachedRlib { members })
}

// -------------------------------------------------------------------------------------------
// Bounded in-RAM `PartitionMemCache`
// -------------------------------------------------------------------------------------------

#[derive(Debug)]
struct PartitionMemInner {
    parts: BoundedLru<FullKey, Arc<CachedPartition>>,
    metas: BoundedLru<ContentKey, PartitionMeta>,
    strprov_hints: BoundedLru<StrProvProgramKey, ProgramStrProvHint>,
}

impl PartitionMemInner {
    fn new(max_bytes: usize) -> Self {
        Self {
            parts: BoundedLru::new(max_bytes),
            metas: BoundedLru::new(MAX_PARTITION_META_ENTRIES),
            strprov_hints: BoundedLru::new(MAX_STRPROV_HINT_ENTRIES),
        }
    }

    fn get_partition(&mut self, full_key: FullKey) -> Option<Arc<CachedPartition>> {
        self.parts.get(&full_key).map(Arc::clone)
    }

    fn insert_partition(&mut self, part: Arc<CachedPartition>) {
        // Fail-closed invariant matching `PartitionCache::write_partition`.
        if part.declined_any || part.witnesses_failed > 0 {
            return;
        }
        let bytes = estimate_partition_bytes(&part);
        let key = part.key;
        self.parts.insert(key, part, bytes);
    }
}

/// Estimates resident byte footprint of a [`CachedPartition`] for memory-budget accounting.
fn estimate_partition_bytes(part: &CachedPartition) -> usize {
    let mut total: usize = std::mem::size_of::<CachedPartition>();
    for item in &part.items {
        total = total
            .saturating_add(std::mem::size_of_val(item))
            .saturating_add(item.name.as_str().len())
            .saturating_add(item.js.len());
        for dep in &item.refs {
            total = total.saturating_add(dep.as_str().len() + std::mem::size_of_val(dep));
        }
        for z in &item.zombies {
            total = total
                .saturating_add(z.loc.len())
                .saturating_add(z.message.len())
                .saturating_add(std::mem::size_of_val(z));
        }
        for bi in &item.bigints {
            total = total.saturating_add(bi.len() + std::mem::size_of_val(bi));
        }
    }
    for synth in &part.hoisted_consts {
        total = total
            .saturating_add(std::mem::size_of_val(synth))
            .saturating_add(synth.name.as_str().len())
            .saturating_add(synth.js.len())
            .saturating_add(synth.debug_path.len());
        for dep in &synth.refs {
            total = total.saturating_add(dep.as_str().len() + std::mem::size_of_val(dep));
        }
    }
    total.max(1)
}

/// Thread-safe, byte-bounded in-RAM cache for lowered partitions, metadata sidecars, and
/// `str_prov` hints so daemon links bypass disk reads and postcard decoding on warm rebuilds.
#[derive(Debug)]
pub(crate) struct PartitionMemCache {
    inner: Mutex<PartitionMemInner>,
}

impl Default for PartitionMemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PartitionMemCache {
    pub(crate) fn new() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_PARTITION_MEM_BYTES)
    }

    pub(crate) fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(PartitionMemInner::new(max_bytes)),
        }
    }

    pub(crate) fn get_partition(&self, full_key: FullKey) -> Option<Arc<CachedPartition>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_partition(full_key)
    }

    pub(crate) fn insert_partition(&self, part: Arc<CachedPartition>) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert_partition(part);
    }

    pub(crate) fn get_meta(&self, content_key: ContentKey) -> Option<PartitionMeta> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .metas
            .get(&content_key)
            .copied()
    }

    pub(crate) fn insert_meta(&self, meta: PartitionMeta) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .metas
            .insert_unit(meta.content_key, meta);
    }

    pub(crate) fn get_strprov_hint(
        &self,
        prog_key: StrProvProgramKey,
    ) -> Option<ProgramStrProvHint> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .strprov_hints
            .get(&prog_key)
            .copied()
    }

    pub(crate) fn insert_strprov_hint(&self, hint: ProgramStrProvHint) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .strprov_hints
            .insert_unit(hint.key, hint);
    }

    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .parts
            .len()
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(test)]
    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .parts
            .total_weight()
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> CacheStats {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        CacheStats {
            entries: guard.parts.len(),
            hits: guard.parts.hits(),
            misses: guard.parts.misses(),
        }
    }

    #[cfg(test)]
    pub(crate) fn clear(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.parts.clear();
        guard.metas.clear();
        guard.strprov_hints.clear();
    }
}

/// Combined in-RAM caches threaded explicitly into link invocations (owned by a running daemon).
#[derive(Debug)]
pub(crate) struct LinkCaches {
    pub(crate) objects: ObjectFileCache,
    pub(crate) partitions: Arc<PartitionMemCache>,
}

impl Default for LinkCaches {
    fn default() -> Self {
        Self::new()
    }
}

impl LinkCaches {
    pub(crate) fn new() -> Self {
        Self {
            objects: ObjectFileCache::new(),
            partitions: Arc::new(PartitionMemCache::new()),
        }
    }

    pub(crate) fn partitions_arc(&self) -> Arc<PartitionMemCache> {
        Arc::clone(&self.partitions)
    }
}

// -------------------------------------------------------------------------------------------
// Environment helpers & CLI parsing
// -------------------------------------------------------------------------------------------

/// Returns `true` when `MIRES_DAEMON_DISABLE` is set to a truthy value (e.g. `"1"`).
pub fn is_disabled_in_env() -> bool {
    crate::env::daemon_disabled()
}

/// Reads a non-empty daemon socket path from `MIRES_DAEMON_SOCK`, if configured.
pub fn socket_path_from_env() -> Option<PathBuf> {
    crate::env::daemon_socket_path()
}

/// Parsed CLI options for `mires-link --daemon`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DaemonCliConfig {
    pub socket_path: PathBuf,
    pub watch_parent_stdin: bool,
}

/// Parses CLI arguments following `--daemon` (`--socket <path>`, optional `--watch-parent-stdin`).
pub fn parse_daemon_config(args: &[String]) -> Result<DaemonCliConfig, String> {
    let mut socket: Option<PathBuf> = None;
    let mut watch_parent_stdin = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if let Some(inline) = arg.strip_prefix("--socket=") {
            if socket.is_some() {
                return Err("`--socket` was given more than once".to_owned());
            }
            if inline.is_empty() {
                return Err("`--socket` requires a non-empty path".to_owned());
            }
            socket = Some(PathBuf::from(inline));
        } else if arg == "--socket" {
            if socket.is_some() {
                return Err("`--socket` was given more than once".to_owned());
            }
            i += 1;
            let Some(value) = args.get(i) else {
                return Err("`--socket` requires a path".to_owned());
            };
            if value.is_empty() {
                return Err("`--socket` requires a non-empty path".to_owned());
            }
            socket = Some(PathBuf::from(value));
        } else if arg == "--watch-parent-stdin" {
            watch_parent_stdin = true;
        } else {
            return Err(format!("unknown option `{arg}` for `--daemon`"));
        }
        i += 1;
    }
    let socket_path = socket.ok_or_else(|| "missing required `--socket <path>`".to_owned())?;
    Ok(DaemonCliConfig {
        socket_path,
        watch_parent_stdin,
    })
}

/// Parses CLI arguments following `--daemon` (`--socket <path>` or `--socket=<path>`).
pub fn parse_daemon_args(args: &[String]) -> Result<PathBuf, String> {
    parse_daemon_config(args).map(|cfg| cfg.socket_path)
}

/// Collects link-affecting env vars from the current client process to forward to the daemon.
pub fn collect_forwarded_env() -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    let cwd = std::env::current_dir().ok();
    for &knob in EnvKnob::ALL {
        if let Some(mut value) = crate::env::read_knob(knob) {
            if knob == EnvKnob::CacheDir && !value.is_empty() {
                let p = PathBuf::from(&value);
                if p.is_relative() {
                    if let Some(dir) = cwd.as_deref() {
                        value = dir.join(p).to_string_lossy().into_owned();
                    }
                }
            }
            env.insert(knob.name().to_owned(), value);
        }
    }
    if let Some(val) = crate::env::read_rsc_split_raw() {
        env.insert(crate::env::ENV_RSC_SPLIT.to_owned(), val);
    }
    if let Some(val) = crate::env::read_rsc_client_specifiers_raw() {
        env.insert(crate::env::ENV_RSC_CLIENT_SPECIFIERS.to_owned(), val);
    }
    if let Some(mut val) = crate::env::read_rsc_client_specifiers_file_raw() {
        if !val.trim().is_empty() {
            let p = PathBuf::from(&val);
            if p.is_relative() {
                if let Some(dir) = cwd.as_deref() {
                    val = dir.join(p).to_string_lossy().into_owned();
                }
            }
        }
        env.insert(crate::env::ENV_RSC_CLIENT_SPECIFIERS_FILE.to_owned(), val);
    }
    if let Some(val) = crate::env::read_rsc_local_dirs_raw() {
        env.insert(crate::env::ENV_RSC_LOCAL_DIRS.to_owned(), val);
    }
    env
}

/// RAII guard restoring all [`EnvScope::PerLink`] knobs to their pre-request values on drop.
struct ScopedEnvGuard {
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl ScopedEnvGuard {
    fn apply(env: &BTreeMap<String, String>) -> Self {
        let mut saved = Vec::new();
        for knob in per_link_knobs() {
            let key = knob.name();
            let prev = crate::env::read_knob_os(knob);
            saved.push((key, prev));
            match env.get(key) {
                Some(val) => std::env::set_var(key, val),
                None => std::env::remove_var(key),
            }
        }
        Self { saved }
    }
}

impl Drop for ScopedEnvGuard {
    fn drop(&mut self) {
        for (key, prev) in self.saved.drain(..) {
            match prev {
                Some(val) => std::env::set_var(key, val),
                None => std::env::remove_var(key),
            }
        }
    }
}

fn snapshot_sticky_env() -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for knob in sticky_knobs() {
        if let Some(val) = crate::env::read_knob(knob) {
            out.insert(knob.name().to_owned(), val);
        }
    }
    out
}

fn resolve_path(base: &Path, path: &mut PathBuf) {
    if !path.as_os_str().is_empty() && path.is_relative() {
        *path = base.join(&*path);
    }
}

fn resolve_manifest_paths(manifest: &mut Manifest, cwd: &Path) {
    for obj in &mut manifest.objects {
        resolve_path(cwd, obj);
    }
    if let Some(out) = manifest.output.as_mut() {
        resolve_path(cwd, out);
    }
    for rlib in &mut manifest.rlibs {
        resolve_path(cwd, rlib);
    }
    if let Some(cache_dir) = manifest.opts.cache_dir() {
        let mut resolved = cache_dir.to_path_buf();
        resolve_path(cwd, &mut resolved);
        manifest.opts = std::mem::take(&mut manifest.opts).with_cache_dir(Some(resolved));
    }
    if let Some(raw) = manifest.opts.optimization_report() {
        let p = Path::new(raw);
        if !raw.is_empty() && p.is_relative() {
            let resolved = cwd.join(p).to_string_lossy().into_owned();
            manifest.opts =
                std::mem::take(&mut manifest.opts).with_optimization_report(Some(resolved));
        }
    }
}

fn read_manifest_for_daemon(path: &Path) -> Result<Manifest, String> {
    let bytes =
        fs::read(path).map_err(|err| format!("error: reading `{}`: {err}\n", path.display()))?;
    let manifest: Manifest = postcard::from_bytes(&bytes).map_err(|err| {
        format!(
            "error: `{}` is not a mires-link manifest: {err}\n",
            path.display()
        )
    })?;
    if manifest.version != MANIFEST_VERSION {
        return Err(format!(
            "error: `{}` is a version {} manifest; this mires-link reads version {}\n",
            path.display(),
            manifest.version,
            MANIFEST_VERSION
        ));
    }
    Ok(manifest)
}

// -------------------------------------------------------------------------------------------
// Request dispatcher (shared by server & unit tests across all platforms)
// -------------------------------------------------------------------------------------------

/// Stateful daemon request processor holding the shared in-RAM caches and startup environment.
pub(crate) struct DaemonProcessor {
    caches: Arc<LinkCaches>,
    startup_sticky_env: BTreeMap<String, String>,
}

impl DaemonProcessor {
    pub(crate) fn new(caches: Arc<LinkCaches>) -> Self {
        Self {
            caches,
            startup_sticky_env: snapshot_sticky_env(),
        }
    }

    /// Processes a single request, returning `(response, should_shutdown)`.
    pub(crate) fn handle(&self, req: DaemonRequest) -> (DaemonResponse, bool) {
        match req {
            DaemonRequest::Ping => (
                DaemonResponse::Pong {
                    pid: std::process::id(),
                    cached_files: self.caches.objects.len(),
                    cached_partitions: self.caches.partitions.len(),
                },
                false,
            ),
            DaemonRequest::Shutdown => (DaemonResponse::ShuttingDown, true),
            DaemonRequest::RunManifest {
                manifest_path,
                cwd,
                test_main,
                assert_zero_witness_failures,
                env,
            } => (
                self.handle_run_manifest(
                    manifest_path,
                    cwd,
                    test_main,
                    assert_zero_witness_failures,
                    &env,
                ),
                false,
            ),
        }
    }

    fn handle_run_manifest(
        &self,
        mut manifest_path: PathBuf,
        cwd: Option<PathBuf>,
        test_main: Option<String>,
        assert_zero_witness_failures: Option<bool>,
        env: &BTreeMap<String, String>,
    ) -> DaemonResponse {
        for knob in sticky_knobs() {
            let key = knob.name();
            if env.get(key) != self.startup_sticky_env.get(key) {
                return DaemonResponse::FallbackRequired {
                    reason: format!("process-sticky env `{key}` differs from daemon startup env"),
                };
            }
        }

        if let Some(dir) = cwd.as_deref() {
            resolve_path(dir, &mut manifest_path);
        }
        let mut manifest = match read_manifest_for_daemon(&manifest_path) {
            Ok(manifest) => manifest,
            Err(stderr) => {
                return DaemonResponse::LinkResult {
                    exit_code: 1,
                    stderr,
                    stdout: String::new(),
                };
            }
        };

        if manifest.output.is_none() {
            return DaemonResponse::FallbackRequired {
                reason: "stdout output mode executes locally".to_owned(),
            };
        }

        if let Some(dir) = cwd.as_deref() {
            resolve_manifest_paths(&mut manifest, dir);
        }

        let effective_strict = assert_zero_witness_failures.or_else(|| {
            let val = env
                .get(EnvKnob::WitnessStrict.name())
                .or_else(|| env.get(EnvKnob::AssertZeroWitnessFailures.name()));
            Some(val.is_some_and(|raw| crate::env::is_truthy_or_selector(raw)))
        });

        let test_main_sym = if let Some(crate_name) = test_main {
            match crate::plan_api::discover_test_main_symbol(&manifest.objects, &crate_name) {
                Some(main_sym) => {
                    let mut roots = manifest.opts.roots().to_vec();
                    let mut replaced = false;
                    for root in &mut roots {
                        if root == crate::plan_api::TEST_MAIN_ROOT_SENTINEL {
                            main_sym.clone_into(root);
                            replaced = true;
                        }
                    }
                    if !replaced && !roots.iter().any(|r| r == &main_sym) {
                        roots.push(main_sym.clone());
                    }
                    manifest.opts = std::mem::take(&mut manifest.opts).with_roots(roots);
                    Some(main_sym)
                }
                None => {
                    let listed = manifest
                        .objects
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ");
                    return DaemonResponse::LinkResult {
                        exit_code: 1,
                        stderr: format!(
                            "error: failed to locate test `main` symbol for crate `{crate_name}` in objects ({listed})\n"
                        ),
                        stdout: String::new(),
                    };
                }
            }
        } else {
            None
        };

        let rsc_split = env
            .get(crate::env::ENV_RSC_SPLIT)
            .map(|raw| crate::env::parse_rsc_split_mode(raw))
            .unwrap_or(crate::env::RscSplitMode::Off);
        let rsc_client_specifiers = match crate::env::resolve_rsc_client_specifiers(
            env.get(crate::env::ENV_RSC_CLIENT_SPECIFIERS)
                .map(String::as_str),
            env.get(crate::env::ENV_RSC_CLIENT_SPECIFIERS_FILE)
                .map(String::as_str),
            cwd.as_deref(),
        ) {
            Ok(specs) => specs,
            Err(err) => {
                return DaemonResponse::LinkResult {
                    exit_code: 1,
                    stderr: format!("error: {err}\n"),
                    stdout: String::new(),
                };
            }
        };
        let rsc_local_dirs = env
            .get(crate::env::ENV_RSC_LOCAL_DIRS)
            .map(|raw| crate::env::parse_rsc_local_dirs(raw))
            .unwrap_or_default();
        let _env_guard = ScopedEnvGuard::apply(env);
        let _strict_guard = crate::StrictZeroFailuresGuard::scoped(effective_strict);
        let errors = crate::link::run_with_options(
            &manifest,
            crate::link::LinkRunOptions {
                test_main: test_main_sym.as_deref(),
                caches: Some(&self.caches),
                rsc_split,
                rsc_client_specifiers: &rsc_client_specifiers,
                rsc_local_dirs: &rsc_local_dirs,
            },
        );

        DaemonResponse::LinkResult {
            exit_code: u8::from(errors > 0),
            stderr: String::new(),
            stdout: String::new(),
        }
    }
}

// -------------------------------------------------------------------------------------------
// Unix domain socket server & client (`#[cfg(unix)]`) + clean non-Unix stubs
// -------------------------------------------------------------------------------------------

#[cfg(unix)]
mod transport {
    use std::fs;
    use std::io;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;

    use super::{
        decode_request, decode_response, encode_request, encode_response, read_frame, write_frame,
        DaemonProcessor, DaemonRequest, DaemonResponse, LinkCaches,
    };

    const CONTROL_IO_TIMEOUT: Duration = Duration::from_secs(2);

    struct SocketFileGuard {
        path: PathBuf,
    }

    impl Drop for SocketFileGuard {
        fn drop(&mut self) {
            if fs::remove_file(&self.path).is_err() {
                // Best-effort removal on shutdown or unwind.
            }
        }
    }

    /// Bound Unix domain socket daemon server ready to accept client requests.
    pub(crate) struct BoundDaemonServer {
        listener: UnixListener,
        processor: DaemonProcessor,
        _socket_guard: SocketFileGuard,
    }

    impl BoundDaemonServer {
        pub(crate) fn bind(socket_path: &Path, caches: Arc<LinkCaches>) -> io::Result<Self> {
            if let Some(parent) = socket_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)?;
            }
            if socket_path.exists() {
                if send_request_with_timeout(
                    socket_path,
                    &DaemonRequest::Ping,
                    Some(Duration::from_millis(250)),
                )
                .is_ok()
                {
                    return Err(io::Error::new(
                        io::ErrorKind::AddrInUse,
                        format!(
                            "daemon socket `{}` is already in use by a live process",
                            socket_path.display()
                        ),
                    ));
                }
                fs::remove_file(socket_path)?;
            }

            let listener = UnixListener::bind(socket_path)?;
            if fs::set_permissions(socket_path, fs::Permissions::from_mode(0o600)).is_err() {
                // Best-effort owner-only permissions on Unix sockets.
            }
            Ok(Self {
                listener,
                processor: DaemonProcessor::new(caches),
                _socket_guard: SocketFileGuard {
                    path: socket_path.to_path_buf(),
                },
            })
        }

        pub(crate) fn serve(self) -> io::Result<()> {
            for incoming in self.listener.incoming() {
                let mut stream = match incoming {
                    Ok(stream) => stream,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err),
                };
                let frame = match read_frame(&mut stream) {
                    Ok(frame) => frame,
                    Err(_) => continue,
                };
                let request = match decode_request(&frame) {
                    Ok(req) => req,
                    Err(err) => {
                        let resp = DaemonResponse::LinkResult {
                            exit_code: 1,
                            stderr: format!("error: malformed daemon request: {err}\n"),
                            stdout: String::new(),
                        };
                        if let Ok(encoded) = encode_response(&resp) {
                            if write_frame(&mut stream, &encoded).is_err() {
                                // Client disconnected before reading error response.
                            }
                        }
                        continue;
                    }
                };
                let (response, shutdown) = self.processor.handle(request);
                if let Ok(encoded) = encode_response(&response) {
                    if write_frame(&mut stream, &encoded).is_err() {
                        // Client disconnected before reading response.
                    }
                }
                if shutdown {
                    break;
                }
            }
            Ok(())
        }
    }

    pub(super) fn send_request_with_timeout(
        socket_path: &Path,
        request: &DaemonRequest,
        timeout: Option<Duration>,
    ) -> io::Result<DaemonResponse> {
        let mut stream = UnixStream::connect(socket_path)?;
        stream.set_read_timeout(timeout)?;
        stream.set_write_timeout(timeout)?;
        let encoded = encode_request(request)?;
        write_frame(&mut stream, &encoded)?;
        let reply = read_frame(&mut stream)?;
        decode_response(&reply)
    }

    pub(super) fn send_control_request(
        socket_path: &Path,
        request: &DaemonRequest,
    ) -> io::Result<DaemonResponse> {
        send_request_with_timeout(socket_path, request, Some(CONTROL_IO_TIMEOUT))
    }

    pub(super) fn send_link_request(
        socket_path: &Path,
        request: &DaemonRequest,
    ) -> io::Result<DaemonResponse> {
        // Real whole-program links may legitimately take tens of seconds, so leave read unbounded.
        send_request_with_timeout(socket_path, request, None)
    }

    pub(super) fn serve_daemon(socket_path: &Path) -> io::Result<()> {
        let server = BoundDaemonServer::bind(socket_path, Arc::new(LinkCaches::new()))?;
        server.serve()
    }
}

#[cfg(not(unix))]
mod transport {
    use std::io;
    use std::path::Path;

    use super::{DaemonRequest, DaemonResponse};

    fn unsupported() -> io::Error {
        io::Error::new(
            io::ErrorKind::Unsupported,
            "mires-link daemon requires Unix domain sockets",
        )
    }

    pub(super) fn send_control_request(
        _socket_path: &Path,
        _request: &DaemonRequest,
    ) -> io::Result<DaemonResponse> {
        Err(unsupported())
    }

    pub(super) fn send_link_request(
        _socket_path: &Path,
        _request: &DaemonRequest,
    ) -> io::Result<DaemonResponse> {
        Err(unsupported())
    }

    pub(super) fn serve_daemon(_socket_path: &Path) -> io::Result<()> {
        Err(unsupported())
    }
}

/// Runs `mires-link --daemon --socket <path>` until a [`DaemonRequest::Shutdown`] arrives.
pub fn run_daemon_server(socket_path: &Path) -> ExitCode {
    run_daemon_server_with_config(&DaemonCliConfig {
        socket_path: socket_path.to_path_buf(),
        watch_parent_stdin: false,
    })
}

/// Runs `mires-link --daemon` with optional parent-stdin EOF shutdown monitoring so Ctrl-C,
/// `SIGTERM`, or `SIGKILL` of the parent `cargo-mires watch` / bundler process never orphans the
/// daemon or its socket file.
pub fn run_daemon_server_with_config(config: &DaemonCliConfig) -> ExitCode {
    if config.watch_parent_stdin {
        let sock = config.socket_path.clone();
        let _ = std::thread::Builder::new()
            .name("mires-daemon-stdin-watch".to_owned())
            .spawn(move || {
                use std::io::Read as _;
                let mut stdin = std::io::stdin();
                let mut buf = [0u8; 32];
                loop {
                    match stdin.read(&mut buf) {
                        Ok(0) | Err(_) => {
                            let _ = shutdown(&sock);
                            break;
                        }
                        Ok(_) => {}
                    }
                }
            });
    }
    match transport::serve_daemon(&config.socket_path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: mires-link daemon failed: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Sends a [`DaemonRequest::Ping`] to a running daemon socket.
pub fn ping(socket_path: &Path) -> io::Result<DaemonResponse> {
    transport::send_control_request(socket_path, &DaemonRequest::Ping)
}

/// Sends a [`DaemonRequest::Shutdown`] to a running daemon socket.
pub fn shutdown(socket_path: &Path) -> io::Result<DaemonResponse> {
    transport::send_control_request(socket_path, &DaemonRequest::Shutdown)
}

/// Attempts to forward a `--manifest` invocation to the daemon listening at `socket_path`.
///
/// Any connection, protocol, or fallback condition fails safely into [`DaemonAttempt::Fallback`]
/// so the caller transparently executes locally.
pub fn try_run_manifest_via_daemon(socket_path: &Path, args: &ManifestCliArgs) -> DaemonAttempt {
    let cwd = std::env::current_dir().ok();
    let manifest_path = if args.manifest.is_relative() {
        cwd.as_deref()
            .map(|dir| dir.join(&args.manifest))
            .unwrap_or_else(|| args.manifest.clone())
    } else {
        args.manifest.clone()
    };

    let mut env = collect_forwarded_env();
    if let Some(enabled) = args.rsc_split {
        env.insert(
            crate::env::ENV_RSC_SPLIT.to_owned(),
            if enabled { "1" } else { "0" }.to_owned(),
        );
    }
    if !args.rsc_client_specifiers.is_empty() {
        let mut merged = env
            .get(crate::env::ENV_RSC_CLIENT_SPECIFIERS)
            .map(|raw| crate::env::parse_rsc_client_specifiers(raw))
            .unwrap_or_default();
        merged.extend(
            args.rsc_client_specifiers
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        );
        let joined: Vec<&str> = merged.iter().map(String::as_str).collect();
        env.insert(
            crate::env::ENV_RSC_CLIENT_SPECIFIERS.to_owned(),
            joined.join("\n"),
        );
    }

    let request = DaemonRequest::RunManifest {
        manifest_path,
        cwd,
        test_main: args.test_main.clone(),
        assert_zero_witness_failures: args.assert_zero_witness_failures,
        env,
    };

    match transport::send_link_request(socket_path, &request) {
        Ok(DaemonResponse::LinkResult {
            exit_code,
            stderr,
            stdout,
        }) => DaemonAttempt::Handled {
            exit_code,
            stderr,
            stdout,
        },
        Ok(DaemonResponse::FallbackRequired { .. })
        | Ok(DaemonResponse::Pong { .. })
        | Ok(DaemonResponse::ShuttingDown)
        | Err(_) => DaemonAttempt::Fallback,
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mires_object::jir::hash::Hash128;

    use crate::item::{write_object, ItemKind, ItemMap, JsName, Linkage, ObjectIdentity};
    use crate::link::partition::cache::{
        CachedItem, CachedSynthesizedItem, PARTITION_CACHE_SCHEMA,
    };
    use crate::link::{test_jir_i32_object_items, TestJirFnKind, TestJirFnSpec};
    use crate::opts::{Opts, RuntimeDelivery};

    use super::*;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
    static SERVER_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn temp_dir(label: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mires_link_daemon_{label}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[cfg(unix)]
    fn short_socket_path(label: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!("mires-d-{label}-{}-{id}.sock", std::process::id());
        let candidate = std::env::temp_dir().join(&name);
        if candidate.as_os_str().len() <= 96 {
            candidate
        } else {
            PathBuf::from("/tmp").join(name)
        }
    }

    fn fn_item<'a>(
        name: &'a str,
        ret_val: i32,
        linkage: Linkage,
        debug_path: &'a str,
    ) -> TestJirFnSpec<'a> {
        TestJirFnSpec {
            name,
            kind: TestJirFnKind::Const(ret_val),
            linkage,
            debug_path,
            dts: None,
        }
    }

    fn build_object_bytes(
        crate_name: &str,
        specs: &[TestJirFnSpec<'_>],
        sources: &BTreeMap<String, String>,
    ) -> Vec<u8> {
        let (items, interns) = test_jir_i32_object_items(specs);
        write_object(
            &items,
            crate_name,
            &ObjectIdentity::default(),
            interns,
            sources,
        )
    }

    /// Packs `(member_name, bytes)` into a standard Unix `ar` archive readable by `object`.
    fn build_ar_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::from(&b"!<arch>\n"[..]);
        for &(name, data) in members {
            assert!(
                name.len() <= 16,
                "test archive member name too long: {name}"
            );
            let header = format!(
                "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
                name,
                "0",
                "0",
                "0",
                "100644",
                data.len()
            );
            assert_eq!(header.len(), 60);
            out.extend_from_slice(header.as_bytes());
            out.extend_from_slice(data);
            if data.len() % 2 == 1 {
                out.push(b'\n');
            }
        }
        out
    }

    fn sample_cached_partition(key: FullKey, js_len: usize) -> CachedPartition {
        CachedPartition {
            schema: PARTITION_CACHE_SCHEMA,
            key,
            items: vec![CachedItem {
                name: JsName::new("f$h1".to_owned()),
                js: "x".repeat(js_len),
                refs: Vec::new(),
                map: ItemMap::default(),
                dts: None,
                zombies: Vec::new(),
                bigints: Vec::new(),
                refs_changed: false,
                needs_box_sym_non_enum: false,
            }],
            uses_js_panic_error: false,
            has_non_std_str_prov_sink: false,
            direct_str_prov_demand: false,
            hoisted_consts: vec![CachedSynthesizedItem {
                name: JsName::new("$c1".to_owned()),
                kind: ItemKind::Const,
                js: "const $c1 = 1;\n".to_owned(),
                refs: Vec::new(),
                map: ItemMap::default(),
                debug_path: "const".to_owned(),
            }],
            declined_any: false,
            witnesses_recorded: 1,
            witnesses_failed: 0,
            spills_used: 0,
            uses_sentinel_err: false,
        }
    }

    #[test]
    fn frame_and_protocol_round_trip_and_reject_corrupt_streams() {
        // Pin exact Ping / Shutdown v2 payloads consumed by `cargo-mires`'s lightweight probe.
        assert_eq!(
            encode_request(&DaemonRequest::Ping).expect("encode ping"),
            vec![0x02, 0x00]
        );
        assert_eq!(
            encode_request(&DaemonRequest::Shutdown).expect("encode shutdown"),
            vec![0x02, 0x01]
        );

        let mut env = BTreeMap::new();
        env.insert("MIRES_CACHE_DIR".to_owned(), "/tmp/cache".to_owned());
        env.insert("MIRES_THREADS".to_owned(), "4".to_owned());
        let requests = [
            DaemonRequest::Ping,
            DaemonRequest::Shutdown,
            DaemonRequest::RunManifest {
                manifest_path: PathBuf::from("target").join("app.manifest"),
                cwd: Some(PathBuf::from("workspace")),
                test_main: Some("my_crate".to_owned()),
                assert_zero_witness_failures: Some(true),
                env,
            },
        ];

        for req in &requests {
            let payload = encode_request(req).expect("encode request");
            let mut wire = Vec::new();
            write_frame(&mut wire, &payload).expect("write frame");
            let read_back = read_frame(&mut Cursor::new(&wire)).expect("read frame");
            let decoded = decode_request(&read_back).expect("decode request");
            assert_eq!(&decoded, req);
        }

        let responses = [
            DaemonResponse::Pong {
                pid: 4242,
                cached_files: 12,
                cached_partitions: 34,
            },
            DaemonResponse::ShuttingDown,
            DaemonResponse::LinkResult {
                exit_code: 1,
                stderr: "error: demo\n".to_owned(),
                stdout: "console.log(1);\n".to_owned(),
            },
            DaemonResponse::FallbackRequired {
                reason: "env mismatch".to_owned(),
            },
        ];
        for resp in &responses {
            let payload = encode_response(resp).expect("encode response");
            let mut wire = Vec::new();
            write_frame(&mut wire, &payload).expect("write frame");
            let read_back = read_frame(&mut Cursor::new(&wire)).expect("read frame");
            let decoded = decode_response(&read_back).expect("decode response");
            assert_eq!(&decoded, resp);
        }

        // Zero-length frame must be rejected.
        let zero_frame = 0u32.to_le_bytes();
        assert!(read_frame(&mut Cursor::new(&zero_frame)).is_err());

        // Oversized length prefix must fail before allocating.
        let huge_frame = ((MAX_FRAME_BYTES as u32) + 1).to_le_bytes();
        assert!(read_frame(&mut Cursor::new(&huge_frame)).is_err());

        // Truncated frame must fail cleanly.
        let truncated = [10u8, 0, 0, 0, 1, 2, 3];
        assert!(read_frame(&mut Cursor::new(&truncated)).is_err());

        // Trailing bytes and wrong protocol version must fail closed.
        let mut trailing = encode_request(&DaemonRequest::Ping).expect("encode ping");
        trailing.push(0xFF);
        assert!(decode_request(&trailing).is_err());

        let mut bad_version = encode_request(&DaemonRequest::Ping).expect("encode ping");
        bad_version[0] = (DAEMON_PROTOCOL_VERSION as u8) + 1;
        assert!(decode_request(&bad_version).is_err());
    }

    #[test]
    fn parse_daemon_args_validates_socket_flag() {
        let s = |vals: &[&str]| vals.iter().map(|v| (*v).to_owned()).collect::<Vec<_>>();
        assert_eq!(
            parse_daemon_args(&s(&["--socket", "/tmp/a.sock"])),
            Ok(PathBuf::from("/tmp/a.sock"))
        );
        assert_eq!(
            parse_daemon_args(&s(&["--socket=/tmp/b.sock"])),
            Ok(PathBuf::from("/tmp/b.sock"))
        );
        assert!(parse_daemon_args(&s(&[])).is_err());
        assert!(parse_daemon_args(&s(&["--socket"])).is_err());
        assert!(parse_daemon_args(&s(&["--socket="])).is_err());
        assert!(parse_daemon_args(&s(&["--socket", "a", "--socket", "b"])).is_err());
        assert!(parse_daemon_args(&s(&["--unknown", "x"])).is_err());
    }

    #[test]
    fn object_file_cache_hits_invalidates_on_change_and_evicts_lru() {
        let dir = temp_dir("obj_cache");
        let obj_a = dir.join("a.o");
        let obj_b = dir.join("b.o");
        let rlib_c = dir.join("libdep.rlib");

        let mut sources = BTreeMap::new();
        sources.insert(
            "src/a.rs".to_owned(),
            "pub fn a() -> i32 { 1 }\n".to_owned(),
        );
        let bytes_a_v1 = build_object_bytes(
            "crate_a",
            &[fn_item(
                "a$h1",
                1,
                Linkage::exported(JsName::new("a".to_owned())),
                "crate_a::a",
            )],
            &sources,
        );
        let bytes_b = build_object_bytes(
            "crate_b",
            &[fn_item(
                "b$h1",
                2,
                Linkage::exported(JsName::new("b".to_owned())),
                "crate_b::b",
            )],
            &BTreeMap::new(),
        );
        let rlib_bytes = build_ar_archive(&[
            ("lib.rmeta", b"rustc metadata bytes"),
            ("cgu0.rcgu.o", &bytes_a_v1),
            ("cgu1.rcgu.o", &bytes_b),
        ]);

        fs::write(&obj_a, &bytes_a_v1).expect("write obj_a");
        fs::write(&obj_b, &bytes_b).expect("write obj_b");
        fs::write(&rlib_c, &rlib_bytes).expect("write rlib_c");

        let cache = ObjectFileCache::with_max_entries(2);
        assert!(cache.is_empty());

        // Cold load of `obj_a` without source maps -> miss, then warm hit with source maps.
        let first = cache
            .get_or_load_object(&obj_a, false)
            .expect("load obj_a")
            .expect("valid object");
        assert!(!cache.is_empty());
        assert_eq!(first.header().crate_name, "crate_a");
        assert_eq!(
            cache.stats(),
            CacheStats {
                entries: 1,
                hits: 0,
                misses: 1
            }
        );

        let second = cache
            .get_or_load_object(&obj_a, true)
            .expect("hit obj_a")
            .expect("valid object");
        assert!(Arc::ptr_eq(&first, &second), "expected in-RAM Arc hit");
        assert_eq!(second.sources().as_ref().expect("lazy sources"), &sources);
        assert_eq!(
            cache.stats(),
            CacheStats {
                entries: 1,
                hits: 1,
                misses: 1
            }
        );

        // Overwrite `obj_a` with different size/content -> stamp invalidates and reloads.
        let bytes_a_v2 = build_object_bytes(
            "crate_a",
            &[
                fn_item(
                    "a$h1",
                    10,
                    Linkage::exported(JsName::new("a".to_owned())),
                    "crate_a::a",
                ),
                fn_item("a$h2", 20, Linkage::internal(), "crate_a::helper"),
            ],
            &sources,
        );
        assert_ne!(bytes_a_v1.len(), bytes_a_v2.len());
        fs::write(&obj_a, &bytes_a_v2).expect("rewrite obj_a");

        let reloaded = cache
            .get_or_load_object(&obj_a, false)
            .expect("reload obj_a")
            .expect("valid object");
        assert!(!Arc::ptr_eq(&first, &reloaded));
        assert_eq!(reloaded.items().len(), 2);
        assert_eq!(
            cache.stats(),
            CacheStats {
                entries: 1,
                hits: 1,
                misses: 2
            }
        );

        // Load `rlib_c` -> preserves exact CGU member order and skips `lib.rmeta`.
        let rlib = cache.get_or_load_rlib(&rlib_c, true).expect("load rlib_c");
        assert_eq!(rlib.members.len(), 2);
        assert_eq!(rlib.members[0].member_name, "cgu0.rcgu.o");
        assert_eq!(
            rlib.members[0].label,
            format!("{}(cgu0.rcgu.o)", rlib_c.display())
        );
        assert_eq!(rlib.members[1].member_name, "cgu1.rcgu.o");
        assert_eq!(rlib.members[0].object.items()[0].name.as_str(), "a$h1");
        assert_eq!(rlib.members[1].object.items()[0].name.as_str(), "b$h1");
        let rlib_hit = cache.get_or_load_rlib(&rlib_c, false).expect("hit rlib_c");
        assert!(Arc::ptr_eq(&rlib, &rlib_hit));

        // Capacity is 2 (`obj_a` is older than `rlib_c`). Loading `obj_b` evicts `obj_a`.
        let _ = cache.get_or_load_object(&obj_b, false).expect("load obj_b");
        assert_eq!(cache.len(), 2);
        let rlib_still_cached = cache.get_or_load_rlib(&rlib_c, false).expect("rlib hit");
        assert!(Arc::ptr_eq(&rlib, &rlib_still_cached));

        // `obj_a` was evicted so loading it again is a miss with a new Arc.
        let after_evict = cache
            .get_or_load_object(&obj_a, false)
            .expect("reload evicted obj_a")
            .expect("valid object");
        assert!(!Arc::ptr_eq(&reloaded, &after_evict));

        // Non-mires file returns Ok(None) cleanly.
        let plain = dir.join("plain.o");
        fs::write(&plain, b"not a mires object").expect("write plain");
        assert!(cache
            .get_or_load_object(&plain, false)
            .expect("plain")
            .is_none());

        cache.clear();
        assert!(cache.is_empty());

        if fs::remove_dir_all(&dir).is_err() {
            // Best-effort temp cleanup in test.
        }
    }

    #[test]
    fn bounded_lru_handles_unit_and_weighted_eviction_replacement_and_predicates() {
        // 1. Unit-weight LRU eviction, recency refresh, predicate lookup, and removal.
        let mut unit: BoundedLru<&'static str, u32> = BoundedLru::new(2);
        assert!(unit.is_empty());
        assert!(unit.insert_unit("a", 1));
        assert!(unit.insert_unit("b", 2));
        assert_eq!(unit.len(), 2);
        assert_eq!(unit.total_weight(), 2);

        // Predicate miss does not refresh recency and counts as a miss.
        assert_eq!(unit.get_if(&"a", |&v| v == 99), None);
        assert_eq!(unit.hits(), 0);
        assert_eq!(unit.misses(), 1);

        // Touch `"a"` so `"b"` becomes least-recently-used.
        assert_eq!(unit.get(&"a"), Some(&1));
        assert_eq!(unit.hits(), 1);
        assert!(unit.insert_unit("c", 3));
        assert_eq!(unit.get(&"b"), None);
        assert_eq!(unit.get(&"a"), Some(&1));
        assert_eq!(unit.get(&"c"), Some(&3));

        // Removing an existing key frees its weight cleanly.
        assert_eq!(unit.remove(&"a"), Some(1));
        assert_eq!(unit.len(), 1);
        assert_eq!(unit.total_weight(), 1);

        // 2. Weighted eviction, in-place key replacement, oversized rejection, and zero budget.
        let mut weighted: BoundedLru<u32, &'static str> = BoundedLru::new(10);
        assert!(weighted.insert(1, "four", 4));
        assert!(weighted.insert(2, "five", 5));
        assert_eq!(weighted.total_weight(), 9);

        // Replacing key 1 with a smaller value updates total_weight without evicting key 2.
        assert!(weighted.insert(1, "two", 2));
        assert_eq!(weighted.total_weight(), 7);
        assert_eq!(weighted.get(&2), Some(&"five"));

        // Inserting weight 6 evicts key 1 (weight 2, oldest after touching 2) -> total 11 > 10 ->
        // evicts key 2 as well so total fits within budget (6 <= 10).
        assert!(weighted.insert(3, "six", 6));
        assert_eq!(weighted.len(), 1);
        assert_eq!(weighted.total_weight(), 6);
        assert_eq!(weighted.get(&3), Some(&"six"));

        // Oversized entry is rejected and removes any previous value under that key.
        assert!(!weighted.insert(3, "huge", 11));
        assert!(weighted.is_empty());
        assert_eq!(weighted.total_weight(), 0);

        // Zero-budget cache rejects all insertions cleanly.
        let mut zero: BoundedLru<u32, u32> = BoundedLru::new(0);
        assert!(!zero.insert_unit(1, 1));
        assert!(zero.is_empty());
    }

    #[test]
    fn partition_mem_cache_respects_budget_lru_and_fail_closed_rules() {
        let k1 = FullKey::from_hash(Hash128::of(b"part-1"));
        let k2 = FullKey::from_hash(Hash128::of(b"part-2"));
        let k3 = FullKey::from_hash(Hash128::of(b"part-3"));
        let c1 = ContentKey::from_hash(Hash128::of(b"content-1"));
        let sp2 = StrProvProgramKey::from_hash(Hash128::of(b"strprov-2"));

        let p1 = Arc::new(sample_cached_partition(k1, 100));
        let p2 = Arc::new(sample_cached_partition(k2, 100));
        let p3 = Arc::new(sample_cached_partition(k3, 100));
        let one_size = estimate_partition_bytes(&p1);

        // Budget fits two partitions, not three.
        let cache = PartitionMemCache::with_max_bytes(one_size * 2 + 16);
        assert!(cache.is_empty());
        cache.insert_partition(Arc::clone(&p1));
        cache.insert_partition(Arc::clone(&p2));
        assert!(!cache.is_empty());
        assert_eq!(cache.len(), 2);
        assert!(cache.total_bytes() <= one_size * 2 + 16);

        // Touch k1 so k2 becomes the oldest entry.
        let hit1 = cache.get_partition(k1).expect("k1 hit");
        assert!(Arc::ptr_eq(&hit1, &p1));

        // Inserting k3 must evict k2 and keep k1.
        cache.insert_partition(Arc::clone(&p3));
        assert_eq!(cache.len(), 2);
        assert!(cache.get_partition(k1).is_some());
        assert!(cache.get_partition(k2).is_none());
        assert!(cache.get_partition(k3).is_some());
        assert_eq!(
            cache.stats(),
            CacheStats {
                entries: 2,
                hits: 3,
                misses: 1,
            }
        );

        // Declined or witness-failed partitions must never enter the in-RAM cache.
        let declined_key = FullKey::from_hash(Hash128::of(b"declined"));
        let mut declined = sample_cached_partition(declined_key, 32);
        declined.declined_any = true;
        cache.insert_partition(Arc::new(declined));
        assert!(cache.get_partition(declined_key).is_none());

        let wf_key = FullKey::from_hash(Hash128::of(b"wf"));
        let mut witness_failed = sample_cached_partition(wf_key, 32);
        witness_failed.witnesses_failed = 1;
        cache.insert_partition(Arc::new(witness_failed));
        assert!(cache.get_partition(wf_key).is_none());

        // Meta & strprov hints round-trip cleanly with their typed keys.
        let meta = PartitionMeta {
            schema: PARTITION_CACHE_SCHEMA,
            content_key: c1,
            uses_js_panic_error: true,
            has_non_std_str_prov_sink: false,
            direct_str_prov_demand: false,
            uses_type_id: false,
            has_zero_arg_bool_or_tid: false,
        };
        cache.insert_meta(meta);
        assert_eq!(cache.get_meta(c1), Some(meta));

        let hint = ProgramStrProvHint {
            schema: PARTITION_CACHE_SCHEMA,
            key: sp2,
            fat_str: true,
        };
        cache.insert_strprov_hint(hint);
        assert_eq!(cache.get_strprov_hint(sp2), Some(hint));

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.total_bytes(), 0);
        assert!(cache.get_meta(c1).is_none());
        assert!(cache.get_strprov_hint(sp2).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_daemon_round_trips_ping_run_manifest_fallback_and_shutdown() {
        let _lock = SERVER_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = temp_dir("live_sock");
        let sock = short_socket_path("live");
        if sock.exists() {
            fs::remove_file(&sock).expect("remove stale test socket");
        }

        // Missing socket falls back cleanly.
        let dummy_args = ManifestCliArgs {
            manifest: dir.join("missing.manifest"),
            test_main: None,
            assert_zero_witness_failures: None,
            rsc_split: None,
            rsc_client_specifiers: Vec::new(),
        };
        assert_eq!(
            try_run_manifest_via_daemon(&sock, &dummy_args),
            DaemonAttempt::Fallback
        );

        // Stale non-listening socket file at `sock` must be cleaned up automatically on bind.
        fs::write(&sock, b"stale").expect("create stale socket placeholder");

        let server = transport::BoundDaemonServer::bind(&sock, Arc::new(LinkCaches::new()))
            .expect("bind daemon socket over stale file");
        let handle = std::thread::spawn(move || server.serve());

        // Binding a second daemon onto a live socket must fail closed with AddrInUse.
        let second_bind = transport::BoundDaemonServer::bind(&sock, Arc::new(LinkCaches::new()));
        assert!(
            second_bind.is_err(),
            "live socket must refuse duplicate bind"
        );

        // 1. Ping succeeds and reports current PID.
        assert_eq!(
            ping(&sock).expect("ping daemon"),
            DaemonResponse::Pong {
                pid: std::process::id(),
                cached_files: 0,
                cached_partitions: 0,
            }
        );

        // 2. Real RunManifest links a `.o` object into an output `.mjs` file.
        let obj_path = dir.join("demo.o");
        let out_path = dir.join("demo.mjs");
        let manifest_path = dir.join("demo.manifest");
        let obj_bytes = build_object_bytes(
            "demo",
            &[fn_item(
                "greet",
                42,
                Linkage::exported(JsName::new("greet".to_owned())),
                "demo::greet",
            )],
            &BTreeMap::new(),
        );
        fs::write(&obj_path, obj_bytes).expect("write demo.o");

        let manifest = Manifest {
            version: MANIFEST_VERSION,
            opts: Opts::default().with_runtime(RuntimeDelivery::Inline),
            crate_name: "demo".to_owned(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_path.clone()),
            rlibs: Vec::new(),
            objects: vec![obj_path],
            sources: Vec::new(),
        };
        let manifest_bytes = postcard::to_allocvec(&manifest).expect("encode manifest");
        fs::write(&manifest_path, manifest_bytes).expect("write manifest");

        let cli_args = ManifestCliArgs {
            manifest: manifest_path.clone(),
            test_main: None,
            assert_zero_witness_failures: None,
            rsc_split: None,
            rsc_client_specifiers: Vec::new(),
        };
        let attempt = try_run_manifest_via_daemon(&sock, &cli_args);
        assert_eq!(
            attempt,
            DaemonAttempt::Handled {
                exit_code: 0,
                stderr: String::new(),
                stdout: String::new(),
            }
        );
        let emitted = fs::read_to_string(&out_path).expect("read linked demo.mjs");
        assert!(
            emitted.contains("function greet("),
            "expected exported greet in linked output:\n{emitted}"
        );

        // 3. Missing manifest returns exit_code=1 with diagnostic stderr.
        match try_run_manifest_via_daemon(&sock, &dummy_args) {
            DaemonAttempt::Handled {
                exit_code, stderr, ..
            } => {
                assert_eq!(exit_code, 1);
                assert!(
                    stderr.contains("error: reading"),
                    "unexpected stderr: {stderr}"
                );
            }
            other => panic!("expected Handled error, got {other:?}"),
        }

        // 4. Stdout-only manifest triggers fail-closed FallbackRequired -> DaemonAttempt::Fallback.
        let stdout_manifest_path = dir.join("stdout.manifest");
        let stdout_manifest = Manifest {
            crate_type: "bin".to_owned(),
            output: None,
            rlibs: Vec::new(),
            ..manifest
        };
        fs::write(
            &stdout_manifest_path,
            postcard::to_allocvec(&stdout_manifest).expect("encode stdout manifest"),
        )
        .expect("write stdout manifest");
        assert_eq!(
            try_run_manifest_via_daemon(
                &sock,
                &ManifestCliArgs {
                    manifest: stdout_manifest_path,
                    test_main: None,
                    assert_zero_witness_failures: None,
                    rsc_split: None,
                    rsc_client_specifiers: Vec::new(),
                }
            ),
            DaemonAttempt::Fallback
        );

        // 5. Sticky env mismatch triggers FallbackRequired cleanly.
        let mut mismatched_env = collect_forwarded_env();
        mismatched_env.insert(
            "MIRES_JIR_PASSES".to_owned(),
            "__daemon_test_mismatch__".to_owned(),
        );
        let resp = transport::send_link_request(
            &sock,
            &DaemonRequest::RunManifest {
                manifest_path,
                cwd: None,
                test_main: None,
                assert_zero_witness_failures: None,
                env: mismatched_env,
            },
        )
        .expect("send mismatched sticky env request");
        assert!(matches!(resp, DaemonResponse::FallbackRequired { .. }));

        // 6. Shutdown exits server cleanly and removes socket file via RAII guard.
        assert_eq!(
            shutdown(&sock).expect("shutdown daemon"),
            DaemonResponse::ShuttingDown
        );
        handle
            .join()
            .expect("daemon thread panicked")
            .expect("daemon serve returned error");
        assert!(
            !sock.exists(),
            "socket file `{}` should be removed on shutdown",
            sock.display()
        );

        if fs::remove_dir_all(&dir).is_err() {
            // Best-effort temp cleanup in test.
        }
    }

    #[test]
    fn daemon_env_partition_covers_every_env_knob_and_rejects_sticky_mismatches() {
        let per_link: std::collections::BTreeSet<EnvKnob> = per_link_knobs().collect();
        let sticky: std::collections::BTreeSet<EnvKnob> = sticky_knobs().collect();
        assert!(
            per_link.is_disjoint(&sticky),
            "PerLink and ProcessSticky sets must be disjoint"
        );
        assert_eq!(
            per_link.len() + sticky.len(),
            EnvKnob::ALL.len(),
            "every EnvKnob must belong to either PerLink or ProcessSticky"
        );
        for knob in [
            EnvKnob::ODebugFunc,
            EnvKnob::StrProvDebug,
            EnvKnob::ExplainRepr,
            EnvKnob::ThinLto,
            EnvKnob::World2Raw,
            EnvKnob::Utf16Str,
            EnvKnob::HostStr,
            EnvKnob::DiagFormat,
        ] {
            assert!(per_link.contains(&knob), "{knob} must be PerLink");
        }
        for knob in [
            EnvKnob::DisableRcCell,
            EnvKnob::DynamicWitness,
            EnvKnob::FlatI64ArrayDebug,
            EnvKnob::JirPasses,
            EnvKnob::Threads,
        ] {
            assert!(sticky.contains(&knob), "{knob} must be ProcessSticky");
        }

        let processor = DaemonProcessor::new(Arc::new(LinkCaches::new()));
        for knob in [
            EnvKnob::DisableRcCell,
            EnvKnob::DynamicWitness,
            EnvKnob::FlatI64ArrayDebug,
        ] {
            let mut env = processor.startup_sticky_env.clone();
            env.insert(knob.name().to_owned(), "__daemon_sticky_probe__".to_owned());
            let (resp, shutdown_flag) = processor.handle(DaemonRequest::RunManifest {
                manifest_path: PathBuf::from("unused.manifest"),
                cwd: None,
                test_main: None,
                assert_zero_witness_failures: None,
                env,
            });
            assert!(!shutdown_flag);
            assert!(
                matches!(resp, DaemonResponse::FallbackRequired { .. }),
                "sticky mismatch on {knob} must return FallbackRequired, got {resp:?}"
            );
        }
    }

    #[test]
    fn daemon_processor_forwards_rsc_split_per_request_without_protocol_bump() {
        let dir = temp_dir("rsc_split_daemon");
        let obj_path = dir.join("mixed.o");
        let out_path = dir.join("mixed.mjs");
        let manifest_path = dir.join("mixed.manifest");

        let react_imp = mires_object::item::JsItem {
            name: JsName::new("$__ext_jsx".to_owned()),
            kind: ItemKind::Import,
            payload: mires_object::item::JsItemPayload::Synthesized(
                mires_object::item::SynthesizedItem::ExternImport {
                    exported_name: "jsx".to_owned(),
                    module: "react/jsx-runtime".to_owned(),
                },
            ),
            refs: std::collections::BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::fixed(JsName::new("$__ext_jsx".to_owned())),
            debug_path: "react/jsx-runtime".to_owned(),
            dts: None,
            allocator_provider: Default::default(),
        };
        let (mut jir_items, interns) = test_jir_i32_object_items(&[
            TestJirFnSpec {
                name: "computeTax",
                kind: TestJirFnKind::Const(42),
                linkage: Linkage::exported(JsName::new("computeTax".to_owned())),
                debug_path: "mixed::compute_tax",
                dts: None,
            },
            TestJirFnSpec {
                name: "CounterPanel",
                kind: TestJirFnKind::Const(7),
                linkage: Linkage::exported(JsName::new("CounterPanel".to_owned())),
                debug_path: "mixed::CounterPanel",
                dts: None,
            },
        ]);
        jir_items
            .iter_mut()
            .find(|it| it.name.as_str() == "CounterPanel")
            .unwrap()
            .refs
            .insert(JsName::new("$__ext_jsx".to_owned()));
        jir_items.insert(0, react_imp);

        let obj_bytes = write_object(
            &jir_items,
            "mixed",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        fs::write(&obj_path, obj_bytes).expect("write mixed.o");

        let manifest = Manifest {
            version: MANIFEST_VERSION,
            opts: Opts::default()
                .with_chunk_ext(crate::opts::ChunkExt::Mjs)
                .with_runtime(RuntimeDelivery::None),
            crate_name: "mixed".to_owned(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_path.clone()),
            rlibs: Vec::new(),
            objects: vec![obj_path],
            sources: Vec::new(),
        };
        fs::write(
            &manifest_path,
            postcard::to_allocvec(&manifest).expect("encode manifest"),
        )
        .expect("write manifest");

        let processor = DaemonProcessor::new(Arc::new(LinkCaches::new()));
        let mut env = processor.startup_sticky_env.clone();
        env.insert(crate::env::ENV_RSC_SPLIT.to_owned(), "1".to_owned());

        let (resp, should_shutdown) = processor.handle(DaemonRequest::RunManifest {
            manifest_path,
            cwd: None,
            test_main: None,
            assert_zero_witness_failures: None,
            env,
        });
        assert!(!should_shutdown);
        assert_eq!(
            resp,
            DaemonResponse::LinkResult {
                exit_code: 0,
                stderr: String::new(),
                stdout: String::new(),
            }
        );

        let barrel = fs::read_to_string(&out_path).expect("read barrel");
        assert!(!barrel.starts_with("\"use client\""));
        assert!(
            barrel.contains("export { CounterPanel } from \"./mixed.client.mjs\";"),
            "expected RSC re-export from daemon link:\n{barrel}"
        );
        let client = fs::read_to_string(dir.join("mixed.client.mjs")).expect("read client chunk");
        assert!(
            client.starts_with("\"use client\";\n"),
            "expected use client directive on client chunk:\n{client}"
        );

        // Also verify file-backed `MIRES_RSC_CLIENT_SPECIFIERS_FILE` with 500 entries works via daemon.
        let spec_file = dir.join("rsc-specifiers-500.txt");
        let mut lines: Vec<String> = (0..500)
            .map(|i| format!("./components/c_{i:03}.tsx"))
            .collect();
        lines.push("./local/store.tsx".to_owned());
        fs::write(&spec_file, lines.join("\n")).expect("write spec file");

        let mut env_file = processor.startup_sticky_env.clone();
        env_file.insert(crate::env::ENV_RSC_SPLIT.to_owned(), "1".to_owned());
        env_file.insert(
            crate::env::ENV_RSC_CLIENT_SPECIFIERS_FILE.to_owned(),
            spec_file.to_string_lossy().into_owned(),
        );
        let (resp2, _) = processor.handle(DaemonRequest::RunManifest {
            manifest_path: dir.join("mixed.manifest"),
            cwd: Some(dir.clone()),
            test_main: None,
            assert_zero_witness_failures: None,
            env: env_file,
        });
        assert_eq!(
            resp2,
            DaemonResponse::LinkResult {
                exit_code: 0,
                stderr: String::new(),
                stdout: String::new(),
            }
        );

        if fs::remove_dir_all(&dir).is_err() {
            // Best-effort cleanup.
        }
    }
}
