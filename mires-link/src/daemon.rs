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

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use mires_config::{EnvKnob, EnvScope};
use mires_object::jir::hash::Hash128;
use mires_object::manifest::{Manifest, MANIFEST_VERSION};

use crate::item::{
    extract_rlib_mires_members, read_object_shared_lazy, Header, JsName, LinkItem, RawRlibMember,
    ReadObject, RlibReadError,
};
use crate::link::partition::cache::{
    CachedPartition, ContentKey, FullKey, PartitionMeta, ProgramB1Key, ProgramB1Meta,
    ProgramStrProvHint, StrProvProgramKey,
};
use crate::link::partition::CguPartitionMap;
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
pub(crate) const DEFAULT_MAX_OBJECT_FILES: usize = 1024;

/// Default total memory budget (512 MiB) for lowered partitions held in [`PartitionMemCache`].
pub(crate) const DEFAULT_MAX_PARTITION_MEM_BYTES: usize = 512 * 1024 * 1024;

/// Maximum number of pre-deduped `.rlib` base snapshots held in [`RlibBaseCache`].
const MAX_RLIB_BASE_ENTRIES: usize = 2;

/// Maximum number of compact [`PartitionMeta`] sidecars retained in [`PartitionMemCache`].
const MAX_PARTITION_META_ENTRIES: usize = 4096;

/// Maximum number of whole-program [`ProgramStrProvHint`] entries retained in [`PartitionMemCache`].
const MAX_STRPROV_HINT_ENTRIES: usize = 1024;

/// Maximum number of whole-program [`ProgramB1Meta`] sidecars retained in [`PartitionMemCache`].
const MAX_B1_META_ENTRIES: usize = 256;

/// Maximum number of written `dev_esm` `.parts/*.mjs` file stamps retained in [`DevEsmWrittenCache`].
const MAX_DEV_ESM_WRITTEN_ENTRIES: usize = 8192;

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
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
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
        let backing: Arc<[u8]> = Arc::from(bytes);
        let len = backing.len();
        let parsed = match read_object_shared_lazy(backing, 0..len) {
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
    let raw_members: Vec<RawRlibMember> =
        extract_rlib_mires_members(path).map_err(|err| match err {
            RlibReadError::Io(io_err) => format!("error reading `{}`: {io_err}", path.display()),
            RlibReadError::Archive(msg) => {
                format!("`{}` is not a readable archive: {msg}", path.display())
            }
            RlibReadError::Object { member, error } => {
                format!("`{}`, member `{member}`: {error}", path.display())
            }
        })?;

    enum DecodedSlot {
        Skipped,
        Member(CachedRlibMember),
        Error(String),
    }

    let decode_one = |raw: &RawRlibMember| {
        let len = raw.bytes.len();
        match read_object_shared_lazy(Arc::clone(&raw.bytes), 0..len) {
            Ok(Some(read)) => {
                let object = CachedObject::new(Arc::new(read));
                if collect_sources {
                    let _preloaded = object.sources();
                }
                DecodedSlot::Member(CachedRlibMember {
                    member_name: raw.name.clone(),
                    label: format!("{}({})", path.display(), raw.name),
                    object,
                })
            }
            Ok(None) => DecodedSlot::Skipped,
            Err(err) => DecodedSlot::Error(format!(
                "`{}`, member `{}`: {err}",
                path.display(),
                raw.name
            )),
        }
    };

    let decoded_in_order: Vec<DecodedSlot> = if crate::par::num_threads() > 1
        && raw_members.len() > 1
    {
        let mut order: Vec<usize> = (0..raw_members.len()).collect();
        order.sort_by(|&a, &b| {
            raw_members[b]
                .bytes
                .len()
                .cmp(&raw_members[a].bytes.len())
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
    b1_metas: BoundedLru<ProgramB1Key, ProgramB1Meta>,
}

impl PartitionMemInner {
    fn new(max_bytes: usize) -> Self {
        Self {
            parts: BoundedLru::new(max_bytes),
            metas: BoundedLru::new(MAX_PARTITION_META_ENTRIES),
            strprov_hints: BoundedLru::new(MAX_STRPROV_HINT_ENTRIES),
            b1_metas: BoundedLru::new(MAX_B1_META_ENTRIES),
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
        for member in &item.lex_facts.rt_members {
            total = total.saturating_add(member.len() + std::mem::size_of_val(member));
        }
        for member in &item.lex_facts.unknown_rt_members {
            total = total.saturating_add(member.len() + std::mem::size_of_val(member));
        }
        for mutated in &item.lex_facts.mutated_refs {
            total = total.saturating_add(mutated.as_str().len() + std::mem::size_of_val(mutated));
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
        for member in &synth.lex_facts.rt_members {
            total = total.saturating_add(member.len() + std::mem::size_of_val(member));
        }
        for member in &synth.lex_facts.unknown_rt_members {
            total = total.saturating_add(member.len() + std::mem::size_of_val(member));
        }
        for mutated in &synth.lex_facts.mutated_refs {
            total = total.saturating_add(mutated.as_str().len() + std::mem::size_of_val(mutated));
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

    pub(crate) fn get_b1_meta(&self, key: ProgramB1Key) -> Option<ProgramB1Meta> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .b1_metas
            .get(&key)
            .cloned()
    }

    pub(crate) fn insert_b1_meta(&self, meta: ProgramB1Meta) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .b1_metas
            .insert_unit(meta.key, meta);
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
        guard.b1_metas.clear();
    }
}

/// Stamp-validated in-RAM cache mapping written `dev_esm` `.parts/*.mjs` paths to their last
/// verified `(FileStamp, Hash128)` so warm daemon rebuilds skip opening and reading unchanged
/// partition files while failing closed on any `stat` mismatch or external edit.
#[derive(Debug)]
pub(crate) struct DevEsmWrittenCache {
    inner: Mutex<BoundedLru<PathBuf, (FileStamp, Hash128)>>,
}

impl Default for DevEsmWrittenCache {
    fn default() -> Self {
        Self::new()
    }
}

impl DevEsmWrittenCache {
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(BoundedLru::new(MAX_DEV_ESM_WRITTEN_ENTRIES)),
        }
    }

    pub(crate) fn matches_disk_stamp(
        &self,
        path: &Path,
        stamp: FileStamp,
        digest: Hash128,
    ) -> bool {
        let key = normalize_cache_key(path);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .get_if(&key, |&(cached_stamp, cached_digest)| {
                cached_stamp == stamp && cached_digest == digest
            })
            .is_some()
    }

    pub(crate) fn record(&self, path: &Path, stamp: FileStamp, digest: Hash128) {
        let key = normalize_cache_key(path);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert_unit(key, (stamp, digest));
    }

    pub(crate) fn remove(&self, path: &Path) {
        let key = normalize_cache_key(path);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = guard.remove(&key);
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
}

/// Deterministic lookup key for a pre-deduped `.rlib` base snapshot in [`RlibBaseCache`].
///
/// Captures the exact ordered `(normalized_path, FileStamp)` list of all `.rlib` inputs plus every
/// option affecting `.rlib` linkage demotion or S7 source loading.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct RlibBaseKey {
    pub(crate) rlibs: Vec<(PathBuf, FileStamp)>,
    pub(crate) reexport_crates: Vec<String>,
    pub(crate) roots: Vec<String>,
    pub(crate) test_main: Option<String>,
    pub(crate) collect_sources: bool,
}

impl RlibBaseKey {
    pub(crate) fn from_inputs(
        rlibs: &[PathBuf],
        reexport_crates: &[String],
        roots: &[String],
        test_main: Option<&str>,
        collect_sources: bool,
    ) -> Option<Self> {
        if rlibs.is_empty() {
            return None;
        }
        let mut stamped = Vec::with_capacity(rlibs.len());
        for path in rlibs {
            let stamp = FileStamp::from_path(path).ok()?;
            stamped.push((normalize_cache_key(path), stamp));
        }
        Some(Self {
            rlibs: stamped,
            reexport_crates: reexport_crates.to_vec(),
            roots: roots.to_vec(),
            test_main: test_main.map(str::to_owned),
            collect_sources,
        })
    }
}

/// Pre-deduped, linkage-processed `.rlib` snapshot reused across incremental daemon links when all
/// `.rlib` archive stamps and linkage options are unchanged.
#[derive(Debug)]
pub(crate) struct CachedRlibBase {
    /// Sorted ascending by `JsName`, carrying each winner's source stability rank (`>= 1`).
    pub(crate) items: Vec<(JsName, LinkItem, u32)>,
    /// First `.rlib` member header (all members were verified compatible via `merge_headers`).
    pub(crate) first_header: Option<(String, Header)>,
    /// CGU partition buckets registered from all `.rlib` members.
    pub(crate) cgu_map: CguPartitionMap,
    /// Merged S7 source texts across all `.rlib` members (empty when `!collect_sources`).
    pub(crate) sources: BTreeMap<String, String>,
    /// Dependency crates whose `#[js_export]` items were demoted.
    pub(crate) demoted_js_export_crates: BTreeSet<String>,
    /// Whether any `.rlib` item retained `Linkage::is_exported()`.
    pub(crate) has_any_export: bool,
}

/// Bounded in-RAM LRU cache holding the most recent pre-deduped `.rlib` base snapshots.
#[derive(Debug)]
pub(crate) struct RlibBaseCache {
    inner: Mutex<BoundedLru<RlibBaseKey, Arc<CachedRlibBase>>>,
}

impl Default for RlibBaseCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RlibBaseCache {
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(BoundedLru::new(MAX_RLIB_BASE_ENTRIES)),
        }
    }

    pub(crate) fn get(&self, key: &RlibBaseKey) -> Option<Arc<CachedRlibBase>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(key)
            .map(Arc::clone)
    }

    pub(crate) fn insert(&self, key: RlibBaseKey, base: Arc<CachedRlibBase>) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert_unit(key, base);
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
}

/// Combined in-RAM caches threaded explicitly into link invocations (owned by a running daemon).
#[derive(Debug)]
pub(crate) struct LinkCaches {
    pub(crate) objects: ObjectFileCache,
    pub(crate) partitions: Arc<PartitionMemCache>,
    pub(crate) dev_esm_written: DevEsmWrittenCache,
    pub(crate) rlib_bases: RlibBaseCache,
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
            dev_esm_written: DevEsmWrittenCache::new(),
            rlib_bases: RlibBaseCache::new(),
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
    pub idle_timeout_secs: Option<u64>,
}

fn parse_idle_timeout_value(raw: &str) -> Result<u64, String> {
    if raw.is_empty() {
        return Err("`--idle-timeout` requires a positive integer number of seconds".to_owned());
    }
    let secs = raw.parse::<u64>().map_err(|_| {
        format!("invalid `--idle-timeout` value `{raw}`: expected positive integer seconds")
    })?;
    if secs == 0 {
        return Err("`--idle-timeout` must be greater than 0".to_owned());
    }
    Ok(secs)
}

/// Parses CLI arguments following `--daemon` (`--socket <path>`, optional `--watch-parent-stdin`,
/// optional `--idle-timeout <secs>`).
pub fn parse_daemon_config(args: &[String]) -> Result<DaemonCliConfig, String> {
    let mut socket: Option<PathBuf> = None;
    let mut watch_parent_stdin = false;
    let mut idle_timeout_secs: Option<u64> = None;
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
        } else if let Some(inline) = arg.strip_prefix("--idle-timeout=") {
            if idle_timeout_secs.is_some() {
                return Err("`--idle-timeout` was given more than once".to_owned());
            }
            idle_timeout_secs = Some(parse_idle_timeout_value(inline)?);
        } else if arg == "--idle-timeout" {
            if idle_timeout_secs.is_some() {
                return Err("`--idle-timeout` was given more than once".to_owned());
            }
            i += 1;
            let Some(value) = args.get(i) else {
                return Err("`--idle-timeout` requires a value in seconds".to_owned());
            };
            idle_timeout_secs = Some(parse_idle_timeout_value(value)?);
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
        idle_timeout_secs,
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
        // Keep `profile::ENABLED_STATE` in sync with the restored daemon environment.
        crate::profile::refresh_from_env();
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

        for &knob in EnvKnob::ALL {
            if knob.writes_unbuffered_stderr() {
                let key = knob.name();
                if env
                    .get(key)
                    .is_some_and(|raw| crate::env::is_truthy_or_selector(raw))
                {
                    return DaemonResponse::FallbackRequired {
                        reason: format!("stderr-tracing env `{key}` executes locally"),
                    };
                }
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

        let _env_guard = ScopedEnvGuard::apply(env);
        let _strict_guard = crate::StrictZeroFailuresGuard::scoped(effective_strict);
        let (errors, captured_stderr) =
            crate::link::run_for_daemon(&manifest, test_main_sym.as_deref(), &self.caches);

        DaemonResponse::LinkResult {
            exit_code: u8::from(errors > 0),
            stderr: captured_stderr,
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
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;

    use super::{
        decode_request, decode_response, encode_request, encode_response, read_frame, write_frame,
        DaemonProcessor, DaemonRequest, DaemonResponse, LinkCaches,
    };

    const CONTROL_IO_TIMEOUT: Duration = Duration::from_secs(2);

    fn socket_dev_ino(path: &Path) -> Option<(u64, u64)> {
        let meta = fs::symlink_metadata(path).ok()?;
        Some((meta.dev(), meta.ino()))
    }

    struct SocketFileGuard {
        path: PathBuf,
        dev_ino: Option<(u64, u64)>,
    }

    impl Drop for SocketFileGuard {
        fn drop(&mut self) {
            // Only remove the socket path if it still refers to the exact inode we bound so an
            // exiting daemon can never unlink a newer daemon's live socket.
            if let Some(expected) = self.dev_ino {
                if socket_dev_ino(&self.path) != Some(expected) {
                    return;
                }
            }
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
                match send_request_with_timeout(
                    socket_path,
                    &DaemonRequest::Ping,
                    Some(Duration::from_millis(250)),
                ) {
                    Ok(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::AddrInUse,
                            format!(
                                "daemon socket `{}` is already in use by a live process",
                                socket_path.display()
                            ),
                        ));
                    }
                    Err(err)
                        if matches!(
                            err.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::AddrInUse,
                            format!(
                                "daemon socket `{}` is busy serving another link",
                                socket_path.display()
                            ),
                        ));
                    }
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                    Err(_) => {
                        if let Err(rm_err) = fs::remove_file(socket_path) {
                            if rm_err.kind() != io::ErrorKind::NotFound {
                                return Err(rm_err);
                            }
                        }
                    }
                }
            }

            let listener = UnixListener::bind(socket_path)?;
            if fs::set_permissions(socket_path, fs::Permissions::from_mode(0o600)).is_err() {
                // Best-effort owner-only permissions on Unix sockets.
            }
            let dev_ino = socket_dev_ino(socket_path);
            Ok(Self {
                listener,
                processor: DaemonProcessor::new(caches),
                _socket_guard: SocketFileGuard {
                    path: socket_path.to_path_buf(),
                    dev_ino,
                },
            })
        }

        #[cfg(test)]
        pub(crate) fn serve(self) -> io::Result<()> {
            self.serve_with_idle_timeout(None)
        }

        pub(crate) fn serve_with_idle_timeout(
            self,
            idle_timeout: Option<Duration>,
        ) -> io::Result<()> {
            if idle_timeout.is_some() {
                self.listener.set_nonblocking(true)?;
            }
            let mut last_activity = std::time::Instant::now();
            loop {
                let mut stream = match self.listener.accept() {
                    Ok((stream, _)) => {
                        // On macOS/BSD, accepted streams inherit `O_NONBLOCK` from a non-blocking
                        // listener; switch the client stream back to blocking I/O immediately.
                        if idle_timeout.is_some() {
                            stream.set_nonblocking(false)?;
                        }
                        stream
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        if let Some(limit) = idle_timeout {
                            let elapsed = last_activity.elapsed();
                            if elapsed >= limit {
                                break;
                            }
                            let remaining = limit.saturating_sub(elapsed);
                            std::thread::sleep(Duration::from_millis(50).min(remaining));
                        }
                        continue;
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err),
                };
                let frame = match read_frame(&mut stream) {
                    Ok(frame) => frame,
                    Err(_) => {
                        last_activity = std::time::Instant::now();
                        continue;
                    }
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
                        last_activity = std::time::Instant::now();
                        continue;
                    }
                };
                let (response, shutdown) = self.processor.handle(request);
                if let Ok(encoded) = encode_response(&response) {
                    if write_frame(&mut stream, &encoded).is_err() {
                        // Client disconnected before reading response.
                    }
                }
                last_activity = std::time::Instant::now();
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

    pub(super) fn serve_daemon(
        socket_path: &Path,
        idle_timeout: Option<Duration>,
    ) -> io::Result<()> {
        let server = BoundDaemonServer::bind(socket_path, Arc::new(LinkCaches::new()))?;
        server.serve_with_idle_timeout(idle_timeout)
    }
}

#[cfg(not(unix))]
mod transport {
    use std::io;
    use std::path::Path;
    use std::time::Duration;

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

    pub(super) fn serve_daemon(
        _socket_path: &Path,
        _idle_timeout: Option<Duration>,
    ) -> io::Result<()> {
        Err(unsupported())
    }
}

/// Runs `mires-link --daemon --socket <path>` until a [`DaemonRequest::Shutdown`] arrives.
pub fn run_daemon_server(socket_path: &Path) -> ExitCode {
    run_daemon_server_with_config(&DaemonCliConfig {
        socket_path: socket_path.to_path_buf(),
        watch_parent_stdin: false,
        idle_timeout_secs: None,
    })
}

/// Runs `mires-link --daemon` with optional parent-stdin EOF shutdown monitoring and idle timeout
/// so Ctrl-C, `SIGTERM`, `SIGKILL`, or idle periods never leave orphaned daemons or sockets.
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
    match transport::serve_daemon(
        &config.socket_path,
        config.idle_timeout_secs.map(Duration::from_secs),
    ) {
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

    let request = DaemonRequest::RunManifest {
        manifest_path,
        cwd,
        test_main: args.test_main.clone(),
        assert_zero_witness_failures: args.assert_zero_witness_failures,
        env: collect_forwarded_env(),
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
                lex_facts: crate::link::partition::cache::ItemLexFacts::default(),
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
                lex_facts: crate::link::partition::cache::ItemLexFacts::default(),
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

        assert_eq!(
            parse_daemon_config(&s(&[
                "--socket",
                "/tmp/a.sock",
                "--watch-parent-stdin",
                "--idle-timeout",
                "30"
            ])),
            Ok(DaemonCliConfig {
                socket_path: PathBuf::from("/tmp/a.sock"),
                watch_parent_stdin: true,
                idle_timeout_secs: Some(30),
            })
        );
        assert_eq!(
            parse_daemon_config(&s(&["--socket=/tmp/b.sock", "--idle-timeout=120"])),
            Ok(DaemonCliConfig {
                socket_path: PathBuf::from("/tmp/b.sock"),
                watch_parent_stdin: false,
                idle_timeout_secs: Some(120),
            })
        );
        assert!(parse_daemon_config(&s(&["--socket", "a", "--idle-timeout", "0"])).is_err());
        assert!(parse_daemon_config(&s(&["--socket", "a", "--idle-timeout=0"])).is_err());
        assert!(parse_daemon_config(&s(&["--socket", "a", "--idle-timeout=abc"])).is_err());
        assert!(parse_daemon_config(&s(&["--socket", "a", "--idle-timeout"])).is_err());
        assert!(parse_daemon_config(&s(&["--socket", "a", "--idle-timeout="])).is_err());
        assert!(parse_daemon_config(&s(&[
            "--socket",
            "a",
            "--idle-timeout",
            "10",
            "--idle-timeout=20"
        ]))
        .is_err());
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

        let b1_key = ProgramB1Key::from_hash(Hash128::of(b"b1-mem-1"));
        let b1_meta = ProgramB1Meta {
            schema: PARTITION_CACHE_SCHEMA,
            key: b1_key,
            str_region_digest: Hash128::of(b"region-1"),
            host_str_mode: crate::link::partition::cache::CachedHostStrMode::WholeProgram,
            byte_views: crate::analysis::byte_views::ByteViewPlan::DirectInline,
            heap_facade: crate::analysis::heap::HeapB1FacadeSnapshot::default(),
            react_report: None,
            extra_needs_box_sym_non_enum: false,
            extra_items: Vec::new(),
            extra_bigints: Vec::new(),
            extra_witnesses_recorded: 2,
        };
        cache.insert_b1_meta(b1_meta.clone());
        assert_eq!(cache.get_b1_meta(b1_key), Some(b1_meta));

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.total_bytes(), 0);
        assert!(cache.get_meta(c1).is_none());
        assert!(cache.get_strprov_hint(sp2).is_none());
        assert!(cache.get_b1_meta(b1_key).is_none());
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
            EnvKnob::CostProfile,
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

    #[cfg(unix)]
    #[test]
    fn unix_socket_daemon_exits_cleanly_after_idle_timeout() {
        let _lock = SERVER_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sock = short_socket_path("idle");
        if sock.exists() {
            fs::remove_file(&sock).expect("remove stale test socket");
        }

        let server = transport::BoundDaemonServer::bind(&sock, Arc::new(LinkCaches::new()))
            .expect("bind idle-timeout daemon socket");
        let started = std::time::Instant::now();
        let handle = std::thread::spawn(move || {
            server.serve_with_idle_timeout(Some(Duration::from_secs(1)))
        });

        // A ping works on the non-blocking listener and resets the idle timer.
        assert!(matches!(
            ping(&sock).expect("ping idle daemon"),
            DaemonResponse::Pong { .. }
        ));

        handle
            .join()
            .expect("idle daemon thread panicked")
            .expect("idle daemon exited with error");
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_millis(900),
            "daemon exited prematurely after {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "daemon took too long to exit after idle timeout: {elapsed:?}"
        );
        assert!(
            !sock.exists(),
            "socket file `{}` should be removed after idle exit",
            sock.display()
        );
    }

    #[test]
    fn daemon_per_link_cost_profile_and_rlib_base_cache_match_uncached_link() {
        let _lock = SERVER_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = temp_dir("rlib_base_and_profile");
        let obj_leaf = dir.join("leaf.o");
        let rlib_a = dir.join("libdep_a.rlib");
        let rlib_b = dir.join("libdep_b.rlib");
        let out_daemon = dir.join("daemon_out.mjs");
        let out_uncached = dir.join("uncached_out.mjs");
        let manifest_path = dir.join("app.manifest");

        let leaf_bytes = build_object_bytes(
            "leaf_app",
            &[
                fn_item(
                    "shared_helper$h1",
                    100,
                    Linkage::internal(),
                    "dep_a::shared_helper",
                ),
                fn_item(
                    "entry",
                    7,
                    Linkage::exported(JsName::new("entry".to_owned())),
                    "leaf_app::entry",
                ),
            ],
            &BTreeMap::new(),
        );
        let dep_a_v1_obj = build_object_bytes(
            "dep_a",
            &[fn_item(
                "shared_helper$h1",
                100,
                Linkage::internal(),
                "dep_a::shared_helper",
            )],
            &BTreeMap::new(),
        );
        let dep_b_obj = build_object_bytes(
            "dep_b",
            &[fn_item(
                "dep_b_fn$h2",
                55,
                Linkage::exported(JsName::new("dep_b_fn$h2".to_owned())),
                "dep_b::dep_b_fn",
            )],
            &BTreeMap::new(),
        );

        fs::write(&obj_leaf, &leaf_bytes).expect("write leaf.o");
        fs::write(&rlib_a, build_ar_archive(&[("cgu0.rcgu.o", &dep_a_v1_obj)])).expect("write a");
        fs::write(&rlib_b, build_ar_archive(&[("cgu0.rcgu.o", &dep_b_obj)])).expect("write b");

        let daemon_manifest = Manifest {
            version: MANIFEST_VERSION,
            opts: Opts::default().with_runtime(RuntimeDelivery::Inline),
            crate_name: "leaf_app".to_owned(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_daemon.clone()),
            rlibs: vec![rlib_a.clone(), rlib_b],
            objects: vec![obj_leaf],
            sources: Vec::new(),
        };
        let uncached_manifest = Manifest {
            output: Some(out_uncached.clone()),
            ..daemon_manifest.clone()
        };
        fs::write(
            &manifest_path,
            postcard::to_allocvec(&daemon_manifest).expect("encode manifest"),
        )
        .expect("write manifest");

        let caches = Arc::new(LinkCaches::new());
        let processor = DaemonProcessor::new(Arc::clone(&caches));

        // 1. Unprofiled cold link: populates rlib_bases cache, returns empty stderr, bit-identical
        //    to uncached `crate::link::run`.
        let mut env_off = processor.startup_sticky_env.clone();
        env_off.remove(EnvKnob::CostProfile.name());
        let (resp1, _) = processor.handle(DaemonRequest::RunManifest {
            manifest_path: manifest_path.clone(),
            cwd: None,
            test_main: None,
            assert_zero_witness_failures: None,
            env: env_off.clone(),
        });
        assert_eq!(
            resp1,
            DaemonResponse::LinkResult {
                exit_code: 0,
                stderr: String::new(),
                stdout: String::new(),
            }
        );
        assert_eq!(
            caches.rlib_bases.stats(),
            CacheStats {
                entries: 1,
                hits: 0,
                misses: 1
            }
        );
        assert_eq!(crate::link::run(&uncached_manifest), 0);
        assert_eq!(
            fs::read_to_string(&out_daemon).expect("daemon out"),
            fs::read_to_string(&out_uncached).expect("uncached out")
        );

        // 2. Profiled warm link (`MIRES_COST_PROFILE=1`): hits `rlib_bases` cache AND returns
        //    per-link cost profile lines in `stderr` without failing closed to fallback.
        let mut env_on = env_off.clone();
        env_on.insert(EnvKnob::CostProfile.name().to_owned(), "1".to_owned());
        let (resp2, _) = processor.handle(DaemonRequest::RunManifest {
            manifest_path: manifest_path.clone(),
            cwd: None,
            test_main: None,
            assert_zero_witness_failures: None,
            env: env_on,
        });
        match resp2 {
            DaemonResponse::LinkResult {
                exit_code, stderr, ..
            } => {
                assert_eq!(exit_code, 0);
                assert!(
                    stderr.contains("mires-cost-profile: phase.link.total.ms="),
                    "expected cost profile in daemon stderr, got:\n{stderr}"
                );
                assert!(
                    stderr.contains("mires-cost-profile: phase.link.total.calls=1"),
                    "expected per-link delta call count == 1, got:\n{stderr}"
                );
            }
            other => panic!("expected profiled LinkResult, got {other:?}"),
        }
        assert_eq!(
            caches.rlib_bases.stats(),
            CacheStats {
                entries: 1,
                hits: 1,
                misses: 1
            }
        );

        // 3. Subsequent unprofiled link restores CostProfile=off and still hits `rlib_bases`.
        let (resp3, _) = processor.handle(DaemonRequest::RunManifest {
            manifest_path: manifest_path.clone(),
            cwd: None,
            test_main: None,
            assert_zero_witness_failures: None,
            env: env_off.clone(),
        });
        assert_eq!(
            resp3,
            DaemonResponse::LinkResult {
                exit_code: 0,
                stderr: String::new(),
                stdout: String::new(),
            }
        );
        assert_eq!(
            caches.rlib_bases.stats(),
            CacheStats {
                entries: 1,
                hits: 2,
                misses: 1
            }
        );

        // 4. Modifying an `.rlib` invalidates `rlib_bases` via `FileStamp` cleanly.
        let dep_a_v2_obj = build_object_bytes(
            "dep_a",
            &[
                fn_item(
                    "shared_helper$h1",
                    100,
                    Linkage::internal(),
                    "dep_a::shared_helper",
                ),
                fn_item("extra_dep_fn$h9", 99, Linkage::internal(), "dep_a::extra"),
            ],
            &BTreeMap::new(),
        );
        fs::write(&rlib_a, build_ar_archive(&[("cgu0.rcgu.o", &dep_a_v2_obj)]))
            .expect("rewrite rlib_a");
        let (resp4, _) = processor.handle(DaemonRequest::RunManifest {
            manifest_path,
            cwd: None,
            test_main: None,
            assert_zero_witness_failures: None,
            env: env_off,
        });
        assert!(matches!(
            resp4,
            DaemonResponse::LinkResult { exit_code: 0, .. }
        ));
        assert_eq!(caches.rlib_bases.stats().misses, 2);
        assert_eq!(caches.rlib_bases.stats().entries, 2);

        if fs::remove_dir_all(&dir).is_err() {
            // Best-effort temp cleanup in test.
        }
    }

    #[test]
    fn daemon_captures_sink_diagnostics_and_falls_back_on_stderr_tracing_knobs() {
        let dir = temp_dir("daemon_stderr_capture");
        let bad_obj = dir.join("missing.o");
        let out_js = dir.join("out.js");
        let manifest_path = dir.join("bad.manifest");
        let manifest = Manifest {
            version: MANIFEST_VERSION,
            crate_name: "bad_app".to_owned(),
            objects: vec![bad_obj],
            sources: Vec::new(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_js),
            rlibs: Vec::new(),
            opts: Opts::default(),
        };
        fs::write(
            &manifest_path,
            postcard::to_allocvec(&manifest).expect("encode manifest"),
        )
        .expect("write manifest");

        let caches = Arc::new(LinkCaches::new());
        let processor = DaemonProcessor::new(caches);

        // 1. Linker diagnostics emitted through `Sink` must be returned in `LinkResult.stderr`.
        let (resp, _) = processor.handle(DaemonRequest::RunManifest {
            manifest_path: manifest_path.clone(),
            cwd: None,
            test_main: None,
            assert_zero_witness_failures: None,
            env: snapshot_sticky_env(),
        });
        match resp {
            DaemonResponse::LinkResult {
                exit_code, stderr, ..
            } => {
                assert_eq!(exit_code, 1);
                assert!(
                    stderr.contains("error:") && stderr.contains("missing.o"),
                    "expected captured Sink diagnostic in daemon stderr, got:\n{stderr}"
                );
            }
            other => panic!("expected failing LinkResult with stderr, got {other:?}"),
        }

        // 2. Stderr-tracing env knobs (e.g. `MIRES_STR_PROV_DEBUG=1`) must trigger `FallbackRequired`.
        let mut trace_env = snapshot_sticky_env();
        trace_env.insert(EnvKnob::StrProvDebug.name().to_owned(), "1".to_owned());
        let (resp2, _) = processor.handle(DaemonRequest::RunManifest {
            manifest_path,
            cwd: None,
            test_main: None,
            assert_zero_witness_failures: None,
            env: trace_env,
        });
        assert!(
            matches!(resp2, DaemonResponse::FallbackRequired { ref reason } if reason.contains("MIRES_STR_PROV_DEBUG")),
            "expected FallbackRequired for MIRES_STR_PROV_DEBUG=1, got {resp2:?}"
        );

        if fs::remove_dir_all(&dir).is_err() {
            // Best-effort temp cleanup in test.
        }
    }
}
