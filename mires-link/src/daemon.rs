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
//! `u32` little-endian byte length (capped at 64 MiB) followed by a postcard-encoded tuple tagged
//! with [`DAEMON_PROTOCOL_VERSION`]. Non-Unix targets compile cleanly with fail-safe fallback stubs
//! so `mires-link` executes locally without errors.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use mires_config::{EnvKnob, EnvScope};
use mires_object::jir::hash::Hash128;
use mires_object::manifest::{Manifest, MANIFEST_VERSION};

use crate::item::{read_object, Header, LinkItem, ReadObject};
use crate::link::partition::cache::{CachedPartition, PartitionMeta, ProgramStrProvHint};
use crate::plan_api::ManifestCliArgs;

/// Environment variable pointing client `mires-link` invocations at a running daemon socket.
pub const ENV_DAEMON_SOCK: &str = crate::env::ENV_DAEMON_SOCK;

/// Environment variable that bypasses the linker daemon when set to `"1"` (or truthy).
pub const ENV_DAEMON_DISABLE: &str = crate::env::ENV_DAEMON_DISABLE;

/// Wire protocol version checked on every request and response frame.
pub const DAEMON_PROTOCOL_VERSION: u32 = 1;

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
// Protocol types & wire encoding (pure postcard tuples, zero direct `serde` dependency)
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

const REQ_TAG_PING: u8 = 0;
const REQ_TAG_SHUTDOWN: u8 = 1;
const REQ_TAG_RUN_MANIFEST: u8 = 2;

const RESP_TAG_PONG: u8 = 0;
const RESP_TAG_SHUTTING_DOWN: u8 = 1;
const RESP_TAG_LINK_RESULT: u8 = 2;
const RESP_TAG_FALLBACK_REQUIRED: u8 = 3;

type WireRunManifestPayload = (
    PathBuf,
    Option<PathBuf>,
    Option<String>,
    Option<bool>,
    Vec<(String, String)>,
);
type WireRequest = (u32, u8, Option<WireRunManifestPayload>);
type WireResponse = (
    u32,
    u8,
    Option<(u32, u64, u64)>,
    Option<(u8, String, String)>,
    Option<String>,
);

/// Encodes a [`DaemonRequest`] into a postcard payload.
pub fn encode_request(req: &DaemonRequest) -> io::Result<Vec<u8>> {
    let wire: WireRequest = match req {
        DaemonRequest::Ping => (DAEMON_PROTOCOL_VERSION, REQ_TAG_PING, None),
        DaemonRequest::Shutdown => (DAEMON_PROTOCOL_VERSION, REQ_TAG_SHUTDOWN, None),
        DaemonRequest::RunManifest {
            manifest_path,
            cwd,
            test_main,
            assert_zero_witness_failures,
            env,
        } => (
            DAEMON_PROTOCOL_VERSION,
            REQ_TAG_RUN_MANIFEST,
            Some((
                manifest_path.clone(),
                cwd.clone(),
                test_main.clone(),
                *assert_zero_witness_failures,
                env.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            )),
        ),
    };
    postcard::to_allocvec(&wire)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, format!("encode request: {err}")))
}

/// Decodes a [`DaemonRequest`] from a postcard payload, rejecting trailing bytes or mismatches.
pub fn decode_request(bytes: &[u8]) -> io::Result<DaemonRequest> {
    let ((version, tag, payload), rest) =
        postcard::take_from_bytes::<WireRequest>(bytes).map_err(|err| {
            io::Error::new(io::ErrorKind::InvalidData, format!("decode request: {err}"))
        })?;
    if !rest.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing bytes in daemon request frame",
        ));
    }
    if version != DAEMON_PROTOCOL_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "daemon protocol version mismatch: got {version}, expected {DAEMON_PROTOCOL_VERSION}"
            ),
        ));
    }
    match (tag, payload) {
        (REQ_TAG_PING, None) => Ok(DaemonRequest::Ping),
        (REQ_TAG_SHUTDOWN, None) => Ok(DaemonRequest::Shutdown),
        (
            REQ_TAG_RUN_MANIFEST,
            Some((manifest_path, cwd, test_main, assert_zero_witness_failures, env_pairs)),
        ) => Ok(DaemonRequest::RunManifest {
            manifest_path,
            cwd,
            test_main,
            assert_zero_witness_failures,
            env: env_pairs.into_iter().collect(),
        }),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid daemon request tag/payload combination (tag={tag})"),
        )),
    }
}

/// Encodes a [`DaemonResponse`] into a postcard payload.
pub fn encode_response(resp: &DaemonResponse) -> io::Result<Vec<u8>> {
    let wire: WireResponse = match resp {
        DaemonResponse::Pong {
            pid,
            cached_files,
            cached_partitions,
        } => (
            DAEMON_PROTOCOL_VERSION,
            RESP_TAG_PONG,
            Some((*pid, *cached_files as u64, *cached_partitions as u64)),
            None,
            None,
        ),
        DaemonResponse::ShuttingDown => (
            DAEMON_PROTOCOL_VERSION,
            RESP_TAG_SHUTTING_DOWN,
            None,
            None,
            None,
        ),
        DaemonResponse::LinkResult {
            exit_code,
            stderr,
            stdout,
        } => (
            DAEMON_PROTOCOL_VERSION,
            RESP_TAG_LINK_RESULT,
            None,
            Some((*exit_code, stderr.clone(), stdout.clone())),
            None,
        ),
        DaemonResponse::FallbackRequired { reason } => (
            DAEMON_PROTOCOL_VERSION,
            RESP_TAG_FALLBACK_REQUIRED,
            None,
            None,
            Some(reason.clone()),
        ),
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
    let ((version, tag, pong, link_result, fallback), rest) =
        postcard::take_from_bytes::<WireResponse>(bytes).map_err(|err| {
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
    if version != DAEMON_PROTOCOL_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "daemon protocol version mismatch: got {version}, expected {DAEMON_PROTOCOL_VERSION}"
            ),
        ));
    }
    match (tag, pong, link_result, fallback) {
        (RESP_TAG_PONG, Some((pid, cached_files, cached_partitions)), None, None) => {
            Ok(DaemonResponse::Pong {
                pid,
                cached_files: usize::try_from(cached_files).unwrap_or(usize::MAX),
                cached_partitions: usize::try_from(cached_partitions).unwrap_or(usize::MAX),
            })
        }
        (RESP_TAG_SHUTTING_DOWN, None, None, None) => Ok(DaemonResponse::ShuttingDown),
        (RESP_TAG_LINK_RESULT, None, Some((exit_code, stderr, stdout)), None) => {
            Ok(DaemonResponse::LinkResult {
                exit_code,
                stderr,
                stdout,
            })
        }
        (RESP_TAG_FALLBACK_REQUIRED, None, None, Some(reason)) => {
            Ok(DaemonResponse::FallbackRequired { reason })
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid daemon response tag/payload combination (tag={tag})"),
        )),
    }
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

#[derive(Clone, Debug)]
enum CachedFileKind {
    Object(Option<Arc<CachedObject>>),
    Rlib(Arc<CachedRlib>),
}

#[derive(Debug)]
struct ObjectCacheSlot {
    stamp: FileStamp,
    last_used: u64,
    value: CachedFileKind,
}

#[derive(Debug)]
struct ObjectCacheInner {
    max_entries: usize,
    clock: u64,
    entries: BTreeMap<PathBuf, ObjectCacheSlot>,
    /// Deterministic reverse LRU index `(last_used_tick, path)` for O(log N) eviction.
    lru: BTreeMap<(u64, PathBuf), ()>,
    hits: u64,
    misses: u64,
}

impl ObjectCacheInner {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            clock: 0,
            entries: BTreeMap::new(),
            lru: BTreeMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    fn touch_and_get(&mut self, key: &Path, stamp: FileStamp) -> Option<CachedFileKind> {
        let old_tick = {
            let slot = self.entries.get(key)?;
            if slot.stamp != stamp {
                return None;
            }
            slot.last_used
        };
        let owned_key = key.to_path_buf();
        self.lru.remove(&(old_tick, owned_key.clone()));
        self.clock = self.clock.saturating_add(1);
        let next_tick = self.clock;
        self.lru.insert((next_tick, owned_key), ());
        let slot = self
            .entries
            .get_mut(key)
            .expect("invariant: key present after stamp check");
        slot.last_used = next_tick;
        self.hits = self.hits.saturating_add(1);
        Some(slot.value.clone())
    }

    fn remove(&mut self, key: &Path) {
        if let Some(old) = self.entries.remove(key) {
            self.lru.remove(&(old.last_used, key.to_path_buf()));
        }
    }

    fn insert(&mut self, key: PathBuf, stamp: FileStamp, value: CachedFileKind) {
        if self.max_entries == 0 {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.lru.remove(&(old.last_used, key.clone()));
        }
        while self.entries.len() >= self.max_entries {
            let Some(((_, oldest_path), ())) = self.lru.pop_first() else {
                break;
            };
            self.entries.remove(&oldest_path);
        }
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        self.lru.insert((tick, key.clone()), ());
        self.entries.insert(
            key,
            ObjectCacheSlot {
                stamp,
                last_used: tick,
                value,
            },
        );
    }
}

/// Thread-safe, stamp-validated, bounded in-RAM cache for parsed `.o` files and `.rlib` archives.
#[derive(Debug)]
pub(crate) struct ObjectFileCache {
    inner: Mutex<ObjectCacheInner>,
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
            inner: Mutex::new(ObjectCacheInner::new(max_entries)),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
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
            entries: guard.entries.len(),
            hits: guard.hits,
            misses: guard.misses,
        }
    }

    #[cfg(test)]
    pub(crate) fn clear(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.entries.clear();
        guard.lru.clear();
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
                self.inner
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
            if let Some(CachedFileKind::Object(cached)) = guard.touch_and_get(&key, stamp) {
                drop(guard);
                if collect_sources {
                    if let Some(obj) = cached.as_ref() {
                        let _preloaded = obj.sources();
                    }
                }
                return Ok(cached);
            }
            guard.misses = guard.misses.saturating_add(1);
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
        guard.insert(key, stamp, CachedFileKind::Object(parsed.clone()));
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
                self.inner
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
            if let Some(CachedFileKind::Rlib(cached)) = guard.touch_and_get(&key, stamp) {
                drop(guard);
                if collect_sources {
                    for member in &cached.members {
                        let _preloaded = member.object.sources();
                    }
                }
                return Ok(cached);
            }
            guard.misses = guard.misses.saturating_add(1);
        }

        let loaded = Arc::new(load_rlib_from_disk(path, collect_sources)?);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, stamp, CachedFileKind::Rlib(Arc::clone(&loaded)));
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
struct PartitionSlot {
    part: Arc<CachedPartition>,
    bytes: usize,
    last_used: u64,
}

#[derive(Debug)]
struct PartitionMemInner {
    max_bytes: usize,
    total_bytes: usize,
    clock: u64,
    parts: BTreeMap<Hash128, PartitionSlot>,
    lru: BTreeMap<(u64, Hash128), ()>,
    metas: BTreeMap<Hash128, PartitionMeta>,
    strprov_hints: BTreeMap<Hash128, ProgramStrProvHint>,
    hits: u64,
    misses: u64,
}

impl PartitionMemInner {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            clock: 0,
            parts: BTreeMap::new(),
            lru: BTreeMap::new(),
            metas: BTreeMap::new(),
            strprov_hints: BTreeMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    fn get_partition(&mut self, full_key: Hash128) -> Option<Arc<CachedPartition>> {
        let old_tick = match self.parts.get(&full_key) {
            Some(slot) => slot.last_used,
            None => {
                self.misses = self.misses.saturating_add(1);
                return None;
            }
        };
        self.lru.remove(&(old_tick, full_key));
        self.clock = self.clock.saturating_add(1);
        let next_tick = self.clock;
        self.lru.insert((next_tick, full_key), ());
        let slot = self
            .parts
            .get_mut(&full_key)
            .expect("invariant: partition present after lookup");
        slot.last_used = next_tick;
        self.hits = self.hits.saturating_add(1);
        Some(Arc::clone(&slot.part))
    }

    fn insert_partition(&mut self, part: Arc<CachedPartition>) {
        // Fail-closed invariant matching `PartitionCache::write_partition`.
        if part.declined_any || part.witnesses_failed > 0 || self.max_bytes == 0 {
            return;
        }
        let bytes = estimate_partition_bytes(&part);
        if bytes > self.max_bytes {
            return;
        }
        let key = part.key;
        if let Some(old) = self.parts.remove(&key) {
            self.lru.remove(&(old.last_used, key));
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        while self.total_bytes.saturating_add(bytes) > self.max_bytes {
            let Some(((_, oldest_key), ())) = self.lru.pop_first() else {
                break;
            };
            if let Some(evicted) = self.parts.remove(&oldest_key) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
            }
        }
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        self.lru.insert((tick, key), ());
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.parts.insert(
            key,
            PartitionSlot {
                part,
                bytes,
                last_used: tick,
            },
        );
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

    pub(crate) fn get_partition(&self, full_key: Hash128) -> Option<Arc<CachedPartition>> {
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

    pub(crate) fn get_meta(&self, content_key: Hash128) -> Option<PartitionMeta> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .metas
            .get(&content_key)
            .copied()
    }

    pub(crate) fn insert_meta(&self, meta: PartitionMeta) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.metas.len() >= MAX_PARTITION_META_ENTRIES
            && !guard.metas.contains_key(&meta.content_key)
        {
            guard.metas.pop_first();
        }
        guard.metas.insert(meta.content_key, meta);
    }

    pub(crate) fn get_strprov_hint(&self, prog_key: Hash128) -> Option<ProgramStrProvHint> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .strprov_hints
            .get(&prog_key)
            .copied()
    }

    pub(crate) fn insert_strprov_hint(&self, hint: ProgramStrProvHint) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.strprov_hints.len() >= MAX_STRPROV_HINT_ENTRIES
            && !guard.strprov_hints.contains_key(&hint.key)
        {
            guard.strprov_hints.pop_first();
        }
        guard.strprov_hints.insert(hint.key, hint);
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
            .total_bytes
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> CacheStats {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        CacheStats {
            entries: guard.parts.len(),
            hits: guard.hits,
            misses: guard.misses,
        }
    }

    #[cfg(test)]
    pub(crate) fn clear(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.parts.clear();
        guard.lru.clear();
        guard.metas.clear();
        guard.strprov_hints.clear();
        guard.total_bytes = 0;
    }
}

/// Combined in-RAM caches owned by a running [`DaemonServer`].
#[derive(Debug, Default)]
pub(crate) struct DaemonCaches {
    pub(crate) objects: ObjectFileCache,
    pub(crate) partitions: PartitionMemCache,
}

impl DaemonCaches {
    pub(crate) fn new() -> Self {
        Self {
            objects: ObjectFileCache::new(),
            partitions: PartitionMemCache::new(),
        }
    }
}

static ACTIVE_CACHES: Mutex<Option<Arc<DaemonCaches>>> = Mutex::new(None);

/// Returns the active daemon's in-RAM caches when executing inside `mires-link --daemon`, or
/// `None` during one-shot CLI invocations.
pub(crate) fn active_caches() -> Option<Arc<DaemonCaches>> {
    ACTIVE_CACHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Restore the previous active cache on exit, including nested installations.
struct ActiveCachesGuard {
    previous: Option<Arc<DaemonCaches>>,
}

impl ActiveCachesGuard {
    fn install(caches: Arc<DaemonCaches>) -> Self {
        let mut guard = ACTIVE_CACHES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = guard.replace(caches);
        Self { previous }
    }
}

impl Drop for ActiveCachesGuard {
    fn drop(&mut self) {
        let mut guard = ACTIVE_CACHES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = self.previous.take();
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
    if let Some(cache_dir) = manifest.opts.cache_dir.as_mut() {
        resolve_path(cwd, cache_dir);
    }
    if let Some(raw) = manifest.opts.optimization_report.as_mut() {
        let p = Path::new(raw.as_str());
        if !raw.is_empty() && p.is_relative() {
            *raw = cwd.join(p).to_string_lossy().into_owned();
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
    caches: Arc<DaemonCaches>,
    startup_sticky_env: BTreeMap<String, String>,
}

impl DaemonProcessor {
    pub(crate) fn new(caches: Arc<DaemonCaches>) -> Self {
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

        let _env_guard = ScopedEnvGuard::apply(env);
        let _caches_guard = ActiveCachesGuard::install(Arc::clone(&self.caches));

        let errors = if let Some(crate_name) = test_main {
            let mut plan =
                crate::plan_api::LinkPlan::from_manifest(manifest).test_main_crate(crate_name);
            plan.assert_zero_witness_failures = effective_strict;
            crate::plan_api::link_plan(&plan).errors
        } else {
            let _strict_guard = crate::StrictZeroFailuresGuard::scoped(effective_strict);
            crate::link::run(&manifest)
        };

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
        DaemonCaches, DaemonProcessor, DaemonRequest, DaemonResponse,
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
        pub(crate) fn bind(socket_path: &Path, caches: Arc<DaemonCaches>) -> io::Result<Self> {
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
        let server = BoundDaemonServer::bind(socket_path, Arc::new(DaemonCaches::new()))?;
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

    use crate::item::{write_object, ItemKind, ItemMap, JsName, Linkage, ObjectIdentity};
    use crate::link::partition::cache::{
        CachedItem, CachedSynthesizedItem, PARTITION_CACHE_SCHEMA,
    };
    use crate::link::{test_jir_i32_object_items, TestJirFnKind, TestJirFnSpec};
    use crate::opts::{EsmConfig, Opts, RuntimeDelivery};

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

    fn sample_cached_partition(key: Hash128, js_len: usize) -> CachedPartition {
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
        // Pin exact Ping / Shutdown payloads consumed by `cargo-mires`'s lightweight probe.
        assert_eq!(
            encode_request(&DaemonRequest::Ping).expect("encode ping"),
            vec![0x01, 0x00, 0x00]
        );
        assert_eq!(
            encode_request(&DaemonRequest::Shutdown).expect("encode shutdown"),
            vec![0x01, 0x01, 0x00]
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
    fn partition_mem_cache_respects_budget_lru_and_fail_closed_rules() {
        let k1 = Hash128::of(b"part-1");
        let k2 = Hash128::of(b"part-2");
        let k3 = Hash128::of(b"part-3");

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
        let mut declined = sample_cached_partition(Hash128::of(b"declined"), 32);
        declined.declined_any = true;
        cache.insert_partition(Arc::new(declined));
        assert!(cache.get_partition(Hash128::of(b"declined")).is_none());

        let mut witness_failed = sample_cached_partition(Hash128::of(b"wf"), 32);
        witness_failed.witnesses_failed = 1;
        cache.insert_partition(Arc::new(witness_failed));
        assert!(cache.get_partition(Hash128::of(b"wf")).is_none());

        // Meta & strprov hints round-trip cleanly.
        let meta = PartitionMeta {
            schema: PARTITION_CACHE_SCHEMA,
            content_key: k1,
            uses_js_panic_error: true,
            has_non_std_str_prov_sink: false,
            direct_str_prov_demand: false,
            uses_type_id: false,
            has_zero_arg_bool_or_tid: false,
        };
        cache.insert_meta(meta);
        assert_eq!(cache.get_meta(k1), Some(meta));

        let hint = ProgramStrProvHint {
            schema: PARTITION_CACHE_SCHEMA,
            key: k2,
            fat_str: true,
        };
        cache.insert_strprov_hint(hint);
        assert_eq!(cache.get_strprov_hint(k2), Some(hint));

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.total_bytes(), 0);
        assert!(cache.get_meta(k1).is_none());
        assert!(cache.get_strprov_hint(k2).is_none());
    }

    #[test]
    fn active_caches_guard_installs_and_restores_cleanly() {
        let _lock = SERVER_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(active_caches().is_none());
        let installed = Arc::new(DaemonCaches::new());
        {
            let _guard = ActiveCachesGuard::install(Arc::clone(&installed));
            let active = active_caches().expect("active daemon caches installed");
            assert!(Arc::ptr_eq(&active, &installed));
        }
        assert!(active_caches().is_none());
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

        let server = transport::BoundDaemonServer::bind(&sock, Arc::new(DaemonCaches::new()))
            .expect("bind daemon socket over stale file");
        let handle = std::thread::spawn(move || server.serve());

        // Binding a second daemon onto a live socket must fail closed with AddrInUse.
        let second_bind = transport::BoundDaemonServer::bind(&sock, Arc::new(DaemonCaches::new()));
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
            opts: Opts {
                module: EsmConfig::default(),
                runtime: RuntimeDelivery::Inline,
                ..Opts::default()
            },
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

        let processor = DaemonProcessor::new(Arc::new(DaemonCaches::new()));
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
}
