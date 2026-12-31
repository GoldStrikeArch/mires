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
use mires_jir_ssa::repr::{AbiRewritten, Func, PreAbi, VerifiedFunc};
use mires_jsast::jsast;
use mires_object::jir::hash::Hash128;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::OriginTable;
use mires_object::jir::semantic::ItemId;
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::TypeId;
use mires_object::manifest::{Manifest, MANIFEST_VERSION};

use crate::analysis::heap::partition_facts::{PartitionHeapFacts, ScannedItemHeapFact};
use crate::analysis::str_provenance::StrProvSnapshot;
use crate::fast_hash::LookupMap;
use crate::item::{
    extract_rlib_mires_members, read_object_shared_lazy, FnBodyHeader, Header, ItemMap, JsName,
    LinkItem, RawRlibMember, ReadObject, RlibReadError, Zombie,
};
use crate::jir::decline::Decline;
use crate::link::partition::cache::{
    CachedPartition, ContentKey, ErasedCastFactsKey, FullKey, HeapFactsKey, ItemLexFacts,
    PartitionMeta, ProgramB1Key, ProgramB1Meta, ProgramStrProvHint, ReprFactsKey,
    StrProvProgramKey,
};
use crate::link::partition::{CguPartitionMap, PartitionId};
use crate::lower::js::ptr::cast_partition_facts::PartitionErasedCastFacts;
use crate::opt::devirtualize::DevirtStats;
use crate::opt::inline::InlineStats;
use crate::opt::OptStats;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::enum_repr::partition_facts::PartitionReprFacts;
use crate::plan_api::ManifestCliArgs;

/// Environment variable pointing client `mires-link` invocations at a running daemon socket.
pub const ENV_DAEMON_SOCK: &str = crate::env::ENV_DAEMON_SOCK;

/// Environment variable that bypasses the linker daemon when set to `"1"` (or truthy).
pub const ENV_DAEMON_DISABLE: &str = crate::env::ENV_DAEMON_DISABLE;

/// Wire protocol version checked on every request and response frame.
pub const DAEMON_PROTOCOL_VERSION: u32 = 2;

/// Maximum accepted frame payload size (64 MiB) to reject corrupt streams before allocating.
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Default process-wide total memory budget (768 MiB estimated cache bytes) enforced across all
/// in-RAM daemon caches inside [`LinkCaches`]. Sized so a large single crate (e.g. `regex` with
/// ~6,000 functions across 10 partitions) keeps `phase_o_parts`, `post_o_b1`, `part_abis`,
/// `phase_c_analyses`, `opt_fns`, and `fn_lowers` completely warm across repeated edits, while
/// [`LinkCaches::begin_daemon_link`] clears target-specific caches and trims shared caches on
/// target switches so multi-crate CI workers stay bounded.
pub(crate) const DEFAULT_MAX_DAEMON_TOTAL_MEM_BYTES: usize = 768 * 1024 * 1024;

/// Default maximum number of cached `.o` / `.rlib` files held in [`ObjectFileCache`].
pub(crate) const DEFAULT_MAX_OBJECT_FILES: usize = 1024;

/// Default total memory budget (160 MiB) for parsed `.o` / `.rlib` files in [`ObjectFileCache`].
pub(crate) const DEFAULT_MAX_OBJECT_FILE_MEM_BYTES: usize = 160 * 1024 * 1024;

/// Default total memory budget (96 MiB) for lowered partitions held in [`PartitionMemCache`].
pub(crate) const DEFAULT_MAX_PARTITION_MEM_BYTES: usize = 96 * 1024 * 1024;

/// Default total memory budget (96 MiB) for pre-ABI SSA functions held in [`PreAbiFuncMemCache`].
pub(crate) const DEFAULT_MAX_PRE_ABI_FN_MEM_BYTES: usize = 96 * 1024 * 1024;

/// Default total memory budget (320 MiB) for post-Phase-O partitions held in [`PhaseOMemCache`].
pub(crate) const DEFAULT_MAX_PHASE_O_MEM_BYTES: usize = 320 * 1024 * 1024;

/// Maximum number of per-partition [`AbiPlan`] entries retained in [`PartitionAbiMemCache`].
pub(crate) const DEFAULT_MAX_PART_ABI_ENTRIES: usize = 4_096;

/// Default per-table memory budget (48 MiB each for `entries` and `latest_by_pid`, 96 MiB total)
/// for per-partition [`AbiPlan`]s in [`PartitionAbiMemCache`].
pub(crate) const DEFAULT_MAX_PART_ABI_MEM_BYTES: usize = 48 * 1024 * 1024;

/// Default total memory budget (256 MiB) for post-opt SSA functions in [`OptFuncMemCache`].
pub(crate) const DEFAULT_MAX_OPT_FN_MEM_BYTES: usize = 256 * 1024 * 1024;

/// Default total memory budget (192 MiB) for lowered functions in [`FnLowerMemCache`].
pub(crate) const DEFAULT_MAX_FN_LOWER_MEM_BYTES: usize = 192 * 1024 * 1024;

/// Default total memory budget (64 MiB) for rendered `prepare_apply` payloads in
/// [`PrepareApplyMemCache`].
pub(crate) const DEFAULT_MAX_PREPARE_APPLY_MEM_BYTES: usize = 64 * 1024 * 1024;

/// Maximum number of pre-deduped `.rlib` base snapshots held in [`RlibBaseCache`].
const MAX_RLIB_BASE_ENTRIES: usize = 2;

/// Default total memory budget (64 MiB) for pre-deduped `.rlib` snapshots in [`RlibBaseCache`].
const DEFAULT_MAX_RLIB_BASE_MEM_BYTES: usize = 64 * 1024 * 1024;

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

    /// Estimated heap bytes of decoded S7 source texts already loaded in `self.sources` (does not
    /// trigger lazy decoding when `sources` has not been requested).
    fn loaded_sources_bytes(&self) -> usize {
        let Some(Ok(map)) = self.sources.get() else {
            return 0;
        };
        let mut total = 0usize;
        for (k, v) in map {
            total = total
                .saturating_add(k.len())
                .saturating_add(v.len())
                .saturating_add(96);
        }
        total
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

    /// Refreshes LRU recency for `key` without modifying hit/miss counters.
    pub(crate) fn touch_peek(&mut self, key: &K) -> Option<&V> {
        let old_tick = self.entries.get(key)?.last_used;
        let owned_key = key.clone();
        self.lru.remove(&(old_tick, owned_key.clone()));
        self.clock = self.clock.saturating_add(1);
        let next_tick = self.clock;
        self.lru.insert((next_tick, owned_key), ());
        let slot = self
            .entries
            .get_mut(key)
            .expect("invariant: entry present after lookup");
        slot.last_used = next_tick;
        Some(&slot.value)
    }

    /// Evicts the single least-recently-used entry, returning its key if non-empty.
    pub(crate) fn evict_oldest(&mut self) -> Option<K> {
        let ((_, oldest_key), ()) = self.lru.pop_first()?;
        if let Some(evicted) = self.entries.remove(&oldest_key) {
            self.total_weight = self.total_weight.saturating_sub(evicted.weight);
        }
        Some(oldest_key)
    }

    /// Evicts least-recently-used entries until `self.total_weight <= target_weight`, returning
    /// the weight units freed.
    pub(crate) fn evict_to_weight(&mut self, target_weight: usize) -> usize {
        let before = self.total_weight;
        while self.total_weight > target_weight {
            if self.evict_oldest().is_none() {
                break;
            }
        }
        before.saturating_sub(self.total_weight)
    }

    /// Retains only entries satisfying `keep(key, value)`, returning the total weight freed.
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&K, &V) -> bool) -> usize {
        let before = self.total_weight;
        let to_remove: Vec<K> = self
            .entries
            .iter()
            .filter(|&(k, slot)| !keep(k, &slot.value))
            .map(|(k, _)| k.clone())
            .collect();
        for key in to_remove {
            drop(self.remove(&key));
        }
        before.saturating_sub(self.total_weight)
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.total_weight = 0;
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn max_weight(&self) -> usize {
        self.max_weight
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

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

fn estimate_stamped_file_bytes(stamp: FileStamp, value: &CachedFileKind) -> usize {
    let raw_len = usize::try_from(stamp.len).unwrap_or(usize::MAX / 8);
    match value {
        CachedFileKind::Object(Some(obj)) => raw_len
            .saturating_mul(2)
            .saturating_add(obj.items().len().saturating_mul(256))
            .saturating_add(obj.loaded_sources_bytes())
            .saturating_add(4096)
            .max(1),
        CachedFileKind::Object(None) => 256,
        CachedFileKind::Rlib(rlib) => {
            let member_items: usize = rlib.members.iter().map(|m| m.object.items().len()).sum();
            let member_sources: usize = rlib
                .members
                .iter()
                .map(|m| m.object.loaded_sources_bytes())
                .sum();
            raw_len
                .saturating_mul(2)
                .saturating_add(member_items.saturating_mul(256))
                .saturating_add(member_sources)
                .saturating_add(rlib.members.len().saturating_mul(4096))
                .max(256)
        }
    }
}

#[derive(Debug)]
struct ObjectFileCacheInner {
    max_entries: usize,
    entries: BoundedLru<PathBuf, StampedFile>,
}

impl ObjectFileCacheInner {
    fn insert_bounded(&mut self, key: PathBuf, file: StampedFile) {
        if self.max_entries == 0 {
            drop(self.entries.remove(&key));
            return;
        }
        let bytes = estimate_stamped_file_bytes(file.stamp, &file.value);
        if self.entries.touch_peek(&key).is_none() {
            while self.entries.len() >= self.max_entries {
                if self.entries.evict_oldest().is_none() {
                    break;
                }
            }
        }
        self.entries.insert(key, file, bytes);
    }
}

/// Thread-safe, stamp-validated, entry- and byte-bounded in-RAM cache for parsed `.o` files and
/// `.rlib` archives.
#[derive(Debug)]
pub(crate) struct ObjectFileCache {
    inner: Mutex<ObjectFileCacheInner>,
}

impl Default for ObjectFileCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectFileCache {
    pub(crate) fn new() -> Self {
        Self::with_limits(DEFAULT_MAX_OBJECT_FILES, DEFAULT_MAX_OBJECT_FILE_MEM_BYTES)
    }

    pub(crate) fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(ObjectFileCacheInner {
                max_entries,
                entries: BoundedLru::new(max_bytes),
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_max_entries(max_entries: usize) -> Self {
        Self::with_limits(max_entries, usize::MAX)
    }

    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .total_weight()
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .evict_to_weight(target_bytes)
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
            hits: guard.entries.hits(),
            misses: guard.entries.misses(),
        }
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "used by LinkCaches::clear and unit tests")
    )]
    pub(crate) fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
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
                drop(
                    self.inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .entries
                        .remove(&key),
                );
                return Err(format!("error reading `{}`: {err}", path.display()));
            }
        };

        {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = guard.entries.get_if(&key, |slot| {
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
        guard.insert_bounded(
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
                drop(
                    self.inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .entries
                        .remove(&key),
                );
                return Err(format!("error reading `{}`: {err}", path.display()));
            }
        };

        {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = guard.entries.get_if(&key, |slot| {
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
        guard.insert_bounded(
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

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .parts
            .total_weight()
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let freed = guard.parts.evict_to_weight(target_bytes);
        if target_bytes == 0 {
            guard.metas.clear();
            guard.strprov_hints.clear();
            guard.b1_metas.clear();
        }
        freed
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

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "used by LinkCaches::clear and unit tests")
    )]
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

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "used by LinkCaches::clear and unit tests")
    )]
    pub(crate) fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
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

fn estimate_rlib_base_bytes(base: &CachedRlibBase) -> usize {
    let mut total = std::mem::size_of::<CachedRlibBase>()
        .saturating_add(base.items.len().saturating_mul(1024))
        .saturating_add(4096);
    for (k, v) in &base.sources {
        total = total
            .saturating_add(k.len())
            .saturating_add(v.len())
            .saturating_add(96);
    }
    total.max(1)
}

#[derive(Debug)]
struct RlibBaseCacheInner {
    max_entries: usize,
    entries: BoundedLru<RlibBaseKey, Arc<CachedRlibBase>>,
}

/// Entry- and byte-bounded in-RAM LRU cache holding the most recent pre-deduped `.rlib` base
/// snapshot.
#[derive(Debug)]
pub(crate) struct RlibBaseCache {
    inner: Mutex<RlibBaseCacheInner>,
}

impl Default for RlibBaseCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RlibBaseCache {
    pub(crate) fn new() -> Self {
        Self::with_limits(MAX_RLIB_BASE_ENTRIES, DEFAULT_MAX_RLIB_BASE_MEM_BYTES)
    }

    pub(crate) fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(RlibBaseCacheInner {
                max_entries,
                entries: BoundedLru::new(max_bytes),
            }),
        }
    }

    pub(crate) fn get(&self, key: &RlibBaseKey) -> Option<Arc<CachedRlibBase>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .get(key)
            .map(Arc::clone)
    }

    pub(crate) fn insert(&self, key: RlibBaseKey, base: Arc<CachedRlibBase>) {
        let bytes = estimate_rlib_base_bytes(&base);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.max_entries == 0 {
            drop(guard.entries.remove(&key));
            return;
        }
        if guard.entries.touch_peek(&key).is_none() {
            while guard.entries.len() >= guard.max_entries {
                if guard.entries.evict_oldest().is_none() {
                    break;
                }
            }
        }
        guard.entries.insert(key, base, bytes);
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .total_weight()
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .evict_to_weight(target_bytes)
    }

    pub(crate) fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .clear();
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> CacheStats {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        CacheStats {
            entries: guard.entries.len(),
            hits: guard.entries.hits(),
            misses: guard.entries.misses(),
        }
    }
}

// -------------------------------------------------------------------------------------------
// Daemon-RAM IR caches (`PreAbiFuncMemCache`, `PhaseOMemCache`, `PartitionAbiMemCache`)
// -------------------------------------------------------------------------------------------

/// Fail-closed gate controlling whether in-RAM Stage-2 IR caches (`pre_abi_fns`,
/// `phase_o_parts`, `part_abis`, `opt_fns`, `fn_lowers`, `prepare_applies`) may be read or
/// populated for `opts`.
///
/// Unlike disk partition caching, `MIRES_WITNESS_STRICT=1` and `MIRES_WITNESS_CHECK=1` remain
/// cacheable (with `witness::enabled()` hashed into keys and zero-failure gating on inserts) so
/// CI and strict verification runs stay both fast and sound. Any fault-injection, telemetry,
/// debug-func, report, or cache-disable flag fails closed immediately.
pub(crate) fn ram_ir_cache_enabled(opts: &Opts) -> bool {
    !opts.needs_lane_telemetry()
        && opts.optimization_report().is_none()
        && opts.jir_dump_conflicts().is_none()
        && crate::env::read_bool_knob(EnvKnob::CacheDisable) != Some(true)
        && !crate::opt::dynamic_witness::enabled()
        && crate::opt::witness::env_witness_fault().is_none()
        && !crate::env::knob_enabled(EnvKnob::Bisect)
        && !crate::env::knob_enabled(EnvKnob::EmiSeed)
        && !crate::env::knob_enabled(EnvKnob::JirAbiFault)
        && !crate::env::knob_enabled(EnvKnob::JirSelfcheck)
        && !crate::env::knob_enabled(EnvKnob::OptDebugFunc)
        && !crate::env::knob_enabled(EnvKnob::ODebugFunc)
        && !crate::env::knob_enabled(EnvKnob::SummaryReport)
        && !crate::env::knob_enabled(EnvKnob::ReactReport)
}

/// Records one daemon-RAM cache hit into `MIRES_COST_PROFILE=1` phase counters
/// (`phase.<name>.calls`), with a single relaxed atomic check when profiling is disabled.
#[inline]
pub(crate) fn record_daemon_profile_hit(name: &'static str) {
    let _hit = crate::profile::scope(name);
}

fn estimate_func_bytes(func: &Func) -> usize {
    let mut total = std::mem::size_of::<Func>()
        .saturating_add(
            func.values
                .len()
                .saturating_mul(std::mem::size_of::<mires_jir_ssa::repr::ValueDef>()),
        )
        .saturating_add(
            func.cells
                .len()
                .saturating_mul(std::mem::size_of::<mires_jir_ssa::repr::CellDef>()),
        );
    for block in &func.blocks {
        total = total
            .saturating_add(std::mem::size_of::<mires_jir_ssa::repr::RBlock>())
            .saturating_add(block.params.len().saturating_mul(8))
            .saturating_add(
                block
                    .op_count()
                    .saturating_mul(std::mem::size_of::<mires_jir_ssa::repr::Op>() * 2),
            );
    }
    total
}

fn estimate_origins_bytes(origins: &OriginTable) -> usize {
    std::mem::size_of::<OriginTable>()
        .saturating_add(
            origins
                .origins
                .len()
                .saturating_mul(std::mem::size_of::<mires_object::jir::origin::Origin>()),
        )
        .saturating_add(origins.statements.len().saturating_mul(4))
        .saturating_add(origins.terminators.len().saturating_mul(4))
        .saturating_add(origins.locals.len().saturating_mul(4))
}

fn estimate_interns_bytes(interns: &Interns) -> usize {
    let mut total = std::mem::size_of::<Interns>()
        .saturating_add(interns.strings.len().saturating_mul(24))
        .saturating_add(interns.bytes.len().saturating_mul(32))
        .saturating_add(interns.sigs.len().saturating_mul(32))
        .saturating_add(interns.source_facts.len().saturating_mul(24))
        .saturating_add(interns.types.len().saturating_mul(96));
    for s in interns.strings.iter() {
        total = total.saturating_add(s.len());
    }
    for b in interns.bytes.iter() {
        total = total.saturating_add(b.len());
    }
    total
}

/// 128-bit content key for [`PreAbiFuncMemCache`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct PreAbiFnKey {
    hash: Hash128,
    requires_origins: bool,
}

impl PreAbiFnKey {
    #[cfg(test)]
    #[inline]
    pub(crate) const fn from_hash(hash: Hash128) -> Self {
        Self {
            hash,
            requires_origins: false,
        }
    }

    #[inline]
    pub(crate) const fn from_hash_with_origins_required(
        hash: Hash128,
        requires_origins: bool,
    ) -> Self {
        Self {
            hash,
            requires_origins,
        }
    }

    #[inline]
    pub(crate) const fn requires_origins(self) -> bool {
        self.requires_origins
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn as_hash(self) -> Hash128 {
        self.hash
    }
}

/// Boundary types recorded for one direct call inside a cached pre-ABI function so
/// `LinkJir::EvictedFn` hits reconstruct exact link-specific `boundary_call_tys`.
#[derive(Clone, Debug)]
pub(crate) struct DirectCallBoundaryTys {
    pub(crate) item: ItemId,
    pub(crate) link_name: Option<JsName>,
    pub(crate) tys: Vec<TypeId>,
}

/// Cached pre-ABI SSA function paired with its exact matching `Arc<Interns>`, optional
/// `OriginTable`, `FnBodyHeader` metadata (with direct-call boundary types separated so current
/// link liveness determines final `boundary_call_tys`), and semantic JIR link dependencies.
#[derive(Debug)]
pub(crate) struct CachedPreAbiFn {
    pub(crate) func: VerifiedFunc<PreAbi>,
    pub(crate) interns: Arc<Interns>,
    pub(crate) origins: Option<Arc<OriginTable>>,
    pub(crate) base_header: FnBodyHeader,
    pub(crate) direct_call_boundary_tys: Vec<DirectCallBoundaryTys>,
    pub(crate) jir_link_deps: Vec<JsName>,
}

fn estimate_pre_abi_fn_bytes(entry: &CachedPreAbiFn) -> usize {
    let mut total = std::mem::size_of::<CachedPreAbiFn>()
        .saturating_add(estimate_func_bytes(entry.func.as_func()))
        .saturating_add(
            entry
                .origins
                .as_ref()
                .map_or(0, |o| estimate_origins_bytes(o)),
        )
        .saturating_add(std::mem::size_of::<FnBodyHeader>())
        .saturating_add(
            entry
                .base_header
                .signature
                .arguments
                .len()
                .saturating_mul(16),
        )
        .saturating_add(
            entry
                .base_header
                .caller_location_tys
                .len()
                .saturating_mul(16),
        )
        .saturating_add(entry.base_header.boundary_call_tys.len().saturating_mul(16))
        .saturating_add(
            entry
                .base_header
                .boundary_host_helpers
                .len()
                .saturating_mul(std::mem::size_of::<ItemId>()),
        )
        .saturating_add(entry.base_header.std_call_crates.len().saturating_mul(16))
        .saturating_add(512);
    if let Some(origins) = entry.origins.as_deref() {
        total = total.saturating_add(estimate_origins_bytes(origins));
    }
    for call in &entry.direct_call_boundary_tys {
        total = total
            .saturating_add(std::mem::size_of::<ItemId>())
            .saturating_add(call.link_name.as_ref().map_or(0, |n| n.as_str().len()))
            .saturating_add(call.tys.len().saturating_mul(16));
    }
    for dep in &entry.jir_link_deps {
        total = total.saturating_add(dep.as_str().len() + std::mem::size_of::<JsName>());
    }
    total.max(1)
}

/// Thread-safe, byte-bounded in-RAM cache of pre-ABI `VerifiedFunc<PreAbi>` functions (128 MiB
/// default budget) so 1-line edits inside a multi-function CGU skip S3 decoding and `build_func`
/// for unchanged functions.
#[derive(Debug)]
pub(crate) struct PreAbiFuncMemCache {
    inner: Mutex<BoundedLru<PreAbiFnKey, Arc<CachedPreAbiFn>>>,
}

impl Default for PreAbiFuncMemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PreAbiFuncMemCache {
    pub(crate) fn new() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_PRE_ABI_FN_MEM_BYTES)
    }

    pub(crate) fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(BoundedLru::new(max_bytes)),
        }
    }

    pub(crate) fn get(&self, key: PreAbiFnKey) -> Option<Arc<CachedPreAbiFn>> {
        let hit = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_if(&key, |entry| {
                !key.requires_origins() || entry.origins.is_some()
            })
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.pre_abi_hit");
        }
        hit
    }

    pub(crate) fn insert(&self, key: PreAbiFnKey, entry: Arc<CachedPreAbiFn>) {
        // Fail closed: never cache (or overwrite a valid cached entry with) an entry missing
        // its CGU-matched `OriginTable` when `MAY_READ_ORIGIN_SPANS` requires origins across CGUs.
        if key.requires_origins() && entry.origins.is_none() {
            return;
        }
        let bytes = estimate_pre_abi_fn_bytes(&entry);
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, entry, bytes);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_weight()
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .evict_to_weight(target_bytes)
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

    pub(crate) fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

/// 128-bit content key for [`PhaseOMemCache`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct PhaseOKey(Hash128);

impl PhaseOKey {
    #[inline]
    pub(crate) const fn from_hash(hash: Hash128) -> Self {
        Self(hash)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn as_hash(self) -> Hash128 {
        self.0
    }
}

/// Compact bitflags recording fail-closed dirty-closure eligibility properties of a cached
/// Phase-O partition snapshot.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PhaseODirtyFlags(u8);

impl PhaseODirtyFlags {
    pub(crate) const INLINE_BUDGET_REJECTED: Self = Self(1 << 0);
    pub(crate) const MULTI_ROUND_INLINE: Self = Self(1 << 1);
    pub(crate) const HAS_TYPE_ID: Self = Self(1 << 2);
    pub(crate) const HAS_RELEVANT_CHA: Self = Self(1 << 3);
    pub(crate) const HAS_DECLINED_OR_REPR_BODY: Self = Self(1 << 4);
    pub(crate) const PRE_INLINE_PRUNE_INVOKE: Self = Self(1 << 5);

    #[inline]
    pub(crate) const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub(crate) const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    #[inline]
    pub(crate) fn set(&mut self, flag: Self, value: bool) {
        if value {
            self.0 |= flag.0;
        } else {
            self.0 &= !flag.0;
        }
    }
}

/// Chronological Phase-O checkpoints after outer-round-0 inner-round-0.
///
/// A snapshot is stored at `boundary_snapshots[b][name]` ONLY when `name` is mutated in interval
/// `I_b` (between boundary `b` and boundary `b + 1`), so querying `name` at boundary `b` scans
/// forward `b..COUNT` and falls back to `CachedPartitionPhaseO::funcs` (`Final`) for 100% exact
/// reconstruction with minimal RAM footprint.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum PhaseOBoundary {
    /// Immediately after outer-round-0 inner-round-0 (interval: outer-0 inner-round-1).
    PostR0I0 = 0,
    /// Immediately after outer-round-0 inner-round-1 (interval: outer-0 inner-round-2).
    PostR0I1 = 1,
    /// Immediately after outer-round-0 `run_partition_inline` (interval: outer-0 Pass 6a/6b).
    PostR0Inline = 2,
    /// Immediately before outer-round-0 Pass 6c `drop_inline` (interval: outer-0 Pass 6c).
    PreR0P6c = 3,
    /// Immediately before outer-round-0 Pass 7 `projection` (interval: outer-0 Pass 7).
    PreR0P7 = 4,
    /// Immediately after outer-round-0 Pass 7 / entering outer-round-1 (interval: outer-1 inner-0).
    PreR1 = 5,
    /// Immediately after outer-round-1 inner-round-0 (interval: outer-1 inner-round-1).
    PostR1I0 = 6,
    /// Immediately after outer-round-1 inner-round-1 (interval: outer-1 inner-round-2).
    PostR1I1 = 7,
    /// Immediately after outer-round-1 `run_partition_inline` (interval: outer-1 Pass 6a/6b).
    PostR1Inline = 8,
    /// Immediately before outer-round-1 Pass 6c `drop_inline` (interval: outer-1 Pass 6c).
    PreR1P6c = 9,
    /// Immediately before outer-round-1 Pass 7 `projection` (interval: outer-1 Pass 7).
    PreR1P7 = 10,
    /// Immediately after `run_inline_devirt_rounds` / before Pass 8/9 (interval: Pass 8/9).
    PrePostPass = 11,
}

impl PhaseOBoundary {
    pub(crate) const COUNT: usize = 12;

    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }
}

/// Snapshot of one function's IR and metadata at an intermediate [`PhaseOBoundary`], stored ONLY
/// for the small subset of items mutated in the interval immediately following that boundary.
#[derive(Clone, Debug)]
pub(crate) struct CachedPhaseOSnapshot {
    pub(crate) func: Arc<VerifiedFunc<PreAbi>>,
    /// Index into [`CachedPartitionPhaseO::interns_pool`].
    pub(crate) interns_idx: u32,
    pub(crate) origins: Option<Arc<OriginTable>>,
    pub(crate) summary: Option<ItemSummary>,
}

/// Cached dynamic sole-referrer and inner-round liveness snapshot for an inline round
/// `(outer_round, inner_round)` with `inner_round >= 1`.
///
/// Captures the exact partition-wide `local_referrers`, `imported_sole`, and `next_candidates`
/// liveness so dirty-closure Phase O fails closed whenever `work_set` changes a `keep_set`
/// item's dynamic sole-caller credit or inner-round liveness eligibility.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct CachedInnerRoundSole {
    pub(crate) local_referrers: BTreeMap<JsName, Option<JsName>>,
    pub(crate) imported_sole: BTreeMap<JsName, JsName>,
    pub(crate) candidate_liveness: BTreeMap<JsName, bool>,
}

/// Cached post-Phase-O partition snapshot plus exact dirty-closure incremental Phase-O metadata.
#[derive(Debug)]
pub(crate) struct CachedPartitionPhaseO {
    pub(crate) funcs: BTreeMap<JsName, Result<Arc<VerifiedFunc<PreAbi>>, Decline>>,
    /// Deduplicated `Arc<Interns>` pool covering every offered item (and any intermediate
    /// snapshot interns) in this partition.
    pub(crate) interns_pool: Vec<Arc<Interns>>,
    /// Index into `interns_pool` for each offered item in this partition.
    pub(crate) item_interns: BTreeMap<JsName, u32>,
    /// Loaded or inline-modified `OriginTable`s for offered items in this partition.
    pub(crate) origins: BTreeMap<JsName, Arc<OriginTable>>,
    /// Inline-modified `ItemSummary`s for offered items in this partition.
    pub(crate) summaries: BTreeMap<JsName, ItemSummary>,
    pub(crate) inline_stats: InlineStats,
    pub(crate) devirt_stats: DevirtStats,
    pub(crate) dce_items: BTreeSet<JsName>,
    pub(crate) fmt_touched: BTreeSet<JsName>,
    pub(crate) witnesses_recorded: u32,
    pub(crate) witnesses_failed: u32,

    // Dirty-closure incremental Phase-O metadata.
    pub(crate) env_key: Hash128,
    pub(crate) item_fn_keys: BTreeMap<JsName, Hash128>,
    pub(crate) import_fn_keys: BTreeMap<JsName, Hash128>,
    pub(crate) ext_dep_keys: BTreeMap<JsName, Hash128>,
    pub(crate) local_only_callees: BTreeSet<JsName>,
    pub(crate) imported_sole_callers: BTreeMap<JsName, JsName>,
    pub(crate) item_local_referrers: BTreeMap<JsName, Option<JsName>>,
    /// Exact partition-wide `local_referrers` entering outer round 1 inner round 0 (`Some` iff
    /// outer round 1 ran in this cached run).
    pub(crate) r1_local_referrers: Option<BTreeMap<JsName, Option<JsName>>>,
    /// Dynamic sole-referrer and candidate-liveness snapshots for `(outer_round, inner_round)`
    /// with `inner_round ∈ 1..3` (indexed as `[outer_round][inner_round - 1]`).
    pub(crate) inner_round_sole: [[Option<CachedInnerRoundSole>; 2]; 2],
    pub(crate) item_pre_inline_bytes: BTreeMap<JsName, u64>,
    /// Post-outer0-inner0 byte sizes (stored ONLY where `post != pre`).
    pub(crate) item_post_inline_bytes: BTreeMap<JsName, u64>,
    /// Outer-round-1 entering byte sizes of `own_fn_set` items (stored ONLY where differing from
    /// `item_pre_inline_bytes`, populated when outer round 1 executed).
    pub(crate) item_r1_pre_inline_bytes: BTreeMap<JsName, u64>,
    /// Post-outer1-inner0 byte sizes of `own_fn_set` items (stored ONLY where differing from their
    /// outer-round-1 entering byte size).
    pub(crate) item_r1_post_inline_bytes: BTreeMap<JsName, u64>,
    /// Pre-inline byte sizes of `slice.inline_imports` entering outer round 0.
    pub(crate) import_pre_inline_bytes: BTreeMap<JsName, u64>,
    /// Outer-round-1 entering byte sizes of `slice.inline_imports` (stored ONLY where differing
    /// from `import_pre_inline_bytes`).
    pub(crate) import_r1_inline_bytes: BTreeMap<JsName, u64>,
    /// Splice-invariant pre-lowering JIR dependency names for each `slice.inline_imports` entry
    /// (scanned from `built_funcs` + `interns` instead of mutable `LinkItem::refs`).
    pub(crate) import_jir_deps: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    pub(crate) item_pre_inline_refs: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    pub(crate) item_post_inline_refs: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    pub(crate) item_pre_o_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    /// Direct calls/drops observed right after devirtualization (keeps `rev_callers` closed
    /// across devirt-introduced edges).
    pub(crate) item_devirt_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    pub(crate) item_vec_drop_callees: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    /// Under `ReleaseSpeed`, per-item set of `Vec<NeedsDrop, Global>` drop glues `g != item`
    /// directly dropped by `item` at every `drop_inline` invocation (Pass 4b and Pass 6c) during
    /// `prev`, proving `drop_counts[g] >= 3` inside `keep_set` without coupling co-callers.
    pub(crate) item_live_vec_drops: BTreeMap<JsName, Arc<BTreeSet<JsName>>>,
    pub(crate) modified_items: BTreeSet<JsName>,
    /// Forward-scan delta snapshots indexed by [`PhaseOBoundary::index`], storing ONLY items
    /// actually mutated in each boundary's immediately following interval.
    pub(crate) boundary_snapshots: [BTreeMap<JsName, CachedPhaseOSnapshot>; PhaseOBoundary::COUNT],
    pub(crate) r0_inline_items: BTreeSet<JsName>,
    pub(crate) r0_trigger_items: BTreeSet<JsName>,
    pub(crate) r1_modified_items: BTreeSet<JsName>,
    pub(crate) pre_devirt_items: BTreeSet<JsName>,
    pub(crate) r0_post_devirt_items: BTreeSet<JsName>,
    /// Per-(outer_round `0..2`, inner_round `0..3`) topological-level growth ledgers for exact
    /// incremental budget replay under saturated budgets (`ReleaseSize`).
    pub(crate) inline_round_traces: [[Option<crate::opt::inline::InlineBudgetTrace>; 3]; 2],
    /// Direct callgraph callees entering outer round `r` inner round 0 (stored ONLY where
    /// differing from `item_pre_o_callees`, verifying Tarjan SCC order under saturated budgets).
    pub(crate) item_round_direct_callees: [BTreeMap<JsName, Arc<BTreeSet<JsName>>>; 2],
    /// Direct callgraph callees entering outer round `r` inner round `1` or `2`, populated ONLY
    /// when that inner round actually hit the program budget (`hit_program_budget == true`).
    pub(crate) item_inner_round_direct_callees: [[BTreeMap<JsName, Arc<BTreeSet<JsName>>>; 2]; 2],
    pub(crate) part_budget: u64,
    /// Outer-round-1 program budget when outer round 1 executed in this cached run (`None` when
    /// outer round 1 was skipped).
    pub(crate) r1_part_budget: Option<u64>,
    pub(crate) max_site_charge: i64,
    pub(crate) inline_growth: i64,
    pub(crate) dirty_flags: PhaseODirtyFlags,
}

fn estimate_phase_o_bytes(entry: &CachedPartitionPhaseO) -> usize {
    let mut total = std::mem::size_of::<CachedPartitionPhaseO>();
    for (name, res) in &entry.funcs {
        total = total.saturating_add(name.as_str().len() + 32);
        if let Ok(vf) = res {
            total = total.saturating_add(estimate_func_bytes(vf.as_func()));
        }
    }
    for (name, snap) in entry.boundary_snapshots.iter().flatten() {
        total = total
            .saturating_add(name.as_str().len() + 64)
            .saturating_add(estimate_func_bytes(snap.func.as_func()));
        if let Some(orig) = &snap.origins {
            total = total.saturating_add(estimate_origins_bytes(orig));
        }
    }
    for interns in &entry.interns_pool {
        total = total.saturating_add(estimate_interns_bytes(interns));
    }
    for (name, origins) in &entry.origins {
        total = total
            .saturating_add(name.as_str().len())
            .saturating_add(estimate_origins_bytes(origins));
    }
    for name in entry.summaries.keys() {
        total = total.saturating_add(name.as_str().len() + std::mem::size_of::<ItemSummary>());
    }
    for trace in entry.inline_round_traces.iter().flatten().flatten() {
        let wave_items: usize = trace.level_items.iter().map(Vec::len).sum();
        total = total
            .saturating_add(trace.level_growth.len().saturating_mul(16))
            .saturating_add(wave_items.saturating_mul(64))
            .saturating_add(trace.item_callees_hash.len().saturating_mul(48))
            .saturating_add(trace.item_hard_edges_hash.len().saturating_mul(48))
            .saturating_add(trace.item_fn_ptrs_hash.len().saturating_mul(48))
            .saturating_add(trace.level_max_accepted.len().saturating_mul(24))
            .saturating_add(trace.level_min_rejected.len().saturating_mul(24))
            .saturating_add(trace.item_level.len().saturating_mul(40))
            .saturating_add(trace.item_growth_delta.len().saturating_mul(48))
            .saturating_add(trace.fixup_callers.len().saturating_mul(32))
            .saturating_add(trace.fixup_shrunk_callees.len().saturating_mul(32));
    }
    if let Some(r1_refs) = &entry.r1_local_referrers {
        total = total.saturating_add(r1_refs.len().saturating_mul(64));
    }
    for sole in entry.inner_round_sole.iter().flatten().flatten() {
        total = total
            .saturating_add(sole.local_referrers.len().saturating_mul(64))
            .saturating_add(sole.imported_sole.len().saturating_mul(64))
            .saturating_add(sole.candidate_liveness.len().saturating_mul(40));
    }
    total = total
        .saturating_add(entry.item_fn_keys.len().saturating_mul(64))
        .saturating_add(entry.import_fn_keys.len().saturating_mul(64))
        .saturating_add(entry.ext_dep_keys.len().saturating_mul(64))
        .saturating_add(entry.item_pre_inline_bytes.len().saturating_mul(48))
        .saturating_add(entry.item_post_inline_bytes.len().saturating_mul(48))
        .saturating_add(entry.item_r1_pre_inline_bytes.len().saturating_mul(48))
        .saturating_add(entry.item_r1_post_inline_bytes.len().saturating_mul(48))
        .saturating_add(entry.import_pre_inline_bytes.len().saturating_mul(48))
        .saturating_add(entry.import_r1_inline_bytes.len().saturating_mul(48))
        .saturating_add(entry.import_jir_deps.len().saturating_mul(48))
        .saturating_add(entry.item_live_vec_drops.len().saturating_mul(48));
    total.max(1)
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PhaseOCacheStats {
    pub(crate) entries: usize,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) partial_hits: u64,
}

#[derive(Debug)]
struct PhaseOMemInner {
    entries: BoundedLru<PhaseOKey, Arc<CachedPartitionPhaseO>>,
    latest_by_pid: BTreeMap<PartitionId, PhaseOKey>,
    partial_hits: u64,
}

/// Thread-safe, byte-bounded in-RAM cache for post-Phase-O partition IR (256 MiB default budget),
/// retaining `latest_by_pid` for sound dirty-closure incremental Phase-O inside edited partitions.
#[derive(Debug)]
pub(crate) struct PhaseOMemCache {
    inner: Mutex<PhaseOMemInner>,
}

impl Default for PhaseOMemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PhaseOMemCache {
    pub(crate) fn new() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_PHASE_O_MEM_BYTES)
    }

    pub(crate) fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(PhaseOMemInner {
                entries: BoundedLru::new(max_bytes),
                latest_by_pid: BTreeMap::new(),
                partial_hits: 0,
            }),
        }
    }

    pub(crate) fn get(&self, key: PhaseOKey) -> Option<Arc<CachedPartitionPhaseO>> {
        let hit = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.phase_o_hit");
        }
        hit
    }

    pub(crate) fn get_latest_for_partition(
        &self,
        pid: &PartitionId,
    ) -> Option<Arc<CachedPartitionPhaseO>> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = *guard.latest_by_pid.get(pid)?;
        if let Some(entry) = guard.entries.touch_peek(&key).map(Arc::clone) {
            Some(entry)
        } else {
            guard.latest_by_pid.remove(pid);
            None
        }
    }

    pub(crate) fn record_partial_hit(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.partial_hits = guard.partial_hits.saturating_add(1);
        drop(guard);
        record_daemon_profile_hit("daemon.phase_o_partial_hit");
    }

    pub(crate) fn insert(
        &self,
        pid: PartitionId,
        key: PhaseOKey,
        entry: Arc<CachedPartitionPhaseO>,
    ) {
        // Fail closed: never cache a partition with failed witnesses.
        if entry.witnesses_failed > 0 {
            return;
        }
        let bytes = estimate_phase_o_bytes(&entry);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Replace any superseded entry for the same `PartitionId` so repeated edits to one
        // partition never retain stale copies that evict clean sibling partitions.
        if let Some(old_key) = guard.latest_by_pid.get(&pid).copied() {
            if old_key != key {
                drop(guard.entries.remove(&old_key));
            }
        }
        if guard.entries.insert(key, entry, bytes) {
            guard.latest_by_pid.insert(pid, key);
        } else {
            guard.latest_by_pid.remove(&pid);
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .total_weight()
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let freed = guard.entries.evict_to_weight(target_bytes);
        if guard.entries.is_empty() {
            guard.latest_by_pid.clear();
        }
        freed
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> PhaseOCacheStats {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PhaseOCacheStats {
            entries: guard.entries.len(),
            hits: guard.entries.hits(),
            misses: guard.entries.misses(),
            partial_hits: guard.partial_hits,
        }
    }

    pub(crate) fn clear(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.entries.clear();
        guard.latest_by_pid.clear();
    }
}

/// 128-bit content key for [`PartitionAbiMemCache`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct PartitionAbiKey(Hash128);

impl PartitionAbiKey {
    #[inline]
    pub(crate) const fn from_hash(hash: Hash128) -> Self {
        Self(hash)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn as_hash(self) -> Hash128 {
        self.0
    }
}

fn estimate_abi_plan_bytes(plan: &AbiPlan) -> usize {
    let mut total = std::mem::size_of::<AbiPlan>()
        .saturating_add(plan.flat_map().len().saturating_mul(160))
        .saturating_add(plan.touched_names().len().saturating_mul(48))
        .saturating_add(plan.clones().len().saturating_mul(96))
        .saturating_add(plan.spill_names().len().saturating_mul(32));
    for name in plan.touched_names() {
        total = total.saturating_add(name.as_str().len());
    }
    for (clone, source) in plan.clones() {
        total = total
            .saturating_add(clone.as_str().len())
            .saturating_add(source.as_str().len());
    }
    total.max(1)
}

/// Compact per-item local facts proving whether an edited function altered any input to
/// partition-local `effects`, `abi_flat`, `bstr_abi`, `zero_offset`, or `screen_partition_abi`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ItemAbiSnapshotFacts {
    /// Canonical hash of metadata + `item.refs` + signature + parameter carriers + `host_str`
    /// + `abi_excluded` + `<name>$n1*` collision names + aggregate/candidate classification
    /// + `returns_baseline`.
    pub(crate) meta_and_sig_hash: Hash128,
    /// Hash of `scan_one_func` outputs (`named`, `dropped`, `callees`, `excluded`,
    /// `result_used`, `invoke_call_sites`, `unmodeled_refs`, `caller_location`).
    pub(crate) scan_facts_hash: Hash128,
    /// Deterministic hash of `(direct_calls, loop_calls)` matching `abi_screen::compute_hot_items`.
    pub(crate) hot_calls_hash: Hash128,
    /// Exact op count matching `zero_offset::func_zero_offset_op_count` for `max_cloned_ops` checks.
    pub(crate) zero_offset_ops: usize,
    /// Digest of `caller_accepts_result` + `MutRef` `store_view_ty` checks (present ONLY for
    /// non-candidate callers of items with potential flat results or `MutRef` params).
    pub(crate) caller_result_hash: Option<Hash128>,
    /// Sorted deduplicated direct `ItemId` callees observed by `scan_one_func`.
    pub(crate) direct_callee_ids: Vec<ItemId>,
    /// Compact encoding of `effects::Summaries::usable(name)` (`0` = Top/absent, non-zero =
    /// `(purity, may_unwind, may_abort)`).
    pub(crate) summary_bits: u8,
    /// Cached per-function `LocalEffectsSummary` enabling sub-millisecond incremental
    /// `effects::compute_from_local_summaries` verification when an edited function's local
    /// effects change.
    pub(crate) local_effects: Option<crate::analysis::effects::LocalEffectsSummary>,
    /// Whether `part_funcs.get(name)` was `Ok(_)`.
    pub(crate) is_ok: bool,
}

/// Strongly retained owner of an immutable [`Interns`] table, enabling ABA-free `Arc::ptr_eq`
/// identity checks across daemon links without raw pointer keys across drops.
#[derive(Clone, Debug)]
pub(crate) enum RetainedInternsOwner {
    Interns(Arc<Interns>),
    Object(Arc<mires_object::object::Object>),
}

impl RetainedInternsOwner {
    #[inline]
    pub(crate) fn same_owner(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Interns(a), Self::Interns(b)) => Arc::ptr_eq(a, b),
            (Self::Object(a), Self::Object(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// Cached partition-local [`AbiPlan`] plus per-item canonical hashes, pre-screening candidate
/// plan, and caller-only verification facts enabling O(|changed|) incremental reuse on edited
/// partitions (including edits to callers of flattened callees).
#[derive(Debug)]
pub(crate) struct CachedPartitionAbiSnapshot {
    pub(crate) env_key: Hash128,
    /// Screened final [`AbiPlan`] for this partition.
    pub(crate) plan: Arc<AbiPlan>,
    /// Pre-screening candidate [`AbiPlan`] enabling targeted re-screening of ONLY the economic
    /// groups touched by edited caller-only functions.
    pub(crate) candidate: Arc<AbiPlan>,
    pub(crate) item_hashes: BTreeMap<JsName, Hash128>,
    pub(crate) item_facts: BTreeMap<JsName, Arc<ItemAbiSnapshotFacts>>,
    /// Owned items that are themselves flattened targets/clones/candidates, `SliceSort*`,
    /// `bstr_abi` candidates, or `site_retargeted_callers` (editing any of these fails closed).
    pub(crate) planned_or_candidate_names: Arc<BTreeSet<JsName>>,
    /// `ItemId`s of every item in `planned_or_candidate_names` (plus uncalled candidates).
    pub(crate) planned_or_candidate_item_ids: Arc<BTreeSet<ItemId>>,
    /// Partition-level caller-only verification state (`bstr_abi`, `caller_accepts_result`,
    /// `MutRef` `store_view_ty`, and `zero_offset` GFP/mixed-clone state).
    pub(crate) caller_check: Arc<crate::plan::abi_flat::PartitionAbiCallerCheck>,
    /// Strongly retained `Arc` owners for every `Ok` item's `Interns` in this partition,
    /// guarding `fast_key` against ABA reuse and `Interns` renumbering.
    pub(crate) fast_interns_pool: Vec<RetainedInternsOwner>,
    /// Exhaustive raw-IR + metadata + env key valid iff every `Ok` item's `RetainedInternsOwner`
    /// matches `fast_interns_pool` via `Arc::ptr_eq`, bypassing `hash_func_canonical` and
    /// `TypeId` Merkle closure hashing on unchanged partitions.
    pub(crate) fast_key: Option<PartitionAbiKey>,
}

fn estimate_abi_snapshot_bytes(snap: &CachedPartitionAbiSnapshot) -> usize {
    let mut total = estimate_abi_plan_bytes(&snap.plan)
        .saturating_add(estimate_abi_plan_bytes(&snap.candidate))
        .saturating_add(snap.item_hashes.len().saturating_mul(64))
        .saturating_add(snap.item_facts.len().saturating_mul(160))
        .saturating_add(snap.planned_or_candidate_names.len().saturating_mul(48))
        .saturating_add(snap.planned_or_candidate_item_ids.len().saturating_mul(32))
        .saturating_add(snap.caller_check.potential_params.len().saturating_mul(128))
        .saturating_add(snap.caller_check.potential_results.len().saturating_mul(96))
        .saturating_add(snap.caller_check.mut_ref_shapes.len().saturating_mul(96));
    if let Some(zo) = &snap.caller_check.zero_offset_state {
        total = total
            .saturating_add(zo.final_param_zero.len().saturating_mul(48))
            .saturating_add(zo.killing_callers.len().saturating_mul(48))
            .saturating_add(zo.mixed_zero_callers.len().saturating_mul(48))
            .saturating_add(zo.mixed_cand_slots.len().saturating_mul(48));
    }
    for fact in snap.item_facts.values() {
        total = total.saturating_add(
            fact.direct_callee_ids
                .len()
                .saturating_mul(std::mem::size_of::<ItemId>()),
        );
        if let Some(le) = &fact.local_effects {
            total = total
                .saturating_add(std::mem::size_of::<
                    crate::analysis::effects::LocalEffectsSummary,
                >())
                .saturating_add(
                    le.direct_deps
                        .len()
                        .saturating_add(le.extra_graph_callees.len())
                        .saturating_mul(32),
                )
                .saturating_add(
                    le.indirect_sig_tys
                        .len()
                        .saturating_add(le.extra_graph_indirect_sigs.len())
                        .saturating_add(le.reified_cast_fn_ptr_tys.len())
                        .saturating_mul(8),
                )
                .saturating_add(le.reified_fn_ptrs.len().saturating_mul(32));
        }
    }
    total.max(1)
}

const MAX_CACHED_ABI_TY_CLOSURE_OWNERS: usize = 256;

#[derive(Debug)]
struct CachedAbiTypeClosures {
    owner: RetainedInternsOwner,
    opaque_hash: Hash128,
    digests: Arc<LookupMap<TypeId, Hash128>>,
}

#[derive(Debug)]
struct PartitionAbiMemInner {
    max_entries: usize,
    entries: BoundedLru<PartitionAbiKey, Arc<AbiPlan>>,
    latest_by_pid: BoundedLru<PartitionId, Arc<CachedPartitionAbiSnapshot>>,
    incremental_hits: u64,
    fast_hits: u64,
    ty_closures: Vec<CachedAbiTypeClosures>,
}

/// Thread-safe, entry- and byte-bounded in-RAM cache for screened per-partition [`AbiPlan`]s
/// (4,096 entries / 64 MiB default budget), plus per-partition incremental snapshots.
#[derive(Debug)]
pub(crate) struct PartitionAbiMemCache {
    inner: Mutex<PartitionAbiMemInner>,
}

impl Default for PartitionAbiMemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PartitionAbiMemCache {
    pub(crate) fn new() -> Self {
        Self::with_limits(DEFAULT_MAX_PART_ABI_ENTRIES, DEFAULT_MAX_PART_ABI_MEM_BYTES)
    }

    pub(crate) fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(PartitionAbiMemInner {
                max_entries,
                entries: BoundedLru::new(max_bytes),
                latest_by_pid: BoundedLru::new(max_bytes),
                incremental_hits: 0,
                fast_hits: 0,
                ty_closures: Vec::new(),
            }),
        }
    }

    pub(crate) fn lookup_type_digests(
        &self,
        owner: &RetainedInternsOwner,
        opaque_hash: Hash128,
    ) -> Option<Arc<LookupMap<TypeId, Hash128>>> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pos = guard
            .ty_closures
            .iter()
            .position(|e| e.opaque_hash == opaque_hash && e.owner.same_owner(owner))?;
        let last = guard.ty_closures.len() - 1;
        if pos != last {
            let entry = guard.ty_closures.remove(pos);
            guard.ty_closures.push(entry);
        }
        Some(Arc::clone(&guard.ty_closures[last].digests))
    }

    pub(crate) fn merge_type_digests(
        &self,
        owner: RetainedInternsOwner,
        opaque_hash: Hash128,
        new_digests: LookupMap<TypeId, Hash128>,
    ) -> Arc<LookupMap<TypeId, Hash128>> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pos) = guard
            .ty_closures
            .iter()
            .position(|e| e.opaque_hash == opaque_hash && e.owner.same_owner(&owner))
        {
            let mut merged = (*guard.ty_closures[pos].digests).clone();
            merged.extend(new_digests.into_sorted_vec());
            let arc = Arc::new(merged);
            let mut entry = guard.ty_closures.remove(pos);
            entry.digests = Arc::clone(&arc);
            guard.ty_closures.push(entry);
            return arc;
        }
        let arc = Arc::new(new_digests);
        if guard.ty_closures.len() >= MAX_CACHED_ABI_TY_CLOSURE_OWNERS {
            guard.ty_closures.remove(0);
        }
        guard.ty_closures.push(CachedAbiTypeClosures {
            owner,
            opaque_hash,
            digests: Arc::clone(&arc),
        });
        arc
    }

    pub(crate) fn record_fast_hit(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.fast_hits = guard.fast_hits.saturating_add(1);
        drop(guard);
        record_daemon_profile_hit("daemon.part_abi_hit");
        record_daemon_profile_hit("daemon.part_abi_fast_hit");
    }

    pub(crate) fn get(&self, key: PartitionAbiKey) -> Option<Arc<AbiPlan>> {
        let hit = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.part_abi_hit");
        }
        hit
    }

    pub(crate) fn get_latest_for_partition(
        &self,
        pid: &PartitionId,
    ) -> Option<Arc<CachedPartitionAbiSnapshot>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .latest_by_pid
            .get(pid)
            .map(Arc::clone)
    }

    pub(crate) fn record_incremental_hit(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.incremental_hits = guard.incremental_hits.saturating_add(1);
        drop(guard);
        record_daemon_profile_hit("daemon.part_abi_inc_hit");
    }

    pub(crate) fn insert(&self, key: PartitionAbiKey, plan: Arc<AbiPlan>) {
        let bytes = estimate_abi_plan_bytes(&plan);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.max_entries == 0 {
            let _ = guard.entries.remove(&key);
            return;
        }
        if guard.entries.touch_peek(&key).is_none() {
            while guard.entries.len() >= guard.max_entries {
                if guard.entries.evict_oldest().is_none() {
                    break;
                }
            }
        }
        guard.entries.insert(key, plan, bytes);
    }

    pub(crate) fn insert_with_snapshot(
        &self,
        pid: PartitionId,
        key: PartitionAbiKey,
        snapshot: Arc<CachedPartitionAbiSnapshot>,
    ) {
        let plan_bytes = estimate_abi_plan_bytes(&snapshot.plan);
        let snap_bytes = estimate_abi_snapshot_bytes(&snapshot);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.max_entries == 0 {
            drop(guard.entries.remove(&key));
            guard.latest_by_pid.clear();
            return;
        }
        if guard.entries.touch_peek(&key).is_none() {
            while guard.entries.len() >= guard.max_entries {
                if guard.entries.evict_oldest().is_none() {
                    break;
                }
            }
        }
        guard
            .entries
            .insert(key, Arc::clone(&snapshot.plan), plan_bytes);
        let max_snap_bytes = guard.latest_by_pid.max_weight();
        if snap_bytes <= max_snap_bytes {
            if guard.latest_by_pid.touch_peek(&pid).is_none() {
                while guard.latest_by_pid.len() >= guard.max_entries {
                    if guard.latest_by_pid.evict_oldest().is_none() {
                        break;
                    }
                }
            }
            guard.latest_by_pid.insert(pid, snapshot, snap_bytes);
        } else {
            drop(guard.latest_by_pid.remove(&pid));
        }
    }

    #[cfg(test)]
    pub(crate) fn latest_snapshot_len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .latest_by_pid
            .len()
    }

    #[cfg(test)]
    pub(crate) fn latest_snapshot_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .latest_by_pid
            .total_weight()
    }

    #[cfg(test)]
    pub(crate) fn incremental_hits(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .incremental_hits
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    #[cfg(test)]
    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .total_weight()
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .entries
            .total_weight()
            .saturating_add(guard.latest_by_pid.total_weight())
            .saturating_add(guard.ty_closures.len().saturating_mul(4096))
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let current = guard
            .entries
            .total_weight()
            .saturating_add(guard.latest_by_pid.total_weight())
            .saturating_add(guard.ty_closures.len().saturating_mul(4096));
        let mut excess = current.saturating_sub(target_bytes);
        if excess == 0 {
            return 0;
        }
        let mut freed_total = 0usize;
        if excess > 0 && !guard.ty_closures.is_empty() {
            let tc_bytes = guard.ty_closures.len().saturating_mul(4096);
            guard.ty_closures.clear();
            excess = excess.saturating_sub(tc_bytes);
            freed_total = freed_total.saturating_add(tc_bytes);
        }
        if excess > 0 {
            let cur_snap = guard.latest_by_pid.total_weight();
            let freed = guard
                .latest_by_pid
                .evict_to_weight(cur_snap.saturating_sub(excess));
            excess = excess.saturating_sub(freed);
            freed_total = freed_total.saturating_add(freed);
        }
        if excess > 0 {
            let cur_ent = guard.entries.total_weight();
            let freed = guard
                .entries
                .evict_to_weight(cur_ent.saturating_sub(excess));
            freed_total = freed_total.saturating_add(freed);
        }
        freed_total
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> CacheStats {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        CacheStats {
            entries: guard.entries.len(),
            hits: guard.entries.hits().saturating_add(guard.fast_hits),
            misses: guard.entries.misses(),
        }
    }

    pub(crate) fn clear(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.entries.clear();
        guard.latest_by_pid.clear();
        guard.ty_closures.clear();
    }
}

/// 128-bit content key for [`OptFuncMemCache`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct OptFuncKey(Hash128);

impl OptFuncKey {
    #[inline]
    pub(crate) const fn from_hash(hash: Hash128) -> Self {
        Self(hash)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn as_hash(self) -> Hash128 {
        self.0
    }
}

/// Cached post-optimizer verified SSA function and exact [`OptStats`] shared across
/// `b1_field_effects.opt` and `prepare_opt_func`.
#[derive(Debug)]
pub(crate) struct CachedOptFunc {
    pub(crate) func: VerifiedFunc<AbiRewritten>,
    pub(crate) stats: OptStats,
}

fn estimate_opt_func_bytes(entry: &CachedOptFunc) -> usize {
    std::mem::size_of::<CachedOptFunc>()
        .saturating_add(estimate_func_bytes(entry.func.as_func()))
        .max(1)
}

/// Thread-safe, byte-bounded in-RAM cache for post-`opt` `VerifiedFunc<AbiRewritten>` functions
/// (128 MiB default budget).
#[derive(Debug)]
pub(crate) struct OptFuncMemCache {
    inner: Mutex<BoundedLru<OptFuncKey, Arc<CachedOptFunc>>>,
}

impl Default for OptFuncMemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl OptFuncMemCache {
    pub(crate) fn new() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_OPT_FN_MEM_BYTES)
    }

    pub(crate) fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(BoundedLru::new(max_bytes)),
        }
    }

    pub(crate) fn get(&self, key: OptFuncKey) -> Option<Arc<CachedOptFunc>> {
        let hit = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.opt_fn_hit");
        }
        hit
    }

    pub(crate) fn insert(&self, key: OptFuncKey, entry: Arc<CachedOptFunc>) {
        if entry.stats.witnesses_failed > 0 {
            return;
        }
        let bytes = estimate_opt_func_bytes(&entry);
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, entry, bytes);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_weight()
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .evict_to_weight(target_bytes)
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

    pub(crate) fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

/// 128-bit content key for [`PrepareApplyMemCache`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct PrepareApplyKey(Hash128);

impl PrepareApplyKey {
    #[inline]
    pub(crate) const fn from_hash(hash: Hash128) -> Self {
        Self(hash)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn as_hash(self) -> Hash128 {
        self.0
    }
}

/// Cached post-`prepare_apply` JS payload and [`ItemLexFacts`] reused by both
/// [`PrepareApplyMemCache`] and [`CachedFnLower::Streamed`].
#[derive(Clone, Debug)]
pub(crate) struct CachedPrepareApply {
    pub(crate) js: String,
    pub(crate) refs: BTreeSet<JsName>,
    pub(crate) map: ItemMap,
    pub(crate) dts: Option<crate::dts::Dts>,
    pub(crate) zombies: Vec<Zombie>,
    pub(crate) lex_facts: ItemLexFacts,
    /// Subset of `refs` present in `VerifyConfig::known_globals` when cached.
    pub(crate) defined_deps: Vec<JsName>,
    /// Subset of `refs` present in `VerifyConfig::spills` when cached.
    pub(crate) spill_deps: Vec<JsName>,
    /// Whether `refs` contained `VerifyConfig::sentinel_err` when cached.
    pub(crate) uses_sentinel_err: bool,
}

fn estimate_item_map_bytes(map: &ItemMap) -> usize {
    let mut total = std::mem::size_of::<ItemMap>().saturating_add(
        map.segments
            .len()
            .saturating_mul(std::mem::size_of::<mires_object::object::MapSegment>()),
    );
    for s in &map.sources {
        total = total.saturating_add(s.len() + std::mem::size_of::<String>());
    }
    for n in &map.names {
        total = total.saturating_add(n.len() + std::mem::size_of::<String>());
    }
    total
}

fn estimate_lex_facts_bytes(lex: &ItemLexFacts) -> usize {
    let mut total = std::mem::size_of::<ItemLexFacts>();
    for m in &lex.rt_members {
        total = total.saturating_add(m.len() + std::mem::size_of::<String>());
    }
    for m in &lex.unknown_rt_members {
        total = total.saturating_add(m.len() + std::mem::size_of::<String>());
    }
    for r in &lex.mutated_refs {
        total = total.saturating_add(r.as_str().len() + std::mem::size_of::<JsName>());
    }
    total
}

fn estimate_prepare_apply_bytes(entry: &CachedPrepareApply) -> usize {
    let mut total = std::mem::size_of::<CachedPrepareApply>()
        .saturating_add(entry.js.len())
        .saturating_add(estimate_item_map_bytes(&entry.map))
        .saturating_add(estimate_lex_facts_bytes(&entry.lex_facts));
    for r in &entry.refs {
        total = total.saturating_add(r.as_str().len() + std::mem::size_of::<JsName>());
    }
    for z in &entry.zombies {
        total = total
            .saturating_add(z.loc.len())
            .saturating_add(z.message.len())
            .saturating_add(std::mem::size_of::<Zombie>());
    }
    for d in &entry.defined_deps {
        total = total.saturating_add(d.as_str().len() + std::mem::size_of::<JsName>());
    }
    for s in &entry.spill_deps {
        total = total.saturating_add(s.as_str().len() + std::mem::size_of::<JsName>());
    }
    if entry.dts.is_some() {
        total = total.saturating_add(256);
    }
    total.max(1)
}

#[derive(Debug)]
struct PrepareApplyMemInner {
    entries: BoundedLru<PrepareApplyKey, Arc<CachedPrepareApply>>,
    validated_hits: u64,
    validated_misses: u64,
}

/// Thread-safe, byte-bounded in-RAM cache for post-`prepare_apply` rendered JS and lex facts
/// (128 MiB default budget).
#[derive(Debug)]
pub(crate) struct PrepareApplyMemCache {
    inner: Mutex<PrepareApplyMemInner>,
}

impl Default for PrepareApplyMemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PrepareApplyMemCache {
    pub(crate) fn new() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_PREPARE_APPLY_MEM_BYTES)
    }

    pub(crate) fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(PrepareApplyMemInner {
                entries: BoundedLru::new(max_bytes),
                validated_hits: 0,
                validated_misses: 0,
            }),
        }
    }

    /// Touches and returns a candidate cached entry without recording a validated hit yet.
    /// Callers MUST validate `defined_deps` + `refusal` and then call [`Self::record_hit`] or
    /// [`Self::record_miss`].
    pub(crate) fn peek(&self, key: PrepareApplyKey) -> Option<Arc<CachedPrepareApply>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .touch_peek(&key)
            .map(Arc::clone)
    }

    pub(crate) fn record_hit(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.validated_hits = guard.validated_hits.saturating_add(1);
        drop(guard);
        record_daemon_profile_hit("daemon.prepare_apply_hit");
    }

    pub(crate) fn record_miss(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.validated_misses = guard.validated_misses.saturating_add(1);
    }

    pub(crate) fn insert(&self, key: PrepareApplyKey, entry: Arc<CachedPrepareApply>) {
        let bytes = estimate_prepare_apply_bytes(&entry);
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .insert(key, entry, bytes);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .total_weight()
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .evict_to_weight(target_bytes)
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> CacheStats {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        CacheStats {
            entries: guard.entries.len(),
            hits: guard.validated_hits,
            misses: guard.validated_misses,
        }
    }

    pub(crate) fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .clear();
    }
}

/// 128-bit content key for [`FnLowerMemCache`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct FnLowerKey(Hash128);

impl FnLowerKey {
    #[inline]
    pub(crate) const fn from_hash(hash: Hash128) -> Self {
        Self(hash)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn as_hash(self) -> Hash128 {
        self.0
    }
}

/// Cloneable lowered item payload retained in [`CachedFnLower::Retained`].
#[derive(Clone, Debug)]
pub(crate) struct CachedLoweredBody {
    pub(crate) decl: jsast::Stmt,
    pub(crate) ast_verified: bool,
    pub(crate) refs: BTreeSet<JsName>,
    pub(crate) names: Vec<(String, String)>,
    pub(crate) loc: Option<jsast::Loc>,
    pub(crate) dts: Option<crate::dts::Dts>,
    pub(crate) zombies: Vec<Zombie>,
    pub(crate) bigints: BTreeSet<String>,
    pub(crate) hoisted_consts: BTreeMap<JsName, jsast::Expr>,
    /// Subset of `refs` present in `defined` when lowered (checked on hit under
    /// `witness::enabled()` so `ast_verified` stays sound).
    pub(crate) defined_deps: Vec<JsName>,
}

/// Cached post-lowering function payload for [`FnLowerMemCache`].
#[derive(Debug)]
pub(crate) enum CachedFnLower {
    /// Hoist-free function already streamed through `prepare_apply` (its `jsast::Stmt` AST was
    /// dropped after rendering).
    Streamed {
        apply_key: Hash128,
        pre_apply_refs: BTreeSet<JsName>,
        has_dts: bool,
        hoist_facts: crate::link::compile::HoistSkippedItemFacts,
        prepared: CachedPrepareApply,
    },
    /// Function whose full AST was retained for Stage 6 (`hoist_consts` / BigInt hoisting /
    /// partition-scoped hoisting).
    Retained { body: CachedLoweredBody },
}

enum AstSizeNode<'a> {
    Stmt(&'a jsast::Stmt),
    Expr(&'a jsast::Expr),
}

fn estimate_ast_bytes(root: AstSizeNode<'_>) -> usize {
    let mut total = 0usize;
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            AstSizeNode::Stmt(stmt) => {
                total = total.saturating_add(std::mem::size_of::<jsast::Stmt>());
                match stmt {
                    jsast::Stmt::ExprStmt(e) | jsast::Stmt::Throw(e) => {
                        stack.push(AstSizeNode::Expr(e));
                    }
                    jsast::Stmt::Let(n, init) => {
                        total = total.saturating_add(n.len());
                        if let Some(e) = init {
                            stack.push(AstSizeNode::Expr(e));
                        }
                    }
                    jsast::Stmt::Lets(decls) => {
                        for (n, init) in decls {
                            total = total.saturating_add(n.len() + 32);
                            if let Some(e) = init {
                                stack.push(AstSizeNode::Expr(e));
                            }
                        }
                    }
                    jsast::Stmt::Const(n, e) => {
                        total = total.saturating_add(n.len());
                        stack.push(AstSizeNode::Expr(e));
                    }
                    jsast::Stmt::Return(opt) => {
                        if let Some(e) = opt {
                            stack.push(AstSizeNode::Expr(e));
                        }
                    }
                    jsast::Stmt::If(c, t, e) => {
                        stack.push(AstSizeNode::Expr(c));
                        for s in t {
                            stack.push(AstSizeNode::Stmt(s));
                        }
                        if let Some(eb) = e {
                            for s in eb {
                                stack.push(AstSizeNode::Stmt(s));
                            }
                        }
                    }
                    jsast::Stmt::Switch(d, cases) => {
                        stack.push(AstSizeNode::Expr(d));
                        for case in cases {
                            for t in case.tests() {
                                stack.push(AstSizeNode::Expr(t));
                            }
                            for s in case.body() {
                                stack.push(AstSizeNode::Stmt(s));
                            }
                        }
                    }
                    jsast::Stmt::Labeled(l, inner) => {
                        total = total.saturating_add(l.len());
                        stack.push(AstSizeNode::Stmt(inner));
                    }
                    jsast::Stmt::LoopForever(body) | jsast::Stmt::Block(body) => {
                        for s in body {
                            stack.push(AstSizeNode::Stmt(s));
                        }
                    }
                    jsast::Stmt::While(c, body) => {
                        stack.push(AstSizeNode::Expr(c));
                        for s in body {
                            stack.push(AstSizeNode::Stmt(s));
                        }
                    }
                    jsast::Stmt::TryCatch {
                        body,
                        binding,
                        handler,
                    } => {
                        total = total.saturating_add(binding.len());
                        for s in body {
                            stack.push(AstSizeNode::Stmt(s));
                        }
                        for s in handler {
                            stack.push(AstSizeNode::Stmt(s));
                        }
                    }
                    jsast::Stmt::FunctionDecl { name, params, body } => {
                        total = total.saturating_add(name.len());
                        for p in params {
                            total = total.saturating_add(p.len() + std::mem::size_of::<String>());
                        }
                        for s in body {
                            stack.push(AstSizeNode::Stmt(s));
                        }
                    }
                    jsast::Stmt::Continue(opt) | jsast::Stmt::Break(opt) => {
                        if let Some(l) = opt {
                            total = total.saturating_add(l.len());
                        }
                    }
                    jsast::Stmt::Import { source, .. } | jsast::Stmt::Comment(source) => {
                        total = total.saturating_add(source.len());
                    }
                    jsast::Stmt::Loc(_) => {}
                }
            }
            AstSizeNode::Expr(expr) => {
                total = total.saturating_add(std::mem::size_of::<jsast::Expr>());
                match expr {
                    jsast::Expr::BigInt(s)
                    | jsast::Expr::Str(s)
                    | jsast::Expr::Ident(s)
                    | jsast::Expr::Raw(s) => {
                        total = total.saturating_add(s.len());
                    }
                    jsast::Expr::Member(obj, prop) => {
                        total = total.saturating_add(prop.len());
                        stack.push(AstSizeNode::Expr(obj));
                    }
                    jsast::Expr::Index(a, b) | jsast::Expr::Binary(_, a, b) => {
                        stack.push(AstSizeNode::Expr(a));
                        stack.push(AstSizeNode::Expr(b));
                    }
                    jsast::Expr::Call(callee, args) | jsast::Expr::New(callee, args) => {
                        stack.push(AstSizeNode::Expr(callee));
                        for a in args {
                            stack.push(AstSizeNode::Expr(a.expr()));
                        }
                    }
                    jsast::Expr::Unary(_, inner) => stack.push(AstSizeNode::Expr(inner)),
                    jsast::Expr::Assign(lhs, rhs) | jsast::Expr::CompoundAssign(_, lhs, rhs) => {
                        match lhs {
                            jsast::AssignTarget::Ident(n) => {
                                total = total.saturating_add(n.len());
                            }
                            jsast::AssignTarget::Member { object, prop } => {
                                total = total.saturating_add(prop.as_str().len());
                                stack.push(AstSizeNode::Expr(object));
                            }
                            jsast::AssignTarget::Index(o, i) => {
                                stack.push(AstSizeNode::Expr(o));
                                stack.push(AstSizeNode::Expr(i));
                            }
                        }
                        stack.push(AstSizeNode::Expr(rhs));
                    }
                    jsast::Expr::Cond(c, t, f) => {
                        stack.push(AstSizeNode::Expr(c));
                        stack.push(AstSizeNode::Expr(t));
                        stack.push(AstSizeNode::Expr(f));
                    }
                    jsast::Expr::Object(entries) => {
                        for (k, v) in entries {
                            total = total.saturating_add(k.as_str().len() + 24);
                            stack.push(AstSizeNode::Expr(v));
                        }
                    }
                    jsast::Expr::Array(elems) => {
                        for e in elems {
                            stack.push(AstSizeNode::Expr(e.expr()));
                        }
                    }
                    jsast::Expr::Arrow(params, body) => {
                        for p in params {
                            total = total.saturating_add(p.len() + std::mem::size_of::<String>());
                        }
                        match body {
                            jsast::ArrowBody::Expr(e) => stack.push(AstSizeNode::Expr(e)),
                            jsast::ArrowBody::Block(stmts) => {
                                for s in stmts {
                                    stack.push(AstSizeNode::Stmt(s));
                                }
                            }
                        }
                    }
                    jsast::Expr::Seq(items) => {
                        for e in items {
                            stack.push(AstSizeNode::Expr(e));
                        }
                    }
                    jsast::Expr::Num(_)
                    | jsast::Expr::Bool(_)
                    | jsast::Expr::Undefined
                    | jsast::Expr::Null => {}
                }
            }
        }
    }
    total
}

fn estimate_fn_lower_bytes(entry: &CachedFnLower) -> usize {
    let bytes = match entry {
        CachedFnLower::Streamed {
            pre_apply_refs,
            prepared,
            ..
        } => {
            let mut total = std::mem::size_of::<CachedFnLower>()
                .saturating_add(estimate_prepare_apply_bytes(prepared))
                .saturating_add(256);
            for r in pre_apply_refs {
                total = total.saturating_add(r.as_str().len() + std::mem::size_of::<JsName>());
            }
            total
        }
        CachedFnLower::Retained { body } => {
            let mut total = std::mem::size_of::<CachedFnLower>()
                .saturating_add(estimate_ast_bytes(AstSizeNode::Stmt(&body.decl)));
            for r in &body.refs {
                total = total.saturating_add(r.as_str().len() + std::mem::size_of::<JsName>());
            }
            for (a, b) in &body.names {
                total = total.saturating_add(a.len() + b.len() + 48);
            }
            for bi in &body.bigints {
                total = total.saturating_add(bi.len() + std::mem::size_of::<String>());
            }
            for (k, v) in &body.hoisted_consts {
                total = total
                    .saturating_add(k.as_str().len() + std::mem::size_of::<JsName>())
                    .saturating_add(estimate_ast_bytes(AstSizeNode::Expr(v)));
            }
            for d in &body.defined_deps {
                total = total.saturating_add(d.as_str().len() + std::mem::size_of::<JsName>());
            }
            total
        }
    };
    bytes.max(1)
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct FnLowerCacheStats {
    pub(crate) entries: usize,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) streamed_hits: u64,
    pub(crate) retained_hits: u64,
}

#[derive(Debug)]
struct FnLowerMemInner {
    entries: BoundedLru<FnLowerKey, Arc<CachedFnLower>>,
    streamed_hits: u64,
    retained_hits: u64,
    misses: u64,
}

/// Thread-safe, byte-bounded in-RAM cache for post-lowering functions (`Streamed` & `Retained`,
/// 256 MiB default budget).
#[derive(Debug)]
pub(crate) struct FnLowerMemCache {
    inner: Mutex<FnLowerMemInner>,
}

impl Default for FnLowerMemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl FnLowerMemCache {
    pub(crate) fn new() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_FN_LOWER_MEM_BYTES)
    }

    pub(crate) fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(FnLowerMemInner {
                entries: BoundedLru::new(max_bytes),
                streamed_hits: 0,
                retained_hits: 0,
                misses: 0,
            }),
        }
    }

    /// Touches and returns a candidate cached entry without recording a validated hit yet.
    /// Callers MUST validate `apply_key` / `ref_may_be_const_or_static` / `refusal` and then call
    /// [`Self::record_streamed_hit`], [`Self::record_retained_hit`], or [`Self::record_miss`].
    pub(crate) fn peek(&self, key: FnLowerKey) -> Option<Arc<CachedFnLower>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .touch_peek(&key)
            .map(Arc::clone)
    }

    pub(crate) fn record_streamed_hit(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.streamed_hits = guard.streamed_hits.saturating_add(1);
        drop(guard);
        record_daemon_profile_hit("daemon.fn_lower_streamed_hit");
    }

    pub(crate) fn record_retained_hit(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retained_hits = guard.retained_hits.saturating_add(1);
        drop(guard);
        record_daemon_profile_hit("daemon.fn_lower_retained_hit");
    }

    pub(crate) fn record_miss(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.misses = guard.misses.saturating_add(1);
    }

    pub(crate) fn insert(&self, key: FnLowerKey, entry: Arc<CachedFnLower>) {
        let bytes = estimate_fn_lower_bytes(&entry);
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .insert(key, entry, bytes);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .total_weight()
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .evict_to_weight(target_bytes)
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> FnLowerCacheStats {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        FnLowerCacheStats {
            entries: guard.entries.len(),
            hits: guard.streamed_hits.saturating_add(guard.retained_hits),
            misses: guard.misses,
            streamed_hits: guard.streamed_hits,
            retained_hits: guard.retained_hits,
        }
    }

    pub(crate) fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .clear();
    }
}

/// Default in-RAM budget for deserialized Stage 1 `repr`/`heap`/`ecast` partition facts (16 MiB).
const DEFAULT_MAX_STAGE1_FACTS_MEM_BYTES: usize = 16 * 1024 * 1024;
/// Default in-RAM budget for per-item Stage 1c heap scan facts (12 MiB).
const DEFAULT_MAX_ITEM_HEAP_FACTS_MEM_BYTES: usize = 12 * 1024 * 1024;
/// Default in-RAM budget for incremental Stage 1b `&str` provenance snapshots (8 MiB).
const DEFAULT_MAX_STR_PROV_SNAPSHOT_MEM_BYTES: usize = 8 * 1024 * 1024;

/// Thread-safe, byte-bounded in-RAM cache of deserialized Stage 1 per-partition facts
/// (`PartitionReprFacts`, `PartitionHeapFacts`, `PartitionErasedCastFacts`) so warm daemon links
/// skip disk reads and postcard decoding on Stage 1 hits.
#[derive(Debug)]
pub(crate) struct Stage1FactsMemCache {
    repr_facts: Mutex<BoundedLru<ReprFactsKey, Arc<PartitionReprFacts>>>,
    heap_facts: Mutex<BoundedLru<HeapFactsKey, Arc<PartitionHeapFacts>>>,
    ecast_facts: Mutex<BoundedLru<ErasedCastFactsKey, Arc<PartitionErasedCastFacts>>>,
}

impl Default for Stage1FactsMemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl Stage1FactsMemCache {
    pub(crate) fn new() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_STAGE1_FACTS_MEM_BYTES)
    }

    pub(crate) fn with_max_bytes(max_bytes: usize) -> Self {
        let repr_budget = (max_bytes / 4).max(1);
        let heap_budget = (max_bytes / 2).max(1);
        let ecast_budget = (max_bytes / 4).max(1);
        Self {
            repr_facts: Mutex::new(BoundedLru::new(repr_budget)),
            heap_facts: Mutex::new(BoundedLru::new(heap_budget)),
            ecast_facts: Mutex::new(BoundedLru::new(ecast_budget)),
        }
    }

    pub(crate) fn get_repr(&self, key: ReprFactsKey) -> Option<Arc<PartitionReprFacts>> {
        let hit = self
            .repr_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.stage1_repr_hit");
        }
        hit
    }

    pub(crate) fn insert_repr(
        &self,
        key: ReprFactsKey,
        facts: Arc<PartitionReprFacts>,
        weight_bytes: usize,
    ) {
        self.repr_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, facts, weight_bytes.max(1));
    }

    pub(crate) fn get_heap(&self, key: HeapFactsKey) -> Option<Arc<PartitionHeapFacts>> {
        let hit = self
            .heap_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.stage1_heap_hit");
        }
        hit
    }

    pub(crate) fn insert_heap(&self, key: HeapFactsKey, facts: Arc<PartitionHeapFacts>) {
        let weight = facts.estimated_bytes();
        self.heap_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, facts, weight);
    }

    pub(crate) fn get_ecast(
        &self,
        key: ErasedCastFactsKey,
    ) -> Option<Arc<PartitionErasedCastFacts>> {
        let hit = self
            .ecast_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.stage1_ecast_hit");
        }
        hit
    }

    pub(crate) fn insert_ecast(
        &self,
        key: ErasedCastFactsKey,
        facts: Arc<PartitionErasedCastFacts>,
        weight_bytes: usize,
    ) {
        self.ecast_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, facts, weight_bytes.max(1));
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        let repr = self
            .repr_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_weight();
        let heap = self
            .heap_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_weight();
        let ecast = self
            .ecast_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_weight();
        repr.saturating_add(heap).saturating_add(ecast)
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        let before = self.estimated_bytes();
        let mut excess = before.saturating_sub(target_bytes);
        if excess == 0 {
            return 0;
        }
        let mut freed_total = 0usize;
        if excess > 0 {
            let mut guard = self
                .ecast_facts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cur = guard.total_weight();
            let freed = guard.evict_to_weight(cur.saturating_sub(excess));
            excess = excess.saturating_sub(freed);
            freed_total = freed_total.saturating_add(freed);
        }
        if excess > 0 {
            let mut guard = self
                .repr_facts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cur = guard.total_weight();
            let freed = guard.evict_to_weight(cur.saturating_sub(excess));
            excess = excess.saturating_sub(freed);
            freed_total = freed_total.saturating_add(freed);
        }
        if excess > 0 {
            let mut guard = self
                .heap_facts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cur = guard.total_weight();
            let freed = guard.evict_to_weight(cur.saturating_sub(excess));
            freed_total = freed_total.saturating_add(freed);
        }
        freed_total
    }

    pub(crate) fn clear(&self) {
        self.repr_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.heap_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.ecast_facts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

/// 128-bit content key for [`ItemHeapFactsMemCache`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct ItemHeapFactKey(Hash128);

impl ItemHeapFactKey {
    #[inline]
    pub(crate) const fn from_hash(hash: Hash128) -> Self {
        Self(hash)
    }
}

/// Thread-safe, byte-bounded in-RAM cache of per-item Stage 1c heap scan results so 1-line edits
/// inside large `CrateCoalesced` partitions reuse unchanged items' heap/PtrWorld scans in RAM.
#[derive(Debug)]
pub(crate) struct ItemHeapFactsMemCache {
    inner: Mutex<BoundedLru<ItemHeapFactKey, Arc<ScannedItemHeapFact>>>,
}

impl Default for ItemHeapFactsMemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ItemHeapFactsMemCache {
    pub(crate) fn new() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_ITEM_HEAP_FACTS_MEM_BYTES)
    }

    pub(crate) fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(BoundedLru::new(max_bytes)),
        }
    }

    pub(crate) fn get(&self, key: ItemHeapFactKey) -> Option<Arc<ScannedItemHeapFact>> {
        let hit = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.item_heap_hit");
        }
        hit
    }

    pub(crate) fn insert(&self, key: ItemHeapFactKey, fact: Arc<ScannedItemHeapFact>) {
        let weight = fact.estimated_bytes();
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, fact, weight);
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_weight()
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .evict_to_weight(target_bytes)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    pub(crate) fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

/// 128-bit context key for [`StrProvSnapshotMemCache`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct StrProvSnapshotCtxKey(Hash128);

impl StrProvSnapshotCtxKey {
    #[inline]
    pub(crate) const fn from_hash(hash: Hash128) -> Self {
        Self(hash)
    }
}

/// Thread-safe, byte-bounded in-RAM cache of Stage 1b `&str` provenance snapshots enabling
/// sound incremental verification of small edits without whole-program decoding or analysis.
#[derive(Debug)]
pub(crate) struct StrProvSnapshotMemCache {
    inner: Mutex<BoundedLru<StrProvSnapshotCtxKey, Arc<StrProvSnapshot>>>,
}

impl Default for StrProvSnapshotMemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl StrProvSnapshotMemCache {
    pub(crate) fn new() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_STR_PROV_SNAPSHOT_MEM_BYTES)
    }

    pub(crate) fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(BoundedLru::new(max_bytes)),
        }
    }

    pub(crate) fn get(&self, key: StrProvSnapshotCtxKey) -> Option<Arc<StrProvSnapshot>> {
        let hit = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .map(Arc::clone);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.strprov_snapshot_hit");
        }
        hit
    }

    pub(crate) fn insert(&self, key: StrProvSnapshotCtxKey, snapshot: Arc<StrProvSnapshot>) {
        let weight = snapshot.estimated_bytes();
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, snapshot, weight);
    }

    pub(crate) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_weight()
    }

    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .evict_to_weight(target_bytes)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    pub(crate) fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

/// Logical target identity used by [`LinkCaches::begin_daemon_link`] to detect when a daemon
/// switches to linking a different binary/test target (e.g., across crates in `cargo mires test`
/// or `oracle/run-upstream-crates.mjs`) while preserving 100% of caches across edit-rebuild cycles
/// of the same target — including transitions from Cargo's output path to isolated leaf-replay
/// output paths.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DaemonLinkTarget {
    pub(crate) crate_name: String,
    pub(crate) crate_type: String,
    pub(crate) test_main: Option<String>,
    pub(crate) profile: Option<mires_object::opts::Profile>,
}

/// Combined in-RAM caches threaded explicitly into link invocations (owned by a running daemon).
#[derive(Debug)]
pub(crate) struct LinkCaches {
    pub(crate) objects: ObjectFileCache,
    pub(crate) partitions: Arc<PartitionMemCache>,
    pub(crate) dev_esm_written: DevEsmWrittenCache,
    pub(crate) rlib_bases: RlibBaseCache,
    pub(crate) pre_abi_fns: PreAbiFuncMemCache,
    pub(crate) phase_o_parts: PhaseOMemCache,
    pub(crate) part_abis: PartitionAbiMemCache,
    pub(crate) opt_fns: OptFuncMemCache,
    pub(crate) fn_lowers: FnLowerMemCache,
    pub(crate) prepare_applies: PrepareApplyMemCache,
    pub(crate) stage1_facts: Stage1FactsMemCache,
    pub(crate) item_heap_facts: ItemHeapFactsMemCache,
    pub(crate) str_prov_snapshots: StrProvSnapshotMemCache,
    pub(crate) post_o_b1: crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache,
    pub(crate) phase_c_analyses: crate::link::compile::phase_c_cache::PhaseCAnalysesMemCache,
    total_mem_budget_bytes: usize,
    last_link_target: Mutex<Option<DaemonLinkTarget>>,
}

impl Default for LinkCaches {
    fn default() -> Self {
        Self::new()
    }
}

impl LinkCaches {
    pub(crate) fn new() -> Self {
        Self::with_total_mem_budget(DEFAULT_MAX_DAEMON_TOTAL_MEM_BYTES)
    }

    pub(crate) fn with_total_mem_budget(total_mem_budget_bytes: usize) -> Self {
        Self {
            objects: ObjectFileCache::new(),
            partitions: Arc::new(PartitionMemCache::new()),
            dev_esm_written: DevEsmWrittenCache::new(),
            rlib_bases: RlibBaseCache::new(),
            pre_abi_fns: PreAbiFuncMemCache::new(),
            phase_o_parts: PhaseOMemCache::new(),
            part_abis: PartitionAbiMemCache::new(),
            opt_fns: OptFuncMemCache::new(),
            fn_lowers: FnLowerMemCache::new(),
            prepare_applies: PrepareApplyMemCache::new(),
            stage1_facts: Stage1FactsMemCache::new(),
            item_heap_facts: ItemHeapFactsMemCache::new(),
            str_prov_snapshots: StrProvSnapshotMemCache::new(),
            post_o_b1: crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache::new(),
            phase_c_analyses: crate::link::compile::phase_c_cache::PhaseCAnalysesMemCache::new(),
            total_mem_budget_bytes,
            last_link_target: Mutex::new(None),
        }
    }

    pub(crate) fn partitions_arc(&self) -> Arc<PartitionMemCache> {
        Arc::clone(&self.partitions)
    }

    /// Returns the total estimated resident bytes across all byte-tracked caches in this
    /// [`LinkCaches`] instance (including [`PostOB1MemCache`]).
    pub(crate) fn estimated_total_bytes(&self) -> usize {
        self.objects
            .total_bytes()
            .saturating_add(self.rlib_bases.total_bytes())
            .saturating_add(self.partitions.total_bytes())
            .saturating_add(self.pre_abi_fns.total_bytes())
            .saturating_add(self.phase_o_parts.total_bytes())
            .saturating_add(self.part_abis.estimated_bytes())
            .saturating_add(self.opt_fns.total_bytes())
            .saturating_add(self.fn_lowers.total_bytes())
            .saturating_add(self.prepare_applies.total_bytes())
            .saturating_add(self.stage1_facts.estimated_bytes())
            .saturating_add(self.item_heap_facts.total_bytes())
            .saturating_add(self.str_prov_snapshots.total_bytes())
            .saturating_add(self.post_o_b1.estimated_bytes())
            .saturating_add(self.phase_c_analyses.estimated_bytes())
    }

    /// Releases target-specific mid/late pipeline caches before starting a link for a different
    /// `(crate_name, crate_type, test_main, profile)` target so multi-crate workers do not keep
    /// the previous crate's whole-program SSA/AST caches alive while the next crate links, while
    /// preserving shared `objects`/`partitions` (e.g. `core`/`alloc`/`std`) and keeping 100% of
    /// caches warm across repeated edit-rebuild cycles of the same target.
    pub(crate) fn begin_daemon_link(&self, target: DaemonLinkTarget) {
        let switched_target = {
            let mut guard = self
                .last_link_target
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let changed = guard.as_ref().is_some_and(|prev| prev != &target);
            *guard = Some(target);
            changed
        };
        if switched_target {
            self.post_o_b1.clear();
            self.phase_c_analyses.clear();
            self.prepare_applies.clear();
            self.fn_lowers.clear();
            self.opt_fns.clear();
            self.pre_abi_fns.clear();
            self.phase_o_parts.clear();
            self.part_abis.clear();
            self.rlib_bases.clear();
            self.str_prov_snapshots.clear();
            self.item_heap_facts.clear();
            self.stage1_facts.clear();
            let keep_parts = (self.total_mem_budget_bytes / 4).min(32 * 1024 * 1024);
            let keep_objs = (self.total_mem_budget_bytes / 4).min(64 * 1024 * 1024);
            let _freed_parts = self.partitions.trim_to_bytes(keep_parts);
            let _freed_objs = self.objects.trim_to_bytes(keep_objs);
        }
        self.phase_c_analyses.begin_link();
    }

    /// Enforces the process-wide daemon memory budget (`self.total_mem_budget_bytes`) across all
    /// caches (including [`PostOB1MemCache`]) by deterministically evicting least-recently-used
    /// entries in rebuildable priority order until [`Self::estimated_total_bytes`] is at most
    /// `self.total_mem_budget_bytes`.
    ///
    /// Returns the total estimated bytes freed.
    pub(crate) fn enforce_global_memory_budget(&self) -> usize {
        self.trim_all_to_budget(self.total_mem_budget_bytes)
    }

    /// Deterministically trims all caches in rebuildable priority order until
    /// [`Self::estimated_total_bytes`] is at most `budget_bytes`.
    pub(crate) fn trim_all_to_budget(&self, budget_bytes: usize) -> usize {
        let total = self.estimated_total_bytes();
        let mut excess = total.saturating_sub(budget_bytes);
        if excess == 0 {
            return 0;
        }

        let mut freed_total = 0usize;
        let mut trim_step = |cur: usize, trim: &dyn Fn(usize) -> usize| {
            if excess == 0 || cur == 0 {
                return;
            }
            let target = cur.saturating_sub(excess);
            let freed = trim(target);
            excess = excess.saturating_sub(freed);
            freed_total = freed_total.saturating_add(freed);
        };

        // Deterministic ROI-ordered eviction: drop lowest ms/MiB or redundant caches first
        // (`prepare_applies`, `pre_abi_fns`, `partitions`, then re-readable `objects` /
        // `rlib_bases` and cold Round-1 `opt_fns`), preserving the highest-leverage single-edit
        // Stage-2 caches (`phase_o_parts`, `fn_lowers`, `phase_c_analyses`, `post_o_b1`,
        // `part_abis`, and Stage-1 summaries) as long as possible.
        trim_step(self.prepare_applies.total_bytes(), &|t| {
            self.prepare_applies.trim_to_bytes(t)
        });
        trim_step(self.pre_abi_fns.total_bytes(), &|t| {
            self.pre_abi_fns.trim_to_bytes(t)
        });
        trim_step(self.partitions.total_bytes(), &|t| {
            self.partitions.trim_to_bytes(t)
        });
        // Before evicting parsed `.o`/`.rlib` objects, drop `InternsSnapshot`-pinning Phase-C
        // caches (`prehashed_interns`, `boundary_exclusions`, `canon_opt_outcomes`) so evicted
        // `Arc<Object>` allocations are actually released back to the allocator.
        trim_step(1, &|_| self.phase_c_analyses.clear_interns_pinned_caches());
        trim_step(self.objects.total_bytes(), &|t| {
            self.objects.trim_to_bytes(t)
        });
        trim_step(self.rlib_bases.total_bytes(), &|t| {
            self.rlib_bases.trim_to_bytes(t)
        });
        trim_step(self.opt_fns.total_bytes(), &|t| {
            self.opt_fns.trim_to_bytes(t)
        });
        trim_step(self.phase_o_parts.total_bytes(), &|t| {
            self.phase_o_parts.trim_to_bytes(t)
        });
        trim_step(self.fn_lowers.total_bytes(), &|t| {
            self.fn_lowers.trim_to_bytes(t)
        });
        trim_step(self.phase_c_analyses.estimated_bytes(), &|t| {
            self.phase_c_analyses.trim_to_bytes(t)
        });
        trim_step(self.post_o_b1.estimated_bytes(), &|t| {
            self.post_o_b1.trim_to_bytes(t)
        });
        trim_step(self.part_abis.estimated_bytes(), &|t| {
            self.part_abis.trim_to_bytes(t)
        });
        trim_step(self.item_heap_facts.total_bytes(), &|t| {
            self.item_heap_facts.trim_to_bytes(t)
        });
        trim_step(self.str_prov_snapshots.total_bytes(), &|t| {
            self.str_prov_snapshots.trim_to_bytes(t)
        });
        trim_step(self.stage1_facts.estimated_bytes(), &|t| {
            self.stage1_facts.trim_to_bytes(t)
        });

        freed_total
    }

    /// Clears every in-RAM cache held by this [`LinkCaches`] instance.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "exposed for daemon cache invalidation and unit tests"
        )
    )]
    pub(crate) fn clear(&self) {
        self.objects.clear();
        self.partitions.clear();
        self.dev_esm_written.clear();
        self.rlib_bases.clear();
        self.pre_abi_fns.clear();
        self.phase_o_parts.clear();
        self.part_abis.clear();
        self.opt_fns.clear();
        self.fn_lowers.clear();
        self.prepare_applies.clear();
        self.stage1_facts.clear();
        self.item_heap_facts.clear();
        self.str_prov_snapshots.clear();
        self.post_o_b1.clear();
        self.phase_c_analyses.clear();
        *self
            .last_link_target
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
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
        let resolved: Vec<String> = crate::env::parse_rsc_local_dirs(&val)
            .into_iter()
            .map(|p| {
                if p.is_relative() {
                    if let Some(dir) = cwd.as_deref() {
                        return dir.join(p).to_string_lossy().into_owned();
                    }
                }
                p.to_string_lossy().into_owned()
            })
            .collect();
        env.insert(
            crate::env::ENV_RSC_LOCAL_DIRS.to_owned(),
            resolved.join("\n"),
        );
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
        let rsc_local_dirs: Vec<PathBuf> = env
            .get(crate::env::ENV_RSC_LOCAL_DIRS)
            .map(|raw| {
                crate::env::parse_rsc_local_dirs(raw)
                    .into_iter()
                    .map(|p| {
                        if p.is_relative() {
                            if let Some(dir) = cwd.as_deref() {
                                return dir.join(p);
                            }
                        }
                        p
                    })
                    .collect()
            })
            .unwrap_or_default();
        let _env_guard = ScopedEnvGuard::apply(env);
        let _strict_guard = crate::StrictZeroFailuresGuard::scoped(effective_strict);
        self.caches.begin_daemon_link(DaemonLinkTarget {
            crate_name: manifest.crate_name.clone(),
            crate_type: manifest.crate_type.clone(),
            test_main: test_main_sym.clone(),
            profile: manifest.opts.profile(),
        });
        let (errors, mut captured_stderr) = crate::link::run_for_daemon(
            &manifest,
            crate::link::LinkRunOptions {
                test_main: test_main_sym.as_deref(),
                caches: Some(&self.caches),
                rsc_split,
                rsc_client_specifiers: &rsc_client_specifiers,
                rsc_local_dirs: &rsc_local_dirs,
            },
        );
        // Immediately release stale `InternsSnapshot` (`Arc<Object>` / `Arc<Interns>`) pins from
        // superseded edits so old object files never accumulate across repeated edit cycles.
        let _pruned_interns = self.caches.phase_c_analyses.prune_stale_interns_snapshots();
        let cost_profile = crate::env::knob_enabled(EnvKnob::CostProfile);
        let mem_before = self.caches.estimated_total_bytes();
        let before_breakdown = if cost_profile {
            Some(format!(
                "mires-cost-profile: daemon.mem.pre_trim_kb={} objects_kb={} rlib_kb={} parts_kb={} pre_abi_kb={} phase_o_kb={} part_abi_kb={} opt_fns_kb={} fn_lowers_kb={} prepare_kb={} stage1_kb={} item_heap_kb={} strprov_kb={} post_o_b1_kb={} phase_c_kb={}\n",
                mem_before / 1024,
                self.caches.objects.total_bytes() / 1024,
                self.caches.rlib_bases.total_bytes() / 1024,
                self.caches.partitions.total_bytes() / 1024,
                self.caches.pre_abi_fns.total_bytes() / 1024,
                self.caches.phase_o_parts.total_bytes() / 1024,
                self.caches.part_abis.estimated_bytes() / 1024,
                self.caches.opt_fns.total_bytes() / 1024,
                self.caches.fn_lowers.total_bytes() / 1024,
                self.caches.prepare_applies.total_bytes() / 1024,
                self.caches.stage1_facts.estimated_bytes() / 1024,
                self.caches.item_heap_facts.total_bytes() / 1024,
                self.caches.str_prov_snapshots.total_bytes() / 1024,
                self.caches.post_o_b1.estimated_bytes() / 1024,
                self.caches.phase_c_analyses.estimated_bytes() / 1024,
            ))
        } else {
            None
        };
        let freed = self.caches.enforce_global_memory_budget();
        if let Some(pre_line) = before_breakdown {
            captured_stderr.push_str(&pre_line);
            captured_stderr.push_str(&format!(
                "mires-cost-profile: daemon.mem.before_kb={} freed_kb={} after_kb={} objects_kb={} rlib_kb={} parts_kb={} pre_abi_kb={} phase_o_kb={} part_abi_kb={} opt_fns_kb={} fn_lowers_kb={} prepare_kb={} stage1_kb={} item_heap_kb={} strprov_kb={} post_o_b1_kb={} phase_c_kb={}\n",
                mem_before / 1024,
                freed / 1024,
                self.caches.estimated_total_bytes() / 1024,
                self.caches.objects.total_bytes() / 1024,
                self.caches.rlib_bases.total_bytes() / 1024,
                self.caches.partitions.total_bytes() / 1024,
                self.caches.pre_abi_fns.total_bytes() / 1024,
                self.caches.phase_o_parts.total_bytes() / 1024,
                self.caches.part_abis.estimated_bytes() / 1024,
                self.caches.opt_fns.total_bytes() / 1024,
                self.caches.fn_lowers.total_bytes() / 1024,
                self.caches.prepare_applies.total_bytes() / 1024,
                self.caches.stage1_facts.estimated_bytes() / 1024,
                self.caches.item_heap_facts.total_bytes() / 1024,
                self.caches.str_prov_snapshots.total_bytes() / 1024,
                self.caches.post_o_b1.estimated_bytes() / 1024,
                self.caches.phase_c_analyses.estimated_bytes() / 1024,
            ));
        }

        DaemonResponse::LinkResult {
            exit_code: u8::from(errors > 0),
            stderr: captured_stderr,
            stdout: String::new(),
        }
    }

    /// Post-link OS RSS safeguard (Linux `/proc/self/status` `VmRSS`) invoked after the client has
    /// already received its `LinkResult` frame.
    ///
    /// Under glibc multi-threaded malloc arenas, linking a large crate can leave >1.5 GiB of
    /// fragmented arena pages retained in RSS even after caches trim cleanly. Returning `true`
    /// tells the accept loop to exit gracefully so the OS immediately reclaims 100% of arena pages
    /// while the next build transparently auto-spawns a clean daemon if needed.
    #[cfg(target_os = "linux")]
    pub(crate) fn check_post_link_rss_pressure(&self) -> bool {
        const LINUX_RSS_SOFT_TRIM_BYTES: usize = 1792 * 1024 * 1024;
        const LINUX_RSS_HARD_RECYCLE_BYTES: usize = 2560 * 1024 * 1024;

        let Some(rss) = read_linux_self_vm_rss_bytes() else {
            return false;
        };
        if rss <= LINUX_RSS_SOFT_TRIM_BYTES {
            return false;
        }
        let _freed = self
            .caches
            .trim_all_to_budget(self.caches.total_mem_budget_bytes / 2);
        read_linux_self_vm_rss_bytes().is_some_and(|after| after > LINUX_RSS_HARD_RECYCLE_BYTES)
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    pub(crate) fn check_post_link_rss_pressure(&self) -> bool {
        false
    }
}

/// Parses the `VmRSS:` line (in KiB) from Linux `/proc/self/status` into exact bytes.
#[cfg(any(target_os = "linux", test))]
fn parse_proc_status_vm_rss_bytes(status: &str) -> Option<usize> {
    for line in status.lines() {
        let Some(rest) = line.strip_prefix("VmRSS:") else {
            continue;
        };
        let kib: usize = rest.split_whitespace().next()?.parse().ok()?;
        return kib.checked_mul(1024);
    }
    None
}

#[cfg(target_os = "linux")]
fn read_linux_self_vm_rss_bytes() -> Option<usize> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    parse_proc_status_vm_rss_bytes(&status)
}

// -------------------------------------------------------------------------------------------
// Unix domain socket server & client (`#[cfg(unix)]`) + clean non-Unix stubs
// -------------------------------------------------------------------------------------------

#[cfg(unix)]
mod transport {
    use std::fs;
    use std::io;
    use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use super::{
        decode_request, decode_response, encode_request, encode_response, read_frame, write_frame,
        DaemonProcessor, DaemonRequest, DaemonResponse, LinkCaches,
    };

    const CONTROL_IO_TIMEOUT: Duration = Duration::from_secs(2);
    const PING_LIVENESS_TIMEOUT: Duration = Duration::from_millis(250);
    const LINK_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
    const LINK_READ_TIMEOUT: Duration = Duration::from_secs(180);
    const DEFAULT_CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(30);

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

    /// Spawns a background thread watching `reader` for EOF (typically parent stdin) and cleanly
    /// signalling the already-bound daemon at `sock` to shut down.
    pub(crate) fn spawn_eof_watcher<R: io::Read + Send + 'static>(
        mut reader: R,
        sock: PathBuf,
        shutdown_flag: Arc<AtomicBool>,
    ) -> io::Result<std::thread::JoinHandle<()>> {
        std::thread::Builder::new()
            .name("mires-daemon-stdin-watch".to_owned())
            .spawn(move || {
                let mut buf = [0u8; 32];
                loop {
                    match reader.read(&mut buf) {
                        Ok(0) => break,
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(err) => {
                            eprintln!(
                                "warning: mires-link daemon stdin watcher read failed: {err}"
                            );
                            break;
                        }
                        Ok(_) => {}
                    }
                }
                shutdown_flag.store(true, Ordering::Release);
                if let Err(err) = send_control_request(&sock, &DaemonRequest::Shutdown) {
                    if !matches!(
                        err.kind(),
                        io::ErrorKind::NotFound
                            | io::ErrorKind::ConnectionRefused
                            | io::ErrorKind::ConnectionReset
                            | io::ErrorKind::BrokenPipe
                            | io::ErrorKind::UnexpectedEof
                    ) {
                        eprintln!(
                            "warning: mires-link daemon stdin watcher shutdown notify failed: {err}"
                        );
                    }
                }
            })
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
            let listener = match UnixListener::bind(socket_path) {
                Ok(listener) => listener,
                Err(err) if err.kind() != io::ErrorKind::AddrInUse => return Err(err),
                Err(_) => Self::recover_stale_socket_and_bind(socket_path)?,
            };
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

        fn recover_stale_socket_and_bind(socket_path: &Path) -> io::Result<UnixListener> {
            let meta = match fs::symlink_metadata(socket_path) {
                Ok(meta) => meta,
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    return UnixListener::bind(socket_path);
                }
                Err(err) => return Err(err),
            };
            if !meta.file_type().is_socket() {
                return Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    format!(
                        "daemon socket path `{}` already exists and is not a Unix socket",
                        socket_path.display()
                    ),
                ));
            }
            let before_dev_ino = (meta.dev(), meta.ino());

            // Only unlink an existing Unix socket after verifying `connect` returns
            // `ConnectionRefused` twice on the exact same `(dev, ino)` so we never unlink a
            // live or concurrently-bound daemon's socket.
            for probe in 0..2 {
                match UnixStream::connect(socket_path) {
                    Ok(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::AddrInUse,
                            format!(
                                "daemon socket `{}` is already in use by a live process",
                                socket_path.display()
                            ),
                        ));
                    }
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {
                        return UnixListener::bind(socket_path);
                    }
                    Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
                        if socket_dev_ino(socket_path) != Some(before_dev_ino) {
                            return Err(io::Error::new(
                                io::ErrorKind::AddrInUse,
                                format!(
                                    "daemon socket `{}` was replaced by another process",
                                    socket_path.display()
                                ),
                            ));
                        }
                        if probe == 1 {
                            if let Err(rm_err) = fs::remove_file(socket_path) {
                                if rm_err.kind() != io::ErrorKind::NotFound {
                                    return Err(rm_err);
                                }
                            }
                            return UnixListener::bind(socket_path);
                        }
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
                    Err(err) => return Err(err),
                }
            }
            UnixListener::bind(socket_path)
        }

        #[cfg(test)]
        pub(crate) fn serve(self) -> io::Result<()> {
            self.serve_with_idle_timeout(None)
        }

        #[cfg(test)]
        pub(crate) fn serve_with_idle_timeout(
            self,
            idle_timeout: Option<Duration>,
        ) -> io::Result<()> {
            self.serve_with_options(idle_timeout, DEFAULT_CLIENT_IO_TIMEOUT, None)
        }

        pub(crate) fn serve_with_options(
            self,
            idle_timeout: Option<Duration>,
            client_io_timeout: Duration,
            shutdown_flag: Option<Arc<AtomicBool>>,
        ) -> io::Result<()> {
            if idle_timeout.is_some() {
                self.listener.set_nonblocking(true)?;
            }
            let mut last_activity = std::time::Instant::now();
            loop {
                if shutdown_flag
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::Acquire))
                {
                    break;
                }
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
                if let Err(err) = stream
                    .set_read_timeout(Some(client_io_timeout))
                    .and_then(|()| stream.set_write_timeout(Some(client_io_timeout)))
                {
                    // On macOS (XNU), `setsockopt(SO_RCVTIMEO/SO_SNDTIMEO)` returns `EINVAL` when
                    // the peer closed before `accept()` (e.g. a liveness probe); drop quietly.
                    if !matches!(
                        err.kind(),
                        io::ErrorKind::InvalidInput
                            | io::ErrorKind::ConnectionReset
                            | io::ErrorKind::BrokenPipe
                            | io::ErrorKind::NotConnected
                    ) {
                        eprintln!(
                            "warning: mires-link daemon failed to configure client socket timeout: {err}"
                        );
                    }
                    last_activity = std::time::Instant::now();
                    continue;
                }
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
                let (response, mut shutdown) = self.processor.handle(request);
                let was_link = matches!(response, DaemonResponse::LinkResult { .. });
                if let Ok(encoded) = encode_response(&response) {
                    if write_frame(&mut stream, &encoded).is_err() {
                        // Client disconnected before reading response.
                    }
                }
                drop(stream);
                if !shutdown && was_link && self.processor.check_post_link_rss_pressure() {
                    shutdown = true;
                }
                last_activity = std::time::Instant::now();
                if shutdown {
                    break;
                }
            }
            Ok(())
        }
    }

    #[derive(Debug)]
    pub(super) enum SendLinkError {
        /// Failed before the `RunManifest` frame finished writing to the daemon (connect, ping,
        /// encode, or write failure): safe to fall back to a local link.
        PreDispatch(io::Error),
        /// Failed while reading/decoding the daemon's reply after `RunManifest` was dispatched:
        /// on a read timeout the daemon may still be actively writing `manifest.output`.
        PostDispatchRead(io::Error),
    }

    pub(super) fn send_request_with_timeouts(
        socket_path: &Path,
        request: &DaemonRequest,
        write_timeout: Option<Duration>,
        read_timeout: Option<Duration>,
    ) -> Result<DaemonResponse, SendLinkError> {
        let mut stream = UnixStream::connect(socket_path).map_err(SendLinkError::PreDispatch)?;
        stream
            .set_write_timeout(write_timeout)
            .map_err(SendLinkError::PreDispatch)?;
        stream
            .set_read_timeout(read_timeout)
            .map_err(SendLinkError::PreDispatch)?;
        let encoded = encode_request(request).map_err(SendLinkError::PreDispatch)?;
        write_frame(&mut stream, &encoded).map_err(SendLinkError::PreDispatch)?;
        let reply = read_frame(&mut stream).map_err(SendLinkError::PostDispatchRead)?;
        decode_response(&reply).map_err(SendLinkError::PostDispatchRead)
    }

    pub(super) fn send_control_request(
        socket_path: &Path,
        request: &DaemonRequest,
    ) -> io::Result<DaemonResponse> {
        send_request_with_timeouts(
            socket_path,
            request,
            Some(CONTROL_IO_TIMEOUT),
            Some(CONTROL_IO_TIMEOUT),
        )
        .map_err(|err| match err {
            SendLinkError::PreDispatch(e) | SendLinkError::PostDispatchRead(e) => e,
        })
    }

    pub(super) fn send_link_request_with_timeouts(
        socket_path: &Path,
        request: &DaemonRequest,
        ping_timeout: Duration,
        write_timeout: Duration,
        read_timeout: Duration,
    ) -> Result<DaemonResponse, SendLinkError> {
        // Probe liveness first with a short timeout so a stopped (`SIGSTOP`) or wedged daemon
        // fails over promptly to local linking instead of hanging for the full link read budget.
        match send_request_with_timeouts(
            socket_path,
            &DaemonRequest::Ping,
            Some(ping_timeout),
            Some(ping_timeout),
        ) {
            Ok(DaemonResponse::Pong { .. }) => {}
            Ok(_) => {
                return Err(SendLinkError::PreDispatch(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "daemon returned unexpected response to liveness ping",
                )));
            }
            Err(SendLinkError::PreDispatch(err) | SendLinkError::PostDispatchRead(err)) => {
                return Err(SendLinkError::PreDispatch(err));
            }
        }
        send_request_with_timeouts(
            socket_path,
            request,
            Some(write_timeout),
            Some(read_timeout),
        )
    }

    pub(super) fn send_link_request(
        socket_path: &Path,
        request: &DaemonRequest,
    ) -> Result<DaemonResponse, SendLinkError> {
        send_link_request_with_timeouts(
            socket_path,
            request,
            PING_LIVENESS_TIMEOUT,
            LINK_WRITE_TIMEOUT,
            LINK_READ_TIMEOUT,
        )
    }

    pub(super) fn serve_daemon(
        socket_path: &Path,
        idle_timeout: Option<Duration>,
        watch_parent_stdin: bool,
    ) -> io::Result<()> {
        // Bind the listening socket BEFORE spawning the parent-stdin watcher so early parent exit
        // cannot race before bind and leave an orphaned daemon.
        let server = BoundDaemonServer::bind(socket_path, Arc::new(LinkCaches::new()))?;
        let shutdown_flag = if watch_parent_stdin {
            let flag = Arc::new(AtomicBool::new(false));
            let _watcher =
                spawn_eof_watcher(io::stdin(), socket_path.to_path_buf(), Arc::clone(&flag))?;
            Some(flag)
        } else {
            None
        };
        server.serve_with_options(idle_timeout, DEFAULT_CLIENT_IO_TIMEOUT, shutdown_flag)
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

    #[derive(Debug)]
    pub(super) enum SendLinkError {
        PreDispatch(io::Error),
        #[expect(dead_code, reason = "constructed only on unix transport")]
        PostDispatchRead(io::Error),
    }

    pub(super) fn send_link_request(
        _socket_path: &Path,
        _request: &DaemonRequest,
    ) -> Result<DaemonResponse, SendLinkError> {
        Err(SendLinkError::PreDispatch(unsupported()))
    }

    pub(super) fn serve_daemon(
        _socket_path: &Path,
        _idle_timeout: Option<Duration>,
        _watch_parent_stdin: bool,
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
    match transport::serve_daemon(
        &config.socket_path,
        config.idle_timeout_secs.map(Duration::from_secs),
        config.watch_parent_stdin,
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
        // Once `RunManifest` has been written to a live daemon, a read timeout means the daemon
        // may still be actively linking and writing `manifest.output`. Refuse to launch a
        // concurrent local linker that would race on the same output files.
        Err(transport::SendLinkError::PostDispatchRead(err))
            if matches!(
                err.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            ) =>
        {
            DaemonAttempt::Handled {
                exit_code: 1,
                stderr: format!(
                    "error: mires-link daemon timed out waiting for link result ({err}); \
                     refusing to run a concurrent local link against the same output\n"
                ),
                stdout: String::new(),
            }
        }
        Ok(DaemonResponse::FallbackRequired { .. })
        | Ok(DaemonResponse::Pong { .. })
        | Ok(DaemonResponse::ShuttingDown)
        | Err(transport::SendLinkError::PreDispatch(_))
        | Err(transport::SendLinkError::PostDispatchRead(_)) => DaemonAttempt::Fallback,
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
                root_item_id: None,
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
            rsc_split: None,
            rsc_client_specifiers: Vec::new(),
        };
        assert_eq!(
            try_run_manifest_via_daemon(&sock, &dummy_args),
            DaemonAttempt::Fallback
        );

        // Non-socket regular file at `sock` must fail closed without being unlinked.
        fs::write(&sock, b"not-a-socket").expect("create regular file placeholder");
        let regular_bind = transport::BoundDaemonServer::bind(&sock, Arc::new(LinkCaches::new()));
        assert!(
            regular_bind
                .as_ref()
                .is_err_and(|e| e.kind() == io::ErrorKind::AddrInUse),
            "regular file at socket path must fail closed with AddrInUse"
        );
        assert!(
            sock.is_file(),
            "regular non-socket file must never be unlinked on bind"
        );
        fs::remove_file(&sock).expect("remove regular placeholder");

        // Stale non-listening Unix socket file at `sock` must be cleaned up automatically on bind.
        // On macOS, `std` sets `FD_CLOEXEC` in a second syscall after `socket()`, so a parallel
        // test spawning `node` can briefly inherit the fd until that child exits. Wait until the
        // kernel actually reports `ConnectionRefused` so `sock` is genuinely stale before testing
        // `BoundDaemonServer::bind`'s stale-socket recovery.
        {
            let _dead_listener =
                std::os::unix::net::UnixListener::bind(&sock).expect("create stale test socket");
        }
        assert!(sock.exists(), "dropping UnixListener leaves stale socket");
        let stale_deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < stale_deadline {
            if matches!(
                std::os::unix::net::UnixStream::connect(&sock),
                Err(err) if err.kind() == io::ErrorKind::ConnectionRefused
            ) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        let server = transport::BoundDaemonServer::bind(&sock, Arc::new(LinkCaches::new()))
            .expect("bind daemon socket over stale Unix socket");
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
        let _lock = SERVER_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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
            EnvKnob::FastDev,
            EnvKnob::NativeVec,
            EnvKnob::NativeString,
            EnvKnob::UnboxedBox,
            EnvKnob::DiagFormat,
        ] {
            assert!(per_link.contains(&knob), "{knob} must be PerLink");
        }
        for knob in [
            EnvKnob::Bisect,
            EnvKnob::EmiSeed,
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
            EnvKnob::Bisect,
            EnvKnob::EmiSeed,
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
        let _lock = SERVER_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let _lock = SERVER_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-cache budget, LRU, latest-by-pid, and clear integration test"
    )]
    fn daemon_ram_ir_caches_enforce_budgets_lru_latest_by_pid_and_clear() {
        use mires_jir_ssa::repr::{FuncBuilder, RBlockId, RTerm};
        use mires_object::jir::semantic::{AbiSignature, BodySemantic, DefinitionId, Signature};
        use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};

        let mut interns = Interns::new();
        let unit_ty = TypeId(10);
        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        let dummy_sig = Signature {
            arguments: Vec::new(),
            result: unit_ty,
            abi: AbiSignature::default(),
        };
        let dummy_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let mut fb = FuncBuilder::new(dummy_item, dummy_sig.clone());
        fb.terminate(RBlockId(0), RTerm::Return(None));
        let verified = fb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("empty void fn verifies");
        let interns_arc = Arc::new(interns.clone());
        let _ = interns.intern_str("dummy");

        let mk_pre_abi = || {
            Arc::new(CachedPreAbiFn {
                func: verified.clone(),
                interns: Arc::clone(&interns_arc),
                origins: None,
                base_header: FnBodyHeader {
                    item: dummy_item,
                    semantic: BodySemantic::Ordinary,
                    signature: dummy_sig.clone(),
                    caller_location_tys: Vec::new(),
                    has_host_block_or_extern: false,
                    boundary_call_tys: Vec::new(),
                    boundary_host_helpers: Vec::new(),
                    std_call_crates: Vec::new(),
                },
                direct_call_boundary_tys: Vec::new(),
                jir_link_deps: Vec::new(),
            })
        };

        // 1. `PreAbiFuncMemCache`: byte-budget eviction + stats + `as_hash`.
        let sample = mk_pre_abi();
        let entry_bytes = estimate_pre_abi_fn_bytes(&sample);
        let pre_cache = PreAbiFuncMemCache::with_max_bytes(entry_bytes * 2);
        let k1 = PreAbiFnKey::from_hash(Hash128::of(b"fn1"));
        let k2 = PreAbiFnKey::from_hash(Hash128::of(b"fn2"));
        let k3 = PreAbiFnKey::from_hash(Hash128::of(b"fn3"));
        assert_eq!(k1.as_hash(), Hash128::of(b"fn1"));
        pre_cache.insert(k1, Arc::clone(&sample));
        pre_cache.insert(k2, mk_pre_abi());
        assert_eq!(pre_cache.len(), 2);
        assert_eq!(pre_cache.total_bytes(), entry_bytes * 2);
        assert!(pre_cache.get(k1).is_some()); // touch k1 so k2 is LRU
        pre_cache.insert(k3, mk_pre_abi());
        assert_eq!(pre_cache.len(), 2);
        assert!(pre_cache.get(k2).is_none(), "LRU entry k2 must be evicted");
        assert!(pre_cache.get(k1).is_some());
        assert!(pre_cache.get(k3).is_some());
        assert_eq!(pre_cache.stats().hits, 3);
        assert_eq!(pre_cache.stats().misses, 1);

        // 1b. `PreAbiFnKey::requires_origins` fails closed on `origins: None` and protects
        //     already-cached `origins: Some(...)` entries from being overwritten.
        let orig_key = PreAbiFnKey::from_hash_with_origins_required(Hash128::of(b"orig_fn"), true);
        let orig_cache = PreAbiFuncMemCache::with_max_bytes(entry_bytes * 8);
        orig_cache.insert(orig_key, mk_pre_abi());
        assert_eq!(
            orig_cache.len(),
            0,
            "origins-required key must reject insert with origins: None"
        );
        assert!(orig_cache.get(orig_key).is_none());

        let with_origins = Arc::new(CachedPreAbiFn {
            func: verified.clone(),
            interns: Arc::clone(&interns_arc),
            origins: Some(Arc::new(mires_object::jir::origin::OriginTable {
                origins: mires_object::index_vec::IndexVec::new(),
                statements: Vec::new(),
                terminators: mires_object::index_vec::IndexVec::new(),
                locals: mires_object::index_vec::IndexVec::new(),
                item_path: mires_object::jir::StrId(0),
                root: None,
            })),
            base_header: FnBodyHeader {
                item: dummy_item,
                semantic: BodySemantic::Ordinary,
                signature: dummy_sig.clone(),
                caller_location_tys: Vec::new(),
                has_host_block_or_extern: false,
                boundary_call_tys: Vec::new(),
                boundary_host_helpers: Vec::new(),
                std_call_crates: Vec::new(),
            },
            direct_call_boundary_tys: Vec::new(),
            jir_link_deps: Vec::new(),
        });
        orig_cache.insert(orig_key, with_origins);
        assert_eq!(orig_cache.len(), 1);
        assert!(orig_cache
            .get(orig_key)
            .is_some_and(|e| e.origins.is_some()));
        // Re-inserting an `origins: None` entry under the same key must NOT overwrite it.
        orig_cache.insert(orig_key, mk_pre_abi());
        assert!(
            orig_cache
                .get(orig_key)
                .is_some_and(|e| e.origins.is_some()),
            "origins: None insert must never clobber an existing origins: Some entry"
        );

        // 1c. `InlineBudgetTrace::allows_budget` enforces `[max_accepted, min_rejected)`.
        let trace = crate::opt::inline::InlineBudgetTrace {
            budget: 400,
            max_accepted_budget_after: 380,
            min_rejected_budget_after: 420,
            final_growth: 380,
            hit_program_budget: true,
            ..crate::opt::inline::InlineBudgetTrace::default()
        };
        assert!(trace.allows_budget(380));
        assert!(trace.allows_budget(400));
        assert!(trace.allows_budget(419));
        assert!(!trace.allows_budget(379), "must bail below max_accepted");
        assert!(!trace.allows_budget(420), "must bail at min_rejected");
        assert!(!trace.allows_budget(450), "must bail above min_rejected");

        // 2. `PhaseOMemCache`: fail-closed on `witnesses_failed > 0`, `latest_by_pid`, eviction,
        //    and `partial_hits`.
        let mk_phase_o = |witnesses_failed: u32| {
            Arc::new(CachedPartitionPhaseO {
                funcs: BTreeMap::from([(
                    JsName::new("f".to_owned()),
                    Ok(Arc::new(verified.clone())),
                )]),
                interns_pool: vec![Arc::clone(&interns_arc)],
                item_interns: BTreeMap::from([(JsName::new("f".to_owned()), 0)]),
                origins: BTreeMap::new(),
                summaries: BTreeMap::new(),
                inline_stats: InlineStats::default(),
                devirt_stats: DevirtStats::default(),
                dce_items: BTreeSet::new(),
                fmt_touched: BTreeSet::new(),
                witnesses_recorded: 1,
                witnesses_failed,
                env_key: Hash128::of(b"env"),
                item_fn_keys: BTreeMap::new(),
                import_fn_keys: BTreeMap::new(),
                ext_dep_keys: BTreeMap::new(),
                local_only_callees: BTreeSet::new(),
                imported_sole_callers: BTreeMap::new(),
                item_local_referrers: BTreeMap::new(),
                r1_local_referrers: None,
                inner_round_sole: std::array::from_fn(|_| [None, None]),
                item_pre_inline_bytes: BTreeMap::new(),
                item_post_inline_bytes: BTreeMap::new(),
                item_r1_pre_inline_bytes: BTreeMap::new(),
                item_r1_post_inline_bytes: BTreeMap::new(),
                import_pre_inline_bytes: BTreeMap::new(),
                import_r1_inline_bytes: BTreeMap::new(),
                import_jir_deps: BTreeMap::new(),
                item_pre_inline_refs: BTreeMap::new(),
                item_post_inline_refs: BTreeMap::new(),
                item_pre_o_callees: BTreeMap::new(),
                item_devirt_callees: BTreeMap::new(),
                item_vec_drop_callees: BTreeMap::new(),
                item_live_vec_drops: BTreeMap::new(),
                modified_items: BTreeSet::new(),
                boundary_snapshots: std::array::from_fn(|_| BTreeMap::new()),
                r0_inline_items: BTreeSet::new(),
                r0_trigger_items: BTreeSet::new(),
                r1_modified_items: BTreeSet::new(),
                pre_devirt_items: BTreeSet::new(),
                r0_post_devirt_items: BTreeSet::new(),
                inline_round_traces: std::array::from_fn(|_| [None, None, None]),
                item_round_direct_callees: [BTreeMap::new(), BTreeMap::new()],
                item_inner_round_direct_callees: std::array::from_fn(|_| {
                    [BTreeMap::new(), BTreeMap::new()]
                }),
                part_budget: 24_576,
                r1_part_budget: None,
                max_site_charge: 256,
                inline_growth: 0,
                dirty_flags: PhaseODirtyFlags::empty(),
            })
        };
        let po_sample = mk_phase_o(0);
        let po_bytes = estimate_phase_o_bytes(&po_sample);
        let po_cache = PhaseOMemCache::with_max_bytes(po_bytes * 2);
        let pid_a = PartitionId {
            crate_name: "crate_a".to_owned(),
            bucket: 0,
        };
        let pid_b = PartitionId {
            crate_name: "crate_b".to_owned(),
            bucket: 0,
        };
        let pid_c = PartitionId {
            crate_name: "crate_c".to_owned(),
            bucket: 0,
        };
        let pk_bad = PhaseOKey::from_hash(Hash128::of(b"po_bad"));
        let pk1 = PhaseOKey::from_hash(Hash128::of(b"po1"));
        let pk2 = PhaseOKey::from_hash(Hash128::of(b"po2"));
        let pk3 = PhaseOKey::from_hash(Hash128::of(b"po3"));
        let pk4 = PhaseOKey::from_hash(Hash128::of(b"po4"));
        assert_eq!(pk1.as_hash(), Hash128::of(b"po1"));
        po_cache.insert(pid_a.clone(), pk_bad, mk_phase_o(1));
        assert_eq!(
            po_cache.len(),
            0,
            "PhaseOMemCache must never cache entries with witnesses_failed > 0"
        );
        po_cache.insert(pid_a.clone(), pk1, Arc::clone(&po_sample));
        po_cache.insert(pid_b.clone(), pk2, mk_phase_o(0));
        assert_eq!(po_cache.total_bytes(), po_bytes * 2);
        assert!(po_cache.get_latest_for_partition(&pid_a).is_some());
        po_cache.record_partial_hit();
        // Updating `pid_a` replaces its superseded `pk1` in-place rather than evicting clean
        // sibling `pid_b`.
        po_cache.insert(pid_a.clone(), pk3, mk_phase_o(0));
        assert!(
            po_cache.get(pk1).is_none(),
            "superseded pk1 for pid_a must be replaced on re-insert"
        );
        assert!(po_cache.get(pk3).is_some());
        assert!(
            po_cache.get_latest_for_partition(&pid_b).is_some(),
            "updating pid_a must not evict clean sibling pid_b"
        );
        // Touch `pid_a` (`pk3`) so `pid_b` (`pk2`) is LRU, then insert `pid_c` to force eviction
        // of `pid_b` and verify stale `latest_by_pid` cleanup.
        assert!(po_cache.get(pk3).is_some());
        po_cache.insert(pid_c, pk4, mk_phase_o(0));
        assert!(
            po_cache.get_latest_for_partition(&pid_b).is_none(),
            "evicted pid_b entry must clean up stale latest_by_pid"
        );
        assert_eq!(
            po_cache.stats(),
            PhaseOCacheStats {
                entries: 2,
                hits: 2,
                misses: 1,
                partial_hits: 1,
            }
        );

        // 3. `PartitionAbiMemCache`: enforces BOTH entry-count cap AND byte cap.
        let abi_plan = Arc::new(AbiPlan::default());
        let abi_bytes = estimate_abi_plan_bytes(&abi_plan);
        let abi_cache = PartitionAbiMemCache::with_limits(2, abi_bytes * 10);
        let ak1 = PartitionAbiKey::from_hash(Hash128::of(b"abi1"));
        let ak2 = PartitionAbiKey::from_hash(Hash128::of(b"abi2"));
        let ak3 = PartitionAbiKey::from_hash(Hash128::of(b"abi3"));
        assert_eq!(ak1.as_hash(), Hash128::of(b"abi1"));
        abi_cache.insert(ak1, Arc::clone(&abi_plan));
        abi_cache.insert(ak2, Arc::clone(&abi_plan));
        assert_eq!(abi_cache.len(), 2);
        assert_eq!(abi_cache.total_bytes(), abi_bytes * 2);
        assert!(abi_cache.get(ak1).is_some());
        abi_cache.insert(ak3, Arc::clone(&abi_plan));
        assert_eq!(
            abi_cache.len(),
            2,
            "entry-count cap must evict oldest even with byte headroom"
        );
        assert!(abi_cache.get(ak2).is_none());
        assert!(abi_cache.get(ak1).is_some());
        assert!(abi_cache.get(ak3).is_some());
        assert_eq!(abi_cache.stats().hits, 3);
        assert_eq!(abi_cache.stats().misses, 1);

        // 4. `LinkCaches::clear()` clears the Wave 2B IR caches alongside existing caches.
        let all = LinkCaches::new();
        all.pre_abi_fns.insert(k1, Arc::clone(&sample));
        all.phase_o_parts.insert(pid_a.clone(), pk1, po_sample);
        all.part_abis.insert(ak1, abi_plan);
        assert_eq!(all.pre_abi_fns.len(), 1);
        assert_eq!(all.phase_o_parts.len(), 1);
        assert_eq!(all.part_abis.len(), 1);
        all.clear();
        assert_eq!(all.pre_abi_fns.len(), 0);
        assert_eq!(all.phase_o_parts.len(), 0);
        assert_eq!(all.part_abis.len(), 0);
        assert!(all.phase_o_parts.get_latest_for_partition(&pid_a).is_none());

        // 5. `ram_ir_cache_enabled` fails closed on telemetry/report/conflict options.
        let mut opts_default = Opts::default();
        assert!(ram_ir_cache_enabled(&opts_default));
        opts_default = opts_default.with_optimization_report(Some("/tmp/report.json".to_owned()));
        assert!(!ram_ir_cache_enabled(&opts_default));
    }

    #[test]
    fn daemon_wave2c_caches_enforce_budgets_fail_closed_and_clear() {
        use mires_jir_ssa::repr::{FuncBuilder, RBlockId, RTerm};
        use mires_object::jir::semantic::{AbiSignature, DefinitionId, Signature};
        use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};

        let mut interns = Interns::new();
        let unit_ty = TypeId(0);
        interns.intern_type(TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit_ty),
        });
        let dummy_sig = Signature {
            arguments: Vec::new(),
            result: unit_ty,
            abi: AbiSignature::default(),
        };
        let dummy_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 2,
            },
            instantiation: 2,
        };
        let mut fb = FuncBuilder::new(dummy_item, dummy_sig);
        fb.terminate(RBlockId(0), RTerm::Return(None));
        let verified = fb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("empty void fn verifies");

        // 1. `OptFuncMemCache`: fail-closed witness gate + byte-bounded LRU.
        let opt_ok = Arc::new(CachedOptFunc {
            func: verified.clone().into_abi_rewritten_unchanged(),
            stats: OptStats::default(),
        });
        let opt_bad = Arc::new(CachedOptFunc {
            func: verified.into_abi_rewritten_unchanged(),
            stats: OptStats {
                witnesses_failed: 1,
                ..OptStats::default()
            },
        });
        let opt_bytes = estimate_opt_func_bytes(&opt_ok);
        let opt_cache = OptFuncMemCache::with_max_bytes(opt_bytes * 2);
        let ok_bad = OptFuncKey::from_hash(Hash128::of(b"opt_bad"));
        let ok1 = OptFuncKey::from_hash(Hash128::of(b"opt1"));
        let ok2 = OptFuncKey::from_hash(Hash128::of(b"opt2"));
        let ok3 = OptFuncKey::from_hash(Hash128::of(b"opt3"));
        assert_eq!(ok1.as_hash(), Hash128::of(b"opt1"));
        opt_cache.insert(ok_bad, opt_bad);
        assert_eq!(
            opt_cache.len(),
            0,
            "OptFuncMemCache must never cache entries with witnesses_failed > 0"
        );
        opt_cache.insert(ok1, Arc::clone(&opt_ok));
        opt_cache.insert(ok2, Arc::clone(&opt_ok));
        assert_eq!(opt_cache.total_bytes(), opt_bytes * 2);
        assert!(opt_cache.get(ok1).is_some());
        opt_cache.insert(ok3, Arc::clone(&opt_ok));
        assert!(opt_cache.get(ok2).is_none());
        assert!(opt_cache.get(ok1).is_some());
        assert!(opt_cache.get(ok3).is_some());
        assert_eq!(opt_cache.stats().hits, 3);
        assert_eq!(opt_cache.stats().misses, 1);

        // 2. `PrepareApplyMemCache`: peek + caller-validated hit/miss accounting.
        let pa_sample = Arc::new(CachedPrepareApply {
            js: "function f(){}".to_owned(),
            refs: BTreeSet::new(),
            map: ItemMap::default(),
            dts: None,
            zombies: Vec::new(),
            lex_facts: ItemLexFacts::default(),
            defined_deps: Vec::new(),
            spill_deps: Vec::new(),
            uses_sentinel_err: false,
        });
        let pa_bytes = estimate_prepare_apply_bytes(&pa_sample);
        let pa_cache = PrepareApplyMemCache::with_max_bytes(pa_bytes * 2);
        let pak1 = PrepareApplyKey::from_hash(Hash128::of(b"pa1"));
        let pak2 = PrepareApplyKey::from_hash(Hash128::of(b"pa2"));
        assert_eq!(pak1.as_hash(), Hash128::of(b"pa1"));
        pa_cache.insert(pak1, Arc::clone(&pa_sample));
        assert_eq!(pa_cache.total_bytes(), pa_bytes);
        assert!(pa_cache.peek(pak1).is_some());
        pa_cache.record_hit();
        assert!(pa_cache.peek(pak2).is_none());
        pa_cache.record_miss();
        assert_eq!(pa_cache.stats().hits, 1);
        assert_eq!(pa_cache.stats().misses, 1);

        // 3. `FnLowerMemCache`: `Streamed` and `Retained` variants + byte estimation.
        let fl_streamed = Arc::new(CachedFnLower::Streamed {
            apply_key: Hash128::of(b"apply"),
            pre_apply_refs: BTreeSet::new(),
            has_dts: false,
            hoist_facts: crate::link::compile::HoistSkippedItemFacts::default(),
            prepared: (*pa_sample).clone(),
        });
        let fl_retained = Arc::new(CachedFnLower::Retained {
            body: CachedLoweredBody {
                decl: jsast::function("f", Vec::new(), Vec::new()),
                ast_verified: true,
                refs: BTreeSet::new(),
                names: Vec::new(),
                loc: None,
                dts: None,
                zombies: Vec::new(),
                bigints: BTreeSet::new(),
                hoisted_consts: BTreeMap::new(),
                defined_deps: Vec::new(),
            },
        });
        let fl_cache = FnLowerMemCache::with_max_bytes(1024 * 1024);
        let flk1 = FnLowerKey::from_hash(Hash128::of(b"fl1"));
        let flk2 = FnLowerKey::from_hash(Hash128::of(b"fl2"));
        assert_eq!(flk1.as_hash(), Hash128::of(b"fl1"));
        fl_cache.insert(flk1, Arc::clone(&fl_streamed));
        fl_cache.insert(flk2, Arc::clone(&fl_retained));
        assert!(fl_cache.total_bytes() > 0);
        assert!(fl_cache.peek(flk1).is_some());
        fl_cache.record_streamed_hit();
        assert!(fl_cache.peek(flk2).is_some());
        fl_cache.record_retained_hit();
        assert_eq!(
            fl_cache.stats(),
            FnLowerCacheStats {
                entries: 2,
                hits: 2,
                misses: 0,
                streamed_hits: 1,
                retained_hits: 1,
            }
        );

        // 4. `LinkCaches::clear()` clears all 3 Wave 2C caches cleanly.
        let all = LinkCaches::new();
        all.opt_fns.insert(ok1, opt_ok);
        all.fn_lowers.insert(flk1, fl_streamed);
        all.prepare_applies.insert(pak1, pa_sample);
        assert_eq!(all.opt_fns.len(), 1);
        assert_eq!(all.fn_lowers.len(), 1);
        assert_eq!(all.prepare_applies.len(), 1);
        all.clear();
        assert_eq!(all.opt_fns.len(), 0);
        assert_eq!(all.fn_lowers.len(), 0);
        assert_eq!(all.prepare_applies.len(), 0);
    }

    #[test]
    fn stage1_facts_item_heap_and_strprov_snapshot_ram_caches_round_trip_evict_and_clear() {
        // 1. `Stage1FactsMemCache`: repr/heap/ecast insert, hit, and clear.
        let s1 = Stage1FactsMemCache::new();
        let rk = ReprFactsKey::from_hash(Hash128::of(b"repr1"));
        let hk = HeapFactsKey::from_hash(Hash128::of(b"heap1"));
        let ek = ErasedCastFactsKey::from_hash(Hash128::of(b"ecast1"));
        let repr_val = Arc::new(PartitionReprFacts::default());
        let heap_val = Arc::new(PartitionHeapFacts::default());
        let ecast_val = Arc::new(PartitionErasedCastFacts::default());
        assert!(s1.get_repr(rk).is_none());
        assert!(s1.get_heap(hk).is_none());
        assert!(s1.get_ecast(ek).is_none());
        s1.insert_repr(rk, Arc::clone(&repr_val), 128);
        s1.insert_heap(hk, Arc::clone(&heap_val));
        s1.insert_ecast(ek, Arc::clone(&ecast_val), 64);
        assert!(s1.get_repr(rk).is_some());
        assert!(s1.get_heap(hk).is_some());
        assert!(s1.get_ecast(ek).is_some());
        s1.clear();
        assert!(s1.get_repr(rk).is_none());
        assert!(s1.get_heap(hk).is_none());
        assert!(s1.get_ecast(ek).is_none());

        // 2. `ItemHeapFactsMemCache`: round-trip, LRU eviction, and clear.
        let sample_item = Arc::new(ScannedItemHeapFact::empty_for_test());
        let item_bytes = sample_item.estimated_bytes();
        let item_cache = ItemHeapFactsMemCache::with_max_bytes(item_bytes);
        let ik1 = ItemHeapFactKey::from_hash(Hash128::of(b"ih1"));
        let ik2 = ItemHeapFactKey::from_hash(Hash128::of(b"ih2"));
        item_cache.insert(ik1, Arc::clone(&sample_item));
        assert_eq!(item_cache.len(), 1);
        assert!(item_cache.get(ik1).is_some());
        item_cache.insert(ik2, Arc::clone(&sample_item));
        assert_eq!(item_cache.len(), 1);
        assert!(item_cache.get(ik1).is_none());
        assert!(item_cache.get(ik2).is_some());
        item_cache.clear();
        assert_eq!(item_cache.len(), 0);

        // 3. `StrProvSnapshotMemCache`: round-trip, LRU eviction, and clear.
        let sample_snap = Arc::new(StrProvSnapshot {
            plan: crate::analysis::str_provenance::StrProvenancePlan::Primitive,
            std_crate_ids: BTreeSet::new(),
            s2_item_keys: BTreeMap::new(),
            reachable_records: BTreeMap::new(),
        });
        let snap_bytes = sample_snap.estimated_bytes();
        let snap_cache = StrProvSnapshotMemCache::with_max_bytes(snap_bytes);
        let sk1 = StrProvSnapshotCtxKey::from_hash(Hash128::of(b"sp1"));
        let sk2 = StrProvSnapshotCtxKey::from_hash(Hash128::of(b"sp2"));
        snap_cache.insert(sk1, Arc::clone(&sample_snap));
        assert_eq!(snap_cache.len(), 1);
        assert!(snap_cache.get(sk1).is_some());
        snap_cache.insert(sk2, Arc::clone(&sample_snap));
        assert_eq!(snap_cache.len(), 1);
        assert!(snap_cache.get(sk1).is_none());
        assert!(snap_cache.get(sk2).is_some());
        snap_cache.clear();
        assert_eq!(snap_cache.len(), 0);

        // 4. `LinkCaches::clear()` clears all 3 new Stage 1 RAM caches.
        let all = LinkCaches::new();
        all.stage1_facts.insert_repr(rk, repr_val, 64);
        all.stage1_facts.insert_heap(hk, heap_val);
        all.stage1_facts.insert_ecast(ek, ecast_val, 64);
        all.item_heap_facts.insert(ik1, sample_item);
        all.str_prov_snapshots.insert(sk1, sample_snap);
        all.clear();
        assert!(all.stage1_facts.get_repr(rk).is_none());
        assert!(all.stage1_facts.get_heap(hk).is_none());
        assert!(all.stage1_facts.get_ecast(ek).is_none());
        assert_eq!(all.item_heap_facts.len(), 0);
        assert_eq!(all.str_prov_snapshots.len(), 0);
    }

    #[test]
    fn partition_abi_mem_cache_respects_custom_byte_budget_and_evicts_snapshots_by_lru() {
        let mk_snapshot = |tag: &[u8], extra_items: usize| -> Arc<CachedPartitionAbiSnapshot> {
            let mut item_hashes = BTreeMap::new();
            for i in 0..extra_items {
                item_hashes.insert(
                    JsName::new(format!("fn_{i}")),
                    Hash128::of(&i.to_le_bytes()),
                );
            }
            Arc::new(CachedPartitionAbiSnapshot {
                env_key: Hash128::of(tag),
                plan: Arc::new(AbiPlan::default()),
                candidate: Arc::new(AbiPlan::default()),
                item_hashes,
                item_facts: BTreeMap::new(),
                planned_or_candidate_names: Arc::new(BTreeSet::new()),
                planned_or_candidate_item_ids: Arc::new(BTreeSet::new()),
                caller_check: Arc::new(crate::plan::abi_flat::PartitionAbiCallerCheck::default()),
                fast_interns_pool: Vec::new(),
                fast_key: None,
            })
        };

        let snap_small = mk_snapshot(b"s", 1);
        let snap_bytes = estimate_abi_snapshot_bytes(&snap_small);

        // 1. True LRU eviction (not lexicographic `BTreeMap::pop_first()`):
        //    insert `aaa`, then `bbb`; read `aaa` to refresh its recency; insert `ccc`.
        //    With budget for 2 snapshots, `bbb` (LRU) must be evicted while `aaa` and `ccc` stay!
        let pid_a = PartitionId {
            crate_name: "aaa".to_owned(),
            bucket: 0,
        };
        let pid_b = PartitionId {
            crate_name: "bbb".to_owned(),
            bucket: 0,
        };
        let pid_c = PartitionId {
            crate_name: "ccc".to_owned(),
            bucket: 0,
        };
        let ka = PartitionAbiKey::from_hash(Hash128::of(b"ka"));
        let kb = PartitionAbiKey::from_hash(Hash128::of(b"kb"));
        let kc = PartitionAbiKey::from_hash(Hash128::of(b"kc"));

        let cache = PartitionAbiMemCache::with_limits(8, snap_bytes * 2);
        cache.insert_with_snapshot(pid_a.clone(), ka, Arc::clone(&snap_small));
        cache.insert_with_snapshot(pid_b.clone(), kb, Arc::clone(&snap_small));
        assert_eq!(cache.latest_snapshot_len(), 2);
        assert_eq!(cache.latest_snapshot_bytes(), snap_bytes * 2);

        // Refresh `aaa` so `bbb` becomes the least-recently-used snapshot.
        assert!(cache.get_latest_for_partition(&pid_a).is_some());

        cache.insert_with_snapshot(pid_c.clone(), kc, Arc::clone(&snap_small));
        assert_eq!(cache.latest_snapshot_len(), 2);
        assert!(
            cache.get_latest_for_partition(&pid_a).is_some(),
            "recently accessed `aaa` must survive LRU eviction"
        );
        assert!(
            cache.get_latest_for_partition(&pid_b).is_none(),
            "least-recently-used `bbb` must be evicted before `aaa`"
        );
        assert!(cache.get_latest_for_partition(&pid_c).is_some());

        // 2. Oversized snapshot exceeding custom `max_bytes` (far below 256 MiB default!) is
        //    rejected without evicting existing snapshots, while clearing any stale entry for its
        //    own `PartitionId`.
        let oversized = mk_snapshot(b"big", 32);
        let oversized_bytes = estimate_abi_snapshot_bytes(&oversized);
        assert!(oversized_bytes > snap_bytes * 2);
        let kd = PartitionAbiKey::from_hash(Hash128::of(b"kd"));
        cache.insert_with_snapshot(pid_a.clone(), kd, oversized);
        assert!(
            cache.get_latest_for_partition(&pid_a).is_none(),
            "oversized snapshot exceeding configured max_bytes must not be cached"
        );
        assert!(
            cache.get_latest_for_partition(&pid_c).is_some(),
            "rejecting an oversized snapshot must not evict unrelated partitions"
        );
    }

    #[cfg(unix)]
    #[test]
    fn daemon_client_read_timeout_prevents_stalled_client_dos_and_eof_watcher_shuts_down() {
        use std::io::Write as _;
        use std::os::unix::net::UnixStream;
        use std::sync::atomic::AtomicBool;

        let _lock = SERVER_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // 1. Stalled client that connects and writes 1 byte without finishing a frame must time
        //    out quickly rather than permanently wedging the single-threaded accept loop.
        let sock = short_socket_path("dos-timeout");
        if sock.exists() {
            fs::remove_file(&sock).expect("remove stale test socket");
        }
        let server = transport::BoundDaemonServer::bind(&sock, Arc::new(LinkCaches::new()))
            .expect("bind timeout test daemon");
        let handle = std::thread::spawn(move || {
            server.serve_with_options(None, Duration::from_millis(150), None)
        });

        let mut stalled = UnixStream::connect(&sock).expect("connect stalled client");
        stalled.write_all(&[0x10]).expect("write partial frame len");
        stalled.flush().expect("flush partial byte");

        let started = std::time::Instant::now();
        let pong =
            ping(&sock).expect("healthy client must be served after stalled client times out");
        assert!(matches!(pong, DaemonResponse::Pong { .. }));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "server should recover from stalled client in ~150ms, took {:?}",
            started.elapsed()
        );
        drop(stalled);
        assert_eq!(
            shutdown(&sock).expect("shutdown timeout daemon"),
            DaemonResponse::ShuttingDown
        );
        handle
            .join()
            .expect("daemon thread panicked")
            .expect("daemon serve clean exit");
        assert!(!sock.exists());

        // 2. Bind-before-stdin-watch invariant: once `BoundDaemonServer::bind` succeeds, an
        //    immediately-EOF parent stdin cleanly shuts down the server without racing or hanging.
        let sock_eof = short_socket_path("eof-watch");
        if sock_eof.exists() {
            fs::remove_file(&sock_eof).expect("remove stale test socket");
        }
        let server_eof = transport::BoundDaemonServer::bind(&sock_eof, Arc::new(LinkCaches::new()))
            .expect("bind eof test daemon");
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let watcher = transport::spawn_eof_watcher(
            Cursor::new(Vec::<u8>::new()),
            sock_eof.clone(),
            Arc::clone(&shutdown_flag),
        )
        .expect("spawn eof watcher");
        server_eof
            .serve_with_options(
                Some(Duration::from_secs(5)),
                Duration::from_secs(2),
                Some(Arc::clone(&shutdown_flag)),
            )
            .expect("eof-watched daemon exits cleanly");
        watcher.join().expect("eof watcher thread joined cleanly");
        assert!(
            !sock_eof.exists(),
            "socket must be cleaned up after stdin-EOF shutdown"
        );
    }

    #[test]
    fn daemon_global_memory_budget_evicts_deterministically_across_caches() {
        let dir = temp_dir("global_mem_budget");
        let obj_path = dir.join("unit.o");
        let obj_bytes = build_object_bytes(
            "demo",
            &[fn_item(
                "demo_fn",
                7,
                Linkage::exported(JsName::new("demo_fn".to_owned())),
                "demo.rs",
            )],
            &BTreeMap::new(),
        );
        fs::write(&obj_path, &obj_bytes).expect("write test object");

        // Populate `objects`, `partitions`, and `prepare_applies`, then enforce a tight global
        // memory budget that forces downstream caches (`prepare_applies`, then `partitions`) to
        // evict first while preserving the warmer/higher-priority `objects` entry.
        let probe = LinkCaches::new();
        let _ = probe
            .objects
            .get_or_load_object(&obj_path, false)
            .expect("load object");
        let obj_weight = probe.objects.total_bytes();
        assert!(
            obj_weight > 0,
            "ObjectFileCache must account resident bytes"
        );

        let part1 = Arc::new(sample_cached_partition(
            FullKey::from_hash(Hash128::of(b"part1")),
            16 * 1024,
        ));
        let part2 = Arc::new(sample_cached_partition(
            FullKey::from_hash(Hash128::of(b"part2")),
            16 * 1024,
        ));
        let pa_entry = Arc::new(CachedPrepareApply {
            js: "a".repeat(24 * 1024),
            refs: BTreeSet::new(),
            map: ItemMap::default(),
            dts: None,
            zombies: Vec::new(),
            lex_facts: ItemLexFacts::default(),
            defined_deps: Vec::new(),
            spill_deps: Vec::new(),
            uses_sentinel_err: false,
        });
        let part_weight = estimate_partition_bytes(&part1);
        let pa_weight = estimate_prepare_apply_bytes(&pa_entry);

        // Allow `objects` + 1 partition, forcing `prepare_applies` and the older partition to be
        // evicted deterministically when `enforce_global_memory_budget()` runs.
        let budget = obj_weight + part_weight + 64;
        let caches = LinkCaches::with_total_mem_budget(budget);
        let _ = caches
            .objects
            .get_or_load_object(&obj_path, false)
            .expect("load object");
        caches.partitions.insert_partition(Arc::clone(&part1));
        caches.partitions.insert_partition(Arc::clone(&part2));
        caches
            .prepare_applies
            .insert(PrepareApplyKey::from_hash(Hash128::of(b"pa1")), pa_entry);

        let before = caches.estimated_total_bytes();
        assert!(
            before >= obj_weight + part_weight * 2 + pa_weight,
            "estimated_total_bytes ({before}) must sum all populated caches"
        );
        let freed = caches.enforce_global_memory_budget();
        assert!(freed > 0, "over-budget caches must evict entries");
        let after = caches.estimated_total_bytes();
        assert!(
            after <= budget,
            "estimated_total_bytes after trim ({after}) must be <= budget ({budget})"
        );
        assert_eq!(
            caches.prepare_applies.len(),
            0,
            "downstream prepare_applies must evict before partitions/objects"
        );
        assert_eq!(
            caches.partitions.len(),
            1,
            "older partition must evict while most-recently-used partition survives"
        );
        assert!(
            caches
                .partitions
                .get_partition(FullKey::from_hash(Hash128::of(b"part1")))
                .is_none(),
            "LRU part1 must be evicted first"
        );
        assert!(
            caches
                .partitions
                .get_partition(FullKey::from_hash(Hash128::of(b"part2")))
                .is_some(),
            "MRU part2 must remain cached"
        );
        assert_eq!(
            caches.objects.len(),
            1,
            "parsed input object must survive while downstream caches absorb pressure"
        );

        // Tightening to a zero budget deterministically drains all caches including `objects`.
        let zero_caches = LinkCaches::with_total_mem_budget(0);
        let _ = zero_caches
            .objects
            .get_or_load_object(&obj_path, false)
            .expect("load object");
        zero_caches.partitions.insert_partition(part2);
        assert!(zero_caches.estimated_total_bytes() > 0);
        let drained = zero_caches.enforce_global_memory_budget();
        assert!(drained > 0);
        assert_eq!(zero_caches.estimated_total_bytes(), 0);
        assert_eq!(zero_caches.objects.len(), 0);
        assert_eq!(zero_caches.partitions.len(), 0);

        // Same-target `begin_daemon_link` preserves pipeline caches; switching targets drops them
        // while keeping shared `objects` warm for `core`/`alloc`/`std` reuse across targets.
        let target_a = DaemonLinkTarget {
            crate_name: "app_a".to_owned(),
            crate_type: "cdylib".to_owned(),
            test_main: None,
            profile: Some(mires_object::opts::Profile::ReleaseSpeed),
        };
        let target_b = DaemonLinkTarget {
            crate_name: "app_b".to_owned(),
            ..target_a.clone()
        };
        let switch_caches = LinkCaches::new();
        let _ = switch_caches
            .objects
            .get_or_load_object(&obj_path, false)
            .expect("load object");
        switch_caches.prepare_applies.insert(
            PrepareApplyKey::from_hash(Hash128::of(b"pa-switch")),
            Arc::new(CachedPrepareApply {
                js: "b".repeat(16 * 1024),
                refs: BTreeSet::new(),
                map: ItemMap::default(),
                dts: None,
                zombies: Vec::new(),
                lex_facts: ItemLexFacts::default(),
                defined_deps: Vec::new(),
                spill_deps: Vec::new(),
                uses_sentinel_err: false,
            }),
        );
        switch_caches.begin_daemon_link(target_a.clone());
        switch_caches.begin_daemon_link(target_a);
        assert_eq!(
            switch_caches.prepare_applies.len(),
            1,
            "same target must preserve pipeline caches"
        );
        switch_caches.begin_daemon_link(target_b);
        assert_eq!(
            switch_caches.prepare_applies.len(),
            0,
            "switching target must clear previous target's pipeline caches"
        );
        assert_eq!(
            switch_caches.objects.len(),
            1,
            "switching target must keep shared input objects warm"
        );

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn parse_proc_status_vm_rss_parses_kib_and_handles_missing_field() {
        let sample = "Name:\tmires-link\nVmPeak:\t2048000 kB\nVmRSS:\t 524288 kB\nThreads:\t8\n";
        assert_eq!(parse_proc_status_vm_rss_bytes(sample), Some(524_288 * 1024));
        assert_eq!(parse_proc_status_vm_rss_bytes("Name:\tmires-link\n"), None);
        assert_eq!(
            parse_proc_status_vm_rss_bytes("VmRSS:\tnotanumber kB\n"),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn send_link_request_fails_over_promptly_on_stopped_or_wedged_daemon() {
        use std::os::unix::net::UnixListener;
        use std::sync::mpsc;
        use std::thread;
        use std::time::Instant;

        let req = DaemonRequest::RunManifest {
            manifest_path: PathBuf::from("app.manifest"),
            cwd: None,
            test_main: None,
            assert_zero_witness_failures: None,
            env: BTreeMap::new(),
        };

        // 1. Stopped/wedged daemon that never replies to `Ping` fails over within ping timeout.
        let wedged_sock = short_socket_path("wedged-ping");
        if wedged_sock.exists() {
            fs::remove_file(&wedged_sock).expect("remove stale socket");
        }
        let wedged_listener = UnixListener::bind(&wedged_sock).expect("bind wedged socket");
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let wedged_server = thread::spawn(move || {
            let _accepted = wedged_listener.accept();
            if done_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                // Main test thread finished first.
            }
        });

        let started = Instant::now();
        let res = transport::send_link_request_with_timeouts(
            &wedged_sock,
            &req,
            Duration::from_millis(150),
            Duration::from_secs(1),
            Duration::from_secs(5),
        );
        let elapsed = started.elapsed();
        assert!(
            matches!(res, Err(transport::SendLinkError::PreDispatch(_))),
            "wedged daemon ping timeout must report PreDispatch error (safe to fall back), got {res:?}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "wedged daemon ping took too long: {elapsed:?}"
        );
        if done_tx.send(()).is_err() {
            // Mock thread already exited.
        }
        wedged_server.join().expect("wedged server finished");
        if fs::remove_file(&wedged_sock).is_err() {
            // Best-effort socket cleanup.
        }

        // 2. Daemon that replies to `Ping` then stalls on `RunManifest` returns `PostDispatchRead`
        //    so the client NEVER spawns a concurrent local linker against the same output path.
        let mid_sock = short_socket_path("wedged-mid");
        if mid_sock.exists() {
            fs::remove_file(&mid_sock).expect("remove stale socket");
        }
        let mid_listener = UnixListener::bind(&mid_sock).expect("bind mid socket");
        let (mid_tx, mid_rx) = mpsc::channel::<()>();
        let mid_server = thread::spawn(move || {
            if let Ok((mut s, _)) = mid_listener.accept() {
                if read_frame(&mut s).is_ok() {
                    let pong = encode_response(&DaemonResponse::Pong {
                        pid: std::process::id(),
                        cached_files: 0,
                        cached_partitions: 0,
                    })
                    .expect("encode pong");
                    if write_frame(&mut s, &pong).is_err() {
                        // Client closed early.
                    }
                }
            }
            let _held = mid_listener.accept();
            if mid_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                // Main test thread finished first.
            }
        });

        let started_mid = Instant::now();
        let res_mid = transport::send_link_request_with_timeouts(
            &mid_sock,
            &req,
            Duration::from_millis(250),
            Duration::from_secs(1),
            Duration::from_millis(150),
        );
        let elapsed_mid = started_mid.elapsed();
        assert!(
            matches!(res_mid, Err(transport::SendLinkError::PostDispatchRead(_))),
            "mid-link hung daemon read timeout must report PostDispatchRead (no concurrent local fallback), got {res_mid:?}"
        );
        assert!(
            elapsed_mid < Duration::from_secs(2),
            "mid-link hung daemon took too long: {elapsed_mid:?}"
        );
        if mid_tx.send(()).is_err() {
            // Mock thread already exited.
        }
        mid_server.join().expect("mid server finished");
        if fs::remove_file(&mid_sock).is_err() {
            // Best-effort socket cleanup.
        }
    }
}
