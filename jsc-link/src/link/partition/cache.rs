//! Content-addressed, checksum-verified disk cache for link-time partition lowering.
//!
//! Layout under `<cache_dir>`:
//! - `meta/<content_key>.meta`: tiny per-partition metadata sidecar read in Stage 1 without
//!   deserializing lowered JS strings.
//! - `parts/<full_key>.part`: full lowered partition payload (items, synthesized const/clone
//!   helpers, source maps, `.d.ts`, zombies, and ES2018 BigInt digits).
//! - `strprov/<program_key>.hint`: cached exact whole-program `fat_str` verdict.
//! - `strprov/<context_key>.witness`: bounded MRU list of minimal monotonic `fat_str = true`
//!   partition witnesses reusable across unrelated edits.
//!
//! Every file carries a fixed 44-byte envelope (`magic | schema | key | Hash128(payload)`) and is
//! written atomically through a staging file protected by an RAII rollback guard. Any truncation,
//! bit flip, schema mismatch, key mismatch, trailing bytes, or decode error fails closed as a
//! cache miss.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use rcgjs_object::jir::hash::{Hash128, Hasher128};

use crate::item::{FlatZombie, ItemKind, ItemMap, JsName, ZombieKind};

pub(crate) const PARTITION_CACHE_SCHEMA: u32 = 4;

pub(crate) const MAX_STRPROV_WITNESSES: usize = 16;

const PART_MAGIC: [u8; 8] = *b"MRSPART\0";
const META_MAGIC: [u8; 8] = *b"MRSMETA\0";
const HINT_MAGIC: [u8; 8] = *b"MRSHINT\0";
const WITNESS_MAGIC: [u8; 8] = *b"MRSWITN\0";
const ENVELOPE_LEN: usize = 8 + 4 + 16 + 16;

/// Stable process-cached digest tying cache entries to this exact `jsc-link` binary and wire
/// schema (`PARTITION_CACHE_SCHEMA`, `FORMAT_VERSION`, `JIR_SCHEMA`, crate version, and binary
/// size/mtime). Rebuilding `jsc-link` invalidates old cache entries automatically.
pub(crate) fn exe_fingerprint() -> Hash128 {
    static FP: OnceLock<Hash128> = OnceLock::new();
    *FP.get_or_init(|| {
        let mut hasher = Hasher128::new();
        hasher.write(b"mires.partition.exe_fp.v1\0");
        hasher.write(&PARTITION_CACHE_SCHEMA.to_le_bytes());
        hasher.write(&crate::item::FORMAT_VERSION.to_le_bytes());
        hasher.write(&crate::jir::JIR_SCHEMA.to_le_bytes());
        hasher.write(env!("CARGO_PKG_VERSION").as_bytes());
        hasher.write(&[0xff]);
        if let Ok(exe) = std::env::current_exe() {
            if let Ok(meta) = fs::metadata(&exe) {
                hasher.write(&meta.len().to_le_bytes());
                if let Ok(modified) = meta.modified() {
                    if let Ok(dur) = modified.duration_since(std::time::UNIX_EPOCH) {
                        hasher.write(&dur.as_nanos().to_le_bytes());
                    }
                }
            }
        }
        hasher.finish()
    })
}

/// Serializable twin of [`FlatZombie`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CachedZombie {
    pub(crate) loc: String,
    pub(crate) message: String,
    pub(crate) kind: ZombieKind,
}

impl From<&FlatZombie> for CachedZombie {
    fn from(z: &FlatZombie) -> Self {
        Self {
            loc: z.loc.clone(),
            message: z.message.clone(),
            kind: z.kind,
        }
    }
}

impl From<CachedZombie> for FlatZombie {
    fn from(z: CachedZombie) -> Self {
        Self {
            loc: z.loc,
            message: z.message,
            kind: z.kind,
        }
    }
}

/// One lowered item stored in a [`CachedPartition`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CachedItem {
    pub(crate) name: JsName,
    pub(crate) js: String,
    pub(crate) refs: Vec<JsName>,
    pub(crate) map: ItemMap,
    pub(crate) dts: Option<crate::dts::Dts>,
    pub(crate) zombies: Vec<CachedZombie>,
    pub(crate) bigints: Vec<String>,
    pub(crate) refs_changed: bool,
    pub(crate) needs_box_sym_non_enum: bool,
}

/// One partition-owned synthesized helper item (promoted `ConstTree::Reference` constant or
/// large-enum deep-clone helper) stored alongside the partition that references it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CachedSynthesizedItem {
    pub(crate) name: JsName,
    pub(crate) kind: ItemKind,
    pub(crate) js: String,
    pub(crate) refs: Vec<JsName>,
    pub(crate) map: ItemMap,
    pub(crate) debug_path: String,
}

/// Full cached output of one lowered partition (`parts/<full_key>.part`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CachedPartition {
    pub(crate) schema: u32,
    pub(crate) key: Hash128,
    pub(crate) items: Vec<CachedItem>,
    pub(crate) uses_js_panic_error: bool,
    pub(crate) has_non_std_str_prov_sink: bool,
    pub(crate) direct_str_prov_demand: bool,
    pub(crate) hoisted_consts: Vec<CachedSynthesizedItem>,
    pub(crate) declined_any: bool,
    pub(crate) witnesses_recorded: u32,
    pub(crate) witnesses_failed: u32,
}

/// Compact Stage-1 metadata sidecar (`meta/<content_key>.meta`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PartitionMeta {
    pub(crate) schema: u32,
    pub(crate) content_key: Hash128,
    pub(crate) uses_js_panic_error: bool,
    pub(crate) has_non_std_str_prov_sink: bool,
    pub(crate) direct_str_prov_demand: bool,
    pub(crate) uses_type_id: bool,
    pub(crate) has_zero_arg_bool_or_tid: bool,
}

/// Whole-program `&str` provenance hint (`strprov/<program_key>.hint`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ProgramStrProvHint {
    pub(crate) schema: u32,
    pub(crate) key: Hash128,
    pub(crate) fat_str: bool,
}

/// Monotonic `&str` provenance witness store (`strprov/<context_key>.witness`).
///
/// Each entry is a non-empty sorted list of `(crate_name, bucket, content_key)` pairs from a
/// prior Stage 1 proof of `fat_str = true` under `context_key`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StrProvWitnessSet {
    pub(crate) entries: Vec<Vec<(String, u32, Hash128)>>,
}

// Tuple wire shapes serialized via `postcard` without requiring `serde` directly in `jsc-link`.
type WireZombie = (String, String, ZombieKind);
type WireItem = (
    JsName,
    String,
    Vec<JsName>,
    ItemMap,
    Option<crate::dts::Dts>,
    Vec<WireZombie>,
    Vec<String>,
    bool,
    bool,
);
type WireSynth = (JsName, ItemKind, String, Vec<JsName>, ItemMap, String);
type WirePartition = (
    u32,
    Hash128,
    Vec<WireItem>,
    bool,
    bool,
    bool,
    Vec<WireSynth>,
    bool,
    u32,
    u32,
);
type WireMeta = (u32, Hash128, bool, bool, bool, bool, bool);
type WireStrProvHint = (u32, Hash128, bool);
type WireStrProvWitnessSet = (u32, Hash128, Vec<Vec<(String, u32, Hash128)>>);

/// Content-addressed disk cache rooted at a single directory.
#[derive(Clone, Debug)]
pub(crate) struct PartitionCache {
    root: PathBuf,
}

impl PartitionCache {
    pub(crate) fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub(crate) fn meta_path(&self, content_key: Hash128) -> PathBuf {
        self.root.join("meta").join(format!("{content_key}.meta"))
    }

    pub(crate) fn part_path(&self, full_key: Hash128) -> PathBuf {
        self.root.join("parts").join(format!("{full_key}.part"))
    }

    pub(crate) fn strprov_path(&self, prog_key: Hash128) -> PathBuf {
        self.root.join("strprov").join(format!("{prog_key}.hint"))
    }

    pub(crate) fn strprov_witness_path(&self, context_key: Hash128) -> PathBuf {
        self.root
            .join("strprov")
            .join(format!("{context_key}.witness"))
    }

    pub(crate) fn read_meta(&self, content_key: Hash128) -> Option<PartitionMeta> {
        let daemon = crate::daemon::active_caches();
        if let Some(caches) = &daemon {
            if let Some(meta) = caches.partitions.get_meta(content_key) {
                return Some(meta);
            }
        }
        let bytes = fs::read(self.meta_path(content_key)).ok()?;
        let payload = decode_envelope(&bytes, META_MAGIC, content_key)?;
        let (
            (
                schema,
                key,
                uses_js_panic_error,
                has_sink,
                direct_demand,
                uses_type_id,
                has_zero_arg_bool_or_tid,
            ),
            rest,
        ) = postcard::take_from_bytes::<WireMeta>(payload).ok()?;
        if !rest.is_empty() || schema != PARTITION_CACHE_SCHEMA || key != content_key {
            return None;
        }
        let meta = PartitionMeta {
            schema,
            content_key: key,
            uses_js_panic_error,
            has_non_std_str_prov_sink: has_sink,
            direct_str_prov_demand: direct_demand,
            uses_type_id,
            has_zero_arg_bool_or_tid,
        };
        if let Some(caches) = daemon {
            caches.partitions.insert_meta(meta);
        }
        Some(meta)
    }

    pub(crate) fn write_meta(&self, meta: &PartitionMeta) -> io::Result<()> {
        if let Some(caches) = crate::daemon::active_caches() {
            caches.partitions.insert_meta(*meta);
        }
        let wire: WireMeta = (
            meta.schema,
            meta.content_key,
            meta.uses_js_panic_error,
            meta.has_non_std_str_prov_sink,
            meta.direct_str_prov_demand,
            meta.uses_type_id,
            meta.has_zero_arg_bool_or_tid,
        );
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| io::Error::other(format!("encode partition meta: {err}")))?;
        let bytes = encode_envelope(META_MAGIC, meta.schema, meta.content_key, &payload);
        write_atomic(&self.meta_path(meta.content_key), &bytes)
    }

    pub(crate) fn read_partition(&self, full_key: Hash128) -> Option<CachedPartition> {
        let daemon = crate::daemon::active_caches();
        if let Some(caches) = &daemon {
            if let Some(part) = caches.partitions.get_partition(full_key) {
                return Some((*part).clone());
            }
        }
        let bytes = fs::read(self.part_path(full_key)).ok()?;
        let payload = decode_envelope(&bytes, PART_MAGIC, full_key)?;
        let (
            (
                schema,
                key,
                wire_items,
                uses_js_panic_error,
                has_non_std_str_prov_sink,
                direct_str_prov_demand,
                wire_synth,
                declined_any,
                witnesses_recorded,
                witnesses_failed,
            ),
            rest,
        ) = postcard::take_from_bytes::<WirePartition>(payload).ok()?;
        if !rest.is_empty()
            || schema != PARTITION_CACHE_SCHEMA
            || key != full_key
            || declined_any
            || witnesses_failed > 0
        {
            return None;
        }
        let items = wire_items
            .into_iter()
            .map(
                |(
                    name,
                    js,
                    refs,
                    map,
                    dts,
                    zombies,
                    bigints,
                    refs_changed,
                    needs_box_sym_non_enum,
                )| {
                    CachedItem {
                        name,
                        js,
                        refs,
                        map,
                        dts,
                        zombies: zombies
                            .into_iter()
                            .map(|(loc, message, kind)| CachedZombie { loc, message, kind })
                            .collect(),
                        bigints,
                        refs_changed,
                        needs_box_sym_non_enum,
                    }
                },
            )
            .collect();
        let hoisted_consts = wire_synth
            .into_iter()
            .map(
                |(name, kind, js, refs, map, debug_path)| CachedSynthesizedItem {
                    name,
                    kind,
                    js,
                    refs,
                    map,
                    debug_path,
                },
            )
            .collect();
        let part = CachedPartition {
            schema,
            key,
            items,
            uses_js_panic_error,
            has_non_std_str_prov_sink,
            direct_str_prov_demand,
            hoisted_consts,
            declined_any,
            witnesses_recorded,
            witnesses_failed,
        };
        if let Some(caches) = daemon {
            caches
                .partitions
                .insert_partition(std::sync::Arc::new(part.clone()));
        }
        Some(part)
    }

    pub(crate) fn write_partition(&self, part: &CachedPartition) -> io::Result<()> {
        if part.declined_any || part.witnesses_failed > 0 {
            return Ok(());
        }
        if let Some(caches) = crate::daemon::active_caches() {
            caches
                .partitions
                .insert_partition(std::sync::Arc::new(part.clone()));
        }
        let wire_items: Vec<WireItem> = part
            .items
            .iter()
            .map(|item| {
                (
                    item.name.clone(),
                    item.js.clone(),
                    item.refs.clone(),
                    item.map.clone(),
                    item.dts.clone(),
                    item.zombies
                        .iter()
                        .map(|z| (z.loc.clone(), z.message.clone(), z.kind))
                        .collect(),
                    item.bigints.clone(),
                    item.refs_changed,
                    item.needs_box_sym_non_enum,
                )
            })
            .collect();
        let wire_synth: Vec<WireSynth> = part
            .hoisted_consts
            .iter()
            .map(|s| {
                (
                    s.name.clone(),
                    s.kind,
                    s.js.clone(),
                    s.refs.clone(),
                    s.map.clone(),
                    s.debug_path.clone(),
                )
            })
            .collect();
        let wire: WirePartition = (
            part.schema,
            part.key,
            wire_items,
            part.uses_js_panic_error,
            part.has_non_std_str_prov_sink,
            part.direct_str_prov_demand,
            wire_synth,
            part.declined_any,
            part.witnesses_recorded,
            part.witnesses_failed,
        );
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| io::Error::other(format!("encode cached partition: {err}")))?;
        let bytes = encode_envelope(PART_MAGIC, part.schema, part.key, &payload);
        write_atomic(&self.part_path(part.key), &bytes)
    }

    pub(crate) fn read_strprov_hint(&self, prog_key: Hash128) -> Option<ProgramStrProvHint> {
        let daemon = crate::daemon::active_caches();
        if let Some(caches) = &daemon {
            if let Some(hint) = caches.partitions.get_strprov_hint(prog_key) {
                return Some(hint);
            }
        }
        let bytes = fs::read(self.strprov_path(prog_key)).ok()?;
        let payload = decode_envelope(&bytes, HINT_MAGIC, prog_key)?;
        let ((schema, key, fat_str), rest) =
            postcard::take_from_bytes::<WireStrProvHint>(payload).ok()?;
        if !rest.is_empty() || schema != PARTITION_CACHE_SCHEMA || key != prog_key {
            return None;
        }
        let hint = ProgramStrProvHint {
            schema,
            key,
            fat_str,
        };
        if let Some(caches) = daemon {
            caches.partitions.insert_strprov_hint(hint);
        }
        Some(hint)
    }

    pub(crate) fn write_strprov_hint(&self, hint: &ProgramStrProvHint) -> io::Result<()> {
        if let Some(caches) = crate::daemon::active_caches() {
            caches.partitions.insert_strprov_hint(*hint);
        }
        let wire: WireStrProvHint = (hint.schema, hint.key, hint.fat_str);
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| io::Error::other(format!("encode str_prov hint: {err}")))?;
        let bytes = encode_envelope(HINT_MAGIC, hint.schema, hint.key, &payload);
        write_atomic(&self.strprov_path(hint.key), &bytes)
    }

    pub(crate) fn read_strprov_witnesses(&self, context_key: Hash128) -> Option<StrProvWitnessSet> {
        let bytes = fs::read(self.strprov_witness_path(context_key)).ok()?;
        let payload = decode_envelope(&bytes, WITNESS_MAGIC, context_key)?;
        let ((schema, key, mut entries), rest) =
            postcard::take_from_bytes::<WireStrProvWitnessSet>(payload).ok()?;
        if !rest.is_empty() || schema != PARTITION_CACHE_SCHEMA || key != context_key {
            return None;
        }
        entries.retain(|entry| !entry.is_empty());
        if entries.is_empty() {
            return None;
        }
        entries.truncate(MAX_STRPROV_WITNESSES);
        Some(StrProvWitnessSet { entries })
    }

    pub(crate) fn record_strprov_witnesses(
        &self,
        context_key: Hash128,
        new_entries: Vec<Vec<(String, u32, Hash128)>>,
    ) -> io::Result<()> {
        let mut merged: Vec<Vec<(String, u32, Hash128)>> = Vec::new();
        for entry in new_entries {
            if !entry.is_empty() && !merged.contains(&entry) {
                merged.push(entry);
            }
        }
        if merged.is_empty() {
            return Ok(());
        }
        if let Some(existing) = self.read_strprov_witnesses(context_key) {
            for entry in existing.entries {
                if merged.len() >= MAX_STRPROV_WITNESSES {
                    break;
                }
                if !entry.is_empty() && !merged.contains(&entry) {
                    merged.push(entry);
                }
            }
        }
        merged.truncate(MAX_STRPROV_WITNESSES);
        let wire: WireStrProvWitnessSet = (PARTITION_CACHE_SCHEMA, context_key, merged);
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| io::Error::other(format!("encode str_prov witnesses: {err}")))?;
        let bytes = encode_envelope(WITNESS_MAGIC, PARTITION_CACHE_SCHEMA, context_key, &payload);
        write_atomic_replace(&self.strprov_witness_path(context_key), &bytes)
    }
}

fn encode_envelope(magic: [u8; 8], schema: u32, key: Hash128, payload: &[u8]) -> Vec<u8> {
    let checksum = Hash128::of(payload);
    let mut out = Vec::with_capacity(ENVELOPE_LEN + payload.len());
    out.extend_from_slice(&magic);
    out.extend_from_slice(&schema.to_le_bytes());
    out.extend_from_slice(&key.to_bytes());
    out.extend_from_slice(&checksum.to_bytes());
    out.extend_from_slice(payload);
    out
}

fn decode_envelope(bytes: &[u8], expected_magic: [u8; 8], expected_key: Hash128) -> Option<&[u8]> {
    if bytes.len() < ENVELOPE_LEN || bytes[..8] != expected_magic {
        return None;
    }
    let schema = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    if schema != PARTITION_CACHE_SCHEMA {
        return None;
    }
    let key = Hash128::from_bytes(bytes[12..28].try_into().ok()?);
    if key != expected_key {
        return None;
    }
    let stored_checksum = Hash128::from_bytes(bytes[28..44].try_into().ok()?);
    let payload = &bytes[44..];
    if Hash128::of(payload) != stored_checksum {
        return None;
    }
    Some(payload)
}

/// RAII cleanup guard for atomic cache staging files (`AGENTS.md` Pattern 3).
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            if fs::remove_file(&path).is_err() {
                // Best-effort cleanup of staging temp file after IO failure or concurrent rename.
            }
        }
    }
}

fn write_atomic(dest: &Path, bytes: &[u8]) -> io::Result<()> {
    write_atomic_impl(dest, bytes, false)
}

fn write_atomic_replace(dest: &Path, bytes: &[u8]) -> io::Result<()> {
    write_atomic_impl(dest, bytes, true)
}

fn write_atomic_impl(dest: &Path, bytes: &[u8], replace: bool) -> io::Result<()> {
    static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let file_name = dest
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("entry");
    let pid = std::process::id();
    let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dest.with_file_name(format!("{file_name}.tmp.{pid}.{seq}"));
    let mut guard = TempFileGuard::new(tmp_path.clone());
    fs::write(&tmp_path, bytes)?;
    match fs::rename(&tmp_path, dest) {
        Ok(()) => {
            guard.disarm();
            Ok(())
        }
        Err(err) => {
            // On Windows, renaming onto an existing mutable file (`.witness`) fails with
            // AlreadyExists/PermissionDenied; unlink and retry once when replacement is requested.
            if replace && dest.exists() {
                if fs::remove_file(dest).is_err() {
                    // Best-effort unlink before Windows replacement rename.
                }
                if fs::rename(&tmp_path, dest).is_ok() {
                    guard.disarm();
                    return Ok(());
                }
            }
            // Concurrent writer race on immutable content-addressed entries (or lost replacement
            // race): accept the already-committed entry.
            if dest.exists() {
                Ok(())
            } else {
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_cache_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-part-cache-test-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).expect("clean stale temp cache dir");
        }
        fs::create_dir_all(&dir).expect("create temp cache dir");
        dir
    }

    fn sample_partition(key: Hash128) -> CachedPartition {
        CachedPartition {
            schema: PARTITION_CACHE_SCHEMA,
            key,
            items: vec![CachedItem {
                name: JsName::new("foo$h1".to_owned()),
                js: "function foo$h1() { return 42; }\n".to_owned(),
                refs: vec![JsName::new("bar$h2".to_owned())],
                map: ItemMap::default(),
                dts: None,
                zombies: vec![CachedZombie {
                    loc: "src/lib.rs:1:1".to_owned(),
                    message: "test zombie".to_owned(),
                    kind: ZombieKind::Unsupported,
                }],
                bigints: vec!["9007199254740993".to_owned()],
                refs_changed: true,
                needs_box_sym_non_enum: false,
            }],
            uses_js_panic_error: false,
            has_non_std_str_prov_sink: true,
            direct_str_prov_demand: false,
            hoisted_consts: vec![CachedSynthesizedItem {
                name: JsName::new("$cr_1".to_owned()),
                kind: ItemKind::Const,
                js: "const $cr_1 = [1, 2];\n".to_owned(),
                refs: Vec::new(),
                map: ItemMap::default(),
                debug_path: "hoisted constant reference".to_owned(),
            }],
            declined_any: false,
            witnesses_recorded: 3,
            witnesses_failed: 0,
        }
    }

    #[test]
    fn cache_round_trips_partition_meta_and_strprov_hint() {
        let dir = temp_cache_dir("roundtrip");
        let cache = PartitionCache::new(dir.clone());
        let content_key = Hash128::of(b"content-key-1");
        let full_key = Hash128::of(b"full-key-1");
        let prog_key = Hash128::of(b"prog-key-1");

        let meta = PartitionMeta {
            schema: PARTITION_CACHE_SCHEMA,
            content_key,
            uses_js_panic_error: true,
            has_non_std_str_prov_sink: false,
            direct_str_prov_demand: false,
            uses_type_id: true,
            has_zero_arg_bool_or_tid: true,
        };
        cache.write_meta(&meta).expect("write meta");
        assert_eq!(cache.read_meta(content_key), Some(meta));
        assert_eq!(cache.read_meta(Hash128::of(b"other")), None);

        let part = sample_partition(full_key);
        cache.write_partition(&part).expect("write part");
        assert_eq!(cache.read_partition(full_key), Some(part));

        let hint = ProgramStrProvHint {
            schema: PARTITION_CACHE_SCHEMA,
            key: prog_key,
            fat_str: true,
        };
        cache.write_strprov_hint(&hint).expect("write hint");
        assert_eq!(cache.read_strprov_hint(prog_key), Some(hint));

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn cache_fails_closed_on_truncation_corruption_trailing_bytes_and_declines() {
        let dir = temp_cache_dir("corrupt");
        let cache = PartitionCache::new(dir.clone());
        let key = Hash128::of(b"corrupt-key");

        // Declined partitions and partitions with witness failures must never be persisted.
        let mut declined = sample_partition(key);
        declined.declined_any = true;
        cache.write_partition(&declined).expect("skip declined");
        assert_eq!(cache.read_partition(key), None);

        let mut witness_failed = sample_partition(key);
        witness_failed.witnesses_failed = 1;
        cache
            .write_partition(&witness_failed)
            .expect("skip witness_failed");
        assert_eq!(cache.read_partition(key), None);

        // Write valid partition, then test truncation, bit flip, trailing garbage, and schema mismatch.
        let valid = sample_partition(key);
        cache.write_partition(&valid).expect("write valid");
        let path = cache.part_path(key);
        let original = fs::read(&path).expect("read original");
        assert_eq!(cache.read_partition(key), Some(valid.clone()));

        // Truncated file -> miss.
        fs::write(&path, &original[..original.len() / 2]).expect("write truncated");
        assert_eq!(cache.read_partition(key), None);

        // Single bit flip in payload -> checksum mismatch -> miss.
        let mut flipped = original.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        fs::write(&path, &flipped).expect("write flipped");
        assert_eq!(cache.read_partition(key), None);

        // Trailing garbage byte -> checksum mismatch -> miss.
        let mut trailing = original.clone();
        trailing.push(0xAA);
        fs::write(&path, &trailing).expect("write trailing");
        assert_eq!(cache.read_partition(key), None);

        // Schema mismatch in envelope -> miss.
        let mut bad_schema = original;
        bad_schema[8..12].copy_from_slice(&(PARTITION_CACHE_SCHEMA + 1).to_le_bytes());
        fs::write(&path, &bad_schema).expect("write bad schema");
        assert_eq!(cache.read_partition(key), None);

        // Overwriting recovers cleanly.
        cache.write_partition(&valid).expect("overwrite valid");
        assert_eq!(cache.read_partition(key), Some(valid));

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn strprov_witness_store_round_trips_merges_bounds_and_fails_closed() {
        let dir = temp_cache_dir("witness");
        let cache = PartitionCache::new(dir.clone());
        let ctx = Hash128::of(b"witness-ctx-1");

        assert_eq!(cache.read_strprov_witnesses(ctx), None);

        // Empty witness entries are never persisted.
        cache
            .record_strprov_witnesses(ctx, vec![Vec::new()])
            .expect("skip empty");
        assert_eq!(cache.read_strprov_witnesses(ctx), None);

        let w1 = vec![
            ("app".to_owned(), 1u32, Hash128::of(b"p1")),
            ("core".to_owned(), 0x8000_0002u32, Hash128::of(b"p2")),
        ];
        cache
            .record_strprov_witnesses(ctx, vec![w1.clone()])
            .expect("write w1");
        let got = cache.read_strprov_witnesses(ctx).expect("read w1");
        assert_eq!(got.entries, vec![w1.clone()]);

        // Recording more entries keeps newest first, deduplicates, and caps at MAX_STRPROV_WITNESSES.
        let mut batch = Vec::new();
        for i in 0..(MAX_STRPROV_WITNESSES + 4) {
            batch.push(vec![(
                format!("crate_{i}"),
                (i % 64) as u32,
                Hash128::of(&i.to_le_bytes()),
            )]);
        }
        batch.push(w1);
        cache
            .record_strprov_witnesses(ctx, batch.clone())
            .expect("write bounded batch");
        let bounded = cache.read_strprov_witnesses(ctx).expect("read bounded");
        assert_eq!(bounded.entries.len(), MAX_STRPROV_WITNESSES);
        assert_eq!(bounded.entries[0], batch[0]);

        // Corruption fails closed as a cache miss.
        let path = cache.strprov_witness_path(ctx);
        let mut bytes = fs::read(&path).expect("read witness file");
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        fs::write(&path, &bytes).expect("write corrupt witness");
        assert_eq!(cache.read_strprov_witnesses(ctx), None);

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }
}
