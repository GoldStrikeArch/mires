//! Content-addressed, checksum-verified disk cache for link-time partition lowering.
//!
//! Layout under `<cache_dir>`:
//! - `meta/<content_key>.meta`: tiny per-partition metadata sidecar read in Stage 1 without
//!   deserializing lowered JS strings.
//! - `parts/<full_key>.part`: full lowered partition payload (items, synthesized const/clone
//!   helpers, source maps, `.d.ts`, zombies, and ES2018 BigInt digits).
//! - `repr/<repr_key>.repr`: serialized per-partition [`PartitionReprFacts`] blob scanned once
//!   per partition and merged in Stage 1 to solve whole-program `EnumReprPlan` + `PodFlatPlan`.
//! - `heap/<heap_key>.heap`: serialized per-partition heap-analysis facts blob scanned once per
//!   partition and merged in Stage 1 to solve whole-program `HeapPlan`.
//! - `ecast/<ecast_key>.ecast`: serialized per-partition `PartitionErasedCastFacts` blob scanned
//!   once per partition and merged in Stage 1 to solve whole-program `ErasedCastFacts`.
//! - `heap/<iso_key>.iso`: cached exact Tier-A isolation verdict
//!   `(eff_non_rc_raw_alloc, byte_buf_retyped_on_tier_a)`.
//! - `strprov/<program_key>.hint`: cached exact whole-program `fat_str` verdict.
//! - `strprov/<program_key>.state`: cached exact whole-program
//!   `(fat_str, string_provenance_observed)` verdict.
//! - `strprov/<context_key>.witness`: bounded MRU list of minimal monotonic `fat_str = true`
//!   partition witnesses reusable across unrelated edits.
//!
//! Every file carries a fixed 44-byte envelope (`magic | schema | key | Hash128(payload)`) and is
//! written atomically through a staging file protected by an RAII rollback guard. Any truncation,
//! bit flip, schema mismatch, key mismatch, trailing bytes, or decode error fails closed as a
//! cache miss.

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

use mires_object::jir::hash::{Hash128, Hasher128};

use crate::item::{ItemKind, ItemMap, JsName, Zombie};

/// Declares a distinct 128-bit content-addressed cache key newtype so keys from different
/// pipeline stages cannot be accidentally swapped at compile time.
macro_rules! define_cache_key {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub(crate) struct $name(Hash128);

        impl $name {
            #[inline]
            pub(crate) const fn from_hash(raw: Hash128) -> Self {
                Self(raw)
            }

            #[inline]
            pub(crate) const fn raw(self) -> Hash128 {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&self.0, f)
            }
        }
    };
}

define_cache_key!(
    /// Stage-1 partition content key (`meta/<key>.meta` and witness entries).
    ContentKey
);
impl ContentKey {
    #[inline]
    pub(crate) fn to_bytes(self) -> [u8; 16] {
        self.0.to_bytes()
    }
}
define_cache_key!(
    /// Stage-2 full lowered partition key (`parts/<key>.part`).
    FullKey
);
define_cache_key!(
    /// Stage-1a representation-facts key (`repr/<key>.repr`).
    ReprFactsKey
);
define_cache_key!(
    /// Stage-1c heap-analysis facts key (`heap/<key>.heap`).
    HeapFactsKey
);
impl HeapFactsKey {
    #[inline]
    pub(crate) fn to_bytes(self) -> [u8; 16] {
        self.0.to_bytes()
    }
}
define_cache_key!(
    /// Stage-1c erased-cast facts key (`ecast/<key>.ecast`).
    ErasedCastFactsKey
);
define_cache_key!(
    /// Stage-1c Tier-A heap-isolation verdict key (`heap/<key>.iso`).
    HeapIsoKey
);
define_cache_key!(
    /// Whole-program `&str` provenance hint/state key (`strprov/<key>.hint` / `.state`).
    StrProvProgramKey
);
define_cache_key!(
    /// Monotonic `&str` provenance witness context key (`strprov/<key>.witness`).
    StrProvWitnessKey
);

pub(crate) const PARTITION_CACHE_SCHEMA: u32 = 14;

pub(crate) const MAX_STRPROV_WITNESSES: usize = 16;

const PART_MAGIC: [u8; 8] = *b"MRSPART\0";
const META_MAGIC: [u8; 8] = *b"MRSMETA\0";
const REPR_MAGIC: [u8; 8] = *b"MRSREPR\0";
const HEAP_MAGIC: [u8; 8] = *b"MRSHEAP\0";
const MAGIC_ERASED_CAST_FACTS: [u8; 8] = *b"MRSECAST";
const ISO_MAGIC: [u8; 8] = *b"MRSHISO\0";
const HINT_MAGIC: [u8; 8] = *b"MRSHINT\0";
const STATE_MAGIC: [u8; 8] = *b"MRSSTPV\0";
const WITNESS_MAGIC: [u8; 8] = *b"MRSWITN\0";
const ENVELOPE_LEN: usize = 8 + 4 + 16 + 16;

/// Stable process-cached digest tying cache entries to this exact `mires-link` binary and wire
/// schema (`PARTITION_CACHE_SCHEMA`, `FORMAT_VERSION`, `JIR_SCHEMA`, crate version, and binary
/// size/mtime). Rebuilding `mires-link` invalidates old cache entries automatically.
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

/// Serializable twin of [`Zombie`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CachedZombie {
    pub(crate) loc: String,
    pub(crate) message: String,
}

impl From<&Zombie> for CachedZombie {
    fn from(z: &Zombie) -> Self {
        Self {
            loc: z.loc.clone(),
            message: z.message.clone(),
        }
    }
}

impl From<CachedZombie> for Zombie {
    fn from(z: CachedZombie) -> Self {
        Self {
            loc: z.loc,
            message: z.message,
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
#[expect(
    clippy::struct_excessive_bools,
    reason = "orthogonal in-memory cache DTO fields read/constructed by crate callers including daemon; wire format packs them into PartitionFlags"
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CachedPartition {
    pub(crate) schema: u32,
    pub(crate) key: FullKey,
    pub(crate) items: Vec<CachedItem>,
    pub(crate) uses_js_panic_error: bool,
    pub(crate) has_non_std_str_prov_sink: bool,
    pub(crate) direct_str_prov_demand: bool,
    pub(crate) hoisted_consts: Vec<CachedSynthesizedItem>,
    pub(crate) declined_any: bool,
    pub(crate) witnesses_recorded: u32,
    pub(crate) witnesses_failed: u32,
    pub(crate) spills_used: u32,
    pub(crate) uses_sentinel_err: bool,
}

/// Compact Stage-1 metadata sidecar (`meta/<content_key>.meta`).
#[expect(
    clippy::struct_excessive_bools,
    reason = "orthogonal in-memory cache DTO fields constructed by crate callers including daemon; wire format packs them into MetaFlags"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PartitionMeta {
    pub(crate) schema: u32,
    pub(crate) content_key: ContentKey,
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
    pub(crate) key: StrProvProgramKey,
    pub(crate) fat_str: bool,
}

/// Monotonic `&str` provenance witness store (`strprov/<context_key>.witness`).
///
/// Each entry is a non-empty sorted list of `(crate_name, bucket, content_key)` pairs from a
/// prior Stage 1 proof of `fat_str = true` under `context_key`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StrProvWitnessSet {
    pub(crate) entries: Vec<Vec<(String, u32, ContentKey)>>,
}

/// Compact bitflags for [`WireCachedItem`] so booleans can never be transposed on decode.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
struct CachedItemFlags(u8);

impl CachedItemFlags {
    const EMPTY: Self = Self(0);
    const REFS_CHANGED: u8 = 1 << 0;
    const NEEDS_BOX_SYM_NON_ENUM: u8 = 1 << 1;
    const KNOWN_MASK: u8 = Self::REFS_CHANGED | Self::NEEDS_BOX_SYM_NON_ENUM;

    const fn from_item(item: &CachedItem) -> Self {
        let mut bits = Self::EMPTY.0;
        if item.refs_changed {
            bits |= Self::REFS_CHANGED;
        }
        if item.needs_box_sym_non_enum {
            bits |= Self::NEEDS_BOX_SYM_NON_ENUM;
        }
        Self(bits)
    }

    const fn has_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN_MASK) != 0
    }

    const fn contains(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

/// Compact bitflags for [`WireCachedPartition`] so booleans can never be transposed on decode.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
struct PartitionFlags(u8);

impl PartitionFlags {
    const EMPTY: Self = Self(0);
    const USES_JS_PANIC_ERROR: u8 = 1 << 0;
    const HAS_NON_STD_STR_PROV_SINK: u8 = 1 << 1;
    const DIRECT_STR_PROV_DEMAND: u8 = 1 << 2;
    const DECLINED_ANY: u8 = 1 << 3;
    const USES_SENTINEL_ERR: u8 = 1 << 4;
    const KNOWN_MASK: u8 = Self::USES_JS_PANIC_ERROR
        | Self::HAS_NON_STD_STR_PROV_SINK
        | Self::DIRECT_STR_PROV_DEMAND
        | Self::DECLINED_ANY
        | Self::USES_SENTINEL_ERR;

    const fn from_partition(part: &CachedPartition) -> Self {
        let mut bits = Self::EMPTY.0;
        if part.uses_js_panic_error {
            bits |= Self::USES_JS_PANIC_ERROR;
        }
        if part.has_non_std_str_prov_sink {
            bits |= Self::HAS_NON_STD_STR_PROV_SINK;
        }
        if part.direct_str_prov_demand {
            bits |= Self::DIRECT_STR_PROV_DEMAND;
        }
        if part.declined_any {
            bits |= Self::DECLINED_ANY;
        }
        if part.uses_sentinel_err {
            bits |= Self::USES_SENTINEL_ERR;
        }
        Self(bits)
    }

    const fn has_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN_MASK) != 0
    }

    const fn contains(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

/// Compact bitflags for [`WirePartitionMeta`] so booleans can never be transposed on decode.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
struct MetaFlags(u8);

impl MetaFlags {
    const EMPTY: Self = Self(0);
    const USES_JS_PANIC_ERROR: u8 = 1 << 0;
    const HAS_NON_STD_STR_PROV_SINK: u8 = 1 << 1;
    const DIRECT_STR_PROV_DEMAND: u8 = 1 << 2;
    const USES_TYPE_ID: u8 = 1 << 3;
    const HAS_ZERO_ARG_BOOL_OR_TID: u8 = 1 << 4;
    const KNOWN_MASK: u8 = Self::USES_JS_PANIC_ERROR
        | Self::HAS_NON_STD_STR_PROV_SINK
        | Self::DIRECT_STR_PROV_DEMAND
        | Self::USES_TYPE_ID
        | Self::HAS_ZERO_ARG_BOOL_OR_TID;

    const fn from_meta(meta: &PartitionMeta) -> Self {
        let mut bits = Self::EMPTY.0;
        if meta.uses_js_panic_error {
            bits |= Self::USES_JS_PANIC_ERROR;
        }
        if meta.has_non_std_str_prov_sink {
            bits |= Self::HAS_NON_STD_STR_PROV_SINK;
        }
        if meta.direct_str_prov_demand {
            bits |= Self::DIRECT_STR_PROV_DEMAND;
        }
        if meta.uses_type_id {
            bits |= Self::USES_TYPE_ID;
        }
        if meta.has_zero_arg_bool_or_tid {
            bits |= Self::HAS_ZERO_ARG_BOOL_OR_TID;
        }
        Self(bits)
    }

    const fn has_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN_MASK) != 0
    }

    const fn contains(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

/// Compact bitflags for [`WireStrProvStateHint`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
struct StrProvStateFlags(u8);

impl StrProvStateFlags {
    const EMPTY: Self = Self(0);
    const FAT_STR: u8 = 1 << 0;
    const STRING_PROVENANCE_OBSERVED: u8 = 1 << 1;
    const KNOWN_MASK: u8 = Self::FAT_STR | Self::STRING_PROVENANCE_OBSERVED;

    const fn from_flags(fat_str: bool, string_prov_obs: bool) -> Self {
        let mut bits = Self::EMPTY.0;
        if fat_str {
            bits |= Self::FAT_STR;
        }
        if string_prov_obs {
            bits |= Self::STRING_PROVENANCE_OBSERVED;
        }
        Self(bits)
    }

    const fn has_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN_MASK) != 0
    }

    const fn contains(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

/// Compact bitflags for [`WireHeapIsolation`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
struct HeapIsolationFlags(u8);

impl HeapIsolationFlags {
    const EMPTY: Self = Self(0);
    const EFF_NON_RC_RAW_ALLOC: u8 = 1 << 0;
    const BYTE_BUF_RETYPED_ON_TIER_A: u8 = 1 << 1;
    const KNOWN_MASK: u8 = Self::EFF_NON_RC_RAW_ALLOC | Self::BYTE_BUF_RETYPED_ON_TIER_A;

    const fn from_flags(eff_non_rc: bool, byte_retype: bool) -> Self {
        let mut bits = Self::EMPTY.0;
        if eff_non_rc {
            bits |= Self::EFF_NON_RC_RAW_ALLOC;
        }
        if byte_retype {
            bits |= Self::BYTE_BUF_RETYPED_ON_TIER_A;
        }
        Self(bits)
    }

    const fn has_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN_MASK) != 0
    }

    const fn contains(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

#[derive(Serialize, Deserialize)]
struct WireZombie {
    loc: String,
    message: String,
}

#[derive(Serialize, Deserialize)]
struct WireCachedItem {
    name: JsName,
    js: String,
    refs: Vec<JsName>,
    map: ItemMap,
    dts: Option<crate::dts::Dts>,
    zombies: Vec<WireZombie>,
    bigints: Vec<String>,
    flags: CachedItemFlags,
}

#[derive(Serialize, Deserialize)]
struct WireSynthesizedItem {
    name: JsName,
    kind: ItemKind,
    js: String,
    refs: Vec<JsName>,
    map: ItemMap,
    debug_path: String,
}

#[derive(Serialize, Deserialize)]
struct WireCachedPartition {
    schema: u32,
    key: Hash128,
    items: Vec<WireCachedItem>,
    hoisted_consts: Vec<WireSynthesizedItem>,
    flags: PartitionFlags,
    witnesses_recorded: u32,
    witnesses_failed: u32,
    spills_used: u32,
}

#[derive(Serialize, Deserialize)]
struct WirePartitionMeta {
    schema: u32,
    content_key: Hash128,
    flags: MetaFlags,
}

#[derive(Serialize, Deserialize)]
struct WireStrProvHint {
    schema: u32,
    key: Hash128,
    fat_str: bool,
}

#[derive(Serialize, Deserialize)]
struct WireStrProvStateHint {
    schema: u32,
    key: Hash128,
    flags: StrProvStateFlags,
}

#[derive(Serialize, Deserialize)]
struct WireHeapIsolation {
    schema: u32,
    key: Hash128,
    flags: HeapIsolationFlags,
}

#[derive(Serialize, Deserialize)]
struct WireStrProvWitnessEntry {
    crate_name: String,
    bucket: u32,
    content_key: Hash128,
}

#[derive(Serialize, Deserialize)]
struct WireStrProvWitnessSet {
    schema: u32,
    key: Hash128,
    entries: Vec<Vec<WireStrProvWitnessEntry>>,
}

/// Content-addressed disk cache rooted at a single directory, optionally fronted by an explicit
/// daemon in-RAM [`crate::daemon::PartitionMemCache`].
#[derive(Clone, Debug)]
pub(crate) struct PartitionCache {
    root: PathBuf,
    mem: Option<Arc<crate::daemon::PartitionMemCache>>,
}

impl PartitionCache {
    #[cfg(test)]
    pub(crate) fn new(root: PathBuf) -> Self {
        Self { root, mem: None }
    }

    pub(crate) fn with_mem_cache(
        root: PathBuf,
        mem: Option<Arc<crate::daemon::PartitionMemCache>>,
    ) -> Self {
        Self { root, mem }
    }

    pub(crate) fn meta_path(&self, content_key: ContentKey) -> PathBuf {
        self.root.join("meta").join(format!("{content_key}.meta"))
    }

    pub(crate) fn part_path(&self, full_key: FullKey) -> PathBuf {
        self.root.join("parts").join(format!("{full_key}.part"))
    }

    pub(crate) fn repr_path(&self, key: ReprFactsKey) -> PathBuf {
        self.root.join("repr").join(format!("{key}.repr"))
    }

    pub(crate) fn heap_path(&self, key: HeapFactsKey) -> PathBuf {
        self.root.join("heap").join(format!("{key}.heap"))
    }

    pub(crate) fn ecast_path(&self, key: ErasedCastFactsKey) -> PathBuf {
        self.root.join("ecast").join(format!("{key}.ecast"))
    }

    pub(crate) fn heap_iso_path(&self, key: HeapIsoKey) -> PathBuf {
        self.root.join("heap").join(format!("{key}.iso"))
    }

    pub(crate) fn strprov_path(&self, prog_key: StrProvProgramKey) -> PathBuf {
        self.root.join("strprov").join(format!("{prog_key}.hint"))
    }

    pub(crate) fn strprov_state_path(&self, prog_key: StrProvProgramKey) -> PathBuf {
        self.root.join("strprov").join(format!("{prog_key}.state"))
    }

    pub(crate) fn strprov_witness_path(&self, context_key: StrProvWitnessKey) -> PathBuf {
        self.root
            .join("strprov")
            .join(format!("{context_key}.witness"))
    }

    pub(crate) fn read_meta(&self, content_key: ContentKey) -> Option<PartitionMeta> {
        if let Some(mem) = &self.mem {
            if let Some(meta) = mem.get_meta(content_key) {
                return Some(meta);
            }
        }
        let bytes = fs::read(self.meta_path(content_key)).ok()?;
        let payload = decode_envelope(&bytes, META_MAGIC, content_key.raw())?;
        let (wire, rest) = postcard::take_from_bytes::<WirePartitionMeta>(payload).ok()?;
        if !rest.is_empty()
            || wire.schema != PARTITION_CACHE_SCHEMA
            || wire.content_key != content_key.raw()
            || wire.flags.has_unknown_bits()
        {
            return None;
        }
        let meta = PartitionMeta {
            schema: wire.schema,
            content_key: ContentKey::from_hash(wire.content_key),
            uses_js_panic_error: wire.flags.contains(MetaFlags::USES_JS_PANIC_ERROR),
            has_non_std_str_prov_sink: wire.flags.contains(MetaFlags::HAS_NON_STD_STR_PROV_SINK),
            direct_str_prov_demand: wire.flags.contains(MetaFlags::DIRECT_STR_PROV_DEMAND),
            uses_type_id: wire.flags.contains(MetaFlags::USES_TYPE_ID),
            has_zero_arg_bool_or_tid: wire.flags.contains(MetaFlags::HAS_ZERO_ARG_BOOL_OR_TID),
        };
        if let Some(mem) = &self.mem {
            mem.insert_meta(meta);
        }
        Some(meta)
    }

    pub(crate) fn write_meta(&self, meta: &PartitionMeta) -> io::Result<()> {
        if let Some(mem) = &self.mem {
            mem.insert_meta(*meta);
        }
        let wire = WirePartitionMeta {
            schema: meta.schema,
            content_key: meta.content_key.raw(),
            flags: MetaFlags::from_meta(meta),
        };
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| io::Error::other(format!("encode partition meta: {err}")))?;
        let bytes = encode_envelope(META_MAGIC, meta.schema, meta.content_key.raw(), &payload);
        write_atomic(&self.meta_path(meta.content_key), &bytes)
    }

    pub(crate) fn read_partition(&self, full_key: FullKey) -> Option<CachedPartition> {
        if let Some(mem) = &self.mem {
            if let Some(part) = mem.get_partition(full_key) {
                return Some((*part).clone());
            }
        }
        let bytes = fs::read(self.part_path(full_key)).ok()?;
        let payload = decode_envelope(&bytes, PART_MAGIC, full_key.raw())?;
        let (wire, rest) = postcard::take_from_bytes::<WireCachedPartition>(payload).ok()?;
        if !rest.is_empty()
            || wire.schema != PARTITION_CACHE_SCHEMA
            || wire.key != full_key.raw()
            || wire.flags.has_unknown_bits()
            || wire.flags.contains(PartitionFlags::DECLINED_ANY)
            || wire.witnesses_failed > 0
        {
            return None;
        }
        let mut items = Vec::with_capacity(wire.items.len());
        for item in wire.items {
            if item.flags.has_unknown_bits() {
                return None;
            }
            items.push(CachedItem {
                name: item.name,
                js: item.js,
                refs: item.refs,
                map: item.map,
                dts: item.dts,
                zombies: item
                    .zombies
                    .into_iter()
                    .map(|z| CachedZombie {
                        loc: z.loc,
                        message: z.message,
                    })
                    .collect(),
                bigints: item.bigints,
                refs_changed: item.flags.contains(CachedItemFlags::REFS_CHANGED),
                needs_box_sym_non_enum: item
                    .flags
                    .contains(CachedItemFlags::NEEDS_BOX_SYM_NON_ENUM),
            });
        }
        let hoisted_consts = wire
            .hoisted_consts
            .into_iter()
            .map(|s| CachedSynthesizedItem {
                name: s.name,
                kind: s.kind,
                js: s.js,
                refs: s.refs,
                map: s.map,
                debug_path: s.debug_path,
            })
            .collect();
        let part = CachedPartition {
            schema: wire.schema,
            key: FullKey::from_hash(wire.key),
            items,
            uses_js_panic_error: wire.flags.contains(PartitionFlags::USES_JS_PANIC_ERROR),
            has_non_std_str_prov_sink: wire
                .flags
                .contains(PartitionFlags::HAS_NON_STD_STR_PROV_SINK),
            direct_str_prov_demand: wire.flags.contains(PartitionFlags::DIRECT_STR_PROV_DEMAND),
            hoisted_consts,
            declined_any: wire.flags.contains(PartitionFlags::DECLINED_ANY),
            witnesses_recorded: wire.witnesses_recorded,
            witnesses_failed: wire.witnesses_failed,
            spills_used: wire.spills_used,
            uses_sentinel_err: wire.flags.contains(PartitionFlags::USES_SENTINEL_ERR),
        };
        if let Some(mem) = &self.mem {
            mem.insert_partition(Arc::new(part.clone()));
        }
        Some(part)
    }

    pub(crate) fn write_partition(&self, part: &CachedPartition) -> io::Result<()> {
        if part.declined_any || part.witnesses_failed > 0 {
            return Ok(());
        }
        if let Some(mem) = &self.mem {
            mem.insert_partition(Arc::new(part.clone()));
        }
        let wire_items: Vec<WireCachedItem> = part
            .items
            .iter()
            .map(|item| WireCachedItem {
                name: item.name.clone(),
                js: item.js.clone(),
                refs: item.refs.clone(),
                map: item.map.clone(),
                dts: item.dts.clone(),
                zombies: item
                    .zombies
                    .iter()
                    .map(|z| WireZombie {
                        loc: z.loc.clone(),
                        message: z.message.clone(),
                    })
                    .collect(),
                bigints: item.bigints.clone(),
                flags: CachedItemFlags::from_item(item),
            })
            .collect();
        let wire_synth: Vec<WireSynthesizedItem> = part
            .hoisted_consts
            .iter()
            .map(|s| WireSynthesizedItem {
                name: s.name.clone(),
                kind: s.kind,
                js: s.js.clone(),
                refs: s.refs.clone(),
                map: s.map.clone(),
                debug_path: s.debug_path.clone(),
            })
            .collect();
        let wire = WireCachedPartition {
            schema: part.schema,
            key: part.key.raw(),
            items: wire_items,
            hoisted_consts: wire_synth,
            flags: PartitionFlags::from_partition(part),
            witnesses_recorded: part.witnesses_recorded,
            witnesses_failed: part.witnesses_failed,
            spills_used: part.spills_used,
        };
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| io::Error::other(format!("encode cached partition: {err}")))?;
        let bytes = encode_envelope(PART_MAGIC, part.schema, part.key.raw(), &payload);
        write_atomic(&self.part_path(part.key), &bytes)
    }

    pub(crate) fn read_repr_facts(&self, key: ReprFactsKey) -> Option<Vec<u8>> {
        let bytes = fs::read(self.repr_path(key)).ok()?;
        let payload = decode_envelope(&bytes, REPR_MAGIC, key.raw())?;
        Some(payload.to_vec())
    }

    pub(crate) fn write_repr_facts(&self, key: ReprFactsKey, payload: &[u8]) -> io::Result<()> {
        let bytes = encode_envelope(REPR_MAGIC, PARTITION_CACHE_SCHEMA, key.raw(), payload);
        write_atomic(&self.repr_path(key), &bytes)
    }

    pub(crate) fn read_heap_facts(&self, key: HeapFactsKey) -> Option<Vec<u8>> {
        let bytes = fs::read(self.heap_path(key)).ok()?;
        let payload = decode_envelope(&bytes, HEAP_MAGIC, key.raw())?;
        Some(payload.to_vec())
    }

    pub(crate) fn write_heap_facts(&self, key: HeapFactsKey, payload: &[u8]) -> io::Result<()> {
        let bytes = encode_envelope(HEAP_MAGIC, PARTITION_CACHE_SCHEMA, key.raw(), payload);
        write_atomic(&self.heap_path(key), &bytes)
    }

    pub(crate) fn read_erased_cast_facts(&self, key: ErasedCastFactsKey) -> Option<Vec<u8>> {
        let bytes = fs::read(self.ecast_path(key)).ok()?;
        let payload = decode_envelope(&bytes, MAGIC_ERASED_CAST_FACTS, key.raw())?;
        Some(payload.to_vec())
    }

    pub(crate) fn write_erased_cast_facts(
        &self,
        key: ErasedCastFactsKey,
        payload: &[u8],
    ) -> io::Result<()> {
        let bytes = encode_envelope(
            MAGIC_ERASED_CAST_FACTS,
            PARTITION_CACHE_SCHEMA,
            key.raw(),
            payload,
        );
        write_atomic(&self.ecast_path(key), &bytes)
    }

    pub(crate) fn read_heap_isolation(&self, key: HeapIsoKey) -> Option<(bool, bool)> {
        let bytes = fs::read(self.heap_iso_path(key)).ok()?;
        let payload = decode_envelope(&bytes, ISO_MAGIC, key.raw())?;
        let (wire, rest) = postcard::take_from_bytes::<WireHeapIsolation>(payload).ok()?;
        if !rest.is_empty()
            || wire.schema != PARTITION_CACHE_SCHEMA
            || wire.key != key.raw()
            || wire.flags.has_unknown_bits()
        {
            return None;
        }
        Some((
            wire.flags
                .contains(HeapIsolationFlags::EFF_NON_RC_RAW_ALLOC),
            wire.flags
                .contains(HeapIsolationFlags::BYTE_BUF_RETYPED_ON_TIER_A),
        ))
    }

    pub(crate) fn write_heap_isolation(
        &self,
        key: HeapIsoKey,
        eff_non_rc: bool,
        byte_retype: bool,
    ) -> io::Result<()> {
        let wire = WireHeapIsolation {
            schema: PARTITION_CACHE_SCHEMA,
            key: key.raw(),
            flags: HeapIsolationFlags::from_flags(eff_non_rc, byte_retype),
        };
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| io::Error::other(format!("encode heap isolation: {err}")))?;
        let bytes = encode_envelope(ISO_MAGIC, PARTITION_CACHE_SCHEMA, key.raw(), &payload);
        write_atomic(&self.heap_iso_path(key), &bytes)
    }

    pub(crate) fn read_strprov_hint(
        &self,
        prog_key: StrProvProgramKey,
    ) -> Option<ProgramStrProvHint> {
        if let Some(mem) = &self.mem {
            if let Some(hint) = mem.get_strprov_hint(prog_key) {
                return Some(hint);
            }
        }
        let bytes = fs::read(self.strprov_path(prog_key)).ok()?;
        let payload = decode_envelope(&bytes, HINT_MAGIC, prog_key.raw())?;
        let (wire, rest) = postcard::take_from_bytes::<WireStrProvHint>(payload).ok()?;
        if !rest.is_empty() || wire.schema != PARTITION_CACHE_SCHEMA || wire.key != prog_key.raw() {
            return None;
        }
        let hint = ProgramStrProvHint {
            schema: wire.schema,
            key: StrProvProgramKey::from_hash(wire.key),
            fat_str: wire.fat_str,
        };
        if let Some(mem) = &self.mem {
            mem.insert_strprov_hint(hint);
        }
        Some(hint)
    }

    pub(crate) fn write_strprov_hint(&self, hint: &ProgramStrProvHint) -> io::Result<()> {
        if let Some(mem) = &self.mem {
            mem.insert_strprov_hint(*hint);
        }
        let wire = WireStrProvHint {
            schema: hint.schema,
            key: hint.key.raw(),
            fat_str: hint.fat_str,
        };
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| io::Error::other(format!("encode str_prov hint: {err}")))?;
        let bytes = encode_envelope(HINT_MAGIC, hint.schema, hint.key.raw(), &payload);
        write_atomic(&self.strprov_path(hint.key), &bytes)
    }

    pub(crate) fn read_strprov_state_hint(
        &self,
        prog_key: StrProvProgramKey,
    ) -> Option<(bool, bool)> {
        let bytes = fs::read(self.strprov_state_path(prog_key)).ok()?;
        let payload = decode_envelope(&bytes, STATE_MAGIC, prog_key.raw())?;
        let (wire, rest) = postcard::take_from_bytes::<WireStrProvStateHint>(payload).ok()?;
        if !rest.is_empty()
            || wire.schema != PARTITION_CACHE_SCHEMA
            || wire.key != prog_key.raw()
            || wire.flags.has_unknown_bits()
        {
            return None;
        }
        Some((
            wire.flags.contains(StrProvStateFlags::FAT_STR),
            wire.flags
                .contains(StrProvStateFlags::STRING_PROVENANCE_OBSERVED),
        ))
    }

    pub(crate) fn write_strprov_state_hint(
        &self,
        prog_key: StrProvProgramKey,
        fat_str: bool,
        string_prov_obs: bool,
    ) -> io::Result<()> {
        let wire = WireStrProvStateHint {
            schema: PARTITION_CACHE_SCHEMA,
            key: prog_key.raw(),
            flags: StrProvStateFlags::from_flags(fat_str, string_prov_obs),
        };
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| io::Error::other(format!("encode str_prov state hint: {err}")))?;
        let bytes = encode_envelope(
            STATE_MAGIC,
            PARTITION_CACHE_SCHEMA,
            prog_key.raw(),
            &payload,
        );
        write_atomic(&self.strprov_state_path(prog_key), &bytes)
    }

    pub(crate) fn read_strprov_witnesses(
        &self,
        context_key: StrProvWitnessKey,
    ) -> Option<StrProvWitnessSet> {
        let bytes = fs::read(self.strprov_witness_path(context_key)).ok()?;
        let payload = decode_envelope(&bytes, WITNESS_MAGIC, context_key.raw())?;
        let (mut wire, rest) = postcard::take_from_bytes::<WireStrProvWitnessSet>(payload).ok()?;
        if !rest.is_empty()
            || wire.schema != PARTITION_CACHE_SCHEMA
            || wire.key != context_key.raw()
        {
            return None;
        }
        wire.entries.retain(|entry| !entry.is_empty());
        if wire.entries.is_empty() {
            return None;
        }
        wire.entries.truncate(MAX_STRPROV_WITNESSES);
        let typed_entries = wire
            .entries
            .into_iter()
            .map(|entry| {
                entry
                    .into_iter()
                    .map(|item| {
                        (
                            item.crate_name,
                            item.bucket,
                            ContentKey::from_hash(item.content_key),
                        )
                    })
                    .collect()
            })
            .collect();
        Some(StrProvWitnessSet {
            entries: typed_entries,
        })
    }

    pub(crate) fn record_strprov_witnesses(
        &self,
        context_key: StrProvWitnessKey,
        new_entries: Vec<Vec<(String, u32, ContentKey)>>,
    ) -> io::Result<()> {
        let mut merged: Vec<Vec<(String, u32, ContentKey)>> = Vec::new();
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
        let wire_entries: Vec<Vec<WireStrProvWitnessEntry>> = merged
            .into_iter()
            .map(|entry| {
                entry
                    .into_iter()
                    .map(|(crate_name, bucket, key)| WireStrProvWitnessEntry {
                        crate_name,
                        bucket,
                        content_key: key.raw(),
                    })
                    .collect()
            })
            .collect();
        let wire = WireStrProvWitnessSet {
            schema: PARTITION_CACHE_SCHEMA,
            key: context_key.raw(),
            entries: wire_entries,
        };
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| io::Error::other(format!("encode str_prov witnesses: {err}")))?;
        let bytes = encode_envelope(
            WITNESS_MAGIC,
            PARTITION_CACHE_SCHEMA,
            context_key.raw(),
            &payload,
        );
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

    fn sample_partition(key: FullKey) -> CachedPartition {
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
            spills_used: 2,
            uses_sentinel_err: true,
        }
    }

    #[test]
    fn cache_round_trips_partition_meta_and_strprov_hint() {
        let dir = temp_cache_dir("roundtrip");
        let cache = PartitionCache::new(dir.clone());
        let content_key = ContentKey::from_hash(Hash128::of(b"content-key-1"));
        let full_key = FullKey::from_hash(Hash128::of(b"full-key-1"));
        let prog_key = StrProvProgramKey::from_hash(Hash128::of(b"prog-key-1"));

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
        assert_eq!(
            cache.read_meta(ContentKey::from_hash(Hash128::of(b"other"))),
            None
        );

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
        let key = FullKey::from_hash(Hash128::of(b"corrupt-key"));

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
        let ctx = StrProvWitnessKey::from_hash(Hash128::of(b"witness-ctx-1"));

        assert_eq!(cache.read_strprov_witnesses(ctx), None);

        // Empty witness entries are never persisted.
        cache
            .record_strprov_witnesses(ctx, vec![Vec::new()])
            .expect("skip empty");
        assert_eq!(cache.read_strprov_witnesses(ctx), None);

        let w1 = vec![
            (
                "app".to_owned(),
                1u32,
                ContentKey::from_hash(Hash128::of(b"p1")),
            ),
            (
                "core".to_owned(),
                0x8000_0002u32,
                ContentKey::from_hash(Hash128::of(b"p2")),
            ),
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
                ContentKey::from_hash(Hash128::of(&i.to_le_bytes())),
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

    #[test]
    fn repr_facts_round_trips_and_fails_closed_on_corruption() {
        let dir = temp_cache_dir("repr");
        let cache = PartitionCache::new(dir.clone());
        let key = ReprFactsKey::from_hash(Hash128::of(b"repr-key-1"));
        let payload = b"partition-repr-facts-payload-v1".to_vec();

        assert_eq!(cache.read_repr_facts(key), None);
        cache
            .write_repr_facts(key, &payload)
            .expect("write repr facts");
        assert_eq!(cache.read_repr_facts(key), Some(payload.clone()));
        assert_eq!(
            cache.read_repr_facts(ReprFactsKey::from_hash(Hash128::of(b"other-repr"))),
            None
        );

        let path = cache.repr_path(key);
        let original = fs::read(&path).expect("read repr file");

        // Truncated file -> miss.
        fs::write(&path, &original[..original.len() / 2]).expect("write truncated repr");
        assert_eq!(cache.read_repr_facts(key), None);

        // Single bit flip in payload -> checksum mismatch -> miss.
        let mut flipped = original.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        fs::write(&path, &flipped).expect("write flipped repr");
        assert_eq!(cache.read_repr_facts(key), None);

        // Trailing garbage byte -> checksum mismatch -> miss.
        let mut trailing = original.clone();
        trailing.push(0xCC);
        fs::write(&path, &trailing).expect("write trailing repr");
        assert_eq!(cache.read_repr_facts(key), None);

        // Schema mismatch in envelope -> miss.
        let mut bad_schema = original;
        bad_schema[8..12].copy_from_slice(&(PARTITION_CACHE_SCHEMA + 1).to_le_bytes());
        fs::write(&path, &bad_schema).expect("write bad schema repr");
        assert_eq!(cache.read_repr_facts(key), None);

        // Overwriting recovers cleanly.
        cache
            .write_repr_facts(key, &payload)
            .expect("overwrite repr facts");
        assert_eq!(cache.read_repr_facts(key), Some(payload));

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn heap_facts_round_trips_and_fails_closed_on_corruption_and_key_mismatch() {
        let dir = temp_cache_dir("heap");
        let cache = PartitionCache::new(dir.clone());
        let key = HeapFactsKey::from_hash(Hash128::of(b"heap-key-1"));
        let other = HeapFactsKey::from_hash(Hash128::of(b"heap-key-other"));
        let payload = b"partition-heap-facts-payload-v1".to_vec();

        assert_eq!(cache.read_heap_facts(key), None);
        cache
            .write_heap_facts(key, &payload)
            .expect("write heap facts");
        assert_eq!(cache.read_heap_facts(key), Some(payload.clone()));
        assert_eq!(cache.read_heap_facts(other), None);

        let path = cache.heap_path(key);
        let original = fs::read(&path).expect("read heap file");

        // Copying bytes under a different key path must fail closed on envelope key mismatch.
        fs::write(cache.heap_path(other), &original).expect("copy heap file under other key");
        assert_eq!(cache.read_heap_facts(other), None);

        // Wrong magic (e.g. a `.repr` blob placed at a `.heap` path) -> miss.
        let mut wrong_magic = original.clone();
        wrong_magic[..8].copy_from_slice(&REPR_MAGIC);
        fs::write(&path, &wrong_magic).expect("write wrong magic");
        assert_eq!(cache.read_heap_facts(key), None);

        // Truncated file -> miss.
        fs::write(&path, &original[..original.len() / 2]).expect("write truncated heap");
        assert_eq!(cache.read_heap_facts(key), None);

        // Single bit flip in payload -> checksum mismatch -> miss.
        let mut flipped = original.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        fs::write(&path, &flipped).expect("write flipped heap");
        assert_eq!(cache.read_heap_facts(key), None);

        // Trailing garbage byte -> checksum mismatch -> miss.
        let mut trailing = original.clone();
        trailing.push(0xDD);
        fs::write(&path, &trailing).expect("write trailing heap");
        assert_eq!(cache.read_heap_facts(key), None);

        // Schema mismatch in envelope -> miss.
        let mut bad_schema = original;
        bad_schema[8..12].copy_from_slice(&(PARTITION_CACHE_SCHEMA + 1).to_le_bytes());
        fs::write(&path, &bad_schema).expect("write bad schema heap");
        assert_eq!(cache.read_heap_facts(key), None);

        // Overwriting recovers cleanly.
        cache
            .write_heap_facts(key, &payload)
            .expect("overwrite heap facts");
        assert_eq!(cache.read_heap_facts(key), Some(payload));

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn heap_isolation_round_trips_and_fails_closed_on_corruption_and_key_mismatch() {
        let dir = temp_cache_dir("heap-iso");
        let cache = PartitionCache::new(dir.clone());

        for (idx, &(eff_non_rc, byte_retype)) in
            [(false, false), (true, false), (false, true), (true, true)]
                .iter()
                .enumerate()
        {
            let key = HeapIsoKey::from_hash(Hash128::of(format!("heap-iso-key-{idx}").as_bytes()));
            assert_eq!(cache.read_heap_isolation(key), None);
            cache
                .write_heap_isolation(key, eff_non_rc, byte_retype)
                .expect("write heap isolation");
            assert_eq!(
                cache.read_heap_isolation(key),
                Some((eff_non_rc, byte_retype))
            );
        }

        let key = HeapIsoKey::from_hash(Hash128::of(b"heap-iso-corrupt"));
        let other = HeapIsoKey::from_hash(Hash128::of(b"heap-iso-other"));
        cache
            .write_heap_isolation(key, true, false)
            .expect("write heap iso corrupt seed");
        let path = cache.heap_iso_path(key);
        let original = fs::read(&path).expect("read iso file");
        assert_eq!(cache.read_heap_isolation(key), Some((true, false)));

        // Key mismatch when copied under another key -> miss.
        fs::write(cache.heap_iso_path(other), &original).expect("copy iso file under other key");
        assert_eq!(cache.read_heap_isolation(other), None);

        // Truncated file -> miss.
        fs::write(&path, &original[..original.len() / 2]).expect("write truncated iso");
        assert_eq!(cache.read_heap_isolation(key), None);

        // Single bit flip -> checksum mismatch -> miss.
        let mut flipped = original.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        fs::write(&path, &flipped).expect("write flipped iso");
        assert_eq!(cache.read_heap_isolation(key), None);

        // Trailing garbage inside valid envelope -> postcard trailing-bytes check -> miss.
        let mut inner_payload = postcard::to_allocvec(&WireHeapIsolation {
            schema: PARTITION_CACHE_SCHEMA,
            key: key.raw(),
            flags: HeapIsolationFlags::from_flags(true, false),
        })
        .expect("wire");
        inner_payload.push(0x99);
        let bad_trailing =
            encode_envelope(ISO_MAGIC, PARTITION_CACHE_SCHEMA, key.raw(), &inner_payload);
        fs::write(&path, &bad_trailing).expect("write inner trailing iso");
        assert_eq!(cache.read_heap_isolation(key), None);

        // Schema mismatch in envelope -> miss.
        let mut bad_schema = original;
        bad_schema[8..12].copy_from_slice(&(PARTITION_CACHE_SCHEMA + 1).to_le_bytes());
        fs::write(&path, &bad_schema).expect("write bad schema iso");
        assert_eq!(cache.read_heap_isolation(key), None);

        // Overwriting recovers cleanly.
        cache
            .write_heap_isolation(key, false, true)
            .expect("overwrite iso");
        assert_eq!(cache.read_heap_isolation(key), Some((false, true)));

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn strprov_state_hint_round_trips_and_fails_closed_on_corruption_and_key_mismatch() {
        let dir = temp_cache_dir("strprov-state");
        let cache = PartitionCache::new(dir.clone());

        for (idx, &(fat_str, string_prov_obs)) in [(false, false), (true, false), (true, true)]
            .iter()
            .enumerate()
        {
            let key = StrProvProgramKey::from_hash(Hash128::of(
                format!("strprov-state-key-{idx}").as_bytes(),
            ));
            assert_eq!(cache.read_strprov_state_hint(key), None);
            cache
                .write_strprov_state_hint(key, fat_str, string_prov_obs)
                .expect("write strprov state hint");
            assert_eq!(
                cache.read_strprov_state_hint(key),
                Some((fat_str, string_prov_obs))
            );
        }

        let key = StrProvProgramKey::from_hash(Hash128::of(b"strprov-state-corrupt"));
        let other = StrProvProgramKey::from_hash(Hash128::of(b"strprov-state-other"));
        cache
            .write_strprov_state_hint(key, true, true)
            .expect("write strprov state seed");
        let path = cache.strprov_state_path(key);
        let original = fs::read(&path).expect("read state file");
        assert_eq!(cache.read_strprov_state_hint(key), Some((true, true)));

        // Key mismatch when copied under another key -> miss.
        fs::write(cache.strprov_state_path(other), &original)
            .expect("copy state file under other key");
        assert_eq!(cache.read_strprov_state_hint(other), None);

        // Truncated file -> miss.
        fs::write(&path, &original[..original.len() / 2]).expect("write truncated state");
        assert_eq!(cache.read_strprov_state_hint(key), None);

        // Single bit flip -> checksum mismatch -> miss.
        let mut flipped = original.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        fs::write(&path, &flipped).expect("write flipped state");
        assert_eq!(cache.read_strprov_state_hint(key), None);

        // Trailing garbage inside valid envelope -> postcard trailing-bytes check -> miss.
        let mut inner_payload = postcard::to_allocvec(&WireStrProvStateHint {
            schema: PARTITION_CACHE_SCHEMA,
            key: key.raw(),
            flags: StrProvStateFlags::from_flags(true, true),
        })
        .expect("wire");
        inner_payload.push(0x77);
        let bad_trailing = encode_envelope(
            STATE_MAGIC,
            PARTITION_CACHE_SCHEMA,
            key.raw(),
            &inner_payload,
        );
        fs::write(&path, &bad_trailing).expect("write inner trailing state");
        assert_eq!(cache.read_strprov_state_hint(key), None);

        // Schema mismatch in envelope -> miss.
        let mut bad_schema = original;
        bad_schema[8..12].copy_from_slice(&(PARTITION_CACHE_SCHEMA + 1).to_le_bytes());
        fs::write(&path, &bad_schema).expect("write bad schema state");
        assert_eq!(cache.read_strprov_state_hint(key), None);

        // Overwriting recovers cleanly.
        cache
            .write_strprov_state_hint(key, true, false)
            .expect("overwrite state");
        assert_eq!(cache.read_strprov_state_hint(key), Some((true, false)));

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn erased_cast_facts_round_trip_and_fail_closed_on_corruption() {
        let dir = temp_cache_dir("ecast-facts");
        let cache = PartitionCache::new(dir.clone());
        let key = ErasedCastFactsKey::from_hash(Hash128::of(b"ecast-key"));
        let other = ErasedCastFactsKey::from_hash(Hash128::of(b"ecast-other"));
        let payload = b"erased-cast-payload-v1";

        assert_eq!(cache.read_erased_cast_facts(key), None);
        cache
            .write_erased_cast_facts(key, payload)
            .expect("write ecast facts");
        assert_eq!(
            cache.read_erased_cast_facts(key).as_deref(),
            Some(payload.as_slice())
        );

        let path = cache.ecast_path(key);
        let original = fs::read(&path).expect("read ecast file");

        // Key mismatch when copied under another key -> miss.
        fs::write(cache.ecast_path(other), &original).expect("copy ecast under other key");
        assert_eq!(cache.read_erased_cast_facts(other), None);

        // Single bit flip -> checksum mismatch -> miss.
        let mut flipped = original.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        fs::write(&path, &flipped).expect("write flipped ecast");
        assert_eq!(cache.read_erased_cast_facts(key), None);

        // Wrong magic -> miss.
        let mut wrong_magic = original;
        wrong_magic[..8].copy_from_slice(&HEAP_MAGIC);
        fs::write(&path, &wrong_magic).expect("write wrong magic ecast");
        assert_eq!(cache.read_erased_cast_facts(key), None);

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn explicit_mem_cache_serves_hits_after_disk_deletion() {
        let dir = temp_cache_dir("explicit-mem");
        let mem = Arc::new(crate::daemon::PartitionMemCache::new());
        let cache = PartitionCache::with_mem_cache(dir.clone(), Some(Arc::clone(&mem)));
        let content_key = ContentKey::from_hash(Hash128::of(b"mem-meta-key"));
        let full_key = FullKey::from_hash(Hash128::of(b"mem-part-key"));
        let prog_key = StrProvProgramKey::from_hash(Hash128::of(b"mem-prog-key"));

        let meta = PartitionMeta {
            schema: PARTITION_CACHE_SCHEMA,
            content_key,
            uses_js_panic_error: false,
            has_non_std_str_prov_sink: true,
            direct_str_prov_demand: false,
            uses_type_id: false,
            has_zero_arg_bool_or_tid: false,
        };
        let part = sample_partition(full_key);
        let hint = ProgramStrProvHint {
            schema: PARTITION_CACHE_SCHEMA,
            key: prog_key,
            fat_str: true,
        };
        cache.write_meta(&meta).expect("write meta");
        cache.write_partition(&part).expect("write part");
        cache.write_strprov_hint(&hint).expect("write hint");

        // Remove disk files; explicit in-RAM cache must still serve every entry.
        fs::remove_file(cache.meta_path(content_key)).expect("rm meta");
        fs::remove_file(cache.part_path(full_key)).expect("rm part");
        fs::remove_file(cache.strprov_path(prog_key)).expect("rm hint");

        assert_eq!(cache.read_meta(content_key), Some(meta));
        assert_eq!(cache.read_partition(full_key), Some(part));
        assert_eq!(cache.read_strprov_hint(prog_key), Some(hint));

        // A cache without `mem` sees disk misses cleanly.
        let disk_only = PartitionCache::new(dir.clone());
        assert_eq!(disk_only.read_meta(content_key), None);
        assert_eq!(disk_only.read_partition(full_key), None);
        assert_eq!(disk_only.read_strprov_hint(prog_key), None);

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }
}
