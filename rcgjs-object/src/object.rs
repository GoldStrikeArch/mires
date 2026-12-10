//! The pure binary object file: format 35.
//!
//! An object is what one codegen unit becomes and what the link step reads back out of an rlib:
//!
//! ```text
//! RCGJS\0 · u16 format · u32 header len · postcard(Header)
//! · u32 table len · postcard(Vec<SectionEntry>) · sections
//! ```
//!
//! Every section is a byte range of the file (`SectionEntry.offset` is from byte 0) with a
//! [`Hash128`] checksum the reader verifies before decoding anything out of it:
//!
//! | id | section | contents |
//! | --- | --- | --- |
//! | S1 | interns | `postcard(Packed { ulen, compress(postcard(Interns)) })`: strings, bytes, signatures, source facts, the crate-scope `TypeTable`, decoded lazily on first access. |
//! | S2 | summaries | `postcard(Vec<ItemSummary>)`, uncompressed, decoded eagerly. |
//! | S3 | bodies | `u32 table len · postcard(Vec<BlobEntry>) · blobs`: content-addressed, independently compressed `postcard(Body)` blobs; two items with one body share one blob. |
//! | S4 | item meta | Per-item metadata (zombies, debug path, TypeScript signature, allocator provider, synthesized item descriptor). |
//! | S5 | origins | Independently compressed `postcard(OriginTable)` blobs, one per item that has a body. |
//! | S6 | sources | Independently compressed source text, retained for later source-map emission. |
//!
//! [`ItemSummary::body_blob`] addresses a blob in S3 and [`ItemSummary::origin_blob`] a blob in
//! S5, both relative to their section's start. A reader inflates a body only when it asks for it,
//! which is what makes "decode only the reachable bodies" a property of the reader rather than of
//! the writer.
//!
//! [`FORMAT_VERSION`] is bumped whenever any of this changes shape; postcard is not
//! self-describing, so an object written in another shape would parse into something else rather
//! than fail. The header additionally pins the JIR schema, the rustc that produced the object, its
//! data layout, and the emit-affecting options, so that a mismatch is a diagnostic naming the
//! rebuild that fixes it instead of a miscompilation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Deref;
use std::path::Path;
use std::sync::{OnceLock, RwLock};

use serde::{Deserialize, Serialize};

use crate::ident::JsName;
use crate::jir::codec::{self, Codec, CodecError};
use crate::jir::decline::Decline;
use crate::jir::hash::{Hash128, HashAlgorithm};
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::OriginTable;
use crate::jir::semantic::Body;
use crate::jir::summary::{self, ItemClass, ItemSummary, SemanticKey, SummaryPayload};
use crate::jir::JIR_SCHEMA;

/// The object format. Every object in a program has to carry this one.
pub const FORMAT_VERSION: u16 = 35;

/// The marker that opens an object file.
pub const MAGIC: [u8; 6] = *b"RCGJS\0";

// -------------------------------------------------------------------------------------------
// Item metadata shared by the summary index and the producer
// -------------------------------------------------------------------------------------------

/// What an item is, which decides how it is ordered in the output.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ItemKind {
    /// Append-only: postcard serializes this enum by discriminant index.
    ///
    /// A function declaration. Hoisted by JavaScript, so order does not matter.
    Fn,
    /// A module level `let`, from a Rust `static`. Must precede its users.
    Static,
    /// An interned vtable, emitted as a module level array.
    Vtable,
    /// A piece of the allocator shim.
    Alloc,
    /// A hoisted shared constant — a `#[track_caller]` location, a long string literal — emitted
    /// as a module level `const`.
    Const,
    /// An `import` declaration, in ES module output. Printed before everything else.
    ///
    /// One item binds one name, and the item's name *is* that binding: an import is then reachable
    /// exactly when some other item mentions what it binds, and two crates that import the same
    /// name from the same module produce one item with one text, which the link step collapses
    /// like any other duplicate. The item's `debug_path` is the module specifier it imports from.
    Import,
}

impl ItemKind {
    /// Whether the item is a module level binding, which has to be initialized in order.
    pub fn is_binding(self) -> bool {
        matches!(self, ItemKind::Static | ItemKind::Vtable | ItemKind::Const)
    }
}

/// Attribute-declared code-split chunk target attached to an exported item.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ChunkTarget {
    pub name: String,
    pub role: crate::artifact::EntryRole,
}

/// How an item joins the program: its name, its rooting, and its visibility.
///
/// The four legal combinations are represented directly as variants, making illegal boolean
/// matrices (such as `exported && !root`, `exported && fixed_name.is_none()`, or
/// `chunk.is_some() && !exported`) unrepresentable at compile time.
///
/// A `#[no_mangle]` item in the crate being linked is [`Linkage::Exported`]. When the same item is
/// read back out of a dependency's rlib, [`Linkage::demote`] lowers it to [`Linkage::Fixed`] so it
/// keeps its exact name (preventing minification renames) while ceasing to root or export itself.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum Linkage {
    /// An item only this program refers to, under a minifiable name only this program sees.
    #[default]
    Internal,
    /// An item emitted under an exact `name` that is neither a DCE root nor exported.
    ///
    /// Used for allocator shims, extern imports, and demoted dependency exports.
    Fixed { name: JsName },
    /// An item emitted under an exact `name` that is a DCE root, but not part of the module's
    /// export interface (e.g. `global_asm!` poison items).
    Rooted { name: JsName },
    /// An item exposed to the host under `name` (`#[no_mangle]`, `#[export_name]`, `#[js_export]`):
    /// fixed name, DCE root, and named in ES module export clauses, optionally targeting a
    /// code-split chunk.
    Exported {
        name: JsName,
        chunk: Option<ChunkTarget>,
    },
}

impl Linkage {
    /// An item only this program refers to, under a name only this program sees.
    pub fn internal() -> Linkage {
        Linkage::Internal
    }

    /// An item the program exposes to its host under `name`: `#[no_mangle]`, `#[export_name]`.
    pub fn exported(name: JsName) -> Linkage {
        Linkage::Exported { name, chunk: None }
    }

    /// An item that keeps `name` and is a root, but is no part of the program's interface.
    pub fn rooted(name: JsName) -> Linkage {
        Linkage::Rooted { name }
    }

    /// An item that must be emitted under `name` and is nothing else: not a root, not exported.
    ///
    /// The allocator shim is the case. Its name is fixed because the calls to it are compiled into
    /// `library/alloc` under exactly that symbol, and it is not a root because a program that never
    /// allocates should not carry one.
    pub fn fixed(name: JsName) -> Linkage {
        Linkage::Fixed { name }
    }

    /// Attaches an attribute-declared code-split chunk target to an exported linkage.
    ///
    /// # Panics
    ///
    /// Panics if called on a non-[`Linkage::Exported`] linkage.
    pub fn with_chunk(self, chunk_name: String, role: crate::artifact::EntryRole) -> Self {
        match self {
            Linkage::Exported { name, .. } => Linkage::Exported {
                name,
                chunk: Some(ChunkTarget {
                    name: chunk_name,
                    role,
                }),
            },
            other => panic!("cannot attach a chunk target to non-exported linkage {other:?}"),
        }
    }

    /// Whether this item has internal linkage (not fixed, not rooted, not exported).
    pub const fn is_internal(&self) -> bool {
        matches!(self, Linkage::Internal)
    }

    /// Whether this item is a dead-code-elimination root.
    pub const fn is_root(&self) -> bool {
        matches!(self, Linkage::Rooted { .. } | Linkage::Exported { .. })
    }

    /// Whether the module's export clause names this item.
    pub const fn is_exported(&self) -> bool {
        matches!(self, Linkage::Exported { .. })
    }

    /// The exact name the item must be emitted under, if pinned. Minification never renames it.
    pub const fn fixed_name(&self) -> Option<&JsName> {
        match self {
            Linkage::Internal => None,
            Linkage::Fixed { name } | Linkage::Rooted { name } | Linkage::Exported { name, .. } => {
                Some(name)
            }
        }
    }

    /// The exact name as `&str`, if pinned.
    pub fn fixed_name_str(&self) -> Option<&str> {
        self.fixed_name().map(JsName::as_str)
    }

    /// The attribute-declared code-split chunk target, if exported into a chunk.
    pub const fn chunk(&self) -> Option<&ChunkTarget> {
        match self {
            Linkage::Exported { chunk, .. } => chunk.as_ref(),
            Linkage::Internal | Linkage::Fixed { .. } | Linkage::Rooted { .. } => None,
        }
    }

    /// Clears any chunk target while preserving exported linkage.
    pub fn clear_chunk(&mut self) {
        if let Linkage::Exported { chunk, .. } = self {
            *chunk = None;
        }
    }

    /// Ensures this item has a fixed name, upgrading [`Linkage::Internal`] to [`Linkage::Fixed`].
    pub fn ensure_fixed_name(&mut self, fallback: JsName) {
        if matches!(self, Linkage::Internal) {
            *self = Linkage::Fixed { name: fallback };
        }
    }

    /// Ensures this item is [`Linkage::Exported`], preserving any existing fixed name or chunk.
    pub fn promote_to_exported(&mut self, fallback: JsName) {
        match self {
            Linkage::Exported { .. } => {}
            Linkage::Internal => {
                *self = Linkage::Exported {
                    name: fallback,
                    chunk: None,
                };
            }
            Linkage::Fixed { name } | Linkage::Rooted { name } => {
                let name = std::mem::replace(name, fallback);
                *self = Linkage::Exported { name, chunk: None };
            }
        }
    }

    /// Turns this into the linkage of the same item seen from a dependency.
    ///
    /// The name survives and everything else goes. Keeping the name is what stops minification
    /// from renaming a dependency's `#[no_mangle]` item that external JavaScript calls; dropping
    /// the rest is what keeps `compiler_builtins`' few hundred exports from rooting all of `core`.
    pub fn demote(&mut self) {
        *self = match std::mem::take(self) {
            Linkage::Internal => Linkage::Internal,
            Linkage::Fixed { name } | Linkage::Rooted { name } | Linkage::Exported { name, .. } => {
                Linkage::Fixed { name }
            }
        };
    }
}

/// One generated-to-source mapping entry inside an [`ItemMap`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MapSegment {
    pub line: u32,
    pub col: u32,
    pub source: u32,
    pub src_line: u32,
    pub src_col: u32,
    pub name: Option<u32>,
}

/// The source map entries for one item, with generated lines relative to its own first line.
///
/// Relative, because an item's place in the finished program is not known until the link step has
/// decided what is reachable, and an item from an rlib was printed in another compilation entirely.
/// An item's JavaScript always starts at the beginning of a line, so only the line has to be
/// rebased; the columns are already right.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ItemMap {
    pub sources: Vec<String>,
    pub names: Vec<String>,
    /// Mapping entries whose `source` and `name` fields index the two lists above.
    pub segments: Vec<MapSegment>,
}

// -------------------------------------------------------------------------------------------
// The container
// -------------------------------------------------------------------------------------------

/// What every object in a program has to agree on.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Header {
    /// [`JIR_SCHEMA`] at write time.
    pub jir_schema: u16,
    /// A digest of the producing rustc's version string (`sess.cfg_version`, the `rustc -vV`
    /// release line), so an object from another toolchain is caught before its type ids are
    /// compared with this one's.
    pub rustc_version_hash: u64,
    /// The target's data layout string.
    pub data_layout: String,
    /// The emit-affecting backend options, normalized (`key=value` pairs sorted by key, last
    /// value per key), which every object in a program must have been compiled with.
    pub emit_args: String,
    /// The Rust crate the object's items belong to.
    pub crate_name: String,
    pub codec: Codec,
    pub hash: HashAlgorithm,
}

/// The sections, by id.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SectionId {
    Interns = 1,
    Summaries = 2,
    Bodies = 3,
    ItemMeta = 4,
    Origins = 5,
    Sources = 6,
}

impl SectionId {
    pub const ALL: [SectionId; 6] = [
        SectionId::Interns,
        SectionId::Summaries,
        SectionId::Bodies,
        SectionId::ItemMeta,
        SectionId::Origins,
        SectionId::Sources,
    ];

    pub fn name(self) -> &'static str {
        match self {
            SectionId::Interns => "S1 interns",
            SectionId::Summaries => "S2 summaries",
            SectionId::Bodies => "S3 bodies",
            SectionId::ItemMeta => "S4 item meta",
            SectionId::Origins => "S5 origins",
            SectionId::Sources => "S6 sources",
        }
    }

    fn from_id(id: u16) -> Option<SectionId> {
        SectionId::ALL
            .into_iter()
            .find(|section| *section as u16 == id)
    }
}

/// One row of the section table.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SectionEntry {
    pub id: u16,
    /// From the start of the member.
    pub offset: u64,
    pub len: u64,
    pub checksum: Hash128,
}

/// A byte range inside a section, with the length it inflates to. `clen == ulen` for an
/// uncompressed range.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct BlobRef {
    pub offset: u64,
    pub clen: u64,
    pub ulen: u64,
}

/// One row of the S3 blob table.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BlobEntry {
    /// The content hash of the inflated postcard bytes.
    pub hash: Hash128,
    /// From the start of S3.
    pub offset: u64,
    pub clen: u64,
    pub ulen: u64,
}

impl BlobEntry {
    pub fn blob_ref(&self) -> BlobRef {
        BlobRef {
            offset: self.offset,
            clen: self.clen,
            ulen: self.ulen,
        }
    }
}

/// A single deflated payload with its inflated length (S1).
#[derive(Serialize, Deserialize)]
struct Packed {
    ulen: u64,
    data: Vec<u8>,
}

/// A failure to read an object.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ObjectError {
    /// The header names another format.
    Format { found: u16 },
    /// The header's JIR schema is not this crate's.
    Schema { found: u16 },
    /// Anything structurally wrong: a section checksum that does not match, an offset out of
    /// range, bytes that do not decode.
    Corrupt(String),
    /// A per-item decode failure (a body or origin blob).
    Item { name: JsName, message: String },
}

impl fmt::Display for ObjectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ObjectError::Format { found } => write!(
                f,
                "this object holds an rcgjs item table in format {found}, and this backend reads \
                 format {FORMAT_VERSION}: it was written by another build of the backend. Rebuild \
                 everything this program links against, the sysroot included \
                 (`scripts/build_sysroot.sh --clean`)"
            ),
            ObjectError::Schema { found } => write!(
                f,
                "this object carries JIR schema {found}, and this backend reads schema \
                 {JIR_SCHEMA}: it was written by another build of the backend. Rebuild everything \
                 this program links against, the sysroot included \
                 (`scripts/build_sysroot.sh --clean`)"
            ),
            ObjectError::Corrupt(message) => write!(f, "corrupt rcgjs object: {message}"),
            ObjectError::Item { name, message } => {
                write!(f, "rcgjs item `{name}`: {message}")
            }
        }
    }
}

impl std::error::Error for ObjectError {}

impl From<CodecError> for ObjectError {
    fn from(err: CodecError) -> ObjectError {
        ObjectError::Corrupt(err.0)
    }
}

// -------------------------------------------------------------------------------------------
// Writing
// -------------------------------------------------------------------------------------------

/// The JIR body input handed to [`Writer::push_item`].
pub enum ItemInputBody<'a> {
    /// An encoded JIR-S body and its origin table.
    Available {
        body: &'a Body,
        origins: &'a OriginTable,
    },
    /// No JIR body; `0` records why the item is unavailable.
    Unavailable(Decline),
}

/// What the producer knows about one item, before the writer places it.
pub struct ItemInput<'a> {
    pub key: SemanticKey,
    pub body: ItemInputBody<'a>,
    /// The item's `refs`, sorted, its own name excluded.
    pub deps: Vec<JsName>,
    pub kind: ItemKind,
    pub linkage: Linkage,
    pub dts: bool,
}

/// Builds one pure-binary object file.
///
/// Items are pushed in output order; the index [`Writer::push_item`] returns is the item's position
/// in S2, which is also the position the producer writes its S4 record at.
pub struct Writer {
    header: Header,
    interns: Interns,
    summaries: Vec<ItemSummary>,
    blobs: Vec<BlobEntry>,
    blob_index: BTreeMap<Hash128, usize>,
    /// The S3 blob bytes, before the table is prepended.
    body_bytes: Vec<u8>,
    origin_bytes: Vec<u8>,
}

impl Writer {
    /// Starts an object with crate-scope `interns` that every pushed body refers into.
    pub fn new(header: Header, interns: Interns) -> Writer {
        Writer {
            header,
            interns,
            summaries: Vec::new(),
            blobs: Vec::new(),
            blob_index: BTreeMap::new(),
            body_bytes: Vec::new(),
            origin_bytes: Vec::new(),
        }
    }

    /// Appends the item's summary to the index, storing its body (content-addressed) and origins.
    /// Returns the item's index.
    pub fn push_item(&mut self, item: ItemInput<'_>) -> usize {
        let payload = match item.body {
            ItemInputBody::Available { body, origins } => {
                let bytes = codec::encode_body(body);
                let hash = Hash128::of(&bytes);
                let index = match self.blob_index.get(&hash) {
                    Some(index) => *index,
                    None => {
                        let packed = self.header.codec.compress(&bytes);
                        let entry = BlobEntry {
                            hash,
                            offset: self.body_bytes.len() as u64,
                            clen: packed.len() as u64,
                            ulen: bytes.len() as u64,
                        };
                        self.body_bytes.extend_from_slice(&packed);
                        self.blobs.push(entry);
                        self.blob_index.insert(hash, self.blobs.len() - 1);
                        self.blobs.len() - 1
                    }
                };
                let normalized = summary::semantic_hash(body, &self.interns);
                let physical = summary::PhysicalSummary::of(body, &self.interns.types, normalized);
                let thin = Some(summary::ThinSummary::of(body, &self.interns));
                let body_ref = self.blobs[index].blob_ref();

                let origin_plain = codec::encode_origins(origins);
                let origin_packed = self.header.codec.compress(&origin_plain);
                let origin_ref = BlobRef {
                    offset: self.origin_bytes.len() as u64,
                    clen: origin_packed.len() as u64,
                    ulen: origin_plain.len() as u64,
                };
                self.origin_bytes.extend_from_slice(&origin_packed);

                let abi = body.as_fn().map(|func| func.signature.abi);
                let class = ItemClass::of(body, &self.interns.types);
                SummaryPayload::Available {
                    body_hash: hash,
                    semantic_hash: normalized,
                    abi,
                    physical,
                    thin,
                    body: body_ref,
                    origin: origin_ref,
                    class,
                }
            }
            ItemInputBody::Unavailable(decline) => SummaryPayload::Unavailable { decline },
        };

        self.summaries.push(ItemSummary {
            key: item.key,
            payload,
            deps: item.deps,
            kind: item.kind,
            linkage: item.linkage,
            dts: item.dts,
        });
        self.summaries.len() - 1
    }

    /// The summaries pushed so far, for a producer that wants to check them.
    pub fn summaries(&self) -> &[ItemSummary] {
        &self.summaries
    }

    /// Finishes the object. `item_meta` is the producer's S4 payload.
    pub fn finish(self, item_meta: &[u8], sources: &BTreeMap<String, String>) -> Vec<u8> {
        let codec = self.header.codec;

        let interns_plain = codec::encode(&self.interns);
        let s1 = codec::encode(&Packed {
            ulen: interns_plain.len() as u64,
            data: codec.compress(&interns_plain),
        });

        // S3 is the blob table followed by the blobs. A body's `BlobRef` counts from the section's
        // start, so the table's own span is added now that it is known.
        let blob_table = codec::encode(&self.blobs);
        let table_span = 4 + blob_table.len() as u64;
        let mut s3 = Vec::with_capacity(table_span as usize + self.body_bytes.len());
        s3.extend_from_slice(&(blob_table.len() as u32).to_le_bytes());
        s3.extend_from_slice(&blob_table);
        s3.extend_from_slice(&self.body_bytes);
        let mut summaries = self.summaries;
        for summary in &mut summaries {
            if let Some(body) = summary.body_blob_mut() {
                body.offset += table_span;
            }
        }
        let s2 = codec::encode(&summaries);
        let s5 = self.origin_bytes;

        let source_bytes = codec::encode(sources);
        let s6 = codec::encode(&Packed {
            ulen: source_bytes.len() as u64,
            data: codec.compress(&source_bytes),
        });
        let sections: [(SectionId, &[u8]); 6] = [
            (SectionId::Interns, &s1),
            (SectionId::Summaries, &s2),
            (SectionId::Bodies, &s3),
            (SectionId::ItemMeta, item_meta),
            (SectionId::Origins, &s5),
            (SectionId::Sources, &s6),
        ];

        let header = codec::encode(&self.header);
        // The table's own size is fixed once its row count and field widths are known; offsets are
        // therefore computed with a table of the final size.
        let mut entries: Vec<SectionEntry> = sections
            .iter()
            .map(|(id, bytes)| SectionEntry {
                id: *id as u16,
                offset: 0,
                len: bytes.len() as u64,
                checksum: Hash128::of(bytes),
            })
            .collect();
        // postcard varints: an offset's encoded width depends on its value, so iterate until the
        // layout is a fixed point (it converges in one or two steps).
        let mut table = codec::encode(&entries);
        loop {
            let mut offset = (MAGIC.len() + 2 + 4 + header.len() + 4 + table.len()) as u64;
            for (entry, (_, bytes)) in entries.iter_mut().zip(sections.iter()) {
                entry.offset = offset;
                offset += bytes.len() as u64;
            }
            let next = codec::encode(&entries);
            if next.len() == table.len() {
                table = next;
                break;
            }
            table = next;
        }

        let total_len: usize = MAGIC.len()
            + 2
            + 4
            + header.len()
            + 4
            + table.len()
            + sections.iter().map(|(_, b)| b.len()).sum::<usize>();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(header.len() as u32).to_le_bytes());
        out.extend_from_slice(&header);
        out.extend_from_slice(&(table.len() as u32).to_le_bytes());
        out.extend_from_slice(&table);
        for (_, bytes) in &sections {
            out.extend_from_slice(bytes);
        }
        out
    }
}

// -------------------------------------------------------------------------------------------
// Reading
// -------------------------------------------------------------------------------------------

/// The shared, immutable object backing retained inside `Arc<Object>` for lazy interns, body,
/// origin, and source decoding.
///
/// Unlike [`RawObject`], `Object` never holds the one-shot `item_meta` or `summaries` buffers, so
/// sharing an `Arc<Object>` across items can never retain hollowed buffers.
pub struct Object {
    pub header: Header,
    interns_section: RwLock<Vec<u8>>,
    interns_cache: OnceLock<Result<Interns, ObjectError>>,
    workspace_source_cache: OnceLock<(String, bool)>,
    /// The S3 blob table.
    pub blobs: Vec<BlobEntry>,
    /// The section table, for size reports.
    pub sections: Vec<SectionEntry>,
    bodies: RwLock<Vec<u8>>,
    origins: RwLock<Vec<u8>>,
    sources: RwLock<Vec<u8>>,
}

impl Clone for Object {
    fn clone(&self) -> Self {
        let interns_cache = match self.interns_cache.get() {
            Some(decoded) => OnceLock::from(decoded.clone()),
            None => OnceLock::new(),
        };
        Self {
            header: self.header.clone(),
            interns_section: RwLock::new(
                self.interns_section
                    .read()
                    .expect("interns_section RwLock poisoned")
                    .clone(),
            ),
            interns_cache,
            workspace_source_cache: OnceLock::new(),
            blobs: self.blobs.clone(),
            sections: self.sections.clone(),
            bodies: RwLock::new(self.bodies.read().expect("bodies RwLock poisoned").clone()),
            origins: RwLock::new(
                self.origins
                    .read()
                    .expect("origins RwLock poisoned")
                    .clone(),
            ),
            sources: RwLock::new(
                self.sources
                    .read()
                    .expect("sources RwLock poisoned")
                    .clone(),
            ),
        }
    }
}

impl fmt::Debug for Object {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Object")
            .field("header", &self.header)
            .field("interns_decoded", &self.interns_cache.get().is_some())
            .field(
                "interns_section_len",
                &self
                    .interns_section
                    .read()
                    .expect("interns_section RwLock poisoned")
                    .len(),
            )
            .field("blobs", &self.blobs)
            .field("sections", &self.sections)
            .field(
                "bodies_len",
                &self.bodies.read().expect("bodies RwLock poisoned").len(),
            )
            .field(
                "origins_len",
                &self.origins.read().expect("origins RwLock poisoned").len(),
            )
            .field(
                "sources_len",
                &self.sources.read().expect("sources RwLock poisoned").len(),
            )
            .finish()
    }
}

/// The one-shot eagerly read tables separated from [`RawObject`] by [`RawObject::into_parts`].
#[derive(Clone, Debug)]
pub struct ObjectTables {
    pub summaries: Vec<ItemSummary>,
    /// The producer's S4 payload.
    pub item_meta: Vec<u8>,
}

/// A freshly read object file: the immutable [`Object`] backing paired with its one-shot
/// `summaries` and `item_meta` buffers.
///
/// Call [`RawObject::into_parts`] to move the one-shot buffers out by value before wrapping the
/// [`Object`] in `Arc<Object>`.
#[derive(Clone, Debug)]
pub struct RawObject {
    pub object: Object,
    pub summaries: Vec<ItemSummary>,
    /// The producer's S4 payload.
    pub item_meta: Vec<u8>,
}

impl RawObject {
    /// Splits this raw object into its shared [`Object`] backing and one-shot [`ObjectTables`],
    /// moving out `summaries` and `item_meta` without hollowing the `Object`.
    pub fn into_parts(self) -> (Object, ObjectTables) {
        (
            self.object,
            ObjectTables {
                summaries: self.summaries,
                item_meta: self.item_meta,
            },
        )
    }
}

impl Deref for RawObject {
    type Target = Object;

    fn deref(&self) -> &Self::Target {
        &self.object
    }
}

/// Whether `bytes` start with the object magic (`MAGIC`). Cheap; does not validate anything else.
pub fn is_object(bytes: &[u8]) -> bool {
    bytes.len() >= MAGIC.len() + 2 && bytes.starts_with(&MAGIC)
}

/// Reads an object. `Ok(None)` for bytes that do not start with `MAGIC`: something another
/// producer wrote (e.g. rustc metadata), or a finished JavaScript program. An object in another
/// format is an error.
pub fn read(bytes: &[u8]) -> Result<Option<RawObject>, ObjectError> {
    if !is_object(bytes) {
        return Ok(None);
    }
    let mut cursor = Cursor { bytes, at: 0 };
    if cursor.take(MAGIC.len())? != MAGIC {
        return Err(ObjectError::Corrupt(
            "object does not start with the magic".to_owned(),
        ));
    }
    let format = cursor.u16()?;
    if format != FORMAT_VERSION {
        return Err(ObjectError::Format { found: format });
    }
    let header_len = cursor.u32()? as usize;
    let header: Header = codec::decode(cursor.take(header_len)?, "object header")?;
    if header.jir_schema != JIR_SCHEMA {
        return Err(ObjectError::Schema {
            found: header.jir_schema,
        });
    }
    let table_len = cursor.u32()? as usize;
    let sections: Vec<SectionEntry> = codec::decode(cursor.take(table_len)?, "section table")?;

    let mut found: BTreeMap<u16, &[u8]> = BTreeMap::new();
    for entry in &sections {
        let start = entry.offset as usize;
        let end = start
            .checked_add(entry.len as usize)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| {
                ObjectError::Corrupt(format!("section {} lies outside the object", entry.id))
            })?;
        let payload = &bytes[start..end];
        if Hash128::of(payload) != entry.checksum {
            let name = SectionId::from_id(entry.id).map_or("unknown section", SectionId::name);
            return Err(ObjectError::Corrupt(format!(
                "{name} (id {}) fails its checksum",
                entry.id
            )));
        }
        found.insert(entry.id, payload);
    }
    let section = |id: SectionId| -> Result<&[u8], ObjectError> {
        found
            .get(&(id as u16))
            .copied()
            .ok_or_else(|| ObjectError::Corrupt(format!("{} is missing", id.name())))
    };

    let interns_section = section(SectionId::Interns)?.to_vec();

    let summaries: Vec<ItemSummary> =
        codec::decode(section(SectionId::Summaries)?, "summary index")?;

    let s3 = section(SectionId::Bodies)?;
    let mut s3_cursor = Cursor { bytes: s3, at: 0 };
    let blob_table_len = s3_cursor.u32()? as usize;
    let blobs: Vec<BlobEntry> = codec::decode(s3_cursor.take(blob_table_len)?, "blob table")?;

    Ok(Some(RawObject {
        object: Object {
            header,
            interns_section: RwLock::new(interns_section),
            interns_cache: OnceLock::new(),
            workspace_source_cache: OnceLock::new(),
            blobs,
            sections,
            bodies: RwLock::new(s3.to_vec()),
            origins: RwLock::new(section(SectionId::Origins)?.to_vec()),
            sources: RwLock::new(section(SectionId::Sources)?.to_vec()),
        },
        summaries,
        item_meta: section(SectionId::ItemMeta)?.to_vec(),
    }))
}

fn release_section_buf(lock: &RwLock<Vec<u8>>) {
    let taken = {
        let mut guard = lock.write().expect("Object section RwLock poisoned");
        std::mem::take(&mut *guard)
    };
    drop(taken);
}

fn source_matches_workspace(workspace_root: &str, file: &str) -> bool {
    if crate::opts::is_source_within(Path::new(workspace_root), Path::new(file)) {
        return true;
    }
    if workspace_root.contains('\\') || file.contains('\\') {
        let norm_root = workspace_root.replace('\\', "/");
        let norm_file = file.replace('\\', "/");
        return crate::opts::is_source_within(Path::new(&norm_root), Path::new(&norm_file));
    }
    false
}

impl Object {
    /// Lazily decompresses and decodes section S1 (`Interns`) on first access.
    pub fn interns(&self) -> Result<&Interns, ObjectError> {
        self.interns_cache
            .get_or_init(|| {
                let interns_plain = {
                    let section = self
                        .interns_section
                        .read()
                        .expect("interns_section RwLock poisoned");
                    let packed: Packed = codec::decode(&section, "interns section")?;
                    self.header
                        .codec
                        .decompress(&packed.data, packed.ulen as usize)?
                };
                Ok(codec::decode(&interns_plain, "interns")?)
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Releases decoded section byte buffers to reclaim RSS once their contents are no longer
    /// needed.
    ///
    /// Only releases `interns_section` once `interns_cache` is populated so subsequent
    /// [`Self::interns`] calls can never fail. When `keep_bodies` is `true`, retains compressed
    /// `S3` body bytes so rare retries can re-decode evicted `Body::Function`s; `keep_origins`
    /// similarly retains `S5` compressed origins.
    pub fn release_decoded_sections(&self, keep_bodies: bool, keep_origins: bool) {
        if self.interns_cache.get().is_some() {
            release_section_buf(&self.interns_section);
        }
        release_section_buf(&self.sources);
        if !keep_bodies {
            release_section_buf(&self.bodies);
        }
        if !keep_origins {
            release_section_buf(&self.origins);
        }
    }

    /// Returns whether any `SourceFact` in this object may lie inside `workspace_root`, without
    /// decompressing section S5 (`OriginTable`) or S6 (`sources`).
    ///
    /// Fails closed (`true`) if section S1 fails to decode or names an unresolved file string, and
    /// returns `false` when the object has no source facts or every source file lies outside
    /// `workspace_root`.
    pub fn may_have_workspace_sources(&self, workspace_root: &str) -> bool {
        let (cached_root, cached_result) = self.workspace_source_cache.get_or_init(|| {
            (
                workspace_root.to_owned(),
                self.compute_may_have_workspace_sources(workspace_root),
            )
        });
        if cached_root == workspace_root {
            *cached_result
        } else {
            self.compute_may_have_workspace_sources(workspace_root)
        }
    }

    fn compute_may_have_workspace_sources(&self, workspace_root: &str) -> bool {
        let Ok(interns) = self.interns() else {
            return true;
        };
        if interns.source_facts.is_empty() {
            return false;
        }
        let mut last_file: Option<StrId> = None;
        let mut seen: BTreeSet<StrId> = BTreeSet::new();
        for fact in interns.source_facts.iter() {
            if last_file == Some(fact.file) {
                continue;
            }
            last_file = Some(fact.file);
            if !seen.insert(fact.file) {
                continue;
            }
            let Some(file) = interns.str(fact.file) else {
                return true;
            };
            if source_matches_workspace(workspace_root, file) {
                return true;
            }
        }
        false
    }

    /// Source text captured when this object was compiled, decoded only for map emission.
    pub fn sources(&self) -> Result<BTreeMap<String, String>, ObjectError> {
        let bytes = {
            let section = self.sources.read().expect("sources RwLock poisoned");
            let packed: Packed = codec::decode(&section, "source text section")?;
            self.header
                .codec
                .decompress(&packed.data, packed.ulen as usize)?
        };
        Ok(codec::decode(&bytes, "source texts")?)
    }

    /// Inflates and decodes the item's body. Verified against the interns by the caller (or use
    /// [`Object::decode_verified`]).
    pub fn body(&self, item: &ItemSummary) -> Result<Option<Body>, ObjectError> {
        let SummaryPayload::Available {
            body: blob,
            body_hash: expected,
            ..
        } = &item.payload
        else {
            return Ok(None);
        };
        let bytes = {
            let section = self.bodies.read().expect("bodies RwLock poisoned");
            self.inflate(&section, blob)
        }
        .map_err(|err| ObjectError::Item {
            name: item.key.link_name.clone(),
            message: format!("body blob: {err}"),
        })?;
        let actual = Hash128::of(&bytes);
        if actual != *expected {
            return Err(ObjectError::Item {
                name: item.key.link_name.clone(),
                message: format!("body blob hashes to {actual}, summary says {expected}"),
            });
        }
        codec::decode_body(&bytes)
            .map(Some)
            .map_err(|err| ObjectError::Item {
                name: item.key.link_name.clone(),
                message: err.0,
            })
    }

    /// Inflates and decodes the item's origin table.
    pub fn origins(&self, item: &ItemSummary) -> Result<Option<OriginTable>, ObjectError> {
        let Some(blob) = item.origin_blob() else {
            return Ok(None);
        };
        let bytes = {
            let section = self.origins.read().expect("origins RwLock poisoned");
            self.inflate(&section, &blob)
        }
        .map_err(|err| ObjectError::Item {
            name: item.key.link_name.clone(),
            message: format!("origin blob: {err}"),
        })?;
        codec::decode_origins(&bytes)
            .map(Some)
            .map_err(|err| ObjectError::Item {
                name: item.key.link_name.clone(),
                message: err.0,
            })
    }

    /// Decodes and verifies the item's body against the interns without decompressing or decoding
    /// section S5 (`OriginTable`).
    pub fn decode_verified_body_only(
        &self,
        item: &ItemSummary,
    ) -> Result<Option<Body>, ObjectError> {
        let Some(body) = self.body(item)? else {
            return Ok(None);
        };
        let interns = self.interns()?;
        body.verify(&interns.types, interns)
            .map_err(|err| ObjectError::Item {
                name: item.key.link_name.clone(),
                message: format!("body does not verify: {err}"),
            })?;
        Ok(Some(body))
    }

    /// Decodes the item's body and origins and verifies both against the interns: the one entry
    /// point the link step uses, so that no decoded body escapes unverified.
    pub fn decode_verified(
        &self,
        item: &ItemSummary,
    ) -> Result<Option<(Body, OriginTable)>, ObjectError> {
        let Some(body) = self.decode_verified_body_only(item)? else {
            return Ok(None);
        };
        let origins = self.origins(item)?.ok_or_else(|| ObjectError::Item {
            name: item.key.link_name.clone(),
            message: "has a body but no origin table".to_owned(),
        })?;
        body.verify_origins(&origins)
            .map_err(|err| ObjectError::Item {
                name: item.key.link_name.clone(),
                message: format!("origin table does not verify: {err}"),
            })?;
        Ok(Some((body, origins)))
    }

    fn inflate(&self, section: &[u8], blob: &BlobRef) -> Result<Vec<u8>, CodecError> {
        let start = blob.offset as usize;
        let end = start
            .checked_add(blob.clen as usize)
            .filter(|end| *end <= section.len())
            .ok_or_else(|| CodecError("blob reference lies outside its section".to_owned()))?;
        self.header
            .codec
            .decompress(&section[start..end], blob.ulen as usize)
    }

    /// The byte length of a section, `0` if absent.
    pub fn section_len(&self, id: SectionId) -> u64 {
        self.sections
            .iter()
            .find(|entry| entry.id == id as u16)
            .map_or(0, |entry| entry.len)
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], ObjectError> {
        let end = self
            .at
            .checked_add(len)
            .filter(|end| *end <= self.bytes.len())
            .ok_or_else(|| ObjectError::Corrupt("member is truncated".to_owned()))?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn u16(&mut self) -> Result<u16, ObjectError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Result<u32, ObjectError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

/// A header for tests and tools that have no rustc session.
pub fn test_header(crate_name: &str) -> Header {
    Header {
        jir_schema: JIR_SCHEMA,
        rustc_version_hash: 0,
        data_layout: String::new(),
        emit_args: String::new(),
        crate_name: crate_name.to_owned(),
        codec: Codec::Deflate,
        hash: HashAlgorithm::SipHash13x128,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::{Origin, OriginId, OriginKind};
    use crate::jir::semantic::*;
    use crate::jir::types::*;

    const UNIT: TypeId = TypeId(1);
    const I32: TypeId = TypeId(3);
    const REF_I32: TypeId = TypeId(6);

    fn scalar(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
        let int = match kind {
            TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
            _ => None,
        };
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::sized(
                size,
                std::num::NonZeroU64::new(size.max(1)).expect("non-zero align"),
            ),
            js: JsFacts {
                int,
                is_indirect: size == 0,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn interns() -> Interns {
        let mut interns = Interns::new();
        interns.intern_type(scalar(1, TypeKind::Tuple(Vec::new()), 0));
        interns.intern_type(scalar(
            3,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
        ));
        let mut reference = scalar(6, TypeKind::Opaque, 4);
        reference.kind = TypeKind::Reference {
            pointee: I32,
            mutable: false,
        };
        interns.intern_type(reference);
        interns
    }

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: n,
            },
            instantiation: n as u128,
        }
    }

    fn place(local: u32, ty: TypeId) -> Place {
        Place {
            local: LocalId(local),
            projection: Vec::new(),
            ty,
        }
    }

    /// `fn f(x: i32) -> i32 { x + 1 }`, with `n` as the item identity.
    fn scalar_body(n: u64, take_ref: bool) -> Body {
        let mut locals = vec![
            Local {
                role: LocalRole::Return,
                ty: I32,
            },
            Local {
                role: LocalRole::Argument,
                ty: I32,
            },
        ];
        let mut statements = vec![Statement {
            kind: StatementKind::Assign {
                destination: place(0, I32),
                value: Rvalue::Binary {
                    op: BinaryOp::Add,
                    left: Operand {
                        ty: I32,
                        kind: OperandKind::Copy(place(1, I32)),
                    },
                    right: Operand {
                        ty: I32,
                        kind: OperandKind::Constant(Constant::Scalar { bits: 1, bytes: 4 }),
                    },
                },
            },
        }];
        if take_ref {
            locals.push(Local {
                role: LocalRole::Temporary,
                ty: REF_I32,
            });
            statements.push(Statement {
                kind: StatementKind::Assign {
                    destination: place(2, REF_I32),
                    value: Rvalue::Reference {
                        kind: BorrowKind::Shared,
                        place: place(1, I32),
                    },
                },
            });
        }
        Body::Function(FnBody {
            item: item(n),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![I32],
                result: I32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    ..AbiSignature::default()
                },
            },
            locals: crate::index_vec::IndexVec::from(locals),
            blocks: crate::index_vec::IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements,
                terminator: Terminator::Return,
            }]),
        })
    }

    fn origins_for(body: &Body, interns: &mut Interns) -> OriginTable {
        use crate::index_vec::IndexVec;
        let path = interns.intern_str("crate::f");
        let origin = Origin {
            kind: OriginKind::Statement,
            source: None,
            local_name: None,
            inline_stack: Vec::new(),
        };
        OriginTable {
            origins: IndexVec::from(vec![origin]),
            statements: vec![OriginId(0); body.statement_count()],
            terminators: IndexVec::from_elem(OriginId(0), body.function_blocks().len()),
            locals: IndexVec::from_elem(OriginId(0), body.function_locals().len()),
            item_path: path,
            root: None,
        }
    }

    fn input<'a>(
        name: &str,
        deps: &[&str],
        body: Option<(&'a Body, &'a OriginTable)>,
    ) -> ItemInput<'a> {
        ItemInput {
            key: SemanticKey {
                link_name: JsName::new(name.to_owned()),
                item: body.map(|(body, _)| body.item()),
            },
            body: match body {
                Some((body, origins)) => ItemInputBody::Available { body, origins },
                None => ItemInputBody::Unavailable(crate::jir::Decline::Encode(
                    crate::jir::decline::EncodeDecline::Synthesized,
                )),
            },
            deps: deps
                .iter()
                .map(|dep| JsName::new((*dep).to_owned()))
                .collect(),
            kind: ItemKind::Fn,
            linkage: Linkage::internal(),
            dts: false,
        }
    }

    #[test]
    fn source_texts_survive_empty_objects() {
        let sources = BTreeMap::from([(
            "src/lib.rs".to_owned(),
            "pub fn generic<T>(x: T) -> T { x }\n".to_owned(),
        )]);
        let build = || Writer::new(test_header("generic"), Interns::new()).finish(b"", &sources);
        let bytes = build();
        let object = read(&bytes).unwrap().unwrap();
        assert!(object.summaries.is_empty());
        assert_eq!(object.sources().unwrap(), sources);
        assert_eq!(bytes, build());
        let section = object
            .sections
            .iter()
            .find(|section| section.id == SectionId::Sources as u16)
            .unwrap();
        let mut corrupt = bytes;
        corrupt[section.offset as usize] ^= 1;
        assert!(read(&corrupt)
            .unwrap_err()
            .to_string()
            .contains("S6 sources"));
    }

    fn sample() -> (Vec<u8>, Vec<Body>) {
        let mut interns = interns();
        let a = scalar_body(1, false);
        let b = scalar_body(2, true);
        // Same body as `a` under another name: one blob, two items.
        let c = scalar_body(1, false);
        let origins_a = origins_for(&a, &mut interns);
        let origins_b = origins_for(&b, &mut interns);
        let origins_c = origins_for(&c, &mut interns);
        let mut writer = Writer::new(test_header("crate"), interns);
        writer.push_item(input("a", &["x"], Some((&a, &origins_a))));
        writer.push_item(input("b", &["a", "x"], Some((&b, &origins_b))));
        writer.push_item(input("c", &["b"], Some((&c, &origins_c))));
        writer.push_item(input("d", &[], None));
        (writer.finish(b"S4", &BTreeMap::new()), vec![a, b, c])
    }

    #[test]
    fn round_trips_bodies_and_payloads() {
        let (bytes, bodies) = sample();
        assert!(is_object(&bytes));
        assert!(bytes.starts_with(&MAGIC));
        let object = read(&bytes).unwrap().unwrap();
        assert_eq!(object.header, test_header("crate"));
        assert_eq!(object.item_meta, b"S4");
        assert_eq!(object.summaries.len(), 4);
        assert_eq!(object.blobs.len(), 2, "identical bodies share one blob");

        let names: Vec<&str> = object
            .summaries
            .iter()
            .map(|summary| summary.key.link_name.as_str())
            .collect();
        assert_eq!(names, ["a", "b", "c", "d"]);
        assert_eq!(object.summaries[1].deps, ["a", "x"]);
        assert_eq!(
            object.summaries[0].body_hash(),
            object.summaries[2].body_hash()
        );
        assert_ne!(
            object.summaries[0].body_hash(),
            object.summaries[1].body_hash()
        );
        assert!(object.summaries[3].body_blob().is_none());
        assert!(object.summaries[3].physical().is_none());
        assert!(object.summaries[3].thin().is_none());
        assert!(!object.summaries[3].is_available());
        assert!(object.summaries[0].thin().is_some());
        assert_eq!(object.summaries[0].class(), ItemClass::SCALAR_LEAF);
        assert_eq!(object.summaries[1].class(), ItemClass::REFS);
        assert_eq!(
            object.summaries[0].abi(),
            Some(AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                ..AbiSignature::default()
            })
        );

        let (shared_object, tables) = object.into_parts();
        assert_eq!(tables.item_meta, b"S4");
        let decoded_interns = shared_object.interns().unwrap();
        for (summary, expected) in tables.summaries.iter().zip(&bodies) {
            let (body, origins) = shared_object.decode_verified(summary).unwrap().unwrap();
            assert_eq!(&body, expected);
            assert_eq!(origins.locals.len(), body.function_locals().len());
            let physical = summary.physical().expect("a function summary");
            let validated = physical
                .validate(
                    &body,
                    &decoded_interns.types,
                    summary::semantic_hash(&body, decoded_interns),
                )
                .expect("physical summary validates");
            assert_eq!(validated.summary(), physical);
        }
        assert!(shared_object
            .decode_verified(&tables.summaries[3])
            .unwrap()
            .is_none());
    }

    #[test]
    fn read_defers_s1_interns_decoding_until_first_access() {
        let (bytes, bodies) = sample();
        let raw = read(&bytes).unwrap().unwrap();
        assert!(
            raw.object.interns_cache.get().is_none(),
            "object::read must not eagerly decode S1 interns"
        );

        // Cloning an unread object keeps its cache uninitialized.
        let cloned_unread = raw.object.clone();
        assert!(cloned_unread.interns_cache.get().is_none());

        // Decoding an unavailable item does not force S1 decoding either.
        assert!(raw
            .object
            .decode_verified_body_only(&raw.summaries[3])
            .unwrap()
            .is_none());
        assert!(raw.object.interns_cache.get().is_none());

        // `decode_verified_body_only` decodes and verifies the body (loading S1) without S5.
        let body = raw
            .object
            .decode_verified_body_only(&raw.summaries[0])
            .unwrap()
            .unwrap();
        assert_eq!(body, bodies[0]);
        assert!(raw.object.interns_cache.get().is_some());

        // Explicit `interns()` on the unread clone loads S1 on demand.
        assert!(cloned_unread.interns_cache.get().is_none());
        let interns = cloned_unread.interns().unwrap();
        assert!(cloned_unread.interns_cache.get().is_some());
        assert!(interns.types.get(I32).is_some());

        // Cloning an already-decoded object preserves the cached interns.
        let cloned_read = cloned_unread.clone();
        assert!(cloned_read.interns_cache.get().is_some());
    }

    #[test]
    fn objects_round_trip_with_all_codecs() {
        for codec in [Codec::Deflate, Codec::None, Codec::Lz4] {
            let mut interns = interns();
            let body = scalar_body(1, false);
            let origins = origins_for(&body, &mut interns);
            let mut header = test_header("codec_test");
            header.codec = codec;
            let mut writer = Writer::new(header.clone(), interns);
            writer.push_item(input("a", &[], Some((&body, &origins))));
            let sources = BTreeMap::from([("src/lib.rs".to_owned(), "fn a() {}\n".to_owned())]);
            let bytes = writer.finish(b"S4", &sources);
            let raw = read(&bytes).unwrap().unwrap();
            assert_eq!(raw.header.codec, codec);
            assert!(raw.object.interns_cache.get().is_none());
            let (decoded_body, decoded_origins) =
                raw.decode_verified(&raw.summaries[0]).unwrap().unwrap();
            assert_eq!(decoded_body, body);
            assert_eq!(decoded_origins, origins);
            assert_eq!(raw.sources().unwrap(), sources);
        }
    }

    #[test]
    fn a_corrupted_section_fails_its_checksum() {
        let (mut bytes, _) = sample();
        let object = read(&bytes).unwrap().unwrap();
        let s3 = object
            .sections
            .iter()
            .find(|entry| entry.id == SectionId::Bodies as u16)
            .unwrap();
        let at = s3.offset as usize + s3.len as usize - 1;
        bytes[at] ^= 0x55;
        let err = read(&bytes).unwrap_err();
        assert!(
            matches!(&err, ObjectError::Corrupt(message) if message.contains("S3 bodies")),
            "{err}"
        );
    }

    #[test]
    fn a_body_whose_hash_disagrees_with_its_summary_is_rejected() {
        let (bytes, _) = sample();
        let mut object = read(&bytes).unwrap().unwrap();
        if let SummaryPayload::Available { body_hash, .. } = &mut object.summaries[0].payload {
            *body_hash = Hash128::of(b"nope");
        }
        let err = object.decode_verified(&object.summaries[0]).unwrap_err();
        assert!(
            matches!(&err, ObjectError::Item { name, message } if name == "a" && message.contains("hashes to")),
            "{err}"
        );
    }

    #[test]
    fn another_format_is_a_rebuild_diagnostic() {
        let (mut bytes, _) = sample();
        let at = MAGIC.len();
        bytes[at..at + 2].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
        let err = read(&bytes).unwrap_err();
        assert_eq!(
            err,
            ObjectError::Format {
                found: FORMAT_VERSION + 1
            }
        );
        let message = err.to_string();
        assert!(
            message.contains(&format!("format {}", FORMAT_VERSION + 1)),
            "{message}"
        );
        assert!(
            message.contains(&format!("reads format {FORMAT_VERSION}")),
            "{message}"
        );
        assert!(message.contains("build_sysroot.sh --clean"), "{message}");
    }

    #[test]
    fn non_magic_bytes_are_not_an_object() {
        assert!(read(b"function f() {}\n").unwrap().is_none());
        assert!(read(b"").unwrap().is_none());
    }

    #[test]
    fn a_truncated_object_is_corrupt() {
        let (bytes, _) = sample();
        let cut = bytes[..bytes.len() - 40].to_vec();
        assert!(matches!(read(&cut), Err(ObjectError::Corrupt(_))));
    }

    #[test]
    fn classifier_flags() {
        let interns = interns();
        let plain = scalar_body(1, false);
        let with_ref = scalar_body(2, true);
        assert_eq!(
            ItemClass::of(&plain, &interns.types),
            ItemClass::SCALAR_LEAF
        );
        assert_eq!(ItemClass::of(&with_ref, &interns.types), ItemClass::REFS);
        assert_eq!(ItemClass::SCALAR_LEAF.to_string(), "scalar-leaf");
        assert_eq!(
            ItemClass::REFS.union(ItemClass::DROPS).to_string(),
            "refs+drops"
        );
        assert_eq!(ItemClass::empty().to_string(), "-");

        let mut with_call = plain.clone();
        with_call.function_blocks_mut().unwrap()[BlockId(0)].terminator = Terminator::Call(Call {
            callee: Callee::Runtime {
                member: crate::jir::StrId(0),
                sysroot: true,
            },
            semantic: CallSemantic::Ordinary,
            arguments: Vec::new(),
            destination: place(0, I32),
            target: None,
            unwind: Unwind::Cleanup(BlockId(0)),
            track_caller: crate::jir::CallerLocation::None,
        });
        assert_eq!(
            ItemClass::of(&with_call, &interns.types),
            ItemClass::HOST.union(ItemClass::UNWIND)
        );

        let static_body = Body::Static(StaticBody {
            item: plain.item(),
            ty: UNIT,
            init: ConstTree::Unit,
            mutable: false,
        });
        assert_eq!(
            ItemClass::of(&static_body, &interns.types),
            ItemClass::STATIC
        );
    }

    #[test]
    fn chunk_target_round_trips_and_clears_on_demote() {
        let mut linkage = Linkage::exported(JsName::new("mount_counter".to_owned()))
            .with_chunk("counter".to_owned(), crate::artifact::EntryRole::Island);
        assert_eq!(
            linkage.chunk(),
            Some(&ChunkTarget {
                name: "counter".to_owned(),
                role: crate::artifact::EntryRole::Island,
            })
        );

        let mut writer = Writer::new(test_header("crate"), Interns::new());
        let mut entry = input("mount_counter", &[], None);
        entry.linkage = linkage.clone();
        writer.push_item(entry);
        let bytes = writer.finish(b"", &BTreeMap::new());
        let object = read(&bytes).unwrap().unwrap();
        assert_eq!(object.summaries[0].linkage, linkage);

        linkage.demote();
        assert_eq!(linkage.fixed_name_str(), Some("mount_counter"));
        assert!(!linkage.is_root());
        assert!(!linkage.is_exported());
        assert_eq!(linkage.chunk(), None);
        assert_eq!(
            linkage,
            Linkage::Fixed {
                name: JsName::new("mount_counter".to_owned())
            }
        );
    }

    #[test]
    fn object_release_decoded_sections_reclaims_memory_and_keeps_requested_sections() {
        let (bytes, bodies) = sample();
        let raw = read(&bytes).unwrap().unwrap();
        let (obj, tables) = raw.into_parts();

        // Calling before `interns()` is cached preserves `interns_section` so `interns()` still works.
        obj.release_decoded_sections(true, true);
        assert!(
            !obj.interns_section.read().unwrap().is_empty(),
            "uncached interns_section must not be dropped"
        );
        assert!(obj.sources.read().unwrap().is_empty());
        assert_eq!(obj.sources.read().unwrap().capacity(), 0);
        assert!(obj.sources().is_err());

        // Populate `interns_cache`, then release while keeping bodies & origins.
        assert!(obj.interns().unwrap().types.get(I32).is_some());
        obj.release_decoded_sections(true, true);
        assert!(obj.interns_section.read().unwrap().is_empty());
        assert_eq!(obj.interns_section.read().unwrap().capacity(), 0);
        assert!(!obj.bodies.read().unwrap().is_empty());
        assert!(!obj.origins.read().unwrap().is_empty());

        // Cached interns, bodies, and origins all remain readable.
        assert!(obj.interns().unwrap().types.get(I32).is_some());
        let (decoded_body, decoded_origins) =
            obj.decode_verified(&tables.summaries[0]).unwrap().unwrap();
        assert_eq!(decoded_body, bodies[0]);
        assert_eq!(
            decoded_origins.locals.len(),
            decoded_body.function_locals().len()
        );

        // Releasing all 4 sections frees bodies & origins heap buffers and fails closed on decode.
        obj.release_decoded_sections(false, false);
        assert!(obj.bodies.read().unwrap().is_empty());
        assert_eq!(obj.bodies.read().unwrap().capacity(), 0);
        assert!(obj.origins.read().unwrap().is_empty());
        assert_eq!(obj.origins.read().unwrap().capacity(), 0);
        assert!(obj.interns().unwrap().types.get(I32).is_some());
        assert!(obj.body(&tables.summaries[0]).is_err());
        assert!(obj.origins(&tables.summaries[0]).is_err());
    }

    #[test]
    fn may_have_workspace_sources_filters_external_objects_and_fails_closed() {
        use crate::jir::origin::SourceFact;

        let make_object = |files: &[&str]| -> Object {
            let mut interns = interns();
            for (line, file) in files.iter().enumerate() {
                let file_id = interns.intern_str(file);
                interns.intern_source_fact(SourceFact {
                    file: file_id,
                    line: (line + 1) as u32,
                    col: 0,
                });
            }
            let bytes = Writer::new(test_header("crate"), interns).finish(b"", &BTreeMap::new());
            read(&bytes).unwrap().unwrap().into_parts().0
        };

        // Zero source facts -> false without needing S5 origins.
        let empty = make_object(&[]);
        empty.release_decoded_sections(false, false);
        assert!(!empty.may_have_workspace_sources("/ws/app"));
        assert!(!empty.may_have_workspace_sources("."));

        // External dependencies (sysroot, registry, sibling dir, parent traversal) -> false.
        let external = make_object(&[
            "/rustc/abc123/library/core/src/option.rs",
            "/Users/dev/.cargo/registry/src/index.crates.io-1/dep-1.0.0/src/lib.rs",
            "mires-std/src/lib.rs",
            "/ws/app-other/src/lib.rs",
            "/ws/app/../other/src/lib.rs",
        ]);
        assert!(!external.may_have_workspace_sources("/ws/app"));
        // Cached hit returns identical result; a different root recomputes accurately.
        assert!(!external.may_have_workspace_sources("/ws/app"));
        assert!(external.may_have_workspace_sources("/Users/dev/.cargo/registry"));

        // Mixed external + workspace files -> true for workspace root, false for unrelated root.
        let mixed = make_object(&[
            "/rustc/abc123/library/core/src/option.rs",
            "/ws/app/sub/../src/main.rs",
        ]);
        assert!(mixed.may_have_workspace_sources("/ws/app"));
        assert!(mixed.may_have_workspace_sources("/ws/app/"));
        assert!(!mixed.may_have_workspace_sources("/ws/other"));

        // Relative root `.` matches clean relative paths and rejects parent/absolute paths.
        let rel_ws = make_object(&["src/lib.rs"]);
        assert!(rel_ws.may_have_workspace_sources("."));
        let rel_outside = make_object(&["../dep/src/lib.rs", "/abs/dep/src/lib.rs"]);
        assert!(!rel_outside.may_have_workspace_sources("."));

        // Windows backslash normalization works across all host OSes.
        let win_ws = make_object(&["C:\\ws\\app\\src\\lib.rs"]);
        assert!(win_ws.may_have_workspace_sources("C:\\ws\\app"));
        assert!(win_ws.may_have_workspace_sources("C:/ws/app"));
        assert!(!win_ws.may_have_workspace_sources("C:\\ws\\app-other"));
        let win_escape = make_object(&["C:\\ws\\app\\..\\other\\src\\lib.rs"]);
        assert!(!win_escape.may_have_workspace_sources("C:\\ws\\app"));

        // Fail closed on unresolved `StrId` in a `SourceFact`.
        let mut bad_interns = interns();
        bad_interns.intern_source_fact(SourceFact {
            file: StrId(999),
            line: 1,
            col: 0,
        });
        let bad_bytes = Writer::new(test_header("bad"), bad_interns).finish(b"", &BTreeMap::new());
        let bad_obj = read(&bad_bytes).unwrap().unwrap().into_parts().0;
        assert!(bad_obj.may_have_workspace_sources("/ws/app"));

        // Fail closed when S1 interns fails to decode.
        let corrupt_obj = make_object(&["/rustc/abc/library/core/src/lib.rs"]);
        *corrupt_obj.interns_section.write().unwrap() = vec![0xff, 0xff];
        assert!(corrupt_obj.may_have_workspace_sources("/ws/app"));
    }
}
