//! The unit of linking: one named, self contained piece of JavaScript.
//!
//! Codegen no longer produces one string per codegen unit. It produces a [`JsItem`] per mono item,
//! carrying enough structure for the whole-program pass in `link.rs` to work out what is reachable
//! and what may therefore be dropped:
//!
//! * `refs` contains the item's outgoing identifier references (collected from JIR
//!   [`Body::link_dependencies`] for JIR items, or recorded explicitly for synthesized allocator
//!   shims and extern imports). The linker follows names present in its item table and handles
//!   compiler stubs separately; ordinary JavaScript builtins do not create item edges.
//! * `zombies` are the things the backend could not lower. Recording rather than reporting them is
//!   the whole point: a zombie in an item nothing reaches costs nothing, and only a zombie the
//!   program can actually reach is an error. See [`Zombie`].
//! * `linkage` says what the item's name and visibility are: whether the name is fixed, whether the
//!   item is a root, and whether the module exports it. See [`Linkage`].
//!
//! # Object file format
//!
//! A codegen unit's object file uses [`crate::object`] (pure binary format [`FORMAT_VERSION`]):
//! crate-scope interns (S1), the eagerly read summary index (S2), content-addressed JIR bodies
//! (S3), per-item metadata (S4: zombies, debug path, TypeScript signature, allocator provider,
//! synthesized item descriptors), origin tables (S5), and captured source texts (S6). Spans do not
//! survive serialization (they are meaningless in another compilation session), so every zombie
//! carries a location string rendered when it was recorded.
//!
//! The format is versioned because postcard is not self describing: a table written in an older
//! shape does not fail to parse, it parses into something else, and the program that comes out is
//! wrong rather than rejected. The version turns that into a diagnostic naming the rebuild that
//! fixes it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::jir::codec::Codec;
use crate::jir::hash::HashAlgorithm;
use serde::{Deserialize, Serialize};

pub use crate::ident::JsName;
pub use crate::jir::hash::Hash128;
pub use crate::jir::interns::Interns;
pub use crate::jir::origin::OriginTable;
pub use crate::jir::semantic::{
    Body, BodySemantic, FnBody, ItemId, Signature, StandardOperation, StaticBody, VtableBody,
};
pub use crate::jir::summary::{ItemSummary, SemanticKey, SummaryPayload};
use crate::jir::types::TypeId;
pub use crate::jir::Decline;
pub use crate::object::{
    ChunkTarget, Header, ItemInput, ItemInputBody, ItemKind, ItemMap, Linkage, MapSegment, Object,
    ObjectError, ObjectTables, RawObject, Writer, FORMAT_VERSION,
};

/// The allocator implementation selected for a final linked artifact.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum AllocatorProvider {
    #[default]
    Unknown,
    Default,
    Custom,
    Conflict,
}

impl AllocatorProvider {
    pub fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Conflict, _) | (_, Self::Conflict) => Self::Conflict,
            (Self::Unknown, provider) | (provider, Self::Unknown) => provider,
            (left, right) if left == right => left,
            _ => Self::Conflict,
        }
    }
}

/// Where a zombie came from, for grouping in reports.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ZombieKind {
    /// A construct the MIR walk cannot lower.
    Unsupported,
    /// A constant the backend cannot turn into a JavaScript value.
    Constant,
    /// A backend invariant that did not hold — a would-be ICE, reported instead of panicking.
    Internal,
}

/// How the zombie of an item that owes cleanup but carries no JIR body begins: its baseline text
/// cannot run its cleanup paths. The producer records it and the linker keeps it through
/// duplicate resolution, so a reachable copy that owes cleanup fails the link rather than losing
/// its destructors to a copy lowered from MIR without cleanup.
pub const CLEANUP_LOWERING_REQUIRED: &str =
    "requires semantic cleanup lowering; cleanup paths cannot be discarded";

/// Something the backend could not lower, standing in the emitted JavaScript as a runtime abort.
///
/// Nothing is reported when a zombie is recorded. `link.rs` reports the ones the program can
/// actually reach, which is why `loc` is rendered eagerly: by the time a zombie from another crate
/// is read back out of an rlib there is no source map that could render its span.
#[derive(Clone, Debug)]
pub struct Zombie {
    /// `file.rs:LINE:COL`, rendered when the zombie was recorded.
    pub loc: String,
    pub message: String,
    /// The span, kept while the item stays in this compilation session. Dropped on serialization,
    /// so it only ever distinguishes two zombies of one codegen run.
    pub span: Option<SpanKey>,
    pub kind: ZombieKind,
}

/// A `rustc_span::SpanData`, as plain numbers: the two byte positions and the parent definition's
/// index.
///
/// The span type is rustc's and cannot cross into this crate, so the backend projects it. The
/// syntax context is left out because it is not reachable from outside `rustc_span`; two zombies
/// of one lowering that share a byte range and a parent share it too, and the only thing a span is
/// ever compared for here is telling two zombies of one codegen run apart.
pub type SpanKey = (u32, u32, Option<u32>);

/// One optimizer choice attached to an item.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct OptimizationSelection {
    pub pass: String,
    pub selected: String,
    pub reason: String,
}

/// One candidate an optimizer could not prove safe.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct OptimizationMiss {
    pub pass: String,
    pub reason: String,
    /// A rendered source location, when the candidate belongs to one.
    pub location: Option<String>,
    /// The rendered source file, classified against the workspace only by the final linker.
    pub source: Option<String>,
}

impl OptimizationMiss {
    pub fn new(pass: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            pass: pass.into(),
            reason: reason.into(),
            location: None,
            source: None,
        }
    }

    pub fn at_source(mut self, source: impl Into<String>, location: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self.location = Some(location.into());
        self
    }
}

/// Generic metadata shared by optimizer passes and serialized in object files.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct OptimizationInfo {
    pub selections: Vec<OptimizationSelection>,
    pub misses: Vec<OptimizationMiss>,
    /// Passes with proof that their rewrite survived into this item's final JavaScript AST.
    pub applied: BTreeSet<String>,
}

impl OptimizationInfo {
    pub fn select(
        &mut self,
        pass: impl Into<String>,
        selected: impl Into<String>,
        reason: impl Into<String>,
    ) {
        self.selections.push(OptimizationSelection {
            pass: pass.into(),
            selected: selected.into(),
            reason: reason.into(),
        });
    }

    /// Records a rewrite that survived all item-local JavaScript passes.
    pub fn apply(&mut self, pass: impl Into<String>) {
        self.applied.insert(pass.into());
    }

    /// Unions optimizer facts from another copy of the same monomorphization.
    ///
    /// rustc may codegen one instantiation in more than one crate. The JavaScript bodies can be
    /// identical while the analyses that ran in those compilations found different candidates.
    /// Keep all of those facts, with a canonical order so archive traversal order cannot change
    /// the final report.
    pub fn merge(&mut self, other: &Self) {
        self.selections.extend(other.selections.iter().cloned());
        self.selections.sort_by(|a, b| {
            (&a.pass, &a.selected, &a.reason).cmp(&(&b.pass, &b.selected, &b.reason))
        });
        self.selections.dedup();

        self.misses.extend(other.misses.iter().cloned());
        self.misses.sort_by(|a, b| {
            (&a.pass, &a.source, &a.location, &a.reason).cmp(&(
                &b.pass,
                &b.source,
                &b.location,
                &b.reason,
            ))
        });
        self.misses.dedup();

        self.applied.extend(other.applied.iter().cloned());
    }
}

/// The body of a compiler-synthesized allocator shim function (`ItemKind::Alloc`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AllocShimBody {
    /// Empty marker function (`__rust_no_alloc_shim_is_unstable`).
    Empty,
    /// Calls `__rt.<member>(params...)`, returning the result when `returns` is true.
    Runtime { member: String, returns: bool },
    /// Forwards to another allocator symbol `<callee>(params...)`.
    Forward { callee: JsName, returns: bool },
}

/// Structured descriptor for a compiler-synthesized item that has no Rust MIR body.
///
/// Stored in object section S4 (`ItemMeta`) and lowered to JavaScript at link time by `jsc-link`
/// according to the active link options (`js-minify`, `js-comments`, `js-ecma-target`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum SynthesizedItem {
    /// Allocator shim function (`ItemKind::Alloc`).
    AllocShim {
        params: Vec<String>,
        body: AllocShimBody,
    },
    /// ES module import binding (`ItemKind::Import`) for `js_bindings!(module = "...")`.
    ExternImport {
        exported_name: String,
        module: String,
    },
    /// Poison static for unsupported `global_asm!` (always accompanied by a zombie).
    GlobalAsmPoison { message: String },
}

/// The content payload of a [`JsItem`] during codegen.
///
/// Unifies synthesized items, encoded JIR-S items, and declined JIR-S items into one exhaustive
/// enum so object serialization carries structured IR only, never pre-formatted JavaScript text.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum JsItemPayload {
    /// A synthesized compiler item (allocator shim, extern import, global-asm poison) with no
    /// Rust MIR body.
    Synthesized(SynthesizedItem),
    /// An item carrying an encoded JIR-S body and origins, written to S3/S5.
    JirEncoded(Box<JirItem>),
    /// The encoder declined this item; `item` keeps its stable identity when known so direct
    /// calls and function pointers still resolve to it.
    JirDeclined {
        item: Option<crate::jir::semantic::ItemId>,
        decline: Decline,
    },
}

impl From<JirItem> for JsItemPayload {
    fn from(jir: JirItem) -> Self {
        Self::JirEncoded(Box::new(jir))
    }
}

impl JsItemPayload {
    /// Builds a synthesized item payload.
    pub fn synthesized(item: SynthesizedItem) -> Self {
        Self::Synthesized(item)
    }

    /// Builds an encoded JIR-S payload.
    pub fn encoded(jir: JirItem) -> Self {
        Self::from(jir)
    }

    /// Builds a declined JIR-S payload.
    pub fn declined(item: Option<crate::jir::semantic::ItemId>, decline: Decline) -> Self {
        Self::JirDeclined { item, decline }
    }

    pub fn encoded_jir(&self) -> Option<&JirItem> {
        match self {
            Self::JirEncoded(jir) => Some(jir),
            Self::Synthesized(_) | Self::JirDeclined { .. } => None,
        }
    }

    pub fn synthesized_item(&self) -> Option<&SynthesizedItem> {
        match self {
            Self::Synthesized(synth) => Some(synth),
            Self::JirEncoded(_) | Self::JirDeclined { .. } => None,
        }
    }

    pub fn item_id(&self) -> Option<crate::jir::semantic::ItemId> {
        match self {
            Self::JirEncoded(jir) => Some(jir.body.item()),
            Self::JirDeclined { item, .. } => *item,
            Self::Synthesized(_) => None,
        }
    }

    pub fn to_input_body(&self) -> ItemInputBody<'_> {
        match self {
            Self::JirEncoded(jir) => ItemInputBody::Available {
                body: &jir.body,
                origins: &jir.origins,
            },
            Self::JirDeclined { decline, .. } => ItemInputBody::Unavailable(decline.clone()),
            Self::Synthesized(_) => ItemInputBody::Unavailable(Decline::Encode(
                crate::jir::decline::EncodeDecline::Synthesized,
            )),
        }
    }
}

/// One named top level item, plus everything the link step needs to know about it.
pub struct JsItem {
    pub name: JsName,
    pub kind: ItemKind,
    /// The item's content payload (synthesized descriptor, encoded JIR-S, or declined JIR-S).
    pub payload: JsItemPayload,
    /// Every identifier this item references.
    pub refs: BTreeSet<JsName>,
    pub zombies: Vec<Zombie>,
    pub linkage: Linkage,
    /// The Rust def path, for comments and for `required by` chains.
    pub debug_path: String,
    /// The item's TypeScript signature, for `js-dts=on`. `Some` only for a function whose Rust
    /// signature and emitted parameter list agree; see the backend's `dts::signature`.
    pub dts: Option<crate::dts::Dts>,
    /// Allocator provider metadata carried on the allocator shim marker item.
    pub allocator_provider: AllocatorProvider,
}

/// A JIR-S body with its origin table, as the encoder produces it and the object stores it.
pub use crate::jir::JirItem;

impl JsItem {
    /// Builds a synthesized compiler item (allocator shim, extern import, global-asm poison)
    /// with structured metadata and explicit outgoing `refs`.
    pub fn new_synthesized(
        name: JsName,
        kind: ItemKind,
        synthesized: SynthesizedItem,
        mut refs: BTreeSet<JsName>,
        zombies: Vec<Zombie>,
        linkage: Linkage,
        debug_path: String,
    ) -> JsItem {
        refs.remove(&name);
        JsItem {
            name,
            kind,
            payload: JsItemPayload::Synthesized(synthesized),
            refs,
            zombies,
            linkage,
            debug_path,
            dts: None,
            allocator_provider: AllocatorProvider::Unknown,
        }
    }

    /// Builds a JIR-backed item with the given [`JsItemPayload`] and explicit outgoing `refs`.
    pub fn new_jir(
        name: JsName,
        kind: ItemKind,
        mut refs: BTreeSet<JsName>,
        zombies: Vec<Zombie>,
        linkage: Linkage,
        debug_path: String,
        payload: JsItemPayload,
    ) -> JsItem {
        refs.remove(&name);
        JsItem {
            name,
            kind,
            payload,
            refs,
            zombies,
            linkage,
            debug_path,
            dts: None,
            allocator_provider: AllocatorProvider::Unknown,
        }
    }

    /// Merges link-level references discovered during JIR encoding into `self.refs`.
    pub fn with_extra_refs(mut self, extra: impl IntoIterator<Item = JsName>) -> Self {
        for dep in extra {
            if dep != self.name {
                self.refs.insert(dep);
            }
        }
        self
    }

    /// Attaches the TypeScript signature `js-dts=on` writes into the `.d.ts`.
    pub fn with_dts(mut self, dts: Option<crate::dts::Dts>) -> JsItem {
        self.dts = dts;
        self
    }

    /// Attaches allocator provider identity (set on `__rust_no_alloc_shim_is_unstable`).
    pub fn with_allocator_provider(mut self, provider: AllocatorProvider) -> Self {
        self.allocator_provider = provider;
        self
    }
}

// -------------------------------------------------------------------------------------------
// Object files
// -------------------------------------------------------------------------------------------

/// What every object of one compilation carries in its header, beyond the crate name.
///
/// Computed once from the session by the producer's `object_identity` and stored on the module so
/// that writing an object needs no `Session`.
#[derive(Clone, Debug, Default)]
pub struct ObjectIdentity {
    /// A digest of `sess.cfg_version`, the release line `rustc -vV` prints, which is what the
    /// sysroot cache keys toolchains by.
    pub rustc_version_hash: u64,
    pub data_layout: String,
    /// The emit-affecting `-Cllvm-args=js-*` options, normalized. See [`normalized_emit_args`].
    pub emit_args: String,
}

/// The emit-affecting options in canonical spelling: `key=value` pairs sorted by key, the last
/// value given for a key winning, everything else dropped.
///
/// The key list is `scripts/sysroot-cache.sh`'s `jsc_normalize_emit_args` allow-list; the two have
/// to agree, because this string is what the link step will hold every object in a program to and
/// that script is what decides which sysroot a set of options builds against.
pub fn normalized_emit_args(args: &[String]) -> String {
    mires_config::normalized_emit_args(args)
}

/// An item read back out of an object file (or synthesized at link time).
#[derive(Clone, Debug)]
pub struct LinkItem {
    pub name: JsName,
    pub kind: ItemKind,
    /// Lowered JavaScript declaration, filled at link time by `jsc-link`. Empty when first read
    /// from a binary object file.
    pub js: String,
    pub refs: BTreeSet<JsName>,
    pub zombies: Vec<FlatZombie>,
    pub linkage: Linkage,
    pub debug_path: String,
    /// The Rust crate that emitted this item.
    pub crate_name: String,
    /// The source map entries for `js`, relative to its first line (filled at link time).
    pub map: ItemMap,
    /// The item's TypeScript signature, or `None` for one that has none.
    pub dts: Option<crate::dts::Dts>,
    /// Optimization metadata collected by link-time passes.
    pub optimization: OptimizationInfo,
    /// Allocator provider metadata carried on the allocator shim marker item.
    pub allocator_provider: AllocatorProvider,
    /// Structured descriptor when this object item was synthesized by codegen without MIR.
    pub synthesized: Option<SynthesizedItem>,
    /// The JIR half: the item's summary, and its body once the link step has decided the item is
    /// reachable and decoded it. See [`LinkJir`].
    pub jir: LinkJir,
}

/// O(1) snapshot of a [`LinkJir`]'s intern table provenance (`Arc<Object>` / `Arc<Interns>`),
/// allowing link passes to inspect pre-rewrite interns and roll back link-time intern overrides
/// without cloning `Body`, `OriginTable`, or `ItemSummary`.
#[derive(Clone, Debug)]
pub struct InternsSnapshot {
    object: Option<Arc<Object>>,
    linked_interns: Option<Arc<Interns>>,
}

impl InternsSnapshot {
    /// The interns active when this snapshot was captured.
    pub fn interns(&self) -> Option<&Interns> {
        self.linked_interns.as_deref().or_else(|| {
            self.object
                .as_ref()
                .and_then(|object| object.interns().ok())
        })
    }
}

/// Compact function-body header retained in [`LinkJir::EvictedFn`] after Phase A builds
/// `VerifiedFunc<PreAbi>` and drops the JIR-S `locals`/`blocks` CFG.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FnBodyHeader {
    pub item: ItemId,
    pub semantic: BodySemantic,
    pub signature: Signature,
    pub caller_location_tys: Vec<TypeId>,
    pub has_host_block_or_extern: bool,
    pub boundary_call_tys: Vec<TypeId>,
    pub boundary_host_helpers: Vec<ItemId>,
    pub std_call_crates: Vec<(StandardOperation, u64)>,
}

/// Borrowed view over either a decoded [`Body`] or an evicted function's [`FnBodyHeader`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BodyRef<'a> {
    Decoded(&'a Body),
    EvictedFn(&'a FnBodyHeader),
}

impl<'a> BodyRef<'a> {
    pub fn item(self) -> ItemId {
        match self {
            Self::Decoded(body) => body.item(),
            Self::EvictedFn(header) => header.item,
        }
    }

    pub fn semantic(self) -> Option<BodySemantic> {
        match self {
            Self::Decoded(body) => body.semantic(),
            Self::EvictedFn(header) => Some(header.semantic),
        }
    }

    pub fn is_function(self) -> bool {
        match self {
            Self::Decoded(body) => body.is_function(),
            Self::EvictedFn(_) => true,
        }
    }

    pub fn fn_signature(self) -> Option<&'a Signature> {
        match self {
            Self::Decoded(body) => body.as_fn().map(|f| &f.signature),
            Self::EvictedFn(header) => Some(&header.signature),
        }
    }

    pub fn as_static(self) -> Option<&'a StaticBody> {
        match self {
            Self::Decoded(body) => body.as_static(),
            Self::EvictedFn(_) => None,
        }
    }

    pub fn as_vtable(self) -> Option<&'a VtableBody> {
        match self {
            Self::Decoded(body) => body.as_vtable(),
            Self::EvictedFn(_) => None,
        }
    }

    pub fn as_decoded(self) -> Option<&'a Body> {
        match self {
            Self::Decoded(body) => Some(body),
            Self::EvictedFn(_) => None,
        }
    }
}

/// The JIR side of a [`LinkItem`]: what the summary index said about the item, a handle on the
/// object it came from, and the body once decoded.
///
/// The five legal lifecycle states are modeled directly as enum variants:
/// - [`LinkJir::Synthesized`]: synthesized at link time with no summary, object, or body.
/// - [`LinkJir::SummaryOnly`]: summary metadata without a backing object (e.g. unit tests or
///   synthetic metadata).
/// - [`LinkJir::Encoded`]: read from an object file; body is not decoded until
///   [`LinkJir::decode`] or [`LinkJir::decode_with_origins`] is called for reachable items.
/// - [`LinkJir::Decoded`]: body (and optionally origins) verified and decoded.
/// - [`LinkJir::EvictedFn`]: function body's `locals`/`blocks` CFG evicted after Phase A into a
///   compact [`FnBodyHeader`], re-decodable from `object` (S3) on rare Phase C retry.
#[derive(Clone, Debug, Default)]
pub enum LinkJir {
    /// Synthesized at link time: no summary, no object, no body.
    #[default]
    Synthesized,
    /// Summary-only entry with no backing object. Nothing can be decoded from it.
    SummaryOnly {
        summary: Box<ItemSummary>,
        linked_interns: Option<Arc<Interns>>,
    },
    /// Read from an object file; body (if present in `summary`) has not been decoded yet.
    Encoded {
        summary: Box<ItemSummary>,
        object: Arc<Object>,
        linked_interns: Option<Arc<Interns>>,
    },
    /// Verified body (and optionally origins) decoded from an object or synthesized at link time.
    Decoded {
        summary: Box<ItemSummary>,
        object: Option<Arc<Object>>,
        linked_interns: Option<Arc<Interns>>,
        body: Box<Body>,
        origins: Option<Box<OriginTable>>,
    },
    /// Function body evicted after Phase A SSA construction; compact header metadata and origins
    /// remain live while full `locals`/`blocks` can be re-decoded from `object` on retry.
    EvictedFn {
        summary: Box<ItemSummary>,
        object: Arc<Object>,
        linked_interns: Option<Arc<Interns>>,
        header: Box<FnBodyHeader>,
        origins: Option<Box<OriginTable>>,
    },
}

impl LinkJir {
    /// A summary with no object behind it: what a test builds, and what an item synthesized by
    /// the link step would carry if it had a summary at all. Nothing can be decoded from it.
    pub fn from_summary(summary: ItemSummary) -> LinkJir {
        LinkJir::SummaryOnly {
            summary: Box::new(summary),
            linked_interns: None,
        }
    }

    /// A summary paired with link-time shared interns, without a backing object.
    pub fn from_summary_with_interns(summary: ItemSummary, interns: Arc<Interns>) -> LinkJir {
        LinkJir::SummaryOnly {
            summary: Box::new(summary),
            linked_interns: Some(interns),
        }
    }

    /// A decoded synthetic JIR entry (no backing object), primarily for tests and link-time
    /// synthesized bodies.
    pub fn from_decoded(
        summary: ItemSummary,
        body: Body,
        origins: OriginTable,
        interns: Arc<Interns>,
    ) -> LinkJir {
        LinkJir::Decoded {
            summary: Box::new(summary),
            object: None,
            linked_interns: Some(interns),
            body: Box::new(body),
            origins: Some(Box::new(origins)),
        }
    }

    /// The item's summary index entry, if any (`None` for [`LinkJir::Synthesized`]).
    pub fn summary(&self) -> Option<&ItemSummary> {
        match self {
            LinkJir::Synthesized => None,
            LinkJir::SummaryOnly { summary, .. }
            | LinkJir::Encoded { summary, .. }
            | LinkJir::Decoded { summary, .. }
            | LinkJir::EvictedFn { summary, .. } => Some(summary),
        }
    }

    /// Mutably borrows the item's summary index entry, if any.
    pub fn summary_mut(&mut self) -> Option<&mut ItemSummary> {
        match self {
            LinkJir::Synthesized => None,
            LinkJir::SummaryOnly { summary, .. }
            | LinkJir::Encoded { summary, .. }
            | LinkJir::Decoded { summary, .. }
            | LinkJir::EvictedFn { summary, .. } => Some(summary),
        }
    }

    /// Replaces the item's summary, returning the previous one when present.
    pub fn replace_summary(&mut self, next: ItemSummary) -> Option<ItemSummary> {
        self.summary_mut().map(|slot| std::mem::replace(slot, next))
    }

    /// The decoded body, once [`LinkJir::decode`] or [`LinkJir::decode_with_origins`] has
    /// succeeded and not been evicted to [`LinkJir::EvictedFn`].
    pub fn body(&self) -> Option<&Body> {
        match self {
            LinkJir::Decoded { body, .. } => Some(body),
            LinkJir::Synthesized
            | LinkJir::SummaryOnly { .. }
            | LinkJir::Encoded { .. }
            | LinkJir::EvictedFn { .. } => None,
        }
    }

    /// Mutably borrows the decoded body, if decoded and not evicted.
    pub fn body_mut(&mut self) -> Option<&mut Body> {
        match self {
            LinkJir::Decoded { body, .. } => Some(body),
            LinkJir::Synthesized
            | LinkJir::SummaryOnly { .. }
            | LinkJir::Encoded { .. }
            | LinkJir::EvictedFn { .. } => None,
        }
    }

    /// Borrowed view over either a decoded [`Body`] or an evicted function's [`FnBodyHeader`].
    pub fn body_ref(&self) -> Option<BodyRef<'_>> {
        match self {
            LinkJir::Decoded { body, .. } => Some(BodyRef::Decoded(body)),
            LinkJir::EvictedFn { header, .. } => Some(BodyRef::EvictedFn(header)),
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::Encoded { .. } => None,
        }
    }

    /// Compact evicted function header, if in [`LinkJir::EvictedFn`].
    pub fn fn_header(&self) -> Option<&FnBodyHeader> {
        match self {
            LinkJir::EvictedFn { header, .. } => Some(header),
            _ => None,
        }
    }

    /// Function semantic classification across both [`LinkJir::Decoded`] and [`LinkJir::EvictedFn`].
    pub fn semantic(&self) -> Option<BodySemantic> {
        self.body_ref().and_then(BodyRef::semantic)
    }

    /// Body `ItemId` across both [`LinkJir::Decoded`] and [`LinkJir::EvictedFn`].
    pub fn body_item_id(&self) -> Option<ItemId> {
        self.body_ref().map(BodyRef::item)
    }

    /// Function signature across both [`LinkJir::Decoded`] (`Body::Function`) and
    /// [`LinkJir::EvictedFn`].
    pub fn fn_signature(&self) -> Option<&Signature> {
        self.body_ref().and_then(BodyRef::fn_signature)
    }

    /// Whether this entry represents a decoded or evicted function body.
    pub fn is_function(&self) -> bool {
        self.body_ref().is_some_and(BodyRef::is_function)
    }

    /// Whether a body or evicted function header is currently loaded.
    pub fn has_body_or_header(&self) -> bool {
        matches!(self, LinkJir::Decoded { .. } | LinkJir::EvictedFn { .. })
    }

    /// Updates the body's `ItemId` across both [`LinkJir::Decoded`] and [`LinkJir::EvictedFn`].
    pub fn set_body_item_id(&mut self, id: ItemId) {
        match self {
            LinkJir::Decoded { body, .. } => *body.item_mut() = id,
            LinkJir::EvictedFn { header, .. } => header.item = id,
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::Encoded { .. } => {}
        }
    }

    /// Backing [`Object`] handle, if this item originated from an object file.
    pub fn object(&self) -> Option<&Arc<Object>> {
        match self {
            LinkJir::Encoded { object, .. } | LinkJir::EvictedFn { object, .. } => Some(object),
            LinkJir::Decoded { object, .. } => object.as_ref(),
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } => None,
        }
    }

    /// Replaces the decoded body, returning the previous one when decoded.
    pub fn replace_body(&mut self, next: Body) -> Option<Body> {
        self.body_mut().map(|slot| std::mem::replace(slot, next))
    }

    /// The decoded origin table, once decoded with origins enabled.
    pub fn origins(&self) -> Option<&OriginTable> {
        match self {
            LinkJir::Decoded { origins, .. } | LinkJir::EvictedFn { origins, .. } => {
                origins.as_deref()
            }
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::Encoded { .. } => None,
        }
    }

    /// Mutably borrows the decoded origin table, if decoded with origins enabled.
    pub fn origins_mut(&mut self) -> Option<&mut OriginTable> {
        match self {
            LinkJir::Decoded { origins, .. } | LinkJir::EvictedFn { origins, .. } => {
                origins.as_deref_mut()
            }
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::Encoded { .. } => None,
        }
    }

    /// Replaces the decoded origin table, returning the previous one when present.
    pub fn replace_origins(&mut self, next: OriginTable) -> Option<OriginTable> {
        match self {
            LinkJir::Decoded { origins, .. } | LinkJir::EvictedFn { origins, .. } => {
                origins.replace(Box::new(next)).map(|prev| *prev)
            }
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::Encoded { .. } => None,
        }
    }

    /// Whether the item's original `OriginTable` can be lazily re-decoded from section S5 of its
    /// backing [`Object`] on retry rather than held in heap undo storage.
    pub fn can_redecode_origins_from_object(&self) -> bool {
        match self {
            LinkJir::Decoded {
                summary,
                object: Some(_),
                ..
            }
            | LinkJir::EvictedFn { summary, .. } => summary.origin_blob().is_some(),
            LinkJir::Synthesized
            | LinkJir::SummaryOnly { .. }
            | LinkJir::Encoded { .. }
            | LinkJir::Decoded { object: None, .. } => false,
        }
    }

    /// Re-decodes and restores this item's original `OriginTable` from section S5 of its backing
    /// [`Object`].
    pub fn redecode_origins_from_object(&mut self) -> Result<bool, String> {
        match self {
            LinkJir::Decoded {
                summary,
                object: Some(obj),
                origins,
                ..
            } => {
                let fresh = obj
                    .origins(summary)
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| {
                        format!(
                            "backing object for `{}` has no origin table",
                            summary.key.link_name,
                        )
                    })?;
                *origins = Some(Box::new(fresh));
                Ok(true)
            }
            LinkJir::EvictedFn {
                summary,
                object,
                origins,
                ..
            } => {
                let fresh = object
                    .origins(summary)
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| {
                        format!(
                            "backing object for `{}` has no origin table",
                            summary.key.link_name,
                        )
                    })?;
                *origins = Some(Box::new(fresh));
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Drops the decoded JIR-S `locals`/`blocks` CFG of a backing-object function into
    /// [`LinkJir::EvictedFn`], retaining compact header metadata and `origins`.
    ///
    /// Entries without a backing [`Object`] stay `Decoded` so retries remain lossless.
    pub fn evict_fn_body(
        &mut self,
        build_header: impl FnOnce(&FnBody, Option<&Interns>) -> FnBodyHeader,
    ) -> bool {
        let can_evict = matches!(
            self,
            LinkJir::Decoded {
                object: Some(_),
                body,
                ..
            } if matches!(body.as_ref(), Body::Function(_))
        );
        if !can_evict {
            return false;
        }
        let prev = std::mem::take(self);
        let LinkJir::Decoded {
            summary,
            object: Some(object),
            linked_interns,
            body,
            origins,
        } = prev
        else {
            unreachable!("checked Decoded function with backing object above");
        };
        let Body::Function(fn_body) = *body else {
            unreachable!("checked Body::Function above");
        };
        let interns = linked_interns.as_deref().or_else(|| object.interns().ok());
        let header = Box::new(build_header(&fn_body, interns));
        *self = LinkJir::EvictedFn {
            summary,
            object,
            linked_interns,
            header,
            origins,
        };
        true
    }

    /// Re-decodes an [`LinkJir::EvictedFn`] body from section S3 of its backing [`Object`],
    /// preserving `summary`, `object`, `linked_interns`, `origins`, and any updated `ItemId`.
    pub fn ensure_decoded_fn(&mut self) -> Result<bool, String> {
        let decoded = match self {
            LinkJir::EvictedFn {
                summary,
                object,
                header,
                ..
            } => {
                let mut body = object
                    .decode_verified_body_only(summary)
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| {
                        format!(
                            "backing object for evicted function `{}` has no body blob",
                            summary.key.link_name,
                        )
                    })?;
                *body.item_mut() = header.item;
                body
            }
            _ => return Ok(false),
        };
        let prev = std::mem::take(self);
        let LinkJir::EvictedFn {
            summary,
            object,
            linked_interns,
            origins,
            ..
        } = prev
        else {
            unreachable!("checked EvictedFn variant above");
        };
        *self = LinkJir::Decoded {
            summary,
            object: Some(object),
            linked_interns,
            body: Box::new(decoded),
            origins,
        };
        Ok(true)
    }

    /// Ephemerally re-decodes an [`LinkJir::EvictedFn`] body from section S3 without mutating
    /// `self` (used by witness-mode full physical-summary verification).
    pub fn decode_body_ephemeral(&self) -> Result<Option<Body>, String> {
        match self {
            LinkJir::EvictedFn {
                summary,
                object,
                header,
                ..
            } => {
                let Some(mut body) = object
                    .decode_verified_body_only(summary)
                    .map_err(|err| err.to_string())?
                else {
                    return Ok(None);
                };
                *body.item_mut() = header.item;
                Ok(Some(body))
            }
            _ => Ok(None),
        }
    }

    /// Whether the item holds a body, decoded, evicted, or still encoded in its object.
    pub fn has_body(&self) -> bool {
        match self {
            LinkJir::Synthesized => false,
            LinkJir::SummaryOnly { summary, .. } | LinkJir::Encoded { summary, .. } => {
                summary.has_body()
            }
            LinkJir::Decoded { .. } | LinkJir::EvictedFn { .. } => true,
        }
    }

    /// The interns the body refers into.
    pub fn interns(&self) -> Option<&Interns> {
        match self {
            LinkJir::Synthesized => None,
            LinkJir::SummaryOnly { linked_interns, .. } => linked_interns.as_deref(),
            LinkJir::Encoded {
                object,
                linked_interns,
                ..
            }
            | LinkJir::EvictedFn {
                object,
                linked_interns,
                ..
            } => linked_interns.as_deref().or_else(|| object.interns().ok()),
            LinkJir::Decoded {
                object,
                linked_interns,
                ..
            } => linked_interns
                .as_deref()
                .or_else(|| object.as_ref().and_then(|object| object.interns().ok())),
        }
    }

    /// The source object's compatibility identity, retained after link-time imports.
    pub fn header(&self) -> Option<&crate::object::Header> {
        match self {
            LinkJir::Encoded { object, .. } | LinkJir::EvictedFn { object, .. } => {
                Some(&object.header)
            }
            LinkJir::Decoded { object, .. } => object.as_ref().map(|object| &object.header),
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } => None,
        }
    }

    /// Captures an O(1) snapshot of the active intern table provenance for rollback.
    pub fn snapshot_interns(&self) -> Option<InternsSnapshot> {
        match self {
            LinkJir::Synthesized => None,
            LinkJir::SummaryOnly { linked_interns, .. } => {
                linked_interns.as_ref().map(|linked| InternsSnapshot {
                    object: None,
                    linked_interns: Some(Arc::clone(linked)),
                })
            }
            LinkJir::Encoded {
                object,
                linked_interns,
                ..
            }
            | LinkJir::EvictedFn {
                object,
                linked_interns,
                ..
            } => Some(InternsSnapshot {
                object: Some(Arc::clone(object)),
                linked_interns: linked_interns.clone(),
            }),
            LinkJir::Decoded {
                object,
                linked_interns,
                ..
            } => (object.is_some() || linked_interns.is_some()).then(|| InternsSnapshot {
                object: object.clone(),
                linked_interns: linked_interns.clone(),
            }),
        }
    }

    /// Restores link-time `linked_interns` from a previously captured [`InternsSnapshot`], leaving
    /// `summary`, `body`, `origins`, and `object` untouched.
    pub fn restore_interns(&mut self, snapshot: &InternsSnapshot) {
        match self {
            LinkJir::Synthesized => {}
            LinkJir::SummaryOnly { linked_interns, .. }
            | LinkJir::Encoded { linked_interns, .. }
            | LinkJir::Decoded { linked_interns, .. }
            | LinkJir::EvictedFn { linked_interns, .. } => {
                *linked_interns = snapshot.linked_interns.clone();
            }
        }
    }

    /// Appended metadata for a link-time body rewrite. Original object IDs stay valid.
    pub fn use_interns(&mut self, interns: Interns) {
        self.use_shared_interns(Arc::new(interns));
    }

    /// Shares an already-built link-time interns table across multiple items from the same object.
    pub fn use_shared_interns(&mut self, interns: Arc<Interns>) {
        let _ = self.swap_shared_interns(interns);
    }

    /// Replaces the link-time interns table, returning any previously installed `Arc<Interns>` so
    /// pointer-deduplicating link passes can keep old allocations alive until their pass finishes.
    pub fn swap_shared_interns(&mut self, interns: Arc<Interns>) -> Option<Arc<Interns>> {
        match self {
            LinkJir::Synthesized => {
                debug_assert!(
                    false,
                    "cannot attach linked interns to a synthesized LinkJir"
                );
                None
            }
            LinkJir::SummaryOnly { linked_interns, .. }
            | LinkJir::Encoded { linked_interns, .. }
            | LinkJir::Decoded { linked_interns, .. }
            | LinkJir::EvictedFn { linked_interns, .. } => linked_interns.replace(interns),
        }
    }

    /// Inflates, decodes, and verifies the body (and optionally origins).
    ///
    /// Returns `Ok(false)` for an item that has no body. When `load_origins` is `false`, section
    /// S5 (`OriginTable`) is not decompressed or decoded and [`LinkJir::origins`] returns `None`.
    /// Idempotent when already decoded (loading missing origins lazily if requested later).
    pub fn decode_with_origins(&mut self, load_origins: bool) -> Result<bool, String> {
        match self {
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } => Ok(false),
            LinkJir::EvictedFn { .. } => {
                self.ensure_decoded_fn()?;
                if load_origins {
                    self.decode_with_origins(true)
                } else {
                    Ok(true)
                }
            }
            LinkJir::Decoded {
                summary,
                object,
                body,
                origins,
                ..
            } => {
                if !load_origins || origins.is_some() {
                    return Ok(true);
                }
                let Some(obj) = object.as_ref() else {
                    return Err(format!(
                        "cannot load origins for synthetic item `{}` without a backing object",
                        summary.key.link_name,
                    ));
                };
                let fresh_origins = obj
                    .origins(summary)
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| {
                        format!(
                            "backing object for `{}` has no origin table",
                            summary.key.link_name,
                        )
                    })?;
                body.verify_origins(&fresh_origins).map_err(|err| {
                    format!(
                        "rcgjs item `{}`: origin table does not verify: {err}",
                        summary.key.link_name,
                    )
                })?;
                *origins = Some(Box::new(fresh_origins));
                Ok(true)
            }
            LinkJir::Encoded {
                summary, object, ..
            } => {
                let decoded = if load_origins {
                    object
                        .decode_verified(summary)
                        .map(|opt| opt.map(|(body, origins)| (body, Some(Box::new(origins)))))
                } else {
                    object
                        .decode_verified_body_only(summary)
                        .map(|opt| opt.map(|body| (body, None)))
                };
                match decoded {
                    Ok(Some((body, origins))) => {
                        let prev = std::mem::take(self);
                        let LinkJir::Encoded {
                            summary,
                            object,
                            linked_interns,
                        } = prev
                        else {
                            unreachable!("checked Encoded variant above");
                        };
                        *self = LinkJir::Decoded {
                            summary,
                            object: Some(object),
                            linked_interns,
                            body: Box::new(body),
                            origins,
                        };
                        Ok(true)
                    }
                    Ok(None) => Ok(false),
                    Err(err) => Err(err.to_string()),
                }
            }
        }
    }

    /// Inflates, decodes, and verifies the body and origins. Returns whether a body was decoded:
    /// `Ok(false)` for an item that has none. Idempotent.
    pub fn decode(&mut self) -> Result<bool, String> {
        self.decode_with_origins(true)
    }
}

impl LinkItem {
    /// Canonically merges physical summaries for two definitions with one semantic body.
    ///
    /// Equal summaries survive. Any disagreement or missing side becomes unavailable, so archive
    /// order cannot select an overclaim and the final planner declines until the inputs are
    /// rebuilt.
    pub fn merge_physical_summary(&mut self, duplicate: &Self) {
        let merged = match (
            self.jir.summary().and_then(ItemSummary::physical),
            duplicate.jir.summary().and_then(ItemSummary::physical),
        ) {
            (Some(left), Some(right)) if left == right => Some(left.clone()),
            _ => None,
        };
        if let Some(summary) = self.jir.summary_mut() {
            summary.set_physical(merged);
        }
    }

    /// Canonically merges thin summaries for two definitions with one semantic body.
    ///
    /// Equal summaries survive. Any disagreement or missing side becomes `None` so Stage 1 fails
    /// closed rather than picking an archive-order-dependent overclaim.
    pub fn merge_thin_summary(&mut self, duplicate: &Self) {
        let merged = match (
            self.jir.summary().and_then(ItemSummary::thin),
            duplicate.jir.summary().and_then(ItemSummary::thin),
        ) {
            (Some(left), Some(right)) if left == right => Some(left.clone()),
            _ => None,
        };
        if let Some(summary) = self.jir.summary_mut() {
            summary.set_thin(merged);
        }
    }

    /// The item's JavaScript with its header comment stripped.
    ///
    /// This is the form two definitions of the same instantiation are compared in. The comment
    /// holds a def path, and a def path is spelled *relative to the crate that printed it*: `core`
    /// codegens `<u32 as ops::bit::Shl>::shl` and a downstream crate codegens the very same body as
    /// `<u32 as core::ops::Shl>::shl`. That disagreement is about naming, not about code, and it
    /// would otherwise be reported as a miscompilation on every link against real `core`.
    pub fn code(&self) -> &str {
        let mut rest = self.js.as_str();
        loop {
            let trimmed = rest.trim_start_matches(['\n', '\r']);
            if !trimmed.starts_with("//") {
                return trimmed;
            }
            rest = match trimmed.find('\n') {
                Some(end) => &trimmed[end..],
                None => return "",
            };
        }
    }

    /// Merges analysis metadata from a duplicate definition.
    ///
    /// The two items are one item, or two items deduplicated as interchangeable. Their analyses
    /// ran in separate compilation contexts and may have recorded different facts, so the union is
    /// kept while a deterministic body choice is recorded as `Decline::Merge(BodyChoice)` when
    /// bodies differ.
    ///
    /// Origins are positional (one entry per statement of their own body), so the surviving body
    /// keeps its own origin table while non-positional diagnostics — zombies, misses, selections,
    /// carrier bridges — are unioned.
    ///
    /// The caller decides which side's JIR body survives; see
    /// [`crate::jir::summary::merge_duplicates`]. This only fills a gap: an item encoded in one
    /// crate and not in the other keeps the body that exists.
    pub fn merge_duplicate_metadata(&mut self, duplicate: &Self) {
        self.optimization.merge(&duplicate.optimization);
        self.allocator_provider = self.allocator_provider.merge(duplicate.allocator_provider);
        if !self.jir.has_body() && duplicate.jir.has_body() {
            self.jir = duplicate.jir.clone();
        }
    }
}

/// A zombie without its span.
#[derive(Clone, Debug)]
pub struct FlatZombie {
    pub loc: String,
    pub message: String,
    /// Round trips through the object file so that a report can group by cause, which the
    /// zombie-report golden test in a later milestone needs.
    pub kind: ZombieKind,
}

/// The banner every object file and every finished program starts with.
pub fn prologue(label: &str) -> String {
    format!("// rustc_codegen_js — {label}\n")
}

/// Serialized representation of a [`Zombie`] in object section S4.
///
/// Modeled as an exhaustive enum rather than a raw `u8` tag so invalid zombie kinds are rejected
/// during postcard deserialization and conversion to [`FlatZombie`] is infallible.
#[derive(Serialize, Deserialize)]
enum SerZombie {
    Unsupported { loc: String, message: String },
    Constant { loc: String, message: String },
    Internal { loc: String, message: String },
}

impl From<&Zombie> for SerZombie {
    fn from(z: &Zombie) -> Self {
        match z.kind {
            ZombieKind::Unsupported => Self::Unsupported {
                loc: z.loc.clone(),
                message: z.message.clone(),
            },
            ZombieKind::Constant => Self::Constant {
                loc: z.loc.clone(),
                message: z.message.clone(),
            },
            ZombieKind::Internal => Self::Internal {
                loc: z.loc.clone(),
                message: z.message.clone(),
            },
        }
    }
}

impl From<SerZombie> for FlatZombie {
    fn from(z: SerZombie) -> Self {
        match z {
            SerZombie::Unsupported { loc, message } => FlatZombie {
                loc,
                message,
                kind: ZombieKind::Unsupported,
            },
            SerZombie::Constant { loc, message } => FlatZombie {
                loc,
                message,
                kind: ZombieKind::Constant,
            },
            SerZombie::Internal { loc, message } => FlatZombie {
                loc,
                message,
                kind: ZombieKind::Internal,
            },
        }
    }
}

/// The per-item S4 record: metadata beyond the summary index.
#[derive(Serialize, Deserialize)]
struct SerItemMeta {
    zombies: Vec<SerZombie>,
    debug_path: String,
    dts: Option<crate::dts::Dts>,
    allocator_provider: AllocatorProvider,
    synthesized: Option<SynthesizedItem>,
}

fn parse_object_codec(value: Option<&str>) -> Codec {
    match value {
        Some("deflate") => Codec::Deflate,
        Some("none") => Codec::None,
        _ => Codec::Lz4,
    }
}

/// Selects the byte codec for newly written objects: defaults to [`Codec::Lz4`] and honors
/// `MIRES_OBJECT_CODEC` (`"deflate"`, `"none"`, `"lz4"`).
pub fn default_object_codec() -> Codec {
    parse_object_codec(std::env::var("MIRES_OBJECT_CODEC").ok().as_deref())
}

/// Serializes a codegen unit's items as a pure binary JIR object file.
pub fn write_object(
    items: &[JsItem],
    crate_name: &str,
    identity: &ObjectIdentity,
    interns: Interns,
    sources: &BTreeMap<String, String>,
) -> Vec<u8> {
    let header = crate::object::Header {
        jir_schema: crate::jir::JIR_SCHEMA,
        rustc_version_hash: identity.rustc_version_hash,
        data_layout: identity.data_layout.clone(),
        emit_args: identity.emit_args.clone(),
        crate_name: crate_name.to_owned(),
        codec: default_object_codec(),
        hash: HashAlgorithm::SipHash13x128,
    };
    let mut writer = Writer::new(header, interns);
    let mut item_meta = Vec::with_capacity(items.len());
    for item in items {
        let deps: Vec<JsName> = item.refs.iter().cloned().collect();
        debug_assert!(deps.windows(2).all(|pair| pair[0] < pair[1]));
        writer.push_item(ItemInput {
            key: SemanticKey {
                link_name: item.name.clone(),
                item: item.payload.item_id(),
            },
            body: item.payload.to_input_body(),
            deps,
            kind: item.kind,
            linkage: item.linkage.clone(),
            dts: item.dts.is_some(),
        });
        item_meta.push(SerItemMeta {
            zombies: item.zombies.iter().map(SerZombie::from).collect(),
            debug_path: item.debug_path.clone(),
            dts: item.dts.clone(),
            allocator_provider: item.allocator_provider,
            synthesized: item.payload.synthesized_item().cloned(),
        });
    }
    let item_meta = postcard::to_allocvec(&item_meta).expect("S4 records are always serializable");
    writer.finish(&item_meta, sources)
}

/// Renders items as a finished program: runnable JavaScript, no item table.
///
/// Returns the text and the line each item starts on, which is what rebases the item-relative
/// source map entries onto the program that came out.
pub fn write_program(prologue: &str, items: &[&LinkItem]) -> (String, Vec<u32>) {
    let mut out = String::from(prologue);
    let mut line = prologue.matches('\n').count() as u32;
    let mut starts = Vec::with_capacity(items.len());
    for item in items {
        starts.push(line);
        out.push_str(&item.js);
        line += item.js.matches('\n').count() as u32;
    }
    (out, starts)
}

/// What [`read_object`] found.
#[derive(Debug)]
pub struct ReadObject {
    pub items: Vec<LinkItem>,
    /// What every object in one program has to agree on, for
    /// [`crate::jir::summary::merge_headers`].
    pub header: Header,
    object: Arc<Object>,
}

impl ReadObject {
    /// Source contents retained independently of reachable JIR bodies.
    pub fn sources(&self) -> Result<BTreeMap<String, String>, String> {
        self.object.sources().map_err(|error| error.to_string())
    }

    /// Object metadata survives even when a generic-only crate has no emitted items.
    pub fn interns(&self) -> Result<&Interns, String> {
        self.object.interns().map_err(|error| error.to_string())
    }
}

/// Reads an object file's summaries and metadata back.
///
/// Returns `Ok(None)` for bytes without the object magic — an object some other backend wrote,
/// rustc metadata, or a finished JavaScript program. An object this backend cannot read is an
/// error rather than a `None`: dropping every item of a stale rlib on the floor would report
/// itself as a program missing half of `core`.
///
/// Bodies are **not** decoded here; see [`LinkJir`].
pub fn read_object(bytes: &[u8]) -> Result<Option<ReadObject>, String> {
    if !crate::object::is_object(bytes) {
        return Ok(None);
    }
    let object = crate::object::read(bytes)
        .map_err(|err| err.to_string())?
        .expect("object magic was found");
    decode_object(object).map(Some)
}

fn decode_object(raw: RawObject) -> Result<ReadObject, String> {
    let (object, tables) = raw.into_parts();
    let item_meta: Vec<SerItemMeta> = postcard::from_bytes(&tables.item_meta)
        .map_err(|err| format!("corrupt rcgjs item meta section (postcard: {err})"))?;
    if item_meta.len() != tables.summaries.len() {
        return Err(format!(
            "corrupt rcgjs object: {} summaries, {} item meta records",
            tables.summaries.len(),
            item_meta.len(),
        ));
    }

    let crate_name = object.header.crate_name.clone();
    let header = object.header.clone();
    let object = Arc::new(object);

    let mut items = Vec::with_capacity(tables.summaries.len());
    for (summary, record) in tables.summaries.into_iter().zip(item_meta) {
        let name = summary.key.link_name.clone();
        let zombies: Vec<FlatZombie> = record.zombies.into_iter().map(FlatZombie::from).collect();
        items.push(LinkItem {
            name,
            kind: summary.kind,
            js: String::new(),
            refs: summary.deps.iter().cloned().collect(),
            zombies,
            linkage: summary.linkage.clone(),
            debug_path: record.debug_path,
            crate_name: crate_name.clone(),
            map: ItemMap::default(),
            dts: record.dts,
            optimization: OptimizationInfo::default(),
            allocator_provider: record.allocator_provider,
            synthesized: record.synthesized,
            jir: LinkJir::Encoded {
                summary: Box::new(summary),
                object: Arc::clone(&object),
                linked_interns: None,
            },
        });
    }
    Ok(ReadObject {
        items,
        header,
        object,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link_item(pass: &str) -> LinkItem {
        let mut optimization = OptimizationInfo::default();
        optimization.select(pass, "selected", "because");
        LinkItem {
            name: JsName::new("f".to_owned()),
            kind: ItemKind::Fn,
            js: "function f() {}\n".to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "crate::f".to_owned(),
            crate_name: "crate".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization,
            allocator_provider: AllocatorProvider::Unknown,
            synthesized: None,
            jir: Default::default(),
        }
    }

    fn write(items: &[JsItem]) -> Vec<u8> {
        write_object(
            items,
            "crate",
            &ObjectIdentity::default(),
            Interns::new(),
            &BTreeMap::new(),
        )
    }

    fn read(bytes: &[u8]) -> Result<Option<Vec<LinkItem>>, String> {
        read_object(bytes).map(|read| read.map(|read| read.items))
    }

    fn object(provider: AllocatorProvider) -> Vec<u8> {
        let item = JsItem::new_synthesized(
            JsName::new("f".to_owned()),
            ItemKind::Alloc,
            SynthesizedItem::AllocShim {
                params: Vec::new(),
                body: AllocShimBody::Empty,
            },
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate::f".to_owned(),
        )
        .with_allocator_provider(provider);
        write(&[item])
    }

    #[test]
    fn allocator_provider_round_trips_in_item_meta() {
        let first = object(AllocatorProvider::Default);
        let second = object(AllocatorProvider::Custom);
        assert_ne!(first, second);

        let first = read(&first).unwrap().unwrap();
        let second = read(&second).unwrap().unwrap();
        assert_eq!(first[0].allocator_provider, AllocatorProvider::Default);
        assert_eq!(second[0].allocator_provider, AllocatorProvider::Custom);
        assert_eq!(
            first[0].synthesized,
            Some(SynthesizedItem::AllocShim {
                params: Vec::new(),
                body: AllocShimBody::Empty,
            })
        );
    }

    #[test]
    fn object_reader_rejects_a_stale_format_with_the_rebuild_note() {
        let mut object = object(AllocatorProvider::Unknown);
        let at = crate::object::MAGIC.len();
        object[at..at + 2].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
        let error = read_object(&object).unwrap_err();
        assert!(
            error.contains(&format!("format {}", FORMAT_VERSION + 1)),
            "{error}"
        );
        assert!(error.contains("build_sysroot.sh --clean"), "{error}");
    }

    #[test]
    fn text_that_is_neither_format_is_not_an_object() {
        assert!(read(b"function f() {}\n").unwrap().is_none());
        assert!(read(&[0xff, 0xfe, 0x00, 0x01]).unwrap().is_none());
    }

    #[test]
    fn pure_binary_object_starts_with_magic_and_carries_synthesized_meta() {
        let object = object(AllocatorProvider::Unknown);
        assert!(
            object.starts_with(&crate::object::MAGIC),
            "{:?}",
            &object[..8]
        );
        assert!(crate::object::is_object(&object));
        let items = read(&object).unwrap().unwrap();
        assert!(items[0].js.is_empty());
        assert_eq!(items[0].crate_name, "crate");
        let summary = items[0].jir.summary().unwrap();
        assert_eq!(summary.key.link_name, "f");
        assert_eq!(summary.key.item, None);
        assert!(!summary.is_available());
        assert_eq!(summary.deps, Vec::<JsName>::new());
    }

    #[test]
    fn a_jir_body_round_trips_and_is_decoded_lazily() {
        let mut interns = Interns::new();
        let (body, origins) = crate::item::tests::jir::sample(&mut interns);
        let item = JsItem::new_jir(
            JsName::new("f".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate::f".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: body.clone(),
                origins: origins.clone(),
            }),
        );
        let bytes = write_object(
            &[item],
            "crate",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        let mut items = read(&bytes).unwrap().unwrap();
        let item = &mut items[0];
        assert!(item.js.is_empty(), "JIR items carry no baseline JS stub");
        let summary = item.jir.summary().unwrap();
        assert!(summary.is_available());
        assert_eq!(summary.key.item, Some(body.item()));
        assert!(summary.body_hash().is_some());
        assert!(summary.physical().is_some());
        assert!(summary.thin().is_some());
        assert!(item.jir.has_body());
        assert!(item.jir.body().is_none(), "not decoded until asked");
        assert_eq!(item.jir.decode(), Ok(true));
        assert_eq!(item.jir.body(), Some(&body));
        assert_eq!(item.jir.origins(), Some(&origins));
        assert_eq!(item.jir.decode(), Ok(true), "idempotent");

        let mut duplicate = item.clone();
        let physical = item
            .jir
            .summary()
            .and_then(ItemSummary::physical)
            .cloned()
            .expect("a physical summary");
        item.merge_physical_summary(&duplicate);
        assert_eq!(
            item.jir.summary().and_then(ItemSummary::physical),
            Some(&physical),
            "equal duplicate summaries survive"
        );
        duplicate
            .jir
            .summary_mut()
            .and_then(ItemSummary::physical_mut)
            .expect("a physical summary")
            .format += 1;
        item.merge_physical_summary(&duplicate);
        assert!(
            item.jir
                .summary()
                .is_some_and(|summary| summary.physical().is_none()),
            "disagreement declines canonically"
        );

        let thin = item
            .jir
            .summary()
            .and_then(ItemSummary::thin)
            .cloned()
            .expect("a thin summary");
        item.merge_thin_summary(&duplicate);
        assert_eq!(
            item.jir.summary().and_then(ItemSummary::thin),
            Some(&thin),
            "equal duplicate thin summaries survive"
        );
        duplicate
            .jir
            .summary_mut()
            .and_then(ItemSummary::thin_mut)
            .expect("a thin summary")
            .format += 1;
        item.merge_thin_summary(&duplicate);
        assert!(
            item.jir
                .summary()
                .is_some_and(|summary| summary.thin().is_none()),
            "thin summary disagreement fails closed"
        );
    }

    #[test]
    fn decode_with_origins_skips_s5_until_origins_are_requested() {
        let mut interns = Interns::new();
        let (body, origins) = crate::item::tests::jir::sample(&mut interns);
        let item = JsItem::new_jir(
            JsName::new("f".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate::f".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: body.clone(),
                origins: origins.clone(),
            }),
        );
        let bytes = write_object(
            &[item],
            "crate",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        let read_obj = read_object(&bytes).unwrap().unwrap();
        assert_eq!(read_obj.header.codec, default_object_codec());
        let mut items = read_obj.items;
        let jir = &mut items[0].jir;

        assert_eq!(jir.decode_with_origins(false), Ok(true));
        assert_eq!(jir.body(), Some(&body));
        assert_eq!(jir.origins(), None);
        // Repeated body-only request is idempotent.
        assert_eq!(jir.decode_with_origins(false), Ok(true));
        assert_eq!(jir.origins(), None);

        // Requesting origins later loads S5 cleanly without dropping the body.
        assert_eq!(jir.decode_with_origins(true), Ok(true));
        assert_eq!(jir.body(), Some(&body));
        assert_eq!(jir.origins(), Some(&origins));
    }

    #[test]
    fn object_codec_selection_honors_override_names() {
        assert_eq!(parse_object_codec(None), Codec::Lz4);
        assert_eq!(parse_object_codec(Some("lz4")), Codec::Lz4);
        assert_eq!(parse_object_codec(Some("deflate")), Codec::Deflate);
        assert_eq!(parse_object_codec(Some("none")), Codec::None);
        assert_eq!(parse_object_codec(Some("unknown")), Codec::Lz4);
    }

    #[test]
    fn ser_zombie_round_trips_all_variants() {
        let item = JsItem::new_synthesized(
            JsName::new("z".to_owned()),
            ItemKind::Static,
            SynthesizedItem::GlobalAsmPoison {
                message: "poison".to_owned(),
            },
            BTreeSet::new(),
            vec![
                Zombie {
                    loc: "a.rs:1:1".to_owned(),
                    message: "u".to_owned(),
                    span: None,
                    kind: ZombieKind::Unsupported,
                },
                Zombie {
                    loc: "a.rs:2:1".to_owned(),
                    message: "c".to_owned(),
                    span: None,
                    kind: ZombieKind::Constant,
                },
                Zombie {
                    loc: "a.rs:3:1".to_owned(),
                    message: "i".to_owned(),
                    span: None,
                    kind: ZombieKind::Internal,
                },
            ],
            Linkage::internal(),
            "crate::z".to_owned(),
        );
        let bytes = write(&[item]);
        let items = read(&bytes).unwrap().unwrap();
        let kinds: Vec<_> = items[0].zombies.iter().map(|z| z.kind).collect();
        assert_eq!(
            kinds,
            vec![
                ZombieKind::Unsupported,
                ZombieKind::Constant,
                ZombieKind::Internal
            ]
        );
    }

    #[test]
    fn emit_args_ignore_link_only_flags_and_keep_unknown_profiles() {
        let args: Vec<String> = [
            "js-minify=on",
            "js-root=main",
            "js-opt=on",
            "js-minify=locals",
            "js-chunk=a:b",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        assert_eq!(normalized_emit_args(&args), "");
        assert_eq!(normalized_emit_args(&[]), "");

        for profile in [
            "dev",
            "release",
            "release-fast",
            "fast-release",
            "release-speed",
            "release-size",
        ] {
            let args = [
                "js-minify=off".to_owned(),
                format!("js-profile={profile}"),
                "js-opt=on".to_owned(),
                "js-opt-passes=sroa".to_owned(),
                "js-ecma-target=2018".to_owned(),
            ];
            assert_eq!(normalized_emit_args(&args), "", "{profile}");
        }

        let unknown = ["js-profile=future".to_owned()];
        assert_eq!(normalized_emit_args(&unknown), "js-profile=future");
    }

    #[test]
    fn identical_duplicates_union_optimizer_metadata_canonically() {
        let mut first = link_item("z-pass");
        first.optimization.apply("future-poller");
        let mut forward = first.clone();
        let mut second = link_item("a-pass");
        second.optimization.apply("ast-dce");
        let mut reverse = second.clone();

        forward.merge_duplicate_metadata(&second);
        reverse.merge_duplicate_metadata(&first);

        assert_eq!(forward.optimization, reverse.optimization);
        assert_eq!(forward.optimization.selections.len(), 2);
        assert_eq!(forward.optimization.selections[0].pass, "a-pass");
        assert_eq!(forward.optimization.selections[1].pass, "z-pass");
        assert_eq!(
            forward.optimization.applied,
            BTreeSet::from(["ast-dce".to_owned(), "future-poller".to_owned()])
        );
    }

    #[test]
    fn identical_duplicates_retain_and_deduplicate_rejected_source_candidates() {
        let mut first = link_item("shared-pass");
        first.optimization.misses.push(
            OptimizationMiss::new("z-pass", "z reason").at_source("src/lib.rs", "src/lib.rs:9:5"),
        );
        let mut second = link_item("shared-pass");
        second.optimization.misses.push(
            OptimizationMiss::new("a-pass", "a reason").at_source("src/lib.rs", "src/lib.rs:9:5"),
        );

        let mut forward = first.clone();
        forward.merge_duplicate_metadata(&second);
        forward.merge_duplicate_metadata(&second);
        let mut reverse = second.clone();
        reverse.merge_duplicate_metadata(&first);

        assert_eq!(forward.optimization, reverse.optimization);
        assert_eq!(forward.optimization.selections.len(), 1);
        assert_eq!(forward.optimization.misses.len(), 2);
        assert_eq!(forward.optimization.misses[0].pass, "a-pass");
        assert_eq!(forward.optimization.misses[1].pass, "z-pass");
    }

    #[test]
    fn js_name_borrows_str_and_synthesized_items_round_trip() {
        let mut map = BTreeMap::new();
        map.insert(JsName::new("alpha".to_owned()), 1u32);
        assert_eq!(map.get("alpha"), Some(&1));
        let name = JsName::new("beta".to_owned());
        let s: &str = name.as_ref();
        assert_eq!(s, "beta");

        let synth = SynthesizedItem::ExternImport {
            exported_name: "foo".to_owned(),
            module: "./mod.js".to_owned(),
        };
        let item = JsItem::new_synthesized(
            JsName::new("f".to_owned()),
            ItemKind::Import,
            synth.clone(),
            BTreeSet::from([JsName::new("f".to_owned()), JsName::new("g".to_owned())]),
            Vec::new(),
            Linkage::fixed(JsName::new("f".to_owned())),
            "./mod.js".to_owned(),
        );
        assert_eq!(item.refs, BTreeSet::from([JsName::new("g".to_owned())]));
        let bytes = write(&[item]);
        let items = read(&bytes).unwrap().unwrap();
        assert_eq!(items[0].synthesized, Some(synth));
        assert!(items[0].js.is_empty());
    }

    /// A hand-built JIR body for the object tests: `fn f(x: i32) -> i32 { x + 1 }`.
    pub mod jir {
        use crate::jir::interns::Interns;
        use crate::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use crate::jir::semantic::*;
        use crate::jir::types::*;

        const I32: TypeId = TypeId(3);

        fn i32_descriptor() -> TypeDescriptor {
            TypeDescriptor {
                id: I32,
                name: None,
                kind: TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    int: Some(IntFacts {
                        signed: true,
                        width: IntWidth::W32,
                    }),
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: I32,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        }

        fn place(local: u32) -> Place {
            Place {
                local: LocalId(local),
                projection: Vec::new(),
                ty: I32,
            }
        }

        pub fn sample(interns: &mut Interns) -> (Body, OriginTable) {
            use crate::index_vec::IndexVec;
            interns.intern_type(i32_descriptor());
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 7,
                    },
                    instantiation: 7,
                },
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
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: I32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: I32,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: place(0),
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: Operand {
                                    ty: I32,
                                    kind: OperandKind::Copy(place(1)),
                                },
                                right: Operand {
                                    ty: I32,
                                    kind: OperandKind::Constant(Constant::Scalar {
                                        bits: 1,
                                        bytes: 4,
                                    }),
                                },
                            },
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
            });
            let origins = OriginTable {
                origins: IndexVec::from(vec![Origin {
                    kind: OriginKind::Statement,
                    source: None,
                    local_name: None,
                    inline_stack: Vec::new(),
                }]),
                statements: vec![OriginId(0)],
                terminators: IndexVec::from(vec![OriginId(0)]),
                locals: IndexVec::from(vec![OriginId(0), OriginId(0)]),
                item_path: interns.intern_str("crate::f"),
                root: None,
            };
            (body, origins)
        }
    }
}
