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
//! A codegen unit's "object file" uses [`crate::object`] (format [`FORMAT_VERSION`]): the
//! concatenated printed JavaScript of its items — the **text section** — followed by a binary
//! member holding the crate-scope interns (S1), the eagerly read summary index (S2), the
//! content-addressed JIR bodies (S3), this module's baseline records (S4: zombies, debug path,
//! source map, TypeScript signature, optimization info, allocator provider), the origin tables
//! (S5), and the captured source texts (S7). Every item's summary stores the byte range of its
//! JavaScript **into the text section** rather than a second copy of the text, which keeps the
//! member small and makes splicing at link time a slice. Spans do not survive serialization (they
//! are meaningless in another compilation session), so every zombie carries a location string
//! rendered when it was recorded.
//!
//! The format is versioned because postcard is not self describing: a table written in an older
//! shape does not fail to parse, it parses into something else, and the program that comes out is
//! wrong rather than rejected. The version turns that into a diagnostic naming the rebuild that
//! fixes it.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::jir::codec::Codec;
use crate::jir::hash::HashAlgorithm;
use serde::{Deserialize, Serialize};

use crate::opts::StrRepr;

pub use crate::ident::JsName;
pub use crate::jir::hash::Hash128;
pub use crate::jir::interns::Interns;
pub use crate::jir::origin::OriginTable;
pub use crate::jir::semantic::Body;
pub use crate::jir::summary::{ItemSummary, SemanticKey, SummaryPayload};
pub use crate::jir::Decline;
pub use crate::object::{
    ChunkTarget, Header, ItemInput, ItemInputBody, ItemKind, ItemMap, Linkage, MapSegment, Object,
    ObjectError, ObjectTables, RawObject, SourceOrder, Writer, FORMAT_VERSION,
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
    "requires semantic cleanup lowering; baseline fallback would discard its cleanup paths";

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

/// The content payload of a [`JsItem`] during codegen.
///
/// Unifies the item's printed JavaScript text and its JIR-S state into one exhaustive enum so raw
/// synthesized items, encoded JIR items, and declined JIR items cannot drift out of sync.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum JsItemPayload {
    /// A synthesized or raw JavaScript item (allocator shims, extern imports, global-asm poison)
    /// with pre-formatted `js` text and no Rust JIR identity.
    Raw { js: String },
    /// An item carrying an encoded JIR-S body and origins, written to S3/S5.
    /// `fallback_js` is empty for production JIR items lowered at link time and may carry baseline
    /// JavaScript in fixtures/tests.
    JirEncoded {
        fallback_js: String,
        jir: Box<JirItem>,
    },
    /// The encoder declined this item; `item` keeps its stable identity when known so direct
    /// calls and function pointers still resolve to it.
    JirDeclined {
        fallback_js: String,
        item: Option<crate::jir::semantic::ItemId>,
        decline: Decline,
    },
}

impl From<JirItem> for JsItemPayload {
    fn from(jir: JirItem) -> Self {
        Self::JirEncoded {
            fallback_js: String::new(),
            jir: Box::new(jir),
        }
    }
}

impl JsItemPayload {
    /// Builds a raw/synthesized JavaScript item payload.
    pub fn raw(js: String) -> Self {
        Self::Raw { js }
    }

    /// Builds an encoded JIR-S payload with empty baseline fallback JavaScript.
    pub fn encoded(jir: JirItem) -> Self {
        Self::from(jir)
    }

    /// Builds a declined JIR-S payload with empty baseline fallback JavaScript.
    pub fn declined(item: Option<crate::jir::semantic::ItemId>, decline: Decline) -> Self {
        Self::JirDeclined {
            fallback_js: String::new(),
            item,
            decline,
        }
    }

    /// The pre-formatted JavaScript text written to the object's text section (empty for ordinary
    /// JIR items).
    pub fn js(&self) -> &str {
        match self {
            Self::Raw { js }
            | Self::JirEncoded {
                fallback_js: js, ..
            }
            | Self::JirDeclined {
                fallback_js: js, ..
            } => js.as_str(),
        }
    }

    pub fn encoded_jir(&self) -> Option<&JirItem> {
        match self {
            Self::JirEncoded { jir, .. } => Some(jir),
            Self::Raw { .. } | Self::JirDeclined { .. } => None,
        }
    }

    pub fn item_id(&self) -> Option<crate::jir::semantic::ItemId> {
        match self {
            Self::JirEncoded { jir, .. } => Some(jir.body.item()),
            Self::JirDeclined { item, .. } => *item,
            Self::Raw { .. } => None,
        }
    }

    pub fn to_input_body(&self) -> ItemInputBody<'_> {
        match self {
            Self::JirEncoded { jir, .. } => ItemInputBody::Available {
                body: &jir.body,
                origins: &jir.origins,
            },
            Self::JirDeclined { decline, .. } => ItemInputBody::Unavailable(decline.clone()),
            Self::Raw { .. } => ItemInputBody::Unavailable(Decline::Encode(
                crate::jir::decline::EncodeDecline::Synthesized,
            )),
        }
    }
}

/// One named top level item, plus everything the link step needs to know about it.
pub struct JsItem {
    pub name: JsName,
    pub kind: ItemKind,
    /// The item's content payload (raw JS, encoded JIR-S, or declined JIR-S).
    pub payload: JsItemPayload,
    /// Every identifier this item references.
    pub refs: BTreeSet<JsName>,
    pub zombies: Vec<Zombie>,
    pub linkage: Linkage,
    /// The Rust def path, for comments and for `required by` chains.
    pub debug_path: String,
    /// Where this item has to be declared, for the kinds whose order is observable. `None` for
    /// everything else, which is ordered by dependency and then by name. See [`SourceOrder`].
    pub order: Option<SourceOrder>,
    /// The item's TypeScript signature, for `js-dts=on`. `Some` only for a function whose Rust
    /// signature and emitted parameter list agree; see the backend's `dts::signature`.
    pub dts: Option<crate::dts::Dts>,
    /// Decisions and rejected candidates collected by representation and lowering passes.
    pub optimization: OptimizationInfo,
    /// Allocator provider metadata carried on the allocator shim marker item.
    pub allocator_provider: AllocatorProvider,
}

/// A JIR-S body with its origin table, as the encoder produces it and the object stores it.
pub use crate::jir::JirItem;

impl JsItem {
    /// Builds a synthesized or raw JavaScript item (allocator shims, extern imports, poison items)
    /// with pre-formatted `js` text and explicit outgoing `refs`.
    pub fn new_raw(
        name: JsName,
        kind: ItemKind,
        js: String,
        mut refs: BTreeSet<JsName>,
        zombies: Vec<Zombie>,
        linkage: Linkage,
        debug_path: String,
    ) -> JsItem {
        refs.remove(&name);
        JsItem {
            name,
            kind,
            payload: JsItemPayload::Raw { js },
            refs,
            zombies,
            linkage,
            debug_path,
            order: None,
            dts: None,
            optimization: OptimizationInfo::default(),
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
            order: None,
            dts: None,
            optimization: OptimizationInfo::default(),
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

    /// Attaches an encoded [`JirItem`] while preserving any baseline fallback JavaScript text.
    pub fn with_jir(mut self, jir: JirItem) -> Self {
        let fallback_js = match self.payload {
            JsItemPayload::Raw { js }
            | JsItemPayload::JirEncoded {
                fallback_js: js, ..
            }
            | JsItemPayload::JirDeclined {
                fallback_js: js, ..
            } => js,
        };
        self.payload = JsItemPayload::JirEncoded {
            fallback_js,
            jir: Box::new(jir),
        };
        self
    }

    /// Attaches the TypeScript signature `js-dts=on` writes into the `.d.ts`.
    pub fn with_dts(mut self, dts: Option<crate::dts::Dts>) -> JsItem {
        self.dts = dts;
        self
    }

    /// Fixes where this item is declared relative to the others that carry one. See
    /// [`SourceOrder`].
    pub fn with_order(mut self, order: SourceOrder) -> JsItem {
        self.order = Some(order);
        self
    }

    /// Attaches allocator provider identity (set on `__rust_no_alloc_shim_is_unstable`).
    pub fn with_allocator_provider(mut self, provider: AllocatorProvider) -> Self {
        self.allocator_provider = provider;
        self
    }
}

/// Formats `item`'s text section entry, prepending a `// <debug_path>` line comment when
/// `comments` is enabled on a non-empty non-`Const` item.
fn format_item_text<'a>(item: &'a JsItem, comments: bool) -> Cow<'a, str> {
    let js = item.payload.js();
    if !comments || item.kind == ItemKind::Const || js.is_empty() {
        return Cow::Borrowed(js);
    }
    let mut out = String::with_capacity(item.debug_path.len() + js.len() + 4);
    out.push_str("// ");
    for ch in item.debug_path.chars() {
        out.push(if matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
            ' '
        } else {
            ch
        });
    }
    out.push('\n');
    out.push_str(js);
    Cow::Owned(out)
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

/// An item read back out of an object file: the same shape as a [`JsItem`], with the declaration
/// as already-printed text and the zombie spans flattened to strings.
#[derive(Clone, Debug)]
pub struct LinkItem {
    pub name: JsName,
    pub kind: ItemKind,
    /// The printed declaration, spliced verbatim into the output. Never re-parsed.
    pub js: String,
    pub refs: BTreeSet<JsName>,
    pub zombies: Vec<FlatZombie>,
    pub linkage: Linkage,
    pub debug_path: String,
    /// The Rust crate that emitted this item.
    pub crate_name: String,
    /// Where this item has to be declared, for the kinds whose order is observable. See
    /// [`SourceOrder`].
    pub order: Option<SourceOrder>,
    /// The source map entries for `js`, relative to its first line. Empty unless source maps were
    /// on when the object was written.
    pub map: ItemMap,
    /// The item's TypeScript signature, or `None` for one that has none.
    pub dts: Option<crate::dts::Dts>,
    /// Optimization metadata carried through rlibs into the final link.
    pub optimization: OptimizationInfo,
    /// Allocator provider metadata carried on the allocator shim marker item.
    pub allocator_provider: AllocatorProvider,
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

/// The JIR side of a [`LinkItem`]: what the summary index said about the item, a handle on the
/// object it came from, and the body once decoded.
///
/// The four legal lifecycle states are modeled directly as enum variants:
/// - [`LinkJir::Synthesized`]: synthesized at link time with no summary, object, or body.
/// - [`LinkJir::SummaryOnly`]: summary metadata without a backing object (e.g. unit tests or
///   synthetic metadata).
/// - [`LinkJir::Encoded`]: read from an object file; body is not decoded until
///   [`LinkJir::decode_for`] is called for reachable items.
/// - [`LinkJir::Decoded`]: body and origins verified and decoded for a specific [`StrRepr`].
///   Calling [`LinkJir::decode_for`] again with a different [`StrRepr`] re-decodes cleanly from
///   `object` instead of returning a stale body.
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
    /// Verified body (and optionally origins) decoded for `str_repr`.
    Decoded {
        summary: Box<ItemSummary>,
        object: Option<Arc<Object>>,
        linked_interns: Option<Arc<Interns>>,
        body: Box<Body>,
        origins: Option<Box<OriginTable>>,
        str_repr: StrRepr,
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
        str_repr: StrRepr,
    ) -> LinkJir {
        LinkJir::Decoded {
            summary: Box::new(summary),
            object: None,
            linked_interns: Some(interns),
            body: Box::new(body),
            origins: Some(Box::new(origins)),
            str_repr,
        }
    }

    /// The item's summary index entry, if any (`None` for [`LinkJir::Synthesized`]).
    pub fn summary(&self) -> Option<&ItemSummary> {
        match self {
            LinkJir::Synthesized => None,
            LinkJir::SummaryOnly { summary, .. }
            | LinkJir::Encoded { summary, .. }
            | LinkJir::Decoded { summary, .. } => Some(summary),
        }
    }

    /// Mutably borrows the item's summary index entry, if any.
    pub fn summary_mut(&mut self) -> Option<&mut ItemSummary> {
        match self {
            LinkJir::Synthesized => None,
            LinkJir::SummaryOnly { summary, .. }
            | LinkJir::Encoded { summary, .. }
            | LinkJir::Decoded { summary, .. } => Some(summary),
        }
    }

    /// Replaces the item's summary, returning the previous one when present.
    pub fn replace_summary(&mut self, next: ItemSummary) -> Option<ItemSummary> {
        self.summary_mut().map(|slot| std::mem::replace(slot, next))
    }

    /// The decoded body, once [`LinkJir::decode_for`] has succeeded.
    pub fn body(&self) -> Option<&Body> {
        match self {
            LinkJir::Decoded { body, .. } => Some(body),
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::Encoded { .. } => None,
        }
    }

    /// Mutably borrows the decoded body, if decoded.
    pub fn body_mut(&mut self) -> Option<&mut Body> {
        match self {
            LinkJir::Decoded { body, .. } => Some(body),
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::Encoded { .. } => None,
        }
    }

    /// Replaces the decoded body, returning the previous one when decoded.
    pub fn replace_body(&mut self, next: Body) -> Option<Body> {
        self.body_mut().map(|slot| std::mem::replace(slot, next))
    }

    /// The decoded origin table, once decoded with origins enabled.
    pub fn origins(&self) -> Option<&OriginTable> {
        match self {
            LinkJir::Decoded { origins, .. } => origins.as_deref(),
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::Encoded { .. } => None,
        }
    }

    /// Mutably borrows the decoded origin table, if decoded with origins enabled.
    pub fn origins_mut(&mut self) -> Option<&mut OriginTable> {
        match self {
            LinkJir::Decoded { origins, .. } => origins.as_deref_mut(),
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::Encoded { .. } => None,
        }
    }

    /// Replaces the decoded origin table, returning the previous one when decoded with origins.
    pub fn replace_origins(&mut self, next: OriginTable) -> Option<OriginTable> {
        match self {
            LinkJir::Decoded { origins, .. } => origins.replace(Box::new(next)).map(|prev| *prev),
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::Encoded { .. } => None,
        }
    }

    /// The [`StrRepr`] this body was decoded for, when [`LinkJir::Decoded`].
    pub const fn str_repr(&self) -> Option<StrRepr> {
        match self {
            LinkJir::Decoded { str_repr, .. } => Some(*str_repr),
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } | LinkJir::Encoded { .. } => None,
        }
    }

    /// Whether the item holds a body, decoded or still encoded in its object.
    pub fn has_body(&self) -> bool {
        match self {
            LinkJir::Synthesized => false,
            LinkJir::SummaryOnly { summary, .. } | LinkJir::Encoded { summary, .. } => {
                summary.has_body()
            }
            LinkJir::Decoded { .. } => true,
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
            LinkJir::Encoded { object, .. } => Some(&object.header),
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
            | LinkJir::Decoded { linked_interns, .. } => {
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
            | LinkJir::Decoded { linked_interns, .. } => linked_interns.replace(interns),
        }
    }

    /// Inflates, decodes, and verifies the body (and optionally origins) for `str_repr`.
    ///
    /// Returns `Ok(false)` for an item that has no body. When `load_origins` is `false`, section
    /// S5 (`OriginTable`) is not decompressed or decoded and [`LinkJir::origins`] returns `None`.
    /// Idempotent when already decoded for the same `str_repr` (and origins, if requested); if
    /// already decoded for a *different* `str_repr` or missing requested origins, re-decodes
    /// cleanly from the backing `Object` (or returns `Err` when no backing `Object` exists).
    pub fn decode_for_with_origins(
        &mut self,
        str_repr: StrRepr,
        load_origins: bool,
    ) -> Result<bool, String> {
        match self {
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } => Ok(false),
            LinkJir::Decoded {
                summary,
                object,
                body,
                origins,
                str_repr: prev,
                ..
            } => {
                if *prev == str_repr {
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
                    return Ok(true);
                }
                let Some(obj) = object.as_ref() else {
                    return Err(format!(
                        "cannot re-decode synthetic item `{}` from str_repr `{}` to `{}` without a backing object",
                        summary.key.link_name,
                        prev.as_str(),
                        str_repr.as_str(),
                    ));
                };
                if load_origins {
                    match obj.decode_verified(summary) {
                        Ok(Some((mut fresh_body, fresh_origins))) => {
                            if str_repr != StrRepr::Bytes {
                                fresh_body.forget_str_calls();
                            }
                            **body = fresh_body;
                            *origins = Some(Box::new(fresh_origins));
                            *prev = str_repr;
                            Ok(true)
                        }
                        Ok(None) => Err(format!(
                            "backing object for `{}` no longer carries a body on re-decode",
                            summary.key.link_name,
                        )),
                        Err(err) => Err(err.to_string()),
                    }
                } else {
                    match obj.decode_verified_body_only(summary) {
                        Ok(Some(mut fresh_body)) => {
                            if str_repr != StrRepr::Bytes {
                                fresh_body.forget_str_calls();
                            }
                            **body = fresh_body;
                            *origins = None;
                            *prev = str_repr;
                            Ok(true)
                        }
                        Ok(None) => Err(format!(
                            "backing object for `{}` no longer carries a body on re-decode",
                            summary.key.link_name,
                        )),
                        Err(err) => Err(err.to_string()),
                    }
                }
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
                    Ok(Some((mut body, origins))) => {
                        if str_repr != StrRepr::Bytes {
                            body.forget_str_calls();
                        }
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
                            str_repr,
                        };
                        Ok(true)
                    }
                    Ok(None) => Ok(false),
                    Err(err) => Err(err.to_string()),
                }
            }
        }
    }

    /// Inflates, decodes, and verifies the body and origins for `str_repr`.
    ///
    /// Returns `Ok(false)` for an item that has no body. Idempotent when already decoded for the
    /// same `str_repr`; if already decoded for a *different* `str_repr`, re-decodes cleanly from
    /// the backing `Object` (or returns `Err` when no backing `Object` exists).
    pub fn decode_for(&mut self, str_repr: StrRepr) -> Result<bool, String> {
        self.decode_for_with_origins(str_repr, true)
    }

    /// Inflates, decodes and verifies the body and origins using [`StrRepr::Bytes`]. Returns
    /// whether a body was decoded: `Ok(false)` for an item that has none. Idempotent.
    pub fn decode(&mut self) -> Result<bool, String> {
        self.decode_for(StrRepr::Bytes)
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

/// The per-item S4 record: metadata beyond the summary index and the text itself.
#[derive(Serialize, Deserialize)]
struct SerBaseline {
    zombies: Vec<SerZombie>,
    debug_path: String,
    map: ItemMap,
    dts: Option<crate::dts::Dts>,
    optimization: OptimizationInfo,
    allocator_provider: AllocatorProvider,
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

/// Renders a codegen unit's items as an object file: the printed JavaScript, then the member.
pub fn write_object(
    prologue: &str,
    items: &[JsItem],
    comments: bool,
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
    let mut writer = Writer::new(header, prologue, interns);
    let mut baseline = Vec::with_capacity(items.len());
    for item in items {
        let js = format_item_text(item, comments);
        let deps: Vec<JsName> = item.refs.iter().cloned().collect();
        debug_assert!(deps.windows(2).all(|pair| pair[0] < pair[1]));
        writer.push_item(
            &js,
            ItemInput {
                key: SemanticKey {
                    link_name: item.name.clone(),
                    item: item.payload.item_id(),
                },
                body: item.payload.to_input_body(),
                deps,
                kind: item.kind,
                linkage: item.linkage.clone(),
                order: item.order.clone(),
                dts: item.dts.is_some(),
            },
        );
        baseline.push(SerBaseline {
            zombies: item.zombies.iter().map(SerZombie::from).collect(),
            debug_path: item.debug_path.clone(),
            map: ItemMap::default(),
            dts: item.dts.clone(),
            optimization: item.optimization.clone(),
            allocator_provider: item.allocator_provider,
        });
    }
    let baseline = postcard::to_allocvec(&baseline).expect("S4 records are always serializable");
    writer.finish(&baseline, sources)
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

/// Reads an object file's items back, slicing each declaration out of the text section.
///
/// Returns `Ok(None)` for bytes without an object trailer — an object some other backend wrote,
/// rustc metadata, or one of ours that was already pruned down to a finished program. An object
/// this backend cannot read is an error rather than a `None`: dropping every item of a stale rlib
/// on the floor would report itself as a program missing half of `core`.
///
/// Bodies are **not** decoded here; see [`LinkJir`].
pub fn read_object(bytes: &[u8]) -> Result<Option<ReadObject>, String> {
    if !crate::object::is_object(bytes) {
        return Ok(None);
    }
    let object = crate::object::read(bytes)
        .map_err(|err| err.to_string())?
        .expect("a trailer was found");
    decode_object(object).map(Some)
}

fn decode_object(raw: RawObject) -> Result<ReadObject, String> {
    let (object, tables) = raw.into_parts();
    let baseline: Vec<SerBaseline> = postcard::from_bytes(&tables.baseline)
        .map_err(|err| format!("corrupt rcgjs baseline section (postcard: {err})"))?;
    if baseline.len() != tables.summaries.len() {
        return Err(format!(
            "corrupt rcgjs object: {} summaries, {} baseline records",
            tables.summaries.len(),
            baseline.len(),
        ));
    }

    let mut texts = Vec::with_capacity(tables.summaries.len());
    for summary in &tables.summaries {
        texts.push(
            tables
                .text_of(summary)
                .map_err(|err| err.to_string())?
                .to_owned(),
        );
    }
    let crate_name = object.header.crate_name.clone();
    let header = object.header.clone();
    let object = Arc::new(object);

    let mut items = Vec::with_capacity(tables.summaries.len());
    for ((summary, js), record) in tables.summaries.into_iter().zip(texts).zip(baseline) {
        let name = summary.key.link_name.clone();
        let zombies: Vec<FlatZombie> = record.zombies.into_iter().map(FlatZombie::from).collect();
        items.push(LinkItem {
            name,
            kind: summary.kind,
            js,
            refs: summary.deps.iter().cloned().collect(),
            zombies,
            linkage: summary.linkage.clone(),
            debug_path: record.debug_path,
            crate_name: crate_name.clone(),
            order: summary.order.clone(),
            map: record.map,
            dts: record.dts,
            optimization: record.optimization,
            allocator_provider: record.allocator_provider,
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
            order: None,
            map: ItemMap::default(),
            dts: None,
            optimization,
            allocator_provider: AllocatorProvider::Unknown,
            jir: Default::default(),
        }
    }

    fn write(items: &[JsItem]) -> Vec<u8> {
        write_object(
            "",
            items,
            false,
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
        let item = JsItem::new_raw(
            JsName::new("f".to_owned()),
            ItemKind::Fn,
            "function f() {}\n".to_owned(),
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate::f".to_owned(),
        )
        .with_allocator_provider(provider);
        write(&[item])
    }

    #[test]
    fn allocator_provider_round_trips_without_changing_program_bytes() {
        let first = object(AllocatorProvider::Default);
        let second = object(AllocatorProvider::Custom);
        assert_ne!(first, second);

        let first = read(&first).unwrap().unwrap();
        let second = read(&second).unwrap().unwrap();
        assert_eq!(first[0].allocator_provider, AllocatorProvider::Default);
        assert_eq!(second[0].allocator_provider, AllocatorProvider::Custom);
        let first_refs = first.iter().collect::<Vec<_>>();
        let second_refs = second.iter().collect::<Vec<_>>();
        assert_eq!(
            write_program("", &first_refs).0,
            write_program("", &second_refs).0
        );
    }

    #[test]
    fn object_reader_rejects_a_stale_format_with_the_rebuild_note() {
        let mut object = object(AllocatorProvider::Unknown);
        let at = object.len() - 10;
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
    fn the_object_starts_with_the_printed_text_and_ends_with_the_trailer() {
        let object = object(AllocatorProvider::Unknown);
        assert!(object.starts_with(b"function f() {"), "{:?}", &object[..20]);
        assert!(crate::object::is_object(&object));
        let items = read(&object).unwrap().unwrap();
        assert_eq!(items[0].js, "function f() {}\n");
        assert_eq!(items[0].crate_name, "crate");
        let summary = items[0].jir.summary().unwrap();
        assert_eq!(summary.key.link_name, "f");
        assert_eq!(summary.key.item, None);
        assert!(!summary.is_available());
        assert_eq!(summary.estimated_bytes, 16);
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
            "",
            &[item],
            false,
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
        assert_eq!(item.jir.str_repr(), Some(StrRepr::Bytes));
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
    fn decode_for_redecodes_on_str_repr_mismatch_and_errors_without_object() {
        use crate::jir::semantic::{
            Call, CallSemantic, Callee, DirectItemRef, Place, Terminator, Unwind,
        };
        use crate::jir::CallerLocation;

        let mut interns = Interns::new();
        let (mut body, origins) = crate::item::tests::jir::sample(&mut interns);
        let str_callee = interns.intern_str("core$str$len$h1");
        let item_id = body.item();
        let str_ty = body.as_fn().unwrap().signature.result;
        if let Some(func) = body.as_fn_mut() {
            func.blocks[crate::jir::semantic::BlockId(0)].terminator = Terminator::Call(Call {
                callee: Callee::Direct(DirectItemRef {
                    item: item_id,
                    link_name: str_callee,
                }),
                semantic: CallSemantic::Standard(crate::jir::semantic::StandardOperation::StrLen),
                arguments: Vec::new(),
                destination: Place {
                    local: crate::jir::semantic::LocalId(0),
                    projection: Vec::new(),
                    ty: str_ty,
                },
                target: None,
                unwind: Unwind::Continue,
                track_caller: CallerLocation::None,
            });
        }

        let item = JsItem::new_jir(
            JsName::new("str_fn".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate::str_fn".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: body.clone(),
                origins: origins.clone(),
            }),
        );
        let bytes = write_object(
            "",
            &[item],
            false,
            "crate",
            &ObjectIdentity::default(),
            interns.clone(),
            &BTreeMap::new(),
        );
        let mut items = read(&bytes).unwrap().unwrap();
        let jir = &mut items[0].jir;

        // First decode with Utf16 strips StrLen via `forget_str_calls()`.
        assert_eq!(jir.decode_for(StrRepr::Utf16), Ok(true));
        assert_eq!(jir.str_repr(), Some(StrRepr::Utf16));
        let utf16_term = &jir.body().unwrap().function_blocks()[0].terminator;
        assert!(
            matches!(
                utf16_term,
                Terminator::Call(call) if call.semantic == CallSemantic::Ordinary
            ),
            "Utf16 decode forgets StrLen semantic"
        );

        // Re-decoding with Bytes MUST re-decode from the object rather than returning stale Utf16!
        assert_eq!(jir.decode_for(StrRepr::Bytes), Ok(true));
        assert_eq!(jir.str_repr(), Some(StrRepr::Bytes));
        let bytes_term = &jir.body().unwrap().function_blocks()[0].terminator;
        assert!(
            matches!(
                bytes_term,
                Terminator::Call(call)
                    if call.semantic
                        == CallSemantic::Standard(crate::jir::semantic::StandardOperation::StrLen)
            ),
            "Bytes re-decode restores StrLen semantic from the object"
        );

        // A synthetic Decoded LinkJir with no backing Object returns an explicit error on mismatch.
        let mut synthetic = LinkJir::from_decoded(
            ItemSummary::synthetic_available(JsName::new("syn".to_owned()), Some(item_id)),
            body,
            origins,
            Arc::new(interns),
            StrRepr::Utf16,
        );
        assert_eq!(synthetic.decode_for(StrRepr::Utf16), Ok(true));
        let err = synthetic.decode_for(StrRepr::Bytes).unwrap_err();
        assert!(err.contains("without a backing object"), "{err}");
    }

    #[test]
    fn decode_for_with_origins_skips_s5_until_origins_are_requested() {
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
            "",
            &[item],
            false,
            "crate",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        let read_obj = read_object(&bytes).unwrap().unwrap();
        assert_eq!(read_obj.header.codec, default_object_codec());
        let mut items = read_obj.items;
        let jir = &mut items[0].jir;

        assert_eq!(jir.decode_for_with_origins(StrRepr::Bytes, false), Ok(true));
        assert_eq!(jir.body(), Some(&body));
        assert_eq!(jir.origins(), None);
        assert_eq!(jir.str_repr(), Some(StrRepr::Bytes));
        // Repeated body-only request is idempotent.
        assert_eq!(jir.decode_for_with_origins(StrRepr::Bytes, false), Ok(true));
        assert_eq!(jir.origins(), None);

        // Requesting origins later loads S5 cleanly without dropping the body.
        assert_eq!(jir.decode_for_with_origins(StrRepr::Bytes, true), Ok(true));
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
        let item = JsItem::new_raw(
            JsName::new("z".to_owned()),
            ItemKind::Fn,
            "function z() {}\n".to_owned(),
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
    fn emit_args_are_normalized_by_key_with_the_last_value_winning() {
        let args: Vec<String> = [
            "js-names=mangled",
            "js-minify=on",
            "js-root=main",
            "js-opt=on",
            "js-names=readable",
            "js-minify=locals",
            "js-scoped-lets",
            "js-chunk=a:b",
            "js-cleanup=off",
            "js-cleanup=on",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        assert_eq!(normalized_emit_args(&args), "js-names=readable");
        assert_eq!(normalized_emit_args(&[]), "");
    }

    #[test]
    fn emit_args_expand_profiles_before_explicit_overrides() {
        for profile in [
            "dev",
            "release",
            "release-speed",
            "release-size",
            "release-balanced",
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

        let with_names = [
            "js-profile=release-speed".to_owned(),
            "js-names=mangled".to_owned(),
        ];
        assert_eq!(normalized_emit_args(&with_names), "js-names=mangled");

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
    fn js_name_borrows_str_and_raw_items_format_optional_comments() {
        let mut map = BTreeMap::new();
        map.insert(JsName::new("alpha".to_owned()), 1u32);
        assert_eq!(map.get("alpha"), Some(&1));
        let name = JsName::new("beta".to_owned());
        let s: &str = name.as_ref();
        assert_eq!(s, "beta");

        let item = JsItem::new_raw(
            JsName::new("f".to_owned()),
            ItemKind::Fn,
            "function f() {\n  return 1;\n}\n".to_owned(),
            BTreeSet::from([JsName::new("f".to_owned()), JsName::new("g".to_owned())]),
            Vec::new(),
            Linkage::internal(),
            "crate::f".to_owned(),
        );
        assert_eq!(item.refs, BTreeSet::from([JsName::new("g".to_owned())]));
        let with_comment = write_object(
            "",
            std::slice::from_ref(&item),
            true,
            "crate",
            &ObjectIdentity::default(),
            Interns::new(),
            &BTreeMap::new(),
        );
        let read_with = read(&with_comment).unwrap().unwrap();
        assert_eq!(
            read_with[0].js,
            "// crate::f\nfunction f() {\n  return 1;\n}\n"
        );
        let without_comment = write_object(
            "",
            std::slice::from_ref(&item),
            false,
            "crate",
            &ObjectIdentity::default(),
            Interns::new(),
            &BTreeMap::new(),
        );
        let read_without = read(&without_comment).unwrap().unwrap();
        assert_eq!(read_without[0].js, "function f() {\n  return 1;\n}\n");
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
