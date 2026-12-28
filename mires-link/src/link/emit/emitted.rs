//! Post-lowering JIR-free [`EmittedItem`], [`Unit`], [`UnitDest`], [`PrintedUnit`], and
//! byte-balanced parallel item chunking helpers.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use mires_jsast::artifact::Artifact;

use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};

/// Explicit named re-exports emitted on a mixed RSC primary barrel pointing at its synthesized
/// client boundary chunk (never `export *`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in super::super) struct ClientReexport {
    /// Relative sibling specifier, e.g. `"./my_crate.client.mjs"`.
    pub(in super::super) specifier: String,
    /// Sorted public named exports to re-export explicitly (`export { A, B } from "...";`).
    pub(in super::super) named: BTreeSet<String>,
    /// Whether to emit `export { default } from "...";`.
    pub(in super::super) default: bool,
}

/// Where a printed [`Unit`] is written.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in super::super) enum UnitDest {
    /// Emitted directly to stdout (no path to anchor `.map`/`.d.ts` sidecars or manifest binding).
    Stdout,
    /// Entry unit written to a file on disk (emits public exports, classes, and `.d.ts` sidecars).
    File(PathBuf),
    /// Entry unit written to a file on disk classified as a React Client Component boundary under
    /// `--rsc-split`: emits `"use client";\n` (with shifted source map), public exports, classes,
    /// and its own `.d.ts` sidecar.
    ClientEntryFile(PathBuf),
    /// Mixed RSC primary barrel written to a file on disk: emits public exports, classes,
    /// explicit named re-exports from its synthesized client boundary chunk, and unified `.d.ts`.
    RscBarrelFile {
        path: PathBuf,
        client_reexport: ClientReexport,
    },
    /// Synthesized RSC client boundary chunk written to a file on disk: emits `"use client";\n`,
    /// public exports, and classes, omitting a separate `.d.ts` sidecar because the primary barrel
    /// owns the unified declaration file.
    ClientBoundaryFile(PathBuf),
    /// Shared internal chunk written to a file on disk: emits only cross-chunk `unit.exports`
    /// bindings, never public `#[js_export]` clauses, synthesized classes, or public `.d.ts` files.
    SharedFile(PathBuf),
}

impl UnitDest {
    pub(in super::super) fn from_opt_path(path: Option<&Path>) -> Self {
        match path {
            Some(path) => Self::File(path.to_path_buf()),
            None => Self::Stdout,
        }
    }

    pub(in super::super) fn path(&self) -> Option<&Path> {
        match self {
            Self::Stdout => None,
            Self::File(path)
            | Self::ClientEntryFile(path)
            | Self::RscBarrelFile { path, .. }
            | Self::ClientBoundaryFile(path)
            | Self::SharedFile(path) => Some(path.as_path()),
        }
    }

    pub(in super::super) const fn emits_public_exports(&self) -> bool {
        !matches!(self, Self::SharedFile(_))
    }

    pub(in super::super) const fn emits_dts(&self) -> bool {
        matches!(
            self,
            Self::File(_) | Self::ClientEntryFile(_) | Self::RscBarrelFile { .. }
        )
    }

    pub(in super::super) const fn leading_directive(&self) -> Option<&'static str> {
        match self {
            Self::ClientEntryFile(_) | Self::ClientBoundaryFile(_) => Some("\"use client\";\n"),
            Self::Stdout | Self::File(_) | Self::RscBarrelFile { .. } | Self::SharedFile(_) => None,
        }
    }

    pub(in super::super) const fn client_reexport(&self) -> Option<&ClientReexport> {
        match self {
            Self::RscBarrelFile {
                client_reexport, ..
            } => Some(client_reexport),
            Self::Stdout
            | Self::File(_)
            | Self::ClientEntryFile(_)
            | Self::ClientBoundaryFile(_)
            | Self::SharedFile(_) => None,
        }
    }
}

/// Post-lowering, JIR-free item representation used by emission, minification, class synthesis,
/// chunking, declarations, source maps, and `dev_esm`.
///
/// Structurally excludes JIR `Body`, `TypeTable`, `Interns`, `OriginTable`, backing `Object`, and
/// `ItemSummary`: transitioning `LinkItem -> EmittedItem` after lowering, facades, dedup, and
/// static layout drops all JIR payloads by construction.
#[derive(Clone, Debug)]
pub(crate) struct EmittedItem {
    pub(crate) name: JsName,
    pub(crate) kind: ItemKind,
    pub(crate) js: String,
    pub(crate) refs: BTreeSet<JsName>,
    pub(crate) linkage: Linkage,
    pub(crate) debug_path: String,
    pub(crate) crate_name: String,
    pub(crate) map: ItemMap,
    pub(crate) dts: Option<crate::dts::Dts>,
    /// Pre-extracted `summary.key.item` for [`super::root_identity`].
    pub(crate) root_item_id: Option<crate::jir::ItemId>,
    /// Pre-extracted `summary.abi().parameters` for `classes::extract_fn_arity`.
    pub(crate) fn_abi_params: Option<u16>,
    /// Whether this item originated from a JIR summary (`dev_esm` fast lexical scan path).
    pub(crate) has_jir_summary: bool,
    /// Pre-resolved CGU partition bucket from `CguPartitionMap`, if backed by a CGU object.
    pub(crate) cgu_bucket: Option<u32>,
    /// Precomputed lexical facts (carried from lowering / `PartitionCache`) so `link.print`,
    /// inline runtime preparation, artifact metadata scanning, and `dev_esm` skip re-lexing
    /// unchanged JS. Invalidated (`None`) whenever `js` is rewritten post-lowering.
    pub(crate) lex_facts: Option<crate::link::partition::cache::ItemLexFacts>,
}

impl EmittedItem {
    /// Consumes `item`, extracting only emit-relevant fields and returning its [`crate::item::LinkJir`]
    /// separately so bulk table conversions can drop JIR payloads in parallel.
    pub(crate) fn from_link_item_splitting_jir_with_facts(
        item: LinkItem,
        cgu_map: &super::super::partition::CguPartitionMap,
        lex_facts: Option<crate::link::partition::cache::ItemLexFacts>,
        cached_root_item_id: Option<crate::jir::ItemId>,
    ) -> (Self, crate::item::LinkJir) {
        let root_item_id = item
            .jir
            .summary()
            .and_then(|summary| summary.key.item)
            .or(cached_root_item_id);
        let fn_abi_params = item
            .jir
            .summary()
            .and_then(|summary| summary.abi())
            .map(|abi| abi.parameters);
        let has_jir_summary = item.jir.summary().is_some();
        let cgu_bucket = if cgu_map.is_empty() {
            None
        } else {
            super::super::partition::backing_object(&item.jir)
                .and_then(|obj| cgu_map.bucket_for_object(obj))
        };
        let emitted = Self {
            name: item.name,
            kind: item.kind,
            js: item.js,
            refs: item.refs,
            linkage: item.linkage,
            debug_path: item.debug_path,
            crate_name: item.crate_name,
            map: item.map,
            dts: item.dts,
            root_item_id,
            fn_abi_params,
            has_jir_summary,
            cgu_bucket,
            lex_facts,
        };
        (emitted, item.jir)
    }

    pub(crate) fn from_link_item(
        item: LinkItem,
        cgu_map: &super::super::partition::CguPartitionMap,
    ) -> Self {
        Self::from_link_item_splitting_jir_with_facts(item, cgu_map, None, None).0
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "convenience wrapper without precomputed lex facts used by unit tests"
        )
    )]
    pub(crate) fn from_link_item_ref(
        item: &LinkItem,
        cgu_map: &super::super::partition::CguPartitionMap,
    ) -> Self {
        Self::from_link_item_ref_with_facts(item, cgu_map, None, None)
    }

    pub(crate) fn from_link_item_ref_with_facts(
        item: &LinkItem,
        cgu_map: &super::super::partition::CguPartitionMap,
        lex_facts: Option<crate::link::partition::cache::ItemLexFacts>,
        cached_root_item_id: Option<crate::jir::ItemId>,
    ) -> Self {
        let root_item_id = item
            .jir
            .summary()
            .and_then(|summary| summary.key.item)
            .or(cached_root_item_id);
        let fn_abi_params = item
            .jir
            .summary()
            .and_then(|summary| summary.abi())
            .map(|abi| abi.parameters);
        let has_jir_summary = item.jir.summary().is_some();
        let cgu_bucket = if cgu_map.is_empty() {
            None
        } else {
            super::super::partition::backing_object(&item.jir)
                .and_then(|obj| cgu_map.bucket_for_object(obj))
        };
        Self {
            name: item.name.clone(),
            kind: item.kind,
            js: item.js.clone(),
            refs: item.refs.clone(),
            linkage: item.linkage.clone(),
            debug_path: item.debug_path.clone(),
            crate_name: item.crate_name.clone(),
            map: item.map.clone(),
            dts: item.dts.clone(),
            root_item_id,
            fn_abi_params,
            has_jir_summary,
            cgu_bucket,
            lex_facts,
        }
    }

    /// Creates a lightweight emit copy with rewritten JS and source map, invalidating
    /// precomputed [`ItemLexFacts`].
    pub(crate) fn with_rewritten_js(&self, js: String, map: ItemMap) -> Self {
        self.with_rewritten_js_and_lex_facts(js, map, None)
    }

    /// Creates a lightweight emit copy with rewritten JS and source map while preserving
    /// precomputed [`ItemLexFacts`] across lexical rewrites guaranteed not to alter `__rt.*`
    /// accesses, window-slot literals, signed byte views, bare `__rt` refs, or relative dynamic
    /// `import(...)` specifiers (such as top-level item renaming when `__rt` is never renamed).
    pub(crate) fn with_rewritten_js_preserving_lex_facts(&self, js: String, map: ItemMap) -> Self {
        self.with_rewritten_js_and_lex_facts(js, map, self.lex_facts.clone())
    }

    /// Creates a lightweight emit copy after rewriting all `__rt.<member>` calls into direct
    /// lexical runtime identifiers (valid only when `!has_bare_rt_ref`): clears all `__rt`-derived
    /// fields while preserving `has_rel_dyn_imports` and other non-`__rt` lexical facts so
    /// downstream metadata scanning avoids re-lexing the rewritten item.
    pub(super) fn with_rewritten_rt_member_calls(&self, js: String, map: ItemMap) -> Self {
        let lex_facts = self
            .lex_facts
            .as_ref()
            .map(Self::lex_facts_after_rt_member_rewrite);
        self.with_rewritten_js_and_lex_facts(js, map, lex_facts)
    }

    pub(super) fn lex_facts_after_rt_member_rewrite(
        facts: &crate::link::partition::cache::ItemLexFacts,
    ) -> crate::link::partition::cache::ItemLexFacts {
        use crate::link::partition::cache::{CachedLexFactsFlags, ItemLexFacts};

        let mut flags = facts.flags;
        flags.set(CachedLexFactsFlags::USES_RT, false);
        flags.set(CachedLexFactsFlags::HAS_COMPLEX_RT_REF, false);
        flags.set(CachedLexFactsFlags::MAY_USE_SIGNED_BYTE_VIEWS, false);
        ItemLexFacts {
            rt_members: Vec::new(),
            unknown_rt_members: Vec::new(),
            mutated_refs: Vec::new(),
            flags,
        }
    }

    fn with_rewritten_js_and_lex_facts(
        &self,
        js: String,
        map: ItemMap,
        lex_facts: Option<crate::link::partition::cache::ItemLexFacts>,
    ) -> Self {
        Self {
            name: self.name.clone(),
            kind: self.kind,
            js,
            refs: BTreeSet::new(),
            linkage: self.linkage.clone(),
            debug_path: self.debug_path.clone(),
            crate_name: self.crate_name.clone(),
            map,
            dts: None,
            root_item_id: self.root_item_id,
            fn_abi_params: self.fn_abi_params,
            has_jir_summary: self.has_jir_summary,
            cgu_bucket: self.cgu_bucket,
            lex_facts,
        }
    }

    pub(crate) fn as_dts_entry(&self) -> crate::dts::DtsEntry<'_> {
        crate::dts::DtsEntry {
            name: &self.name,
            linkage: &self.linkage,
            dts: self.dts.as_ref(),
        }
    }

    pub(crate) fn partition_bucket(&self) -> u32 {
        super::super::partition::stable_item_bucket(
            &self.crate_name,
            self.name.as_str(),
            super::super::partition::DEV_ESM_PARTITION_BUCKETS,
        )
    }

    #[cfg(test)]
    pub(crate) fn partition_id(&self) -> super::super::partition::PartitionId {
        super::super::partition::PartitionId {
            crate_name: self.crate_name.clone(),
            bucket: self.partition_bucket(),
        }
    }
}

pub(super) enum PreparedItem<'a> {
    Borrowed(&'a EmittedItem),
    Owned(Box<EmittedItem>),
}

impl PreparedItem<'_> {
    pub(super) fn as_ref(&self) -> &EmittedItem {
        match self {
            Self::Borrowed(item) => item,
            Self::Owned(item) => item.as_ref(),
        }
    }
}

/// Either borrowed references to unmodified unit items (zero-copy `dev` fast path), mixed
/// borrowed/owned entries (zero-copy for items untouched by minified inline-runtime rewrites), or
/// owned copies materialized when item renaming or static `let -> var` rewrites mutate items.
pub(super) enum PreparedItems<'a> {
    Borrowed(&'a [&'a EmittedItem]),
    Mixed(Vec<PreparedItem<'a>>),
    Owned(Vec<EmittedItem>),
}

impl PreparedItems<'_> {
    pub(super) fn as_refs(&self) -> Cow<'_, [&EmittedItem]> {
        match self {
            Self::Borrowed(items) => Cow::Borrowed(items),
            Self::Mixed(items) => Cow::Owned(items.iter().map(PreparedItem::as_ref).collect()),
            Self::Owned(items) => Cow::Owned(items.iter().collect()),
        }
    }
}

/// One output file: the items it holds, the extra names it must export, and where it goes.
pub(in super::super) struct Unit<'a> {
    /// What the file's header comment calls it.
    pub(in super::super) label: String,
    /// Where the file is written, which is what its source map and `.d.ts` are named after.
    pub(in super::super) dest: UnitDest,
    /// The items in print order: imports, then module level bindings, then the rest.
    pub(in super::super) items: Vec<&'a EmittedItem>,
    /// Names the export clause must carry beyond the items' own linkage, because another unit
    /// imports them from this one.
    pub(in super::super) exports: BTreeSet<&'a JsName>,
    /// Optional test-harness `main` symbol for which ES module output synthesizes
    /// `export function main() { return <sym>(); }` before source-map attachment and hashing.
    pub(in super::super) test_main: Option<&'a str>,
}

/// The rendered text, byte accounting, and bound artifact metadata for one printed [`Unit`].
pub(in super::super) struct PrintedUnit {
    pub(in super::super) text: String,
    /// Exact contribution of each item after the link-time rename.
    pub(in super::super) item_bytes: BTreeMap<JsName, usize>,
    /// Prologue, exports, source map comment, and other link-synthesized text.
    pub(in super::super) synthesized_bytes: usize,
    pub(in super::super) artifacts: BTreeMap<String, Artifact>,
}

pub(super) fn byte_balanced_item_chunks<'a>(
    items: &'a [&'a EmittedItem],
    workers: usize,
) -> Vec<&'a [&'a EmittedItem]> {
    byte_balanced_indexed_item_chunks(items, workers)
        .into_iter()
        .map(|(_, chunk)| chunk)
        .collect()
}

pub(super) fn byte_balanced_indexed_item_chunks<'a>(
    items: &'a [&'a EmittedItem],
    workers: usize,
) -> Vec<(usize, &'a [&'a EmittedItem])> {
    let total_bytes: usize = items.iter().map(|item| item.js.len()).sum();
    let target = (total_bytes / (workers * 8)).max(16 * 1024);
    let mut weighted: Vec<(usize, usize, &'a [&'a EmittedItem])> =
        Vec::with_capacity(workers * 8 + 1);
    let mut start = 0usize;
    let mut acc = 0usize;
    let mut pos = 0usize;
    for (idx, item) in items.iter().enumerate() {
        acc += item.js.len();
        if acc >= target {
            weighted.push((acc, pos, &items[start..=idx]));
            pos += 1;
            start = idx + 1;
            acc = 0;
        }
    }
    if start < items.len() {
        weighted.push((acc, pos, &items[start..]));
    }
    weighted.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    weighted
        .into_iter()
        .map(|(_, pos, chunk)| (pos, chunk))
        .collect()
}
