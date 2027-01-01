//! The initial reachability walk prepares dependencies from object summaries. Lowering
//! and deduplication can change that graph. Only the final graph determines which
//! declarations are emitted and which reachable zombies must be diagnosed.
//!
//! Keep decoding lazy so linking a small program does not inflate the entire sysroot.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::ops::Bound;
use std::path::{Path, PathBuf};

use std::sync::Arc;

use crate::diag::Sink;
use crate::item::{
    extract_rlib_mires_members, read_object_shared_lazy, read_rlib_members, ItemKind, JsName,
    LinkItem, RawRlibMember, RlibReadError,
};
use crate::jir::conflict::ConflictRecord;
use crate::manifest::Manifest;
use crate::opts::Opts;

mod chunks;
mod classes;
pub(crate) mod compile;
mod dedup_items;
mod dev_esm;
mod emit;
mod facades;
mod hoist_consts;
pub(crate) use hoist_consts::SLICE_POOL_MAX_ELEMS;
pub(crate) mod partition;
/// The initialization order of module level bindings, and the two-step form of a cycle of statics.
mod statics;
pub(crate) mod thin_lto;

#[expect(
    unused_imports,
    reason = "preserves crate::link::has_discovered_chunks crate-level helper"
)]
pub(crate) use chunks::has_discovered_chunks;
pub(crate) use chunks::is_chunked;
pub(crate) use chunks::DevirtWorldPolicy;
pub(crate) use emit::is_namer_name;
pub(crate) use emit::EmittedItem;
pub(crate) use facades::{collect_panic_location_context, item_caller_location_def};

use chunks::{write_chunks, LinkTarget, ResolvedLinkConfig, WriteChunksInput};
use classes::ExportWireName;
#[cfg(test)]
use dedup_items::dedup;
use dedup_items::{
    dedup_with_source_ranks, dedup_with_source_ranks_returning_ranks, merge_leaf_with_rlib_base,
};
#[cfg(test)]
use emit::print_units_with_opts;
use emit::{
    build_deployment_manifest, finalize_deployment_manifest, insert_weak_fallbacks, print_units,
    select_local_runtime_specialization_with_prescan, shim_import, stub_missing_checked,
    stub_missing_checked_with_live, Unit, UnitDest,
};
use facades::{byte_string_facades, js_export_facades};
use statics::{InitializedItem, Placed};

/// The name the runtime shim is bound to. Emitted calls are `__rt.<symbol>(...)`, in either mode.
pub(crate) const SHIM_NAMESPACE: &str = "__rt";

/// Per-invocation linker options that live outside `mires_object::opts::Opts`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinkRunOptions<'a> {
    pub(crate) test_main: Option<&'a str>,
    pub(crate) caches: Option<&'a crate::daemon::LinkCaches>,
    pub(crate) rsc_split: crate::env::RscSplitMode,
    pub(crate) rsc_client_specifiers: &'a BTreeSet<String>,
    pub(crate) rsc_local_dirs: &'a [PathBuf],
}

/// Runs one link step. Returns the number of errors reported.
///
/// The whole of `mires-link` hangs off this: the manifest names the objects, the rlibs, the output
/// and the options, and nothing else about the compilation is visible from here.
pub fn run(manifest: &Manifest) -> u32 {
    run_with_rsc_split(manifest, None)
}

/// Runs one link step with an optional explicit `--rsc-split` override (falling back to
/// `MIRES_RSC_SPLIT` from the environment when `None`).
pub fn run_with_rsc_split(manifest: &Manifest, rsc_split: Option<bool>) -> u32 {
    run_with_rsc_config(manifest, rsc_split, &[])
}

/// Runs one link step with optional explicit `--rsc-split` and extra client module specifiers
/// (merged with `MIRES_RSC_CLIENT_SPECIFIERS` / `MIRES_RSC_LOCAL_DIRS` from the environment).
pub fn run_with_rsc_config(
    manifest: &Manifest,
    rsc_split: Option<bool>,
    extra_client_specifiers: &[String],
) -> u32 {
    let mut rsc_client_specifiers = match crate::env::rsc_client_specifiers() {
        Ok(specs) => specs,
        Err(err) => {
            let dcx = Sink::new();
            dcx.err(err);
            return dcx.errors();
        }
    };
    rsc_client_specifiers.extend(
        extra_client_specifiers
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
    );
    let rsc_local_dirs = crate::env::rsc_local_dirs();
    run_with_options(
        manifest,
        LinkRunOptions {
            test_main: None,
            caches: None,
            rsc_split: rsc_split
                .map(crate::env::RscSplitMode::from_bool)
                .unwrap_or_else(crate::env::rsc_split_mode),
            rsc_client_specifiers: &rsc_client_specifiers,
            rsc_local_dirs: &rsc_local_dirs,
        },
    )
}

/// Returns `true` only for one-shot CLI links (`mires-link --manifest` / `--link`, never `--daemon`
/// or library callers) that completed with zero errors, allowing the process to hand whole-program
/// arenas back to the OS on exit instead of spending hundreds of milliseconds freeing them.
fn should_skip_cli_exit_cleanup(dcx: &Sink, caches: Option<&crate::daemon::LinkCaches>) -> bool {
    dcx.errors() == 0 && caches.is_none() && crate::env::oneshot_exit_enabled()
}

/// Runs one link step with an optional resolved test harness `main` symbol.
#[cfg(test)]
pub(crate) fn run_with_test_main(manifest: &Manifest, test_main: Option<&str>) -> u32 {
    let empty_specs = BTreeSet::new();
    run_with_options(
        manifest,
        LinkRunOptions {
            test_main,
            caches: None,
            rsc_split: crate::env::RscSplitMode::Off,
            rsc_client_specifiers: &empty_specs,
            rsc_local_dirs: &[],
        },
    )
}

/// Runs one link step with explicit per-invocation options (test-harness `main`, daemon caches,
/// and automatic RSC client/server splitting).
pub(crate) fn run_with_options(manifest: &Manifest, run_opts: LinkRunOptions<'_>) -> u32 {
    run_with_options_impl(manifest, run_opts, false).0
}

/// Runs one link step with an optional test harness `main` symbol and explicit in-RAM daemon
/// caches ([`crate::daemon::LinkCaches`]).
#[cfg(test)]
pub(crate) fn run_with_caches(
    manifest: &Manifest,
    test_main: Option<&str>,
    caches: Option<&crate::daemon::LinkCaches>,
) -> u32 {
    let empty_specs = BTreeSet::new();
    run_with_options_impl(
        manifest,
        LinkRunOptions {
            test_main,
            caches,
            rsc_split: crate::env::RscSplitMode::Off,
            rsc_client_specifiers: &empty_specs,
            rsc_local_dirs: &[],
        },
        false,
    )
    .0
}

/// Runs one link step inside `mires-link --daemon`, returning `(error_count, captured_stderr)` so
/// linker diagnostics, warnings, witness/React/selfcheck reports, and `MIRES_COST_PROFILE=1`
/// output are forwarded back to the client in `DaemonResponse`.
pub(crate) fn run_for_daemon(manifest: &Manifest, run_opts: LinkRunOptions<'_>) -> (u32, String) {
    run_with_options_impl(manifest, run_opts, true)
}

fn run_with_options_impl(
    manifest: &Manifest,
    run_opts: LinkRunOptions<'_>,
    capture_stderr: bool,
) -> (u32, String) {
    let LinkRunOptions {
        test_main,
        caches,
        rsc_split,
        rsc_client_specifiers,
        rsc_local_dirs,
    } = run_opts;
    let profile_session = crate::profile::begin_link();
    let total_scope = crate::profile::scope("link.total");
    let dcx = if capture_stderr {
        Sink::new_capturing()
    } else {
        Sink::new()
    };
    let opts = &manifest.opts;
    let read_scope = crate::profile::scope("link.read");

    let mut demoted_js_export_crates: BTreeSet<String> = BTreeSet::new();
    let (sources, inputs, has_any_export) = if let Some((sources, inputs, has_any_export)) = caches
        .and_then(|c| {
            try_read_with_cached_rlib_base(
                &dcx,
                &ReadInputsCfg {
                    objects: &manifest.objects,
                    rlibs: &manifest.rlibs,
                    opts,
                    test_main,
                },
                &manifest.sources,
                c,
                &mut demoted_js_export_crates,
            )
        }) {
        (sources, inputs, has_any_export)
    } else {
        let mut items = Read::new(manifest.opts.source_map(), manifest.sources.iter().cloned());
        read_all_inputs(
            &dcx,
            &ReadInputsCfg {
                objects: &manifest.objects,
                rlibs: &manifest.rlibs,
                opts,
                test_main,
            },
            caches,
            &mut items,
            &mut demoted_js_export_crates,
        );
        let has_any_export = items.items.iter().any(|item| item.linkage.is_exported());
        let sources = items.sources.into_map();
        let inputs = LinkInputs::Raw {
            items: items.items,
            source_ranks: items.source_ranks,
            cgu_map: items.cgu_map,
        };
        (sources, inputs, has_any_export)
    };
    if test_main.is_none() && !has_any_export && !demoted_js_export_crates.is_empty() {
        let crates: Vec<&str> = demoted_js_export_crates
            .iter()
            .map(String::as_str)
            .collect();
        dcx.warn(format!(
            "mires: dependency crate(s) ({}) define #[js_export] items that were not \
             re-exported; add `reexport = [...]` under `[package.metadata.mires]` or pass \
             `--reexport <crate>`",
            crates.join(", "),
        ));
    }
    drop(read_scope);

    match manifest.output.as_deref() {
        Some(path) => {
            let program = emit(
                &dcx,
                opts,
                &sources,
                inputs,
                Some(path),
                &manifest.crate_name,
                LinkRunOptions {
                    test_main,
                    caches,
                    rsc_split,
                    rsc_client_specifiers,
                    rsc_local_dirs,
                },
                Some(&profile_session),
            );
            let _write_scope = crate::profile::scope("link.write_out");
            if let Err(err) = fs::write(path, program.as_bytes()) {
                dcx.err(format!("error writing `{}`: {err}", path.display()));
            }
            if should_skip_cli_exit_cleanup(&dcx, caches) {
                std::mem::forget(program);
            }
        }
        // Nothing to hang a `.map` off: a program on stdout has no path to name one after.
        None => {
            let program = emit(
                &dcx,
                opts,
                &sources,
                inputs,
                None,
                &manifest.crate_name,
                LinkRunOptions {
                    test_main,
                    caches,
                    rsc_split,
                    rsc_client_specifiers,
                    rsc_local_dirs,
                },
                Some(&profile_session),
            );
            print!("{program}");
            if should_skip_cli_exit_cleanup(&dcx, caches) {
                std::mem::forget(program);
            }
        }
    }
    if should_skip_cli_exit_cleanup(&dcx, caches) {
        std::mem::forget(sources);
    }
    drop(total_scope);
    let mut stderr = dcx.take_captured();
    if capture_stderr {
        stderr.push_str(&profile_session.finish_report());
    } else {
        profile_session.finish_and_dump();
    }
    (dcx.errors(), stderr)
}

enum LinkInputs {
    Raw {
        items: Vec<LinkItem>,
        source_ranks: Vec<u32>,
        cgu_map: partition::CguPartitionMap,
    },
    PreDedupedRlibBase {
        leaf_items: Vec<LinkItem>,
        rlib_base: std::sync::Arc<crate::daemon::CachedRlibBase>,
        cgu_map: partition::CguPartitionMap,
    },
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal emit forwarding LinkRunOptions and explicit per-link LinkProfileSession"
)]
fn emit(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    inputs: LinkInputs,
    path: Option<&Path>,
    crate_name: &str,
    run_opts: LinkRunOptions<'_>,
    profile_session: Option<&crate::profile::LinkProfileSession>,
) -> String {
    resolve_with_inputs(
        dcx,
        opts,
        sources,
        inputs,
        ResolveTarget {
            label: "program",
            crate_name,
            path,
            test_main: run_opts.test_main,
            caches: run_opts.caches,
            rsc_split: run_opts.rsc_split,
            rsc_client_specifiers: run_opts.rsc_client_specifiers,
            rsc_local_dirs: run_opts.rsc_local_dirs,
            profile_session,
        },
    )
}

/// Extracts a normalized Rust crate name (`-` → `_`) from an `.rlib` path.
///
/// Handles both Cargo-hashed archives (`libfoo_bar-0123abcd.rlib` → `"foo_bar"`) and unhashed
/// archives (`libfoo_bar.rlib` / `foo_bar.rlib` → `"foo_bar"`).
fn rlib_crate_name(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?;
    let without_lib = stem.strip_prefix("lib").unwrap_or(stem);
    let crate_part = match without_lib.rsplit_once('-') {
        Some((prefix, suffix))
            if !prefix.is_empty()
                && suffix.len() >= 8
                && suffix.bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            prefix
        }
        _ => without_lib,
    };
    if crate_part.is_empty() {
        return None;
    }
    Some(crate_part.replace('-', "_"))
}

fn is_builtin_or_mires_crate(name: &str) -> bool {
    matches!(name, "" | "core" | "alloc" | "std" | "compiler_builtins")
        || name.starts_with("panic_")
        || name.starts_with("mires")
}

fn is_js_export_item(item: &LinkItem) -> bool {
    ExportWireName::parse(item.name.as_str()).is_encoded()
        || item.dts.is_some()
        || item.linkage.chunk().is_some()
}

fn process_rlib_linkage(
    path: &Path,
    items: &mut [LinkItem],
    opts: &Opts,
    test_main: Option<&str>,
    demoted_js_export_crates: &mut BTreeSet<String>,
) {
    let crate_from_path = rlib_crate_name(path);
    let reexport_crate = crate_from_path.as_ref().is_some_and(|c| {
        opts.reexport_crates()
            .iter()
            .any(|r| r == c || r.replace('-', "_") == *c)
    });
    for item in items {
        if item.linkage.is_exported() && reexport_crate {
            continue;
        }
        let was_js_export = item.linkage.is_exported() && is_js_export_item(item);
        let promoted_root = item.linkage.is_exported()
            && opts
                .roots()
                .iter()
                .any(|root| root == item.name.as_str() && test_main != Some(root.as_str()));
        if promoted_root {
            item.linkage.clear_chunk();
        } else {
            item.linkage.demote();
            if was_js_export {
                let crate_name = crate_from_path
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or(item.crate_name.as_str());
                if !is_builtin_or_mires_crate(crate_name) {
                    demoted_js_export_crates.insert(crate_name.to_owned());
                }
            }
        }
    }
}

// -------------------------------------------------------------------------------------------
// Reading
// -------------------------------------------------------------------------------------------

enum SourceCollector {
    Disabled,
    Enabled(BTreeMap<String, String>),
}

impl SourceCollector {
    fn new(enabled: bool, initial: impl IntoIterator<Item = (String, String)>) -> Self {
        if enabled {
            Self::Enabled(initial.into_iter().collect())
        } else {
            Self::Disabled
        }
    }

    fn extend(&mut self, dcx: &Sink, label: &str, read: &crate::item::ReadObject) {
        if !matches!(self, Self::Enabled(_)) {
            return;
        }
        self.extend_result(dcx, label, read.sources());
    }

    fn extend_result(
        &mut self,
        dcx: &Sink,
        label: &str,
        result: Result<BTreeMap<String, String>, String>,
    ) {
        let Self::Enabled(sources) = self else {
            return;
        };
        match result {
            Ok(read_sources) => {
                for (name, text) in read_sources {
                    if name.starts_with('<') && name.ends_with('>') {
                        sources.entry(name).or_insert(text);
                        continue;
                    }
                    match sources.entry(name) {
                        std::collections::btree_map::Entry::Vacant(entry) => {
                            entry.insert(text);
                        }
                        std::collections::btree_map::Entry::Occupied(entry)
                            if entry.get() != &text =>
                        {
                            dcx.err(format!(
                                "conflicting source contents for `{}` in `{label}`; rebuild \
                                 dependencies with distinct source paths",
                                entry.key()
                            ));
                        }
                        _ => {}
                    }
                }
            }
            Err(error) => dcx.err(format!("`{label}`: {error}")),
        }
    }

    fn is_enabled(&self) -> bool {
        matches!(self, Self::Enabled(_))
    }

    fn into_map(self) -> BTreeMap<String, String> {
        match self {
            Self::Disabled => BTreeMap::new(),
            Self::Enabled(sources) => sources,
        }
    }
}

struct Read {
    items: Vec<LinkItem>,
    /// Source stability rank parallel to `items`: `0` for leaf `.o` files, `1, 2, ...`
    /// incrementing per `.rlib` in Cargo/rustc's reverse-topological link order.
    source_ranks: Vec<u32>,
    current_rank: u32,
    cgu_map: partition::CguPartitionMap,
    sources: SourceCollector,
    /// The first header seen, and where it came from. Every later object is held to it.
    header: Option<(String, crate::item::Header)>,
}

impl Read {
    fn new(source_map: bool, initial_sources: impl IntoIterator<Item = (String, String)>) -> Self {
        Self {
            items: Vec::new(),
            source_ranks: Vec::new(),
            current_rank: 0,
            cgu_map: partition::CguPartitionMap::default(),
            sources: SourceCollector::new(source_map, initial_sources),
            header: None,
        }
    }

    fn advance_rlib_rank(&mut self) {
        self.current_rank = self.current_rank.saturating_add(1);
    }

    fn register_cgu_object(&mut self, label: &str, items: &[LinkItem]) {
        if let Some(obj) = items
            .iter()
            .find_map(|item| partition::backing_object(&item.jir))
        {
            self.cgu_map.register_object(label, obj);
        }
    }

    fn extend(&mut self, dcx: &Sink, label: &str, read: crate::item::ReadObject) {
        self.sources.extend(dcx, label, &read);
        self.merge_header_and_items(dcx, label, read);
    }

    fn extend_preloaded(
        &mut self,
        dcx: &Sink,
        label: &str,
        read: crate::item::ReadObject,
        preloaded_sources: Option<Result<BTreeMap<String, String>, String>>,
    ) {
        if let Some(sources) = preloaded_sources {
            self.sources.extend_result(dcx, label, sources);
        }
        self.merge_header_and_items(dcx, label, read);
    }

    fn extend_cached(
        &mut self,
        dcx: &Sink,
        label: &str,
        cached: &crate::daemon::CachedObject,
        collect_sources: bool,
    ) {
        if collect_sources {
            self.sources
                .extend_result(dcx, label, cached.sources().clone());
        }
        self.merge_header_and_slice(dcx, label, cached.header(), cached.items());
    }

    fn merge_header_and_items(&mut self, dcx: &Sink, label: &str, read: crate::item::ReadObject) {
        self.check_header(dcx, label, &read.header);
        self.register_cgu_object(label, &read.items);
        self.items.extend(read.items);
        self.source_ranks
            .resize(self.items.len(), self.current_rank);
    }

    fn merge_header_and_slice(
        &mut self,
        dcx: &Sink,
        label: &str,
        header: &crate::item::Header,
        slice: &[LinkItem],
    ) {
        self.check_header(dcx, label, header);
        self.register_cgu_object(label, slice);
        self.items.extend(slice.iter().cloned());
        self.source_ranks
            .resize(self.items.len(), self.current_rank);
    }

    fn check_header(&mut self, dcx: &Sink, label: &str, header: &crate::item::Header) {
        // Once per object, not once per item: the answer is a property of the object pair.
        match &self.header {
            None => self.header = Some((label.to_owned(), header.clone())),
            Some((first_label, first)) => {
                if let Err(decline) = crate::jir::summary::merge_headers(first, header) {
                    let mut diag = dcx.struct_err(format!(
                        "mires: `{label}` cannot be linked with `{first_label}`: \
                         {decline}"
                    ));
                    diag.note(
                        "every object in a program must be compiled with the same toolchain, \
                         target and `-Cllvm-args=js-*` options; rebuild the sysroot with the \
                         ones this crate uses (`cargo mires sysroot --clean`)",
                    );
                    diag.emit();
                }
            }
        }
    }
}

enum ParsedInput {
    Error(String),
    Object(usize),
    Archive(std::ops::Range<usize>),
}

struct MemberJob {
    data: Arc<[u8]>,
    label: String,
    err_prefix: String,
}

enum DecodedMember {
    Skipped,
    Object {
        read: crate::item::ReadObject,
        sources: Option<Result<BTreeMap<String, String>, String>>,
    },
    Error(String),
}

struct ReadInputsCfg<'a> {
    objects: &'a [std::path::PathBuf],
    rlibs: &'a [std::path::PathBuf],
    opts: &'a Opts,
    test_main: Option<&'a str>,
}

/// Reads all object files and dependency `.rlib` archives, parallelizing file I/O and object
/// decoding across worker threads while preserving exact input order for items, headers,
/// source-conflict diagnostics, and dependency linkage demotion.
///
/// A dependency's exports are *not* this program's roots (matching static archive behavior):
/// `compiler_builtins` marks hundreds of items `#[no_mangle]`, and rooting them would drag in
/// `libm`, `fmt`, and panic machinery for programs that never call them.
fn read_all_inputs(
    dcx: &Sink,
    cfg: &ReadInputsCfg<'_>,
    caches: Option<&crate::daemon::LinkCaches>,
    items: &mut Read,
    demoted_js_export_crates: &mut BTreeSet<String>,
) {
    let ReadInputsCfg {
        objects,
        rlibs,
        opts,
        test_main,
    } = *cfg;
    if let Some(caches) = caches {
        read_all_inputs_cached(dcx, cfg, items, demoted_js_export_crates, &caches.objects);
        return;
    }

    if crate::par::num_threads() <= 1 {
        for path in objects {
            read_into(dcx, path, items);
        }
        for path in rlibs {
            items.advance_rlib_rank();
            let first = items.items.len();
            read_archive_into(dcx, path, items);
            process_rlib_linkage(
                path,
                &mut items.items[first..],
                opts,
                test_main,
                demoted_js_export_crates,
            );
        }
        return;
    }

    enum InputReadKind<'a> {
        Object(&'a Path),
        Rlib(&'a Path),
    }
    enum RawInputLoaded {
        Object(Result<Arc<[u8]>, std::io::Error>),
        Rlib(Result<Vec<RawRlibMember>, RlibReadError>),
    }

    let all_inputs: Vec<InputReadKind<'_>> = objects
        .iter()
        .map(|p| InputReadKind::Object(p.as_path()))
        .chain(rlibs.iter().map(|p| InputReadKind::Rlib(p.as_path())))
        .collect();
    if all_inputs.is_empty() {
        return;
    }
    let loaded_inputs: Vec<RawInputLoaded> = crate::par::map(&all_inputs, |input| match input {
        InputReadKind::Object(path) => RawInputLoaded::Object(fs::read(path).map(Arc::from)),
        InputReadKind::Rlib(path) => RawInputLoaded::Rlib(extract_rlib_mires_members(path)),
    });

    let mut parsed_inputs: Vec<ParsedInput> = Vec::with_capacity(all_inputs.len());
    let mut jobs: Vec<MemberJob> = Vec::new();

    for (idx, path) in objects.iter().enumerate() {
        let RawInputLoaded::Object(result) = &loaded_inputs[idx] else {
            unreachable!("object index must hold RawInputLoaded::Object");
        };
        match result {
            Ok(bytes) => {
                let job_idx = jobs.len();
                jobs.push(MemberJob {
                    data: Arc::clone(bytes),
                    label: path.display().to_string(),
                    err_prefix: format!("`{}`", path.display()),
                });
                parsed_inputs.push(ParsedInput::Object(job_idx));
            }
            Err(err) => {
                parsed_inputs.push(ParsedInput::Error(format!(
                    "error reading `{}`: {err}",
                    path.display()
                )));
            }
        }
    }

    let rlib_offset = objects.len();
    for (idx, path) in rlibs.iter().enumerate() {
        let RawInputLoaded::Rlib(result) = &loaded_inputs[rlib_offset + idx] else {
            unreachable!("rlib index must hold RawInputLoaded::Rlib");
        };
        let raw_members = match result {
            Ok(raw_members) => raw_members,
            Err(RlibReadError::Io(err)) => {
                parsed_inputs.push(ParsedInput::Error(format!(
                    "error reading `{}`: {err}",
                    path.display()
                )));
                continue;
            }
            Err(RlibReadError::Archive(err)) => {
                parsed_inputs.push(ParsedInput::Error(format!(
                    "`{}` is not a readable archive: {err}",
                    path.display()
                )));
                continue;
            }
            Err(RlibReadError::Object { member, error }) => {
                parsed_inputs.push(ParsedInput::Error(format!(
                    "`{}`, member `{member}`: {error}",
                    path.display()
                )));
                continue;
            }
        };
        let start = jobs.len();
        for member in raw_members {
            jobs.push(MemberJob {
                data: Arc::clone(&member.bytes),
                label: format!("{}({})", path.display(), member.name),
                err_prefix: format!("`{}`, member `{}`", path.display(), member.name),
            });
        }
        parsed_inputs.push(ParsedInput::Archive(start..jobs.len()));
    }

    let collect_sources = items.sources.is_enabled();
    let mut work_order: Vec<usize> = (0..jobs.len()).collect();
    work_order.sort_by(|&a, &b| {
        jobs[b]
            .data
            .len()
            .cmp(&jobs[a].data.len())
            .then_with(|| a.cmp(&b))
    });
    let decoded_unordered = crate::par::map(&work_order, |&job_idx| {
        let job = &jobs[job_idx];
        let len = job.data.len();
        match read_object_shared_lazy(Arc::clone(&job.data), 0..len) {
            Ok(Some(read)) => {
                let sources = collect_sources.then(|| read.sources());
                (job_idx, DecodedMember::Object { read, sources })
            }
            Ok(None) => (job_idx, DecodedMember::Skipped),
            Err(err) => (
                job_idx,
                DecodedMember::Error(format!("{}: {err}", job.err_prefix)),
            ),
        }
    });
    let mut decoded: Vec<Option<DecodedMember>> = (0..jobs.len()).map(|_| None).collect();
    for (job_idx, entry) in decoded_unordered {
        decoded[job_idx] = Some(entry);
    }

    let apply_member = |job_idx: usize,
                        jobs: &[MemberJob],
                        decoded: &mut [Option<DecodedMember>],
                        items: &mut Read| {
        match decoded[job_idx]
            .take()
            .expect("invariant: each member job produced one decoded entry")
        {
            DecodedMember::Skipped => {}
            DecodedMember::Object { read, sources } => {
                items.extend_preloaded(dcx, &jobs[job_idx].label, read, sources);
            }
            DecodedMember::Error(msg) => dcx.err(msg),
        }
    };

    let mut parsed_iter = parsed_inputs.into_iter();
    for parsed in parsed_iter.by_ref().take(rlib_offset) {
        match parsed {
            ParsedInput::Error(msg) => dcx.err(msg),
            ParsedInput::Object(job_idx) => apply_member(job_idx, &jobs, &mut decoded, items),
            ParsedInput::Archive(_) => unreachable!("object input cannot be archive"),
        }
    }
    for (idx, parsed) in parsed_iter.enumerate() {
        items.advance_rlib_rank();
        let first = items.items.len();
        match parsed {
            ParsedInput::Error(msg) => dcx.err(msg),
            ParsedInput::Archive(range) => {
                for job_idx in range {
                    apply_member(job_idx, &jobs, &mut decoded, items);
                }
            }
            ParsedInput::Object(_) => unreachable!("rlib input cannot be plain object"),
        }
        process_rlib_linkage(
            &rlibs[idx],
            &mut items.items[first..],
            opts,
            test_main,
            demoted_js_export_crates,
        );
    }
}

/// Attempts to satisfy `.rlib` reading and deduplication from `caches.rlib_bases` (populating the
/// cache on a clean miss). Fails closed (`None`) whenever conflict autopsy is requested, any `.rlib`
/// fails `stat`, or building the `.rlib` base produces any diagnostic error so the caller falls
/// back to full uncached reading with exact error ordering.
fn try_read_with_cached_rlib_base(
    dcx: &Sink,
    cfg: &ReadInputsCfg<'_>,
    initial_sources: &[(String, String)],
    caches: &crate::daemon::LinkCaches,
    demoted_js_export_crates: &mut BTreeSet<String>,
) -> Option<(BTreeMap<String, String>, LinkInputs, bool)> {
    let ReadInputsCfg {
        objects,
        rlibs,
        opts,
        test_main,
    } = *cfg;
    if rlibs.is_empty() || opts.jir_dump_conflicts().is_some() {
        return None;
    }
    let collect_sources = opts.source_map();
    let rlib_key = crate::daemon::RlibBaseKey::from_inputs(
        rlibs,
        opts.reexport_crates(),
        opts.roots(),
        test_main,
        collect_sources,
    )?;

    let rlib_base = match caches.rlib_bases.get(&rlib_key) {
        Some(hit) => hit,
        None => {
            let rlib_dcx = Sink::new();
            let mut rlib_read = Read::new(collect_sources, std::iter::empty());
            let mut rlib_demoted = BTreeSet::new();
            let loaded_rlibs = if rlibs.len() > 1 && crate::par::num_threads() > 1 {
                crate::par::map(rlibs, |path| {
                    caches.objects.get_or_load_rlib(path, collect_sources)
                })
            } else {
                rlibs
                    .iter()
                    .map(|path| caches.objects.get_or_load_rlib(path, collect_sources))
                    .collect()
            };
            for (path, result) in rlibs.iter().zip(loaded_rlibs) {
                rlib_read.advance_rlib_rank();
                let first = rlib_read.items.len();
                match result {
                    Ok(cached_rlib) => {
                        for member in &cached_rlib.members {
                            rlib_read.extend_cached(
                                &rlib_dcx,
                                &member.label,
                                &member.object,
                                collect_sources,
                            );
                        }
                    }
                    Err(err) => rlib_dcx.err(err),
                }
                process_rlib_linkage(
                    path,
                    &mut rlib_read.items[first..],
                    opts,
                    test_main,
                    &mut rlib_demoted,
                );
            }
            if rlib_dcx.errors() > 0 {
                return None;
            }
            let has_any_export = rlib_read
                .items
                .iter()
                .any(|item| item.linkage.is_exported());
            let deduped_items = dedup_with_source_ranks_returning_ranks(
                &rlib_dcx,
                rlib_read.items,
                &rlib_read.source_ranks,
            );
            if rlib_dcx.errors() > 0 {
                return None;
            }
            let base = std::sync::Arc::new(crate::daemon::CachedRlibBase {
                items: deduped_items,
                first_header: rlib_read.header,
                cgu_map: rlib_read.cgu_map,
                sources: rlib_read.sources.into_map(),
                demoted_js_export_crates: rlib_demoted,
                has_any_export,
            });
            caches
                .rlib_bases
                .insert(rlib_key, std::sync::Arc::clone(&base));
            base
        }
    };

    let mut leaf_read = Read::new(collect_sources, initial_sources.iter().cloned());
    let loaded_objects = if objects.len() > 1 && crate::par::num_threads() > 1 {
        crate::par::map(objects, |path| {
            caches.objects.get_or_load_object(path, collect_sources)
        })
    } else {
        objects
            .iter()
            .map(|path| caches.objects.get_or_load_object(path, collect_sources))
            .collect()
    };
    for (path, result) in objects.iter().zip(loaded_objects) {
        match result {
            Ok(Some(cached)) => {
                let label = path.display().to_string();
                leaf_read.extend_cached(dcx, &label, &cached, collect_sources);
            }
            Ok(None) => {}
            Err(err) => dcx.err(err),
        }
    }
    if let Some((rlib_label, rlib_header)) = &rlib_base.first_header {
        leaf_read.check_header(dcx, rlib_label, rlib_header);
    }
    if collect_sources && !rlib_base.sources.is_empty() {
        let label = rlib_base
            .first_header
            .as_ref()
            .map_or("rlib", |(l, _)| l.as_str());
        leaf_read
            .sources
            .extend_result(dcx, label, Ok(rlib_base.sources.clone()));
    }
    leaf_read.cgu_map.extend_from(&rlib_base.cgu_map);
    demoted_js_export_crates.extend(rlib_base.demoted_js_export_crates.iter().cloned());
    let leaf_has_export = leaf_read
        .items
        .iter()
        .any(|item| item.linkage.is_exported());
    let has_any_export = leaf_has_export || rlib_base.has_any_export;

    Some((
        leaf_read.sources.into_map(),
        LinkInputs::PreDedupedRlibBase {
            leaf_items: leaf_read.items,
            rlib_base,
            cgu_map: leaf_read.cgu_map,
        },
        has_any_export,
    ))
}

fn read_all_inputs_cached(
    dcx: &Sink,
    cfg: &ReadInputsCfg<'_>,
    items: &mut Read,
    demoted_js_export_crates: &mut BTreeSet<String>,
    cache: &crate::daemon::ObjectFileCache,
) {
    let ReadInputsCfg {
        objects,
        rlibs,
        opts,
        test_main,
    } = *cfg;
    let collect_sources = items.sources.is_enabled();
    let loaded_objects = if objects.len() > 1 && crate::par::num_threads() > 1 {
        crate::par::map(objects, |path| {
            cache.get_or_load_object(path, collect_sources)
        })
    } else {
        objects
            .iter()
            .map(|path| cache.get_or_load_object(path, collect_sources))
            .collect()
    };
    let loaded_rlibs = if rlibs.len() > 1 && crate::par::num_threads() > 1 {
        crate::par::map(rlibs, |path| cache.get_or_load_rlib(path, collect_sources))
    } else {
        rlibs
            .iter()
            .map(|path| cache.get_or_load_rlib(path, collect_sources))
            .collect()
    };

    for (path, result) in objects.iter().zip(loaded_objects) {
        match result {
            Ok(Some(cached)) => {
                let label = path.display().to_string();
                items.extend_cached(dcx, &label, &cached, collect_sources);
            }
            Ok(None) => {}
            Err(err) => dcx.err(err),
        }
    }
    for (path, result) in rlibs.iter().zip(loaded_rlibs) {
        items.advance_rlib_rank();
        let first = items.items.len();
        match result {
            Ok(cached_rlib) => {
                for member in &cached_rlib.members {
                    items.extend_cached(dcx, &member.label, &member.object, collect_sources);
                }
            }
            Err(err) => dcx.err(err),
        }
        process_rlib_linkage(
            path,
            &mut items.items[first..],
            opts,
            test_main,
            demoted_js_export_crates,
        );
    }
}

fn read_into(dcx: &Sink, path: &Path, out: &mut Read) {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            dcx.err(format!("error reading `{}`: {err}", path.display()));
            return;
        }
    };
    let backing: Arc<[u8]> = Arc::from(bytes);
    let len = backing.len();
    match read_object_shared_lazy(backing, 0..len) {
        Ok(Some(read)) => out.extend(dcx, &path.display().to_string(), read),
        // Neither trailer nor footer: not one of ours, or already a finished program. Nothing to
        // link.
        Ok(None) => {}
        Err(err) => {
            dcx.err(format!("`{}`: {err}", path.display()));
        }
    }
}

/// Reads every `mires` object out of an `ar` archive via stream-seeking (skipping `lib.rmeta` and
/// non-MIRES members without reading their payloads).
fn read_archive_into(dcx: &Sink, path: &Path, out: &mut Read) {
    let members = match read_rlib_members(path) {
        Ok(members) => members,
        Err(RlibReadError::Io(err)) => {
            dcx.err(format!("error reading `{}`: {err}", path.display()));
            return;
        }
        Err(RlibReadError::Archive(err)) => {
            dcx.err(format!(
                "`{}` is not a readable archive: {err}",
                path.display()
            ));
            return;
        }
        Err(RlibReadError::Object { member, error }) => {
            dcx.err(format!("`{}`, member `{member}`: {error}", path.display()));
            return;
        }
    };
    for member in members {
        out.extend(
            dcx,
            &format!("{}({})", path.display(), member.name),
            member.object,
        );
    }
}

// -------------------------------------------------------------------------------------------
// The graph walk (move-consumed linker phases)
// -------------------------------------------------------------------------------------------

struct DedupedTable<'a> {
    table: BTreeMap<JsName, LinkItem>,
    cgu_map: partition::CguPartitionMap,
    conflicts: Option<Vec<ConflictRecord>>,
    config: ResolvedLinkConfig<'a>,
    test_main: Option<&'a str>,
    caches: Option<&'a crate::daemon::LinkCaches>,
}

/// Sentinel stored in `parent_idx` for reachability roots (no parent in the BFS tree).
const NO_PARENT: u32 = u32::MAX;

/// Shared link-graph state carried by both [`EagerProgram`] and [`LazyProgram`].
struct DecodedCore<'a> {
    table: BTreeMap<JsName, LinkItem>,
    cgu_map: partition::CguPartitionMap,
    conflicts: Option<Vec<ConflictRecord>>,
    config: ResolvedLinkConfig<'a>,
    test_main: Option<&'a str>,
    caches: Option<&'a crate::daemon::LinkCaches>,
    reachable: Vec<JsName>,
    /// Index into `reachable` of the item that first discovered each entry (`NO_PARENT` for roots).
    parent_idx: Vec<u32>,
    initial_count: usize,
}

/// Fully eagerly decoded program prepared for monolithic lowering (`MonolithicDev` /
/// `MonolithicOpt`).
struct EagerProgram<'a> {
    core: DecodedCore<'a>,
    pruned_dropped_items: usize,
    pruned_dropped_bytes: usize,
}

/// Summary-first lazily decoded program prepared for partitioned lowering (`PartitionedBaseline` /
/// `ThinLto`) so cache hits never decompress non-exported item bodies.
struct LazyProgram<'a> {
    core: DecodedCore<'a>,
}

/// Single lane-selection dispatch unifying eager vs lazy reachability decoding with lowering lane
/// execution (no second dispatch inside `compile`).
enum SelectedLane<'a> {
    MonolithicDev(EagerProgram<'a>),
    MonolithicOpt(EagerProgram<'a>),
    PartitionedBaseline {
        program: LazyProgram<'a>,
        cache_dir: std::path::PathBuf,
    },
    ThinLto {
        program: LazyProgram<'a>,
        cache_dir: Option<std::path::PathBuf>,
    },
}

/// Result of pre-scanning function bodies for `BoxSymMode::NonEnumerable` and
/// host-proxy-guard (`_box_child_proxy_guard`) triggers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum BoxSymPrescan {
    /// No pre-scan ran (monolithic or partitioned-baseline build); specialization scans
    /// decoded/evicted bodies directly and fails closed on any non-decoded function body.
    #[default]
    NotScanned,
    /// Pre-scan confirmed no function body requires non-enumerable box symbols (`FastDirect`
    /// allowed once entry points are verified), but non-decoded bodies (`Encoded`/`SummaryOnly`)
    /// were NOT proven free of host-proxy introductions (`elide_box_child_proxy_guard` fails
    /// closed if any non-decoded `ItemKind::Fn` remains).
    BodiesSafe,
    /// Pre-scan confirmed BOTH that no function body requires non-enumerable box symbols AND
    /// that every non-decoded function body is free of host-proxy introductions.
    BodiesAndProxySafe,
    /// Pre-scan found a body requiring non-enumerable box symbols; fail closed immediately.
    NeedsNonEnumerable,
}

struct LoweredProgram<'a> {
    table: BTreeMap<JsName, LinkItem>,
    cgu_map: partition::CguPartitionMap,
    conflicts: Option<Vec<ConflictRecord>>,
    config: ResolvedLinkConfig<'a>,
    test_main: Option<&'a str>,
    caches: Option<&'a crate::daemon::LinkCaches>,
    reachable: Vec<JsName>,
    parent_idx: Vec<u32>,
    lane_run: compile::LaneRun,
    box_sym_prescan: BoxSymPrescan,
    lex_facts: BTreeMap<JsName, partition::cache::ItemLexFacts>,
    root_item_ids: BTreeMap<JsName, crate::jir::ItemId>,
    pruned_dropped_items: usize,
    pruned_dropped_bytes: usize,
}

/// One step in a finalized unit's print order, avoiding self-referential borrows against
/// [`FinalizedProgram::table`].
pub(super) enum FinalizedStep {
    Item(JsName),
    Cycle(Vec<EmittedItem>),
}

/// Mode-specific emission plan produced by [`LoweredProgram::finalize`].
///
/// Replaces boolean `is_split()` / `use_dev_modules()` dispatch across finalization, emission,
/// and sidecar reporting with an exhaustive enum carrying only the fields needed by each mode.
enum FinalizedEmitPlan<'a> {
    SingleUnit {
        output: Option<&'a Path>,
        use_client: bool,
        layout: Vec<FinalizedStep>,
        stubs: Vec<EmittedItem>,
        test_main: Option<&'a str>,
        local_runtime_spec: emit::LocalRuntimeSpecialization,
        /// Retained only when `--js-opt-report` is requested so `report::write` can inspect
        /// pre-emit `LinkItem` metadata; `None` in normal builds so all JIR is dropped upfront.
        report_table: Option<BTreeMap<JsName, LinkItem>>,
        reachable: Vec<JsName>,
        parent_idx: Vec<u32>,
        dedup: crate::link_dedup::DedupSummary,
        pruned_dropped_items: usize,
        pruned_dropped_bytes: usize,
    },
    SplitChunks {
        output: &'a Path,
        shared_name: String,
        planned: Option<chunks::PlannedChunks>,
    },
    DevEsm {
        out_path: &'a Path,
        use_client: bool,
        layout: Vec<FinalizedStep>,
        stubs: Vec<EmittedItem>,
        reachable: Vec<JsName>,
        test_main: Option<&'a str>,
    },
}

struct FinalizedProgram<'a> {
    table: BTreeMap<JsName, EmittedItem>,
    opts: Opts,
    conflicts: Option<Vec<ConflictRecord>>,
    lane_run: compile::LaneRun,
    caches: Option<&'a crate::daemon::LinkCaches>,
    plan: FinalizedEmitPlan<'a>,
}

impl<'a> DedupedTable<'a> {
    fn from_items(
        dcx: &Sink,
        opts: &Opts,
        inputs: LinkInputs,
        target: &ResolveTarget<'a>,
    ) -> Option<Self> {
        let path = target.path;
        let test_main = target.test_main;
        let caches = target.caches;
        let mut conflicts = opts.jir_dump_conflicts().map(|_| Vec::new());
        let (mut table, cgu_map) = match inputs {
            LinkInputs::Raw {
                mut items,
                mut source_ranks,
                cgu_map,
            } => {
                if let Some(shim_module) = opts.esm_shim_module() {
                    items.push(shim_import(opts, shim_module));
                    if !source_ranks.is_empty() {
                        source_ranks.push(0);
                    }
                }
                let table = dedup_with_source_ranks(dcx, items, &source_ranks, conflicts.as_mut());
                (table, cgu_map)
            }
            LinkInputs::PreDedupedRlibBase {
                leaf_items,
                rlib_base,
                cgu_map,
            } => {
                let shim = opts
                    .esm_shim_module()
                    .map(|shim_module| shim_import(opts, shim_module));
                let table = merge_leaf_with_rlib_base(dcx, leaf_items, &rlib_base.items, shim);
                (table, cgu_map)
            }
        };
        if let Some(main_sym) = test_main {
            // Test harnesses always link as a single executable module driven solely by
            // `main_sym`: demote other `#[js_export]` / `#[component(export)]` items to
            // `Linkage::Fixed` (stripping chunk tags) so untested library exports cannot pull in
            // unrelated browser/React ESM imports during `cargo mires test`, while keeping
            // `Linkage::Rooted` runtime hooks (`rust_begin_unwind`, `global_asm!`) and any
            // explicit `--root` entries intact.
            for (name, item) in &mut table {
                if name.as_str() != main_sym
                    && item.linkage.is_exported()
                    && !opts.roots().iter().any(|root| root == name.as_str())
                {
                    item.linkage.demote();
                } else {
                    item.linkage.clear_chunk();
                }
            }
            if let Some(item) = table.get_mut(main_sym) {
                let sym = JsName::new(main_sym.to_owned());
                if main_sym == "main" {
                    item.linkage.promote_to_exported(sym);
                } else {
                    match &item.linkage {
                        crate::item::Linkage::Internal => {
                            item.linkage = crate::item::Linkage::rooted(sym);
                        }
                        crate::item::Linkage::Fixed { name } => {
                            item.linkage = crate::item::Linkage::rooted(name.clone());
                        }
                        crate::item::Linkage::Rooted { .. }
                        | crate::item::Linkage::Exported { .. } => {}
                    }
                }
            }
        }
        let config = ResolvedLinkConfig::resolve_with_rsc(
            dcx,
            opts,
            &table,
            path,
            test_main,
            target.rsc_split,
            target.crate_name,
            target.rsc_client_specifiers,
            target.rsc_local_dirs,
        )?;
        insert_weak_fallbacks(&mut table, &config.opts);
        Some(Self {
            table,
            cgu_map,
            conflicts,
            config,
            test_main,
            caches,
        })
    }

    /// Selects the lowering lane ONCE and prepares the matching eager or lazy decoded program.
    fn select_lane(self, dcx: &Sink) -> SelectedLane<'a> {
        let _prof = crate::profile::scope("link.reach");
        if thin_lto_enabled(&self.config.opts) {
            let cache_dir = partition::active_cache_dir_for_thin_lto(&self.config.opts);
            SelectedLane::ThinLto {
                program: self.into_lazy(dcx),
                cache_dir,
            }
        } else if let Some(cache_dir) = partition::active_cache_dir(&self.config.opts) {
            SelectedLane::PartitionedBaseline {
                program: self.into_lazy(dcx),
                cache_dir,
            }
        } else if self.config.opts.is_optimized() {
            SelectedLane::MonolithicOpt(self.into_eager(dcx))
        } else {
            SelectedLane::MonolithicDev(self.into_eager(dcx))
        }
    }

    fn into_eager(mut self, dcx: &Sink) -> EagerProgram<'a> {
        let (mut reachable, mut parent_idx) = reach_indexed(dcx, &self.table, &self.config.opts);
        let initial_count = reachable.len();
        decode_reachable_bodies(
            dcx,
            &mut self.table,
            &mut reachable,
            true,
            &self.config.opts,
        );
        parent_idx.resize(reachable.len(), NO_PARENT);
        let (pruned_dropped_items, pruned_dropped_bytes) =
            prune_unreachable_table(&mut self.table, &reachable, self.test_main);
        // Retain bodies for retries and origins for diagnostics during lowering.
        release_table_object_sections(&self.table, true, partition::OriginPolicy::All, self.caches);
        EagerProgram {
            core: DecodedCore {
                table: self.table,
                cgu_map: self.cgu_map,
                conflicts: self.conflicts,
                config: self.config,
                test_main: self.test_main,
                caches: self.caches,
                reachable,
                parent_idx,
                initial_count,
            },
            pruned_dropped_items,
            pruned_dropped_bytes,
        }
    }

    /// Cache hits should require only summaries for non-exported items.
    fn into_lazy(mut self, dcx: &Sink) -> LazyProgram<'a> {
        let (mut reachable, mut parent_idx) = reach_indexed(dcx, &self.table, &self.config.opts);
        let initial_count = reachable.len();
        if self.table.contains_key(SHIM_NAMESPACE)
            && !reachable.iter().any(|name| name.as_str() == SHIM_NAMESPACE)
            && reachable
                .iter()
                .any(|name| self.table.get(name).is_some_and(|it| it.jir.has_body()))
        {
            reachable.push(JsName::new(SHIM_NAMESPACE.to_owned()));
            parent_idx.push(NO_PARENT);
        }
        // Decode only the handful of exported items so `#[js_export(default = "...")]` link
        // dependencies enter `reachable` and `link/facades.rs` has their decoded bodies/interns.
        // Run in waves so we never clone the full `reachable` vector into a `BTreeSet` just to
        // test membership while mutating `self.table`.
        let origin_policy = partition::origin_policy(&self.config.opts);
        let mut cursor = 0usize;
        while cursor < reachable.len() {
            let wave_end = reachable.len();
            let mut newly_decoded_deps: Vec<Vec<JsName>> = Vec::new();
            while cursor < wave_end {
                let should_decode = self
                    .table
                    .get(&reachable[cursor])
                    .is_some_and(|item| item.jir.has_body() && item.linkage.is_exported());
                if should_decode {
                    let name = &reachable[cursor];
                    if let Some(item) = self.table.get_mut(name) {
                        let load_origins = origin_policy.needs_for_jir(&item.jir);
                        match item.jir.decode_with_origins(load_origins) {
                            Ok(_) => {
                                let deps = collect_jir_link_dependencies(&item.jir);
                                if !deps.is_empty() {
                                    newly_decoded_deps.push(deps);
                                }
                            }
                            Err(err) => {
                                dcx.err(format!(
                                    "mires: {err}; rebuild the sysroot and dependencies \
                                     (`cargo mires sysroot --clean`)"
                                ));
                            }
                        }
                    }
                }
                cursor += 1;
            }
            if newly_decoded_deps.is_empty() {
                break;
            }
            let mut to_add: Vec<JsName> = Vec::new();
            {
                let mut prepared: HashSet<&str> = HashSet::with_capacity(reachable.len());
                for name in &reachable {
                    prepared.insert(name.as_str());
                }
                let mut s2_queue: VecDeque<&LinkItem> = VecDeque::new();
                for deps in newly_decoded_deps {
                    for dep in deps {
                        if prepared.contains(dep.as_str()) {
                            continue;
                        }
                        if let Some((key, dep_item)) = self.table.get_key_value(&dep) {
                            prepared.insert(key.as_str());
                            to_add.push(key.clone());
                            s2_queue.push_back(dep_item);
                        }
                    }
                    while let Some(dep_item) = s2_queue.pop_front() {
                        for next in &dep_item.refs {
                            if !prepared.insert(next.as_str()) {
                                continue;
                            }
                            if let Some((key, next_item)) = self.table.get_key_value(next) {
                                to_add.push(key.clone());
                                s2_queue.push_back(next_item);
                            }
                        }
                    }
                }
            }
            for name in to_add {
                reachable.push(name);
                parent_idx.push(NO_PARENT);
            }
        }
        // Probing non-exported objects for workspace sources would decompress
        // intern tables even on a cache hit.
        release_table_object_sections(&self.table, true, partition::OriginPolicy::All, self.caches);
        LazyProgram {
            core: DecodedCore {
                table: self.table,
                cgu_map: self.cgu_map,
                conflicts: self.conflicts,
                config: self.config,
                test_main: self.test_main,
                caches: self.caches,
                reachable,
                parent_idx,
                initial_count,
            },
        }
    }
}

impl<'a> SelectedLane<'a> {
    fn run(self, dcx: &Sink) -> LoweredProgram<'a> {
        match self {
            Self::MonolithicDev(mut prog) => {
                materialize_synthesized_items(
                    &mut prog.core.table,
                    &prog.core.reachable,
                    &prog.core.config.opts,
                    None,
                );
                let output = compile::run_monolithic_dev(
                    dcx,
                    &mut prog.core.table,
                    &prog.core.reachable,
                    &prog.core.config.opts,
                    prog.core.config.devirt_policy,
                );
                prog.core.finish_lane(
                    dcx,
                    output,
                    prog.pruned_dropped_items,
                    prog.pruned_dropped_bytes,
                )
            }
            Self::MonolithicOpt(mut prog) => {
                materialize_synthesized_items(
                    &mut prog.core.table,
                    &prog.core.reachable,
                    &prog.core.config.opts,
                    None,
                );
                let output = compile::run_monolithic_opt(
                    dcx,
                    &mut prog.core.table,
                    &prog.core.reachable,
                    &prog.core.config.opts,
                    prog.core.config.devirt_policy,
                );
                prog.core.finish_lane(
                    dcx,
                    output,
                    prog.pruned_dropped_items,
                    prog.pruned_dropped_bytes,
                )
            }
            Self::PartitionedBaseline {
                mut program,
                cache_dir,
            } => {
                materialize_synthesized_items(
                    &mut program.core.table,
                    &program.core.reachable,
                    &program.core.config.opts,
                    None,
                );
                let output = compile::run_partitioned_baseline_lane(
                    dcx,
                    &mut program.core.table,
                    &program.core.reachable,
                    &program.core.config.opts,
                    &cache_dir,
                    &program.core.cgu_map,
                    program.core.caches,
                );
                program.core.finish_lane(dcx, output, 0, 0)
            }
            Self::ThinLto {
                mut program,
                cache_dir,
            } => {
                materialize_synthesized_items(
                    &mut program.core.table,
                    &program.core.reachable,
                    &program.core.config.opts,
                    None,
                );
                let output = compile::run_thin_lto_lane(
                    dcx,
                    &mut program.core.table,
                    &program.core.reachable,
                    &program.core.config.opts,
                    program.core.config.devirt_policy,
                    cache_dir.as_deref(),
                    &program.core.cgu_map,
                    program.core.caches,
                );
                program.core.finish_lane(dcx, output, 0, 0)
            }
        }
    }
}

impl<'a> DecodedCore<'a> {
    fn finish_lane(
        self,
        dcx: &Sink,
        output: compile::LaneOutput,
        pruned_dropped_items: usize,
        pruned_dropped_bytes: usize,
    ) -> LoweredProgram<'a> {
        let Self {
            mut table,
            cgu_map,
            conflicts,
            config,
            test_main,
            caches,
            mut reachable,
            mut parent_idx,
            initial_count,
        } = self;
        let compile::LaneOutput {
            lane_run,
            mut box_sym_prescan,
            mut lex_facts,
            root_item_ids,
        } = output;
        // On warm-cache ThinLTO hits, root/test_main entry points (e.g. `fn main()`) and non-entry
        // functions with `ItemClass::HOST` may still be `LinkJir::Encoded`. Before dropping S3
        // backing sections:
        // 1. Decode any `Encoded` entry points (and `(js_export wrapper)` `$rs` inner targets) so
        //    `select_local_runtime_specialization_with_prescan` can verify entry boundaries.
        // 2. For warm-cache ThinLTO (`BodiesSafe`), decode any `Encoded` non-entry function that
        //    carries `ItemClass::HOST` (or a default/synthetic body hash) so host-proxy checks
        //    inspect its body, upgrading to `BodiesAndProxySafe` only when every remaining
        //    non-decoded `ItemKind::Fn` is provably free of `ItemClass::HOST`.
        // 3. Re-decode any `EvictedFn` whose summary flags `HAS_HOST_OR_ZOMBIE` (without
        //    `HAS_HOST_BLOCK`) or lacks a thin summary while carrying `ItemClass::HOST`, so
        //    `select_local_runtime_specialization_with_prescan` can distinguish safe
        //    `js_getrandom_bytes` from arbitrary scalar `HostPayload::Extern` calls while keeping
        //    `EvictedFn` fail-closed.
        if box_sym_prescan != BoxSymPrescan::NeedsNonEnumerable
            && matches!(config.target, LinkTarget::Single { .. })
            && config.opts.is_optimized()
        {
            use crate::jir::hash::Hash128;
            use crate::jir::summary::{ItemClass, ThinFlags};

            if box_sym_prescan == BoxSymPrescan::BodiesSafe {
                let mut entry_names: Vec<JsName> = Vec::new();
                let mut host_encoded_names: Vec<JsName> = Vec::new();
                let mut all_non_decoded_proxy_free = true;
                for name in &reachable {
                    let Some(item) = table.get(name) else {
                        continue;
                    };
                    let is_entry = item.linkage.is_exported()
                        || item.linkage.is_root()
                        || config.opts.roots().iter().any(|r| r == name.as_str())
                        || test_main == Some(name.as_str());
                    if is_entry {
                        if item.kind == ItemKind::Fn
                            && item.jir.has_body()
                            && (item.jir.fn_signature().is_none() || item.jir.interns().is_none())
                        {
                            entry_names.push(name.clone());
                        } else if item.debug_path.ends_with("(js_export wrapper)") {
                            let prefix = format!("{}$rs", item.name.as_str());
                            for r in &item.refs {
                                if r.as_str().starts_with(&prefix) {
                                    if let Some(inner) = table.get(r) {
                                        if inner.jir.has_body()
                                            && (inner.jir.fn_signature().is_none()
                                                || inner.jir.interns().is_none())
                                        {
                                            entry_names.push(r.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if item.kind == ItemKind::Fn {
                        match &item.jir {
                            crate::item::LinkJir::Encoded { summary, .. } => {
                                if !summary.has_body() {
                                    all_non_decoded_proxy_free = false;
                                } else if summary.class().contains(ItemClass::HOST)
                                    || summary.body_hash() == Some(Hash128::default())
                                {
                                    host_encoded_names.push(name.clone());
                                }
                            }
                            crate::item::LinkJir::SummaryOnly { .. } => {
                                all_non_decoded_proxy_free = false;
                            }
                            crate::item::LinkJir::Decoded { .. }
                            | crate::item::LinkJir::EvictedFn { .. }
                            | crate::item::LinkJir::Synthesized => {}
                        }
                    }
                }
                for entry_name in entry_names {
                    if let Some(item) = table.get_mut(&entry_name) {
                        if item.jir.decode_with_origins(false).is_err()
                            || partition::body_needs_box_sym_non_enum(
                                item.jir.body(),
                                item.jir.interns(),
                            )
                        {
                            box_sym_prescan = BoxSymPrescan::NeedsNonEnumerable;
                            break;
                        }
                    }
                }
                if box_sym_prescan == BoxSymPrescan::BodiesSafe && all_non_decoded_proxy_free {
                    for host_name in host_encoded_names {
                        if let Some(item) = table.get_mut(&host_name) {
                            if matches!(item.jir, crate::item::LinkJir::Encoded { .. })
                                && item.jir.decode_with_origins(false).is_err()
                            {
                                all_non_decoded_proxy_free = false;
                                break;
                            }
                        }
                    }
                    if all_non_decoded_proxy_free {
                        box_sym_prescan = BoxSymPrescan::BodiesAndProxySafe;
                    }
                }
            }
            if box_sym_prescan != BoxSymPrescan::NeedsNonEnumerable {
                let evicted_host_names: Vec<JsName> = reachable
                    .iter()
                    .filter(|name| {
                        table.get(*name).is_some_and(|item| {
                            item.kind == ItemKind::Fn
                                && matches!(
                                    &item.jir,
                                    crate::item::LinkJir::EvictedFn { summary, .. }
                                        if summary.thin().map_or_else(
                                            || summary.class().contains(ItemClass::HOST),
                                            |thin| thin.flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE)
                                                && !thin.flags.contains(ThinFlags::HAS_HOST_BLOCK),
                                        )
                                )
                        })
                    })
                    .cloned()
                    .collect();
                for name in evicted_host_names {
                    if let Some(item) = table.get_mut(&name) {
                        if item.jir.ensure_decoded_fn().is_err() {
                            // Keep as `EvictedFn`; `evicted_fn_may_introduce_host_proxy` fails
                            // closed on `HAS_HOST_OR_ZOMBIE` / `ItemClass::HOST`.
                        }
                    }
                }
            }
        }
        // Lowering has finished, so retries and lazy origin reads are complete.
        release_table_object_sections(&table, false, partition::OriginPolicy::None, caches);
        if crate::opt::witness::strict_zero_failures() {
            dcx.write_stderr_line(&format!(
                "[witness] recorded={} failed={}",
                lane_run.witnesses_recorded(),
                lane_run.witnesses_failed()
            ));
            if lane_run.witnesses_failed() > 0 {
                dcx.err(format!(
                    "witness verification failed: {} witness failure(s) out of {} recorded \
                     (--assert-zero-witness-failures / MIRES_WITNESS_STRICT=1)",
                    lane_run.witnesses_failed(),
                    lane_run.witnesses_recorded(),
                ));
            }
        }
        let pre_changed = initial_count != reachable.len()
            || lane_run.added_items()
            || lane_run.references_changed();
        if pre_changed {
            let _prof = crate::profile::scope("link.run_lane.rereach");
            (reachable, parent_idx) = reach_indexed(dcx, &table, &config.opts);
            materialize_synthesized_items(
                &mut table,
                &reachable,
                &config.opts,
                Some(&mut lex_facts),
            );
        }
        LoweredProgram {
            table,
            cgu_map,
            conflicts,
            config,
            test_main,
            caches,
            reachable,
            parent_idx,
            lane_run,
            box_sym_prescan,
            lex_facts,
            root_item_ids,
            pruned_dropped_items,
            pruned_dropped_bytes,
        }
    }
}

fn materialize_synthesized_items(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    mut lex_facts: Option<&mut BTreeMap<JsName, partition::cache::ItemLexFacts>>,
) {
    for name in reachable {
        let Some(item) = table.get_mut(name) else {
            continue;
        };
        let Some(synth) = item.synthesized.as_ref() else {
            continue;
        };
        if !item.js.is_empty() {
            continue;
        }
        item.js = render_synthesized_item(item, synth, opts);
        if let Some(facts) = lex_facts.as_deref_mut() {
            facts.remove(name);
        }
    }
}

fn push_item_comment(out: &mut String, debug_path: &str) {
    out.push_str("// ");
    for ch in debug_path.chars() {
        out.push(if matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}') {
            ' '
        } else {
            ch
        });
    }
    out.push('\n');
}

fn render_synthesized_item(
    item: &LinkItem,
    synth: &mires_object::item::SynthesizedItem,
    opts: &Opts,
) -> String {
    use mires_object::item::{AllocShimBody, SynthesizedItem};
    match synth {
        SynthesizedItem::AllocShim { params, body } => {
            let args: Vec<crate::jsast::Expr> = params.iter().map(crate::jsast::id).collect();
            let body_stmts = match body {
                AllocShimBody::Empty => Vec::new(),
                AllocShimBody::Runtime { member, returns } => {
                    let call = crate::jsast::call(
                        crate::jsast::member(crate::jsast::id(SHIM_NAMESPACE), member),
                        args,
                    );
                    if *returns {
                        vec![crate::jsast::ret(call)]
                    } else {
                        vec![crate::jsast::expr_stmt(call)]
                    }
                }
                AllocShimBody::Forward { callee, returns } => {
                    let call = crate::jsast::call(crate::jsast::id(callee.as_str()), args);
                    if *returns {
                        vec![crate::jsast::ret(call)]
                    } else {
                        vec![crate::jsast::expr_stmt(call)]
                    }
                }
            };
            let mut decl = crate::jsast::function(item.name.as_str(), params.clone(), body_stmts);
            if opts.minify().is_enabled() {
                crate::minify::shorten_locals_for_measurement(&mut decl);
            }
            let mut stmts = Vec::with_capacity(2);
            if opts.comments() && !item.debug_path.is_empty() {
                stmts.push(crate::jsast::comment(item.debug_path.clone()));
            }
            stmts.push(decl);
            let style = if opts.minify().is_enabled() {
                crate::jsast::Style::compact()
            } else {
                crate::jsast::Style::Readable
            };
            crate::jsast::program_to_string_styled_for_target(&stmts, style, opts.ecma_target())
        }
        SynthesizedItem::ExternImport {
            exported_name,
            module,
        } => {
            let local = item.name.as_str();
            let mut out = String::new();
            if opts.comments() && !item.debug_path.is_empty() {
                push_item_comment(&mut out, &item.debug_path);
            }
            if exported_name == "default" {
                out.push_str("import ");
                out.push_str(local);
                out.push_str(" from ");
            } else if exported_name == local {
                out.push_str("import { ");
                out.push_str(exported_name);
                out.push_str(" } from ");
            } else {
                out.push_str("import { ");
                out.push_str(exported_name);
                out.push_str(" as ");
                out.push_str(local);
                out.push_str(" } from ");
            }
            mires_object::ident::write_js_string(&mut out, module);
            out.push_str(";\n");
            out
        }
        SynthesizedItem::GlobalAsmPoison { message } => {
            let mut out = String::new();
            if opts.comments() && !item.debug_path.is_empty() {
                push_item_comment(&mut out, &item.debug_path);
            }
            out.push_str("let ");
            out.push_str(item.name.as_str());
            out.push_str(" = ");
            out.push_str(SHIM_NAMESPACE);
            out.push_str(".js_abort(");
            mires_object::ident::write_js_string(&mut out, message);
            out.push_str(");\n");
            out
        }
    }
}

impl<'a> LoweredProgram<'a> {
    /// Attribute measurements to the renamed body when a facade takes its name.
    fn apply_facade_pass(
        &mut self,
        install: impl FnOnce(
            &mut BTreeMap<JsName, LinkItem>,
            &mut Vec<JsName>,
            &Opts,
            &compile::LaneRun,
        ) -> Vec<(JsName, JsName)>,
    ) -> bool {
        let moved = install(
            &mut self.table,
            &mut self.reachable,
            &self.config.opts,
            &self.lane_run,
        );
        for (name, body) in &moved {
            self.lane_run.rename(name, body);
            self.lex_facts.remove(name);
            self.lex_facts.remove(body);
        }
        !moved.is_empty()
    }

    fn install_facades(&mut self, dcx: &Sink) -> bool {
        let fat_str = self.lane_run.fat_str();
        let host_str_active = !fat_str && self.lane_run.host_str_mode().is_active();
        let mode = crate::lower::StrWireRepr::from_fat(fat_str);
        let bstr_prefix = match mode {
            crate::lower::StrWireRepr::Bytes => "$bstr$",
            crate::lower::StrWireRepr::FatSlice => "$fstr$",
            crate::lower::StrWireRepr::HostUtf16 => "$hstr$",
        };

        // Pre-scan `reachable` once so programs without eligible exported JIR functions or
        // `$bstr$`/`$fstr$`/`$hstr$` refs skip full-table `MarshalRecorder` key cloning,
        // `collect_panic_location_context` double scans, and `synthesize_converters_for`.
        let mut has_js_export_candidate = false;
        let mut has_bstr_facade_candidate = false;
        let mut has_bstr_converter_ref = false;

        let mut inspect_item = |name: &JsName, item: &LinkItem| -> bool {
            // `$` (0x24) precedes ASCII digits, letters, and `_`, so if the minimum ref starts
            // with a byte > `$` no ref can carry a `$bstr$`/`$fstr$`/`$hstr$` prefix.
            if !has_bstr_converter_ref
                && item.refs.first().is_some_and(|first| {
                    first.as_str().as_bytes().first().copied().unwrap_or(0) <= b'$'
                })
            {
                let prefixes: &[&str] = if host_str_active {
                    &[bstr_prefix, "$hstr$"]
                } else {
                    &[bstr_prefix]
                };
                'pfx: for &pfx in prefixes {
                    for r in item
                        .refs
                        .range::<str, _>((Bound::Included(pfx), Bound::Unbounded))
                        .take_while(|r| r.as_str().starts_with(pfx))
                    {
                        if !self.table.contains_key(r) {
                            has_bstr_converter_ref = true;
                            break 'pfx;
                        }
                    }
                }
            }
            if item.linkage.is_exported() {
                if let (Some(fn_semantic), Some(sig), Some(interns)) = (
                    item.jir.semantic(),
                    item.jir.fn_signature(),
                    item.jir.interns(),
                ) {
                    if !has_js_export_candidate && fn_semantic.is_js_export() {
                        has_js_export_candidate = true;
                    }
                    if !has_bstr_facade_candidate {
                        let s = name.as_str();
                        if s != "rust_begin_unwind" && !s.ends_with("17rust_begin_unwind") {
                            let types = &interns.types;
                            if sig.abi.caller_location
                                || sig
                                    .arguments
                                    .iter()
                                    .any(|ty| crate::lower::bstr::reaches_str(types, *ty))
                                || crate::lower::bstr::reaches_str(types, sig.result)
                            {
                                has_bstr_facade_candidate = true;
                            }
                        }
                    }
                }
            }
            has_js_export_candidate && has_bstr_facade_candidate && has_bstr_converter_ref
        };

        if self.reachable.len() * 4 >= self.table.len() {
            let reach_set: HashSet<&str> = self.reachable.iter().map(JsName::as_str).collect();
            for (name, item) in &self.table {
                if !reach_set.contains(name.as_str()) {
                    continue;
                }
                if inspect_item(name, item) {
                    break;
                }
            }
        } else {
            for name in &self.reachable {
                let Some(item) = self.table.get(name) else {
                    continue;
                };
                if inspect_item(name, item) {
                    break;
                }
            }
        }

        let pre_len = self.reachable.len();
        let js_export_changed = if has_js_export_candidate {
            self.apply_facade_pass(|table, reachable, opts, lane_run| {
                js_export_facades(table, reachable, lane_run.heap(), opts, |name| {
                    lane_run.str_repr_for(name)
                })
            })
        } else {
            false
        };
        let bstr_changed = if has_bstr_facade_candidate {
            self.apply_facade_pass(|table, reachable, opts, lane_run| {
                byte_string_facades(
                    dcx,
                    table,
                    reachable,
                    |name| lane_run.str_repr_for(name),
                    opts,
                )
            })
        } else {
            false
        };
        if has_bstr_converter_ref
            || js_export_changed
            || bstr_changed
            || self.reachable.len() != pre_len
        {
            let native_vec_enabled = self.lane_run.native_vec_enabled();
            crate::lower::bstr::synthesize_converters_for(
                &mut self.table,
                &mut self.reachable,
                native_vec_enabled,
                mode,
                &self.config.opts,
            );
            if host_str_active {
                crate::lower::bstr::synthesize_converters_for(
                    &mut self.table,
                    &mut self.reachable,
                    native_vec_enabled,
                    crate::lower::StrWireRepr::HostUtf16,
                    &self.config.opts,
                );
            }
        }
        js_export_changed || bstr_changed || self.reachable.len() != pre_len
    }

    fn finalize(mut self, dcx: &Sink, label: &str) -> FinalizedProgram<'a> {
        let _finalize_scope = crate::profile::scope("link.finalize");
        let facades_changed =
            crate::profile::time("link.finalize.facades", || self.install_facades(dcx));
        if facades_changed {
            let _prof = crate::profile::scope("link.finalize.rereach");
            (self.reachable, self.parent_idx) = reach_indexed(dcx, &self.table, &self.config.opts);
        }

        // Reconcile RSC client/server export classification against the post-optimization,
        // post-facade item graph so devirtualized/inlined hook calls move into the client chunk
        // cleanly before single-vs-split layout and chunk planning.
        self.config.reconcile_rsc_after_opt(dcx, &self.table, true);

        let opts = self.config.opts.clone();
        let is_single = matches!(self.config.target, LinkTarget::Single { .. });
        let unit_test_main = if is_single {
            self.test_main.filter(|sym| self.table.contains_key(*sym))
        } else {
            None
        };
        let is_dev_esm = matches!(
            self.config.target,
            LinkTarget::Single {
                output: Some(_),
                ..
            }
        ) && opts.use_dev_modules()
            && opts.optimization_report().is_none();

        let mut precomputed_local_spec = if is_single
            && !is_dev_esm
            && opts.optimization_report().is_none()
            && self.conflicts.is_none()
        {
            Some(compute_local_runtime_specialization(
                &opts,
                &self.table,
                &self.reachable,
                unit_test_main,
                self.box_sym_prescan,
            ))
        } else {
            None
        };

        // Release heavy decoded JIR bodies, evicted headers, origin tables, backing `Object`s,
        // and `Interns` before `link_dedup` allocates peak buffers. Summaries stay intact (no
        // hollowing) until the `LinkItem -> EmittedItem` transition drops all remaining JIR
        // payloads structurally. Keep backing `Object`s in `dev_esm` when `cgu_map` is non-empty
        // so CGU partition buckets are extracted during `EmittedItem` conversion.
        if is_single
            && (!is_dev_esm || self.cgu_map.is_empty())
            && opts.optimization_report().is_none()
            && self.conflicts.is_none()
        {
            let _prof = crate::profile::scope("link.release_jir_bodies");
            release_jir_bodies_for_dedup(&mut self.table);
        }

        let mut dedup = crate::profile::time("link.dedup", || {
            crate::link_dedup::merge_duplicates(
                &mut self.table,
                &self.reachable,
                &BTreeSet::new(),
                &opts,
                self.conflicts.as_mut(),
            )
        });
        if dedup.references_changed() {
            for rewritten in dedup.rewritten_items() {
                self.lex_facts.remove(rewritten);
            }
            for rec in dedup.records() {
                self.lex_facts.remove(&rec.winner);
                for victim in &rec.merged {
                    self.lex_facts.remove(victim);
                }
            }
            let _prof = crate::profile::scope("link.finalize.rereach");
            (self.reachable, self.parent_idx) = reach_indexed(dcx, &self.table, &opts);
            dedup.retain_reachable(&self.reachable);
            self.config.reconcile_rsc_after_opt(dcx, &self.table, false);
        }
        if opts.needs_lane_telemetry() {
            self.lane_run.retain_reachable(&self.reachable);
        }
        report_wasm_bindgen_imports(dcx, &self.table, &self.reachable, &self.parent_idx);

        match self.config.target {
            LinkTarget::Split {
                output,
                shared_name,
                chunks,
                rsc_mode,
            } => {
                debug_assert!(
                    self.test_main.is_none(),
                    "test_main must always resolve to LinkTarget::Single"
                );
                // The partition owns all split layouts, including the primary module. An item
                // reachable from the primary may actually need to be initialized in shared.
                let planned = chunks::plan_chunks(
                    dcx,
                    &opts,
                    &self.table,
                    &self.cgu_map,
                    &shared_name,
                    &chunks,
                    &rsc_mode,
                    label,
                );
                let table = convert_table_to_emitted(
                    self.table,
                    &self.cgu_map,
                    &mut self.lex_facts,
                    &mut self.root_item_ids,
                );
                FinalizedProgram {
                    table,
                    opts,
                    conflicts: self.conflicts,
                    lane_run: self.lane_run,
                    caches: self.caches,
                    plan: FinalizedEmitPlan::SplitChunks {
                        output,
                        shared_name,
                        planned,
                    },
                }
            }
            LinkTarget::Single { output, use_client } => {
                let (stubs, layout) = finalize_single_unit_layout(
                    dcx,
                    &self.table,
                    &self.cgu_map,
                    &self.reachable,
                    &self.parent_idx,
                );
                if let Some(out_path) = output
                    .filter(|_| opts.use_dev_modules() && opts.optimization_report().is_none())
                {
                    let table = convert_table_to_emitted(
                        self.table,
                        &self.cgu_map,
                        &mut self.lex_facts,
                        &mut self.root_item_ids,
                    );
                    return FinalizedProgram {
                        table,
                        opts,
                        conflicts: self.conflicts,
                        lane_run: self.lane_run,
                        caches: self.caches,
                        plan: FinalizedEmitPlan::DevEsm {
                            out_path,
                            use_client,
                            layout,
                            stubs,
                            reachable: self.reachable,
                            test_main: unit_test_main,
                        },
                    };
                }
                let local_runtime_spec = precomputed_local_spec.take().unwrap_or_else(|| {
                    compute_local_runtime_specialization(
                        &opts,
                        &self.table,
                        &self.reachable,
                        unit_test_main,
                        self.box_sym_prescan,
                    )
                });
                let (table, report_table) = if opts.optimization_report().is_some() {
                    let emitted = convert_table_ref_to_emitted(
                        &self.table,
                        &self.cgu_map,
                        &self.lex_facts,
                        &self.root_item_ids,
                    );
                    (emitted, Some(self.table))
                } else {
                    (
                        convert_table_to_emitted(
                            self.table,
                            &self.cgu_map,
                            &mut self.lex_facts,
                            &mut self.root_item_ids,
                        ),
                        None,
                    )
                };
                FinalizedProgram {
                    table,
                    opts,
                    conflicts: self.conflicts,
                    lane_run: self.lane_run,
                    caches: self.caches,
                    plan: FinalizedEmitPlan::SingleUnit {
                        output,
                        use_client,
                        layout,
                        stubs,
                        test_main: unit_test_main,
                        local_runtime_spec,
                        report_table,
                        reachable: self.reachable,
                        parent_idx: self.parent_idx,
                        dedup,
                        pruned_dropped_items: self.pruned_dropped_items,
                        pruned_dropped_bytes: self.pruned_dropped_bytes,
                    },
                }
            }
        }
    }
}

fn compute_local_runtime_specialization(
    opts: &Opts,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    test_main: Option<&str>,
    prescan: BoxSymPrescan,
) -> emit::LocalRuntimeSpecialization {
    if !opts.is_optimized() {
        return emit::LocalRuntimeSpecialization::CONSERVATIVE;
    }
    let items: Vec<&LinkItem> = reachable
        .iter()
        .filter_map(|name| table.get(name))
        .collect();
    select_local_runtime_specialization_with_prescan(opts, 1, &items, false, test_main, prescan)
}

fn finalize_single_unit_layout(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    cgu_map: &partition::CguPartitionMap,
    reachable: &[JsName],
    parent_idx: &[u32],
) -> (Vec<EmittedItem>, Vec<FinalizedStep>) {
    // When a large fraction of `table` is reachable (typical on whole-program builds), scan
    // the already-sorted `BTreeMap` once to obtain sorted live `&LinkItem`s, zombie presence,
    // and the O(1) live membership set — avoiding 3 separate full `BTreeMap::get` passes and
    // an `O(N log N)` name sort across `zombies`, `stubs`, and `layout`.
    let dense_live = if reachable.len() * 4 >= table.len() {
        let live_set: HashSet<&str> = reachable.iter().map(JsName::as_str).collect();
        if live_set.len() == reachable.len() {
            let mut sorted_live: Vec<&LinkItem> = Vec::with_capacity(reachable.len());
            let mut has_zombies = false;
            for (name, item) in table {
                if live_set.contains(name.as_str()) {
                    if !item.zombies.is_empty() {
                        has_zombies = true;
                    }
                    sorted_live.push(item);
                }
            }
            Some((sorted_live, live_set, has_zombies))
        } else {
            None
        }
    } else {
        None
    };

    {
        let _prof = crate::profile::scope("link.finalize.zombies");
        let has_zombies = match &dense_live {
            Some((_, _, has)) => *has,
            None => reachable
                .iter()
                .any(|name| table.get(name).is_some_and(|item| !item.zombies.is_empty())),
        };
        if has_zombies {
            let parents = materialize_parents(reachable, parent_idx);
            report_zombies(dcx, table, reachable, &parents, None, &mut BTreeSet::new());
        }
    }
    let stubs = crate::profile::time("link.finalize.stubs", || match &dense_live {
        Some((sorted_live, live_set, _)) => {
            stub_missing_checked_with_live(dcx, table, sorted_live, live_set)
        }
        None => stub_missing_checked(dcx, table, reachable),
    });
    let placed = crate::profile::time("link.finalize.layout", || match &dense_live {
        Some((sorted_live, _, _)) => layout_sorted_items(sorted_live),
        None => layout(table, reachable),
    });
    let layout = crate::profile::time("link.finalize.statics", || {
        statics::initialize_all(dcx, placed)
            .into_iter()
            .map(|step| match step {
                InitializedItem::Single(item) => FinalizedStep::Item(item.name.clone()),
                InitializedItem::Cycle(items) => FinalizedStep::Cycle(
                    items
                        .into_iter()
                        .map(|item| EmittedItem::from_link_item(item, cgu_map))
                        .collect(),
                ),
            })
            .collect()
    });
    (stubs, layout)
}

fn prune_unreachable_table(
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    test_main: Option<&str>,
) -> (usize, usize) {
    let mut keep: HashSet<&str> = HashSet::with_capacity(reachable.len() + 2);
    for name in reachable {
        keep.insert(name.as_str());
    }
    if let Some(sym) = test_main {
        keep.insert(sym);
    }
    keep.insert(SHIM_NAMESPACE);
    if table.len() <= keep.len() && table.keys().all(|name| keep.contains(name.as_str())) {
        return (0, 0);
    }
    let mut dropped_items = 0usize;
    let mut dropped_bytes = 0usize;
    let mut pruned: Vec<LinkItem> = Vec::with_capacity(table.len().saturating_sub(reachable.len()));
    let mut kept = BTreeMap::new();
    for (name, item) in std::mem::take(table) {
        if keep.contains(name.as_str()) {
            kept.insert(name, item);
        } else {
            dropped_items += 1;
            dropped_bytes += item.js.len();
            pruned.push(item);
        }
    }
    *table = kept;
    if pruned.len() > 2048 && crate::par::num_threads() > 1 {
        drop(crate::par::map_owned(pruned, drop));
    } else {
        drop(pruned);
    }
    (dropped_items, dropped_bytes)
}

fn release_table_object_sections(
    table: &BTreeMap<JsName, LinkItem>,
    keep_bodies: bool,
    origin_policy: partition::OriginPolicy,
    caches: Option<&crate::daemon::LinkCaches>,
) {
    // Daemon mode caches `Arc<Object>` across links in `ObjectFileCache`; never hollow shared
    // section buffers while a daemon cache is active.
    if caches.is_some() {
        return;
    }
    let mut seen: HashSet<usize> = HashSet::new();
    for item in table.values() {
        if let Some(obj) = item.jir.object() {
            let key = std::sync::Arc::as_ptr(obj) as usize;
            if seen.insert(key) {
                let keep_origins = origin_policy.needs_for_object(obj);
                obj.release_decoded_sections(keep_bodies, keep_origins);
            }
        }
    }
}

#[expect(
    dead_code,
    reason = "payloads are held solely to be dropped in parallel across worker threads"
)]
enum ReleasedJirPayload {
    Object(Box<mires_object::object::Object>),
    Interns(Box<crate::jir::interns::Interns>),
    Decoded {
        body: Option<Box<crate::jir::Body>>,
        header: Option<Box<crate::item::FnBodyHeader>>,
        origins: Option<Box<crate::jir::origin::OriginTable>>,
    },
}

/// Drops heavy JIR bodies, evicted headers, origin tables, backing `Object`s, and `Interns` in
/// parallel before `link_dedup::merge_duplicates` runs, keeping `ItemSummary` intact until the
/// `LinkItem -> EmittedItem` type transition drops all remaining JIR payloads structurally.
fn release_jir_bodies_for_dedup(table: &mut BTreeMap<JsName, LinkItem>) {
    if crate::par::num_threads() <= 1 {
        for item in table.values_mut() {
            match std::mem::take(&mut item.jir) {
                crate::item::LinkJir::Decoded { summary, .. }
                | crate::item::LinkJir::EvictedFn { summary, .. }
                | crate::item::LinkJir::Encoded { summary, .. }
                | crate::item::LinkJir::SummaryOnly { summary, .. } => {
                    item.jir = crate::item::LinkJir::SummaryOnly {
                        summary,
                        linked_interns: None,
                    };
                }
                crate::item::LinkJir::Synthesized => {}
            }
        }
        return;
    }

    let mut heavy: Vec<ReleasedJirPayload> = Vec::new();
    let mut payloads: Vec<Option<ReleasedJirPayload>> = Vec::with_capacity(table.len());

    for item in table.values_mut() {
        match std::mem::take(&mut item.jir) {
            crate::item::LinkJir::Encoded {
                summary,
                object,
                linked_interns,
            } => {
                item.jir = crate::item::LinkJir::SummaryOnly {
                    summary,
                    linked_interns: None,
                };
                if let Ok(owned) = std::sync::Arc::try_unwrap(object) {
                    heavy.push(ReleasedJirPayload::Object(Box::new(owned)));
                }
                if let Some(owned) =
                    linked_interns.and_then(|arc| std::sync::Arc::try_unwrap(arc).ok())
                {
                    heavy.push(ReleasedJirPayload::Interns(Box::new(owned)));
                }
            }
            crate::item::LinkJir::Decoded {
                summary,
                object,
                linked_interns,
                body,
                origins,
            } => {
                item.jir = crate::item::LinkJir::SummaryOnly {
                    summary,
                    linked_interns: None,
                };
                if let Some(owned) = object.and_then(|arc| std::sync::Arc::try_unwrap(arc).ok()) {
                    heavy.push(ReleasedJirPayload::Object(Box::new(owned)));
                }
                if let Some(owned) =
                    linked_interns.and_then(|arc| std::sync::Arc::try_unwrap(arc).ok())
                {
                    heavy.push(ReleasedJirPayload::Interns(Box::new(owned)));
                }
                payloads.push(Some(ReleasedJirPayload::Decoded {
                    body: Some(body),
                    header: None,
                    origins,
                }));
            }
            crate::item::LinkJir::EvictedFn {
                summary,
                object,
                linked_interns,
                header,
                origins,
            } => {
                item.jir = crate::item::LinkJir::SummaryOnly {
                    summary,
                    linked_interns: None,
                };
                if let Ok(owned) = std::sync::Arc::try_unwrap(object) {
                    heavy.push(ReleasedJirPayload::Object(Box::new(owned)));
                }
                if let Some(owned) =
                    linked_interns.and_then(|arc| std::sync::Arc::try_unwrap(arc).ok())
                {
                    heavy.push(ReleasedJirPayload::Interns(Box::new(owned)));
                }
                payloads.push(Some(ReleasedJirPayload::Decoded {
                    body: None,
                    header: Some(header),
                    origins,
                }));
            }
            crate::item::LinkJir::SummaryOnly {
                summary,
                linked_interns,
            } => {
                item.jir = crate::item::LinkJir::SummaryOnly {
                    summary,
                    linked_interns: None,
                };
                if let Some(owned) =
                    linked_interns.and_then(|arc| std::sync::Arc::try_unwrap(arc).ok())
                {
                    heavy.push(ReleasedJirPayload::Interns(Box::new(owned)));
                }
            }
            crate::item::LinkJir::Synthesized => {}
        }
    }

    if !heavy.is_empty() {
        if payloads.is_empty() {
            payloads = heavy.into_iter().map(Some).collect();
        } else {
            let base_len = payloads.len();
            let stride = (base_len / heavy.len()).max(1);
            for (idx, payload) in heavy.into_iter().enumerate() {
                let target = (idx * stride) % base_len;
                let displaced = payloads[target].replace(payload);
                payloads.push(displaced);
            }
        }
    }

    if payloads.len() > 1 {
        crate::par::for_each_mut(&mut payloads, |slot| {
            *slot = None;
        });
    }
}

/// Consumes `table`, transitioning every `LinkItem` into a JIR-free [`EmittedItem`] and dropping
/// all remaining [`crate::item::LinkJir`] payloads (including summaries) in parallel.
fn convert_table_to_emitted(
    table: BTreeMap<JsName, LinkItem>,
    cgu_map: &partition::CguPartitionMap,
    lex_facts: &mut BTreeMap<JsName, partition::cache::ItemLexFacts>,
    root_item_ids: &mut BTreeMap<JsName, crate::jir::ItemId>,
) -> BTreeMap<JsName, EmittedItem> {
    let _prof = crate::profile::scope("link.to_emitted");
    let use_par = crate::par::num_threads() > 1 && table.len() > 256;
    let mut emitted = BTreeMap::new();
    let mut jirs: Vec<Option<crate::item::LinkJir>> = if use_par {
        Vec::with_capacity(table.len())
    } else {
        Vec::new()
    };
    for (name, item) in table {
        let facts = lex_facts.remove(&name);
        let cached_root_id = root_item_ids.remove(&name);
        let (emitted_item, jir) = EmittedItem::from_link_item_splitting_jir_with_facts(
            item,
            cgu_map,
            facts,
            cached_root_id,
        );
        emitted.insert(name, emitted_item);
        if use_par && !matches!(jir, crate::item::LinkJir::Synthesized) {
            jirs.push(Some(jir));
        }
    }
    if jirs.len() > 1 {
        crate::par::for_each_mut(&mut jirs, |slot| {
            *slot = None;
        });
    }
    emitted
}

fn convert_table_ref_to_emitted(
    table: &BTreeMap<JsName, LinkItem>,
    cgu_map: &partition::CguPartitionMap,
    lex_facts: &BTreeMap<JsName, partition::cache::ItemLexFacts>,
    root_item_ids: &BTreeMap<JsName, crate::jir::ItemId>,
) -> BTreeMap<JsName, EmittedItem> {
    table
        .iter()
        .map(|(name, item)| {
            (
                name.clone(),
                EmittedItem::from_link_item_ref_with_facts(
                    item,
                    cgu_map,
                    lex_facts.get(name).cloned(),
                    root_item_ids.get(name).copied(),
                ),
            )
        })
        .collect()
}

fn parallel_drop_cleanup<E: Send>(
    table: BTreeMap<JsName, EmittedItem>,
    lane_run: compile::LaneRun,
    extra: E,
) {
    if table.len() <= 2048 || crate::par::num_threads() <= 1 {
        drop(table);
        drop(lane_run);
        drop(extra);
        return;
    }
    std::thread::scope(|scope| {
        scope.spawn(|| {
            drop(lane_run);
            drop(extra);
        });
        let mut entries: Vec<Option<(JsName, EmittedItem)>> = table.into_iter().map(Some).collect();
        crate::par::for_each_mut(&mut entries, |slot| {
            *slot = None;
        });
    });
}

fn ordered_items<'a>(
    table: &'a BTreeMap<JsName, EmittedItem>,
    layout: &'a [FinalizedStep],
    stubs: &'a [EmittedItem],
) -> Vec<&'a EmittedItem> {
    let mut ordered: Vec<&EmittedItem> = Vec::with_capacity(layout.len() + stubs.len());
    for step in layout {
        match step {
            FinalizedStep::Item(name) => {
                if let Some(item) = table.get(name) {
                    ordered.push(item);
                }
            }
            FinalizedStep::Cycle(items) => ordered.extend(items.iter()),
        }
    }
    ordered.extend(stubs.iter());
    ordered
}

impl FinalizedProgram<'_> {
    fn emit(
        self,
        dcx: &Sink,
        sources: &BTreeMap<String, String>,
        label: &str,
        profile_session: Option<&crate::profile::LinkProfileSession>,
    ) -> String {
        let Self {
            table,
            opts,
            conflicts,
            lane_run,
            caches,
            plan,
        } = self;
        match plan {
            FinalizedEmitPlan::DevEsm {
                out_path,
                use_client,
                layout,
                stubs,
                reachable,
                test_main,
            } => {
                let out = crate::profile::time("link.dev_esm", || {
                    dev_esm::emit_dev_esm(dev_esm::DevEsmEmitInput {
                        dcx,
                        opts: &opts,
                        sources,
                        table: &table,
                        reachable: &reachable,
                        stubs: &stubs,
                        layout: &layout,
                        out_path,
                        test_main,
                        use_client,
                        caches,
                    })
                });
                write_sidecar_reports(dcx, &opts, &conflicts, &lane_run);
                {
                    let _prof = crate::profile::scope("link.cleanup");
                    if should_skip_cli_exit_cleanup(dcx, caches) {
                        std::mem::forget((table, lane_run, reachable, layout, stubs, conflicts));
                    } else {
                        parallel_drop_cleanup(table, lane_run, (reachable, layout, stubs));
                    }
                }
                out.entry_js
            }
            FinalizedEmitPlan::SplitChunks {
                output,
                shared_name,
                planned,
            } => {
                let Some(planned) = planned else {
                    return String::new();
                };
                let Some((mut printed, deployment)) = write_chunks(WriteChunksInput {
                    dcx,
                    opts: &opts,
                    sources,
                    table: &table,
                    output,
                    shared_name: &shared_name,
                    planned: &planned,
                    label,
                    lane: &lane_run,
                }) else {
                    return String::new();
                };
                write_sidecar_reports(dcx, &opts, &conflicts, &lane_run);
                if dcx.errors() == 0 {
                    crate::profile::time("link.manifest", || {
                        finalize_deployment_manifest(dcx, output, deployment);
                    });
                }
                let text = std::mem::take(&mut printed.text);
                {
                    let _prof = crate::profile::scope("link.cleanup");
                    if should_skip_cli_exit_cleanup(dcx, caches) {
                        std::mem::forget((printed, table, lane_run, planned, conflicts));
                    } else {
                        drop(printed);
                        parallel_drop_cleanup(table, lane_run, planned);
                    }
                }
                text
            }
            FinalizedEmitPlan::SingleUnit {
                output,
                use_client,
                layout,
                stubs,
                test_main,
                local_runtime_spec,
                report_table,
                reachable,
                parent_idx,
                dedup,
                pruned_dropped_items,
                pruned_dropped_bytes,
            } => {
                let dest = match output {
                    Some(path) if use_client => UnitDest::ClientEntryFile(path.to_path_buf()),
                    other => UnitDest::from_opt_path(other),
                };
                let unit = Unit {
                    label: label.to_owned(),
                    dest,
                    items: ordered_items(&table, &layout, &stubs),
                    exports: BTreeSet::new(),
                    test_main,
                };
                let mut printed = crate::profile::time("link.print", || {
                    print_units(
                        dcx,
                        &opts,
                        sources,
                        std::slice::from_ref(&unit),
                        lane_run.wide_byte_views(),
                        lane_run.world2_mode(),
                        emit::InlineRuntime::Local(local_runtime_spec),
                    )
                });
                let deployment = crate::profile::time("link.manifest", || {
                    build_deployment_manifest(
                        &opts,
                        &unit,
                        &mut printed,
                        label,
                        output,
                        false,
                        lane_run.react_report(),
                    )
                });
                let mut printed = printed.pop().expect("one primary unit");
                if let (Some(report_path), Some(link_table)) =
                    (opts.optimization_report(), &report_table)
                {
                    let parents = materialize_parents(&reachable, &parent_idx);
                    let cost_profile_json =
                        profile_session.and_then(crate::profile::LinkProfileSession::snapshot_json);
                    crate::report::write(&crate::report::ReportInput {
                        dcx,
                        opts: &opts,
                        path: Path::new(report_path),
                        label,
                        program_bytes: printed.text.len(),
                        item_bytes: &printed.item_bytes,
                        synthesized_bytes: printed.synthesized_bytes,
                        table: link_table,
                        reachable: &reachable,
                        parents: &parents,
                        dedup: &dedup,
                        lane: Some(&lane_run),
                        cost_profile_json: cost_profile_json.as_deref(),
                        pruned_dropped_items,
                        pruned_dropped_bytes,
                    });
                }
                write_sidecar_reports(dcx, &opts, &conflicts, &lane_run);

                if let Some(path) = output.filter(|_| dcx.errors() == 0) {
                    crate::profile::time("link.manifest", || {
                        finalize_deployment_manifest(dcx, path, deployment);
                    });
                }

                let text = std::mem::take(&mut printed.text);
                {
                    let _prof = crate::profile::scope("link.cleanup");
                    if should_skip_cli_exit_cleanup(dcx, caches) {
                        std::mem::forget((
                            printed,
                            table,
                            lane_run,
                            reachable,
                            layout,
                            stubs,
                            dedup,
                            report_table,
                            conflicts,
                        ));
                    } else {
                        drop(printed);
                        parallel_drop_cleanup(
                            table,
                            lane_run,
                            (reachable, layout, stubs, dedup, report_table),
                        );
                    }
                }
                text
            }
        }
    }
}

/// Deduplicates, walks, reports and prints. The whole link step, once the items are in hand.
///
/// `path` is where the program is about to be written, which is what a source map is named after
/// and what the `sourceMappingURL` comment points at. Writing the `.map` happens here rather than
/// at the call site because this is the only place that holds both the program text and the line
/// each item landed on.
#[cfg(test)]
fn resolve(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    items: Vec<LinkItem>,
    label: &str,
    path: Option<&Path>,
    test_main: Option<&str>,
) -> String {
    let empty_specs = BTreeSet::new();
    resolve_with_inputs(
        dcx,
        opts,
        sources,
        LinkInputs::Raw {
            items,
            source_ranks: Vec::new(),
            cgu_map: partition::CguPartitionMap::default(),
        },
        ResolveTarget {
            label,
            crate_name: label,
            path,
            test_main,
            caches: None,
            rsc_split: crate::env::RscSplitMode::Off,
            rsc_client_specifiers: &empty_specs,
            rsc_local_dirs: &[],
            profile_session: None,
        },
    )
}

#[cfg(test)]
fn resolve_with_rsc_split(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    items: Vec<LinkItem>,
    label: &str,
    path: Option<&Path>,
    rsc_split: bool,
) -> String {
    let empty_specs = BTreeSet::new();
    resolve_with_rsc_mode_and_specs(
        dcx,
        opts,
        sources,
        items,
        label,
        path,
        crate::env::RscSplitMode::from_bool(rsc_split),
        &empty_specs,
        &[],
    )
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test harness mirrors ResolveTarget fields for RSC split tests"
)]
fn resolve_with_rsc_split_and_specs(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    items: Vec<LinkItem>,
    label: &str,
    path: Option<&Path>,
    rsc_split: bool,
    rsc_client_specifiers: &BTreeSet<String>,
    rsc_local_dirs: &[PathBuf],
) -> String {
    resolve_with_rsc_mode_and_specs(
        dcx,
        opts,
        sources,
        items,
        label,
        path,
        crate::env::RscSplitMode::from_bool(rsc_split),
        rsc_client_specifiers,
        rsc_local_dirs,
    )
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test harness mirrors ResolveTarget fields for RSC split tests"
)]
fn resolve_with_rsc_mode_and_specs(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    items: Vec<LinkItem>,
    label: &str,
    path: Option<&Path>,
    rsc_split: crate::env::RscSplitMode,
    rsc_client_specifiers: &BTreeSet<String>,
    rsc_local_dirs: &[PathBuf],
) -> String {
    resolve_with_inputs(
        dcx,
        opts,
        sources,
        LinkInputs::Raw {
            items,
            source_ranks: Vec::new(),
            cgu_map: partition::CguPartitionMap::default(),
        },
        ResolveTarget {
            label,
            crate_name: label,
            path,
            test_main: None,
            caches: None,
            rsc_split,
            rsc_client_specifiers,
            rsc_local_dirs,
            profile_session: None,
        },
    )
}

struct ResolveTarget<'a> {
    label: &'a str,
    crate_name: &'a str,
    path: Option<&'a Path>,
    test_main: Option<&'a str>,
    caches: Option<&'a crate::daemon::LinkCaches>,
    rsc_split: crate::env::RscSplitMode,
    rsc_client_specifiers: &'a BTreeSet<String>,
    rsc_local_dirs: &'a [PathBuf],
    profile_session: Option<&'a crate::profile::LinkProfileSession>,
}

/// Whether partitioned ThinLTO linking is active for `opts`, honoring `MIRES_THIN_LTO=on|off`
/// for opt-in/opt-out testing without rebuilding sysroots.
pub(crate) fn thin_lto_enabled(opts: &Opts) -> bool {
    if !opts.is_optimized() {
        return false;
    }
    if let Some(enabled) = crate::env::read_bool_knob(crate::env::EnvKnob::ThinLto) {
        return enabled;
    }
    opts.use_thin_lto()
}

fn resolve_with_inputs(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    inputs: LinkInputs,
    target: ResolveTarget<'_>,
) -> String {
    let Some(deduped) = crate::profile::time("link.dedup_items", || {
        DedupedTable::from_items(dcx, opts, inputs, &target)
    }) else {
        return String::new();
    };
    let profile_session = target.profile_session;
    deduped
        .select_lane(dcx)
        .run(dcx)
        .finalize(dcx, target.label)
        .emit(dcx, sources, target.label, profile_session)
}

fn write_sidecar_reports(
    dcx: &Sink,
    opts: &Opts,
    conflicts: &Option<Vec<ConflictRecord>>,
    lane_run: &compile::LaneRun,
) {
    if let (Some(dump_path), Some(conflicts)) = (opts.jir_dump_conflicts(), conflicts) {
        if let Err(err) = crate::jir::conflict::write(Path::new(dump_path), conflicts) {
            dcx.err(format!("error writing `{dump_path}`: {err}"));
        }
    }

    if let Some(mode) = crate::env::read_knob(crate::env::EnvKnob::ReactReport) {
        let mode = mode.trim();
        if mode == "1" || mode.eq_ignore_ascii_case("table") {
            if let Some(react) = lane_run.react_report() {
                dcx.write_stderr(&react.format_table());
            } else {
                dcx.write_stderr_line(
                    "React optimization report: none (no React components optimized)",
                );
            }
        } else if mode.eq_ignore_ascii_case("json") {
            match lane_run
                .react_report()
                .and_then(|react| react.to_json_pretty())
            {
                Some(json) => dcx.write_stderr_line(&json),
                None => dcx.write_stderr_line("null"),
            }
        }
    }
}

pub(super) fn collect_jir_link_dependencies(jir: &crate::item::LinkJir) -> Vec<JsName> {
    let mut deps = Vec::new();
    if let (Some(body), Some(interns)) = (jir.body(), jir.interns()) {
        // Cleanup edges can introduce an abort classifier, so prepare the shim namespace
        // even when the initial references omit it. The final graph may drop the import.
        deps.push(JsName::new(SHIM_NAMESPACE.to_owned()));
        deps.extend(
            body.link_dependencies()
                .into_iter()
                .filter_map(|name| interns.str(name).map(|name| JsName::new(name.to_owned()))),
        );
        if let Some(fn_body) = body.as_fn() {
            if matches!(
                fn_body.semantic,
                crate::jir::semantic::BodySemantic::JsExport
                    | crate::jir::semantic::BodySemantic::JsExportUnchecked
                    | crate::jir::semantic::BodySemantic::JsExportOut
                    | crate::jir::semantic::BodySemantic::JsMarshalToJs
                    | crate::jir::semantic::BodySemantic::JsMarshalFromJs
                    | crate::jir::semantic::BodySemantic::JsCodecToJs
                    | crate::jir::semantic::BodySemantic::JsCodecFromJs
            ) {
                deps.extend(
                    interns
                        .reachable_export_default_fns(
                            fn_body
                                .signature
                                .arguments
                                .iter()
                                .copied()
                                .chain([fn_body.signature.result]),
                        )
                        .into_iter()
                        .filter_map(|name| {
                            interns.str(name).map(|name| JsName::new(name.to_owned()))
                        }),
                );
            }
        }
    }
    deps
}

struct DecodedWaveEntry {
    res: Result<bool, String>,
    jir_deps: Option<Vec<JsName>>,
}

/// Decoded bodies can expose additional dependencies such as cleanup glue. Prepare their
/// transitive closure before lowering so a newly emitted reference has a definition.
fn decode_reachable_bodies(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    semantic: bool,
    opts: &Opts,
) {
    let mut decoded = 0usize;
    let mut with_body = 0usize;
    let mut prepared: BTreeSet<_> = reachable.iter().cloned().collect();
    let mut cursor = 0;
    let origin_policy = partition::origin_policy(opts);
    let parallel = crate::par::num_threads() > 1;
    while cursor < reachable.len() {
        let wave_end = reachable.len();
        let mut wave_results: BTreeMap<JsName, DecodedWaveEntry> = BTreeMap::new();
        if parallel && wave_end - cursor > 1 {
            let mut to_decode_names: Vec<JsName> = Vec::new();
            let mut seen_wave: BTreeSet<JsName> = BTreeSet::new();
            for name in &reachable[cursor..wave_end] {
                let Some(item) = table.get(name) else {
                    continue;
                };
                let needs_decode = match &item.jir {
                    crate::item::LinkJir::Encoded { summary, .. } => summary.has_body(),
                    crate::item::LinkJir::Decoded { origins, .. } => {
                        origin_policy.needs_for_jir(&item.jir) && origins.is_none()
                    }
                    crate::item::LinkJir::EvictedFn { .. } => true,
                    crate::item::LinkJir::Synthesized
                    | crate::item::LinkJir::SummaryOnly { .. } => false,
                };
                if needs_decode && seen_wave.insert(name.clone()) {
                    to_decode_names.push(name.clone());
                }
            }
            if to_decode_names.len() > 1 {
                let to_decode: Vec<(JsName, crate::item::LinkJir)> = to_decode_names
                    .into_iter()
                    .filter_map(|name| {
                        let item = table.get_mut(&name)?;
                        Some((name, std::mem::take(&mut item.jir)))
                    })
                    .collect();
                let decoded_wave = crate::par::map_owned(to_decode, |(name, mut jir)| {
                    let load_origins = origin_policy.needs_for_jir(&jir);
                    let res = jir.decode_with_origins(load_origins);
                    let jir_deps = semantic.then(|| collect_jir_link_dependencies(&jir));
                    (name, jir, DecodedWaveEntry { res, jir_deps })
                });
                for (name, jir, entry) in decoded_wave {
                    if let Some(item) = table.get_mut(&name) {
                        item.jir = jir;
                    }
                    wave_results.insert(name, entry);
                }
            }
        }
        while cursor < wave_end {
            let name = reachable[cursor].clone();
            cursor += 1;
            let Some(item) = table.get_mut(&name) else {
                continue;
            };
            if item.jir.has_body() {
                with_body += 1;
            }
            let (decode_res, cached_jir_deps) = match wave_results.remove(&name) {
                Some(entry) => (entry.res, entry.jir_deps),
                None => {
                    let load_origins = origin_policy.needs_for_jir(&item.jir);
                    (item.jir.decode_with_origins(load_origins), None)
                }
            };
            match decode_res {
                Ok(true) => decoded += 1,
                Ok(false) => {}
                Err(err) => {
                    dcx.err(format!(
                        "mires: {err}; rebuild the sysroot and dependencies \
                         (`cargo mires sysroot --clean`)"
                    ));
                }
            }
            if semantic {
                let mut dependencies = item.refs.clone();
                let jir_deps =
                    cached_jir_deps.unwrap_or_else(|| collect_jir_link_dependencies(&item.jir));
                dependencies.extend(jir_deps);
                for dependency in dependencies {
                    if table.contains_key(&dependency) && prepared.insert(dependency.clone()) {
                        reachable.push(dependency);
                    }
                }
            }
        }
    }
    if cfg!(debug_assertions) {
        let reachable: BTreeSet<&JsName> = reachable.iter().collect();
        assert!(
            table
                .iter()
                .filter(|(name, _)| !reachable.contains(name))
                .all(|(_, item)| item.jir.body().is_none()),
            "an unreachable body was decoded"
        );
    }
    if crate::env::read_bool_knob(crate::env::EnvKnob::JirSelfcheck) == Some(true) {
        dcx.write_stderr_line(&format!(
            "mires jir selfcheck: reachable items {}, with JIR body {with_body}, decoded {decoded}",
            reachable.len()
        ));
    }
}

/// Breadth-first search from the roots. Returns the reachable names and a compact parent-index
/// vector (`NO_PARENT` for roots) so caller chains are only materialized into a `HashMap` when
/// zombies or `--js-opt-report` actually inspect them.
fn reach_indexed(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    opts: &Opts,
) -> (Vec<JsName>, Vec<u32>) {
    let extra_roots = opts.roots();
    for root in extra_roots {
        if !table.contains_key(root.as_str()) {
            dcx.warn(format!(
                "`-Cllvm-args=js-root={root}` names no item in this program"
            ));
        }
    }

    let extra_set: HashSet<&str> = extra_roots.iter().map(String::as_str).collect();
    let roots: Vec<JsName> = table
        .iter()
        .filter(|(name, item)| item.linkage.is_root() || extra_set.contains(name.as_str()))
        .map(|(name, _)| name.clone())
        .collect();

    reach_from_indexed(table, &roots)
}

fn materialize_parents(reachable: &[JsName], parent_idx: &[u32]) -> HashMap<JsName, JsName> {
    let mut parents = HashMap::with_capacity(parent_idx.len());
    for (idx, &p_idx) in parent_idx.iter().enumerate() {
        if p_idx != NO_PARENT {
            parents.insert(reachable[idx].clone(), reachable[p_idx as usize].clone());
        }
    }
    parents
}

/// Breadth-first search from `roots` returning compact parent indices (`NO_PARENT` for roots).
///
/// Tracks every seen identifier (both in-table items and non-table JS globals/locals) in a
/// borrowed `HashSet<&str>` before probing `table`, cutting `BTreeMap` lookups and `JsName` clones
/// by an order of magnitude on large programs.
fn reach_from_indexed(
    table: &BTreeMap<JsName, LinkItem>,
    roots: &[JsName],
) -> (Vec<JsName>, Vec<u32>) {
    let by_name: Option<HashMap<&str, (&JsName, &LinkItem)>> = (table.len() > 1024).then(|| {
        let mut map = HashMap::with_capacity(table.len());
        for (key, item) in table {
            map.insert(key.as_str(), (key, item));
        }
        map
    });
    let lookup = |name: &JsName| -> Option<(&JsName, &LinkItem)> {
        match &by_name {
            Some(map) => map.get(name.as_str()).copied(),
            None => table.get_key_value(name),
        }
    };

    let init_cap = if by_name.is_some() {
        table.len() / 2
    } else {
        roots.len()
    };
    let mut queue: VecDeque<(&LinkItem, u32)> = VecDeque::with_capacity(init_cap.min(4096));
    let mut seen: Vec<JsName> = Vec::with_capacity(init_cap);
    let mut parent_idx: Vec<u32> = Vec::with_capacity(init_cap);
    let mut visited: HashSet<&str> = HashSet::with_capacity(init_cap);

    for root in roots {
        if let Some((key, item)) = lookup(root) {
            if visited.insert(key.as_str()) {
                let idx =
                    u32::try_from(seen.len()).expect("invariant: reachable item count fits in u32");
                seen.push(key.clone());
                parent_idx.push(NO_PARENT);
                queue.push_back((item, idx));
            }
        }
    }

    while let Some((item, cur_idx)) = queue.pop_front() {
        for referenced in &item.refs {
            // The intersection: an identifier that names no item is a local, a JS builtin or a
            // property, and none of those keep anything alive. A namer-shaped name (its `$h` hash
            // infix) that no item defines is a call the monomorphization collector proved
            // unreachable and therefore never produced; `stub_missing_checked` gives it a body that
            // throws. Recording misses in `visited` avoids probing `table` repeatedly for
            // ubiquitous JS globals like `Math` or `Object`.
            if !visited.insert(referenced.as_str()) {
                continue;
            }
            let Some((key, ref_item)) = lookup(referenced) else {
                continue;
            };
            let next_idx =
                u32::try_from(seen.len()).expect("invariant: reachable item count fits in u32");
            seen.push(key.clone());
            parent_idx.push(cur_idx);
            queue.push_back((ref_item, next_idx));
        }
    }

    (seen, parent_idx)
}

/// Breadth-first search from `roots`, which is what a chunk's contents are (see [`write_chunks`]).
fn reach_from(
    table: &BTreeMap<JsName, LinkItem>,
    roots: &[JsName],
) -> (Vec<JsName>, HashMap<JsName, JsName>) {
    let (seen, parent_idx) = reach_from_indexed(table, roots);
    let parents = materialize_parents(&seen, &parent_idx);
    (seen, parents)
}

/// Returns whether a reachable item is (or directly references) a `wasm-bindgen` external host
/// import (`wbg`, `__wbindgen_*`, or `__wbg_*`).
fn is_wasm_bindgen_import_item(item: &LinkItem) -> bool {
    if item.kind == ItemKind::Import {
        let src = item.debug_path.as_str();
        let js = item.js.as_str();
        if matches!(
            src,
            "wbg" | "__wbindgen_placeholder__" | "__wbindgen_externref_xform__"
        ) || js.contains("\"wbg\"")
            || js.contains("'wbg'")
            || js.contains("__wbindgen_")
            || js.contains("__wbg_")
        {
            return true;
        }
    }
    let name = item.name.as_str();
    name.starts_with("__wbindgen_") || name.starts_with("__wbg_")
}

/// Detects reachable `wasm-bindgen` external imports (`wbg` / `__wbindgen_*` / `__wbg_*`) and
/// emits a crisp, actionable diagnostic telling the user which Cargo features to switch instead
/// of letting broken WebAssembly host imports slip into the emitted JS bundle.
fn report_wasm_bindgen_imports(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    parent_idx: &[u32],
) {
    let mut hits: Vec<(&JsName, &LinkItem, usize)> = Vec::new();
    for (idx, name) in reachable.iter().enumerate() {
        let Some(item) = table.get(name) else {
            continue;
        };
        if is_wasm_bindgen_import_item(item) {
            hits.push((name, item, idx));
        }
    }
    if hits.is_empty() {
        return;
    }
    let (first_name, first_item, first_idx) = hits[0];
    let mut diag = dcx.struct_err(format!(
        "detected `wasm-bindgen` external import (`{}`): mires compiles Rust directly to \
         JavaScript without WebAssembly, so `wasm-bindgen` imports cannot be linked",
        if first_item.debug_path.is_empty() {
            first_name.as_str()
        } else {
            first_item.debug_path.as_str()
        }
    ));
    if hits.len() > 1 {
        diag.note(format!(
            "found {} reachable `wasm-bindgen` import(s) in total",
            hits.len()
        ));
    }
    diag.note(
        "disable `wasm-bindgen` / `js` features in Cargo.toml: e.g. use `uuid` with \
         `features = [\"v4\", \"rng-getrandom\"]` instead of `\"js\"`, disable `\"js\"` on \
         `getrandom`, and use `chrono` with `default-features = false`",
    );
    let mut cursor = first_idx;
    while parent_idx.get(cursor).copied().unwrap_or(NO_PARENT) != NO_PARENT {
        let p = parent_idx[cursor] as usize;
        let caller_name = &reachable[p];
        let caller_label = table
            .get(caller_name)
            .filter(|item| !item.debug_path.is_empty())
            .map(|item| item.debug_path.as_str())
            .unwrap_or_else(|| caller_name.as_str());
        diag.note(format!("required by `{caller_label}`"));
        cursor = p;
    }
    diag.emit();
}

/// Reports every zombie the program can reach, with the chain of items that reach it.
///
/// `chunk` names the chunk the walk started from, so a split program says which entry point is the
/// one that cannot be built. `reported` carries across the chunks of one program: an item two
/// chunks reach is one mistake, and is reported by the first chunk that reaches it.
fn report_zombies(
    dcx: &Sink,
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    parents: &HashMap<JsName, JsName>,
    chunk: Option<&str>,
    reported: &mut BTreeSet<JsName>,
) {
    // Filter to items carrying zombies before sorting so the common zero-zombie path skips
    // sorting the entire reachable symbol table; sorting the survivors keeps reports deterministic.
    let mut with_zombies: Vec<(&JsName, &LinkItem)> = reachable
        .iter()
        .filter_map(|name| {
            let item = table.get(name)?;
            (!item.zombies.is_empty()).then_some((name, item))
        })
        .collect();
    if with_zombies.is_empty() {
        return;
    }
    with_zombies.sort_by(|a, b| a.0.cmp(b.0));

    for (name, item) in with_zombies {
        if !reported.insert(name.clone()) {
            continue;
        }
        for zombie in &item.zombies {
            let mut diag = dcx.struct_err(format!("{}: {}", zombie.loc, zombie.message));
            diag.note(format!("in `{}`", item.debug_path));
            if let Some(chunk) = chunk {
                diag.note(format!("in the chunk `{chunk}`"));
            }
            // Walk back to the root, so the report says why this item is in the program at all.
            let mut current = name;
            let mut steps = 0;
            while let Some(parent) = parents.get(current) {
                let Some(parent_item) = table.get(parent) else {
                    break;
                };
                diag.note(format!("required by `{}`", parent_item.debug_path));
                current = parent;
                steps += 1;
                if steps == 16 {
                    diag.note("...");
                    break;
                }
            }
            diag.emit();
        }
    }
}

/// The reachable items: imports, then module level bindings, then everything else.
///
/// Imports come first because a module's bindings are its header, and because an imported name may
/// be read by a binding's initializer. They are ordered by `(module, binding)` — an import item's
/// `debug_path` is the module it imports from — which depends on nothing but the items themselves.
///
/// Function declarations hoist, so their order never matters. A `let` does not: a binding that
/// names another binding has to come after it. The dependency order among bindings is a
/// depth-first post-order over `refs`. Rust allows statics that name each other, and no order of
/// plain `let`s initializes those; [`layout`] keeps such a cycle together, and the printed program
/// initializes it in two steps (`link/statics.rs`). Here, for the measurements that only count
/// bytes, a cycle is listed member by member.
///
/// Only the items of `reachable` are placed. The walk that orders a binding after the bindings it
/// names follows `refs`, and in a chunk (see [`write_chunks`]) some of those belong to another file
/// and arrive through its `import` clause: following them into this file as well would declare one
/// name twice, which is a `SyntaxError` before the module runs.
///
/// A binding carrying a [`SourceOrder`] is placed before the rest and among its own kind in that
/// order. `view!` template cloners are what need it: a trace numbers them in declaration order, so
/// a program that declares the same cloners in another order is observably different from the
/// reference one. Nothing else is disturbed, because such a binding's initializer reads only
/// imports.
#[cfg(test)]
pub(crate) fn order<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) -> Vec<&'a LinkItem> {
    let mut out = Vec::with_capacity(reachable.len());
    for step in layout(table, reachable) {
        match step {
            Placed::Item(item) => out.push(item),
            Placed::Cycle(members) => out.extend(members.iter().copied()),
        }
    }
    out
}

/// [`order`], with each cycle among the bindings kept together as one [`Placed::Cycle`].
fn layout<'a>(table: &'a BTreeMap<JsName, LinkItem>, reachable: &[JsName]) -> Vec<Placed<'a>> {
    let mut names: Vec<&JsName> = reachable.iter().collect();
    names.sort_unstable();

    let mut items: Vec<&'a LinkItem> = Vec::with_capacity(names.len());
    for name in names {
        if let Some(item) = table.get(name) {
            items.push(item);
        }
    }
    layout_sorted_items(&items)
}

fn layout_sorted_items<'a>(items: &[&'a LinkItem]) -> Vec<Placed<'a>> {
    let mut imports: Vec<&'a LinkItem> = Vec::new();
    let mut bindings: Vec<&'a LinkItem> = Vec::new();
    let mut rest: Vec<&'a LinkItem> = Vec::with_capacity(items.len());

    for &item in items {
        if item.kind == ItemKind::Import {
            imports.push(item);
        } else if item.kind.is_binding() {
            bindings.push(item);
        } else {
            rest.push(item);
        }
    }

    imports.sort_by(|a, b| (&a.debug_path, &a.name).cmp(&(&b.debug_path, &b.name)));

    let mut out: Vec<Placed<'a>> = Vec::with_capacity(imports.len() + bindings.len() + rest.len());
    out.extend(imports.into_iter().map(Placed::Item));
    out.extend(statics::layout_bindings(&bindings));
    out.extend(rest.into_iter().map(Placed::Item));
    out
}

#[cfg(test)]
pub(crate) fn test_jir_i32_object_items(
    specs: &[TestJirFnSpec<'_>],
) -> (Vec<crate::item::JsItem>, crate::jir::interns::Interns) {
    use crate::item::{JirItem, JsItem, JsItemPayload};
    use crate::jir::interns::Interns;
    use crate::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
    use crate::jir::semantic::*;
    use crate::jir::types::*;
    use mires_object::index_vec::IndexVec;

    const I32: TypeId = TypeId(3);
    let mut interns = Interns::new();
    interns.intern_type(TypeDescriptor {
        id: I32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: true,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(I32)
        },
    });
    let mut items = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let local_hash = (idx as u64) + 1;
        let id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash,
            },
            instantiation: u128::from(local_hash),
        };
        let path = interns.intern_str(spec.debug_path);
        let ret_place = Place {
            local: LocalId(0),
            projection: Vec::new(),
            ty: I32,
        };
        let (blocks, refs, stmt_count) = match spec.kind {
            TestJirFnKind::Const(val) => (
                IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: ret_place,
                            value: Rvalue::Use(Operand {
                                ty: I32,
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: (val as u32) as u128,
                                    width: IntWidth::W32,
                                }),
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
                BTreeSet::new(),
                1usize,
            ),
            TestJirFnKind::Call(callee) => {
                let callee_hash = specs
                    .iter()
                    .position(|s| s.name == callee)
                    .map_or(999, |p| (p as u64) + 1);
                let callee_link = interns.intern_str(callee);
                (
                    IndexVec::from(vec![
                        BasicBlock {
                            cleanup: false,
                            statements: Vec::new(),
                            terminator: Terminator::Call(Call {
                                callee: Callee::Direct(DirectItemRef {
                                    item: ItemId {
                                        definition: DefinitionId {
                                            crate_id: 1,
                                            local_hash: callee_hash,
                                        },
                                        instantiation: u128::from(callee_hash),
                                    },
                                    link_name: callee_link,
                                }),
                                semantic: CallSemantic::Ordinary,
                                arguments: Vec::new(),
                                destination: ret_place,
                                target: Some(BlockId(1)),
                                unwind: Unwind::Continue,
                                track_caller: crate::jir::CallerLocation::None,
                            }),
                        },
                        BasicBlock {
                            cleanup: false,
                            statements: Vec::new(),
                            terminator: Terminator::Return,
                        },
                    ]),
                    BTreeSet::from([JsName::new(callee.to_owned())]),
                    0usize,
                )
            }
        };
        let block_count = blocks.len();
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: I32,
            }]),
            blocks,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: I32,
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let origins = OriginTable {
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Generated(path),
                source: None,
                local_name: None,
                inline_stack: Vec::new(),
            }]),
            statements: vec![OriginId(0); stmt_count],
            terminators: IndexVec::from(vec![OriginId(0); block_count]),
            locals: IndexVec::from(vec![OriginId(0)]),
            item_path: path,
            root: None,
        };
        let mut item = JsItem::new_jir(
            JsName::new(spec.name.to_owned()),
            ItemKind::Fn,
            refs,
            Vec::new(),
            spec.linkage.clone(),
            spec.debug_path.to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        if let Some(dts) = &spec.dts {
            item = item.with_dts(Some(dts.clone()));
        }
        items.push(item);
    }
    (items, interns)
}

#[cfg(test)]
pub(crate) enum TestJirFnKind<'a> {
    Const(i32),
    Call(&'a str),
}

#[cfg(test)]
pub(crate) struct TestJirFnSpec<'a> {
    pub name: &'a str,
    pub kind: TestJirFnKind<'a>,
    pub linkage: crate::item::Linkage,
    pub debug_path: &'a str,
    pub dts: Option<mires_jsast::dts::Dts>,
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use mires_jsast::artifact::EntryKind;

    use crate::item::{ItemMap, Linkage, CLEANUP_LOWERING_REQUIRED};
    use crate::jir::conflict::ConflictRelation;
    use crate::opts::DiscoverChunks;

    use super::emit::UnitDest;
    use super::*;

    #[test]
    fn semantic_preparation_follows_lazy_objects_without_retaining_unused_edges() {
        use crate::item::{JirItem, ObjectIdentity};
        use crate::jir::interns::Interns;
        use crate::jir::origin::OriginTable;
        use crate::jir::semantic::*;
        use crate::jir::types::*;

        // Independent objects deliberately use different string ID orders.
        let object = |name: &str, edges: &[&str], baseline: &[&str]| {
            let mut interns = Interns::new();
            let item_path = interns.intern_str(name);
            let ty = TypeId(1);
            interns.intern_type(TypeDescriptor {
                id: ty,
                name: None,
                kind: TypeKind::Tuple(vec![]),
                layout: LayoutFacts::zst(),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(ty)
                },
            });
            let id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 0,
                },
                instantiation: 0,
            };
            let body = Body::Vtable(VtableBody {
                item: id,
                concrete: ty,
                trait_ref: None,
                drop_in_place: None,
                size: 0,
                align: std::num::NonZeroU64::new(1).unwrap(),
                methods: edges
                    .iter()
                    .map(|edge| VtableMethod::TraitVPtr(interns.intern_str(edge)))
                    .collect(),
            });
            let origins = OriginTable::empty(item_path);
            let refs: BTreeSet<JsName> = baseline
                .iter()
                .map(|dep| JsName::new((*dep).to_owned()))
                .collect();
            let item = crate::item::JsItem::new_jir(
                JsName::new(name.to_owned()),
                ItemKind::Vtable,
                refs,
                vec![],
                Linkage::internal(),
                name.to_owned(),
                crate::item::JsItemPayload::encoded(JirItem { body, origins }),
            );
            let bytes = crate::item::write_object(
                &[item],
                name,
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            );
            crate::item::read_object(&bytes)
                .unwrap()
                .unwrap()
                .items
                .pop()
                .unwrap()
        };
        let items = [
            object("entry", &["cleanup"], &[]),
            object("__rt", &[], &[]),
            object("cleanup", &["missing", "entry"], &["support"]),
            object("support", &[], &[]),
            object("unused", &["entry"], &[]),
        ];
        let original: BTreeMap<_, _> = items
            .into_iter()
            .map(|item| (item.name.clone(), item))
            .collect();
        let roots = vec![JsName::new("entry".to_owned())];
        for semantic in [false, true] {
            let dcx = Sink::new();
            let mut table = original.clone();
            assert!(table.values().all(|item| item.jir.body().is_none()));
            let (mut prepared, _) = reach_from(&table, &roots);
            decode_reachable_bodies(&dcx, &mut table, &mut prepared, semantic, &Opts::default());
            assert_eq!(dcx.errors(), 0);
            let expected = if semantic {
                vec!["entry", "__rt", "cleanup", "support"]
            } else {
                vec!["entry"]
            };
            assert_eq!(
                prepared.iter().map(JsName::as_str).collect::<Vec<_>>(),
                expected
            );
            for (name, item) in &table {
                assert_eq!(item.jir.body().is_some(), prepared.contains(name));
                assert_eq!(
                    item.refs, original[name].refs,
                    "preparing cannot change printed references"
                );
            }
            assert_eq!(
                reach_from(&table, &roots).0,
                roots,
                "unused semantic candidates must be pruned"
            );
            if semantic {
                table
                    .get_mut(&roots[0])
                    .unwrap()
                    .refs
                    .insert(JsName::new("cleanup".to_owned()));
                assert_eq!(
                    reach_from(&table, &roots).0,
                    prepared.iter().filter(|name| name.as_str() != "__rt")
                        .cloned().collect::<Vec<_>>(),
                    "a retained cleanup keeps its support graph without retaining an unused runtime"
                );
            }
        }
    }

    fn unit_type_desc(id: crate::jir::types::TypeId) -> crate::jir::types::TypeDescriptor {
        use crate::jir::types::*;
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Tuple(vec![]),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(id),
        }
    }

    fn export_item_with_default_fn(
        name: &str,
        semantic: crate::jir::semantic::BodySemantic,
        default_fn_name: &str,
    ) -> LinkItem {
        use crate::item::{JirItem, ObjectIdentity};
        use crate::jir::interns::Interns;
        use crate::jir::origin::OriginTable;
        use crate::jir::semantic::*;
        use crate::jir::types::*;
        use crate::jir::{ExportFieldDefault, ExportFieldPolicy, ExportSchema};
        use mires_object::index_vec::IndexVec;

        let mut interns = Interns::new();
        let item_path = interns.intern_str(name);
        let cfg_name = interns.intern_str("Config");
        let def_link = interns.intern_str(default_fn_name);
        let unit_ty = TypeId(1);
        let cfg_ty = TypeId(2);
        interns.intern_type(unit_type_desc(unit_ty));
        let mut cfg_desc = unit_type_desc(cfg_ty);
        cfg_desc.name = Some(cfg_name);
        cfg_desc.kind = TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 7,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: cfg_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        };
        interns.intern_type(cfg_desc);
        interns.intern_export_schema(
            cfg_ty,
            ExportSchema::try_new(
                vec![],
                vec![(
                    VariantIdx(0),
                    FieldIdx(0),
                    ExportFieldPolicy::Wire {
                        rename: None,
                        default: ExportFieldDefault::Default(Some(DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 99,
                                },
                                instantiation: 0,
                            },
                            link_name: def_link,
                        })),
                        skip_if_none: false,
                    },
                )],
            )
            .expect("valid export schema"),
        );
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            locals: IndexVec::from(vec![
                Local {
                    ty: unit_ty,
                    role: LocalRole::Return,
                },
                Local {
                    ty: cfg_ty,
                    role: LocalRole::Argument,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            }]),
            semantic,
            signature: Signature {
                arguments: vec![cfg_ty],
                result: unit_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..Default::default()
                },
            },
        });
        use crate::jir::origin::{Origin, OriginId, OriginKind};
        let origins = OriginTable {
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Generated(item_path),
                source: None,
                inline_stack: vec![],
                local_name: None,
            }]),
            statements: vec![],
            terminators: IndexVec::from(vec![OriginId(0)]),
            locals: IndexVec::from(vec![OriginId(0), OriginId(0)]),
            item_path,
            root: None,
        };
        let item = crate::item::JsItem::new_jir(
            JsName::new(name.to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            vec![],
            Linkage::exported(name.into()),
            name.to_owned(),
            crate::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        let bytes = crate::item::write_object(
            &[item],
            name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        crate::item::read_object(&bytes)
            .unwrap()
            .unwrap()
            .items
            .pop()
            .unwrap()
    }

    fn plain_lazy_fn(name: &str, baseline_ref: Option<&str>) -> LinkItem {
        use crate::item::{JirItem, ObjectIdentity};
        use crate::jir::interns::Interns;
        use crate::jir::origin::OriginTable;
        use crate::jir::semantic::*;
        use crate::jir::types::TypeId;
        use mires_object::index_vec::IndexVec;

        let mut interns = Interns::new();
        let item_path = interns.intern_str(name);
        let unit_ty = TypeId(1);
        interns.intern_type(unit_type_desc(unit_ty));
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            locals: IndexVec::from(vec![Local {
                ty: unit_ty,
                role: LocalRole::Return,
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![],
                result: unit_ty,
                abi: Default::default(),
            },
        });
        use crate::jir::origin::{Origin, OriginId, OriginKind};
        let origins = OriginTable {
            origins: IndexVec::from(vec![Origin {
                kind: OriginKind::Generated(item_path),
                source: None,
                inline_stack: vec![],
                local_name: None,
            }]),
            statements: vec![],
            terminators: IndexVec::from(vec![OriginId(0)]),
            locals: IndexVec::from(vec![OriginId(0)]),
            item_path,
            root: None,
        };
        let refs: BTreeSet<JsName> = baseline_ref
            .into_iter()
            .map(|r| JsName::new(r.to_owned()))
            .collect();
        let item = crate::item::JsItem::new_jir(
            JsName::new(name.to_owned()),
            ItemKind::Fn,
            refs,
            vec![],
            Linkage::internal(),
            name.to_owned(),
            crate::item::JsItemPayload::encoded(JirItem { body, origins }),
        );
        let bytes = crate::item::write_object(
            &[item],
            name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        crate::item::read_object(&bytes)
            .unwrap()
            .unwrap()
            .items
            .pop()
            .unwrap()
    }

    #[test]
    fn decode_reachable_bodies_prepares_export_schema_default_fns() {
        use crate::jir::semantic::BodySemantic;

        for semantic in [BodySemantic::JsExport, BodySemantic::JsCodecFromJs] {
            let items = [
                export_item_with_default_fn("entry", semantic, "default_field_fn"),
                plain_lazy_fn("default_field_fn", Some("default_helper")),
                plain_lazy_fn("default_helper", None),
                plain_lazy_fn("unrelated", None),
            ];
            let mut table: BTreeMap<_, _> = items
                .into_iter()
                .map(|item| (item.name.clone(), item))
                .collect();
            let roots = vec![JsName::new("entry".to_owned())];
            let dcx = Sink::new();
            let (mut prepared, _) = reach_from(&table, &roots);
            decode_reachable_bodies(&dcx, &mut table, &mut prepared, true, &Opts::default());
            assert_eq!(dcx.errors(), 0);
            let names: Vec<&str> = prepared.iter().map(JsName::as_str).collect();
            assert_eq!(names, vec!["entry", "default_field_fn", "default_helper"]);
            assert!(table[&JsName::new("default_field_fn".to_owned())]
                .jir
                .body()
                .is_some());
            assert!(table[&JsName::new("default_helper".to_owned())]
                .jir
                .body()
                .is_some());
            assert!(table[&JsName::new("unrelated".to_owned())]
                .jir
                .body()
                .is_none());
        }
    }

    #[test]
    fn conflicting_object_sources_are_rejected_only_for_maps() {
        let object = |text: &str| {
            let bytes = crate::item::write_object(
                &[],
                "dependency",
                &crate::item::ObjectIdentity::default(),
                crate::jir::interns::Interns::new(),
                &BTreeMap::from([("src/lib.rs".to_owned(), text.to_owned())]),
            );
            crate::item::read_object(&bytes).unwrap().unwrap()
        };
        for source_map in [false, true] {
            let dcx = Sink::new();
            let mut read = Read::new(source_map, std::iter::empty());
            read.extend(&dcx, "first", object("first source"));
            read.extend(&dcx, "same", object("first source"));
            assert_eq!(dcx.errors(), 0);
            read.extend(&dcx, "different", object("different source"));
            assert_eq!(dcx.errors(), u32::from(source_map));
            match &read.sources {
                SourceCollector::Enabled(sources) => {
                    assert!(source_map);
                    assert_eq!(sources["src/lib.rs"], "first source");
                }
                SourceCollector::Disabled => {
                    assert!(!source_map);
                }
            }
        }
    }

    use crate::item::{ItemSummary, SummaryPayload};
    use crate::jir::hash::Hash128;
    use crate::jir::semantic::{DefinitionId, ItemId};
    use crate::opts::RuntimeDelivery;

    #[test]
    fn namer_shape_requires_the_exact_hash_suffix() {
        assert!(is_namer_name("crate$item$h0123456789abcdef"));
        assert!(is_namer_name("crate$item$h0123456789abcdef$n1"));
        assert!(is_namer_name("crate$item$h0123456789abcdef$n1$2"));
        assert!(!is_namer_name("$v4$high"));
        assert!(!is_namer_name("acc$high"));
        assert!(!is_namer_name("crate$item$h0123"));
        assert!(!is_namer_name("crate$item$h0123456789abcdef$other"));
    }

    fn duplicate(name: &str, js: &str, item: Option<u64>, hash: Option<u64>) -> LinkItem {
        let item_id = item.map(|local_hash| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash,
            },
            instantiation: u128::from(local_hash),
        });
        let summary = match hash {
            Some(lo) => {
                let h = Hash128 { lo, hi: 0 };
                ItemSummary::synthetic_available(name.into(), item_id).with_hashes(h, h)
            }
            None => ItemSummary::synthetic_unavailable(
                name.into(),
                item_id,
                crate::jir::decline::EncodeDecline::ThreadLocal,
            ),
        };
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: format!("path::{name}"),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_summary(summary),
        }
    }

    /// One item in two objects whose bodies normalize to the same semantic hash merges even when
    /// their encoded bytes (and, here, their printed text) differ.
    #[test]
    fn one_item_from_two_objects_merges_on_the_normalized_hash() {
        let dcx = Sink::new();
        let mut conflicts = Vec::new();
        let table = dedup(
            &dcx,
            vec![
                duplicate("f", "function f(){/*a*/}", Some(1), Some(7)),
                duplicate("f", "function f(){/*b*/}", Some(1), Some(7)),
            ],
            &mut conflicts,
        );
        assert_eq!(dcx.errors(), 0, "equal bodies are never an error");
        assert_eq!(table.len(), 1);
        assert!(conflicts.is_empty(), "nothing had to be chosen");
    }

    /// Two bodies for one item: a choice recorded for the autopsy, never a lost item and never an
    /// error. The smaller normalized hash wins whichever order the objects were read in.
    #[test]
    fn two_bodies_for_one_item_choose_the_smaller_hash_either_way_round() {
        for (first, second) in [(9u64, 4u64), (4, 9)] {
            let dcx = Sink::new();
            let mut conflicts = Vec::new();
            let table = dedup(
                &dcx,
                vec![
                    duplicate("f", "function f(){/*a*/}", Some(1), Some(first)),
                    duplicate("f", "function f(){/*b*/}", Some(1), Some(second)),
                ],
                &mut conflicts,
            );
            assert_eq!(dcx.errors(), 0, "a body difference is not an error");
            let kept = table[&JsName::new("f".to_owned())]
                .jir
                .summary()
                .and_then(|summary| summary.semantic_hash())
                .expect("a body survived");
            assert_eq!(kept, Hash128 { lo: 4, hi: 0 });
            assert_eq!(conflicts.len(), 1);
            assert_eq!(conflicts[0].relation, ConflictRelation::Duplicate);
        }
    }

    /// The one case that is still a hard error: one JavaScript name over two Rust items.
    #[test]
    fn one_name_over_two_items_is_still_an_error() {
        let dcx = Sink::new();
        let mut conflicts = Vec::new();
        dedup(
            &dcx,
            vec![
                duplicate("f", "function f(){}", Some(1), Some(1)),
                duplicate("f", "function f(){}", Some(2), Some(1)),
            ],
            &mut conflicts,
        );
        assert_eq!(dcx.errors(), 1);
    }

    /// A copy of `name` with a body (`hash`), with or without cleanup edges in its summary.
    fn body_copy(name: &str, hash: u64, cleanup: bool) -> LinkItem {
        let mut copy = duplicate(
            name,
            &format!("function {name}(){{/*{hash}*/}}"),
            Some(1),
            Some(hash),
        );
        let summary = copy.jir.summary_mut().expect("a summary");
        if cleanup {
            if let SummaryPayload::Available { class, .. } = &mut summary.payload {
                class.insert(crate::jir::summary::ItemClass::UNWIND);
            }
        }
        copy
    }

    /// A copy of `name` that owes cleanup but declined encoding, as the producer writes it.
    fn declined_cleanup_copy(name: &str) -> LinkItem {
        let mut copy = duplicate(
            name,
            &format!("function {name}(){{/*declined*/}}"),
            Some(1),
            None,
        );
        copy.zombies.push(crate::item::Zombie {
            loc: "src/lib.rs:1:1".to_owned(),
            message: format!("{CLEANUP_LOWERING_REQUIRED} (encoding: None)"),
        });
        copy
    }

    fn kept(table: &BTreeMap<JsName, LinkItem>, name: &str) -> LinkItem {
        table[&JsName::new(name.to_owned())].clone()
    }

    /// The copy lowered from MIR that kept its cleanup paths survives even when the copy lowered
    /// from MIR that lost them (rustc's optimized MIR under `-Cpanic=abort`) has the smaller hash,
    /// whichever order the objects were read in. With cleanup on both sides the smaller hash wins.
    #[test]
    fn a_copy_with_cleanup_edges_beats_a_smaller_hash_without_them() {
        for (cleanup_low, cleanup_high, expected) in [
            (false, true, 9u64),
            (true, false, 4),
            (true, true, 4),
            (false, false, 4),
        ] {
            for reversed in [false, true] {
                let dcx = Sink::new();
                let mut conflicts = Vec::new();
                let mut items = vec![
                    body_copy("f", 4, cleanup_low),
                    body_copy("f", 9, cleanup_high),
                ];
                if reversed {
                    items.reverse();
                }
                let table = dedup(&dcx, items, &mut conflicts);
                assert_eq!(dcx.errors(), 0);
                assert_eq!(conflicts.len(), 1);
                let item = kept(&table, "f");
                let summary = item.jir.summary().expect("a summary");
                assert_eq!(
                    summary.semantic_hash(),
                    Some(Hash128 {
                        lo: expected,
                        hi: 0
                    })
                );
            }
        }
    }

    /// A copy that owes cleanup but has no body is kept, zombie and all, over a body without
    /// cleanup edges, so a reachable use fails the link instead of losing its destructors. A body
    /// with cleanup edges is the faithful copy and is kept over both.
    #[test]
    fn a_declined_cleanup_copy_is_not_replaced_by_a_body_without_cleanup() {
        let orders = |items: Vec<LinkItem>| {
            let mut reversed = items.clone();
            reversed.reverse();
            [items, reversed]
        };
        for items in orders(vec![declined_cleanup_copy("f"), body_copy("f", 3, false)])
            .into_iter()
            .chain(orders(vec![
                declined_cleanup_copy("f"),
                duplicate("f", "function f(){}", Some(1), None),
            ]))
        {
            let dcx = Sink::new();
            let table = dedup(&dcx, items, &mut Vec::new());
            let f = kept(&table, "f");
            assert!(
                !f.jir.has_body(),
                "the cleanup-free body must not be adopted"
            );
            assert!(f.zombies[0].message.starts_with(CLEANUP_LOWERING_REQUIRED));
            let (reachable, parents) = reach_from(&table, std::slice::from_ref(&f.name));
            report_zombies(
                &dcx,
                &table,
                &reachable,
                &parents,
                None,
                &mut BTreeSet::new(),
            );
            assert_eq!(
                dcx.errors(),
                1,
                "a reachable copy that owes cleanup fails the link"
            );
        }
        for items in orders(vec![
            declined_cleanup_copy("f"),
            body_copy("f", 3, true),
            body_copy("f", 2, false),
        ]) {
            let dcx = Sink::new();
            let table = dedup(&dcx, items, &mut Vec::new());
            let f = kept(&table, "f");
            assert_eq!(dcx.errors(), 0);
            assert!(f.zombies.is_empty());
            assert_eq!(
                f.jir.summary().and_then(|summary| summary.semantic_hash()),
                Some(Hash128 { lo: 3, hi: 0 })
            );
        }
    }

    /// An item encoded in one crate and declined in another keeps the body that exists, with no
    /// decline of its own: that is ordinary, not a conflict.
    #[test]
    fn a_body_on_one_side_only_is_kept_without_a_conflict() {
        for order in [false, true] {
            let dcx = Sink::new();
            let mut conflicts = Vec::new();
            let with = duplicate("f", "function f(){}", Some(1), Some(3));
            let without = duplicate("f", "function f(){}", Some(1), None);
            let items = match order {
                false => vec![with, without],
                true => vec![without, with],
            };
            let table = dedup(&dcx, items, &mut conflicts);
            assert_eq!(dcx.errors(), 0);
            assert!(conflicts.is_empty());
            assert_eq!(
                table[&JsName::new("f".to_owned())]
                    .jir
                    .summary()
                    .and_then(|summary| summary.semantic_hash()),
                Some(Hash128 { lo: 3, hi: 0 })
            );
        }
    }

    /// A chunk's `order` places what the chunk owns and nothing it imports: a binding that names a
    /// binding another chunk owns comes after its `import`, and the import is not declared again.
    #[test]
    fn order_places_only_the_items_it_is_given() {
        let binding = |name: &str, refs: &[&str]| {
            let mut item = duplicate(name, &format!("let {name};\n"), None, None);
            item.kind = ItemKind::Static;
            item.refs = refs.iter().map(|r| JsName::new((*r).to_owned())).collect();
            item
        };
        let table: BTreeMap<JsName, LinkItem> = [
            binding("shared_table", &[]),
            binding("own_index", &["shared_table"]),
            binding("own_other", &["own_index"]),
        ]
        .into_iter()
        .map(|item| (item.name.clone(), item))
        .collect();
        let whole: Vec<JsName> = table.keys().cloned().collect();
        let placed: Vec<&str> = order(&table, &whole)
            .iter()
            .map(|item| item.name.as_str())
            .collect();
        assert_eq!(placed, ["shared_table", "own_index", "own_other"]);
        let chunk = [
            JsName::new("own_other".to_owned()),
            JsName::new("own_index".to_owned()),
        ];
        let placed: Vec<&str> = order(&table, &chunk)
            .iter()
            .map(|item| item.name.as_str())
            .collect();
        assert_eq!(placed, ["own_index", "own_other"]);
    }

    #[test]
    fn track_caller_export_gets_byte_string_facade_with_default_and_wrapped_location() {
        use crate::jir::interns::Interns;
        use crate::jir::semantic::*;
        use crate::jir::types::*;
        use mires_object::item::LinkJir;

        let mut interns = Interns::new();
        let loc_name = interns.intern_str("Location");
        let filename_key = interns.intern_str("filename");
        let line_key = interns.intern_str("line");
        let col_key = interns.intern_str("col");

        let make_desc = |id: u128, kind: TypeKind| TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::default(),
            js: JsFacts::plain(TypeId(id)),
        };

        let str_ty = TypeId(1);
        let str_ref_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let loc_ty = TypeId(4);
        interns.types = TypeTable::from(vec![
            make_desc(str_ty.0, TypeKind::Str),
            make_desc(
                str_ref_ty.0,
                TypeKind::Reference {
                    pointee: str_ty,
                    mutable: false,
                },
            ),
            make_desc(
                u32_ty.0,
                TypeKind::Integer {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                },
            ),
            make_desc(
                loc_ty.0,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 42,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: loc_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(filename_key),
                                ty: str_ref_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(line_key),
                                ty: u32_ty,
                                offset: 4,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(col_key),
                                ty: u32_ty,
                                offset: 8,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
            ),
        ]);

        let mut tc_item = duplicate(
            "tc_exported",
            "function tc_exported(s, $loc) { return s.length + $loc.filename.length; }",
            Some(1),
            Some(1),
        );
        tc_item.linkage = Linkage::exported("tc_exported".into());
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![str_ref_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: true,
                    inline: InlineHint::None,
                },
            },
        });
        let summary = ItemSummary::synthetic_available("tc_exported".into(), Some(body.item()))
            .with_linkage(tc_item.linkage.clone());
        tc_item.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
            std::sync::Arc::new(interns),
        );

        let mut table = BTreeMap::from([(JsName::new("tc_exported".to_owned()), tc_item)]);
        let mut reachable = vec![JsName::new("tc_exported".to_owned())];
        let dcx = Sink::new();
        let moved = byte_string_facades(
            &dcx,
            &mut table,
            &mut reachable,
            |_| crate::lower::StrWireRepr::Bytes,
            &Opts::default(),
        );
        assert_eq!(dcx.errors(), 0);
        assert_eq!(
            moved,
            vec![(
                JsName::new("tc_exported".to_owned()),
                JsName::new("tc_exported$bstr".to_owned())
            )]
        );
        let facade_js = &table[&JsName::new("tc_exported".to_owned())].js;
        assert!(facade_js.contains("a_loc"), "{facade_js}");
        assert!(facade_js.contains("<host>"), "{facade_js}");
        assert!(facade_js.contains("filename"), "{facade_js}");
        assert!(facade_js.contains("bstr_ref_in"), "{facade_js}");
    }

    #[test]
    fn track_caller_export_disambiguates_core_location_from_user_location_struct() {
        use crate::jir::interns::{Interns, StrId};
        use crate::jir::origin::CallerLocation;
        use crate::jir::semantic::*;
        use crate::jir::types::*;
        use mires_object::index_vec::IndexVec;
        use mires_object::item::LinkJir;

        let mut interns = Interns::new();
        let loc_name = interns.intern_str("Location");
        let name_key = interns.intern_str("name");
        let x_key = interns.intern_str("x");
        let y_key = interns.intern_str("y");
        let filename_key = interns.intern_str("filename");
        let line_key = interns.intern_str("line");
        let col_key = interns.intern_str("col");
        let intrinsic_name = interns.intern_str("caller_location");

        let make_desc = |id: u128, kind: TypeKind| TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::default(),
            js: JsFacts::plain(TypeId(id)),
        };

        let str_ty = TypeId(1);
        let str_ref_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let user_loc_ty = TypeId(4);
        let user_loc_ref_ty = TypeId(5);
        let core_loc_ty = TypeId(6);
        let core_loc_ref_ty = TypeId(7);

        let make_loc_struct =
            |ty: u128, crate_id: u64, local_hash: u64, keys: (StrId, StrId, StrId)| {
                make_desc(
                    ty,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id,
                            local_hash,
                        },
                        args: Vec::new(),
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: mires_object::jir::types::AdtKind::Struct {
                            name: loc_name,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(keys.0),
                                    ty: str_ref_ty,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(keys.1),
                                    ty: u32_ty,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(keys.2),
                                    ty: u32_ty,
                                    offset: 8,
                                },
                            ]),
                            meta: StructMeta::default(),
                        },
                    },
                )
            };

        let mut str_ref_desc = make_desc(
            str_ref_ty.0,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
        );
        str_ref_desc.js.shape = JsShape::Pointer(PointerForm::Str);

        let mut user_loc_desc = make_loc_struct(user_loc_ty.0, 7, 100, (name_key, x_key, y_key));
        user_loc_desc.js.is_indirect = true;

        let mut user_loc_ref_desc = make_desc(
            user_loc_ref_ty.0,
            TypeKind::Reference {
                pointee: user_loc_ty,
                mutable: false,
            },
        );
        user_loc_ref_desc.js.shape = JsShape::Pointer(PointerForm::Thin);

        let mut core_loc_desc =
            make_loc_struct(core_loc_ty.0, 99, 200, (filename_key, line_key, col_key));
        core_loc_desc.js.is_indirect = true;

        let mut core_loc_ref_desc = make_desc(
            core_loc_ref_ty.0,
            TypeKind::Reference {
                pointee: core_loc_ty,
                mutable: false,
            },
        );
        core_loc_ref_desc.js.shape = JsShape::Pointer(PointerForm::Thin);

        interns.types = TypeTable::from(vec![
            make_desc(str_ty.0, TypeKind::Str),
            str_ref_desc,
            make_desc(
                u32_ty.0,
                TypeKind::Integer {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                },
            ),
            user_loc_desc,
            user_loc_ref_desc,
            core_loc_desc,
            core_loc_ref_desc,
        ]);

        let mut tc_item = duplicate(
            "tc_ambig",
            "function tc_ambig(u, $loc) { return u.name.length + $loc.filename.length; }",
            Some(1),
            Some(1),
        );
        tc_item.linkage = Linkage::exported("tc_ambig".into());
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: u32_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: user_loc_ref_ty,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: core_loc_ref_ty,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Intrinsic {
                        name: intrinsic_name,
                        types: Vec::new(),
                        fallback: None,
                    },
                    arguments: Vec::new(),
                    destination: Place {
                        local: LocalId(2),
                        projection: Vec::new(),
                        ty: core_loc_ref_ty,
                    },
                    target: None,
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                }),
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![user_loc_ref_ty],
                result: u32_ty,
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: true,
                    inline: InlineHint::None,
                },
            },
        });
        let summary = ItemSummary::synthetic_available("tc_ambig".into(), Some(body.item()))
            .with_linkage(tc_item.linkage.clone());
        tc_item.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            std::sync::Arc::new(interns),
        );

        let mut table = BTreeMap::from([(JsName::new("tc_ambig".to_owned()), tc_item)]);
        let mut reachable = vec![JsName::new("tc_ambig".to_owned())];
        let dcx = Sink::new();
        let moved = byte_string_facades(
            &dcx,
            &mut table,
            &mut reachable,
            |_| crate::lower::StrWireRepr::Bytes,
            &Opts::default(),
        );
        assert_eq!(dcx.errors(), 0);
        assert_eq!(moved.len(), 1);
        let facade_js = &table[&JsName::new("tc_ambig".to_owned())].js;
        assert!(facade_js.contains("filename:"), "{facade_js}");
        assert!(facade_js.contains("col: 1"), "{facade_js}");
        assert!(!facade_js.contains("file:"), "{facade_js}");
        assert!(!facade_js.contains("{ name:"), "{facade_js}");
    }

    #[test]
    fn inline_runtime_rebases_source_map_lines_and_clears_manifest_runtime() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-link-inline-rt-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let mut item = duplicate(
            "run",
            "function run() {\n  return __rt.js_catch_unwind(() => __rt.js_now_ms(), 0);\n}\n",
            Some(1),
            Some(1),
        );
        item.linkage = Linkage::exported("run".into());
        item.map = ItemMap {
            sources: vec!["src/lib.rs".to_owned()],
            names: vec!["run".to_owned()],
            // Line 1, col 9 inside `item.js` -> `__rt.js_catch_unwind...` at src line 10, col 4.
            segments: vec![crate::item::MapSegment {
                line: 1,
                col: 9,
                source: 0,
                src_line: 10,
                src_col: 4,
                name: Some(0),
            }],
        };

        let out_path = dir.join("app.js");
        let emitted_item =
            EmittedItem::from_link_item(item, &partition::CguPartitionMap::default());
        let unit = Unit {
            label: "program".to_owned(),
            dest: UnitDest::File(out_path),
            items: vec![&emitted_item],
            exports: BTreeSet::new(),
            test_main: None,
        };
        let sources = BTreeMap::from([("src/lib.rs".to_owned(), "fn run() {}\n".to_owned())]);
        let opts = Opts::default()
            .with_runtime(RuntimeDelivery::Inline)
            .with_source_map(true);

        let dcx = Sink::new();
        let printed = print_units_with_opts(&dcx, &opts, &sources, &[unit], false);
        assert_eq!(dcx.errors(), 0);
        let printed = &printed[0];

        // Prelude is prepended ahead of the prologue with no import and no global mutation.
        assert!(!printed.text.contains("import * as __rt"));
        assert!(!printed.text.contains("globalThis.__rt."));
        assert!(printed.text.contains(
            "const __rt = { js_now_ms: $rt_js_now_ms, js_catch_unwind: $rt_js_catch_unwind };"
        ));
        assert!(printed.text.contains("export { run };\n"));

        // Self-contained inline module clears `program.runtime`.
        let program_artifact = &printed.artifacts["app.js"];
        assert!(program_artifact.runtime.is_none());
        assert!(program_artifact.imports.is_empty());

        // Find the actual 0-based line index of the mapped statement in the emitted program.
        let actual_line = printed
            .text
            .lines()
            .position(|line| line.contains("__rt.js_catch_unwind"))
            .expect("mapped line present in output");
        assert!(
            actual_line > 2,
            "prelude must shift the item down: {actual_line}"
        );

        // Read the emitted source map and verify the mapping landed on `actual_line` (not line 2).
        let map_text = fs::read_to_string(dir.join("app.js.map")).expect("read source map");
        let map_json: serde_json::Value = serde_json::from_str(&map_text).expect("valid map JSON");
        let mappings = map_json["mappings"].as_str().expect("mappings string");
        let mapping_lines: Vec<&str> = mappings.split(';').collect();
        // Every line before `actual_line` maps only to the generated source (col 0, single 4-tuple).
        // `actual_line` carries the 5-tuple segment with `name` index 0 (column 9).
        assert!(actual_line < mapping_lines.len());
        // Column 9 in VLQ is 'S' (9 << 1 = 18 -> BASE64[18] = 'S').
        assert!(
            mapping_lines[actual_line].starts_with('S'),
            "expected column-9 mapping on line {actual_line}, got `{}`",
            mapping_lines[actual_line]
        );
        // Line 2 (where the unshifted segment would have landed) must NOT carry that mapping.
        assert!(
            !mapping_lines[2].starts_with('S'),
            "old unshifted line 2 should only have generated filler, got `{}`",
            mapping_lines[2]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inline_runtime_reports_unknown_external_members_and_none_mode_omits_module() {
        let mut ext_item = duplicate(
            "run",
            "function run() { return __rt.host_only(); }\n",
            Some(1),
            Some(1),
        );
        ext_item.linkage = Linkage::exported("run".into());

        let ext_item =
            EmittedItem::from_link_item(ext_item, &partition::CguPartitionMap::default());
        let unit = Unit {
            label: "program".to_owned(),
            dest: UnitDest::File(PathBuf::from("/tmp/nonexistent-test-unit.js")),
            items: vec![&ext_item],
            exports: BTreeSet::new(),
            test_main: None,
        };
        let inline_opts = Opts::default().with_runtime(RuntimeDelivery::Inline);
        let dcx = Sink::new();
        let _ = print_units_with_opts(&dcx, &inline_opts, &BTreeMap::new(), &[unit], false);
        assert_eq!(dcx.errors(), 1, "external member in inline mode must error");

        let unit_none = Unit {
            label: "program".to_owned(),
            dest: UnitDest::File(PathBuf::from("/tmp/nonexistent-test-unit.js")),
            items: vec![&ext_item],
            exports: BTreeSet::new(),
            test_main: None,
        };
        let none_opts = Opts::default().with_runtime(RuntimeDelivery::None);
        let dcx_none = Sink::new();
        let printed =
            print_units_with_opts(&dcx_none, &none_opts, &BTreeMap::new(), &[unit_none], false);
        assert_eq!(dcx_none.errors(), 0);
        let rt = printed[0].artifacts["nonexistent-test-unit.js"]
            .runtime
            .as_ref()
            .expect("none mode still records runtime requirement");
        assert!(
            rt.module.is_none(),
            "none mode does not declare an ESM import"
        );
        assert!(rt.external.contains("host_only"));
    }

    #[test]
    fn synthesizes_es6_class_in_esm_script_and_minified_modes_and_runs_in_node() {
        use std::process::Command;
        use std::sync::atomic::{AtomicU64, Ordering};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-link-class-synth-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let make_exported = |name: &str, js: &str| {
            let mut item = duplicate(name, js, Some(1), Some(1));
            item.linkage = Linkage::exported(name.into());
            EmittedItem::from_link_item(item, &partition::CguPartitionMap::default())
        };

        let drop_log = duplicate("let $drops = 0;\n", "let $drops = 0;\n", Some(1), Some(1));
        let mut drop_state = drop_log;
        drop_state.name = JsName::new("$drops".to_owned());
        drop_state.kind = ItemKind::Static;
        drop_state.linkage = Linkage::fixed("$drops".into());
        let drop_state =
            EmittedItem::from_link_item(drop_state, &partition::CguPartitionMap::default());

        let cls_drop = make_exported(
            "__mires_cls$Counter$__drop",
            "function __mires_cls$Counter$__drop(p) { $drops += 1; p.freed = true; }\n",
        );
        let cls_new = make_exported(
            "__mires_cls$Counter$new",
            "function __mires_cls$Counter$new(init) { return { v: init, freed: false }; }\n",
        );
        let cls_inc = make_exported(
            "__mires_cls$Counter$increment",
            "function __mires_cls$Counter$increment(p, by) { p.v += by; return p.v; }\n",
        );
        let cls_val = make_exported(
            "__mires_cls$Counter$value",
            "function __mires_cls$Counter$value(p) { return p.v; }\n",
        );
        let cls_take = make_exported(
            "__mires_cls$Counter$__take$intoValue",
            "function __mires_cls$Counter$__take$intoValue(p) { return p.v; }\n",
        );
        let cls_from_zero = make_exported(
            "__mires_cls$Counter$__static_ctor$fromZero",
            "function __mires_cls$Counter$__static_ctor$fromZero() { return { v: 0, freed: false }; }\n",
        );
        let cls_version = make_exported(
            "__mires_cls$Counter$__static$version",
            "function __mires_cls$Counter$__static$version() { return \"1.0\"; }\n",
        );
        let ro_drop = make_exported(
            "__mires_cls$ReadOnly$__drop",
            "function __mires_cls$ReadOnly$__drop(p) { $drops += 1; }\n",
        );
        let ro_open = make_exported(
            "__mires_cls$ReadOnly$__static_ctor$open",
            "function __mires_cls$ReadOnly$__static_ctor$open(x) { return { x }; }\n",
        );
        let ro_get = make_exported(
            "__mires_cls$ReadOnly$get",
            "function __mires_cls$ReadOnly$get(p) { return p.x; }\n",
        );
        let drops_fn = make_exported("get_drops", "function get_drops() { return $drops; }\n");

        let items = vec![
            &drop_state,
            &cls_drop,
            &cls_new,
            &cls_inc,
            &cls_val,
            &cls_take,
            &cls_from_zero,
            &cls_version,
            &ro_drop,
            &ro_open,
            &ro_get,
            &drops_fn,
        ];

        // 1. ESM mode
        let esm_path = dir.join("counter.mjs");
        let unit_esm = Unit {
            label: "program".to_owned(),
            dest: UnitDest::File(esm_path.clone()),
            items: items.clone(),
            exports: BTreeSet::new(),
            test_main: None,
        };
        let esm_opts = Opts::default().with_runtime(RuntimeDelivery::None);
        let dcx = Sink::new();
        let printed_esm =
            print_units_with_opts(&dcx, &esm_opts, &BTreeMap::new(), &[unit_esm], false);
        assert_eq!(dcx.errors(), 0);
        let esm_text = &printed_esm[0].text;
        assert!(esm_text.contains("class Counter {"), "{esm_text}");
        assert!(esm_text.contains("class ReadOnly {"), "{esm_text}");
        assert!(
            esm_text.contains("export { Counter, ReadOnly, get_drops };\n"),
            "{esm_text}"
        );
        assert!(
            !esm_text.contains("export { __mires_cls$"),
            "raw class helpers must not be exported:\n{esm_text}"
        );
        assert!(
            !esm_text.contains("#ptr") && !esm_text.contains("??"),
            "synthesized class must stay ES2018-compatible:\n{esm_text}"
        );
        let art = &printed_esm[0].artifacts["counter.mjs"];
        assert_eq!(
            art.exports,
            BTreeSet::from([
                "Counter".to_owned(),
                "ReadOnly".to_owned(),
                "get_drops".to_owned()
            ])
        );
        fs::write(&esm_path, esm_text).expect("write esm file");

        let esm_runner = dir.join("test_esm.mjs");
        fs::write(
            &esm_runner,
            "\
import assert from 'node:assert';
import { Counter, ReadOnly, get_drops } from './counter.mjs';
const c = new Counter(10);
assert.strictEqual(c.value(), 10);
assert.strictEqual(c.increment(5), 15);
assert.strictEqual(c.intoValue(), 15);
assert.throws(() => c.value(), /Counter was already freed/);
c.free(); // already consumed -> must not double drop
assert.strictEqual(get_drops(), 0);

const z = Counter.fromZero();
assert.ok(z instanceof Counter);
assert.strictEqual(z.value(), 0);
assert.strictEqual(Counter.version(), '1.0');
z.free();
z.free(); // idempotent
assert.strictEqual(get_drops(), 1);
assert.throws(() => z.increment(1), /Counter was already freed/);

assert.throws(() => new ReadOnly(), /ReadOnly cannot be constructed directly/);
const ro = ReadOnly.open(99);
assert.ok(ro instanceof ReadOnly);
assert.strictEqual(ro.get(), 99);
ro.free();
assert.strictEqual(get_drops(), 2);
",
        )
        .expect("write esm runner");

        let out = Command::new("node")
            .arg(&esm_runner)
            .output()
            .expect("node executable must be available");
        assert!(
            out.status.success(),
            "node ESM test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        // 2. Script + minified mode
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_and_writes_attribute_discovered_chunks_with_roles_and_validation() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-link-discover-chunks-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let mut shared_helper = duplicate(
            "shared_helper",
            "function shared_helper() { return 42; }\n",
            Some(1),
            Some(1),
        );
        shared_helper.linkage = Linkage::internal();

        let mut counter_fn = duplicate(
            "mount_counter",
            "function mount_counter() { return shared_helper() + 1; }\n",
            Some(2),
            Some(2),
        );
        counter_fn
            .refs
            .insert(JsName::new("shared_helper".to_owned()));
        counter_fn.linkage =
            Linkage::exported("mount_counter".into()).with_chunk("counter".to_owned());

        let mut worker_fn = duplicate(
            "run_worker",
            "function run_worker() { return shared_helper() + 2; }\n",
            Some(3),
            Some(3),
        );
        worker_fn
            .refs
            .insert(JsName::new("shared_helper".to_owned()));
        worker_fn.linkage = Linkage::exported("run_worker".into()).with_chunk("bg".to_owned());

        let table: BTreeMap<JsName, LinkItem> = [shared_helper, counter_fn, worker_fn]
            .into_iter()
            .map(|item| (item.name.clone(), item))
            .collect();

        // 1. Off ignores discovered chunks.
        let off_opts = Opts::default().with_discover_chunks(DiscoverChunks::Off);
        assert!(!is_chunked(&off_opts, &table));
        let dcx = Sink::new();
        let cfg = ResolvedLinkConfig::resolve(&dcx, &off_opts, &table, None, None)
            .expect("valid off opts");
        assert_eq!(dcx.errors(), 0);
        assert!(!cfg.is_split());
        assert!(cfg.opts.chunks().is_empty());

        // 3. Auto + ESM discovers both chunks in deterministic `(chunk.name, export_name)` order
        //    and requires an output path upfront before emitting chunks + shared chunk + roles.
        let esm_opts = Opts::default()
            .with_discover_chunks(DiscoverChunks::Auto)
            .with_runtime(RuntimeDelivery::None);
        assert!(is_chunked(&esm_opts, &table));
        let dcx_no_out = Sink::new();
        assert!(ResolvedLinkConfig::resolve(&dcx_no_out, &esm_opts, &table, None, None).is_none());
        assert_eq!(dcx_no_out.errors(), 1);

        let out_path = dir.join("app.js");
        let dcx = Sink::new();
        let cfg = ResolvedLinkConfig::resolve(&dcx, &esm_opts, &table, Some(&out_path), None)
            .expect("discovered chunks");
        assert_eq!(dcx.errors(), 0);
        assert_eq!(
            cfg.opts.chunks(),
            &[
                (
                    crate::opts::ChunkName::parse("bg").unwrap(),
                    "run_worker".to_owned(),
                ),
                (
                    crate::opts::ChunkName::parse("counter").unwrap(),
                    "mount_counter".to_owned(),
                ),
            ]
        );
        let LinkTarget::Split {
            output,
            shared_name,
            chunks,
            rsc_mode,
        } = &cfg.target
        else {
            panic!("expected split target");
        };
        let planned = chunks::plan_chunks(
            &dcx,
            &cfg.opts,
            &table,
            &partition::CguPartitionMap::default(),
            shared_name,
            chunks,
            rsc_mode,
            "app",
        )
        .expect("plan split program");
        let emitted_table = convert_table_ref_to_emitted(
            &table,
            &partition::CguPartitionMap::default(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        );
        let (_, deployment) = write_chunks(WriteChunksInput {
            dcx: &dcx,
            opts: &cfg.opts,
            sources: &BTreeMap::new(),
            table: &emitted_table,
            output,
            shared_name,
            planned: &planned,
            label: "app",
            lane: &compile::LaneRun::default(),
        })
        .expect("split program");
        assert_eq!(dcx.errors(), 0);
        assert_eq!(deployment.entries["counter"].kind, EntryKind::Entry);
        assert_eq!(deployment.entries["bg"].kind, EntryKind::Entry);
        assert_eq!(deployment.entries["shared"].kind, EntryKind::Shared);
        assert!(dir.join("counter.js").exists());
        assert!(dir.join("bg.js").exists());
        assert!(dir.join("shared.js").exists());

        // 4. Explicit `js-chunk=` matching discovered `(name, entry)` deduplicates cleanly.
        let dedup_opts = esm_opts
            .clone()
            .try_with_chunks(vec![(
                crate::opts::ChunkName::parse("counter").unwrap(),
                "mount_counter".to_owned(),
            )])
            .unwrap();
        let dcx = Sink::new();
        let cfg = ResolvedLinkConfig::resolve(&dcx, &dedup_opts, &table, Some(&out_path), None)
            .expect("dedup succeeds");
        assert_eq!(dcx.errors(), 0);
        assert_eq!(cfg.opts.chunks().len(), 2);

        // 5. Explicit `js-chunk=` pinning the same name to a different entry errors.
        let conflict_opts = esm_opts
            .clone()
            .try_with_chunks(vec![(
                crate::opts::ChunkName::parse("counter").unwrap(),
                "run_worker".to_owned(),
            )])
            .unwrap();
        let dcx = Sink::new();
        assert!(
            ResolvedLinkConfig::resolve(&dcx, &conflict_opts, &table, Some(&out_path), None)
                .is_none()
        );
        assert_eq!(dcx.errors(), 1);

        // 6. Discovered chunk name colliding with `shared_chunk` errors.
        let shared_clash_opts = esm_opts
            .clone()
            .try_with_shared_chunk(crate::opts::ChunkName::parse("counter").unwrap())
            .unwrap();
        let dcx = Sink::new();
        assert!(ResolvedLinkConfig::resolve(
            &dcx,
            &shared_clash_opts,
            &table,
            Some(&out_path),
            None
        )
        .is_none());
        assert_eq!(dcx.errors(), 1);

        // 7. Two different exported items claiming the same discovered chunk name group cleanly
        //    into one chunk, and `ChunkExt::Mjs` emits `.mjs` + `.d.mts`.
        let mut multi_table = table.clone();
        multi_table
            .get_mut(&JsName::new("run_worker".to_owned()))
            .unwrap()
            .linkage = Linkage::exported("run_worker".into()).with_chunk("counter".to_owned());
        let mjs_opts = Opts::default()
            .with_discover_chunks(DiscoverChunks::Auto)
            .with_chunk_ext(crate::opts::ChunkExt::Mjs)
            .with_runtime(RuntimeDelivery::None)
            .with_dts(true);
        let mjs_dir = dir.join("mjs");
        fs::create_dir_all(&mjs_dir).unwrap();
        let mjs_out = mjs_dir.join("app.mjs");
        let dcx = Sink::new();
        let cfg = ResolvedLinkConfig::resolve(&dcx, &mjs_opts, &multi_table, Some(&mjs_out), None)
            .expect("multi-root chunk");
        assert_eq!(dcx.errors(), 0);
        assert_eq!(cfg.opts.chunks().len(), 1);
        let LinkTarget::Split {
            output,
            shared_name,
            chunks,
            rsc_mode,
        } = &cfg.target
        else {
            panic!("expected split target");
        };
        assert_eq!(chunks["counter"].entries.len(), 2);
        let planned = chunks::plan_chunks(
            &dcx,
            &cfg.opts,
            &multi_table,
            &partition::CguPartitionMap::default(),
            shared_name,
            chunks,
            rsc_mode,
            "app",
        )
        .expect("plan split program");
        let emitted_multi = convert_table_ref_to_emitted(
            &multi_table,
            &partition::CguPartitionMap::default(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        );
        let (_, mjs_deployment) = write_chunks(WriteChunksInput {
            dcx: &dcx,
            opts: &cfg.opts,
            sources: &BTreeMap::new(),
            table: &emitted_multi,
            output,
            shared_name,
            planned: &planned,
            label: "app",
            lane: &compile::LaneRun::default(),
        })
        .expect("split program");
        assert_eq!(dcx.errors(), 0);
        assert!(mjs_dir.join("counter.mjs").exists());
        assert!(mjs_dir.join("counter.d.mts").exists());
        assert_eq!(mjs_deployment.entries["counter"].program, "counter.mjs");
        assert_eq!(mjs_deployment.entries["counter"].roots.len(), 2);
        assert_eq!(
            mjs_deployment.artifacts["counter.mjs"]
                .declarations
                .as_deref(),
            Some("counter.d.mts")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn minifies_unminified_allocator_shims_at_link_time() {
        use mires_object::item::{AllocShimBody, SynthesizedItem};

        let make_alloc = |name: &str, params: &[&str], body: AllocShimBody, debug_path: &str| {
            let mut item = duplicate(name, "", None, None);
            item.kind = ItemKind::Alloc;
            item.linkage = Linkage::fixed(name.into());
            item.debug_path = debug_path.to_owned();
            item.synthesized = Some(SynthesizedItem::AllocShim {
                params: params.iter().map(|s| (*s).to_owned()).collect(),
                body,
            });
            item
        };
        let template_items = [
            make_alloc(
                "__rg_alloc",
                &["layout$size", "layout$align"],
                AllocShimBody::Runtime {
                    member: "alloc".to_owned(),
                    returns: true,
                },
                "`alloc` allocator shim",
            ),
            make_alloc(
                "__rg_dealloc",
                &["ptr", "layout$size", "layout$align"],
                AllocShimBody::Runtime {
                    member: "dealloc".to_owned(),
                    returns: false,
                },
                "`dealloc` allocator shim",
            ),
            make_alloc(
                "__rust_no_alloc_shim_is_unstable_v2",
                &[],
                AllocShimBody::Empty,
                "`__rust_no_alloc_shim_is_unstable_v2` allocator shim",
            ),
        ];

        let render = |opts: &Opts| -> String {
            let mut table: BTreeMap<JsName, LinkItem> = template_items
                .iter()
                .cloned()
                .map(|it| (it.name.clone(), it))
                .collect();
            let names: Vec<JsName> = template_items.iter().map(|it| it.name.clone()).collect();
            materialize_synthesized_items(&mut table, &names, opts, None);
            let emitted: Vec<EmittedItem> = names
                .iter()
                .map(|n| {
                    EmittedItem::from_link_item_ref(
                        &table[n],
                        &partition::CguPartitionMap::default(),
                    )
                })
                .collect();
            let refs: Vec<&EmittedItem> = emitted.iter().collect();
            let unit = Unit {
                label: "program".to_owned(),
                dest: UnitDest::Stdout,
                items: refs,
                exports: BTreeSet::new(),
                test_main: None,
            };
            let dcx = Sink::new();
            let printed = print_units_with_opts(&dcx, opts, &BTreeMap::new(), &[unit], false);
            assert_eq!(dcx.errors(), 0);
            printed[0].text.clone()
        };

        // Off: allocator shims render in readable form.
        let off_opts = Opts::default()
            .with_runtime(RuntimeDelivery::None)
            .with_minify(crate::opts::MinifyMode::Off);
        let off_text = render(&off_opts);
        assert!(off_text.contains("function __rg_alloc(layout$size, layout$align) {"));

        // Locals / All: allocator shims are compacted and have their parameters shortened.
        for minify in [
            crate::opts::MinifyMode::Locals,
            crate::opts::MinifyMode::All,
        ] {
            let opts = Opts::default()
                .with_runtime(RuntimeDelivery::None)
                .with_minify(minify)
                .with_comments(false);
            let text = render(&opts);
            assert!(
                text.contains("function __rg_alloc(a,b){return __rt.alloc(a,b)}\n"),
                "{text}"
            );
            assert!(
                text.contains("function __rg_dealloc(a,b,c){__rt.dealloc(a,b,c)}\n"),
                "{text}"
            );
            assert!(
                text.contains("function __rust_no_alloc_shim_is_unstable_v2(){}\n"),
                "{text}"
            );
            assert!(!text.contains("// `alloc` allocator shim"), "{text}");
        }
    }

    #[test]
    fn paths_without_file_name_report_diagnostics_instead_of_panicking() {
        let mut entry = duplicate(
            "entry",
            "function entry() { return 1; }\n",
            Some(1),
            Some(1),
        );
        entry.linkage = Linkage::exported("entry".into());

        let entry = EmittedItem::from_link_item(entry, &partition::CguPartitionMap::default());
        let dcx = Sink::new();
        let unit = Unit {
            label: "program".to_owned(),
            dest: UnitDest::File(PathBuf::from("..")),
            items: vec![&entry],
            exports: BTreeSet::new(),
            test_main: None,
        };
        let opts = Opts::default()
            .with_runtime(RuntimeDelivery::None)
            .with_source_map(true)
            .with_dts(true);
        let printed = print_units_with_opts(&dcx, &opts, &BTreeMap::new(), &[unit], false);
        assert_eq!(printed.len(), 1);
        assert!(dcx.errors() > 0, "invalid output path must emit diagnostic");
    }

    #[test]
    fn rlib_crate_name_parses_hashed_and_unhashed_archives() {
        assert_eq!(
            rlib_crate_name(Path::new("/tmp/deps/libmy_ui-a1b2c3d4e5.rlib")).as_deref(),
            Some("my_ui")
        );
        assert_eq!(
            rlib_crate_name(Path::new("libfoo_bar-0123abcd.rlib")).as_deref(),
            Some("foo_bar")
        );
        assert_eq!(
            rlib_crate_name(Path::new("libfoo-bar-0123456789abcdef.rlib")).as_deref(),
            Some("foo_bar")
        );
        assert_eq!(
            rlib_crate_name(Path::new("libfoo_bar.rlib")).as_deref(),
            Some("foo_bar")
        );
        assert_eq!(
            rlib_crate_name(Path::new("foo_bar.rlib")).as_deref(),
            Some("foo_bar")
        );
        assert_eq!(
            rlib_crate_name(Path::new("foo-bar.rlib")).as_deref(),
            Some("foo_bar")
        );
        assert_eq!(
            rlib_crate_name(Path::new("libmy-crate.rlib")).as_deref(),
            Some("my_crate")
        );
        assert_eq!(
            rlib_crate_name(Path::new("liblib-0123abcd.rlib")).as_deref(),
            Some("lib")
        );
        assert_eq!(rlib_crate_name(Path::new("lib.rlib")), None);
    }

    fn make_ar_archive(member_name: &str, data: &[u8]) -> Vec<u8> {
        let mut out = b"!<arch>\n".to_vec();
        let header = format!(
            "{member_name:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "0",
            "0",
            "0",
            "100644",
            data.len(),
        );
        assert_eq!(header.len(), 60);
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        if data.len() % 2 == 1 {
            out.push(b'\n');
        }
        out
    }

    fn make_test_rlib_bytes(
        crate_name: &str,
        items: &[crate::item::JsItem],
        interns: crate::jir::Interns,
    ) -> Vec<u8> {
        let obj = crate::item::write_object(
            items,
            crate_name,
            &crate::item::ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        make_ar_archive(&format!("{crate_name}.rcgu.o"), &obj)
    }

    #[test]
    fn reexport_crates_preserves_dependency_exports_and_chunks_while_demoting_others() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-link-reexport-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let make_dts = |name: &str| mires_jsast::dts::Dts {
            params: Vec::new(),
            ret: "number".to_owned(),
            types: BTreeMap::new(),
            type_imports: BTreeSet::new(),
            rust: format!("pub fn {name}() -> i32"),
            throws: None,
            docs: Vec::new(),
        };

        let ui_rlib = dir.join("libmy_ui-a1b2c3d4e5.rlib");
        let (ui_items, ui_interns) = test_jir_i32_object_items(&[
            TestJirFnSpec {
                name: "render_button",
                kind: TestJirFnKind::Const(1),
                linkage: Linkage::exported("render_button".into()),
                debug_path: "render_button",
                dts: Some(make_dts("render_button")),
            },
            TestJirFnSpec {
                name: "mount_panel",
                kind: TestJirFnKind::Const(2),
                linkage: Linkage::exported("mount_panel".into()).with_chunk("panel".to_owned()),
                debug_path: "mount_panel",
                dts: Some(make_dts("mount_panel")),
            },
            TestJirFnSpec {
                name: "ui_internal",
                kind: TestJirFnKind::Const(3),
                linkage: Linkage::internal(),
                debug_path: "ui_internal",
                dts: None,
            },
        ]);
        fs::write(
            &ui_rlib,
            make_test_rlib_bytes("my_ui", &ui_items, ui_interns),
        )
        .expect("write ui rlib");

        let other_rlib = dir.join("libother_dep-0123abcd.rlib");
        let (other_items, other_interns) = test_jir_i32_object_items(&[TestJirFnSpec {
            name: "secret_export",
            kind: TestJirFnKind::Const(99),
            linkage: Linkage::exported("secret_export".into()),
            debug_path: "secret_export",
            dts: Some(make_dts("secret_export")),
        }]);
        fs::write(
            &other_rlib,
            make_test_rlib_bytes("other_dep", &other_items, other_interns.clone()),
        )
        .expect("write other rlib");

        let core_rlib = dir.join("libcore-deadbeef.rlib");
        let (core_items, core_interns) = test_jir_i32_object_items(&[TestJirFnSpec {
            name: "core_export",
            kind: TestJirFnKind::Const(7),
            linkage: Linkage::exported("core_export".into()),
            debug_path: "core_export",
            dts: Some(make_dts("core_export")),
        }]);
        fs::write(
            &core_rlib,
            make_test_rlib_bytes("core", &core_items, core_interns.clone()),
        )
        .expect("write core rlib");

        // 1. With `reexport_crates: ["my_ui"]`, `my_ui`'s exports AND chunk metadata survive,
        //    while `other_dep` and `core` stay demoted.
        let out_js = dir.join("app.mjs");
        let manifest = Manifest {
            version: crate::manifest::MANIFEST_VERSION,
            crate_name: "app".to_owned(),
            objects: Vec::new(),
            sources: Vec::new(),
            crate_type: "cdylib".to_owned(),
            output: Some(out_js.clone()),
            rlibs: vec![ui_rlib, other_rlib.clone(), core_rlib.clone()],
            opts: Opts::default()
                .with_discover_chunks(DiscoverChunks::Auto)
                .with_chunk_ext(crate::opts::ChunkExt::Mjs)
                .with_runtime(RuntimeDelivery::None)
                .with_reexport_crates(vec!["my_ui".to_owned()]),
        };
        assert_eq!(run(&manifest), 0);
        let program = fs::read_to_string(&out_js).expect("read linked program");
        assert!(program.contains("render_button"), "{program}");
        assert!(
            !program.contains("mount_panel"),
            "chunk-only export must not leak into primary entry:\n{program}"
        );
        assert!(!program.contains("secret_export"), "{program}");
        assert!(!program.contains("core_export"), "{program}");
        let panel_path = dir.join("panel.mjs");
        assert!(
            panel_path.exists(),
            "preserved chunk metadata on re-exported rlib item must emit panel.mjs"
        );
        let panel = fs::read_to_string(&panel_path).expect("read panel chunk");
        assert!(panel.contains("mount_panel"), "{panel}");

        // 2. Unit test `process_rlib_linkage` demoted-js-export tracking: skips `core`, records
        //    `other_dep`, and preserves `my_ui` when listed.
        let mut demoted = BTreeSet::new();
        let opts_none = Opts::default();
        let mut other_link_items = crate::item::read_object(&crate::item::write_object(
            &other_items,
            "other_dep",
            &crate::item::ObjectIdentity::default(),
            other_interns.clone(),
            &BTreeMap::new(),
        ))
        .unwrap()
        .unwrap()
        .items;
        let mut core_link_items = crate::item::read_object(&crate::item::write_object(
            &core_items,
            "core",
            &crate::item::ObjectIdentity::default(),
            core_interns,
            &BTreeMap::new(),
        ))
        .unwrap()
        .unwrap()
        .items;
        process_rlib_linkage(
            &other_rlib,
            &mut other_link_items,
            &opts_none,
            None,
            &mut demoted,
        );
        process_rlib_linkage(
            &core_rlib,
            &mut core_link_items,
            &opts_none,
            None,
            &mut demoted,
        );
        assert!(!other_link_items[0].linkage.is_exported());
        assert!(!core_link_items[0].linkage.is_exported());
        assert_eq!(demoted, BTreeSet::from(["other_dep".to_owned()]));

        let opts_reexp = opts_none.with_reexport_crates(vec!["other_dep".to_owned()]);
        let mut other_reexp = crate::item::read_object(&crate::item::write_object(
            &other_items,
            "other_dep",
            &crate::item::ObjectIdentity::default(),
            other_interns,
            &BTreeMap::new(),
        ))
        .unwrap()
        .unwrap()
        .items;
        let mut demoted2 = BTreeSet::new();
        process_rlib_linkage(
            &other_rlib,
            &mut other_reexp,
            &opts_reexp,
            None,
            &mut demoted2,
        );
        assert!(other_reexp[0].linkage.is_exported());
        assert!(other_reexp[0].linkage.is_root());
        assert!(demoted2.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_reports_link_error_for_unresolved_wasm_bindgen_symbol() {
        let mut entry = duplicate(
            "entry",
            "function entry() { return __wbindgen_throw(0, 0); }\n",
            Some(1),
            Some(1),
        );
        entry.linkage = Linkage::exported("entry".into());
        entry
            .refs
            .insert(JsName::new("__wbindgen_throw".to_owned()));

        let dcx = Sink::new();
        let opts = Opts::default().with_runtime(RuntimeDelivery::None);
        let text = resolve(
            &dcx,
            &opts,
            &BTreeMap::new(),
            vec![entry],
            "program",
            None,
            None,
        );
        assert_eq!(dcx.errors(), 1);
        assert!(
            !text.contains("function __wbindgen_throw("),
            "must not emit silent runtime stub for wasm-bindgen symbol:\n{text}"
        );
    }

    #[test]
    fn read_all_inputs_preserves_exact_order_across_objects_rlibs_and_errors() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-link-par-read-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).expect("clean stale dir");
        }
        fs::create_dir_all(&dir).expect("create temp dir");

        let make_obj_bytes = |crate_name: &str, sym: &str, exported: bool| {
            let linkage = if exported {
                Linkage::exported(JsName::new(sym.to_owned()))
            } else {
                Linkage::internal()
            };
            let debug_path = format!("{crate_name}::{sym}");
            let (items, interns) = test_jir_i32_object_items(&[TestJirFnSpec {
                name: sym,
                kind: TestJirFnKind::Const(1),
                linkage,
                debug_path: &debug_path,
                dts: None,
            }]);
            crate::item::write_object(
                &items,
                crate_name,
                &crate::item::ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let obj1 = dir.join("a.o");
        let obj2 = dir.join("b.o");
        let missing_obj = dir.join("missing.o");
        let rlib1 = dir.join("libdep_one.rlib");
        let rlib2 = dir.join("libdep_two.rlib");
        let bad_rlib = dir.join("libbad.rlib");

        fs::write(&obj1, make_obj_bytes("app", "app_one", true)).expect("write obj1");
        fs::write(&obj2, make_obj_bytes("app", "app_two", false)).expect("write obj2");
        fs::write(
            &rlib1,
            make_ar_archive("dep_one.o", &make_obj_bytes("dep_one", "dep_fn_1", true)),
        )
        .expect("write rlib1");
        fs::write(
            &rlib2,
            make_ar_archive("dep_two.o", &make_obj_bytes("dep_two", "dep_fn_2", true)),
        )
        .expect("write rlib2");
        fs::write(&bad_rlib, b"not an ar archive").expect("write bad rlib");

        let objects = vec![obj1, missing_obj, obj2];
        let rlibs = vec![rlib1, bad_rlib, rlib2];
        let opts = Opts::default();

        let dcx = Sink::new();
        let mut read = Read::new(false, std::iter::empty());
        let mut demoted = BTreeSet::new();
        read_all_inputs(
            &dcx,
            &ReadInputsCfg {
                objects: &objects,
                rlibs: &rlibs,
                opts: &opts,
                test_main: None,
            },
            None,
            &mut read,
            &mut demoted,
        );

        // Compare against serial `read_into` + `read_archive_into` reference order.
        let serial_dcx = Sink::new();
        let mut serial_read = Read::new(false, std::iter::empty());
        let mut serial_demoted = BTreeSet::new();
        for path in &objects {
            read_into(&serial_dcx, path, &mut serial_read);
        }
        for path in &rlibs {
            let first = serial_read.items.len();
            read_archive_into(&serial_dcx, path, &mut serial_read);
            process_rlib_linkage(
                path,
                &mut serial_read.items[first..],
                &opts,
                None,
                &mut serial_demoted,
            );
        }

        let names: Vec<&str> = read.items.iter().map(|i| i.name.as_str()).collect();
        let serial_names: Vec<&str> = serial_read.items.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, vec!["app_one", "app_two", "dep_fn_1", "dep_fn_2"]);
        assert_eq!(names, serial_names);
        assert_eq!(demoted, serial_demoted);
        assert!(read.items[0].linkage.is_exported());
        assert!(!read.items[1].linkage.is_exported());
        // Rlib exports are demoted to Fixed (not exported).
        assert!(!read.items[2].linkage.is_exported());
        assert!(!read.items[3].linkage.is_exported());
        // Exactly 2 errors: missing.o and libbad.rlib.
        assert_eq!(dcx.errors(), 2);
        assert_eq!(serial_dcx.errors(), 2);

        fs::remove_dir_all(&dir).expect("clean temp dir");
    }

    #[test]
    fn origin_policy_skips_s5_when_minified_and_decodes_for_source_map() {
        use crate::item::{JirItem, ObjectIdentity};
        use crate::jir::interns::Interns;
        use crate::jir::origin::{Origin, OriginId, OriginKind, OriginTable, SourceFact};
        use crate::jir::semantic::*;
        use crate::opts::{MinifyMode, Profile};
        use mires_object::index_vec::IndexVec;

        let make_fn_obj =
            |name: &str, local_hash: u64, source_file: &str, callee: Option<&str>| -> LinkItem {
                let mut interns = Interns::new();
                let item_path = interns.intern_str(name);
                let file_str = interns.intern_str(source_file);
                let fact = interns.intern_source_fact(SourceFact {
                    file: file_str,
                    line: 12,
                    col: 4,
                });
                let unit_ty = TypeId(1);
                interns.intern_type(unit_type_desc(unit_ty));
                let mut refs = BTreeSet::new();
                let blocks = if let Some(callee_name) = callee {
                    refs.insert(JsName::new(callee_name.to_owned()));
                    let callee_str = interns.intern_str(callee_name);
                    IndexVec::from(vec![
                        BasicBlock {
                            cleanup: false,
                            statements: Vec::new(),
                            terminator: Terminator::Call(Call {
                                callee: Callee::Direct(DirectItemRef {
                                    item: ItemId {
                                        definition: DefinitionId {
                                            crate_id: 2,
                                            local_hash: 200,
                                        },
                                        instantiation: 0,
                                    },
                                    link_name: callee_str,
                                }),
                                semantic: CallSemantic::Ordinary,
                                arguments: Vec::new(),
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: unit_ty,
                                },
                                target: Some(BlockId(1)),
                                unwind: Unwind::Continue,
                                track_caller: crate::jir::CallerLocation::None,
                            }),
                        },
                        BasicBlock {
                            cleanup: false,
                            statements: Vec::new(),
                            terminator: Terminator::Return,
                        },
                    ])
                } else {
                    IndexVec::from(vec![BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Return,
                    }])
                };
                let block_count = blocks.len();
                let body = Body::Function(FnBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: if callee.is_some() { 1 } else { 2 },
                            local_hash,
                        },
                        instantiation: 0,
                    },
                    locals: IndexVec::from(vec![Local {
                        ty: unit_ty,
                        role: LocalRole::Return,
                    }]),
                    blocks,
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: Vec::new(),
                        result: unit_ty,
                        abi: Default::default(),
                    },
                });
                let origins = OriginTable {
                    origins: IndexVec::from(vec![Origin {
                        kind: OriginKind::Generated(item_path),
                        source: Some(fact),
                        local_name: None,
                        inline_stack: Vec::new(),
                    }]),
                    statements: Vec::new(),
                    terminators: IndexVec::from(vec![OriginId(0); block_count]),
                    locals: IndexVec::from(vec![OriginId(0)]),
                    item_path,
                    root: Some(fact),
                };
                let item = crate::item::JsItem::new_jir(
                    JsName::new(name.to_owned()),
                    ItemKind::Fn,
                    refs,
                    Vec::new(),
                    if callee.is_some() {
                        Linkage::exported(JsName::new(name.to_owned()))
                    } else {
                        Linkage::internal()
                    },
                    name.to_owned(),
                    crate::item::JsItemPayload::encoded(JirItem { body, origins }),
                );
                let bytes = crate::item::write_object(
                    &[item],
                    name,
                    &ObjectIdentity::default(),
                    interns,
                    &BTreeMap::new(),
                );
                crate::item::read_object(&bytes)
                    .expect("read object")
                    .expect("valid object")
                    .items
                    .pop()
                    .expect("one item")
            };

        let make_table = || -> BTreeMap<JsName, LinkItem> {
            let ws = make_fn_obj("ws_entry", 100, "/ws/app/src/lib.rs", Some("ext_dep"));
            let ext = make_fn_obj(
                "ext_dep",
                200,
                "/Users/dev/.cargo/registry/src/dep-1.0/src/lib.rs",
                None,
            );
            BTreeMap::from([(ws.name.clone(), ws), (ext.name.clone(), ext)])
        };

        // 1. Minified optimized build with `source_map = false` and `optimization_report = None`:
        //    both objects skip S5 decoding and release compressed S5 bytes immediately.
        let min_opts = Opts::for_profile(Profile::ReleaseSpeed)
            .with_minify(MinifyMode::Locals)
            .with_source_map(false)
            .with_optimization_report(None);
        assert_eq!(
            partition::origin_policy(&min_opts),
            partition::OriginPolicy::None
        );

        let dcx = Sink::new();
        let mut table = make_table();
        let (mut reachable, _) = reach_indexed(&dcx, &table, &min_opts);
        decode_reachable_bodies(&dcx, &mut table, &mut reachable, true, &min_opts);
        assert_eq!(dcx.errors(), 0);

        let ws_name = JsName::new("ws_entry".to_owned());
        let ext_name = JsName::new("ext_dep".to_owned());
        assert!(table[&ws_name].jir.body().is_some());
        assert!(table[&ext_name].jir.body().is_some());
        assert!(
            table[&ws_name].jir.origins().is_none(),
            "minified build without source maps or report must skip S5 origins"
        );
        assert!(
            table[&ext_name].jir.origins().is_none(),
            "minified build without source maps or report must skip S5 origins"
        );

        // Releasing sections under `OriginPolicy::None` frees compressed S5 bytes immediately.
        release_table_object_sections(&table, true, partition::origin_policy(&min_opts), None);
        assert!(
            table
                .get_mut(&ws_name)
                .unwrap()
                .jir
                .redecode_origins_from_object()
                .is_err(),
            "OriginPolicy::None must release compressed S5 bytes immediately"
        );
        assert!(
            table
                .get_mut(&ext_name)
                .unwrap()
                .jir
                .redecode_origins_from_object()
                .is_err(),
            "OriginPolicy::None must release compressed S5 bytes immediately"
        );

        // 2. Enabling `source_map` promotes policy to `OriginPolicy::All`, decodes S5 for both,
        //    and retains compressed S5 bytes for rare Phase C retries.
        let sm_opts = min_opts.with_source_map(true);
        assert_eq!(
            partition::origin_policy(&sm_opts),
            partition::OriginPolicy::All
        );
        let sm_dcx = Sink::new();
        let mut sm_table = make_table();
        let (mut sm_reachable, _) = reach_indexed(&sm_dcx, &sm_table, &sm_opts);
        decode_reachable_bodies(&sm_dcx, &mut sm_table, &mut sm_reachable, true, &sm_opts);
        assert_eq!(sm_dcx.errors(), 0);
        assert!(sm_table[&ws_name].jir.origins().is_some());
        assert!(sm_table[&ext_name].jir.origins().is_some());
        release_table_object_sections(&sm_table, true, partition::origin_policy(&sm_opts), None);
        assert!(
            sm_table
                .get_mut(&ws_name)
                .unwrap()
                .jir
                .redecode_origins_from_object()
                .is_ok(),
            "OriginPolicy::All must retain compressed S5 bytes for retry"
        );
        assert!(
            sm_table
                .get_mut(&ext_name)
                .unwrap()
                .jir
                .redecode_origins_from_object()
                .is_ok(),
            "OriginPolicy::All must retain compressed S5 bytes for retry"
        );
    }

    #[test]
    fn split_chunks_share_only_the_required_inline_runtime_members() {
        use mires_jsast::artifact::{manifest_path, ValidatedManifest};

        let dir = std::env::temp_dir().join(format!("mires-split-runtime-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let out = dir.join("app.mjs");
        let mut clock = duplicate(
            "clock",
            "function clock() { return __rt.js_now_ms(); }\n",
            Some(1),
            Some(1),
        );
        clock.linkage = Linkage::exported(clock.name.clone());
        let mut call = duplicate(
            "call",
            "function call() { return __rt.js_catch_unwind(clock); }\n",
            Some(2),
            Some(2),
        );
        call.refs.insert(clock.name.clone());
        call.linkage = Linkage::exported(call.name.clone()).with_chunk("worker".to_owned());
        let mut idle = duplicate("idle", "function idle() {}\n", Some(3), Some(3));
        idle.linkage = Linkage::exported(idle.name.clone()).with_chunk("idle".to_owned());
        let opts = Opts::default()
            .with_chunk_ext(crate::opts::ChunkExt::Mjs)
            .with_runtime(RuntimeDelivery::Inline);
        let dcx = Sink::new();
        let main = resolve(
            &dcx,
            &opts,
            &BTreeMap::new(),
            vec![clock, call, idle],
            "app",
            Some(&out),
            None,
        );
        assert_eq!(dcx.errors(), 0);
        assert!(!main.contains("__rt"), "{main}");
        let validated = ValidatedManifest::read(&manifest_path(&out)).unwrap();
        let manifest = validated.manifest();
        let runtime = &manifest.entries["shared.runtime"];
        assert_eq!(runtime.kind, EntryKind::Shared);
        let mut members = BTreeSet::new();
        let specifier = format!("./{}", runtime.program);
        for name in ["shared.mjs", "worker.mjs"] {
            let program = &manifest.artifacts[name];
            assert!(program.runtime.is_none());
            assert_eq!(program.imports[&specifier].as_ref(), Some(&runtime.program));
            let js = fs::read_to_string(dir.join(name)).unwrap();
            crate::plan::cost::runtime_members_into(&js, &mut members);
        }
        assert!(members.contains("js_catch_unwind") && members.contains("js_now_ms"));
        assert_eq!(manifest.artifacts[&runtime.program].exports, members);
        assert!(manifest.artifacts["idle.mjs"].imports.is_empty());
        // Dev mode installs DevTools formatters privately inside shared.runtime without
        // exporting `_install_devtools_formatters` or pulling the runtime into `idle.mjs`.
        let dev_dir =
            std::env::temp_dir().join(format!("mires-split-runtime-dev-{}", std::process::id()));
        fs::create_dir_all(&dev_dir).unwrap();
        let dev_out = dev_dir.join("app.mjs");
        let dev_opts = opts.with_profile(Some(crate::opts::Profile::Dev));
        let mut dev_clock = duplicate(
            "clock",
            "function clock() { return __rt.js_now_ms(); }\n",
            Some(1),
            Some(1),
        );
        dev_clock.linkage = Linkage::exported(dev_clock.name.clone());
        let mut dev_idle = duplicate("idle", "function idle() {}\n", Some(3), Some(3));
        dev_idle.linkage = Linkage::exported(dev_idle.name.clone()).with_chunk("idle".to_owned());
        let mut dev_worker = duplicate(
            "worker_fn",
            "function worker_fn() { return __rt.alloc(4); }\n",
            Some(4),
            Some(4),
        );
        dev_worker.linkage =
            Linkage::exported(dev_worker.name.clone()).with_chunk("worker".to_owned());
        let dev_dcx = Sink::new();
        let _dev_main = resolve(
            &dev_dcx,
            &dev_opts,
            &BTreeMap::new(),
            vec![dev_clock, dev_worker, dev_idle],
            "app",
            Some(&dev_out),
            None,
        );
        assert_eq!(dev_dcx.errors(), 0);
        let dev_validated = ValidatedManifest::read(&manifest_path(&dev_out)).unwrap();
        let dev_manifest = dev_validated.manifest();
        // Even with zero shared Rust items (no shared.mjs), primary and worker still share
        // `shared.runtime.mjs` so runtime allocation tables stay unified!
        assert!(!dev_manifest.artifacts.contains_key("shared.mjs"));
        let dev_rt = &dev_manifest.entries["shared.runtime"];
        let dev_rt_exports = &dev_manifest.artifacts[&dev_rt.program].exports;
        assert!(dev_rt_exports.contains("alloc") && dev_rt_exports.contains("js_now_ms"));
        assert!(!dev_rt_exports.contains("_install_devtools_formatters"));
        assert!(dev_manifest.artifacts["idle.mjs"].imports.is_empty());
        let dev_rt_js = fs::read_to_string(dev_dir.join(&dev_rt.program)).unwrap();
        assert!(dev_rt_js.contains("devtoolsFormatters"));
        assert!(!dev_rt_js.contains("as _install_devtools_formatters"));
        fs::remove_dir_all(&dev_dir).unwrap();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn shared_chunk_does_not_emit_public_class_default_or_dts_for_primary_exports() {
        use mires_marker_abi::export::{try_encode_class_export, ClassExportOp};

        let dir = std::env::temp_dir().join(format!(
            "mires-split-shared-internal-only-{}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(&dir).unwrap();
        let out = dir.join("app.mjs");
        let ctor_name = try_encode_class_export("Counter", ClassExportOp::Ctor).unwrap();
        let drop_name = try_encode_class_export("Counter", ClassExportOp::Drop).unwrap();
        let inc_name = try_encode_class_export("Counter", ClassExportOp::Method("inc")).unwrap();
        let mut ctor = duplicate(
            &ctor_name,
            &format!("function {ctor_name}() {{ return {{ v: 0 }}; }}\n"),
            Some(1),
            Some(1),
        );
        ctor.linkage = Linkage::exported(ctor.name.clone());
        let mut drop_fn = duplicate(
            &drop_name,
            &format!("function {drop_name}(self) {{}}\n"),
            Some(2),
            Some(2),
        );
        drop_fn.linkage = Linkage::exported(drop_fn.name.clone());
        let mut inc = duplicate(
            &inc_name,
            &format!("function {inc_name}(self) {{ self.v += 1; return self.v; }}\n"),
            Some(3),
            Some(3),
        );
        inc.linkage = Linkage::exported(inc.name.clone());
        let mut ssr = duplicate(
            "render_ssr",
            &format!("function render_ssr() {{ return {ctor_name}(); }}\n"),
            Some(4),
            Some(4),
        );
        ssr.refs.insert(ctor.name.clone());
        ssr.linkage = Linkage::exported(ssr.name.clone()).with_chunk("ssr".to_owned());
        let opts = Opts::default()
            .with_chunk_ext(crate::opts::ChunkExt::Mjs)
            .with_dts(true);
        let dcx = Sink::new();
        let main = resolve(
            &dcx,
            &opts,
            &BTreeMap::new(),
            vec![ctor, drop_fn, inc, ssr],
            "app",
            Some(&out),
            None,
        );
        assert_eq!(dcx.errors(), 0);
        // Primary synthesizes the complete `Counter` class; shared.mjs keeps internal bindings
        // only and must NOT synthesize a partial class or emit `shared.d.mts`.
        assert!(main.contains("class Counter"), "{main}");
        assert!(main.contains("inc("), "{main}");
        let shared = fs::read_to_string(dir.join("shared.mjs")).unwrap();
        assert!(!shared.contains("class Counter"), "{shared}");
        assert!(!dir.join("shared.d.mts").exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn split_chunks_do_not_leak_chunk_exports_or_exclusive_imports_into_primary_entry() {
        let dir = std::env::temp_dir().join(format!(
            "mires-link-no-chunk-leak-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        let make_items = |attr_chunk: bool| -> Vec<LinkItem> {
            let mut react_imp = duplicate(
                "react_imp",
                "import * as React from \"react\";\n",
                Some(10),
                Some(10),
            );
            react_imp.kind = ItemKind::Import;
            react_imp.linkage = Linkage::internal();

            let mut ssr_imp = duplicate(
                "ssr_imp",
                "import { renderToString } from \"react-dom/server\";\n",
                Some(11),
                Some(11),
            );
            ssr_imp.kind = ItemKind::Import;
            ssr_imp.linkage = Linkage::internal();

            let mut shared_helper = duplicate(
                "shared_helper",
                "function shared_helper() { return 42; }\n",
                Some(12),
                Some(12),
            );
            shared_helper.linkage = Linkage::internal();

            let mut client_app = duplicate(
                "client_app",
                "function client_app() { return React && shared_helper(); }\n",
                Some(13),
                Some(13),
            );
            client_app.refs.insert(JsName::new("react_imp".to_owned()));
            client_app
                .refs
                .insert(JsName::new("shared_helper".to_owned()));
            client_app.linkage = Linkage::exported("client_app".into());

            let mut render_ssr = duplicate(
                "render_ssr",
                "function render_ssr() { return renderToString(shared_helper()); }\n",
                Some(14),
                Some(14),
            );
            render_ssr.refs.insert(JsName::new("ssr_imp".to_owned()));
            render_ssr
                .refs
                .insert(JsName::new("shared_helper".to_owned()));
            render_ssr.linkage = if attr_chunk {
                Linkage::exported("render_ssr".into()).with_chunk("ssr".to_owned())
            } else {
                Linkage::exported("render_ssr".into())
            };

            vec![react_imp, ssr_imp, shared_helper, client_app, render_ssr]
        };

        // 1. Attribute-discovered `#[js_export(chunk = "ssr")]` alongside unchunked `client_app`.
        let out_attr = dir.join("attr").join("index.mjs");
        fs::create_dir_all(out_attr.parent().unwrap()).unwrap();
        let attr_opts = Opts::default()
            .with_discover_chunks(DiscoverChunks::Auto)
            .with_chunk_ext(crate::opts::ChunkExt::Mjs)
            .with_runtime(RuntimeDelivery::None);
        let dcx = Sink::new();
        let primary_attr = resolve(
            &dcx,
            &attr_opts,
            &BTreeMap::new(),
            make_items(true),
            "app",
            Some(&out_attr),
            None,
        );
        assert_eq!(dcx.errors(), 0);
        assert!(primary_attr.contains("client_app"), "{primary_attr}");
        assert!(primary_attr.contains("\"react\""), "{primary_attr}");
        assert!(
            !primary_attr.contains("render_ssr"),
            "chunk-only export must not leak into primary entry:\n{primary_attr}"
        );
        assert!(
            !primary_attr.contains("react-dom/server"),
            "chunk-only import must not leak into primary entry:\n{primary_attr}"
        );
        let ssr_chunk = fs::read_to_string(dir.join("attr").join("ssr.mjs")).expect("ssr.mjs");
        assert!(ssr_chunk.contains("render_ssr"), "{ssr_chunk}");
        assert!(ssr_chunk.contains("react-dom/server"), "{ssr_chunk}");
        assert!(!ssr_chunk.contains("client_app"), "{ssr_chunk}");
        for module in [&primary_attr, &ssr_chunk] {
            assert!(module.contains("\"./shared.mjs\""), "{module}");
            assert!(!module.contains("function shared_helper("), "{module}");
        }
        let shared = fs::read_to_string(dir.join("attr").join("shared.mjs")).expect("shared.mjs");
        assert!(shared.contains("function shared_helper("), "{shared}");
        assert!(!shared.contains("react-dom/server"), "{shared}");

        // 2. Explicit `js-chunk=ssr:render_ssr` alongside unchunked `client_app`.
        let out_cli = dir.join("cli").join("index.mjs");
        fs::create_dir_all(out_cli.parent().unwrap()).unwrap();
        let cli_opts = Opts::default()
            .with_discover_chunks(DiscoverChunks::Off)
            .with_chunk_ext(crate::opts::ChunkExt::Mjs)
            .try_with_chunks(vec![(
                crate::opts::ChunkName::parse("ssr").unwrap(),
                "render_ssr".to_owned(),
            )])
            .unwrap()
            .with_runtime(RuntimeDelivery::None);
        let dcx = Sink::new();
        let primary_cli = resolve(
            &dcx,
            &cli_opts,
            &BTreeMap::new(),
            make_items(false),
            "app",
            Some(&out_cli),
            None,
        );
        assert_eq!(dcx.errors(), 0);
        assert!(primary_cli.contains("client_app"), "{primary_cli}");
        assert!(!primary_cli.contains("render_ssr"), "{primary_cli}");
        assert!(!primary_cli.contains("react-dom/server"), "{primary_cli}");
        let ssr_cli = fs::read_to_string(dir.join("cli").join("ssr.mjs")).expect("cli ssr.mjs");
        assert!(ssr_cli.contains("render_ssr"), "{ssr_cli}");
        assert!(ssr_cli.contains("react-dom/server"), "{ssr_cli}");

        // 3. All exports chunked: primary entry leaks neither export nor external import.
        let out_all = dir.join("all").join("index.mjs");
        fs::create_dir_all(out_all.parent().unwrap()).unwrap();
        let mut all_chunked = make_items(true);
        all_chunked.retain(|item| item.name.as_str() != "client_app");
        let dcx = Sink::new();
        let primary_all = resolve(
            &dcx,
            &attr_opts,
            &BTreeMap::new(),
            all_chunked,
            "app",
            Some(&out_all),
            None,
        );
        assert_eq!(dcx.errors(), 0);
        assert!(!primary_all.contains("render_ssr"), "{primary_all}");
        assert!(!primary_all.contains("react-dom/server"), "{primary_all}");

        // Cargo publishes the primary under a different filename. A primary export called
        // from a chunk must remain public without any imports from that transient path.
        let mut items = make_items(true);
        let helper = items
            .iter_mut()
            .find(|i| i.name.as_str() == "shared_helper")
            .unwrap();
        helper.linkage = Linkage::exported(helper.name.clone());
        helper.dts = Some(mires_jsast::dts::Dts {
            params: vec![],
            ret: "number".to_owned(),
            types: BTreeMap::new(),
            type_imports: BTreeSet::new(),
            rust: String::new(),
            throws: None,
            docs: vec![],
        });
        let out = dir.join("raw-name.mjs");
        let opts = attr_opts.with_dts(true);
        let main = resolve(
            &dcx,
            &opts,
            &BTreeMap::new(),
            items,
            "app",
            Some(&out),
            None,
        );
        assert_eq!(dcx.errors(), 0);
        assert!(
            main.contains("export { client_app, shared_helper }"),
            "{main}"
        );
        assert!(!main.contains("function shared_helper("), "{main}");
        let dts = fs::read_to_string(dir.join("raw-name.d.mts")).unwrap();
        assert!(dts.contains("function shared_helper(): number"), "{dts}");
        let ssr = fs::read_to_string(dir.join("ssr.mjs")).unwrap();
        assert!(ssr.contains("\"./shared.mjs\""), "{ssr}");
        assert!(!ssr.contains("raw-name"), "{ssr}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn detects_wasm_bindgen_external_imports_and_reports_error() {
        let mut wbg_imp = duplicate(
            "__wbindgen_describe",
            "import { __wbindgen_describe } from \"wbg\";\n",
            Some(90),
            Some(90),
        );
        wbg_imp.kind = ItemKind::Import;
        wbg_imp.linkage = Linkage::internal();
        wbg_imp.debug_path = "wbg".to_owned();

        let mut uuid_helper = duplicate(
            "uuid_v4_js",
            "function uuid_v4_js() { return __wbindgen_describe(); }\n",
            Some(91),
            Some(91),
        );
        uuid_helper
            .refs
            .insert(JsName::new("__wbindgen_describe".to_owned()));
        uuid_helper.linkage = Linkage::exported("uuid_v4_js".into());

        let dcx = Sink::new();
        let opts = Opts::default().with_runtime(RuntimeDelivery::None);
        let _ = resolve(
            &dcx,
            &opts,
            &BTreeMap::new(),
            vec![wbg_imp, uuid_helper],
            "wbg_app",
            None,
            None,
        );
        assert!(
            dcx.errors() >= 1,
            "wasm-bindgen `wbg` external import must fail the link with actionable advice"
        );
    }

    #[test]
    fn test_main_with_chunked_js_export_emits_single_esm_unit_exporting_main() {
        use std::process::Command;
        use std::sync::atomic::{AtomicU64, Ordering};

        use mires_jsast::artifact::{manifest_path, ValidatedManifest, VerifiedManifest};

        use crate::opts::{ChunkExt, ChunkName, MinifyMode};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-link-test-main-chunked-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(&dir).unwrap();

        let main_sym = "next_app$main$h0123456789abcdef";
        let make_items = || -> Vec<LinkItem> {
            let mut helper = duplicate(
                "format_helper",
                "function format_helper(ready) { return ready ? 'ready' : 'idle'; }\n",
                Some(1),
                Some(1),
            );
            helper.linkage = Linkage::internal();

            let mut format_status = duplicate(
                "formatStatus",
                "function formatStatus(ready) { return 'status:' + format_helper(ready); }\n",
                Some(2),
                Some(2),
            );
            format_status
                .refs
                .insert(JsName::new("format_helper".to_owned()));
            format_status.linkage =
                Linkage::exported("formatStatus".into()).with_chunk("logic".to_owned());

            let mut test_main_item = duplicate(
                main_sym,
                &format!("function {main_sym}() {{ return formatStatus(true); }}\n"),
                Some(3),
                Some(3),
            );
            test_main_item
                .refs
                .insert(JsName::new("formatStatus".to_owned()));
            test_main_item.linkage = Linkage::internal();

            vec![helper, format_status, test_main_item]
        };

        // 1. `ResolvedLinkConfig::resolve` always selects `LinkTarget::Single` when `test_main`
        //    is present, even with `DiscoverChunks::Auto`, no output path, explicit `--chunk`,
        //    or colliding chunk/shared names, without emitting spurious chunk diagnostics.
        let table: BTreeMap<JsName, LinkItem> = make_items()
            .into_iter()
            .map(|item| (item.name.clone(), item))
            .collect();
        let auto_opts = Opts::default()
            .with_discover_chunks(DiscoverChunks::Auto)
            .with_runtime(RuntimeDelivery::None);
        let dcx = Sink::new();
        let cfg = ResolvedLinkConfig::resolve(&dcx, &auto_opts, &table, None, Some(main_sym))
            .expect("test_main must skip chunk discovery even without output path");
        assert_eq!(dcx.errors(), 0);
        assert!(!cfg.is_split());
        assert_eq!(cfg.opts.discover_chunks(), DiscoverChunks::Off);
        assert!(cfg.opts.chunks().is_empty());
        assert!(cfg.opts.roots().iter().any(|root| root == main_sym));
        assert!(!is_chunked(&cfg.opts, &table));

        let explicit_opts = auto_opts
            .clone()
            .try_with_chunks(vec![(
                ChunkName::parse("logic").unwrap(),
                "formatStatus".to_owned(),
            )])
            .unwrap()
            .try_with_shared_chunk(ChunkName::parse("shared").unwrap())
            .unwrap();
        let colliding_out = dir.join("logic.mjs");
        let dcx = Sink::new();
        let cfg = ResolvedLinkConfig::resolve(
            &dcx,
            &explicit_opts,
            &table,
            Some(&colliding_out),
            Some(main_sym),
        )
        .expect("test_main must ignore explicit chunks and colliding output names");
        assert_eq!(dcx.errors(), 0);
        assert!(!cfg.is_split());
        assert_eq!(cfg.opts.discover_chunks(), DiscoverChunks::Off);
        assert!(cfg.opts.chunks().is_empty());

        // 2. Full single-unit link with default `DiscoverChunks::Auto` emits one ESM unit
        //    exporting `main()`, pins and roots `test_main`, and writes no chunk sidecars.
        let single_dir = dir.join("single");
        fs::create_dir_all(&single_dir).unwrap();
        let out_path = single_dir.join("test_bin.mjs");
        let dcx = Sink::new();
        let emitted = resolve(
            &dcx,
            &auto_opts.clone().with_chunk_ext(ChunkExt::Mjs),
            &BTreeMap::new(),
            make_items(),
            "next_app",
            Some(&out_path),
            Some(main_sym),
        );
        assert_eq!(dcx.errors(), 0);
        fs::write(&out_path, emitted.as_bytes()).unwrap();
        assert!(
            emitted.contains(&format!("function {main_sym}(")),
            "expected test_main definition:\n{emitted}"
        );
        assert!(
            emitted.contains(&format!(
                "export function main() {{ return {main_sym}(); }}"
            )),
            "expected synthesized main() export:\n{emitted}"
        );
        assert!(
            emitted.contains("function formatStatus("),
            "expected chunked export body in single unit:\n{emitted}"
        );
        for forbidden in [
            "logic.js",
            "logic.mjs",
            "shared.js",
            "shared.mjs",
            "shared.runtime.js",
            "shared.runtime.mjs",
        ] {
            assert!(
                !single_dir.join(forbidden).exists(),
                "test harness must not emit split chunk `{forbidden}`"
            );
        }
        let validated = ValidatedManifest::read(&manifest_path(&out_path)).unwrap();
        assert_eq!(validated.manifest().entries.len(), 1);
        assert!(validated.manifest().artifacts["test_bin.mjs"]
            .exports
            .contains("main"));
        VerifiedManifest::read_and_verify(&manifest_path(&out_path), &single_dir)
            .expect("single-unit test manifest must verify");

        // 3. Explicit `--chunk` + minification keeps `test_main` pinned, minifies internals,
        //    emits no chunks, and executes `main()` end-to-end in Node.
        let min_dir = dir.join("minified");
        fs::create_dir_all(&min_dir).unwrap();
        let min_out = min_dir.join("test_min.mjs");
        let min_opts = explicit_opts
            .with_chunk_ext(ChunkExt::Mjs)
            .with_minify(MinifyMode::All)
            .with_comments(false);
        let dcx = Sink::new();
        let min_emitted = resolve(
            &dcx,
            &min_opts,
            &BTreeMap::new(),
            make_items(),
            "next_app",
            Some(&min_out),
            Some(main_sym),
        );
        assert_eq!(dcx.errors(), 0);
        fs::write(&min_out, min_emitted.as_bytes()).unwrap();
        assert!(
            min_emitted.contains(&format!("function {main_sym}(")),
            "test_main must remain pinned under minification:\n{min_emitted}"
        );
        assert!(
            !min_emitted.contains("format_helper"),
            "internal helper should still minify:\n{min_emitted}"
        );
        assert!(
            min_emitted.contains(&format!(
                "export function main() {{ return {main_sym}(); }}"
            )),
            "expected synthesized main() export in minified output:\n{min_emitted}"
        );
        assert!(!min_dir.join("logic.mjs").exists());
        assert!(!min_dir.join("shared.mjs").exists());

        // 4. `js-dev-modules=on` also routes through `LinkTarget::Single` (`DevEsm`) and exports
        //    `main()` without splitting into named chunks.
        let dev_dir = dir.join("dev_esm");
        fs::create_dir_all(&dev_dir).unwrap();
        let dev_out = dev_dir.join("test_dev.mjs");
        let dev_opts = auto_opts
            .clone()
            .with_chunk_ext(ChunkExt::Mjs)
            .with_dev_modules(true);
        let dcx = Sink::new();
        let dev_emitted = resolve(
            &dcx,
            &dev_opts,
            &BTreeMap::new(),
            make_items(),
            "next_app",
            Some(&dev_out),
            Some(main_sym),
        );
        assert_eq!(dcx.errors(), 0);
        fs::write(&dev_out, dev_emitted.as_bytes()).unwrap();
        assert!(
            dev_emitted.contains(&format!(
                "export function main() {{ return {main_sym}(); }}"
            )),
            "expected synthesized main() export in dev_esm output:\n{dev_emitted}"
        );
        assert!(!dev_dir.join("logic.mjs").exists());
        assert!(!dev_dir.join("shared.mjs").exists());

        // 5. Verify all three emitted test harnesses execute `main()` and call the chunked export.
        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "import assert from 'node:assert';\n\
             import { main as singleMain } from './single/test_bin.mjs';\n\
             import { main as minMain } from './minified/test_min.mjs';\n\
             import { main as devMain } from './dev_esm/test_dev.mjs';\n\
             assert.strictEqual(singleMain(), 'status:ready');\n\
             assert.strictEqual(minMain(), 'status:ready');\n\
             assert.strictEqual(devMain(), 'status:ready');\n",
        )
        .unwrap();
        let out = Command::new("node")
            .arg(&runner)
            .output()
            .expect("node executable must be available");
        assert!(
            out.status.success(),
            "node test_main check failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        // 6. `process_rlib_linkage` with `test_main.is_some()` demotes non-reexported chunked
        //    dependency exports cleanly to `Linkage::Fixed` (callable by tests without chunking).
        let mut rlib_items = vec![{
            let mut item = duplicate(
                "formatStatus",
                "function formatStatus(ready) { return ready ? 'ready' : 'idle'; }\n",
                Some(10),
                Some(10),
            );
            item.linkage = Linkage::exported("formatStatus".into()).with_chunk("logic".to_owned());
            item
        }];
        let mut demoted = BTreeSet::new();
        process_rlib_linkage(
            Path::new("libnext_app-01234567.rlib"),
            &mut rlib_items,
            &auto_opts,
            Some(main_sym),
            &mut demoted,
        );
        assert_eq!(
            rlib_items[0].linkage,
            Linkage::fixed("formatStatus".into()),
            "non-reexported rlib chunked export must demote to fixed linkage for test callers"
        );
        assert!(rlib_items[0].linkage.chunk().is_none());

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_main_runs_jir_chunked_export_identically_to_non_chunked_export() {
        use std::process::Command;
        use std::sync::atomic::{AtomicU64, Ordering};

        use mires_jsast::artifact::{manifest_path, VerifiedManifest};

        use crate::item::ObjectIdentity;
        use crate::opts::{ChunkExt, OptimizerConfig};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-link-test-main-jir-chunked-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(&dir).unwrap();

        let main_sym = "starter$main$h0123456789abcdef";
        let write_crate_obj = |path: &Path, chunk: Option<&str>| {
            let export_linkage = match chunk {
                Some(chunk_name) => {
                    Linkage::exported("formatStatus".into()).with_chunk(chunk_name.to_owned())
                }
                None => Linkage::exported("formatStatus".into()),
            };
            let (items, interns) = test_jir_i32_object_items(&[
                TestJirFnSpec {
                    name: "formatStatus",
                    kind: TestJirFnKind::Const(42),
                    linkage: export_linkage,
                    debug_path: "starter::format_status",
                    dts: None,
                },
                TestJirFnSpec {
                    name: main_sym,
                    kind: TestJirFnKind::Call("formatStatus"),
                    linkage: Linkage::internal(),
                    debug_path: "starter::main",
                    dts: None,
                },
            ]);
            let obj = crate::item::write_object(
                &items,
                "starter",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            );
            fs::write(path, obj).unwrap();
        };

        let chunked_obj = dir.join("starter_chunked.rcgu.o");
        let plain_obj = dir.join("starter_plain.rcgu.o");
        write_crate_obj(&chunked_obj, Some("logic"));
        write_crate_obj(&plain_obj, None);

        for (mode_label, optimizer) in [
            ("dev", OptimizerConfig::default()),
            ("opt", OptimizerConfig::on()),
        ] {
            let chunked_dir = dir.join(format!("{mode_label}_chunked"));
            let plain_dir = dir.join(format!("{mode_label}_plain"));
            fs::create_dir_all(&chunked_dir).unwrap();
            fs::create_dir_all(&plain_dir).unwrap();

            let chunked_out = chunked_dir.join("test.mjs");
            let plain_out = plain_dir.join("test.mjs");
            let opts = Opts::default()
                .with_discover_chunks(DiscoverChunks::Auto)
                .with_chunk_ext(ChunkExt::Mjs)
                .with_runtime(RuntimeDelivery::None)
                .with_optimizer(optimizer)
                .with_roots(vec![main_sym.to_owned()]);

            let chunked_manifest = Manifest {
                version: crate::manifest::MANIFEST_VERSION,
                crate_name: "starter".to_owned(),
                objects: vec![chunked_obj.clone()],
                sources: Vec::new(),
                crate_type: "bin".to_owned(),
                output: Some(chunked_out.clone()),
                rlibs: Vec::new(),
                opts: opts.clone(),
            };
            let plain_manifest = Manifest {
                version: crate::manifest::MANIFEST_VERSION,
                crate_name: "starter".to_owned(),
                objects: vec![plain_obj.clone()],
                sources: Vec::new(),
                crate_type: "bin".to_owned(),
                output: Some(plain_out.clone()),
                rlibs: Vec::new(),
                opts,
            };

            assert_eq!(
                run_with_test_main(&chunked_manifest, Some(main_sym)),
                0,
                "{mode_label}: chunked test_main link must succeed"
            );
            assert_eq!(
                run_with_test_main(&plain_manifest, Some(main_sym)),
                0,
                "{mode_label}: plain test_main link must succeed"
            );

            assert!(!chunked_dir.join("logic.mjs").exists());
            assert!(!chunked_dir.join("shared.mjs").exists());

            let chunked_js = fs::read_to_string(&chunked_out).unwrap();
            let plain_js = fs::read_to_string(&plain_out).unwrap();
            assert_eq!(
                chunked_js, plain_js,
                "{mode_label}: chunked #[js_export] under test_main must emit identical JS to non-chunked"
            );
            assert!(
                chunked_js.contains(&format!(
                    "export function main() {{ return {main_sym}(); }}"
                )),
                "{mode_label}: expected synthesized main() export:\n{chunked_js}"
            );
            VerifiedManifest::read_and_verify(&manifest_path(&chunked_out), &chunked_dir)
                .expect("chunked test_main manifest must verify");
        }

        // Also confirm a re-exported dependency `.rlib` containing a chunked export links into
        // one unit with `main()` when `test_main` is set.
        let rlib_dir = dir.join("reexport_rlib");
        fs::create_dir_all(&rlib_dir).unwrap();
        let dep_rlib = rlib_dir.join("libdep_logic-a1b2c3d4.rlib");
        let (dep_items, dep_interns) = test_jir_i32_object_items(&[TestJirFnSpec {
            name: "formatStatus",
            kind: TestJirFnKind::Const(77),
            linkage: Linkage::exported("formatStatus".into()).with_chunk("logic".to_owned()),
            debug_path: "dep_logic::format_status",
            dts: None,
        }]);
        fs::write(
            &dep_rlib,
            make_test_rlib_bytes("dep_logic", &dep_items, dep_interns),
        )
        .unwrap();

        let test_obj = rlib_dir.join("integration.rcgu.o");
        let (test_items, test_interns) = test_jir_i32_object_items(&[
            TestJirFnSpec {
                name: "starter$unused$h0000000000000000",
                kind: TestJirFnKind::Const(0),
                linkage: Linkage::internal(),
                debug_path: "starter::unused",
                dts: None,
            },
            TestJirFnSpec {
                name: main_sym,
                kind: TestJirFnKind::Call("formatStatus"),
                linkage: Linkage::internal(),
                debug_path: "starter::main",
                dts: None,
            },
        ]);
        fs::write(
            &test_obj,
            crate::item::write_object(
                &test_items,
                "starter",
                &ObjectIdentity::default(),
                test_interns,
                &BTreeMap::new(),
            ),
        )
        .unwrap();
        let rlib_out = rlib_dir.join("integration.mjs");
        let rlib_manifest = Manifest {
            version: crate::manifest::MANIFEST_VERSION,
            crate_name: "starter".to_owned(),
            objects: vec![test_obj],
            sources: Vec::new(),
            crate_type: "bin".to_owned(),
            output: Some(rlib_out.clone()),
            rlibs: vec![dep_rlib],
            opts: Opts::default()
                .with_discover_chunks(DiscoverChunks::Auto)
                .with_chunk_ext(ChunkExt::Mjs)
                .with_runtime(RuntimeDelivery::None)
                .with_reexport_crates(vec!["dep_logic".to_owned()]),
        };
        assert_eq!(run_with_test_main(&rlib_manifest, Some(main_sym)), 0);
        assert!(!rlib_dir.join("logic.mjs").exists());
        assert!(!rlib_dir.join("shared.mjs").exists());
        VerifiedManifest::read_and_verify(&manifest_path(&rlib_out), &rlib_dir)
            .expect("reexported-rlib test_main manifest must verify");

        let runner = dir.join("run_jir.mjs");
        fs::write(
            &runner,
            "import assert from 'node:assert';\n\
             import { main as devMain } from './dev_chunked/test.mjs';\n\
             import { main as optMain } from './opt_chunked/test.mjs';\n\
             import { main as rlibMain } from './reexport_rlib/integration.mjs';\n\
             assert.strictEqual(devMain(), 42);\n\
             assert.strictEqual(optMain(), 42);\n\
             assert.strictEqual(rlibMain(), 77);\n",
        )
        .unwrap();
        let out = Command::new("node")
            .arg(&runner)
            .output()
            .expect("node executable must be available");
        assert!(
            out.status.success(),
            "node JIR test_main check failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_main_dces_uncalled_exported_component_and_react_imports() {
        use std::process::Command;
        use std::sync::atomic::{AtomicU64, Ordering};

        use crate::opts::ChunkExt;

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mires-link-test-main-dce-react-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(&dir).unwrap();

        let main_sym = "demo_next$main$h0123456789abcdef";
        let make_items = || -> Vec<LinkItem> {
            let mut react_use_state = duplicate(
                "$__ext_useState",
                "import { useState as $__ext_useState } from \"react\";\n",
                Some(1),
                Some(1),
            );
            react_use_state.kind = ItemKind::Import;
            react_use_state.linkage = Linkage::fixed("$__ext_useState".into());
            react_use_state.debug_path = "react".to_owned();

            let mut react_jsx = duplicate(
                "$__ext_jsx",
                "import { jsx as $__ext_jsx } from \"react/jsx-runtime\";\n",
                Some(2),
                Some(2),
            );
            react_jsx.kind = ItemKind::Import;
            react_jsx.linkage = Linkage::fixed("$__ext_jsx".into());
            react_jsx.debug_path = "react/jsx-runtime".to_owned();

            let mut format_status = duplicate(
                "format_status",
                "function format_status(n) { return n === 1 ? '1 update from Rust' : n + ' updates from Rust'; }\n",
                Some(3),
                Some(3),
            );
            format_status.linkage = Linkage::internal();

            let mut format_status_export = duplicate(
                "formatStatus",
                "function formatStatus(n) { return format_status(n); }\n",
                Some(4),
                Some(4),
            );
            format_status_export
                .refs
                .insert(JsName::new("format_status".to_owned()));
            format_status_export.linkage =
                Linkage::exported("formatStatus".into()).with_chunk("logic".to_owned());

            let mut counter_panel = duplicate(
                "CounterPanel",
                "function CounterPanel() { const [n] = $__ext_useState(0); return $__ext_jsx('p', { children: format_status(n) }); }\n",
                Some(5),
                Some(5),
            );
            counter_panel
                .refs
                .insert(JsName::new("$__ext_useState".to_owned()));
            counter_panel
                .refs
                .insert(JsName::new("$__ext_jsx".to_owned()));
            counter_panel
                .refs
                .insert(JsName::new("format_status".to_owned()));
            counter_panel.linkage = Linkage::exported("CounterPanel".into());

            let mut extra_root_fn = duplicate(
                "extraRoot",
                "function extraRoot() { return 'extra-root-kept'; }\n",
                Some(6),
                Some(6),
            );
            extra_root_fn.linkage = Linkage::exported("extraRoot".into());

            let mut test_main_item = duplicate(
                main_sym,
                &format!("function {main_sym}() {{ return format_status(3); }}\n"),
                Some(7),
                Some(7),
            );
            test_main_item
                .refs
                .insert(JsName::new("format_status".to_owned()));
            test_main_item.linkage = Linkage::internal();

            vec![
                react_use_state,
                react_jsx,
                format_status,
                format_status_export,
                counter_panel,
                extra_root_fn,
                test_main_item,
            ]
        };

        let base_opts = Opts::default()
            .with_discover_chunks(DiscoverChunks::Auto)
            .with_chunk_ext(ChunkExt::Mjs)
            .with_runtime(RuntimeDelivery::None);

        // 1. Default single-unit test link: uncalled `CounterPanel` and its `"react"` /
        //    `"react/jsx-runtime"` imports are dead-code eliminated, while `format_status` is
        //    reached from `main_sym` and executes cleanly without `node_modules/react`.
        let single_dir = dir.join("single");
        fs::create_dir_all(&single_dir).unwrap();
        let single_out = single_dir.join("test_bin.mjs");
        let dcx = Sink::new();
        let single_js = resolve(
            &dcx,
            &base_opts,
            &BTreeMap::new(),
            make_items(),
            "demo_next",
            Some(&single_out),
            Some(main_sym),
        );
        assert_eq!(dcx.errors(), 0);
        fs::write(&single_out, single_js.as_bytes()).unwrap();
        assert!(
            !single_js.contains("from \"react\"")
                && !single_js.contains("from \"react/jsx-runtime\"")
                && !single_js.contains("CounterPanel")
                && !single_js.contains("extraRoot"),
            "uncalled exports and React imports must be DCE'd under test_main:\n{single_js}"
        );
        assert!(
            single_js.contains("function format_status("),
            "called helper must be reached:\n{single_js}"
        );
        assert!(
            single_js.contains(&format!(
                "export function main() {{ return {main_sym}(); }}"
            )),
            "expected synthesized main() export:\n{single_js}"
        );

        // 2. `js-dev-modules=on` (`DevEsm`) also omits uncalled React exports and imports.
        let dev_dir = dir.join("dev_esm");
        fs::create_dir_all(&dev_dir).unwrap();
        let dev_out = dev_dir.join("test_dev.mjs");
        let dcx = Sink::new();
        let dev_js = resolve(
            &dcx,
            &base_opts.clone().with_dev_modules(true),
            &BTreeMap::new(),
            make_items(),
            "demo_next",
            Some(&dev_out),
            Some(main_sym),
        );
        assert_eq!(dcx.errors(), 0);
        fs::write(&dev_out, dev_js.as_bytes()).unwrap();
        assert!(
            !dev_js.contains("from \"react\"") && !dev_js.contains("CounterPanel"),
            "dev_esm entry must not import react or export uncalled component:\n{dev_js}"
        );
        let parts_dir = dev_dir.join("test_dev.parts");
        if parts_dir.is_dir() {
            for entry in fs::read_dir(&parts_dir).unwrap() {
                let path = entry.unwrap().path();
                if path.extension().and_then(|e| e.to_str()) == Some("mjs") {
                    let text = fs::read_to_string(&path).unwrap();
                    assert!(
                        !text.contains("from \"react\"") && !text.contains("CounterPanel"),
                        "dev_esm part `{}` must not import react:\n{text}",
                        path.display()
                    );
                }
            }
        }

        // 3. Explicit `opts.roots()` alongside `test_main` keeps the requested root alive while
        //    still DCE'ing unrelated React component exports.
        let root_dir = dir.join("explicit_root");
        fs::create_dir_all(&root_dir).unwrap();
        let root_out = root_dir.join("test_root.mjs");
        let dcx = Sink::new();
        let root_js = resolve(
            &dcx,
            &base_opts.with_roots(vec!["extraRoot".to_owned()]),
            &BTreeMap::new(),
            make_items(),
            "demo_next",
            Some(&root_out),
            Some(main_sym),
        );
        assert_eq!(dcx.errors(), 0);
        fs::write(&root_out, root_js.as_bytes()).unwrap();
        assert!(
            !root_js.contains("from \"react\"") && !root_js.contains("CounterPanel"),
            "unlisted React export must stay DCE'd even with explicit --root:\n{root_js}"
        );
        assert!(
            root_js.contains("extraRoot"),
            "explicit --root must remain alive alongside test_main:\n{root_js}"
        );

        // 4. Execute all three modules in Node with zero `node_modules/react`.
        let runner = dir.join("run.mjs");
        fs::write(
            &runner,
            "import assert from 'node:assert/strict';\n\
             import { main as singleMain } from './single/test_bin.mjs';\n\
             import { main as devMain } from './dev_esm/test_dev.mjs';\n\
             import { main as rootMain, extraRoot } from './explicit_root/test_root.mjs';\n\
             assert.equal(singleMain(), '3 updates from Rust');\n\
             assert.equal(devMain(), '3 updates from Rust');\n\
             assert.equal(rootMain(), '3 updates from Rust');\n\
             assert.equal(extraRoot(), 'extra-root-kept');\n",
        )
        .unwrap();
        let out = Command::new("node")
            .arg(&runner)
            .output()
            .expect("node executable must be available");
        assert!(
            out.status.success(),
            "node test_main React-DCE check failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    fn rsc_test_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mires-rsc-split-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn rsc_test_react_imports() -> (LinkItem, LinkItem) {
        let mut react_use_state = duplicate(
            "$__ext_useState",
            "import { useState as $__ext_useState } from \"react\";\n",
            Some(1),
            Some(1),
        );
        react_use_state.kind = ItemKind::Import;
        react_use_state.linkage = Linkage::fixed("$__ext_useState".into());
        react_use_state.debug_path = "react".to_owned();

        let mut react_jsx = duplicate(
            "$__ext_jsx",
            "import { jsx as $__ext_jsx } from \"react/jsx-runtime\";\n",
            Some(2),
            Some(2),
        );
        react_jsx.kind = ItemKind::Import;
        react_jsx.linkage = Linkage::fixed("$__ext_jsx".into());
        react_jsx.debug_path = "react/jsx-runtime".to_owned();
        (react_use_state, react_jsx)
    }

    fn rsc_test_dts(
        rust: &str,
        params: Vec<mires_jsast::dts::DtsParam>,
        ret: &str,
    ) -> mires_jsast::dts::Dts {
        mires_jsast::dts::Dts {
            rust: rust.to_owned(),
            params,
            ret: ret.to_owned(),
            throws: None,
            docs: Vec::new(),
            types: BTreeMap::new(),
            type_imports: BTreeSet::new(),
        }
    }

    fn rsc_test_base_opts() -> Opts {
        Opts::default()
            .with_discover_chunks(DiscoverChunks::Auto)
            .with_chunk_ext(crate::opts::ChunkExt::Mjs)
            .with_runtime(RuntimeDelivery::None)
            .with_dts(true)
            .with_source_map(true)
    }

    fn rsc_test_mixed_items() -> Vec<LinkItem> {
        use mires_jsast::dts::{
            try_encode_class_export, try_encode_default_export, ClassExportOp, DtsParam,
        };

        let (react_use_state, react_jsx) = rsc_test_react_imports();

        let mut ssr_imp = duplicate(
            "$__ext_renderToString",
            "import { renderToString as $__ext_renderToString } from \"react-dom/server\";\n",
            Some(3),
            Some(3),
        );
        ssr_imp.kind = ItemKind::Import;
        ssr_imp.linkage = Linkage::fixed("$__ext_renderToString".into());
        ssr_imp.debug_path = "react-dom/server".to_owned();

        let mut shared_state = duplicate(
            "SHARED_STATE",
            "let SHARED_STATE = { hits: 0 };\n",
            Some(4),
            Some(4),
        );
        shared_state.kind = ItemKind::Static;
        shared_state.linkage = Linkage::internal();

        let mut shared_bump = duplicate(
            "shared_bump",
            "function shared_bump(delta) { SHARED_STATE.hits += delta; return SHARED_STATE.hits; }\n",
            Some(5),
            Some(5),
        );
        shared_bump
            .refs
            .insert(JsName::new("SHARED_STATE".to_owned()));
        shared_bump.linkage = Linkage::internal();

        let mut compute_tax = duplicate(
            "computeTax",
            "function computeTax(amount) { return shared_bump(1) * 100 + amount; }\n",
            Some(6),
            Some(6),
        );
        compute_tax
            .refs
            .insert(JsName::new("shared_bump".to_owned()));
        compute_tax.linkage = Linkage::exported("computeTax".into());
        compute_tax.dts = Some(rsc_test_dts(
            "pub fn compute_tax(amount: i32) -> i32",
            vec![DtsParam {
                name: "amount".to_owned(),
                ty: "number".to_owned(),
                optional: false,
            }],
            "number",
        ));

        let mut render_ssr = duplicate(
            "renderSsr",
            "function renderSsr() { return $__ext_renderToString($__ext_jsx('p', {})); }\n",
            Some(7),
            Some(7),
        );
        render_ssr
            .refs
            .insert(JsName::new("$__ext_renderToString".to_owned()));
        render_ssr.refs.insert(JsName::new("$__ext_jsx".to_owned()));
        render_ssr.linkage = Linkage::exported("renderSsr".into());
        render_ssr.dts = Some(rsc_test_dts(
            "pub fn render_ssr() -> String",
            Vec::new(),
            "string",
        ));

        let mut counter_panel = duplicate(
            "CounterPanel",
            "function CounterPanel(step) { const s = $__ext_useState(shared_bump(step)); return $__ext_jsx('div', { count: s }); }\n",
            Some(8),
            Some(8),
        );
        counter_panel
            .refs
            .insert(JsName::new("$__ext_useState".to_owned()));
        counter_panel
            .refs
            .insert(JsName::new("$__ext_jsx".to_owned()));
        counter_panel
            .refs
            .insert(JsName::new("shared_bump".to_owned()));
        counter_panel.linkage = Linkage::exported("CounterPanel".into());
        counter_panel.map = crate::item::ItemMap {
            sources: vec!["src/lib.rs".to_owned()],
            names: Vec::new(),
            segments: vec![crate::item::MapSegment {
                line: 0,
                col: 0,
                source: 0,
                src_line: 20,
                src_col: 0,
                name: None,
            }],
        };
        counter_panel.dts = Some(rsc_test_dts(
            "pub fn CounterPanel(step: i32) -> Element",
            vec![DtsParam {
                name: "step".to_owned(),
                ty: "number".to_owned(),
                optional: false,
            }],
            "unknown",
        ));

        let mut toggle = duplicate(
            "Toggle",
            "function Toggle() { return $__ext_jsx('button', {}); }\n",
            Some(9),
            Some(9),
        );
        toggle.refs.insert(JsName::new("$__ext_jsx".to_owned()));
        toggle.linkage = Linkage::exported("Toggle".into());
        toggle.dts = Some(rsc_test_dts(
            "pub fn Toggle() -> Element",
            Vec::new(),
            "unknown",
        ));

        let default_wire = try_encode_default_export("App").unwrap();
        let mut default_app = duplicate(
            &default_wire,
            &format!("function {default_wire}() {{ return $__ext_jsx('main', {{}}); }}\n"),
            Some(10),
            Some(10),
        );
        default_app
            .refs
            .insert(JsName::new("$__ext_jsx".to_owned()));
        default_app.linkage = Linkage::exported(JsName::new(default_wire));
        default_app.dts = Some(rsc_test_dts(
            "pub fn App() -> Element",
            Vec::new(),
            "unknown",
        ));

        let cls_ctor = try_encode_class_export("WidgetBox", ClassExportOp::Ctor).unwrap();
        let mut widget_ctor = duplicate(
            &cls_ctor,
            &format!("function {cls_ctor}() {{ return $__ext_jsx('span', {{}}); }}\n"),
            Some(11),
            Some(11),
        );
        widget_ctor
            .refs
            .insert(JsName::new("$__ext_jsx".to_owned()));
        widget_ctor.linkage = Linkage::exported(JsName::new(cls_ctor));
        widget_ctor.dts = Some(rsc_test_dts(
            "pub fn new() -> Self",
            Vec::new(),
            "WidgetBox",
        ));

        vec![
            react_use_state,
            react_jsx,
            ssr_imp,
            shared_state,
            shared_bump,
            compute_tax,
            render_ssr,
            counter_panel,
            toggle,
            default_app,
            widget_ctor,
        ]
    }

    #[test]
    fn rsc_split_all_universal_and_all_client_emit_single_module() {
        use mires_jsast::artifact::VerifiedManifest;
        use mires_jsast::dts::DtsParam;

        let dir = rsc_test_temp_dir("uniform");
        let base_opts = rsc_test_base_opts();

        // 1. All-Universal primary module: NO `.client.mjs`, NO `"use client";`.
        {
            let sub = dir.join("all_universal");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("pure_pkg.mjs");
            let mut tax = duplicate(
                "computeTax",
                "function computeTax(x) { return x * 0.2; }\n",
                Some(10),
                Some(10),
            );
            tax.linkage = Linkage::exported("computeTax".into());
            tax.dts = Some(rsc_test_dts(
                "pub fn compute_tax(x: f64) -> f64",
                vec![DtsParam {
                    name: "x".to_owned(),
                    ty: "number".to_owned(),
                    optional: false,
                }],
                "number",
            ));

            let dcx = Sink::new();
            let js = resolve_with_rsc_split(
                &dcx,
                &base_opts,
                &BTreeMap::new(),
                vec![tax],
                "pure_pkg",
                Some(&out_path),
                true,
            );
            assert_eq!(dcx.errors(), 0);
            fs::write(&out_path, js.as_bytes()).unwrap();
            assert!(
                !js.contains("use client"),
                "pure module must not be client:\n{js}"
            );
            assert!(!sub.join("pure_pkg.client.mjs").exists());
            assert!(!sub.join("shared.mjs").exists());
            VerifiedManifest::read_and_verify(
                &mires_jsast::artifact::manifest_path(&out_path),
                &sub,
            )
            .expect("all-universal manifest verifies");
        }

        // 2. All-Client primary module: NO `.client.mjs` synthesized (zero extra files).
        {
            let sub = dir.join("all_client");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("ui_only.mjs");
            let (react_use_state, react_jsx) = rsc_test_react_imports();
            let mut panel = duplicate(
                "CounterPanel",
                "function CounterPanel() { return $__ext_jsx('div', { v: $__ext_useState(0) }); }\n",
                Some(11),
                Some(11),
            );
            panel.refs.insert(JsName::new("$__ext_useState".to_owned()));
            panel.refs.insert(JsName::new("$__ext_jsx".to_owned()));
            panel.linkage = Linkage::exported("CounterPanel".into());

            let dcx = Sink::new();
            let js = resolve_with_rsc_split(
                &dcx,
                &base_opts,
                &BTreeMap::new(),
                vec![react_use_state, react_jsx, panel],
                "ui_only",
                Some(&out_path),
                true,
            );
            assert_eq!(dcx.errors(), 0);
            fs::write(&out_path, js.as_bytes()).unwrap();
            assert!(!sub.join("ui_only.client.mjs").exists());
            assert!(!sub.join("shared.mjs").exists());
            assert!(
                js.starts_with("\"use client\";\n"),
                "all-client primary module must emit leading use client:\n{js}"
            );
            assert!(js.contains("CounterPanel"));
            VerifiedManifest::read_and_verify(
                &mires_jsast::artifact::manifest_path(&out_path),
                &sub,
            )
            .expect("all-client manifest verifies");
        }

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rsc_split_mixed_barrel_emits_client_boundary_shared_state_unified_dts_and_runs_in_node() {
        use mires_jsast::artifact::{EntryKind, VerifiedManifest};
        use std::process::Command;

        let dir = rsc_test_temp_dir("mixed");
        let base_opts = rsc_test_base_opts();
        let mixed_sources = BTreeMap::from([(
            "src/lib.rs".to_owned(),
            (0..25)
                .map(|i| format!("// line {i}\n"))
                .collect::<String>(),
        )]);

        for (tag, opts) in [
            ("mixed_dev_esm", base_opts.clone().with_dev_modules(true)),
            (
                "mixed_release_min",
                base_opts
                    .with_minify(crate::opts::MinifyMode::All)
                    .with_comments(false),
            ),
        ] {
            let sub = dir.join(tag);
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("mixed_app.mjs");

            let dcx = Sink::new();
            let barrel_js = resolve_with_rsc_split(
                &dcx,
                &opts,
                &mixed_sources,
                rsc_test_mixed_items(),
                "mixed_app",
                Some(&out_path),
                true,
            );
            assert_eq!(dcx.errors(), 0, "{tag}: unexpected linker errors");
            fs::write(&out_path, barrel_js.as_bytes()).unwrap();

            // Primary barrel: NO `"use client"`, NO `export *`, explicit named + default re-exports.
            assert!(
                !barrel_js.starts_with("\"use client\"") && !barrel_js.starts_with("'use client'"),
                "{tag}: primary barrel must not start with use client:\n{barrel_js}"
            );
            assert!(
                !barrel_js.contains("export *"),
                "{tag}: primary barrel must NEVER emit `export *`:\n{barrel_js}"
            );
            if opts.minify().is_enabled() {
                assert!(
                    barrel_js.contains(
                        "export{CounterPanel,Toggle,WidgetBox}from\"./mixed_app.client.mjs\";"
                    ),
                    "{tag}: missing compact named re-exports:\n{barrel_js}"
                );
                assert!(
                    barrel_js.contains("export{default}from\"./mixed_app.client.mjs\";"),
                    "{tag}: missing compact default re-export:\n{barrel_js}"
                );
            } else {
                assert!(
                    barrel_js.contains(
                        "export { CounterPanel, Toggle, WidgetBox } from \"./mixed_app.client.mjs\";"
                    ),
                    "{tag}: missing explicit named re-exports:\n{barrel_js}"
                );
                assert!(
                    barrel_js.contains("export { default } from \"./mixed_app.client.mjs\";"),
                    "{tag}: missing explicit default re-export:\n{barrel_js}"
                );
            }
            assert!(
                barrel_js.contains("renderSsr") && barrel_js.contains("react-dom/server"),
                "{tag}: server export must stay on primary barrel:\n{barrel_js}"
            );

            // Synthesized client chunk starts with `"use client";\n` and has NO `react-dom/server`.
            let client_path = sub.join("mixed_app.client.mjs");
            assert!(client_path.is_file(), "{tag}: missing mixed_app.client.mjs");
            let client_js = fs::read_to_string(&client_path).unwrap();
            assert!(
                client_js.starts_with("\"use client\";\n"),
                "{tag}: client chunk must start with \"use client\";\\n:\n{client_js}"
            );
            assert!(
                !client_js.contains("react-dom/server"),
                "{tag}: client chunk must not import react-dom/server:\n{client_js}"
            );
            assert!(
                client_js.contains("CounterPanel")
                    && client_js.contains("Toggle")
                    && client_js.contains("class WidgetBox"),
                "{tag}: client chunk must own CounterPanel, Toggle, WidgetBox:\n{client_js}"
            );

            // Crate-prefixed shared chunk holds `shared_bump` and `SHARED_STATE` with NO `"use client"` and NO React.
            assert!(
                !sub.join("shared.mjs").exists(),
                "{tag}: auto RSC split without user chunks must not write bare shared.mjs"
            );
            let shared_js = fs::read_to_string(sub.join("mixed_app.shared.mjs")).unwrap();
            assert!(
                !shared_js.contains("use client")
                    && !shared_js.contains("from \"react\"")
                    && !shared_js.contains("from \"react/jsx-runtime\""),
                "{tag}: mixed_app.shared.mjs must be server-safe and free of React imports:\n{shared_js}"
            );

            // Source map on client chunk maps line 0 (`"use client";\n`) to `<mires generated>`
            // and shifts `CounterPanel`'s Rust source mapping to its exact generated line index.
            let client_map: serde_json::Value = serde_json::from_str(
                &fs::read_to_string(sub.join("mixed_app.client.mjs.map")).unwrap(),
            )
            .unwrap();
            assert_eq!(client_map["file"], "mixed_app.client.mjs");
            let sources_arr = client_map["sources"].as_array().unwrap();
            assert_eq!(sources_arr[0], "<mires generated>");
            assert!(sources_arr.iter().any(|s| s == "src/lib.rs"));
            let mappings = client_map["mappings"].as_str().unwrap();
            let map_lines: Vec<&str> = mappings.split(';').collect();
            assert_eq!(map_lines[0], "AAAA");
            let counter_line = client_js
                .lines()
                .position(|line| line.contains("function CounterPanel("))
                .expect("CounterPanel definition line in client_js");
            assert!(counter_line >= 1);
            assert_ne!(map_lines[counter_line], "AAAA");
            assert_eq!(map_lines[counter_line - 1], "AAAA");

            // Unified `.d.mts` on primary declares BOTH server/universal AND client exports.
            assert!(!sub.join("mixed_app.client.d.mts").exists());
            assert!(!sub.join("mixed_app.client.d.ts").exists());
            let dts = fs::read_to_string(sub.join("mixed_app.d.mts")).unwrap();
            for expected in [
                "export declare function computeTax(",
                "export declare function renderSsr(",
                "export declare function CounterPanel(",
                "export declare function Toggle(",
                "export default function App(",
                "export declare class WidgetBox",
            ] {
                assert!(
                    dts.contains(expected),
                    "{tag}: unified .d.mts missing `{expected}`:\n{dts}"
                );
            }

            // Deployment manifest validates and verifies against exact on-disk bytes & SHA-256.
            let verified = VerifiedManifest::read_and_verify(
                &mires_jsast::artifact::manifest_path(&out_path),
                &sub,
            )
            .unwrap_or_else(|err| panic!("{tag}: manifest verification failed: {err}"));
            let doc = verified.manifest();
            assert_eq!(doc.entries["mixed_app.client"].kind, EntryKind::Shared);
            assert_eq!(
                doc.entries["mixed_app.client"].program,
                "mixed_app.client.mjs"
            );
            assert_eq!(
                doc.artifacts["mixed_app.mjs"]
                    .imports
                    .get("./mixed_app.client.mjs"),
                Some(&Some("mixed_app.client.mjs".to_owned()))
            );
            for exp in [
                "computeTax",
                "renderSsr",
                "CounterPanel",
                "Toggle",
                "WidgetBox",
                "default",
            ] {
                assert!(
                    doc.artifacts["mixed_app.mjs"].exports.contains(exp),
                    "{tag}: manifest primary exports missing `{exp}`"
                );
            }

            // Execute in Node.js with stub `node_modules/{react,react-dom}` to verify ESM syntax,
            // explicit re-exports, class synthesis, and single shared mutable static state.
            let nm_react = sub.join("node_modules").join("react");
            let nm_react_dom = sub.join("node_modules").join("react-dom");
            fs::create_dir_all(&nm_react).unwrap();
            fs::create_dir_all(&nm_react_dom).unwrap();
            fs::write(
                nm_react.join("package.json"),
                r#"{"name":"react","type":"module","exports":{".":"./index.mjs","./jsx-runtime":"./jsx-runtime.mjs"}}"#,
            )
            .unwrap();
            fs::write(
                nm_react.join("index.mjs"),
                "export function useState(v) { return v; }\n",
            )
            .unwrap();
            fs::write(
                nm_react.join("jsx-runtime.mjs"),
                "export function jsx(tag, props) { return { tag, props }; }\n",
            )
            .unwrap();
            fs::write(
                nm_react_dom.join("package.json"),
                r#"{"name":"react-dom","type":"module","exports":{"./server":"./server.mjs"}}"#,
            )
            .unwrap();
            fs::write(
                nm_react_dom.join("server.mjs"),
                "export function renderToString(el) { return `<${el.tag}/>`; }\n",
            )
            .unwrap();

            let runner = sub.join("verify_exec.mjs");
            fs::write(
                &runner,
                "import assert from 'node:assert/strict';\n\
                 import App, { computeTax, renderSsr, CounterPanel, Toggle, WidgetBox } from './mixed_app.mjs';\n\
                 assert.equal(computeTax(5), 105);\n\
                 assert.deepEqual(CounterPanel(2), { tag: 'div', props: { count: 3 } });\n\
                 assert.equal(computeTax(7), 407);\n\
                 assert.equal(renderSsr(), '<p/>');\n\
                 assert.deepEqual(Toggle(), { tag: 'button', props: {} });\n\
                 assert.deepEqual(App(), { tag: 'main', props: {} });\n\
                 const wb = new WidgetBox();\n\
                 assert.deepEqual(wb._ptr, { tag: 'span', props: {} });\n",
            )
            .unwrap();
            let node_out = Command::new("node")
                .arg(&runner)
                .output()
                .expect("spawn node");
            assert!(
                node_out.status.success(),
                "{tag}: node execution failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&node_out.stdout),
                String::from_utf8_lossy(&node_out.stderr)
            );
        }

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rsc_split_mixed_with_manual_client_chunk_keeps_shared_chunk_react_free() {
        use mires_jsast::artifact::VerifiedManifest;

        let dir = rsc_test_temp_dir("manual_client");
        let base_opts = rsc_test_base_opts();
        let out_path = dir.join("multi.mjs");
        let (react_use_state, react_jsx) = rsc_test_react_imports();

        let mut shared_pure = duplicate(
            "shared_pure",
            "function shared_pure(x) { return x + 1; }\n",
            Some(20),
            Some(20),
        );
        shared_pure.linkage = Linkage::internal();

        let mut shared_hook = duplicate(
            "shared_hook",
            "function shared_hook(x) { return $__ext_useState(shared_pure(x)); }\n",
            Some(21),
            Some(21),
        );
        shared_hook
            .refs
            .insert(JsName::new("$__ext_useState".to_owned()));
        shared_hook
            .refs
            .insert(JsName::new("shared_pure".to_owned()));
        shared_hook.linkage = Linkage::internal();

        let mut pure_api = duplicate(
            "pureApi",
            "function pureApi(x) { return shared_pure(x); }\n",
            Some(22),
            Some(22),
        );
        pure_api.refs.insert(JsName::new("shared_pure".to_owned()));
        pure_api.linkage = Linkage::exported("pureApi".into());

        let mut primary_comp = duplicate(
            "PrimaryComp",
            "function PrimaryComp() { return $__ext_jsx('div', { v: shared_hook(1) }); }\n",
            Some(23),
            Some(23),
        );
        primary_comp
            .refs
            .insert(JsName::new("$__ext_jsx".to_owned()));
        primary_comp
            .refs
            .insert(JsName::new("shared_hook".to_owned()));
        primary_comp.linkage = Linkage::exported("PrimaryComp".into());

        let mut modal_comp = duplicate(
            "ModalComp",
            "function ModalComp() { return $__ext_jsx('dialog', { v: shared_hook(2) }); }\n",
            Some(24),
            Some(24),
        );
        modal_comp.refs.insert(JsName::new("$__ext_jsx".to_owned()));
        modal_comp
            .refs
            .insert(JsName::new("shared_hook".to_owned()));
        modal_comp.linkage = Linkage::exported("ModalComp".into()).with_chunk("modal".to_owned());

        let dcx = Sink::new();
        let js = resolve_with_rsc_split(
            &dcx,
            &base_opts,
            &BTreeMap::new(),
            vec![
                react_use_state,
                react_jsx,
                shared_pure,
                shared_hook,
                pure_api,
                primary_comp,
                modal_comp,
            ],
            "multi",
            Some(&out_path),
            true,
        );
        assert_eq!(dcx.errors(), 0);
        fs::write(&out_path, js.as_bytes()).unwrap();
        let shared_js = fs::read_to_string(dir.join("multi.shared.mjs")).unwrap();
        assert!(
            !dir.join("shared.mjs").exists(),
            "RSC manual chunk build must namespace default shared chunk as multi.shared.mjs"
        );
        assert!(
            !shared_js.contains("from \"react\"") && !shared_js.contains("shared_hook"),
            "client-only shared_hook must live in multi.client.mjs, never taint multi.shared.mjs:\n{shared_js}"
        );
        let modal_js = fs::read_to_string(dir.join("modal.mjs")).unwrap();
        assert!(
            modal_js.contains("./multi.client.mjs"),
            "manual client chunk should import client-only shared_hook from multi.client.mjs:\n{modal_js}"
        );
        VerifiedManifest::read_and_verify(&mires_jsast::artifact::manifest_path(&out_path), &dir)
            .expect("mixed + manual client manifest verifies");

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rsc_split_classifies_release_direct_react_element_symbols_without_react_imports() {
        use mires_jsast::artifact::VerifiedManifest;

        let dir = rsc_test_temp_dir("release_direct_element");
        let base_opts = rsc_test_base_opts();
        let out_path = dir.join("rel_app.mjs");

        // Release `direct_element` helper: ZERO `react*` imports, only `Symbol.for("react.transitional.element")`.
        let mut react_el_sym = duplicate(
            "react_el_sym",
            "const react_el_sym = Symbol.for(\"react.transitional.element\");\n",
            Some(30),
            Some(30),
        );
        react_el_sym.kind = ItemKind::Static;
        react_el_sym.linkage = Linkage::internal();

        let mut render_btn = duplicate(
            "RenderBtn",
            "function RenderBtn(label) { return { $$typeof: react_el_sym, type: 'button', key: null, ref: null, props: { children: label } }; }\n",
            Some(31),
            Some(31),
        );
        render_btn
            .refs
            .insert(JsName::new("react_el_sym".to_owned()));
        render_btn.linkage = Linkage::exported("RenderBtn".into());

        let mut format_greeting = duplicate(
            "formatServerGreeting",
            "function formatServerGreeting(name) { return `Hello ${name}`; }\n",
            Some(32),
            Some(32),
        );
        format_greeting.linkage = Linkage::exported("formatServerGreeting".into());

        let mut ssr_imp = duplicate(
            "$__ext_renderToString",
            "import { renderToString as $__ext_renderToString } from \"react-dom/server\";\n",
            Some(33),
            Some(33),
        );
        ssr_imp.kind = ItemKind::Import;
        ssr_imp.linkage = Linkage::internal();
        ssr_imp.debug_path = "react-dom/server".to_owned();

        let mut render_ssr = duplicate(
            "renderSsr",
            "function renderSsr() { return $__ext_renderToString({ $$typeof: react_el_sym, type: 'p', key: null, ref: null, props: {} }); }\n",
            Some(34),
            Some(34),
        );
        render_ssr
            .refs
            .insert(JsName::new("$__ext_renderToString".to_owned()));
        render_ssr
            .refs
            .insert(JsName::new("react_el_sym".to_owned()));
        render_ssr.linkage = Linkage::exported("renderSsr".into());

        let dcx = Sink::new();
        let barrel_js = resolve_with_rsc_split(
            &dcx,
            &base_opts,
            &BTreeMap::new(),
            vec![
                react_el_sym,
                render_btn,
                format_greeting,
                ssr_imp,
                render_ssr,
            ],
            "rel_app",
            Some(&out_path),
            true,
        );
        assert_eq!(dcx.errors(), 0);
        fs::write(&out_path, barrel_js.as_bytes()).unwrap();

        let client_path = dir.join("rel_app.client.mjs");
        assert!(
            client_path.is_file(),
            "release direct-element component must synthesize rel_app.client.mjs"
        );
        let client_js = fs::read_to_string(&client_path).unwrap();
        assert!(
            client_js.starts_with("\"use client\";\n") && client_js.contains("function RenderBtn("),
            "RenderBtn must live in rel_app.client.mjs:\n{client_js}"
        );
        assert!(
            !client_js.contains("react-dom/server") && !client_js.contains("formatServerGreeting"),
            "server and universal exports must stay out of rel_app.client.mjs:\n{client_js}"
        );
        assert!(
            barrel_js.contains("export { RenderBtn } from \"./rel_app.client.mjs\";")
                && barrel_js.contains("function formatServerGreeting(")
                && barrel_js.contains("function renderSsr("),
            "barrel must keep pure universal + react-dom/server exports and re-export RenderBtn:\n{barrel_js}"
        );
        VerifiedManifest::read_and_verify(&mires_jsast::artifact::manifest_path(&out_path), &dir)
            .expect("release direct-element RSC manifest verifies");

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rsc_split_two_manual_client_chunks_sharing_react_helper_keep_shared_chunk_react_free() {
        use mires_jsast::artifact::VerifiedManifest;

        let dir = rsc_test_temp_dir("two_manual_client_chunks");
        let base_opts = rsc_test_base_opts();

        // Case A: Mixed primary (`pureApi` + `PrimaryComp` which does NOT call `shared_dialog_hook`)
        // plus two manual client chunks (`modal` + `drawer`) sharing `shared_dialog_hook`.
        {
            let sub = dir.join("with_primary_client");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("app.mjs");
            let (react_use_state, react_jsx) = rsc_test_react_imports();

            let mut shared_pure = duplicate(
                "shared_pure",
                "function shared_pure(x) { return x + 1; }\n",
                Some(40),
                Some(40),
            );
            shared_pure.linkage = Linkage::internal();

            let mut shared_dialog_hook = duplicate(
                "shared_dialog_hook",
                "function shared_dialog_hook(x) { return $__ext_useState(shared_pure(x)); }\n",
                Some(41),
                Some(41),
            );
            shared_dialog_hook
                .refs
                .insert(JsName::new("$__ext_useState".to_owned()));
            shared_dialog_hook
                .refs
                .insert(JsName::new("shared_pure".to_owned()));
            shared_dialog_hook.linkage = Linkage::internal();

            let mut pure_api = duplicate(
                "pureApi",
                "function pureApi(x) { return shared_pure(x); }\n",
                Some(42),
                Some(42),
            );
            pure_api.refs.insert(JsName::new("shared_pure".to_owned()));
            pure_api.linkage = Linkage::exported("pureApi".into());

            let mut primary_comp = duplicate(
                "PrimaryComp",
                "function PrimaryComp() { return $__ext_jsx('span', {}); }\n",
                Some(43),
                Some(43),
            );
            primary_comp
                .refs
                .insert(JsName::new("$__ext_jsx".to_owned()));
            primary_comp.linkage = Linkage::exported("PrimaryComp".into());

            let mut modal_comp = duplicate(
                "ModalComp",
                "function ModalComp() { return $__ext_jsx('dialog', { v: shared_dialog_hook(1) }); }\n",
                Some(44),
                Some(44),
            );
            modal_comp.refs.insert(JsName::new("$__ext_jsx".to_owned()));
            modal_comp
                .refs
                .insert(JsName::new("shared_dialog_hook".to_owned()));
            modal_comp.linkage =
                Linkage::exported("ModalComp".into()).with_chunk("modal".to_owned());

            let mut drawer_comp = duplicate(
                "DrawerComp",
                "function DrawerComp() { return $__ext_jsx('aside', { v: shared_dialog_hook(2) }); }\n",
                Some(45),
                Some(45),
            );
            drawer_comp
                .refs
                .insert(JsName::new("$__ext_jsx".to_owned()));
            drawer_comp
                .refs
                .insert(JsName::new("shared_dialog_hook".to_owned()));
            drawer_comp.linkage =
                Linkage::exported("DrawerComp".into()).with_chunk("drawer".to_owned());

            let dcx = Sink::new();
            let js = resolve_with_rsc_split(
                &dcx,
                &base_opts,
                &BTreeMap::new(),
                vec![
                    react_use_state,
                    react_jsx,
                    shared_pure,
                    shared_dialog_hook,
                    pure_api,
                    primary_comp,
                    modal_comp,
                    drawer_comp,
                ],
                "app",
                Some(&out_path),
                true,
            );
            assert_eq!(dcx.errors(), 0);
            fs::write(&out_path, js.as_bytes()).unwrap();

            let shared_js = fs::read_to_string(sub.join("app.shared.mjs")).unwrap();
            assert!(!sub.join("shared.mjs").exists());
            assert!(
                !shared_js.contains("\"react\"") && !shared_js.contains("shared_dialog_hook"),
                "app.shared.mjs must stay React-free when modal+drawer share a hook:\n{shared_js}"
            );
            let client_js = fs::read_to_string(sub.join("app.client.mjs")).unwrap();
            assert!(
                client_js.contains("function shared_dialog_hook("),
                "shared_dialog_hook should move into app.client.mjs:\n{client_js}"
            );
            let modal_js = fs::read_to_string(sub.join("modal.mjs")).unwrap();
            let drawer_js = fs::read_to_string(sub.join("drawer.mjs")).unwrap();
            assert!(
                modal_js.contains("./app.client.mjs") && drawer_js.contains("./app.client.mjs"),
                "manual client chunks should import shared_dialog_hook from app.client.mjs"
            );
            VerifiedManifest::read_and_verify(
                &mires_jsast::artifact::manifest_path(&out_path),
                &sub,
            )
            .expect("manifest verifies");
        }

        // Case B: Pure-Universal primary (`pureApi` ONLY, no synthesized `.client.mjs`)
        // plus two manual client chunks (`modal` + `drawer`) sharing `shared_dialog_hook`.
        {
            let sub = dir.join("universal_primary_only");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("app.mjs");
            let (react_use_state, react_jsx) = rsc_test_react_imports();

            let mut shared_pure = duplicate(
                "shared_pure",
                "function shared_pure(x) { return x + 1; }\n",
                Some(46),
                Some(46),
            );
            shared_pure.linkage = Linkage::internal();

            let mut shared_dialog_hook = duplicate(
                "shared_dialog_hook",
                "function shared_dialog_hook(x) { return $__ext_useState(shared_pure(x)); }\n",
                Some(47),
                Some(47),
            );
            shared_dialog_hook
                .refs
                .insert(JsName::new("$__ext_useState".to_owned()));
            shared_dialog_hook
                .refs
                .insert(JsName::new("shared_pure".to_owned()));
            shared_dialog_hook.linkage = Linkage::internal();

            let mut pure_api = duplicate(
                "pureApi",
                "function pureApi(x) { return shared_pure(x); }\n",
                Some(48),
                Some(48),
            );
            pure_api.refs.insert(JsName::new("shared_pure".to_owned()));
            pure_api.linkage = Linkage::exported("pureApi".into());

            let mut modal_comp = duplicate(
                "ModalComp",
                "function ModalComp() { return $__ext_jsx('dialog', { v: shared_dialog_hook(1) }); }\n",
                Some(49),
                Some(49),
            );
            modal_comp.refs.insert(JsName::new("$__ext_jsx".to_owned()));
            modal_comp
                .refs
                .insert(JsName::new("shared_dialog_hook".to_owned()));
            modal_comp.linkage =
                Linkage::exported("ModalComp".into()).with_chunk("modal".to_owned());

            let mut drawer_comp = duplicate(
                "DrawerComp",
                "function DrawerComp() { return $__ext_jsx('aside', { v: shared_dialog_hook(2) }); }\n",
                Some(50),
                Some(50),
            );
            drawer_comp
                .refs
                .insert(JsName::new("$__ext_jsx".to_owned()));
            drawer_comp
                .refs
                .insert(JsName::new("shared_dialog_hook".to_owned()));
            drawer_comp.linkage =
                Linkage::exported("DrawerComp".into()).with_chunk("drawer".to_owned());

            let dcx = Sink::new();
            let primary_js = resolve_with_rsc_split(
                &dcx,
                &base_opts,
                &BTreeMap::new(),
                vec![
                    react_use_state,
                    react_jsx,
                    shared_pure,
                    shared_dialog_hook,
                    pure_api,
                    modal_comp,
                    drawer_comp,
                ],
                "app",
                Some(&out_path),
                true,
            );
            assert_eq!(dcx.errors(), 0);
            fs::write(&out_path, primary_js.as_bytes()).unwrap();

            let shared_js = fs::read_to_string(sub.join("app.shared.mjs")).unwrap();
            assert!(!sub.join("shared.mjs").exists());
            assert!(
                !shared_js.contains("\"react\"") && !shared_js.contains("shared_dialog_hook"),
                "app.shared.mjs must have zero react imports:\n{shared_js}"
            );
            assert!(
                !primary_js.contains("\"react\"") && !primary_js.contains("shared.react"),
                "pureApi primary module must not import react or shared.react:\n{primary_js}"
            );
            let shared_react_js = fs::read_to_string(sub.join("app.shared.react.mjs")).unwrap();
            assert!(
                shared_react_js.contains("function shared_dialog_hook(")
                    && !shared_react_js.contains("use client"),
                "app.shared.react.mjs should hold shared_dialog_hook without use client:\n{shared_react_js}"
            );
            VerifiedManifest::read_and_verify(
                &mires_jsast::artifact::manifest_path(&out_path),
                &sub,
            )
            .expect("manifest verifies");
        }

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rsc_split_server_and_client_sharing_counter_with_universal_isolates_shared_and_avoids_client_proxy(
    ) {
        use mires_jsast::artifact::VerifiedManifest;
        use std::process::Command;

        let dir = rsc_test_temp_dir("server_client_universal_shared_react");
        let base_opts = rsc_test_base_opts();

        let write_react_stubs = |sub: &Path| {
            let nm_react = sub.join("node_modules").join("react");
            let nm_react_dom = sub.join("node_modules").join("react-dom");
            fs::create_dir_all(&nm_react).unwrap();
            fs::create_dir_all(&nm_react_dom).unwrap();
            fs::write(
                nm_react.join("package.json"),
                r#"{"name":"react","type":"module","exports":{".":"./index.mjs","./jsx-runtime":"./jsx-runtime.mjs"}}"#,
            )
            .unwrap();
            fs::write(
                nm_react.join("index.mjs"),
                "export function useState(v) { return v; }\n",
            )
            .unwrap();
            fs::write(
                nm_react.join("jsx-runtime.mjs"),
                "export function jsx(tag, props) { return { tag, props }; }\n",
            )
            .unwrap();
            fs::write(
                nm_react_dom.join("package.json"),
                r#"{"name":"react-dom","type":"module","exports":{"./server":"./server.mjs"}}"#,
            )
            .unwrap();
            fs::write(
                nm_react_dom.join("server.mjs"),
                "export function renderToString(el) { return `<${el.tag}:${el.props.count}/>`; }\n",
            )
            .unwrap();
        };

        let make_items = |ssr_chunk: Option<&str>| {
            let (react_use_state, react_jsx) = rsc_test_react_imports();
            let mut ssr_imp = duplicate(
                "$__ext_renderToString",
                "import { renderToString as $__ext_renderToString } from \"react-dom/server\";\n",
                Some(60),
                Some(60),
            );
            ssr_imp.kind = ItemKind::Import;
            ssr_imp.linkage = Linkage::internal();
            ssr_imp.debug_path = "react-dom/server".to_owned();

            let mut shared_pure = duplicate(
                "shared_pure",
                "function shared_pure(x) { return x * 10; }\n",
                Some(61),
                Some(61),
            );
            shared_pure.linkage = Linkage::internal();

            let mut compute_tax = duplicate(
                "computeTax",
                "function computeTax(x) { return shared_pure(x) + 1; }\n",
                Some(62),
                Some(62),
            );
            compute_tax
                .refs
                .insert(JsName::new("shared_pure".to_owned()));
            compute_tax.linkage = Linkage::exported("computeTax".into());

            let mut counter = duplicate(
                "Counter",
                "function Counter(step) { const n = $__ext_useState(shared_pure(step)); return $__ext_jsx('div', { count: n }); }\n",
                Some(63),
                Some(63),
            );
            counter
                .refs
                .insert(JsName::new("$__ext_useState".to_owned()));
            counter.refs.insert(JsName::new("$__ext_jsx".to_owned()));
            counter.refs.insert(JsName::new("shared_pure".to_owned()));
            counter.linkage = Linkage::exported("Counter".into());

            let mut render_ssr = duplicate(
                "renderSsr",
                "function renderSsr(step) { return $__ext_renderToString(Counter(step)); }\n",
                Some(64),
                Some(64),
            );
            render_ssr
                .refs
                .insert(JsName::new("$__ext_renderToString".to_owned()));
            render_ssr.refs.insert(JsName::new("Counter".to_owned()));
            let mut ssr_linkage = Linkage::exported("renderSsr".into());
            if let Some(chunk) = ssr_chunk {
                ssr_linkage = ssr_linkage.with_chunk(chunk.to_owned());
            }
            render_ssr.linkage = ssr_linkage;

            vec![
                react_use_state,
                react_jsx,
                ssr_imp,
                shared_pure,
                compute_tax,
                counter,
                render_ssr,
            ]
        };

        // Case 1: `computeTax` (Universal) + `Counter` (Client) on primary, `renderSsr` in `chunk = "ssr"`.
        {
            let sub = dir.join("ssr_chunk");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("pkg.mjs");

            let dcx = Sink::new();
            let barrel_js = resolve_with_rsc_split(
                &dcx,
                &base_opts,
                &BTreeMap::new(),
                make_items(Some("ssr")),
                "pkg",
                Some(&out_path),
                true,
            );
            assert_eq!(dcx.errors(), 0);
            fs::write(&out_path, barrel_js.as_bytes()).unwrap();

            let shared_js = fs::read_to_string(sub.join("pkg.shared.mjs")).unwrap();
            let shared_react_js = fs::read_to_string(sub.join("pkg.shared.react.mjs")).unwrap();
            let client_js = fs::read_to_string(sub.join("pkg.client.mjs")).unwrap();
            let ssr_js = fs::read_to_string(sub.join("ssr.mjs")).unwrap();

            assert!(!sub.join("shared.mjs").exists());
            assert!(
                !shared_js.contains("\"react\"") && !shared_js.contains("useState"),
                "pkg.shared.mjs must have zero react imports:\n{shared_js}"
            );
            assert!(
                !barrel_js.contains("\"react\"")
                    && !barrel_js.contains("shared.react")
                    && barrel_js.contains("export { Counter } from \"./pkg.client.mjs\";"),
                "computeTax barrel must not import react or shared.react:\n{barrel_js}"
            );
            assert!(
                !shared_react_js.contains("use client")
                    && shared_react_js.contains("function Counter("),
                "pkg.shared.react.mjs must own Counter without use client:\n{shared_react_js}"
            );
            assert!(
                client_js.starts_with("\"use client\";\n")
                    && client_js.contains("./pkg.shared.react.mjs")
                    && client_js.contains("export { Counter };"),
                "pkg.client.mjs must wrap Counter with use client via live re-export:\n{client_js}"
            );
            assert!(
                ssr_js.contains("./pkg.shared.react.mjs") && !ssr_js.contains("./pkg.client.mjs"),
                "ssr.mjs must import Counter from pkg.shared.react.mjs, never through pkg.client.mjs:\n{ssr_js}"
            );
            VerifiedManifest::read_and_verify(
                &mires_jsast::artifact::manifest_path(&out_path),
                &sub,
            )
            .expect("ssr_chunk manifest verifies");

            write_react_stubs(&sub);
            let runner = sub.join("verify.mjs");
            fs::write(
                &runner,
                "import assert from 'node:assert/strict';\n\
                 import { computeTax, Counter } from './pkg.mjs';\n\
                 import { renderSsr } from './ssr.mjs';\n\
                 assert.equal(computeTax(3), 31);\n\
                 assert.deepEqual(Counter(4), { tag: 'div', props: { count: 40 } });\n\
                 assert.equal(renderSsr(5), '<div:50/>');\n",
            )
            .unwrap();
            let out = Command::new("node").arg(&runner).output().unwrap();
            assert!(
                out.status.success(),
                "node failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }

        // Case 2: All three (`computeTax`, `Counter`, `renderSsr`) as primary exports on one barrel.
        {
            let sub = dir.join("all_primary");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("pkg.mjs");

            let dcx = Sink::new();
            let barrel_js = resolve_with_rsc_split(
                &dcx,
                &base_opts,
                &BTreeMap::new(),
                make_items(None),
                "pkg",
                Some(&out_path),
                true,
            );
            assert_eq!(dcx.errors(), 0);
            fs::write(&out_path, barrel_js.as_bytes()).unwrap();

            assert!(
                !sub.join("shared.mjs").exists() && !sub.join("shared.react.mjs").exists(),
                "auto RSC split without user chunks must use crate-prefixed shared chunks"
            );
            let shared_js = fs::read_to_string(sub.join("pkg.shared.mjs")).unwrap();
            let shared_react_js = fs::read_to_string(sub.join("pkg.shared.react.mjs")).unwrap();
            let client_js = fs::read_to_string(sub.join("pkg.client.mjs")).unwrap();

            assert!(
                !shared_js.contains("\"react\"") && !shared_js.contains("useState"),
                "pkg.shared.mjs must remain 100% React-free:\n{shared_js}"
            );
            assert!(
                !shared_react_js.contains("use client")
                    && shared_react_js.contains("function Counter("),
                "pkg.shared.react.mjs must own Counter without use client:\n{shared_react_js}"
            );
            assert!(
                client_js.starts_with("\"use client\";\n")
                    && client_js.contains("./pkg.shared.react.mjs")
                    && client_js.contains("export { Counter };"),
                "pkg.client.mjs must re-export Counter with use client:\n{client_js}"
            );
            assert!(
                barrel_js.contains("import { Counter } from \"./pkg.shared.react.mjs\";")
                    && !barrel_js.contains("import { Counter } from \"./pkg.client.mjs\";")
                    && barrel_js.contains("export { Counter } from \"./pkg.client.mjs\";")
                    && !barrel_js.contains("export { Counter,")
                    && !barrel_js.contains(", Counter }"),
                "primary barrel must call Counter from pkg.shared.react.mjs (never through use client) and only re-export Counter from pkg.client.mjs:\n{barrel_js}"
            );
            VerifiedManifest::read_and_verify(
                &mires_jsast::artifact::manifest_path(&out_path),
                &sub,
            )
            .expect("all_primary manifest verifies");

            write_react_stubs(&sub);
            let runner = sub.join("verify.mjs");
            fs::write(
                &runner,
                "import assert from 'node:assert/strict';\n\
                 import { computeTax, Counter, renderSsr } from './pkg.mjs';\n\
                 assert.equal(computeTax(3), 31);\n\
                 assert.deepEqual(Counter(4), { tag: 'div', props: { count: 40 } });\n\
                 assert.equal(renderSsr(5), '<div:50/>');\n",
            )
            .unwrap();
            let out = Command::new("node").arg(&runner).output().unwrap();
            assert!(
                out.status.success(),
                "node failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rsc_split_all_client_direct_react_element_emits_use_client_and_shifted_source_map() {
        use mires_jsast::artifact::VerifiedManifest;

        let dir = rsc_test_temp_dir("all_client_direct_element");
        let base_opts = rsc_test_base_opts();
        let sources = BTreeMap::from([(
            "src/lib.rs".to_owned(),
            (0..25)
                .map(|i| format!("// line {i}\n"))
                .collect::<String>(),
        )]);

        let make_direct_btn = || {
            let mut btn = duplicate(
                "NoMemoBtn",
                "function NoMemoBtn(label) {\n  return { $$typeof: Symbol[\"for\"](\"react.transitional.element\"), type: 'button', key: null, ref: null, props: { onClick: () => {}, children: label } };\n}\n",
                Some(70),
                Some(70),
            );
            btn.map = crate::item::ItemMap {
                sources: vec!["src/lib.rs".to_owned()],
                names: Vec::new(),
                segments: vec![crate::item::MapSegment {
                    line: 0,
                    col: 0,
                    source: 0,
                    src_line: 10,
                    src_col: 0,
                    name: None,
                }],
            };
            btn.linkage = Linkage::exported("NoMemoBtn".into());
            btn.dts = Some(rsc_test_dts(
                "pub fn NoMemoBtn(label: String) -> Element",
                vec![mires_jsast::dts::DtsParam {
                    name: "label".to_owned(),
                    ty: "string".to_owned(),
                    optional: false,
                }],
                "unknown",
            ));
            btn
        };

        // 1. Release / single-unit all-client crate with ZERO `"react"` imports emits
        //    `"use client";\n`, shifted source map, `.d.mts`, and NO `.client.mjs`.
        {
            let sub = dir.join("release_single");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("btn_only.mjs");
            let opts = base_opts
                .clone()
                .with_minify(crate::opts::MinifyMode::All)
                .with_comments(false);

            let dcx = Sink::new();
            let js = resolve_with_rsc_split(
                &dcx,
                &opts,
                &sources,
                vec![make_direct_btn()],
                "btn_only",
                Some(&out_path),
                true,
            );
            assert_eq!(dcx.errors(), 0);
            fs::write(&out_path, js.as_bytes()).unwrap();

            assert!(
                js.starts_with("\"use client\";\n"),
                "all-client direct-element primary must emit use client:\n{js}"
            );
            assert!(!js.contains("from \"react\""));
            assert!(!sub.join("btn_only.client.mjs").exists());
            assert!(sub.join("btn_only.d.mts").is_file());

            let map: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(sub.join("btn_only.mjs.map")).unwrap())
                    .unwrap();
            assert_eq!(map["file"], "btn_only.mjs");
            let map_lines: Vec<&str> = map["mappings"].as_str().unwrap().split(';').collect();
            assert_eq!(map_lines[0], "AAAA");
            let btn_line = js
                .lines()
                .position(|line| line.contains("function NoMemoBtn("))
                .expect("NoMemoBtn definition line");
            assert!(btn_line >= 1);
            assert_ne!(map_lines[btn_line], "AAAA");
            assert_eq!(map_lines[btn_line - 1], "AAAA");

            VerifiedManifest::read_and_verify(
                &mires_jsast::artifact::manifest_path(&out_path),
                &sub,
            )
            .expect("all-client direct-element manifest verifies");
        }

        // 2. Same crate under `--dev-esm` + `--rsc-split` also emits `"use client";\n`.
        {
            let sub = dir.join("dev_esm_single");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("btn_dev.mjs");
            let opts = base_opts.clone().with_dev_modules(true);

            let dcx = Sink::new();
            let js = resolve_with_rsc_split(
                &dcx,
                &opts,
                &sources,
                vec![make_direct_btn()],
                "btn_dev",
                Some(&out_path),
                true,
            );
            assert_eq!(dcx.errors(), 0);
            assert!(
                js.starts_with("\"use client\";\n"),
                "dev-esm all-client direct-element entry must emit use client:\n{js}"
            );
        }

        // 3. Same crate with `rsc_split = false` emits NO `"use client";`.
        {
            let sub = dir.join("rsc_off");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("btn_plain.mjs");
            let dcx = Sink::new();
            let js = resolve_with_rsc_split(
                &dcx,
                &base_opts,
                &sources,
                vec![make_direct_btn()],
                "btn_plain",
                Some(&out_path),
                false,
            );
            assert_eq!(dcx.errors(), 0);
            assert!(!js.contains("use client"));
        }

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rsc_split_manual_entry_chunks_tag_direct_react_client_but_never_server_or_universal() {
        use mires_jsast::artifact::VerifiedManifest;

        let dir = rsc_test_temp_dir("manual_entry_direct_element");
        let base_opts = rsc_test_base_opts();
        let out_path = dir.join("site.mjs");
        let sources = BTreeMap::from([(
            "src/lib.rs".to_owned(),
            (0..25)
                .map(|i| format!("// line {i}\n"))
                .collect::<String>(),
        )]);

        let mut pure_api = duplicate(
            "computeTax",
            "function computeTax(x) { return x * 0.2; }\n",
            Some(80),
            Some(80),
        );
        pure_api.linkage = Linkage::exported("computeTax".into());

        let mut modal = duplicate(
            "ModalDialog",
            "function ModalDialog(title) {\n  return { $$typeof: Symbol[\"for\"](\"react.transitional.element\"), type: 'dialog', key: null, ref: null, props: { title } };\n}\n",
            Some(81),
            Some(81),
        );
        modal.map = crate::item::ItemMap {
            sources: vec!["src/lib.rs".to_owned()],
            names: Vec::new(),
            segments: vec![crate::item::MapSegment {
                line: 0,
                col: 0,
                source: 0,
                src_line: 14,
                src_col: 0,
                name: None,
            }],
        };
        modal.linkage = Linkage::exported("ModalDialog".into()).with_chunk("modal".to_owned());
        modal.dts = Some(rsc_test_dts(
            "pub fn ModalDialog(title: String) -> Element",
            vec![],
            "unknown",
        ));

        let mut ssr_imp = duplicate(
            "$__ext_renderToString",
            "import { renderToString as $__ext_renderToString } from \"react-dom/server\";\n",
            Some(82),
            Some(82),
        );
        ssr_imp.kind = ItemKind::Import;
        ssr_imp.linkage = Linkage::internal();
        ssr_imp.debug_path = "react-dom/server".to_owned();

        let mut render_ssr = duplicate(
            "renderSsr",
            "function renderSsr() { return $__ext_renderToString({ $$typeof: Symbol[\"for\"](\"react.transitional.element\"), type: 'p', key: null, ref: null, props: {} }); }\n",
            Some(83),
            Some(83),
        );
        render_ssr
            .refs
            .insert(JsName::new("$__ext_renderToString".to_owned()));
        render_ssr.linkage = Linkage::exported("renderSsr".into()).with_chunk("ssr".to_owned());

        let mut util_fn = duplicate(
            "formatMoney",
            "function formatMoney(n) { return `$${n}`; }\n",
            Some(84),
            Some(84),
        );
        util_fn.linkage = Linkage::exported("formatMoney".into()).with_chunk("util".to_owned());

        let dcx = Sink::new();
        let primary_js = resolve_with_rsc_split(
            &dcx,
            &base_opts,
            &sources,
            vec![pure_api, modal, ssr_imp, render_ssr, util_fn],
            "site",
            Some(&out_path),
            true,
        );
        assert_eq!(dcx.errors(), 0);
        fs::write(&out_path, primary_js.as_bytes()).unwrap();

        // All-universal primary stays free of `"use client";`.
        assert!(
            !primary_js.contains("use client"),
            "all-universal primary must not emit use client:\n{primary_js}"
        );

        // Manual client chunk with direct `"react.transitional.element"` (zero `"react"` imports)
        // emits `"use client";\n`, shifted source map, and its own `.d.mts`.
        let modal_js = fs::read_to_string(dir.join("modal.mjs")).unwrap();
        assert!(
            modal_js.starts_with("\"use client\";\n"),
            "manual client entry chunk must emit use client:\n{modal_js}"
        );
        assert!(!modal_js.contains("from \"react\""));
        assert!(dir.join("modal.d.mts").is_file());
        let modal_map: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(dir.join("modal.mjs.map")).unwrap()).unwrap();
        let modal_map_lines: Vec<&str> =
            modal_map["mappings"].as_str().unwrap().split(';').collect();
        assert_eq!(modal_map_lines[0], "AAAA");
        let modal_line = modal_js
            .lines()
            .position(|line| line.contains("function ModalDialog("))
            .expect("ModalDialog definition line");
        assert!(modal_line >= 1);
        assert_ne!(modal_map_lines[modal_line], "AAAA");
        assert_eq!(modal_map_lines[modal_line - 1], "AAAA");

        // Server (`react-dom/server`) and universal manual chunks MUST NOT emit `"use client";`.
        let ssr_js = fs::read_to_string(dir.join("ssr.mjs")).unwrap();
        assert!(
            !ssr_js.contains("use client"),
            "server chunk must not emit use client:\n{ssr_js}"
        );
        let util_js = fs::read_to_string(dir.join("util.mjs")).unwrap();
        assert!(
            !util_js.contains("use client"),
            "universal chunk must not emit use client:\n{util_js}"
        );

        VerifiedManifest::read_and_verify(&mires_jsast::artifact::manifest_path(&out_path), &dir)
            .expect("manual entry RSC manifest verifies");

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rsc_split_two_workspace_crates_in_shared_out_dir_never_clobber_shared_or_runtime() {
        use mires_jsast::artifact::VerifiedManifest;
        use std::process::Command;

        let shared_out = rsc_test_temp_dir("workspace_shared_out");
        let base_opts = rsc_test_base_opts();

        let build_crate_items = |tag: &str, factor: i32| {
            let (react_use_state, react_jsx) = rsc_test_react_imports();
            let mut helper = duplicate(
                "shared_calc",
                &format!("function shared_calc(x) {{ return x * {factor}; }}\n"),
                Some(90),
                Some(90),
            );
            helper.linkage = Linkage::internal();

            let mut pure_fn = duplicate(
                &format!("calc_{tag}"),
                &format!("function calc_{tag}(x) {{ return shared_calc(x) + 1; }}\n"),
                Some(91),
                Some(91),
            );
            pure_fn.refs.insert(JsName::new("shared_calc".to_owned()));
            pure_fn.linkage = Linkage::exported(JsName::new(format!("calc_{tag}")));

            let mut comp = duplicate(
                &format!("Panel_{tag}"),
                &format!(
                    "function Panel_{tag}(x) {{ return $__ext_jsx('div', {{ v: $__ext_useState(shared_calc(x)) }}); }}\n"
                ),
                Some(92),
                Some(92),
            );
            comp.refs.insert(JsName::new("$__ext_useState".to_owned()));
            comp.refs.insert(JsName::new("$__ext_jsx".to_owned()));
            comp.refs.insert(JsName::new("shared_calc".to_owned()));
            comp.linkage = Linkage::exported(JsName::new(format!("Panel_{tag}")));

            vec![react_use_state, react_jsx, helper, pure_fn, comp]
        };

        let out_a = shared_out.join("crate_a.mjs");
        let dcx_a = Sink::new();
        let js_a = resolve_with_rsc_split(
            &dcx_a,
            &base_opts,
            &BTreeMap::new(),
            build_crate_items("a", 10),
            "crate_a",
            Some(&out_a),
            true,
        );
        assert_eq!(dcx_a.errors(), 0);
        fs::write(&out_a, js_a.as_bytes()).unwrap();

        let out_b = shared_out.join("crate_b.mjs");
        let dcx_b = Sink::new();
        let js_b = resolve_with_rsc_split(
            &dcx_b,
            &base_opts,
            &BTreeMap::new(),
            build_crate_items("b", 100),
            "crate_b",
            Some(&out_b),
            true,
        );
        assert_eq!(dcx_b.errors(), 0);
        fs::write(&out_b, js_b.as_bytes()).unwrap();

        // Neither crate wrote bare `shared.mjs` or `shared.runtime.mjs`.
        assert!(!shared_out.join("shared.mjs").exists());
        assert!(!shared_out.join("shared.runtime.mjs").exists());
        assert!(shared_out.join("crate_a.shared.mjs").is_file());
        assert!(shared_out.join("crate_a.client.mjs").is_file());
        assert!(shared_out.join("crate_b.shared.mjs").is_file());
        assert!(shared_out.join("crate_b.client.mjs").is_file());

        // Both manifests remain 100% valid after building both crates into the same directory!
        VerifiedManifest::read_and_verify(
            &mires_jsast::artifact::manifest_path(&out_a),
            &shared_out,
        )
        .expect("crate_a manifest must stay intact after crate_b builds into same out_dir");
        VerifiedManifest::read_and_verify(
            &mires_jsast::artifact::manifest_path(&out_b),
            &shared_out,
        )
        .expect("crate_b manifest must verify");

        // Execute both crates together in Node.js to confirm neither clobbered the other.
        let nm_react = shared_out.join("node_modules").join("react");
        fs::create_dir_all(&nm_react).unwrap();
        fs::write(
            nm_react.join("package.json"),
            r#"{"name":"react","type":"module","exports":{".":"./index.mjs","./jsx-runtime":"./jsx-runtime.mjs"}}"#,
        )
        .unwrap();
        fs::write(
            nm_react.join("index.mjs"),
            "export const useState = (v) => v;\n",
        )
        .unwrap();
        fs::write(
            nm_react.join("jsx-runtime.mjs"),
            "export const jsx = (tag, props) => ({ tag, props });\n",
        )
        .unwrap();

        let runner = shared_out.join("run.mjs");
        fs::write(
            &runner,
            "import assert from 'node:assert/strict';\n\
             import { calc_a, Panel_a } from './crate_a.mjs';\n\
             import { calc_b, Panel_b } from './crate_b.mjs';\n\
             assert.equal(calc_a(3), 31);\n\
             assert.deepEqual(Panel_a(3), { tag: 'div', props: { v: 30 } });\n\
             assert.equal(calc_b(3), 301);\n\
             assert.deepEqual(Panel_b(3), { tag: 'div', props: { v: 300 } });\n",
        )
        .unwrap();
        let out = Command::new("node").arg(&runner).output().unwrap();
        assert!(
            out.status.success(),
            "workspace co-located crates failed in node:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        fs::remove_dir_all(&shared_out).unwrap();
    }

    #[test]
    fn rsc_split_honors_js_export_client_local_use_client_modules_and_warns_on_untagged_external() {
        let dir = rsc_test_temp_dir("client_pin_and_local_directive");
        let base_opts = rsc_test_base_opts();
        let out_path = dir.join("store_app.mjs");

        // Write a local JS/TSX module starting with `"use client";`.
        let local_dir = dir.join("local_src");
        fs::create_dir_all(&local_dir).unwrap();
        fs::write(
            local_dir.join("client_ctx.tsx"),
            "// comment before directive\n\"use client\";\nexport function useCtx() { return 1; }\n",
        )
        .unwrap();

        let mut imp_zustand = duplicate(
            "$__ext_useStore",
            "import { create as $__ext_useStore } from \"zustand\";\n",
            Some(100),
            Some(100),
        );
        imp_zustand.kind = ItemKind::Import;
        imp_zustand.linkage = Linkage::internal();
        imp_zustand.debug_path = "zustand".to_owned();

        let mut imp_local_client = duplicate(
            "$__ext_useCtx",
            "import { useCtx as $__ext_useCtx } from \"./client_ctx\";\n",
            Some(101),
            Some(101),
        );
        imp_local_client.kind = ItemKind::Import;
        imp_local_client.linkage = Linkage::internal();
        imp_local_client.debug_path = "./client_ctx".to_owned();

        let mut imp_query = duplicate(
            "$__ext_useQuery",
            "import { useQuery as $__ext_useQuery } from \"@tanstack/react-query\";\n",
            Some(102),
            Some(102),
        );
        imp_query.kind = ItemKind::Import;
        imp_query.linkage = Linkage::internal();
        imp_query.debug_path = "@tanstack/react-query".to_owned();

        let mut pure_fn = duplicate(
            "computeTotal",
            "function computeTotal(x) { return x + 10; }\n",
            Some(103),
            Some(103),
        );
        pure_fn.linkage = Linkage::exported("computeTotal".into());

        // Pinned with `#[js_export(client)]` -> must move into `store_app.client.mjs`.
        let mut pinned_store = duplicate(
            "usePinnedStore",
            "function usePinnedStore() { return $__ext_useStore(); }\n",
            Some(104),
            Some(104),
        );
        pinned_store
            .refs
            .insert(JsName::new("$__ext_useStore".to_owned()));
        pinned_store.linkage = Linkage::exported("usePinnedStore".into())
            .with_chunk(mires_marker_abi::export::LINKAGE_CLIENT_MARKER.to_owned());

        // Calls local `"use client"` module -> automatically classified as Client!
        let mut local_ctx_fn = duplicate(
            "readClientCtx",
            "function readClientCtx() { return $__ext_useCtx(); }\n",
            Some(105),
            Some(105),
        );
        local_ctx_fn
            .refs
            .insert(JsName::new("$__ext_useCtx".to_owned()));
        local_ctx_fn.linkage = Linkage::exported("readClientCtx".into());

        // Calls third-party `@tanstack/react-query` WITHOUT `#[js_export(client)]` -> stays in
        // server barrel AND emits an actionable warning suggesting `#[js_export(client)]`.
        let mut untagged_query = duplicate(
            "fetchUntagged",
            "function fetchUntagged() { return $__ext_useQuery(); }\n",
            Some(106),
            Some(106),
        );
        untagged_query
            .refs
            .insert(JsName::new("$__ext_useQuery".to_owned()));
        untagged_query.linkage = Linkage::exported("fetchUntagged".into());

        let dcx = Sink::new();
        let empty_specs = BTreeSet::new();
        let barrel_js = resolve_with_rsc_split_and_specs(
            &dcx,
            &base_opts,
            &BTreeMap::new(),
            vec![
                imp_zustand,
                imp_local_client,
                imp_query,
                pure_fn,
                pinned_store,
                local_ctx_fn,
                untagged_query,
            ],
            "store_app",
            Some(&out_path),
            true,
            &empty_specs,
            &[local_dir],
        );
        assert_eq!(dcx.errors(), 0);
        fs::write(&out_path, barrel_js.as_bytes()).unwrap();

        let client_js = fs::read_to_string(dir.join("store_app.client.mjs")).unwrap();
        assert!(client_js.starts_with("\"use client\";\n"), "{client_js}");
        assert!(
            client_js.contains("usePinnedStore") && client_js.contains("readClientCtx"),
            "both #[js_export(client)] and local \"use client\" exports must move to client chunk:\n{client_js}"
        );
        assert!(
            !client_js.contains("computeTotal") && !client_js.contains("fetchUntagged"),
            "pure and untagged exports stay on server barrel:\n{client_js}"
        );
        assert!(
            barrel_js.contains(
                "export { readClientCtx, usePinnedStore } from \"./store_app.client.mjs\";"
            ),
            "barrel must explicitly re-export client symbols:\n{barrel_js}"
        );

        let warnings = dcx.warning_messages();
        assert!(
            warnings.iter().any(|w| {
                w.contains("fetchUntagged")
                    && w.contains("@tanstack/react-query")
                    && w.contains("#[js_export(client)]")
            }),
            "expected actionable warning for untagged external export in server barrel, got: {warnings:?}"
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rsc_reconcile_after_opt_moves_post_opt_hook_edge_into_client_chunk_and_checks_local_paths() {
        let dir = rsc_test_temp_dir("post_opt_reconcile");
        let base_opts = rsc_test_base_opts();
        let out_path = dir.join("dyn_app.mjs");

        // 1. Simulate a trait-object / devirtualization scenario: pre-opt, `renderDyn` has NO
        //    direct ref edge to `concreteHookImpl` (`useState`), so pre-opt `resolve_with_rsc`
        //    initially sees zero client primary exports (`Single`) while keeping `is_chunked`
        //    active because client-tainted `concreteHookImpl` exists in `table`.
        //    Post-opt, devirtualization adds `renderDyn -> concreteHookImpl -> $__ext_useState`.
        //    `reconcile_rsc_after_opt` must promote `Single` -> `Split` and move `renderDyn` into
        //    `dyn_app.client.mjs` while keeping `serverHelper` free of React hooks!
        let mut imp_use_state = duplicate(
            "$__ext_useState",
            "import { useState as $__ext_useState } from \"react\";\n",
            Some(200),
            Some(200),
        );
        imp_use_state.kind = ItemKind::Import;
        imp_use_state.linkage = Linkage::internal();
        imp_use_state.debug_path = "react".to_owned();

        let mut concrete_hook_impl = duplicate(
            "concreteHookImpl",
            "function concreteHookImpl() { return $__ext_useState(0); }\n",
            Some(201),
            Some(201),
        );
        concrete_hook_impl
            .refs
            .insert(JsName::new("$__ext_useState".to_owned()));
        concrete_hook_impl.linkage = Linkage::internal();

        let mut server_helper = duplicate(
            "serverHelper",
            "function serverHelper(x) { return x + 1; }\n",
            Some(202),
            Some(202),
        );
        server_helper.linkage = Linkage::exported("serverHelper".into());

        let mut render_dyn = duplicate(
            "renderDyn",
            "function renderDyn() { return 0; }\n",
            Some(203),
            Some(203),
        );
        render_dyn.linkage = Linkage::exported("renderDyn".into());

        let mut table = BTreeMap::new();
        for item in [imp_use_state, concrete_hook_impl, server_helper, render_dyn] {
            table.insert(item.name.clone(), item);
        }

        let dcx = Sink::new();
        let empty_specs = BTreeSet::new();
        let mut cfg = ResolvedLinkConfig::resolve_with_rsc(
            &dcx,
            &base_opts,
            &table,
            Some(&out_path),
            None,
            crate::env::RscSplitMode::Auto,
            "dyn_app",
            &empty_specs,
            &[],
        )
        .expect("pre-opt resolve_with_rsc must succeed");

        assert!(
            matches!(
                cfg.target,
                LinkTarget::Single {
                    use_client: false,
                    ..
                }
            ),
            "pre-opt target should start Single before devirtualization edge is added"
        );
        assert!(
            is_chunked(&cfg.opts, &table),
            "pre-opt opts must stay chunk-safe when client-tainted impls exist alongside multiple primary exports"
        );

        // Post-opt devirtualization rewrites `renderDyn` to call `concreteHookImpl` directly.
        {
            let rd = table.get_mut("renderDyn").unwrap();
            rd.js = "function renderDyn() { return concreteHookImpl(); }\n".to_owned();
            rd.refs.insert(JsName::new("concreteHookImpl".to_owned()));
        }

        cfg.reconcile_rsc_after_opt(&dcx, &table, true);
        let LinkTarget::Split {
            output,
            shared_name,
            chunks,
            rsc_mode,
        } = &cfg.target
        else {
            panic!(
                "post-opt reconcile must promote Single -> Split when one export gains useState"
            );
        };

        let cgu_map = partition::CguPartitionMap::default();
        let planned = chunks::plan_chunks(
            &dcx,
            &cfg.opts,
            &table,
            &cgu_map,
            shared_name,
            chunks,
            rsc_mode,
            "dyn_app",
        )
        .expect("plan_chunks must succeed");
        let mut lex_facts = BTreeMap::new();
        let mut root_item_ids = BTreeMap::new();
        let emitted = convert_table_to_emitted(table, &cgu_map, &mut lex_facts, &mut root_item_ids);
        let lane = compile::LaneRun::default();
        let (printed, _) = write_chunks(WriteChunksInput {
            dcx: &dcx,
            opts: &cfg.opts,
            sources: &BTreeMap::new(),
            table: &emitted,
            output,
            shared_name,
            planned: &planned,
            label: "dyn_app",
            lane: &lane,
        })
        .expect("write_chunks must succeed");
        assert_eq!(dcx.errors(), 0);
        assert!(
            !printed.text.contains("from \"react\"") && !printed.text.starts_with("\"use client\""),
            "server barrel must stay free of React hooks:\n{}",
            printed.text
        );
        assert!(
            printed
                .text
                .contains("export { renderDyn } from \"./dyn_app.client.mjs\";"),
            "server barrel must re-export renderDyn from client chunk:\n{}",
            printed.text
        );
        let client_js = fs::read_to_string(dir.join("dyn_app.client.mjs")).unwrap();
        assert!(client_js.starts_with("\"use client\";\n"), "{client_js}");
        assert!(client_js.contains("renderDyn"), "{client_js}");
        assert!(!client_js.contains("serverHelper"), "{client_js}");

        // 2. Normalized relative local specifier matching avoids bare-basename collisions AND
        //    `#[js_export(client)]` + `react-dom/server` emits a diagnostic warning.
        let out_path_2 = dir.join("spec_app.mjs");
        let mut imp_client_norm = duplicate(
            "$__ext_clientBtn",
            "import { Btn as $__ext_clientBtn } from \"./ui/sub/../button.tsx\";\n",
            Some(210),
            Some(210),
        );
        imp_client_norm.kind = ItemKind::Import;
        imp_client_norm.linkage = Linkage::internal();
        imp_client_norm.debug_path = "./ui/sub/../button.tsx".to_owned();

        let mut imp_other_btn = duplicate(
            "$__ext_otherBtn",
            "import { Btn as $__ext_otherBtn } from \"./server/button.tsx\";\n",
            Some(211),
            Some(211),
        );
        imp_other_btn.kind = ItemKind::Import;
        imp_other_btn.linkage = Linkage::internal();
        imp_other_btn.debug_path = "./server/button.tsx".to_owned();

        let mut imp_ssr = duplicate(
            "$__ext_renderToString",
            "import { renderToString as $__ext_renderToString } from \"react-dom/server\";\n",
            Some(212),
            Some(212),
        );
        imp_ssr.kind = ItemKind::Import;
        imp_ssr.linkage = Linkage::internal();
        imp_ssr.debug_path = "react-dom/server".to_owned();

        let mut use_client_btn = duplicate(
            "useClientBtn",
            "function useClientBtn() { return $__ext_clientBtn(); }\n",
            Some(213),
            Some(213),
        );
        use_client_btn
            .refs
            .insert(JsName::new("$__ext_clientBtn".to_owned()));
        use_client_btn.linkage = Linkage::exported("useClientBtn".into());

        let mut use_other_btn = duplicate(
            "useOtherBtn",
            "function useOtherBtn() { return $__ext_otherBtn(); }\n",
            Some(214),
            Some(214),
        );
        use_other_btn
            .refs
            .insert(JsName::new("$__ext_otherBtn".to_owned()));
        use_other_btn.linkage = Linkage::exported("useOtherBtn".into());

        let mut conflicting_ssr_client = duplicate(
            "badClientSsr",
            "function badClientSsr(el) { return $__ext_renderToString(el); }\n",
            Some(215),
            Some(215),
        );
        conflicting_ssr_client
            .refs
            .insert(JsName::new("$__ext_renderToString".to_owned()));
        conflicting_ssr_client.linkage = Linkage::exported("badClientSsr".into())
            .with_chunk(mires_marker_abi::export::LINKAGE_CLIENT_MARKER.to_owned());

        let dcx2 = Sink::new();
        let explicit_specs = BTreeSet::from(["./ui/button.tsx".to_owned()]);
        let barrel2 = resolve_with_rsc_split_and_specs(
            &dcx2,
            &base_opts,
            &BTreeMap::new(),
            vec![
                imp_client_norm,
                imp_other_btn,
                imp_ssr,
                use_client_btn,
                use_other_btn,
                conflicting_ssr_client,
            ],
            "spec_app",
            Some(&out_path_2),
            true,
            &explicit_specs,
            &[],
        );
        assert_eq!(dcx2.errors(), 0);
        // `./ui/sub/../button.tsx` matches `./ui/button.tsx` -> client chunk.
        // `./server/button.tsx` has the same basename `button.tsx` but different relative path -> stays server!
        // `badClientSsr` reaches `react-dom/server` despite `#[js_export(client)]` -> stays server + warns!
        assert!(
            barrel2.contains("export { useClientBtn } from \"./spec_app.client.mjs\";"),
            "normalized ./ui/sub/../button.tsx must match ./ui/button.tsx:\n{barrel2}"
        );
        assert!(
            !barrel2.contains("useOtherBtn } from \"./spec_app.client.mjs\""),
            "same-basename ./server/button.tsx must NOT collide with ./ui/button.tsx:\n{barrel2}"
        );
        assert!(
            !barrel2.contains("badClientSsr } from \"./spec_app.client.mjs\""),
            "react-dom/server export must stay on server side:\n{barrel2}"
        );
        let warnings2 = dcx2.warning_messages();
        assert!(
            warnings2.iter().any(|w| {
                w.contains("badClientSsr")
                    && w.contains("#[js_export(client)]")
                    && w.contains("react-dom/server")
            }),
            "expected warning for #[js_export(client)] reaching react-dom/server, got: {warnings2:?}"
        );

        // Verify post-opt promotion of `renderDyn` emitted a diagnostic warning in `dcx`.
        let warnings1 = dcx.warning_messages();
        assert!(
            warnings1
                .iter()
                .any(|w| w.contains("renderDyn") && w.contains("post-optimization")),
            "expected post-optimization promotion warning for renderDyn, got: {warnings1:?}"
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rsc_always_primary_keeps_ui_plus_third_party_hook_as_use_client_and_isolates_manual_chunks()
    {
        let dir = rsc_test_temp_dir("always_primary_third_party_hooks");
        let base_opts = rsc_test_base_opts();
        let empty_specs = BTreeSet::new();

        // 1. UI component (`react`) + third-party store hook (`zustand`/`swr`) under
        //    `RscSplitMode::AlwaysPrimary` (`use-client = true`) MUST keep primary `"use client";`
        //    and MUST NOT split the third-party hook out into a plain server barrel!
        {
            let sub = dir.join("ui_plus_zustand");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("store_ui.mjs");
            let (react_use_state, react_jsx) = rsc_test_react_imports();

            let mut zustand_imp = duplicate(
                "$__ext_createStore",
                "import { create as $__ext_createStore } from \"zustand\";\n",
                Some(220),
                Some(220),
            );
            zustand_imp.kind = ItemKind::Import;
            zustand_imp.linkage = Linkage::internal();
            zustand_imp.debug_path = "zustand".to_owned();

            let mut dialog = duplicate(
                "Dialog",
                "function Dialog() { const [open] = $__ext_useState(false); return $__ext_jsx('dialog', { open }); }\n",
                Some(221),
                Some(221),
            );
            dialog
                .refs
                .insert(JsName::new("$__ext_useState".to_owned()));
            dialog.refs.insert(JsName::new("$__ext_jsx".to_owned()));
            dialog.linkage = Linkage::exported("Dialog".into());

            let mut use_store = duplicate(
                "useAppStore",
                "function useAppStore(sel) { return $__ext_createStore(sel); }\n",
                Some(222),
                Some(222),
            );
            use_store
                .refs
                .insert(JsName::new("$__ext_createStore".to_owned()));
            use_store.linkage = Linkage::exported("useAppStore".into());

            let dcx = Sink::new();
            let js = resolve_with_rsc_mode_and_specs(
                &dcx,
                &base_opts,
                &BTreeMap::new(),
                vec![react_use_state, react_jsx, zustand_imp, dialog, use_store],
                "store_ui",
                Some(&out_path),
                crate::env::RscSplitMode::AlwaysPrimary,
                &empty_specs,
                &[],
            );
            assert_eq!(dcx.errors(), 0);
            assert!(
                js.starts_with("\"use client\";\n"),
                "AlwaysPrimary must emit use client on UI + zustand primary:\n{js}"
            );
            assert!(
                js.contains("function Dialog(") && js.contains("function useAppStore("),
                "AlwaysPrimary must keep both Dialog and useAppStore in primary:\n{js}"
            );
            assert!(
                !sub.join("store_ui.client.mjs").exists(),
                "AlwaysPrimary must not synthesize store_ui.client.mjs for UI + zustand crate"
            );
        }

        // 2. Under `AlwaysPrimary`, primary with `react-dom/server` + `Dialog` STILL splits so
        //    SSR code never gets `"use client";`.
        {
            let sub = dir.join("ui_plus_ssr");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("ssr_ui.mjs");
            let (react_use_state, react_jsx) = rsc_test_react_imports();

            let mut ssr_imp = duplicate(
                "$__ext_renderToString",
                "import { renderToString as $__ext_renderToString } from \"react-dom/server\";\n",
                Some(225),
                Some(225),
            );
            ssr_imp.kind = ItemKind::Import;
            ssr_imp.linkage = Linkage::internal();
            ssr_imp.debug_path = "react-dom/server".to_owned();

            let mut dialog = duplicate(
                "Dialog",
                "function Dialog() { const [open] = $__ext_useState(false); return $__ext_jsx('dialog', { open }); }\n",
                Some(226),
                Some(226),
            );
            dialog
                .refs
                .insert(JsName::new("$__ext_useState".to_owned()));
            dialog.refs.insert(JsName::new("$__ext_jsx".to_owned()));
            dialog.linkage = Linkage::exported("Dialog".into());

            let mut render_ssr = duplicate(
                "renderSsr",
                "function renderSsr() { return $__ext_renderToString({}); }\n",
                Some(227),
                Some(227),
            );
            render_ssr
                .refs
                .insert(JsName::new("$__ext_renderToString".to_owned()));
            render_ssr.linkage = Linkage::exported("renderSsr".into());

            let dcx = Sink::new();
            let barrel = resolve_with_rsc_mode_and_specs(
                &dcx,
                &base_opts,
                &BTreeMap::new(),
                vec![react_use_state, react_jsx, ssr_imp, dialog, render_ssr],
                "ssr_ui",
                Some(&out_path),
                crate::env::RscSplitMode::AlwaysPrimary,
                &empty_specs,
                &[],
            );
            assert_eq!(dcx.errors(), 0);
            assert!(
                !barrel.starts_with("\"use client\""),
                "primary with react-dom/server must stay server-safe under AlwaysPrimary:\n{barrel}"
            );
            assert!(sub.join("ssr_ui.client.mjs").is_file());
        }

        // 3. Under `AlwaysPrimary`, pure-Universal primary alongside an explicit manual client
        //    chunk keeps primary plain (matching existing manual chunk isolation).
        {
            let sub = dir.join("manual_client_chunk");
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("man_ui.mjs");
            let (react_use_state, react_jsx) = rsc_test_react_imports();

            let mut pure_api = duplicate(
                "serverOnly",
                "function serverOnly(x) { return x * 2; }\n",
                Some(228),
                Some(228),
            );
            pure_api.linkage = Linkage::exported("serverOnly".into());

            let mut widget = duplicate(
                "Widget",
                "function Widget() { const [n] = $__ext_useState(0); return $__ext_jsx('div', { n }); }\n",
                Some(229),
                Some(229),
            );
            widget
                .refs
                .insert(JsName::new("$__ext_useState".to_owned()));
            widget.refs.insert(JsName::new("$__ext_jsx".to_owned()));
            widget.linkage = Linkage::exported("Widget".into()).with_chunk("widget".to_owned());

            let dcx = Sink::new();
            let primary = resolve_with_rsc_mode_and_specs(
                &dcx,
                &base_opts,
                &BTreeMap::new(),
                vec![react_use_state, react_jsx, pure_api, widget],
                "man_ui",
                Some(&out_path),
                crate::env::RscSplitMode::AlwaysPrimary,
                &empty_specs,
                &[],
            );
            assert_eq!(dcx.errors(), 0);
            assert!(
                !primary.starts_with("\"use client\""),
                "pure-server primary alongside manual client chunk must stay plain:\n{primary}"
            );
            let widget_js = fs::read_to_string(sub.join("widget.mjs")).unwrap();
            assert!(widget_js.starts_with("\"use client\";\n"), "{widget_js}");
        }

        // 4. Two `use-client` crates with manual chunks in the same `out_dir` MUST emit
        //    crate-namespaced `<crate>.shared.mjs` without overwriting each other's `shared.mjs`.
        {
            let shared_out = dir.join("two_manual_crates");
            fs::create_dir_all(&shared_out).unwrap();
            let make_manual_crate = |crate_label: &str, chunk_name: &str, base_id: u64| {
                let (react_use_state, react_jsx) = rsc_test_react_imports();
                let mut helper = duplicate(
                    "shared_calc",
                    &format!("function shared_calc(x) {{ return x + {base_id}; }}\n"),
                    Some(base_id),
                    Some(base_id),
                );
                helper.linkage = Linkage::internal();
                let mut primary_fn = duplicate(
                    "serverApi",
                    "function serverApi(x) { return shared_calc(x); }\n",
                    Some(base_id + 1),
                    Some(base_id + 1),
                );
                primary_fn
                    .refs
                    .insert(JsName::new("shared_calc".to_owned()));
                primary_fn.linkage = Linkage::exported("serverApi".into());
                let mut chunk_comp = duplicate(
                    "ClientChunk",
                    "function ClientChunk() { const [n] = $__ext_useState(shared_calc(1)); return $__ext_jsx('div', { n }); }\n",
                    Some(base_id + 2),
                    Some(base_id + 2),
                );
                chunk_comp
                    .refs
                    .insert(JsName::new("$__ext_useState".to_owned()));
                chunk_comp.refs.insert(JsName::new("$__ext_jsx".to_owned()));
                chunk_comp
                    .refs
                    .insert(JsName::new("shared_calc".to_owned()));
                chunk_comp.linkage =
                    Linkage::exported("ClientChunk".into()).with_chunk(chunk_name.to_owned());

                let out_path = shared_out.join(format!("{crate_label}.mjs"));
                let dcx = Sink::new();
                let js = resolve_with_rsc_mode_and_specs(
                    &dcx,
                    &base_opts,
                    &BTreeMap::new(),
                    vec![react_use_state, react_jsx, helper, primary_fn, chunk_comp],
                    crate_label,
                    Some(&out_path),
                    crate::env::RscSplitMode::Auto,
                    &empty_specs,
                    &[],
                );
                assert_eq!(dcx.errors(), 0);
                fs::write(&out_path, js.as_bytes()).unwrap();
            };

            make_manual_crate("crate_one", "widget_a", 240);
            make_manual_crate("crate_two", "widget_b", 250);

            assert!(!shared_out.join("shared.mjs").exists());
            let shared_one = fs::read_to_string(shared_out.join("crate_one.shared.mjs")).unwrap();
            let shared_two = fs::read_to_string(shared_out.join("crate_two.shared.mjs")).unwrap();
            assert!(shared_one.contains("240"), "{shared_one}");
            assert!(shared_two.contains("250"), "{shared_two}");
        }

        fs::remove_dir_all(&dir).unwrap();
    }

    struct RscDynParityCtx {
        interns: std::sync::Arc<crate::jir::interns::Interns>,
        trait_def: crate::jir::semantic::DefinitionId,
        t_i32: crate::jir::semantic::TypeId,
        t_fixed: crate::jir::semantic::TypeId,
        t_hook: crate::jir::semantic::TypeId,
        t_dyn: crate::jir::semantic::TypeId,
        t_ref_dyn: crate::jir::semantic::TypeId,
        t_ref_fixed: crate::jir::semantic::TypeId,
        t_ref_hook: crate::jir::semantic::TypeId,
        s_eval: crate::jir::interns::StrId,
        s_fixed_compute: crate::jir::interns::StrId,
        s_hook_compute: crate::jir::interns::StrId,
        s_fixed_total: crate::jir::interns::StrId,
        s_live_panel: crate::jir::interns::StrId,
        s_use_state: crate::jir::interns::StrId,
        s_jsx: crate::jir::interns::StrId,
        s_vt_fixed: crate::jir::interns::StrId,
        s_vt_hook: crate::jir::interns::StrId,
    }

    fn rsc_dyn_parity_ctx() -> RscDynParityCtx {
        use crate::jir::interns::Interns;
        use crate::jir::semantic::{DefinitionId, TypeId};
        use crate::jir::types::{
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor,
            TypeKind,
        };
        use mires_object::index_vec::IndexVec;
        use std::num::NonZeroU64;
        use std::sync::Arc;

        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();
        let mut interns = Interns::new();
        let s_eval = interns.intern_str("eval_pricer");
        let s_fixed_compute = interns.intern_str("fixed_compute");
        let s_hook_compute = interns.intern_str("hook_compute");
        let s_fixed_total = interns.intern_str("fixedTotal");
        let s_live_panel = interns.intern_str("LivePanel");
        let s_use_state = interns.intern_str("$__ext_useState");
        let s_jsx = interns.intern_str("$__ext_jsx");
        let s_vt_fixed = interns.intern_str("vt_fixed");
        let s_vt_hook = interns.intern_str("vt_hook");

        let trait_def = DefinitionId {
            crate_id: 1,
            local_hash: 9001,
        };
        let t_i32 = TypeId(1);
        let t_fixed = TypeId(2);
        let t_hook = TypeId(3);
        let t_dyn = TypeId(4);
        let t_ref_dyn = TypeId(5);
        let t_ref_fixed = TypeId(6);
        let t_ref_hook = TypeId(7);

        interns.intern_type(TypeDescriptor {
            id: t_i32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_i32)
            },
        });
        for (ty, hash) in [(t_fixed, 9002u64), (t_hook, 9003u64)] {
            interns.intern_type(TypeDescriptor {
                id: ty,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: crate::jir::types::NominalAbi::Rust,
                    boundary: crate::jir::types::PinnedBoundary::None,
                    kind: crate::jir::types::AdtKind::Struct {
                        name: s_eval,
                        fields: IndexVec::new(),
                        meta: crate::jir::types::StructMeta::default(),
                    },
                },
                layout: LayoutFacts::zst(),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(ty)
                },
            });
        }
        interns.intern_type(TypeDescriptor {
            id: t_dyn,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    trait_def,
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::unknown(false),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_dyn)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_dyn,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_dyn,
                mutable: false,
            },
            layout: LayoutFacts::sized(16, align8),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatDyn),
                ..JsFacts::plain(t_ref_dyn)
            },
        });
        for (ref_ty, pointee) in [(t_ref_fixed, t_fixed), (t_ref_hook, t_hook)] {
            interns.intern_type(TypeDescriptor {
                id: ref_ty,
                name: None,
                kind: TypeKind::Reference {
                    pointee,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Thin),
                    ..JsFacts::plain(ref_ty)
                },
            });
        }
        RscDynParityCtx {
            interns: Arc::new(interns),
            trait_def,
            t_i32,
            t_fixed,
            t_hook,
            t_dyn,
            t_ref_dyn,
            t_ref_fixed,
            t_ref_hook,
            s_eval,
            s_fixed_compute,
            s_hook_compute,
            s_fixed_total,
            s_live_panel,
            s_use_state,
            s_jsx,
            s_vt_fixed,
            s_vt_hook,
        }
    }

    struct RscDynCallerSpec<'a> {
        name: &'a str,
        sym: crate::jir::interns::StrId,
        id: crate::jir::semantic::ItemId,
        concrete_ty: crate::jir::semantic::TypeId,
        ref_ty: crate::jir::semantic::TypeId,
        vt_name: &'a str,
        extra_jsx: bool,
    }

    impl RscDynParityCtx {
        fn id_of(local_hash: u64) -> crate::jir::semantic::ItemId {
            crate::jir::semantic::ItemId {
                definition: crate::jir::semantic::DefinitionId {
                    crate_id: 1,
                    local_hash,
                },
                instantiation: 0,
            }
        }

        fn item(
            &self,
            name: &str,
            item_id: crate::jir::semantic::ItemId,
            origin_sym: crate::jir::interns::StrId,
            linkage: Linkage,
            refs: BTreeSet<JsName>,
            body: crate::jir::semantic::Body,
        ) -> LinkItem {
            use crate::item::LinkJir;
            use crate::jir::origin::OriginTable;
            use crate::jir::summary::{ItemSummary, ThinSummary};
            use std::sync::Arc;

            let kind = match &body {
                crate::jir::semantic::Body::Function(_) => ItemKind::Fn,
                crate::jir::semantic::Body::Vtable(_) => ItemKind::Vtable,
                crate::jir::semantic::Body::Static(_) => ItemKind::Static,
            };
            let thin = ThinSummary::of(&body, &self.interns);
            let deps: Vec<JsName> = refs.iter().cloned().collect();
            let js_name = JsName::new(name.to_owned());
            LinkItem {
                name: js_name.clone(),
                kind,
                js: String::new(),
                refs,
                zombies: Vec::new(),
                linkage: linkage.clone(),
                debug_path: String::new(),
                crate_name: "parity_app".to_owned(),
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                synthesized: None,
                jir: LinkJir::from_decoded(
                    ItemSummary::synthetic_available(js_name, Some(item_id))
                        .with_kind(kind)
                        .with_linkage(linkage)
                        .with_deps(deps)
                        .with_thin(Some(thin)),
                    body,
                    OriginTable::empty(origin_sym),
                    Arc::clone(&self.interns),
                ),
            }
        }

        fn caller(&self, spec: RscDynCallerSpec<'_>) -> LinkItem {
            use crate::jir::origin::CallerLocation;
            use crate::jir::semantic::{
                AbiSignature, BasicBlock, BlockId, Body, BodySemantic, BorrowKind, Call,
                CallSemantic, Callee, CastKind, Constant, DefinitionId, DirectItemRef, FnBody,
                InlineHint, Local, LocalId, LocalRole, Operand, OperandKind, Place, Rvalue,
                Signature, Statement, StatementKind, Terminator, TypeId, Unwind,
            };
            use mires_object::index_vec::IndexVec;

            let local_place = |local: LocalId, ty: TypeId| Place {
                local,
                projection: Vec::new(),
                ty,
            };
            let mut blocks = vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: local_place(LocalId(1), spec.concrete_ty),
                            value: Rvalue::Use(Operand {
                                ty: spec.concrete_ty,
                                kind: OperandKind::Constant(Constant::ZeroSized),
                            }),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: local_place(LocalId(2), spec.ref_ty),
                            value: Rvalue::Reference {
                                kind: BorrowKind::Shared,
                                place: local_place(LocalId(1), spec.concrete_ty),
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: local_place(LocalId(3), self.t_ref_dyn),
                            value: Rvalue::Cast {
                                kind: CastKind::PointerCoercion,
                                value: Operand {
                                    ty: spec.ref_ty,
                                    kind: OperandKind::Move(local_place(LocalId(2), spec.ref_ty)),
                                },
                                result: self.t_ref_dyn,
                            },
                        },
                    },
                ],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: Self::id_of(14),
                        link_name: self.s_eval,
                    }),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![Operand {
                        ty: self.t_ref_dyn,
                        kind: OperandKind::Move(local_place(LocalId(3), self.t_ref_dyn)),
                    }],
                    destination: local_place(
                        LocalId(if spec.extra_jsx { 4 } else { 0 }),
                        self.t_i32,
                    ),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            }];
            let mut locals = vec![
                Local {
                    ty: self.t_i32,
                    role: LocalRole::Return,
                },
                Local {
                    ty: spec.concrete_ty,
                    role: LocalRole::Temporary,
                },
                Local {
                    ty: spec.ref_ty,
                    role: LocalRole::Temporary,
                },
                Local {
                    ty: self.t_ref_dyn,
                    role: LocalRole::Temporary,
                },
            ];
            if spec.extra_jsx {
                locals.push(Local {
                    ty: self.t_i32,
                    role: LocalRole::Temporary,
                });
                blocks.push(BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Foreign {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 9998,
                            },
                            symbol: self.s_jsx,
                        },
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![Operand {
                            ty: self.t_i32,
                            kind: OperandKind::Copy(local_place(LocalId(4), self.t_i32)),
                        }],
                        destination: local_place(LocalId(0), self.t_i32),
                        target: Some(BlockId(2)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                    }),
                });
            }
            blocks.push(BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            });
            let body = Body::Function(FnBody {
                item: spec.id,
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: self.t_i32,
                    abi: AbiSignature {
                        parameters: 0,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Never,
                    },
                },
                locals: IndexVec::from(locals),
                blocks: IndexVec::from(blocks),
            });
            let mut refs = BTreeSet::from([
                JsName::new("eval_pricer".to_owned()),
                JsName::new(spec.vt_name.to_owned()),
            ]);
            if spec.extra_jsx {
                refs.insert(JsName::new("$__ext_jsx".to_owned()));
            }
            self.item(
                spec.name,
                spec.id,
                spec.sym,
                Linkage::exported(spec.name.into()),
                refs,
                body,
            )
        }

        fn concrete_methods_and_vtables(&self) -> Vec<LinkItem> {
            use crate::jir::origin::CallerLocation;
            use crate::jir::semantic::{
                AbiSignature, BasicBlock, BlockId, Body, BodySemantic, Call, CallSemantic, Callee,
                Constant, DefinitionId, DirectItemRef, FnBody, InlineHint, Local, LocalId,
                LocalRole, Operand, OperandKind, Place, Rvalue, Signature, Statement,
                StatementKind, Terminator, TypeId, Unwind, VtableBody, VtableMethod,
            };
            use crate::jir::types::IntWidth;
            use mires_object::index_vec::IndexVec;
            use std::num::NonZeroU64;

            let align1 = NonZeroU64::new(1).unwrap();
            let local_place = |local: LocalId, ty: TypeId| Place {
                local,
                projection: Vec::new(),
                ty,
            };
            let never_abi = AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::Never,
            };
            let fixed_compute = self.item(
                "fixed_compute",
                Self::id_of(10),
                self.s_fixed_compute,
                Linkage::internal(),
                BTreeSet::new(),
                Body::Function(FnBody {
                    item: Self::id_of(10),
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![self.t_ref_fixed],
                        result: self.t_i32,
                        abi: never_abi,
                    },
                    locals: IndexVec::from(vec![
                        Local {
                            ty: self.t_i32,
                            role: LocalRole::Return,
                        },
                        Local {
                            ty: self.t_ref_fixed,
                            role: LocalRole::Argument,
                        },
                    ]),
                    blocks: IndexVec::from(vec![BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: local_place(LocalId(0), self.t_i32),
                                value: Rvalue::Use(Operand {
                                    ty: self.t_i32,
                                    kind: OperandKind::Constant(Constant::Scalar {
                                        bits: 42,
                                        width: IntWidth::W32,
                                    }),
                                }),
                            },
                        }],
                        terminator: Terminator::Return,
                    }]),
                }),
            );
            let hook_compute = self.item(
                "hook_compute",
                Self::id_of(11),
                self.s_hook_compute,
                Linkage::internal(),
                BTreeSet::from([JsName::new("$__ext_useState".to_owned())]),
                Body::Function(FnBody {
                    item: Self::id_of(11),
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![self.t_ref_hook],
                        result: self.t_i32,
                        abi: never_abi,
                    },
                    locals: IndexVec::from(vec![
                        Local {
                            ty: self.t_i32,
                            role: LocalRole::Return,
                        },
                        Local {
                            ty: self.t_ref_hook,
                            role: LocalRole::Argument,
                        },
                    ]),
                    blocks: IndexVec::from(vec![
                        BasicBlock {
                            cleanup: false,
                            statements: Vec::new(),
                            terminator: Terminator::Call(Call {
                                callee: Callee::Foreign {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 9999,
                                    },
                                    symbol: self.s_use_state,
                                },
                                semantic: CallSemantic::Ordinary,
                                arguments: vec![Operand {
                                    ty: self.t_i32,
                                    kind: OperandKind::Constant(Constant::Scalar {
                                        bits: 7,
                                        width: IntWidth::W32,
                                    }),
                                }],
                                destination: local_place(LocalId(0), self.t_i32),
                                target: Some(BlockId(1)),
                                unwind: Unwind::Continue,
                                track_caller: CallerLocation::None,
                            }),
                        },
                        BasicBlock {
                            cleanup: false,
                            statements: Vec::new(),
                            terminator: Terminator::Return,
                        },
                    ]),
                }),
            );
            let vt_fixed = self.item(
                "vt_fixed",
                Self::id_of(12),
                self.s_vt_fixed,
                Linkage::internal(),
                BTreeSet::from([JsName::new("fixed_compute".to_owned())]),
                Body::Vtable(VtableBody {
                    item: Self::id_of(12),
                    concrete: self.t_fixed,
                    trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        self.trait_def,
                    )),
                    drop_in_place: None,
                    size: 0,
                    align: align1,
                    methods: vec![VtableMethod::Method(DirectItemRef {
                        item: Self::id_of(10),
                        link_name: self.s_fixed_compute,
                    })],
                }),
            );
            let vt_hook = self.item(
                "vt_hook",
                Self::id_of(13),
                self.s_vt_hook,
                Linkage::internal(),
                BTreeSet::from([JsName::new("hook_compute".to_owned())]),
                Body::Vtable(VtableBody {
                    item: Self::id_of(13),
                    concrete: self.t_hook,
                    trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        self.trait_def,
                    )),
                    drop_in_place: None,
                    size: 0,
                    align: align1,
                    methods: vec![VtableMethod::Method(DirectItemRef {
                        item: Self::id_of(11),
                        link_name: self.s_hook_compute,
                    })],
                }),
            );
            vec![fixed_compute, hook_compute, vt_fixed, vt_hook]
        }

        fn eval_pricer(&self) -> LinkItem {
            use crate::jir::origin::CallerLocation;
            use crate::jir::semantic::{
                AbiSignature, BasicBlock, BlockId, Body, BodySemantic, Call, CallSemantic, Callee,
                FnBody, InlineHint, Local, LocalId, LocalRole, Operand, OperandKind, Place,
                Signature, Terminator, TypeId, Unwind,
            };
            use mires_object::index_vec::IndexVec;

            let local_place = |local: LocalId, ty: TypeId| Place {
                local,
                projection: Vec::new(),
                ty,
            };
            self.item(
                "eval_pricer",
                Self::id_of(14),
                self.s_eval,
                Linkage::internal(),
                BTreeSet::new(),
                Body::Function(FnBody {
                    item: Self::id_of(14),
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: vec![self.t_ref_dyn],
                        result: self.t_i32,
                        abi: AbiSignature {
                            parameters: 1,
                            spread: None,
                            caller_location: false,
                            inline: InlineHint::Never,
                        },
                    },
                    locals: IndexVec::from(vec![
                        Local {
                            ty: self.t_i32,
                            role: LocalRole::Return,
                        },
                        Local {
                            ty: self.t_ref_dyn,
                            role: LocalRole::Argument,
                        },
                    ]),
                    blocks: IndexVec::from(vec![
                        BasicBlock {
                            cleanup: false,
                            statements: Vec::new(),
                            terminator: Terminator::Call(Call {
                                callee: Callee::Virtual {
                                    slot: 3,
                                    receiver: self.t_dyn,
                                },
                                semantic: CallSemantic::Ordinary,
                                arguments: vec![Operand {
                                    ty: self.t_ref_dyn,
                                    kind: OperandKind::Copy(local_place(
                                        LocalId(1),
                                        self.t_ref_dyn,
                                    )),
                                }],
                                destination: local_place(LocalId(0), self.t_i32),
                                target: Some(BlockId(1)),
                                unwind: Unwind::Continue,
                                track_caller: CallerLocation::None,
                            }),
                        },
                        BasicBlock {
                            cleanup: false,
                            statements: Vec::new(),
                            terminator: Terminator::Return,
                        },
                    ]),
                }),
            )
        }
    }

    fn rsc_dyn_parity_program_items() -> Vec<LinkItem> {
        use crate::item::LinkJir;

        let ctx = rsc_dyn_parity_ctx();
        let (mut react_use_state, mut react_jsx) = rsc_test_react_imports();
        react_use_state.jir = LinkJir::default();
        react_jsx.jir = LinkJir::default();
        let mut rt_item = duplicate("__rt", "", Some(90), Some(90));
        rt_item.kind = ItemKind::Import;
        rt_item.linkage = Linkage::internal();
        rt_item.jir = LinkJir::default();

        let mut items = vec![rt_item, react_use_state, react_jsx];
        items.extend(ctx.concrete_methods_and_vtables());
        items.push(ctx.eval_pricer());
        items.push(ctx.caller(RscDynCallerSpec {
            name: "fixedTotal",
            sym: ctx.s_fixed_total,
            id: RscDynParityCtx::id_of(15),
            concrete_ty: ctx.t_fixed,
            ref_ty: ctx.t_ref_fixed,
            vt_name: "vt_fixed",
            extra_jsx: false,
        }));
        items.push(ctx.caller(RscDynCallerSpec {
            name: "LivePanel",
            sym: ctx.s_live_panel,
            id: RscDynParityCtx::id_of(16),
            concrete_ty: ctx.t_hook,
            ref_ty: ctx.t_ref_hook,
            vt_name: "vt_hook",
            extra_jsx: true,
        }));
        items
    }

    #[test]
    fn rsc_split_dev_and_release_speed_agree_on_shared_dyn_dispatch_helper() {
        use crate::opts::{ChunkExt, DiscoverChunks, Opts, Profile, RuntimeDelivery, ThinLtoMode};

        let dir = rsc_test_temp_dir("dev_release_dyn_rsc_parity");
        let empty_specs = BTreeSet::new();

        for (tag, profile, thin_lto) in [
            ("dev", Profile::Dev, ThinLtoMode::Off),
            (
                "release_speed_mono",
                Profile::ReleaseSpeed,
                ThinLtoMode::Off,
            ),
            ("release_speed_thin", Profile::ReleaseSpeed, ThinLtoMode::On),
        ] {
            let sub = dir.join(tag);
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("parity_app.mjs");
            let opts = Opts::for_profile(profile)
                .with_thin_lto(thin_lto)
                .with_discover_chunks(DiscoverChunks::Auto)
                .with_chunk_ext(ChunkExt::Mjs)
                .with_runtime(RuntimeDelivery::None)
                .with_minify(crate::opts::MinifyMode::Off);
            let dcx = Sink::new();
            let barrel = resolve_with_rsc_mode_and_specs(
                &dcx,
                &opts,
                &BTreeMap::new(),
                rsc_dyn_parity_program_items(),
                "parity_app",
                Some(&out_path),
                crate::env::RscSplitMode::Auto,
                &empty_specs,
                &[],
            );
            assert_eq!(dcx.errors(), 0, "{tag}: unexpected errors");
            assert!(
                !barrel.starts_with("\"use client\""),
                "{tag}: server barrel must not have use client:\n{barrel}"
            );
            assert!(
                !barrel.contains("from \"react\""),
                "{tag}: server barrel must not import react:\n{barrel}"
            );
            assert!(
                barrel.contains("export { LivePanel } from \"./parity_app.client.mjs\";"),
                "{tag}: LivePanel must be in client chunk:\n{barrel}"
            );
            assert!(
                !barrel.contains("fixedTotal } from \"./parity_app.client.mjs\"")
                    && !barrel.contains("fixedTotal,")
                    && barrel.contains("function fixedTotal("),
                "{tag}: fixedTotal must stay server-callable in the barrel (never moved to client chunk):\n{barrel}"
            );
            let shared_js = fs::read_to_string(sub.join("parity_app.shared.mjs")).unwrap();
            assert!(
                !shared_js.contains("from \"react\"") && !shared_js.contains("hook_compute"),
                "{tag}: shared eval_pricer must not acquire speculative hook_compute PIC edge:\n{shared_js}"
            );
        }

        // Control check: non-chunked `ReleaseSpeed` (`RscSplitMode::Off`) STILL emits vtable PIC
        // for `eval_pricer` under both Monolithic and ThinLTO lanes, proving our test genuinely
        // exercises the affected devirt/PIC path!
        for (tag, thin_lto) in [
            ("single_unit_mono", ThinLtoMode::Off),
            ("single_unit_thin", ThinLtoMode::On),
        ] {
            let sub = dir.join(tag);
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("parity_app.mjs");
            let opts = Opts::for_profile(Profile::ReleaseSpeed)
                .with_thin_lto(thin_lto)
                .with_discover_chunks(DiscoverChunks::Auto)
                .with_chunk_ext(ChunkExt::Mjs)
                .with_runtime(RuntimeDelivery::None)
                .with_minify(crate::opts::MinifyMode::Off);
            let dcx = Sink::new();
            let single_js = resolve_with_rsc_mode_and_specs(
                &dcx,
                &opts,
                &BTreeMap::new(),
                rsc_dyn_parity_program_items(),
                "parity_app",
                Some(&out_path),
                crate::env::RscSplitMode::Off,
                &empty_specs,
                &[],
            );
            assert_eq!(dcx.errors(), 0, "{tag}: unexpected errors");
            let eval_idx = single_js.find("function eval_pricer(").unwrap_or_else(|| {
                panic!("{tag}: expected eval_pricer in single_js:\n{single_js}")
            });
            let eval_slice = &single_js[eval_idx..];
            let eval_end = eval_slice[1..]
                .find("\nfunction ")
                .map_or(eval_slice.len(), |i| i + 1);
            let eval_js = &eval_slice[..eval_end];
            assert!(
                eval_js.contains("fixed_compute") && eval_js.contains("hook_compute"),
                "{tag}: single-unit ReleaseSpeed eval_pricer should emit both vtable PIC arms:\n{eval_js}\n--- FULL ---\n{single_js}"
            );
        }

        fs::remove_dir_all(&dir).unwrap();
    }

    fn extract_js_function_slice<'a>(js: &'a str, fn_name: &str, tag: &str) -> &'a str {
        let needle = format!("function {fn_name}(");
        let idx = js
            .find(&needle)
            .unwrap_or_else(|| panic!("{tag}: expected `{needle}` in output:\n{js}"));
        let slice = &js[idx..];
        let end = slice[1..]
            .find("\nfunction ")
            .map_or(slice.len(), |i| i + 1);
        &slice[..end]
    }

    fn pure_dyn_two_vtable_program_items() -> Vec<LinkItem> {
        use crate::item::LinkJir;
        use crate::jir::semantic::{
            AbiSignature, BasicBlock, Body, BodySemantic, Constant, FnBody, InlineHint, Local,
            LocalId, LocalRole, Operand, OperandKind, Place, Rvalue, Signature, Statement,
            StatementKind, Terminator,
        };
        use crate::jir::types::IntWidth;
        use mires_object::index_vec::IndexVec;

        let ctx = rsc_dyn_parity_ctx();
        let mut rt_item = duplicate("__rt", "", Some(90), Some(90));
        rt_item.kind = ItemKind::Import;
        rt_item.linkage = Linkage::internal();
        rt_item.jir = LinkJir::default();

        // Replace `hook_compute` with a pure Rust concrete impl (no React import) so the whole
        // program has zero React-client taint while retaining two live vtables (`vt_fixed`, `vt_hook`).
        let mut concrete = ctx.concrete_methods_and_vtables();
        let pure_second = ctx.item(
            "hook_compute",
            RscDynParityCtx::id_of(11),
            ctx.s_hook_compute,
            Linkage::internal(),
            BTreeSet::new(),
            Body::Function(FnBody {
                item: RscDynParityCtx::id_of(11),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![ctx.t_ref_hook],
                    result: ctx.t_i32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Never,
                    },
                },
                locals: IndexVec::from(vec![
                    Local {
                        ty: ctx.t_i32,
                        role: LocalRole::Return,
                    },
                    Local {
                        ty: ctx.t_ref_hook,
                        role: LocalRole::Argument,
                    },
                ]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: ctx.t_i32,
                            },
                            value: Rvalue::Use(Operand {
                                ty: ctx.t_i32,
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: 99,
                                    width: IntWidth::W32,
                                }),
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
            }),
        );
        concrete[1] = pure_second;

        let mut items = vec![rt_item];
        items.extend(concrete);
        items.push(ctx.eval_pricer());
        items.push(ctx.caller(RscDynCallerSpec {
            name: "fixedTotal",
            sym: ctx.s_fixed_total,
            id: RscDynParityCtx::id_of(15),
            concrete_ty: ctx.t_fixed,
            ref_ty: ctx.t_ref_fixed,
            vt_name: "vt_fixed",
            extra_jsx: false,
        }));
        let mut heavy_caller = ctx.caller(RscDynCallerSpec {
            name: "LivePanel",
            sym: ctx.s_live_panel,
            id: RscDynParityCtx::id_of(16),
            concrete_ty: ctx.t_hook,
            ref_ty: ctx.t_ref_hook,
            vt_name: "vt_hook",
            extra_jsx: false,
        });
        heavy_caller.linkage = Linkage::exported("LivePanel".into()).with_chunk("heavy".to_owned());
        items.push(heavy_caller);
        items
    }

    #[test]
    fn chunked_release_speed_restores_vtable_pic_when_rsc_boundary_inactive() {
        use crate::opts::{ChunkExt, DiscoverChunks, Opts, Profile, RuntimeDelivery, ThinLtoMode};

        let dir = rsc_test_temp_dir("chunked_vtable_pic_restored");
        let empty_specs = BTreeSet::new();

        // 1. Plain `chunk = "heavy"` crate (`RscSplitMode::Off`) MUST run full whole-program
        //    CHA / `ssa_pic` / `vtable_pics` in both Monolithic and ThinLTO `ReleaseSpeed`.
        for (tag, thin_lto) in [
            ("plain_chunk_mono", ThinLtoMode::Off),
            ("plain_chunk_thin", ThinLtoMode::On),
        ] {
            let sub = dir.join(tag);
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("heavy_app.mjs");
            let opts = Opts::for_profile(Profile::ReleaseSpeed)
                .with_thin_lto(thin_lto)
                .with_discover_chunks(DiscoverChunks::Auto)
                .with_chunk_ext(ChunkExt::Mjs)
                .with_runtime(RuntimeDelivery::None)
                .with_minify(crate::opts::MinifyMode::Off);
            let dcx = Sink::new();
            let _primary = resolve_with_rsc_mode_and_specs(
                &dcx,
                &opts,
                &BTreeMap::new(),
                pure_dyn_two_vtable_program_items(),
                "heavy_app",
                Some(&out_path),
                crate::env::RscSplitMode::Off,
                &empty_specs,
                &[],
            );
            assert_eq!(dcx.errors(), 0, "{tag}: unexpected errors");
            let shared_js = fs::read_to_string(sub.join("shared.mjs")).unwrap();
            let eval_js = extract_js_function_slice(&shared_js, "eval_pricer", tag);
            assert!(
                eval_js.contains("fixed_compute") && eval_js.contains("hook_compute"),
                "{tag}: plain chunked ReleaseSpeed eval_pricer must emit both vtable PIC arms:\n{eval_js}\n--- FULL ---\n{shared_js}"
            );
        }

        // 2. SSR-chunked crate (`chunk = "ssr"` importing `react-dom/server`, ZERO client taint)
        //    under `RscSplitMode::Auto` MUST also run full whole-program CHA / PIC.
        for (tag, thin_lto) in [
            ("ssr_chunk_mono", ThinLtoMode::Off),
            ("ssr_chunk_thin", ThinLtoMode::On),
        ] {
            let sub = dir.join(tag);
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("ssr_app.mjs");
            let mut items = pure_dyn_two_vtable_program_items();
            // Build `renderSsr` with a real JIR body + ThinSummary calling `$__ext_renderToString`
            // from `react-dom/server`, matching compiled Rust SSR exports so ThinLTO Stage 1 has
            // complete summaries (zero `ANY_MISSING_SUMMARY`).
            let mut imp_ssr = duplicate(
                "$__ext_jsx",
                "import { renderToString as $__ext_jsx } from \"react-dom/server\";\n",
                Some(301),
                Some(301),
            );
            imp_ssr.kind = ItemKind::Import;
            imp_ssr.linkage = Linkage::internal();
            imp_ssr.debug_path = "react-dom/server".to_owned();
            imp_ssr.jir = crate::item::LinkJir::default();

            let ctx = rsc_dyn_parity_ctx();
            let mut render_ssr = ctx.caller(RscDynCallerSpec {
                name: "renderSsr",
                sym: ctx.s_live_panel,
                id: RscDynParityCtx::id_of(17),
                concrete_ty: ctx.t_fixed,
                ref_ty: ctx.t_ref_fixed,
                vt_name: "vt_fixed",
                extra_jsx: true,
            });
            render_ssr.linkage = Linkage::exported("renderSsr".into()).with_chunk("ssr".to_owned());
            items.push(imp_ssr);
            items.push(render_ssr);

            let opts = Opts::for_profile(Profile::ReleaseSpeed)
                .with_thin_lto(thin_lto)
                .with_discover_chunks(DiscoverChunks::Auto)
                .with_chunk_ext(ChunkExt::Mjs)
                .with_runtime(RuntimeDelivery::None)
                .with_minify(crate::opts::MinifyMode::Off);
            let dcx = Sink::new();
            let _primary = resolve_with_rsc_mode_and_specs(
                &dcx,
                &opts,
                &BTreeMap::new(),
                items,
                "ssr_app",
                Some(&out_path),
                crate::env::RscSplitMode::Auto,
                &empty_specs,
                &[],
            );
            assert_eq!(dcx.errors(), 0, "{tag}: unexpected errors");
            let shared_js = fs::read_to_string(sub.join("ssr_app.shared.mjs")).unwrap();
            let eval_js = extract_js_function_slice(&shared_js, "eval_pricer", tag);
            assert!(
                eval_js.contains("fixed_compute") && eval_js.contains("hook_compute"),
                "{tag}: SSR-chunked crate with zero client taint must emit both vtable PIC arms:\n{eval_js}\n--- FULL ---\n{shared_js}"
            );
        }

        // 3. `use-client = true` (`RscSplitMode::AlwaysPrimary`) chunked crate with a client
        //    primary export and a plain `chunk = "heavy"` export MUST run full CHA / PIC.
        for (tag, thin_lto) in [
            ("always_primary_chunk_mono", ThinLtoMode::Off),
            ("always_primary_chunk_thin", ThinLtoMode::On),
        ] {
            let sub = dir.join(tag);
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("client_app.mjs");
            let mut items = rsc_dyn_parity_program_items();
            for item in &mut items {
                if item.name.as_str() == "fixedTotal" {
                    item.linkage =
                        Linkage::exported("fixedTotal".into()).with_chunk("heavy".to_owned());
                }
            }
            let opts = Opts::for_profile(Profile::ReleaseSpeed)
                .with_thin_lto(thin_lto)
                .with_discover_chunks(DiscoverChunks::Auto)
                .with_chunk_ext(ChunkExt::Mjs)
                .with_runtime(RuntimeDelivery::None)
                .with_minify(crate::opts::MinifyMode::Off);
            let dcx = Sink::new();
            let primary = resolve_with_rsc_mode_and_specs(
                &dcx,
                &opts,
                &BTreeMap::new(),
                items,
                "client_app",
                Some(&out_path),
                crate::env::RscSplitMode::AlwaysPrimary,
                &empty_specs,
                &[],
            );
            assert_eq!(dcx.errors(), 0, "{tag}: unexpected errors");
            assert!(
                primary.starts_with("\"use client\";\n"),
                "{tag}: AlwaysPrimary primary must keep use client:\n{primary}"
            );
            let shared_js = fs::read_to_string(sub.join("client_app.shared.mjs")).unwrap();
            let eval_js = extract_js_function_slice(&shared_js, "eval_pricer", tag);
            assert!(
                eval_js.contains("fixed_compute") && eval_js.contains("hook_compute"),
                "{tag}: AlwaysPrimary chunked crate must emit both vtable PIC arms:\n{eval_js}\n--- FULL ---\n{shared_js}"
            );
        }

        // 4. `RscSplitMode::Auto` crate where ALL exports are `AllClient` MUST run full CHA / PIC.
        for (tag, thin_lto) in [
            ("all_client_auto_mono", ThinLtoMode::Off),
            ("all_client_auto_thin", ThinLtoMode::On),
        ] {
            let sub = dir.join(tag);
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("all_client.mjs");
            let mut items = rsc_dyn_parity_program_items();
            for item in &mut items {
                if item.name.as_str() == "fixedTotal" {
                    item.linkage = Linkage::exported("fixedTotal".into())
                        .with_chunk(mires_marker_abi::export::LINKAGE_CLIENT_MARKER.to_owned());
                }
            }
            let opts = Opts::for_profile(Profile::ReleaseSpeed)
                .with_thin_lto(thin_lto)
                .with_discover_chunks(DiscoverChunks::Auto)
                .with_chunk_ext(ChunkExt::Mjs)
                .with_runtime(RuntimeDelivery::None)
                .with_minify(crate::opts::MinifyMode::Off);
            let dcx = Sink::new();
            let primary = resolve_with_rsc_mode_and_specs(
                &dcx,
                &opts,
                &BTreeMap::new(),
                items,
                "all_client",
                Some(&out_path),
                crate::env::RscSplitMode::Auto,
                &empty_specs,
                &[],
            );
            assert_eq!(dcx.errors(), 0, "{tag}: unexpected errors");
            assert!(
                primary.starts_with("\"use client\";\n"),
                "{tag}: AllClient primary must keep use client:\n{primary}"
            );
            let eval_js = extract_js_function_slice(&primary, "eval_pricer", tag);
            assert!(
                eval_js.contains("fixed_compute") && eval_js.contains("hook_compute"),
                "{tag}: AllClient auto crate must emit both vtable PIC arms:\n{eval_js}\n--- FULL ---\n{primary}"
            );
        }

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rsc_split_runtime_external_has_no_false_warning_and_suggests_js_export_client() {
        use crate::opts::{ChunkExt, DiscoverChunks, Opts, RuntimeDelivery};

        let dir = rsc_test_temp_dir("runtime_external_rsc_warning");
        let empty_specs = BTreeSet::new();

        // 1. Mixed crate (pure Rust export calling `__rt.bstr_out` + React client component) under
        //    `--runtime external` (`./mires_runtime.mjs` and `mires-runtime`) MUST produce ZERO
        //    false RSC split warnings on the pure Rust export.
        for (tag, shim_spec) in [
            ("relative_shim", "./mires_runtime.mjs"),
            ("bare_shim", "mires-runtime"),
        ] {
            let sub = dir.join(tag);
            fs::create_dir_all(&sub).unwrap();
            let out_path = sub.join("ext_rt_app.mjs");
            let (imp_use_state, _) = rsc_test_react_imports();
            let mut pure_export = duplicate(
                "formatGreeting",
                "function formatGreeting(s) { return __rt.bstr_out(s); }\n",
                Some(401),
                Some(401),
            );
            pure_export
                .refs
                .insert(JsName::new(SHIM_NAMESPACE.to_owned()));
            pure_export.linkage = Linkage::exported("formatGreeting".into());

            let mut counter = duplicate(
                "Counter",
                "function Counter() { return $__ext_useState(0); }\n",
                Some(402),
                Some(402),
            );
            counter
                .refs
                .insert(JsName::new("$__ext_useState".to_owned()));
            counter.linkage = Linkage::exported("Counter".into());

            let opts = Opts::default()
                .with_discover_chunks(DiscoverChunks::Auto)
                .with_chunk_ext(ChunkExt::Mjs)
                .with_runtime(RuntimeDelivery::External {
                    shim_module: shim_spec.to_owned(),
                })
                .with_minify(crate::opts::MinifyMode::Off);
            let dcx = Sink::new();
            let barrel = resolve_with_rsc_mode_and_specs(
                &dcx,
                &opts,
                &BTreeMap::new(),
                vec![imp_use_state, pure_export, counter],
                "ext_rt_app",
                Some(&out_path),
                crate::env::RscSplitMode::Auto,
                &empty_specs,
                &[],
            );
            assert_eq!(dcx.errors(), 0, "{tag}: unexpected errors");
            let warnings = dcx.warning_messages();
            assert!(
                warnings.is_empty(),
                "{tag}: `--runtime external` ({shim_spec}) must not falsely flag pure Rust exports, got: {warnings:?}"
            );
            assert!(
                barrel.contains("export { Counter } from \"./ext_rt_app.client.mjs\";")
                    && barrel.contains("function formatGreeting("),
                "{tag}: mixed barrel should keep pure export server-safe and split Counter:\n{barrel}"
            );
        }

        // 2. When a mixed crate under `--runtime external` ALSO has a real untagged non-React
        //    external import (`zustand`), the warning must flag ONLY `zustand` (never the runtime
        //    shim), recommend `#[js_export(client)]` and `use-client = true`, and NEVER suggest
        //    the invalid `#[component(export, client)]`.
        let sub = dir.join("real_external_warn");
        fs::create_dir_all(&sub).unwrap();
        let out_path = sub.join("warn_app.mjs");
        let (imp_use_state, _) = rsc_test_react_imports();
        let mut imp_zustand = duplicate(
            "$__ext_createStore",
            "import { create as $__ext_createStore } from \"zustand\";\n",
            Some(410),
            Some(410),
        );
        imp_zustand.kind = ItemKind::Import;
        imp_zustand.linkage = Linkage::internal();
        imp_zustand.debug_path = "zustand".to_owned();

        let mut pure_export = duplicate(
            "formatGreeting",
            "function formatGreeting(s) { return __rt.bstr_out(s); }\n",
            Some(411),
            Some(411),
        );
        pure_export
            .refs
            .insert(JsName::new(SHIM_NAMESPACE.to_owned()));
        pure_export.linkage = Linkage::exported("formatGreeting".into());

        let mut untagged_store = duplicate(
            "useStore",
            "function useStore() { return $__ext_createStore(__rt.bstr_out(\"x\")); }\n",
            Some(412),
            Some(412),
        );
        untagged_store
            .refs
            .insert(JsName::new("$__ext_createStore".to_owned()));
        untagged_store
            .refs
            .insert(JsName::new(SHIM_NAMESPACE.to_owned()));
        untagged_store.linkage = Linkage::exported("useStore".into());

        let mut counter = duplicate(
            "Counter",
            "function Counter() { return $__ext_useState(0); }\n",
            Some(413),
            Some(413),
        );
        counter
            .refs
            .insert(JsName::new("$__ext_useState".to_owned()));
        counter.linkage = Linkage::exported("Counter".into());

        let opts = Opts::default()
            .with_discover_chunks(DiscoverChunks::Auto)
            .with_chunk_ext(ChunkExt::Mjs)
            .with_runtime(RuntimeDelivery::External {
                shim_module: "./mires_runtime.mjs".to_owned(),
            })
            .with_minify(crate::opts::MinifyMode::Off);
        let dcx = Sink::new();
        let _barrel = resolve_with_rsc_mode_and_specs(
            &dcx,
            &opts,
            &BTreeMap::new(),
            vec![
                imp_use_state,
                imp_zustand,
                pure_export,
                untagged_store,
                counter,
            ],
            "warn_app",
            Some(&out_path),
            crate::env::RscSplitMode::Auto,
            &empty_specs,
            &[],
        );
        assert_eq!(dcx.errors(), 0);
        let warnings = dcx.warning_messages();
        assert_eq!(
            warnings.len(),
            1,
            "expected exactly 1 warning: {warnings:?}"
        );
        let warn = &warnings[0];
        assert!(
            warn.contains("useStore")
                && warn.contains("zustand")
                && !warn.contains("formatGreeting")
                && !warn.contains("./mires_runtime.mjs")
                && warn.contains("#[js_export(client)]")
                && warn.contains("use-client = true")
                && !warn.contains("#[component(export, client)]"),
            "unexpected RSC split warning text: {warn}"
        );

        fs::remove_dir_all(&dir).unwrap();
    }
}
