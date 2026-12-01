//! Multi-chunk partitioning, attribute-discovered chunk resolution, and cross-chunk wiring.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use rcgjs_object::artifact::{ArtifactManifest, Entry, EntryRole};

use crate::diag::Sink;
use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::jsast;
use crate::opts::{DiscoverChunks, Modules, Opts};

use super::emit::{export_name_of, print_units_with_opts, root_identity, stub_missing, Unit};
use super::statics::{self, Placed};
use super::{layout, reach_from, report_zombies};

/// Whether attribute-discovered chunks are active for `opts` and `table`.
pub(crate) fn has_discovered_chunks(opts: &Opts, table: &BTreeMap<JsName, LinkItem>) -> bool {
    let discover = match opts.discover_chunks {
        DiscoverChunks::On => opts.modules == Modules::Esm,
        DiscoverChunks::Auto => opts.modules == Modules::Esm,
        DiscoverChunks::Off => false,
    };
    discover
        && table
            .values()
            .any(|item| item.linkage.exported && item.linkage.chunk.is_some())
}

/// Whether this link splits output into chunks (explicit `js-chunk` or attribute-discovered chunks).
pub(crate) fn is_chunked(opts: &Opts, table: &BTreeMap<JsName, LinkItem>) -> bool {
    !opts.chunks.is_empty() || has_discovered_chunks(opts, table)
}

/// Resolves effective chunks and roles by combining explicit `-Cllvm-args=js-chunk` flags with
/// attribute-discovered `Linkage::chunk` entries in `table`.
///
/// Returns `None` after reporting diagnostics if any chunk declaration is invalid or conflicting.
pub(super) fn resolve_effective_opts(
    dcx: &Sink,
    opts: &Opts,
    table: &BTreeMap<JsName, LinkItem>,
) -> Option<Opts> {
    let discover = match opts.discover_chunks {
        DiscoverChunks::On => {
            if opts.modules != Modules::Esm {
                dcx.err(
                    "`-Cllvm-args=js-discover-chunks=on` needs `-Cllvm-args=js-modules=esm`: a \
                     chunk imports what the other chunks hold, and a plain script cannot",
                );
                return None;
            }
            true
        }
        DiscoverChunks::Auto => opts.modules == Modules::Esm,
        DiscoverChunks::Off => false,
    };

    if !discover {
        return Some(opts.clone());
    }

    let mut chunks = opts.chunks.clone();
    let mut roles: BTreeMap<String, EntryRole> = opts.chunk_roles.iter().cloned().collect();
    let explicit_roles: BTreeSet<String> = opts
        .chunk_roles
        .iter()
        .map(|(name, _)| name.clone())
        .collect();
    let explicit_by_name: BTreeMap<String, String> = opts.chunks.iter().cloned().collect();
    let mut seen_pairs: BTreeSet<(String, String)> = opts.chunks.iter().cloned().collect();
    let mut discovered_roles: BTreeMap<String, (EntryRole, String)> = BTreeMap::new();

    let mut discovered: Vec<(&str, &str, EntryRole)> = table
        .values()
        .filter_map(|item| {
            if !item.linkage.exported {
                return None;
            }
            let chunk = item.linkage.chunk.as_ref()?;
            Some((chunk.name.as_str(), export_name_of(item), chunk.role))
        })
        .collect();
    discovered.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));

    let mut had_error = false;
    for (chunk_name, entry_name, role) in discovered {
        if chunk_name == opts.shared_chunk {
            dcx.err(format!(
                "the attribute-discovered chunk `{chunk_name}` (on `{entry_name}`) has the same \
                 name as the shared chunk; rename it or pass \
                 `-Cllvm-args=js-chunk-shared=<other name>`"
            ));
            had_error = true;
            continue;
        }
        if let Some(existing_entry) = explicit_by_name.get(chunk_name) {
            if existing_entry == entry_name {
                roles.entry(chunk_name.to_owned()).or_insert(role);
            } else {
                dcx.err(format!(
                    "chunk `{chunk_name}` is pinned to `{existing_entry}` by \
                     `-Cllvm-args=js-chunk`, conflicting with attribute-discovered chunk \
                     `{chunk_name}` on `{entry_name}`"
                ));
                had_error = true;
            }
            continue;
        }
        if let Some((prev_role, prev_entry)) = discovered_roles.get(chunk_name) {
            if *prev_role != role && !explicit_roles.contains(chunk_name) {
                dcx.err(format!(
                    "attribute-discovered chunk `{chunk_name}` has conflicting roles: \
                     `{prev_entry}` declares `{}` while `{entry_name}` declares `{}`",
                    prev_role.as_str(),
                    role.as_str(),
                ));
                had_error = true;
                continue;
            }
        } else {
            discovered_roles.insert(chunk_name.to_owned(), (role, entry_name.to_owned()));
        }
        if seen_pairs.insert((chunk_name.to_owned(), entry_name.to_owned())) {
            chunks.push((chunk_name.to_owned(), entry_name.to_owned()));
        }
        roles.entry(chunk_name.to_owned()).or_insert(role);
    }

    if had_error {
        return None;
    }

    let mut effective = opts.clone();
    effective.chunks = chunks;
    effective.chunk_roles = roles.into_iter().collect();
    Some(effective)
}

pub(super) fn validate_split_output(dcx: &Sink, opts: &Opts, path: Option<&Path>) -> bool {
    if path.is_some_and(|path| {
        let name = path.file_name().and_then(|name| name.to_str());
        opts.chunks
            .iter()
            .any(|(chunk, _)| name == Some(format!("{chunk}.js").as_str()))
            || name == Some(format!("{}.js", opts.shared_chunk).as_str())
    }) {
        dcx.err(
            "the unsplit output path collides with an emitted chunk; choose a different output name",
        );
        return false;
    }
    if opts.optimization_report.is_some() {
        dcx.err(
            "`js-opt-report` cannot be combined with `js-chunk` until reports account for each \
             emitted chunk",
        );
    }
    true
}

/// One requested chunk and what its entry points reach.
struct ChunkPlan<'a> {
    /// The name the chunk is requested, written and served under.
    name: &'a str,
    /// The items the chunk exists to hold, none of which are moved into the shared chunk.
    roots: Vec<&'a JsName>,
    /// Every item the entry points reach, and which item first reached each one.
    reachable: Vec<JsName>,
    parents: HashMap<JsName, JsName>,
}

/// Writes one file per requested chunk beside `path`, plus the shared chunk when two chunks reach
/// a common item.
///
/// # How the split is decided
///
/// Reachability is already a pure walk over the item table, so a chunk is one more walk from one
/// more root. Every name reached that way gets exactly one owner:
///
/// 1. a name that is some chunk's entry point belongs to that chunk, so `<name>.js` always exports
///    the entry the caller asked it for;
/// 2. a name only one chunk reaches belongs to that chunk;
/// 3. a name two or more chunks reach belongs to the shared chunk;
/// 4. an [`ItemKind::Import`] is the exception: it is replicated into every chunk that reaches it
///    rather than owned by one. An import *declares* a binding the module has to have, so moving
///    one into the shared chunk would leave a chunk calling `__rt.foo(..)` with no `__rt`.
///
/// A chunk then imports every name its own items mention that another chunk owns, and the owner
/// exports it. The shared chunk is closed under references, because everything an item two chunks
/// reach can reach is also reached by both, so it never imports from a chunk and the module graph
/// has no cycles.
///
/// The file the compiler was asked for is written as it always was: a split is an *extra*
/// emission, which is what keeps `--emit=obj` runnable and leaves an unsplit build untouched.
pub(super) fn write_chunks(
    dcx: &Sink,
    opts: &Opts,
    sources: &BTreeMap<String, String>,
    table: &BTreeMap<JsName, LinkItem>,
    path: &Path,
    deployment: &mut ArtifactManifest,
    wide_byte_views: bool,
) {
    let mut grouped: Vec<(&str, Vec<&JsName>)> = Vec::new();
    let mut chunk_indices: HashMap<&str, usize> = HashMap::new();
    let mut missing = false;
    for (name, entry) in &opts.chunks {
        let Some(root) = entry_item(table, entry) else {
            dcx.err(format!(
                "`-Cllvm-args=js-chunk={name}:{entry}` names no item in this program; the entry \
                 point of a chunk is an exported item's name, spelled exactly"
            ));
            missing = true;
            continue;
        };
        if let Some(&idx) = chunk_indices.get(name.as_str()) {
            if !grouped[idx].1.contains(&root) {
                grouped[idx].1.push(root);
            }
        } else {
            chunk_indices.insert(name.as_str(), grouped.len());
            grouped.push((name.as_str(), vec![root]));
        }
    }
    if missing {
        return;
    }

    let mut plans: Vec<ChunkPlan<'_>> = Vec::with_capacity(grouped.len());
    for (name, roots) in grouped {
        let owned_roots: Vec<JsName> = roots.iter().map(|r| (*r).clone()).collect();
        let (reachable, parents) = reach_from(table, &owned_roots);
        plans.push(ChunkPlan {
            name,
            roots,
            reachable,
            parents,
        });
    }

    // Rule 1 comes last so that an entry another chunk also reaches stays in its own chunk; the
    // chunk that reaches it then imports it, like any other name it does not own.
    let shared = plans.len();
    let mut owner: BTreeMap<&JsName, usize> = BTreeMap::new();
    for (index, plan) in plans.iter().enumerate() {
        for name in &plan.reachable {
            let Some((name, item)) = table.get_key_value(name) else {
                continue;
            };
            if item.kind == ItemKind::Import {
                continue;
            }
            owner
                .entry(name)
                .and_modify(|at| *at = if *at == index { index } else { shared })
                .or_insert(index);
        }
    }
    for (index, plan) in plans.iter().enumerate() {
        for &root in &plan.roots {
            owner.insert(root, index);
        }
    }

    // Zombies once each, reported by the first chunk that reaches the item, so that the chain
    // walks back to an entry point the caller asked for.
    let mut reported = BTreeSet::new();
    for plan in &plans {
        report_zombies(
            dcx,
            table,
            &plan.reachable,
            &plan.parents,
            Some(plan.name),
            &mut reported,
        );
    }

    let mut names: Vec<Vec<JsName>> = vec![Vec::new(); shared + 1];
    for (name, at) in &owner {
        names[*at].push((*name).clone());
    }
    // The owned names decide what the unit holds; the imports it reaches come with them, because
    // an import belongs to every unit that mentions what it binds. They carry no references of
    // their own, so nothing below has to tell them apart from what the unit owns.
    for (at, owned) in names.iter_mut().enumerate() {
        owned.extend(replicated_imports(table, &owner, at));
    }

    // Every unit's cross-file imports, and every unit's extra exports, in one pass over the
    // references of the items each unit owns.
    let mut imported: Vec<BTreeMap<usize, BTreeSet<&str>>> = vec![BTreeMap::new(); shared + 1];
    let mut exported: Vec<BTreeSet<&str>> = vec![BTreeSet::new(); shared + 1];
    for (at, owned) in names.iter().enumerate() {
        for name in owned {
            let Some(item) = table.get(name) else {
                continue;
            };
            for referenced in &item.refs {
                let Some(&from) = owner.get(referenced) else {
                    continue;
                };
                if from == at {
                    continue;
                }
                let name = table
                    .get_key_value(referenced)
                    .map_or(referenced.as_str(), |(name, _)| name.as_str());
                imported[at].entry(from).or_default().insert(name);
                exported[from].insert(name);
            }
        }
    }

    let label = |at: usize| match at == shared {
        true => opts.shared_chunk.as_str(),
        false => plans[at].name,
    };
    // No module level initializer may read a binding around a cycle of chunk imports, which only
    // a `static` named as an entry point can create (`link/statics.rs`). A cycle of statics split
    // that way is reported first, in its own words.
    let errors = dcx.errors();
    statics::split_cycles(dcx, table, &owner, |at| label(at).to_owned());
    if dcx.errors() == errors {
        statics::evaluation_cycles(dcx, table, &names, &owner, &imported, |at| {
            label(at).to_owned()
        });
    }

    // Each unit's bindings in initialization order, over the names it owns and only those: a
    // binding another unit owns arrives through the `import` above it, and placing it here as well
    // would declare one name twice, a `SyntaxError` before the module runs. A cycle of statics is
    // always owned by one unit, and is initialized in two steps there (`link/statics.rs`).
    let placed: Vec<Vec<Placed<'_>>> = names.iter().map(|owned| layout(table, owned)).collect();
    let cycles: Vec<Vec<Vec<LinkItem>>> = placed
        .iter()
        .map(|placed| statics::initialize_cycles(dcx, placed))
        .collect();

    let chunk_ext = opts.chunk_ext.js_ext();
    // The synthesized imports and the stubs are owned here, because a unit borrows its items.
    let crossings: Vec<Vec<LinkItem>> = imported
        .iter()
        .map(|from| {
            from.iter()
                .map(|(at, names)| cross_chunk_import(label(*at), chunk_ext, names, opts))
                .collect()
        })
        .collect();
    let stubs: Vec<Vec<LinkItem>> = names
        .iter()
        .map(|owned| stub_missing(table, owned))
        .collect();

    let mut units = Vec::with_capacity(shared + 1);
    for (at, owned) in names.iter().enumerate() {
        // The shared chunk is written only when there is something to share: its absence is how
        // mires-build reads "two chunks had nothing in common".
        if at == shared && owned.is_empty() {
            continue;
        }
        let mut items = statics::print_order(&placed[at], &cycles[at]);
        items.splice(0..0, crossings[at].iter());
        items.extend(stubs[at].iter());
        units.push(Unit {
            label: label(at).to_owned(),
            path: Some(path.with_file_name(format!("{}.{chunk_ext}", label(at)))),
            items,
            exports: exported[at].clone(),
            entry: if opts.chunk_registry {
                plans
                    .get(at)
                    .and_then(|plan| plan.roots.first().map(|root| root.as_str()))
            } else {
                None
            },
        });
    }

    for (unit, printed) in units.iter().zip(print_units_with_opts(
        dcx,
        opts,
        sources,
        &units,
        wide_byte_views,
    )) {
        let Some(path) = &unit.path else { continue };
        if let Err(err) = fs::write(path, printed.text.as_bytes()) {
            dcx.err(format!("error writing `{}`: {err}", path.display()));
        }
        deployment.artifacts.extend(printed.artifacts);
        let roots: BTreeMap<String, String> = plans
            .iter()
            .find(|plan| plan.name == unit.label)
            .map(|plan| {
                plan.roots
                    .iter()
                    .filter_map(|&root| {
                        table
                            .get(root)
                            .map(|item| (item.name.to_string(), root_identity(item)))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let role = if unit.label == opts.shared_chunk {
            EntryRole::Shared
        } else {
            opts.chunk_roles
                .iter()
                .find(|(name, _)| *name == unit.label)
                .map(|(_, role)| *role)
                .unwrap_or(EntryRole::Main)
        };
        let Some(file_name) = path.file_name() else {
            dcx.err(format!(
                "chunk output `{}` has no file name",
                path.display()
            ));
            continue;
        };
        deployment.entries.insert(
            unit.label.clone(),
            Entry {
                role,
                program: file_name.to_string_lossy().into_owned(),
                roots,
            },
        );
    }
}

/// The item a `js-chunk=<name>:<entry>` names, by the exact spelling the caller used.
///
/// An exported item's JavaScript name *is* its symbol name (see `naming.rs`), so the usual case is
/// a direct hit. The fallback covers an item whose emitted name and fixed name differ.
fn entry_item<'a>(table: &'a BTreeMap<JsName, LinkItem>, entry: &str) -> Option<&'a JsName> {
    if let Some((name, _)) = table.get_key_value(entry) {
        return Some(name);
    }
    table
        .iter()
        .find(|(_, item)| item.linkage.fixed_name.as_deref() == Some(entry))
        .map(|(name, _)| name)
}

/// The `import { .. } from "./<chunk>.js"` one chunk reaches another chunk's items through.
///
/// The specifier is **relative**, and deliberately: every chunk is published into one directory, so
/// a sibling path is correct wherever the files are served from and needs no import map entry to
/// resolve. The bare chunk name would need one, and the prefix that map is written with belongs to
/// the build tool rather than to the compiler, which never learns it.
///
/// The names are the items' own long ones. The item rename is a text pass that runs over this
/// declaration like any other, so both ends of the import come out spelled the same way.
fn cross_chunk_import(chunk: &str, ext: &str, names: &BTreeSet<&str>, opts: &Opts) -> LinkItem {
    let source = format!("./{chunk}.{ext}");
    let named: Vec<(String, String)> = names
        .iter()
        .map(|name| ((*name).to_owned(), (*name).to_owned()))
        .collect();
    let decl = jsast::import_named(named, source.clone());
    let style = match opts.minify.is_enabled() {
        true => jsast::Style::Compact,
        false => jsast::Style::Readable,
    };
    LinkItem {
        name: JsName::new(format!("$chunk${chunk}")),
        kind: ItemKind::Import,
        js: jsast::program_to_string_with_str_repr(
            std::slice::from_ref(&decl),
            style,
            opts.ecma_target,
            opts.str_repr,
        ),
        refs: Default::default(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: source,
        crate_name: "generated".to_owned(),
        order: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

/// The import declarations the unit at `at` needs, which belong to every unit that reaches them.
///
/// An import is not owned by one chunk (see [`write_chunks`]), so it is picked up here from the
/// references of the items the unit does own.
fn replicated_imports(
    table: &BTreeMap<JsName, LinkItem>,
    owner: &BTreeMap<&JsName, usize>,
    at: usize,
) -> BTreeSet<JsName> {
    let mut wanted: BTreeSet<JsName> = BTreeSet::new();
    for (name, _) in owner.iter().filter(|(_, owned)| **owned == at) {
        let Some(item) = table.get(*name) else {
            continue;
        };
        for referenced in &item.refs {
            if table
                .get(referenced)
                .is_some_and(|item| item.kind == ItemKind::Import)
            {
                wanted.insert(referenced.clone());
            }
        }
        if item.linkage.exported
            && matches!(
                rcgjs_object::dts::parse_class_export(export_name_of(item)),
                Some((_, rcgjs_object::dts::ClassExportOp::Drop))
            )
        {
            let shim = JsName::new(super::SHIM_NAMESPACE.to_owned());
            if table
                .get(&shim)
                .is_some_and(|item| item.kind == ItemKind::Import)
            {
                wanted.insert(shim);
            }
        }
    }
    wanted
}

/// Registers a chunk's entry so an ES2018 loader can fetch it with a module script element.
///
/// Dynamic `import()` is ES2020 syntax. A module script still executes ordinary ES2018 module
/// syntax, and this shared map gives its loader the entry value after the script's load event.
pub(super) fn chunk_registration(
    opts: &Opts,
    unit: &Unit<'_>,
    renames: &BTreeMap<String, String>,
) -> String {
    let Some(entry) = unit.entry else {
        return String::new();
    };
    let entry = renames.get(entry).map_or(entry, String::as_str);
    let registry = || jsast::member(jsast::id("globalThis"), "__rcgjsChunks");
    let registry = jsast::binary(
        jsast::BinOp::Or,
        registry(),
        jsast::assign(registry(), jsast::new(jsast::id("Map"), Vec::new())),
    );
    let register = jsast::call(
        jsast::member(registry, "set"),
        vec![jsast::string(&unit.label), jsast::id(entry)],
    );
    let style = match opts.minify.is_enabled() {
        true => jsast::Style::Compact,
        false => jsast::Style::Readable,
    };
    jsast::program_to_string_styled_for_target(
        &[jsast::expr_stmt(register)],
        style,
        opts.ecma_target,
    )
}
