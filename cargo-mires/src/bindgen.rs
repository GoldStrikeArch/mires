//! `cargo mires bindgen` — generate idiomatic `mires` `js_bindings!` / `#[js_interface]`
//! declarations from a TypeScript `.d.ts` file, package directory, or bare npm package specifier.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use mires_bindgen::{generate_from_file, resolve_entry_point_in, BindgenOptions, ResolvedEntry};
use mires_config::SafeRelPath;

use crate::add::toml_doc::{PathNodeKind, TomlDoc};
use crate::cli::{BindgenCliOptions, BindgenTarget};
use crate::error::{io_err, MiresError, Result};
use crate::metadata::{self, BindgenMetadata, JsRootDiscovery, JsRootQuery, ResolvedJsRoot};
use crate::toolchain;

/// Execute `cargo mires bindgen <INPUT> [OPTIONS]` or `cargo mires bindgen --sync`.
pub fn run_bindgen(opts: &BindgenCliOptions) -> Result<()> {
    let cwd = std::env::current_dir().ok();
    run_bindgen_with_cwd(opts, cwd.as_deref())
}

fn run_bindgen_with_cwd(opts: &BindgenCliOptions, cwd: Option<&Path>) -> Result<()> {
    if opts.sync {
        return run_bindgen_sync(opts, cwd);
    }
    run_bindgen_single(opts, cwd)
}

fn run_bindgen_sync(opts: &BindgenCliOptions, cwd: Option<&Path>) -> Result<()> {
    let bindgen_meta =
        metadata::load_bindgen_metadata(opts.manifest_path.as_deref(), opts.package.as_deref())?;
    if bindgen_meta.entries.is_empty() {
        return Err(MiresError::Config(
            "no `[package.metadata.mires.bindgen]` entries found in `Cargo.toml`; declare entries such as:\n\n[package.metadata.mires.bindgen.\"src/bindings/chart.rs\"]\npackage = \"chart.js\""
                .to_owned(),
        ));
    }

    let mut count = 0usize;
    for (rel_out, entry) in bindgen_meta.entries {
        let entry_meta_js_dir = entry
            .js_dir
            .as_deref()
            .map(|raw| metadata::resolve_relative_dir(&bindgen_meta.manifest_dir, Path::new(raw)));
        let resolved_js_root = metadata::resolve_js_root(JsRootQuery {
            cli_js_dir: opts.js_dir.as_deref(),
            metadata_js_dir: entry_meta_js_dir
                .as_deref()
                .or(bindgen_meta.js_dir.as_deref()),
            manifest_dir: Some(&bindgen_meta.manifest_dir),
            cwd,
            discovery: JsRootDiscovery::UpwardToGit,
        })?;
        let search_roots =
            build_sync_search_roots(resolved_js_root.as_ref(), &bindgen_meta.manifest_dir, cwd);
        let js_root_path = resolved_js_root.as_ref().map(|r| r.path.as_path());

        let out_path = join_manifest_relative(&bindgen_meta.manifest_dir, &rel_out);
        let target = if entry.global {
            BindgenTarget::Global
        } else if let Some(module) = entry.module {
            BindgenTarget::Module(module)
        } else {
            BindgenTarget::Auto
        };
        let entry_opts = BindgenCliOptions {
            input: entry.package,
            output: Some(out_path),
            target,
            include: if !entry.include.is_empty() {
                entry.include
            } else {
                opts.include.clone()
            },
            use_mires_web: entry.use_mires_web || opts.use_mires_web,
            use_mires_react: entry.react || opts.use_mires_react,
            no_header: entry.no_header || opts.no_header,
            no_follow: entry.no_follow || opts.no_follow,
            strict: entry.strict || opts.strict,
            check: opts.check,
            sync: false,
            save: false,
            manifest_path: opts.manifest_path.clone(),
            package: opts.package.clone(),
            js_dir: opts.js_dir.clone(),
            ts_resolve: opts.ts_resolve.or(entry.ts_resolve),
        };
        let _resolved = run_bindgen_resolved(&entry_opts, &search_roots, js_root_path)?;
        count += 1;
    }

    if opts.check {
        eprintln!("bindgen --sync --check: all {count} declared binding file(s) are up to date");
    } else {
        eprintln!("bindgen --sync: regenerated {count} declared binding file(s)");
    }
    Ok(())
}

fn push_unique_root(roots: &mut Vec<PathBuf>, dir: &Path) {
    if !roots.iter().any(|existing| existing == dir) {
        roots.push(dir.to_path_buf());
    }
}

fn build_sync_search_roots(
    js_root: Option<&ResolvedJsRoot>,
    manifest_dir: &Path,
    cwd: Option<&Path>,
) -> Vec<PathBuf> {
    let mut roots = Vec::with_capacity(3);
    if let Some(root) = js_root.filter(|r| r.is_explicit()) {
        push_unique_root(&mut roots, &root.path);
    }
    push_unique_root(&mut roots, manifest_dir);
    if let Some(dir) = cwd {
        push_unique_root(&mut roots, dir);
    }
    if let Some(root) = js_root.filter(|r| !r.is_explicit()) {
        push_unique_root(&mut roots, &root.path);
    }
    roots
}

fn build_single_search_roots(
    js_root: Option<&ResolvedJsRoot>,
    cwd: Option<&Path>,
    manifest_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let mut roots = Vec::with_capacity(3);
    if let Some(root) = js_root.filter(|r| r.is_explicit()) {
        push_unique_root(&mut roots, &root.path);
    }
    if let Some(dir) = cwd {
        push_unique_root(&mut roots, dir);
    }
    if let Some(dir) = manifest_dir {
        push_unique_root(&mut roots, dir);
    }
    if let Some(root) = js_root.filter(|r| !r.is_explicit()) {
        push_unique_root(&mut roots, &root.path);
    }
    if roots.is_empty() {
        roots.push(PathBuf::from("."));
    }
    roots
}

fn find_nearby_mires_manifest(start: &Path) -> Option<PathBuf> {
    for ancestor in start.ancestors() {
        let candidate = ancestor.join("Cargo.toml");
        if candidate.is_file() {
            if toolchain::is_source_checkout(ancestor) {
                return None;
            }
            if let Ok(raw) = fs::read_to_string(&candidate) {
                if raw.contains("metadata.mires")
                    || raw.contains("js-dir")
                    || raw.contains("js_dir")
                    || raw.contains("[workspace]")
                {
                    return Some(candidate);
                }
            }
            return None;
        }
        if ancestor.join(".git").exists() {
            break;
        }
    }
    None
}

fn discover_nearby_bindgen_metadata(
    opts: &BindgenCliOptions,
    cwd: Option<&Path>,
) -> Result<Option<BindgenMetadata>> {
    if opts.manifest_path.is_some() || opts.package.is_some() {
        return metadata::load_bindgen_metadata(
            opts.manifest_path.as_deref(),
            opts.package.as_deref(),
        )
        .map(Some);
    }
    let Some(cwd_dir) = cwd else {
        return Ok(None);
    };
    let Some(manifest_path) = find_nearby_mires_manifest(cwd_dir) else {
        return Ok(None);
    };
    metadata::try_load_bindgen_metadata(Some(&manifest_path), None, Some(cwd_dir))
}

fn join_manifest_relative(manifest_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    let mut out = manifest_dir.to_path_buf();
    for segment in raw.split(['/', '\\']) {
        if !segment.is_empty() && segment != "." {
            out.push(segment);
        }
    }
    out
}

/// Resolve local (outside `node_modules/`) source paths referenced by `[package.metadata.mires.bindgen]`
/// entries for a manifest so `cargo mires watch` can auto-sync bindings when local bridges change.
pub(crate) fn resolve_local_bindgen_inputs(
    manifest_path: &Path,
    package: Option<&str>,
    cwd: Option<&Path>,
) -> BTreeSet<PathBuf> {
    let Ok(Some(bindgen_meta)) =
        metadata::try_load_bindgen_metadata(Some(manifest_path), package, cwd)
    else {
        return BTreeSet::new();
    };
    if bindgen_meta.entries.is_empty() {
        return BTreeSet::new();
    }
    let mut local_inputs = BTreeSet::new();
    for entry in bindgen_meta.entries.values() {
        let entry_meta_js_dir = entry
            .js_dir
            .as_deref()
            .map(|raw| metadata::resolve_relative_dir(&bindgen_meta.manifest_dir, Path::new(raw)));
        let resolved_js_root = metadata::resolve_js_root(JsRootQuery {
            cli_js_dir: None,
            metadata_js_dir: entry_meta_js_dir
                .as_deref()
                .or(bindgen_meta.js_dir.as_deref()),
            manifest_dir: Some(&bindgen_meta.manifest_dir),
            cwd,
            discovery: JsRootDiscovery::UpwardToGit,
        })
        .ok()
        .flatten();
        let search_roots =
            build_sync_search_roots(resolved_js_root.as_ref(), &bindgen_meta.manifest_dir, cwd);
        let root_refs: Vec<&Path> = search_roots.iter().map(PathBuf::as_path).collect();
        if let Ok(resolved) = resolve_entry_point_in(&entry.package, &root_refs) {
            if !path_is_in_node_modules(&resolved.dts_path) {
                local_inputs.insert(lexically_normalize(&resolved.dts_path));
            }
        }
    }
    local_inputs
}

fn path_is_in_node_modules(path: &Path) -> bool {
    path.components()
        .any(|c| matches!(c, Component::Normal(seg) if seg == "node_modules"))
}

fn run_bindgen_single(opts: &BindgenCliOptions, cwd: Option<&Path>) -> Result<()> {
    if opts.save {
        if opts.check {
            return Err(MiresError::Cli(
                "`bindgen --save` cannot be combined with `--check`".to_owned(),
            ));
        }
        if opts.output.is_none() {
            return Err(MiresError::Cli(
                "`bindgen --save` requires `-o` / `--out <PATH>` so the target path can be saved to `Cargo.toml`"
                    .to_owned(),
            ));
        }
    }

    let nearby_meta = discover_nearby_bindgen_metadata(opts, cwd)?;
    let manifest_dir = nearby_meta.as_ref().map(|m| m.manifest_dir.as_path());
    let metadata_js_dir = nearby_meta.as_ref().and_then(|m| m.js_dir.as_deref());

    let resolved_js_root = metadata::resolve_js_root(JsRootQuery {
        cli_js_dir: opts.js_dir.as_deref(),
        metadata_js_dir,
        manifest_dir,
        cwd,
        discovery: JsRootDiscovery::UpwardToGit,
    })?;
    let search_roots = build_single_search_roots(resolved_js_root.as_ref(), cwd, manifest_dir);
    let js_root_path = resolved_js_root.as_ref().map(|r| r.path.as_path());

    let mut effective_opts = opts.clone();
    if let Some(out_path) = opts.output.as_deref() {
        effective_opts.output = Some(resolve_against_cwd(out_path, cwd));
    }

    // Fail closed before generating/writing if `--save` cannot locate a valid crate `Cargo.toml`
    // or `-o` resolves outside the crate root.
    let save_plan = if effective_opts.save {
        let abs_out = effective_opts.output.as_deref().ok_or_else(|| {
            MiresError::Cli("`bindgen --save` requires `-o` / `--out <PATH>`".to_owned())
        })?;
        let manifest_path = find_target_manifest_for_save(&effective_opts, abs_out, cwd)?;
        let target_manifest_dir = manifest_path
            .parent()
            .ok_or_else(|| {
                MiresError::Config(format!(
                    "manifest path `{}` has no parent directory",
                    manifest_path.display()
                ))
            })?
            .to_path_buf();
        let rel_out = compute_saved_rel_output(&target_manifest_dir, abs_out)?;
        Some((manifest_path, target_manifest_dir, rel_out))
    } else {
        None
    };

    let resolved_entry = run_bindgen_resolved(&effective_opts, &search_roots, js_root_path)?;

    if let Some((manifest_path, target_manifest_dir, rel_out)) = save_plan {
        let package_spec = compute_saved_package_spec(
            &effective_opts,
            &resolved_entry.dts_path,
            &target_manifest_dir,
        );
        let saved_js_dir = effective_opts
            .js_dir
            .as_deref()
            .and_then(|raw| compute_saved_js_dir(raw, cwd, &target_manifest_dir));
        save_bindgen_entry_to_manifest(
            &manifest_path,
            &rel_out,
            &package_spec,
            saved_js_dir.as_deref(),
            &effective_opts,
        )?;
    }

    Ok(())
}

fn run_bindgen_resolved(
    opts: &BindgenCliOptions,
    search_roots: &[PathBuf],
    js_root: Option<&Path>,
) -> Result<ResolvedEntry> {
    let root_refs: Vec<&Path> = search_roots.iter().map(PathBuf::as_path).collect();
    let entry = resolve_entry_point_in(&opts.input, &root_refs)
        .map_err(|err| MiresError::Cli(format!("bindgen failed: {err}")))?;

    let module = match &opts.target {
        BindgenTarget::Global => None,
        BindgenTarget::Module(spec) => Some(spec.clone()),
        BindgenTarget::Auto => entry.inferred_module.clone(),
    };

    let source_name = entry
        .dts_path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned);

    if opts.ts_resolve == Some(true) && opts.no_follow {
        return Err(MiresError::Cli(
            "`--ts-resolve` requires following imports, remove `--no-follow`".to_owned(),
        ));
    }
    let output = generate_from_file(
        &entry.dts_path,
        &BindgenOptions {
            module: module.clone(),
            include: opts.include.clone(),
            use_mires_web: opts.use_mires_web,
            use_mires_react: opts.use_mires_react,
            emit_header: !opts.no_header,
            source_name,
            follow_imports: !opts.no_follow,
            ts_resolve: opts.ts_resolve.unwrap_or(true),
            js_root: js_root.map(Path::to_path_buf),
        },
    )
    .map_err(|err| MiresError::Cli(format!("bindgen failed: {err}")))?;

    if let Some(ref reason) = output.ts_fallback {
        if opts.ts_resolve == Some(true) {
            return Err(MiresError::Cli(format!(
                "bindgen --ts-resolve failed for `{}`: {reason}",
                opts.input
            )));
        }
        eprintln!(
            "note: using the Rust resolver for `{}`: {reason}",
            opts.input
        );
    }
    for warning in &output.warnings {
        eprintln!("warning: {warning}");
    }

    validate_bindgen_output(opts, &entry.dts_path, &output)?;

    if opts.strict {
        validate_strict_bindgen(&opts.input, &output)?;
    }

    if opts.check {
        check_bindgen_output(opts.output.as_deref(), &output.code)?;
        return Ok(entry);
    }

    emit_bindgen_output(opts, module.as_deref(), &output)?;
    Ok(entry)
}

fn format_resolver_note(opts: &BindgenCliOptions, output: &mires_bindgen::BindgenOutput) -> String {
    if let Some(ref reason) = output.ts_fallback {
        format!("used Rust resolver after TypeScript fallback: {reason}")
    } else if opts.no_follow {
        "used single-file Rust resolver (`--no-follow`)".to_owned()
    } else if opts.ts_resolve == Some(false) {
        "used Rust resolver (`--no-ts-resolve`)".to_owned()
    } else {
        "used TypeScript resolver".to_owned()
    }
}

fn validate_bindgen_output(
    opts: &BindgenCliOptions,
    entry_path: &Path,
    output: &mires_bindgen::BindgenOutput,
) -> Result<()> {
    let total_emitted = output.stats.total_emitted();
    let resolver_note = format_resolver_note(opts, output);

    if !output.unmatched_includes.is_empty() {
        let missing = output
            .unmatched_includes
            .iter()
            .map(|name| format!("`{name}`"))
            .collect::<Vec<_>>()
            .join(", ");
        if total_emitted == 0 {
            return Err(MiresError::Cli(format!(
                "bindgen failed for `{}`: requested `--include` target(s) {missing} were not found \
                 in `{}` (generated 0 declarations; {resolver_note})",
                opts.input,
                entry_path.display(),
            )));
        }
        return Err(MiresError::Cli(format!(
            "bindgen failed for `{}`: requested `--include` target(s) {missing} were not found \
             in `{}` ({resolver_note})",
            opts.input,
            entry_path.display(),
        )));
    }

    if total_emitted == 0 {
        if !opts.include.is_empty() {
            let requested = opts
                .include
                .iter()
                .map(|name| format!("`{name}`"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(MiresError::Cli(format!(
                "bindgen failed for `{}`: generated 0 declarations for `--include` {requested} \
                 from `{}` ({resolver_note})",
                opts.input,
                entry_path.display(),
            )));
        }
        return Err(MiresError::Cli(format!(
            "bindgen failed for `{}`: no exportable declarations found in `{}` ({resolver_note})",
            opts.input,
            entry_path.display(),
        )));
    }

    Ok(())
}

fn validate_strict_bindgen(input: &str, output: &mires_bindgen::BindgenOutput) -> Result<()> {
    let total_emitted = output.stats.total_emitted();

    let mut reasons = Vec::new();
    if total_emitted == 0 {
        reasons.push("generated 0 declarations".to_owned());
    }
    if !output.warnings.is_empty() {
        reasons.push(format!("{} warning(s) emitted", output.warnings.len()));
    }
    if output.stats.degraded_types > 0 {
        reasons.push(format!(
            "{} type(s) degraded to `JsValue`",
            output.stats.degraded_types
        ));
    }
    if !reasons.is_empty() {
        return Err(MiresError::Cli(format!(
            "bindgen --strict failed for `{input}`: {}",
            reasons.join(", ")
        )));
    }
    Ok(())
}

fn check_bindgen_output(out_path: Option<&Path>, generated_code: &str) -> Result<()> {
    let Some(out_path) = out_path else {
        return Err(MiresError::Cli(
            "`cargo mires bindgen --check` requires `-o <PATH>` to compare against".to_owned(),
        ));
    };
    let existing = fs::read_to_string(out_path).map_err(|e| {
        MiresError::Cli(format!(
            "bindgen --check failed: `{}` is missing or unreadable ({e}); re-run without `--check` to generate it",
            out_path.display()
        ))
    })?;
    if normalize_lf(&existing) != normalize_lf(generated_code) {
        return Err(MiresError::Cli(format!(
            "bindgen --check failed: `{}` is out of date; re-run `cargo mires bindgen` without `--check` to update it",
            out_path.display()
        )));
    }
    eprintln!("bindgen --check: `{}` is up to date", out_path.display());
    Ok(())
}

fn emit_bindgen_output(
    opts: &BindgenCliOptions,
    module: Option<&str>,
    output: &mires_bindgen::BindgenOutput,
) -> Result<()> {
    if let Some(out_path) = &opts.output {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    io_err(
                        format!("failed to create directory `{}`", parent.display()),
                        e,
                    )
                })?;
            }
        }
        fs::write(out_path, &output.code)
            .map_err(|e| io_err(format!("failed to write `{}`", out_path.display()), e))?;
        let target_desc = module.unwrap_or("global");
        let s = &output.stats;
        if opts.use_mires_react || s.components > 0 {
            eprintln!(
                "Generated `{}` (module={target_desc}: {} component(s), {} class(es), {} interface(s), {} fn(s), {} const(s), {} type(s), {} enum(s))",
                out_path.display(),
                s.components,
                s.classes,
                s.interfaces,
                s.functions,
                s.constants,
                s.type_aliases,
                s.enums,
            );
        } else {
            eprintln!(
                "Generated `{}` (module={target_desc}: {} class(es), {} interface(s), {} fn(s), {} const(s), {} type(s), {} enum(s))",
                out_path.display(),
                s.classes,
                s.interfaces,
                s.functions,
                s.constants,
                s.type_aliases,
                s.enums,
            );
        }
    } else {
        print!("{}", output.code);
    }

    Ok(())
}

fn normalize_lf(s: &str) -> String {
    s.replace("\r\n", "\n")
}

fn resolve_against_cwd(path: &Path, cwd: Option<&Path>) -> PathBuf {
    if path.is_absolute() {
        lexically_normalize(path)
    } else if let Some(dir) = cwd {
        lexically_normalize(&dir.join(path))
    } else {
        lexically_normalize(path)
    }
}

fn lexically_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !out.is_absolute() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn canonicalize_with_tail(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    let norm = lexically_normalize(path);
    let mut missing_tail = Vec::new();
    let mut cur = norm.as_path();
    while let Some(name) = cur.file_name() {
        missing_tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            break;
        };
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            let mut full = canon_parent;
            for seg in missing_tail.into_iter().rev() {
                full.push(seg);
            }
            return full;
        }
        cur = parent;
    }
    norm
}

fn find_target_manifest_for_save(
    opts: &BindgenCliOptions,
    abs_out: &Path,
    cwd: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(explicit) = &opts.manifest_path {
        let resolved = resolve_against_cwd(explicit, cwd);
        let raw = fs::read_to_string(&resolved).map_err(|err| {
            io_err(
                format!("bindgen --save failed to read `{}`", resolved.display()),
                err,
            )
        })?;
        if !toml_has_package_table(&raw) {
            return Err(MiresError::Config(format!(
                "bindgen --save requires a crate `Cargo.toml` with a `[package]` section (`{}` does not declare `[package]`)",
                resolved.display()
            )));
        }
        return Ok(resolved);
    }

    if let Some(pkg) = opts.package.as_deref() {
        let meta = metadata::load_bindgen_metadata(None, Some(pkg))?;
        return Ok(meta.manifest_dir.join("Cargo.toml"));
    }

    let mut search_starts: Vec<PathBuf> = Vec::new();
    if let Some(parent) = abs_out.parent().filter(|p| !p.as_os_str().is_empty()) {
        search_starts.push(parent.to_path_buf());
    }
    if let Some(dir) = cwd {
        if !search_starts.iter().any(|existing| existing == dir) {
            search_starts.push(dir.to_path_buf());
        }
    }

    for start in search_starts {
        for ancestor in start.ancestors() {
            let candidate = ancestor.join("Cargo.toml");
            if candidate.is_file() {
                if let Ok(raw) = fs::read_to_string(&candidate) {
                    if toml_has_package_table(&raw) {
                        return Ok(candidate);
                    }
                }
            }
            if ancestor.join(".git").exists() {
                break;
            }
        }
    }

    Err(MiresError::Config(
        "bindgen --save could not locate a crate `Cargo.toml` containing `[package]`; pass `--manifest-path <PATH>`"
            .to_owned(),
    ))
}

fn compute_saved_rel_output(manifest_dir: &Path, abs_out: &Path) -> Result<String> {
    let canon_dir = canonicalize_with_tail(manifest_dir);
    let canon_out = canonicalize_with_tail(abs_out);
    let stripped = canon_out.strip_prefix(&canon_dir).map_err(|_| {
        MiresError::Config(format!(
            "bindgen --save requires `-o` (`{}`) to lie inside the crate directory `{}`",
            abs_out.display(),
            manifest_dir.display()
        ))
    })?;

    let mut parts = Vec::new();
    for comp in stripped.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_str().ok_or_else(|| {
                    MiresError::Config(format!(
                        "bindgen --save output path `{}` contains non-UTF-8 characters",
                        abs_out.display()
                    ))
                })?;
                parts.push(s);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(MiresError::Config(format!(
                    "bindgen --save output path `{}` must be a clean crate-relative path",
                    abs_out.display()
                )));
            }
        }
    }
    let posix = parts.join("/");
    let safe = SafeRelPath::parse(&posix).map_err(|err| {
        MiresError::Config(format!(
            "invalid bindgen --save output path `{posix}`: {err}"
        ))
    })?;
    Ok(safe.as_str().to_owned())
}

fn looks_like_explicit_fs_path(input: &str) -> bool {
    let trimmed = input.trim();
    trimmed.starts_with('.')
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.ends_with(".d.ts")
        || trimmed.ends_with(".d.mts")
        || trimmed.ends_with(".d.cts")
        || trimmed.ends_with(".tsx")
        || trimmed.ends_with(".ts")
        || trimmed.ends_with(".mts")
        || trimmed.ends_with(".cts")
        || (trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':')
}

fn compute_saved_package_spec(
    opts: &BindgenCliOptions,
    resolved_dts: &Path,
    manifest_dir: &Path,
) -> String {
    let trimmed = opts.input.trim();
    if path_is_in_node_modules(resolved_dts) && !looks_like_explicit_fs_path(trimmed) {
        return trimmed.to_owned();
    }
    let canon_dir = canonicalize_with_tail(manifest_dir);
    let canon_dts = canonicalize_with_tail(resolved_dts);
    if let Ok(rel) = canon_dts.strip_prefix(&canon_dir) {
        if let Some(posix) = path_to_posix(rel) {
            return posix;
        }
    }
    if let Some(diff) = diff_paths(&canon_dts, &canon_dir) {
        if let Some(posix) = path_to_posix(&diff) {
            return posix;
        }
    }
    trimmed.replace('\\', "/")
}

fn diff_paths(target: &Path, base: &Path) -> Option<PathBuf> {
    let target_comps: Vec<Component<'_>> = target.components().collect();
    let base_comps: Vec<Component<'_>> = base.components().collect();
    if target_comps.first() != base_comps.first() {
        return None;
    }
    let mut common = 0usize;
    while common < target_comps.len()
        && common < base_comps.len()
        && target_comps[common] == base_comps[common]
    {
        common += 1;
    }
    let mut out = PathBuf::new();
    for _ in common..base_comps.len() {
        out.push("..");
    }
    for comp in &target_comps[common..] {
        out.push(comp.as_os_str());
    }
    Some(out)
}

fn path_to_posix(path: &Path) -> Option<String> {
    let mut parts = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => parts.push(".."),
            Component::Normal(seg) => parts.push(seg.to_str()?),
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    (!parts.is_empty()).then(|| parts.join("/"))
}

fn escape_toml_basic_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn compute_saved_js_dir(
    raw_js_dir: &Path,
    cwd: Option<&Path>,
    manifest_dir: &Path,
) -> Option<String> {
    let abs_js_dir = resolve_against_cwd(raw_js_dir, cwd);
    let canon_manifest = canonicalize_with_tail(manifest_dir);
    let canon_js = canonicalize_with_tail(&abs_js_dir);
    if canon_js == canon_manifest {
        return Some(".".to_owned());
    }
    if let Some(rel) = diff_paths(&canon_js, &canon_manifest) {
        if let Some(posix) = path_to_posix(&rel) {
            return Some(posix);
        }
    }
    Some(abs_js_dir.to_string_lossy().replace('\\', "/"))
}

fn format_bindgen_toml_section(
    rel_out: &str,
    package_spec: &str,
    saved_js_dir: Option<&str>,
    opts: &BindgenCliOptions,
    nl: &str,
) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    let _ = write!(
        out,
        "[package.metadata.mires.bindgen.\"{}\"]{nl}",
        escape_toml_basic_str(rel_out)
    );
    let _ = write!(
        out,
        "package = \"{}\"{nl}",
        escape_toml_basic_str(package_spec)
    );
    if let Some(js_dir) = saved_js_dir {
        let _ = write!(out, "js-dir = \"{}\"{nl}", escape_toml_basic_str(js_dir));
    }
    match &opts.target {
        BindgenTarget::Module(spec) => {
            let _ = write!(out, "module = \"{}\"{nl}", escape_toml_basic_str(spec));
        }
        BindgenTarget::Global => {
            let _ = write!(out, "global = true{nl}");
        }
        BindgenTarget::Auto => {}
    }
    if opts.use_mires_react {
        let _ = write!(out, "react = true{nl}");
    }
    if opts.use_mires_web {
        let _ = write!(out, "use-mires-web = true{nl}");
    }
    if !opts.include.is_empty() {
        let rendered: Vec<String> = opts
            .include
            .iter()
            .map(|item| format!("\"{}\"", escape_toml_basic_str(item)))
            .collect();
        let _ = write!(out, "include = [{}]{nl}", rendered.join(", "));
    }
    if let Some(ts_res) = opts.ts_resolve {
        let _ = write!(out, "ts-resolve = {ts_res}{nl}");
    }
    if opts.no_follow {
        let _ = write!(out, "no-follow = true{nl}");
    }
    if opts.no_header {
        let _ = write!(out, "no-header = true{nl}");
    }
    if opts.strict {
        let _ = write!(out, "strict = true{nl}");
    }
    out
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum MultilineQuote {
    None,
    Basic,
    Literal,
}

#[derive(Clone, Debug)]
struct ScannedTableHeader {
    start_byte: usize,
    is_array: bool,
    segments: Vec<String>,
}

fn scan_toml_table_headers(src: &str) -> Vec<ScannedTableHeader> {
    let mut headers = Vec::new();
    let mut ml_state = MultilineQuote::None;
    let mut offset = 0usize;

    for raw_line in src.split_inclusive('\n') {
        let line_no_nl = raw_line.trim_end_matches(['\r', '\n']);
        if ml_state == MultilineQuote::None {
            if let Some((is_array, segments)) = parse_toml_header_line(line_no_nl) {
                headers.push(ScannedTableHeader {
                    start_byte: offset,
                    is_array,
                    segments,
                });
            }
        }
        ml_state = advance_multiline_quote_state(line_no_nl, ml_state);
        offset += raw_line.len();
    }
    headers
}

fn advance_multiline_quote_state(line: &str, mut state: MultilineQuote) -> MultilineQuote {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match state {
            MultilineQuote::None => match bytes[i] {
                b'#' => break,
                b'"' => {
                    if bytes.get(i..i + 3) == Some(b"\"\"\"") {
                        state = MultilineQuote::Basic;
                        i += 3;
                    } else {
                        i += 1;
                        while i < bytes.len() {
                            if bytes[i] == b'\\' {
                                i = (i + 2).min(bytes.len());
                            } else if bytes[i] == b'"' {
                                i += 1;
                                break;
                            } else {
                                i += 1;
                            }
                        }
                    }
                }
                b'\'' => {
                    if bytes.get(i..i + 3) == Some(b"'''") {
                        state = MultilineQuote::Literal;
                        i += 3;
                    } else {
                        i += 1;
                        while i < bytes.len() && bytes[i] != b'\'' {
                            i += 1;
                        }
                        if i < bytes.len() {
                            i += 1;
                        }
                    }
                }
                _ => i += 1,
            },
            MultilineQuote::Basic => {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                } else if bytes.get(i..i + 3) == Some(b"\"\"\"") {
                    state = MultilineQuote::None;
                    i += 3;
                } else {
                    i += 1;
                }
            }
            MultilineQuote::Literal => {
                if bytes.get(i..i + 3) == Some(b"'''") {
                    state = MultilineQuote::None;
                    i += 3;
                } else {
                    i += 1;
                }
            }
        }
    }
    state
}

fn strip_toml_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'#' => return &line[..i],
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(bytes.len());
                    } else if bytes[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            b'\'' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'\'' {
                    i += 1;
                }
                if i < bytes.len() {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    line
}

fn parse_toml_header_line(line: &str) -> Option<(bool, Vec<String>)> {
    let trimmed = strip_toml_line_comment(line).trim();
    let (is_array, inner) = if let Some(rest) = trimmed.strip_prefix("[[") {
        (true, rest.strip_suffix("]]")?)
    } else {
        let rest = trimmed.strip_prefix('[')?;
        (false, rest.strip_suffix(']')?)
    };
    let segments = parse_toml_dotted_keys(inner.trim())?;
    (!segments.is_empty()).then_some((is_array, segments))
}

fn parse_toml_dotted_keys(mut rest: &str) -> Option<Vec<String>> {
    let mut out = Vec::new();
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            return None;
        }
        let (key, after) = parse_toml_single_key(rest)?;
        out.push(key);
        rest = after.trim_start();
        if rest.is_empty() {
            return Some(out);
        }
        rest = rest.strip_prefix('.')?;
    }
}

fn parse_toml_single_key(input: &str) -> Option<(String, &str)> {
    if let Some(rest) = input.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = rest.char_indices();
        while let Some((idx, ch)) = chars.next() {
            match ch {
                '"' => return Some((out, &rest[idx + 1..])),
                '\\' => {
                    let (_, esc) = chars.next()?;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'b' => out.push('\u{0008}'),
                        'f' => out.push('\u{000C}'),
                        other => out.push(other),
                    }
                }
                other => out.push(other),
            }
        }
        None
    } else if let Some(rest) = input.strip_prefix('\'') {
        let end = rest.find('\'')?;
        Some((rest[..end].to_owned(), &rest[end + 1..]))
    } else {
        let end = input
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
            .unwrap_or(input.len());
        if end == 0 {
            return None;
        }
        Some((input[..end].to_owned(), &input[end..]))
    }
}

fn toml_has_package_table(src: &str) -> bool {
    scan_toml_table_headers(src)
        .iter()
        .any(|h| !h.is_array && h.segments.len() == 1 && h.segments[0] == "package")
}

fn format_toml_dotted_path(segments: &[&str]) -> String {
    segments
        .iter()
        .map(|seg| {
            if !seg.is_empty()
                && seg
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                (*seg).to_owned()
            } else {
                format!("\"{}\"", escape_toml_basic_str(seg))
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

fn upsert_bindgen_metadata_section(
    cargo_toml: &str,
    rel_out: &str,
    section_text: &str,
) -> Result<String> {
    let doc = TomlDoc::parse(cargo_toml).map_err(|err| {
        MiresError::Config(format!(
            "cannot update `Cargo.toml` with `bindgen --save`: existing TOML is invalid ({err})"
        ))
    })?;

    let target_segments = ["package", "metadata", "mires", "bindgen", rel_out];
    // Reject inline tables, non-tables, or dotted leaf definitions anywhere along
    // `package.metadata.mires.bindgen.<rel_out>` so `--save` never corrupts `Cargo.toml`.
    for depth in 1..=target_segments.len() {
        let prefix = &target_segments[..depth];
        let kind = doc.path_kind(prefix);
        let path_display = format_toml_dotted_path(prefix);
        match kind {
            PathNodeKind::Missing | PathNodeKind::StandardTable => {}
            PathNodeKind::InlineTable => {
                return Err(MiresError::Config(format!(
                    "Cargo.toml defines `{path_display}` as an inline table; convert it to standard `[table]` sections before running `bindgen --save`"
                )));
            }
            PathNodeKind::DottedTable => {
                if depth == target_segments.len() {
                    return Err(MiresError::Config(format!(
                        "Cargo.toml defines `{path_display}` using dotted keys; convert it to `[{path_display}]` before running `bindgen --save`"
                    )));
                }
            }
            PathNodeKind::NonTable => {
                return Err(MiresError::Config(format!(
                    "Cargo.toml defines `{path_display}` as a non-table value; cannot save `[package.metadata.mires.bindgen.\"{rel_out}\"]`"
                )));
            }
        }
    }

    let headers = scan_toml_table_headers(cargo_toml);

    let matching_indices: Vec<usize> = headers
        .iter()
        .enumerate()
        .filter(|(_, h)| {
            !h.is_array
                && h.segments.len() == target_segments.len()
                && h.segments
                    .iter()
                    .map(String::as_str)
                    .eq(target_segments.iter().copied())
        })
        .map(|(idx, _)| idx)
        .collect();

    if matching_indices.len() > 1 {
        return Err(MiresError::Config(format!(
            "Cargo.toml contains duplicate `[package.metadata.mires.bindgen.\"{rel_out}\"]` sections"
        )));
    }

    let nl = if cargo_toml.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };

    let updated = if let Some(&match_idx) = matching_indices.first() {
        let start_byte = headers[match_idx].start_byte;
        let next_header_byte = headers
            .get(match_idx + 1)
            .map_or(cargo_toml.len(), |h| h.start_byte);

        // Preserve any trailing blank lines and comments attached to the following table header.
        let slice = &cargo_toml[start_byte..next_header_byte];
        let mut line_spans: Vec<(usize, usize, &str)> = Vec::new();
        let mut off = 0usize;
        for raw_line in slice.split_inclusive('\n') {
            line_spans.push((off, off + raw_line.len(), raw_line));
            off += raw_line.len();
        }
        let mut keep_from = line_spans.len();
        while keep_from > 1 {
            let trimmed = line_spans[keep_from - 1].2.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                keep_from -= 1;
            } else {
                break;
            }
        }
        let replace_end = start_byte
            + line_spans
                .get(keep_from)
                .map_or(slice.len(), |(s, _, _)| *s);

        let mut updated = String::with_capacity(cargo_toml.len() + section_text.len());
        updated.push_str(&cargo_toml[..start_byte]);
        updated.push_str(section_text);
        updated.push_str(&cargo_toml[replace_end..]);
        updated
    } else {
        let mut updated = String::with_capacity(cargo_toml.len() + section_text.len() + 4);
        updated.push_str(cargo_toml);
        if !updated.is_empty() {
            if !updated.ends_with('\n') {
                updated.push_str(nl);
            }
            if !updated.ends_with(&format!("{nl}{nl}")) {
                updated.push_str(nl);
            }
        }
        updated.push_str(section_text);
        updated
    };

    TomlDoc::parse(&updated).map_err(|err| {
        MiresError::Config(format!(
            "refusing to write invalid `Cargo.toml` after `bindgen --save` ({err})"
        ))
    })?;
    Ok(updated)
}

fn save_bindgen_entry_to_manifest(
    manifest_path: &Path,
    rel_out: &str,
    package_spec: &str,
    saved_js_dir: Option<&str>,
    opts: &BindgenCliOptions,
) -> Result<()> {
    let original = fs::read_to_string(manifest_path).map_err(|err| {
        io_err(
            format!(
                "bindgen --save failed to read `{}`",
                manifest_path.display()
            ),
            err,
        )
    })?;
    let nl = if original.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let section = format_bindgen_toml_section(rel_out, package_spec, saved_js_dir, opts, nl);
    let updated = upsert_bindgen_metadata_section(&original, rel_out, &section)?;
    fs::write(manifest_path, updated).map_err(|err| {
        io_err(
            format!(
                "bindgen --save failed to write `{}`",
                manifest_path.display()
            ),
            err,
        )
    })?;
    eprintln!(
        "Saved `[package.metadata.mires.bindgen.\"{rel_out}\"]` in `{}`",
        manifest_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_dir(name: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("cargo-mires-bindgen-{name}-{unique}"));
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn bindgen_strict_and_check_verify_output_and_catch_drift() {
        let dir = temp_dir("strict-check");
        let dts = dir.join("demo.d.ts");
        let out_rs = dir.join("demo.rs");
        fs::write(
            &dts,
            "export declare function greet(name: string): string;\n",
        )
        .expect("write dts");

        let opts = BindgenCliOptions {
            input: dts.to_string_lossy().into_owned(),
            output: Some(out_rs.clone()),
            target: BindgenTarget::Module("demo".to_owned()),
            strict: true,
            ..BindgenCliOptions::default()
        };
        run_bindgen(&opts).expect("strict bindgen succeeds on clean dts");

        // --check passes when file matches.
        let check_opts = BindgenCliOptions {
            check: true,
            ..opts.clone()
        };
        run_bindgen(&check_opts).expect("check passes on fresh file");

        // --check fails on drift.
        fs::write(&out_rs, "// stale\n").expect("corrupt output");
        let err = run_bindgen(&check_opts)
            .expect_err("check fails on drift")
            .to_string();
        assert!(err.contains("out of date"), "{err}");

        // Missing --include fails by default (even without --strict) with an actionable message.
        let strict_miss = BindgenCliOptions {
            include: vec!["DoesNotExist".to_owned()],
            check: false,
            ..opts
        };
        let err = run_bindgen(&strict_miss)
            .expect_err("missing include fails")
            .to_string();
        assert!(err.contains("DoesNotExist"), "{err}");
        assert!(err.contains("0 declarations"), "{err}");

        // --strict catches degraded types / warnings that default mode allows.
        let degraded_dts = dir.join("degraded.d.ts");
        let degraded_rs = dir.join("degraded.rs");
        fs::write(
            &degraded_dts,
            "export declare function f(x: string | number): void;\n",
        )
        .expect("write degraded dts");
        let degraded_opts = BindgenCliOptions {
            input: degraded_dts.to_string_lossy().into_owned(),
            output: Some(degraded_rs),
            target: BindgenTarget::Module("degraded".to_owned()),
            strict: true,
            ..BindgenCliOptions::default()
        };
        let err = run_bindgen(&degraded_opts)
            .expect_err("strict fails on degraded type")
            .to_string();
        assert!(err.contains("--strict failed"), "{err}");
        assert!(err.contains("degraded to `JsValue`"), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bindgen_fails_by_default_on_zero_declarations_unmatched_include_and_broken_tsx() {
        let dir = temp_dir("default-fail");

        // 1. Empty `.d.ts` (0 declarations) fails by default without writing an empty file.
        let empty_dts = dir.join("empty.d.ts");
        let empty_out = dir.join("empty.rs");
        fs::write(&empty_dts, "// no declarations here\n").expect("write empty dts");
        let err = run_bindgen(&BindgenCliOptions {
            input: empty_dts.to_string_lossy().into_owned(),
            output: Some(empty_out.clone()),
            target: BindgenTarget::Module("empty".to_owned()),
            strict: false,
            ..BindgenCliOptions::default()
        })
        .expect_err("empty .d.ts must fail by default")
        .to_string();
        assert!(err.contains("no exportable declarations"), "{err}");
        assert!(
            !empty_out.exists(),
            "failed bindgen must not write an empty header file"
        );

        // 2. Unmatched `--include` fails by default (both total miss and partial miss).
        let api_dts = dir.join("api.d.ts");
        let miss_out = dir.join("miss.rs");
        fs::write(
            &api_dts,
            "export declare function greet(name: string): string;\n",
        )
        .expect("write api dts");
        let err_total = run_bindgen(&BindgenCliOptions {
            input: api_dts.to_string_lossy().into_owned(),
            output: Some(miss_out.clone()),
            target: BindgenTarget::Module("api".to_owned()),
            include: vec!["NoSuchFn".to_owned()],
            strict: false,
            ..BindgenCliOptions::default()
        })
        .expect_err("total --include miss must fail by default")
        .to_string();
        assert!(err_total.contains("NoSuchFn"), "{err_total}");
        assert!(err_total.contains("0 declarations"), "{err_total}");
        assert!(!miss_out.exists());

        let err_partial = run_bindgen(&BindgenCliOptions {
            input: api_dts.to_string_lossy().into_owned(),
            output: Some(miss_out.clone()),
            target: BindgenTarget::Module("api".to_owned()),
            include: vec!["greet".to_owned(), "MissingAlso".to_owned()],
            strict: false,
            ..BindgenCliOptions::default()
        })
        .expect_err("partial --include miss must fail by default")
        .to_string();
        assert!(err_partial.contains("MissingAlso"), "{err_partial}");
        assert!(!err_partial.contains("0 declarations"), "{err_partial}");
        assert!(!miss_out.exists());

        // 3. Broken `.tsx` file fails cleanly instead of silently emitting 0 declarations.
        let broken_tsx = dir.join("Broken.tsx");
        let tsx_out = dir.join("broken.rs");
        fs::write(
            &broken_tsx,
            "import { missing } from \"@/no/such/util\";\nexport function Broken() { return missing(); }\n",
        )
        .expect("write broken tsx");
        let err_tsx = run_bindgen(&BindgenCliOptions {
            input: broken_tsx.to_string_lossy().into_owned(),
            output: Some(tsx_out.clone()),
            target: BindgenTarget::Module("broken".to_owned()),
            use_mires_react: true,
            strict: false,
            ..BindgenCliOptions::default()
        })
        .expect_err("broken .tsx must fail cleanly")
        .to_string();
        assert!(
            err_tsx.contains("TypeScript source file") || err_tsx.contains("@/no/such/util"),
            "{err_tsx}"
        );
        assert!(!tsx_out.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bindgen_sync_generates_and_checks_declared_entries() {
        let dir = temp_dir("sync");
        let src_dir = dir.join("src");
        let types_dir = dir.join("types");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        fs::create_dir_all(&types_dir).expect("mkdir types");
        fs::write(src_dir.join("lib.rs"), "").expect("write lib.rs");
        fs::write(
            types_dir.join("demo.d.ts"),
            "export declare function greet(name: string): string;\n",
        )
        .expect("write dts");
        let manifest = dir.join("Cargo.toml");
        fs::write(
            &manifest,
            r#"[package]
name = "sync-demo"
version = "0.1.0"
edition = "2021"

[package.metadata.mires.bindgen."src/bindings/demo.rs"]
package = "types/demo.d.ts"
module = "demo"
strict = true
"#,
        )
        .expect("write Cargo.toml");

        let sync_opts = BindgenCliOptions {
            sync: true,
            manifest_path: Some(manifest),
            ..BindgenCliOptions::default()
        };
        run_bindgen(&sync_opts).expect("bindgen --sync succeeds");

        let generated = src_dir.join("bindings").join("demo.rs");
        assert!(generated.is_file(), "expected {}", generated.display());
        let text = fs::read_to_string(&generated).expect("read generated");
        assert!(text.contains("module = \"demo\";"), "{text}");
        assert!(text.contains("pub fn greet("), "{text}");

        // `--sync --check` succeeds when fresh.
        let check_opts = BindgenCliOptions {
            check: true,
            ..sync_opts
        };
        run_bindgen(&check_opts).expect("bindgen --sync --check succeeds when up to date");

        // `--sync --check` fails on drift.
        fs::write(&generated, "// drifted\n").expect("drift");
        let err = run_bindgen(&check_opts)
            .expect_err("sync --check should catch drift")
            .to_string();
        assert!(err.contains("out of date"), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bindgen_resolves_sibling_node_modules_via_metadata_and_cli_js_dir_in_single_and_sync() {
        let repo = temp_dir("sibling-js-dir");
        let rust_dir = repo.join("rust");
        let rust_src = rust_dir.join("src");
        let web_dir = repo.join("web");
        let pkg_dir = web_dir.join("node_modules").join("sibling-kit");
        let alt_web = repo.join("alt-web");
        let alt_pkg = alt_web.join("node_modules").join("sibling-kit");

        fs::create_dir_all(repo.join(".git")).expect("mkdir .git");
        fs::create_dir_all(&rust_src).expect("mkdir rust/src");
        fs::create_dir_all(&pkg_dir).expect("mkdir web/node_modules/sibling-kit");
        fs::create_dir_all(&alt_pkg).expect("mkdir alt-web/node_modules/sibling-kit");

        fs::write(rust_src.join("lib.rs"), "").expect("write lib.rs");
        fs::write(
            pkg_dir.join("package.json"),
            r#"{"name": "sibling-kit", "types": "index.d.ts"}"#,
        )
        .expect("write pkg json");
        fs::write(
            pkg_dir.join("index.d.ts"),
            "export declare function fromWeb(x: string): number;\n",
        )
        .expect("write web dts");

        fs::write(
            alt_pkg.join("package.json"),
            r#"{"name": "sibling-kit", "types": "index.d.ts"}"#,
        )
        .expect("write alt pkg json");
        fs::write(
            alt_pkg.join("index.d.ts"),
            "export declare function fromAltWeb(x: string): boolean;\n",
        )
        .expect("write alt dts");

        let manifest = rust_dir.join("Cargo.toml");
        fs::write(
            &manifest,
            r#"[package]
name = "sibling-bindgen"
version = "0.1.0"
edition = "2021"

[package.metadata.mires]
js-dir = "../web"

[package.metadata.mires.bindgen."src/bindings/kit.rs"]
package = "sibling-kit"
ts-resolve = false
"#,
        )
        .expect("write Cargo.toml");

        // 1. Single-shot invoked from `rust/` auto-discovers `[package.metadata.mires].js-dir`.
        let single_out = rust_src.join("single_kit.rs");
        run_bindgen_with_cwd(
            &BindgenCliOptions {
                input: "sibling-kit".to_owned(),
                output: Some(single_out.clone()),
                ts_resolve: Some(false),
                ..BindgenCliOptions::default()
            },
            Some(&rust_dir),
        )
        .expect("single-shot bindgen resolves sibling web/node_modules");
        let single_code = fs::read_to_string(&single_out).expect("read single output");
        assert!(single_code.contains("pub fn from_web("), "{single_code}");

        // 2. Explicit CLI `--js-dir` overrides `[package.metadata.mires].js-dir`.
        let override_out = rust_src.join("override_kit.rs");
        run_bindgen_with_cwd(
            &BindgenCliOptions {
                input: "sibling-kit".to_owned(),
                output: Some(override_out.clone()),
                js_dir: Some(PathBuf::from("../alt-web")),
                ts_resolve: Some(false),
                ..BindgenCliOptions::default()
            },
            Some(&rust_dir),
        )
        .expect("CLI --js-dir overrides metadata js-dir");
        let override_code = fs::read_to_string(&override_out).expect("read override output");
        assert!(
            override_code.contains("pub fn from_alt_web("),
            "{override_code}"
        );

        // 3. `bindgen --sync` succeeds when invoked from `rust/` AND when invoked from `web/`.
        let synced_out = rust_src.join("bindings").join("kit.rs");
        run_bindgen_with_cwd(
            &BindgenCliOptions {
                sync: true,
                manifest_path: Some(manifest.clone()),
                ..BindgenCliOptions::default()
            },
            Some(&rust_dir),
        )
        .expect("bindgen --sync from rust/ resolves web/node_modules");
        let synced_code = fs::read_to_string(&synced_out).expect("read synced output");
        assert!(synced_code.contains("pub fn from_web("), "{synced_code}");

        run_bindgen_with_cwd(
            &BindgenCliOptions {
                sync: true,
                check: true,
                manifest_path: Some(manifest),
                ..BindgenCliOptions::default()
            },
            Some(&web_dir),
        )
        .expect("bindgen --sync --check from web/ also succeeds");

        // 4. Missing `--js-dir` fails closed.
        let err = run_bindgen_with_cwd(
            &BindgenCliOptions {
                input: "sibling-kit".to_owned(),
                js_dir: Some(PathBuf::from("../missing-web")),
                ts_resolve: Some(false),
                ..BindgenCliOptions::default()
            },
            Some(&rust_dir),
        )
        .expect_err("missing --js-dir must fail closed")
        .to_string();
        assert!(err.contains("missing-web"), "{err}");

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn bindgen_save_persists_and_updates_cargo_toml_preserving_comments_and_syncs() {
        let dir = temp_dir("save-roundtrip");
        let src_dir = dir.join("src");
        let types_dir = dir.join("types");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        fs::create_dir_all(&types_dir).expect("mkdir types");
        fs::write(src_dir.join("lib.rs"), "").expect("write lib.rs");
        fs::write(
            types_dir.join("bridge.d.ts"),
            "export declare function greet(name: string): string;\nexport declare function bye(): void;\n",
        )
        .expect("write dts");

        let manifest = dir.join("Cargo.toml");
        fs::write(
            &manifest,
            "# Top-level manifest comment\n[package]\nname = \"save-demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n# Existing dependencies comment\n[dependencies]\n",
        )
        .expect("write Cargo.toml");

        // 1. Initial `--save` appends `[package.metadata.mires.bindgen."src/bridge.rs"]` and preserves comments.
        let save_opts = BindgenCliOptions {
            input: "types/bridge.d.ts".to_owned(),
            output: Some(PathBuf::from("src").join("bridge.rs")),
            target: BindgenTarget::Module("./types/bridge.js".to_owned()),
            include: vec!["greet".to_owned()],
            strict: true,
            save: true,
            ts_resolve: Some(false),
            ..BindgenCliOptions::default()
        };
        run_bindgen_with_cwd(&save_opts, Some(&dir)).expect("initial bindgen --save succeeds");

        let after_create = fs::read_to_string(&manifest).expect("read Cargo.toml");
        assert!(
            after_create.contains("# Top-level manifest comment"),
            "{after_create}"
        );
        assert!(
            after_create.contains("# Existing dependencies comment"),
            "{after_create}"
        );
        assert!(
            after_create.contains("[package.metadata.mires.bindgen.\"src/bridge.rs\"]"),
            "{after_create}"
        );
        assert!(
            after_create.contains("package = \"types/bridge.d.ts\""),
            "{after_create}"
        );
        assert!(
            after_create.contains("module = \"./types/bridge.js\""),
            "{after_create}"
        );
        assert!(
            after_create.contains("include = [\"greet\"]"),
            "{after_create}"
        );
        assert!(after_create.contains("strict = true"), "{after_create}");

        // 2. Round-trip `--sync --check` validates the saved metadata matches the generated file!
        run_bindgen_with_cwd(
            &BindgenCliOptions {
                sync: true,
                check: true,
                manifest_path: Some(manifest.clone()),
                ..BindgenCliOptions::default()
            },
            Some(&dir),
        )
        .expect("bindgen --sync --check succeeds against --save metadata");

        // 3. Updating an existing entry replaces it in place while preserving trailing comments/sections.
        let mut with_trailing = after_create;
        with_trailing.push_str("\n# Following section comment\n[profile.release]\nlto = true\n");
        fs::write(&manifest, &with_trailing).expect("append trailing section");

        let update_opts = BindgenCliOptions {
            include: vec!["greet".to_owned(), "bye".to_owned()],
            use_mires_react: true,
            ..save_opts.clone()
        };
        run_bindgen_with_cwd(&update_opts, Some(&dir)).expect("updating bindgen --save succeeds");
        let after_update = fs::read_to_string(&manifest).expect("read updated Cargo.toml");
        assert_eq!(
            after_update
                .matches("[package.metadata.mires.bindgen.\"src/bridge.rs\"]")
                .count(),
            1,
            "must update section in place without duplicating:\n{after_update}"
        );
        assert!(
            after_update.contains("include = [\"greet\", \"bye\"]"),
            "{after_update}"
        );
        assert!(after_update.contains("react = true"), "{after_update}");
        assert!(
            after_update.contains("# Following section comment\n[profile.release]\nlto = true"),
            "trailing comment & section must stay intact:\n{after_update}"
        );

        // 4. Fail closed if `-o` is missing or no crate `Cargo.toml` exists.
        let no_out_err = run_bindgen_with_cwd(
            &BindgenCliOptions {
                output: None,
                ..save_opts
            },
            Some(&dir),
        )
        .expect_err("--save without -o must fail closed")
        .to_string();
        assert!(no_out_err.contains("-o"), "{no_out_err}");

        let orphan = temp_dir("save-no-manifest");
        fs::create_dir_all(orphan.join(".git")).expect("mkdir .git");
        fs::write(
            orphan.join("demo.d.ts"),
            "export declare function hi(): void;\n",
        )
        .expect("write dts");
        let no_manifest_err = run_bindgen_with_cwd(
            &BindgenCliOptions {
                input: "demo.d.ts".to_owned(),
                output: Some(PathBuf::from("demo.rs")),
                save: true,
                ts_resolve: Some(false),
                ..BindgenCliOptions::default()
            },
            Some(&orphan),
        )
        .expect_err("--save without Cargo.toml must fail closed")
        .to_string();
        assert!(no_manifest_err.contains("Cargo.toml"), "{no_manifest_err}");
        assert!(
            !orphan.join("demo.rs").exists(),
            "failed --save preflight must not leave half-written output"
        );

        let _ = fs::remove_dir_all(&orphan);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bindgen_save_rejects_inline_tables_without_corrupting_manifest_and_persists_js_dir() {
        let repo = temp_dir("save-inline-and-js-dir");
        let rust_dir = repo.join("rust");
        let alt_web = repo.join("alt-web");
        let pkg_dir = alt_web.join("node_modules").join("custom-kit");
        fs::create_dir_all(rust_dir.join("src")).expect("mkdir rust/src");
        fs::create_dir_all(&pkg_dir).expect("mkdir pkg");
        fs::write(rust_dir.join("src").join("lib.rs"), "").expect("write lib.rs");
        fs::write(
            pkg_dir.join("package.json"),
            r#"{"name": "custom-kit", "types": "index.d.ts"}"#,
        )
        .expect("write pkg json");
        fs::write(
            pkg_dir.join("index.d.ts"),
            "export declare function kitPing(n: number): string;\n",
        )
        .expect("write dts");

        // 1. Inline table definitions along `package.metadata.mires.bindgen.<rel_out>` must fail
        //    closed and leave `Cargo.toml` byte-for-byte unchanged!
        for (label, inline_toml) in [
            (
                "inline_bindgen_table",
                "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[package.metadata.mires]\nbindgen = { \"src/kit.rs\" = { package = \"old\" } }\n",
            ),
            (
                "inline_mires_table",
                "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[package.metadata]\nmires = { bindgen = {} }\n",
            ),
            (
                "inline_entry_under_bindgen_header",
                "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[package.metadata.mires.bindgen]\n\"src/kit.rs\" = { package = \"old\" }\n",
            ),
        ] {
            let manifest = rust_dir.join("Cargo.toml");
            fs::write(&manifest, inline_toml).expect("write inline Cargo.toml");
            let err = run_bindgen_with_cwd(
                &BindgenCliOptions {
                    input: "custom-kit".to_owned(),
                    output: Some(PathBuf::from("src/kit.rs")),
                    js_dir: Some(PathBuf::from("../alt-web")),
                    ts_resolve: Some(false),
                    save: true,
                    ..BindgenCliOptions::default()
                },
                Some(&rust_dir),
            )
            .expect_err(&format!("{label}: inline table must fail closed"))
            .to_string();
            assert!(
                err.contains("inline table"),
                "{label}: expected actionable inline-table error, got: {err}"
            );
            assert_eq!(
                fs::read_to_string(&manifest).expect("re-read Cargo.toml"),
                inline_toml,
                "{label}: Cargo.toml must remain untouched after rejection"
            );
        }

        // 2. `bindgen --js-dir ../alt-web --save` persists manifest-relative POSIX `js-dir` and
        //    subsequent `bindgen --sync` (WITHOUT `--js-dir`!) resolves from `../alt-web`!
        let manifest = rust_dir.join("Cargo.toml");
        fs::write(
            &manifest,
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .expect("write clean Cargo.toml");

        run_bindgen_with_cwd(
            &BindgenCliOptions {
                input: "custom-kit".to_owned(),
                output: Some(PathBuf::from("src/kit.rs")),
                js_dir: Some(PathBuf::from("../alt-web")),
                ts_resolve: Some(false),
                save: true,
                ..BindgenCliOptions::default()
            },
            Some(&rust_dir),
        )
        .expect("bindgen --js-dir --save must succeed");

        let saved_toml = fs::read_to_string(&manifest).expect("read saved Cargo.toml");
        assert!(
            saved_toml.contains("js-dir = \"../alt-web\""),
            "expected persisted POSIX js-dir in Cargo.toml:\n{saved_toml}"
        );
        TomlDoc::parse(&saved_toml).expect("saved Cargo.toml must be valid TOML");

        // Remove generated file, then run `--sync` and `--sync --check` WITHOUT passing `--js-dir`.
        let generated_rs = rust_dir.join("src").join("kit.rs");
        fs::remove_file(&generated_rs).expect("remove generated kit.rs");

        run_bindgen_with_cwd(
            &BindgenCliOptions {
                sync: true,
                manifest_path: Some(manifest.clone()),
                ..BindgenCliOptions::default()
            },
            Some(&rust_dir),
        )
        .expect("bindgen --sync must honor persisted per-entry js-dir");
        let synced = fs::read_to_string(&generated_rs).expect("read synced kit.rs");
        assert!(
            synced.contains("kit_ping") || synced.contains("kitPing"),
            "{synced}"
        );

        run_bindgen_with_cwd(
            &BindgenCliOptions {
                sync: true,
                check: true,
                manifest_path: Some(manifest),
                ..BindgenCliOptions::default()
            },
            Some(&rust_dir),
        )
        .expect("bindgen --sync --check must pass after round-trip");

        let _ = fs::remove_dir_all(&repo);
    }
}
