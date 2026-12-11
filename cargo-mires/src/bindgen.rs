//! `cargo mires bindgen` — generate idiomatic `mires` `js_bindings!` / `#[js_interface]`
//! declarations from a TypeScript `.d.ts` file, package directory, or bare npm package specifier.

use std::fs;

use mires_bindgen::{generate_from_file, resolve_entry_point, BindgenOptions};

use crate::cli::{BindgenCliOptions, BindgenTarget};
use crate::error::{io_err, MiresError, Result};

/// Execute `cargo mires bindgen <INPUT> [OPTIONS]`.
pub fn run_bindgen(opts: &BindgenCliOptions) -> Result<()> {
    let entry = resolve_entry_point(&opts.input)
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
        },
    )
    .map_err(|err| MiresError::Cli(format!("bindgen failed: {err}")))?;

    for warning in &output.warnings {
        eprintln!("warning: {warning}");
    }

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
        let target_desc = module.as_deref().unwrap_or("global");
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
