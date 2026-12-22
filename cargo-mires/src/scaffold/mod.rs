//! Project scaffolding for `cargo mires new` and `cargo mires init`.

mod fullstack;
mod templates;

#[cfg(test)]
mod tests;

use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::cli::{ScaffoldCliOptions, ScaffoldMode, ScaffoldTemplate};
use crate::error::{io_err, MiresError, Result};

use fullstack::build_fullstack_files;
use templates::{build_esbuild_files, build_lib_files, build_nextjs_files, build_vite_react_files};

const DEFAULT_MIRES_CRATE_VERSION: &str = "0.2";
const DEFAULT_UNPLUGIN_MIRES_VERSION: &str = "^0.2.1";

const RUST_KEYWORDS: &[&str] = &[
    "abstract", "as", "async", "await", "become", "box", "break", "const", "continue", "crate",
    "do", "dyn", "else", "enum", "extern", "false", "final", "fn", "for", "gen", "if", "impl",
    "in", "let", "loop", "macro", "match", "mod", "move", "mut", "override", "priv", "pub", "ref",
    "return", "Self", "self", "static", "struct", "super", "trait", "true", "try", "type",
    "typeof", "unsafe", "unsized", "use", "virtual", "where", "while", "yield",
];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScaffoldReport {
    pub root: PathBuf,
    pub package_name: String,
    pub template: ScaffoldTemplate,
    pub created: Vec<PathBuf>,
    pub skipped: Vec<PathBuf>,
}

pub(crate) struct DependencySpecs {
    pub(crate) mires: String,
    pub(crate) mires_react: String,
    pub(crate) mires_web: String,
    pub(crate) mires_build: String,
    pub(crate) unplugin_mires: String,
    pub(crate) mires_root_posix: Option<String>,
    pub(crate) cargo_mires_bin_posix: Option<String>,
}

impl DependencySpecs {
    pub(crate) fn resolve(mires_path: Option<&Path>) -> Result<Self> {
        let Some(raw_root) = mires_path else {
            return Ok(Self {
                mires: format!("\"{DEFAULT_MIRES_CRATE_VERSION}\""),
                mires_react: format!("\"{DEFAULT_MIRES_CRATE_VERSION}\""),
                mires_web: format!("\"{DEFAULT_MIRES_CRATE_VERSION}\""),
                mires_build: format!("\"{DEFAULT_MIRES_CRATE_VERSION}\""),
                unplugin_mires: DEFAULT_UNPLUGIN_MIRES_VERSION.to_owned(),
                mires_root_posix: None,
                cargo_mires_bin_posix: None,
            });
        };

        let abs_root = resolve_mires_root_path(raw_root)?;
        let mires_root_posix = Some(path_to_posix_string(&abs_root));
        let bin_name = if cfg!(windows) {
            "cargo-mires.exe"
        } else {
            "cargo-mires"
        };
        let candidate_bin = abs_root.join("target").join("release").join(bin_name);
        let cargo_mires_bin_posix = candidate_bin
            .is_file()
            .then(|| path_to_posix_string(&candidate_bin));

        Ok(Self {
            mires: toml_path_dep(&abs_root.join("mires")),
            mires_react: toml_path_dep(&abs_root.join("ecosystem").join("mires-react")),
            mires_web: toml_path_dep(&abs_root.join("ecosystem").join("mires-web")),
            mires_build: toml_path_dep(&abs_root.join("mires-build")),
            unplugin_mires: format!(
                "file:{}",
                path_to_posix_string(&abs_root.join("packages").join("unplugin-mires"))
            ),
            mires_root_posix,
            cargo_mires_bin_posix,
        })
    }

    pub(crate) fn mires_react_spec(&self, include_ssr: bool) -> String {
        if !include_ssr {
            return self.mires_react.clone();
        }
        if let Some(inner) = self
            .mires_react
            .strip_prefix('{')
            .and_then(|s| s.strip_suffix('}'))
        {
            format!("{{ {}, features = [\"ssr\"] }}", inner.trim())
        } else {
            format!("{{ version = {}, features = [\"ssr\"] }}", self.mires_react)
        }
    }

    pub(crate) fn nextjs_config(&self, crate_dir: &str, expr: &str, typescript: bool) -> String {
        self.nextjs_config_with_chunks(crate_dir, expr, typescript, &[])
    }

    pub(crate) fn nextjs_config_with_chunks(
        &self,
        crate_dir: &str,
        expr: &str,
        typescript: bool,
        chunks: &[(&str, &str)],
    ) -> String {
        let phase = if typescript { "phase: string" } else { "phase" };
        let crate_dir = json_escape_str(crate_dir);
        let chunks_opt = if chunks.is_empty() {
            String::new()
        } else {
            let entries = chunks
                .iter()
                .map(|(name, export)| {
                    let key = if is_plain_js_ident(name) {
                        (*name).to_owned()
                    } else {
                        json_escape_str(name)
                    };
                    format!("{key}: {}", json_escape_str(export))
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("\n    chunks: {{ {entries} }},")
        };
        let extra = self.js_plugin_extra_options("    ");
        format!(
            r#"const miresNextConfig = {expr};

export default async function ({phase}) {{
  const {{ PHASE_DEVELOPMENT_SERVER, PHASE_PRODUCTION_BUILD }} = await import("next/constants.js");
  const config = typeof miresNextConfig === "function"
    ? await Reflect.apply(miresNextConfig, undefined, arguments)
    : miresNextConfig;
  // Next 15 also validates the dev config during Turbopack production startup.
  const dev = phase === PHASE_DEVELOPMENT_SERVER && process.env.NODE_ENV !== "production";
  if (!dev && phase !== PHASE_PRODUCTION_BUILD) return config;

  const {{ withMires }} = await import("unplugin-mires/next");
  return withMires(config, {{
    crateDir: {crate_dir},{chunks_opt}{extra}
  }});
}}
"#
        )
    }

    pub(crate) fn js_plugin_extra_options(&self, indent: &str) -> String {
        let mut out = String::new();
        if let Some(root) = &self.mires_root_posix {
            out.push_str(&format!("\n{indent}miresRoot: {},", json_escape_str(root)));
        }
        if let Some(bin) = &self.cargo_mires_bin_posix {
            out.push_str(&format!(
                "\n{indent}cargoMiresBin: {},",
                json_escape_str(bin)
            ));
        }
        out
    }
}

fn resolve_mires_root_path(raw: &Path) -> Result<PathBuf> {
    if let Ok(canon) = fs::canonicalize(raw) {
        return Ok(canon);
    }
    if raw.is_absolute() {
        return Ok(raw.to_path_buf());
    }
    let cwd = env::current_dir().map_err(|err| io_err("failed to read current directory", err))?;
    Ok(normalize_lexical(&cwd.join(raw)))
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn path_to_posix_string(path: &Path) -> String {
    let raw = path.to_string_lossy();
    // Strip Windows extended-length verbatim prefix (`\\?\`) emitted by `fs::canonicalize`
    // so generated Cargo.toml / package.json paths remain readable and portable.
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    stripped.replace('\\', "/")
}

fn toml_path_dep(path: &Path) -> String {
    let posix = path_to_posix_string(path).replace('"', "\\\"");
    format!("{{ path = \"{posix}\" }}")
}

pub(super) fn json_escape_str(value: &str) -> String {
    serde_json::to_string(value).expect("invariant: serializing Rust &str to JSON cannot fail")
}

fn is_plain_js_ident(value: &str) -> bool {
    let mut chars = value.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || matches!(first, '_' | '$'))
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '$'))
}

/// Validate a Cargo package name for scaffolded projects.
pub fn validate_package_name(name: &str) -> Result<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(MiresError::Cli(
            "package name must not be empty (pass `--name <NAME>`)".to_owned(),
        ));
    }
    let bytes = trimmed.as_bytes();
    if !bytes[0].is_ascii_alphabetic() {
        return Err(MiresError::Cli(format!(
            "invalid package name `{trimmed}`: must start with an ASCII letter (override with `--name <NAME>`)"
        )));
    }
    if bytes.last().is_some_and(|b| matches!(b, b'-' | b'_')) {
        return Err(MiresError::Cli(format!(
            "invalid package name `{trimmed}`: must not end with `-` or `_` (override with `--name <NAME>`)"
        )));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(MiresError::Cli(format!(
            "invalid package name `{trimmed}`: only ASCII letters, digits, `-`, and `_` are allowed (override with `--name <NAME>`)"
        )));
    }
    let crate_ident = trimmed.replace('-', "_");
    if RUST_KEYWORDS.contains(&crate_ident.as_str()) {
        return Err(MiresError::Cli(format!(
            "invalid package name `{trimmed}`: conflicts with Rust keyword `{crate_ident}` (override with `--name <NAME>`)"
        )));
    }
    Ok(trimmed.to_owned())
}

fn derive_package_name(target_dir: &Path, explicit: Option<&str>) -> Result<String> {
    if let Some(name) = explicit {
        return validate_package_name(name);
    }

    let resolved = if target_dir.is_absolute() {
        normalize_lexical(target_dir)
    } else {
        let cwd =
            env::current_dir().map_err(|err| io_err("failed to read current directory", err))?;
        normalize_lexical(&cwd.join(target_dir))
    };

    let raw_name = resolved
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            MiresError::Cli(format!(
                "could not derive a package name from `{}` (pass `--name <NAME>`)",
                target_dir.display()
            ))
        })?;

    validate_package_name(raw_name)
}

/// Execute `cargo mires new` or `cargo mires init` and print a concise summary.
pub fn run(opts: &ScaffoldCliOptions) -> Result<()> {
    let report = scaffold_project(opts)?;
    let verb = match opts.mode {
        ScaffoldMode::New => "Created",
        ScaffoldMode::Init => "Initialized",
    };

    println!(
        "{verb} Mires `{}` project `{}` in {}",
        report.template,
        report.package_name,
        report.root.display()
    );
    for rel in &report.created {
        println!("  create {}", rel.display());
    }
    for rel in &report.skipped {
        println!("  skip   {} (already exists)", rel.display());
    }
    if opts.mode == ScaffoldMode::Init
        && report.skipped.iter().any(|p| p == Path::new("Cargo.toml"))
    {
        eprintln!(
            "warning: existing `Cargo.toml` was skipped; use `cargo mires add` to integrate Mires into an existing crate"
        );
    }

    println!();
    println!("Next steps:");
    if opts.mode == ScaffoldMode::New && opts.path != Path::new(".") {
        println!("  cd {}", opts.path.display());
    }
    match report.template {
        ScaffoldTemplate::Lib => {
            println!("  cargo test");
            println!("  cargo mires test");
            println!("  cargo mires build --release --npm");
        }
        ScaffoldTemplate::ViteReact => {
            println!("  cargo test");
            println!("  npm install");
            println!("  npm run dev");
        }
        ScaffoldTemplate::Fullstack => {
            println!("  cargo test");
            println!("  cargo mires build -p client --release");
            println!("  cargo run -p server");
        }
        ScaffoldTemplate::Nextjs => {
            println!("  cargo test");
            println!("  npm install");
            println!("  npm run dev");
        }
        ScaffoldTemplate::Esbuild => {
            println!("  cargo test");
            println!("  npm install");
            println!("  npm run build");
            println!("  npm start");
        }
    }

    Ok(())
}

/// Materialize template files on disk for `new` or `init` without printing to stdout.
pub fn scaffold_project(opts: &ScaffoldCliOptions) -> Result<ScaffoldReport> {
    let package_name = derive_package_name(&opts.path, opts.name.as_deref())?;
    let deps = DependencySpecs::resolve(opts.mires_path.as_deref())?;

    if opts.path.exists() {
        if !opts.path.is_dir() {
            return Err(MiresError::Cli(format!(
                "destination `{}` already exists and is not a directory",
                opts.path.display()
            )));
        }
        if opts.mode == ScaffoldMode::New && !opts.force {
            let mut entries = fs::read_dir(&opts.path).map_err(|err| {
                io_err(format!("failed to inspect `{}`", opts.path.display()), err)
            })?;
            if entries.next().is_some() {
                return Err(MiresError::Cli(format!(
                    "destination `{}` already exists and is not empty (use `cargo mires init` or pass `--force`)",
                    opts.path.display()
                )));
            }
        }
    } else {
        fs::create_dir_all(&opts.path).map_err(|err| {
            io_err(
                format!("failed to create directory `{}`", opts.path.display()),
                err,
            )
        })?;
    }

    let files = match opts.template {
        ScaffoldTemplate::Lib => build_lib_files(&package_name, &deps),
        ScaffoldTemplate::ViteReact => build_vite_react_files(&package_name, &deps, opts.ssr),
        ScaffoldTemplate::Fullstack => build_fullstack_files(&package_name, &deps),
        ScaffoldTemplate::Nextjs => build_nextjs_files(&package_name, &deps),
        ScaffoldTemplate::Esbuild => build_esbuild_files(&package_name, &deps),
    };

    let mut created = Vec::new();
    let mut skipped = Vec::new();

    for (rel_path, contents) in files {
        let dest = opts.path.join(&rel_path);
        if dest.exists() && !opts.force {
            skipped.push(rel_path);
            continue;
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|err| {
                io_err(
                    format!("failed to create directory `{}`", parent.display()),
                    err,
                )
            })?;
        }
        fs::write(&dest, contents)
            .map_err(|err| io_err(format!("failed to write `{}`", dest.display()), err))?;
        created.push(rel_path);
    }

    Ok(ScaffoldReport {
        root: opts.path.clone(),
        package_name,
        template: opts.template,
        created,
        skipped,
    })
}

pub(super) fn rel_path(parts: &[&str]) -> PathBuf {
    let mut path = PathBuf::new();
    for part in parts {
        path.push(part);
    }
    path
}
