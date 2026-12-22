//! Pure-Rust TypeScript `.d.ts` to `mires` `js_bindings!` / `#[js_interface]` generator.
//!
//! Zero external runtime dependencies, `#![forbid(unsafe_code)]`, producing idiomatic
//! type-attached `js_bindings!` and zero-allocation `#[js_interface]` Rust bindings.

#![forbid(unsafe_code)]

mod ast;
mod emit;
mod lexer;
mod parser;
mod resolve;
mod ts_resolve;

use std::fmt;
use std::path::{Component, Path, PathBuf};

use crate::lexer::LexError;
use crate::parser::ParseError;

pub use crate::emit::IndexedProgram;
pub use crate::parser::ParsedDtsFile;
pub use crate::resolve::{
    resolve_entry_point, resolve_entry_point_from, ResolvedDtsProgram, ResolvedEntry,
};

/// Target JavaScript binding scope: either an ES module specifier or browser/host globals.
#[derive(Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub enum ImportMode {
    /// Bind directly against browser/host global scope (`#[js(global, ...)]`, no `module = "..."`).
    #[default]
    Global,
    /// Bind against exports of an ES module specifier (`module = "<spec>";`).
    Module(String),
}

impl ImportMode {
    /// Converts an optional ES module specifier into an explicit [`ImportMode`].
    #[must_use]
    pub fn from_module_option(module: Option<String>) -> Self {
        match module {
            Some(spec) => Self::Module(spec),
            None => Self::Global,
        }
    }

    /// Returns the ES module specifier if this scope targets a module, or `None` for global scope.
    #[must_use]
    pub fn module_specifier(&self) -> Option<&str> {
        match self {
            Self::Global => None,
            Self::Module(spec) => Some(spec.as_str()),
        }
    }

    /// Returns `true` when this scope targets global (browser / host) bindings.
    #[must_use]
    pub const fn is_global(&self) -> bool {
        matches!(self, Self::Global)
    }

    /// Returns `true` when this scope targets an ES module specifier.
    #[must_use]
    pub const fn is_module(&self) -> bool {
        matches!(self, Self::Module(_))
    }
}

/// Multi-file `.d.ts` resolution strategy derived from `follow_imports` and `ts_resolve`.
///
/// Makes the `ts_resolve: true` without `follow_imports` state explicit (resolving to
/// [`Self::SingleFile`], matching [`generate_from_file`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResolutionMode {
    /// Parse only the entry `.d.ts` file without following imports or running `tsc`.
    SingleFile,
    /// Follow relative imports/re-exports using the pure-Rust `.d.ts` loader.
    FollowImportsRust,
    /// Pre-resolve with Node + TypeScript Compiler API, falling back to the pure-Rust loader.
    FollowImportsWithTsc,
}

/// Configuration for `.d.ts` binding generation.
#[expect(
    clippy::struct_excessive_bools,
    reason = "public bindgen configuration struct with orthogonal codegen and resolution toggles"
)]
#[derive(Clone, Debug)]
pub struct BindgenOptions {
    /// ES module specifier (e.g. `"chart.js"`). `None` emits global bindings (browser/host globals).
    pub module: Option<String>,
    /// Optional allowlist of exported item names; transitively keeps referenced interfaces/classes/types.
    pub include: Vec<String>,
    /// Map standard DOM/Web types (`HTMLElement`, `Document`, `Window`, `MouseEvent`, `Response`, ...)
    /// to `mires_web::*` instead of `JsValue` / opaque stubs.
    pub use_mires_web: bool,
    /// Recognize React components (`React.FC`, `ForwardRefExoticComponent`, `MemoExoticComponent`,
    /// `ComponentType`, JSX-returning functions, `React.Component` subclasses) and emit
    /// `mires_react::extern_components!` blocks along with `mires_react::*` type mappings.
    pub use_mires_react: bool,
    /// Emit top-level `//!` banner, `#![allow(...)]`, and `use mires::prelude::*;` header.
    pub emit_header: bool,
    /// Optional source file label for generated doc banner comments.
    pub source_name: Option<String>,
    /// Follow relative `import` / `export ... from` / `/// <reference path="..." />` declarations
    /// across sibling `.d.ts` files (default: `true`).
    pub follow_imports: bool,
    /// When `true` (default), attempt to expand complex TypeScript utility types (`Omit`, `Pick`,
    /// `Partial`, `Required`, `infer`, `import("...").Type`, deep `node_modules` re-exports) via
    /// the installed Node + `typescript` Compiler API, automatically falling back to the pure-Rust
    /// `.d.ts` parser when `node` or `typescript` is unavailable.
    pub ts_resolve: bool,
}

impl Default for BindgenOptions {
    fn default() -> Self {
        Self {
            module: None,
            include: Vec::new(),
            use_mires_web: false,
            use_mires_react: false,
            emit_header: false,
            source_name: None,
            follow_imports: true,
            ts_resolve: true,
        }
    }
}

impl BindgenOptions {
    /// Returns the explicit target [`ImportMode`] for these options.
    #[must_use]
    pub fn import_mode(&self) -> ImportMode {
        ImportMode::from_module_option(self.module.clone())
    }

    /// Returns the resolved multi-file [`ResolutionMode`] for these options.
    #[must_use]
    pub const fn resolution_mode(&self) -> ResolutionMode {
        match (self.follow_imports, self.ts_resolve) {
            (false, _) => ResolutionMode::SingleFile,
            (true, false) => ResolutionMode::FollowImportsRust,
            (true, true) => ResolutionMode::FollowImportsWithTsc,
        }
    }
}

/// Generated Rust source, non-fatal warnings, and item counts.
#[derive(Clone, Debug)]
pub struct BindgenOutput {
    pub code: String,
    /// Why automatic TypeScript resolution fell back to the Rust loader, if attempted.
    pub ts_fallback: Option<String>,
    /// Requested `--include` targets that did not match any declaration or member.
    pub unmatched_includes: Vec<String>,
    pub warnings: Vec<String>,
    pub stats: BindgenStats,
}

/// Summary counts of emitted TypeScript declarations.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BindgenStats {
    pub functions: usize,
    pub constants: usize,
    pub classes: usize,
    pub interfaces: usize,
    pub type_aliases: usize,
    pub enums: usize,
    pub components: usize,
    pub degraded_types: usize,
}

impl BindgenStats {
    /// Total number of emitted declarations across all item kinds.
    #[must_use]
    pub const fn total_emitted(&self) -> usize {
        self.components
            + self.classes
            + self.interfaces
            + self.functions
            + self.constants
            + self.type_aliases
            + self.enums
    }
}

/// Error returned when resolving, reading, lexing, or parsing a `.d.ts` file fails.
#[derive(Debug)]
pub enum BindgenError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Resolve {
        message: String,
    },
    Lex {
        message: String,
        line: usize,
        column: usize,
    },
    Parse {
        message: String,
        line: usize,
        column: usize,
    },
}

impl fmt::Display for BindgenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "failed to read `{}`: {source}", path.display())
            }
            Self::Resolve { message } => write!(f, "resolution error: {message}"),
            Self::Lex {
                message,
                line,
                column,
            } => write!(f, "lex error at {line}:{column}: {message}"),
            Self::Parse {
                message,
                line,
                column,
            } => write!(f, "parse error at {line}:{column}: {message}"),
        }
    }
}

impl std::error::Error for BindgenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Resolve { .. } | Self::Lex { .. } | Self::Parse { .. } => None,
        }
    }
}

impl From<LexError> for BindgenError {
    fn from(err: LexError) -> Self {
        Self::Lex {
            message: err.message,
            line: err.span.line,
            column: err.span.column,
        }
    }
}

impl From<ParseError> for BindgenError {
    fn from(err: ParseError) -> Self {
        Self::Parse {
            message: err.message,
            line: err.span.line,
            column: err.span.column,
        }
    }
}

/// Generates `mires` Rust bindings from a TypeScript `.d.ts` source string.
pub fn generate_from_dts(
    dts_source: &str,
    options: &BindgenOptions,
) -> Result<BindgenOutput, BindgenError> {
    Ok(ParsedDtsFile::parse_str(dts_source)?
        .resolve_single()
        .index(options)
        .emit())
}

/// Returns `true` when `path` is a TypeScript implementation file (`.ts`, `.tsx`, `.mts`, `.cts`)
/// rather than a declaration file (`.d.ts`, `.d.mts`, `.d.cts`).
///
/// The pure-Rust `.d.ts` parser cannot parse JSX or implementation bodies, so source files must
/// be resolved via the TypeScript Compiler API and fail loudly if that fails.
fn is_ts_source_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".d.ts") || lower.ends_with(".d.mts") || lower.ends_with(".d.cts") {
        return false;
    }
    lower.ends_with(".tsx")
        || lower.ends_with(".ts")
        || lower.ends_with(".mts")
        || lower.ends_with(".cts")
}

/// Reads a `.d.ts` file from disk (optionally pre-resolving via the TypeScript Compiler API when
/// [`BindgenOptions::resolution_mode`] is [`ResolutionMode::FollowImportsWithTsc`], with automatic
/// fallback to the pure-Rust multi-file loader) and generates `mires` Rust bindings.
pub fn generate_from_file(
    path: &Path,
    options: &BindgenOptions,
) -> Result<BindgenOutput, BindgenError> {
    // Verify the entry file is readable up front so missing-file errors surface as `BindgenError::Io`.
    std::fs::metadata(path).map_err(|source| BindgenError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    let is_ts_source = is_ts_source_file(path);
    let mut ts_fallback = None;
    let resolved = match options.resolution_mode() {
        ResolutionMode::FollowImportsWithTsc => {
            match ts_resolve::resolve_with_tsc(path, options.use_mires_react, &options.include)
                .and_then(|dts| ParsedDtsFile::parse_str(&dts).map_err(|err| err.to_string()))
            {
                Ok(file) => file.resolve_single(),
                Err(reason) => {
                    if is_ts_source {
                        return Err(BindgenError::Resolve {
                            message: format!(
                                "failed to resolve TypeScript source file `{}` via the TypeScript compiler API: {reason}",
                                path.display()
                            ),
                        });
                    }
                    ts_fallback = Some(reason);
                    ResolvedDtsProgram::load_file(path, true)?
                }
            }
        }
        ResolutionMode::FollowImportsRust | ResolutionMode::SingleFile if is_ts_source => {
            return Err(BindgenError::Resolve {
                message: format!(
                    "TypeScript source file `{}` requires the TypeScript compiler API resolver; \
                     the pure-Rust `.d.ts` parser cannot parse `.ts`/`.tsx` implementation files \
                     (enable `ts_resolve` and `follow_imports`)",
                    path.display()
                ),
            });
        }
        ResolutionMode::FollowImportsRust => ResolvedDtsProgram::load_file(path, true)?,
        ResolutionMode::SingleFile => ResolvedDtsProgram::load_file(path, false)?,
    };

    let mut output = if options.source_name.is_some() {
        resolved.index(options).emit()
    } else {
        let mut with_source = options.clone();
        with_source.source_name = Some(path.display().to_string());
        resolved.index(&with_source).emit()
    };
    output.ts_fallback = ts_fallback;
    Ok(output)
}

/// Resolves a `.d.ts` file, package directory, or bare npm package specifier relative to the
/// current working directory and generates `mires` Rust bindings.
pub fn generate_from_entry(
    input: &str,
    options: &BindgenOptions,
) -> Result<(ResolvedEntry, BindgenOutput), BindgenError> {
    let entry = resolve_entry_point(input)?;
    let output = generate_from_file(&entry.dts_path, options)?;
    Ok((entry, output))
}

/// Resolves a `.d.ts` file, package directory, or bare npm package specifier relative to `cwd`
/// and generates `mires` Rust bindings.
pub fn generate_from_entry_in(
    input: &str,
    cwd: &Path,
    options: &BindgenOptions,
) -> Result<(ResolvedEntry, BindgenOutput), BindgenError> {
    let entry = resolve_entry_point_from(input, cwd)?;
    let output = generate_from_file(&entry.dts_path, options)?;
    Ok((entry, output))
}

/// Infers an ES module specifier from a `.d.ts` file path.
///
/// Resolution order:
/// 1. Innermost `node_modules/@scope/pkg/...` → `"@scope/pkg"` (translating DefinitelyTyped
///    `@types/<pkg>` → `"<pkg>"` and `@types/<scope>__<pkg>` → `"@<scope>/<pkg>"`)
/// 2. Innermost `node_modules/pkg/...` → `"pkg"`
/// 3. Nearest ancestor `package.json` top-level `"name": "..."` parsed purely in Rust without serde.
#[must_use]
pub fn infer_module_specifier(dts_path: &Path) -> Option<String> {
    if let Some(from_nm) = infer_from_node_modules(dts_path) {
        return Some(from_nm);
    }

    let start_dir = if dts_path.is_dir() {
        dts_path
    } else {
        dts_path.parent()?
    };
    for ancestor in start_dir.ancestors() {
        let pkg_json = ancestor.join("package.json");
        if let Ok(contents) = std::fs::read_to_string(&pkg_json) {
            if let Some(resolve::JsonValue::Object(root)) = resolve::parse_json(&contents) {
                if let Some(resolve::JsonValue::String(name)) = resolve::json_obj_get(&root, "name")
                {
                    if !name.trim().is_empty() {
                        return Some(normalize_types_package_name(name));
                    }
                }
            }
        }
    }
    None
}

fn infer_from_node_modules(dts_path: &Path) -> Option<String> {
    let parts: Vec<String> = dts_path
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => s.to_str().map(str::to_owned),
            _ => None,
        })
        .collect();

    let nm_pos = parts.iter().rposition(|seg| seg == "node_modules")?;
    let after = parts.get(nm_pos + 1..)?;
    let first = after.first()?;
    if first.starts_with('.') {
        return None;
    }

    if first.starts_with('@') {
        let second = after.get(1)?;
        if first == "@types" {
            return Some(translate_definitely_typed(second));
        }
        return Some(format!("{first}/{second}"));
    }

    // Require at least one segment after `pkg` (e.g. `node_modules/pkg/index.d.ts`) or a non-.d.ts
    // directory component so `node_modules/foo.d.ts` isn't mistaken for package `foo.d.ts`.
    if after.len() >= 2 || !first.ends_with(".d.ts") {
        Some(first.clone())
    } else {
        None
    }
}

fn normalize_types_package_name(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("@types/") {
        translate_definitely_typed(rest)
    } else {
        name.to_owned()
    }
}

fn translate_definitely_typed(dt_pkg: &str) -> String {
    if let Some((scope, pkg)) = dt_pkg.split_once("__") {
        if !scope.is_empty() && !pkg.is_empty() {
            return format!("@{scope}/{pkg}");
        }
    }
    dt_pkg.to_owned()
}

#[cfg(test)]
mod tests;
