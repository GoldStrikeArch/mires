//! The link seam: what the dylib knows, handed to `mires-link`.
//!
//! There is no linker, and there is no link step in this crate any more either. A program is the
//! set of JavaScript items reachable from its roots, and working that out needs nothing but the
//! object files — which is why the whole of it (the graph walk, deduplication, chunking, the source
//! map, the `.d.ts`, the report, and the JIR optimizer) lives in the rustc-free
//! `mires-link` crate, with a plain `cargo test` and no `rustc_*` dependency at all.
//!
//! What is left here is everything that only rustc can answer:
//!
//! * an rlib is not a program. It is a bag of objects for a later link to pick from, and rustc
//!   already knows how to build one, so [`link`] hands it straight to `link_binary`.
//! * which objects this crate just wrote, and which rlibs rustc resolved for it, in order
//!   ([`each_linked_rlib`]).
//! * where the output goes.
//! * the text of this crate's own sources, which the source map embeds and which only lives in the
//!   session's source map.
//!
//! Those go into a [`Manifest`], written to the temp directory, and `mires-link --manifest <path>`
//! runs. Its stderr is this process's stderr, so its diagnostics reach the user unchanged; a
//! non-zero exit becomes one rustc error, because the messages have already been printed.

use std::collections::BTreeMap;
#[cfg(any(unix, test))]
use std::ffi::{OsStr, OsString};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(unix)]
use std::time::Duration;

use rustc_codegen_ssa::back::archive::ArArchiveBuilderBuilder;
use rustc_codegen_ssa::back::link::{each_linked_rlib, link_binary};
use rustc_codegen_ssa::diagnostics::LinkRlibError;
use rustc_codegen_ssa::{CompiledModule, CompiledModules, CrateInfo, ModuleKind};
use rustc_metadata::EncodedMetadata;
use rustc_session::config::{OutFileName, OutputFilenames};
use rustc_session::output::{out_filename, OutputType};
use rustc_session::Session;
use rustc_structures::CrateType;

use mires_object::manifest::{Manifest, MANIFEST_VERSION};

/// The environment variable that names the `mires-link` binary, for a build tree that does not keep
/// it beside the dylib.
const BIN_ENV: &str = "MIRES_LINK_BIN";

/// Environment variable pointing link invocations at a running `mires-link --daemon` Unix socket.
#[cfg(any(unix, test))]
const ENV_DAEMON_SOCK: &str = "MIRES_DAEMON_SOCK";

/// Environment variable that bypasses the linker daemon when set to a truthy value.
#[cfg(any(unix, test))]
const ENV_DAEMON_DISABLE: &str = "MIRES_DAEMON_DISABLE";

/// Linker cache directory env knob whose relative paths are resolved against the client's `cwd`.
#[cfg(any(unix, test))]
const ENV_CACHE_DIR: &str = "MIRES_CACHE_DIR";

/// `cargo-mires` test-binary link-wrapper protocol env vars (set when `MIRES_LINK_BIN` points at
/// `cargo-mires` to inject `--test-main <crate>` before execing `MIRES_REAL_JSC_LINK`).
#[cfg(any(unix, test))]
const ENV_LINK_WRAPPER: &str = "MIRES_LINK_WRAPPER";
#[cfg(any(unix, test))]
const ENV_REAL_JSC_LINK: &str = "MIRES_REAL_JSC_LINK";
#[cfg(any(unix, test))]
const ENV_TEST_CRATE_NAME: &str = "MIRES_TEST_CRATE_NAME";

/// Daemon wire protocol version (must match `mires-link/src/daemon.rs::DAEMON_PROTOCOL_VERSION`).
#[cfg(any(unix, test))]
const DAEMON_PROTOCOL_VERSION: u32 = 2;

/// Postcard enum discriminants for `WireDaemonRequest` (`Ping = 0`, `RunManifest = 2`).
#[cfg(any(unix, test))]
const WIRE_REQ_PING: u32 = 0;
#[cfg(any(unix, test))]
const WIRE_REQ_RUN_MANIFEST: u32 = 2;

/// Short liveness-probe timeout matching `cargo-mires`'s `DAEMON_CONTROL_TIMEOUT` so a stopped
/// (`SIGSTOP`) or wedged daemon fails over to local linking promptly instead of hanging.
#[cfg(unix)]
const DAEMON_PING_TIMEOUT: Duration = Duration::from_millis(250);

/// Finite write timeout for forwarding a `RunManifest` frame to the daemon.
#[cfg(unix)]
const DAEMON_LINK_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// Finite read timeout while waiting for a daemon `LinkResult` response.
#[cfg(unix)]
const DAEMON_LINK_READ_TIMEOUT: Duration = Duration::from_secs(180);

/// Postcard enum discriminants for `WireDaemonResponse` (variant indices 0..=3).
#[cfg(any(unix, test))]
const WIRE_RESP_PONG: u32 = 0;
#[cfg(any(unix, test))]
const WIRE_RESP_SHUTTING_DOWN: u32 = 1;
#[cfg(any(unix, test))]
const WIRE_RESP_LINK_RESULT: u32 = 2;
#[cfg(any(unix, test))]
const WIRE_RESP_FALLBACK_REQUIRED: u32 = 3;

/// Maximum accepted frame payload size (64 MiB), matching `mires-link/src/daemon.rs`.
#[cfg(any(unix, test))]
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// The `CodegenBackend::link` hook.
pub(crate) fn link(
    sess: &Session,
    mut compiled_modules: CompiledModules,
    mut crate_info: CrateInfo,
    metadata: EncodedMetadata,
    outputs: &OutputFilenames,
) {
    let program_types: Vec<CrateType> = crate_info
        .crate_types
        .iter()
        .copied()
        .filter(is_program)
        .collect();
    let has_non_program = crate_info.crate_types.iter().any(|ct| !is_program(ct));

    // Link every program crate type (`cdylib`, `bin`, `dylib`) via `mires-link` BEFORE running
    // `link_binary` for any non-program crate types (e.g. `rlib` in a combined `["cdylib", "rlib"]`
    // build), because `link_binary` consumes `compiled_modules` and cleans up its temporary CGU
    // objects.
    if !program_types.is_empty() {
        let mut objects: Vec<PathBuf> = Vec::new();
        for module in compiled_modules
            .modules
            .iter()
            .chain(&compiled_modules.allocator_module)
        {
            if let Some(path) = &module.object {
                objects.push(path.clone());
            }
        }

        for crate_type in program_types {
            let mut rlibs: Vec<PathBuf> = Vec::new();
            if let Err(err) = each_linked_rlib(&crate_info, Some(crate_type), &mut |_, path| {
                rlibs.push(path.to_path_buf());
            }) {
                // The error type is not `Debug`; its variants all mean the same thing here, which
                // is that a dependency has no rlib to read items out of.
                let reason = match err {
                    LinkRlibError::MissingFormat => "no dependency format was computed",
                    LinkRlibError::IncompatibleDependencyFormats { .. } => {
                        "the crate types disagree about how dependencies are linked"
                    }
                    LinkRlibError::NotFound { .. } => "a dependency's rlib is missing",
                    LinkRlibError::OnlyRmetaFound { .. } => "a dependency has metadata but no rlib",
                };
                sess.dcx()
                    .err(format!("mires cannot read the linked rlibs: {reason}"));
            }

            let out = out_filename(sess, crate_type, outputs, crate_info.local_crate_name);
            let output = match out {
                OutFileName::Real(path) => Some(path),
                OutFileName::Stdout => None,
            };
            run(
                sess,
                outputs,
                manifest(
                    sess,
                    format!("{crate_type}"),
                    output,
                    rlibs,
                    objects.clone(),
                ),
            );
        }
    }

    if !has_non_program {
        return;
    }

    // An rlib is not a program: it is a bag of objects for a later link to pick from, and rustc
    // already knows how to build one. Deleting unreachable items here would delete exactly the
    // items the downstream crate is about to ask for. Refresh this member even when every codegen
    // unit came from the incremental cache.
    let crate_name = sess.opts.crate_name.as_deref().unwrap_or_default();
    let name = format!("{crate_name}.mires-sources");
    let path = outputs.temp_path_for_cgu(OutputType::Object, &name);
    let bytes = crate::item::write_object(
        &[],
        crate_name,
        &crate::item::object_identity(sess),
        mires_object::jir::interns::Interns::new(),
        &source_texts(sess),
    );
    if let Err(error) = std::fs::write(&path, bytes) {
        sess.dcx().err(format!(
            "cannot retain source text in `{}`: {error}",
            path.display()
        ));
        return;
    }
    compiled_modules.modules.push(CompiledModule {
        name,
        kind: ModuleKind::Regular,
        object: Some(path),
        global_asm_object: None,
        dwarf_object: None,
        bytecode: None,
        assembly: None,
        llvm_ir: None,
    });
    // Strip already-linked program crate types so `link_binary` only archives non-program outputs
    // (such as `.rlib`) and never invokes a native linker on JavaScript CGU objects.
    crate_info.crate_types.retain(|ct| !is_program(ct));
    link_binary(
        sess,
        &ArArchiveBuilderBuilder,
        compiled_modules,
        crate_info,
        metadata,
        outputs,
        "js",
    );
}

/// Whether a crate type produces a finished program rather than an intermediate archive.
pub(crate) fn is_program(crate_type: &CrateType) -> bool {
    matches!(
        crate_type,
        CrateType::Executable | CrateType::Cdylib | CrateType::Dylib
    )
}

/// Everything the consumer needs and cannot work out for itself.
fn manifest(
    sess: &Session,
    crate_type: String,
    output: Option<PathBuf>,
    rlibs: Vec<PathBuf>,
    objects: Vec<PathBuf>,
) -> Manifest {
    let opts = crate::opts::get().clone();
    let sources = if opts.source_map() {
        source_texts(sess).into_iter().collect()
    } else {
        Vec::new()
    };
    Manifest {
        version: MANIFEST_VERSION,
        opts,
        crate_name: sess.opts.crate_name.clone().unwrap_or_default(),
        crate_type,
        output,
        rlibs,
        objects,
        sources,
    }
}

/// The local sources from this compilation, with rustc's diagnostic path remapping.
///
/// Imported `SourceFile`s from upstream crates live in those crates' own `.rlib` `.mires-sources`
/// members and are skipped so downstream archives never re-embed dependency source texts.
fn source_texts(sess: &Session) -> BTreeMap<String, String> {
    sess.source_map()
        .files()
        .iter()
        .filter(|file| !file.is_imported())
        .filter_map(|file| {
            file.src.as_ref().map(|text| {
                (
                    file.name.prefer_remapped_unconditionally().to_string(),
                    text.to_string(),
                )
            })
        })
        .collect()
}

/// Removes the temporary manifest file on drop across all normal and early-return paths.
struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if std::fs::remove_file(&self.path).is_err() {
            // Best-effort cleanup of a temporary diagnostic manifest file.
        }
    }
}

/// Decoded response returned by `mires-link --daemon`.
#[cfg(any(unix, test))]
#[derive(Debug, Eq, PartialEq)]
enum DaemonResponse {
    Pong {
        pid: u32,
        cached_files: u64,
        cached_partitions: u64,
    },
    ShuttingDown,
    LinkResult {
        exit_code: u8,
        stderr: String,
        stdout: String,
    },
    FallbackRequired {
        reason: String,
    },
}

/// Outcome of attempting to link directly through `MIRES_DAEMON_SOCK`.
#[cfg_attr(
    not(any(unix, test)),
    expect(
        dead_code,
        reason = "Handled and Fallback are only constructed on Unix socket daemon path and tests"
    )
)]
#[derive(Debug, Eq, PartialEq)]
enum DaemonAttempt {
    Handled {
        exit_code: u8,
        stderr: String,
        stdout: String,
    },
    /// Direct daemon RPC was not attempted (disabled, unset, or custom `MIRES_LINK_BIN` wrapper).
    Bypassed,
    /// Direct daemon RPC was attempted and failed over (unreachable, timed out, or rejected);
    /// the local `mires-link` fallback must not re-contact the same daemon socket.
    Fallback,
}

/// Matches `mires-config::parse_env_bool` + `mires-link::env::is_truthy_or_selector`:
/// empty/whitespace and `"0"|"false"|"off"|"no"` (case-insensitive) are falsy; all other
/// non-empty values disable the daemon.
#[cfg(any(unix, test))]
fn is_daemon_disabled_value(raw: Option<&str>) -> bool {
    raw.is_some_and(|val| {
        let trimmed = val.trim();
        !trimmed.is_empty()
            && !(trimmed == "0"
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("no"))
    })
}

#[cfg(any(unix, test))]
fn is_direct_mires_link_bin(path: &Path) -> bool {
    let expected = format!("mires-link{}", std::env::consts::EXE_SUFFIX);
    path.file_name().and_then(|name| name.to_str()) == Some(expected.as_str())
}

/// Decides whether `backend` may talk to `MIRES_DAEMON_SOCK` directly, returning
/// `Some(test_main)` when eligible or `None` when a custom `MIRES_LINK_BIN` wrapper must be
/// spawned instead.
#[cfg(any(unix, test))]
fn resolve_direct_daemon_mode(
    link_bin: Option<&Path>,
    link_wrapper: Option<&OsStr>,
    real_link_bin: Option<&Path>,
    test_crate_name: Option<&str>,
) -> Option<Option<String>> {
    if link_wrapper == Some(OsStr::new("1")) {
        let real_bin = real_link_bin?;
        if !is_direct_mires_link_bin(real_bin) {
            return None;
        }
        let test_main = test_crate_name
            .filter(|name| !name.is_empty())
            .map(ToOwned::to_owned);
        return Some(test_main);
    }
    if let Some(bin) = link_bin {
        if !is_direct_mires_link_bin(bin) {
            return None;
        }
    }
    Some(None)
}

/// Collects UTF-8 `MIRES_*` linker environment variables to forward to `mires-link --daemon`,
/// resolving relative `MIRES_CACHE_DIR` against `cwd` identically to
/// `mires-link/src/daemon.rs::collect_forwarded_env`.
///
/// Forwarding all `MIRES_*` variables (excluding driver/wrapper control vars) guarantees every
/// `mires_config::EnvKnob` is forwarded without duplicating the knob list across crates.
#[cfg(any(unix, test))]
fn collect_forwarded_env_from(
    vars: impl IntoIterator<Item = (OsString, OsString)>,
    cwd: Option<&Path>,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    for (raw_key, raw_val) in vars {
        let (Ok(key), Ok(mut value)) = (raw_key.into_string(), raw_val.into_string()) else {
            continue;
        };
        if !key.starts_with("MIRES_")
            || matches!(
                key.as_str(),
                ENV_DAEMON_SOCK
                    | ENV_DAEMON_DISABLE
                    | BIN_ENV
                    | ENV_LINK_WRAPPER
                    | ENV_REAL_JSC_LINK
                    | ENV_TEST_CRATE_NAME
                    | "MIRES_LINK_ONESHOT_EXIT"
                    | "MIRES_OBJECT_CODEC"
                    | "MIRES_RUSTC_WRAPPER"
                    | "MIRES_WRAPPER_CONFIG"
                    | "MIRES_LEAF_PLAN_OUT"
            )
        {
            continue;
        }
        if key == ENV_CACHE_DIR && !value.is_empty() {
            let path = PathBuf::from(&value);
            if path.is_relative() {
                if let Some(dir) = cwd {
                    value = dir.join(path).to_string_lossy().into_owned();
                }
            }
        }
        env.insert(key, value);
    }
    env
}

/// Encodes a protocol-v2 `WireDaemonRequest::Ping` frame payload (`[0x02, 0x00]`).
#[cfg(any(unix, test))]
fn encode_ping_request() -> io::Result<Vec<u8>> {
    postcard::to_allocvec(&(DAEMON_PROTOCOL_VERSION, WIRE_REQ_PING))
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, format!("encode ping: {err}")))
}

/// Encodes a protocol-v2 `WireDaemonRequest::RunManifest` frame payload bit-for-bit identically to
/// `mires-link/src/daemon.rs::encode_request` using postcard's positional tuple layout.
#[cfg(any(unix, test))]
fn encode_run_manifest_request(
    manifest_path: &Path,
    cwd: Option<&Path>,
    test_main: Option<&str>,
    assert_zero_witness_failures: Option<bool>,
    env: &BTreeMap<String, String>,
) -> io::Result<Vec<u8>> {
    postcard::to_allocvec(&(
        DAEMON_PROTOCOL_VERSION,
        WIRE_REQ_RUN_MANIFEST,
        manifest_path,
        cwd,
        test_main,
        assert_zero_witness_failures,
        env,
    ))
    .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, format!("encode request: {err}")))
}

/// Decodes a protocol-v2 `WireDaemonResponseFrame` payload, rejecting version mismatches, unknown
/// variant discriminants, and trailing bytes.
#[cfg(any(unix, test))]
fn decode_response(bytes: &[u8]) -> io::Result<DaemonResponse> {
    let (version, rest) = postcard::take_from_bytes::<u32>(bytes).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("decode response version: {err}"),
        )
    })?;
    if version != DAEMON_PROTOCOL_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "daemon protocol version mismatch: got {version}, expected {DAEMON_PROTOCOL_VERSION}"
            ),
        ));
    }
    let (variant, rest) = postcard::take_from_bytes::<u32>(rest).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("decode response variant: {err}"),
        )
    })?;
    let (response, trailing) = match variant {
        WIRE_RESP_PONG => {
            let ((pid, cached_files, cached_partitions), rest) =
                postcard::take_from_bytes::<(u32, u64, u64)>(rest).map_err(|err| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("decode Pong: {err}"))
                })?;
            (
                DaemonResponse::Pong {
                    pid,
                    cached_files,
                    cached_partitions,
                },
                rest,
            )
        }
        WIRE_RESP_SHUTTING_DOWN => (DaemonResponse::ShuttingDown, rest),
        WIRE_RESP_LINK_RESULT => {
            let ((exit_code, stderr, stdout), rest) =
                postcard::take_from_bytes::<(u8, String, String)>(rest).map_err(|err| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("decode LinkResult: {err}"),
                    )
                })?;
            (
                DaemonResponse::LinkResult {
                    exit_code,
                    stderr,
                    stdout,
                },
                rest,
            )
        }
        WIRE_RESP_FALLBACK_REQUIRED => {
            let (reason, rest) = postcard::take_from_bytes::<String>(rest).map_err(|err| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("decode FallbackRequired: {err}"),
                )
            })?;
            (DaemonResponse::FallbackRequired { reason }, rest)
        }
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown daemon response variant: {other}"),
            ));
        }
    };
    if !trailing.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing bytes in daemon response frame",
        ));
    }
    Ok(response)
}

#[cfg(any(unix, test))]
fn write_frame<W: io::Write>(writer: &mut W, payload: &[u8]) -> io::Result<()> {
    if payload.is_empty() || payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "daemon frame payload size {} is outside 1..={MAX_FRAME_BYTES}",
                payload.len()
            ),
        ));
    }
    let len = u32::try_from(payload.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "daemon frame length overflow"))?;
    writer.write_all(&len.to_le_bytes())?;
    writer.write_all(payload)?;
    writer.flush()
}

#[cfg(any(unix, test))]
fn read_frame<R: io::Read>(reader: &mut R) -> io::Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid daemon frame length: {len} (max {MAX_FRAME_BYTES})"),
        ));
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

#[cfg(unix)]
fn probe_daemon_alive(socket_path: &Path, timeout: Duration) -> bool {
    use std::os::unix::net::UnixStream;

    let Ok(ping_payload) = encode_ping_request() else {
        return false;
    };
    let Ok(mut stream) = UnixStream::connect(socket_path) else {
        return false;
    };
    if stream.set_write_timeout(Some(timeout)).is_err()
        || stream.set_read_timeout(Some(timeout)).is_err()
    {
        return false;
    }
    if write_frame(&mut stream, &ping_payload).is_err() {
        return false;
    }
    let Ok(reply) = read_frame(&mut stream) else {
        return false;
    };
    matches!(decode_response(&reply), Ok(DaemonResponse::Pong { .. }))
}

#[cfg(unix)]
#[derive(Clone, Copy)]
struct DaemonTimeouts {
    ping: Duration,
    write: Duration,
    read: Duration,
}

#[cfg(unix)]
fn send_run_manifest_over_socket(
    socket_path: &Path,
    manifest_path: &Path,
    cwd: Option<&Path>,
    test_main: Option<&str>,
    env: &BTreeMap<String, String>,
) -> DaemonAttempt {
    send_run_manifest_over_socket_with_timeouts(
        socket_path,
        manifest_path,
        cwd,
        test_main,
        env,
        DaemonTimeouts {
            ping: DAEMON_PING_TIMEOUT,
            write: DAEMON_LINK_WRITE_TIMEOUT,
            read: DAEMON_LINK_READ_TIMEOUT,
        },
    )
}

#[cfg(unix)]
fn send_run_manifest_over_socket_with_timeouts(
    socket_path: &Path,
    manifest_path: &Path,
    cwd: Option<&Path>,
    test_main: Option<&str>,
    env: &BTreeMap<String, String>,
    timeouts: DaemonTimeouts,
) -> DaemonAttempt {
    use std::os::unix::net::UnixStream;

    if !probe_daemon_alive(socket_path, timeouts.ping) {
        return DaemonAttempt::Fallback;
    }

    let resolved_manifest = if manifest_path.is_relative() {
        cwd.map(|dir| dir.join(manifest_path))
            .unwrap_or_else(|| manifest_path.to_path_buf())
    } else {
        manifest_path.to_path_buf()
    };
    let Ok(payload) = encode_run_manifest_request(&resolved_manifest, cwd, test_main, None, env)
    else {
        return DaemonAttempt::Fallback;
    };
    let Ok(mut stream) = UnixStream::connect(socket_path) else {
        return DaemonAttempt::Fallback;
    };
    if stream.set_write_timeout(Some(timeouts.write)).is_err()
        || stream.set_read_timeout(Some(timeouts.read)).is_err()
    {
        return DaemonAttempt::Fallback;
    }
    if write_frame(&mut stream, &payload).is_err() {
        return DaemonAttempt::Fallback;
    }
    let Ok(reply) = read_frame(&mut stream) else {
        return DaemonAttempt::Fallback;
    };
    match decode_response(&reply) {
        Ok(DaemonResponse::LinkResult {
            exit_code,
            stderr,
            stdout,
        }) => DaemonAttempt::Handled {
            exit_code,
            stderr,
            stdout,
        },
        Ok(
            DaemonResponse::FallbackRequired { .. }
            | DaemonResponse::Pong { .. }
            | DaemonResponse::ShuttingDown,
        )
        | Err(_) => DaemonAttempt::Fallback,
    }
}

#[cfg(unix)]
fn try_run_via_daemon(manifest_path: &Path) -> DaemonAttempt {
    if is_daemon_disabled_value(std::env::var(ENV_DAEMON_DISABLE).ok().as_deref()) {
        return DaemonAttempt::Bypassed;
    }
    let Some(socket_path) = std::env::var_os(ENV_DAEMON_SOCK)
        .filter(|val| !val.is_empty())
        .map(PathBuf::from)
    else {
        return DaemonAttempt::Bypassed;
    };
    let link_bin = std::env::var_os(BIN_ENV).map(PathBuf::from);
    let link_wrapper = std::env::var_os(ENV_LINK_WRAPPER);
    let real_link_bin = std::env::var_os(ENV_REAL_JSC_LINK).map(PathBuf::from);
    let test_crate_name = std::env::var(ENV_TEST_CRATE_NAME).ok();
    let Some(test_main) = resolve_direct_daemon_mode(
        link_bin.as_deref(),
        link_wrapper.as_deref(),
        real_link_bin.as_deref(),
        test_crate_name.as_deref(),
    ) else {
        return DaemonAttempt::Bypassed;
    };

    let cwd = std::env::current_dir().ok();
    let env = collect_forwarded_env_from(std::env::vars_os(), cwd.as_deref());
    send_run_manifest_over_socket(
        &socket_path,
        manifest_path,
        cwd.as_deref(),
        test_main.as_deref(),
        &env,
    )
}

#[cfg(not(unix))]
fn try_run_via_daemon(_manifest_path: &Path) -> DaemonAttempt {
    DaemonAttempt::Bypassed
}

#[cfg(unix)]
fn suppress_daemon_on_fallback(cmd: &mut Command, suppress: bool) {
    if suppress {
        cmd.env_remove(ENV_DAEMON_SOCK).env(ENV_DAEMON_DISABLE, "1");
    }
}

#[cfg(not(unix))]
fn suppress_daemon_on_fallback(_cmd: &mut Command, _suppress: bool) {}

/// Writes the manifest and runs `mires-link` over it, preferring a direct Unix-socket RPC to
/// `MIRES_DAEMON_SOCK` when active and failing closed to spawning the `mires-link` CLI otherwise.
fn run(sess: &Session, outputs: &OutputFilenames, manifest: Manifest) {
    let stdout_output = manifest.output.is_none();
    let bytes = match postcard::to_allocvec(&manifest) {
        Ok(bytes) => bytes,
        Err(err) => {
            sess.dcx()
                .err(format!("mires: cannot encode the link manifest: {err}"));
            return;
        }
    };
    let path = outputs.temp_path_for_diagnostic("mires-link-manifest");
    if let Err(err) = std::fs::write(&path, &bytes) {
        sess.dcx()
            .err(format!("mires: cannot write `{}`: {err}", path.display()));
        return;
    }
    let _manifest_guard = TempFileGuard { path: path.clone() };

    let mut suppress_daemon_env = false;
    if !stdout_output {
        match try_run_via_daemon(&path) {
            DaemonAttempt::Handled {
                exit_code,
                stderr,
                stdout,
            } => {
                if !stderr.is_empty() {
                    let mut err_out = io::stderr().lock();
                    if let Err(err) = err_out
                        .write_all(stderr.as_bytes())
                        .and_then(|()| err_out.flush())
                    {
                        sess.dcx()
                            .err(format!("mires: cannot write linker stderr: {err}"));
                    }
                }
                if !stdout.is_empty() {
                    let mut std_out = io::stdout().lock();
                    if let Err(err) = std_out
                        .write_all(stdout.as_bytes())
                        .and_then(|()| std_out.flush())
                    {
                        sess.dcx()
                            .err(format!("mires: cannot write linker stdout: {err}"));
                    }
                }
                if exit_code != 0 {
                    sess.dcx().err("mires: the link step reported errors");
                }
                return;
            }
            DaemonAttempt::Fallback => {
                suppress_daemon_env = true;
            }
            DaemonAttempt::Bypassed => {}
        }
    }

    let Some(binary) = binary(sess) else {
        sess.dcx().err(format!(
            "mires: cannot find the `mires-link` binary. Run `bash scripts/build.sh --locked` \
             from the mires checkout or set `{BIN_ENV}=<path>`"
        ));
        return;
    };
    // Stderr is inherited, so `mires-link`'s diagnostics land on this process's stderr as it writes
    // them, in one piece and in order. Nothing is re-rendered here: the messages a user reads are
    // the ones `mires-link` printed, and the error below only says that the link failed.
    let mut cmd = Command::new(&binary);
    cmd.arg("--manifest").arg(&path);
    suppress_daemon_on_fallback(&mut cmd, suppress_daemon_env);
    let status = cmd.status();
    match status {
        Ok(status) if status.success() => {}
        Ok(_) => {
            sess.dcx().err("mires: the link step reported errors");
        }
        Err(err) => {
            sess.dcx()
                .err(format!("mires: cannot run `{}`: {err}", binary.display()));
        }
    }
}

/// Where the `mires-link` binary is.
///
/// `MIRES_LINK_BIN` wins, for a build tree that keeps the two apart. Otherwise it is the sibling of
/// this dylib, which is where `cargo build -p rustc_codegen_mires -p mires-link` puts both of them —
/// and the dylib's own path is the one rustc was given on the command line, because a dylib loaded
/// into rustc cannot ask for it any other way (`current_exe` is rustc's).
fn binary(sess: &Session) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(BIN_ENV) {
        let path = PathBuf::from(path);
        return path.exists().then_some(path);
    }
    let dylib = sess.opts.unstable_opts.codegen_backend.as_ref()?;
    let sibling = Path::new(dylib)
        .parent()?
        .join(format!("mires-link{}", std::env::consts::EXE_SUFFIX));
    sibling.exists().then_some(sibling)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn wire_request_and_response_encoding_matches_protocol_v2_layout() {
        // Pin exact raw postcard bytes for `WireDaemonRequestFrame { version: 2, payload: Ping }`.
        assert_eq!(
            encode_ping_request().expect("encode ping"),
            vec![0x02, 0x00]
        );

        // Pin exact raw postcard bytes for `WireDaemonRequestFrame { version: 2, payload: RunManifest }`.
        let small_env = BTreeMap::from([("K".to_owned(), "V".to_owned())]);
        let exact_req = encode_run_manifest_request(
            Path::new("/a"),
            Some(Path::new("/b")),
            None,
            None,
            &small_env,
        )
        .expect("encode exact request");
        assert_eq!(
            exact_req,
            vec![
                0x02, 0x02, // version=2, WireDaemonRequest::RunManifest (variant 2)
                0x02, b'/', b'a', // manifest_path="/a"
                0x01, 0x02, b'/', b'b', // cwd=Some("/b")
                0x00, // test_main=None
                0x00, // assert_zero_witness_failures=None
                0x01, 0x01, b'K', 0x01, b'V', // env={"K": "V"}
            ]
        );
        // Pin exact raw postcard decoding for `LinkResult` and `FallbackRequired`.
        assert_eq!(
            decode_response(&[0x02, 0x02, 0x00, 0x01, b'e', 0x01, b'o']).expect("exact LinkResult"),
            DaemonResponse::LinkResult {
                exit_code: 0,
                stderr: "e".to_owned(),
                stdout: "o".to_owned(),
            }
        );
        assert_eq!(
            decode_response(&[0x02, 0x03, 0x01, b'r']).expect("exact FallbackRequired"),
            DaemonResponse::FallbackRequired {
                reason: "r".to_owned(),
            }
        );

        let mut env = BTreeMap::new();
        env.insert("MIRES_CACHE_DIR".to_owned(), "/tmp/cache".to_owned());
        env.insert("MIRES_THREADS".to_owned(), "4".to_owned());

        let manifest_path = Path::new("/work/target/app.manifest");
        let cwd = Some(Path::new("/work"));
        let payload =
            encode_run_manifest_request(manifest_path, cwd, Some("app"), Some(true), &env)
                .expect("encode request");

        // Verify exact postcard protocol v2 header: version=2, WireDaemonRequest::RunManifest=2,
        // then positional fields matching `mires-link/src/daemon.rs`.
        let (version, rest) = postcard::take_from_bytes::<u32>(&payload).expect("version");
        assert_eq!(version, DAEMON_PROTOCOL_VERSION);
        let (variant, rest) = postcard::take_from_bytes::<u32>(rest).expect("variant");
        assert_eq!(variant, WIRE_REQ_RUN_MANIFEST);
        let (dec_manifest, rest) = postcard::take_from_bytes::<PathBuf>(rest).expect("manifest");
        assert_eq!(dec_manifest, manifest_path);
        let (dec_cwd, rest) = postcard::take_from_bytes::<Option<PathBuf>>(rest).expect("cwd");
        assert_eq!(dec_cwd.as_deref(), cwd);
        let (dec_test_main, rest) =
            postcard::take_from_bytes::<Option<String>>(rest).expect("test_main");
        assert_eq!(dec_test_main.as_deref(), Some("app"));
        let (dec_strict, rest) = postcard::take_from_bytes::<Option<bool>>(rest).expect("strict");
        assert_eq!(dec_strict, Some(true));
        let (dec_env, rest) =
            postcard::take_from_bytes::<BTreeMap<String, String>>(rest).expect("env");
        assert_eq!(dec_env, env);
        assert!(rest.is_empty(), "no trailing bytes in request");

        // Frame round-trip for all four `WireDaemonResponse` variants.
        let cases = [
            (
                postcard::to_allocvec(&(
                    DAEMON_PROTOCOL_VERSION,
                    WIRE_RESP_PONG,
                    4242u32,
                    3u64,
                    7u64,
                ))
                .expect("encode Pong"),
                DaemonResponse::Pong {
                    pid: 4242,
                    cached_files: 3,
                    cached_partitions: 7,
                },
            ),
            (
                postcard::to_allocvec(&(DAEMON_PROTOCOL_VERSION, WIRE_RESP_SHUTTING_DOWN))
                    .expect("encode ShuttingDown"),
                DaemonResponse::ShuttingDown,
            ),
            (
                postcard::to_allocvec(&(
                    DAEMON_PROTOCOL_VERSION,
                    WIRE_RESP_LINK_RESULT,
                    1u8,
                    "error: demo\n",
                    "console.log(1);\n",
                ))
                .expect("encode LinkResult"),
                DaemonResponse::LinkResult {
                    exit_code: 1,
                    stderr: "error: demo\n".to_owned(),
                    stdout: "console.log(1);\n".to_owned(),
                },
            ),
            (
                postcard::to_allocvec(&(
                    DAEMON_PROTOCOL_VERSION,
                    WIRE_RESP_FALLBACK_REQUIRED,
                    "sticky env mismatch",
                ))
                .expect("encode FallbackRequired"),
                DaemonResponse::FallbackRequired {
                    reason: "sticky env mismatch".to_owned(),
                },
            ),
        ];

        for (raw, expected) in cases {
            let mut framed = Vec::new();
            write_frame(&mut framed, &raw).expect("write frame");
            let read_back = read_frame(&mut Cursor::new(&framed)).expect("read frame");
            assert_eq!(decode_response(&read_back).expect("decode"), expected);
        }

        // Reject corrupt frames, trailing bytes, unknown variant, and protocol version mismatch.
        assert!(read_frame(&mut Cursor::new(&0u32.to_le_bytes())).is_err());
        assert!(read_frame(&mut Cursor::new(
            &((MAX_FRAME_BYTES as u32) + 1).to_le_bytes()
        ))
        .is_err());
        assert!(read_frame(&mut Cursor::new(&[10u8, 0, 0, 0, 1, 2])).is_err());

        let mut trailing =
            postcard::to_allocvec(&(DAEMON_PROTOCOL_VERSION, WIRE_RESP_SHUTTING_DOWN))
                .expect("encode");
        trailing.push(0xFF);
        assert!(decode_response(&trailing).is_err());

        let bad_ver =
            postcard::to_allocvec(&(DAEMON_PROTOCOL_VERSION + 1, WIRE_RESP_SHUTTING_DOWN))
                .expect("encode");
        assert!(decode_response(&bad_ver).is_err());

        let bad_variant = postcard::to_allocvec(&(DAEMON_PROTOCOL_VERSION, 99u32)).expect("encode");
        assert!(decode_response(&bad_variant).is_err());
    }

    #[test]
    fn daemon_disable_and_env_forwarding_match_mires_link() {
        assert!(!is_daemon_disabled_value(None));
        for falsy in ["", "  ", "0", "false", "FALSE", "off", "OFF", "no", "NO"] {
            assert!(!is_daemon_disabled_value(Some(falsy)), "raw={falsy:?}");
        }
        for truthy in ["1", "true", "TRUE", "on", "yes", "custom"] {
            assert!(is_daemon_disabled_value(Some(truthy)), "raw={truthy:?}");
        }

        let vars = vec![
            (OsString::from("PATH"), OsString::from("/usr/bin")),
            (
                OsString::from("MIRES_DAEMON_SOCK"),
                OsString::from("/tmp/s"),
            ),
            (OsString::from("MIRES_DAEMON_DISABLE"), OsString::from("0")),
            (
                OsString::from("MIRES_LINK_BIN"),
                OsString::from("/bin/mires-link"),
            ),
            (
                OsString::from("MIRES_CACHE_DIR"),
                OsString::from("rel/cache"),
            ),
            (OsString::from("MIRES_THIN_LTO"), OsString::from("on")),
            (OsString::from("MIRES_WITNESS_CHECK"), OsString::from("1")),
        ];
        let cwd = Path::new("/workspace/proj");
        let forwarded = collect_forwarded_env_from(vars, Some(cwd));
        assert_eq!(
            forwarded.get("MIRES_CACHE_DIR").map(String::as_str),
            Some("/workspace/proj/rel/cache")
        );
        assert_eq!(
            forwarded.get("MIRES_THIN_LTO").map(String::as_str),
            Some("on")
        );
        assert_eq!(
            forwarded.get("MIRES_WITNESS_CHECK").map(String::as_str),
            Some("1")
        );
        assert!(!forwarded.contains_key("PATH"));
        assert!(!forwarded.contains_key("MIRES_DAEMON_SOCK"));
        assert!(!forwarded.contains_key("MIRES_DAEMON_DISABLE"));
        assert!(!forwarded.contains_key("MIRES_LINK_BIN"));
    }

    #[test]
    fn direct_daemon_mode_handles_default_test_wrapper_and_custom_wrappers() {
        let direct =
            PathBuf::from("/opt/mires").join(format!("mires-link{}", std::env::consts::EXE_SUFFIX));
        let custom = PathBuf::from("/tmp/mires-link-v1.sh");
        let cargo_mires = PathBuf::from("/opt/mires/cargo-mires");

        // Unset or canonical `mires-link` -> eligible with `test_main = None`.
        assert_eq!(
            resolve_direct_daemon_mode(None, None, None, None),
            Some(None)
        );
        assert_eq!(
            resolve_direct_daemon_mode(Some(&direct), None, None, None),
            Some(None)
        );

        // Custom wrapper binary/script -> must spawn `MIRES_LINK_BIN` instead.
        assert_eq!(
            resolve_direct_daemon_mode(Some(&custom), None, None, None),
            None
        );

        // `cargo mires test` wrapper targeting real `mires-link` -> eligible with `test_main`.
        assert_eq!(
            resolve_direct_daemon_mode(
                Some(&cargo_mires),
                Some(OsStr::new("1")),
                Some(&direct),
                Some("my_crate"),
            ),
            Some(Some("my_crate".to_owned()))
        );
        assert_eq!(
            resolve_direct_daemon_mode(
                Some(&cargo_mires),
                Some(OsStr::new("1")),
                Some(&direct),
                Some(""),
            ),
            Some(None)
        );

        // `cargo mires test` wrapper targeting a custom script or missing real bin -> fallback.
        assert_eq!(
            resolve_direct_daemon_mode(
                Some(&cargo_mires),
                Some(OsStr::new("1")),
                Some(&custom),
                Some("my_crate"),
            ),
            None
        );
        assert_eq!(
            resolve_direct_daemon_mode(
                Some(&cargo_mires),
                Some(OsStr::new("1")),
                None,
                Some("my_crate"),
            ),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_rpc_handles_success_error_fallback_and_missing_socket() {
        use std::os::unix::net::UnixListener;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::thread;

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let make_sock = |label: &str| {
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let name = format!("mires-be-{label}-{}-{id}.sock", std::process::id());
            let candidate = std::env::temp_dir().join(&name);
            if candidate.as_os_str().len() <= 96 {
                candidate
            } else {
                PathBuf::from("/tmp").join(name)
            }
        };

        // 1. Missing socket falls back cleanly.
        let missing = make_sock("missing");
        assert_eq!(
            send_run_manifest_over_socket(
                &missing,
                Path::new("rel.manifest"),
                Some(Path::new("/tmp")),
                None,
                &BTreeMap::new(),
            ),
            DaemonAttempt::Fallback
        );

        // 2. Live mock daemon returning LinkResult (exit 0 and exit 1) & FallbackRequired.
        let sock = make_sock("live");
        let _sock_guard = TempFileGuard { path: sock.clone() };
        let listener = UnixListener::bind(&sock).expect("bind mock daemon socket");

        let server = thread::spawn(move || {
            let responses = [
                postcard::to_allocvec(&(
                    DAEMON_PROTOCOL_VERSION,
                    WIRE_RESP_LINK_RESULT,
                    0u8,
                    "warn: note\n",
                    "ok\n",
                ))
                .expect("encode ok"),
                postcard::to_allocvec(&(
                    DAEMON_PROTOCOL_VERSION,
                    WIRE_RESP_LINK_RESULT,
                    1u8,
                    "error: bad symbol\n",
                    "",
                ))
                .expect("encode err"),
                postcard::to_allocvec(&(
                    DAEMON_PROTOCOL_VERSION,
                    WIRE_RESP_FALLBACK_REQUIRED,
                    "sticky env mismatch",
                ))
                .expect("encode fallback"),
                // Wrong protocol version must fail closed into fallback.
                postcard::to_allocvec(&(DAEMON_PROTOCOL_VERSION + 1, WIRE_RESP_SHUTTING_DOWN))
                    .expect("encode bad version"),
            ];

            let pong_payload = postcard::to_allocvec(&(
                DAEMON_PROTOCOL_VERSION,
                WIRE_RESP_PONG,
                std::process::id(),
                0u64,
                0u64,
            ))
            .expect("encode pong");

            for (idx, resp_payload) in responses.into_iter().enumerate() {
                // Handle the pre-link Ping liveness probe first.
                let (mut ping_stream, _) = listener.accept().expect("accept ping");
                let ping_bytes = read_frame(&mut ping_stream).expect("read ping frame");
                assert_eq!(ping_bytes, encode_ping_request().expect("ping bytes"));
                write_frame(&mut ping_stream, &pong_payload).expect("write pong");

                let (mut stream, _) = listener.accept().expect("accept");
                let req_bytes = read_frame(&mut stream).expect("read request frame");
                let (ver, rest) = postcard::take_from_bytes::<u32>(&req_bytes).expect("ver");
                assert_eq!(ver, DAEMON_PROTOCOL_VERSION);
                let (tag, rest) = postcard::take_from_bytes::<u32>(rest).expect("tag");
                assert_eq!(tag, WIRE_REQ_RUN_MANIFEST);
                let (manifest_path, rest) =
                    postcard::take_from_bytes::<PathBuf>(rest).expect("manifest_path");
                assert_eq!(manifest_path, PathBuf::from("/work/app.manifest"));
                let (cwd, rest) = postcard::take_from_bytes::<Option<PathBuf>>(rest).expect("cwd");
                assert_eq!(cwd, Some(PathBuf::from("/work")));
                let (test_main, rest) =
                    postcard::take_from_bytes::<Option<String>>(rest).expect("test_main");
                let expected_test_main = (idx == 0).then(|| "unit_crate".to_owned());
                assert_eq!(test_main, expected_test_main);
                let (strict, rest) =
                    postcard::take_from_bytes::<Option<bool>>(rest).expect("strict");
                assert_eq!(strict, None);
                let (env, rest) =
                    postcard::take_from_bytes::<BTreeMap<String, String>>(rest).expect("env");
                assert_eq!(env.get("MIRES_THIN_LTO").map(String::as_str), Some("on"));
                assert!(rest.is_empty());
                write_frame(&mut stream, &resp_payload).expect("write response");
            }
        });

        let env = BTreeMap::from([("MIRES_THIN_LTO".to_owned(), "on".to_owned())]);
        let res_ok = send_run_manifest_over_socket(
            &sock,
            Path::new("app.manifest"),
            Some(Path::new("/work")),
            Some("unit_crate"),
            &env,
        );
        assert_eq!(
            res_ok,
            DaemonAttempt::Handled {
                exit_code: 0,
                stderr: "warn: note\n".to_owned(),
                stdout: "ok\n".to_owned(),
            }
        );

        let res_err = send_run_manifest_over_socket(
            &sock,
            Path::new("app.manifest"),
            Some(Path::new("/work")),
            None,
            &env,
        );
        assert_eq!(
            res_err,
            DaemonAttempt::Handled {
                exit_code: 1,
                stderr: "error: bad symbol\n".to_owned(),
                stdout: String::new(),
            }
        );

        let res_fallback = send_run_manifest_over_socket(
            &sock,
            Path::new("app.manifest"),
            Some(Path::new("/work")),
            None,
            &env,
        );
        assert_eq!(res_fallback, DaemonAttempt::Fallback);

        let res_bad_ver = send_run_manifest_over_socket(
            &sock,
            Path::new("app.manifest"),
            Some(Path::new("/work")),
            None,
            &env,
        );
        assert_eq!(res_bad_ver, DaemonAttempt::Fallback);

        server.join().expect("server thread finished cleanly");
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_rpc_fails_over_promptly_on_stopped_or_wedged_daemon() {
        use std::os::unix::net::UnixListener;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::mpsc;
        use std::thread;
        use std::time::Instant;

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let make_sock = |label: &str| {
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let name = format!("mires-be-hang-{label}-{}-{id}.sock", std::process::id());
            let candidate = std::env::temp_dir().join(&name);
            if candidate.as_os_str().len() <= 96 {
                candidate
            } else {
                PathBuf::from("/tmp").join(name)
            }
        };

        // 1. Stopped / wedged daemon that never replies to `Ping` fails over within the short
        //    ping timeout instead of hanging indefinitely.
        let wedged_sock = make_sock("ping");
        let _wedged_guard = TempFileGuard {
            path: wedged_sock.clone(),
        };
        let wedged_listener = UnixListener::bind(&wedged_sock).expect("bind wedged socket");
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let wedged_server = thread::spawn(move || {
            let _accepted = wedged_listener.accept();
            if done_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                // Main test thread already completed and dropped sender.
            }
        });

        let started = Instant::now();
        let res = send_run_manifest_over_socket_with_timeouts(
            &wedged_sock,
            Path::new("app.manifest"),
            Some(Path::new("/work")),
            None,
            &BTreeMap::new(),
            DaemonTimeouts {
                ping: Duration::from_millis(150),
                write: Duration::from_secs(1),
                read: Duration::from_secs(5),
            },
        );
        let elapsed = started.elapsed();
        assert_eq!(res, DaemonAttempt::Fallback);
        assert!(
            elapsed < Duration::from_secs(2),
            "stopped/wedged daemon took too long to fail over: {elapsed:?}"
        );
        if done_tx.send(()).is_err() {
            // Mock server thread already exited.
        }
        wedged_server.join().expect("wedged server finished");

        // 2. Daemon that passes `Ping` but hangs mid-link fails over on `read_timeout`.
        let mid_sock = make_sock("mid");
        let _mid_guard = TempFileGuard {
            path: mid_sock.clone(),
        };
        let mid_listener = UnixListener::bind(&mid_sock).expect("bind mid-hang socket");
        let (mid_tx, mid_rx) = mpsc::channel::<()>();
        let mid_server = thread::spawn(move || {
            let pong = postcard::to_allocvec(&(
                DAEMON_PROTOCOL_VERSION,
                WIRE_RESP_PONG,
                std::process::id(),
                0u64,
                0u64,
            ))
            .expect("encode pong");
            if let Ok((mut s, _)) = mid_listener.accept() {
                if read_frame(&mut s).is_ok() && write_frame(&mut s, &pong).is_err() {
                    // Client closed early after Ping.
                }
            }
            let _held = mid_listener.accept();
            if mid_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                // Main test thread already completed.
            }
        });

        let started_mid = Instant::now();
        let res_mid = send_run_manifest_over_socket_with_timeouts(
            &mid_sock,
            Path::new("app.manifest"),
            Some(Path::new("/work")),
            None,
            &BTreeMap::new(),
            DaemonTimeouts {
                ping: Duration::from_millis(250),
                write: Duration::from_secs(1),
                read: Duration::from_millis(150),
            },
        );
        let elapsed_mid = started_mid.elapsed();
        assert_eq!(res_mid, DaemonAttempt::Fallback);
        assert!(
            elapsed_mid < Duration::from_secs(2),
            "mid-link hung daemon took too long to fail over: {elapsed_mid:?}"
        );
        if mid_tx.send(()).is_err() {
            // Mock server thread already exited.
        }
        mid_server.join().expect("mid-hang server finished");
    }
}
