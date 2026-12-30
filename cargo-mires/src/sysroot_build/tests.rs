use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use mires_config::{PanicTarget, RustOptLevel, Sha256Hex, SysrootKeyInput};

use crate::cli::{PanicFmt, PanicMode};
use crate::toolchain;
use crate::util::TempDirGuard;

use super::lock::KeyLock;
use super::*;

#[test]
fn normalizes_profile_and_emit_args_matching_shell_script() {
    for profile in [
        "js-profile=dev",
        "js-profile=release",
        "js-profile=release-fast",
        "js-profile=release-speed",
        "js-profile=release-size",
    ] {
        assert_eq!(
            normalize_sysroot_emit_args(profile, PanicMode::Unwind),
            "",
            "{profile} (unwind)"
        );
        assert_eq!(
            normalize_sysroot_emit_args(profile, PanicMode::Abort),
            "",
            "{profile} (abort)"
        );
    }
    assert_eq!(
        normalize_sysroot_emit_args(
            "js-opt=on js-minify=on js-opt-passes=link-dedup,sroa js-modules=esm",
            PanicMode::Abort
        ),
        ""
    );
    assert_eq!(
        normalize_sysroot_emit_args("js-profile=unknown", PanicMode::Unwind),
        "js-profile=unknown"
    );
    assert_eq!(
        normalize_sysroot_emit_args("js-profile=report", PanicMode::Unwind),
        "js-profile=report"
    );
}

#[test]
fn compute_sysroot_key_partitions_panic_and_opt_modes() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let dylib = repo_root
        .join("target/release")
        .join(toolchain::current_dylib_filename());
    if !dylib.is_file() {
        return;
    }
    let channel = crate::sysroot::read_pinned_channel(repo_root);
    let spec = repo_root.join("targets/mires32-unwind.json");

    let cases = [
        ("js-profile=dev", PanicMode::Unwind, PanicFmt::Full, None),
        ("js-profile=dev", PanicMode::Abort, PanicFmt::Full, None),
        (
            "js-profile=release-speed",
            PanicMode::Unwind,
            PanicFmt::Full,
            None,
        ),
        (
            "js-profile=release-size",
            PanicMode::Unwind,
            PanicFmt::Full,
            None,
        ),
        (
            "js-profile=release-speed",
            PanicMode::Abort,
            PanicFmt::Full,
            None,
        ),
        (
            "js-profile=release-speed",
            PanicMode::Abort,
            PanicFmt::Minimal,
            None,
        ),
        (
            "js-profile=release-size",
            PanicMode::Unwind,
            PanicFmt::Minimal,
            None,
        ),
        (
            "js-profile=dev",
            PanicMode::Unwind,
            PanicFmt::Full,
            Some(mires_config::RustOptLevel::Oz),
        ),
    ];

    let mut unwind_full_profile_keys = Vec::new();
    let mut abort_full_key = None;
    let mut abort_minimal_key = None;
    let mut unwind_minimal_key = None;
    let mut unwind_full_oz_key = None;
    for (raw_args, panic, panic_fmt, rust_opt_level) in cases {
        let panic_target = match panic {
            PanicMode::Abort => PanicTarget::Abort,
            PanicMode::Unwind => PanicTarget::Unwind {
                target_spec: Some(spec.as_path()),
            },
        };
        let rust_key = compute_sysroot_key(&SysrootKeyInput {
            sources_root: repo_root,
            dylib_path: &dylib,
            channel: &channel,
            panic_target,
            panic_fmt,
            emit_args_raw: raw_args,
            rust_opt_level,
        })
        .unwrap();

        if panic == PanicMode::Unwind && panic_fmt == PanicFmt::Full && rust_opt_level.is_none() {
            unwind_full_profile_keys.push(rust_key.clone());
        }
        if panic == PanicMode::Abort && panic_fmt == PanicFmt::Full {
            abort_full_key = Some(rust_key.clone());
        }
        if panic == PanicMode::Abort && panic_fmt == PanicFmt::Minimal {
            abort_minimal_key = Some(rust_key.clone());
        }
        if panic == PanicMode::Unwind && panic_fmt == PanicFmt::Minimal {
            unwind_minimal_key = Some(rust_key.clone());
        }
        if rust_opt_level == Some(mires_config::RustOptLevel::Oz) {
            unwind_full_oz_key = Some(rust_key);
        }
    }

    // All valid profiles share a single sysroot per (panic mode, panic_fmt, rust_opt_level).
    assert_eq!(unwind_full_profile_keys.len(), 3);
    assert!(unwind_full_profile_keys.windows(2).all(|w| w[0] == w[1]));
    // Distinct panic modes, panic_fmt levels, and rust opt levels produce distinct keys.
    assert_ne!(unwind_full_profile_keys.first(), abort_full_key.as_ref());
    assert_ne!(abort_full_key, abort_minimal_key);
    assert_ne!(
        unwind_full_profile_keys.first(),
        unwind_minimal_key.as_ref()
    );
    assert_ne!(
        unwind_full_profile_keys.first(),
        unwind_full_oz_key.as_ref()
    );
}

#[test]
fn sysroot_rustflags_always_check_cfg_and_gate_minimal_cfg() {
    let dylib_sha = Sha256Hex::parse(&"0123456789abcdef".repeat(4)).unwrap();
    let req_full = SysrootBuildRequest {
        sources_root: Path::new("/mires"),
        cache_root: Path::new("/mires/build"),
        sysroots_dir: Path::new("/mires/build/sysroots"),
        dylib_path: Path::new("/mires/target/release/librustc_codegen_mires.dylib"),
        dylib_sha256: &dylib_sha,
        channel: "nightly",
        panic_target: PanicTarget::Abort,
        panic_fmt: PanicFmt::Full,
        emit_args_raw: "js-profile=release-speed",
        rust_opt_level: None,
        clean: false,
        verbose: false,
    };
    let full_flags = build_sysroot_rustflags(&req_full, "");
    assert!(full_flags.contains(&"--check-cfg=cfg(mires_panic_fmt_minimal)".to_owned()));
    assert!(!full_flags.contains(&"mires_panic_fmt_minimal".to_owned()));
    assert!(full_flags.contains(&"-Ccodegen-units=8".to_owned()));
    assert!(!full_flags.contains(&"-Ccodegen-units=1".to_owned()));

    let req_min = SysrootBuildRequest {
        panic_fmt: PanicFmt::Minimal,
        rust_opt_level: Some(RustOptLevel::Oz),
        ..req_full
    };
    let min_flags = build_sysroot_rustflags(&req_min, "");
    assert!(min_flags.contains(&"--check-cfg=cfg(mires_panic_fmt_minimal)".to_owned()));
    assert!(min_flags
        .windows(2)
        .any(|w| w == ["--cfg", "mires_panic_fmt_minimal"]));
    assert!(min_flags.contains(&"-Copt-level=z".to_owned()));
}

#[test]
fn sysroot_rustflags_absolutizes_relative_dylib_path() {
    let dylib_sha = Sha256Hex::parse(&"0123456789abcdef".repeat(4)).unwrap();
    let rel_dylib = PathBuf::from("dist")
        .join("stage")
        .join("librustc_codegen_mires.so");
    let req = SysrootBuildRequest {
        sources_root: Path::new("/mires"),
        cache_root: Path::new("/mires/build"),
        sysroots_dir: Path::new("/mires/build/sysroots"),
        dylib_path: &rel_dylib,
        dylib_sha256: &dylib_sha,
        channel: "nightly",
        panic_target: PanicTarget::Abort,
        panic_fmt: PanicFmt::Full,
        emit_args_raw: "",
        rust_opt_level: None,
        clean: false,
        verbose: false,
    };
    let flags = build_sysroot_rustflags(&req, "");
    let backend_flag = flags
        .iter()
        .find_map(|f| f.strip_prefix("-Zcodegen-backend="))
        .expect("missing -Zcodegen-backend flag");
    let backend_path = Path::new(backend_flag);
    assert!(
        backend_path.is_absolute(),
        "expected absolute codegen-backend path, got `{backend_flag}`"
    );
    assert!(
        backend_path.ends_with(&rel_dylib),
        "expected `{backend_flag}` to end with `{}`",
        rel_dylib.display()
    );
}

#[test]
fn find_newest_rlib_supports_legacy_deps_and_build_unit_out_layouts() {
    let base = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-rlib").unwrap();
    let legacy_release = base.path().join("legacy");
    let legacy_deps = legacy_release.join("deps");
    fs::create_dir_all(&legacy_deps).unwrap();
    let legacy_core = legacy_deps.join("libcore-0123456789abcdef.rlib");
    fs::write(&legacy_core, b"rlib").unwrap();
    assert_eq!(
        find_newest_rlib(&legacy_release, "libcore-"),
        Some(legacy_core)
    );

    let modern_release = base.path().join("modern");
    let modern_core_out = modern_release
        .join("build")
        .join("core")
        .join("0123456789abcdef")
        .join("out");
    let modern_cb_out = modern_release
        .join("build")
        .join("compiler_builtins")
        .join("fedcba9876543210")
        .join("out");
    fs::create_dir_all(&modern_core_out).unwrap();
    fs::create_dir_all(&modern_cb_out).unwrap();
    let modern_core = modern_core_out.join("libcore-0123456789abcdef.rlib");
    let modern_cb = modern_cb_out.join("libcompiler_builtins-fedcba9876543210.rlib");
    fs::write(&modern_core, b"rlib").unwrap();
    fs::write(&modern_cb, b"rlib").unwrap();
    assert_eq!(
        find_newest_rlib(&modern_release, "libcore-"),
        Some(modern_core)
    );
    assert_eq!(
        find_newest_rlib(&modern_release, "libcompiler_builtins-"),
        Some(modern_cb)
    );
    assert_eq!(find_newest_rlib(&modern_release, "liballoc-"), None);
}

#[test]
fn key_lock_waits_for_concurrent_holder_and_reclaims_stale_locks() {
    let base = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-keylock").unwrap();
    let locks = base.path().join(".locks");

    // 1. Concurrent waiter blocks until the first lock drops, then acquires cleanly.
    let held = KeyLock::acquire_with_timeout(&locks, "k-wait", Duration::from_secs(2)).unwrap();
    let locks_clone = locks.clone();
    let waiter = thread::spawn(move || {
        KeyLock::acquire_with_timeout(&locks_clone, "k-wait", Duration::from_secs(5))
    });
    thread::sleep(Duration::from_millis(120));
    drop(held);
    let acquired = waiter.join().unwrap().expect("waiter should acquire lock");
    drop(acquired);

    // 2. Active lock exceeding timeout errors with a timeout message.
    let _active =
        KeyLock::acquire_with_timeout(&locks, "k-timeout", Duration::from_secs(2)).unwrap();
    let err = KeyLock::acquire_with_timeout(&locks, "k-timeout", Duration::from_millis(120))
        .err()
        .expect("expected timeout error");
    assert!(
        err.to_string().contains("timed out"),
        "unexpected error: {err}"
    );

    // 3. Stale timestamped lock (e.g. crashed Windows/Unix process) is reclaimed immediately.
    let stale_dir = locks.join("k-stale");
    fs::create_dir_all(&stale_dir).unwrap();
    fs::write(stale_dir.join("pid"), std::process::id().to_string()).unwrap();
    fs::write(stale_dir.join("timestamp"), "1").unwrap();
    let reclaimed = KeyLock::acquire_with_timeout(&locks, "k-stale", Duration::from_millis(200))
        .expect("stale lock must be reclaimed");
    drop(reclaimed);
}

#[test]
fn key_lock_stale_remove_failure_backs_off_and_times_out_boundedly() {
    let base = TempDirGuard::create_unique(
        &std::env::temp_dir(),
        "cargo-mires-keylock-stale-remove-fail",
    )
    .unwrap();
    let locks = base.path().join(".locks");
    let stale_dir = locks.join("k-stuck-stale");
    fs::create_dir_all(&stale_dir).unwrap();
    fs::write(stale_dir.join("pid"), std::process::id().to_string()).unwrap();
    fs::write(stale_dir.join("timestamp"), "1").unwrap();

    // 1. Persistent removal failure must back off exponentially and time out deterministically
    //    without depending on wall-clock scheduling jitter under heavy CI load.
    let mut attempts = 0usize;
    let virtual_elapsed = std::cell::Cell::new(Duration::ZERO);
    let mut sleeps = Vec::new();
    let err = KeyLock::acquire_with_hooks(
        &locks,
        "k-stuck-stale",
        Duration::from_millis(600),
        |_| {
            attempts += 1;
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "simulated sharing violation",
            ))
        },
        |_, _| true,
        || virtual_elapsed.get(),
        |dur| {
            sleeps.push(dur);
            virtual_elapsed.set(virtual_elapsed.get() + dur);
        },
    )
    .err()
    .expect("persistent stale-lock removal failure must time out");
    let msg = err.to_string();
    assert!(msg.contains("timed out"), "unexpected error: {msg}");
    assert!(
        msg.contains("simulated sharing violation"),
        "expected removal failure context in error: {msg}"
    );
    // Initial poll is 50ms -> 100ms -> 200ms -> 250ms (clamped to remaining 600ms budget),
    // yielding 5 attempts total (4 backoffs + final timeout check).
    assert_eq!(
        sleeps,
        vec![
            Duration::from_millis(50),
            Duration::from_millis(100),
            Duration::from_millis(200),
            Duration::from_millis(250),
        ]
    );
    assert_eq!(attempts, 5);

    // 2. Transient removal failure followed by success (or NotFound race) recovers cleanly.
    let mut transient_attempts = 0usize;
    let recovered = KeyLock::acquire_with_timeout_and_remover(
        &locks,
        "k-stuck-stale",
        Duration::from_secs(5),
        |dir| {
            transient_attempts += 1;
            if transient_attempts == 1 {
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "transient lock",
                ))
            } else {
                fs::remove_dir_all(dir)?;
                Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "already removed by peer",
                ))
            }
        },
    )
    .expect("transient removal failure must recover once directory is removed");
    assert_eq!(transient_attempts, 2);
    drop(recovered);
}

#[test]
fn rustc_identity_cache_reuses_matching_stamp_and_invalidates_on_change() {
    let base = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-rustc-id").unwrap();
    let rustc_bin = base.path().join("bin").join("rustc");
    let cache_root = base.path().join("cache");
    fs::create_dir_all(rustc_bin.parent().unwrap()).unwrap();
    fs::write(&rustc_bin, b"rustc-binary-v1").unwrap();

    let mut calls = 0usize;
    let id1 = sources::query_rustc_identity_cached_with(
        "nightly-2026-12-14",
        Some(&rustc_bin),
        Some(&cache_root),
        || {
            calls += 1;
            Ok("rustc 1.102.0-nightly\nhost: aarch64-apple-darwin".to_owned())
        },
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(id1, "rustc 1.102.0-nightly\nhost: aarch64-apple-darwin");

    // Second call hits cache without invoking `query_fn`.
    let id2 = sources::query_rustc_identity_cached_with(
        "nightly-2026-12-14",
        Some(&rustc_bin),
        Some(&cache_root),
        || {
            calls += 1;
            Ok("should-not-run".to_owned())
        },
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(id2, id1);

    // Updating the binary invalidates the cache immediately.
    thread::sleep(Duration::from_millis(25));
    fs::write(&rustc_bin, b"rustc-binary-v2-upgraded").unwrap();
    let id3 = sources::query_rustc_identity_cached_with(
        "nightly-2026-12-14",
        Some(&rustc_bin),
        Some(&cache_root),
        || {
            calls += 1;
            Ok("rustc 1.103.0-nightly\nhost: aarch64-apple-darwin".to_owned())
        },
    )
    .unwrap();
    assert_eq!(calls, 2);
    assert_eq!(id3, "rustc 1.103.0-nightly\nhost: aarch64-apple-darwin");

    // Corrupt cache file fails closed and recomputes cleanly.
    let cache_dir = cache_root.join("sha256-cache");
    for entry in fs::read_dir(&cache_dir).unwrap().flatten() {
        fs::write(entry.path(), b"{broken-json").unwrap();
    }
    let id4 = sources::query_rustc_identity_cached_with(
        "nightly-2026-12-14",
        Some(&rustc_bin),
        Some(&cache_root),
        || {
            calls += 1;
            Ok("rustc 1.103.0-nightly\nhost: aarch64-apple-darwin".to_owned())
        },
    )
    .unwrap();
    assert_eq!(calls, 3);
    assert_eq!(id4, id3);
}

#[test]
fn sysroot_key_stat_cache_hits_when_settled_and_invalidates_on_any_change() {
    let base = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-sysroot-key-cache")
        .unwrap();
    let root = base.path().join("src-root");
    let cache = base.path().join("cache");
    fs::create_dir_all(root.join("patches").join("unwind")).unwrap();
    fs::create_dir_all(root.join("mires-std").join("src")).unwrap();
    fs::create_dir_all(root.join("mires-test").join("src")).unwrap();
    fs::create_dir_all(root.join("targets")).unwrap();

    fs::write(root.join("patches").join("001.patch"), b"diff a\n").unwrap();
    fs::write(
        root.join("patches").join("unwind").join("002.patch"),
        b"diff b\n",
    )
    .unwrap();
    fs::write(root.join("mires-std").join("Cargo.toml"), b"[package]\n").unwrap();
    fs::write(
        root.join("mires-std").join("src").join("lib.rs"),
        b"pub fn a() {}\n",
    )
    .unwrap();
    fs::write(
        root.join("mires-test").join("src").join("lib.rs"),
        b"pub fn t() {}\n",
    )
    .unwrap();
    let spec = root.join("targets").join("mires32-unwind.json");
    fs::write(&spec, b"{}\n").unwrap();
    let dylib = base.path().join("fake.dylib");
    fs::write(&dylib, b"dylib").unwrap();
    let dylib_sha = mires_config::sha256_bytes(b"dylib");

    let input = SysrootKeyInput {
        sources_root: &root,
        dylib_path: &dylib,
        channel: "nightly-2026-12-14",
        panic_target: PanicTarget::Unwind {
            target_spec: Some(&spec),
        },
        panic_fmt: PanicFmt::Full,
        emit_args_raw: "js-profile=dev",
        rust_opt_level: None,
    };
    let rustc_id = "rustc 1.102.0-nightly";

    // Within racy window, cache is bypassed (never trusts unsettled files).
    let now_unsettled = SystemTime::now();
    let mut recomputes = 0usize;
    let key_unsettled = compute_sysroot_key_with_identity_cached_at(
        &input,
        &dylib_sha,
        rustc_id,
        Some(&cache),
        now_unsettled,
        || {
            recomputes += 1;
            mires_config::compute_sysroot_key_with_dylib_sha(&input, &dylib_sha, rustc_id)
                .map_err(MiresError::Toolchain)
        },
    )
    .unwrap();
    assert_eq!(recomputes, 1);

    // Once settled, first call populates cache, second call hits cache without recomputing!
    let settled_now = now_unsettled + Duration::from_secs(10);
    let key_populate = compute_sysroot_key_with_identity_cached_at(
        &input,
        &dylib_sha,
        rustc_id,
        Some(&cache),
        settled_now,
        || {
            recomputes += 1;
            mires_config::compute_sysroot_key_with_dylib_sha(&input, &dylib_sha, rustc_id)
                .map_err(MiresError::Toolchain)
        },
    )
    .unwrap();
    assert_eq!(key_populate, key_unsettled);
    assert_eq!(recomputes, 2);

    let key_hit = compute_sysroot_key_with_identity_cached_at(
        &input,
        &dylib_sha,
        rustc_id,
        Some(&cache),
        settled_now,
        || {
            recomputes += 1;
            Err(MiresError::Toolchain("should have hit cache".to_owned()))
        },
    )
    .unwrap();
    assert_eq!(key_hit, key_populate);
    assert_eq!(recomputes, 2);

    // Modifying a file in `mires-std/src/` invalidates the stat digest and recomputes.
    thread::sleep(Duration::from_millis(25));
    fs::write(
        root.join("mires-std").join("src").join("lib.rs"),
        b"pub fn a() -> i32 { 42 }\n",
    )
    .unwrap();
    let settled_after_edit = SystemTime::now() + Duration::from_secs(10);
    let key_after_edit = compute_sysroot_key_with_identity_cached_at(
        &input,
        &dylib_sha,
        rustc_id,
        Some(&cache),
        settled_after_edit,
        || {
            recomputes += 1;
            mires_config::compute_sysroot_key_with_dylib_sha(&input, &dylib_sha, rustc_id)
                .map_err(MiresError::Toolchain)
        },
    )
    .unwrap();
    assert_eq!(recomputes, 3);
    assert_ne!(key_after_edit, key_populate);

    // Changing `dylib_sha` or `panic_fmt` misses and computes a distinct key.
    let other_dylib_sha = mires_config::sha256_bytes(b"dylib-v2");
    let key_other_dylib = compute_sysroot_key_with_identity_cached_at(
        &input,
        &other_dylib_sha,
        rustc_id,
        Some(&cache),
        settled_after_edit,
        || {
            recomputes += 1;
            mires_config::compute_sysroot_key_with_dylib_sha(&input, &other_dylib_sha, rustc_id)
                .map_err(MiresError::Toolchain)
        },
    )
    .unwrap();
    assert_eq!(recomputes, 4);
    assert_ne!(key_other_dylib, key_after_edit);

    // Adding a new patch file invalidates the stat digest.
    fs::write(root.join("patches").join("003-new.patch"), b"diff c\n").unwrap();
    let settled_after_patch = SystemTime::now() + Duration::from_secs(10);
    let key_after_patch = compute_sysroot_key_with_identity_cached_at(
        &input,
        &dylib_sha,
        rustc_id,
        Some(&cache),
        settled_after_patch,
        || {
            recomputes += 1;
            mires_config::compute_sysroot_key_with_dylib_sha(&input, &dylib_sha, rustc_id)
                .map_err(MiresError::Toolchain)
        },
    )
    .unwrap();
    assert_eq!(recomputes, 5);
    assert_ne!(key_after_patch, key_after_edit);
}
