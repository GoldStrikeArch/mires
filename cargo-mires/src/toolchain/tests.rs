use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use mires_config::{SafeRelPath, Sha256Hex};

use crate::archive;
use crate::cli::{CleanScope, SetupCliOptions, SetupSource, ToolchainCleanOptions};
use crate::sysroot::{read_pinned_channel, sha256_file};
use crate::util::TempDirGuard;

use super::manage::{
    check_checkout_binaries_freshness, check_checkout_binaries_freshness_cached,
    clean_toolchains_in, format_toolchain_list,
};
use super::setup::{resolve_proxy_for_url, setup_toolchain_into};
use super::*;

fn unique_temp_dir(label: &str) -> TempDirGuard {
    TempDirGuard::create_unique(&env::temp_dir(), &format!("cargo-mires-toolchain-{label}"))
        .unwrap()
}

fn create_sample_bundle_archive(work_dir: &Path, version: &str) -> (PathBuf, Sha256Hex) {
    let stage = work_dir.join("bundle-src");
    fs::create_dir_all(stage.join("bin")).unwrap();
    fs::create_dir_all(stage.join("targets")).unwrap();
    let sysroot_lib = stage.join("sysroots/deadbeef/lib/rustlib/mires32-unwind/lib");
    fs::create_dir_all(&sysroot_lib).unwrap();

    let dylib_rel = SafeRelPath::parse(&format!("bin/{}", current_dylib_filename())).unwrap();
    let linker_rel = SafeRelPath::parse(&format!("bin/{}", current_mires_link_filename())).unwrap();
    fs::write(dylib_rel.join_onto(&stage), b"fake-backend-dylib").unwrap();
    fs::write(linker_rel.join_onto(&stage), b"fake-mires-link").unwrap();
    fs::write(stage.join("targets/mires32-unwind.json"), b"{}").unwrap();
    fs::write(sysroot_lib.join("libcore-1.rlib"), b"core").unwrap();
    fs::write(sysroot_lib.join("libcompiler_builtins-1.rlib"), b"cb").unwrap();
    fs::write(sysroot_lib.join("liballoc-1.rlib"), b"alloc").unwrap();
    fs::write(sysroot_lib.join("libstd-1.rlib"), b"std").unwrap();
    fs::write(sysroot_lib.join("libtest-1.rlib"), b"test").unwrap();

    let dylib_sha256 = sha256_file(&dylib_rel.join_onto(&stage)).unwrap();
    let mut prebuilt = BTreeMap::new();
    prebuilt.insert(
        "dev:unwind".to_owned(),
        SafeRelPath::parse("sysroots/deadbeef").unwrap(),
    );

    let manifest = ToolchainManifest {
        schema: MANIFEST_SCHEMA_VERSION,
        version: version.to_owned(),
        channel: DEFAULT_PINNED_CHANNEL.to_owned(),
        host: current_host_triple(),
        dylib: dylib_rel,
        mires_link: linker_rel,
        dylib_sha256,
        target_spec: SafeRelPath::parse("targets/mires32-unwind.json").unwrap(),
        prebuilt_sysroots: prebuilt,
        has_sysroot_sources: false,
    };
    fs::write(
        stage.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let archive_path = work_dir.join(format!("mires-toolchain-v{version}.tar.gz"));
    archive::create_tar_gz(&stage, &archive_path).unwrap();
    let archive_sha = sha256_file(&archive_path).unwrap();
    (archive_path, archive_sha)
}

#[test]
fn resolves_os_cache_dirs_with_mires_home_and_xdg_precedence() {
    assert_eq!(
        resolve_mires_home_from(
            Some(PathBuf::from("/custom/home")),
            Some(PathBuf::from("/xdg")),
            Some(PathBuf::from("/home/u")),
            None,
            None,
            "linux"
        )
        .unwrap(),
        PathBuf::from("/custom/home")
    );
    assert_eq!(
        resolve_mires_home_from(
            None,
            None,
            Some(PathBuf::from("/Users/alice")),
            None,
            None,
            "macos"
        )
        .unwrap(),
        PathBuf::from("/Users/alice/Library/Caches/mires")
    );
    assert_eq!(
        resolve_mires_home_from(
            None,
            Some(PathBuf::from("/Users/alice/.cache")),
            Some(PathBuf::from("/Users/alice")),
            None,
            None,
            "macos"
        )
        .unwrap(),
        PathBuf::from("/Users/alice/.cache/mires")
    );
    assert_eq!(
        resolve_mires_home_from(
            None,
            None,
            Some(PathBuf::from("/home/bob")),
            None,
            None,
            "linux"
        )
        .unwrap(),
        PathBuf::from("/home/bob/.cache/mires")
    );
    assert_eq!(
        resolve_mires_home_from(
            None,
            None,
            None,
            Some(PathBuf::from(r"C:\Users\Eve\AppData\Local")),
            Some(PathBuf::from(r"C:\Users\Eve")),
            "windows"
        )
        .unwrap(),
        PathBuf::from(r"C:\Users\Eve\AppData\Local").join("mires")
    );
}

#[test]
fn round_trips_toolchain_manifest_and_parses_sha256sums() {
    let mut prebuilt = BTreeMap::new();
    prebuilt.insert(
        "dev:unwind".to_owned(),
        SafeRelPath::parse("sysroots/abc").unwrap(),
    );
    let manifest = ToolchainManifest {
        schema: MANIFEST_SCHEMA_VERSION,
        version: "0.1.0".to_owned(),
        channel: DEFAULT_PINNED_CHANNEL.to_owned(),
        host: "aarch64-apple-darwin".to_owned(),
        dylib: SafeRelPath::parse("bin/librustc_codegen_mires.dylib").unwrap(),
        mires_link: SafeRelPath::parse("bin/mires-link").unwrap(),
        dylib_sha256: Sha256Hex::parse(&"a".repeat(64)).unwrap(),
        target_spec: SafeRelPath::parse("targets/mires32-unwind.json").unwrap(),
        prebuilt_sysroots: prebuilt,
        has_sysroot_sources: true,
    };
    let json = serde_json::to_string_pretty(&manifest).unwrap();
    let parsed: ToolchainManifest = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, manifest);

    // Path traversal in manifest fields is rejected at deserialization.
    let evil_json = json.replace("bin/mires-link", "../escape/mires-link");
    assert!(serde_json::from_str::<ToolchainManifest>(&evil_json).is_err());

    let sha_a = Sha256Hex::parse(&"0123456789abcdef".repeat(4)).unwrap();
    let sha_b = Sha256Hex::parse(&"fedcba9876543210".repeat(4)).unwrap();
    let sums = format!(
        "# checksums\n{sha_a}  mires-toolchain-v0.1.0-aarch64-apple-darwin.tar.gz\n\
         {sha_b} *dist/mires-toolchain-v0.1.0-x86_64-unknown-linux-gnu.tar.gz\n"
    );
    assert_eq!(
        parse_sha256sums(&sums, "mires-toolchain-v0.1.0-aarch64-apple-darwin.tar.gz"),
        Some(sha_a)
    );
    assert_eq!(
        parse_sha256sums(
            &sums,
            "mires-toolchain-v0.1.0-x86_64-unknown-linux-gnu.tar.gz"
        ),
        Some(sha_b)
    );
    assert_eq!(parse_sha256sums(&sums, "missing.tar.gz"), None);
}

#[test]
fn setup_from_archive_installs_lists_resolves_and_cleans_toolchain() {
    let root_guard = unique_temp_dir("lifecycle");
    let root = root_guard.path();
    let mires_home = root.join("mires-home");
    let (archive_path, archive_sha) = create_sample_bundle_archive(root, "0.1.0");

    // Bad checksum is strictly rejected before extraction.
    let bad_res = setup_toolchain_into(
        &SetupCliOptions {
            source: SetupSource::LocalArchive(archive_path.clone()),
            sha256: Some(Sha256Hex::parse(&"0".repeat(64)).unwrap()),
            no_rustup: true,
            ..Default::default()
        },
        &mires_home,
    );
    assert!(bad_res.is_err());
    assert!(!mires_home.join("toolchains/v0.1.0").exists());

    // Valid checksum installs cleanly.
    let installed = setup_toolchain_into(
        &SetupCliOptions {
            source: SetupSource::LocalArchive(archive_path),
            sha256: Some(archive_sha),
            no_rustup: true,
            ..Default::default()
        },
        &mires_home,
    )
    .unwrap();
    assert_eq!(installed, mires_home.join("toolchains/v0.1.0"));
    assert!(installed.join("manifest.json").is_file());

    // Resolution with `allow_dev_fallback: false` finds the managed bundle with zero checkout!
    let resolved = resolve_toolchain_source_with(&ResolutionEnv {
        cli_override: None,
        env_root: None,
        current_exe: None,
        mires_home: Some(&mires_home),
        version: "0.1.0",
        allow_dev_fallback: false,
    })
    .unwrap();
    assert!(matches!(
        resolved,
        ToolchainSource::InstalledBundle { ref manifest, .. } if manifest.version == "0.1.0"
    ));

    // `toolchain list` shows the installed version with active marker.
    let listed = format_toolchain_list(&mires_home, "0.1.0").unwrap();
    assert!(listed.contains("v0.1.0 *"), "unexpected list: {listed}");
    assert!(listed.contains("dev:unwind"), "unexpected list: {listed}");

    // Missing toolchain reports structured `NoToolchain` error code.
    let empty_home = root.join("empty-home");
    let missing_err = resolve_toolchain_source_with(&ResolutionEnv {
        cli_override: None,
        env_root: None,
        current_exe: None,
        mires_home: Some(&empty_home),
        version: "0.1.0",
        allow_dev_fallback: false,
    })
    .unwrap_err();
    assert_eq!(missing_err.code(), Some(crate::error::CODE_NO_TOOLCHAIN));
    assert!(
        missing_err.to_string().contains("no Mires toolchain found"),
        "unexpected missing toolchain message: {missing_err}"
    );

    // `toolchain clean --version 0.1.0` removes it cleanly.
    let removed = clean_toolchains_in(
        &mires_home,
        &ToolchainCleanOptions {
            scope: CleanScope::Version("0.1.0".to_owned()),
        },
    )
    .unwrap();
    assert_eq!(removed, vec![mires_home.join("toolchains/v0.1.0")]);
    assert!(!mires_home.join("toolchains/v0.1.0").exists());
}

#[test]
fn default_pinned_channel_matches_workspace_rust_toolchain_toml() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let toml_path = repo_root.join("rust-toolchain.toml");
    if !toml_path.is_file() {
        return;
    }
    assert_eq!(read_pinned_channel(repo_root), DEFAULT_PINNED_CHANNEL);
}

#[test]
fn resolves_proxy_for_download_urls_and_detects_stale_checkout_backend() {
    assert_eq!(
        resolve_proxy_for_url(
            "https://github.com/org/repo/releases/download/v1/a.tar.gz",
            Some("http://https-proxy:8443"),
            Some("http://http-proxy:8080"),
            Some("http://cargo-proxy:3128"),
        )
        .as_deref(),
        Some("http://https-proxy:8443")
    );
    assert_eq!(
        resolve_proxy_for_url(
            "https://github.com/org/repo/releases/download/v1/a.tar.gz",
            None,
            Some("http://http-proxy:8080"),
            Some("http://cargo-proxy:3128"),
        )
        .as_deref(),
        Some("http://cargo-proxy:3128")
    );
    assert_eq!(
        resolve_proxy_for_url(
            "http://example.invalid/a.tar.gz",
            Some("http://https-proxy:8443"),
            Some("http://http-proxy:8080"),
            None,
        )
        .as_deref(),
        Some("http://http-proxy:8080")
    );

    let root_guard = unique_temp_dir("freshness");
    let root = root_guard.path();
    let backend_src = root.join("backend").join("src");
    let release_dir = root.join("target").join("release");
    fs::create_dir_all(&backend_src).unwrap();
    fs::create_dir_all(&release_dir).unwrap();
    let src_file = backend_src.join("lib.rs");
    fs::write(&src_file, "// v1\n").unwrap();
    std::thread::sleep(std::time::Duration::from_millis(25));
    let dylib = release_dir.join(current_dylib_filename());
    let linker = release_dir.join(current_mires_link_filename());
    fs::write(&dylib, b"bin").unwrap();
    fs::write(&linker, b"bin").unwrap();
    assert_eq!(
        check_checkout_binaries_freshness(root, &dylib, &linker),
        None
    );

    std::thread::sleep(std::time::Duration::from_millis(25));
    fs::write(&src_file, "// v2 newer\n").unwrap();
    let warning = check_checkout_binaries_freshness(root, &dylib, &linker)
        .expect("newer backend source must trigger staleness warning");
    assert!(warning.contains("scripts/build.sh"), "{warning}");

    // Also verify edits inside nested linker subdirectories (parallel fan-out path).
    let linker_src = root.join("mires-link").join("src");
    for sub in ["a", "b", "c", "d", "e"] {
        let dir = linker_src.join(sub);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("mod.rs"), "// v1\n").unwrap();
    }
    std::thread::sleep(std::time::Duration::from_millis(25));
    fs::write(&dylib, b"bin-v2").unwrap();
    fs::write(&linker, b"bin-v2").unwrap();
    assert_eq!(
        check_checkout_binaries_freshness(root, &dylib, &linker),
        None
    );

    std::thread::sleep(std::time::Duration::from_millis(25));
    fs::write(linker_src.join("d").join("mod.rs"), "// v2 edited\n").unwrap();
    let linker_warning = check_checkout_binaries_freshness(root, &dylib, &linker)
        .expect("nested linker source edit must trigger staleness warning");
    assert!(linker_warning.contains("mires-link"), "{linker_warning}");
}

#[test]
fn locates_rustup_toolchains_directly_and_rejects_date_or_traversal_collisions() {
    let guard = unique_temp_dir("rustup-direct");
    let toolchains = guard.path().join("toolchains");

    let dated = toolchains.join("nightly-2026-12-14-aarch64-apple-darwin");
    fs::create_dir_all(dated.join("bin")).unwrap();
    fs::write(dated.join("bin").join("rustc"), b"fake").unwrap();

    let musl = toolchains.join("stable-x86_64-unknown-linux-musl");
    fs::create_dir_all(musl.join("bin")).unwrap();
    fs::write(musl.join("bin").join("rustc"), b"fake").unwrap();

    let linked = toolchains.join("mires-custom");
    fs::create_dir_all(linked.join("bin")).unwrap();
    fs::write(linked.join("bin").join("rustc"), b"fake").unwrap();

    let win = toolchains.join("nightly-2026-12-14-x86_64-pc-windows-msvc");
    fs::create_dir_all(win.join("bin")).unwrap();
    fs::write(win.join("bin").join("rustc.exe"), b"fake").unwrap();

    // 1. Exact `<channel>-<host>` O(1) hit.
    assert_eq!(
        locate_rustup_toolchain_dir_in(
            &toolchains,
            "nightly-2026-12-14",
            Some("aarch64-apple-darwin"),
            "rustc"
        ),
        Some(dated)
    );
    // 2. Exact `<channel>` hit (linked toolchain).
    assert_eq!(
        locate_rustup_toolchain_dir_in(
            &toolchains,
            "mires-custom",
            Some("aarch64-apple-darwin"),
            "rustc"
        ),
        Some(linked)
    );
    // 3. Fallback scan matches alternate host triple (`musl`).
    assert_eq!(
        locate_rustup_toolchain_dir_in(
            &toolchains,
            "stable",
            Some("x86_64-unknown-linux-gnu"),
            "rustc"
        ),
        Some(musl)
    );
    // 4. Searching for `nightly` must NOT erroneously match `nightly-2026-12-14-<host>`.
    assert_eq!(
        locate_rustup_toolchain_dir_in(
            &toolchains,
            "nightly",
            Some("aarch64-apple-darwin"),
            "rustc"
        ),
        None
    );
    // 5. Windows `.exe` lookup works cleanly.
    assert_eq!(
        locate_rustup_toolchain_dir_in(
            &toolchains,
            "nightly-2026-12-14",
            Some("x86_64-pc-windows-msvc"),
            "rustc.exe"
        ),
        Some(win)
    );
    // 6. Path traversal / empty channel rejected.
    for bad in ["", ".", "..", "../nightly", "a/b", r"a\b"] {
        assert_eq!(
            locate_rustup_toolchain_dir_in(&toolchains, bad, Some("aarch64-apple-darwin"), "rustc"),
            None,
            "bad channel `{bad}`"
        );
    }

    // 6b. Dual host triples for the same channel fail closed without `settings.toml`, and honor
    //     `default_host_triple` when configured.
    let dual_x86 = toolchains.join("nightly-2026-12-14-x86_64-apple-darwin");
    fs::create_dir_all(dual_x86.join("bin")).unwrap();
    fs::write(dual_x86.join("bin").join("rustc"), b"fake").unwrap();
    assert_eq!(
        locate_rustup_toolchain_dir_in(
            &toolchains,
            "nightly-2026-12-14",
            Some("aarch64-apple-darwin"),
            "rustc"
        ),
        None
    );
    fs::write(
        guard.path().join("settings.toml"),
        "default_host_triple = \"x86_64-apple-darwin\"\n",
    )
    .unwrap();
    assert_eq!(
        locate_rustup_toolchain_dir_in(
            &toolchains,
            "nightly-2026-12-14",
            Some("aarch64-apple-darwin"),
            "rustc"
        ),
        Some(dual_x86)
    );

    // 7. RUSTUP_HOME precedence across platforms.
    assert_eq!(
        resolve_rustup_home_from(
            Some(PathBuf::from("/custom/rustup")),
            Some(PathBuf::from("/home/u")),
            None,
            "linux"
        ),
        Some(PathBuf::from("/custom/rustup"))
    );
    assert_eq!(
        resolve_rustup_home_from(None, Some(PathBuf::from("/Users/a")), None, "macos"),
        Some(PathBuf::from("/Users/a").join(".rustup"))
    );
    assert_eq!(
        resolve_rustup_home_from(None, None, Some(PathBuf::from(r"C:\Users\Eve")), "windows"),
        Some(PathBuf::from(r"C:\Users\Eve").join(".rustup"))
    );
}

#[test]
fn freshness_cache_reuses_within_ttl_and_invalidates_on_expiry_or_binary_change() {
    use std::time::{Duration, SystemTime};

    let guard = unique_temp_dir("freshness-cache");
    let root = guard.path();
    let backend_src = root.join("backend").join("src");
    let release_dir = root.join("target").join("release");
    fs::create_dir_all(&backend_src).unwrap();
    fs::create_dir_all(&release_dir).unwrap();

    let src_file = backend_src.join("lib.rs");
    let dylib = release_dir.join(current_dylib_filename());
    let linker = release_dir.join(current_mires_link_filename());
    fs::write(&src_file, "// v1\n").unwrap();
    std::thread::sleep(Duration::from_millis(25));
    fs::write(&dylib, b"dylib-v1").unwrap();
    fs::write(&linker, b"linker-v1").unwrap();

    let t0 = SystemTime::now();
    assert_eq!(
        check_checkout_binaries_freshness_cached(root, &dylib, &linker, t0),
        None
    );

    // Edit backend source: within 30s TTL with unchanged binaries, cached `None` is reused.
    std::thread::sleep(Duration::from_millis(25));
    fs::write(&src_file, "// v2 edited\n").unwrap();
    assert_eq!(
        check_checkout_binaries_freshness_cached(
            root,
            &dylib,
            &linker,
            t0 + Duration::from_secs(5)
        ),
        None
    );

    // After TTL expires, rescanning detects the newer backend source immediately.
    let after_ttl = check_checkout_binaries_freshness_cached(
        root,
        &dylib,
        &linker,
        t0 + Duration::from_secs(35),
    );
    assert!(
        after_ttl
            .as_deref()
            .is_some_and(|msg| msg.contains("scripts/build.sh")),
        "expected staleness warning after TTL expiry, got {after_ttl:?}"
    );

    // Rebuilding binaries invalidates the cached warning immediately (even within TTL).
    std::thread::sleep(Duration::from_millis(25));
    fs::write(&dylib, b"dylib-v2-rebuilt").unwrap();
    fs::write(&linker, b"linker-v2-rebuilt").unwrap();
    assert_eq!(
        check_checkout_binaries_freshness_cached(
            root,
            &dylib,
            &linker,
            t0 + Duration::from_secs(36)
        ),
        None
    );
}

#[test]
fn cargo_command_for_channel_prefers_direct_toolchain_bin_and_falls_back_to_proxy() {
    let guard = unique_temp_dir("direct-cargo");
    let tc_dir = guard.path().join("nightly-2026-12-14-aarch64-apple-darwin");
    let bin_dir = tc_dir.join("bin");
    fs::create_dir_all(&bin_dir).unwrap();
    let cargo_bin = bin_dir.join(current_cargo_filename());
    let rustc_bin = bin_dir.join(current_rustc_filename());
    fs::write(&cargo_bin, b"cargo").unwrap();
    fs::write(&rustc_bin, b"rustc").unwrap();

    let direct = cargo_command_for_channel_in(Some(&tc_dir), "nightly-2026-12-14", false);
    assert_eq!(Path::new(direct.get_program()), cargo_bin.as_path());
    assert_eq!(direct.get_args().count(), 0);

    let fallback = cargo_command_for_channel_in(None, "nightly-2026-12-14", false);
    assert_eq!(fallback.get_program(), "cargo");
    let args: Vec<_> = fallback
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert_eq!(args, vec!["+nightly-2026-12-14".to_owned()]);
}
