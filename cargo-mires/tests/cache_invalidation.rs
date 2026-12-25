//! End-to-end cache-invalidation tests for `cargo-mires`.
//!
//! Verifies that changing `mires-link` (or its embedded `runtime/shim.js`) forces
//! Cargo to relink the final program crate (and `cargo mires test` binaries)
//! without recompiling cached dependency `.rlib`s, while leaving builds fully
//! cached when `mires-link` is unchanged.

#[cfg(unix)]
mod unix_e2e {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("cargo-mires lives inside the Mires workspace root")
            .to_path_buf()
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "cargo-mires-e2e-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn write_linker_wrapper(path: &Path, tag: &str, real_mires_link: &Path) {
        let script = format!(
            "#!/bin/sh\n\
             # {tag}\n\
             printf '%s:%s\\n' '{tag}' \"$*\" >> \"$MIRES_TEST_LINK_LOG\"\n\
             exec '{}' \"$@\"\n",
            real_mires_link.display()
        );
        fs::write(path, script).expect("write linker wrapper script");
        let mut perms = fs::metadata(path).expect("stat wrapper").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms).expect("chmod wrapper");
    }

    fn find_dep_rlib(target_dir: &Path) -> (PathBuf, SystemTime) {
        let profile_dir = target_dir.join("mires32-unwind").join("debug");
        let mut search_dirs = Vec::new();
        let deps_dir = profile_dir.join("deps");
        if deps_dir.is_dir() {
            search_dirs.push(deps_dir);
        }
        let build_dir = profile_dir.join("build");
        if let Ok(pkgs) = fs::read_dir(&build_dir) {
            for pkg in pkgs.flatten() {
                if let Ok(units) = fs::read_dir(pkg.path()) {
                    for unit in units.flatten() {
                        let out = unit.path().join("out");
                        if out.is_dir() {
                            search_dirs.push(out);
                        }
                    }
                }
            }
        }
        let mut matches = Vec::new();
        for dir in &search_dirs {
            for entry in fs::read_dir(dir).expect("read artifact dir").flatten() {
                let path = entry.path();
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.starts_with("libcache_dep-") && name.ends_with(".rlib") {
                    let mtime = entry
                        .metadata()
                        .expect("stat dep rlib")
                        .modified()
                        .expect("mtime dep rlib");
                    matches.push((path, mtime));
                }
            }
        }
        assert_eq!(
            matches.len(),
            1,
            "expected exactly one libcache_dep-*.rlib under {}, found {:?}",
            profile_dir.display(),
            matches
        );
        matches.pop().expect("one dep rlib")
    }

    fn count_link_invocations(log: &str, tag: &str) -> usize {
        let prefix = format!("{tag}:");
        log.lines()
            .filter(|line| {
                line.starts_with(&prefix)
                    && line.contains("--manifest")
                    && !line.contains("--emit-runtime")
                    && !line.contains("--print-manifest")
            })
            .count()
    }

    fn count_emit_runtime_invocations(log: &str, tag: &str) -> usize {
        let prefix = format!("{tag}:");
        log.lines()
            .filter(|line| line.starts_with(&prefix) && line.contains("--emit-runtime"))
            .count()
    }

    #[test]
    #[ignore = "requires prebuilt release backend (`bash scripts/build.sh --locked`); run with -- --ignored"]
    fn mires_link_hash_change_relinks_program_and_tests_without_recompiling_deps() {
        let root = repo_root();
        let real_mires_link = root.join("target/release/mires-link");
        assert!(
            real_mires_link.is_file(),
            "missing prebuilt `{}`; run `bash scripts/build.sh --locked` first",
            real_mires_link.display()
        );

        let cargo_mires = PathBuf::from(env!("CARGO_BIN_EXE_cargo-mires"));
        let tmp = unique_temp_dir("relink");
        let ws = tmp.join("ws");
        let dep_src = ws.join("dep/src");
        let app_src = ws.join("app/src");
        fs::create_dir_all(&dep_src).expect("create dep/src");
        fs::create_dir_all(&app_src).expect("create app/src");

        fs::write(
            ws.join("Cargo.toml"),
            "[workspace]\nmembers = [\"dep\", \"app\"]\nresolver = \"2\"\n",
        )
        .expect("write workspace Cargo.toml");

        fs::write(
            ws.join("dep/Cargo.toml"),
            "[package]\nname = \"cache_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .expect("write dep Cargo.toml");
        fs::write(
            dep_src.join("lib.rs"),
            "pub fn add_one(x: i32) -> i32 { x + 1 }\n",
        )
        .expect("write dep lib.rs");

        fs::write(
            ws.join("app/Cargo.toml"),
            format!(
                "[package]\n\
                 name = \"cache_app\"\n\
                 version = \"0.1.0\"\n\
                 edition = \"2021\"\n\
                 \n\
                 [lib]\n\
                 crate-type = [\"cdylib\", \"rlib\"]\n\
                 \n\
                 [dependencies]\n\
                 cache_dep = {{ path = \"../dep\" }}\n\
                 mires = {{ path = \"{}\" }}\n",
                root.join("mires").display()
            ),
        )
        .expect("write app Cargo.toml");
        fs::write(
            app_src.join("lib.rs"),
            "use mires::js_export;\n\
             \n\
             #[js_export]\n\
             pub fn bump(x: i32) -> i32 {\n\
                 cache_dep::add_one(x)\n\
             }\n\
             \n\
             #[cfg(test)]\n\
             mod tests {\n\
                 #[test]\n\
                 fn bump_works() {\n\
                     assert_eq!(super::bump(41), 42);\n\
                 }\n\
             }\n",
        )
        .expect("write app lib.rs");

        let wrapper_v1 = tmp.join("mires-link-v1.sh");
        let wrapper_v2 = tmp.join("mires-link-v2.sh");
        write_linker_wrapper(&wrapper_v1, "v1-alpha", &real_mires_link);
        write_linker_wrapper(&wrapper_v2, "v2-beta-different-bytes", &real_mires_link);

        let log_file = tmp.join("link.log");
        let target_dir = tmp.join("target");
        let out_dir = tmp.join("dist");

        let run_build = |wrapper: &Path| {
            let output = Command::new(&cargo_mires)
                .args([
                    "build",
                    // Match the test target and the artifact directory inspected by find_dep_rlib.
                    "--panic",
                    "unwind",
                    "--manifest-path",
                    &ws.join("Cargo.toml").to_string_lossy(),
                    "-p",
                    "cache_app",
                    "--runtime",
                    "external",
                    "--out-dir",
                    &out_dir.to_string_lossy(),
                    "--target-dir",
                    &target_dir.to_string_lossy(),
                    "--mires-root",
                    &root.to_string_lossy(),
                ])
                .env_remove("CARGO_INCREMENTAL")
                .env("MIRES_LINK_BIN", wrapper)
                .env("MIRES_TEST_LINK_LOG", &log_file)
                .output()
                .expect("run cargo-mires build");
            assert!(
                output.status.success(),
                "cargo-mires build failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        };

        // 1. Cold build with wrapper_v1.
        run_build(&wrapper_v1);
        assert!(out_dir.join("cache_app.mjs").is_file());
        assert!(out_dir.join("shim.mjs").is_file());
        let (dep_rlib_path, dep_mtime_before) = find_dep_rlib(&target_dir);
        let log1 = fs::read_to_string(&log_file).expect("read link log 1");
        assert_eq!(count_link_invocations(&log1, "v1-alpha"), 1);
        assert_eq!(count_emit_runtime_invocations(&log1, "v1-alpha"), 1);

        // 2. Rebuild with wrapper_v2 (different mires_link_sha256, identical dylib_sha256).
        //    Must relink `cache_app` via wrapper_v2 while keeping `cache_dep` cached.
        fs::write(&log_file, "").expect("reset link log");
        run_build(&wrapper_v2);
        let (dep_rlib_after, dep_mtime_after) = find_dep_rlib(&target_dir);
        assert_eq!(dep_rlib_after, dep_rlib_path);
        assert_eq!(
            dep_mtime_after, dep_mtime_before,
            "cache_dep rlib should NOT be recompiled when only mires-link changes"
        );
        let log2 = fs::read_to_string(&log_file).expect("read link log 2");
        assert_eq!(
            count_link_invocations(&log2, "v2-beta-different-bytes"),
            1,
            "program crate must relink when mires_link_sha256 changes; log:\n{log2}"
        );
        assert_eq!(
            count_emit_runtime_invocations(&log2, "v2-beta-different-bytes"),
            1
        );

        // 3. Rebuild again with wrapper_v2 unchanged: Cargo must hit cache (0 link calls).
        fs::write(&log_file, "").expect("reset link log");
        run_build(&wrapper_v2);
        let log3 = fs::read_to_string(&log_file).expect("read link log 3");
        assert_eq!(
            count_link_invocations(&log3, "v2-beta-different-bytes"),
            0,
            "program crate should stay cached when mires_link_sha256 is unchanged; log:\n{log3}"
        );
        assert_eq!(
            count_emit_runtime_invocations(&log3, "v2-beta-different-bytes"),
            1
        );

        // 4. `cargo mires test --no-run` must also relink test binaries when mires-link changes.
        let run_test_no_run = |wrapper: &Path| {
            let output = Command::new(&cargo_mires)
                .args([
                    "test",
                    "--no-run",
                    "--manifest-path",
                    &ws.join("Cargo.toml").to_string_lossy(),
                    "-p",
                    "cache_app",
                    "--lib",
                    "--target-dir",
                    &target_dir.to_string_lossy(),
                    "--mires-root",
                    &root.to_string_lossy(),
                ])
                .env_remove("CARGO_INCREMENTAL")
                .env("MIRES_LINK_BIN", wrapper)
                .env("MIRES_TEST_LINK_LOG", &log_file)
                .output()
                .expect("run cargo-mires test --no-run");
            assert!(
                output.status.success(),
                "cargo-mires test --no-run failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        };

        fs::write(&log_file, "").expect("reset link log");
        run_test_no_run(&wrapper_v1);
        let tlog1 = fs::read_to_string(&log_file).expect("read test log 1");
        assert!(
            count_link_invocations(&tlog1, "v1-alpha") >= 1,
            "initial test build should link via v1; log:\n{tlog1}"
        );

        fs::write(&log_file, "").expect("reset link log");
        run_test_no_run(&wrapper_v2);
        let tlog2 = fs::read_to_string(&log_file).expect("read test log 2");
        assert!(
            count_link_invocations(&tlog2, "v2-beta-different-bytes") >= 1,
            "test binary must relink when mires_link_sha256 changes; log:\n{tlog2}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
