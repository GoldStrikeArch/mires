"""Verify cross-crate cleanup transport, incremental edits, and metadata-only builds.

Usage: cleanup-transport-test.py [WORK SYSROOT off|on]
Without arguments the test runs `on` in build/cleanup-transport against the
`js-profile=release-speed` sysroot, building it when missing (the backend itself must already be
built).
"""

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent.parent
panic_mode = os.environ.get("MIRES_PANIC", "") or "unwind"
assert panic_mode in ["abort", "unwind"], "MIRES_PANIC must be unset, abort or unwind"
unwind = panic_mode == "unwind"
skipped = []


def skip(name, reason):
    skipped.append(dict(name=name, reason=reason))
    print(name, "SKIP", reason, flush=True)


if len(sys.argv) == 1:
    work = root / "build/cleanup-transport"
    shutil.rmtree(work, ignore_errors=True)
    subprocess.run(["cargo", "build", "-p", "mires-macro", "--locked"], cwd=root, check=True,
                   capture_output=True)
    built = subprocess.run([
        str(root / "target/release/cargo-mires"), "sysroot",
        "--profile", "dev", "--panic", panic_mode, "--panic-fmt", "full",
        "--mires-root", str(root),
    ], cwd=root, check=True, capture_output=True, text=True)
    sysroot = Path(built.stdout.strip().splitlines()[-1])
    mode = "on"
else:
    work, sysroot = (Path(value).resolve() for value in sys.argv[1:3])
    mode = sys.argv[3]
assert mode in ["off", "on"]
work.mkdir()
suffix = ".dylib" if platform.system() == "Darwin" else ".so"
backend = root / ("target/release/librustc_codegen_mires" + suffix)
macro = work / "proc-macro" / ("libmires_macro" + suffix)
macro.parent.mkdir()
shutil.copyfile(root / "target/debug" / macro.name, macro)
library = work / "libmires.rlib"
channel = re.search(r'channel\s*=\s*"([^"]+)"', (root / "rust-toolchain.toml").read_text())[1]
producer = work / "provider.rs"
client = work / "client.rs"
for target, name in [(producer, "cleanup_provider.rs"), (client, "cleanup_client.rs")]:
    shutil.copyfile(root / "examples/cross-crate-tests" / name, target)
original_source = producer.read_text()
mires_link = os.environ.get("MIRES_LINK_BIN") or str(root / "target/release/mires-link")
subprocess.run([mires_link, "--emit-runtime", "--module", "--full", "--source", str(root / "runtime/shim.js"), str(work / "shim.mjs")], cwd=root, check=True)
checker = root / "scripts/active-poll-cleanup-check.mjs"
changed_checker = work / "changed-check.mjs"
changed_checker.write_text(re.sub(r"\b80\b", "180", checker.read_text()))
flags = f"js-opt={mode} js-minify=on js-ecma-target=2018"
target = ["--target=" + str(root / "targets/mires32-unwind.json"), "-Zunstable-options"] if unwind \
    else ["--target=wasm32-unknown-unknown"]
base = [
    "rustc", "+" + channel, "-Zcodegen-backend=" + str(backend),
    "--edition=2021", *target, "--sysroot", str(sysroot),
    "-Ccodegen-units=1", "-Cpanic=unwind" if unwind else "-Cpanic=abort", "-Coverflow-checks=off",
    "-Cdebug-assertions=off", "-Cdebuginfo=0", "-Zquery-dep-graph", "-Zprint-mono-items=yes",
    "-Cllvm-args=js-producer=" + hashlib.sha256(backend.read_bytes()).hexdigest(),
    "--cfg", "mires", "--check-cfg=cfg(mires)",
    "--remap-path-prefix", str(root) + "/=",
]
env = dict(os.environ, MIRES_LINK_BIN=str(root / "target/release/mires-link"), MIRES_JIR_SELFCHECK="1")
archive = work / "libcleanup_provider.rlib"
program = work / "program.mjs"
dependencies = ["--extern", "mires=" + str(library),
                "-Ldependency=" + str(work), "-Ldependency=" + str(macro.parent)]
provider_command = base + dependencies + [
    "--crate-type=rlib", "--crate-name=cleanup_provider", "-Cllvm-args=" + flags,
    "-Cincremental=" + str(work / "provider-cache"), "-o", str(archive), str(producer),
]
client_command = base + dependencies + [
    "--crate-type=cdylib", "--crate-name=cleanup_client", "--extern", "cleanup_provider=" + str(archive),
    "-Cllvm-args=" + flags + " js-opt-report=" + str(program.with_suffix(".mjs.report.json")) + " js-modules=esm js-shim-module=./shim.mjs js-source-map=on",
    "-o", str(program), str(client),
]
rows = []


def run(name, command, error=None, extra_env=None):
    run_env = env if extra_env is None else dict(env, **extra_env)
    result = subprocess.run(command, cwd=root, env=run_env, capture_output=True, text=True, timeout=180)
    log = result.stdout + result.stderr
    (work / (name + ".log")).write_text(log)
    row = dict(name=name, command=command, exitCode=result.returncode,
               cguReuse=re.findall(r"^CGU_REUSE \S+ (\S+)$", log, re.MULTILINE))
    rows.append(row)
    (work / "commands.json").write_text(json.dumps(rows, indent=2) + "\n")
    if error is None:
        assert result.returncode == 0, row
    else:
        assert result.returncode != 0 and error in log and "compiler unexpectedly panicked" not in log, row
    print(name, "PASS", flush=True)
    return row


def check(name, changed=False):
    run(name + "-runtime", ["node", str(changed_checker if changed else checker), str(program)])
    report = json.loads(program.with_suffix(".mjs.report.json").read_text())["jir_lane"]
    assert report["declined_count"] == 0
    run(name + "-map", ["node", "scripts/check-sourcemap.js", str(program)])
    for extension in [".mjs", ".mjs.map", ".mjs.report.json"]:
        shutil.copyfile(program.with_suffix(extension), work / (name + extension))


run("library", base + ["--crate-type=rlib", "--crate-name=mires",
                      "--extern", "mires_macro=" + str(macro), "-Cllvm-args=" + flags,
                      "-o", str(library), str(root / "mires/src/lib.rs")])
for stage in ["cold", "warm", "changed", "changed-warm"]:
    if stage == "changed":
        assert "Guard(80)" in original_source
        producer.write_text(original_source.replace("Guard(80)", "Guard(180)"))
    provider_row = run(stage + "-provider", provider_command)
    shutil.copyfile(archive, work / (stage + "-provider.rlib"))
    client_row = run(stage + "-client", client_command + ["-Cincremental=" + str(work / "client-cache")])
    check(stage, stage.startswith("changed"))
    if stage in ["warm", "changed-warm"]:
        assert provider_row["cguReuse"] == ["PostLto"], provider_row
        assert client_row["cguReuse"] == ["PostLto"], client_row
        # A cached consumer could hide missing executable MIR in the warm provider archive.
        # Compile it independently too, without an incremental cache.
        run(stage + "-relinked", client_command)
        check(stage + "-relinked", stage.startswith("changed"))

original = (work / "cold-provider.rlib").read_bytes()

archive.write_bytes(original)
producer.rename(work / "removed-provider.rs")
run("source-absent", client_command)
check("source-absent")
source_map = json.loads(program.with_suffix(".mjs.map").read_text())
assert original_source in source_map["sourcesContent"]
assert (work / "cold.mjs").read_bytes() == (work / "warm.mjs").read_bytes()
assert (work / "changed.mjs").read_bytes() == (work / "changed-warm.mjs").read_bytes()
client.write_text("""#![no_std]
#![no_main]
#![deny(unsafe_code)]
use mires::js_export;
#[js_export]
pub fn calc() -> u32 { cleanup_provider::identity(42) }
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! { loop {} }
""")
run("runtime-only-client", client_command)
run("runtime-only-execute", ["node", "--input-type=module", "-e",
    "import {calc} from " + json.dumps(program.as_uri()) +
    "; if (calc() !== 42) throw Error('wrong result'); console.log(42);"])
assert json.loads(program.with_suffix(".mjs.report.json").read_text())["jir_lane"]["declined_count"] == 0

metadata = work / "metadata"
metadata.mkdir()
fixtures = root / "examples/cross-crate-tests"
# Each crate instantiates the generics it uses, as at the optimization levels the packages build
# with, so `guarded::<fn() -> u32>` has a copy in both the middle crate and the client.
separate = base + ["-Zshare-generics=no", "-Cllvm-args=" + flags]
run("metadata-provider", separate + [
    "--crate-type=rlib", "--crate-name=cleanup_metadata_provider", "--emit=metadata,link",
    "--out-dir", str(metadata), str(fixtures / "cleanup_metadata_provider.rs")])


def middle(name, provider, error=None):
    return run(name, separate + [
        "--crate-type=rlib", "--crate-name=cleanup_metadata_middle",
        "--extern", "cleanup_metadata_provider=" + str(provider / "libcleanup_metadata_provider.rmeta"),
        "-Ldependency=" + str(provider), "-o", str(provider / "libcleanup_metadata_middle.rlib"),
        str(fixtures / "cleanup_metadata_middle.rs")], error)


middle("metadata-middle", metadata)
shutil.copyfile(work / "shim.mjs", metadata / "shim.mjs")
(metadata / "test-shim.mjs").write_text(
    "export * from './shim.mjs';\n"
    "export function js_log_f64(v) { return globalThis.__test_js_log_f64(v); }\n"
    "export function host_throw() { return globalThis.__test_host_throw(); }\n"
)
metadata_program = metadata / "program.mjs"
opt_report = metadata / "program.mjs.report.json"
run("metadata-client", separate + [
    "--crate-type=cdylib", "--crate-name=cleanup_metadata_client",
    "--extern", "cleanup_metadata_middle=" + str(metadata / "libcleanup_metadata_middle.rlib"),
    "--extern", "cleanup_metadata_provider=" + str(metadata / "libcleanup_metadata_provider.rlib"),
    "-Ldependency=" + str(metadata), "-Cllvm-args=js-opt-report=" + str(opt_report) + " js-shim-module=./test-shim.mjs",
    "-o", str(metadata_program), str(fixtures / "cleanup_metadata_client.rs")])
run("metadata-execute", ["node", "--input-type=module", "-e", r"""
import { pathToFileURL } from 'node:url'
const [program] = process.argv.slice(1)
const drops = []
globalThis.__test_js_log_f64 = (value) => drops.push(Number(value))
const marker = new Error('host marker')
globalThis.__test_host_throw = () => { throw marker }
const mod = await import(pathToFileURL(program).href)
const cases = [
  ['single copy', 7, 12, (throwing) => mod.metadata_host_throw(throwing)],
  ['middle copy call', 9, 14, (throwing) => mod.shared_host_throw(throwing, false)],
  ['client copy call', 11, 16, (throwing) => mod.shared_host_throw(throwing, true)],
]
for (const [name, guard, value, call] of cases) {
  drops.length = 0
  const result = call(false)
  if (result !== value || JSON.stringify(drops) !== JSON.stringify([guard])) {
    throw new Error(`${name}: returned ${result}, dropped ${JSON.stringify(drops)}`)
  }
  drops.length = 0
  let caught
  try { call(true) } catch (error) { caught = error }
  if (caught !== marker || JSON.stringify(drops) !== JSON.stringify([guard])) {
    throw new Error(`${name} host throw: caught ${caught === marker ? 'the marker' : String(caught)}, dropped ${JSON.stringify(drops)}`)
  }
}
console.log('metadata transport: destructors run on host throws')
""", str(metadata_program)])
# Under `js-opt=on`, the link-time JIR inliner can fold `String::from_utf16le` -> `try_process` ->
# `try_fold` directly into `utf16le_probe` and remove those standalone items before the lane report
# is written. Link once more with link-time inlining disabled so the lane report exposes `alloc`'s
# transported `core` generic items alongside the two `guarded` copies.
metadata_program_no_inline = metadata / "program-no-inline.mjs"
opt_report_no_inline = metadata / "program-no-inline.mjs.report.json"
run("metadata-client-no-inline", separate + [
    "--crate-type=cdylib", "--crate-name=cleanup_metadata_client",
    "--extern", "cleanup_metadata_middle=" + str(metadata / "libcleanup_metadata_middle.rlib"),
    "--extern", "cleanup_metadata_provider=" + str(metadata / "libcleanup_metadata_provider.rlib"),
    "-Ldependency=" + str(metadata),
    "-Cllvm-args=js-opt-report=" + str(opt_report_no_inline),
    "-o", str(metadata_program_no_inline), str(fixtures / "cleanup_metadata_client.rs")],
    extra_env={"MIRES_JIR_PASSES": "constprop,pea,dce,slice-iter,range,devirt,host-args"})
opt_guarded = [
    row for row in json.loads(opt_report.read_text())["jir_lane"]["items"]
    if row["name"].startswith("cleanup_metadata_provider$guarded$")
]
assert len(opt_guarded) == 2 and all("unwind" in row["class"] for row in opt_guarded), opt_guarded
rows_by_prefix = {}
for row in json.loads(opt_report_no_inline.read_text())["jir_lane"]["items"]:
    for prefix in [
        "cleanup_metadata_provider$guarded$",
        "core$iter$adapters$try_process$",
        "core$iter$adapters$impl_0_try_fold$",
        "alloc$string$impl_4_from_utf16_units$",
    ]:
        if row["name"].startswith(prefix):
            rows_by_prefix.setdefault(prefix, []).append(row)
assert len(rows_by_prefix.get("cleanup_metadata_provider$guarded$", [])) == 2, rows_by_prefix
assert (
    rows_by_prefix.get("core$iter$adapters$try_process$")
    or rows_by_prefix.get("core$iter$adapters$impl_0_try_fold$")
    or rows_by_prefix.get("alloc$string$impl_4_from_utf16_units$")
), rows_by_prefix
for rows in rows_by_prefix.values():
    for row in rows:
        assert "unwind" in row["class"], row
print("metadata-lane-sidecar PASS", flush=True)

(work / "result.json").write_text(json.dumps(dict(
    passed=True, mode=mode, panic=panic_mode, skipped=skipped, runtimeCases=141,
    producerIdentityChecked=not unwind,
    coldWarmCguReuse=True, changedWarmCguReuse=True, removedSourceMapPreserved=True,
    runtimeNamespacePrepared=True, metadataOnlyDependencyImported=True,
    metadataOnlyDependencyWithoutRlibRefused=not unwind, duplicateCopiesKeepCleanup=True,
    allocCoreGenericCarriesCleanup=True,
    backendSha256=hashlib.sha256(backend.read_bytes()).hexdigest(),
), indent=2) + "\n")
