#!/usr/bin/env bash
#
# Source-based LLVM coverage for `mires-link` under unit tests and/or the oracle
# suites (`core-tests`, `adversarial-safe`, `wasmi-spec`, `syn-selfhost`).
#
# Uses the pinned nightly toolchain's built-in `llvm-tools` (`llvm-profdata` +
# `llvm-cov`) with `-C instrument-coverage` in an isolated `target/cov` dir so
# the shipped `target/release` compiler is never touched.
#
# Usage:
#   bash scripts/opt-coverage.sh [--unit] [--oracle] [--all] [--out-dir DIR]
#
# Modes:
#   --unit    Run instrumented `mires-link --lib` unit tests (incl. `ssa_fuzz`)
#   --oracle  Run instrumented `mires-link` binary across `core-tests` (js-opt=on)
#   --all     Merge both unit and oracle profiles (default)

set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

unset CARGO_INCREMENTAL

mode="all"
out_dir="$root/build/coverage"
target_dir="$root/target/cov"

while [ "$#" -gt 0 ]; do
	case "$1" in
		--unit) mode="unit" ;;
		--oracle) mode="oracle" ;;
		--all) mode="all" ;;
		--out-dir)
			shift
			out_dir="$1"
			;;
		--out-dir=*) out_dir="${1#--out-dir=}" ;;
		-h|--help)
			sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
			exit 0
			;;
		*)
			echo "opt-coverage.sh: unknown argument: $1" >&2
			exit 2
			;;
	esac
	shift
done

sysroot=$(rustc --print sysroot)
host=$(rustc -vV | awk '/^host:/ { print $2 }')
llvm_bin="$sysroot/lib/rustlib/$host/bin"
llvm_profdata="$llvm_bin/llvm-profdata"
llvm_cov="$llvm_bin/llvm-cov"

if [ ! -x "$llvm_profdata" ] || [ ! -x "$llvm_cov" ]; then
	echo "opt-coverage.sh: missing llvm-tools in $llvm_bin (install with: rustup component add llvm-tools)" >&2
	exit 1
fi

prof_dir="$out_dir/profraw"
rm -rf "$prof_dir"
mkdir -p "$prof_dir" "$out_dir"

objects=()

if [ "$mode" = "unit" ] || [ "$mode" = "all" ]; then
	echo "==> [cov] Building instrumented mires-link unit-test binary (target/cov)"
	test_bin=$(
		CARGO_TARGET_DIR="$target_dir" \
		LLVM_PROFILE_FILE="$prof_dir/build-%p-%m.profraw" \
		RUSTFLAGS="-C instrument-coverage" \
		cargo test -p mires-link --lib --no-run --message-format=json \
			| python3 -c '
import json, sys
for line in sys.stdin:
    try:
        m = json.loads(line)
    except Exception:
        continue
    if m.get("reason") == "compiler-artifact" and m.get("target", {}).get("name") in ("mires-link", "mires_link") and any(k in ("lib", "rlib") for k in m.get("target", {}).get("kind", [])) and m.get("profile", {}).get("test"):
        exe = m.get("executable")
        if exe:
            print(exe)
' | tail -n 1
	)
	if [ -z "$test_bin" ] || [ ! -x "$test_bin" ]; then
		echo "opt-coverage.sh: failed to locate instrumented mires-link unit-test executable" >&2
		exit 1
	fi
	echo "==> [cov] Running mires-link unit tests (MIRES_WITNESS_CHECK=1)"
	LLVM_PROFILE_FILE="$prof_dir/unit-%p-%m.profraw" \
		MIRES_WITNESS_CHECK=1 \
		"$test_bin" --test-threads=4 >/dev/null
	objects+=("$test_bin")
fi

if [ "$mode" = "oracle" ] || [ "$mode" = "all" ]; then
	echo "==> [cov] Building instrumented mires-link release binary (target/cov)"
	CARGO_TARGET_DIR="$target_dir" \
		LLVM_PROFILE_FILE="$prof_dir/build-%p-%m.profraw" \
		RUSTFLAGS="-C instrument-coverage" \
		cargo build --release -p mires-link --bin mires-link
	link_bin="$target_dir/release/mires-link"
	if [ ! -x "$link_bin" ]; then
		echo "opt-coverage.sh: missing instrumented binary at $link_bin" >&2
		exit 1
	fi
	echo "==> [cov] Running core-tests (js-opt=on) under instrumented mires-link"
	LLVM_PROFILE_FILE="$prof_dir/oracle-%p-%m.profraw" \
		MIRES_LINK_BIN="$link_bin" \
		SKIP_BUILD=1 \
		MIRES_WITNESS_CHECK=1 \
		JS_EXTRA_ARGS="js-opt=on" \
		bash scripts/test.sh --require-core \
			05_slice_index 06_num 08_dyn 12_slice_iter 13_sort 21_vec \
			24_enum_repr 37_native_vec 38_native_string 65_flat_abi_spill \
			81_bounds_range 97_slice_lanes 98_product_lanes 101_btree_map_nodes \
			105_slice_iterator_cursor 310_i64_pair_arith 320_r3_loops_bounds \
			421_safe_rust_regressions 442_nested_array_raw_eq \
			465_pod_homogeneous_byte_views 486_str_subslice_ptr_provenance >/dev/null
	objects+=("$link_bin")
fi

profdata="$out_dir/mires-link.profdata"
echo "==> [cov] Merging profiles into $profdata"
"$llvm_profdata" merge -sparse "$prof_dir"/*.profraw -o "$profdata"
rm -rf "$prof_dir"

obj_args=()
for idx in "${!objects[@]}"; do
	if [ "$idx" -eq 0 ]; then
		obj_args+=("${objects[$idx]}")
	else
		obj_args+=("--object" "${objects[$idx]}")
	fi
done

echo "==> [cov] Exporting llvm-cov JSON & Markdown reports to $out_dir"
"$llvm_cov" export \
	"${obj_args[@]}" \
	--instr-profile="$profdata" \
	--summary-only \
	--ignore-filename-regex='(/\.cargo/|/rustlib/|/tests\.rs$)' \
	"$root/mires-link/src" >"$out_dir/llvm-cov-summary.json"

python3 - "$out_dir/llvm-cov-summary.json" "$out_dir/summary.json" "$out_dir/summary.md" "$root" "$mode" <<'PY'
import json, pathlib, sys

cov_path, json_out, md_out, root, mode = sys.argv[1:6]
data = json.loads(pathlib.Path(cov_path).read_text())
files = data["data"][0]["files"]

subsystems = ("opt/", "plan/", "analysis/", "lower/", "link/")
prefix = root.rstrip("/") + "/mires-link/src/"

rows = []
by_sub = {s: {"lines_cov": 0, "lines_tot": 0, "reg_cov": 0, "reg_tot": 0, "fn_cov": 0, "fn_tot": 0, "files": 0} for s in subsystems}
by_sub["other"] = {"lines_cov": 0, "lines_tot": 0, "reg_cov": 0, "reg_tot": 0, "fn_cov": 0, "fn_tot": 0, "files": 0}

for f in files:
    fn = f["filename"]
    if not fn.startswith(prefix):
        continue
    rel = fn[len(prefix):]
    if rel.endswith("tests.rs") or "/tests/" in rel or rel.endswith("ssa_fuzz.rs"):
        continue
    s = f["summary"]
    lc, lt = s["lines"]["covered"], s["lines"]["count"]
    rc, rt = s["regions"]["covered"], s["regions"]["count"]
    fc, ft = s["functions"]["covered"], s["functions"]["count"]
    sub = next((k for k in subsystems if rel.startswith(k)), "other")
    b = by_sub[sub]
    b["lines_cov"] += lc
    b["lines_tot"] += lt
    b["reg_cov"] += rc
    b["reg_tot"] += rt
    b["fn_cov"] += fc
    b["fn_tot"] += ft
    b["files"] += 1
    rows.append({
        "file": "mires-link/src/" + rel,
        "subsystem": sub.rstrip("/"),
        "lines_covered": lc,
        "lines_total": lt,
        "lines_pct": round((100.0 * lc / lt) if lt else 100.0, 2),
        "regions_covered": rc,
        "regions_total": rt,
        "regions_pct": round((100.0 * rc / rt) if rt else 100.0, 2),
        "functions_covered": fc,
        "functions_total": ft,
        "uncovered_lines": lt - lc,
    })

tot_lc = sum(r["lines_covered"] for r in rows)
tot_lt = sum(r["lines_total"] for r in rows)
tot_rc = sum(r["regions_covered"] for r in rows)
tot_rt = sum(r["regions_total"] for r in rows)

opt_rows = [r for r in rows if r["subsystem"] == "opt" and r["lines_total"] >= 40]
opt_rows.sort(key=lambda r: (r["lines_pct"], -r["uncovered_lines"]))

lower_rows = [r for r in rows if r["subsystem"] == "lower" and r["lines_total"] >= 80]
lower_rows.sort(key=lambda r: (r["lines_pct"], -r["uncovered_lines"]))

summary = {
    "mode": mode,
    "totals": {
        "files": len(rows),
        "lines_covered": tot_lc,
        "lines_total": tot_lt,
        "lines_pct": round((100.0 * tot_lc / tot_lt) if tot_lt else 100.0, 2),
        "regions_covered": tot_rc,
        "regions_total": tot_rt,
        "regions_pct": round((100.0 * tot_rc / tot_rt) if tot_rt else 100.0, 2),
    },
    "subsystems": {
        k.rstrip("/"): {
            **v,
            "lines_pct": round((100.0 * v["lines_cov"] / v["lines_tot"]) if v["lines_tot"] else 100.0, 2),
            "regions_pct": round((100.0 * v["reg_cov"] / v["reg_tot"]) if v["reg_tot"] else 100.0, 2),
        }
        for k, v in by_sub.items()
        if v["files"] > 0
    },
    "lowest_opt_files": opt_rows[:20],
    "lowest_lower_files": lower_rows[:20],
}
pathlib.Path(json_out).write_text(json.dumps(summary, indent=2) + "\n")

md = [
    f"# `mires-link` Coverage Report (mode: `{mode}`)",
    "",
    f"- **Overall (`mires-link/src`, excl. test files):** **{summary['totals']['lines_pct']:.2f}%** lines ({tot_lc:,}/{tot_lt:,}), **{summary['totals']['regions_pct']:.2f}%** regions ({tot_rc:,}/{tot_rt:,}) across {len(rows)} files",
    "",
    "## By Subsystem",
    "",
    "| Subsystem | Files | Line Coverage | Region Coverage | Functions |",
    "|---|---:|---:|---:|---:|",
]
for k, v in summary["subsystems"].items():
    md.append(f"| `{k}/` | {v['files']} | {v['lines_pct']:.2f}% ({v['lines_cov']:,}/{v['lines_tot']:,}) | {v['regions_pct']:.2f}% ({v['reg_cov']:,}/{v['reg_tot']:,}) | {v['fn_cov']:,}/{v['fn_tot']:,} |")

md += [
    "",
    "## Lowest-Coverage `opt/` Files (>= 40 lines)",
    "",
    "| File | Line % | Region % | Uncovered Lines |",
    "|---|---:|---:|---:|",
]
for r in opt_rows[:15]:
    md.append(f"| `{r['file']}` | {r['lines_pct']:.2f}% ({r['lines_covered']}/{r['lines_total']}) | {r['regions_pct']:.2f}% | {r['uncovered_lines']} |")

md += [
    "",
    "## Lowest-Coverage `lower/` Files (>= 80 lines)",
    "",
    "| File | Line % | Region % | Uncovered Lines |",
    "|---|---:|---:|---:|",
]
for r in lower_rows[:15]:
    md.append(f"| `{r['file']}` | {r['lines_pct']:.2f}% ({r['lines_covered']}/{r['lines_total']}) | {r['regions_pct']:.2f}% | {r['uncovered_lines']} |")

pathlib.Path(md_out).write_text("\n".join(md) + "\n")
print("\n".join(md[:35]))
PY
echo "==> [cov] Wrote $out_dir/summary.md and $out_dir/summary.json"
