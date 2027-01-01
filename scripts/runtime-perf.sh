#!/usr/bin/env bash
# Keep a fixed floor across PRs. Updating it requires a reviewed commit change.
set -euo pipefail
unset CARGO_INCREMENTAL CARGO_TARGET_DIR
cd "$(git rev-parse --show-toplevel)"
baseline=8b34192317f3e81921e33f7ed33d57bb2600ce7c
root=$PWD
work="$root/build/runtime-perf"
base="$work/$baseline"
matrix=experiments/library-matrix
mode=--quick
allow_port_diff=0
for arg in "$@"; do
	case "$arg" in
		--quick|--full) mode=$arg ;;
		--allow-port-diff) allow_port_diff=1 ;;
		*) echo "usage: npm run perf [-- --quick|--full] [--allow-port-diff]" >&2; exit 2 ;;
	esac
done
if [[ "$allow_port_diff" = 1 ]]; then
	export MIRES_PERF_ALLOW_PORT_DIFF=1
fi

mkdir -p "$work"
if ! mkdir "$work/running"; then
	echo "Another performance run is active. If interrupted, remove $work/running." >&2
	exit 1
fi
trap 'rmdir "$work/running"' EXIT
git cat-file -e "$baseline^{commit}" || { echo "Fetch the pinned baseline ($baseline) first." >&2; exit 1; }
if [[ ! -d "$base/.git" ]]; then
	git clone --quiet --shared --no-checkout "$root" "$base"
	git -C "$base" checkout --quiet --detach "$baseline"
fi
verify_base() {
	if [[ $(git -C "$base" rev-parse HEAD) != "$baseline" || -n $(git -C "$base" status --porcelain) ]]; then
		echo "Dirty or incorrect baseline in $base. Move it aside and rerun." >&2
		exit 1
	fi
}
verify_base
libs=diff,minisearch,lz-string,jmespath
if [[ "$mode" = --full ]]; then
	libs+=,pilot,fflate,marked,earcut,noble-hashes,long,big-js,d3-hierarchy,ky,rbush,alien-signals,d3-force,immutable,tanstack-table,dagre,yjs,acorn,excalidraw,prosemirror,xterm,zod
fi
# Fail fast before expensive compiler and port builds if benchmark sources changed.
node "$matrix/perf/workloads.mjs" --preflight-sources "$base" "$mode" "$libs"
if [[ "$mode" = --full ]]; then
	revision=$(node --input-type=module -e "import {revision} from './$matrix/stress/data.mjs'; console.log(revision)")
	if [[ -z ${ZED_REPO:-} && ! -d ../zed ]]; then
		export ZED_REPO="$work/zed.git"
		git init --quiet --bare "$ZED_REPO"
		if ! git -C "$ZED_REPO" cat-file -e "$revision~19999^{commit}" 2>/dev/null; then
			git -C "$ZED_REPO" fetch --no-tags --depth=20000 https://github.com/zed-industries/zed.git "$revision"
		fi
	fi
	ZED_REPO="$(cd "${ZED_REPO:-../zed}" && pwd)"
	export ZED_REPO
	git -C "$ZED_REPO" cat-file -e "$revision~19999^{commit}"
fi

(
	cd "$base"
	npm ci --ignore-scripts --no-audit --no-fund
	npm ci --prefix "$matrix" --ignore-scripts --no-audit --no-fund
	node "$matrix/tools/prepare-references.mjs"
)
node "$matrix/tools/prepare-references.mjs"
node "$matrix/perf/workloads.mjs" --preflight-bindings "$base" "$mode" "$libs"

for tree in "$base" "$root"; do
	(
		cd "$tree"
		bash scripts/build.sh --locked
		(
			cd "$matrix"
			node tools/build.mjs --library "$libs" --language rust
			node tools/qualify.mjs check --library "$libs" --language rust --environments node
		)
		if [[ "$mode" = --full ]]; then
			npm run build:oss-reference
			node experiments/fingerprintjs-rust/tools/build.mjs --scheduler boundary
			cargo fetch --locked --manifest-path oracle/bench/Cargo.toml
			node oracle/run-bench.mjs --only dioxus,leptos --profiles release-speed --engines node \
				--samples 1 --warmup 1 --iters 5 --json "$tree/build/runtime-perf/frameworks/receipt.json"
		fi
	)
done
if [[ "$mode" = --full ]]; then
	node experiments/tools/minify-oracle.mjs
fi
verify_base
node "$matrix/perf/run.mjs" "$baseline" "$mode" "$libs"
