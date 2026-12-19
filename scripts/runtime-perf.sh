#!/usr/bin/env bash
# Keep a fixed floor across PRs. Updating it requires a reviewed commit change.
set -euo pipefail
unset CARGO_INCREMENTAL CARGO_TARGET_DIR
cd "$(git rev-parse --show-toplevel)"
baseline=fd8d7dba59c3b453b8ebe6bfc0e6343145acf1a8
root=$PWD
work="$root/build/runtime-perf"
base="$work/$baseline"
matrix=experiments/library-matrix
mode=${1:---quick}
if [[ $# -gt 1 || ( "$mode" != --quick && "$mode" != --full ) ]]; then
	echo "usage: npm run perf [-- --quick|--full]" >&2
	exit 2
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
	libs+=,pilot,fflate,marked,earcut,noble-hashes,long,big-js,d3-hierarchy,ky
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

for tree in "$base" "$root"; do
	(
		cd "$tree"
		if [[ "$tree" = "$base" ]]; then
			npm ci --ignore-scripts --no-audit --no-fund
			npm ci --prefix "$matrix" --ignore-scripts --no-audit --no-fund
		fi
		node "$matrix/tools/prepare-references.mjs"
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
