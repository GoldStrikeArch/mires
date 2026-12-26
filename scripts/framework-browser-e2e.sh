#!/usr/bin/env bash
# Real-framework headless Chromium browser E2E suite for Mires:
#   1. `sibling-vite-pnpm`: strict pnpm workspace (rust/ outside apps/web/, zero hoisted
#      react/lucide-react), `bindgen --sync --check`, `doctor --project`, `tsc --noEmit`,
#      Vite 8 build, Lucide SVG + out-of-root `bridge.tsx` re-anchoring + Radix `Slot` `asChild`.
#   2. `npm-tsx-consumer`: `cargo mires pack --verify` compiling local shadcn-style `.tsx` +
#      `./cn.ts` into `_mires_local/*.mjs`, installed into a clean Cargo-free / plugin-free
#      Vite 8 + Tailwind CSS v4 consumer app verifying interactivity + computed `@source` CSS.
#   3. `nextjs-rsc`: Next.js 16 (Turbopack) App Router importing BOTH plain Rust
#      `formatServerGreeting` (Server Component) AND interactive `Counter` from ONE
#      `"virtual:mires"` import with ZERO `chunk = "..."`, verifying SSR HTML + hydration.
#   4. `vite-hmr-loader`: Vite 8 dev server with mixed Rust component + `loader` module,
#      verifying Fast Refresh preserves state on component edits AND loader edits propagate to
#      the React Router v7 route HMR boundary without a manual page refresh.
#
# Usage:
#   bash scripts/framework-browser-e2e.sh
#   bash scripts/framework-browser-e2e.sh --scenario sibling-vite-pnpm
#   bash scripts/framework-browser-e2e.sh --scenario nextjs-rsc --skip-install

set -euo pipefail
unset CARGO_INCREMENTAL

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
e2e_dir="$root/oracle/framework-browser-e2e"
cargo_mires="$root/target/release/cargo-mires"

ALL_SCENARIOS=(
	"sibling-vite-pnpm"
	"npm-tsx-consumer"
	"nextjs-rsc"
	"vite-hmr-loader"
)

selected_scenarios=()
skip_install=0

usage() {
	cat <<'EOF'
usage: bash scripts/framework-browser-e2e.sh [options]

Options:
  --scenario <name>   Run a specific scenario (repeatable or comma-separated):
                      sibling-vite-pnpm | npm-tsx-consumer | nextjs-rsc | vite-hmr-loader | all
  --skip-install      Skip `pnpm install` in oracle/framework-browser-e2e
  -h, --help          Show this help text
EOF
}

while [ "$#" -gt 0 ]; do
	case "$1" in
		--scenario)
			if [ "$#" -lt 2 ]; then
				echo "framework-browser-e2e.sh: --scenario requires a name" >&2
				exit 2
			fi
			IFS=',' read -r -a parts <<<"$2"
			for part in "${parts[@]}"; do
				if [ "$part" = "all" ]; then
					selected_scenarios=("${ALL_SCENARIOS[@]}")
				else
					selected_scenarios+=("$part")
				fi
			done
			shift 2
			;;
		--skip-install)
			skip_install=1
			shift
			;;
		-h|--help)
			usage
			exit 0
			;;
		*)
			echo "framework-browser-e2e.sh: unknown option: $1" >&2
			usage >&2
			exit 2
			;;
	esac
done

if [ "${#selected_scenarios[@]}" -eq 0 ]; then
	selected_scenarios=("${ALL_SCENARIOS[@]}")
fi

for sc in "${selected_scenarios[@]}"; do
	valid=0
	for known in "${ALL_SCENARIOS[@]}"; do
		if [ "$sc" = "$known" ]; then
			valid=1
			break
		fi
	done
	if [ "$valid" -eq 0 ]; then
		echo "framework-browser-e2e.sh: unknown scenario '$sc' (expected one of: ${ALL_SCENARIOS[*]})" >&2
		exit 2
	fi
done

if [ ! -x "$cargo_mires" ]; then
	echo "framework-browser-e2e.sh: missing $cargo_mires (run 'bash scripts/build.sh --locked')" >&2
	exit 1
fi

for cmd in node pnpm; do
	if ! command -v "$cmd" >/dev/null 2>&1; then
		echo "framework-browser-e2e.sh: required command '$cmd' not found on PATH" >&2
		exit 1
	fi
done

tmp=$(cd -- "$(mktemp -d)" && pwd -P)
target_dir="$tmp/target"
mkdir -p "$target_dir"

vite_hmr_lib_rs="$e2e_dir/scenarios/vite-hmr-loader/src/lib.rs"
vite_hmr_backup="$tmp/vite-hmr-loader.lib.rs.orig"
cp "$vite_hmr_lib_rs" "$vite_hmr_backup"

temp_lockfiles=()
cleanup() {
	if [ -f "$vite_hmr_backup" ]; then
		cp "$vite_hmr_backup" "$vite_hmr_lib_rs" || true
	fi
	for lf in ${temp_lockfiles[@]+"${temp_lockfiles[@]}"}; do
		rm -f "$lf" || true
	done
	rm -rf "$tmp"
}
trap cleanup EXIT

stage_cargo_lock() {
	local crate_dir=$1
	if [ ! -f "$crate_dir/Cargo.lock" ]; then
		cp "$root/Cargo.lock" "$crate_dir/Cargo.lock"
		temp_lockfiles+=("$crate_dir/Cargo.lock")
	fi
}

if [ "$skip_install" -eq 0 ]; then
	echo "==> [framework-browser-e2e] Installing pnpm workspace dependencies in oracle/framework-browser-e2e"
	pnpm --dir "$e2e_dir" install
fi

export CARGO_MIRES_BIN="$cargo_mires"
export MIRES_ROOT="$root"
export MIRES_E2E_TARGET_DIR="$target_dir"

run_sibling_vite_pnpm() {
	echo "==> [framework-browser-e2e] Scenario 1/4: sibling-vite-pnpm"
	local sc_dir="$e2e_dir/scenarios/sibling-vite-pnpm"
	local rust_dir="$sc_dir/rust"
	local web_dir="$sc_dir/apps/web"

	stage_cargo_lock "$rust_dir"

	# Verify strict pnpm isolation: neither react nor lucide-react is hoisted above apps/web.
	for ancestor in "$rust_dir" "$sc_dir" "$e2e_dir/scenarios" "$e2e_dir" "$root"; do
		if [ -e "$ancestor/node_modules/react" ]; then
			echo "framework-browser-e2e.sh: unexpected hoisted react at $ancestor/node_modules/react" >&2
			exit 1
		fi
		if [ -e "$ancestor/node_modules/lucide-react" ]; then
			echo "framework-browser-e2e.sh: unexpected hoisted lucide-react at $ancestor/node_modules/lucide-react" >&2
			exit 1
		fi
	done

	"$cargo_mires" bindgen --sync --manifest-path "$rust_dir/Cargo.toml"
	"$cargo_mires" bindgen --sync --check --manifest-path "$rust_dir/Cargo.toml"
	if ! grep -q 'pub fn Sparkles' "$rust_dir/src/bindings/lucide.rs"; then
		echo "framework-browser-e2e.sh: expected Sparkles binding in $rust_dir/src/bindings/lucide.rs" >&2
		exit 1
	fi

	"$cargo_mires" types \
		--manifest-path "$rust_dir/Cargo.toml" \
		--target-dir "$target_dir" \
		--mires-root "$root"

	local doctor_json
	doctor_json=$(
		CARGO_TARGET_DIR="$target_dir" "$cargo_mires" doctor \
			--project \
			--json \
			--manifest-path "$rust_dir/Cargo.toml" \
			--mires-root "$root"
	)
	DOCTOR_JSON="$doctor_json" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
const report = JSON.parse(process.env.DOCTOR_JSON);
const checks = Array.isArray(report.checks) ? report.checks : [];
const failures = checks.filter((c) => c.status === "fail");
assert.deepEqual(failures, [], `doctor --project reported failures: ${JSON.stringify(failures)}`);
const ts7Warn = checks.find((c) => c.id === "project_bindgen_ts7");
assert.equal(ts7Warn, undefined, `unexpected TS7 bindgen warning despite @typescript/typescript6: ${JSON.stringify(ts7Warn)}`);
const reactCheck = checks.find((c) => c.id === "project_react");
assert.equal(reactCheck?.status, "ok", `expected ok project_react check, got: ${JSON.stringify(reactCheck)}`);
EOF

	pnpm --dir "$e2e_dir" --filter web exec tsc --noEmit
	pnpm --dir "$e2e_dir" --filter web build

	node "$e2e_dir/verify-browser.mjs" sibling-vite-pnpm --dist "$web_dir/dist"
}

run_npm_tsx_consumer() {
	echo "==> [framework-browser-e2e] Scenario 2/4: npm-tsx-consumer"
	local sc_dir="$e2e_dir/scenarios/npm-tsx-consumer"
	local producer_dir="$sc_dir/producer"
	local template_dir="$sc_dir/consumer-template"
	local pack_out="$tmp/npm-tsx-pack"
	local consumer_dir="$tmp/clean-vite-tw4-consumer"

	stage_cargo_lock "$producer_dir"
	rm -rf "$pack_out" "$consumer_dir"

	"$cargo_mires" pack \
		--verify \
		--manifest-path "$producer_dir/Cargo.toml" \
		--out-dir "$pack_out" \
		--target-dir "$target_dir" \
		--mires-root "$root"

	local tarball_path
	tarball_path=$(find "$pack_out" -maxdepth 1 -type f -name '*.tgz' | head -n 1)
	if [ -z "$tarball_path" ] || [ ! -f "$tarball_path" ]; then
		echo "framework-browser-e2e.sh: cargo mires pack --verify did not produce a .tgz in $pack_out" >&2
		exit 1
	fi

	# Inspect tarball contents: compiled _mires_local/*.mjs present, zero raw .ts/.tsx, transitive peer deps inferred.
	local inspect_dir="$tmp/inspect-tgz"
	mkdir -p "$inspect_dir"
	tar -xzf "$tarball_path" -C "$inspect_dir"
	INSPECT_DIR="$inspect_dir/package" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const pkgRoot = process.env.INSPECT_DIR;
const pkg = JSON.parse(fs.readFileSync(path.join(pkgRoot, "package.json"), "utf8"));
const peers = pkg.peerDependencies ?? {};
for (const dep of ["react", "clsx", "tailwind-merge"]) {
  assert.ok(dep in peers, `expected transitive peerDependency "${dep}" in ${JSON.stringify(peers)}`);
}

const files = [];
(function walk(dir, rel) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const childRel = rel ? `${rel}/${entry.name}` : entry.name;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walk(full, childRel);
    else files.push(childRel);
  }
})(pkgRoot, "");

assert.ok(
  files.some((f) => f.startsWith("_mires_local/") && f.endsWith(".mjs")),
  `expected compiled _mires_local/*.mjs in packed tarball: ${JSON.stringify(files)}`
);
assert.ok(
  !files.some((f) => /\.(?:tsx?|jsx)$/.test(f) && !/\.d\.m?ts$/.test(f)),
  `unexpected raw TS/TSX/JSX file in packed tarball: ${JSON.stringify(files)}`
);
EOF

	# Stage a completely clean Cargo-free, Mires-plugin-free Vite 8 + Tailwind CSS v4 consumer app in $tmp.
	mkdir -p "$consumer_dir"
	cp "$template_dir/package.json" "$template_dir/vite.config.ts" "$template_dir/index.html" "$consumer_dir/"
	cp -R "$template_dir/src" "$consumer_dir/src"

	CONSUMER_PKG="$consumer_dir/package.json" TARBALL_PATH="$tarball_path" node --input-type=module <<'EOF'
import fs from "node:fs";
const pkgPath = process.env.CONSUMER_PKG;
const pkg = JSON.parse(fs.readFileSync(pkgPath, "utf8"));
pkg.dependencies = {
  ...pkg.dependencies,
  "mires-shadcn-button": `file:${process.env.TARBALL_PATH}`,
};
fs.writeFileSync(pkgPath, JSON.stringify(pkg, null, 2) + "\n", "utf8");
EOF
	cat >"$consumer_dir/pnpm-workspace.yaml" <<'EOF'
allowBuilds:
  esbuild: true
  "@tailwindcss/oxide": true

onlyBuiltDependencies:
  - esbuild
  - "@tailwindcss/oxide"
EOF

	env -u CARGO -u RUSTC -u MIRES_ROOT -u CARGO_MIRES_BIN \
		pnpm --dir "$consumer_dir" install --prefer-offline
	env -u CARGO -u RUSTC -u MIRES_ROOT -u CARGO_MIRES_BIN \
		pnpm --dir "$consumer_dir" run build

	node "$e2e_dir/verify-browser.mjs" npm-tsx-consumer --dist "$consumer_dir/dist"
}

run_nextjs_rsc() {
	echo "==> [framework-browser-e2e] Scenario 3/4: nextjs-rsc"
	local sc_dir="$e2e_dir/scenarios/nextjs-rsc"
	stage_cargo_lock "$sc_dir"
	rm -rf "$sc_dir/.next"

	pnpm --dir "$sc_dir" run build
	node "$e2e_dir/verify-browser.mjs" nextjs-rsc --dir "$sc_dir"
}

run_vite_hmr_loader() {
	echo "==> [framework-browser-e2e] Scenario 4/4: vite-hmr-loader"
	local sc_dir="$e2e_dir/scenarios/vite-hmr-loader"
	stage_cargo_lock "$sc_dir"
	cp "$vite_hmr_backup" "$vite_hmr_lib_rs"

	node "$e2e_dir/verify-browser.mjs" vite-hmr-loader \
		--dir "$sc_dir" \
		--lib-rs "$vite_hmr_lib_rs"
}

for sc in "${selected_scenarios[@]}"; do
	case "$sc" in
		sibling-vite-pnpm)
			run_sibling_vite_pnpm
			;;
		npm-tsx-consumer)
			run_npm_tsx_consumer
			;;
		nextjs-rsc)
			run_nextjs_rsc
			;;
		vite-hmr-loader)
			run_vite_hmr_loader
			;;
	esac
done

echo "=== REAL-FRAMEWORK BROWSER E2E PASSED (${selected_scenarios[*]}) ==="
