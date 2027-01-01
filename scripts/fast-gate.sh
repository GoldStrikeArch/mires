#!/usr/bin/env bash
# Select local pre-push checks from the diff, including working tree changes.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cd "$root"

usage() {
	cat <<'EOF'
usage: scripts/fast-gate.sh [options]

Options:
  --base <ref>       Git ref to diff against (default: origin/main if present, else HEAD~1)
  --all              Run every fast bucket regardless of diff
  --pre-merge        Run the mandatory pre-merge compiler gate locally
  --no-fuzz          Skip the fast differential fuzz smoke
  --no-oracle        Skip the fast crates oracle check when CLI/std changed
  -j, --jobs <N>     Parallel worker count for fuzz smoke (default: 4)
  --install-hooks    Set `git config core.hooksPath .githooks` and exit
  -h, --help         Show this help text
EOF
}

base_ref=""
run_all=0
run_pre_merge=0
run_fuzz=1
run_oracle=1
jobs=4
install_hooks=0

while [ "$#" -gt 0 ]; do
	case "$1" in
	--base)
		if [ "$#" -lt 2 ]; then
			echo "fast-gate.sh: --base requires a git ref" >&2
			exit 2
		fi
		base_ref=$2
		shift 2
		;;
	--all)
		run_all=1
		shift
		;;
	--pre-merge)
		run_pre_merge=1
		shift
		;;
	--no-fuzz)
		run_fuzz=0
		shift
		;;
	--no-oracle)
		run_oracle=0
		shift
		;;
	-j | --jobs)
		if [ "$#" -lt 2 ]; then
			echo "fast-gate.sh: $1 requires an integer" >&2
			exit 2
		fi
		jobs=$2
		shift 2
		;;
	-j[0-9]*)
		jobs=${1#-j}
		shift
		;;
	--install-hooks)
		install_hooks=1
		shift
		;;
	-h | --help)
		usage
		exit 0
		;;
	*)
		echo "fast-gate.sh: unknown option: $1" >&2
		usage >&2
		exit 2
		;;
	esac
done

if [ "$install_hooks" -eq 1 ]; then
	chmod +x "$root/.githooks/pre-commit" "$root/.githooks/pre-push"
	git config core.hooksPath .githooks
	echo "fast-gate: installed git hooks via core.hooksPath=.githooks"
	exit 0
fi

if ! [ "$jobs" -ge 1 ] 2>/dev/null; then
	echo "fast-gate.sh: --jobs must be a positive integer, got: $jobs" >&2
	exit 2
fi

start_ts=$(date +%s)

step() {
	printf '\n==> [fast-gate] %s\n' "$1"
}

if [ "$run_pre_merge" -eq 1 ]; then
	unset CARGO_INCREMENTAL
	echo "==> [fast-gate] mode=pre-merge jobs=$jobs"

	step "node scripts/build-shim.mjs --check"
	node scripts/build-shim.mjs --check

	step "cargo fmt --all --check"
	cargo fmt --all --check

	step "cargo clippy --workspace --all-targets -- -D warnings"
	cargo clippy --workspace --all-targets -- -D warnings

	step "bash scripts/build.sh --locked"
	bash scripts/build.sh --locked

	step "cargo test --locked -p mires-link --lib (MIRES_WITNESS_CHECK=1)"
	MIRES_WITNESS_CHECK=1 cargo test --locked -p mires-link --lib

	step "Fast differential oracle (dev,release-speed)"
	MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1 node oracle/run-oracle.mjs --tier fast --profiles dev,release-speed

	step "ThinLTO warm-daemon vs clean-build parity + multi-CGU edit fuzz smoke"
	MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1 node oracle/run-thinlto-warm-parity.mjs --profiles release-speed,release-fast --fuzz --seeds 2 --steps 4 --seed 1

	step "Standalone deterministic compiler swarm smoke (2 configs/fixture, jobs=$jobs)"
	MIRES_WITNESS_CHECK=1 MIRES_WITNESS_STRICT=1 node scripts/swarm-test.mjs --corpus standalone --fast --seed 1 --configs 2 -j "$jobs"

	elapsed=$(($(date +%s) - start_ts))
	printf '\n==> [fast-gate] pre-merge PASS in %ds\n' "$elapsed"
	exit 0
fi

contains_item() {
	local needle=$1 item
	shift
	for item in "$@"; do
		if [ "$item" = "$needle" ]; then
			return 0
		fi
	done
	return 1
}

if [ -z "$base_ref" ]; then
	if git rev-parse --verify --quiet origin/main >/dev/null 2>&1; then
		base_ref="origin/main"
	elif git rev-parse --verify --quiet HEAD~1 >/dev/null 2>&1; then
		base_ref="HEAD~1"
	else
		base_ref="HEAD"
	fi
fi

changed_files=()
while IFS= read -r line; do
	[ -z "$line" ] && continue
	if ! contains_item "$line" ${changed_files[@]+"${changed_files[@]}"}; then
		changed_files+=("$line")
	fi
done < <(
	{
		if [ "$base_ref" != "HEAD" ]; then
			git diff --name-only "$base_ref...HEAD" 2>/dev/null || true
		fi
		git diff --name-only 2>/dev/null || true
		git diff --cached --name-only 2>/dev/null || true
		git ls-files --others --exclude-standard 2>/dev/null || true
	} | sort -u
)

touch_compiler=0
touch_cli=0
touch_runtime=0
touch_ecosystem=0
touch_plugins=0
touch_react_bindgen=0
touch_react_memo=0
touch_scaffold=0
touch_crates=()
touch_scripts=()

add_crate() {
	if ! contains_item "$1" ${touch_crates[@]+"${touch_crates[@]}"}; then
		touch_crates+=("$1")
	fi
}

add_script() {
	if ! contains_item "$1" ${touch_scripts[@]+"${touch_scripts[@]}"}; then
		touch_scripts+=("$1")
	fi
}

for f in ${changed_files[@]+"${changed_files[@]}"}; do
	case "$f" in
	backend/*)
		touch_compiler=1
		add_crate rustc_codegen_mires
		;;
	mires-object/*)
		touch_compiler=1
		add_crate mires-object
		add_crate mires-link
		;;
	mires-jir-ssa/* | mires-jsast/* | mires-runtime/*)
		touch_compiler=1
		add_crate "${f%%/*}"
		add_crate mires-link
		;;
	mires-link/*)
		touch_compiler=1
		add_crate mires-link
		case "$f" in
		mires-link/src/opt/react_memo/*)
			touch_react_memo=1
			;;
		esac
		;;
	mires-interp/* | structurizer/*)
		touch_compiler=1
		add_crate "${f%%/*}"
		;;
	stdlib/* | patches/*)
		touch_compiler=1
		;;
	runtime/*)
		touch_compiler=1
		touch_runtime=1
		add_crate mires-runtime
		;;
	cargo-mires/*)
		touch_cli=1
		add_crate cargo-mires
		case "$f" in
		cargo-mires/src/scaffold.rs | cargo-mires/src/cli.rs)
			touch_scaffold=1
			;;
		esac
		;;
	packages/unplugin-mires/* | packages/vite-plugin-mires/* | packages/mires-cli/* | scripts/bundler-e2e.sh)
		touch_plugins=1
		;;
	mires-build/*)
		touch_cli=1
		add_crate mires-build
		;;
	mires-config/* | test-node/*)
		touch_cli=1
		add_crate "${f%%/*}"
		;;
	mires-marker-abi/* | mires/* | mires-macro/*)
		touch_cli=1
		touch_ecosystem=1
		add_crate "${f%%/*}"
		;;
	ecosystem/*)
		touch_ecosystem=1
		case "$f" in
		ecosystem/mires-bindgen/*)
			touch_cli=1
			touch_react_bindgen=1
			add_crate cargo-mires
			;;
		ecosystem/mires-react/* | ecosystem/mires-react-macro/*)
			touch_react_bindgen=1
			touch_react_memo=1
			;;
		esac
		;;
	scripts/react-ecosystem-smoke.sh)
		touch_react_bindgen=1
		;;
	scripts/react-dom-island-hardening.sh | oracle/react-memo/*)
		touch_react_memo=1
		;;
	scripts/scaffold-e2e.sh)
		touch_scaffold=1
		;;
	mires-std/* | mires-test/* | examples/* | oracle/*)
		touch_cli=1
		;;
	Cargo.toml | Cargo.lock)
		touch_compiler=1
		touch_cli=1
		touch_ecosystem=1
		;;
	scripts/*.mjs)
		touch_runtime=1
		;;
	esac

	case "$f" in
	*.sh | .githooks/*)
		if [ -f "$f" ]; then
			add_script "$f"
		fi
		;;
	esac
done

if [ "$run_all" -eq 1 ]; then
	touch_compiler=1
	touch_cli=1
	touch_runtime=1
	touch_ecosystem=1
	touch_plugins=1
	touch_react_bindgen=1
	touch_react_memo=1
	touch_scaffold=1
	for c in mires-object mires-jir-ssa mires-jsast mires-runtime mires-link cargo-mires mires-build; do
		add_crate "$c"
	done
fi

if [ "$touch_cli" -eq 1 ]; then
	add_crate cargo-mires
	add_crate mires-build
fi

crates_label="none"
if [ "${#touch_crates[@]}" -gt 0 ]; then
	crates_label="${touch_crates[*]}"
fi

echo "==> [fast-gate] base=$base_ref changed=${#changed_files[@]} buckets=(compiler=$touch_compiler cli=$touch_cli runtime=$touch_runtime ecosystem=$touch_ecosystem plugins=$touch_plugins react_bindgen=$touch_react_bindgen react_memo=$touch_react_memo scaffold=$touch_scaffold) crates=($crates_label)"

step "node scripts/build-shim.mjs --check"
node scripts/build-shim.mjs --check

step "cargo fmt --all --check"
cargo fmt --all --check

step "cargo clippy --workspace --all-targets -- -D warnings"
cargo clippy --workspace --all-targets -- -D warnings

if [ "$touch_compiler" -eq 1 ] || [ "$touch_cli" -eq 1 ]; then
	step "RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked"
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
fi

if [ "$touch_ecosystem" -eq 1 ]; then
	step "cargo fmt --manifest-path ecosystem/Cargo.toml --all --check"
	cargo fmt --manifest-path ecosystem/Cargo.toml --all --check

	step "cargo clippy --manifest-path ecosystem/Cargo.toml --workspace --all-targets -- -D warnings"
	cargo clippy --manifest-path ecosystem/Cargo.toml --workspace --all-targets -- -D warnings

	step "cargo clippy --manifest-path ecosystem/Cargo.toml -p mires-react --features browser-dom-only --all-targets -- -D warnings"
	cargo clippy --manifest-path ecosystem/Cargo.toml -p mires-react --features browser-dom-only --all-targets -- -D warnings

	step "RUSTDOCFLAGS='-D warnings' cargo doc --manifest-path ecosystem/Cargo.toml --workspace --no-deps"
	RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path ecosystem/Cargo.toml --workspace --no-deps
fi

if [ "${#touch_scripts[@]}" -gt 0 ]; then
	step "Shell script syntax check (${#touch_scripts[@]} file(s))"
	for s in "${touch_scripts[@]}"; do
		if [ "$s" = "scripts/install.sh" ]; then
			sh -n "$s"
		else
			bash -n "$s"
		fi
	done
	if command -v shellcheck >/dev/null 2>&1; then
		shellcheck "${touch_scripts[@]}"
	fi
fi

if [ "${#touch_crates[@]}" -gt 0 ]; then
	test_args=(test --locked)
	for c in "${touch_crates[@]}"; do
		test_args+=(-p "$c")
	done
	step "cargo ${test_args[*]} (MIRES_WITNESS_CHECK=1)"
	MIRES_WITNESS_CHECK=1 cargo "${test_args[@]}"
fi

if [ "$touch_ecosystem" -eq 1 ]; then
	step "cargo test --manifest-path ecosystem/Cargo.toml --workspace"
	cargo test --manifest-path ecosystem/Cargo.toml --workspace
fi

compiler_built=0
if [ "$touch_compiler" -eq 1 ]; then
	step "Incremental compiler build (scripts/build.sh --locked)"
	bash scripts/build.sh --locked
	compiler_built=1

	step "Core -Oz + MIR-inline regression subset"
	target/release/cargo-mires sysroot \
		--profile dev --panic unwind --panic-fmt full --rust-opt-level z \
		--mires-root "$root" >/dev/null
	SKIP_BUILD=1 MIRES_RUST_OPT_LEVEL=z MIRES_RUST_MIR_INLINE=on JS_EXTRA_ARGS='js-profile=release-speed' \
		bash scripts/test.sh --require-core \
		517_round2_array_rest_write 518_round2_large_enum_copy \
		519_round2_static_projection_cycle 520_round2_static_proto_field \
		524_box_str_clone_and_map_tier_a

	step "Tier-A heap preservation guard (524_box_str_clone_and_map_tier_a)"
	MIRES_HEAP_DEBUG=1 SKIP_BUILD=1 MIRES_RUST_OPT_LEVEL=z MIRES_RUST_MIR_INLINE=on \
		JS_EXTRA_ARGS='js-profile=release-speed' \
		bash scripts/test.sh --require-core 524_box_str_clone_and_map_tier_a >/dev/null
	if ! grep -Fq "typed=true typed_mode=Unregistered nvec=true nstr=true nrc=true raw_alloc=false" \
		"$root/build/logs/524_box_str_clone_and_map_tier_a.compile.log"; then
		echo "fast-gate: Tier-A regression in 524_box_str_clone_and_map_tier_a:" >&2
		grep -E '\[heap' "$root/build/logs/524_box_str_clone_and_map_tier_a.compile.log" >&2 || true
		exit 1
	fi

	if [ "$run_fuzz" -eq 1 ]; then
		step "Differential fuzz smoke (scripts/fuzz/run.sh --fast-smoke)"
		bash scripts/fuzz/run.sh --fast-smoke -j "$jobs"
	fi
fi

if [ "$touch_runtime" -eq 1 ]; then
	if [ "$compiler_built" -eq 0 ] && [ ! -f "$root/target/release/mires-link" ] && [ ! -f "$root/target/debug/mires-link" ]; then
		step "Building mires-link for runtime shim tests"
		cargo build --locked -p mires-link
	fi
	step "Node runtime & shim unit tests"
	node --test \
		runtime/test.mjs \
		scripts/native-values.test.mjs \
		scripts/host-future-driver.test.mjs \
		scripts/runtime-*.test.mjs
fi

if [ "$touch_plugins" -eq 1 ]; then
	step "JS bundler plugin & CLI wrapper unit tests (unplugin-mires + vite-plugin-mires + mires-cli)"
	node --test packages/unplugin-mires/test.mjs packages/vite-plugin-mires/test.mjs packages/mires-cli/test.mjs
	if [ -x "$root/node_modules/.bin/tsc" ]; then
		step "Strict TypeScript check on plugin .d.mts declarations"
		"$root/node_modules/.bin/tsc" --noEmit --strict --target es2022 --module esnext \
			packages/unplugin-mires/index.d.mts packages/vite-plugin-mires/index.d.mts
	fi
fi

if [ "$touch_cli" -eq 1 ] || [ "$touch_react_bindgen" -eq 1 ] || [ "$touch_react_memo" -eq 1 ] || [ "$touch_scaffold" -eq 1 ] || [ "$touch_plugins" -eq 1 ]; then
	if [ "$compiler_built" -eq 0 ]; then
		step "Release compiler & cargo-mires build (scripts/build.sh --locked)"
		bash scripts/build.sh --locked
		compiler_built=1
	fi
fi

if [ "$touch_plugins" -eq 1 ]; then
	step "Bundler & Rust source-map E2E suite (scripts/bundler-e2e.sh)"
	bash scripts/bundler-e2e.sh
fi

if [ "$touch_react_bindgen" -eq 1 ]; then
	step "React ecosystem bindgen smoke suite (scripts/react-ecosystem-smoke.sh)"
	bash scripts/react-ecosystem-smoke.sh
fi

if [ "$touch_react_memo" -eq 1 ] && [ -d "$root/oracle/react-memo/node_modules/react" ]; then
	step "React Direct-DOM island hardening & SSR hydration suite (scripts/react-dom-island-hardening.sh)"
	bash scripts/react-dom-island-hardening.sh

	step "React memo-shape regression oracle (node oracle/react-memo/run.mjs --check)"
	node oracle/react-memo/run.mjs --check
fi

if [ "$touch_scaffold" -eq 1 ]; then
	step "All-template scaffold E2E smoke suite (scripts/scaffold-e2e.sh)"
	bash scripts/scaffold-e2e.sh
fi

if [ "$touch_cli" -eq 1 ]; then
	step "Standalone consumer check"
	if rustup toolchain list 2>/dev/null | grep '^stable' >/dev/null; then
		cargo +stable check --manifest-path examples/standalone-consumer/Cargo.toml
	else
		cargo check --manifest-path examples/standalone-consumer/Cargo.toml
	fi

	if [ "$run_oracle" -eq 1 ]; then
		step "Fast crates oracle check (dev profile)"
		node oracle/run-oracle.mjs --tier fast --only crates --profiles dev
	fi
fi

elapsed=$(($(date +%s) - start_ts))
printf '\n==> [fast-gate] PASS in %ds\n' "$elapsed"
