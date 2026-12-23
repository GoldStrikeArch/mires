#!/usr/bin/env bash
# End-to-end verification of all 5 `cargo mires new` templates (`lib`, `vite-react`, `nextjs`,
# `esbuild`, `fullstack`) in an isolated temp workspace:
#   - native `cargo +stable test` (or active toolchain fallback)
#   - `cargo-mires build` / `cargo-mires test` / real bundler plugin invocation
#   - auto-generated `mires-env.d.ts` type-checked with strict `tsc --noEmit`
#   - live Node.js execution of compiled ESM outputs

set -euo pipefail
unset CARGO_INCREMENTAL

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"
tsc_bin="$root/node_modules/.bin/tsc"

if [ ! -x "$cargo_mires" ]; then
	echo "scaffold-e2e.sh: missing $cargo_mires (run bash scripts/build.sh --locked)" >&2
	exit 1
fi

if [ ! -x "$tsc_bin" ]; then
	echo "scaffold-e2e.sh: missing $tsc_bin (run npm ci --ignore-scripts)" >&2
	exit 1
fi

cargo_host=(cargo)
if rustup toolchain list 2>/dev/null | grep -q '^stable'; then
	cargo_host=(cargo +stable)
fi

tmp=$(cd -- "$(mktemp -d)" && pwd -P)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

target_dir="$tmp/target"
mkdir -p "$target_dir"

install_offline_react_types() {
	local project_dir=$1
	mkdir -p \
		"$project_dir/node_modules/@types/react" \
		"$project_dir/node_modules/@types/react-dom" \
		"$project_dir/node_modules/vite"

	cat >"$project_dir/node_modules/@types/react/package.json" <<'EOF'
{
  "name": "@types/react",
  "version": "19.0.0",
  "types": "index.d.ts",
  "exports": {
    ".": { "types": "./index.d.ts" },
    "./jsx-runtime": { "types": "./jsx-runtime.d.ts" }
  }
}
EOF

	cat >"$project_dir/node_modules/@types/react/index.d.ts" <<'EOF'
export type ReactNode =
  | ReactElement<any>
  | string
  | number
  | bigint
  | boolean
  | Iterable<ReactNode>
  | null
  | undefined;

export interface ReactElement<P = any, T = any> {
  type: T;
  props: P;
  key: string | null;
}

export type Dispatch<A> = (value: A) => void;
export type SetStateAction<S> = S | ((prevState: S) => S);

export declare function useState<S>(
  initialState: S | (() => S)
): [S, Dispatch<SetStateAction<S>>];

export declare const StrictMode: (props: { children?: ReactNode }) => ReactElement;

export namespace JSX {
  export interface Element extends ReactElement<any> {}
  export interface ElementChildrenAttribute {
    children: {};
  }
  export interface IntrinsicAttributes {
    key?: string | number | null;
  }
  export interface IntrinsicElements {
    [elemName: string]: any;
  }
}
EOF

	cat >"$project_dir/node_modules/@types/react/jsx-runtime.d.ts" <<'EOF'
import type { JSX, ReactElement } from "./index.js";
export { JSX };
export declare const Fragment: unique symbol;
export declare function jsx(type: any, props: any, key?: any): ReactElement;
export declare function jsxs(type: any, props: any, key?: any): ReactElement;
EOF

	cat >"$project_dir/node_modules/@types/react-dom/package.json" <<'EOF'
{
  "name": "@types/react-dom",
  "version": "19.0.0",
  "types": "client.d.ts",
  "exports": {
    ".": { "types": "./client.d.ts" },
    "./client": { "types": "./client.d.ts" }
  }
}
EOF

	cat >"$project_dir/node_modules/@types/react-dom/client.d.ts" <<'EOF'
import type { ReactNode } from "react";
export interface Root {
  render(children: ReactNode): void;
  unmount(): void;
}
export declare function createRoot(container: Element | DocumentFragment): Root;
EOF

	cat >"$project_dir/node_modules/vite/package.json" <<'EOF'
{
  "name": "vite",
  "version": "6.0.0",
  "types": "client.d.ts",
  "exports": {
    "./client": { "types": "./client.d.ts" }
  }
}
EOF
	: >"$project_dir/node_modules/vite/client.d.ts"
}

assert_no_react_test_imports() {
	local search_dir=$1
	local crate_ident=$2
	local found=0
	while IFS= read -r -d '' mjs_file; do
		found=$((found + 1))
		if grep -Eq '^[[:space:]]*import[^;]*from[[:space:]]*["'\'']react(/|["'\''])' "$mjs_file"; then
			echo "scaffold-e2e.sh: unexpected React import in test binary $mjs_file" >&2
			exit 1
		fi
	done < <(find "$search_dir" -type f -name "${crate_ident}-*.mjs" -print0)
	if [ "$found" -eq 0 ]; then
		echo "scaffold-e2e.sh: expected staged test binary ${crate_ident}-*.mjs under $search_dir" >&2
		exit 1
	fi
}

echo "==> [scaffold-e2e] 1/5: lib template"
lib_dir="$tmp/demo-lib"
"$cargo_mires" new "$lib_dir" --template lib --mires-path "$root"
cp "$root/Cargo.lock" "$lib_dir/Cargo.lock"
"${cargo_host[@]}" test --manifest-path "$lib_dir/Cargo.toml" --target-dir "$target_dir"
"$cargo_mires" test --manifest-path "$lib_dir/Cargo.toml" --target-dir "$target_dir" --mires-root "$root"
"$cargo_mires" build --manifest-path "$lib_dir/Cargo.toml" --release --npm --target-dir "$target_dir" --mires-root "$root"

# Both commands compile a dev build. Neither may change the staged package.
cp -R "$target_dir/mires" "$tmp/staged"
CARGO_TARGET_DIR="$target_dir" "$cargo_mires" doctor --project --manifest-path "$lib_dir/Cargo.toml" --mires-root "$root"
diff -r "$tmp/staged" "$target_dir/mires"
"$cargo_mires" types --manifest-path "$lib_dir/Cargo.toml" --target-dir "$target_dir" --mires-root "$root"
diff -r "$tmp/staged" "$target_dir/mires"

TARGET_DIR="$target_dir" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const outDir = path.join(process.env.TARGET_DIR, "mires");
const mod = await import(pathToFileURL(path.join(outDir, "demo_lib.mjs")).href);
const greeting = mod.greet("Mires");
assert.equal(greeting.message, "Hello, Mires!");
assert.equal(greeting.length, 13);
assert.throws(() => mod.greet("   "), /name must not be empty/);
assert.deepEqual(
  mod.mapNames(["rust", "js"], (s) => s.toUpperCase()),
  ["RUST", "JS"]
);

const pkg = JSON.parse(fs.readFileSync(path.join(outDir, "package.json"), "utf8"));
assert.equal(pkg.name, "demo-lib");
assert.ok(fs.existsSync(path.join(outDir, "demo_lib.d.mts")));
EOF

mkdir -p "$tmp/ts-check"
cat >"$tmp/ts-check/tsconfig.json" <<'EOF'
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "NodeNext",
    "moduleResolution": "NodeNext",
    "strict": true,
    "noEmit": true
  },
  "include": ["check.mts"]
}
EOF
cat >"$tmp/ts-check/check.mts" <<'EOF'
import { greet, type Greeting } from "../target/mires/demo_lib.mjs";
const g: Greeting = greet("Mires");
const msg: string = g.message;
const len: number = g.length;
void msg;
void len;
EOF
"$tsc_bin" -p "$tmp/ts-check/tsconfig.json"
echo "SCAFFOLD_LIB_OK"

echo "==> [scaffold-e2e] 2/5: vite-react template"
vite_dir="$tmp/demo-vite-react"
"$cargo_mires" new "$vite_dir" --template vite-react --mires-path "$root"
cp "$root/Cargo.lock" "$vite_dir/Cargo.lock"
"${cargo_host[@]}" test --manifest-path "$vite_dir/Cargo.toml" --target-dir "$target_dir"
# Verify pure-Rust tests run via `cargo mires test` with zero `node_modules/react`
# (uncalled `#[component(export)]` items must be DCE'd by `test_main` reachability).
test ! -e "$vite_dir/node_modules"
"$cargo_mires" test --manifest-path "$vite_dir/Cargo.toml" --target-dir "$target_dir" --mires-root "$root"
assert_no_react_test_imports "$target_dir" "demo_vite_react"

VITE_DIR="$vite_dir" TARGET_DIR="$target_dir" CARGO_MIRES="$cargo_mires" MIRES_ROOT="$root" \
	node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const { default: miresVitePlugin } = await import(
  pathToFileURL(path.join(process.env.MIRES_ROOT, "packages", "vite-plugin-mires", "index.mjs")).href
);
const plugin = miresVitePlugin({
  crateDir: process.env.VITE_DIR,
  targetDir: process.env.TARGET_DIR,
  cargoMiresBin: process.env.CARGO_MIRES,
  miresRoot: process.env.MIRES_ROOT,
  profile: "release-speed",
});
plugin.configResolved({ command: "build", root: process.env.VITE_DIR });
await plugin.buildStart.call({});

const shimPath = path.join(process.env.VITE_DIR, "src", "mires-env.d.ts");
assert.ok(fs.existsSync(shimPath), "expected vite-plugin-mires to auto-generate src/mires-env.d.ts");
const shim = fs.readFileSync(shimPath, "utf8");
assert.match(shim, /declare module "virtual:mires"/);
assert.match(shim, /GreetingCard/);
EOF

install_offline_react_types "$vite_dir"
"$tsc_bin" -p "$vite_dir/tsconfig.json"
echo "SCAFFOLD_VITE_REACT_OK"

echo "==> [scaffold-e2e] 3/5: nextjs template"
next_dir="$tmp/demo-next"
"$cargo_mires" new "$next_dir" --template nextjs --mires-path "$root"
cp "$root/Cargo.lock" "$next_dir/Cargo.lock"
"${cargo_host[@]}" test --manifest-path "$next_dir/Cargo.toml" --target-dir "$target_dir"
# Verify pure-Rust tests run via `cargo mires test` with zero `node_modules/react`
# (uncalled `#[component(export)]` `CounterPanel` must not pull `"react"` into the test binary).
test ! -e "$next_dir/node_modules"
"$cargo_mires" test --manifest-path "$next_dir/Cargo.toml" --target-dir "$target_dir" --mires-root "$root"
assert_no_react_test_imports "$target_dir" "demo_next"

NEXT_DIR="$next_dir" TARGET_DIR="$target_dir" CARGO_MIRES="$cargo_mires" MIRES_ROOT="$root" \
	node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const { getMiresTurbopackAliases } = await import(
  pathToFileURL(path.join(process.env.MIRES_ROOT, "packages", "unplugin-mires", "next.mjs")).href
);
const aliases = getMiresTurbopackAliases({
  crateDir: process.env.NEXT_DIR,
  projectRoot: process.env.NEXT_DIR,
  targetDir: process.env.TARGET_DIR,
  cargoMiresBin: process.env.CARGO_MIRES,
  miresRoot: process.env.MIRES_ROOT,
  profile: "release-speed",
});
assert.ok(aliases["virtual:mires"]?.endsWith("demo_next.mjs"), JSON.stringify(aliases));
assert.ok(aliases["virtual:mires/logic"]?.includes("logic"), JSON.stringify(aliases));
const shimPath = path.join(process.env.NEXT_DIR, "src", "mires-env.d.ts");
const altShimPath = path.join(process.env.NEXT_DIR, "mires-env.d.ts");
assert.ok(fs.existsSync(shimPath) || fs.existsSync(altShimPath), "expected mires-env.d.ts");
EOF

install_offline_react_types "$next_dir"
# Typecheck scaffolded app/layout.tsx + app/page.tsx + auto-generated mires-env.d.ts under strict TSX
cat >"$next_dir/tsconfig.check.json" <<'EOF'
{
  "compilerOptions": {
    "target": "ES2022",
    "lib": ["dom", "dom.iterable", "esnext"],
    "strict": true,
    "noEmit": true,
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "jsx": "react-jsx"
  },
  "include": ["mires-env.d.ts", "src/mires-env.d.ts", "app/**/*.ts", "app/**/*.tsx"]
}
EOF
"$tsc_bin" -p "$next_dir/tsconfig.check.json"
echo "SCAFFOLD_NEXTJS_OK"

echo "==> [scaffold-e2e] 4/5: esbuild template"
esbuild_dir="$tmp/demo-esbuild"
"$cargo_mires" new "$esbuild_dir" --template esbuild --mires-path "$root"
cp "$root/Cargo.lock" "$esbuild_dir/Cargo.lock"
"${cargo_host[@]}" test --manifest-path "$esbuild_dir/Cargo.toml" --target-dir "$target_dir"

ESBUILD_DIR="$esbuild_dir" TARGET_DIR="$target_dir" CARGO_MIRES="$cargo_mires" MIRES_ROOT="$root" \
	node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const { createMiresBuildSession } = await import(
  pathToFileURL(path.join(process.env.MIRES_ROOT, "packages", "unplugin-mires", "core.mjs")).href
);
const session = createMiresBuildSession({
  crateDir: process.env.ESBUILD_DIR,
  projectRoot: process.env.ESBUILD_DIR,
  targetDir: process.env.TARGET_DIR,
  cargoMiresBin: process.env.CARGO_MIRES,
  miresRoot: process.env.MIRES_ROOT,
  profile: "release-speed",
});
const { report } = await session.build();
const mod = await import(pathToFileURL(report.program).href);
assert.equal(mod.greet("esbuild"), "Hello, esbuild!");
assert.equal(mod.sumSquares([1, 2, 3, 4]), 30n);

const shimPath = path.join(process.env.ESBUILD_DIR, "src", "mires-env.d.ts");
assert.ok(fs.existsSync(shimPath), "expected src/mires-env.d.ts");
EOF

"$tsc_bin" -p "$esbuild_dir/tsconfig.json"
echo "SCAFFOLD_ESBUILD_OK"

echo "==> [scaffold-e2e] 5/5: fullstack template"
fullstack_dir="$tmp/demo-fullstack"
"$cargo_mires" new "$fullstack_dir" --template fullstack --mires-path "$root"
cp "$root/Cargo.lock" "$fullstack_dir/Cargo.lock"
"${cargo_host[@]}" test --manifest-path "$fullstack_dir/Cargo.toml" --workspace --target-dir "$target_dir"
"$cargo_mires" build \
	--manifest-path "$fullstack_dir/Cargo.toml" \
	-p client \
	--release \
	--out-dir "$fullstack_dir/target/mires" \
	--target-dir "$target_dir" \
	--mires-root "$root"

FULLSTACK_DIR="$fullstack_dir" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import path from "node:path";
import { pathToFileURL } from "node:url";

const mod = await import(
  pathToFileURL(path.join(process.env.FULLSTACK_DIR, "target", "mires", "client.mjs")).href
);
const first = mod.createTask(1, "  Write Rust  ");
assert.deepEqual(first, { id: 1, title: "Write Rust", done: false });
assert.throws(() => mod.createTask(2, "   "), /task title must not be empty/);
assert.equal(
  mod.summarizeTasks([
    { ...first, done: true },
    mod.createTask(2, "Run in JS"),
  ]),
  "1/2 completed"
);
EOF

# Also verify the server builds cleanly on stable Rust using `mires-build` with our local toolchain.
CARGO_MIRES="$cargo_mires" MIRES_ROOT="$root" \
	"${cargo_host[@]}" check --manifest-path "$fullstack_dir/Cargo.toml" -p server --target-dir "$target_dir"
echo "SCAFFOLD_FULLSTACK_OK"

echo "=== ALL 5 SCAFFOLD TEMPLATES E2E PASSED ==="
