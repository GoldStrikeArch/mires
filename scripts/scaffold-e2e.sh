#!/usr/bin/env bash
# End-to-end verification of all 5 `cargo mires new` templates (`lib`, `vite-react`, `nextjs`,
# `esbuild`, `fullstack`) plus `vite-react --ssr` in an isolated temp workspace:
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
  "version": "8.0.0",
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

echo "==> [scaffold-e2e] 1/6: lib template"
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

echo "==> [scaffold-e2e] 2/6: vite-react template"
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

const vitePkg = JSON.parse(
  fs.readFileSync(path.join(process.env.VITE_DIR, "package.json"), "utf8")
);
assert.equal(vitePkg.devDependencies?.vite, "^8.0.0", JSON.stringify(vitePkg.devDependencies));
assert.equal(
  vitePkg.devDependencies?.["@vitejs/plugin-react"],
  "^6.0.0",
  JSON.stringify(vitePkg.devDependencies)
);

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

echo "==> [scaffold-e2e] 3/6: nextjs template"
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

const nextPkg = JSON.parse(
  fs.readFileSync(path.join(process.env.NEXT_DIR, "package.json"), "utf8")
);
assert.equal(nextPkg.dependencies?.next, "^16.0.0", JSON.stringify(nextPkg.dependencies));
assert.equal(nextPkg.scripts?.dev, "next dev", JSON.stringify(nextPkg.scripts));
assert.equal(nextPkg.scripts?.build, "next build", JSON.stringify(nextPkg.scripts));
assert.equal(nextPkg.scripts?.["dev:webpack"], "next dev --webpack", JSON.stringify(nextPkg.scripts));
assert.equal(
  nextPkg.scripts?.["build:webpack"],
  "next build --webpack",
  JSON.stringify(nextPkg.scripts)
);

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
const nextEntryPath = path.resolve(process.env.NEXT_DIR, aliases["virtual:mires"]);
const nextEntryCode = fs.readFileSync(nextEntryPath, "utf8");
assert.ok(
  !nextEntryCode.startsWith('"use client"'),
  "mixed Next.js virtual:mires barrel must remain server-safe (no leading \"use client\")"
);
const nextClientPath = path.join(path.dirname(nextEntryPath), "demo_next.client.mjs");
assert.ok(fs.existsSync(nextClientPath), `expected synthesized RSC client boundary at ${nextClientPath}`);
assert.ok(
  fs.readFileSync(nextClientPath, "utf8").startsWith('"use client";\n'),
  "synthesized RSC client boundary must start with \"use client\""
);
const shimPath = path.join(process.env.NEXT_DIR, "src", "mires-env.d.ts");
const altShimPath = path.join(process.env.NEXT_DIR, "mires-env.d.ts");
assert.ok(fs.existsSync(shimPath) || fs.existsSync(altShimPath), "expected mires-env.d.ts");

// Verify explicit `use-client = true` in Cargo.toml ranks above default `withMires()` ("auto")
// and emits `"use client";` on the primary module (fixing mixed UI+hook and client-callback crates).
const cargoTomlPath = path.join(process.env.NEXT_DIR, "Cargo.toml");
const origCargoToml = fs.readFileSync(cargoTomlPath, "utf8");
try {
  fs.writeFileSync(
    cargoTomlPath,
    origCargoToml.replace('use-client = "auto"', "use-client = true")
  );
  const alwaysAliases = getMiresTurbopackAliases({
    crateDir: process.env.NEXT_DIR,
    projectRoot: process.env.NEXT_DIR,
    targetDir: process.env.TARGET_DIR,
    cargoMiresBin: process.env.CARGO_MIRES,
    miresRoot: process.env.MIRES_ROOT,
    profile: "release-speed",
  });
  const alwaysEntryPath = path.resolve(process.env.NEXT_DIR, alwaysAliases["virtual:mires"]);
  const alwaysEntryCode = fs.readFileSync(alwaysEntryPath, "utf8");
  assert.ok(
    alwaysEntryCode.startsWith('"use client";\n'),
    `expected Cargo.toml use-client = true to survive default withMires() and emit "use client";\n${alwaysEntryCode.slice(0, 200)}`
  );
} finally {
  fs.writeFileSync(cargoTomlPath, origCargoToml);
}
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

echo "==> [scaffold-e2e] 4/6: esbuild template"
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

echo "==> [scaffold-e2e] 5/6: fullstack template"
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

echo "==> [scaffold-e2e] 6/6: vite-react --ssr template"
ssr_dir="$tmp/demo-ssr"
"$cargo_mires" new "$ssr_dir" --template vite-react --ssr --mires-path "$root"
cp "$root/Cargo.lock" "$ssr_dir/Cargo.lock"
"${cargo_host[@]}" test --manifest-path "$ssr_dir/Cargo.toml" --target-dir "$target_dir"
# Verify pure-Rust tests run via `cargo mires test` with zero `node_modules/react`
# (uncalled `#[component(export)]` and SSR exports must be DCE'd by `test_main` reachability).
test ! -e "$ssr_dir/node_modules"
"$cargo_mires" test --manifest-path "$ssr_dir/Cargo.toml" --target-dir "$target_dir" --mires-root "$root"
assert_no_react_test_imports "$target_dir" "demo_ssr"

ssr_out_dir="$tmp/demo-ssr-out"
"$cargo_mires" build \
	--manifest-path "$ssr_dir/Cargo.toml" \
	--release \
	--out-dir "$ssr_out_dir" \
	--target-dir "$target_dir" \
	--mires-root "$root"

SSR_OUT_DIR="$ssr_out_dir" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const outDir = process.env.SSR_OUT_DIR;
const manifestPath = path.join(outDir, "demo_ssr.artifacts.json");
assert.ok(fs.existsSync(manifestPath), `expected artifact manifest at ${manifestPath}`);
const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
const ssrEntry = manifest.entries?.ssr?.program;
assert.ok(
  typeof ssrEntry === "string" && ssrEntry.length > 0,
  `expected "ssr" chunk in manifest entries: ${JSON.stringify(manifest.entries)}`
);
const ssrPath = path.join(outDir, ssrEntry);
assert.ok(fs.existsSync(ssrPath), `expected emitted ssr chunk at ${ssrPath}`);

// Stage minimal offline React / ReactDOM ESM shims under outDir/node_modules so Node can import
// and render the emitted SSR chunk without network access.
const nm = path.join(outDir, "node_modules");
fs.mkdirSync(path.join(nm, "react"), { recursive: true });
fs.writeFileSync(
  path.join(nm, "react", "package.json"),
  JSON.stringify({
    name: "react",
    type: "module",
    exports: {
      ".": "./index.mjs",
      "./jsx-runtime": "./jsx-runtime.mjs",
      "./compiler-runtime": "./compiler-runtime.mjs",
    },
  })
);
fs.writeFileSync(
  path.join(nm, "react", "index.mjs"),
  [
    "export const Fragment = Symbol.for('react.fragment');",
    "export const Suspense = Symbol.for('react.suspense');",
    "export class Component { constructor(props) { this.props = props; } }",
    "export const createElement = (type, props, ...children) => ({",
    "  $$typeof: Symbol.for('react.transitional.element'),",
    "  type,",
    "  props: children.length === 0 ? (props ?? {}) : { ...(props ?? {}), children: children.length === 1 ? children[0] : children },",
    "  key: props?.key ?? null,",
    "});",
    "export const createContext = (defaultValue) => ({ Provider: () => null, _currentValue: defaultValue });",
    "export const useState = (init) => [typeof init === 'function' ? init() : init, () => {}];",
    "export const useReducer = (reducer, init, initFn) => [initFn ? initFn(init) : init, () => {}];",
    "export const useContext = (ctx) => ctx._currentValue;",
    "export const useMemo = (fn) => fn();",
    "export const useRef = (v) => ({ current: v });",
    "export const useEffect = () => {};",
    "export const useLayoutEffect = () => {};",
    "export const useCallback = (fn) => fn;",
    "export const useId = () => ':r0:';",
    "export const useTransition = () => [false, (fn) => fn()];",
    "export const useDeferredValue = (v) => v;",
    "export const useSyncExternalStore = (_sub, getSnap) => getSnap();",
    "export const use = (v) => v;",
    "",
  ].join("\n")
);
fs.writeFileSync(
  path.join(nm, "react", "jsx-runtime.mjs"),
  [
    "export const Fragment = Symbol.for('react.fragment');",
    "export const jsx = (type, props, key) => ({ $$typeof: Symbol.for('react.transitional.element'), type, props: props ?? {}, key: key ?? null });",
    "export const jsxs = jsx;",
    "",
  ].join("\n")
);
fs.writeFileSync(
  path.join(nm, "react", "compiler-runtime.mjs"),
  "const S = Symbol.for('react.memo_cache_sentinel');\nexport const c = (n) => new Array(n).fill(S);\n"
);
fs.mkdirSync(path.join(nm, "react-dom"), { recursive: true });
fs.writeFileSync(
  path.join(nm, "react-dom", "package.json"),
  JSON.stringify({
    name: "react-dom",
    type: "module",
    exports: {
      ".": "./index.mjs",
      "./client": "./client.mjs",
      "./server": "./server.mjs",
    },
  })
);
fs.writeFileSync(
  path.join(nm, "react-dom", "index.mjs"),
  "export const createPortal = (children) => children;\n"
);
fs.writeFileSync(
  path.join(nm, "react-dom", "client.mjs"),
  "export const createRoot = () => ({ render() {}, unmount() {} });\nexport const hydrateRoot = createRoot;\n"
);
fs.writeFileSync(
  path.join(nm, "react-dom", "server.mjs"),
  [
    "const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');",
    "function renderNode(node) {",
    "  if (node == null || typeof node === 'boolean') return '';",
    "  if (typeof node === 'string' || typeof node === 'number') return esc(node);",
    "  if (Array.isArray(node)) return node.map(renderNode).join('');",
    "  if (typeof node === 'object' && 'type' in node) {",
    "    if (typeof node.type === 'function') return renderNode(node.type(node.props ?? {}));",
    "    if (typeof node.type === 'symbol') return renderNode(node.props?.children);",
    "    if (typeof node.type === 'string') return `<${node.type}>${renderNode(node.props?.children)}</${node.type}>`;",
    "  }",
    "  return esc(node);",
    "}",
    "export const renderToString = (el) => renderNode(el);",
    "export const renderToStaticMarkup = (el) => renderNode(el);",
    "",
  ].join("\n")
);

const mod = await import(pathToFileURL(ssrPath).href);
assert.equal(typeof mod.renderGreetingHtml, "function", "expected renderGreetingHtml export on ssr chunk");
const html = mod.renderGreetingHtml("Mires <SSR> & Co");
assert.equal(typeof html, "string", `expected HTML string, got: ${typeof html}`);
assert.ok(
  html.includes("Mires &lt;SSR&gt; &amp; Co"),
  `expected compiled SSR HTML to escape title, got:\n${html}`
);
assert.ok(
  !html.includes("<SSR>"),
  `expected compiled SSR HTML not to contain raw unescaped <SSR>, got:\n${html}`
);
EOF
echo "SCAFFOLD_VITE_REACT_SSR_OK"

echo "=== ALL 6 SCAFFOLD TEMPLATES E2E PASSED ==="
