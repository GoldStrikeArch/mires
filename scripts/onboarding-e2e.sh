#!/usr/bin/env bash
# Fast end-to-end smoke test of the full user onboarding loop:
#   1. `cargo mires new --template vite-react` (`scaffold.rs`) + native `cargo test`
#   2. `cargo mires bindgen --react` (`mires-bindgen` -> `extern_components!`)
#   3. Wiring generated `extern_components!` + `JsCallback` + `#[component(export)]`
#   4. Real `vite-plugin-mires` build, Fast Refresh HMR transform, Rollup production
#      bundling, live Node ESM execution, and auto-generated `src/mires-env.d.ts`
#   5. Strict `tsc --noEmit` on the scaffolded TSX application
#   6. `cargo mires add --init-rust --react --vite` (`--dry-run` + apply) in a JS-only Vite 8 dir

set -euo pipefail
unset CARGO_INCREMENTAL

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"
tsc_bin="$root/node_modules/.bin/tsc"

if [ ! -x "$cargo_mires" ]; then
	echo "onboarding-e2e.sh: missing $cargo_mires (run bash scripts/build.sh --locked)" >&2
	exit 1
fi

if [ ! -x "$tsc_bin" ]; then
	echo "onboarding-e2e.sh: missing $tsc_bin (run npm ci --ignore-scripts)" >&2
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
app_dir="$tmp/onboarding-app"

echo "==> [onboarding-e2e] 1/6: cargo mires new --template vite-react"
"$cargo_mires" new "$app_dir" --template vite-react --mires-path "$root"
cp "$root/Cargo.lock" "$app_dir/Cargo.lock"
for expected in Cargo.toml src/lib.rs src/App.tsx vite.config.ts tsconfig.json; do
	if [ ! -f "$app_dir/$expected" ]; then
		echo "onboarding-e2e.sh: missing scaffolded file $expected" >&2
		exit 1
	fi
done
APP_DIR="$app_dir" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const pkg = JSON.parse(fs.readFileSync(path.join(process.env.APP_DIR, "package.json"), "utf8"));
assert.equal(pkg.devDependencies?.vite, "^8.0.0", JSON.stringify(pkg.devDependencies));
assert.equal(
  pkg.devDependencies?.["@vitejs/plugin-react"],
  "^6.0.0",
  JSON.stringify(pkg.devDependencies)
);
EOF
"${cargo_host[@]}" test --manifest-path "$app_dir/Cargo.toml" --target-dir "$target_dir"

echo "==> [onboarding-e2e] 2/6: cargo mires bindgen --react (extern_components!)"
mkdir -p "$app_dir/node_modules/onboarding-ui"
cat >"$app_dir/node_modules/onboarding-ui/package.json" <<'EOF'
{
  "name": "onboarding-ui",
  "version": "1.0.0",
  "type": "module",
  "main": "./index.mjs",
  "types": "./index.d.ts"
}
EOF
cat >"$app_dir/node_modules/onboarding-ui/index.d.ts" <<'EOF'
export interface ActionBannerProps {
  title: string;
  emphasis?: string;
  onAction?: (payload: string) => void;
  children?: React.ReactNode;
}

export const ActionBanner: React.FC<ActionBannerProps>;
EOF
cat >"$app_dir/node_modules/onboarding-ui/index.mjs" <<'EOF'
export function ActionBanner(props) {
  return { kind: "ActionBanner", props };
}
EOF

"$cargo_mires" bindgen \
	"$app_dir/node_modules/onboarding-ui/index.d.ts" \
	--module onboarding-ui \
	--react \
	-o "$app_dir/src/onboarding_ui.rs"

if ! grep -q 'extern_components!' "$app_dir/src/onboarding_ui.rs"; then
	echo "onboarding-e2e.sh: expected extern_components! in generated src/onboarding_ui.rs" >&2
	exit 1
fi
if ! grep -q 'ActionBanner' "$app_dir/src/onboarding_ui.rs"; then
	echo "onboarding-e2e.sh: expected ActionBanner binding in src/onboarding_ui.rs" >&2
	exit 1
fi

echo "==> [onboarding-e2e] 3/6: wire extern_components! + JsCallback into scaffolded crate"
cat >>"$app_dir/src/lib.rs" <<'EOF'

pub mod onboarding_ui;

use crate::onboarding_ui::ActionBanner;
use mires::prelude::*;

#[js_export(rename_all = "camelCase")]
pub fn format_banner_label(label: String, formatter: JsCallback<(String,), String>) -> String {
    format!("{}!", formatter.call((label,)))
}

#[component(export)]
pub fn OnboardingPanel(label: String, on_trigger: Callback<String>) -> Element {
    rsx! {
        <section class="onboarding-panel">
            <ActionBanner
                title={label}
                emphasis="success"
                on_action={on_trigger}
            >
                <GreetingCard
                    title={"Welcome".to_string()}
                    subtitle={Some("Scaffold + Bindgen".to_string())}
                    on_select={Callback::noop()}
                >
                    <span>"Ready"</span>
                </GreetingCard>
            </ActionBanner>
        </section>
    }
}
EOF

"${cargo_host[@]}" test --manifest-path "$app_dir/Cargo.toml" --target-dir "$target_dir"

echo "==> [onboarding-e2e] 4/6: vite-plugin-mires build + Fast Refresh + Rollup bundle + Node run"
APP_DIR="$app_dir" TARGET_DIR="$target_dir" CARGO_MIRES="$cargo_mires" MIRES_ROOT="$root" \
	node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const appDir = process.env.APP_DIR;
const miresRoot = process.env.MIRES_ROOT;

const { default: miresVitePlugin } = await import(
  pathToFileURL(path.join(miresRoot, "packages", "vite-plugin-mires", "index.mjs")).href
);
const { rollup } = await import(
  pathToFileURL(path.join(miresRoot, "node_modules", "rollup", "dist", "es", "rollup.js")).href
);

// 4a. Dev-mode Fast Refresh load check on the compiled virtual:mires entry.
const devPlugin = miresVitePlugin({
  crateDir: appDir,
  targetDir: process.env.TARGET_DIR,
  cargoMiresBin: process.env.CARGO_MIRES,
  miresRoot,
  profile: "dev",
  reactRefresh: "auto",
});
devPlugin.configResolved({ command: "serve", root: appDir });
await devPlugin.buildStart.call({});
const devResolved = await devPlugin.resolveId("virtual:mires");
assert.ok(devResolved, "expected vite-plugin-mires to resolve virtual:mires in serve mode");
const devLoaded = await devPlugin.load(devResolved);
const hmrCode = typeof devLoaded === "string" ? devLoaded : devLoaded?.code;
assert.ok(hmrCode && hmrCode.includes("OnboardingPanel"), "expected OnboardingPanel in dev code");
assert.ok(
  hmrCode.includes('import * as __miresRefreshNs from "/@react-refresh";') &&
    hmrCode.includes("import.meta.hot.accept"),
  "expected Fast Refresh HMR footer for OnboardingPanel"
);

// 4b. Production Rollup bundle through vite-plugin-mires (same Rollup hook surface as `vite build`).
const bundleEntry = path.join(appDir, "src", "onboarding-entry.mjs");
fs.writeFileSync(
  bundleEntry,
  [
    'export { GreetingCard, OnboardingPanel, formatBannerLabel } from "virtual:mires";',
    "",
  ].join("\n"),
  "utf8"
);

const buildPlugin = miresVitePlugin({
  crateDir: appDir,
  targetDir: process.env.TARGET_DIR,
  cargoMiresBin: process.env.CARGO_MIRES,
  miresRoot,
  profile: "release-speed",
  reactRefresh: false,
});
buildPlugin.configResolved({ command: "build", root: appDir });

const bundle = await rollup({
  input: bundleEntry,
  external: [
    "react",
    "react/jsx-runtime",
    "react/jsx-dev-runtime",
    "react/compiler-runtime",
    "react-dom",
    "react-dom/server",
    "onboarding-ui",
  ],
  plugins: [buildPlugin],
});
const distDir = path.join(appDir, "dist");
fs.mkdirSync(distDir, { recursive: true });
const outFile = path.join(distDir, "onboarding-bundle.mjs");
await bundle.write({ file: outFile, format: "es" });
await bundle.close();

// Verify auto-generated `src/mires-env.d.ts` covers scaffold + bindgen + JsCallback exports.
const shimPath = path.join(appDir, "src", "mires-env.d.ts");
assert.ok(fs.existsSync(shimPath), "expected vite-plugin-mires to auto-generate src/mires-env.d.ts");
const shim = fs.readFileSync(shimPath, "utf8");
for (const sym of ['declare module "virtual:mires"', "GreetingCard", "OnboardingPanel", "formatBannerLabel"]) {
  assert.ok(shim.includes(sym), `expected ${sym} in src/mires-env.d.ts:\n${shim}`);
}

// Install lightweight offline React 19 ESM stubs in dist/node_modules and execute the Rollup bundle.
const distNm = path.join(distDir, "node_modules");
fs.mkdirSync(path.join(distNm, "react"), { recursive: true });
fs.writeFileSync(
  path.join(distNm, "react", "package.json"),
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
  path.join(distNm, "react", "index.mjs"),
  [
    "export const useState = (init) => [typeof init === 'function' ? init() : init, () => {}];",
    "export const useMemo = (fn) => fn();",
    "export const useRef = (v) => ({ current: v });",
    "export const useEffect = () => {};",
    "export const useLayoutEffect = () => {};",
    "export const useCallback = (fn) => fn;",
    "export const useId = () => ':r0:';",
    "",
  ].join("\n")
);
fs.writeFileSync(
  path.join(distNm, "react", "jsx-runtime.mjs"),
  [
    "export const Fragment = Symbol.for('react.fragment');",
    "export const jsx = (type, props, key) => ({ $$typeof: 'el', type, props, key: key ?? null });",
    "export const jsxs = jsx;",
    "",
  ].join("\n")
);
fs.writeFileSync(
  path.join(distNm, "react", "compiler-runtime.mjs"),
  "const S = Symbol.for('react.memo_cache_sentinel');\nexport const c = (n) => new Array(n).fill(S);\n"
);
fs.mkdirSync(path.join(distNm, "react-dom"), { recursive: true });
fs.writeFileSync(
  path.join(distNm, "react-dom", "package.json"),
  JSON.stringify({
    name: "react-dom",
    type: "module",
    exports: { ".": "./index.mjs", "./server": "./server.mjs" },
  })
);
fs.writeFileSync(
  path.join(distNm, "react-dom", "index.mjs"),
  "export const createPortal = (children) => children;\n"
);
fs.writeFileSync(
  path.join(distNm, "react-dom", "server.mjs"),
  "export const renderToStaticMarkup = () => '<div>ssr</div>';\n"
);
fs.cpSync(
  path.join(appDir, "node_modules", "onboarding-ui"),
  path.join(distNm, "onboarding-ui"),
  { recursive: true }
);

const mod = await import(pathToFileURL(outFile).href);
assert.equal(mod.formatBannerLabel("mires", (s) => s.toUpperCase()), "MIRES!");

const triggered = [];
const tree = mod.OnboardingPanel({
  label: "Ship",
  onTrigger: (payload) => triggered.push(payload),
});
assert.equal(tree.type, "section");
assert.equal(tree.props.className, "onboarding-panel");
const bannerEl = tree.props.children;
assert.equal(typeof bannerEl.type, "function");
assert.equal(bannerEl.type.name, "ActionBanner");
assert.equal(bannerEl.props.title, "Ship");
assert.equal(bannerEl.props.emphasis, "success");
assert.equal(typeof bannerEl.props.onAction, "function");
bannerEl.props.onAction("clicked-ok");
assert.deepEqual(triggered, ["clicked-ok"]);
console.log("ONBOARDING_RUNTIME_AND_BUNDLE_OK");
EOF

echo "==> [onboarding-e2e] 5/6: strict tsc --noEmit on scaffolded TSX + virtual:mires"
mkdir -p \
	"$app_dir/node_modules/@types/react" \
	"$app_dir/node_modules/@types/react-dom" \
	"$app_dir/node_modules/vite"

cat >"$app_dir/node_modules/@types/react/package.json" <<'EOF'
{"name":"@types/react","version":"19.0.0","types":"index.d.ts","exports":{".":{"types":"./index.d.ts"},"./jsx-runtime":{"types":"./jsx-runtime.d.ts"}}}
EOF
cat >"$app_dir/node_modules/@types/react/index.d.ts" <<'EOF'
export type ReactNode = ReactElement<any> | string | number | bigint | boolean | Iterable<ReactNode> | null | undefined;
export interface ReactElement<P = any, T = any> { type: T; props: P; key: string | null; }
export type Dispatch<A> = (value: A) => void;
export type SetStateAction<S> = S | ((prevState: S) => S);
export declare function useState<S>(initialState: S | (() => S)): [S, Dispatch<SetStateAction<S>>];
export declare const StrictMode: (props: { children?: ReactNode }) => ReactElement;
export namespace JSX {
  export interface Element extends ReactElement<any> {}
  export interface ElementChildrenAttribute { children: {}; }
  export interface IntrinsicAttributes { key?: string | number | null; }
  export interface IntrinsicElements { [elemName: string]: any; }
}
EOF
cat >"$app_dir/node_modules/@types/react/jsx-runtime.d.ts" <<'EOF'
import type { JSX, ReactElement } from "./index.js";
export { JSX };
export declare const Fragment: unique symbol;
export declare function jsx(type: any, props: any, key?: any): ReactElement;
export declare function jsxs(type: any, props: any, key?: any): ReactElement;
EOF
cat >"$app_dir/node_modules/@types/react-dom/package.json" <<'EOF'
{"name":"@types/react-dom","version":"19.0.0","types":"client.d.ts","exports":{".":{"types":"./client.d.ts"},"./client":{"types":"./client.d.ts"}}}
EOF
cat >"$app_dir/node_modules/@types/react-dom/client.d.ts" <<'EOF'
import type { ReactNode } from "react";
export interface Root { render(children: ReactNode): void; unmount(): void; }
export declare function createRoot(container: Element | DocumentFragment): Root;
EOF
cat >"$app_dir/node_modules/vite/package.json" <<'EOF'
{"name":"vite","version":"8.0.0","types":"client.d.ts","exports":{"./client":{"types":"./client.d.ts"}}}
EOF
: >"$app_dir/node_modules/vite/client.d.ts"

cat >"$app_dir/src/OnboardingCheck.tsx" <<'EOF'
import { GreetingCard, OnboardingPanel, formatBannerLabel } from "virtual:mires";

export function OnboardingCheck() {
  const formatted: string = formatBannerLabel("mires", (s: string) => s.toUpperCase());
  return (
    <OnboardingPanel label={formatted} onTrigger={(msg: string) => void msg} />
  );
}

export function GreetingSmoke() {
  return (
    <GreetingCard title="ok" onSelect={(s: string) => void s}>
      <span>ready</span>
    </GreetingCard>
  );
}
EOF

"$tsc_bin" -p "$app_dir/tsconfig.json"

echo "==> [onboarding-e2e] 6/6: cargo mires add --init-rust --react --vite (--dry-run + real apply)"
js_only_dir="$tmp/js-only-vite8"
mkdir -p "$js_only_dir/src"
cat >"$js_only_dir/package.json" <<'EOF'
{
  "name": "js-only-vite8",
  "private": true,
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build"
  },
  "dependencies": {
    "react": "^19.0.0",
    "react-dom": "^19.0.0"
  },
  "devDependencies": {
    "@vitejs/plugin-react": "^6.0.0",
    "vite": "^8.0.0"
  }
}
EOF
cat >"$js_only_dir/vite.config.ts" <<'EOF'
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
});
EOF
cat >"$js_only_dir/src/App.tsx" <<'EOF'
export function App() {
  return null;
}
EOF

cp "$js_only_dir/package.json" "$tmp/js-only-pkg.orig.json"
cp "$js_only_dir/vite.config.ts" "$tmp/js-only-vite.orig.ts"

(
	cd "$js_only_dir"
	"$cargo_mires" add --init-rust --react --vite --mires-path "$root" --dry-run
)
if [ -e "$js_only_dir/rust" ]; then
	echo "onboarding-e2e.sh: --init-rust --dry-run must not create ./rust" >&2
	exit 1
fi
diff -u "$tmp/js-only-pkg.orig.json" "$js_only_dir/package.json"
diff -u "$tmp/js-only-vite.orig.ts" "$js_only_dir/vite.config.ts"

(
	cd "$js_only_dir"
	"$cargo_mires" add --init-rust --react --vite --mires-path "$root"
)
for expected in rust/Cargo.toml rust/src/lib.rs; do
	if [ ! -f "$js_only_dir/$expected" ]; then
		echo "onboarding-e2e.sh: --init-rust did not create $expected" >&2
		exit 1
	fi
done
if ! grep -Fq 'js-dir = ".."' "$js_only_dir/rust/Cargo.toml"; then
	echo "onboarding-e2e.sh: expected js-dir = \"..\" in rust/Cargo.toml" >&2
	exit 1
fi
if ! grep -Fq 'unplugin-mires' "$js_only_dir/package.json"; then
	echo "onboarding-e2e.sh: expected unplugin-mires in js-only package.json" >&2
	exit 1
fi
if ! grep -Fq 'crateDir: "./rust"' "$js_only_dir/vite.config.ts"; then
	echo "onboarding-e2e.sh: expected crateDir: \"./rust\" in js-only vite.config.ts" >&2
	exit 1
fi
cp "$root/Cargo.lock" "$js_only_dir/rust/Cargo.lock"
"${cargo_host[@]}" check --manifest-path "$js_only_dir/rust/Cargo.toml" --target-dir "$target_dir"
"$cargo_mires" types \
	--manifest-path "$js_only_dir/rust/Cargo.toml" \
	--target-dir "$target_dir" \
	--mires-root "$root"
if [ ! -f "$js_only_dir/src/mires-env.d.ts" ]; then
	echo "onboarding-e2e.sh: expected cargo mires types to emit src/mires-env.d.ts via js-dir = \"..\"" >&2
	exit 1
fi
echo "ONBOARDING_ADD_INIT_RUST_OK"
echo "=== FULL DX ONBOARDING E2E SMOKE SUITE PASSED ==="
