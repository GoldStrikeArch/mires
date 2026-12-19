#!/usr/bin/env bash
# Curated React ecosystem bindgen smoke suite (zero-network by default).
#
# Generates `mires_react::extern_components!` bindings from real-world `.d.ts` patterns
# (Lucide SVG icons, Radix UI primitives, MUI OverridableComponent/ExtendButtonBase,
# TanStack Table generics/discriminated unions/overloads, and polymorphic `as` components),
# then compiles a real Rust crate consuming every generated component inside `rsx!` under
# BOTH `cargo +stable check` and `cargo-mires build --release`.
#
# Optional: pass `--live-npm <dir-containing-node_modules>` to also probe live installed
# npm packages (`lucide-react`, `@radix-ui/react-dialog`, `@radix-ui/react-tabs`,
# `@mui/material`, `@tanstack/react-table`).

set -euo pipefail
unset CARGO_INCREMENTAL

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"
live_npm_dir=""

while [ $# -gt 0 ]; do
	case "$1" in
		--live-npm)
			shift
			live_npm_dir="${1:?missing directory after --live-npm}"
			shift
			;;
		*)
			echo "usage: $0 [--live-npm <dir-with-node_modules>]" >&2
			exit 2
			;;
	esac
done

if [ ! -x "$cargo_mires" ]; then
	echo "react-ecosystem-smoke.sh: missing $cargo_mires (run bash scripts/build.sh --locked)" >&2
	exit 1
fi

tmp=$(cd -- "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$tmp"' EXIT

dts_dir="$tmp/dts"
crate_dir="$tmp/consumer"
mkdir -p "$dts_dir" "$crate_dir/src"

cat >"$dts_dir/lucide.d.ts" <<'EOF'
import * as React from "react";
export interface LucideProps extends Omit<React.SVGProps<SVGSVGElement>, "ref"> {
  size?: string | number;
  absoluteStrokeWidth?: boolean;
}
export declare const Check: React.ForwardRefExoticComponent<LucideProps & React.RefAttributes<SVGSVGElement>>;
export declare const ArrowRight: React.ForwardRefExoticComponent<LucideProps & React.RefAttributes<SVGSVGElement>>;
export declare const icons: { Check: typeof Check; ArrowRight: typeof ArrowRight };
EOF

cat >"$dts_dir/radix.d.ts" <<'EOF'
import * as React from "react";
declare const Primitive: {
  button: React.ForwardRefExoticComponent<React.ComponentPropsWithoutRef<"button">>;
  div: React.ForwardRefExoticComponent<React.ComponentPropsWithoutRef<"div">>;
};
declare const ActivationMode: {
  readonly Automatic: "automatic";
  readonly Manual: "manual";
};
export type ActivationMode = (typeof ActivationMode)[keyof typeof ActivationMode];
export interface DialogProps {
  open?: boolean | undefined;
  onOpenChange?: { bivarianceHack(open: boolean): void }["bivarianceHack"] | undefined;
  activationMode?: ActivationMode | undefined;
  children?: React.ReactNode;
}
export declare const Dialog: React.FC<DialogProps>;
export interface DialogTriggerProps extends React.ComponentPropsWithoutRef<typeof Primitive.button> {
  asChild?: boolean;
}
export declare const DialogTrigger: React.ForwardRefExoticComponent<DialogTriggerProps & React.RefAttributes<HTMLButtonElement>>;
EOF

cat >"$dts_dir/mui.d.ts" <<'EOF'
import * as React from "react";
type DistributiveOmit<T, K extends keyof any> = T extends any ? Omit<T, K> : never;
type Overwrite<T, U> = DistributiveOmit<T, keyof U> & U;
type GenerateStringUnion<T> = Extract<{ [Key in keyof T]: true extends T[Key] ? Key : never }[keyof T], string>;
type OverridableStringUnion<T extends string, U = {}> = GenerateStringUnion<Overwrite<Record<T, true>, U>>;
export interface OverridableTypeMap { props: {}; defaultComponent: React.ElementType; }
export interface CommonProps { className?: string; style?: React.CSSProperties; }
export type BaseProps<M extends OverridableTypeMap> = M["props"] & CommonProps;
export type OverrideProps<M extends OverridableTypeMap, C extends React.ElementType> =
  BaseProps<M> & DistributiveOmit<React.ComponentPropsWithRef<C>, keyof BaseProps<M>>;
export type DefaultComponentProps<M extends OverridableTypeMap> =
  BaseProps<M> & DistributiveOmit<React.ComponentPropsWithRef<M["defaultComponent"]>, keyof BaseProps<M>>;
export interface OverridableComponent<M extends OverridableTypeMap> {
  <C extends React.ElementType>(props: { component: C } & OverrideProps<M, C>): React.JSX.Element | null;
  (props: DefaultComponentProps<M>): React.JSX.Element | null;
}
export interface ButtonOwnProps {
  children?: React.ReactNode;
  disabled?: boolean;
  variant?: OverridableStringUnion<"text" | "outlined" | "contained", {}>;
  size?: OverridableStringUnion<"small" | "medium" | "large", {}>;
}
export interface ButtonTypeMap<P = {}, D extends React.ElementType = "button"> {
  props: P & ButtonOwnProps;
  defaultComponent: D;
}
export type ExtendButtonBase<M extends OverridableTypeMap> =
  ((props: { href: string } & OverrideProps<M, "a">) => React.JSX.Element) & OverridableComponent<M>;
export declare const MuiButton: ExtendButtonBase<ButtonTypeMap>;
EOF

cat >"$dts_dir/tanstack.d.ts" <<'EOF'
import * as React from "react";
export type FlexRenderProps<TData, TValue = unknown> =
  | { cell: TValue; header?: never; footer?: never }
  | { header: TData; cell?: never; footer?: never }
  | { footer: TData; cell?: never; header?: never };
export declare function FlexRender<TData, TValue = unknown>(
  props: FlexRenderProps<TData, TValue>
): string | number | boolean | Iterable<React.ReactNode> | JSX.Element | null | undefined;
export declare function Subscribe<TSource>(props: {
  source: TSource;
  selector?: undefined;
  children: React.ReactNode;
}): ReturnType<React.FunctionComponent>;
export declare function Subscribe<TSource, TSelected>(props: {
  source: TSource;
  selector: (state: TSource) => TSelected;
  children: React.ReactNode;
}): ReturnType<React.FunctionComponent>;
EOF

cat >"$dts_dir/router_headless_motion.d.ts" <<'EOF'
import * as React$1 from "react";
import * as react_jsx_runtime from "react/jsx-runtime";

export type ControllerProps = {
  name: string;
  render: (ctx: { value: string }) => import("react").ReactElement;
};
export declare const Controller: (props: ControllerProps) => import("react").ReactElement;

export interface BrowserRouterProps {
  basename?: string;
  children?: React$1.ReactNode;
}
export declare function BrowserRouter({ basename, children }: BrowserRouterProps): React$1.JSX.Element;

interface BaseHeadingComp {
  <TTag extends React$1.ElementType = "h2">(props: {
    as?: TTag;
    children?: React$1.ReactNode | ((bag: { open: boolean }) => React$1.ReactElement);
  }): React$1.JSX.Element;
}
interface HeadlessTitleComp extends BaseHeadingComp {}
export declare let HeadlessTitle: HeadlessTitleComp;

export declare const MotionPresence: (
  props: React$1.PropsWithChildren<{ mode?: "sync" | "wait" }>
) => react_jsx_runtime.JSX.Element | null;
EOF

"$cargo_mires" bindgen "$dts_dir/lucide.d.ts" --module "lucide-react" --react --include Check,ArrowRight -o "$crate_dir/src/lucide.rs"
"$cargo_mires" bindgen "$dts_dir/radix.d.ts" --module "@radix-ui/react-dialog" --react -o "$crate_dir/src/radix.rs"
"$cargo_mires" bindgen "$dts_dir/mui.d.ts" --module "@mui/material" --react -o "$crate_dir/src/mui.rs"
"$cargo_mires" bindgen "$dts_dir/tanstack.d.ts" --module "@tanstack/react-table" --react -o "$crate_dir/src/tanstack.rs"
"$cargo_mires" bindgen "$dts_dir/router_headless_motion.d.ts" --module "acme-react-kit" --react -o "$crate_dir/src/kit.rs"

cat >"$crate_dir/Cargo.toml" <<EOF
[workspace]

[package]
name = "react-ecosystem-smoke"
version = "0.1.0"
edition = "2021"

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react" }
mires-web = { path = "$root/ecosystem/mires-web" }
EOF
cp "$root/Cargo.lock" "$crate_dir/Cargo.lock"

cat >"$crate_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

pub mod kit;
pub mod lucide;
pub mod mui;
pub mod radix;
pub mod tanstack;

use mires::prelude::*;
use mires_react::prelude::*;

use crate::kit::{BrowserRouter, HeadlessTitle, MotionPresence};
use crate::lucide::{ArrowRight, Check};
use crate::mui::MuiButton;
use crate::radix::{ActivationMode, Dialog, DialogTrigger};
use crate::tanstack::{FlexRender, Subscribe};

#[component(export)]
pub fn EcosystemShowcase(source: JsValue, cell: JsValue) -> Element {
    let (open, set_open) = use_state(|| false);
    let btn_style = Style::new().set("gap", "8px");

    rsx! {
        <BrowserRouter basename="/app">
            <MotionPresence mode="wait">
                <Dialog
                    open={open.get()}
                    activation_mode={ActivationMode::Automatic}
                    on_open_change={Callback::new(move |next: bool| set_open.set(next))}
                >
                    <HeadlessTitle>"Release Notes"</HeadlessTitle>
                    <DialogTrigger disabled={false} on_click={move |_| set_open.set(true)}>
                        <Check color="green" stroke_width={2.0} />
                        "Open Dialog"
                    </DialogTrigger>
                    <MuiButton variant="contained" size="medium" style={btn_style} on_click={move |_| set_open.set(false)}>
                        "Confirm"
                        <ArrowRight color="white" />
                    </MuiButton>
                    <FlexRender::<JsValue, JsValue> cell={cell} />
                    <Subscribe::<JsValue, JsValue> source={source}>
                        <span>"Subscribed"</span>
                    </Subscribe>
                </Dialog>
            </MotionPresence>
        </BrowserRouter>
    }
}
EOF

echo "==> Running cargo +stable check on generated ecosystem bindings + rsx! consumer"
cargo +stable check --manifest-path "$crate_dir/Cargo.toml" --target-dir "$tmp/target"

echo "==> Building ecosystem consumer with cargo-mires --release --npm"
"$cargo_mires" build --manifest-path "$crate_dir/Cargo.toml" --release --npm --out-dir "$tmp/out" --target-dir "$tmp/target" --mires-root "$root"

# shellcheck disable=SC2016
node --input-type=module -e '
  import assert from "node:assert/strict";
  import fs from "node:fs";
  const pkg = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
  for (const dep of ["react", "lucide-react", "@radix-ui/react-dialog", "@mui/material", "@tanstack/react-table", "acme-react-kit"]) {
    assert.ok(pkg.peerDependencies?.[dep], `expected peerDependency "${dep}" in ${JSON.stringify(pkg.peerDependencies)}`);
  }
  console.log("ECOSYSTEM_PEER_DEPS_OK:", Object.keys(pkg.peerDependencies).sort().join(", "));
' "$tmp/out/package.json"

echo "==> Verifying examples/react-npm-interop showcase (native tests, Mires build, TSX types, .rs stack trace)"
showcase_dir="$tmp/react-npm-interop"
cp -R "$root/examples/react-npm-interop" "$showcase_dir"
rm -rf "$showcase_dir/Cargo.lock" "$showcase_dir/target" "$showcase_dir/dist" "$showcase_dir/node_modules"
cp "$root/Cargo.lock" "$showcase_dir/Cargo.lock"
SHOWCASE_TOML="$showcase_dir/Cargo.toml" REPO_ROOT="$root" node --input-type=module <<'EOF'
import fs from "node:fs";
const p = process.env.SHOWCASE_TOML;
const root = process.env.REPO_ROOT;
fs.writeFileSync(p, fs.readFileSync(p, "utf8").replaceAll('path = "../../', `path = "${root}/`));
EOF

cargo +stable test --manifest-path "$showcase_dir/Cargo.toml" --target-dir "$tmp/target"
"$cargo_mires" build \
	--manifest-path "$showcase_dir/Cargo.toml" \
	--profile dev \
	--npm \
	--source-map \
	--dts \
	--out-dir "$tmp/showcase-out" \
	--target-dir "$tmp/target" \
	--mires-root "$root"

SHOWCASE_DIR="$showcase_dir" SHOWCASE_OUT="$tmp/showcase-out" MIRES_ROOT="$root" \
	node --enable-source-maps --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const outDir = process.env.SHOWCASE_OUT;
const pkg = JSON.parse(fs.readFileSync(path.join(outDir, "package.json"), "utf8"));
for (const dep of ["react", "lucide-react", "@radix-ui/react-dialog"]) {
  assert.ok(
    pkg.peerDependencies?.[dep],
    `expected showcase peerDependency "${dep}", got ${JSON.stringify(pkg.peerDependencies)}`
  );
}

// Verify auto-generated `src/mires-env.d.ts` via `unplugin-mires/core`
const { renderVirtualDtsShim } = await import(
  pathToFileURL(path.join(process.env.MIRES_ROOT, "packages", "unplugin-mires", "core.mjs")).href
);
const shimPath = path.join(process.env.SHOWCASE_DIR, "src", "mires-env.d.ts");
const shim = renderVirtualDtsShim({
  shimPath,
  entryDts: path.join(outDir, "react_npm_interop.d.mts"),
});
assert.ok(shim && shim.includes("ReleaseNoteModal") && shim.includes("ReleaseNote"));
fs.writeFileSync(shimPath, shim, "utf8");

// Verify Node `--enable-source-maps` maps a Rust panic stack trace back to `src/lib.rs`
// running the UNMODIFIED `react_npm_interop.mjs` + `.mjs.map` against stub ESM packages!
const stubMod = (exports) =>
  exports.map((e) => `export const ${e} = () => null;`).join("\n") + "\n";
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
fs.writeFileSync(path.join(nm, "react", "index.mjs"), stubMod(["useState", "useMemo", "useRef", "useEffect", "useLayoutEffect", "useCallback", "useId"]));
fs.writeFileSync(path.join(nm, "react", "jsx-runtime.mjs"), stubMod(["jsx", "jsxs", "Fragment"]));
fs.writeFileSync(path.join(nm, "react", "compiler-runtime.mjs"), "const S = Symbol.for('react.memo_cache_sentinel');\nexport const c = (n) => new Array(n).fill(S);\n");
fs.mkdirSync(path.join(nm, "react-dom"), { recursive: true });
fs.writeFileSync(path.join(nm, "react-dom", "package.json"), JSON.stringify({ name: "react-dom", type: "module", exports: { ".": "./index.mjs" } }));
fs.writeFileSync(path.join(nm, "react-dom", "index.mjs"), stubMod(["createPortal"]));
fs.mkdirSync(path.join(nm, "lucide-react"), { recursive: true });
fs.writeFileSync(path.join(nm, "lucide-react", "package.json"), JSON.stringify({ name: "lucide-react", type: "module", main: "index.mjs" }));
fs.writeFileSync(path.join(nm, "lucide-react", "index.mjs"), stubMod(["Check", "Plus", "Sparkles", "X"]));
fs.mkdirSync(path.join(nm, "@radix-ui", "react-dialog"), { recursive: true });
fs.writeFileSync(path.join(nm, "@radix-ui", "react-dialog", "package.json"), JSON.stringify({ name: "@radix-ui/react-dialog", type: "module", main: "index.mjs" }));
fs.writeFileSync(
  path.join(nm, "@radix-ui", "react-dialog", "index.mjs"),
  stubMod(["Root", "Trigger", "Portal", "Overlay", "Content", "Title", "Description", "Close"])
);

const mod = await import(pathToFileURL(path.join(outDir, "react_npm_interop.mjs")).href);
assert.equal(typeof mod.ReleaseNoteModal, "function");
assert.equal(mod.assertValidTag(" v0.2.0 "), "v0.2.0");
let caughtStack = "";
try {
  mod.assertValidTag("   ");
} catch (err) {
  caughtStack = err instanceof Error ? (err.stack ?? "") : String(err);
}
assert.match(caughtStack, /lib\.rs:\d+/, `expected .rs stack frame, got:\n${caughtStack}`);
console.log("SHOWCASE_RUNTIME_AND_SOURCEMAP_OK");
EOF

if [ -x "$root/node_modules/.bin/tsc" ]; then
	mkdir -p \
		"$showcase_dir/node_modules/@types/react" \
		"$showcase_dir/node_modules/@types/react-dom" \
		"$showcase_dir/node_modules/vite"
	cat >"$showcase_dir/node_modules/@types/react/package.json" <<'EOF'
{"name":"@types/react","version":"19.0.0","types":"index.d.ts","exports":{".":{"types":"./index.d.ts"},"./jsx-runtime":{"types":"./jsx-runtime.d.ts"}}}
EOF
	cat >"$showcase_dir/node_modules/@types/react/index.d.ts" <<'EOF'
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
	cat >"$showcase_dir/node_modules/@types/react/jsx-runtime.d.ts" <<'EOF'
import type { JSX, ReactElement } from "./index.js";
export { JSX };
export declare const Fragment: unique symbol;
export declare function jsx(type: any, props: any, key?: any): ReactElement;
export declare function jsxs(type: any, props: any, key?: any): ReactElement;
EOF
	cat >"$showcase_dir/node_modules/@types/react-dom/package.json" <<'EOF'
{"name":"@types/react-dom","version":"19.0.0","types":"client.d.ts","exports":{".":{"types":"./client.d.ts"},"./client":{"types":"./client.d.ts"}}}
EOF
	cat >"$showcase_dir/node_modules/@types/react-dom/client.d.ts" <<'EOF'
import type { ReactNode } from "react";
export interface Root { render(children: ReactNode): void; unmount(): void; }
export declare function createRoot(container: Element | DocumentFragment): Root;
EOF
	cat >"$showcase_dir/node_modules/vite/package.json" <<'EOF'
{"name":"vite","version":"6.0.0","types":"client.d.ts","exports":{"./client":{"types":"./client.d.ts"}}}
EOF
	: >"$showcase_dir/node_modules/vite/client.d.ts"
	"$root/node_modules/.bin/tsc" -p "$showcase_dir/tsconfig.json"
	echo "SHOWCASE_STRICT_TSX_OK"
fi

react_nm="$root/oracle/react-memo/node_modules"
if [ -d "$react_nm/react" ] && [ -d "$react_nm/happy-dom" ] && [ -d "$react_nm/esbuild" ]; then
	echo "==> Verifying real React 19 third-party hook runtime parity (dev + release) & prop validation"
	hook_crate="$tmp/hook-runtime"
	mkdir -p "$hook_crate/src" "$hook_crate/node_modules/mini-query"
	cat >"$hook_crate/node_modules/mini-query/package.json" <<'EOF'
{"name":"mini-query","version":"1.0.0","type":"module","exports":{".":"./index.mjs"}}
EOF
	cat >"$hook_crate/node_modules/mini-query/index.mjs" <<'EOF'
import { createContext, createElement, useContext, useEffect, useState } from "react";
const QueryCtx = createContext(null);
export function QueryClientProvider({ client, children }) {
  return createElement(QueryCtx.Provider, { value: client }, children);
}
export function useQuery(opts) {
  const client = useContext(QueryCtx);
  if (!client) throw new Error("missing QueryClientProvider");
  const key = opts.queryKey;
  const [state, setState] = useState({ isLoading: true, data: null });
  useEffect(() => {
    let active = true;
    Promise.resolve(client.fetch(key)).then((data) => {
      if (active) setState({ isLoading: false, data });
    });
    return () => { active = false; };
  }, [client, key]);
  return state;
}
EOF
	cat >"$hook_crate/Cargo.toml" <<EOF
[workspace]

[package]
name = "hook-runtime"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react" }
EOF
	cp "$root/Cargo.lock" "$hook_crate/Cargo.lock"
	cat >"$hook_crate/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]

use mires::prelude::*;
use mires_react::prelude::*;

#[js_interface(rename_all = "camelCase")]
pub struct QueryOpts {
    pub query_key: JsString,
}

#[js_interface(rename_all = "camelCase")]
pub struct QueryResult {
    pub is_loading: bool,
    pub data: Option<JsString>,
}

js_bindings! {
    module = "mini-query";

    #[js(call = "useQuery")]
    fn use_query(opts: QueryOpts) -> QueryResult;
}

#[component(export)]
pub fn QueryCard(user_id: String, limit: u32) -> Element {
    let opts = QueryOpts::builder()
        .query_key(JsString::from(format!("user:{user_id}:{limit}")))
        .build();
    let res = use_query(opts);
    let text = if res.is_loading() {
        "Loading...".to_owned()
    } else {
        res.data().map(|s| s.to_rust_string()).unwrap_or_else(|| "empty".to_owned())
    };
    rsx! {
        <div data-testid="query-card">{text}</div>
    }
}
EOF
	"$cargo_mires" build --manifest-path "$hook_crate/Cargo.toml" --profile dev --out-dir "$tmp/hook-dev" --target-dir "$tmp/target" --mires-root "$root"
	"$cargo_mires" build --manifest-path "$hook_crate/Cargo.toml" --release --out-dir "$tmp/hook-rel" --target-dir "$tmp/target" --mires-root "$root"

	HOOK_CRATE="$hook_crate" HOOK_DEV="$tmp/hook-dev/hook_runtime.mjs" HOOK_REL="$tmp/hook-rel/hook_runtime.mjs" REACT_NM="$react_nm" TMP_DIR="$tmp" \
		node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const reactNm = process.env.REACT_NM;
const require = createRequire(path.join(reactNm, "esbuild", "package.json"));
const { build } = require("esbuild");
const { GlobalRegistrator } = await import(
  pathToFileURL(path.join(reactNm, "@happy-dom/global-registrator/lib/index.js")).href
);
GlobalRegistrator.register();

for (const [label, mjsPath] of [["dev", process.env.HOOK_DEV], ["release", process.env.HOOK_REL]]) {
  const entry = path.join(process.env.TMP_DIR, `hook-entry-${label}.mjs`);
  const outfile = path.join(process.env.TMP_DIR, `hook-bundle-${label}.mjs`);
  fs.writeFileSync(
    entry,
    [
      `export * from ${JSON.stringify(mjsPath)};`,
      'export { createElement } from "react";',
      'export { createRoot } from "react-dom/client";',
      'export { flushSync } from "react-dom";',
      'export { QueryClientProvider, useQuery } from "mini-query";',
      "",
    ].join("\n"),
  );
  await build({
    entryPoints: [entry],
    outfile,
    bundle: true,
    format: "esm",
    platform: "browser",
    nodePaths: [path.join(process.env.HOOK_CRATE, "node_modules"), reactNm],
    logLevel: "warning",
  });

  const mod = await import(pathToFileURL(outfile).href);
  const { createElement, createRoot, flushSync, QueryClientProvider, useQuery, QueryCard } = mod;

  // JS control component using the exact same third-party hook & provider.
  function JsQueryCard({ userId, limit }) {
    const res = useQuery({ queryKey: `user:${userId}:${limit}` });
    return createElement("div", { "data-testid": "query-card" }, res.isLoading ? "Loading..." : res.data);
  }

  let resolveFetch;
  const makeClient = () => ({
    fetch(key) {
      return new Promise((resolve) => {
        resolveFetch = () => resolve(`Resolved(${key})`);
      });
    },
  });

  const runComponent = async (Comp) => {
    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);
    const client = makeClient();
    flushSync(() => {
      root.render(createElement(QueryClientProvider, { client }, createElement(Comp, { userId: "ada", limit: 5 })));
    });
    const initial = container.textContent;
    resolveFetch();
    await new Promise((r) => setTimeout(r, 20));
    const settled = container.textContent;
    flushSync(() => root.unmount());
    container.remove();
    return { initial, settled };
  };

  const jsOut = await runComponent(JsQueryCard);
  const rsOut = await runComponent(QueryCard);
  assert.deepEqual(rsOut, jsOut, `${label}: Rust QueryCard must match JS control`);
  assert.equal(rsOut.initial, "Loading...", `${label}: initial loading state`);
  assert.equal(rsOut.settled, "Resolved(user:ada:5)", `${label}: settled query data`);

  // Verify #[component(export)] validates props in BOTH dev and release!
  assert.throws(() => QueryCard(null), TypeError, `${label}: null props must throw TypeError`);
  let badPropErr = null;
  const errContainer = document.createElement("div");
  document.body.appendChild(errContainer);
  const errRoot = createRoot(errContainer, {
    onUncaughtError(err) {
      badPropErr = err;
    },
  });
  try {
    flushSync(() => {
      errRoot.render(
        createElement(
          QueryClientProvider,
          { client: makeClient() },
          createElement(QueryCard, { userId: "ada", limit: "not-a-u32" })
        )
      );
    });
  } catch (err) {
    badPropErr = badPropErr ?? err;
  }
  errContainer.remove();
  assert.ok(
    badPropErr instanceof TypeError,
    `${label}: wrong u32 prop type must throw TypeError, got: ${badPropErr}`
  );
}
console.log("THIRD_PARTY_HOOK_RUNTIME_AND_PROP_VALIDATION_OK");
EOF
fi

if [ -n "$live_npm_dir" ]; then
	echo "==> Running optional --live-npm checks in $live_npm_dir"
	live_dir="$tmp/live-check"
	mkdir -p "$live_dir/src"
	extra_live_mods=""
	(
		cd "$live_npm_dir"
		"$cargo_mires" bindgen lucide-react --react --include Check,ArrowRight,Search -o "$live_dir/src/lucide.rs"
		"$cargo_mires" bindgen @radix-ui/react-dialog --react -o "$live_dir/src/radix_dialog.rs"
		"$cargo_mires" bindgen @radix-ui/react-tabs --react -o "$live_dir/src/radix_tabs.rs"
		"$cargo_mires" bindgen @mui/material --react --include Button,Chip,Dialog -o "$live_dir/src/mui.rs"
		"$cargo_mires" bindgen @tanstack/react-table --react -o "$live_dir/src/tanstack.rs"
		if [ -d "$live_npm_dir/node_modules/react-hook-form" ]; then
			"$cargo_mires" bindgen react-hook-form --react -o "$live_dir/src/react_hook_form.rs"
		fi
		if [ -d "$live_npm_dir/node_modules/react-router" ]; then
			"$cargo_mires" bindgen react-router --react -o "$live_dir/src/react_router.rs"
		fi
		if [ -d "$live_npm_dir/node_modules/@headlessui/react" ]; then
			"$cargo_mires" bindgen @headlessui/react --react -o "$live_dir/src/headlessui_react.rs"
		fi
		if [ -d "$live_npm_dir/node_modules/motion" ]; then
			"$cargo_mires" bindgen motion/react --react -o "$live_dir/src/motion_react.rs"
		fi
	)
	cat >"$live_dir/Cargo.toml" <<EOF
[workspace]

[package]
name = "live-npm-smoke"
version = "0.1.0"
edition = "2021"

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react" }
mires-web = { path = "$root/ecosystem/mires-web" }
EOF
	cp "$root/Cargo.lock" "$live_dir/Cargo.lock"
	cat >"$live_dir/src/lib.rs" <<'EOF'
pub mod lucide;
pub mod mui;
pub mod radix_dialog;
pub mod radix_tabs;
pub mod tanstack;
EOF
	for opt_mod in react_hook_form react_router headlessui_react motion_react; do
		if [ -f "$live_dir/src/${opt_mod}.rs" ]; then
			printf 'pub mod %s;\n' "$opt_mod" >>"$live_dir/src/lib.rs"
			extra_live_mods="$extra_live_mods $opt_mod"
		fi
	done
	if [ -f "$live_dir/src/react_router.rs" ] && [ -f "$live_dir/src/headlessui_react.rs" ] && [ -f "$live_dir/src/motion_react.rs" ]; then
		cat >>"$live_dir/src/lib.rs" <<'EOF'

pub fn live_extended_rsx_smoke() -> mires_react::Element {
    use mires_react::{rsx, Callback};
    use crate::headlessui_react::{Dialog, DialogPanel, DialogTitle, Switch};
    use crate::motion_react::{AnimatePresence, MotionConfig};
    use crate::react_router::{BrowserRouter, Link, Outlet, Routes};

    let on_close = Callback::new(|_: bool| {});
    let on_toggle = Callback::new(|_: bool| {});
    rsx! {
        <MotionConfig reduced_motion="user">
            <BrowserRouter basename="/app">
                <Routes>
                    <Link to="/settings">"Settings"</Link>
                    <Outlet />
                </Routes>
                <Switch checked={true} on_change={on_toggle} />
                <AnimatePresence mode="wait">
                    <Dialog open={true} on_close={on_close}>
                        <DialogPanel>
                            <DialogTitle>"Hello Headless UI"</DialogTitle>
                        </DialogPanel>
                    </Dialog>
                </AnimatePresence>
            </BrowserRouter>
        </MotionConfig>
    }
}
EOF
	fi
	cargo +stable check --manifest-path "$live_dir/Cargo.toml" --target-dir "$tmp/target"
	echo "LIVE_NPM_CHECK_OK (base +${extra_live_mods:- none})"
fi

echo "=== REACT ECOSYSTEM BINDGEN SMOKE SUITE PASSED ==="
