#!/usr/bin/env node
// React memo vs `no_memo` differential harness.
//
// Builds `oracle/react-memo-diff` twice per profile:
//   1. Memoized (default features: `#[component]` / `#[component(export)]`)
//   2. Unmemoized (`--features no-memo`: `#[component(no_memo)]` / `#[component(export, no_memo)]`)
//
// Verifies that the memoized bundle actually contains synthetic memo caches while the `no_memo`
// bundle does not, then drives the exact same event sequence against both builds in real React:
//   - Reorders (reverse, rotate, swap, splice, filter, active highlight)
//   - Interior-mutable `Ref` / `Rc<RefCell<...>>` / `Cell`
//   - `-0.0 <-> +0.0` and `NaN` transitions
//   - Mid-render panic caught by an ErrorBoundary + recovery retry
//   - `use_sync_external_store` external notifications + channel switching
//
// Asserts byte-for-byte identical DOM snapshots (`container.innerHTML`) after EVERY step!
//
// Usage:
//   node oracle/run-react-memo-diff.mjs [--profiles release-speed,release-fast,release-size]

import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "..");
const crateDir = path.join(here, "react-memo-diff");
const reactMemoNodeModules = path.join(here, "react-memo", "node_modules");
const outRoot = path.join(repoRoot, "build", "oracle", "react-memo-diff");
const cargoMires = path.join(
  repoRoot,
  "target",
  "release",
  process.platform === "win32" ? "cargo-mires.exe" : "cargo-mires"
);

let profiles = ["release-speed", "release-fast", "release-size"];
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i += 1) {
  const a = argv[i];
  if (a === "--profiles" && i + 1 < argv.length) {
    profiles = argv[++i]
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  } else if (a === "-h" || a === "--help") {
    console.log("Usage: node oracle/run-react-memo-diff.mjs [--profiles release-speed,release-fast,release-size]");
    process.exit(0);
  } else {
    console.error(`run-react-memo-diff.mjs: unknown arg: ${a}`);
    process.exit(2);
  }
}

if (!existsSync(cargoMires)) {
  throw new Error(`missing ${cargoMires}; build the toolchain first (bash scripts/build.sh --locked)`);
}
if (!existsSync(reactMemoNodeModules)) {
  throw new Error(
    `missing ${reactMemoNodeModules}; run \`npm --prefix oracle/react-memo ci --ignore-scripts\` first`
  );
}

// Keep lockfile synced so cargo-mires builds cleanly offline.
if (!existsSync(path.join(crateDir, "Cargo.lock"))) {
  copyFileSync(path.join(here, "react-memo", "Cargo.lock"), path.join(crateDir, "Cargo.lock"));
}

function runCmd(cmd, args, opts = {}) {
  const res = spawnSync(cmd, args, { encoding: "utf8", ...opts });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    throw new Error(`${cmd} ${args.join(" ")} failed (${res.status}):\n${res.stdout}\n${res.stderr}`);
  }
  return res;
}

const { build: esbuild } = await import(pathToFileURL(path.join(reactMemoNodeModules, "esbuild", "lib", "main.js")).href);
const { GlobalRegistrator } = await import(
  pathToFileURL(path.join(reactMemoNodeModules, "@happy-dom", "global-registrator", "lib", "index.js")).href
);
GlobalRegistrator.register();

async function buildVariant(profile, variant) {
  const distDir = path.join(outRoot, profile, variant, "dist");
  const targetDir = path.join(outRoot, "target", variant);
  mkdirSync(distDir, { recursive: true });
  const env = { ...process.env, MIRES_DAEMON_DISABLE: "1" };
  delete env.CARGO_INCREMENTAL;

  const args = [
    "build",
    "--manifest-path",
    path.join(crateDir, "Cargo.toml"),
    "--profile",
    profile,
    "--panic",
    "unwind",
    "--panic-fmt",
    "full",
    "--mires-root",
    repoRoot,
    "--target-dir",
    targetDir,
    "--out-dir",
    distDir,
    "--no-dts",
    "--no-source-map",
  ];
  if (variant === "no_memo") {
    args.push("--features", "no-memo");
  }
  runCmd(cargoMires, args, { env });

  const rawMjs = path.join(distDir, "react_memo_diff.mjs");
  const rawCode = readFileSync(rawMjs, "utf8");

  const entryPath = path.join(outRoot, profile, variant, "entry.js");
  const bundlePath = path.join(outRoot, profile, variant, "bundle.mjs");
  writeFileSync(
    entryPath,
    `export * from ${JSON.stringify(rawMjs)};
export { Component, createElement } from "react";
export { createRoot } from "react-dom/client";
export { flushSync } from "react-dom";
`
  );
  await esbuild({
    entryPoints: [entryPath],
    outfile: bundlePath,
    bundle: true,
    format: "esm",
    platform: "browser",
    define: { "process.env.NODE_ENV": '"production"' },
    nodePaths: [reactMemoNodeModules],
    logLevel: "warning",
  });
  return { bundlePath, rawCode };
}

function makeErrorBoundaryClass(Component, createElement) {
  return class TestErrorBoundary extends Component {
    constructor(props) {
      super(props);
      this.state = { error: null };
    }
    static getDerivedStateFromError(error) {
      return { error: String(error?.message ?? error) };
    }
    componentDidUpdate(prevProps) {
      if (prevProps.resetKey !== this.props.resetKey && this.state.error !== null) {
        this.setState({ error: null });
      }
    }
    render() {
      if (this.state.error !== null) {
        return createElement("div", { "data-error-boundary": "caught" }, "caught-panic");
      }
      return this.props.children;
    }
  };
}

function runSequence(lane, scenarioName, fn) {
  const { Component, createElement, createRoot, flushSync } = lane;
  const container = document.createElement("div");
  document.body.appendChild(container);
  const root = createRoot(container);
  const snapshots = [];

  const click = (act) => {
    const btn = container.querySelector(`[data-act="${act}"]`);
    if (!btn) {
      throw new Error(`${scenarioName}: missing [data-act="${act}"] in DOM: ${container.innerHTML}`);
    }
    flushSync(() => btn.click());
  };

  const render = (el) => {
    flushSync(() => root.render(el));
  };

  const snap = (label) => {
    snapshots.push({ label, html: container.innerHTML });
  };

  try {
    fn({
      lane,
      Component,
      createElement,
      flushSync,
      render,
      click,
      snap,
      ErrorBoundary: makeErrorBoundaryClass(Component, createElement),
    });
  } finally {
    flushSync(() => root.unmount());
    container.remove();
  }
  return snapshots;
}

const SCENARIOS = [
  {
    name: "reorders",
    run({ lane, createElement, render, click, snap }) {
      render(createElement(lane.ReorderLab));
      snap("mount");
      for (const act of ["reverse", "rotate", "swap", "filter", "tick", "filter", "splice", "active", "reverse", "swap", "tick"]) {
        click(act);
        snap(act);
      }
    },
  },
  {
    name: "interior_mutable_ref_rc_refcell",
    run({ lane, createElement, render, click, snap }) {
      render(createElement(lane.InteriorMutLab));
      snap("mount");
      for (const act of ["mut-all", "mut-all", "rev-only", "pop-note", "mut-all", "rev-only"]) {
        click(act);
        snap(act);
      }
    },
  },
  {
    name: "signed_zero_neg0_pos0_nan",
    run({ lane, createElement, render, click, snap }) {
      render(createElement(lane.SignedZeroLab));
      snap("mount(+0)");
      for (const act of ["neg-zero", "pos-zero", "neg-zero", "nan", "nan", "neg-zero", "one", "pos-zero", "neg-zero"]) {
        click(act);
        snap(act);
      }
    },
  },
  {
    name: "mid_render_panic_and_retry",
    run({ lane, createElement, render, click, snap, ErrorBoundary }) {
      const wrap = (resetKey, props) =>
        createElement(
          ErrorBoundary,
          { resetKey },
          createElement(lane.PanicRetryLab, props)
        );
      render(wrap(0, { shouldPanic: false, value: 4, tag: "ok" }));
      snap("mount-ok");
      click("inc");
      snap("inc-1");
      // Trigger mid-render panic (silence React's expected console.error noise briefly).
      const origErr = console.error;
      console.error = () => {};
      try {
        render(wrap(1, { shouldPanic: true, value: 5, tag: "boom" }));
      } finally {
        console.error = origErr;
      }
      snap("caught-panic");
      // Recover with the EXACT SAME value & tag that panicked (only shouldPanic flips true -> false!).
      render(wrap(2, { shouldPanic: false, value: 5, tag: "boom" }));
      snap("recovered-same-props");
      click("inc");
      snap("recovered-inc");
      // Recover with new props as well.
      render(wrap(2, { shouldPanic: false, value: 6, tag: "recovered" }));
      snap("recovered-new-props");
      // Second panic + retry cycle.
      console.error = () => {};
      try {
        render(wrap(3, { shouldPanic: true, value: 7, tag: "boom2" }));
      } finally {
        console.error = origErr;
      }
      snap("caught-panic-2");
      render(wrap(4, { shouldPanic: false, value: 7, tag: "boom2" }));
      snap("recovered-2");
    },
  },
  {
    name: "use_sync_external_store",
    run({ lane, createElement, flushSync, render, click, snap }) {
      lane.reset_ext_store();
      render(createElement(lane.ExtStoreLab));
      snap("mount");
      flushSync(() => lane.push_ext_store(0, 5));
      snap("push-ch0-5");
      // Push on inactive channel 1 (version increments, snapshot updates).
      flushSync(() => lane.push_ext_store(1, 20));
      snap("push-ch1-20");
      click("note");
      snap("local-note");
      click("switch");
      snap("switch-to-ch1");
      flushSync(() => lane.push_ext_store(1, -7));
      snap("push-ch1--7");
      click("switch");
      snap("switch-to-ch0");
      flushSync(() => lane.push_ext_store(0, 13));
      snap("push-ch0-13");
    },
  },
];

let totalFailures = 0;
let totalSteps = 0;

for (const profile of profiles) {
  console.log(`\n==> React memo vs no_memo differential [${profile}]`);
  const [memoBuilt, noMemoBuilt] = await Promise.all([
    buildVariant(profile, "memo"),
    buildVariant(profile, "no_memo"),
  ]);

  // Sanity-check that memoized build imports React's compiler-runtime memo cache while no_memo does not.
  const hasMemoCache = (code) =>
    code.includes("react/compiler-runtime") || code.includes("react.memo_cache_sentinel");
  const memoHas = hasMemoCache(memoBuilt.rawCode);
  const noMemoHas = hasMemoCache(noMemoBuilt.rawCode);
  if (!memoHas) {
    console.error(`  FAIL [${profile}]: memo build did not emit memo cache hooks!`);
    totalFailures += 1;
  }
  if (noMemoHas) {
    console.error(`  FAIL [${profile}]: no_memo build unexpectedly emitted memo cache hooks!`);
    totalFailures += 1;
  }

  const memoLane = await import(`${pathToFileURL(memoBuilt.bundlePath).href}?p=${profile}&v=memo`);
  const noMemoLane = await import(`${pathToFileURL(noMemoBuilt.bundlePath).href}?p=${profile}&v=nomemo`);

  for (const sc of SCENARIOS) {
    const memoSnaps = runSequence(memoLane, `${sc.name}[memo]`, sc.run);
    const noMemoSnaps = runSequence(noMemoLane, `${sc.name}[no_memo]`, sc.run);
    let scFail = 0;
    for (let i = 0; i < Math.max(memoSnaps.length, noMemoSnaps.length); i += 1) {
      totalSteps += 1;
      const a = memoSnaps[i];
      const b = noMemoSnaps[i];
      if (!a || !b || a.html !== b.html) {
        scFail += 1;
        totalFailures += 1;
        console.error(`  FAIL [${profile}/${sc.name} step ${i} (${a?.label ?? b?.label})]:`);
        console.error(`    memo:    ${a?.html}`);
        console.error(`    no_memo: ${b?.html}`);
      }
    }
    if (scFail === 0) {
      console.log(`  PASS [${profile}/${sc.name}]: ${memoSnaps.length} steps byte-identical`);
    }
  }
}

console.log(`\nReact memo vs no_memo: ${totalSteps - totalFailures}/${totalSteps} step snapshots matched`);
if (totalFailures > 0) process.exit(1);
