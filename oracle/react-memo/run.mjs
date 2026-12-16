#!/usr/bin/env node
// React memoization matrix: the same component shapes compiled three ways (plain TSX, TSX through
// React Compiler, Rust through Mires), mounted on real React, and scored by how much work each
// toolchain redoes without need.
//
//   wasted rebuild  = a `data-m` subtree whose element was re-created although its DOM output
//                     is byte-identical before and after the action
//   wasted compute  = executions of a probed derived computation beyond what the action requires
//
// Both are exact counts, so the matrix is deterministic. DOM output of every lane must equal the
// plain-TSX lane after every action; a mismatch means a lane reused something it must not.
//
//   node oracle/react-memo/run.mjs [--only id,id] [--time] [--check] [--update-baseline]
//                                  [--skip-build]

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { scenarios as allScenarios } from "./scenarios.mjs";

const suiteDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(suiteDir, "..", "..");
const outDir = path.join(repoRoot, "build", "oracle", "react-memo");
const baselinePath = path.join(suiteDir, "baseline.json");
const LANES = ["tsx", "rc", "mires"];
const SOURCES = ["lists", "items", "derived", "composition"];

const args = process.argv.slice(2);
const flag = (name) => args.includes(name);
const option = (name) => {
  const at = args.indexOf(name);
  return at === -1 ? undefined : args[at + 1];
};
const only = option("--only")?.split(",");
const scenarios = only ? allScenarios.filter((s) => only.includes(s.id)) : allScenarios;
if (scenarios.length === 0) {
  throw new Error(`--only matched no scenario; known ids: ${allScenarios.map((s) => s.id).join(", ")}`);
}

function run(command, commandArgs, options) {
  const result = spawnSync(command, commandArgs, { encoding: "utf8", ...options });
  if (result.error) {
    throw result.error;
  }
  if (result.status !== 0) {
    throw new Error(`${command} ${commandArgs.join(" ")} failed (${result.status})\n${result.stdout}\n${result.stderr}`);
  }
}

if (!fs.existsSync(path.join(suiteDir, "node_modules"))) {
  run(process.platform === "win32" ? "npm.cmd" : "npm", ["ci", "--no-audit", "--no-fund"], { cwd: suiteDir });
}

async function buildLanes() {
  const { transformSync } = await import("@babel/core");
  const { build } = await import("esbuild");

  const cargoMires = path.join(repoRoot, "target", "release", process.platform === "win32" ? "cargo-mires.exe" : "cargo-mires");
  if (!fs.existsSync(cargoMires)) {
    throw new Error(`missing ${cargoMires}; build the toolchain first (bash scripts/build.sh --locked)`);
  }
  const env = { ...process.env };
  delete env.CARGO_INCREMENTAL;
  run(
    cargoMires,
    [
      "build", "--release",
      "--manifest-path", path.join(suiteDir, "Cargo.toml"),
      "--mires-root", repoRoot,
      "--out-dir", path.join(outDir, "mires"),
    ],
    { env },
  );

  // React Compiler lane. Every component and hook must compile; a bailout is reported, not hidden.
  const rcDir = path.join(outDir, "rc");
  fs.mkdirSync(rcDir, { recursive: true });
  const compiler = { compiled: [], bailed: [] };
  for (const name of ["common", ...SOURCES]) {
    const file = path.join(suiteDir, "tsx", `${name}.tsx`);
    const { code } = transformSync(fs.readFileSync(file, "utf8"), {
      cwd: suiteDir,
      filename: file,
      babelrc: false,
      configFile: false,
      presets: ["@babel/preset-typescript"],
      plugins: [
        [
          "babel-plugin-react-compiler",
          {
            logger: {
              logEvent(_filename, event) {
                if (event.kind === "CompileSuccess") {
                  compiler.compiled.push(event.fnName);
                } else {
                  compiler.bailed.push(`${name}: ${event.kind} ${event.fnName ?? ""} ${event.detail?.reason ?? ""}`.trim());
                }
              },
            },
          },
        ],
        "@babel/plugin-syntax-jsx",
      ],
    });
    fs.writeFileSync(path.join(rcDir, `${name}.jsx`), code);
  }

  const lanePaths = {
    tsx: SOURCES.map((name) => path.join(suiteDir, "tsx", `${name}.tsx`)),
    rc: SOURCES.map((name) => path.join(rcDir, `${name}.jsx`)),
    mires: [path.join(outDir, "mires", "react_memo.mjs")],
  };
  const entryDir = path.join(outDir, "entries");
  fs.mkdirSync(entryDir, { recursive: true });
  for (const lane of LANES) {
    const entry = path.join(entryDir, `${lane}.js`);
    const reexports = lanePaths[lane].map((file) => `export * from ${JSON.stringify(file)};`);
    fs.writeFileSync(
      entry,
      [
        ...reexports,
        'export { createElement } from "react";',
        'export { createRoot } from "react-dom/client";',
        'export { flushSync } from "react-dom";',
        "",
      ].join("\n"),
    );
    await build({
      entryPoints: [entry],
      outfile: path.join(outDir, "bundles", `${lane}.mjs`),
      bundle: true,
      format: "esm",
      platform: "browser",
      jsx: "automatic",
      define: { "process.env.NODE_ENV": '"production"' },
      alias: { "react-memo-host": path.join(suiteDir, "host", "badge.jsx") },
      nodePaths: [path.join(suiteDir, "node_modules")],
      logLevel: "warning",
    });
  }
  fs.writeFileSync(path.join(outDir, "compiler.json"), JSON.stringify(compiler, null, 2));
  return compiler;
}

const compiler = flag("--skip-build")
  ? JSON.parse(fs.readFileSync(path.join(outDir, "compiler.json"), "utf8"))
  : await buildLanes();

const { GlobalRegistrator } = await import("@happy-dom/global-registrator");
GlobalRegistrator.register();

const probes = new Map();
globalThis.__memoProbe = (name) => probes.set(name, (probes.get(name) ?? 0) + 1);

const internalKey = (node, prefix) => Object.keys(node).find((key) => key.startsWith(prefix));

function countFibers(container) {
  const hostRoot = container[internalKey(container, "__reactContainer$")].stateNode.current;
  const COMPONENT_TAGS = new Set([0, 1, 11, 14, 15]);
  let components = 0;
  let total = 0;
  const stack = [hostRoot.child];
  while (stack.length > 0) {
    const fiber = stack.pop();
    if (!fiber) {
      continue;
    }
    total += 1;
    if (COMPONENT_TAGS.has(fiber.tag)) {
      components += 1;
    }
    stack.push(fiber.sibling, fiber.child);
  }
  return { components, total };
}

function mount(lane, scenario) {
  const { createElement, createRoot, flushSync } = lane;
  const component = lane[scenario.component];
  if (typeof component !== "function") {
    throw new Error(`${scenario.component} is not exported by this lane`);
  }
  const container = document.createElement("div");
  document.body.appendChild(container);
  const root = createRoot(container);
  const buttons = new Map();
  const driver = {
    props: scenario.props ?? {},
    click(act) {
      let button = buttons.get(act);
      if (!button?.isConnected) {
        button = container.querySelector(`[data-act="${act}"]`);
        if (!button) {
          throw new Error(`${scenario.id}: no element with data-act="${act}"`);
        }
        buttons.set(act, button);
      }
      flushSync(() => button.click());
    },
    render(props) {
      driver.props = props;
      flushSync(() => root.render(createElement(component, props)));
    },
  };
  driver.render(driver.props);
  const unmount = () => {
    flushSync(() => root.unmount());
    container.remove();
  };
  return { container, driver, unmount };
}

function countScenario(lane, scenario) {
  const { container, driver, unmount } = mount(lane, scenario);
  const propsKey = internalKey(container.firstElementChild, "__reactProps$");
  const result = { fibers: countFibers(container), html: [container.innerHTML], steps: [] };
  for (const step of scenario.steps) {
    const before = new Map();
    for (const element of container.querySelectorAll("[data-m]")) {
      before.set(element, { props: element[propsKey], html: element.outerHTML });
    }
    probes.clear();
    step.act(driver, 0);
    let changed = 0;
    let rebuilt = 0;
    let wasted = 0;
    for (const [element, was] of before) {
      if (!element.isConnected) {
        continue;
      }
      const isChanged = element.outerHTML !== was.html;
      const isRebuilt = element[propsKey] !== was.props;
      changed += Number(isChanged);
      rebuilt += Number(isRebuilt);
      wasted += Number(isRebuilt && !isChanged);
    }
    let wastedCompute = 0;
    const computed = {};
    for (const name of new Set([...probes.keys(), ...Object.keys(step.compute ?? {})])) {
      const ran = probes.get(name) ?? 0;
      computed[name] = ran;
      wastedCompute += Math.max(0, ran - (step.compute?.[name] ?? 0));
    }
    result.steps.push({ changed, rebuilt, wasted, wastedCompute, computed });
    result.html.push(container.innerHTML);
  }
  unmount();
  return result;
}

function timeScenario(lane, scenario) {
  const WARM = 15;
  const TIMED = 60;
  const { driver, unmount } = mount(lane, scenario);
  const medians = scenario.steps.map((step) => {
    const samples = [];
    for (let i = 1; i <= WARM + TIMED; i++) {
      const start = performance.now();
      step.act(driver, i);
      const elapsed = performance.now() - start;
      if (i > WARM) {
        samples.push(elapsed);
      }
    }
    samples.sort((a, b) => a - b);
    return samples[samples.length >> 1];
  });
  unmount();
  return medians;
}

const lanes = {};
for (const name of LANES) {
  lanes[name] = await import(pathToFileURL(path.join(outDir, "bundles", `${name}.mjs`)).href);
}

const report = [];
let parityFailures = 0;
for (const scenario of scenarios) {
  const counted = Object.fromEntries(LANES.map((name) => [name, countScenario(lanes[name], scenario)]));
  const timed = flag("--time")
    ? Object.fromEntries(LANES.map((name) => [name, timeScenario(lanes[name], scenario)]))
    : null;
  const steps = scenario.steps.map((step, index) => {
    const cell = (name) => counted[name].steps[index];
    const parity = Object.fromEntries(
      LANES.map((name) => [name, counted[name].html[index + 1] === counted.tsx.html[index + 1]]),
    );
    parityFailures += LANES.filter((name) => !parity[name]).length;
    const waste = (name) => cell(name).wasted + cell(name).wastedCompute;
    let verdict = "ideal";
    if (waste("mires") > waste("rc")) {
      verdict = "mires behind";
    } else if (waste("mires") < waste("rc")) {
      verdict = "mires ahead";
    } else if (waste("mires") > 0) {
      verdict = "both waste";
    }
    return {
      name: step.name,
      changed: cell("tsx").changed,
      lanes: Object.fromEntries(LANES.map((name) => [name, { ...cell(name), parity: parity[name] }])),
      micros: timed && Object.fromEntries(LANES.map((name) => [name, Math.round(timed[name][index] * 1000)])),
      verdict,
    };
  });
  const mountParity = LANES.filter((name) => counted[name].html[0] !== counted.tsx.html[0]);
  parityFailures += mountParity.length;
  report.push({
    id: scenario.id,
    shape: scenario.shape,
    mountParity,
    fibers: Object.fromEntries(LANES.map((name) => [name, counted[name].fibers])),
    steps,
  });
}

const pad = (value, width) => String(value).padEnd(width);
const wasteCell = (lane) => {
  const compute = Object.entries(lane.computed).map(([name, ran]) => `${name}×${ran}`).join(" ");
  const text = `${lane.wasted}${compute ? ` | ${compute}` : ""}`;
  return lane.parity ? text : `${text} DOM≠`;
};

const lines = [];
for (const scenario of report) {
  const fibers = LANES.map((name) => `${name} ${scenario.fibers[name].components}/${scenario.fibers[name].total}`).join(", ");
  const cells = scenario.steps.map((step) => LANES.map((name) => wasteCell(step.lanes[name])));
  const widths = LANES.map((name, lane) => Math.max(name.length, ...cells.map((row) => row[lane].length)) + 3);
  lines.push(`\n${scenario.id} — ${scenario.shape}`);
  lines.push(`  fibers (components/total): ${fibers}${scenario.mountParity.length ? `  MOUNT DOM≠ ${scenario.mountParity}` : ""}`);
  lines.push(`  ${pad("action", 32)}${pad("changed", 9)}${LANES.map((name, lane) => pad(name, widths[lane])).join("")}verdict`);
  scenario.steps.forEach((step, index) => {
    const time = step.micros ? `  [µs ${LANES.map((name) => step.micros[name]).join(" / ")}]` : "";
    lines.push(
      `  ${pad(step.name, 32)}${pad(step.changed, 9)}${cells[index].map((cell, lane) => pad(cell, widths[lane])).join("")}${step.verdict}${time}`,
    );
  });
}

const verdicts = {};
for (const scenario of report) {
  for (const step of scenario.steps) {
    verdicts[step.verdict] = (verdicts[step.verdict] ?? 0) + 1;
  }
}
lines.push("");
lines.push(`React Compiler: ${compiler.compiled.length} functions compiled, ${compiler.bailed.length} bailed`);
for (const bailed of compiler.bailed) {
  lines.push(`  ${bailed}`);
}
lines.push(`actions: ${Object.entries(verdicts).map(([name, count]) => `${count} ${name}`).join(", ")}`);
lines.push(`DOM parity failures: ${parityFailures}`);
lines.push("columns tsx/rc/mires: wasted rebuilds | probed computations that ran");
console.log(lines.join("\n"));

fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(path.join(outDir, "receipt.json"), JSON.stringify({ compiler, report }, null, 2));

const snapshot = Object.fromEntries(
  report.map((scenario) => [
    scenario.id,
    Object.fromEntries(
      scenario.steps.map((step) => [
        step.name,
        Object.fromEntries(
          ["rc", "mires"].map((name) => [
            name,
            `rebuilds ${step.lanes[name].wasted}, compute ${step.lanes[name].wastedCompute}${step.lanes[name].parity ? "" : ", DOM mismatch"}`,
          ]),
        ),
      ]),
    ),
  ]),
);

let exitCode = parityFailures > 0 ? 1 : 0;
if (flag("--update-baseline")) {
  if (only) {
    throw new Error("--update-baseline needs the full matrix; drop --only");
  }
  fs.writeFileSync(baselinePath, `${JSON.stringify(snapshot, null, 2)}\n`);
  console.log(`baseline written to ${path.relative(repoRoot, baselinePath)}`);
} else if (flag("--check")) {
  const baseline = JSON.parse(fs.readFileSync(baselinePath, "utf8"));
  const drift = [];
  for (const [id, steps] of Object.entries(snapshot)) {
    for (const [stepName, cells] of Object.entries(steps)) {
      for (const [name, now] of Object.entries(cells)) {
        const was = baseline[id]?.[stepName]?.[name];
        if (was !== now) {
          drift.push(`${id} / ${stepName} / ${name}: baseline "${was}", now "${now}"`);
        }
      }
    }
  }
  if (drift.length > 0) {
    console.log(`\nbaseline drift (${drift.length}):\n  ${drift.join("\n  ")}`);
    exitCode = 1;
  } else {
    console.log("\nbaseline: no drift");
  }
}
process.exit(exitCode);
