#!/usr/bin/env node
// Headless Chromium browser verification runner for `oracle/framework-browser-e2e`.
// Invoked by `scripts/framework-browser-e2e.sh` for each of the 4 real-framework scenarios:
//   - sibling-vite-pnpm --dist <dir>
//   - npm-tsx-consumer  --dist <dir>
//   - nextjs-rsc        --dir <dir>
//   - vite-hmr-loader   --dir <dir> --lib-rs <path>

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import path from "node:path";
import { chromium } from "playwright";

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".map": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8",
  ".woff2": "font/woff2",
};

function parseArgs(argv) {
  const [scenario, ...rest] = argv;
  if (!scenario) {
    throw new Error("usage: verify-browser.mjs <scenario> [--dist <dir>] [--dir <dir>] [--lib-rs <file>]");
  }
  const opts = {};
  for (let i = 0; i < rest.length; i += 1) {
    const flag = rest[i];
    if (flag === "--dist" || flag === "--dir" || flag === "--lib-rs") {
      const value = rest[i + 1];
      if (!value) {
        throw new Error(`missing value after ${flag}`);
      }
      opts[flag.slice(2)] = value;
      i += 1;
    } else {
      throw new Error(`unknown option: ${flag}`);
    }
  }
  return { scenario, opts };
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close();
        reject(new Error("failed to allocate ephemeral TCP port"));
        return;
      }
      const { port } = addr;
      srv.close((err) => (err ? reject(err) : resolve(port)));
    });
  });
}

function startStaticServer(distDir) {
  const rootDir = path.resolve(distDir);
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const rawUrl = (req.url ?? "/").split("?")[0];
      let rel = decodeURIComponent(rawUrl).replace(/^\/+/, "");
      if (rel === "") {
        rel = "index.html";
      }
      let target = path.resolve(rootDir, rel);
      if (!target.startsWith(rootDir + path.sep) && target !== rootDir) {
        res.writeHead(403);
        res.end("Forbidden");
        return;
      }
      if (!fs.existsSync(target) || fs.statSync(target).isDirectory()) {
        target = path.join(rootDir, "index.html");
      }
      if (!fs.existsSync(target)) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(target).toLowerCase();
      res.writeHead(200, { "Content-Type": MIME_TYPES[ext] ?? "application/octet-stream" });
      fs.createReadStream(target).pipe(res);
    });
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      if (!addr || typeof addr === "string") {
        server.close();
        reject(new Error("failed to bind static server"));
        return;
      }
      resolve({
        url: `http://127.0.0.1:${addr.port}/`,
        close: () => new Promise((done) => server.close(() => done())),
      });
    });
  });
}

function attachPageErrorCollectors(page) {
  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];

  page.on("console", (msg) => {
    if (msg.type() === "error") {
      consoleErrors.push(msg.text());
    }
  });
  page.on("pageerror", (err) => {
    pageErrors.push(err instanceof Error ? err.stack || err.message : String(err));
  });
  page.on("requestfailed", (req) => {
    const failure = req.failure()?.errorText ?? "unknown";
    if (!failure.includes("ERR_ABORTED")) {
      failedRequests.push(`${req.method()} ${req.url()} (${failure})`);
    }
  });

  return {
    assertClean(label) {
      assert.deepEqual(consoleErrors, [], `${label}: unexpected console.error(s)`);
      assert.deepEqual(pageErrors, [], `${label}: unexpected uncaught pageerror(s)`);
      assert.deepEqual(failedRequests, [], `${label}: unexpected failed network request(s)`);
    },
  };
}

async function waitForHttpReady(url, child, getLogs, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  let lastError = null;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) {
      throw new Error(
        `server exited prematurely with code ${child.exitCode} while waiting for ${url}\n${getLogs()}`
      );
    }
    try {
      const res = await fetch(url);
      if (res.ok) {
        return res;
      }
      lastError = `HTTP ${res.status}`;
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error(`timed out after ${timeoutMs}ms waiting for ${url} (last error: ${lastError})\n${getLogs()}`);
}

async function stopChild(child) {
  if (!child || child.exitCode !== null) {
    return;
  }
  const exited = new Promise((resolve) => {
    child.once("exit", () => resolve());
  });
  try {
    child.kill("SIGTERM");
  } catch {
    return;
  }
  const timer = setTimeout(() => {
    if (child.exitCode === null) {
      try {
        child.kill("SIGKILL");
      } catch {
        // ignore
      }
    }
  }, 5000);
  await exited;
  clearTimeout(timer);
}

function spawnLogged(cmd, args, options) {
  let logs = "";
  const child = spawn(cmd, args, {
    ...options,
    stdio: ["ignore", "pipe", "pipe"],
  });
  const append = (chunk) => {
    logs += chunk.toString("utf8");
    if (logs.length > 32768) {
      logs = logs.slice(-32768);
    }
  };
  child.stdout?.on("data", append);
  child.stderr?.on("data", append);
  return { child, getLogs: () => logs };
}

async function verifySiblingVitePnpm(distDir) {
  assert.ok(distDir, "sibling-vite-pnpm requires --dist <dir>");
  const server = await startStaticServer(distDir);
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage();
    const errors = attachPageErrorCollectors(page);
    await page.goto(server.url, { waitUntil: "networkidle" });

    assert.equal(
      await page.getByTestId("dashboard-heading").textContent(),
      "Sibling Strict pnpm Workspace"
    );

    // 1. React state update inside compiled Rust component
    const counterBtn = page.getByTestId("counter-btn");
    assert.equal(await counterBtn.textContent(), "Clicks: 0");
    await counterBtn.click();
    await counterBtn.click();
    assert.equal(await counterBtn.textContent(), "Clicks: 2");

    // 2. Lucide SVG icon rendered directly from Rust (re-anchored from Rust .mjs -> apps/web)
    const rustIconInfo = await page.getByTestId("rust-lucide-icon").evaluate((el) => ({
      tag: el.tagName.toLowerCase(),
      childCount: el.children.length,
    }));
    assert.equal(rustIconInfo.tag, "svg", "expected Lucide Sparkles rendered as <svg> from Rust");
    assert.ok(rustIconInfo.childCount > 0, "expected Lucide Sparkles <svg> to contain SVG paths");

    // 3. Local out-of-root `rust/src/bridge.tsx` component rendered (proving bare-specifier
    //    re-anchoring from out-of-root `.tsx` for BOTH `react` and `lucide-react`)
    const badgeText = await page.getByTestId("local-bridge-badge").textContent();
    assert.ok(
      badgeText?.includes("From out-of-root bridge.tsx"),
      `unexpected local-bridge-badge text: ${badgeText}`
    );
    const bridgeIconInfo = await page.getByTestId("bridge-lucide-check").evaluate((el) => ({
      tag: el.tagName.toLowerCase(),
      childCount: el.children.length,
    }));
    assert.equal(bridgeIconInfo.tag, "svg", "expected Lucide Check <svg> inside out-of-root bridge.tsx");
    assert.ok(bridgeIconInfo.childCount > 0, "expected bridge Lucide Check <svg> paths");

    // 4. Radix Slot-style `asChild` click, aria-expanded, data-state, className, and ref propagation
    const slotBtn = page.getByTestId("slot-aschild-btn");
    const slotBefore = await slotBtn.evaluate((el) => ({
      tag: el.tagName.toLowerCase(),
      ariaExpanded: el.getAttribute("aria-expanded"),
      dataState: el.getAttribute("data-state"),
      slotRefTag: el.getAttribute("data-slot-ref-tag"),
      className: el.className,
    }));
    assert.equal(slotBefore.tag, "button");
    assert.equal(slotBefore.ariaExpanded, "false");
    assert.equal(slotBefore.dataState, "closed");
    assert.equal(slotBefore.slotRefTag, "button", "expected Slot ref to attach to Rust <button>");
    for (const cls of ["slot-outer", "caller-slot", "rust-slot-btn"]) {
      assert.ok(
        slotBefore.className.split(/\s+/).includes(cls),
        `expected merged class "${cls}" in "${slotBefore.className}"`
      );
    }
    assert.equal(await page.getByTestId("slot-click-count").textContent(), "0");

    await slotBtn.click();
    assert.equal(await slotBtn.getAttribute("aria-expanded"), "true");
    assert.equal(await slotBtn.getAttribute("data-state"), "open");
    assert.equal(await page.getByTestId("slot-click-count").textContent(), "1");

    // 5. Bare `Callback` + `Option<Callback>` exported component compiles in TS and runs cleanly,
    //    and `.into()` / `.collect()` / `Default::default()` / `Rc::new(|n| ...)` props infer cleanly
    assert.equal(await page.getByTestId("shadow-cb").textContent(), "shadow-7");
    assert.equal(await page.getByTestId("inferred-props").textContent(), "ok:5");
    assert.equal(await page.getByTestId("bare-callback-count").textContent(), "0");
    await page.getByTestId("bare-callback-btn").click();
    await page.getByTestId("bare-callback-btn").click();
    assert.equal(await page.getByTestId("bare-callback-count").textContent(), "2");

    // 6. `RestProps` mutations in render must NOT leak across re-renders (class stays "base appended"
    //    and deleted `data-once` is still seen as "preserved" after multiple clicks)
    const restBadge = page.getByTestId("rest-mut-badge");
    assert.equal(await restBadge.textContent(), "tick=2;once=preserved");
    assert.equal(await restBadge.getAttribute("class"), "base appended");
    assert.equal(await restBadge.getAttribute("data-once"), null);
    await counterBtn.click();
    assert.equal(await restBadge.textContent(), "tick=3;once=preserved");
    assert.equal(await restBadge.getAttribute("class"), "base appended");

    errors.assertClean("sibling-vite-pnpm");
    console.log("BROWSER_E2E_SIBLING_VITE_PNPM_OK");
  } finally {
    await browser.close();
    await server.close();
  }
}

async function verifyNpmTsxConsumer(distDir) {
  assert.ok(distDir, "npm-tsx-consumer requires --dist <dir>");
  const server = await startStaticServer(distDir);
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage();
    const errors = attachPageErrorCollectors(page);
    await page.goto(server.url, { waitUntil: "networkidle" });

    assert.equal(await page.getByTestId("tw-title").textContent(), "Clean Consumer Card");
    const btn = page.getByTestId("tw-btn");
    assert.equal(await btn.textContent(), "Pressed 0 times");
    await btn.click();
    await btn.click();
    assert.equal(await btn.textContent(), "Pressed 2 times");

    // Verify Tailwind CSS v4 `@source` compiled styles from BOTH the Rust `.mjs` (`p-6 rounded-xl
    // bg-indigo-600`) AND the compiled `_mires_local/button.mjs` (`px-4 py-2 bg-emerald-600`).
    const styles = await page.evaluate(() => {
      const card = document.querySelector('[data-testid="tw-card"]');
      const button = document.querySelector('[data-testid="tw-btn"]');
      if (!card || !button) {
        return null;
      }
      const cardCs = window.getComputedStyle(card);
      const btnCs = window.getComputedStyle(button);
      return {
        cardBg: cardCs.backgroundColor,
        cardPaddingTop: cardCs.paddingTop,
        cardRadius: cardCs.borderTopLeftRadius,
        btnBg: btnCs.backgroundColor,
        btnPaddingLeft: btnCs.paddingLeft,
        btnPaddingTop: btnCs.paddingTop,
      };
    });
    assert.ok(styles, "expected tw-card and tw-btn elements");
    assert.equal(styles.cardPaddingTop, "24px", `expected Rust p-6 -> 24px, got ${JSON.stringify(styles)}`);
    assert.equal(styles.cardRadius, "12px", `expected Rust rounded-xl -> 12px, got ${JSON.stringify(styles)}`);
    assert.equal(styles.btnPaddingLeft, "16px", `expected _mires_local px-4 -> 16px, got ${JSON.stringify(styles)}`);
    assert.equal(styles.btnPaddingTop, "8px", `expected _mires_local py-2 -> 8px, got ${JSON.stringify(styles)}`);
    assert.notEqual(styles.cardBg, "rgba(0, 0, 0, 0)", `expected Rust bg-indigo-600, got ${styles.cardBg}`);
    assert.notEqual(styles.cardBg, "transparent", `expected Rust bg-indigo-600, got ${styles.cardBg}`);
    assert.notEqual(styles.btnBg, "rgba(0, 0, 0, 0)", `expected _mires_local bg-emerald-600, got ${styles.btnBg}`);
    assert.notEqual(styles.btnBg, "transparent", `expected _mires_local bg-emerald-600, got ${styles.btnBg}`);
    assert.notEqual(styles.cardBg, styles.btnBg, `expected distinct Tailwind backgrounds: ${JSON.stringify(styles)}`);

    errors.assertClean("npm-tsx-consumer");
    console.log("BROWSER_E2E_NPM_TSX_CONSUMER_OK");
  } finally {
    await browser.close();
    await server.close();
  }
}

async function verifyNextjsRsc(appDir) {
  assert.ok(appDir, "nextjs-rsc requires --dir <dir>");
  const port = await getFreePort();
  const url = `http://127.0.0.1:${port}/`;
  const { child, getLogs } = spawnLogged(
    "pnpm",
    ["--dir", path.resolve(appDir), "exec", "next", "start", "-H", "127.0.0.1", "-p", String(port)],
    {
      env: { ...process.env, NODE_ENV: "production" },
    }
  );
  const browser = await chromium.launch({ headless: true });
  try {
    const ssrRes = await waitForHttpReady(url, child, getLogs, 45_000);
    const ssrHtml = await ssrRes.text();
    assert.ok(
      ssrHtml.includes("Hello from Rust RSC, Next.js 16 Turbopack!"),
      `expected server-computed Rust greeting in SSR HTML, got:\n${ssrHtml.slice(0, 2000)}`
    );
    assert.ok(
      ssrHtml.includes('data-testid="rsc-count"'),
      `expected Counter SSR markup in HTML, got:\n${ssrHtml.slice(0, 2000)}`
    );

    const page = await browser.newPage();
    const errors = attachPageErrorCollectors(page);
    await page.goto(url, { waitUntil: "networkidle" });

    assert.equal(
      await page.getByTestId("server-greeting").textContent(),
      "Hello from Rust RSC, Next.js 16 Turbopack!"
    );
    const countEl = page.getByTestId("rsc-count");
    assert.equal(await countEl.textContent(), "5");
    const incBtn = page.getByTestId("rsc-inc");
    await incBtn.click();
    await incBtn.click();
    assert.equal(await countEl.textContent(), "7");

    errors.assertClean("nextjs-rsc");
    console.log("BROWSER_E2E_NEXTJS_RSC_OK");
  } catch (err) {
    const logs = getLogs();
    if (logs.trim().length > 0) {
      console.error("--- next start logs ---\n" + logs);
    }
    throw err;
  } finally {
    await browser.close();
    await stopChild(child);
  }
}

async function verifyViteHmrLoader(appDir, libRsPath) {
  assert.ok(appDir, "vite-hmr-loader requires --dir <dir>");
  assert.ok(libRsPath, "vite-hmr-loader requires --lib-rs <path>");
  const resolvedLibRs = path.resolve(libRsPath);
  const origLibRs = fs.readFileSync(resolvedLibRs, "utf8");

  const port = await getFreePort();
  const url = `http://127.0.0.1:${port}/`;
  const { child, getLogs } = spawnLogged(
    "pnpm",
    [
      "--dir",
      path.resolve(appDir),
      "exec",
      "vite",
      "--host",
      "127.0.0.1",
      "--port",
      String(port),
      "--strictPort",
    ],
    { env: { ...process.env } }
  );
  const browser = await chromium.launch({ headless: true });
  try {
    await waitForHttpReady(url, child, getLogs, 90_000);
    const page = await browser.newPage();
    const errors = attachPageErrorCollectors(page);
    await page.goto(url, { waitUntil: "networkidle" });

    await page.waitForFunction(
      () => document.querySelector('[data-testid="hmr-heading"]')?.textContent === "Heading V1",
      null,
      { timeout: 60_000 }
    );
    assert.equal(await page.getByTestId("hmr-loader-data").textContent(), "loader-v1");
    assert.equal(await page.getByTestId("hmr-count").textContent(), "0");

    // Mark the live page instance so any unexpected full-page reload fails loudly.
    await page.evaluate(() => {
      window.__miresHmrToken = "no-full-reload";
    });

    // Increment stateful Rust component counter to 2.
    const incBtn = page.getByTestId("hmr-inc");
    await incBtn.click();
    await incBtn.click();
    assert.equal(await page.getByTestId("hmr-count").textContent(), "2");

    // Edit 1: update component heading label in src/lib.rs -> Fast Refresh preserves count === 2.
    await new Promise((r) => setTimeout(r, 200));
    const edit1Src = origLibRs.replace('"Heading V1"', '"Heading V2 (Fast Refresh)"');
    assert.notEqual(edit1Src, origLibRs, "expected Heading V1 marker in src/lib.rs");
    fs.writeFileSync(resolvedLibRs, edit1Src, "utf8");

    await page.waitForFunction(
      () =>
        document.querySelector('[data-testid="hmr-heading"]')?.textContent ===
        "Heading V2 (Fast Refresh)",
      null,
      { timeout: 60_000 }
    );
    assert.equal(
      await page.evaluate(() => window.__miresHmrToken),
      "no-full-reload",
      "component edit triggered a full page reload instead of Fast Refresh HMR"
    );
    assert.equal(
      await page.getByTestId("hmr-count").textContent(),
      "2",
      "component edit lost React state instead of preserving it via Fast Refresh"
    );
    assert.equal(await page.getByTestId("hmr-loader-data").textContent(), "loader-v1");

    // Edit 2: update Rust `loader` return value -> HMR propagates to route boundary and updates
    // loader data automatically without a manual page refresh.
    await new Promise((r) => setTimeout(r, 200));
    const edit2Src = edit1Src.replace('"loader-v1"', '"loader-v2-revalidated"');
    assert.notEqual(edit2Src, edit1Src, "expected loader-v1 marker in src/lib.rs");
    fs.writeFileSync(resolvedLibRs, edit2Src, "utf8");

    await page.waitForFunction(
      () =>
        document.querySelector('[data-testid="hmr-loader-data"]')?.textContent ===
        "loader-v2-revalidated",
      null,
      { timeout: 60_000 }
    );
    assert.equal(
      await page.evaluate(() => window.__miresHmrToken),
      "no-full-reload",
      "loader edit triggered a full page reload instead of propagating to the route HMR boundary"
    );
    assert.equal(
      await page.getByTestId("hmr-heading").textContent(),
      "Heading V2 (Fast Refresh)"
    );
    assert.equal(
      await page.getByTestId("hmr-count").textContent(),
      "2",
      "route loader revalidation lost component state"
    );

    errors.assertClean("vite-hmr-loader");
    console.log("BROWSER_E2E_VITE_HMR_LOADER_OK");
  } catch (err) {
    const logs = getLogs();
    if (logs.trim().length > 0) {
      console.error("--- vite dev logs ---\n" + logs);
    }
    throw err;
  } finally {
    fs.writeFileSync(resolvedLibRs, origLibRs, "utf8");
    await browser.close();
    await stopChild(child);
  }
}

const { scenario, opts } = parseArgs(process.argv.slice(2));
switch (scenario) {
  case "sibling-vite-pnpm":
    await verifySiblingVitePnpm(opts.dist);
    break;
  case "npm-tsx-consumer":
    await verifyNpmTsxConsumer(opts.dist);
    break;
  case "nextjs-rsc":
    await verifyNextjsRsc(opts.dir);
    break;
  case "vite-hmr-loader":
    await verifyViteHmrLoader(opts.dir, opts["lib-rs"]);
    break;
  default:
    throw new Error(`unknown scenario: ${scenario}`);
}
