import { chromium } from 'playwright';
import { parseArgs } from 'node:util';
import fs from 'node:fs';
import os from 'node:os';
import { bundle } from './bundle.mjs';
import { lanes } from './config.mjs';
import * as cases from './build/cases.mjs';

const { values: args } = parseArgs({
  options: {
    only: { type: 'string' },
    lanes: { type: 'string' },
    rounds: { type: 'string' },
    smoke: { type: 'boolean' },
    diagnose: { type: 'boolean' },
    paced: { type: 'boolean' },
    out: { type: 'string' },
  },
});
const mode = args.smoke ? 'smoke' : args.diagnose ? 'diagnose' : args.paced ? 'paced' : 'samples';
if ([args.smoke, args.diagnose, args.paced].filter(Boolean).length > 1) throw Error('Choose one mode');
const selected = args.lanes?.split(',') ?? lanes;
if (selected.some((name) => !/^[a-z0-9-]+$/.test(name)) || new Set(selected).size !== selected.length) {
  throw Error('Expected distinct build names');
}
const rounds = Number(args.rounds ?? (mode === 'samples' ? selected.length : 1));
if (!Number.isInteger(rounds) || rounds < 1) throw Error('Invalid rounds');
const output = args.out ?? 'build/' + mode + '.json';
let seed = 71529;
function shuffle(items) {
  const a = [...items];
  for (let i = a.length - 1; i > 0; --i) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    const j = seed % (i + 1);
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

const all = Object.entries(cases).flatMap(([view, traces]) =>
  Object.keys(traces).map((name) => view + '/' + name),
);
const paced = ['sparse', 'onepercent', 'tenpercent', 'all'].flatMap((action) =>
  [10, 30, 60].map((hz) => 'Trading/' + action + '@' + hz),
);
const tests = (mode === 'paced' ? paced : all).filter(
  (key) => !args.only || new RegExp(args.only, 'i').test(key),
);
if (!tests.length) throw Error('No matching traces');
const scripts = {},
  sizes = {};
for (const lane of selected) {
  const data = await bundle(lane, mode === 'diagnose');
  scripts[lane] = data.script;
  sizes[lane] = data.sizes;
}
const browser = await chromium.launch();
const order = shuffle(selected);
const results = {
  mode,
  rounds,
  sizes,
  tests,
  blocks: [],
  system: {
    browser: browser.version(),
    node: process.version,
    cpu: os.cpus()[0].model,
    os: os.platform(),
    release: os.release(),
    started: new Date(),
  },
};
const html = `<!doctype html><style>
  table { table-layout: fixed; width: 100%; border-collapse: collapse }
  td { height: 20px; overflow: hidden } body { font: 13px sans-serif }
  .selected, .active { background: #6ac } .error { color: #900 }
</style><div id="app"></div>`;
const validated = {};
try {
  for (let r = 0; r < rounds; r++) {
    const keys = shuffle(tests);
    const block = { sequence: [], cases: {} };
    results.blocks.push(block);
    for (let i = 0; i < order.length; i++) {
      const lane = order[(i + r) % order.length];
      block.sequence.push(lane);
      const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
      const errors = [];
      page.on('pageerror', (err) => {
        errors.push(err);
        console.error(lane, err.stack?.slice(0, 650));
      });
      await page.route('http://localhost/**', (route) =>
        route.fulfill({
          status: 200,
          contentType: 'text/html',
          headers: {
            'Cross-Origin-Opener-Policy': 'same-origin',
            'Cross-Origin-Embedder-Policy': 'require-corp',
          },
          body: html,
        }),
      );
      await page.goto('http://localhost/');
      if (!(await page.evaluate(() => crossOriginIsolated))) throw Error('High resolution clock unavailable');
      await page.addScriptTag({ content: scripts[lane] });
      const samples = (block.cases[lane] = {});
      for (const id of keys) {
        const [key, rate] = id.split('@');
        const hz = Number(rate) || 0;
        const [warm, count] = mode === 'samples' ? [8, 20] : hz ? [6, 2 * hz] : [2, 4];
        try {
          const result = await page.evaluate((a) => window.measure(a), { key, hz, warm, count, mode });
          if (errors.length) throw errors[0];
          const hash = JSON.stringify(result.fingerprints);
          if (validated[id] && validated[id] !== hash)
            throw Error('Different text or field values for ' + id + ': ' + hash + ' vs ' + validated[id]);
          validated[id] = hash;
          samples[id] = result;
        } catch (e) {
          console.error('Failed', lane, id);
          throw e;
        }
      }
      await page.close();
      fs.writeFileSync(output, JSON.stringify(results));
      console.log(new Date().toISOString(), r + 1, lane, keys.length, 'traces passed');
    }
  }
} finally {
  await browser.close();
}
