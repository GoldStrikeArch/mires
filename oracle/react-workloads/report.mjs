import fs from 'node:fs';
import path from 'node:path';

const file = process.argv[2] ?? 'build/samples.json';
const { blocks, sizes, tests, rounds, mode } = JSON.parse(fs.readFileSync(file, 'utf8'));
const lanes = Object.keys(sizes);
if (blocks.length !== rounds || blocks.some((b) => lanes.some((l) => tests.some((t) => !b.cases[l]?.[t])))) {
  throw Error('Incomplete run');
}
const sorted = (a) => [...a].sort((x, y) => x - y);
const median = (a) => {
  const s = sorted(a);
  return (s[Math.floor((s.length - 1) / 2)] + s[Math.floor(s.length / 2)]) / 2;
};
const p95 = (a) => sorted(a)[Math.ceil(a.length * 0.95) - 1];
function exportRows(name, rows) {
  const columns = [...new Set(rows.flatMap(Object.keys))];
  const format = (v) => (typeof v === 'number' ? Number(v.toFixed(5)) : v);
  fs.writeFileSync(
    path.join(path.dirname(file), name + '.csv'),
    [columns.join(','), ...rows.map((row) => columns.map((c) => format(row[c])).join(','))].join('\n') + '\n',
  );
}
const details = [],
  comparison = [];
for (const test of tests) {
  const times = {};
  const row = { test };
  for (const lane of lanes) {
    const runs = blocks.map((b) => b.cases[lane][test]);
    const samples = runs.flatMap((r) => r.samples);
    const blockMedians = (field) => runs.map((r) => median(r.samples.map((s) => s[field])));
    if (mode === 'diagnose') {
      const entry = { test, lane };
      for (const field of ['renders', 'hostProps', 'mutations']) entry[field] = median(blockMedians(field));
      details.push(entry);
      continue;
    }
    const commits = (times[lane] = blockMedians('commit'));
    const entry = {
      test,
      lane,
      n: samples.length,
      commit_ms: median(commits),
      fastest_block_ms: Math.min(...commits),
      slowest_block_ms: Math.max(...commits),
      p95_ms: p95(samples.map((s) => s.commit)),
      through_layout_ms: median(blockMedians('layout')),
      layout_p95_ms: p95(samples.map((s) => s.layout)),
      mount_ms: median(runs.map((r) => r.mount)),
    };
    if (samples[0].draw != null) entry.draw_ms = median(blockMedians('draw'));
    if (mode === 'paced') {
      const period = 1000 / Number(test.split('@')[1]);
      entry.delivery_p95_ms = p95(samples.map((s) => s.delivery));
      entry.past_deadline = samples.filter((s) => s.delivery > period).length;
    }
    details.push(entry);
    row[lane + '_ms'] = entry.commit_ms;
  }
  if (times.mires) {
    for (const lane of lanes.filter((l) => l !== 'mires')) {
      const baseline = median(times[lane]);
      if (baseline > 0) row['mires_over_' + lane] = median(times.mires) / baseline;
      row['faster_blocks_vs_' + lane] = times.mires.filter((v, i) => v < times[lane][i]).length;
    }
    comparison.push(row);
  }
}

const name = path.parse(file).name;
exportRows(name, details);
if (comparison.length) exportRows(name + '-comparison', comparison);
console.log(
  'Wrote',
  name,
  'for',
  tests.length,
  'traces across',
  lanes.length,
  'builds and',
  rounds,
  'blocks',
);
