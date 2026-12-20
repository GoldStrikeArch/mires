import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

test('--skip-known-bugs only excludes exact unresolved app and profile pairs', (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mires-apps-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const app = 'collab-markdown';
  const apps = path.join(root, 'examples/apps');
  const bin = path.join(root, 'target/release');
  fs.mkdirSync(path.join(apps, app), { recursive: true });
  fs.mkdirSync(bin, { recursive: true });
  fs.mkdirSync(path.join(root, 'scripts'));
  fs.copyFileSync(new URL('./apps-e2e.sh', import.meta.url), path.join(root, 'scripts/apps-e2e.sh'));
  fs.writeFileSync(path.join(apps, app, 'Cargo.toml'), '');
  fs.writeFileSync(path.join(apps, app, 'harness.mjs'), '');
  fs.writeFileSync(path.join(bin, 'cargo'), '#!/bin/sh\necho COLLAB_MARKDOWN_DIGEST=cafe\n', {
    mode: 0o755,
  });
  fs.writeFileSync(path.join(bin, 'cargo-mires'), `#!/bin/sh
case "$1" in
  test) echo differential-test ;;
  build) printf '{"program":"%s"}\\n' "$0" ;;
  *) exit 1 ;;
esac
`, { mode: 0o755 });

  const report = path.join(root, 'report.json');
  function run(...flags) {
    const stdout = execFileSync('bash', ['scripts/apps-e2e.sh', ...flags, app], {
      cwd: root,
      encoding: 'utf8',
      env: {
        ...process.env,
        PATH: bin + path.delimiter + process.env.PATH,
        APPS_E2E_PROFILES: 'dev release-size release-speed',
        APPS_E2E_REPORT_JSON: report,
      },
    });
    assert.match(stdout, /differential-test/);
    return JSON.parse(fs.readFileSync(report, 'utf8')).rows.map(row => row.node);
  }

  const bugs = [
    { id: 'A', app, status: 'resolved', affected_profiles: ['release-size', 'release-speed'] },
    { id: 'B', app, status: 'open', affected_profiles: ['dev'] },
    { id: 'C', app, status: 'unresolved', affected_profiles: ['dev'] },
    { id: 'D', app: 'sql-notebook', status: 'open', affected_profiles: ['release-size'] },
    { id: 'E', app, status: 'deferred', affected_profiles: ['release-size', 'release-speed (without witnesses)'] },
    { id: 'F', app, status: 'fixed', affected_profiles: ['release-speed'] },
    { id: 'G', app, affected_profiles: ['release-speed'] },
  ];
  const save = () => fs.writeFileSync(path.join(apps, 'discovered-bugs.json'), JSON.stringify({ bugs }));
  save();
  assert.deepEqual(run(), ['PASS', 'PASS', 'PASS']);
  assert.deepEqual(run('--skip-known-bugs'), ['XFAIL(B,C)', 'XFAIL(E)', 'PASS']);
  for (const bug of bugs) bug.status = 'resolved';
  save();
  assert.deepEqual(run('--skip-known-bugs'), ['PASS', 'PASS', 'PASS']);
});
