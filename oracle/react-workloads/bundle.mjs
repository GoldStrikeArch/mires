import fs from 'node:fs';
import path from 'node:path';
import { build } from 'esbuild';
import { brotliCompressSync } from 'node:zlib';
import { createHash } from 'node:crypto';

// Probe the pinned React reconciler in a separate, untimed bundle. A flattened
// component has no React function call, but its host elements are still visible.
function probe(counter) {
  return {
    name: 'work-counters',
    setup(builder) {
      builder.onLoad({ filter: /react-dom-client\.production\.js$/ }, async ({ path }) => {
        let contents = fs.readFileSync(path, 'utf8');
        for (const [fn, code] of [
          ['renderWithHooks', 'if(window.work) window.work.renders++;'],
          [
            'beginWork',
            'if(window.work && workInProgress.tag === 5 && (!current || current.memoizedProps !== workInProgress.pendingProps)) window.work.hostProps++;',
          ],
        ]) {
          const pattern = new RegExp('function ' + fn + '\\([^)]*\\) \\{', 'g');
          if (contents.match(pattern)?.length !== 1) throw Error('Check React probe for ' + fn);
          contents = contents.replace(pattern, (match) => match + code);
        }
        counter.hooked = true;
        return { contents, loader: 'js' };
      });
    },
  };
}

export async function bundle(lane, diagnose) {
  const entry = path.resolve('build/' + lane + '-entry.mjs');
  const alias = { views: entry, '@bench/widgets': path.resolve('cases/Widgets.tsx') };
  const opts = {
    minify: true,
    bundle: true,
    write: false,
    target: 'es2020',
    jsx: 'automatic',
    define: { 'process.env.NODE_ENV': '"production"' },
    alias,
  };
  const counter = {};
  const external = ['react', 'react-dom', '@bench/widgets'];
  const app = (
    await build({ ...opts, entryPoints: [entry], format: 'esm', external, alias: { views: entry } })
  ).outputFiles[0].contents;
  const browser = (
    await build({
      ...opts,
      entryPoints: ['browser.mjs'],
      format: 'iife',
      plugins: diagnose ? [probe(counter)] : [],
    })
  ).outputFiles[0];
  if (diagnose && !counter.hooked) throw Error('React probe was not loaded');
  fs.writeFileSync('build/' + lane + (diagnose ? '.diagnostic' : '') + '.bundle.js', browser.contents);
  return {
    script: browser.text,
    sizes: {
      appBytes: app.length,
      appBrotli: brotliCompressSync(app).length,
      sha256: createHash('sha256').update(browser.contents).digest('hex'),
    },
  };
}
