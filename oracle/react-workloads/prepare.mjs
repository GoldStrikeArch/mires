import fs from 'node:fs';
import { transformSync, types as t } from '@babel/core';
import { views, lanes } from './config.mjs';

const manual = new Set(['useMemo', 'useCallback', 'memo']);
function removeMemo() {
  return {
    visitor: {
      CallExpression: {
        exit(path) {
          const { callee, arguments: args } = path.node;
          if (!t.isIdentifier(callee) || !manual.has(callee.name)) return;
          if (!path.scope.getBinding(callee.name)?.path.isImportSpecifier())
            throw Error('Unexpected memo binding');
          if (callee.name === 'memo' && args.length !== 1) throw Error('Cannot remove custom comparator');
          if (callee.name !== 'useMemo') return path.replaceWith(args[0]);
          const callback = args[0];
          path.replaceWith(
            t.isArrowFunctionExpression(callback) && !t.isBlockStatement(callback.body)
              ? callback.body
              : t.callExpression(callback, []),
          );
        },
      },
      Program: {
        exit(path) {
          for (const item of path.get('body')) {
            if (!item.isImportDeclaration() || item.node.source.value !== 'react') continue;
            for (const spec of item.get('specifiers')) {
              if (manual.has(spec.node.local.name)) spec.remove();
            }
            if (!item.node.specifiers.length) item.remove();
          }
        },
      },
    },
  };
}

fs.mkdirSync('build/bare/src', { recursive: true });
fs.copyFileSync('rust/Cargo.lock', 'build/bare/Cargo.lock');
fs.copyFileSync('rust/src/lib.rs', 'build/bare/src/lib.rs');
fs.writeFileSync(
  'build/bare/Cargo.toml',
  fs.readFileSync('rust/Cargo.toml', 'utf8').replaceAll('"../../../', '"../../../../'),
);

for (const view of views) {
  const filename = 'js/' + view + '.tsx';
  const opts = {
    filename,
    configFile: false,
    babelrc: false,
    parserOpts: { plugins: ['jsx', 'typescript'] },
  };
  const plain = transformSync(fs.readFileSync(filename, 'utf8'), { ...opts, plugins: [removeMemo] }).code;
  if (/\b(memo|useMemo|useCallback)\s*\(/.test(plain)) throw Error('Manual optimization left in ' + view);
  const compiled = transformSync(plain, {
    ...opts,
    plugins: [['babel-plugin-react-compiler', { target: '19', panicThreshold: 'all_errors' }]],
  }).code;
  if (!compiled.includes('react/compiler-runtime')) throw Error('No compiler transform for ' + view);
  fs.writeFileSync('build/plain-' + view + '.tsx', plain);
  fs.writeFileSync('build/compiler-' + view + '.tsx', compiled);
  const file = view.toLowerCase() + '.rs';
  const rust = fs.readFileSync('rust/src/' + file, 'utf8');
  const bare = rust
    .replaceAll('#[component]', '#[component(no_memo)]')
    .replaceAll('#[component(export)]', '#[component(export, no_memo)]');
  if (!bare.includes('#[component(export, no_memo)]')) throw Error('Missing ablation for ' + view);
  fs.writeFileSync('build/bare/src/' + file, bare);
}
for (const lane of lanes) {
  const lines = views.map((name) => {
    if (lane === 'rescript') return 'export {make as ' + name + '} from "../res/' + name + '.res.js";';
    const file =
      lane === 'manual'
        ? '../js/' + name + '.tsx'
        : ['plain', 'compiler'].includes(lane)
          ? './' + lane + '-' + name + '.tsx'
          : './' + lane + '/react_workloads.mjs';
    return 'export {' + name + '} from "' + file + '";';
  });
  fs.writeFileSync('build/' + lane + '-entry.mjs', lines.join('\n'));
}
fs.writeFileSync(
  'build/cases.mjs',
  views.map((name) => 'export {default as ' + name + '} from "../cases/' + name + '.mjs";').join('\n'),
);
