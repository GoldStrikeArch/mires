import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import * as babel from "@babel/core";
import { minify } from "terser";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const srcPath = path.join(__dirname, "src", "scenarios.jsx");
const distDir = path.join(__dirname, "dist");
fs.mkdirSync(distDir, { recursive: true });

const source = fs.readFileSync(srcPath, "utf8");

// 1. Plain React 19 (automatic JSX runtime, no React Compiler)
const plain = babel.transformSync(source, {
  cwd: __dirname,
  filename: srcPath,
  presets: [["@babel/preset-react", { runtime: "automatic" }]],
  sourceType: "module",
});
fs.writeFileSync(path.join(distDir, "plain-react.mjs"), plain.code);

// 2. React 19 + Official React Compiler 1.0.0
const compiledEvents = [];
const compiled = babel.transformSync(source, {
  cwd: __dirname,
  filename: srcPath,
  plugins: [
    [
      "babel-plugin-react-compiler",
      {
        target: "19",
        logger: {
          logEvent(_filename, event) {
            compiledEvents.push(event);
          },
        },
      },
    ],
  ],
  presets: [["@babel/preset-react", { runtime: "automatic" }]],
  sourceType: "module",
});
fs.writeFileSync(path.join(distDir, "react-compiler.mjs"), compiled.code);

const succeeded = compiledEvents.filter((e) => e.kind === "CompileSuccess");
const errors = compiledEvents.filter((e) => e.kind !== "CompileSuccess");

console.log(`React Compiler 1.0.0 compiled ${succeeded.length} component(s)/hook(s), ${errors.length} error(s)/skip(s):`);
for (const e of succeeded) {
  console.log(`  [OK] ${e.fnName} (memoSlots=${e.memoSlots}, memoBlocks=${e.memoBlocks}, memoValues=${e.memoValues})`);
}
for (const e of errors) {
  console.log(`  [${e.kind}]`, e.detail?.reason || e.fnName || JSON.stringify(e).slice(0, 120));
}

if (!succeeded.length || errors.length) throw Error("Incomplete React Compiler build");

async function reportSize(label, code) {
  const min = await minify(code, { module: true, compress: true, mangle: true });
  const rawBytes = Buffer.byteLength(code, "utf8");
  const minBytes = Buffer.byteLength(min.code, "utf8");
  const gzBytes = zlib.gzipSync(min.code).length;
  console.log(`  ${label.padEnd(20)} raw=${rawBytes} B  min=${minBytes} B  gzip=${gzBytes} B`);
  fs.writeFileSync(path.join(distDir, `${label}.min.mjs`), min.code);
}

await reportSize("plain-react", plain.code);
await reportSize("react-compiler", compiled.code);
