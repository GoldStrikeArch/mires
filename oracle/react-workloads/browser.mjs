import { createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { flushSync } from 'react-dom';
import * as views from 'views';
import * as cases from './build/cases.mjs';

const root = document.getElementById('app');
const app = createRoot(root);
const now = () => performance.now();
const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
const commit = (node) => flushSync(() => app.render(node));

function fingerprint() {
  const values = Array.from(root.querySelectorAll('input,select,textarea'), (el) => [el.value, el.checked]);
  const s = root.textContent + JSON.stringify(values);
  let hash = 2166136261;
  for (let i = 0; i < s.length; i++) hash = Math.imul(hash ^ s.charCodeAt(i), 16777619);
  return hash >>> 0;
}

window.measure = async ({ key, warm, count, hz, mode }) => {
  const [view, name] = key.split('/');
  const trace = cases[view][name]();
  const props = Array.from({ length: warm + count + 1 }, (_, i) => trace.props(i));
  const render = (i) => app.render(createElement(views[view], props[i]));
  const step = trace.step ? (i) => trace.step(root, i, () => render(i)) : render;
  const diagnostic = mode === 'diagnose';
  const verify = mode === 'smoke' || diagnostic;
  const fingerprints = [];
  function check(i) {
    trace.check(root, i);
    if (verify) fingerprints.push(fingerprint());
  }
  commit(null);
  const start = now();
  flushSync(() => render(0));
  const mount = now() - start;
  trace.draw?.(root, 0);
  void root.offsetHeight;
  await frame();
  await frame();
  check(0);
  const samples = [];
  const observer = diagnostic && new MutationObserver(() => {});
  if (observer)
    observer.observe(root, { childList: true, subtree: true, attributes: true, characterData: true });
  let epoch;
  for (let i = 1; i <= warm + count; i++) {
    const measured = i > warm;
    if (i === warm + 1) {
      await frame();
      epoch = now();
    }
    const due = hz && measured ? epoch + ((i - warm - 1) * 1000) / hz : 0;
    if (due > now()) await new Promise((resolve) => setTimeout(resolve, Math.ceil(due - now())));
    if (diagnostic) {
      observer.takeRecords();
      window.work = { renders: 0, hostProps: 0 };
    }
    const before = now();
    flushSync(() => step(i));
    const end = now();
    void root.offsetHeight;
    const laidOut = now();
    trace.draw?.(root, i);
    const drawn = now();
    if (measured) {
      const sample = { commit: end - before, layout: laidOut - before };
      if (trace.draw) sample.draw = drawn - laidOut;
      if (hz) sample.delivery = drawn - due;
      if (diagnostic) Object.assign(sample, window.work, { mutations: observer.takeRecords().length });
      samples.push(sample);
    }
    if (view === 'Interop') await frame();
    if (verify || i <= 2 || i === warm + count) check(i);
    if (!hz && i % 8 === 0) await tick();
  }
  if (observer) observer.disconnect();
  commit(null);
  return { mount, samples, fingerprints };
};
