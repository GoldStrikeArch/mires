const orders = Array.from({ length: 500 }, (_, id) => ({
  id,
  price: 10 + ((id * 73) % 91),
  qty: 2 + (id % 7),
}));
const options = { line: { color: '#249' }, min: 2 };

function trace(kind) {
  const event = kind === 'pick' || kind === 'edit';
  return () => {
    let curve;
    return {
      props(i) {
        const data = kind === 'data' ? [{ ...orders[0], price: 10 + i }, ...orders.slice(1)] : orders;
        const config = kind === 'options' ? { ...options, min: 2 + i, line: { ...options.line } } : options;
        return { data, options: config, tick: i };
      },
      step:
        kind === 'edit'
          ? (root, i) => {
              const field = root.querySelector('input');
              Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(field, String(i));
              field.dispatchEvent(new Event('input', { bubbles: true }));
            }
          : kind === 'pick'
            ? (root, i) => {
                const id = i % 4;
                (i % 2 ? root.querySelectorAll('button') : root.querySelectorAll('tr'))[id].click();
              }
            : undefined,
      check(root, i) {
        const id = kind === 'pick' ? i % 4 : 0;
        const path = root.querySelector('.recharts-line-curve')?.getAttribute('d');
        if (!path || (kind === 'data' && curve === path)) throw Error('Missing or stale chart at ' + i);
        curve = path;
        if (
          +root.querySelector('output').textContent !== (event ? 0 : i) ||
          root.querySelector('strong').textContent !== (kind === 'edit' && i ? String(i) : '') ||
          root.querySelectorAll('td').length !== 160 ||
          +root.querySelector('tr.selected td').textContent !== id ||
          +root.querySelector('td:nth-child(2)').textContent !== (kind === 'data' ? 10 + i : 10) ||
          root.querySelector('label').textContent !== 'Order ' + id ||
          +root.querySelector('input').min !== (kind === 'options' ? 2 + i : 2) ||
          root.querySelectorAll('button')[id].dataset.state !== 'on' ||
          root.querySelectorAll('button svg').length !== 4 ||
          !root.querySelector('.recharts-surface')
        )
          throw Error('Widget mismatch at ' + i);
      },
    };
  };
}

export default {
  stable: trace('stable'),
  options: trace('options'),
  data: trace('data'),
  pick: trace('pick'),
  edit: trace('edit'),
};
