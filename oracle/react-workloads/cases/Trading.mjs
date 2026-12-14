const universe = Array.from({length: 1000}, (_, id) => {
  const open = 10000 + id * 3571 % 8000;
  return {
    id, sector: id % 10, open, low: open - 600, high: open + 600, spread: 1 + id % 7,
    price: open + id * 97 % 601 - 300, volume: 5000 + id * 613 % 40000,
  };
});

function trace(changed, update = () => ({})) {
  const feed = [universe];
  let lastRows = new Map();
  let lastStep = -1;
  function props(i) {
    while (changed && feed.length <= i) {
      const tick = feed.length;
      const next = feed[tick - 1].slice();
      // 317 is coprime with the universe size. Every tick touches exactly changed IDs.
      for (let j = 0; j < changed; j++) {
        const id = ((tick - 1) * changed + j) * 317 % next.length;
        const q = next[id];
        const nextPrice = q.open + (id * 113 + tick * 349) % 901 - 450;
        next[id] = {...q, price: nextPrice === q.price ? nextPrice + 1 : nextPrice, volume: q.volume + 17};
      }
      feed.push(next);
    }
    return {
      data: changed ? feed[i] : universe, sectors: 10, sorted: false, selected: -1,
      pinned: -1, start: 0, count: universe.length, ...update(i),
    };
  }
  return {
    props,
    check(root, i) {
      const {data, sectors, sorted, selected, pinned, start, count} = props(i);
      const visible = data.filter(q => q.sector < sectors);
      if (sorted) visible.sort((a, b) => b.price - a.price || a.id - b.id);
      if (pinned >= 0) {
        const index = visible.findIndex(q => q.id === pinned);
        visible.unshift(...visible.splice(index, 1));
      }
      const viewport = root.querySelector(".quotes");
      const rows = viewport.querySelector("tbody").rows;
      const expected = visible.slice(start, start + count);
      if (rows.length !== expected.length || viewport.scrollTop !== start * 24 ||
          viewport.scrollHeight !== visible.length * 24 ||
          viewport.querySelector("table").offsetTop !== start * 24) {
        throw Error("wrong trading viewport on step " + i);
      }
      const current = new Map();
      for (const [index, q] of expected.entries()) {
        const row = rows[index];
        const {id, price, open, spread, low, high, volume} = q;
        const cells = [id, price, price - open, price - spread, price + spread, open, low, high, volume, price * volume];
        const cls = pinned === id ? "pinned" : selected === id ? "selected" : "normal";
        if (row.cells.length !== 10 || row.className !== cls ||
            cells.some((value, j) => row.cells[j].textContent !== String(value))) {
          throw Error("wrong trading cells or selection at " + index + " on step " + i);
        }
        if (lastStep === i - 1 && lastRows.has(id) && lastRows.get(id) !== row) {
          throw Error("lost trading row identity for " + id);
        }
        current.set(id, row);
      }
      lastRows = current;
      lastStep = i;
    },
  };
}

const firstRow = i => (i * 9) % 977;

export default {
  sparse: () => trace(1),
  onepercent: () => trace(10),
  tenpercent: () => trace(100),
  all: () => trace(1000),
  sort: () => trace(100, () => ({sorted: true})),
  filter: () => trace(0, i => ({sectors: 10 - (i % 6)})),
  selection: () => trace(0, i => ({selected: i * 31 % 1000})),
  pinned: () => trace(0, i => ({pinned: (73 + i * 37) % 1000})),
  scroll: () => ({
    ...trace(0, i => ({start: firstRow(i), count: 24})),
    step(root, i, render) {
      root.querySelector(".quotes").scrollTop = firstRow(i) * 24;
      render();
    },
  }),
};
