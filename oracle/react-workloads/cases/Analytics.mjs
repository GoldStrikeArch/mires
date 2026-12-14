function sales() {
  let seed = 2142;
  function next(n) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return Math.floor(seed * n / 2 ** 32);
  }
  return Array.from({length: 100000}, () => ({
    day: next(360), market: next(32), product: next(32), price: 2 + next(60), quantity: 1 + next(20),
  }));
}

function totals(items, size, key) {
  const groups = Map.groupBy(items, key);
  return Array.from({length: size}, (_, id) => {
    const group = groups.get(id) ?? [];
    const units = group.reduce((n, x) => n + x.quantity, 0);
    const revenue = group.reduce((n, x) => n + x.price * x.quantity, 0);
    return [id, group.length, units, revenue];
  });
}

function checkBars(chart, bins, column) {
  const bars = chart.querySelectorAll("rect");
  const peak = Math.max(1, ...bins.map(bin => bin[column]));
  if (bars.length !== bins.length) throw Error("wrong analytics bar count");
  for (const [index, bar] of bars.entries()) {
    const height = Math.floor(160 * bins[index][column] / peak);
    if (bar.getAttribute("height") !== String(height) || bar.getAttribute("width") !== "16" ||
        bar.getAttribute("x") !== String(18 * index) || bar.getAttribute("y") !== String(160 - height)) {
      throw Error("wrong analytics bar at " + index);
    }
  }
}

function trace(update) {
  const data = sales();
  const previous = [new Map(), new Map()];
  function props(i) {
    return {data, byproduct: true, market: -1, start: 0, end: 360, descending: true, units: false, ...update(i)};
  }
  return {
    props,
    check(root, i) {
      const {byproduct, market, start, end, descending, units} = props(i);
      const filtered = data.filter(x => x.day >= start && x.day < end && (market < 0 || x.market === market));
      const groups = totals(filtered, 32, byproduct ? x => x.product : x => x.market);
      const months = totals(filtered, 12, x => Math.floor(x.day / 30));
      const charts = root.querySelectorAll("svg");
      const tables = root.querySelectorAll("tbody");
      if (charts.length !== 2 || tables.length !== 2) throw Error("missing dashboard views");
      checkBars(charts[0], groups, units ? 2 : 3);
      checkBars(charts[1], months, 3);
      groups.sort((a, b) => (a[3] - b[3]) * (descending ? -1 : 1) || a[0] - b[0]);
      for (const [t, bins] of [groups, months].entries()) {
        const rows = tables[t].rows;
        if (rows.length !== bins.length) throw Error("wrong analytics table size");
        for (const [r, bin] of bins.entries()) {
          const row = rows[r];
          if (row.cells.length !== 4 || bin.some((value, c) => row.cells[c].textContent !== String(value))) {
            throw Error("wrong analytics row " + r + " in table " + t + " on step " + i);
          }
          const prior = previous[t].get(bin[0]);
          if (prior && prior !== row) throw Error("lost analytics row identity");
          previous[t].set(bin[0], row);
        }
      }
    },
  };
}

export default {
  group: () => trace(i => ({byproduct: i % 2 === 0})),
  crossfilter: () => trace(i => ({market: (i * 7) % 32})),
  daterange: () => trace(i => ({start: i * 13 % 181, end: 180 + (i * 13 % 181)})),
  sort: () => trace(i => ({descending: i % 2 === 0})),
  chart: () => trace(i => ({units: i % 2 !== 0})),
};
