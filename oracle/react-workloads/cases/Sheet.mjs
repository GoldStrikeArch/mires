const base = Array.from({length: 100}, (_, row) =>
  Array.from({length: 50}, (_, col) => (row * 17 + col * 11) % 113 + 1));

function paste(offset) {
  return base.map((row, i) => i < 20 ? row.map(value => value + offset) : row);
}

function trace(update) {
  function props(i) {
    return {data: base, rate: 2, top: 0, left: 0, ...update(i)};
  }
  return {
    props,
    check(root, i) {
      const {data, rate, top, left} = props(i);
      const rows = root.querySelector("tbody")?.rows;
      if (rows?.length !== 100) throw Error("wrong sheet height");
      for (let r = 0; r < 100; r++) {
        const cells = rows[r].cells;
        if (cells.length !== 100) throw Error("wrong sheet width");
        const values = data[r].slice();
        // Independently walk each formula's ancestors, without reading other computed cells.
        let total = 0;
        for (let node = 1; node < 50; node++) {
          let value = 0;
          for (let n = node; n > 0; n >>= 1) value += data[r][n] * rate;
          values.push(value);
          total += value;
        }
        values.push(total);
        for (let c = 0; c < 100; c++) {
          const selected = top <= r && r < top + 8 && left <= c && c < left + 12;
          const cell = cells[c];
          if (cell.textContent !== String(values[c]) ||
              cell.className !== (selected ? "selected" : "normal")) {
            throw Error(`wrong sheet value or selection at ${r},${c} on step ${i}`);
          }
        }
      }
    },
  };
}

function edit(column) {
  return trace(i => {
    const data = base.slice();
    data[4] = base[4].slice();
    data[4][column] += i;
    return {data};
  });
}

export default {
  edit: () => edit(0),
  dependents: () => edit(1),
  recalc: () => trace(i => ({rate: 2 + i})),
  select: () => trace(i => ({top: i % 93, left: i % 89})),
  paste: () => trace(i => ({data: paste(i)})),
  history: () => {
    const pasted = paste(31);
    return trace(i => ({data: i % 2 ? base : pasted}));
  },
};
