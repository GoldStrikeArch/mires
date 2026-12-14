import {memo, useMemo} from "react";

function calculate(inputs: number[], rate: number) {
  const cells = inputs.slice();
  let total = 0;
  for (let i = 1; i < 50; i++) {
    const parent = i === 1 ? 0 : cells[49 + Math.floor(i / 2)];
    const value = parent + cells[i] * rate;
    cells.push(value);
    total += value;
  }
  cells.push(total);
  return cells;
}

type RowProps = {inputs: number[], rate: number, left: number};
const SheetRow = memo(function SheetRow({inputs, rate, left}: RowProps) {
  const values = useMemo(() => calculate(inputs, rate), [inputs, rate]);
  const cells = useMemo(() => values.map((value, i) => {
    const selected = left <= i && i < left + 12;
    return <td key={i} className={selected ? "selected" : "normal"}>{value}</td>;
  }), [values, left]);
  return <tr>{cells}</tr>;
});

type SheetProps = {data: number[][], rate: number, top: number, left: number};
export function Sheet({data, rate, top, left}: SheetProps) {
  const rows = useMemo(() => data.map((inputs, i) => {
    const selected = top <= i && i < top + 8;
    return <SheetRow key={i} inputs={inputs} rate={rate} left={selected ? left : -12}/>;
  }), [data, rate, top, left]);
  return <table><tbody>{rows}</tbody></table>;
}
