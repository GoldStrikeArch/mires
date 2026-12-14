import {memo, useMemo} from "react";

type Sale = {day: number, market: number, product: number, price: number, quantity: number};
type Bin = {id: number, orders: number, units: number, revenue: number};

function bins(count: number): Bin[] {
  return Array.from({length: count}, (_, id) => ({id, orders: 0, units: 0, revenue: 0}));
}

function add(bin: Bin, quantity: number, revenue: number) {
  bin.orders++;
  bin.units += quantity;
  bin.revenue += revenue;
}

function aggregate(data: Sale[], byproduct: boolean, market: number, start: number, end: number) {
  const groups = bins(32);
  const months = bins(12);
  for (let i = 0; i < data.length; i++) {
    const sale = data[i];
    const day = sale.day;
    if (day < start || day >= end || (market >= 0 && market !== sale.market)) continue;
    const group = byproduct ? sale.product : sale.market;
    const quantity = sale.quantity;
    const revenue = sale.price * quantity;
    add(groups[group], quantity, revenue);
    add(months[Math.floor(day / 30)], quantity, revenue);
  }
  return {groups, months};
}

function ranked(groups: Bin[], descending: boolean) {
  return groups.slice().sort((a, b) =>
    (descending ? b.revenue - a.revenue : a.revenue - b.revenue) || a.id - b.id);
}

const BarChart = memo(function BarChart({bins, units}: {bins: Bin[], units: boolean}) {
  const peak = bins.reduce((max, bin) => Math.max(max, units ? bin.units : bin.revenue), 1);
  const bars = bins.map(bin => {
    const height = Math.floor((units ? bin.units : bin.revenue) * 160 / peak);
    return <rect key={bin.id} x={bin.id * 18} y={160 - height} width={16} height={height}/>;
  });
  return <svg width={bins.length * 18} height={160}>{bars}</svg>;
});

const Breakdown = memo(function Breakdown({bins}: {bins: Bin[]}) {
  const rows = bins.map(bin => <tr key={bin.id}>
    <td>{bin.id}</td><td>{bin.orders}</td><td>{bin.units}</td><td>{bin.revenue}</td>
  </tr>);
  return <table><tbody>{rows}</tbody></table>;
});

type AnalyticsProps = {
  data: Sale[], byproduct: boolean, market: number, start: number, end: number,
  descending: boolean, units: boolean,
};

export function Analytics({data, byproduct, market, start, end, descending, units}: AnalyticsProps) {
  const {groups, months} = useMemo(() => aggregate(data, byproduct, market, start, end),
    [data, byproduct, market, start, end]);
  const ordered = useMemo(() => ranked(groups, descending), [groups, descending]);
  return <section>
    <BarChart bins={groups} units={units}/>
    <BarChart bins={months} units={false}/>
    <Breakdown bins={ordered}/>
    <Breakdown bins={months}/>
  </section>;
}
