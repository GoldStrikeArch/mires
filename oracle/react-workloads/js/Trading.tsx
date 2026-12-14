import {memo, useMemo} from "react";

type Instrument = {
  id: number, sector: number, price: number, open: number, spread: number,
  low: number, high: number, volume: number,
};

type RowProps = {quote: Instrument, selected: boolean, pinned: boolean};
const InstrumentRow = memo(function InstrumentRow({quote: q, selected, pinned}: RowProps) {
  const price = q.price;
  return <tr className={pinned ? "pinned" : selected ? "selected" : "normal"}>
    <td>{q.id}</td><td>{price}</td><td>{price - q.open}</td>
    <td>{price - q.spread}</td><td>{price + q.spread}</td>
    <td>{q.open}</td><td>{q.low}</td><td>{q.high}</td>
    <td>{q.volume}</td><td>{price * q.volume}</td>
  </tr>;
});

function order(data: Instrument[], sectors: number, sorted: boolean, pinned: number) {
  const quotes = data.filter(q => q.sector < sectors);
  if (sorted || pinned >= 0) {
    quotes.sort((a, b) => Number(b.id === pinned) - Number(a.id === pinned)
      || (sorted ? b.price - a.price : 0) || a.id - b.id);
  }
  return quotes;
}

const css = ".quotes{height:576px;overflow:auto;overflow-anchor:none}.quotes>div{position:relative}.quotes table{position:absolute;border-spacing:0;width:100%}.quotes tr{height:24px}.quotes .selected{background:#def}.quotes .pinned{position:sticky;top:0;background:#ffc}";

type TradingProps = {
  data: Instrument[], sectors: number, sorted: boolean, selected: number,
  pinned: number, start: number, count: number,
};

export function Trading({data, sectors, sorted, selected, pinned, start, count}: TradingProps) {
  const quotes = useMemo(() => order(data, sectors, sorted, pinned), [data, sectors, sorted, pinned]);
  const rows = useMemo(() => quotes.slice(start, start + count).map(q =>
    <InstrumentRow key={q.id} quote={q} selected={q.id === selected} pinned={q.id === pinned}/>
  ), [quotes, start, count, selected, pinned]);
  return <section>
    <style>{css}</style>
    <div className="quotes">
      <div style={{height: quotes.length * 24}}>
        <table style={{top: start * 24}}><tbody>{rows}</tbody></table>
      </div>
    </div>
  </section>;
}
