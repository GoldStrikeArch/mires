type instrument = {
  id: int, sector: int, price: int, @as("open") open_: int, spread: int,
  low: int, high: int, volume: int,
}

module InstrumentRow = {
  @react.component
  let make = (~quote: instrument, ~selected: bool, ~pinned: bool) => {
    let q = quote
    let price = q.price
    <tr className={pinned ? "pinned" : selected ? "selected" : "normal"}>
      <td>{React.int(q.id)}</td><td>{React.int(price)}</td><td>{React.int(price - q.open_)}</td>
      <td>{React.int(price - q.spread)}</td><td>{React.int(price + q.spread)}</td>
      <td>{React.int(q.open_)}</td><td>{React.int(q.low)}</td><td>{React.int(q.high)}</td>
      <td>{React.int(q.volume)}</td><td>{React.int(price * q.volume)}</td>
    </tr>
  }
}

let order = (data: array<instrument>, sectors, sorted, pinned) => {
  let quotes = data->Array.filter(q => q.sector < sectors)
  if sorted || pinned >= 0 {
    quotes->Array.sort((a, b) => {
      let pinOrder = Bool.compare(b.id == pinned, a.id == pinned)
      if (a.id == pinned) != (b.id == pinned) {
        pinOrder
      } else if sorted && a.price != b.price {
        Int.compare(b.price, a.price)
      } else {
        Int.compare(a.id, b.id)
      }
    })
  }
  quotes
}

let css = ".quotes{height:576px;overflow:auto;overflow-anchor:none}.quotes>div{position:relative}.quotes table{position:absolute;border-spacing:0;width:100%}.quotes tr{height:24px}.quotes .selected{background:#def}.quotes .pinned{position:sticky;top:0;background:#ffc}"
let pixels = n => Int.toString(n * 24) ++ "px"

@react.component
let make = (~data: array<instrument>, ~sectors: int, ~sorted: bool, ~selected: int, ~pinned: int, ~start: int, ~count: int) => {
  let quotes = order(data, sectors, sorted, pinned)
  let rows = quotes->Array.slice(~start, ~end=start + count)->Array.map(q =>
    <InstrumentRow key={Int.toString(q.id)} quote=q selected={q.id == selected} pinned={q.id == pinned} />
  )
  <section>
    <style>{React.string(css)}</style>
    <div className="quotes">
      <div style={{height: pixels(quotes->Array.length)}}>
        <table style={{top: pixels(start)}}><tbody>{React.array(rows)}</tbody></table>
      </div>
    </div>
  </section>
}
