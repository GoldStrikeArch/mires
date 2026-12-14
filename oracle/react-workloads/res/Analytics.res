type sale = {day: int, market: int, product: int, price: int, quantity: int}
type bin = {id: int, mutable orders: int, mutable units: int, mutable revenue: int}

let bins = count => Array.fromInitializer(~length=count, id => {id, orders: 0, units: 0, revenue: 0})

let add = (bin, quantity, revenue) => {
  bin.orders = bin.orders + 1
  bin.units = bin.units + quantity
  bin.revenue = bin.revenue + revenue
}

let aggregate = (data: array<sale>, byproduct, market, start, end) => {
  let groups = bins(32)
  let months = bins(12)
  for i in 0 to data->Array.length - 1 {
    let sale = data[i]->Option.getOrThrow
    let day = sale.day
    if day >= start && day < end && (market < 0 || market == sale.market) {
      let group = byproduct ? sale.product : sale.market
      let quantity = sale.quantity
      let revenue = sale.price * quantity
      add(groups[group]->Option.getOrThrow, quantity, revenue)
      add(months[day / 30]->Option.getOrThrow, quantity, revenue)
    }
  }
  (groups, months)
}

let ranked = (groups: array<bin>, descending) => {
  let rows = groups->Array.copy
  rows->Array.sort((a, b) => {
    if a.revenue == b.revenue {
      Int.compare(a.id, b.id)
    } else if descending {
      Int.compare(b.revenue, a.revenue)
    } else {
      Int.compare(a.revenue, b.revenue)
    }
  })
  rows
}

module BarChart = {
  @react.component
  let make = (~bins: array<bin>, ~units: bool) => {
    let value = (bin: bin) => units ? bin.units : bin.revenue
    let peak = bins->Array.reduce(1, (peak, bin) => peak > value(bin) ? peak : value(bin))
    let bars = bins->Array.map(bin => {
      let height = value(bin) * 160 / peak
      <rect key={Int.toString(bin.id)} x={Int.toString(bin.id * 18)} y={Int.toString(160 - height)} width="16" height={Int.toString(height)} />
    })
    <svg width={Int.toString(bins->Array.length * 18)} height="160">{React.array(bars)}</svg>
  }
}

module Breakdown = {
  @react.component
  let make = (~bins: array<bin>) => {
    let rows = bins->Array.map(bin => <tr key={Int.toString(bin.id)}>
      <td>{React.int(bin.id)}</td><td>{React.int(bin.orders)}</td>
      <td>{React.int(bin.units)}</td><td>{React.int(bin.revenue)}</td>
    </tr>)
    <table><tbody>{React.array(rows)}</tbody></table>
  }
}

@react.component
let make = (~data: array<sale>, ~byproduct: bool, ~market: int, ~start: int, ~end: int, ~descending: bool, ~units: bool) => {
  let (groups, months) = aggregate(data, byproduct, market, start, end)
  let ordered = ranked(groups, descending)
  <section>
    <BarChart bins=groups units />
    <BarChart bins=months units=false />
    <Breakdown bins=ordered />
    <Breakdown bins=months />
  </section>
}
