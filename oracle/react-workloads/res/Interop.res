type orders
type options
module Grid = {
  @module("@bench/widgets") @react.component
  external make: (~data: orders, ~selected: int, ~pick: int => unit) => React.element = "Grid"
}
module Switcher = {
  @module("@bench/widgets") @react.component
  external make: (~selected: int, ~pick: int => unit) => React.element = "Switcher"
}
module Details = {
  @module("@bench/widgets") @react.component
  external make: (~selected: int, ~options: options) => React.element = "Details"
}
module Trend = {
  @module("@bench/widgets") @react.component
  external make: (~data: orders, ~options: options) => React.element = "Trend"
}

@react.component
let make = (~data: orders, ~options: options, ~tick: int) => {
  let (selected, setSelected) = React.useState(() => 0)
  let pick = id => setSelected(_ => id)
  <section>
    <output>{React.int(tick)}</output>
    <Switcher selected pick />
    <Details selected options />
    <Grid data selected pick />
    <Trend data options />
  </section>
}
