let calculate = (inputs: array<int>, rate) => {
  let cells = inputs->Array.copy
  let total = ref(0)
  for i in 1 to 49 {
    let parent = i == 1 ? 0 : cells[49 + i / 2]->Option.getOrThrow
    let value = parent + inputs[i]->Option.getOrThrow * rate
    cells->Array.push(value)
    total := total.contents + value
  }
  cells->Array.push(total.contents)
  cells
}

module SheetRow = {
  @react.component
  let make = (~inputs: array<int>, ~rate: int, ~left: int) => {
    let values = calculate(inputs, rate)
    let cells = values->Array.mapWithIndex((value, i) => {
      let selected = left <= i && i < left + 12
      <td key={Int.toString(i)} className={selected ? "selected" : "normal"}>{React.int(value)}</td>
    })
    <tr>{React.array(cells)}</tr>
  }
}

@react.component
let make = (~data: array<array<int>>, ~rate: int, ~top: int, ~left: int) => {
  let rows = data->Array.mapWithIndex((inputs, i) => {
    let selected = top <= i && i < top + 8
    <SheetRow key={Int.toString(i)} inputs rate left={selected ? left : -12} />
  })
  <table><tbody>{React.array(rows)}</tbody></table>
}
