// The rows a write has touched, for a renderer.
type t = {mutable start: int, mutable end: int}

let make = () => {start: 0, end: 0}

let clear = (rows, y) => {
  rows.start = y
  rows.end = y
}

let mark = (rows, y) =>
  if y < rows.start {
    rows.start = y
  } else if y > rows.end {
    rows.end = y
  }

let markRange = (rows, first, last) => {
  rows.start = Math.Int.min(rows.start, Math.Int.min(first, last))
  rows.end = Math.Int.max(rows.end, Math.Int.max(first, last))
}
