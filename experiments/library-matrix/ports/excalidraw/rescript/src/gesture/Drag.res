// element/dragElements.ts without snapping.

let toGrid = (value, gridSize) =>
  switch gridSize {
  | Some(size) => Math.round(value /. size) *. size
  | None => value
  }

/** Moves the elements by an offset from where the gesture found them. */
let move = (scene, elements, originals, {Point.x: x, y}, gridSize) => {
  let placed = elements->Array.filterMap(element =>
    originals->Map.get(element.Element.id)->Option.map(original => (element, original))
  )
  let {Box.minX: minX, minY} = ElementBounds.common(placed->Array.map(((_, original)) => original))
  let dx = toGrid(minX +. x, gridSize) -. minX
  let dy = toGrid(minY +. y, gridSize) -. minY
  placed->Array.forEach(((element, original)) =>
    scene->Scene.mutate(element, {x: original.Element.x +. dx, y: original.y +. dy})
  )
}
