// A running hash of the scene.

let mix = (hash, value) => Math.Int.imul(hash, 31) + value

let string = (hash, text) => {
  let hash = ref(hash)
  for i in 0 to String.length(text) - 1 {
    hash := mix(hash.contents, text->String.charCodeAt(i)->Option.getOr(0))
  }
  hash.contents
}

let number = (hash, value) => mix(hash, Float.toInt(Math.floor(value *. 256.)))

let placement = (hash, element: Element.t) =>
  hash
  ->string(element.id)
  ->number(element.x)
  ->number(element.y)
  ->number(element.width)
  ->number(element.height)
  ->number(element.angle)
  ->mix(element.version)

let placements = elements => elements->Array.reduce(17, placement)

let scene = elements =>
  elements->Array.reduce(17, (hash, element: Element.t) => {
    let hash =
      hash
      ->placement(element)
      ->string(element.index->Option.getOr(""))
      ->mix(element.versionNonce)
      ->mix(element.isDeleted ? 1 : 0)
      ->mix(element.strokeWidth)
      ->mix((element.roundness :> int))
      ->string(element.backgroundColor)
    let hash = element.groupIds->Array.reduce(hash, string)
    element.points->Array.reduce(hash, (hash, {x, y}) => hash->number(x)->number(y))
  })
