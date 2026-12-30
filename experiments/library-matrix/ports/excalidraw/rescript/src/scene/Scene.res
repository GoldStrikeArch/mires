// element/Scene.ts: the elements in their z-order, deleted ones included, and the maps over them.

type t = {
  mutable elements: array<Element.t>,
  byId: Map.t<string, Element.t>,
  mutable visible: array<Element.t>,
  mutable visibleById: Map.t<string, Element.t>,
  /** A new number after every change. */
  mutable nonce: int,
}

let triggerUpdate = scene => scene.nonce = Seeded.integer()

let replaceAll = (scene, elements) => {
  Order.syncInvalid(elements)
  scene.elements = elements
  scene.byId->Map.clear
  elements->Array.forEach(element => scene.byId->Map.set(element.Element.id, element))
  let visible = []
  let visibleById = Map.make()
  elements->Array.forEach(element =>
    if !element.isDeleted {
      visible->Array.push(element)
      visibleById->Map.set(element.id, element)
    }
  )
  scene.visible = visible
  scene.visibleById = visibleById
  triggerUpdate(scene)
}

let make = elements => {
  let scene = {elements: [], byId: Map.make(), visible: [], visibleById: Map.make(), nonce: 0}
  replaceAll(scene, elements)
  scene
}

let insertAt = (scene, element, position) => {
  let elements = [
    ...scene.elements->Array.slice(~start=0, ~end=position),
    element,
    ...scene.elements->Array.slice(~start=position),
  ]
  elements->Order.syncMoved(Element.toMap([element]))
  replaceAll(scene, elements)
}

let insert = (scene, element) => insertAt(scene, element, Array.length(scene.elements))

let positionOf = (scene, id) => scene.elements->Array.findIndex(element => element.id == id)

let mutate = (scene, element: Element.t, update) => {
  let version = element.version
  Element.mutate(element, update)
  if scene.byId->Map.has(element.id) && element.version != version {
    triggerUpdate(scene)
  }
}
