// element/selection.ts and element/groups.ts: which elements and groups are selected.

type t = {elementIds: dict<bool>, groupIds: dict<bool>}

let empty = {elementIds: dict{}, groupIds: dict{}}

let isIn = (ids, id) => ids->Dict.get(id)->Option.getOr(false)

/** The selected ones of `elements`, in their order. */
let elements = (elements, elementIds) =>
  elements->Array.filter((element: Element.t) => elementIds->isIn(element.id))

/** The elements that are completely in the box. */
let inBox = (elements, box: Element.t) => {
  let (outer, _) = ElementBounds.coords(box)
  elements->Array.filter(element => {
    let inner = ElementBounds.get(element)
    outer.minX <= inner.minX &&
    outer.minY <= inner.minY &&
    outer.maxX >= inner.maxX &&
    outer.maxY >= inner.maxY
  })
}

let merge = (a, b) => {
  let merged = Dict.copy(a)
  merged->Dict.assign(b)->ignore
  merged
}

let sameIds = (a, b) => {
  let keys = Dict.keysToArray(a)
  Array.length(keys) == Array.length(Dict.keysToArray(b)) &&
    keys->Array.every(key => a->Dict.get(key) === b->Dict.get(key))
}

let isInGroup = (element: Element.t, groupId) => element.groupIds->Array.includes(groupId)
let elementsInGroup = (elements, groupId) => elements->Array.filter(isInGroup(_, groupId))

let selectedGroups = selection =>
  selection.groupIds
  ->Dict.toArray
  ->Array.filterMap(((groupId, isSelected)) => isSelected ? Some(groupId) : None)

/** Selects these elements, and everything in the outermost groups that they are in. */
let ofElements = (elementIds, visible, previous) => {
  let keep = next => sameIds(previous.elementIds, next) ? previous.elementIds : next
  let selected = elements(visible, elementIds)
  if Array.length(selected) == 0 {
    {elementIds: keep(elementIds), groupIds: dict{}}
  } else {
    let groupIds = dict{}
    selected->Array.forEach(element =>
      element.groupIds->Array.at(-1)->Option.forEach(groupId => groupIds->Dict.set(groupId, true))
    )
    let inGroups = dict{}
    let members: dict<array<string>> = dict{}
    visible->Array.forEach((element: Element.t) =>
      switch element.groupIds->Array.find(isIn(groupIds, _)) {
      | Some(groupId) =>
        inGroups->Dict.set(element.id, true)
        switch members->Dict.get(groupId) {
        | Some(ids) => ids->Array.push(element.id)
        | None => members->Dict.set(groupId, [element.id])
        }
      | None => ()
      }
    )
    members->Dict.forEachWithKey((ids, groupId) =>
      // One element is not a group.
      if Array.length(ids) < 2 && groupIds->isIn(groupId) {
        groupIds->Dict.set(groupId, false)
      }
    )
    {elementIds: keep(merge(elementIds, inGroups)), groupIds}
  }
}

/** `selectGroup`: selects a whole group and nothing else as a group. */
let withGroup = (elementIds, groupId, visible) => {
  let members = dict{}
  visible->Array.forEach((element: Element.t) =>
    if element->isInGroup(groupId) {
      members->Dict.set(element.id, true)
    }
  )
  Array.length(Dict.keysToArray(members)) < 2
    ? {elementIds, groupIds: dict{}}
    : {elementIds: merge(elementIds, members), groupIds: Dict.fromArray([(groupId, true)])}
}
