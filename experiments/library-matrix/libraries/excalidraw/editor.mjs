import { COLORS, roundnessOf } from './generator.mjs'

const HIT_THRESHOLD = 10
const HANDLES = ['n', 's', 'e', 'w', 'ne', 'nw', 'se', 'sw']

// The pointer and menu actions of the editor over one scene. Each returns the elements it hit or
// changed; the group and delete actions follow excalidraw/actions, which is not in the package.
export const createEditor = (lib, scene, random, input, newElement) => {
  const pick = (count) => Math.floor(random() * count)
  let selectedElementIds = {}
  let selectedGroupIds = {}
  let groups = 0

  const select = (ids) => {
    const next = lib.selectGroupsForSelectedElements(
      { editingGroupId: null, selectedElementIds: ids },
      scene.getNonDeletedElements(),
      { selectedElementIds, selectedGroupIds, editingGroupId: null },
      null,
    )
    selectedElementIds = next.selectedElementIds
    selectedGroupIds = next.selectedGroupIds
  }

  const selected = () => lib.getSelectedElements(scene.getNonDeletedElements(), { selectedElementIds })

  const someElement = () => {
    const elements = scene.getNonDeletedElements()
    return elements[pick(elements.length)]
  }

  // The selection, or a click on some element when there is none.
  const grab = () => {
    if (selected().length === 0) select({ [someElement().id]: true })
    return selected()
  }

  // What pointer down keeps for the length of a gesture.
  const originalElements = () => {
    const originals = new Map()
    for (const element of scene.getNonDeletedElements()) originals.set(element.id, lib.deepCopyElement(element))
    return originals
  }

  const elementAt = (point) => {
    const elementsMap = scene.getNonDeletedElementsMap()
    const hit = (element, threshold) => lib.hitElementItself({ point, element, threshold, elementsMap })
    const hits = scene.getNonDeletedElements().filter((element) => hit(element, HIT_THRESHOLD))
    if (hits.length < 2) return { hits, target: hits[0] }
    // A hit in the margin of the top element gives way to the one below it.
    const top = hits[hits.length - 1]
    return { hits, target: hit(top, HIT_THRESHOLD / 2) ? top : hits[hits.length - 2] }
  }

  const update = (change) => {
    const chosen = selectedElementIds
    scene.replaceAllElements(
      scene.getElementsIncludingDeleted().map((element) => (chosen[element.id] ? change(element) : element)),
    )
  }

  const click = () => {
    let point = [random() * input.spread, random() * input.spread]
    if (pick(4) !== 0) {
      const element = someElement()
      point = [
        element.x + (random() * 1.2 - 0.1) * element.width,
        element.y + (random() * 1.2 - 0.1) * element.height,
      ]
    }
    const { hits, target } = elementAt(point)
    const extend = pick(3) === 0
    if (target) select({ ...(extend ? selectedElementIds : {}), [target.id]: true })
    else if (!extend) select({})
    return hits
  }

  const marquee = () => {
    const box = lib.newElement({
      type: 'selection',
      x: random() * input.spread,
      y: random() * input.spread,
      width: random() * input.marquee,
      height: random() * input.marquee,
    })
    const inside = lib.getElementsWithinSelection(
      scene.getNonDeletedElements(),
      box,
      scene.getNonDeletedElementsMap(),
      false,
    )
    const ids = {}
    for (const element of inside) ids[element.id] = true
    select(ids)
    return selected()
  }

  const drag = () => {
    const elements = grab()
    const pointerDown = { originalElements: originalElements() }
    const grid = pick(4) === 0 ? 20 : null
    const offset = { x: 0, y: 0 }
    for (let move = 0; move < input.moves; move++) {
      offset.x += (random() - 0.5) * 80
      offset.y += (random() - 0.5) * 80
      lib.dragSelectedElements(pointerDown, elements, offset, scene, { x: 0, y: 0 }, grid)
    }
    return elements
  }

  const transform = (handle) => {
    const elements = grab()
    const originals = originalElements()
    const [x1, y1, x2, y2] = lib.getCommonBounds(elements)
    const centerX = (x1 + x2) / 2
    const centerY = (y1 + y2) / 2
    const discreteAngle = pick(4) === 0
    const fromCenter = pick(4) === 0
    const keepRatio = pick(3) === 0
    for (let move = 0; move < input.moves; move++) {
      const pointerX = centerX + (random() - 0.5) * 600
      const pointerY = centerY + (random() - 0.5) * 600
      lib.transformElements(
        originals,
        handle,
        elements,
        scene,
        discreteAngle,
        fromCenter,
        keepRatio,
        pointerX,
        pointerY,
        centerX,
        centerY,
      )
    }
    return elements
  }

  const group = () => {
    const elements = grab()
    if (elements.length < 2) return []
    const groupIds = lib.getSelectedGroupIds({ selectedGroupIds })
    if (groupIds.length === 1) {
      const members = new Set(
        lib.getElementsInGroup(scene.getElementsIncludingDeleted(), groupIds[0]).map(({ id }) => id),
      )
      // Everything selected is already one group.
      if (elements.every(({ id }) => members.has(id))) return []
    }
    const groupId = `g${groups++}`
    const chosen = new Set(elements.map(({ id }) => id))
    const grouped = scene
      .getElementsIncludingDeleted()
      .map((element) =>
        chosen.has(element.id)
          ? lib.newElementWith(element, { groupIds: lib.addToGroup(element.groupIds, groupId, null) })
          : element,
      )
    // The group takes the place of its highest element.
    const members = lib.getElementsInGroup(grouped, groupId)
    const last = grouped.lastIndexOf(members[members.length - 1])
    const before = grouped.slice(0, last).filter((element) => !lib.isElementInGroup(element, groupId))
    const reordered = [...before, ...members, ...grouped.slice(last + 1)]
    lib.syncMovedIndices(reordered, new Map(members.map((element) => [element.id, element])))
    scene.replaceAllElements(reordered)
    const next = lib.selectGroup(
      groupId,
      { selectedElementIds, selectedGroupIds: {}, editingGroupId: null },
      scene.getNonDeletedElements(),
    )
    selectedElementIds = next.selectedElementIds
    selectedGroupIds = next.selectedGroupIds
    return selected()
  }

  const ungroup = () => {
    if (lib.getSelectedGroupIds({ selectedGroupIds }).length === 0) return []
    const elements = selected()
    scene.replaceAllElements(
      scene.getElementsIncludingDeleted().map((element) => {
        const groupIds = lib.removeFromSelectedGroups(element.groupIds, selectedGroupIds)
        return groupIds.length === element.groupIds.length ? element : lib.newElementWith(element, { groupIds })
      }),
    )
    select(selectedElementIds)
    return elements
  }

  const reorder = () => {
    grab()
    const { moveOneLeft, moveOneRight, moveAllLeft, moveAllRight } = lib
    // One step is the common case: it is the one that makes the indices longer.
    const move = [moveOneLeft, moveOneRight, moveOneLeft, moveOneRight, moveAllLeft, moveAllRight][pick(6)]
    scene.replaceAllElements(
      move(scene.getElementsIncludingDeleted(), { selectedElementIds, editingGroupId: null }, scene),
    )
    return selected()
  }

  const create = () => {
    const element = newElement()
    const [above] = selected()
    // Mostly right below the selection, which makes the indices longer; otherwise on top.
    if (above && pick(8) !== 0) scene.insertElementAtIndex(element, scene.getElementIndex(above.id))
    else scene.insertElement(element)
    select({ [element.id]: true })
    return [element]
  }

  const restyle = () => {
    grab()
    const property = pick(3)
    if (property === 0) {
      const backgroundColor = COLORS[pick(COLORS.length)]
      update((element) => lib.newElementWith(element, { backgroundColor }))
    } else if (property === 1) {
      const strokeWidth = 1 + pick(4)
      update((element) => lib.newElementWith(element, { strokeWidth }))
    } else {
      const round = pick(2) === 0
      update((element) => lib.newElementWith(element, { roundness: round ? roundnessOf(element.type) : null }))
    }
    return selected()
  }

  const remove = () => {
    const elements = grab()
    update((element) => lib.newElementWith(element, { isDeleted: true }))
    select({})
    return elements
  }

  return {
    click,
    marquee,
    drag,
    resize: () => transform(HANDLES[pick(HANDLES.length)]),
    rotate: () => transform('rotation'),
    group,
    ungroup,
    reorder,
    create,
    restyle,
    remove,
    clearSelection: () => select({}),
    selected,
  }
}
