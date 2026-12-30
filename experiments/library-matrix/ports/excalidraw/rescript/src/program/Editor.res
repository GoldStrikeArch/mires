// The pointer and menu actions of the editor over one scene, as in editor.mjs of the reference. Each
// returns the elements it hit or changed.

type t = {
  scene: Scene.t,
  random: Random.t,
  generator: Generator.t,
  spread: float,
  marquee: float,
  moves: int,
  mutable selection: Selection.t,
  mutable groups: int,
}

let hitThreshold = 10.

let select = (editor, elementIds) =>
  editor.selection = Selection.ofElements(elementIds, editor.scene.visible, editor.selection)

let clearSelection = editor => editor->select(dict{})
let selected = editor => editor.scene.visible->Selection.elements(editor.selection.elementIds)
let idsOf = elements =>
  elements->Array.map((element: Element.t) => (element.id, true))->Dict.fromArray

/** The selection, or a click on some element when there is none. */
let grab = editor => {
  if Array.length(selected(editor)) == 0 {
    editor->select(idsOf([editor.random->Random.pick(editor.scene.visible)]))
  }
  selected(editor)
}

/** What pointer down keeps for the length of a gesture. */
let originals = editor => {
  let copies = Map.make()
  editor.scene.visible->Array.forEach(element =>
    copies->Map.set(element.id, Element.deepCopy(element))
  )
  copies
}

let click = editor => {
  let {scene, random, spread} = editor
  let x = Random.next(random) *. spread
  let y = Random.next(random) *. spread
  let point = if random->Random.isOneIn(4) {
    {Point.x: x, y}
  } else {
    let near = random->Random.pick(scene.visible)
    let x = near.x +. (Random.next(random) *. 1.2 -. 0.1) *. near.width
    let y = near.y +. (Random.next(random) *. 1.2 -. 0.1) *. near.height
    {x, y}
  }
  let hits = scene.visible->Array.filter(HitTest.hits(_, point, ~threshold=hitThreshold))
  let target = switch (hits->Array.at(-1), hits->Array.at(-2)) {
  // A hit in the margin of the top element gives way to the one below it.
  | (Some(top), Some(below)) =>
    Some(top->HitTest.hits(point, ~threshold=hitThreshold /. 2.) ? top : below)
  | (top, _) => top
  }
  let extend = random->Random.isOneIn(3)
  switch target {
  | Some(target) =>
    let clicked = idsOf([target])
    editor->select(extend ? Selection.merge(editor.selection.elementIds, clicked) : clicked)
  | None if !extend => clearSelection(editor)
  | None => ()
  }
  hits
}

let marquee = editor => {
  let {scene, random, spread, marquee} = editor
  let x = Random.next(random) *. spread
  let y = Random.next(random) *. spread
  let width = Random.next(random) *. marquee
  let height = Random.next(random) *. marquee
  let box = Element.make(~id="selection", ~kind=Selection, ~x, ~y, ~width, ~height)
  editor->select(idsOf(scene.visible->Selection.inBox(box)))
  selected(editor)
}

let drag = editor => {
  let {scene, random} = editor
  let elements = grab(editor)
  let originals = originals(editor)
  let gridSize = random->Random.isOneIn(4) ? Some(20.) : None
  let offset = ref(Point.origin)
  for _ in 1 to editor.moves {
    let x = offset.contents.x +. (Random.next(random) -. 0.5) *. 80.
    let y = offset.contents.y +. (Random.next(random) -. 0.5) *. 80.
    offset := {x, y}
    scene->Drag.move(elements, originals, offset.contents, gridSize)
  }
  elements
}

let transform = (editor, apply) => {
  let {random} = editor
  let elements = grab(editor)
  let originals = originals(editor)
  let box = ElementBounds.common(elements)
  let center = Point.center(Box.topLeft(box), Box.bottomRight(box))
  let discreteAngle = random->Random.isOneIn(4)
  let fromCenter = random->Random.isOneIn(4)
  let keepRatio = random->Random.isOneIn(3)
  let options = {Transform.discreteAngle, fromCenter, keepRatio}
  for _ in 1 to editor.moves {
    let x = center.x +. (Random.next(random) -. 0.5) *. 600.
    let y = center.y +. (Random.next(random) -. 0.5) *. 600.
    apply(elements, originals, {Point.x, y}, center, options)
  }
  elements
}

let resize = editor => {
  let handle = editor.random->Random.pick([Transform.N, S, E, W, NE, NW, SE, SW])
  editor->transform((elements, originals, pointer, _, options) =>
    editor.scene->Transform.resize(elements, originals, handle, pointer, options)
  )
}

let rotate = editor =>
  editor->transform((elements, originals, pointer, center, options) =>
    editor.scene->Transform.rotate(elements, originals, pointer, center, options)
  )

let isOneGroup = (editor, elements) =>
  switch Selection.selectedGroups(editor.selection) {
  | [groupId] =>
    let members =
      editor.scene.elements
      ->Selection.elementsInGroup(groupId)
      ->Array.map(element => element.id)
      ->Set.fromArray
    elements->Array.every((element: Element.t) => members->Set.has(element.id))
  | _ => false
  }

let group = editor => {
  let {scene} = editor
  let elements = grab(editor)
  if Array.length(elements) < 2 || editor->isOneGroup(elements) {
    []
  } else {
    let groupId = `g${Int.toString(editor.groups)}`
    editor.groups = editor.groups + 1
    let chosen = elements->Array.map(element => element.id)->Set.fromArray
    let grouped = scene.elements->Array.map(element =>
      chosen->Set.has(element.id)
        ? element->Element.with({groupIds: [...element.groupIds, groupId]})
        : element
    )
    // The group takes the place of its highest element.
    let members = grouped->Selection.elementsInGroup(groupId)
    let last = grouped->Array.findLastIndex(Selection.isInGroup(_, groupId))
    let before =
      grouped
      ->Array.slice(~start=0, ~end=last)
      ->Array.filter(element => !(element->Selection.isInGroup(groupId)))
    let reordered = [...before, ...members, ...grouped->Array.slice(~start=last + 1)]
    reordered->Order.syncMoved(Element.toMap(members))
    scene->Scene.replaceAll(reordered)
    editor.selection = Selection.withGroup(editor.selection.elementIds, groupId, scene.visible)
    selected(editor)
  }
}

let ungroup = editor => {
  let {scene, selection} = editor
  if Array.length(Selection.selectedGroups(selection)) == 0 {
    []
  } else {
    let elements = selected(editor)
    scene->Scene.replaceAll(
      scene.elements->Array.map(element => {
        let groupIds =
          element.groupIds->Array.filter(id => !(selection.groupIds->Selection.isIn(id)))
        Array.length(groupIds) == Array.length(element.groupIds)
          ? element
          : element->Element.with({groupIds: groupIds})
      }),
    )
    editor->select(selection.elementIds)
    elements
  }
}

let reorder = editor => {
  let {scene} = editor
  let _ = grab(editor)
  // One step is the common case: it is the one that makes the indices longer.
  let (move, direction) = switch editor.random->Random.below(6) {
  | 0 | 2 => (Zindex.moveByOne, Zindex.Left)
  | 1 | 3 => (Zindex.moveByOne, Right)
  | 4 => (Zindex.moveToEnd, Left)
  | _ => (Zindex.moveToEnd, Right)
  }
  scene->Scene.replaceAll(scene.elements->move(editor.selection.elementIds, direction))
  selected(editor)
}

let create = editor => {
  let {scene} = editor
  let element = Generator.element(editor.generator)
  switch selected(editor)->Array.at(0) {
  // Mostly right below the selection, which makes the indices longer; otherwise on top.
  | Some(above) if !(editor.random->Random.isOneIn(8)) =>
    scene->Scene.insertAt(element, scene->Scene.positionOf(above.id))
  | _ => scene->Scene.insert(element)
  }
  editor->select(idsOf([element]))
  [element]
}

let update = (editor, change) => {
  let {scene, selection} = editor
  scene->Scene.replaceAll(
    scene.elements->Array.map(element =>
      selection.elementIds->Selection.isIn(element.id)
        ? element->Element.with(change(element))
        : element
    ),
  )
}

let restyle = editor => {
  let {random} = editor
  let _ = grab(editor)
  switch random->Random.below(3) {
  | 0 =>
    let backgroundColor = random->Random.pick(Generator.colors)
    editor->update(_ => {backgroundColor: backgroundColor})
  | 1 =>
    let strokeWidth = 1 + random->Random.below(4)
    editor->update(_ => {strokeWidth: strokeWidth})
  | _ =>
    let round = random->Random.isOneIn(2)
    editor->update(element => {
      roundness: round ? Generator.roundnessOf(element.kind) : Sharp,
    })
  }
  selected(editor)
}

let remove = editor => {
  let elements = grab(editor)
  editor->update(_ => {isDeleted: true})
  clearSelection(editor)
  elements
}
