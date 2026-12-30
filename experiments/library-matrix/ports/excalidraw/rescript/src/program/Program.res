// The seeded program of libraries/excalidraw/program.mjs.

/** One input of the corpus. */
type input = {
  seed: int,
  shapes: int,
  steps: int,
  spread: float,
  marquee: float,
  moves: int,
  prefix: string,
  weights: array<int>,
  detail: bool,
}

type described = {
  id: string,
  @as("type") kind: Element.kind,
  x: float,
  y: float,
  width: float,
  height: float,
  angle: float,
  strokeColor: string,
  backgroundColor: string,
  fillStyle: string,
  strokeWidth: int,
  strokeStyle: Element.strokeStyle,
  roughness: int,
  opacity: int,
  groupIds: array<string>,
  index: string,
  seed: int,
  version: int,
  versionNonce: int,
  roundness: Element.roundness,
  isDeleted: bool,
  points: array<(float, float)>,
}

type output = {
  counts: array<int>,
  hashes: array<int>,
  hash: int,
  visible: int,
  bounds: (float, float, float, float),
  history: (int, int),
  elements?: array<described>,
  selection?: array<string>,
}

type action =
  | Click
  | Marquee
  | Drag
  | Resize
  | Rotate
  | Group
  | Ungroup
  | Reorder
  | Create
  | Restyle
  | Remove
  | Undo
  | Redo

/** In the order of the weights. */
let actions = [
  Click,
  Marquee,
  Drag,
  Resize,
  Rotate,
  Group,
  Ungroup,
  Reorder,
  Create,
  Restyle,
  Remove,
  Undo,
  Redo,
]

let nextAction = (random, weights, total) => {
  let rec choose = (rest, i) => {
    let weight = weights->Array.getUnsafe(i)
    rest >= weight ? choose(rest - weight, i + 1) : actions->Array.getUnsafe(i)
  }
  choose(random->Random.below(total), 0)
}

let travel = (editor, moved) =>
  if moved {
    Editor.clearSelection(editor)
    editor.scene.visible
  } else {
    []
  }

let perform = (action, editor, history) => {
  let recorded = elements => {
    History.record(history)
    elements
  }
  let isEmpty = Array.length(editor.Editor.scene.visible) == 0
  switch action {
  | Undo => editor->travel(History.undo(history))
  | Redo => editor->travel(History.redo(history))
  | Create => Editor.create(editor)->recorded
  | _ if isEmpty => []
  | Click => Editor.click(editor)
  | Marquee => Editor.marquee(editor)
  | Drag => Editor.drag(editor)->recorded
  | Resize => Editor.resize(editor)->recorded
  | Rotate => Editor.rotate(editor)->recorded
  | Group => Editor.group(editor)->recorded
  | Ungroup => Editor.ungroup(editor)->recorded
  | Reorder => Editor.reorder(editor)->recorded
  | Restyle => Editor.restyle(editor)->recorded
  | Remove => Editor.remove(editor)->recorded
  }
}

let describe = (element: Element.t) => {
  id: element.id,
  kind: element.kind,
  x: element.x,
  y: element.y,
  width: element.width,
  height: element.height,
  angle: element.angle,
  strokeColor: element.strokeColor,
  backgroundColor: element.backgroundColor,
  fillStyle: element.fillStyle,
  strokeWidth: element.strokeWidth,
  strokeStyle: element.strokeStyle,
  roughness: element.roughness,
  opacity: element.opacity,
  groupIds: element.groupIds,
  index: element.index->Option.getOr(""),
  seed: element.seed,
  version: element.version,
  versionNonce: element.versionNonce,
  roundness: element.roundness,
  isDeleted: element.isDeleted,
  points: element.points->Array.map(({x, y}) => (x, y)),
}

let run = (input: input) => {
  Seeded.reseed(input.seed)
  let {spread, marquee, moves, prefix, weights} = input
  let random = Random.make(input.seed)
  let generator = Generator.make(random, ~prefix, ~spread)
  let scene = Scene.make(
    Array.fromInitializer(~length=input.shapes, _ => Generator.element(generator)),
  )
  let history = History.make(scene)
  let editor = {
    Editor.scene,
    random,
    generator,
    spread,
    marquee,
    moves,
    selection: Selection.empty,
    groups: 0,
  }
  let total = weights->Array.reduce(0, (sum, weight) => sum + weight)
  let counts = []
  let hashes = []
  for _ in 1 to input.steps {
    let elements = nextAction(random, weights, total)->perform(editor, history)
    counts->Array.push(Array.length(elements))
    hashes->Array.push(Hash.placements(elements))
  }
  let {elements, visible} = scene
  let {Box.minX: minX, minY, maxX, maxY} = ElementBounds.common(visible)
  let output = {
    counts,
    hashes,
    hash: Hash.scene(elements),
    visible: Array.length(visible),
    bounds: (minX, minY, maxX, maxY),
    history: (Array.length(history.undoStack), Array.length(history.redoStack)),
  }
  if input.detail {
    // One at a time: the order of the keys is part of the result.
    let output = {...output, elements: elements->Array.map(describe)}
    {...output, selection: Editor.selected(editor)->Array.map(element => element.id)}
  } else {
    output
  }
}
