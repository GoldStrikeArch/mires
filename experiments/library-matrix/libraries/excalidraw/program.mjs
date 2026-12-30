import { createEditor } from './editor.mjs'
import { createGenerator } from './generator.mjs'
import { createHistory } from './history.mjs'
import { hashPlacements, hashScene, mulberry32 } from './random.mjs'

// The order of `input.weights`.
const ACTIONS = [
  'click', 'marquee', 'drag', 'resize', 'rotate', 'group', 'ungroup', 'reorder', 'create', 'restyle', 'remove',
  'undo', 'redo',
]
const NEEDS_ELEMENTS = new Set(ACTIONS.slice(0, 8).concat('restyle', 'remove'))
const SELECTS_ONLY = new Set(['click', 'marquee'])

const describe = (element) => {
  const { id, type, x, y, width, height, angle, strokeColor, backgroundColor, fillStyle } = element
  const { strokeWidth, strokeStyle, roughness, opacity, groupIds, index, seed, version, versionNonce } = element
  return {
    id, type, x, y, width, height, angle, strokeColor, backgroundColor, fillStyle,
    strokeWidth, strokeStyle, roughness, opacity, groupIds, index, seed, version, versionNonce,
    roundness: element.roundness ? element.roundness.type : 0,
    isDeleted: element.isDeleted,
    points: element.points ?? [],
  }
}

export const createRun = (lib) => (input) => {
  lib.reseed(input.seed)
  const random = mulberry32(input.seed)
  const newElement = createGenerator(lib, random, input)
  const scene = new lib.Scene()
  scene.replaceAllElements(Array.from({ length: input.shapes }, newElement))
  const history = createHistory(lib, scene)
  history.reset()
  const editor = createEditor(lib, scene, random, input, newElement)

  const total = input.weights.reduce((sum, weight) => sum + weight, 0)
  const nextAction = () => {
    let rest = Math.floor(random() * total)
    let index = 0
    while (rest >= input.weights[index]) rest -= input.weights[index++]
    return ACTIONS[index]
  }

  const perform = (action) => {
    if (NEEDS_ELEMENTS.has(action) && scene.getNonDeletedElements().length === 0) return []
    if (action === 'undo' || action === 'redo') {
      if (!history[action]()) return []
      editor.clearSelection()
      return scene.getNonDeletedElements()
    }
    const elements = editor[action]()
    if (!SELECTS_ONLY.has(action)) history.record()
    return elements
  }

  const counts = []
  const hashes = []
  for (let step = 0; step < input.steps; step++) {
    const elements = perform(nextAction())
    counts.push(elements.length)
    hashes.push(hashPlacements(elements))
  }

  const elements = scene.getElementsIncludingDeleted()
  const result = {
    counts,
    hashes,
    hash: hashScene(elements),
    visible: scene.getNonDeletedElements().length,
    bounds: lib.getCommonBounds(scene.getNonDeletedElements()),
    history: history.depth(),
  }
  if (input.detail) {
    result.elements = elements.map(describe)
    result.selection = editor.selected().map(({ id }) => id)
  }
  return result
}
