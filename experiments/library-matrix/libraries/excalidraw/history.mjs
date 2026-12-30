// Undo and redo over the package's element deltas. The class that does this in the editor
// (excalidraw/history.ts) is not part of the package; this follows its record and perform.
const HISTORY_OPTIONS = { excludedProperties: new Set(['version', 'versionNonce']) }

export const createHistory = (lib, scene) => {
  const undoStack = []
  const redoStack = []
  let snapshot = lib.StoreSnapshot.empty()

  const capture = (elements) => snapshot.maybeClone(lib.CaptureUpdateAction.IMMEDIATELY, elements, undefined)

  const travel = (from, to) => {
    let delta = from.pop()
    if (!delta) return false
    let elements = scene.getElementsMapIncludingDeleted()
    while (delta) {
      const [nextElements, visible] = delta.applyTo(elements, snapshot.elements, HISTORY_OPTIONS)
      const nextSnapshot = capture(nextElements)
      const latest = delta.applyLatestChanges(snapshot.elements, nextSnapshot.elements)
      to.push((latest.isEmpty() ? delta : latest).inverse())
      elements = nextElements
      snapshot = nextSnapshot
      if (visible) break
      delta = from.pop()
    }
    scene.replaceAllElements(elements)
    return true
  }

  return {
    // What the store does with a change that must not be undoable: the first scene.
    reset() {
      snapshot = capture(scene.getElementsMapIncludingDeleted())
    },
    record() {
      const next = capture(scene.getElementsMapIncludingDeleted())
      if (next === snapshot) return
      const delta = lib.ElementsDelta.calculate(snapshot.elements, next.elements)
      snapshot = next
      if (delta.isEmpty()) return
      undoStack.push(delta.inverse())
      redoStack.length = 0
    },
    undo: () => travel(undoStack, redoStack),
    redo: () => travel(redoStack, undoStack),
    depth: () => [undoStack.length, redoStack.length],
  }
}
