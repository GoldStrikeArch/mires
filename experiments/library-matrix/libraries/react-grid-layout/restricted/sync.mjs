// src/react/utils: comparing layouts and keeping one in step with the grid's children.
import { React } from '../../../node_modules/react-dom/matrix-entry.mjs'
import { boundLayoutInput } from '../../../node_modules/react-grid-layout/dist/chunk-UACNJJSA.mjs'
import { bottom, cloneLayoutItem, correctBounds } from '../../../node_modules/react-grid-layout/dist/chunk-UV44HGRF.mjs'

const { Children, isValidElement } = React
const hasOwn = (o, key) => Object.prototype.hasOwnProperty.call(o, key)

export const sameCompactor = (a, b) => a === b ||
  (a.type === b.type && a.allowOverlap === b.allowOverlap && a.preventCollision === b.preventCollision && a.compact === b.compact)

export const deepEqual = (a, b) => {
  if (a === b || (a !== a && b !== b)) return true
  if (typeof a !== 'object' || typeof b !== 'object' || !a || !b) return false
  if (Object.prototype.toString.call(a) !== Object.prototype.toString.call(b)) return false
  const keys = Object.keys(a)
  if (keys.length !== Object.keys(b).length) return false
  return keys.every((key) => hasOwn(b, key) && deepEqual(a[key], b[key]))
}
export const sameLayout = (a, b) => a === b ||
  (a.length === b.length && a.every((item, n) => deepEqual({ ...item, moved: false }, { ...b[n], moved: false })))
export const samePositions = (a, b) => {
  if (a === b) return true
  if (a.length !== b.length) return false
  for (let n = 0; n < a.length; n++) {
    const x = a[n]
    const y = b[n]
    if (x.i !== y.i || x.x !== y.x || x.y !== y.y || x.w !== y.w || x.h !== y.h || Boolean(x.moved) !== Boolean(y.moved) || Boolean(x.static) !== Boolean(y.static)) return false
  }
  return true
}
export const childrenEqual = (a, b) => {
  const aArr = Children.toArray(a)
  const bArr = Children.toArray(b)
  return aArr.length === bArr.length && aArr.every((c, n) => c?.key === bArr[n]?.key)
}

export const indexById = (layout) => {
  const map = new Map()
  for (const item of layout) if (!map.has(item.i)) map.set(item.i, item)
  return map
}
const dataGridOf = (child) => child.props['data-grid']
const eachChild = (children, visit) => {
  Children.forEach(children, (child) => {
    if (isValidElement(child) && child.key !== null) visit(String(child.key), child)
  })
}

export const synchronizeLayoutWithChildren = (initial, children, cols, compactor, maxRows) => {
  const existing = indexById(initial)
  const layout = []
  eachChild(children, (i, child) => {
    const found = existing.get(i)
    const raw = found ? undefined : dataGridOf(child)
    const authored = raw && boundLayoutInput([{ x: 0, y: 0, w: 1, h: 1, ...raw, i }], { cols, maxRows }, false)[0]
    if (found) layout.push({ ...cloneLayoutItem(found), i })
    else if (authored) layout.push({ i, x: authored.x, y: authored.y, w: authored.w, h: authored.h, minW: authored.minW, maxW: authored.maxW, minH: authored.minH, maxH: authored.maxH })
    else layout.push({ i, x: 0, y: bottom(layout), w: 1, h: 1 })
  })
  return compactor.compact(correctBounds(layout, { cols }), cols)
}

export const reboundLayout = (state, props, children, cols, maxRows) => {
  const fromProps = indexById(props)
  const fromChildren = new Map()
  eachChild(children, (key, child) => {
    const authored = dataGridOf(child)
    if (authored) fromChildren.set(key, authored)
  })
  const merged = state.map((item) => {
    const authored = fromProps.get(item.i) ?? fromChildren.get(item.i)
    if (!authored) return item
    const { minW, maxW, minH, maxH } = authored
    return { ...item, minW, maxW, minH, maxH }
  })
  return boundLayoutInput(merged, { cols, maxRows }, false)
}
