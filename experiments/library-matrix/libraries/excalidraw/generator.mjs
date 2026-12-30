const KINDS = ['rectangle', 'rectangle', 'diamond', 'ellipse', 'line', 'line', 'arrow', 'freedraw']
const STROKES = ['solid', 'dashed', 'dotted']
export const COLORS = ['transparent', '#a5d8ff', '#ffec99', '#b2f2bb80', '#ffffff00']

export const roundnessOf = (type) => ({ type: type === 'rectangle' ? 3 : 2 })

// Makes the elements a person draws: boxes, closed and open lines, arrows and pencil strokes.
export const createGenerator = (lib, random, input) => {
  const pick = (count) => Math.floor(random() * count)
  let created = 0

  const path = (count, reach, closed) => {
    const points = [[0, 0]]
    for (let i = 1; i < count; i++) {
      const [x, y] = points[i - 1]
      points.push([x + (random() - 0.5) * reach, y + (random() - 0.5) * reach])
    }
    if (closed) points.push([0, 0])
    return points
  }

  return () => {
    const type = KINDS[pick(KINDS.length)]
    const base = {
      type,
      id: `${input.prefix}${created++}`,
      x: random() * input.spread,
      y: random() * input.spread,
      angle: pick(3) === 0 ? random() * Math.PI * 2 : 0,
      backgroundColor: COLORS[pick(COLORS.length)],
      strokeWidth: 1 + pick(3),
      strokeStyle: STROKES[pick(STROKES.length)],
      roughness: pick(3),
      roundness: pick(2) === 0 ? roundnessOf(type) : null,
    }
    if (type === 'line') {
      const closed = pick(2) === 0
      const points = path(closed ? 3 + pick(4) : 2 + pick(4), 160, closed)
      return lib.newLinearElement({ ...base, points, polygon: closed, ...lib.getSizeFromPoints(points) })
    }
    if (type === 'arrow') {
      const points = path(2 + pick(3), 240, false)
      return lib.newArrowElement({ ...base, points, endArrowhead: 'arrow', ...lib.getSizeFromPoints(points) })
    }
    if (type === 'freedraw') {
      const points = path(8 + pick(24), 24, pick(2) === 0)
      return lib.newFreeDrawElement({ ...base, points, simulatePressure: true, ...lib.getSizeFromPoints(points) })
    }
    return lib.newElement({ ...base, width: 10 + random() * 190, height: 10 + random() * 190 })
  }
}
