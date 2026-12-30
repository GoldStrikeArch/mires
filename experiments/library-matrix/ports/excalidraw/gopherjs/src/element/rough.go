package element

import (
	"math"

	"matrix/excalidraw/src/geometry"
)

// The parts of roughjs 4.6 that the package gets curve geometry from: the paths of lines, polygons and
// curves with their solid fill.

// pathOp is one of moveTo, lineTo and curveTo.
type pathOp interface {
	transform(f func(geometry.Point) geometry.Point) pathOp
}

type (
	moveTo  struct{ point geometry.Point }
	lineTo  struct{ point geometry.Point }
	curveTo struct{ control1, control2, end geometry.Point }
)

func (op moveTo) transform(f func(geometry.Point) geometry.Point) pathOp { return moveTo{f(op.point)} }
func (op lineTo) transform(f func(geometry.Point) geometry.Point) pathOp { return lineTo{f(op.point)} }
func (op curveTo) transform(f func(geometry.Point) geometry.Point) pathOp {
	return curveTo{f(op.control1), f(op.control2), f(op.end)}
}

type opSet struct {
	isFill bool
	ops    []pathOp
}

const (
	maxRandomnessOffset    = 2
	bowing                 = 1
	curveTightness         = 0
	fillShapeRoughnessGain = 0.8
)

type roughOptions struct {
	seed             int
	roughness        float64
	multiStroke      bool
	preserveVertices bool
	fill             bool
	random           *seededRandom
}

func (o *roughOptions) offset(x, gain float64) float64 {
	return o.roughness * gain * (o.random.next()*(x - -x) + -x)
}

func (o *roughOptions) jitter(p geometry.Point, reach float64) geometry.Point {
	return geometry.Point{X: p.X + o.offset(reach, 1), Y: p.Y + o.offset(reach, 1)}
}

func (o *roughOptions) linearPath(points []geometry.Point) []opSet {
	return []opSet{{ops: o.linearOps(points, false)}}
}

func (o *roughOptions) polygon(points []geometry.Point) []opSet {
	outline := opSet{ops: o.linearOps(points, true)}
	if !o.fill {
		return []opSet{outline}
	}
	return []opSet{{isFill: true, ops: o.solidFill(points)}, outline}
}

func (o *roughOptions) curve(points []geometry.Point) []opSet {
	outline := opSet{ops: o.curveOps(points)}
	if !o.fill || len(points) < 3 {
		return []opSet{outline}
	}
	smooth := *o
	smooth.multiStroke = false
	if smooth.roughness != 0 {
		smooth.roughness += fillShapeRoughnessGain
	}
	return []opSet{{isFill: true, ops: mergeShape(smooth.curveOps(points))}, outline}
}

func (o *roughOptions) line(a, b geometry.Point, isOverlay bool) []pathOp {
	lengthSquared := math.Pow(a.X-b.X, 2) + math.Pow(a.Y-b.Y, 2)
	length := math.Sqrt(lengthSquared)
	gain := -0.0016668*length + 1.233334
	if length < 200 {
		gain = 1
	} else if length > 500 {
		gain = 0.4
	}
	reach := float64(maxRandomnessOffset)
	if maxRandomnessOffset*maxRandomnessOffset*100 > lengthSquared {
		reach = length / 10
	}
	if isOverlay {
		reach /= 2
	}
	jitter := func() float64 { return o.offset(reach, gain) }
	vertexJitter := func() float64 {
		if o.preserveVertices {
			return 0
		}
		return jitter()
	}
	diverge := 0.2 + o.random.next()*0.2
	bendX := o.offset(bowing*maxRandomnessOffset*(b.Y-a.Y)/200, gain)
	bendY := o.offset(bowing*maxRandomnessOffset*(a.X-b.X)/200, gain)
	start := geometry.Point{X: a.X + vertexJitter(), Y: a.Y + vertexJitter()}
	control1 := geometry.Point{
		X: bendX + a.X + (b.X-a.X)*diverge + jitter(),
		Y: bendY + a.Y + (b.Y-a.Y)*diverge + jitter(),
	}
	control2 := geometry.Point{
		X: bendX + a.X + 2*(b.X-a.X)*diverge + jitter(),
		Y: bendY + a.Y + 2*(b.Y-a.Y)*diverge + jitter(),
	}
	end := geometry.Point{X: b.X + vertexJitter(), Y: b.Y + vertexJitter()}
	return []pathOp{moveTo{start}, curveTo{control1, control2, end}}
}

func (o *roughOptions) doubleLine(a, b geometry.Point) []pathOp {
	ops := o.line(a, b, false)
	if o.multiStroke {
		ops = append(ops, o.line(a, b, true)...)
	}
	return ops
}

func (o *roughOptions) linearOps(points []geometry.Point, isClosed bool) []pathOp {
	var ops []pathOp
	for i := 0; i < len(points)-1; i++ {
		ops = append(ops, o.doubleLine(points[i], points[i+1])...)
	}
	if isClosed && len(points) > 2 {
		ops = append(ops, o.doubleLine(points[len(points)-1], points[0])...)
	}
	return ops
}

func (o *roughOptions) curveOps(points []geometry.Point) []pathOp {
	ops := o.curveWithOffset(points, 1*(1+o.roughness*0.2))
	if o.multiStroke {
		second := *o
		second.seed++
		second.random = &seededRandom{int32(second.seed)}
		ops = append(ops, second.curveWithOffset(points, 1.5*(1+o.roughness*0.22))...)
	}
	return ops
}

func (o *roughOptions) curveWithOffset(points []geometry.Point, reach float64) []pathOp {
	spline := []geometry.Point{o.jitter(points[0], reach), o.jitter(points[0], reach)}
	for i := 1; i < len(points); i++ {
		spline = append(spline, o.jitter(points[i], reach))
		if i == len(points)-1 {
			spline = append(spline, o.jitter(points[i], reach))
		}
	}
	return splineOps(spline)
}

func (o *roughOptions) solidFill(points []geometry.Point) []pathOp {
	var ops []pathOp
	for i, point := range points {
		corner := o.jitter(point, maxRandomnessOffset)
		if i == 0 {
			ops = append(ops, moveTo{corner})
		} else {
			ops = append(ops, lineTo{corner})
		}
	}
	return ops
}

// splineOps returns a curve through all but the first and the last point.
func splineOps(points []geometry.Point) []pathOp {
	const s = 1 - curveTightness
	ops := []pathOp{moveTo{points[1]}}
	for i := 1; i+2 < len(points); i++ {
		previous, point, next, afterNext := points[i-1], points[i], points[i+1], points[i+2]
		control1 := geometry.Point{
			X: point.X + (s*next.X-s*previous.X)/6,
			Y: point.Y + (s*next.Y-s*previous.Y)/6,
		}
		control2 := geometry.Point{
			X: next.X + (s*point.X-s*afterNext.X)/6,
			Y: next.Y + (s*point.Y-s*afterNext.Y)/6,
		}
		ops = append(ops, curveTo{control1, control2, next})
	}
	return ops
}

func mergeShape(ops []pathOp) []pathOp {
	var merged []pathOp
	for i, op := range ops {
		if _, isMove := op.(moveTo); i == 0 || !isMove {
			merged = append(merged, op)
		}
	}
	return merged
}

// outlineOps returns the outline of a drawing.
func outlineOps(sets []opSet) []pathOp {
	for _, set := range sets {
		if !set.isFill {
			return set.ops
		}
	}
	return nil
}
