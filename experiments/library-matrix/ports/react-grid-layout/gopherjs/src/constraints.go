package main

import (
	"errors"
	"math"
)

// core/constraints and core/validation.

type constraintContext struct {
	*geometry
	containerHeight func() float64
}

// A constraint limits where an item can be or how large it can become.
type constraint interface {
	constrainPosition(item *layoutItem, at cell, context *constraintContext) cell
	constrainSize(item *layoutItem, size gridSize, h handle, context *constraintContext) gridSize
}

// freePosition and freeSize are the halves of a constraint that change nothing.
type freePosition struct{}
type freeSize struct{}

func (freePosition) constrainPosition(_ *layoutItem, at cell, _ *constraintContext) cell { return at }
func (freeSize) constrainSize(_ *layoutItem, size gridSize, _ handle, _ *constraintContext) gridSize {
	return size
}

// positionWithin and sizeWithin keep items within the columns and a number of rows.
func positionWithin(item *layoutItem, at cell, cols, rows float64) cell {
	return cell{clamp(at.x, 0, max(0, cols-item.w)), clamp(at.y, 0, max(0, rows-item.h))}
}

func sizeWithin(item *layoutItem, size gridSize, h handle, cols, rows float64) gridSize {
	maxW, maxH := cols-item.x, rows-item.y
	if h.isWest() {
		maxW = item.x + item.w
	}
	if h.isNorth() {
		maxH = item.y + item.h
	}
	return gridSize{clamp(size.w, 1, max(1, maxW)), clamp(size.h, 1, max(1, maxH))}
}

type gridBounds struct{}

func (gridBounds) constrainPosition(item *layoutItem, at cell, context *constraintContext) cell {
	return positionWithin(item, at, context.cols, context.maxRows)
}

func (gridBounds) constrainSize(item *layoutItem, size gridSize, h handle, context *constraintContext) gridSize {
	return sizeWithin(item, size, h, context.cols, context.maxRows)
}

type containerBounds struct{}

func (containerBounds) rows(context *constraintContext) float64 {
	if height := context.containerHeight(); height > 0 {
		return math.Floor((height + context.margin.y) / (context.rowHeight + context.margin.y))
	}
	return context.maxRows
}

func (b containerBounds) constrainPosition(item *layoutItem, at cell, context *constraintContext) cell {
	return positionWithin(item, at, context.cols, b.rows(context))
}

func (b containerBounds) constrainSize(item *layoutItem, size gridSize, h handle, context *constraintContext) gridSize {
	return sizeWithin(item, size, h, context.cols, b.rows(context))
}

type minMaxSize struct{ freePosition }

func (minMaxSize) constrainSize(item *layoutItem, size gridSize, _ handle, _ *constraintContext) gridSize {
	return gridSize{
		clamp(size.w, item.limits.minW.or(1), item.limits.maxW.or(infinity)),
		clamp(size.h, item.limits.minH.or(1), item.limits.maxH.or(infinity)),
	}
}

type aspectRatio struct {
	freePosition
	ratio float64
}

func (a aspectRatio) constrainSize(_ *layoutItem, size gridSize, _ handle, context *constraintContext) gridSize {
	colWidth := columnWidth(context.cols, context.containerWidth, context.margin.x, 0)
	pixelHeight := (colWidth*size.w + context.margin.x*max(0, size.w-1)) / a.ratio
	return gridSize{size.w, max(1, round((pixelHeight+context.margin.y)/(context.rowHeight+context.margin.y)))}
}

type snapToGrid struct {
	freeSize
	stepX, stepY float64
}

func newSnapToGrid(stepX, stepY float64) (*snapToGrid, error) {
	if stepX <= 0 || stepY <= 0 {
		return nil, errors.New("snapToGrid: step values must be positive (got stepX=" + number(stepX) + ", stepY=" + number(stepY) + ")")
	}
	return &snapToGrid{stepX: stepX, stepY: stepY}, nil
}

func (s *snapToGrid) constrainPosition(_ *layoutItem, at cell, _ *constraintContext) cell {
	return cell{round(at.x/s.stepX) * s.stepX, round(at.y/s.stepY) * s.stepY}
}

var defaultConstraints = []constraint{gridBounds{}, minMaxSize{}}

// applyPosition applies the constraints of the grid, then those of the item.
func applyPosition(constraints []constraint, item *layoutItem, at cell, context *constraintContext) cell {
	for _, constraint := range constraints {
		at = constraint.constrainPosition(item, at, context)
	}
	for _, constraint := range item.constraints {
		at = constraint.constrainPosition(item, at, context)
	}
	return at
}

func applySize(constraints []constraint, item *layoutItem, size gridSize, h handle, context *constraintContext) gridSize {
	for _, constraint := range constraints {
		size = constraint.constrainSize(item, size, h, context)
	}
	for _, constraint := range item.constraints {
		size = constraint.constrainSize(item, size, h, context)
	}
	return size
}

const maxGridRows = 10000

func bounded(value, lower, upper float64) float64 {
	switch {
	case value == infinity:
		return upper
	case !isFinite(value):
		return lower
	default:
		return max(lower, min(value, upper))
	}
}

func boundLength(value, upper float64) float64 {
	switch {
	case value == infinity:
		return upper
	case !isFinite(value) || value <= 0:
		return 1
	default:
		return min(value, upper)
	}
}

func boundMinimum(l limit, upper float64) limit {
	switch {
	case !l.isSet:
		return l
	case l.value == infinity:
		return limitOf(upper)
	case !isFinite(l.value):
		return limitOf(1)
	default:
		return limitOf(min(l.value, upper))
	}
}

func boundMaximum(l, minimum limit) limit {
	if !l.isSet {
		return l
	}
	raised := l.value
	if lower := minimum.or(0); math.IsNaN(raised) || raised < lower {
		raised = lower
	}
	if raised > 0 {
		return limitOf(raised)
	}
	return limitOf(max(1, minimum.or(1)))
}

func boundLimits(authored *limits, widthLimit, rowLimit float64) *limits {
	minW, minH := boundMinimum(authored.minW, widthLimit), boundMinimum(authored.minH, rowLimit)
	bounded := limits{minW, boundMaximum(authored.maxW, minW), minH, boundMaximum(authored.maxH, minH)}
	if bounded == *authored {
		return authored
	}
	return &bounded
}

// boundLayout is the layout within the bounds of the grid, or the layout itself when it is already.
func boundLayout(l *layout, cols, maxRows float64) *layout {
	widthLimit, rowLimit := 1.0, float64(maxGridRows)
	if isFinite(cols) {
		widthLimit = max(1, cols)
	}
	if isFinite(maxRows) {
		rowLimit = max(1, min(maxGridRows, maxRows))
	}
	output := l
	for n, item := range l.items {
		w, h := boundLength(item.w, widthLimit), boundLength(item.h, rowLimit)
		x, y := bounded(item.x, 0, widthLimit-w), item.y
		if y != infinity {
			y = bounded(y, 0, rowLimit)
		}
		limits := boundLimits(item.limits, widthLimit, rowLimit)
		if x == item.x && y == item.y && w == item.w && h == item.h && limits == item.limits {
			continue
		}
		if output == l {
			output = l.copied()
		}
		within := item.clone()
		within.x, within.y, within.w, within.h, within.limits = x, y, w, h, limits
		output.items[n] = within
	}
	return output
}
