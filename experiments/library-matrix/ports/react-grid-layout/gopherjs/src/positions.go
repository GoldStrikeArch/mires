package main

import "github.com/gopherjs/gopherjs/js"

// core/calculate and core/position: between grid units and pixels.

func clamp(value, lower, upper float64) float64 { return max(min(value, upper), lower) }

// round is JavaScript's rounding: halves go up, not away from zero.
func round(value float64) float64 { return js.Global.Get("Math").Call("round", value).Float() }

func columnWidth(cols, containerWidth, margin, padding float64) float64 {
	return (containerWidth - margin*(cols-1) - padding*2) / cols
}

func unitsToPixels(units, unitSize, margin float64) float64 {
	if !isFinite(units) {
		return units
	}
	return round(unitSize*units + max(0, units-1)*margin)
}

func (g *geometry) colWidth() float64 {
	return columnWidth(g.cols, g.containerWidth, g.margin.x, g.containerPadding.x)
}

// restingRect is where an item is while nothing moves it. A gap between neighbours is always one
// margin wide, whatever the rounding.
func (g *geometry) restingRect(at cell, size gridSize) rect {
	colWidth := g.colWidth()
	top := round((g.rowHeight+g.margin.y)*at.y + g.containerPadding.y)
	left := round((colWidth+g.margin.x)*at.x + g.containerPadding.x)
	width := span(at.x, left, size.w, colWidth, g.margin.x, g.containerPadding.x)
	height := span(at.y, top, size.h, g.rowHeight, g.margin.y, g.containerPadding.y)
	if g.direction == rtl {
		left = round(g.containerWidth) - left - width
	}
	return rect{left, top, width, height}
}

func span(units, start, length, unitSize, margin, padding float64) float64 {
	size := unitsToPixels(length, unitSize, margin)
	if !isFinite(length) {
		return size
	}
	if gap := round((unitSize+margin)*(units+length)+padding) - start - size; gap != margin {
		return size + (gap - margin)
	}
	return size
}

func (g *geometry) extentOf(size gridSize) extent {
	return extent{unitsToPixels(size.w, g.colWidth(), g.margin.x), unitsToPixels(size.h, g.rowHeight, g.margin.y)}
}

// draggedRect is the rect of an item that follows the pointer.
func (g *geometry) draggedRect(at point, size gridSize) rect {
	extent := g.extentOf(size)
	return rect{round(at.left), round(at.top), extent.width, extent.height}
}

func (g *geometry) cellAt(at point, w float64) cell {
	colWidth := g.colWidth()
	left := at.left
	if g.direction == rtl {
		left = g.containerWidth - at.left - unitsToPixels(w, colWidth, g.margin.x)
	}
	return cell{
		round((left - g.containerPadding.x) / (colWidth + g.margin.x)),
		round((at.top - g.containerPadding.y) / (g.rowHeight + g.margin.y)),
	}
}

func (g *geometry) sizeOf(r rect) gridSize {
	return gridSize{
		max(1, round((r.width+g.margin.x)/(g.colWidth()+g.margin.x))),
		max(1, round((r.height+g.margin.y)/(g.rowHeight+g.margin.y))),
	}
}

func (r rect) rounded() rect {
	return rect{round(r.left), round(r.top), round(r.width), round(r.height)}
}

func resizeInDirection(h handle, current rect, size extent, containerWidth float64) rect {
	next := rect{current.left, current.top, size.width, size.height}
	switch {
	case h.isEast():
		if current.left+next.width > containerWidth {
			next.width = current.width
		}
		next.left = max(0, next.left)
	case h.isWest():
		right := current.left + current.width
		next.left = right - next.width
		if next.left < 0 {
			next.left = 0
			next.width = right
		}
		next.top = max(0, next.top)
	}
	if h.isNorth() {
		next.top = current.top - (next.height - current.height)
	}
	if h.isNorth() || h.isSouth() {
		if next.top < 0 {
			next.height = current.height
		}
		next.top = max(0, next.top)
	}
	return next
}

type positionType uint8

const (
	positionTransform positionType = iota
	positionAbsolute
)

type positionStrategy struct {
	kind             positionType
	scale            float64
	calcStyle        func(r rect) *js.Object
	calcDragPosition func(client, offset point) point // nil for the default
}

func px(value float64) string { return number(value) + "px" }

func transformStyle(r rect) *js.Object {
	translate := "translate(" + px(r.left) + "," + px(r.top) + ")"
	style := object.New()
	style.Set("transform", translate)
	style.Set("WebkitTransform", translate)
	style.Set("MozTransform", translate)
	style.Set("msTransform", translate)
	style.Set("OTransform", translate)
	style.Set("width", px(r.width))
	style.Set("height", px(r.height))
	style.Set("position", "absolute")
	return style
}

func topLeftStyle(r rect) *js.Object {
	style := object.New()
	style.Set("top", px(r.top))
	style.Set("left", px(r.left))
	style.Set("width", px(r.width))
	style.Set("height", px(r.height))
	style.Set("position", "absolute")
	return style
}

func transformStrategy() *positionStrategy {
	return &positionStrategy{kind: positionTransform, scale: 1, calcStyle: transformStyle}
}

func absoluteStrategy() *positionStrategy {
	return &positionStrategy{kind: positionAbsolute, scale: 1, calcStyle: topLeftStyle}
}

func scaledStrategy(scale float64) *positionStrategy {
	return &positionStrategy{
		kind:      positionTransform,
		scale:     scale,
		calcStyle: transformStyle,
		calcDragPosition: func(client, offset point) point {
			return point{(client.left - offset.left) / scale, (client.top - offset.top) / scale}
		},
	}
}
