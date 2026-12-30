package main

import (
	"math"
	"slices"

	"github.com/gopherjs/gopherjs/js"
)

// react/utils: comparing layouts and keeping one in step with the grid's children.

func sameUnits(a, b float64) bool { return a == b || math.IsNaN(a) && math.IsNaN(b) }

// sameConstraints compares lists by identity.
func sameConstraints(a, b []constraint) bool {
	return len(a) == len(b) && (len(a) == 0 || &a[0] == &b[0])
}

func sameItem(a, b *layoutItem, ignoreMoved bool) bool {
	return a == b || a.i == b.i && sameUnits(a.x, b.x) && sameUnits(a.y, b.y) && sameUnits(a.w, b.w) &&
		sameUnits(a.h, b.h) && *a.limits == *b.limits && (ignoreMoved || a.moved == b.moved) && a.static == b.static &&
		a.draggable == b.draggable && a.resizable == b.resizable && a.bounded == b.bounded &&
		sameConstraints(a.constraints, b.constraints) && slices.Equal(a.resizeHandles, b.resizeHandles)
}

func sameItems(a, b *layout, ignoreMoved bool) bool {
	if a == b {
		return true
	}
	if len(a.items) != len(b.items) {
		return false
	}
	for n, item := range a.items {
		if !sameItem(item, b.items[n], ignoreMoved) {
			return false
		}
	}
	return true
}

func equalLayout(a, b *layout) bool { return sameItems(a, b, false) }
func sameLayout(a, b *layout) bool  { return sameItems(a, b, true) }

func samePositions(a, b *layout) bool {
	if a == b {
		return true
	}
	if len(a.items) != len(b.items) {
		return false
	}
	for n, p := range a.items {
		q := b.items[n]
		if p.i != q.i || p.x != q.x || p.y != q.y || p.w != q.w || p.h != q.h || p.moved != q.moved || p.static != q.static {
			return false
		}
	}
	return true
}

func sameChildren(a, b *js.Object) bool {
	a, b = children.Call("toArray", a), children.Call("toArray", b)
	if a.Length() != b.Length() {
		return false
	}
	for n := 0; n < a.Length(); n++ {
		if a.Index(n).Get("key").String() != b.Index(n).Get("key").String() {
			return false
		}
	}
	return true
}

func indexByID(l *layout) map[string]*layoutItem {
	index := make(map[string]*layoutItem, len(l.items))
	for _, item := range l.items {
		if index[item.i] == nil {
			index[item.i] = item
		}
	}
	return index
}

// forEachChild visits the elements that have a key, with their data-grid prop.
func forEachChild(list *js.Object, visit func(key string, grid *dataGrid)) {
	children.Call("forEach", list, func(child *js.Object) {
		if !react.Call("isValidElement", child).Bool() || child.Get("key") == nil {
			return
		}
		var grid *dataGrid
		if value := child.Get("props").Get("data-grid"); value != nil && value != js.Undefined {
			grid = &dataGrid{Object: value}
		}
		visit(child.Get("key").String(), grid)
	})
}

// A dataGrid is the data-grid prop of a child: a plain object, as an application would write it.
type dataGrid struct {
	*js.Object
	X float64 `js:"x"`
	Y float64 `js:"y"`
	W float64 `js:"w"`
	H float64 `js:"h"`
}

func (g *dataGrid) limit(name string) limit {
	if value := g.Get(name); value != js.Undefined {
		return limitOf(value.Float())
	}
	return limit{}
}

func (g *dataGrid) limits() *limits {
	return &limits{g.limit("minW"), g.limit("maxW"), g.limit("minH"), g.limit("maxH")}
}

// synchronize gives the items of the initial layout in the order of the children. A child without one
// is placed by its data-grid, or below the others.
func synchronize(initial *layout, list *js.Object, cols, maxRows float64, c *compactor) *layout {
	existing := indexByID(initial)
	l := &layout{}
	forEachChild(list, func(i string, grid *dataGrid) {
		var item *layoutItem
		if found := existing[i]; found != nil {
			item = found.clone()
		} else if grid != nil {
			authored := &layoutItem{i: i, x: grid.X, y: grid.Y, w: grid.W, h: grid.H, limits: grid.limits()}
			item = boundLayout(&layout{items: []*layoutItem{authored}}, cols, maxRows).items[0]
		} else {
			item = &layoutItem{i: i, x: 0, y: bottom(l.items), w: 1, h: 1, limits: noLimits}
		}
		l.items = append(l.items, item)
	})
	return c.compact(correctBounds(l, cols), cols)
}

// rebound is the current layout within new bounds, with the size limits its items were authored with.
func rebound(state, authored *layout, list *js.Object, cols, maxRows float64) *layout {
	fromProps := indexByID(authored)
	fromChildren := map[string]*limits{}
	forEachChild(list, func(key string, grid *dataGrid) {
		if grid != nil {
			fromChildren[key] = grid.limits()
		}
	})
	unbounded := state.copied()
	for n, item := range state.items {
		limits := fromChildren[item.i]
		if found := fromProps[item.i]; found != nil {
			limits = found.limits
		}
		if limits != nil {
			unbounded.items[n] = item.clone()
			unbounded.items[n].limits = limits
		}
	}
	return boundLayout(unbounded, cols, maxRows)
}
