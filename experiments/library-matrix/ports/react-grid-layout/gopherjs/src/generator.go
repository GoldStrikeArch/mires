package main

import (
	"math"
	"strconv"

	"github.com/gopherjs/gopherjs/js"
)

// The random tiles of program.mjs and their geometry.

var titles = []string{"Revenue", "Größe", "売上", "Traffic 📈", "Обзор", "Errors & <alerts>", "Latency", "Café"}

// rowsFor is about as many rows as a full grid of these tiles has.
func rowsFor(count, cols int) int { return 1 + count*5/cols }

type generator struct {
	*input
	random mulberry32
}

func (g *generator) pick(n int) int  { return g.random.below(n) }
func (g *generator) channel() string { return strconv.Itoa(g.pick(256)) }
func (g *generator) value() string   { return "Value " + strconv.Itoa(g.pick(1000)) }

func (g *generator) tile(n int) *tileData {
	return &tileData{
		id:    g.Prefix + strconv.Itoa(n),
		title: titles[g.pick(len(titles))] + " " + strconv.Itoa(n),
		text:  g.value(),
		color: "rgb(" + g.channel() + ", " + g.channel() + ", " + g.channel() + ")",
	}
}

func (g *generator) item(i string, cols, rows int) *layoutItem {
	w := min(cols, 1+g.pick(4))
	item := &layoutItem{i: i, w: float64(w), limits: noLimits}
	item.x = float64(g.pick(cols - w + 1))
	item.y = float64(g.pick(rows))
	item.h = float64(1 + g.pick(3))
	item.static = g.pick(100) < g.Statics
	if g.pick(100) < g.Variety {
		g.vary(item)
	}
	if g.Wild {
		g.distort(item, cols)
	}
	if g.Fractions {
		item.x += float64(g.pick(4)) / 4
		item.y += float64(g.pick(4)) / 4
		item.h += float64(g.pick(4)) / 4
	}
	return item
}

func (g *generator) vary(item *layoutItem) {
	switch g.pick(8) {
	case 0:
		item.limits = &limits{minW: limitOf(2), maxW: limitOf(5)}
	case 1:
		item.limits = &limits{minH: limitOf(2), maxH: limitOf(4)}
	case 2:
		item.draggable = disabled
	case 3:
		item.resizable = disabled
	case 4:
		item.resizeHandles = []handle{handleE, handleSW}
	case 5:
		item.constraints = []constraint{&snapToGrid{stepX: 2, stepY: 1}}
	case 6:
		item.bounded = disabled
	default:
		item.static = true
		item.draggable = enabled
	}
}

func (g *generator) distort(item *layoutItem, cols int) {
	changed := *item.limits
	switch g.pick(8) {
	case 0:
		item.x = -3
	case 1:
		item.w = float64(cols + 4)
	case 2:
		item.y = infinity
	case 3:
		item.h = 0
	case 4:
		item.x = math.NaN()
		item.w = math.Inf(-1)
	case 5:
		changed.minW, changed.maxW = limitOf(6), limitOf(3)
	case 6:
		item.y = -2
		changed.maxH = limitOf(0)
	}
	item.limits = &changed
}

func (g *generator) layout(list *tileList, cols int) *layout {
	items := make([]*layoutItem, len(list.tiles))
	for n, tile := range list.tiles {
		items[n] = g.item(tile.id, cols, rowsFor(len(list.tiles), cols))
	}
	return &layout{items: items}
}

// withGrid gives a tile a data-grid prop instead of an item in the layout.
func (g *generator) withGrid(tile *tileData, cols, count int) {
	item := g.item(tile.id, cols, rowsFor(count, cols))
	tile.grid = object.New()
	for name, value := range (js.M{"x": item.x, "y": item.y, "w": item.w, "h": item.h, "minW": 1, "maxW": 6, "maxH": 4}) {
		tile.grid.Set(name, value)
	}
}
