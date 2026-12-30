package main

import "github.com/gopherjs/gopherjs/js"

// The application of program.mjs: random tiles in a controlled gridLayout.

type tileData struct {
	id, title, text, color string
	grid                   *js.Object // the data-grid prop, or nil
}

type tileList struct {
	tiles []*tileData
	id    identity
}

func (l *tileList) js() *js.Object { return l.id.of(l) }

// counters are what the rows report: tile renders, styled items, layout changes and gesture events.
type counters struct{ tiles, styled, changes, events int }

type setup struct {
	tiles     *tileList
	layout    *layout
	cols      float64
	width     float64
	compactor *compactor
	count     *counters
	grid      gridLayoutProps // what does not change
}

// appState is the state of the latest render, for the user that the program plays.
type appState struct {
	tiles        *tileList
	layout       *layout
	setTiles     setter[*tileList]
	setLayout    setter[*layout]
	setCols      func(cols float64)
	setWidth     func(width float64)
	setCompactor setter[*compactor]
}

type tileProps struct {
	tile  *tileData
	count *counters
}

var tile = component(func(props *tileProps) *js.Object {
	props.count.tiles++
	title, text, content := object.New(), object.New(), object.New()
	title.Set("children", props.tile.title)
	text.Set("children", props.tile.text)
	content.Set("children", js.S{jsx("h3", title), jsx("p", text)})
	return jsxs(fragment, content)
})

func (s *setup) tileElement(data *tileData) *js.Object {
	style := object.New()
	style.Set("backgroundColor", data.color)
	props := object.New()
	props.Set("className", "tile")
	props.Set("style", style)
	if data.grid != nil {
		props.Set("data-grid", data.grid)
	}
	props.Set("children", jsx(tile, propsOf(&tileProps{data, s.count})))
	return jsxKeyed("div", props, data.id)
}

type dashboardProps struct {
	setup *setup
	app   *ref[appState]
}

var dashboard = component(func(props *dashboardProps) *js.Object {
	s := props.setup
	tiles, setTiles := useState(func() *tileList { return s.tiles })
	l, setLayout := useState(func() *layout { return s.layout })
	cols, setCols := useNumber(s.cols)
	width, setWidth := useNumber(s.width)
	compactor, setCompactor := useState(func() *compactor { return s.compactor })
	props.app.current = appState{tiles, l, setTiles, setLayout, setCols, setWidth, setCompactor}
	config := useMemo(func() *gridConfig {
		config := *s.grid.grid
		config.cols, config.id = limitOf(cols), identity{}
		return &config
	}, cols)
	onLayoutChange := useCallback(layoutFunc(func(next *layout) {
		s.count.changes++
		setLayout.to(next)
	}))
	elements := useMemo(func() *js.Object {
		elements := make(js.S, len(tiles.tiles))
		for n, data := range tiles.tiles {
			elements[n] = s.tileElement(data)
		}
		return object.Invoke(elements)
	}, tiles.js())
	grid := s.grid
	grid.layout, grid.width, grid.grid, grid.compactor = l, width, config, compactor
	grid.onLayoutChange, grid.children = onLayoutChange, elements
	return jsx(gridLayout, propsOf(&grid))
})

type pulseProps struct{ pulse *ref[func()] }

// pulse is an update that takes the ones waiting from passive effects along.
var pulse = component(func(props *pulseProps) *js.Object {
	set := react.Call("useState", 0).Index(1)
	props.pulse.current = func() { set.Invoke(func(count int) int { return count + 1 }) }
	return nil
})
