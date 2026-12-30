package main

import (
	"strings"

	"github.com/gopherjs/gopherjs/js"
)

// The user of program.mjs: random drags, resizes and edits through DOM events.

type input struct {
	*js.Object
	Seed        uint32     `js:"seed"`
	Salt        uint32     `js:"salt"`
	Tiles       int        `js:"tiles"`
	Columns     []int      `js:"columns"`
	Width       int        `js:"width"`
	RowHeight   float64    `js:"rowHeight"`
	Margin      *js.Object `js:"margin"`
	Padding     *js.Object `js:"padding"`
	Height      *js.Object `js:"height"`
	Compactors  []string   `js:"compactors"`
	Constraints string     `js:"constraints"`
	Step        float64    `js:"step"`
	Strategy    string     `js:"strategy"`
	RTL         bool       `js:"rtl"`
	Bounded     bool       `js:"bounded"`
	Scroll      bool       `js:"scroll"`
	Handles     int        `js:"handles"`
	Statics     int        `js:"statics"`
	Variety     int        `js:"variety"`
	Wild        bool       `js:"wild"`
	Fractions   bool       `js:"fractions"`
	Prefix      string     `js:"prefix"`
	Ticks       int        `js:"ticks"`
	Reach       int        `js:"reach"`
	Steps       int        `js:"steps"`
	Script      []string   `js:"script"`
	Stride      int        `js:"stride"`
	Detail      bool       `js:"detail"`
}

var (
	arrowKeys  = []string{"ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"}
	allHandles = []handle{handleSE, handleSW, handleNE, handleNW, handleS, handleN, handleE, handleW}
)

func compactorNamed(name string) *compactor {
	if name == "default" {
		return nil
	}
	kind := compactNone
	switch axis, _, _ := strings.Cut(name, "-"); axis {
	case "vertical":
		kind = compactVertical
	case "horizontal":
		kind = compactHorizontal
	}
	return newCompactor(kind, strings.HasSuffix(name, "-overlap"), strings.HasSuffix(name, "-fixed"))
}

func constraintsNamed(name string, step float64) ([]constraint, error) {
	switch name {
	case "snap":
		snap, err := newSnapToGrid(step, 1)
		return []constraint{gridBounds{}, minMaxSize{}, snap}, err
	case "aspect":
		return []constraint{gridBounds{}, minMaxSize{}, aspectRatio{ratio: 4.0 / 3}}, nil
	case "container":
		return []constraint{containerBounds{}, minMaxSize{}}, nil
	default:
		return defaultConstraints, nil
	}
}

// countingStrategy counts how often an item is styled: once per item render and once per painted
// pointer move.
func countingStrategy(name string, count *counters) *positionStrategy {
	strategy := transformStrategy()
	switch name {
	case "absolute":
		strategy = absoluteStrategy()
	case "scaled":
		strategy = scaledStrategy(0.5)
	}
	calcStyle := strategy.calcStyle
	strategy.calcStyle = func(r rect) *js.Object {
		count.styled++
		return calcStyle(r)
	}
	return strategy
}

func spacingOf(values *js.Object) *spacing {
	return &spacing{x: values.Index(0).Float(), y: values.Index(1).Float()}
}

type session struct {
	*input
	random    mulberry32
	generator *generator
	hash      hash
	count     *counters
	nextTile  int
	cols      int
	mode      int
	out       js.S
	app       *ref[appState]
	pulse     *ref[func()]
	host      *js.Object
}

func newSession(in *input) *session {
	return &session{
		input:     in,
		random:    mulberry32{in.Seed},
		generator: &generator{in, mulberry32{in.Seed + in.Salt}},
		count:     &counters{},
		nextTile:  in.Tiles,
		cols:      in.Columns[0],
		app:       &ref[appState]{},
		pulse:     &ref[func()]{},
		host:      document.Call("createElement", "div"),
	}
}

func (s *session) listen(kind int) gridGestureFunc {
	return func(l *layout, before, after *layoutItem, p *placeholder, _ gesture) {
		s.count.events++
		s.hash.add(kind)
		s.hash.add(len(l.items))
		s.hash.addItem(before)
		s.hash.addItem(after)
		s.hash.addPlaceholder(p)
	}
}

func (s *session) setup(constraints []constraint) *setup {
	tiles := &tileList{tiles: make([]*tileData, s.Tiles)}
	for n := range tiles.tiles {
		tiles.tiles[n] = s.generator.tile(n)
	}
	style := object.New()
	style.Set("position", "relative")
	if s.Height != nil {
		style.Set("height", px(s.Height.Float()))
	}
	grid := &gridConfig{rowHeight: limitOf(s.RowHeight), margin: spacingOf(s.Margin)}
	if s.Padding != nil {
		grid.containerPadding = spacingOf(s.Padding)
	}
	if s.RTL {
		grid.direction = rtl
	}
	return &setup{
		tiles:     tiles,
		layout:    s.generator.layout(tiles, s.cols),
		cols:      float64(s.cols),
		width:     float64(s.Width),
		compactor: compactorNamed(s.Compactors[0]),
		count:     s.count,
		grid: gridLayoutProps{
			grid:        grid,
			drag:        &dragConfig{bounded: overrideOf(s.Bounded)},
			resize:      &resizeConfig{handles: allHandles[:s.Handles]},
			strategy:    countingStrategy(s.Strategy, s.count),
			constraints: constraints,
			autoSize:    s.Height == nil,
			className:   "dashboard",
			style:       style,
			handlers: &gridHandlers{
				onDragStart:   s.listen(1),
				onDrag:        s.listen(2),
				onDragStop:    s.listen(3),
				onResizeStart: s.listen(4),
				onResize:      s.listen(5),
				onResizeStop:  s.listen(6),
			},
		},
	}
}

func (s *session) run(constraints []constraint) js.S {
	overflow, scale := "visible", ""
	if s.Scroll {
		overflow = "auto"
	}
	if s.Strategy == "scaled" {
		scale = "; transform: scale(0.5); transform-origin: 0px 0px"
	}
	content := object.New()
	content.Set("children", js.S{
		jsx(dashboard, propsOf(&dashboardProps{s.setup(constraints), s.app})),
		jsx(pulse, propsOf(&pulseProps{s.pulse})),
	})
	s.host.Get("style").Set("cssText", "position: absolute; left: 0px; top: 0px; white-space: nowrap; overflow: "+overflow+scale)
	body().Call("appendChild", s.host)
	root := client.Call("createRoot", s.host)
	defer func() {
		flushSync(func() { root.Call("unmount") })
		s.host.Call("remove")
	}()
	flushSync(func() { root.Call("render", jsxs(fragment, content)) })
	s.settle()
	s.look("mount")
	for n := 0; n < s.Steps; n++ {
		op := s.Script[n%len(s.Script)]
		s.step(op)
		s.look(op)
	}
	return s.out
}

func (s *session) grid() *js.Object { return s.host.Get("firstElementChild") }

func (s *session) settle() {
	for n := 0; n < 2; n++ {
		flushSync(func() { s.pulse.current() })
	}
}

func (s *session) edit(change func()) {
	flushSync(change)
	s.settle()
}

func (s *session) look(op string) {
	tiles, l := s.app.current.tiles.tiles, s.app.current.layout
	s.hash.addLayout(l)
	items := s.grid().Get("children")
	for n := 0; n < items.Length(); n += s.Stride {
		s.hash.addText(cssText(items.Index(n)))
	}
	s.out = append(s.out, js.S{
		op, len(tiles), len(l.items), items.Length(), s.grid().Get("style").Get("height"),
		s.count.tiles, s.count.styled, s.count.changes, s.count.events, int(s.hash),
	})
	if s.Detail {
		s.out = append(s.out, s.host.Get("innerHTML"))
	}
}

func send(target *js.Object, kind string, x, y float64) {
	init := js.M{"bubbles": true, "cancelable": true, "button": 0, "clientX": x, "clientY": y}
	flushSync(func() { target.Call("dispatchEvent", js.Global.Get("MouseEvent").New(kind, init)) })
}

// gesture presses at a point of the target, moves the pointer in one general direction and releases it.
func (s *session) gesture(tile, target *js.Object, across, down float64) {
	rect := rectOf(target)
	x, y := round(rect.Left+rect.Width*across), round(rect.Top+rect.Height*down)
	velocityX := s.random.below(2*s.Reach+1) - s.Reach
	velocityY := s.random.below(2*s.Reach+1) - s.Reach
	send(target, "mousedown", x, y)
	for n := 0; n < s.Ticks; n++ {
		x += float64(velocityX + s.random.below(9) - 4)
		y += float64(velocityY + s.random.below(9) - 4)
		send(target, "mousemove", x, y)
		s.hash.addText(cssText(tile))
		s.hash.addText(cssText(s.grid().Get("lastElementChild")))
	}
	send(target, "mouseup", x, y)
	s.settle()
}

func (s *session) randomNode(nodes *js.Object) *js.Object {
	return nodes.Index(s.random.below(nodes.Length()))
}
func (s *session) randomTile() *js.Object { return s.randomNode(s.grid().Get("children")) }

func (s *session) randomHandle(tile *js.Object) *js.Object {
	handles := tile.Call("querySelectorAll", ".react-resizable-handle")
	if handles.Length() == 0 {
		return nil
	}
	return s.randomNode(handles)
}

func (s *session) step(op string) {
	app := s.app.current
	switch op {
	case "add":
		s.add(app)
	case "static":
		if len(app.layout.items) > 0 {
			i := app.layout.items[s.random.below(len(app.layout.items))].i
			s.edit(func() { app.setLayout.update(func(current *layout) *layout { return toggleStatic(current, i) }) })
		}
	case "load":
		s.edit(func() { app.setLayout.to(s.generator.layout(app.tiles, s.cols)) })
	case "cols":
		s.cols = s.Columns[s.random.below(len(s.Columns))]
		s.edit(func() { app.setCols(float64(s.cols)) })
	case "width":
		width := s.Width - 40*s.random.below(6)
		s.edit(func() { app.setWidth(float64(width)) })
	case "compactor":
		s.mode = (s.mode + 1) % len(s.Compactors)
		s.edit(func() { app.setCompactor.to(compactorNamed(s.Compactors[s.mode])) })
	default:
		if len(app.tiles.tiles) > 0 {
			s.stepTile(op, app)
		}
	}
}

// stepTile does what needs a tile.
func (s *session) stepTile(op string, app appState) {
	switch op {
	case "drag":
		tile := s.randomTile()
		across, down := s.random.next(), s.random.next()
		s.gesture(tile, tile.Get("firstElementChild"), across, down)
	case "resize":
		tile := s.randomTile()
		if target := s.randomHandle(tile); target != nil {
			s.gesture(tile, target, 0.5, 0.5)
		}
	case "key":
		if target := s.randomHandle(s.randomTile()); target != nil {
			init := js.M{"bubbles": true, "cancelable": true, "key": arrowKeys[s.random.below(len(arrowKeys))]}
			s.edit(func() { target.Call("dispatchEvent", js.Global.Get("KeyboardEvent").New("keydown", init)) })
		}
	case "remove":
		id := app.tiles.tiles[s.random.below(len(app.tiles.tiles))].id
		s.edit(func() {
			app.setTiles.update(func(current *tileList) *tileList {
				next := &tileList{}
				for _, tile := range current.tiles {
					if tile.id != id {
						next.tiles = append(next.tiles, tile)
					}
				}
				return next
			})
		})
	case "rename":
		id := app.tiles.tiles[s.random.below(len(app.tiles.tiles))].id
		text := s.generator.value()
		s.edit(func() {
			app.setTiles.update(func(current *tileList) *tileList {
				next := &tileList{tiles: append([]*tileData(nil), current.tiles...)}
				for n, tile := range next.tiles {
					if tile.id == id {
						renamed := *tile
						renamed.text = text
						next.tiles[n] = &renamed
					}
				}
				return next
			})
		})
	}
}

func toggleStatic(l *layout, i string) *layout {
	next := l.copied()
	for n, item := range next.items {
		if item.i == i {
			next.items[n] = item.clone()
			next.items[n].static = !item.static
		}
	}
	return next
}

func (s *session) add(app appState) {
	tile := s.generator.tile(s.nextTile)
	s.nextTile++
	kind := s.random.below(3)
	if kind == 1 {
		s.generator.withGrid(tile, s.cols, len(app.tiles.tiles))
	}
	s.edit(func() {
		app.setTiles.update(func(current *tileList) *tileList {
			return &tileList{tiles: append(append([]*tileData(nil), current.tiles...), tile)}
		})
		if kind == 2 {
			app.setLayout.update(func(current *layout) *layout {
				item := s.generator.item(tile.id, s.cols, 1)
				item.x, item.y = 0, infinity
				next := current.copied()
				next.items = append(next.items, item)
				return next
			})
		}
	})
}

func run(in *input) js.S {
	constraints, err := constraintsNamed(in.Constraints, in.Step)
	if err != nil {
		return js.S{js.S{"error", err.Error()}}
	}
	return newSession(in).run(constraints)
}

func main() { js.Module.Get("exports").Set("run", run) }
