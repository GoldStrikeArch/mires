// The "variable" list of the TanStack Virtual documentation and its seeded user, after
// libraries/tanstack-virtual/reference.mjs.
package main

import (
	"math"
	"strconv"

	"github.com/gopherjs/gopherjs/js"
)

type mulberry32 struct{ state int32 }

func (g *mulberry32) next() float64 {
	g.state += 0x6d2b79f5
	s := uint32(g.state)
	t := int32(s^s>>15) * int32(1|s)
	t = (t + int32(uint32(t)^uint32(t)>>7)*(61|t)) ^ t
	return float64(uint32(t)^uint32(t)>>14) / 4294967296
}

func (g *mulberry32) int(n int) int { return int(g.next() * float64(n)) }

// mix is `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional. math.Trunc is wrong
// outside the range of int32 in GopherJS.
func mix(hash int32, value float64) int32 {
	sum := float64(hash*31) + value
	if sum < 0 {
		sum = math.Ceil(sum)
	} else {
		sum = math.Floor(sum)
	}
	return int32(sum - 4294967296*math.Floor((sum+2147483648)/4294967296))
}

// pixels prints a length the way JavaScript prints the number.
func pixels(value float64) string { return js.Global.Get("String").Invoke(value).String() + "px" }

type listHandle struct{ current *Virtualizer }

type listProps struct {
	sizes        []float64
	initialCount int
	chunk        int
	height       float64
	overscan     int
	handle       *listHandle
}

func renderRow(item *VirtualItem) *js.Object {
	style := object.New()
	style.Set("position", "absolute")
	style.Set("top", 0)
	style.Set("left", 0)
	style.Set("width", "100%")
	style.Set("height", pixels(item.size))
	style.Set("transform", "translateY("+pixels(item.start)+")")
	class := "even"
	if item.index%2 != 0 {
		class = "odd"
	}
	props := object.New()
	props.Set("className", class)
	props.Set("style", style)
	props.Set("children", "Row "+strconv.Itoa(item.index))
	return runtime.Call("jsx", "div", props, item.index)
}

func renderList(p *listProps) *js.Object {
	chunk := p.chunk
	parentRef := react.Call("useRef", nil)
	counter := react.Call("useState", func() int { return p.initialCount })
	setCount := counter.Index(1)
	v := useVirtualizer(&config{
		count:            counter.Index(0).Int(),
		getScrollElement: func() *js.Object { return parentRef.Get("current") },
		estimateSize:     func(index int) float64 { return p.sizes[index] },
		overscan:         &p.overscan,
	}, hookOptions{useFlushSync: true})
	v.shouldAdjustScrollPositionOnItemSizeChange = func(*VirtualItem, float64, *Virtualizer) bool { return false }
	p.handle.current = v

	button := object.New()
	button.Set("type", "button")
	button.Set("onClick", func() {
		setCount.Invoke(func(value int) int { return value + chunk })
	})
	button.Set("children", "Load more")

	sizerStyle := object.New()
	sizerStyle.Set("height", pixels(v.getTotalSize()))
	sizerStyle.Set("width", "100%")
	sizerStyle.Set("position", "relative")
	items := v.getVirtualItems()
	rows := array.New(len(items))
	for k, item := range items {
		rows.SetIndex(k, renderRow(item))
	}
	sizer := object.New()
	sizer.Set("style", sizerStyle)
	sizer.Set("children", rows)

	style := object.New()
	style.Set("height", pixels(p.height))
	style.Set("width", "400px")
	style.Set("overflow", "auto")
	scroller := object.New()
	scroller.Set("ref", parentRef)
	scroller.Set("className", "list")
	scroller.Set("style", style)
	scroller.Set("children", runtime.Call("jsx", "div", sizer))

	app := object.New()
	app.Set("className", "app")
	app.Set("children",
		array.Call("of", runtime.Call("jsx", "button", button), runtime.Call("jsx", "div", scroller)))
	return runtime.Call("jsxs", "div", app)
}

// user drives the page. Its steps are methods and not closures of run for the reason at rectReader.
type user struct {
	random   *mulberry32
	height   float64
	chunk    int
	sizes    []float64
	button   *js.Object
	scroller *js.Object
	v        *Virtualizer
	hash     int32
	rendered int
	rows     int
}

func (u *user) look() {
	items := u.v.getVirtualItems()
	u.rendered += len(items)
	for _, item := range items {
		u.hash = mix(mix(mix(u.hash, float64(item.index)), item.start), item.size)
	}
}

func (u *user) scrollTo(top float64) {
	u.scroller.Set("scrollTop", top)
	u.scroller.Call("dispatchEvent", js.Global.Get("Event").New("scroll"))
	u.look()
}

func (u *user) resizeRows() {
	items := u.v.getVirtualItems()
	u.resizeBatch(items, 1+u.random.int(6))
	u.look()
}

// Keep the callback outside resizeRows. Both getVirtualItems and resizeItem call
// the estimator and GopherJS emits nested, identically named labels otherwise.
func (u *user) resizeBatch(items []*VirtualItem, changes int) {
	flushSync(func() {
		for ; changes > 0; changes-- {
			index := items[u.random.int(len(items))].index
			u.v.resizeItem(index, float64(24+u.random.int(120)))
		}
	})
}

func (u *user) step(op int) {
	random, v := u.random, u.v
	switch {
	case op < 35:
		reach := v.getTotalSize() - u.height - 8
		u.scrollTo(8 + math.Floor(random.next()*reach))
	case op < 65:
		sign := -1
		if random.int(2) == 0 {
			sign = 1
		}
		for ticks := 4 + random.int(8); ticks > 0; ticks-- {
			top := u.scroller.Get("scrollTop").Float()
			u.scrollTo(top + float64(sign*(8+random.int(120))))
		}
	case op < 85:
		u.resizeRows()
	case op < 95:
		index := random.int(u.rows)
		offset, a, ok := v.getOffsetForIndex(index, align(random.int(4)))
		if !ok {
			panic("no rows to scroll to")
		}
		u.hash = mix(u.hash, float64(len(a.String())))
		u.scrollTo(math.Floor(offset))
	case op < 98:
		if u.rows < len(u.sizes) {
			u.rows += u.chunk
			flushSync(func() { u.button.Call("click") })
			u.look()
		}
	default:
		flushSync(v.measure)
		u.look()
	}
}

func run(input *js.Object) js.S {
	seed, count, chunk := int32(input.Get("seed").Int()), input.Get("count").Int(), input.Get("chunk").Int()
	height, detail := input.Get("height").Float(), input.Get("detail").Bool()
	random, content := &mulberry32{seed}, &mulberry32{seed + int32(input.Get("salt").Int())}
	sizes := make([]float64, count+chunk*input.Get("grows").Int())
	for i := range sizes {
		sizes[i] = 24 + math.Floor(content.next()*57)
	}
	handle := &listHandle{}
	host := document.Call("createElement", "div")
	document.Get("body").Call("appendChild", host)
	root := client.Call("createRoot", host)
	defer func() {
		flushSync(func() { root.Call("unmount") })
		host.Call("remove")
	}()
	flushSync(func() {
		props := &listProps{sizes, count, chunk, height, input.Get("overscan").Int(), handle}
		root.Call("render", runtime.Call("jsx", renderList, js.MakeWrapper(props)))
	})
	out := js.S{}
	v, scroller := handle.current, host.Call("querySelector", ".list")
	u := &user{random: random, height: height, chunk: chunk, sizes: sizes, button: host.Call("querySelector", "button"),
		scroller: scroller, v: v, rows: count}
	u.look()
	if detail {
		out = append(out, host.Get("innerHTML"))
	}
	steps := input.Get("steps").Int()
	for step := 0; step < steps; step++ {
		op := random.int(100)
		u.step(op)
		if detail || step%50 == 49 {
			items := v.getVirtualItems()
			out = append(out, js.S{op, u.rows, items[0].index, items[len(items)-1].index, v.getTotalSize(), v.scrollOffset,
				scroller.Get("scrollTop"), u.hash})
		}
		if detail {
			out = append(out, host.Get("innerHTML"))
		}
	}
	return append(out, js.S{u.rendered, u.hash})
}

func main() { js.Module.Get("exports").Set("run", run) }
