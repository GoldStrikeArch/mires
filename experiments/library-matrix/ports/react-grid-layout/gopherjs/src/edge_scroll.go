package main

import "github.com/gopherjs/gopherjs/js"

// react/components/edgeScroll.

const (
	edgeThreshold = 50
	edgeStep      = 12
)

type sidewaysScroller struct {
	element *js.Object
	isRTL   bool
}

// An edgeScroll scrolls the ancestors while the pointer stays near their edges.
type edgeScroll struct {
	sideways     []sidewaysScroller
	upright      []*js.Object
	frame        *js.Object
	lastX, lastY float64
	isRunning    bool
}

func scrolls(overflow string) bool { return overflow == "auto" || overflow == "scroll" }

func newEdgeScroll(node *js.Object) *edgeScroll {
	s := &edgeScroll{}
	for element := node; element != nil; element = element.Get("parentElement") {
		style := window.Call("getComputedStyle", element)
		if scrolls(style.Get("overflowX").String()) {
			s.sideways = append(s.sideways, sidewaysScroller{element, style.Get("direction").String() == "rtl"})
		}
		if scrolls(style.Get("overflowY").String()) {
			s.upright = append(s.upright, element)
		}
	}
	return s
}

func axisStep(pointer, start, end, scroll, least, most float64) float64 {
	if pointer < start+edgeThreshold && scroll > least {
		return -edgeStep
	}
	if pointer > end-edgeThreshold && scroll < most {
		return edgeStep
	}
	return 0
}

func (s *edgeScroll) firstUpright() *js.Object {
	for _, element := range s.upright {
		if element.Get("scrollHeight").Float() > element.Get("clientHeight").Float() {
			return element
		}
	}
	return nil
}

func (s *edgeScroll) firstSideways() *sidewaysScroller {
	for n, it := range s.sideways {
		if it.element.Get("scrollWidth").Float() > it.element.Get("clientWidth").Float() {
			return &s.sideways[n]
		}
	}
	return nil
}

func (s *edgeScroll) step() {
	x, y := s.firstSideways(), s.firstUpright()
	if y != nil {
		rect := rectOf(y)
		top, room := y.Get("scrollTop").Float(), y.Get("scrollHeight").Float()-y.Get("clientHeight").Float()
		if dy := axisStep(s.lastY, rect.Top, rect.Bottom, top, 0, room); dy != 0 {
			y.Set("scrollTop", top+dy)
		}
	}
	if x != nil {
		rect := rectOf(x.element)
		left, room := x.element.Get("scrollLeft").Float(), x.element.Get("scrollWidth").Float()-x.element.Get("clientWidth").Float()
		least, most := 0.0, room
		if x.isRTL {
			least, most = -room, 0
		}
		if dx := axisStep(s.lastX, rect.Left, rect.Right, left, least, most); dx != 0 {
			x.element.Set("scrollLeft", left+dx)
		}
	}
	if s.isRunning {
		s.frame = window.Call("requestAnimationFrame", s.step)
	}
}

func (s *edgeScroll) feed(x, y float64) {
	s.lastX, s.lastY = x, y
	if s.isRunning || len(s.sideways)+len(s.upright) == 0 {
		return
	}
	s.isRunning = true
	s.frame = window.Call("requestAnimationFrame", s.step)
}

func (s *edgeScroll) stop() {
	s.isRunning = false
	if s.frame != nil {
		window.Call("cancelAnimationFrame", s.frame)
	}
	s.frame = nil
}
