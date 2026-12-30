// react/components/edgeScroll: scrolls the ancestors while the pointer stays near their edges.
open Page

type t = {feed: (float, float) => unit, stop: unit => unit}
type horizontal = {element: element, isRtl: bool}

let threshold = 50.
let stepSize = 12.
let scrolls = overflow => overflow === "auto" || overflow === "scroll"

let axisStep = (pointer, start, end, scroll, minScroll, maxScroll) =>
  if pointer < start +. threshold && scroll > minScroll {
    -.stepSize
  } else if pointer > end -. threshold && scroll < maxScroll {
    stepSize
  } else {
    0.
  }

let make = node => {
  let sideways = []
  let upright = []
  let rec collect = element => {
    let {overflowX, overflowY, direction} = getComputedStyle(element)
    if scrolls(overflowX) {
      sideways->Array.push({element, isRtl: direction === "rtl"})
    }
    if scrolls(overflowY) {
      upright->Array.push(element)
    }
    element->parentElement->Null.forEach(collect)
  }
  collect(node)
  let frame = ref(None)
  let lastX = ref(0.)
  let lastY = ref(0.)
  let running = ref(false)
  let rec step = () => {
    let x = sideways->Array.find(({element}) => element->scrollWidth > element->clientWidth)
    let y = upright->Array.find(element => element->scrollHeight > element->clientHeight)
    y->Option.forEach(element => {
      let {top, bottom} = rectOf(element)
      let range = element->scrollHeight -. element->clientHeight
      let dy = axisStep(lastY.contents, top, bottom, element->scrollTop, 0., range)
      if dy !== 0. {
        element->setScrollTop(element->scrollTop +. dy)
      }
    })
    x->Option.forEach(({element, isRtl}) => {
      let {left, right} = rectOf(element)
      let range = element->scrollWidth -. element->clientWidth
      let (low, high) = isRtl ? (-.range, 0.) : (0., range)
      let dx = axisStep(lastX.contents, left, right, element->scrollLeft, low, high)
      if dx !== 0. {
        element->setScrollLeft(element->scrollLeft +. dx)
      }
    })
    if running.contents {
      frame := Some(requestAnimationFrame(step))
    }
  }
  {
    feed: (x, y) => {
      lastX := x
      lastY := y
      if !running.contents && sideways->Array.length + upright->Array.length > 0 {
        running := true
        frame := Some(requestAnimationFrame(step))
      }
    },
    stop: () => {
      running := false
      frame.contents->Option.forEach(cancelAnimationFrame)
      frame := None
    },
  }
}
