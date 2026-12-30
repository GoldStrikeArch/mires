// The DOM as the port sees it.
type element = Dom.element
type nodeList
type event

@val @scope("document") external createElement: string => element = "createElement"
@val @scope("document") external body: element = "body"
@val @scope("document") @return(nullable)
external activeElement: option<element> = "activeElement"
@val @scope("document") @return(nullable)
external getElementById: string => option<element> = "getElementById"

@send external appendChild: (element, element) => unit = "appendChild"
@send external remove: element => unit = "remove"
@send @return(nullable)
external querySelector: (element, string) => option<element> = "querySelector"
@send external querySelectorAll: (element, string) => nodeList = "querySelectorAll"
@val @scope("Array") external toArray: nodeList => array<element> = "from"
@send @return(nullable) external closest: (element, string) => option<element> = "closest"
@send external matches: (element, string) => bool = "matches"
@get @return(nullable) external parentElement: element => option<element> = "parentElement"
@get @return(nullable) external firstChild: element => option<element> = "firstChild"
@get @return(nullable) external nextSibling: element => option<element> = "nextElementSibling"
@get @return(nullable) external previousSibling: element => option<element> = "previousElementSibling"
@send @return(nullable) external getAttribute: (element, string) => option<string> = "getAttribute"
@send external setAttribute: (element, string, string) => unit = "setAttribute"
@send external hasAttribute: (element, string) => bool = "hasAttribute"
@get external id: element => string = "id"
@get external hidden: element => bool = "hidden"
@get external textContent: element => string = "textContent"
@get external innerHTML: element => string = "innerHTML"
@get external offsetHeight: element => int = "offsetHeight"
@get external scrollTop: element => float = "scrollTop"
@set @scope("style") external setCssText: (element, string) => unit = "cssText"
@send @scope("style") external setProperty: (element, string, string) => unit = "setProperty"
@send external focus: element => unit = "focus"
@send external scrollIntoView: (element, {"block": string}) => unit = "scrollIntoView"
let scrollToNearest = element => element->scrollIntoView({"block": "nearest"})

@get external inputValue: element => string = "value"
@send external setRangeText: (element, string, int, int, string) => unit = "setRangeText"

type observer
@new external resizeObserver: (unit => unit) => observer = "ResizeObserver"
@send external observe: (observer, element) => unit = "observe"
@send external unobserve: (observer, element) => unit = "unobserve"
type frame
@val external requestAnimationFrame: (unit => unit) => frame = "requestAnimationFrame"
@val external cancelAnimationFrame: option<frame> => unit = "cancelAnimationFrame"

type eventInit = {
  bubbles?: bool,
  cancelable?: bool,
  key?: string,
  ctrlKey?: bool,
  altKey?: bool,
  metaKey?: bool,
  isComposing?: bool,
}
@new external event: (string, eventInit) => event = "Event"
@new external mouseEvent: (string, eventInit) => event = "MouseEvent"
@new external pointerEvent: (string, eventInit) => event = "PointerEvent"
@new external keyboardEvent: (string, eventInit) => event = "KeyboardEvent"
@send external dispatchEvent: (element, event) => bool = "dispatchEvent"
@send external addEventListener: (element, string, unit => unit) => unit = "addEventListener"
@send external removeEventListener: (element, string, unit => unit) => unit = "removeEventListener"

// React's keyboard event.
type keyEvent = {
  key: string,
  keyCode: int,
  ctrlKey: bool,
  altKey: bool,
  metaKey: bool,
  defaultPrevented: bool,
}
@get @scope("nativeEvent") external isComposing: keyEvent => bool = "isComposing"
@send external preventDefault: keyEvent => unit = "preventDefault"

type changeEvent = {target: element}
