// The browser API the virtualizer and the driver use.
type window
type resizeObserver
type timer

@val @scope("document") external createElement: string => Dom.element = "createElement"
@val @scope("document") external body: Dom.element = "body"
@send external appendChild: (Dom.element, Dom.element) => unit = "appendChild"
@send external remove: Dom.element => unit = "remove"
@send external click: Dom.element => unit = "click"
@send external querySelector: (Dom.element, string) => Dom.element = "querySelector"
@get external innerHTML: Dom.element => string = "innerHTML"

@get external clientWidth: Dom.element => float = "clientWidth"
@get external clientHeight: Dom.element => float = "clientHeight"
@get external scrollHeight: Dom.element => float = "scrollHeight"
@get external scrollTop: Dom.element => float = "scrollTop"
@set external setScrollTop: (Dom.element, float) => unit = "scrollTop"
type scrollOptions = {top: float, behavior: option<string>}
@send external scrollTo: (Dom.element, scrollOptions) => unit = "scrollTo"

@get external ownerDocument: Dom.element => Dom.document = "ownerDocument"
@get external defaultView: Dom.document => window = "defaultView"
@send external setTimeout: (window, unit => unit, int) => timer = "setTimeout"
@send external clearTimeout: (window, option<timer>) => unit = "clearTimeout"

@new external event: string => Dom.event = "Event"
@send external dispatchEvent: (Dom.element, Dom.event) => unit = "dispatchEvent"
type listenerOptions = {capture?: bool, passive: bool}
@send
external addEventListener: (Dom.element, string, unit => unit, listenerOptions) => unit =
  "addEventListener"
@send
external removeEventListener: (Dom.element, string, unit => unit) => unit = "removeEventListener"
@send
external removeEventListenerWith: (Dom.element, string, unit => unit, listenerOptions) => unit =
  "removeEventListener"

type observeOptions = {box: string}
@new external resizeObserver: (unit => unit) => resizeObserver = "ResizeObserver"
@send external observe: (resizeObserver, Dom.element, observeOptions) => unit = "observe"
@send external unobserve: (resizeObserver, Dom.element) => unit = "unobserve"

@module("react-dom") external flushSync: (unit => unit) => unit = "flushSync"
