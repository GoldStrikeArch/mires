// The DOM and React elements as the port sees them.
type element = Dom.element

type domRect = {left: float, top: float, right: float, bottom: float, width: float, height: float}
@send external rectOf: element => domRect = "getBoundingClientRect"
@get external offsetParent: element => Null.t<element> = "offsetParent"
@get external parentElement: element => Null.t<element> = "parentElement"
@get external clientHeight: element => float = "clientHeight"
@get external clientWidth: element => float = "clientWidth"
@get external clientLeft: element => float = "clientLeft"
@get external clientTop: element => float = "clientTop"
@get external scrollHeight: element => float = "scrollHeight"
@get external scrollWidth: element => float = "scrollWidth"
@get external scrollLeft: element => float = "scrollLeft"
@set external setScrollLeft: (element, float) => unit = "scrollLeft"
@get external scrollTop: element => float = "scrollTop"
@set external setScrollTop: (element, float) => unit = "scrollTop"
@send external matches: (element, string) => bool = "matches"
@get external style: element => dict<string> = "style"
@val external document: element = "document"
@val @scope("document") external body: element = "body"

type computedStyle = {overflowX: string, overflowY: string, direction: string}
@val external getComputedStyle: element => computedStyle = "getComputedStyle"
type frame
@val external requestAnimationFrame: (unit => unit) => frame = "requestAnimationFrame"
@val external cancelAnimationFrame: frame => unit = "cancelAnimationFrame"

// A mouse or keyboard event, native or React's own.
type event
@get external target: event => element = "target"
@get external currentTarget: event => element = "currentTarget"
@get external nativeEvent: event => option<event> = "nativeEvent"
@get external eventType: event => string = "type"
@get external button: event => int = "button"
@get external clientX: event => float = "clientX"
@get external clientY: event => float = "clientY"
@get external key: event => string = "key"
@get external ctrlKey: event => bool = "ctrlKey"
@get external metaKey: event => bool = "metaKey"
@get external altKey: event => bool = "altKey"
@get external defaultPrevented: event => bool = "defaultPrevented"
@send external preventDefault: event => unit = "preventDefault"
@send external stopPropagation: event => unit = "stopPropagation"
@send
external listen: (element, string, event => unit, {"capture": bool}) => unit = "addEventListener"
@send
external unlisten: (element, string, event => unit, {"capture": bool}) => unit =
  "removeEventListener"

type ref = React.ref<Nullable.t<element>>

// What the grid reads from a child.
@get external keyOf: React.element => Null.t<string> = "key"
@get @scope("props") external dataGrid: React.element => option<Model.dataGrid> = "data-grid"
@get @scope("props") external className: React.element => option<string> = "className"
@get @scope("props") external styleOf: React.element => option<Positions.style> = "style"
@get @scope("props") external childrenOf: React.element => option<React.element> = "children"

// The names that are not empty.
let classes = names => names->Array.filter(name => name !== "")->Array.join(" ")
