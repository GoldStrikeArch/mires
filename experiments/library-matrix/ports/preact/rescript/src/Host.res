// The browser API the renderer and the driver use, and the fields Preact keeps on its DOM nodes.
type node
type event
type document
type style
type handler = event => unit
type proxy

@val external document: document = "document"
@get external ownerDocument: node => null<document> = "ownerDocument"
@send external createTextNode: (document, string) => node = "createTextNode"
@send external createElementNS: (document, string, string, node) => node = "createElementNS"
@get external namespaceURI: node => null<string> = "namespaceURI"
@get external nodeType: node => int = "nodeType"
@return(nullable) @get external parentNode: node => option<node> = "parentNode"
@return(nullable) @get external nextSibling: node => option<node> = "nextSibling"
@return(nullable) @get external firstChild: node => option<node> = "firstChild"
@get external commentData: node => string = "data"
@set external setData: (node, string) => unit = "data"
@send external remove: node => unit = "remove"
@send external insertBefore: (node, node, null<node>) => unit = "insertBefore"
@get external moveBefore: node => nullable<unknown> = "moveBefore"
@send external callMoveBefore: (node, node, null<node>) => unit = "moveBefore"

@val @scope("Reflect") external has: (node, string) => bool = "has"
@get external value: node => string = "value"
@get external checked: node => bool = "checked"
@send external setAttribute: (node, string, 'value) => unit = "setAttribute"
@send external removeAttribute: (node, string) => unit = "removeAttribute"
@get external style: node => style = "style"
@set external setCssText: (style, string) => unit = "cssText"
@send external setCustomStyle: (style, string, string) => unit = "setProperty"
@set_index external setStyle: (style, string, string) => unit = ""
@send external addEventListener: (node, string, proxy, bool) => unit = "addEventListener"
@send external removeEventListener: (node, string, proxy, bool) => unit = "removeEventListener"
external proxy: (@this (node, event) => unit) => proxy = "%identity"

@get external listeners: node => nullable<dict<null<handler>>> = "_listeners"
@set external setListeners: (node, dict<null<handler>>) => unit = "_listeners"
@get external attached: node => nullable<dict<int>> = "_attached"
@set external setAttached: (node, dict<int>) => unit = "_attached"
@get external dispatched: event => nullable<int> = "_dispatched"
@set external setDispatched: (event, int) => unit = "_dispatched"
@get external target: event => node = "target"
