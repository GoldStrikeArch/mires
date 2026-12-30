// What the driver and the app use of the page, beyond the renderer's own Host.
open Host

@val @scope("document") external createElement: string => node = "createElement"
@val @scope("document") external body: node = "body"
@send external appendChild: (node, node) => unit = "appendChild"
@send external querySelector: (node, string) => node = "querySelector"
@send external querySelectorAll: (node, string) => array<node> = "querySelectorAll"
@send external click: node => unit = "click"
@get external children: node => array<node> = "children"
@get external childNodes: node => array<node> = "childNodes"
@get external isConnected: node => bool = "isConnected"
@get external textContent: node => string = "textContent"
@get external innerHTML: node => string = "innerHTML"
@get external nodeName: node => string = "nodeName"
@set external setTitle: (node, string) => unit = "title"
@set external setValue: (node, string) => unit = "value"
@new external makeEvent: (string, {"bubbles": bool}) => event = "Event"
@send external dispatchEvent: (node, event) => bool = "dispatchEvent"

@tag("type")
type mutation =
  | @as("childList") ChildList({target: node, addedNodes: array<node>, removedNodes: array<node>})
  | @as("attributes") Attributes({target: node, attributeName: string})
  | @as("characterData") CharacterData({target: node})

type observer
type observerInit = {attributes: bool, characterData: bool, childList: bool, subtree: bool}
@new external makeObserver: (array<mutation> => unit) => observer = "MutationObserver"
@send external observe: (observer, node, observerInit) => unit = "observe"
@send external takeRecords: observer => array<mutation> = "takeRecords"
@send external disconnect: observer => unit = "disconnect"
