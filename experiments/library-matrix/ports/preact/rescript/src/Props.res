// diff/props.js
open Vnode

let setStyle = (style, key, value) => {
  let value = value->Null.getOr("")
  if key->String.startsWith("-") {
    style->Host.setCustomStyle(key, value)
  } else {
    style->Host.setStyle(key, value)
  }
}

let captureSuffix = /(PointerCapture)$|Capture$/i

// A logical clock: a handler attached after an event was first dispatched must not see that event
// while it bubbles.
let eventClock = ref(0)

let createEventProxy = name =>
  Host.proxy(@this (dom, event) =>
    switch dom->Host.listeners {
    | Null | Undefined => ()
    | Value(listeners) =>
      let current = switch event->Host.dispatched {
      | Null | Undefined =>
        event->Host.setDispatched(eventClock.contents)
        eventClock := eventClock.contents + 1
        true
      | Value(dispatched) =>
        switch dom->Host.attached {
        | Value(attached) => dispatched >= attached->Dict.getUnsafe(name)
        | Null | Undefined => true
        }
      }
      if current {
        switch listeners->Dict.get(name) {
        | Some(Value(handler)) =>
          handler(
            switch options.event {
            | Some(hook) => hook(event)
            | None => event
            },
          )
        | _ => ()
        }
      }
    }
  )

let eventProxies: dict<Host.proxy> = Dict.make()

let listenersOf = dom =>
  switch dom->Host.listeners {
  | Value(listeners) => listeners
  | Null | Undefined =>
    let listeners = Dict.make()
    dom->Host.setListeners(listeners)
    listeners
  }

let attachedOf = dom =>
  switch dom->Host.attached {
  | Value(attached) => attached
  | Null | Undefined =>
    let attached = Dict.make()
    dom->Host.setAttached(attached)
    attached
  }

let setHandler = (dom, name, value, oldValue) => {
  let handler = switch value {
  | Handler(handler) => Null.make(handler)
  | _ => Null.null
  }
  listenersOf(dom)->Dict.set(name, handler)
  let wasAttached = switch oldValue {
  | Some(Handler(_)) => true
  | _ => false
  }
  if handler === Null.null || !wasAttached {
    let proxy = switch eventProxies->Dict.get(name) {
    | Some(proxy) => proxy
    | None =>
      let proxy = createEventProxy(name)
      eventProxies->Dict.set(name, proxy)
      proxy
    }
    attachedOf(dom)->Dict.set(name, eventClock.contents)
    let base = name->String.replaceRegExp(captureSuffix, "$1")
    let useCapture = name !== base
    let event = base->String.slice(~start=2)
    let event = event->String.charAt(0) < "a" ? event->String.toLowerCase : event
    if handler !== Null.null {
      dom->Host.addEventListener(event, proxy, useCapture)
    } else {
      dom->Host.removeEventListener(event, proxy, useCapture)
    }
  }
}

let setStyles = (dom, value, oldValue) =>
  switch value {
  | String(css) => dom->Host.style->Host.setCssText(css)
  | _ =>
    let old = switch oldValue {
    | Some(String(_)) =>
      dom->Host.style->Host.setCssText("")
      None
    | Some(Style(old)) => Some(old)
    | _ => None
    }
    let next = switch value {
    | Style(next) => Some(next)
    | _ => None
    }
    switch old {
    | Some(old) =>
      old->Dict.forEachWithKey((_, key) =>
        switch next {
        | Some(next) if next->Dict.has(key) => ()
        | _ => setStyle(dom->Host.style, key, Null.null)
        }
      )
    | None => ()
    }
    switch next {
    | Some(next) =>
      next->Dict.forEachWithKey((value, key) =>
        switch old {
        | Some(old) if old->Dict.getUnsafe(key) === value => ()
        | _ => setStyle(dom->Host.style, key, value)
        }
      )
    | None => ()
    }
  }

@set_index external assign: (Host.node, string, value) => unit = ""

let isAttributeOnly = name =>
  switch name {
  | "width"
  | "height"
  | "href"
  | "list"
  | "form"
  | "tabIndex"
  | "download"
  | "rowSpan"
  | "colSpan"
  | "role"
  | "popover" => true
  | _ => false
  }

let assignProperty = (dom, name, value) =>
  try {
    dom->assign(name, value === Null ? String("") : value)
    true
  } catch {
  | _ => false
  }

let setAttribute = (dom, name, value) =>
  switch value {
  | Handler(_) => ()
  | Null => dom->Host.removeAttribute(name)
  | Bool(false) if name->String.charAt(4) !== "-" => dom->Host.removeAttribute(name)
  | value => dom->Host.setAttribute(name, name === "popover" && value === Bool(true) ? String("") : value)
  }

let svgNamespace = "http://www.w3.org/2000/svg"
let xhtmlNamespace = "http://www.w3.org/1999/xhtml"

let setProperty = (dom, name, value, oldValue, namespace) =>
  if name === "style" {
    setStyles(dom, value, oldValue)
  } else if name->String.startsWith("on") {
    setHandler(dom, name, value, oldValue)
  } else if namespace === svgNamespace {
    let name = name->String.replaceRegExp(/xlink(H|:h)/, "h")->String.replaceRegExp(/sName$/, "s")
    setAttribute(dom, name, value)
  } else if !(!isAttributeOnly(name) && dom->Host.has(name) && assignProperty(dom, name, value)) {
    setAttribute(dom, name, value)
  }
