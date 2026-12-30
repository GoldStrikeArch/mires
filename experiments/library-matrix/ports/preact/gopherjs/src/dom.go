package main

import "github.com/gopherjs/gopherjs/js"

// The browser API of the renderer, and what Preact keeps on its DOM nodes.

// A domNode is an element, a text node or a comment; nil is null.
type domNode = *js.Object

type event struct {
	*js.Object
	target        domNode `js:"target"`
	currentTarget domNode `js:"currentTarget"`
}

var (
	document = js.Global.Get("document")
	reflect  = js.Global.Get("Reflect")
)

type namespace string

const (
	htmlNamespace namespace = "http://www.w3.org/1999/xhtml"
	svgNamespace  namespace = "http://www.w3.org/2000/svg"
)

type listener struct {
	name     string
	handler  *handler
	attached int
}

// An attachment is what a callback ref left on its element, until the ref is detached.
type attachment struct{ cleanup cleanup }

type elementState struct {
	listeners  []*listener
	attachment *attachment
}

const stateProperty = "_preact"

func stateOf(node domNode) *elementState {
	wrapper := node.Get(stateProperty)
	if wrapper == js.Undefined {
		return nil
	}
	return wrapper.Interface().(*elementState)
}

func stateOrNew(node domNode) *elementState {
	if state := stateOf(node); state != nil {
		return state
	}
	state := &elementState{}
	node.Set(stateProperty, js.MakeWrapper(state))
	return state
}

func (state *elementState) listener(name string) *listener {
	for _, listener := range state.listeners {
		if listener.name == name {
			return listener
		}
	}
	return nil
}

func isComment(node domNode) bool    { return node.Get("nodeType").Int() == 8 }
func parentOf(node domNode) domNode  { return node.Get("parentNode") }
func nextAfter(node domNode) domNode { return node.Get("nextSibling") }
func has(node domNode, name string) bool {
	return reflect.Call("has", node, name).Bool()
}

func namespaceOf(node domNode) namespace { return namespace(node.Get("namespaceURI").String()) }

func documentOf(node domNode) *js.Object {
	if owner := node.Get("ownerDocument"); owner != nil {
		return owner
	}
	return document
}

func createText(parent domNode, text string) domNode {
	return documentOf(parent).Call("createTextNode", text)
}

// createDOM creates an element for a child of parent, which doubles as the creation options.
func createDOM(parent domNode, namespace namespace, tag string) domNode {
	return documentOf(parent).Call("createElementNS", string(namespace), tag, parent)
}

// assign does target[name] = value and reports whether the property could be written.
func assign(target *js.Object, name string, value any) (assigned bool) {
	defer func() {
		if recover() != nil {
			assigned = false
		}
	}()
	return reflect.Call("set", target, name, value).Bool()
}
