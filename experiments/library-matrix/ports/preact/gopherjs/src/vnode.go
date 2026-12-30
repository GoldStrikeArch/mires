package main

// create-element.js and the types of internal.d.ts.

type (
	// A cleanup undoes an effect or a ref; nil does nothing.
	cleanup func() error

	// Preact compares handlers and styles by identity, which Go has for pointers only.
	handler struct{ call func(event *event) }
	style   struct{ properties []property }

	// A property of a style; Preact writes "" for a missing value.
	property struct{ name, value string }

	// A key is an idKey, a nameKey or nil.
	key     interface{ isKey() }
	idKey   int
	nameKey string

	// A value of an attribute is a text, number, flag, *style, *handler or nil.
	value  interface{ isValue() }
	number int
	flag   bool

	attribute struct {
		name  string
		value value
	}
	attributes []attribute

	// A ref is an *objectRef, a *callbackRef or nil.
	ref         interface{ isRef() }
	objectRef   struct{ current domNode }
	callbackRef struct {
		attach func(node domNode) (cleanup, error)
	}

	// A child is a text, children, a *vnode or nil, which is a hole.
	child    interface{ isChild() }
	text     string
	children []child

	// A kind is a textNode, an *element or a *componentElement.
	kind     interface{ hasTypeOf(other kind) bool }
	textNode string
	element  struct {
		tag        string
		attributes attributes
		children   child
	}
	componentElement struct {
		definition definition
		props      any
	}
)

func (idKey) isKey()        {}
func (nameKey) isKey()      {}
func (text) isValue()       {}
func (number) isValue()     {}
func (flag) isValue()       {}
func (*style) isValue()     {}
func (*handler) isValue()   {}
func (*objectRef) isRef()   {}
func (*callbackRef) isRef() {}
func (text) isChild()       {}
func (children) isChild()   {}
func (*vnode) isChild()     {}

func (textNode) hasTypeOf(other kind) bool {
	_, ok := other.(textNode)
	return ok
}

func (e *element) hasTypeOf(other kind) bool {
	element, ok := other.(*element)
	return ok && element.tag == e.tag
}

func (c *componentElement) hasTypeOf(other kind) bool {
	element, ok := other.(*componentElement)
	return ok && element.definition == c.definition
}

func (list attributes) find(name string) (value, bool) {
	for _, attribute := range list {
		if attribute.name == name {
			return attribute.value, true
		}
	}
	return nil, false
}

type vnode struct {
	kind kind
	key  key
	ref  ref

	// Copies of one vnode share its original, which is 0 after a failed diff.
	original  int
	children  []*vnode
	parent    *vnode
	depth     int
	dom       domNode
	component component

	// index is the position among the siblings; while they are being matched, that of the old vnode.
	index          int
	needsInsertion bool
	isMatched      bool
	isLISCandidate bool
}

var lastVNode int

func createVNode(kind kind, key key, ref ref) *vnode {
	lastVNode++
	vnode := &vnode{kind: kind, key: key, ref: ref, original: lastVNode, index: -1}
	if options.vnode != nil {
		options.vnode(vnode)
	}
	return vnode
}

func (v *vnode) isDOM() bool {
	_, ok := v.kind.(*componentElement)
	return !ok
}

// fresh is v, or a copy with its own DOM and component when v is already in use.
func (v *vnode) fresh() *vnode {
	switch {
	case v.depth == 0:
		return v
	case v.original == 0:
		return createVNode(v.kind, v.key, v.ref)
	default:
		return &vnode{kind: v.kind, key: v.key, ref: v.ref, original: v.original, index: -1}
	}
}

func (v *vnode) adopt(children []*vnode) {
	v.children = children
	for _, child := range children {
		if child != nil {
			child.parent = v
		}
	}
}

// A config is what createElement takes out of the props, and the attributes.
type config struct {
	key        key
	ref        ref
	attributes attributes
}

func createElement(tag string, config config, content ...child) *vnode {
	return createVNode(&element{tag, config.attributes, only(content)}, config.key, config.ref)
}

func h(tag string, attributes attributes, content ...child) *vnode {
	return createElement(tag, config{attributes: attributes}, content...)
}

func on(call func(event *event)) *handler { return &handler{call} }

// only lets a single child stand for itself, as in Preact's props.children.
func only(content children) child {
	switch len(content) {
	case 0:
		return nil
	case 1:
		return content[0]
	default:
		return content
	}
}
