package main

// diff/index.js

// A commit is what is left to do once the whole tree is in place.
type commit struct {
	components []component
	refs       []refUpdate
}

type refUpdate struct {
	ref   ref
	dom   domNode
	vnode *vnode
}

func (c *commit) add(component component) {
	if len(component.core().renderCallbacks) > 0 {
		c.components = append(c.components, component)
	}
}

func (c *commit) run(root *vnode) error {
	for _, update := range c.refs {
		if err := applyRef(update.ref, update.dom, update.vnode, nil); err != nil {
			return err
		}
	}
	if options.commit != nil {
		options.commit(root, c.components)
	}
	for _, component := range c.components {
		core := component.core()
		callbacks := core.renderCallbacks
		core.renderCallbacks = nil
		if err := runCalls(callbacks); err != nil {
			if err := options.catchError(err, core.vnode.parent); err != nil {
				return err
			}
		}
	}
	return nil
}

func runCalls(callbacks []renderCallback) error {
	for _, callback := range callbacks {
		if call, ok := callback.(call); ok {
			if err := call(); err != nil {
				return err
			}
		}
	}
	return nil
}

// diff returns the DOM node after those of the vnode, where its next sibling belongs.
func diff(
	parentDOM domNode, vnode, old *vnode, context contextMap, namespace namespace, commit *commit, oldDOM domNode,
) (domNode, error) {
	if options.diff != nil {
		options.diff(vnode)
	}
	var next domNode
	switch kind := vnode.kind.(type) {
	case textNode:
		vnode.dom = diffText(string(kind), parentDOM, old)
		next = vnode.dom
	case *element:
		dom, err := diffElement(kind, parentDOM, vnode, old, context, namespace, commit)
		if err != nil {
			return nil, err
		}
		vnode.dom = dom
		next = dom
	case *componentElement:
		committed := len(commit.components)
		dom, err := diffComponent(kind, parentDOM, vnode, old, context, namespace, commit, oldDOM)
		if err != nil {
			commit.components = commit.components[:committed]
			recoverVNode(vnode, old)
			if err := options.catchError(err, vnode.parent); err != nil {
				return nil, err
			}
			dom = oldDOM
		}
		next = dom
	}
	if options.diffed != nil {
		options.diffed(vnode)
	}
	return next, nil
}

func diffComponent(
	kind *componentElement, parentDOM domNode, vnode, old *vnode, context contextMap, namespace namespace,
	commit *commit, oldDOM domNode,
) (domNode, error) {
	isMounting := old == nil || old.component == nil
	var component component
	if isMounting {
		component = kind.definition.create(kind.props)
		component.core().globalContext = context
	} else {
		component = old.component
	}
	core := component.core()
	vnode.component = component
	if core.hasPendingError {
		core.isProcessingException = true
	}
	core.vnode = vnode

	if isMounting {
		component.queueDidMount()
	} else {
		isSame := vnode.original == old.original
		if isSame && !core.isDirty || !core.isForced && !component.allowsUpdate(kind.props) {
			if !isSame {
				component.setProps(kind.props)
				component.applyState()
				core.isDirty = false
			}
			vnode.dom = old.dom
			vnode.adopt(old.children)
			core.flushStateCallbacks()
			commit.add(component)
			return old.domSibling(), nil
		}
		component.queueDidUpdate()
	}

	core.context = context
	component.setProps(kind.props)
	core.parentDOM = parentDOM
	core.isForced = false
	rendered, err := renderUntilClean(component, vnode)
	if err != nil {
		return nil, err
	}
	core.flushStateCallbacks()
	component.applyState()
	if provider, ok := component.(interface{ childContext(contextMap) contextMap }); ok {
		context = provider.childContext(context)
	}
	next, err := diffChildren(parentDOM, unwrap(rendered), vnode, old, context, namespace, commit, oldDOM)
	if err != nil {
		return nil, err
	}
	commit.add(component)
	if core.isProcessingException {
		core.isProcessingException, core.hasPendingError = false, false
	}
	return next, nil
}

// renderUntilClean repeats a render that set the state of its own component.
func renderUntilClean(component component, vnode *vnode) (child, error) {
	core := component.core()
	for remaining := core.maxRenders; ; remaining-- {
		core.isDirty = false
		if options.beforeRender != nil {
			if err := options.beforeRender(vnode); err != nil {
				return nil, err
			}
		}
		component.applyState()
		rendered, err := component.render()
		if err != nil || !core.isDirty || remaining == 1 {
			return rendered, err
		}
	}
}

// unwrap returns the children of an unkeyed fragment at the root of a component.
func unwrap(rendered child) child {
	vnode, ok := rendered.(*vnode)
	if !ok || vnode.key != nil {
		return rendered
	}
	if kind, ok := vnode.kind.(*componentElement); ok {
		if props, ok := kind.props.(*fragmentProps); ok {
			return props.content
		}
	}
	return rendered
}

// recoverVNode: after an error the vnode keeps the old DOM and children, and renders in full the next
// time.
func recoverVNode(vnode, old *vnode) {
	vnode.original = 0
	vnode.dom = nil
	children := vnode.children
	if old != nil {
		vnode.dom = old.dom
		if children == nil {
			children = old.children
		}
	}
	vnode.adopt(children)
	markAsForced(vnode)
	if old != nil && old.component != nil && old.component.core().vnode != vnode {
		vnode.component = old.component
		vnode.component.core().vnode = vnode
	}
}

func markAsForced(vnode *vnode) {
	if vnode.component != nil {
		vnode.component.core().isForced = true
	}
	for _, child := range vnode.children {
		if child != nil {
			markAsForced(child)
		}
	}
}

func diffText(content string, parentDOM domNode, old *vnode) domNode {
	if old == nil || old.dom == nil {
		return createText(parentDOM, content)
	}
	// Preact takes an empty old text for a missing one and writes the new text again.
	if oldContent, ok := old.kind.(textNode); !ok || oldContent == "" || string(oldContent) != content {
		old.dom.Set("data", content)
	}
	return old.dom
}

func diffElement(
	kind *element, parentDOM domNode, vnode, old *vnode, context contextMap, namespace namespace, commit *commit,
) (domNode, error) {
	if kind.tag == "svg" {
		namespace = svgNamespace
	}
	var dom, firstOldDOM domNode
	var oldAttributes attributes
	if old != nil {
		dom = old.dom
		if kind, ok := old.kind.(*element); ok {
			oldAttributes = kind.attributes
		}
		if old.children != nil {
			firstOldDOM = old.firstDOM(0)
		}
	}
	if dom == nil {
		dom = createDOM(parentDOM, namespace, kind.tag)
	}

	for _, attribute := range oldAttributes {
		if _, ok := kind.attributes.find(attribute.name); !ok {
			setProperty(dom, attribute.name, nil, attribute.value, namespace)
		}
	}
	var input, checked value
	for _, attribute := range kind.attributes {
		switch attribute.name {
		case "value":
			input = attribute.value
		case "checked":
			checked = attribute.value
		default:
			if old, ok := oldAttributes.find(attribute.name); !ok || old != attribute.value {
				setProperty(dom, attribute.name, attribute.value, old, namespace)
			}
		}
	}

	if _, err := diffChildren(dom, kind.children, vnode, old, context, namespace, commit, firstOldDOM); err != nil {
		return nil, err
	}

	// The user may have changed these since the last render.
	if content, ok := input.(text); ok && string(content) != dom.Get("value").String() {
		setProperty(dom, "value", input, nil, namespace)
	}
	if isChecked, ok := checked.(flag); ok && bool(isChecked) != dom.Get("checked").Bool() {
		setProperty(dom, "checked", checked, nil, namespace)
	}
	return dom, nil
}

// applyRef attaches a ref to dom, or detaches it from the element of its old owner when dom is nil.
func applyRef(ref ref, dom domNode, vnode, owner *vnode) error {
	var err error
	switch ref := ref.(type) {
	case *objectRef:
		ref.current = dom
	case *callbackRef:
		if dom != nil {
			var cleanup cleanup
			if cleanup, err = ref.attach(dom); err == nil {
				stateOrNew(dom).attachment = &attachment{cleanup}
			}
		} else {
			err = detach(ref, owner)
		}
	}
	if err != nil {
		return options.catchError(err, vnode.parent)
	}
	return nil
}

func detach(ref *callbackRef, owner *vnode) error {
	if owner == nil || owner.dom == nil {
		return nil
	}
	state := stateOf(owner.dom)
	if state == nil || state.attachment == nil {
		return nil
	}
	cleanup := state.attachment.cleanup
	state.attachment = nil
	if cleanup != nil {
		return cleanup()
	}
	_, err := ref.attach(nil)
	return err
}

// unmount hands errors to the components above parent. The DOM stays where an ancestor has removed its
// own.
func unmount(vnode, parent *vnode, skipRemove bool) error {
	if options.unmount != nil {
		if err := options.unmount(vnode); err != nil {
			return err
		}
	}
	object, isObject := vnode.ref.(*objectRef)
	if vnode.ref != nil && (!isObject || object.current == nil || object.current == vnode.dom) {
		if err := applyRef(vnode.ref, nil, parent, vnode); err != nil {
			return err
		}
	}
	if vnode.component != nil {
		core := vnode.component.core()
		if core.willUnmount != nil {
			if err := core.willUnmount(); err != nil {
				if err := options.catchError(err, parent.parent); err != nil {
					return err
				}
			}
		}
		core.parentDOM = nil
	}
	for _, child := range vnode.children {
		if child != nil {
			if err := unmount(child, parent, vnode.isDOM() || skipRemove); err != nil {
				return err
			}
		}
	}
	if !skipRemove && vnode.dom != nil && parentOf(vnode.dom) != nil {
		vnode.dom.Call("remove")
	}
	vnode.dom, vnode.component, vnode.parent = nil, nil, nil
	return nil
}
