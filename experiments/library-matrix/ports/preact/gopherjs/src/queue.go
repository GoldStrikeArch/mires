package main

import "slices"

// The render queue of component.js.

var (
	renderQueue []component
	renderCount int
)

func resetRenderCount() { renderCount = 0 }

func enqueueRender(component component) {
	core := component.core()
	if core.isDirty {
		return
	}
	core.isDirty = true
	renderQueue = append(renderQueue, component)
	renderCount++
	if renderCount == 1 {
		options.debounceRendering(processQueue)
	}
}

func depthOf(component component) int { return component.core().vnode.depth }

// processQueue renders the queue in the order of depth, then of insertion.
func processQueue() error {
	defer func() {
		renderCount = len(renderQueue)
		if renderCount > 0 {
			options.debounceRendering(processQueue)
		}
	}()
	for length := 1; len(renderQueue) > 0; {
		if options.flushEffects != nil {
			if err := options.flushEffects(); err != nil {
				return err
			}
		}
		if len(renderQueue) > length {
			slices.SortStableFunc(renderQueue, func(a, b component) int { return depthOf(a) - depthOf(b) })
		}
		component := renderQueue[0]
		renderQueue = renderQueue[1:]
		length = len(renderQueue)
		if core := component.core(); core.isDirty && core.parentDOM != nil {
			if err := renderComponent(core); err != nil {
				return err
			}
		}
	}
	return nil
}

func renderComponent(core *instance) error {
	parentDOM, old := core.parentDOM, core.vnode
	oldDOM := old.dom
	next := *old
	vnode := &next
	vnode.original++
	if options.vnode != nil {
		options.vnode(vnode)
	}

	start := oldDOM
	if start == nil {
		start = old.domSibling()
	}
	commit := &commit{}
	if _, err := diff(parentDOM, vnode, old, core.globalContext, namespaceOf(parentDOM), commit, start); err != nil {
		return err
	}
	vnode.original = old.original
	vnode.parent.children[vnode.index] = vnode
	if err := commit.run(vnode); err != nil {
		return err
	}
	old.parent, old.dom = nil, nil
	if vnode.dom != oldDOM {
		updateParentDOM(vnode)
	}
	return nil
}

// updateParentDOM: the first DOM node of a component is also that of the components around it.
func updateParentDOM(vnode *vnode) {
	for parent := vnode.parent; parent != nil && parent.component != nil; parent = parent.parent {
		parent.dom = nil
		for _, child := range parent.children {
			if child != nil && child.dom != nil {
				parent.dom = child.dom
				break
			}
		}
	}
}
