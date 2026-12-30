package main

// A flush renders or runs effects; its error is one that no component took.
type flush func() error

// options.js: the hooks through which hooks.go and the driver extend the renderer.
var options struct {
	vnode, diff, diffed func(vnode *vnode)
	root                func(child child, container domNode)
	commit              func(root *vnode, components []component)
	unmount             func(vnode *vnode) error
	beforeRender        func(vnode *vnode) error
	flushEffects        func() error
	event               func(event *event) *event

	// catchError returns the error unless a component above takes it.
	catchError            func(err error, parent *vnode) error
	debounceRendering     func(flush flush)
	requestAnimationFrame func(flush flush)
}

func init() {
	options.catchError = catchError
}
