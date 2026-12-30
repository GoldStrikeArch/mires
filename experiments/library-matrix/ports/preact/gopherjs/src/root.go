package main

// A root is a container and what was rendered into it last.
type root struct {
	container domNode
	vnode     *vnode
}

// render is the function of render.js.
func (r *root) render(content child) error {
	if options.root != nil {
		options.root(content, r.container)
	}
	old, oldDOM := r.vnode, r.container.Get("firstChild")
	if old != nil {
		oldDOM = old.dom
	}
	r.vnode = fragmentType.of(&fragmentProps{children{content}})
	commit := &commit{}
	if _, err := diff(r.container, r.vnode, old, nil, namespaceOf(r.container), commit, oldDOM); err != nil {
		return err
	}
	return commit.run(r.vnode)
}
