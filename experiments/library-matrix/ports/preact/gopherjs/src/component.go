package main

// component.js and diff/catch-error.js

// A component is what the renderer needs of an instance. Everything but render comes from base.
type component interface {
	render() (child, error)
	core() *instance
	setProps(props any)
	applyState()
	touch()
	allowsUpdate(props any) bool
	queueDidMount()
	queueDidUpdate()
	handleError(err error) (bool, error)
}

// The lifecycle methods that a component may define.
type (
	shouldUpdater[P, S any] interface {
		shouldComponentUpdate(nextProps *P, nextState S) bool
	}
	didMounter           interface{ componentDidMount() error }
	didUpdater[P, S any] interface {
		componentDidUpdate(oldProps *P, oldState S) error
	}
	willUnmounter           interface{ componentWillUnmount() error }
	stateFromErrorer[S any] interface{ stateFromError(state S, err error) S }
	didCatcher              interface{ componentDidCatch(err error) error }
	renderCallback          interface{ isRenderCallback() }
	call                    func() error
)

func (call) isRenderCallback() {}

// An instance is the part of a component that does not depend on its props and state.
type instance struct {
	self                  component
	vnode                 *vnode
	parentDOM             domNode
	context               contextMap
	globalContext         contextMap // of the first render, from which the component renders on its own
	isProcessingException bool
	hasPendingError       bool
	isForced              bool
	isDirty               bool
	maxRenders            int // how often a render may repeat because it set the state
	renderCallbacks       []renderCallback
	stateCallbacks        []func()
	hooks                 *hooks
	willUnmount           func() error // componentWillUnmount, which contexts wrap
}

func (i *instance) core() *instance { return i }

func (i *instance) forceUpdate(callback func()) {
	if i.vnode != nil {
		i.isForced = true
		i.renderCallbacks = append(i.renderCallbacks, infallible(callback))
		enqueueRender(i.self)
	}
}

func (i *instance) flushStateCallbacks() {
	for _, callback := range i.stateCallbacks {
		i.renderCallbacks = append(i.renderCallbacks, infallible(callback))
	}
	i.stateCallbacks = nil
}

func infallible(run func()) call {
	return func() error {
		run()
		return nil
	}
}

// A base is embedded in every component with props *P and state S. Props are a pointer because Preact
// compares them by identity.
type base[P, S any] struct {
	instance
	props            *P
	state, nextState S
}

func newBase[P, S any](props *P, state S) base[P, S] {
	return base[P, S]{props: props, state: state, nextState: state, instance: instance{maxRenders: 1}}
}

func (b *base[P, S]) setProps(props any) { b.props = props.(*P) }
func (b *base[P, S]) applyState()        { b.state = b.nextState }

// touch is setState({}).
func (b *base[P, S]) touch() { b.setState(func(state S) S { return state }, nil) }

func (b *base[P, S]) setState(update func(state S) S, callback func()) {
	b.nextState = update(b.nextState)
	if b.vnode == nil {
		return
	}
	if callback != nil {
		b.stateCallbacks = append(b.stateCallbacks, callback)
	}
	enqueueRender(b.self)
}

func (b *base[P, S]) allowsUpdate(props any) bool {
	nextProps := props.(*P)
	if b.hooks != nil && b.hooks.hasState {
		return b.hooks.allowsUpdate(b.props != nextProps)
	}
	if self, ok := b.self.(shouldUpdater[P, S]); ok {
		return self.shouldComponentUpdate(nextProps, b.nextState)
	}
	return true
}

func (b *base[P, S]) queueDidMount() {
	if self, ok := b.self.(didMounter); ok {
		b.renderCallbacks = append(b.renderCallbacks, call(self.componentDidMount))
	}
}

func (b *base[P, S]) queueDidUpdate() {
	if self, ok := b.self.(didUpdater[P, S]); ok {
		oldProps, oldState := b.props, b.state
		b.renderCallbacks = append(b.renderCallbacks, call(func() error {
			return self.componentDidUpdate(oldProps, oldState)
		}))
	}
}

// handleError offers the error to the component. It returns true when the component took it and is
// going to render again.
func (b *base[P, S]) handleError(err error) (bool, error) {
	b.isForced = true
	deriver, derives := b.self.(stateFromErrorer[S])
	if derives {
		b.setState(func(state S) S { return deriver.stateFromError(state, err) }, nil)
	}
	catcher, catches := b.self.(didCatcher)
	if catches {
		if err := catcher.componentDidCatch(err); err != nil {
			return false, err
		}
	}
	return (derives || catches) && b.isDirty, nil
}

// A definition creates the instances of a component; its address is the component's type.
type definition interface{ create(props any) component }

type componentType[P any] struct{ construct func(props *P) component }

func (t *componentType[P]) create(props any) component {
	component := t.construct(props.(*P))
	core := component.core()
	core.self = component
	core.isDirty = true
	if self, ok := component.(willUnmounter); ok {
		core.willUnmount = self.componentWillUnmount
	}
	return component
}

func (t *componentType[P]) of(props *P) *vnode { return t.keyed(nil, props) }

func (t *componentType[P]) keyed(key key, props *P) *vnode {
	return createVNode(&componentElement{t, props}, key, nil)
}

type functionComponent[P any] struct {
	base[P, struct{}]
	body func(props *P) (child, error)
}

func (f *functionComponent[P]) render() (child, error) { return f.body(f.props) }

func function[P any](body func(props *P) (child, error)) *componentType[P] {
	return &componentType[P]{func(props *P) component {
		component := &functionComponent[P]{newBase(props, struct{}{}), body}
		component.maxRenders = 25
		return component
	}}
}

type fragmentProps struct{ content child }

var fragmentType = function(func(props *fragmentProps) (child, error) { return props.content, nil })

func fragment(key key, content ...child) *vnode {
	return fragmentType.keyed(key, &fragmentProps{only(content)})
}

// catchError offers the error to the components above; without a taker it returns the last error.
func catchError(err error, parent *vnode) error {
	for vnode := parent; vnode != nil; vnode = vnode.parent {
		if vnode.component == nil {
			continue
		}
		core := vnode.component.core()
		vnode = core.vnode
		if core.isProcessingException {
			continue
		}
		handled, next := core.self.handleError(err)
		if next != nil {
			err = next
		} else if handled {
			core.hasPendingError = true
			return nil
		}
	}
	resetRenderCount()
	return err
}
