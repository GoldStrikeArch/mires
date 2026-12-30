package main

import "slices"

// create-context.js

// A contextMap holds the provider above for each *context, which is its key.
type contextMap map[any]component

type context[T comparable] struct {
	fallback T
	provider *componentType[providerProps[T]]
}

type providerProps[T comparable] struct {
	value   T
	content child
}

func createContext[T comparable](fallback T) *context[T] {
	context := &context[T]{fallback: fallback}
	context.provider = &componentType[providerProps[T]]{func(props *providerProps[T]) component {
		return &contextProvider[T]{base: newBase(props, struct{}{}), source: context}
	}}
	return context
}

func (c *context[T]) provide(value T, content child) *vnode {
	return c.provider.of(&providerProps[T]{value, content})
}

// A contextProvider hands itself to the subtree and forces its subscribers when the value changes.
type contextProvider[T comparable] struct {
	base[providerProps[T], struct{}]
	source      *context[T]
	subscribers []component
}

func (p *contextProvider[T]) render() (child, error) { return p.props.content, nil }

// childContext is the context for the subtree.
func (p *contextProvider[T]) childContext(outer contextMap) contextMap {
	inner := contextMap{p.source: p}
	for source, provider := range outer {
		if source != any(p.source) {
			inner[source] = provider
		}
	}
	return inner
}

func (p *contextProvider[T]) shouldComponentUpdate(nextProps *providerProps[T], _ struct{}) bool {
	if p.props.value != nextProps.value {
		for _, subscriber := range p.subscribers {
			subscriber.core().isForced = true
			enqueueRender(subscriber)
		}
	}
	return true
}

func (p *contextProvider[T]) subscribe(component component) {
	p.subscribers = append(p.subscribers, component)
	core := component.core()
	old := core.willUnmount
	core.willUnmount = func() error {
		if index := slices.Index(p.subscribers, component); index >= 0 {
			p.subscribers = slices.Delete(p.subscribers, index, index+1)
		}
		if old != nil {
			return old()
		}
		return nil
	}
}
