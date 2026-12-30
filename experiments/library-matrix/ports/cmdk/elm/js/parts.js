import { createElement, useContext, useEffect, useLayoutEffect, useMemo, useRef } from 'react'
import { GroupContext, useAsRef, useCommandState, useMenu, useStore } from './hooks.js'
import { SELECT_EVENT, VALUE_ATTRIBUTE } from './page.js'
import { Primitive, useId } from './primitive.js'

// The value of an item or a group: the first text among `sources`, which are texts, elements and refs.
const useValue = (id, ref, sources, aliases = []) => {
  const valueRef = useRef()
  const context = useMenu()
  useLayoutEffect(() => {
    const read = () => {
      for (const source of sources) {
        if (typeof source === 'string') return source.trim()
        if (typeof source === 'object' && 'current' in source) return source.current ? source.current.textContent?.trim() : valueRef.current
      }
    }
    const value = read()
    context.text(id, value, aliases.map((alias) => alias.trim()))
    ref.current?.setAttribute(VALUE_ATTRIBUTE, value)
    valueRef.current = value
  })
  return valueRef
}

export const CommandItem = (props) => {
  const { disabled, value: givenValue, onSelect: _, forceMount: ownForceMount, keywords, ...etc } = props
  const id = useId()
  const ref = useRef(null)
  const group = useContext(GroupContext)
  const context = useMenu()
  const propsRef = useAsRef(props)
  const forceMount = ownForceMount ?? group?.forceMount

  useLayoutEffect(() => {
    if (!forceMount) return context.item(id, group?.id)
  }, [forceMount])

  const value = useValue(id, ref, [givenValue, props.children, ref], keywords)
  const store = useStore()
  const selected = useCommandState((state) => state.value && state.value === value.current)
  const render = useCommandState((state) => forceMount || context.filter() === false || !state.search || state.items.has(id))

  const select = () => store.select(value.current)
  const onSelect = () => {
    select()
    propsRef.current.onSelect?.(value.current)
  }
  useEffect(() => {
    const element = ref.current
    if (!element || disabled) return
    element.addEventListener(SELECT_EVENT, onSelect)
    return () => element.removeEventListener(SELECT_EVENT, onSelect)
  }, [render, props.onSelect, disabled])

  if (!render) return null
  return createElement(Primitive.div, {
    ref,
    ...etc,
    id,
    'cmdk-item': '',
    role: 'option',
    'aria-disabled': Boolean(disabled),
    'aria-selected': Boolean(selected),
    'data-disabled': Boolean(disabled),
    'data-selected': Boolean(selected),
    onPointerMove: disabled || context.getDisablePointerSelection() ? undefined : select,
    onClick: disabled ? undefined : onSelect,
  }, props.children)
}

export const CommandGroup = ({ heading, children, forceMount, value, ...etc }) => {
  const id = useId()
  const ref = useRef(null)
  const headingRef = useRef(null)
  const headingId = useId()
  const context = useMenu()
  const render = useCommandState((state) => forceMount || context.filter() === false || !state.search || state.groups.has(id))

  useLayoutEffect(() => context.group(id), [])
  useValue(id, ref, [value, heading, headingRef])
  const contextValue = useMemo(() => ({ id, forceMount }), [forceMount])

  return createElement(Primitive.div, { ref, ...etc, 'cmdk-group': '', role: 'presentation', hidden: render ? undefined : true },
    heading && createElement('div', { ref: headingRef, 'cmdk-group-heading': '', 'aria-hidden': true, id: headingId }, heading),
    createElement('div', { 'cmdk-group-items': '', role: 'group', 'aria-labelledby': heading ? headingId : undefined },
      createElement(GroupContext.Provider, { value: contextValue }, children)))
}

export const CommandSeparator = ({ alwaysRender, ...etc }) => {
  const render = useCommandState((state) => !state.search)
  if (!alwaysRender && !render) return null
  return createElement(Primitive.div, { ...etc, 'cmdk-separator': '', role: 'separator' })
}

export const CommandInput = ({ onValueChange, value, ...etc }) => {
  const isControlled = value != null
  const store = useStore()
  const search = useCommandState((state) => state.search)
  const selectedItemId = useCommandState((state) => state.selectedItemId)
  const context = useMenu()

  useEffect(() => {
    if (value != null) store.setSearch(value)
  }, [value])

  return createElement(Primitive.input, {
    ...etc,
    'cmdk-input': '',
    autoComplete: 'off',
    autoCorrect: 'off',
    spellCheck: false,
    'aria-autocomplete': 'list',
    role: 'combobox',
    'aria-expanded': true,
    'aria-controls': context.listId,
    'aria-labelledby': context.labelId,
    'aria-activedescendant': selectedItemId,
    id: context.inputId,
    type: 'text',
    value: isControlled ? value : search,
    onChange: (event) => {
      if (!isControlled) store.setSearch(event.target.value)
      onValueChange?.(event.target.value)
    },
  })
}

export const CommandList = ({ children, label = 'Suggestions', ...etc }) => {
  const ref = useRef(null)
  const sizer = useRef(null)
  const selectedItemId = useCommandState((state) => state.selectedItemId)
  const context = useMenu()

  useEffect(() => {
    const element = sizer.current
    const list = ref.current
    let frame
    const observer = new ResizeObserver(() => {
      frame = requestAnimationFrame(() => list.style.setProperty('--cmdk-list-height', `${element.offsetHeight.toFixed(1)}px`))
    })
    observer.observe(element)
    return () => {
      cancelAnimationFrame(frame)
      observer.unobserve(element)
    }
  }, [])

  const setSizer = (element) => {
    sizer.current = element
    context.listInnerRef.current = element
  }
  return createElement(Primitive.div, {
    ref,
    ...etc,
    'cmdk-list': '',
    role: 'listbox',
    tabIndex: -1,
    'aria-activedescendant': selectedItemId,
    'aria-label': label,
    id: context.listId,
  }, createElement('div', { ref: setSizer, 'cmdk-list-sizer': '' }, children))
}

export const CommandEmpty = (props) => {
  const render = useCommandState((state) => state.count === 0)
  if (!render) return null
  return createElement(Primitive.div, { ...props, 'cmdk-empty': '', role: 'presentation' })
}
