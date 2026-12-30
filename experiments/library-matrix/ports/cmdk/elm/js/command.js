import { createElement, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { MenuContext, StoreContext, useAsRef, useLazyRef } from './hooks.js'
import { createPage } from './page.js'
import { ask } from './ports.js'
import { Primitive, useId } from './primitive.js'

// The menu's state is in src/Menu.elm. The store has a copy of what the components read.

const srOnlyStyles = {
  position: 'absolute',
  width: '1px',
  height: '1px',
  padding: '0',
  margin: '-1px',
  overflow: 'hidden',
  clip: 'rect(0, 0, 0, 0)',
  whiteSpace: 'nowrap',
  borderWidth: '0',
}

const createMenu = ({ propsRef, listId, inputId, labelId, listInnerRef, renderAgain }) => {
  let state = { search: '', value: propsRef.current.value ?? '', selectedItemId: null, count: 0, items: new Set(), groups: new Set() }
  let keyEvent
  const listeners = new Set()
  const page = createPage(listInnerRef, inputId, listId)

  const commands = {
    ...page.commands,
    snapshot: ({ search, value, selectedItemId, count }) => { state = { ...state, search, value, selectedItemId, count } },
    filtered: ({ items, groups }) => { state = { ...state, items: new Set(items), groups: new Set(groups) } },
    shown: ({ id, isShown }) => {
      if (isShown) state.items.add(id)
      else state.items.delete(id)
    },
    emit: () => listeners.forEach((listener) => listener()),
    renderAgain,
    reportValue: ({ value }) => propsRef.current.onValueChange?.(value),
    preventDefault: () => keyEvent.preventDefault(),
  }
  const tell = (type, message) => {
    let step = ask(type, message)
    for (;;) {
      for (const command of step.commands) commands[command.type](command)
      if (step.query === null) return
      step = ask('answer', { answer: page.answers[step.query.type](step.query) })
    }
  }

  return {
    store: {
      subscribe: (listener) => {
        listeners.add(listener)
        return () => listeners.delete(listener)
      },
      snapshot: () => state,
      setSearch: (search) => tell('search', { search }),
      select: (value) => tell('select', { value: value ?? null }),
    },
    context: {
      text: (id, text, keywords) => tell('text', { id, text: text ?? null, keywords }),
      item: (id, group) => {
        tell('addItem', { id, group: group ?? null })
        return () => tell('removeItem', { id })
      },
      group: (id) => {
        tell('addGroup', { id })
        return () => tell('removeGroup', { id })
      },
      filter: () => propsRef.current.shouldFilter,
      getDisablePointerSelection: () => propsRef.current.disablePointerSelection,
      listId,
      inputId,
      labelId,
      listInnerRef,
    },
    setOptions: ({ value, shouldFilter }) => tell('options', { value: value ?? null, shouldFilter }),
    controlValue: (value) => tell('control', { value }),
    scrollOnMount: () => tell('scrollOnMount'),
    runTasks: () => tell('runTasks'),
    pressKey: (event) => {
      keyEvent = event
      tell('key', {
        key: event.key,
        ctrl: event.ctrlKey,
        alt: event.altKey,
        meta: event.metaKey,
        isPrevented: event.defaultPrevented,
        isComposing: event.nativeEvent.isComposing || event.keyCode === 229,
      })
    },
  }
}

export const CommandRoot = (props) => {
  // `filter`, `loop` and `vimBindings` are Elm's from the start.
  const { label, children, value, onValueChange, shouldFilter, disablePointerSelection, ...etc } = props
  const propsRef = useAsRef(props)
  const listId = useId()
  const labelId = useId()
  const inputId = useId()
  const listInnerRef = useRef(null)
  const [tick, setTick] = useState()
  const menu = useLazyRef(() => createMenu({
    propsRef, listId, inputId, labelId, listInnerRef, renderAgain: () => setTick({}),
  })).current

  useLayoutEffect(() => menu.setOptions(props))
  useLayoutEffect(() => menu.runTasks(), [tick])
  useLayoutEffect(() => {
    if (value !== undefined) menu.controlValue(value)
  }, [value])
  useLayoutEffect(() => menu.scrollOnMount(), [])

  const store = useMemo(() => menu.store, [])
  const context = useMemo(() => menu.context, [])

  return createElement(Primitive.div, { tabIndex: -1, ...etc, 'cmdk-root': '', onKeyDown: menu.pressKey },
    createElement('label', { 'cmdk-label': '', htmlFor: inputId, id: labelId, style: srOnlyStyles }, label),
    createElement(StoreContext.Provider, { value: store }, createElement(MenuContext.Provider, { value: context }, children)))
}
