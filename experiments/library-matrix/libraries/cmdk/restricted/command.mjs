// cmdk/src/index.tsx
import { React, JsxRuntime } from '../../../node_modules/react-dom/matrix-entry.mjs'
import { commandScore } from './command-score.mjs'
import { composeRefs, Primitive, useId } from './primitive.mjs'

const { createContext, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } = React
const { jsx, jsxs } = JsxRuntime

const GROUP_SELECTOR = `[cmdk-group=""]`
const GROUP_ITEMS_SELECTOR = `[cmdk-group-items=""]`
const GROUP_HEADING_SELECTOR = `[cmdk-group-heading=""]`
const ITEM_SELECTOR = `[cmdk-item=""]`
const VALID_ITEM_SELECTOR = `${ITEM_SELECTOR}:not([aria-disabled="true"])`
const SELECT_EVENT = `cmdk-item-select`
const VALUE_ATTR = `data-value`
const defaultFilter = (value, search, keywords) => commandScore(value, search, keywords)

const CommandContext = createContext(undefined)
const useCommand = () => useContext(CommandContext)
const StoreContext = createContext(undefined)
const useStore = () => useContext(StoreContext)
const GroupContext = createContext(undefined)

export const CommandRoot = (props) => {
  const state = useLazyRef(() => ({
    search: '',
    value: props.value ?? '',
    selectedItemId: undefined,
    filtered: { count: 0, items: new Map(), groups: new Set() },
  }))
  const allItems = useLazyRef(() => new Set())
  const allGroups = useLazyRef(() => new Map())
  const ids = useLazyRef(() => new Map())
  const listeners = useLazyRef(() => new Set())
  const propsRef = useAsRef(props)
  const { label, children, value, onValueChange, filter, shouldFilter, loop, disablePointerSelection = false, vimBindings = true, ...etc } = props

  const listId = useId()
  const labelId = useId()
  const inputId = useId()
  const listInnerRef = useRef(null)
  const schedule = useScheduleLayoutEffect()

  // Controlled mode: `value`
  useLayoutEffect(() => {
    if (value !== undefined) {
      const v = value.trim()
      state.current.value = v
      store.emit()
    }
  }, [value])

  useLayoutEffect(() => {
    schedule(6, scrollSelectedIntoView)
  }, [])

  const store = useMemo(() => ({
    subscribe: (cb) => {
      listeners.current.add(cb)
      return () => listeners.current.delete(cb)
    },
    snapshot: () => state.current,
    setState: (key, value, opts) => {
      if (Object.is(state.current[key], value)) return
      state.current[key] = value

      if (key === 'search') {
        // Filter synchronously before emitting back to children
        filterItems()
        sort()
        schedule(1, selectFirstItem)
      } else if (key === 'value') {
        // Force focus input or root so accessibility works
        if (document.activeElement.hasAttribute('cmdk-input') || document.activeElement.hasAttribute('cmdk-root')) {
          const input = document.getElementById(inputId)
          if (input) input.focus()
          else document.getElementById(listId)?.focus()
        }
        schedule(7, () => {
          state.current.selectedItemId = getSelectedItem()?.id
          store.emit()
        })
        // `opts` is a boolean referring to whether it should NOT be scrolled into view
        if (!opts) schedule(5, scrollSelectedIntoView)
        if (propsRef.current?.value !== undefined) {
          // If controlled, just call the callback instead of updating state internally
          propsRef.current.onValueChange?.(value ?? '')
          return
        }
      }
      store.emit()
    },
    emit: () => {
      listeners.current.forEach((listener) => listener())
    },
  }), [])

  const context = useMemo(() => ({
    // Keep id → {value, keywords} mapping up-to-date
    value: (id, value, keywords) => {
      if (value !== ids.current.get(id)?.value) {
        ids.current.set(id, { value, keywords })
        state.current.filtered.items.set(id, score(value, keywords))
        schedule(2, () => {
          sort()
          store.emit()
        })
      }
    },
    // Track item lifecycle (mount, unmount)
    item: (id, groupId) => {
      allItems.current.add(id)
      if (groupId) {
        if (!allGroups.current.has(groupId)) allGroups.current.set(groupId, new Set([id]))
        else allGroups.current.get(groupId).add(id)
      }
      // Batch this, multiple items can mount in one pass
      schedule(3, () => {
        filterItems()
        sort()
        // Could be initial mount, select the first item if none already selected
        if (!state.current.value) selectFirstItem()
        store.emit()
      })
      return () => {
        ids.current.delete(id)
        allItems.current.delete(id)
        state.current.filtered.items.delete(id)
        const selectedItem = getSelectedItem()
        // Batch this, multiple items could be removed in one pass
        schedule(4, () => {
          filterItems()
          // The item removed have been the selected one, so selection should be moved to the first
          if (selectedItem?.getAttribute('id') === id) selectFirstItem()
          store.emit()
        })
      }
    },
    // Track group lifecycle (mount, unmount)
    group: (id) => {
      if (!allGroups.current.has(id)) allGroups.current.set(id, new Set())
      return () => {
        ids.current.delete(id)
        allGroups.current.delete(id)
      }
    },
    filter: () => propsRef.current.shouldFilter,
    getDisablePointerSelection: () => propsRef.current.disablePointerSelection,
    listId,
    inputId,
    labelId,
    listInnerRef,
  }), [])

  function score(value, keywords) {
    const filter = propsRef.current?.filter ?? defaultFilter
    return value ? filter(value, state.current.search, keywords) : 0
  }

  // Sorts items by score, and groups by highest item score.
  function sort() {
    if (!state.current.search || propsRef.current.shouldFilter === false) return
    const scores = state.current.filtered.items

    // Sort the groups
    const groups = []
    state.current.filtered.groups.forEach((value) => {
      const items = allGroups.current.get(value)
      // Get the maximum score of the group's items
      let max = 0
      items.forEach((item) => {
        const score = scores.get(item)
        max = Math.max(score, max)
      })
      groups.push([value, max])
    })

    // Sort items within groups to bottom, then groups; also items outside of groups
    const listInsertionElement = listInnerRef.current
    getValidItems()
      .sort((a, b) => {
        const valueA = a.getAttribute('id')
        const valueB = b.getAttribute('id')
        return (scores.get(valueB) ?? 0) - (scores.get(valueA) ?? 0)
      })
      .forEach((item) => {
        const group = item.closest(GROUP_ITEMS_SELECTOR)
        if (group) {
          group.appendChild(item.parentElement === group ? item : item.closest(`${GROUP_ITEMS_SELECTOR} > *`))
        } else {
          listInsertionElement.appendChild(item.parentElement === listInsertionElement ? item : item.closest(`${GROUP_ITEMS_SELECTOR} > *`))
        }
      })

    groups
      .sort((a, b) => b[1] - a[1])
      .forEach((group) => {
        const element = listInnerRef.current?.querySelector(`${GROUP_SELECTOR}[${VALUE_ATTR}="${encodeURIComponent(group[0])}"]`)
        element?.parentElement.appendChild(element)
      })
  }

  function selectFirstItem() {
    const item = getValidItems().find((item) => item.getAttribute('aria-disabled') !== 'true')
    const value = item?.getAttribute(VALUE_ATTR)
    store.setState('value', value || undefined)
  }

  // Filters the current items.
  function filterItems() {
    if (!state.current.search || propsRef.current.shouldFilter === false) {
      state.current.filtered.count = allItems.current.size
      // Do nothing, each item will know to show itself because search is empty
      return
    }

    // Reset the groups
    state.current.filtered.groups = new Set()
    let itemCount = 0

    // Check which items should be included
    for (const id of allItems.current) {
      const value = ids.current.get(id)?.value ?? ''
      const keywords = ids.current.get(id)?.keywords ?? []
      const rank = score(value, keywords)
      state.current.filtered.items.set(id, rank)
      if (rank > 0) itemCount++
    }

    // Check which groups have at least 1 item shown
    for (const [groupId, group] of allGroups.current) {
      for (const itemId of group) {
        if (state.current.filtered.items.get(itemId) > 0) {
          state.current.filtered.groups.add(groupId)
          break
        }
      }
    }
    state.current.filtered.count = itemCount
  }

  function scrollSelectedIntoView() {
    const item = getSelectedItem()
    if (item) {
      if (item.parentElement?.firstChild === item) {
        // First item in Group, ensure heading is in view
        item.closest(GROUP_SELECTOR)?.querySelector(GROUP_HEADING_SELECTOR)?.scrollIntoView({ block: 'nearest' })
      }
      // Ensure the item is always in view
      item.scrollIntoView({ block: 'nearest' })
    }
  }

  function getSelectedItem() {
    return listInnerRef.current?.querySelector(`${ITEM_SELECTOR}[aria-selected="true"]`)
  }
  function getValidItems() {
    return Array.from(listInnerRef.current?.querySelectorAll(VALID_ITEM_SELECTOR) || [])
  }

  function updateSelectedToIndex(index) {
    const item = getValidItems()[index]
    if (item) store.setState('value', item.getAttribute(VALUE_ATTR))
  }
  function updateSelectedByItem(change) {
    const selected = getSelectedItem()
    const items = getValidItems()
    const index = items.findIndex((item) => item === selected)
    // Get item at this index
    let newSelected = items[index + change]
    if (propsRef.current?.loop) {
      newSelected = index + change < 0 ? items[items.length - 1] : index + change === items.length ? items[0] : items[index + change]
    }
    if (newSelected) store.setState('value', newSelected.getAttribute(VALUE_ATTR))
  }
  function updateSelectedByGroup(change) {
    const selected = getSelectedItem()
    let group = selected?.closest(GROUP_SELECTOR)
    let item
    while (group && !item) {
      group = change > 0 ? findNextSibling(group, GROUP_SELECTOR) : findPreviousSibling(group, GROUP_SELECTOR)
      item = group?.querySelector(VALID_ITEM_SELECTOR)
    }
    if (item) store.setState('value', item.getAttribute(VALUE_ATTR))
    else updateSelectedByItem(change)
  }

  const last = () => updateSelectedToIndex(getValidItems().length - 1)
  const next = (e) => {
    e.preventDefault()
    if (e.metaKey) last()
    else if (e.altKey) updateSelectedByGroup(1)
    else updateSelectedByItem(1)
  }
  const prev = (e) => {
    e.preventDefault()
    if (e.metaKey) updateSelectedToIndex(0)
    else if (e.altKey) updateSelectedByGroup(-1)
    else updateSelectedByItem(-1)
  }

  return jsxs(Primitive.div, {
    tabIndex: -1,
    ...etc,
    'cmdk-root': '',
    onKeyDown: (e) => {
      // Check if IME composition is finished before triggering key binds
      const isComposing = e.nativeEvent.isComposing || e.keyCode === 229
      if (e.defaultPrevented || isComposing) return
      switch (e.key) {
        case 'n':
        case 'j':
          if (vimBindings && e.ctrlKey) next(e)
          break
        case 'ArrowDown':
          next(e)
          break
        case 'p':
        case 'k':
          if (vimBindings && e.ctrlKey) prev(e)
          break
        case 'ArrowUp':
          prev(e)
          break
        case 'Home':
          e.preventDefault()
          updateSelectedToIndex(0)
          break
        case 'End':
          e.preventDefault()
          last()
          break
        case 'Enter': {
          e.preventDefault()
          const item = getSelectedItem()
          if (item) item.dispatchEvent(new Event(SELECT_EVENT))
        }
      }
    },
    children: [
      jsx('label', { 'cmdk-label': '', htmlFor: context.inputId, id: context.labelId, style: srOnlyStyles, children: label }),
      jsx(StoreContext.Provider, { value: store, children: jsx(CommandContext.Provider, { value: context, children }) }),
    ],
  })
}

// Command menu item. Becomes active on pointer enter or through keyboard navigation.
export const CommandItem = (props) => {
  const id = useId()
  const ref = useRef(null)
  const groupContext = useContext(GroupContext)
  const context = useCommand()
  const propsRef = useAsRef(props)
  const forceMount = props.forceMount ?? groupContext?.forceMount

  useLayoutEffect(() => {
    if (!forceMount) return context.item(id, groupContext?.id)
  }, [forceMount])

  const value = useValue(id, ref, [props.value, props.children, ref], props.keywords)
  const store = useStore()
  const selected = useCommandState((state) => state.value && state.value === value.current)
  const render = useCommandState((state) =>
    forceMount ? true : context.filter() === false ? true : !state.search ? true : state.filtered.items.get(id) > 0)

  useEffect(() => {
    const element = ref.current
    if (!element || props.disabled) return
    element.addEventListener(SELECT_EVENT, onSelect)
    return () => element.removeEventListener(SELECT_EVENT, onSelect)
  }, [render, props.onSelect, props.disabled])

  function onSelect() {
    select()
    propsRef.current.onSelect?.(value.current)
  }
  function select() {
    store.setState('value', value.current, true)
  }

  if (!render) return null

  const { disabled, value: _, onSelect: __, forceMount: ___, keywords: ____, ...etc } = props
  return jsx(Primitive.div, {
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
    children: props.children,
  })
}

// Group command menu items together with a heading.
export const CommandGroup = (props) => {
  const { heading, children, forceMount, ...etc } = props
  const id = useId()
  const ref = useRef(null)
  const headingRef = useRef(null)
  const headingId = useId()
  const context = useCommand()
  const render = useCommandState((state) =>
    forceMount ? true : context.filter() === false ? true : !state.search ? true : state.filtered.groups.has(id))

  useLayoutEffect(() => context.group(id), [])
  useValue(id, ref, [props.value, props.heading, headingRef])
  const contextValue = useMemo(() => ({ id, forceMount }), [forceMount])

  return jsxs(Primitive.div, {
    ref,
    ...etc,
    'cmdk-group': '',
    role: 'presentation',
    hidden: render ? undefined : true,
    children: [
      heading && jsx('div', { ref: headingRef, 'cmdk-group-heading': '', 'aria-hidden': true, id: headingId, children: heading }),
      jsx('div', { 'cmdk-group-items': '', role: 'group', 'aria-labelledby': heading ? headingId : undefined, children: jsx(GroupContext.Provider, { value: contextValue, children }) }),
    ],
  })
}

// A visual and semantic separator between items or groups. Visible when the search query is empty.
export const CommandSeparator = (props) => {
  const { alwaysRender, ...etc } = props
  const render = useCommandState((state) => !state.search)
  if (!alwaysRender && !render) return null
  return jsx(Primitive.div, { ...etc, 'cmdk-separator': '', role: 'separator' })
}

// Command menu input. All props are forwarded to the underyling `input` element.
export const CommandInput = (props) => {
  const { onValueChange, ...etc } = props
  const isControlled = props.value != null
  const store = useStore()
  const search = useCommandState((state) => state.search)
  const selectedItemId = useCommandState((state) => state.selectedItemId)
  const context = useCommand()

  useEffect(() => {
    if (props.value != null) store.setState('search', props.value)
  }, [props.value])

  return jsx(Primitive.input, {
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
    value: isControlled ? props.value : search,
    onChange: (e) => {
      if (!isControlled) store.setState('search', e.target.value)
      onValueChange?.(e.target.value)
    },
  })
}

// Contains `Item`, `Group`, and `Separator`. Its height is published as `--cmdk-list-height`.
export const CommandList = (props) => {
  const { children, label = 'Suggestions', ...etc } = props
  const ref = useRef(null)
  const height = useRef(null)
  const selectedItemId = useCommandState((state) => state.selectedItemId)
  const context = useCommand()

  useEffect(() => {
    if (height.current && ref.current) {
      const el = height.current
      const wrapper = ref.current
      let animationFrame
      const observer = new ResizeObserver(() => {
        animationFrame = requestAnimationFrame(() => {
          const height = el.offsetHeight
          wrapper.style.setProperty(`--cmdk-list-height`, height.toFixed(1) + 'px')
        })
      })
      observer.observe(el)
      return () => {
        cancelAnimationFrame(animationFrame)
        observer.unobserve(el)
      }
    }
  }, [])

  return jsx(Primitive.div, {
    ref,
    ...etc,
    'cmdk-list': '',
    role: 'listbox',
    tabIndex: -1,
    'aria-activedescendant': selectedItemId,
    'aria-label': label,
    id: context.listId,
    children: jsx('div', { ref: composeRefs(height, context.listInnerRef), 'cmdk-list-sizer': '', children }),
  })
}

// Automatically renders when there are no results for the search query.
export const CommandEmpty = (props) => {
  const render = useCommandState((state) => state.filtered.count === 0)
  if (!render) return null
  return jsx(Primitive.div, { ...props, 'cmdk-empty': '', role: 'presentation' })
}

function findNextSibling(el, selector) {
  let sibling = el.nextElementSibling
  while (sibling) {
    if (sibling.matches(selector)) return sibling
    sibling = sibling.nextElementSibling
  }
}
function findPreviousSibling(el, selector) {
  let sibling = el.previousElementSibling
  while (sibling) {
    if (sibling.matches(selector)) return sibling
    sibling = sibling.previousElementSibling
  }
}

function useAsRef(data) {
  const ref = useRef(data)
  useLayoutEffect(() => {
    ref.current = data
  })
  return ref
}

function useLazyRef(fn) {
  const ref = useRef()
  if (ref.current === undefined) ref.current = fn()
  return ref
}

// Run a selector against the store state.
export function useCommandState(selector) {
  const store = useStore()
  const cb = () => selector(store.snapshot())
  return useSyncExternalStore(store.subscribe, cb, cb)
}

function useValue(id, ref, deps, aliases = []) {
  const valueRef = useRef()
  const context = useCommand()
  useLayoutEffect(() => {
    const value = (() => {
      for (const part of deps) {
        if (typeof part === 'string') return part.trim()
        if (typeof part === 'object' && 'current' in part) {
          if (part.current) return part.current.textContent?.trim()
          return valueRef.current
        }
      }
    })()
    const keywords = aliases.map((alias) => alias.trim())
    context.value(id, value, keywords)
    ref.current?.setAttribute(VALUE_ATTR, value)
    valueRef.current = value
  })
  return valueRef
}

// Imperatively run a function on the next layout effect cycle.
function useScheduleLayoutEffect() {
  const [s, ss] = useState()
  const fns = useLazyRef(() => new Map())
  useLayoutEffect(() => {
    fns.current.forEach((f) => f())
    fns.current = new Map()
  }, [s])
  return (id, cb) => {
    fns.current.set(id, cb)
    ss({})
  }
}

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
