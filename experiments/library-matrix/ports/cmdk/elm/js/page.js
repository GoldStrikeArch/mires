// The page of a menu: what Elm asks about it, and what Elm does to it.

const GROUP = '[cmdk-group=""]'
const GROUP_ITEMS = '[cmdk-group-items=""]'
const GROUP_HEADING = '[cmdk-group-heading=""]'
const ITEM = '[cmdk-item=""]'
const VALID_ITEM = `${ITEM}:not([aria-disabled="true"])`
export const SELECT_EVENT = 'cmdk-item-select'
export const VALUE_ATTRIBUTE = 'data-value'

const valueOf = (item) => item?.getAttribute(VALUE_ATTRIBUTE) ?? null

const siblingGroup = (group, step) => {
  let sibling = group
  do sibling = step > 0 ? sibling.nextElementSibling : sibling.previousElementSibling
  while (sibling && !sibling.matches(GROUP))
  return sibling
}

const moveToEnd = (item, listInner) => {
  const parent = item.closest(GROUP_ITEMS) ?? listInner
  parent.appendChild(item.parentElement === parent ? item : item.closest(`${GROUP_ITEMS} > *`))
}

export const createPage = (listInnerRef, inputId, listId) => {
  const selectedItem = () => listInnerRef.current?.querySelector(`${ITEM}[aria-selected="true"]`)
  const validItems = () => Array.from(listInnerRef.current?.querySelectorAll(VALID_ITEM) ?? [])
  let lastItems = []

  const answers = {
    validItems: () => {
      lastItems = validItems()
      return lastItems.map((item) => item.getAttribute('id'))
    },
    selectedId: () => selectedItem()?.id ?? null,
    selectedPlace: () => {
      const selected = selectedItem()
      lastItems = validItems()
      return { index: lastItems.findIndex((item) => item === selected), count: lastItems.length }
    },
    itemCount: () => validItems().length,
    firstValue: () => valueOf(validItems().find((item) => item.getAttribute('aria-disabled') !== 'true')),
    valueAt: ({ index }) => valueOf(validItems()[index]),
    valueInLast: ({ index }) => valueOf(lastItems[index]),
    valueInNextGroup: ({ step }) => {
      let group = selectedItem()?.closest(GROUP)
      let item
      while (group && !item) {
        group = siblingGroup(group, step)
        item = group?.querySelector(VALID_ITEM)
      }
      return valueOf(item)
    },
  }

  const commands = {
    focusInput: () => {
      const active = document.activeElement
      if (active.hasAttribute('cmdk-input') || active.hasAttribute('cmdk-root')) {
        (document.getElementById(inputId) ?? document.getElementById(listId))?.focus()
      }
    },
    scrollToSelected: () => {
      const item = selectedItem()
      if (!item) return
      if (item.parentElement?.firstChild === item) {
        // The first item of a group: its heading has to be in view too.
        item.closest(GROUP)?.querySelector(GROUP_HEADING)?.scrollIntoView({ block: 'nearest' })
      }
      item.scrollIntoView({ block: 'nearest' })
    },
    choose: () => selectedItem()?.dispatchEvent(new Event(SELECT_EVENT)),
    moveItems: ({ places }) => {
      for (const place of places) moveToEnd(lastItems[place], listInnerRef.current)
    },
    moveGroups: ({ ids }) => {
      for (const id of ids) {
        const group = listInnerRef.current?.querySelector(`${GROUP}[${VALUE_ATTRIBUTE}="${encodeURIComponent(id)}"]`)
        group?.parentElement.appendChild(group)
      }
    },
  }

  return { answers, commands }
}
