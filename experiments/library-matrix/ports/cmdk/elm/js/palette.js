import { useCallback, useMemo, useState } from 'react'
import { Fragment, jsx, jsxs } from 'react/jsx-runtime'
import { CommandRoot } from './command.js'
import { useCommandState } from './hooks.js'
import { CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList, CommandSeparator } from './parts.js'
import { ask } from './ports.js'

const CommandLabel = ({ command, log }) => {
  log.rendered++
  return jsxs(Fragment, { children: [jsx('span', { children: command.name }), jsx('kbd', { children: command.shortcut })] })
}

const NoResults = () => {
  const search = useCommandState((state) => state.search)
  return `No command matches “${search}”`
}

const Count = () => {
  const count = useCommandState((state) => state.count)
  return jsx('footer', { children: `${count} commands` })
}

const headings = {
  none: () => undefined,
  text: (title) => title,
  element: (title) => jsx('strong', { children: title }),
}

export const Palette = ({ setup, app }) => {
  const { input, log } = setup
  const [catalog, setCatalog] = useState(setup.catalog)
  const [filtering, setFiltering] = useState(input.filtering)
  const [value, setValue] = useState('')
  const [search, setSearch] = useState('')
  app.current = { setCatalog, setFiltering }
  const onValueChange = useCallback((next) => {
    log.changes++
    setValue(next)
  }, [log])
  const onSearchChange = useCallback((next) => setSearch(next), [])
  const onSelect = useCallback((selected) => ask('selected', { value: selected }), [])
  const list = useMemo(() => {
    const item = (command) => {
      const { id, name, kind, keywords, disabled } = command
      if (kind === 'text') return jsx(CommandItem, { disabled, onSelect, children: name }, id)
      const children = jsx(CommandLabel, { command, log })
      return kind === 'value'
        ? jsx(CommandItem, { value: name + ' ', keywords, disabled, onSelect, children }, id)
        : jsx(CommandItem, { keywords, disabled, onSelect, children }, id)
    }
    return [
      jsx(CommandEmpty, { className: 'empty', children: jsx(NoResults, {}) }, 'empty'),
      ...catalog.loose.map(item),
      jsx(CommandSeparator, { alwaysRender: input.pinned }, 'separator'),
      ...catalog.groups.map(({ id, title, style, pinned, commands }) => jsx(CommandGroup, {
        className: 'group', heading: headings[style](title), forceMount: pinned, children: commands.map(item),
      }, id)),
    ]
  }, [catalog, input, onSelect, log])
  return jsxs(CommandRoot, {
    label: 'Command palette',
    className: 'palette',
    value: input.controlled ? value : undefined,
    onValueChange,
    shouldFilter: filtering,
    disablePointerSelection: input.keyboardOnly,
    children: [
      jsx(CommandInput, {
        autoFocus: true, placeholder: 'Type a command', value: input.controlledSearch ? search : undefined, onValueChange: onSearchChange,
      }, 'input'),
      jsx(CommandList, { style: { maxHeight: 400, overflow: 'auto' }, children: list }, 'list'),
      jsx(Count, {}, 'count'),
    ],
  })
}
