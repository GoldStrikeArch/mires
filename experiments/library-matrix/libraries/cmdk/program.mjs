// The command palette and its user: seeded commands, then typing, keys, clicks and edits through DOM events.
import { React, ReactDOM, ReactDOMClient, JsxRuntime } from '../../node_modules/react-dom/matrix-entry.mjs'

const { useCallback, useMemo, useState } = React
const { Fragment, jsx, jsxs } = JsxRuntime
const { flushSync } = ReactDOM

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (h, v) => (Math.imul(h, 31) + v) | 0
const hashString = (h, s) => {
  for (let i = 0; i < s.length; i++) h = mix(h, s.charCodeAt(i))
  return h
}

const VERBS = ['Open', 'Close', 'Toggle', 'New', 'Copy', 'Find in', 'Go to', 'Öffnen', '切り替え', 'Créer', 'Re-run', 'Показать']
const NOUNS = ['File', 'Folder', 'Terminal', 'Settings', 'Color Theme', 'Größe', '設定', 'Emoji 😀 Picker', 'Git: Commit', 'user_name',
  'C++ Snippet', 'İstanbul Office', 'src/lib.rs', 'Keyboard (All)', 'Café "Menu"', 'Split & Join']
const KEYWORDS = ['edit', 'view', 'window', 'version control', 'New File', 'größe', '設定', 'search_all', 'two-way', ' padded ']
const HEADINGS = ['Files', 'Ansicht', 'ヘルプ', 'Git & More', 'Settings']
const TYPOS = 'etaoinshrdlu-_ .é'
const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'

// A filter an application might pass instead of command-score: every typed word must occur.
const wordFilter = (value, search, keywords) => {
  const words = search.toLowerCase().split(' ').filter((word) => word !== '')
  const matches = (text) => words.every((word) => text.toLowerCase().includes(word))
  if (matches(value)) return 1
  return keywords.some(matches) ? 0.5 : 0
}

// React's ids count up for the lifetime of the page: number them by first appearance.
const normaliseIds = (html) => {
  const seen = new Map()
  const [head, ...rest] = html.split('radix-_r_')
  return head + rest.map((part) => {
    const end = part.indexOf('_')
    const id = part.slice(0, end)
    if (!seen.has(id)) seen.set(id, seen.size)
    return `#${seen.get(id)}${part.slice(end + 1)}`
  }).join('')
}

const withoutCommand = (catalog, id) => {
  const keep = (command) => command.id !== id
  return {
    loose: catalog.loose.filter(keep),
    groups: catalog.groups.map((group) => (group.commands.every(keep) ? group : { ...group, commands: group.commands.filter(keep) })),
  }
}
// `place` 0 is the list outside the groups, `place` n the n-th group.
const withCommand = (catalog, place, command) => (place === 0
  ? { ...catalog, loose: [...catalog.loose, command] }
  : { ...catalog, groups: catalog.groups.map((group, n) => (n === place - 1 ? { ...group, commands: [...group.commands, command] } : group)) })
const replaceCommand = (catalog, command) => {
  const replace = (commands) => (commands.some((old) => old.id === command.id)
    ? commands.map((old) => (old.id === command.id ? command : old)) : commands)
  return {
    loose: replace(catalog.loose),
    groups: catalog.groups.map((group) => {
      const commands = replace(group.commands)
      return commands === group.commands ? group : { ...group, commands }
    }),
  }
}
const allCommands = (catalog) => [...catalog.loose, ...catalog.groups.flatMap((group) => group.commands)]

export const createRun = (library) => {
  const { CommandRoot, CommandInput, CommandList, CommandItem, CommandGroup, CommandSeparator, CommandEmpty, useCommandState } = library

  const CommandLabel = ({ command, log }) => {
    log.rendered++
    return jsxs(Fragment, { children: [jsx('span', { children: command.name }), jsx('kbd', { children: command.shortcut })] })
  }
  const NoResults = () => {
    const search = useCommandState((state) => state.search)
    return `No command matches “${search}”`
  }
  const Count = () => {
    const count = useCommandState((state) => state.filtered.count)
    return jsx('footer', { children: `${count} commands` })
  }

  const Palette = ({ setup, app }) => {
    const { log } = setup
    const [catalog, setCatalog] = useState(setup.catalog)
    const [filtering, setFiltering] = useState(setup.filtering)
    const [value, setValue] = useState('')
    const [search, setSearch] = useState('')
    app.current = { catalog, setCatalog, setFiltering }
    const onValueChange = useCallback((next) => {
      log.changes++
      setValue(next)
    }, [log])
    const onSearchChange = useCallback((next) => setSearch(next), [])
    const onSelect = useCallback((selected) => {
      log.selects++
      log.hash = hashString(log.hash, selected)
    }, [log])
    const list = useMemo(() => {
      const item = (command) => {
        const { id, name, keywords, disabled } = command
        if (command.kind === 'text') return jsx(CommandItem, { disabled, onSelect, children: name }, id)
        const children = jsx(CommandLabel, { command, log })
        return command.kind === 'value'
          ? jsx(CommandItem, { value: name + ' ', keywords, disabled, onSelect, children }, id)
          : jsx(CommandItem, { keywords, disabled, onSelect, children }, id)
      }
      const heading = ({ title, style }) => (style === 'none' ? undefined : style === 'text' ? title : jsx('strong', { children: title }))
      return [
        jsx(CommandEmpty, { className: 'empty', children: jsx(NoResults, {}) }, 'empty'),
        ...catalog.loose.map(item),
        jsx(CommandSeparator, { alwaysRender: setup.pinned }, 'separator'),
        ...catalog.groups.map((group) => jsx(CommandGroup, {
          className: 'group', heading: heading(group), forceMount: group.pinned, children: group.commands.map(item),
        }, group.id)),
      ]
    }, [catalog, setup, onSelect, log])
    return jsxs(CommandRoot, {
      label: 'Command palette', className: 'palette', value: setup.controlled ? value : undefined, onValueChange,
      filter: setup.filter, shouldFilter: filtering, loop: setup.loop, vimBindings: setup.vim, disablePointerSelection: setup.keyboardOnly,
      children: [
        jsx(CommandInput, { autoFocus: true, placeholder: 'Type a command', value: setup.controlledSearch ? search : undefined, onValueChange: onSearchChange }, 'input'),
        jsx(CommandList, { style: { maxHeight: 400, overflow: 'auto' }, children: list }, 'list'),
        jsx(Count, {}, 'count'),
      ],
    })
  }

  // React gives updates from passive effects a lower priority than flushSync renders. A flushed
  // update anywhere in the root takes them along.
  const Pulse = ({ pulse }) => {
    pulse.current = useState(0)[1]
    return null
  }

  return function run(input) {
    const random = mulberry32(input.seed)
    const int = (n) => Math.floor(random() * n)
    const content = mulberry32(input.seed + input.salt)
    const pick = (n) => Math.floor(content() * n)

    let nextCommand = 0
    let nextGroup = 0
    const makeName = (n) => `${VERBS[pick(VERBS.length)]} ${NOUNS[pick(NOUNS.length)]} ${n % input.distinct}`
    const makeCommand = () => {
      const n = nextCommand++
      const kind = ['text', 'value', 'content'][pick(3)]
      return {
        id: 'c' + n,
        name: input.blank && n === 0 ? '' : makeName(n),
        kind,
        keywords: Array.from({ length: pick(4) }, () => KEYWORDS[pick(KEYWORDS.length)]),
        shortcut: 'Ctrl+' + LETTERS[pick(LETTERS.length)],
        disabled: pick(100) < input.disabled,
      }
    }
    const makeGroup = (size) => {
      const n = nextGroup++
      return {
        id: 'g' + n,
        title: `${HEADINGS[pick(HEADINGS.length)]} ${n}`,
        style: n % 4 === 3 ? 'none' : n % 2 === 1 ? 'element' : 'text',
        pinned: input.pinned && n === 0,
        commands: Array.from({ length: size }, makeCommand),
      }
    }
    const share = Math.floor(input.commands / (input.groups + 1))
    const catalog = {
      loose: Array.from({ length: input.commands - share * input.groups }, makeCommand),
      groups: Array.from({ length: input.groups }, () => makeGroup(share)),
    }

    const log = { rendered: 0, selects: 0, changes: 0, hash: 0 }
    const setup = {
      catalog, log, filter: input.filter === 'words' ? wordFilter : undefined, filtering: input.filtering, loop: input.loop, vim: input.vim,
      keyboardOnly: input.keyboardOnly, pinned: input.pinned, controlled: input.controlled, controlledSearch: input.controlledSearch,
    }
    let filtering = input.filtering
    let target = [] // the characters the user is still going to type

    const app = { current: null }
    const pulse = { current: null }
    const host = document.createElement('div')
    host.style.cssText = 'position: absolute; left: 0px; top: 0px; width: 640px; font: 14px/20px sans-serif'
    document.body.appendChild(host)
    const root = ReactDOMClient.createRoot(host)
    const settle = () => {
      for (let i = 0; i < 2; i++) flushSync(() => pulse.current((n) => n + 1))
    }

    try {
      flushSync(() => root.render(jsxs(Fragment, { children: [jsx(Palette, { setup, app }), jsx(Pulse, { pulse })] })))
      settle()
      const box = host.querySelector('[cmdk-input]')
      const list = host.querySelector('[cmdk-list]')

      const out = []
      const look = (op) => {
        const items = list.querySelectorAll('[cmdk-item]')
        for (let n = 0; n < items.length; n += input.stride) log.hash = hashString(mix(log.hash, n), items[n].getAttribute('data-value'))
        for (const group of list.querySelectorAll('[cmdk-group]')) {
          log.hash = mix(hashString(log.hash, group.getAttribute('data-value')), group.hidden ? 1 : 0)
        }
        const selected = list.querySelector('[cmdk-item][aria-selected="true"]')
        const active = box.getAttribute('aria-activedescendant')
        out.push([
          op, box.value, items.length, host.querySelector('footer').textContent, selected ? selected.getAttribute('data-value') : null,
          active !== null && selected !== null && active === selected.id, list.querySelector('[cmdk-empty]') !== null,
          Math.round(list.scrollTop), log.rendered, log.selects, log.changes, log.hash,
        ])
        if (input.detail) out.push(normaliseIds(host.innerHTML))
      }

      const act = (action) => {
        flushSync(action)
        settle()
      }
      // Replaces the end of the text, as typing, pasting and deleting do, and tells the page.
      const edit = (start, text) => act(() => {
        box.setRangeText(text, start, box.value.length, 'end')
        box.dispatchEvent(new Event('input', { bubbles: true }))
      })
      const press = (key, options) => act(() => {
        box.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...options }))
      })
      // Some of the characters of a command's name, in order: what a user remembers of it.
      const chooseTarget = () => {
        const commands = allCommands(app.current.catalog)
        if (commands.length === 0) return ['?']
        const { name } = commands[pick(commands.length)]
        const characters = Array.from(pick(4) === 0 ? name : name.toLowerCase()).filter(() => pick(100) < input.recall)
        return characters.length === 0 ? ['e'] : characters.slice(0, input.length)
      }
      const point = (event) => {
        const items = list.querySelectorAll('[cmdk-item]')
        if (items.length > 0) act(() => items[int(Math.min(items.length, 40))].dispatchEvent(event))
      }
      const change = (update) => act(() => app.current.setCatalog(update))

      const step = (op) => {
        const { catalog } = app.current
        const commands = () => allCommands(catalog)
        switch (op) {
          case 'type':
            if (target.length === 0) target = chooseTarget()
            return edit(box.value.length, target.shift())
          case 'typo':
            return edit(box.value.length, TYPOS[pick(TYPOS.length)])
          case 'back': {
            const characters = Array.from(box.value)
            const last = characters.length === 0 ? '' : characters[characters.length - 1]
            return edit(box.value.length - last.length, '')
          }
          case 'clear':
            target = []
            return edit(0, '')
          case 'paste': {
            const text = chooseTarget().join('')
            target = []
            return edit(0, text)
          }
          case 'down': return press('ArrowDown')
          case 'up': return press('ArrowUp')
          case 'ctrl-n': return press('n', { ctrlKey: true })
          case 'ctrl-p': return press('p', { ctrlKey: true })
          case 'ctrl-j': return press('j', { ctrlKey: true })
          case 'ctrl-k': return press('k', { ctrlKey: true })
          case 'alt-down': return press('ArrowDown', { altKey: true })
          case 'alt-up': return press('ArrowUp', { altKey: true })
          case 'meta-down': return press('ArrowDown', { metaKey: true })
          case 'meta-up': return press('ArrowUp', { metaKey: true })
          case 'home': return press('Home')
          case 'end': return press('End')
          case 'enter': return press('Enter')
          case 'compose': return press('Enter', { isComposing: true })
          case 'letter': return press('n')
          case 'hover': return point(new PointerEvent('pointermove', { bubbles: true }))
          case 'click': return point(new MouseEvent('click', { bubbles: true, cancelable: true }))
          case 'add': {
            const command = makeCommand()
            const place = int(catalog.groups.length + 1)
            return change((current) => withCommand(current, place, command))
          }
          case 'remove': {
            const all = commands()
            if (all.length === 0) return
            const { id } = all[int(all.length)]
            return change((current) => withoutCommand(current, id))
          }
          case 'regroup': {
            const all = commands()
            if (all.length === 0) return
            const command = all[int(all.length)]
            const place = int(catalog.groups.length + 1)
            return change((current) => withCommand(withoutCommand(current, command.id), place, command))
          }
          case 'rename': {
            const all = commands()
            if (all.length === 0) return
            const command = { ...all[int(all.length)], name: makeName(nextCommand++) }
            return change((current) => replaceCommand(current, command))
          }
          case 'disable': {
            const all = commands()
            if (all.length === 0) return
            const command = all[int(all.length)]
            return change((current) => replaceCommand(current, { ...command, disabled: !command.disabled }))
          }
          case 'add-group': {
            const group = makeGroup(2)
            return change((current) => ({ ...current, groups: [...current.groups, group] }))
          }
          case 'drop-group': {
            if (catalog.groups.length === 0) return
            const { id } = catalog.groups[int(catalog.groups.length)]
            return change((current) => ({ ...current, groups: current.groups.filter((group) => group.id !== id) }))
          }
          case 'filtering':
            filtering = !filtering
            return act(() => app.current.setFiltering(filtering))
        }
      }

      look('mount')
      for (let n = 0; n < input.steps; n++) {
        const op = input.script[n % input.script.length]
        step(op)
        look(op)
      }
      return out
    } finally {
      flushSync(() => root.unmount())
      host.remove()
    }
  }
}
