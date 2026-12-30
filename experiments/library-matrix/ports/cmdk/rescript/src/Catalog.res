// The commands of the palette and their generator.
type kind = Text | Value | Content
type headingStyle = Missing | Element | Title
type command = {
  id: string,
  name: string,
  kind: kind,
  keywords: array<string>,
  shortcut: string,
  disabled: bool,
}
type group = {
  id: string,
  title: string,
  style: headingStyle,
  pinned: bool,
  commands: array<command>,
}
type t = {loose: array<command>, groups: array<group>}

let verbs = [
  "Open", "Close", "Toggle", "New", "Copy", "Find in", "Go to", "Öffnen", "切り替え", "Créer", "Re-run", "Показать",
]
let nouns = [
  "File", "Folder", "Terminal", "Settings", "Color Theme", "Größe", "設定", "Emoji 😀 Picker", "Git: Commit",
  "user_name", "C++ Snippet", "İstanbul Office", "src/lib.rs", "Keyboard (All)", `Café "Menu"`, "Split & Join",
]
let keywords = [
  "edit", "view", "window", "version control", "New File", "größe", "設定", "search_all", "two-way", " padded ",
]
let headings = ["Files", "Ansicht", "ヘルプ", "Git & More", "Settings"]
let letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

let commands = ({loose, groups}) =>
  Array.concat(loose, groups->Array.flatMap(group => group.commands))

let withoutCommand = ({loose, groups}, id) => {
  let keep = (command: command) => command.id !== id
  {
    loose: loose->Array.filter(keep),
    groups: groups->Array.map(group =>
      group.commands->Array.every(keep)
        ? group
        : {...group, commands: group.commands->Array.filter(keep)}
    ),
  }
}

// `place` 0 is the list outside the groups, `place` n the n-th group.
let withCommand = (catalog, place, command) =>
  place === 0
    ? {...catalog, loose: [...catalog.loose, command]}
    : {
        ...catalog,
        groups: catalog.groups->Array.mapWithIndex((group, n) =>
          n === place - 1 ? {...group, commands: [...group.commands, command]} : group
        ),
      }

let replaceCommand = ({loose, groups}, command: command) => {
  let isOld = (old: command) => old.id === command.id
  let replace = commands => commands->Array.map(old => isOld(old) ? command : old)
  {
    loose: loose->Array.some(isOld) ? replace(loose) : loose,
    groups: groups->Array.map(group =>
      group.commands->Array.some(isOld) ? {...group, commands: replace(group.commands)} : group
    ),
  }
}

let withGroup = (catalog, group) => {...catalog, groups: [...catalog.groups, group]}
let withoutGroup = (catalog, id) => {
  ...catalog,
  groups: catalog.groups->Array.filter(group => group.id !== id),
}

type generator = {name: unit => string, command: unit => command, group: int => group}

let generator = (~pick: int => int, ~distinct, ~disabled, ~blank, ~pinned) => {
  let choose = values => values->Array.getUnsafe(pick(values->Array.length))
  let nextCommand = ref(0)
  let nextGroup = ref(0)
  let count = counter => {
    let n = counter.contents
    counter := n + 1
    n
  }
  let makeName = n => {
    let verb = choose(verbs)
    let noun = choose(nouns)
    `${verb} ${noun} ${Int.toString(mod(n, distinct))}`
  }
  let command = () => {
    let n = count(nextCommand)
    let kind = choose([Text, Value, Content])
    let name = blank && n === 0 ? "" : makeName(n)
    let keywords = Array.fromInitializer(~length=pick(4), _ => choose(keywords))
    let shortcut = `Ctrl+${letters->String.charAt(pick(26))}`
    {id: `c${Int.toString(n)}`, name, kind, keywords, shortcut, disabled: pick(100) < disabled}
  }
  let group = size => {
    let n = count(nextGroup)
    let title = `${choose(headings)} ${Int.toString(n)}`
    {
      id: `g${Int.toString(n)}`,
      title,
      style: switch mod(n, 4) {
      | 3 => Missing
      | 1 => Element
      | _ => Title
      },
      pinned: pinned && n === 0,
      commands: Array.fromInitializer(~length=size, _ => command()),
    }
  }
  {name: () => makeName(count(nextCommand)), command, group}
}

let make = ({command, group}, ~commands, ~groups) => {
  let share = commands / (groups + 1)
  let loose = Array.fromInitializer(~length=commands - share * groups, _ => command())
  {loose, groups: Array.fromInitializer(~length=groups, _ => group(share))}
}
