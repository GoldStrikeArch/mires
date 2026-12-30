// The application of program.mjs: a command palette over a catalogue in state.

// What the rows report: renders of item contents, selections and value changes.
type log = {mutable rendered: int, mutable selects: int, mutable changes: int, mutable hash: int}
type setup = {
  catalog: Catalog.t,
  log: log,
  filter: option<Menu.filter>,
  filtering: bool,
  loop: bool,
  vim: bool,
  keyboardOnly: bool,
  pinned: bool,
  controlled: bool,
  controlledSearch: bool,
}
type update<'state> = ('state => 'state) => unit
// The state of the latest render, for the user that the program plays.
type app = {catalog: Catalog.t, setCatalog: update<Catalog.t>, setFiltering: update<bool>}

// A filter an application might pass instead of command-score: every typed word must occur.
let wordFilter = (value, search, keywords) => {
  let words =
    search->String.toLowerCase->String.split(" ")->Array.filter(word => word !== "")
  let matches = text => words->Array.every(word => text->String.toLowerCase->String.includes(word))
  if matches(value) {
    1.
  } else if keywords->Array.some(matches) {
    0.5
  } else {
    0.
  }
}

module CommandLabel = {
  @react.component
  let make = (~command: Catalog.command, ~log) => {
    log.rendered = log.rendered + 1
    <>
      <span> {React.string(command.name)} </span>
      <kbd> {React.string(command.shortcut)} </kbd>
    </>
  }
}

module NoResults = {
  @react.component
  let make = () => {
    let search = Command.useCommandState(state => state.search)
    React.string(`No command matches “${search}”`)
  }
}

module Count = {
  @react.component
  let make = () => {
    let count = Command.useCommandState(state => state.filtered.count)
    <footer> {React.string(`${Int.toString(count)} commands`)} </footer>
  }
}

let item = (command: Catalog.command, onSelect, log) => {
  let {id, name, keywords, disabled} = command
  switch command.kind {
  | Text => <Parts.Item key=id disabled onSelect> {React.string(name)} </Parts.Item>
  | Value =>
    <Parts.Item key=id value={name ++ " "} keywords disabled onSelect>
      <CommandLabel command log />
    </Parts.Item>
  | Content =>
    <Parts.Item key=id keywords disabled onSelect>
      <CommandLabel command log />
    </Parts.Item>
  }
}

let heading = ({title, style}: Catalog.group) =>
  switch style {
  | Missing => None
  | Title => Some(React.string(title))
  | Element => Some(<strong> {React.string(title)} </strong>)
  }

@react.component
let make = (~setup, ~app: React.ref<option<app>>) => {
  let {log} = setup
  let (catalog, setCatalog) = React.useState(() => setup.catalog)
  let (filtering, setFiltering) = React.useState(() => setup.filtering)
  let (value, setValue) = React.useState(() => "")
  let (search, setSearch) = React.useState(() => "")
  app.current = Some({catalog, setCatalog, setFiltering})
  let onValueChange = React.useCallback(next => {
    log.changes = log.changes + 1
    setValue(_ => next)
  }, [log])
  let onSearchChange = React.useCallback(next => setSearch(_ => next), [])
  let onSelect = React.useCallback(selected => {
    log.selects = log.selects + 1
    log.hash = Random.hashString(log.hash, selected)
  }, [log])
  let list = React.useMemo(() => {
    let items = commands => commands->Array.map(command => item(command, onSelect, log))
    React.array([
      <Parts.Empty key="empty" className="empty">
        <NoResults />
      </Parts.Empty>,
      ...items(catalog.loose),
      <Parts.Separator key="separator" alwaysRender=setup.pinned />,
      ...catalog.groups->Array.map(group =>
        <Parts.Group
          key=group.id className="group" heading={heading(group)} forceMount=group.pinned
        >
          {React.array(items(group.commands))}
        </Parts.Group>
      ),
    ])
  }, (catalog, setup, onSelect, log))
  let options: Menu.options = {
    value: setup.controlled ? Some(value) : None,
    onValueChange,
    filter: setup.filter,
    shouldFilter: filtering,
    loop: setup.loop,
    disablePointerSelection: setup.keyboardOnly,
    vimBindings: setup.vim,
  }
  <Command.Root label="Command palette" className="palette" options>
    <Parts.Input
      autoFocus=true
      placeholder="Type a command"
      value={setup.controlledSearch ? Some(search) : None}
      onValueChange=onSearchChange
    />
    <Parts.List style={{maxHeight: "400px", overflow: "auto"}}> list </Parts.List>
    <Count />
  </Command.Root>
}

// An update that takes the ones waiting from passive effects along.
module Pulse = {
  @react.component
  let make = (~pulse: React.ref<update<int>>) => {
    let (_, setCount) = React.useState(() => 0)
    pulse.current = setCount
    React.null
  }
}
