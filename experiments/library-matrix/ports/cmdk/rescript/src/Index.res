// The user of program.mjs, who types, presses keys, clicks and edits the commands through DOM events.
open Random

@module("react-dom") external flushSync: (unit => unit) => unit = "flushSync"

type input = {
  seed: int,
  salt: int,
  commands: int,
  groups: int,
  distinct: int,
  disabled: int,
  blank: bool,
  pinned: bool,
  filter: string,
  filtering: bool,
  loop: bool,
  vim: bool,
  keyboardOnly: bool,
  controlled: bool,
  controlledSearch: bool,
  recall: int,
  length: int,
  steps: int,
  script: array<string>,
  stride: int,
  detail: bool,
}

type output
external row: (
  (string, string, int, string, Null.t<string>, bool, bool, float, int, int, int, int)
) => output = "%identity"
external html: string => output = "%identity"

let typos = "etaoinshrdlu-_ .é"

// React's ids count up for the lifetime of the page: number them by first appearance.
let normaliseIds = html => {
  let seen = Map.make()
  let parts = html->String.split("radix-_r_")
  parts
  ->Array.mapWithIndex((part, n) =>
    if n === 0 {
      part
    } else {
      let end = part->String.indexOf("_")
      let id = part->String.slice(~start=0, ~end)
      if !(seen->Map.has(id)) {
        seen->Map.set(id, seen->Map.size)
      }
      let number = seen->Map.get(id)->Option.getOr(0)
      `#${Int.toString(number)}${part->String.slice(~start=end + 1)}`
    }
  )
  ->Array.join("")
}

let run = (input: input) => {
  let random = mulberry32(input.seed)
  let int = n => (random() *. Int.toFloat(n))->Math.floor->Float.toInt
  let content = mulberry32(input.seed + input.salt)
  let pick = n => (content() *. Int.toFloat(n))->Math.floor->Float.toInt
  let generator = Catalog.generator(
    ~pick,
    ~distinct=input.distinct,
    ~disabled=input.disabled,
    ~blank=input.blank,
    ~pinned=input.pinned,
  )
  let log: Palette.log = {rendered: 0, selects: 0, changes: 0, hash: 0}
  let setup: Palette.setup = {
    catalog: generator->Catalog.make(~commands=input.commands, ~groups=input.groups),
    log,
    filter: input.filter === "words" ? Some(Palette.wordFilter) : None,
    filtering: input.filtering,
    loop: input.loop,
    vim: input.vim,
    keyboardOnly: input.keyboardOnly,
    pinned: input.pinned,
    controlled: input.controlled,
    controlledSearch: input.controlledSearch,
  }
  let filtering = ref(input.filtering)
  // The characters the user is still going to type.
  let target = ref([])

  let app = {React.current: None}
  let pulse: React.ref<Palette.update<int>> = {current: _ => ()}
  let host = Page.createElement("div")
  host->Page.setCssText(
    "position: absolute; left: 0px; top: 0px; width: 640px; font: 14px/20px sans-serif",
  )
  Page.body->Page.appendChild(host)
  let root = ReactDOM.Client.createRoot(host)
  let act = action => {
    flushSync(action)
    for _ in 1 to 2 {
      flushSync(() => pulse.current(n => n + 1))
    }
  }

  let session = () => {
    act(() =>
      root->ReactDOM.Client.Root.render(
        <>
          <Palette setup app />
          <Palette.Pulse pulse />
        </>,
      )
    )
    let find = selector => host->Page.querySelector(selector)->Option.getOrThrow
    let box = find("[cmdk-input]")
    let list = find("[cmdk-list]")
    let items = () => list->Page.querySelectorAll("[cmdk-item]")->Page.toArray
    let valueOf = element => element->Page.getAttribute(Menu.valueAttribute)

    let out = []
    let look = op => {
      let items = items()
      items->Array.forEachWithIndex((item, n) =>
        if mod(n, input.stride) === 0 {
          log.hash = log.hash->mix(n)->hashString(item->valueOf->Option.getOr(""))
        }
      )
      list
      ->Page.querySelectorAll("[cmdk-group]")
      ->Page.toArray
      ->Array.forEach(group =>
        log.hash =
          log.hash->hashString(group->valueOf->Option.getOr(""))->mix(group->Page.hidden ? 1 : 0)
      )
      let selected = list->Page.querySelector(`[cmdk-item][aria-selected="true"]`)
      let active = box->Page.getAttribute("aria-activedescendant")
      out->Array.push(
        row((
          op,
          box->Page.inputValue,
          items->Array.length,
          find("footer")->Page.textContent,
          selected->Option.flatMap(valueOf)->Null.fromOption,
          active->Option.isSome && active === selected->Option.map(Page.id),
          list->Page.querySelector("[cmdk-empty]")->Option.isSome,
          list->Page.scrollTop->Math.round,
          log.rendered,
          log.selects,
          log.changes,
          log.hash,
        )),
      )
      if input.detail {
        out->Array.push(html(host->Page.innerHTML->normaliseIds))
      }
    }

    let dispatch = (element, event) => act(() => element->Page.dispatchEvent(event)->ignore)
    // Replaces the end of the text, as typing, pasting and deleting do, and tells the page.
    let edit = (start, text) =>
      act(() => {
        box->Page.setRangeText(text, start, box->Page.inputValue->String.length, "end")
        box->Page.dispatchEvent(Page.event("input", {bubbles: true}))->ignore
      })
    let append = text => edit(box->Page.inputValue->String.length, text)
    let press = (key, flags: Page.eventInit) =>
      box->dispatch(
        Page.keyboardEvent("keydown", {...flags, key, bubbles: true, cancelable: true}),
      )
    let current = () => app.current->Option.getOrThrow
    // Some of the characters of a command's name, in order: what a user remembers of it.
    let chooseTarget = () => {
      let commands = Catalog.commands(current().catalog)
      switch commands->Array.length {
      | 0 => ["?"]
      | count =>
        let {name} = commands->Array.getUnsafe(pick(count))
        let text = pick(4) === 0 ? name : name->String.toLowerCase
        let characters = Array.fromString(text)->Array.filter(_ => pick(100) < input.recall)
        characters->Array.length === 0
          ? ["e"]
          : characters->Array.slice(~start=0, ~end=input.length)
      }
    }
    let point = event => {
      let items = items()
      let count = items->Array.length
      if count > 0 {
        items->Array.getUnsafe(int(Math.Int.min(count, 40)))->dispatch(event)
      }
    }
    let change = update => act(() => current().setCatalog(update))
    let withRandomCommand = use => {
      let commands = Catalog.commands(current().catalog)
      let count = commands->Array.length
      if count > 0 {
        use(commands->Array.getUnsafe(int(count)))
      }
    }
    let randomPlace = () => int(current().catalog.groups->Array.length + 1)

    let step = op =>
      switch op {
      | "type" =>
        if target.contents->Array.length === 0 {
          target := chooseTarget()
        }
        target.contents->Array.shift->Option.forEach(append)
      | "typo" => append(typos->String.charAt(pick(typos->String.length)))
      | "back" =>
        let text = box->Page.inputValue
        let last = Array.fromString(text)->Array.last->Option.getOr("")
        edit(text->String.length - last->String.length, "")
      | "clear" =>
        target := []
        edit(0, "")
      | "paste" =>
        let text = chooseTarget()->Array.join("")
        target := []
        edit(0, text)
      | "down" => press("ArrowDown", {})
      | "up" => press("ArrowUp", {})
      | "ctrl-n" => press("n", {ctrlKey: true})
      | "ctrl-p" => press("p", {ctrlKey: true})
      | "ctrl-j" => press("j", {ctrlKey: true})
      | "ctrl-k" => press("k", {ctrlKey: true})
      | "alt-down" => press("ArrowDown", {altKey: true})
      | "alt-up" => press("ArrowUp", {altKey: true})
      | "meta-down" => press("ArrowDown", {metaKey: true})
      | "meta-up" => press("ArrowUp", {metaKey: true})
      | "home" => press("Home", {})
      | "end" => press("End", {})
      | "enter" => press("Enter", {})
      | "compose" => press("Enter", {isComposing: true})
      | "letter" => press("n", {})
      | "hover" => point(Page.pointerEvent("pointermove", {bubbles: true}))
      | "click" => point(Page.mouseEvent("click", {bubbles: true, cancelable: true}))
      | "add" =>
        let command = generator.command()
        let place = randomPlace()
        change(catalog => catalog->Catalog.withCommand(place, command))
      | "remove" =>
        withRandomCommand(({id}) => change(catalog => catalog->Catalog.withoutCommand(id)))
      | "regroup" =>
        withRandomCommand(command => {
          let place = randomPlace()
          change(catalog =>
            catalog->Catalog.withoutCommand(command.id)->Catalog.withCommand(place, command)
          )
        })
      | "rename" =>
        withRandomCommand(command => {
          let command = {...command, name: generator.name()}
          change(catalog => catalog->Catalog.replaceCommand(command))
        })
      | "disable" =>
        withRandomCommand(command => {
          let command = {...command, disabled: !command.disabled}
          change(catalog => catalog->Catalog.replaceCommand(command))
        })
      | "add-group" =>
        let group = generator.group(2)
        change(catalog => catalog->Catalog.withGroup(group))
      | "drop-group" =>
        let {groups} = current().catalog
        let count = groups->Array.length
        if count > 0 {
          let {id} = groups->Array.getUnsafe(int(count))
          change(catalog => catalog->Catalog.withoutGroup(id))
        }
      | "filtering" =>
        filtering := !filtering.contents
        let next = filtering.contents
        act(() => current().setFiltering(_ => next))
      | _ => panic(`unknown operation ${op}`)
      }

    look("mount")
    for n in 0 to input.steps - 1 {
      let op = input.script->Array.getUnsafe(mod(n, input.script->Array.length))
      step(op)
      look(op)
    }
    out
  }
  let finish = () => {
    flushSync(() => root->ReactDOM.Client.Root.unmount())
    host->Page.remove
  }
  switch session() {
  | out =>
    finish()
    out
  | exception error =>
    finish()
    throw(error)
  }
}
