// The state of a command menu, its scheduled work and the selection in the DOM.
open Page

let group = `[cmdk-group=""]`
let groupItems = `[cmdk-group-items=""]`
let groupHeading = `[cmdk-group-heading=""]`
let item = `[cmdk-item=""]`
let validItem = `${item}:not([aria-disabled="true"])`
let valueAttribute = "data-value"

// Rates a value and its keywords for a search. Zero hides the item.
type filter = (string, string, array<string>) => float
type options = {
  // The selected value, if the application controls it.
  value: option<string>,
  onValueChange: string => unit,
  filter: option<filter>,
  shouldFilter: bool,
  loop: bool,
  disablePointerSelection: bool,
  vimBindings: bool,
}
type filtered = {
  mutable count: int,
  // Scores by item.
  items: Map.t<string, float>,
  // The groups with a visible item.
  mutable groups: Set.t<string>,
}
type state = {
  mutable search: string,
  mutable value: option<string>,
  mutable selectedItemId: option<string>,
  filtered: filtered,
}
type text = {value: string, keywords: array<string>}
type ids = {list: string, label: string, input: string}

// Work for the next layout effect. There is one task of each kind at most.
type task =
  | SelectFirst
  | SortRescored
  | AddItems
  | RemoveItem
  | ScrollToSelected
  | ScrollOnMount
  | ReportSelected

type t = {
  state: state,
  mutable options: options,
  ids: ids,
  mutable list: Null.t<element>,
  items: Set.t<string>,
  groups: Map.t<string, Set.t<string>>,
  texts: Map.t<string, text>,
  listeners: Set.t<unit => unit>,
  subscribe: (unit => unit) => unit => unit,
  mutable tasks: Map.t<task, unit => unit>,
  reschedule: unit => unit,
}

let make = (options: options, ids, reschedule) => {
  let listeners = Set.make()
  {
    state: {
      search: "",
      value: Some(options.value->Option.getOr("")),
      selectedItemId: None,
      filtered: {count: 0, items: Map.make(), groups: Set.make()},
    },
    options,
    ids,
    list: Null.null,
    items: Set.make(),
    groups: Map.make(),
    texts: Map.make(),
    listeners,
    subscribe: listener => {
      listeners->Set.add(listener)
      () => listeners->Set.delete(listener)->ignore
    },
    tasks: Map.make(),
    reschedule,
  }
}

let emit = menu => menu.listeners->Set.forEach(listener => listener())

let schedule = (menu, task, run) => {
  menu.tasks->Map.set(task, run)
  menu.reschedule()
}

// `forEach` also visits the tasks that a task adds. One that takes the place of a finished task is lost.
let runTasks = menu => {
  menu.tasks->Map.forEach(run => run())
  menu.tasks = Map.make()
}

// The selection in the DOM

let query = (menu, selector) =>
  menu.list->Null.toOption->Option.flatMap(list => list->querySelector(selector))
let selectedItem = menu => menu->query(`${item}[aria-selected="true"]`)
let validItems = menu =>
  switch menu.list {
  | Null => []
  | Value(list) => list->querySelectorAll(validItem)->toArray
  }

let scrollToSelected = menu =>
  switch menu->selectedItem {
  | None => ()
  | Some(item) =>
    if item->parentElement->Option.flatMap(firstChild) === Some(item) {
      // The first item of a group: the heading should be in view too.
      item
      ->closest(group)
      ->Option.flatMap(group => group->querySelector(groupHeading))
      ->Option.forEach(scrollToNearest)
    }
    item->scrollToNearest
  }

let focusInput = ({ids}) => {
  let hasFocus =
    activeElement->Option.mapOr(false, element =>
      element->hasAttribute("cmdk-input") || element->hasAttribute("cmdk-root")
    )
  if hasFocus {
    switch getElementById(ids.input) {
    | Some(input) => input->focus
    | None => getElementById(ids.list)->Option.forEach(focus)
    }
  }
}

let setValue = (menu, value, ~scroll=true) =>
  if menu.state.value !== value {
    menu.state.value = value
    focusInput(menu)
    menu->schedule(ReportSelected, () => {
      menu.state.selectedItemId = menu->selectedItem->Option.map(id)
      menu->emit
    })
    if scroll {
      menu->schedule(ScrollToSelected, () => scrollToSelected(menu))
    }
    switch menu.options {
    | {value: Some(_), onValueChange} => onValueChange(value->Option.getOr(""))
    | _ => menu->emit
    }
  }

let selectFirstItem = menu =>
  menu->setValue(
    menu
    ->validItems
    ->Array.find(item => item->getAttribute("aria-disabled") !== Some("true"))
    ->Option.flatMap(item => item->getAttribute(valueAttribute))
    ->Option.filter(value => value !== ""),
  )

// Scores, filtering and order

let score = ({options, state}, value, keywords) =>
  switch options.filter {
  | _ if value === "" => 0.
  | Some(filter) => filter(value, state.search, keywords)
  | None => Score.commandScore(value, state.search, keywords)
  }

let isIdle = ({state, options}) => state.search === "" || !options.shouldFilter

let filterItems = menu => {
  let {state: {filtered}} = menu
  if isIdle(menu) {
    filtered.count = menu.items->Set.size
  } else {
    filtered.groups = Set.make()
    let count = ref(0)
    menu.items->Set.forEach(id => {
      let value = menu.texts->Map.get(id)->Option.mapOr("", text => text.value)
      let keywords = menu.texts->Map.get(id)->Option.mapOr([], text => text.keywords)
      let rank = menu->score(value, keywords)
      filtered.items->Map.set(id, rank)
      if rank > 0. {
        count := count.contents + 1
      }
    })
    let rec hasShown = items =>
      switch items->Iterator.next {
      | {done: false, value: Some(id)} =>
        filtered.items->Map.get(id)->Option.mapOr(false, score => score > 0.) || hasShown(items)
      | _ => false
      }
    menu.groups->Map.forEachWithKey((items, id) =>
      if items->Set.values->hasShown {
        filtered.groups->Set.add(id)
      }
    )
    filtered.count = count.contents
  }
}

// Moves an item, or the child of a group that contains it, to the end of `parent`.
let moveToEnd = (item, parent) =>
  if item->parentElement === Some(parent) {
    parent->appendChild(item)
  } else {
    item->closest(`${groupItems} > *`)->Option.forEach(child => parent->appendChild(child))
  }

// Moves the items into the order of their scores, and the groups into that of their best items.
let sort = menu =>
  switch menu.list {
  | Value(list) if !isIdle(menu) =>
    let {items: scores, groups: shown} = menu.state.filtered
    let groups = []
    shown->Set.forEach(id => {
      let max = ref(0.)
      menu.groups
      ->Map.get(id)
      ->Option.forEach(items =>
        items->Set.forEach(item =>
          max := Math.max(scores->Map.get(item)->Option.getOr(0.), max.contents)
        )
      )
      groups->Array.push((id, max.contents))
    })

    let scoreOf = item =>
      item->getAttribute("id")->Option.flatMap(id => scores->Map.get(id))->Option.getOr(0.)
    let items = menu->validItems
    items->Array.sort((a, b) => {
      let a = scoreOf(a)
      scoreOf(b) -. a
    })
    items->Array.forEach(item => item->moveToEnd(item->closest(groupItems)->Option.getOr(list)))

    groups->Array.sort(((_, a), (_, b)) => b -. a)
    groups->Array.forEach(((id, _)) => {
      let element = list->querySelector(`${group}[${valueAttribute}="${encodeURIComponent(id)}"]`)
      element->Option.forEach(
        element =>
          element->parentElement->Option.forEach(parent => parent->appendChild(element)),
      )
    })
  | _ => ()
  }

let setSearch = (menu, search) =>
  if menu.state.search !== search {
    menu.state.search = search
    filterItems(menu)
    sort(menu)
    menu->schedule(SelectFirst, () => selectFirstItem(menu))
    menu->emit
  }

// Items and groups

let setText = (menu, id, value, keywords) =>
  switch value {
  | Some(value) if menu.texts->Map.get(id)->Option.map(text => text.value) !== Some(value) =>
    menu.texts->Map.set(id, {value, keywords})
    menu.state.filtered.items->Map.set(id, menu->score(value, keywords))
    menu->schedule(SortRescored, () => {
      sort(menu)
      menu->emit
    })
  | _ => ()
  }

let addItem = (menu, id, group) => {
  menu.items->Set.add(id)
  group->Option.forEach(group =>
    switch menu.groups->Map.get(group) {
    | None => menu.groups->Map.set(group, Set.fromArray([id]))
    | Some(items) => items->Set.add(id)
    }
  )
  menu->schedule(AddItems, () => {
    filterItems(menu)
    sort(menu)
    switch menu.state.value {
    | None | Some("") => selectFirstItem(menu)
    | Some(_) => ()
    }
    menu->emit
  })
  () => {
    menu.texts->Map.delete(id)->ignore
    menu.items->Set.delete(id)->ignore
    menu.state.filtered.items->Map.delete(id)->ignore
    let selected = menu->selectedItem
    menu->schedule(RemoveItem, () => {
      filterItems(menu)
      if selected->Option.flatMap(item => item->getAttribute("id")) === Some(id) {
        selectFirstItem(menu)
      }
      menu->emit
    })
  }
}

let addGroup = (menu, id) => {
  if !(menu.groups->Map.has(id)) {
    menu.groups->Map.set(id, Set.make())
  }
  () => {
    menu.texts->Map.delete(id)->ignore
    menu.groups->Map.delete(id)->ignore
  }
}

// Keys

type direction = Next | Previous

let selectItem = (menu, item) =>
  item->Option.forEach(item => menu->setValue(item->getAttribute(valueAttribute)))

// Counts the items and then queries them again, as cmdk does.
let selectEnd = (menu, direction) => {
  let index = switch direction {
  | Next => menu->validItems->Array.length - 1
  | Previous => 0
  }
  menu->selectItem(menu->validItems->Array.get(index))
}

let selectBeside = (menu, direction) => {
  let selected = menu->selectedItem
  let items = menu->validItems
  let index = items->Array.findIndex(item => Some(item) === selected)
  let index = direction === Next ? index + 1 : index - 1
  menu->selectItem(
    if menu.options.loop && index < 0 {
      items->Array.last
    } else if menu.options.loop && index === items->Array.length {
      items->Array.get(0)
    } else {
      items->Array.get(index)
    },
  )
}

let rec findSibling = (element, direction) =>
  switch direction === Next ? element->nextSibling : element->previousSibling {
  | Some(sibling) if !(sibling->matches(group)) => sibling->findSibling(direction)
  | sibling => sibling
  }

let rec itemBesideGroup = (element, direction) =>
  switch element->findSibling(direction) {
  | None => None
  | Some(group) =>
    switch group->querySelector(validItem) {
    | None => group->itemBesideGroup(direction)
    | item => item
    }
  }

let selectInNextGroup = (menu, direction) =>
  switch menu
  ->selectedItem
  ->Option.flatMap(item => item->closest(group))
  ->Option.flatMap(group => group->itemBesideGroup(direction)) {
  | None => menu->selectBeside(direction)
  | item => menu->selectItem(item)
  }

let move = (menu, event, direction) => {
  event->preventDefault
  switch event {
  | {metaKey: true} => menu->selectEnd(direction)
  | {altKey: true} => menu->selectInNextGroup(direction)
  | _ => menu->selectBeside(direction)
  }
}

let onKeyDown = (menu, event) =>
  if !(event.defaultPrevented || event->isComposing || event.keyCode === 229) {
    let isVimKey = menu.options.vimBindings && event.ctrlKey
    switch event.key {
    | "n" | "j" if isVimKey => menu->move(event, Next)
    | "ArrowDown" => menu->move(event, Next)
    | "p" | "k" if isVimKey => menu->move(event, Previous)
    | "ArrowUp" => menu->move(event, Previous)
    | "Home" =>
      event->preventDefault
      menu->selectEnd(Previous)
    | "End" =>
      event->preventDefault
      menu->selectEnd(Next)
    | "Enter" =>
      event->preventDefault
      menu
      ->selectedItem
      ->Option.forEach(item => item->dispatchEvent(Page.event("cmdk-item-select", {}))->ignore)
    | _ => ()
    }
  }
