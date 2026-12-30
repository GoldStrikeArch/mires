// The driver of libraries/preact/app.mjs.
open Browser

type input = {
  seed: int,
  salt: int,
  rows: int,
  depth: int,
  breadth: int,
  text: string,
  repeat: int,
  script: array<string>,
  detail: bool,
}

@unboxed type rec entry = Number(int) | Text(string) | List(array<entry>)

let sampled = 8

let describe = mutation =>
  switch mutation {
  | ChildList({target, addedNodes, removedNodes}) =>
    let added = Int.toString(addedNodes->Array.length)
    let removed = Int.toString(removedNodes->Array.length)
    `${target->nodeName}+${added}-${removed}`
  | Attributes({target, attributeName}) => `${target->nodeName}@${attributeName}`
  | CharacterData({target}) => `~${target->Host.commentData}`
  }

// Preact hands over its flushes; the driver runs them once the event has been dispatched.
let rerender = ref(None)
let effects = ref(None)
Vnode.options.debounceRendering = flush => rerender := Some(flush)
Vnode.options.requestAnimationFrame = flush => effects := Some(flush)

let rec settle = () =>
  switch (rerender.contents, effects.contents) {
  | (Some(flush), _) =>
    rerender := None
    flush()
    settle()
  | (None, Some(flush)) =>
    effects := None
    flush()
    settle()
  | (None, None) => ()
  }

let run = (input: input) => {
  Store.seed(input.seed + input.salt, 1 + input.salt)
  Journal.entries := []
  let pick = Random.mulberry32(input.seed)
  let host = createElement("div")
  body->appendChild(host)
  let mounts = ref(0)
  let mount = () => {
    mounts := mounts.contents + 1
    let hint = `mount ${Int.toString(mounts.contents)}`
    Render.render(App.app({size: input.rows, depth: input.depth, breadth: input.breadth, hint}), host)
  }
  let clickAny = selector => {
    let nodes = host->querySelectorAll(selector)
    let count = nodes->Array.length
    if count > 0 {
      nodes->Array.getUnsafe(Math.Int.floor(pick() *. Int.toFloat(count)))->click
    }
  }
  let perform = step =>
    switch step {
    | "select" => clickAny(".col-md-4 a")
    | "remove" => clickAny(".col-md-1 a")
    | "bump" => clickAny(".bump")
    | "toggle" => clickAny(".toggle")
    | "fuse" => clickAny(".fuse")
    | "retry" => clickAny(".retry")
    | "type" =>
      let field = host->querySelector("#text")
      field->setValue(field->Host.value ++ input.text)
      field->dispatchEvent(makeEvent("input", {"bubbles": true}))->ignore
    | "render" => mount()
    | "remount" =>
      Render.render(Empty, host)
      mount()
    | id => host->querySelector("#" ++ id)->click
    }

  let out = []
  let observer = makeObserver(_ => ())
  if input.detail {
    observer->observe(host, {attributes: true, characterData: true, childList: true, subtree: true})
  }
  let tableRows = () => host->querySelector("tbody")->children
  let idOf = row => row->Host.firstChild->Option.mapOr("", textContent)

  let report = before => {
    let rows = tableRows()
    let count = rows->Array.length
    let text = index => Text(rows->Array.getUnsafe(index)->textContent)
    let kept = before->Array.filter(((node, id)) => node->isConnected && idOf(node) === id)
    let counts = [
      Number(count),
      Number(kept->Array.length),
      Number(host->querySelectorAll(".danger")->Array.length),
      Number(Journal.entries.contents->Array.length),
    ]
    out->Array.push(
      List(count > 0 ? counts->Array.concat([text(0), text(count / 2), text(count - 1)]) : counts),
    )
    if input.detail {
      out->Array.push(Text(host->innerHTML))
      out->Array.push(Text(observer->takeRecords->Array.map(describe)->Array.join(" ")))
    }
  }
  let sampleRows = () => {
    let rows = tableRows()
    let count = rows->Array.length
    Array.fromInitializer(~length=min(sampled, count), i => {
      let node = rows->Array.getUnsafe(i * count / sampled)
      (node, idOf(node))
    })
  }
  let play = () => {
    mount()
    settle()
    report([])
    for _ in 1 to input.repeat {
      input.script->Array.forEach(step => {
        let before = sampleRows()
        perform(step)
        settle()
        report(before)
      })
    }
    out->Array.push(Number(Random.hashString(0, host->innerHTML)))
  }
  let cleanUp = () => {
    Render.render(Empty, host)
    settle()
    observer->disconnect
    host->Host.remove
  }
  switch play() {
  | () => cleanUp()
  | exception error =>
    cleanUp()
    throw(error)
  }

  let journal = Journal.entries.contents
  out->Array.push(
    List([
      Number(host->childNodes->Array.length),
      Number(journal->Array.length),
      Number(journal->Array.reduce(0, Random.hashString)),
    ]),
  )
  if input.detail {
    out->Array.push(List(journal->Array.map(entry => Text(entry))))
  }
  out
}
