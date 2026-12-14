type hit = {score: int, id: int}

let search = (paths: array<string>, query: string) => {
  let matches = []
  if query != "" {
    for id in 0 to paths->Array.length - 1 {
      let path = paths[id]->Option.getOrThrow
      let matched = ref(0)
      let score = ref(0)
      let i = ref(0)
      while i.contents < path->String.length && matched.contents < query->String.length {
        if path->String.charCodeAtUnsafe(i.contents) == query->String.charCodeAtUnsafe(matched.contents) {
          score := score.contents + i.contents
          matched := matched.contents + 1
        }
        i := i.contents + 1
      }
      if matched.contents == query->String.length {
        matches->Array.push({score: score.contents, id})
      }
    }
    matches->Array.sort((a,b) => a.score == b.score ? Int.compare(a.id, b.id) : Int.compare(a.score, b.score))
  }
  matches->Array.slice(~start=0, ~end=40)->Array.map(m => m.id)
}

module Search = {
  @react.component
  let make = (~paths: array<string>, ~query: string) => {
    let hits = search(paths, query)
    let entries = hits->Array.map(id =>
      <li key={Int.toString(id)}>{React.string(paths[id]->Option.getOrThrow)}</li>
    )
    <aside><output>{React.string(query)}</output><ol>{React.array(entries)}</ol></aside>
  }
}

module Tree = {
  @react.component
  let make = (~tree: array<array<int>>, ~paths: array<string>, ~expanded: int) => {
    let folders = tree->Array.mapWithIndex((ids, index) => {
      let entries = if index == 0 || index == expanded {
        ids->Array.map(id => <li key={Int.toString(id)}>{React.string(paths[id]->Option.getOrThrow)}</li>)
      } else {
        []
      }
      <li key={Int.toString(index)}><b>{React.int(index)}</b><ul>{React.array(entries)}</ul></li>
    })
    <nav><ul>{React.array(folders)}</ul></nav>
  }
}

let tokenKind = word => {
  if word == "let" || word == "const" {
    "keyword"
  } else if word->String.startsWith("//") {
    "comment"
  } else if word->String.charCodeAtUnsafe(0) >= 48 && word->String.charCodeAtUnsafe(0) <= 57 {
    "number"
  } else {
    word->String.length == 1 ? "operator" : "identifier"
  }
}

module Line = {
  @react.component
  let make = (~text: string, ~severity: int) => {
    let tokens = text->String.split(" ")->Array.mapWithIndex((word, i) =>
      <span key={Int.toString(i)} className={tokenKind(word)}>{React.string(word)}{React.string(" ")}</span>
    )
    <div className={severity == 2 ? "error" : severity == 1 ? "warning" : "ok"}>{React.array(tokens)}</div>
  }
}

@react.component
let make = (~tree: array<array<int>>, ~paths: array<string>, ~expanded: int, ~query: string, ~tabs: array<int>, ~lines: array<string>, ~diagnostics: array<int>) => {
  let buttons = tabs->Array.mapWithIndex((id, i) =>
    <button key={Int.toString(id)} className={i == tabs->Array.length - 1 ? "active" : "tab"}>
      {React.string(paths[id]->Option.getOrThrow)}
    </button>
  )
  let code = lines->Array.mapWithIndex((text, i) =>
    <Line key={Int.toString(i)} text severity={diagnostics[i]->Option.getOrThrow} />
  )
  <section>
    <Tree tree paths expanded />
    <Search paths query />
    <header>{React.array(buttons)}</header>
    <pre>{React.array(code)}</pre>
  </section>
}
