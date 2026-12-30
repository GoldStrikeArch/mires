// OSC 8 links and the markers that keep track of the rows they are on.

type rec marker = {mutable line: int, link: link}
and link = {
  id: int,
  uri: string,
  // `id;;uri`, for links that name an id.
  key: option<string>,
  lines: array<marker>,
}

// Every link that is still on a row.
type t = {
  byKey: Map.t<string, link>,
  byId: Map.t<int, link>,
  mutable nextId: int,
}

let make = () => {byKey: Map.make(), byId: Map.make(), nextId: 1}

let count = links => links.byId->Map.size

let forEach = (links, f) => links.byId->Map.forEach(f)

let removeMarker = (links, marker) => {
  let {link} = marker
  let index = link.lines->Array.indexOf(marker)
  if index >= 0 {
    link.lines->Array.removeInPlace(index)
  }
  if link.lines->Array.length === 0 {
    link.key->Option.forEach(key => links.byKey->Map.delete(key)->ignore)
    links.byId->Map.delete(link.id)->ignore
  }
}

// The markers of one buffer.
module Markers = {
  type t = {mutable markers: array<marker>, links: t}

  let make = links => {markers: [], links}

  let count = t => t.markers->Array.length

  let add = (t, line, link) => {
    let marker = {line, link}
    t.markers->Array.push(marker)
    marker
  }

  let disposeIf = (t, test) =>
    if t.markers->Array.length > 0 {
      t.markers =
        t.markers->Array.filter(marker => {
          let isDisposed = test(marker)
          if isDisposed {
            marker.line = -1
            t.links->removeMarker(marker)
          }
          !isDisposed
        })
    }

  let clearLine = (t, line) => t->disposeIf(marker => marker.line === line)

  let clear = t => t->disposeIf(_ => true)

  let observer = (t): CircularList.observer => {
    onTrim: amount =>
      t->disposeIf(marker => {
        marker.line = marker.line - amount
        marker.line < 0
      }),
    onInsert: (~index, ~amount) =>
      t.markers->Array.forEach(marker =>
        if marker.line >= index {
          marker.line = marker.line + amount
        }
      ),
    onDelete: (~index, ~amount) =>
      t->disposeIf(marker => {
        let isDeleted = marker.line >= index && marker.line < index + amount
        if !isDeleted && marker.line > index {
          marker.line = marker.line - amount
        }
        isDeleted
      }),
  }
}

// Marks a row as part of a link unless it already is.
let addLine = (links, markers, id, row) =>
  switch links.byId->Map.get(id) {
  | Some(link) if !(link.lines->Array.some(marker => marker.line === row)) =>
    link.lines->Array.push(markers->Markers.add(row, link))
  | _ => ()
  }

// Registers a link on a row and returns its id; a link with a known id and URI is reused.
let register = (links, markers, ~id: option<string>, ~uri, ~row) => {
  let key = id->Option.map(id => `${id};;${uri}`)
  switch key->Option.flatMap(key => links.byKey->Map.get(key)) {
  | Some({id}) =>
    links->addLine(markers, id, row)
    id
  | None =>
    let link = {id: links.nextId, uri, key, lines: []}
    links.nextId = links.nextId + 1
    link.lines->Array.push(markers->Markers.add(row, link))
    key->Option.forEach(key => links.byKey->Map.set(key, link))
    links.byId->Map.set(link.id, link)
    link.id
  }
}
