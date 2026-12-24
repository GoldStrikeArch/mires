// The search markers of AbstractType.js: up to 80 remembered positions per list, by which an index
// is found without walking from the start.

open Model

let maxSearchMarker = 80

let nextTimestamp = doc => {
  let timestamp = doc.markerTimestamp
  doc.markerTimestamp = timestamp + 1
  timestamp
}

let overwriteMarker = (doc, marker, p, index) => {
  setMarker(marker.p, false)
  marker.p = p
  setMarker(p, true)
  marker.index = index
  marker.timestamp = nextTimestamp(doc)
}

let markPosition = (doc, searchMarker, p, index) =>
  if Array.length(searchMarker) >= maxSearchMarker {
    // override the oldest marker
    let marker = ref(searchMarker->Array.getUnsafe(0))
    for i in 1 to Array.length(searchMarker) - 1 {
      let b = searchMarker->Array.getUnsafe(i)
      if !(marker.contents.timestamp < b.timestamp) {
        marker := b
      }
    }
    overwriteMarker(doc, marker.contents, p, index)
    marker.contents
  } else {
    setMarker(p, true)
    let marker = {p, index, timestamp: nextTimestamp(doc)}
    searchMarker->Array.push(marker)
    marker
  }

/** The marker that is closest to `index`. */
let closestMarker = (searchMarker, index) =>
  if Array.length(searchMarker) === 0 {
    None
  } else {
    let marker = ref(searchMarker->Array.getUnsafe(0))
    for i in 1 to Array.length(searchMarker) - 1 {
      let b = searchMarker->Array.getUnsafe(i)
      if !(Math.Int.abs(index - marker.contents.index) < Math.Int.abs(index - b.index)) {
        marker := b
      }
    }
    Some(marker.contents)
  }

let visibleLength = item => !isDeleted(item) && isCountable(item) ? item.length : 0

let findMarker = (list, index) =>
  switch (list.start, list.searchMarker, list.doc) {
  | (Some(start), Some(searchMarker), Some(doc)) if index !== 0 =>
    let marker = closestMarker(searchMarker, index)
    let p = ref(start)
    let pindex = ref(0)
    switch marker {
    | Some(marker) =>
      p := marker.p
      pindex := marker.index
      marker.timestamp = nextTimestamp(doc)
    | None => ()
    }
    // iterate to right if possible
    let walking = ref(true)
    while walking.contents {
      switch p.contents.right {
      | Some(right) if pindex.contents < index =>
        let length = visibleLength(p.contents)
        if length > 0 && index < pindex.contents + length {
          walking := false
        } else {
          pindex := pindex.contents + length
          p := right
        }
      | _ => walking := false
      }
    }
    // iterate to left if necessary (might be that pindex > index)
    walking := true
    while walking.contents {
      switch p.contents.left {
      | Some(left) if pindex.contents > index =>
        p := left
        pindex := pindex.contents - visibleLength(left)
      | _ => walking := false
      }
    }
    // make sure that p can't be merged with its left neighbour
    walking := true
    while walking.contents {
      switch p.contents.left {
      | Some(left)
        if left.id.client === p.contents.id.client &&
          left.id.clock + left.length === p.contents.id.clock =>
        p := left
        pindex := pindex.contents - visibleLength(left)
      | _ => walking := false
      }
    }
    switch marker {
    | Some(marker)
      if Int.toFloat(Math.Int.abs(marker.index - pindex.contents)) <
      Int.toFloat(list.length) /. Int.toFloat(maxSearchMarker) =>
      // adjust existing marker
      overwriteMarker(doc, marker, p.contents, pindex.contents)
      Some(marker)
    | _ => Some(markPosition(doc, searchMarker, p.contents, pindex.contents))
    }
  | _ => None
  }

/** Moves the markers after `len` units were inserted (or, when negative, deleted) at `index`. */
let updateMarkerChanges = (searchMarker, index, len) =>
  for i in Array.length(searchMarker) - 1 downto 0 {
    let m = searchMarker->Array.getUnsafe(i)
    let removed = if len > 0 {
      setMarker(m.p, false)
      // iterate the marker to the previous undeleted countable position
      let p = ref(Some(m.p))
      let walking = ref(true)
      while walking.contents {
        switch p.contents {
        | Some(item) if isDeleted(item) || !isCountable(item) =>
          p := item.left
          switch item.left {
          | Some(left) if !isDeleted(left) && isCountable(left) => m.index = m.index - left.length
          | _ => ()
          }
        | _ => walking := false
        }
      }
      switch p.contents {
      | Some(item) if !isMarked(item) =>
        m.p = item
        setMarker(item, true)
        false
      | _ =>
        // the updated position is gone or is already marked
        searchMarker->removeAt(i, 1)
        true
      }
    } else {
      false
    }
    if !removed && (index < m.index || (len > 0 && index === m.index)) {
      m.index = Math.Int.max(index, m.index + len)
    }
  }

/** `updateMarkerChanges` for the markers of a type, if it has any. */
let updateOf = (list, index, len) =>
  switch list.searchMarker {
  | Some(searchMarker) => updateMarkerChanges(searchMarker, index, len)
  | None => ()
  }
