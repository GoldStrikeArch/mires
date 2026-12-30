// A pipeline of step maps. A mirror records that one map undoes another: a position deleted by the
// first is then recovered at the second.

type t = {
  mutable maps: array<StepMap.t>,
  mutable mirrors: option<array<(int, int)>>,
  from: int,
  mutable to: int,
  /** False while the arrays are shared with the mapping that this is a slice of. */
  mutable ownsData: bool,
}

let make = () => {maps: [], mirrors: None, from: 0, to: 0, ownsData: true}
let slice = (mapping, from) => {
  ...mapping,
  from,
  to: mapping.maps->Array.length,
  ownsData: false,
}

let mirrorOf = (mapping, n) =>
  mapping.mirrors->Option.flatMap(mirrors =>
    mirrors->Array.findMap(((a, b)) =>
      if a == n {
        Some(b)
      } else if b == n {
        Some(a)
      } else {
        None
      }
    )
  )

let setMirror = (mapping, n, m) =>
  switch mapping.mirrors {
  | Some(mirrors) => mirrors->Array.push((n, m))
  | None => mapping.mirrors = Some([(n, m)])
  }

let appendMap = (mapping, map, ~mirror=?) => {
  if !mapping.ownsData {
    mapping.maps = mapping.maps->Array.copy
    mapping.mirrors = mapping.mirrors->Option.map(Array.copy)
    mapping.ownsData = true
  }
  mapping.maps->Array.push(map)
  mapping.to = mapping.maps->Array.length
  mirror->Option.forEach(mirror => mapping->setMirror(mapping.to - 1, mirror))
}

/** The later map that undoes the map at `n`, if it is part of this slice. */
let mirrorAhead = (mapping, n) =>
  mapping->mirrorOf(n)->Option.filter(mirror => mirror > n && mirror < mapping.to)

let appendInverted = (target, mapping) => {
  let total = target.maps->Array.length + mapping.to - mapping.from
  for i in mapping.to - 1 downto mapping.from {
    let mirror = mapping->mirrorAhead(i)->Option.map(mirror => total - (mirror - mapping.from) - 1)
    target->appendMap(StepMap.invert(mapping.maps->Array.getUnsafe(i)), ~mirror?)
  }
}

let invert = mapping => {
  let inverse = make()
  inverse->appendInverted(mapping)
  inverse
}

let mapResult = (mapping, pos, ~assoc=1): StepMap.result => {
  let rec go = (i, pos, deletion): StepMap.result =>
    if i >= mapping.to {
      {pos, deletion, recover: None}
    } else {
      let result = mapping.maps->Array.getUnsafe(i)->StepMap.mapResult(pos, ~assoc)
      let mirror =
        result.recover->Option.flatMap(recovery =>
          mapping->mirrorAhead(i)->Option.map(mirror => (mirror, recovery))
        )
      switch mirror {
      | Some((mirror, recovery)) =>
        let map = mapping.maps->Array.getUnsafe(mirror)
        go(mirror + 1, map->StepMap.recover(recovery), deletion)
      | None => go(i + 1, result.pos, StepMap.mergeDeletions(deletion, result.deletion))
      }
    }
  go(mapping.from, pos, StepMap.nothingDeleted)
}

let map = (mapping, pos, ~assoc=1) =>
  if mapping.mirrors->Option.isSome {
    mapResult(mapping, pos, ~assoc).pos
  } else {
    let pos = ref(pos)
    for i in mapping.from to mapping.to - 1 {
      pos := mapping.maps->Array.getUnsafe(i)->StepMap.map(pos.contents, ~assoc)
    }
    pos.contents
  }
