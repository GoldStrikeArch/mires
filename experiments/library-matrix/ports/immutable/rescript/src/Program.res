// The seeded program of libraries/immutable/reference.mjs.

type input = {
  seed: int,
  salt: int,
  keyStyle: string,
  stride: int,
  keys: int,
  mapOps: int,
  listOps: int,
  keep: int,
  detail: bool,
}

/** `Math.imul`: ReScript's `*` rounds before it wraps. */
let imul = Math.Int.imul

let mix = (hash, value) => imul(hash, 31) + value

let textHash = text => {
  let hash = ref(0)
  for i in 0 to String.length(text) - 1 {
    hash := mix(hash.contents, text->String.charCodeAtUnsafe(i))
  }
  hash.contents
}

let mulberry32 = seed => {
  let state = ref(seed)
  () => {
    state := state.contents + 0x6d2b79f5
    let t = imul(state.contents ^^^ state.contents >>> 15, 1 ||| state.contents)
    let t = t + imul(t ^^^ t >>> 7, 61 ||| t) ^^^ t
    let t = t ^^^ t >>> 14
    // ReScript drops `>>> 0` on an int, so read the sign bit apart.
    (t < 0 ? Int.toFloat(t) +. 4294967296. : Int.toFloat(t)) /. 4294967296.
  }
}

module MapPhase = (Key: Keys.Key) => {
  module Map = ImmutableMap.Make(Key)

  let run = (input, key: int => Key.t, keyHash: Key.t => int, next, int, out) => {
    let randomKey = () => key(int(input.keys))
    let map = ref(Map.empty)
    let versions = []
    let found = ref(0)
    for i in 0 to input.mapOps - 1 {
      let r = next()
      if r < 0.6 {
        map := map.contents->Map.set(randomKey(), i)
      } else if r < 0.8 {
        map := map.contents->Map.remove(randomKey())
      } else if r < 0.95 {
        found := mix(found.contents, map.contents->Map.get(randomKey(), -1))
      } else if r < 0.99 {
        map := map.contents->Map.update(randomKey(), 0, value => value + 1)
      } else {
        map :=
          map.contents->Map.withMutations(draft =>
            for j in 0 to 31 {
              if mod(j, 4) === 3 {
                draft->Map.remove(randomKey())->ignore
              } else {
                draft->Map.set(randomKey(), i + j)->ignore
              }
            }
          )
      }
      if input.keep > 0 && mod(i, input.keep) === 0 {
        versions->Array.push(map.contents)
      }
      if input.detail {
        out->Array.push([map.contents.size, found.contents])
      }
    }
    versions->Array.push(map.contents)
    versions->Array.forEach(version => {
      let hits = ref(0)
      for _ in 0 to 15 {
        if version->Map.has(randomKey()) {
          hits := hits.contents + 1
        }
      }
      out->Array.push([version.size, hits.contents])
    })
    let order = ref(0)
    map.contents->Map.forEach((value, key) => {
      order := mix(mix(order.contents, keyHash(key)), value)
    })
    out->Array.push([map.contents.size, found.contents, order.contents])
  }
}

module TextPhase = MapPhase(Keys.Text)
module NumberPhase = MapPhase(Keys.Number)

let runList = (input, next, int, out) => {
  module List = ImmutableList
  let list = ref(List.empty())
  let versions = []
  let found = ref(0)
  for i in 0 to input.listOps - 1 {
    let r = next()
    let current = list.contents
    if r < 0.5 {
      list := current->List.push(i + input.salt)
    } else if r < 0.75 {
      if current.size > 0 {
        list := current->List.set(int(current.size), i - input.salt)
      }
    } else if r < 0.9 {
      found :=
        mix(found.contents, current.size > 0 ? current->List.get(int(current.size), -1) : -1)
    } else if r < 0.94 {
      list := current->List.pop
    } else if r < 0.97 {
      list := current->List.unshift(-i - input.salt)
    } else if r < 0.99 {
      list := current->List.shift
    } else if r < 0.995 {
      let start = int(3)
      list := current->List.slice(start, current.size - int(3))
    } else {
      list :=
        current->List.withMutations(draft =>
          for j in 0 to 31 {
            draft->List.push(i + j)->ignore
          }
        )
    }
    if input.keep > 0 && mod(i, input.keep) === 0 {
      versions->Array.push(list.contents)
    }
    if input.detail {
      out->Array.push([list.contents.size, found.contents])
    }
  }
  versions->Array.push(list.contents)
  versions->Array.forEach(version => {
    let sample = ref(0)
    for _ in 0 to 15 {
      sample :=
        mix(sample.contents, version.size > 0 ? version->List.get(int(version.size), -1) : -1)
    }
    out->Array.push([version.size, sample.contents])
  })
  let order = ref(0)
  list.contents->List.forEach(value => order := mix(order.contents, value))
  out->Array.push([list.contents.size, found.contents, order.contents])
}

let run = (input): array<array<int>> => {
  let next = mulberry32(input.seed)
  let int = n => (next() *. Int.toFloat(n))->Float.toInt
  let out = []
  switch input.keyStyle {
  | "int" => NumberPhase.run(input, n => imul(n, input.stride) + input.salt, k => k, next, int, out)
  | "collide" =>
    // Every key has the same length and the same hash: "Aa" and "BB" hash alike.
    let key = n => {
      let text = ref("s" ++ Int.toString(input.salt) ++ "-")
      for bit in 0 to 7 {
        text := text.contents ++ ((n >> bit &&& 1) === 1 ? "BB" : "Aa")
      }
      text.contents
    }
    TextPhase.run(input, key, textHash, next, int, out)
  | _ => TextPhase.run(input, n => "k" ++ Float.toString(Int.toFloat(n) +. Int.toFloat(input.salt)), textHash, next, int, out)
  }
  runList(input, next, int, out)
  out
}
