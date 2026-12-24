// Entry of the ReScript port: the seeded program of libraries/yjs/reference.mjs. The input record is
// the corpus object itself (no conversion). The result is a JS array of rows.

open Model

type input = {
  seed: int,
  salt: int,
  peers: int,
  edits: int,
  syncEvery: int,
  keys: int,
  detail: bool,
}

/** A cell of a result row. */
type cell
external cell: 'a => cell = "%identity"

/** A seeded generator of [0, 1). */
let mulberry32 = seed => {
  let state = ref(Int.bitwiseOr(seed, 0))
  () => {
    state := state.contents + 0x6d2b79f5
    let s = state.contents
    let t = Math.Int.imul(Int.bitwiseXor(s, Int.shiftRightUnsigned(s, 15)), Int.bitwiseOr(1, s))
    let t = Int.bitwiseXor(
      t + Math.Int.imul(Int.bitwiseXor(t, Int.shiftRightUnsigned(t, 7)), Int.bitwiseOr(61, t)),
      t,
    )
    let r = Int.bitwiseXor(t, Int.shiftRightUnsigned(t, 14))
    // the unsigned reading of r
    (r < 0 ? Int.toFloat(r) +. 4294967296. : Int.toFloat(r)) /. 4294967296.
  }
}

let mix = (hash, value) => Math.Int.imul(hash, 31) + value

let hashBytes = (hash, bytes) => {
  let hash = ref(hash)
  for i in 0 to TypedArray.length(bytes) - 1 {
    hash := mix(hash.contents, bytes->Lib0.getByte(i))
  }
  hash.contents
}

let hashString = (hash, string) => {
  let hash = ref(hash)
  for i in 0 to String.length(string) - 1 {
    hash := mix(hash.contents, string->String.charCodeAtUnsafe(i))
  }
  hash.contents
}

let letters = "etaoinshrdlucmfwypvbgkjqxz      ETAOIN.,;0123456789\n"

type entry = {from: int, update: Uint8Array.t}

type peer = {
  doc: doc,
  text: sharedType,
  map: sharedType,
  list: sharedType,
  mutable cursor: int,
  mutable seen: int,
}

let plainValue = value =>
  switch value {
  | Plain(value) => value
  | Shared(_) => throw(Lib0.Unexpected_case)
  }

let sharedValue = value =>
  switch value {
  | Some(Shared(shared)) => shared
  | _ => throw(Lib0.Unexpected_case)
  }

let run = (input: input) => {
  let next = mulberry32(input.seed)
  let int = n => Math.Int.floor(next() *. Int.toFloat(n))
  let content = mulberry32(input.seed + input.salt)
  let pick = n => Math.Int.floor(content() *. Int.toFloat(n))
  let word = length => {
    let s = ref("")
    for _ in 1 to length {
      s := s.contents ++ letters->String.charAt(pick(String.length(letters)))
    }
    s.contents
  }
  let value = (): Lib0.any =>
    switch int(6) {
    | 0 => Number(Int.toFloat(pick(200) - 100))
    | 1 => Number(Int.toFloat(pick(1000000)) *. 1000.)
    | 2 => Number(Int.toFloat(pick(64)) /. 8. +. 0.125)
    | 3 => Number(Int.toFloat(pick(1000)) /. 7. +. 0.1)
    | 4 => Boolean(pick(2) === 1)
    | _ => String(word(3 + int(6)))
    }

  let log = []
  let open_ = clientId => {
    let doc = Doc.make(clientId)
    doc->Transaction.on("update", (update, origin) =>
      switch update {
      | Some(update) if origin !== Some("remote") => log->Array.push({from: clientId, update})
      | _ => ()
      }
    )
    let text = doc->Doc.getText("text")
    let map = doc->Doc.getMap("map")
    let list = doc->Doc.getArray("list")
    {doc, text, map, list, cursor: 0, seen: 0}
  }
  let peers = Array.fromInitializer(~length=input.peers, i => open_(1000 + i * 77))

  let sync = peer =>
    while peer.seen < Array.length(log) {
      let {from, update} = log->Array.getUnsafe(peer.seen)
      if from !== peer.doc.clientId {
        Update.applyUpdate(peer.doc, update, "remote")
      }
      peer.seen = peer.seen + 1
    }

  let edit = peer => {
    let {doc, text, map, list} = peer
    let op = int(100)
    if op < 50 {
      // Typing at a cursor that sometimes jumps.
      if int(12) === 0 || peer.cursor > text.length {
        peer.cursor = int(text.length + 1)
      }
      let typed = word(1 + (int(10) === 0 ? int(40) : int(3)))
      text->YText.insert(peer.cursor, typed)
      peer.cursor = peer.cursor + String.length(typed)
    } else if op < 62 {
      let length = Math.Int.min(text.length, 1 + (int(8) === 0 ? int(30) : int(3)))
      if length > 0 {
        let at = int(text.length - length + 1)
        text->YText.delete(at, length)
        peer.cursor = at
      }
    } else if op < 72 {
      let key = "key" ++ Int.toString(int(input.keys))
      map->YMap.set(key, Plain(value()))
    } else if op < 75 {
      map->YMap.delete("key" ++ Int.toString(int(input.keys)))
    } else if op < 85 {
      Transaction.transact(doc, _ => {
        let item = makeMap()
        list->YArray.insert(int(list.length + 1), [Shared(item)])
        item->YMap.set("title", Plain(String(word(4 + int(12)))))
        item->YMap.set("done", Plain(Boolean(false)))
        let number = pick(10)
        let string = word(3)
        let rank = pick(5)
        let pinned = pick(2) === 1
        let fields = dict{"rank": Lib0.Number(Int.toFloat(rank)), "pinned": Lib0.Boolean(pinned)}
        let tags: array<Lib0.any> = [Number(Int.toFloat(number)), String(string), Object(fields)]
        item->YMap.set("tags", Plain(Array(tags)))
      })
    } else if op < 95 {
      if list.length > 0 {
        let item = sharedValue(list->YArray.get(int(list.length)))
        if int(2) === 0 {
          let done = plainValue(item->YMap.get("done")) === Boolean(true)
          item->YMap.set("done", Plain(Boolean(!done)))
        } else {
          item->YMap.set("title", Plain(String(word(4 + int(12)))))
        }
      }
    } else if list.length > 0 {
      list->YArray.delete(int(list.length), 1)
    }
  }

  let plain = value => {
    let item = sharedValue(Some(value))
    let title = plainValue(item->YMap.get("title"))
    let done = plainValue(item->YMap.get("done"))
    [title, done, plainValue(item->YMap.get("tags"))]
  }

  for _ in 1 to input.edits {
    edit(peers->Array.getUnsafe(int(Array.length(peers))))
    if int(input.syncEvery) === 0 {
      sync(peers->Array.getUnsafe(int(Array.length(peers))))
    }
  }
  peers->Array.forEach(sync)

  let out = []
  let bytes = ref(0)
  let hash = ref(0)
  log->Array.forEach(({update}) => {
    bytes := bytes.contents + TypedArray.length(update)
    hash := hashBytes(hash.contents, update)
  })
  out->Array.push([cell(Array.length(log)), cell(bytes.contents), cell(hash.contents)])

  let first = peers->Array.getUnsafe(0)
  let reader = open_(1)
  Update.applyUpdate(reader.doc, Update.encodeStateAsUpdate(first.doc), "remote")
  peers
  ->Array.concat([reader])
  ->Array.forEach(({doc, text, map, list}) => {
    let structs = ref(0)
    doc.store.clients->Map.forEach(items => structs := structs.contents + Array.length(items))
    let keys = YMap.keys(map)
    keys->Array.sort(String.compare)
    let text = YText.toString(text)
    let map = keys->Array.map(key => (key, plainValue(map->YMap.get(key))))
    let list = list->YArray.map(plain)
    let state = Update.encodeStateAsUpdate(doc)
    out->Array.push([
      cell(String.length(text)),
      cell(hashString(0, text)),
      cell(Array.length(map)),
      cell(Array.length(list)),
      cell(structs.contents),
      cell(TypedArray.length(state)),
      cell(hashBytes(0, state)),
      cell(hashBytes(0, Update.encodeStateVector(doc))),
    ])
    if input.detail {
      out->Array.push([cell(text), cell(map), cell(list)])
    }
  })

  // What a reconnecting peer with an old copy is sent.
  let late = open_(2)
  for i in 0 to Array.length(log) / 2 - 1 {
    Update.applyUpdate(late.doc, (log->Array.getUnsafe(i)).update, "remote")
  }
  let missing = Update.encodeStateAsUpdate(first.doc, ~target=Update.encodeStateVector(late.doc))
  Update.applyUpdate(late.doc, missing, "remote")
  let state = Update.encodeStateAsUpdate(late.doc)
  out->Array.push([
    cell(TypedArray.length(missing)),
    cell(hashBytes(0, missing)),
    cell(hashBytes(0, state)),
  ])
  out
}
