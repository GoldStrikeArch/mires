// Several people edit one shared document with Yjs: text, a map, a list of records. Each peer
// broadcasts its updates, the others apply them in batches, and at the end a new peer loads the
// document from one full update.
import { Doc, Map as YMap, applyUpdate, encodeStateAsUpdate, encodeStateVector } from '../../node_modules/yjs/matrix-entry.mjs'

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (h, v) => (Math.imul(h, 31) + v) | 0
const hashBytes = (h, bytes) => {
  for (let i = 0; i < bytes.length; i++) h = mix(h, bytes[i])
  return h
}
const hashString = (h, s) => {
  for (let i = 0; i < s.length; i++) h = mix(h, s.charCodeAt(i))
  return h
}

const LETTERS = 'etaoinshrdlucmfwypvbgkjqxz      ETAOIN.,;0123456789\n'

export function run(input) {
  const next = mulberry32(input.seed)
  const int = (n) => Math.floor(next() * n)
  const content = mulberry32(input.seed + input.salt)
  const pick = (n) => Math.floor(content() * n)
  const word = (length) => {
    let s = ''
    for (let i = 0; i < length; i++) s += LETTERS[pick(LETTERS.length)]
    return s
  }
  const value = () => {
    switch (int(6)) {
      case 0: return pick(200) - 100
      case 1: return pick(1000000) * 1000
      case 2: return pick(64) / 8 + 0.125
      case 3: return pick(1000) / 7 + 0.1
      case 4: return pick(2) === 1
      default: return word(3 + int(6))
    }
  }

  const log = []
  const open = (clientID) => {
    const doc = new Doc()
    doc.clientID = clientID
    doc.on('update', (update, origin) => { if (origin !== 'remote') log.push({ from: clientID, update }) })
    return { doc, text: doc.getText('text'), map: doc.getMap('map'), list: doc.getArray('list'), cursor: 0, seen: 0 }
  }
  const peers = Array.from({ length: input.peers }, (_, i) => open(1000 + i * 77))
  let hash = 0

  const sync = (peer) => {
    for (; peer.seen < log.length; peer.seen++) {
      const { from, update } = log[peer.seen]
      if (from !== peer.doc.clientID) applyUpdate(peer.doc, update, 'remote')
    }
  }

  const edit = (peer) => {
    const { doc, text, map, list } = peer
    const op = int(100)
    if (op < 50) {
      // Typing at a cursor that sometimes jumps.
      if (int(12) === 0 || peer.cursor > text.length) peer.cursor = int(text.length + 1)
      const typed = word(1 + (int(10) === 0 ? int(40) : int(3)))
      text.insert(peer.cursor, typed)
      peer.cursor += typed.length
    } else if (op < 62) {
      const length = Math.min(text.length, 1 + (int(8) === 0 ? int(30) : int(3)))
      if (length > 0) {
        const at = int(text.length - length + 1)
        text.delete(at, length)
        peer.cursor = at
      }
    } else if (op < 72) map.set('key' + int(input.keys), value())
    else if (op < 75) map.delete('key' + int(input.keys))
    else if (op < 85) {
      doc.transact(() => {
        const item = new YMap()
        list.insert(int(list.length + 1), [item])
        item.set('title', word(4 + int(12)))
        item.set('done', false)
        item.set('tags', [pick(10), word(3), { rank: pick(5), pinned: pick(2) === 1 }])
      })
    } else if (op < 95) {
      if (list.length > 0) {
        const item = list.get(int(list.length))
        if (int(2) === 0) item.set('done', !item.get('done'))
        else item.set('title', word(4 + int(12)))
      }
    } else if (list.length > 0) list.delete(int(list.length), 1)
  }

  const plain = (item) => [item.get('title'), item.get('done'), item.get('tags')]
  const read = ({ doc, text, map, list }) => {
    let structs = 0
    for (const items of doc.store.clients.values()) structs += items.length
    const keys = [...map.keys()].sort()
    return { text: text.toString(), map: keys.map((key) => [key, map.get(key)]), list: list.map(plain), structs }
  }

  for (let i = 0; i < input.edits; i++) {
    const peer = peers[int(peers.length)]
    edit(peer)
    if (int(input.syncEvery) === 0) sync(peers[int(peers.length)])
  }
  for (const peer of peers) sync(peer)

  const out = []
  let bytes = 0
  for (const { update } of log) {
    bytes += update.length
    hash = hashBytes(hash, update)
  }
  out.push([log.length, bytes, hash])
  const reader = open(1)
  applyUpdate(reader.doc, encodeStateAsUpdate(peers[0].doc), 'remote')
  for (const peer of [...peers, reader]) {
    const { text, map, list, structs } = read(peer)
    const state = encodeStateAsUpdate(peer.doc)
    out.push([text.length, hashString(0, text), map.length, list.length, structs, state.length, hashBytes(0, state),
      hashBytes(0, encodeStateVector(peer.doc))])
    if (input.detail) out.push([text, map, list])
  }
  // What a reconnecting peer with an old copy is sent.
  const late = open(2)
  for (let i = 0; i < log.length >> 1; i++) applyUpdate(late.doc, log[i].update, 'remote')
  const missing = encodeStateAsUpdate(peers[0].doc, encodeStateVector(late.doc))
  applyUpdate(late.doc, missing, 'remote')
  out.push([missing.length, hashBytes(0, missing), hashBytes(0, encodeStateAsUpdate(late.doc))])
  return out
}
