// DeleteSet.js: the deleted clock ranges of each client.

open Model
open Lib0

let make = (): deleteSet => {clients: Map.make()}

/** Sorts the ranges of each client and joins those that touch. */
let sortAndMerge = (ds: deleteSet) =>
  ds.clients->Map.forEach(dels => {
    dels->Array.sort((a, b) => Int.toFloat(a.clock - b.clock))
    // i is the current range, j the insert position
    let j = ref(1)
    for i in 1 to Array.length(dels) - 1 {
      let left = dels->Array.getUnsafe(j.contents - 1)
      let right = dels->Array.getUnsafe(i)
      if left.clock + left.len >= right.clock {
        dels->Array.setUnsafe(
          j.contents - 1,
          {
            clock: left.clock,
            len: Math.Int.max(left.len, right.clock + right.len - left.clock),
          },
        )
      } else {
        if j.contents < i {
          dels->Array.setUnsafe(j.contents, right)
        }
        j := j.contents + 1
      }
    }
    dels->setLength(j.contents)
  })

let fromStore = store => {
  let ds = make()
  store.clients->Map.forEachWithKey((structs, client) => {
    let items = []
    let count = Array.length(structs)
    let i = ref(0)
    while i.contents < count {
      let struct = structs->Array.getUnsafe(i.contents)
      if isDeleted(struct) {
        let len = ref(struct.length)
        while i.contents + 1 < count && isDeleted(structs->Array.getUnsafe(i.contents + 1)) {
          i := i.contents + 1
          len := len.contents + (structs->Array.getUnsafe(i.contents)).length
        }
        items->Array.push({clock: struct.id.clock, len: len.contents})
      }
      i := i.contents + 1
    }
    if Array.length(items) > 0 {
      ds.clients->Map.set(client, items)
    }
  })
  ds
}

let write = (encoder, ds: deleteSet) => {
  encoder->Encoder.writeVarUint(Map.size(ds.clients))
  sortedByClient(ds.clients)->Array.forEach(((client, items)) => {
    encoder->Encoder.writeVarUint(client)
    let len = Array.length(items)
    encoder->Encoder.writeVarUint(len)
    for i in 0 to len - 1 {
      let item = items->Array.getUnsafe(i)
      encoder->Encoder.writeVarUint(item.clock)
      encoder->Encoder.writeVarUint(item.len)
    }
  })
}
