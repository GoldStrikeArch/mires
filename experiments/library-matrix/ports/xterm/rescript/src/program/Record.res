// A running hash and the replies of the terminal.
type t = {
  detail: bool,
  mutable hash: int,
  mutable replyCount: int,
  // Kept with `detail` only.
  replies: array<string>,
}

let make = (~detail) => {detail, hash: 17, replyCount: 0, replies: []}

@val external imul: (int, int) => int = "Math.imul"

let add = (record, value) => record.hash = imul(record.hash, 31) + value

let addBool = (record, value) => record->add(value ? 1 : 0)

let addText = (record, text) =>
  for i in 0 to text->String.length - 1 {
    record->add(text->String.charCodeAtUnsafe(i))
  }

let addReply = (record, reply) => {
  record.replyCount = record.replyCount + 1
  record->addText(reply)
  if record.detail {
    record.replies->Array.push(reply)
  }
}
