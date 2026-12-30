open Model

let isHighSurrogate = unit => unit->Int.bitwiseAnd(0xfc00) == 0xd800
let isLowSurrogate = unit => unit->Int.bitwiseAnd(0xfc00) == 0xdc00
let unitAt = String.charCodeAtUnsafe

let commonStart = (a, b) => {
  let shorter = Math.Int.min(a->String.length, b->String.length)
  let rec go = i => i < shorter && a->unitAt(i) == b->unitAt(i) ? go(i + 1) : i
  let i = go(0)
  let splitsPair =
    i > 0 && i < shorter && isHighSurrogate(a->unitAt(i - 1)) && isLowSurrogate(a->unitAt(i))
  splitsPair ? i - 1 : i
}

let commonEnd = (a, b) => {
  let lengthA = a->String.length
  let lengthB = b->String.length
  let shorter = Math.Int.min(lengthA, lengthB)
  let rec go = n =>
    n < shorter && a->unitAt(lengthA - n - 1) == b->unitAt(lengthB - n - 1) ? go(n + 1) : n
  let n = go(0)
  let splitsPair =
    n > 0 &&
    n < shorter &&
    isHighSurrogate(a->unitAt(lengthA - n - 1)) &&
    isLowSurrogate(a->unitAt(lengthA - n))
  splitsPair ? n - 1 : n
}

/** The first position where two fragments differ. */
let rec findStart = (a, b, pos) => {
  let rec go = (i, pos) =>
    switch (a->Fragment.maybeChild(i), b->Fragment.maybeChild(i)) {
    | (None, None) => None
    | (None, _) | (_, None) => Some(pos)
    | (Some(childA), Some(childB)) =>
      if childA === childB {
        go(i + 1, pos + nodeSize(childA))
      } else if !Fragment.sameMarkup(childA, childB) {
        Some(pos)
      } else {
        switch findStartInside(childA, childB, pos) {
        | Some(_) as found => found
        | None => go(i + 1, pos + nodeSize(childA))
        }
      }
    }
  go(0, pos)
}

and findStartInside = (a, b, pos) =>
  switch (a.body, b.body) {
  | (Text(a), Text(b)) => a == b ? None : Some(pos + commonStart(a, b))
  | _ => findStart(content(a), content(b), pos + 1)
  }

/** The last position where two fragments differ, in each of them. */
let rec findEnd = (a, b, posA, posB) => {
  let rec go = (i, j, posA, posB) =>
    switch (a->Fragment.maybeChild(i), b->Fragment.maybeChild(j)) {
    | (None, None) => None
    | (None, _) | (_, None) => Some((posA, posB))
    | (Some(childA), Some(childB)) =>
      let size = nodeSize(childA)
      if childA === childB {
        go(i - 1, j - 1, posA - size, posB - size)
      } else if !Fragment.sameMarkup(childA, childB) {
        Some((posA, posB))
      } else {
        switch findEndInside(childA, childB, posA, posB) {
        | Some(_) as found => found
        | None => go(i - 1, j - 1, posA - size, posB - size)
        }
      }
    }
  go(Fragment.childCount(a) - 1, Fragment.childCount(b) - 1, posA, posB)
}

and findEndInside = (a, b, posA, posB) =>
  switch (a.body, b.body) {
  | (Text(a), Text(b)) if a == b => None
  | (Text(a), Text(b)) =>
    let same = commonEnd(a, b)
    Some((posA - same, posB - same))
  | _ => findEnd(content(a), content(b), posA - 1, posB - 1)
  }
