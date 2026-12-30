// command-score: how well a typed text matches a command.
let continueMatch = 1.
let spaceWordJump = 0.9
let nonSpaceWordJump = 0.8
let characterJump = 0.17
let transposition = 0.1
let skipped = 0.999
let caseMismatch = 0.9999
let notComplete = 0.99

let isGap = /[\\\/_+.#"@\[\(\{&]/
let countGaps = /[\\\/_+.#"@\[\(\{&]/g
let isSpace = /[\s-]/
let countSpace = /[\s-]/g

let formatInput = text => text->String.toLowerCase->String.replaceRegExp(countSpace, " ")

let commandScore = (text, query, aliases) => {
  let text = aliases->Array.length > 0 ? `${text} ${aliases->Array.join(" ")}` : text
  let lowerText = formatInput(text)
  let lowerQuery = formatInput(query)
  let results = Dict.make()

  // The factor for the characters between `from` and `until` that `pattern` matches.
  let penalty = (from, until, pattern) =>
    switch text->String.slice(~start=from, ~end=until)->String.match(pattern) {
    | Some(breaks) if from > 0 => Math.pow(skipped, ~exp=breaks->Array.length->Int.toFloat)
    | _ => 1.
    }

  let rec score = (from, at) =>
    if at === query->String.length {
      from === text->String.length ? continueMatch : notComplete
    } else {
      let key = `${from->Int.toString},${at->Int.toString}`
      switch results->Dict.get(key) {
      | Some(known) => known
      | None =>
        let wanted = lowerQuery->String.charAt(at)
        let after = lowerQuery->String.charAt(at + 1)
        let highScore = ref(0.)
        let index = ref(lowerText->String.indexOfFrom(wanted, from))
        while index.contents >= 0 {
          let place = index.contents
          let current = ref(score(place + 1, at + 1))
          if current.contents > highScore.contents {
            let before = text->String.charAt(place - 1)
            if place === from {
              current := current.contents *. continueMatch
            } else if isGap->RegExp.test(before) {
              current := current.contents *. nonSpaceWordJump *. penalty(from, place - 1, countGaps)
            } else if isSpace->RegExp.test(before) {
              current := current.contents *. spaceWordJump *. penalty(from, place - 1, countSpace)
            } else {
              current := current.contents *. characterJump
              if from > 0 {
                current := current.contents *. Math.pow(skipped, ~exp=Int.toFloat(place - from))
              }
            }
            if text->String.charAt(place) !== query->String.charAt(at) {
              current := current.contents *. caseMismatch
            }
          }
          let before = lowerText->String.charAt(place - 1)
          if (
            (current.contents < transposition && before === after) ||
              (after === wanted && before !== wanted)
          ) {
            let transposed = score(place + 1, at + 2) *. transposition
            if transposed > current.contents {
              current := transposed
            }
          }
          if current.contents > highScore.contents {
            highScore := current.contents
          }
          index := lowerText->String.indexOfFrom(wanted, place + 1)
        }
        results->Dict.set(key, highScore.contents)
        highScore.contents
      }
    }
  score(0, 0)
}
