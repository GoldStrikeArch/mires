// The regular expression validator: escapes for one character. Each function leaves the character in
// `lastIntValue`.

open RegexpState

let eatControlEscape = s =>
  switch Text.toChar(current(s)) {
  | 't' => eatValue(s, 0x09)
  | 'n' => eatValue(s, 0x0a)
  | 'v' => eatValue(s, 0x0b)
  | 'f' => eatValue(s, 0x0c)
  | 'r' => eatValue(s, 0x0d)
  | _ => false
  }

let eatControlLetterEscape = s =>
  attempt(s, () => eat(s, 'c') && isControlLetter(current(s)) && eatValue(s, mod(current(s), 0x20)))

let eatZero = s => isCurrent(s, '0') && !isDecimalDigit(lookahead(s)) && eatValue(s, 0)

let eatHexEscapeSequence = s =>
  attempt(s, () =>
    eat(s, 'x') &&
    (eatFixedHexDigits(s, 2) || if s.switchU {
      raiseError(s, "Invalid escape")
    } else {
      false
    })
  )

// Eats the second half of a surrogate pair, if it follows.
let eatTrailSurrogate = (s, lead) =>
  attempt(s, () =>
    eat(s, '\\') &&
    eat(s, 'u') &&
    eatFixedHexDigits(s, 4) && {
      let trail = Float.toInt(s.lastIntValue)
      trail >= 0xdc00 &&
      trail <= 0xdfff && {
        s.lastIntValue = Int.toFloat((lead - 0xd800) * 0x400 + (trail - 0xdc00) + 0x10000)
        true
      }
    }
  )

let eatUnicodeEscape = (~forceU=false, s) => {
  let isUnicode = forceU || s.switchU
  attempt(s, () =>
    eat(s, 'u') && if eatFixedHexDigits(s, 4) {
      let lead = Float.toInt(s.lastIntValue)
      let isPair = isUnicode && lead >= 0xd800 && lead <= 0xdbff && eatTrailSurrogate(s, lead)

      if !isPair {
        s.lastIntValue = Int.toFloat(lead)
      }
      true
    } else {
      isUnicode &&
      ((eat(s, '{') && eatDigits(s, 16) && eat(s, '}') && s.lastIntValue <= 1114111.) ||
        raiseError(s, "Invalid unicode escape"))
    }
  )
}

let eatLegacyOctalEscape = s =>
  eatOctalDigit(s) && {
    let first = s.lastIntValue
    if eatOctalDigit(s) {
      let two = first *. 8. +. s.lastIntValue
      s.lastIntValue = first <= 3. && eatOctalDigit(s) ? two *. 8. +. s.lastIntValue : two
    } else {
      s.lastIntValue = first
    }
    true
  }

let eatIdentityEscape = s => {
  let code = current(s)
  let isAllowed = s.switchU
    ? isSyntaxCharacter(code) || code == ('/' :> int)
    : code != endOfPattern && code != ('c' :> int) && (!s.switchN || code != ('k' :> int))

  isAllowed && eatValue(s, code)
}

let eatCharacterEscape = s =>
  eatControlEscape(s) ||
  eatControlLetterEscape(s) ||
  eatZero(s) ||
  eatHexEscapeSequence(s) ||
  eatUnicodeEscape(s) ||
  !s.switchU && eatLegacyOctalEscape(s) ||
  eatIdentityEscape(s)
