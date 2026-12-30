// The regular expression validator: character classes, their set notation and class escapes.

open RegexpState

// What a class construct can match: nothing was eaten, single characters, or other strings too.
type charSet = Nothing | Characters | Strings

// Like `attempt` for constructs that match a set.
let attemptSet = (s, parse) => {
  let start = s.pos
  let result = parse()
  if result == Nothing {
    s.pos = start
  }
  result
}

// Class escapes

let eatPropertyName = (s, isAllowed) => {
  let rec eat = name => {
    let code = current(s)
    if isAllowed(code) {
      advance(s)
      eat(name ++ Text.ofCode(code))
    } else {
      name
    }
  }

  eat("")
}

let isNameCharacter = code => isControlLetter(code) || code == ('_' :> int)
let eatPropertyValue = s =>
  eatPropertyName(s, code => isNameCharacter(code) || isDecimalDigit(code))

// Eats a lone name or general category.
let eatLoneProperty = s => {
  let {ecmaVersion} = s
  switch eatPropertyValue(s) {
  | "" => Nothing
  | name if UnicodeProperties.isBinary(~ecmaVersion, name) => Characters
  | name if s.switchV && UnicodeProperties.isOfStrings(~ecmaVersion, name) => Strings
  | _ => raiseError(s, "Invalid property name")
  }
}

// Eats `name=value`, or a lone name.
let eatPropertyExpression = s => {
  let start = s.pos
  let name = eatPropertyName(s, isNameCharacter)
  let value = name != "" && eat(s, '=') ? eatPropertyValue(s) : ""
  if value != "" {
    switch UnicodeProperties.hasValue(~ecmaVersion=s.ecmaVersion, name, value) {
    | Some(true) => Characters
    | Some(false) => raiseError(s, "Invalid property value")
    | None => raiseError(s, "Invalid property name")
    }
  } else {
    s.pos = start
    eatLoneProperty(s)
  }
}

// Eats `d`, `p{..}` and the like after a backslash.
let eatCharacterClassEscape = s => {
  let code = current(s)
  if isOneOf(code, "dDsSwW") {
    ignore(eatValue(s, -1))
    Characters
  } else if s.switchU && s.ecmaVersion >= 9 && isOneOf(code, "pP") {
    ignore(eatValue(s, -1))
    let result = if eat(s, '{') {
      eatPropertyExpression(s)
    } else {
      Nothing
    }
    if result == Nothing || !eat(s, '}') || (code == ('P' :> int) && result == Strings) {
      raiseError(s, "Invalid property name")
    }
    result
  } else {
    Nothing
  }
}

// Ranges

// The value of an atom that stands for more than one character.
let classValue = -1.

let eatClassControlLetter = s =>
  attempt(s, () =>
    // `\c` takes digits and the underscore only in a class.
    eat(s, 'c') && {
      let code = current(s)
      (isDecimalDigit(code) || code == ('_' :> int)) && eatValue(s, mod(code, 0x20))
    }
  )

let eatClassEscape = s =>
  if isCurrent(s, 'b') {
    eatValue(s, 0x08)
  } else if s.switchU && isCurrent(s, '-') {
    eatValue(s, ('-' :> int))
  } else {
    (!s.switchU && eatClassControlLetter(s)) ||
    eatCharacterClassEscape(s) != Nothing ||
    RegexpEscapes.eatCharacterEscape(s)
  }

let eatClassAtom = s => {
  let eatEscape = () =>
    eat(s, '\\') &&
    (eatClassEscape(s) ||
    (s.switchU &&
    // Make the same message as V8.
    raiseError(s, isOneOf(current(s), "c01234567") ? "Invalid class escape" : "Invalid escape")))

  attempt(s, eatEscape) || {
    let code = current(s)
    code != endOfPattern && code != (']' :> int) && eatValue(s, code)
  }
}

let rec eatClassRanges = s =>
  if eatClassAtom(s) {
    let left = s.lastIntValue
    if eat(s, '-') && eatClassAtom(s) {
      let right = s.lastIntValue
      let hasClass = left == classValue || right == classValue
      if s.switchU && hasClass {
        raiseError(s, "Invalid character class")
      }
      if !hasClass && left > right {
        raiseError(s, "Range out of order in character class")
      }
    }
    eatClassRanges(s)
  }

// Set notation, with the `v` flag

let raiseInvalidCharacter = s => raiseError(s, "Invalid character in character class")

let eatClassSetCharacter = s =>
  if isCurrent(s, '\\') {
    attempt(s, () => {
      advance(s)
      RegexpEscapes.eatCharacterEscape(s) || {
        let code = current(s)
        isOneOf(code, "!#%&,-:;<=>@`~")
          ? eatValue(s, code)
          : code == ('b' :> int) && eatValue(s, 0x08)
      }
    })
  } else {
    let code = current(s)
    let isDoubled = code == lookahead(s) && isOneOf(code, "!#$%&*+,.:;<=>?@^`~")
    !(code == endOfPattern || isDoubled || isOneOf(code, "()-/[\\]{|}")) && eatValue(s, code)
  }

let eatClassSetRange = s =>
  attempt(s, () =>
    eatClassSetCharacter(s) && {
      let left = s.lastIntValue
      eat(s, '-') &&
      eatClassSetCharacter(s) &&
      (left <= s.lastIntValue || raiseError(s, "Range out of order in character class"))
    }
  )

let eatClassString = s => {
  let rec count = n => eatClassSetCharacter(s) ? count(n + 1) : n
  count(0) == 1 ? Characters : Strings
}

// Eats the escape `\q`, whose braces hold strings separated by bars.
let eatClassStringDisjunction = s => {
  let rec eatStrings = result =>
    if eat(s, '|') {
      eatStrings(eatClassString(s) == Strings ? Strings : result)
    } else {
      result
    }

  attemptSet(s, () =>
    if !eatChars(s, '\\', 'q') {
      Nothing
    } else {
      if !eat(s, '{') {
        raiseError(s, "Invalid escape")
      }
      let result = eatStrings(eatClassString(s))
      if eat(s, '}') {
        result
      } else {
        Nothing
      }
    }
  )
}

let checkNegation = (s, ~isNegated, result) =>
  if isNegated && result == Strings {
    raiseError(s, "Negated character class may contain strings")
  }

let rec classContents = s =>
  if isCurrent(s, ']') {
    Characters
  } else if s.switchV {
    classSetExpression(s)
  } else {
    eatClassRanges(s)
    Characters
  }

and classSetExpression = s =>
  if eatClassSetRange(s) {
    classUnion(s, Characters)
  } else {
    let first = eatClassSetOperand(s)
    if first == Nothing {
      raiseInvalidCharacter(s)
    }
    let start = s.pos
    let result = classIntersection(s, first)
    if s.pos == start {
      classSubtraction(s)
    }
    s.pos != start ? result : classUnion(s, first)
  }

and classIntersection = (s, result) =>
  if !eatChars(s, '&', '&') {
    result
  } else {
    let operand = isCurrent(s, '&') ? Nothing : eatClassSetOperand(s)
    if operand == Nothing {
      raiseInvalidCharacter(s)
    }
    classIntersection(s, operand == Strings ? result : Characters)
  }

and classSubtraction = s =>
  if eatChars(s, '-', '-') {
    if eatClassSetOperand(s) == Nothing {
      raiseInvalidCharacter(s)
    }
    classSubtraction(s)
  }

and classUnion = (s, result) =>
  if eatClassSetRange(s) {
    classUnion(s, result)
  } else {
    switch eatClassSetOperand(s) {
    | Nothing => result
    | Strings => classUnion(s, Strings)
    | Characters => classUnion(s, result)
    }
  }

and eatClassSetOperand = s =>
  if eatClassSetCharacter(s) {
    Characters
  } else {
    let result = eatClassStringDisjunction(s)
    result != Nothing ? result : eatNestedClass(s)
  }

and eatNestedClass = s => {
  let eatBrackets = () =>
    if !eat(s, '[') {
      Nothing
    } else {
      let isNegated = eat(s, '^')
      let result = classContents(s)
      if eat(s, ']') {
        checkNegation(s, ~isNegated, result)
        result
      } else {
        Nothing
      }
    }

  let result = attemptSet(s, eatBrackets)
  if result != Nothing {
    result
  } else {
    attemptSet(s, () => eat(s, '\\') ? eatCharacterClassEscape(s) : Nothing)
  }
}

let eatCharacterClass = s =>
  eat(s, '[') && {
    let isNegated = eat(s, '^')
    let result = classContents(s)
    if !eat(s, ']') {
      raiseError(s, "Unterminated character class")
    }
    checkNegation(s, ~isNegated, result)
    true
  }
