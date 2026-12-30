// The regular expression validator: disjunctions, terms and groups.

open RegexpState

// Quantifiers

let eatBracedQuantifier = (s, ~noError) =>
  attempt(s, () =>
    eat(s, '{') &&
    ((eatDecimalDigits(s) && {
      let min = s.lastIntValue
      let max = eat(s, ',') && eatDecimalDigits(s) ? Some(s.lastIntValue) : None
      eat(s, '}') &&
      switch max {
      | Some(max) if max < min && !noError => raiseError(s, "numbers out of order in {} quantifier")
      | _ => true
      }
    }) || (s.switchU && !noError && raiseError(s, "Incomplete quantifier")))
  )

let eatQuantifier = (~noError=false, s) =>
  (eat(s, '*') || eat(s, '+') || eat(s, '?') || eatBracedQuantifier(s, ~noError)) && {
      ignore(eat(s, '?'))
      true
    }

// Named groups

// Whether the branches are different alternatives of one disjunction, or inside such.
let isSeparated = (branch, other) => {
  let rec markAncestors = ancestor => {
    ancestor.mark = Some(branch)
    ancestor.parent->Option.forEach(markAncestors)
  }

  let isMarked = ancestor =>
    switch ancestor.mark {
    | Some(mark) => mark === branch
    | None => false
    }
  let rec search = ancestor =>
    if isMarked(ancestor) {
      ancestor !== other && ancestor !== branch
    } else {
      switch ancestor.parent {
      | Some(parent) => search(parent)
      | None => other !== branch
      }
    }

  markAncestors(branch)
  search(other)
}

// Names take whole characters even without the `u` flag, since ES2020.
let eatIdentifierCharacter = (s, isAllowed) =>
  attempt(s, () => {
    let forceU = s.ecmaVersion >= 11
    let code = current(s, ~forceU)
    advance(s, ~forceU)
    let isEscape = code == ('\\' :> int) && RegexpEscapes.eatUnicodeEscape(s, ~forceU)
    let code = isEscape ? Float.toInt(s.lastIntValue) : code
    s.lastIntValue = Int.toFloat(code)
    isAllowed(code)
  })

let eatIdentifierName = s => {
  let isPart = code => Chars.isIdentifierChar(code) || code == 0x200c || code == 0x200d
  let add = () => s.lastStringValue = s.lastStringValue ++ Text.ofCode(Float.toInt(s.lastIntValue))
  let rec eatParts = () =>
    if eatIdentifierCharacter(s, isPart) {
      add()
      eatParts()
    }

  s.lastStringValue = ""
  eatIdentifierCharacter(s, code => Chars.isIdentifierStart(code)) && {
    add()
    eatParts()
    true
  }
}

// Eats `<name>` into `lastStringValue`.
let eatGroupName = s => {
  s.lastStringValue = ""
  eat(s, '<') &&
  ((eatIdentifierName(s) && eat(s, '>')) || raiseError(s, "Invalid capture group name"))
}

let groupSpecifier = s =>
  if eat(s, '?') {
    if !eatGroupName(s) {
      raiseError(s, "Invalid group")
    }
    let excludesBranch = other =>
      switch (other, s.branch) {
      | (Some(other), Some(branch)) => isSeparated(other, branch)
      // Before ES2025 there are no branches, and a name may not be used twice.
      | _ => false
      }
    switch s.groupNames->Map.get(s.lastStringValue) {
    | None => s.groupNames->Map.set(s.lastStringValue, [s.branch])
    | Some(known) =>
      if !(known->Array.every(excludesBranch)) {
        raiseError(s, "Duplicate capture group name")
      }
      known->Array.push(s.branch)
    }
  }

let eatNamedBackReference = s =>
  eat(s, 'k') && {
    if !eatGroupName(s) {
      raiseError(s, "Invalid named reference")
    }
    s.backReferences->Array.push(s.lastStringValue)
    true
  }

// Escapes

let eatBackReference = s =>
  attempt(s, () => {
    let isReference = !isCurrent(s, '0') && eatDecimalDigits(s)
    isReference && if s.switchU {
      // The groups are counted at the end of the pattern.
      s.maxBackReference = Math.max(s.maxBackReference, s.lastIntValue)
      true
    } else {
      s.lastIntValue <= Int.toFloat(s.capturingParens)
    }
  })

let eatAtomEscape = s =>
  eatBackReference(s) ||
  RegexpClasses.eatCharacterClassEscape(s) != Nothing ||
  RegexpEscapes.eatCharacterEscape(s) ||
  s.switchN && eatNamedBackReference(s) ||
  (s.switchU &&
  // Make the same message as V8.
  raiseError(s, isCurrent(s, 'c') ? "Invalid unicode escape" : "Invalid escape"))

let eatReverseSolidusAtomEscape = s => attempt(s, () => eat(s, '\\') && eatAtomEscape(s))

// Modifiers

let eatModifiers = s => {
  let rec eat = modifiers => {
    let code = current(s)
    if isOneOf(code, "ims") {
      advance(s)
      eat(modifiers ++ Text.ofCode(code))
    } else {
      modifiers
    }
  }

  eat("")
}

let hasDuplicate = text =>
  text->String.split("")->Array.someWithIndex((char, i) => text->String.includesFrom(char, i + 1))

let modifiers = s => {
  let added = eatModifiers(s)
  let hasHyphen = eat(s, '-')
  let raiseDuplicate = () => raiseError(s, "Duplicate regular expression modifiers")
  if hasDuplicate(added) {
    raiseDuplicate()
  }
  if hasHyphen {
    let removed = eatModifiers(s)
    if added == "" && removed == "" && isCurrent(s, ':') {
      raiseError(s, "Invalid regular expression modifiers")
    }
    if (
      hasDuplicate(removed) ||
      removed->String.split("")->Array.some(modifier => added->String.includes(modifier))
    ) {
      raiseDuplicate()
    }
  }
}

// Disjunctions and terms

let eatPatternCharacters = s => {
  let start = s.pos
  let rec eat = () => {
    let code = current(s)
    if code != endOfPattern && !isSyntaxCharacter(code) {
      advance(s)
      eat()
    }
  }

  eat()
  s.pos != start
}

let eatExtendedPatternCharacter = s => {
  let code = current(s)
  code != endOfPattern &&
  !isOneOf(code, "$()*+.?[^|") && {
    advance(s)
    true
  }
}

let eatInvalidBracedQuantifier = s =>
  eatBracedQuantifier(s, ~noError=true) && raiseError(s, "Nothing to repeat")

let rec disjunction = s => {
  let parent = s.branch
  let enterBranch = () =>
    if s.ecmaVersion >= 16 {
      s.branch = Some({parent, mark: None})
    }
  let rec alternatives = () => {
    enterBranch()
    alternative(s)
    if eat(s, '|') {
      alternatives()
    }
  }

  alternatives()
  s.branch = parent
  if eatQuantifier(s, ~noError=true) {
    raiseError(s, "Nothing to repeat")
  }
  if eat(s, '{') {
    raiseError(s, "Lone quantifier brackets")
  }
}

and alternative = s =>
  if s.pos < String.length(s.source) && eatTerm(s) {
    alternative(s)
  }

and eatTerm = s =>
  if eatAssertion(s) {
    if s.lastAssertionIsQuantifiable && eatQuantifier(s) && s.switchU {
      raiseError(s, "Invalid quantifier")
    }
    true
  } else {
    if s.switchU {
      eatAtom(s)
    } else {
      eatExtendedAtom(s)
    } && {
      ignore(eatQuantifier(s))
      true
    }
  }

and eatAssertion = s => {
  let eatLookaround = () =>
    eat(s, '(') &&
    eat(s, '?') && {
      let isLookbehind = s.ecmaVersion >= 9 && eat(s, '<')
      (eat(s, '=') || eat(s, '!')) && {
          groupContents(s)
          s.lastAssertionIsQuantifiable = !isLookbehind
          true
        }
    }

  s.lastAssertionIsQuantifiable = false
  eat(s, '^') ||
  eat(s, '$') ||
  attempt(s, () => eat(s, '\\') && (eat(s, 'B') || eat(s, 'b'))) ||
  attempt(s, eatLookaround)
}

// Parses the inside of a group and its closing parenthesis.
and groupContents = s => {
  disjunction(s)
  if !eat(s, ')') {
    raiseError(s, "Unterminated group")
  }
}

and eatAtom = s =>
  eatPatternCharacters(s) ||
  eat(s, '.') ||
  eatReverseSolidusAtomEscape(s) ||
  RegexpClasses.eatCharacterClass(s) ||
  eatUncapturingGroup(s) ||
  eatCapturingGroup(s)

and eatExtendedAtom = s =>
  eat(s, '.') ||
  eatReverseSolidusAtomEscape(s) ||
  RegexpClasses.eatCharacterClass(s) ||
  eatUncapturingGroup(s) ||
  eatCapturingGroup(s) ||
  eatInvalidBracedQuantifier(s) ||
  eatExtendedPatternCharacter(s)

and eatUncapturingGroup = s =>
  attempt(s, () =>
    eat(s, '(') &&
    eat(s, '?') &&
    {
      if s.ecmaVersion >= 16 {
        modifiers(s)
      }
      eat(s, ':')
    } && {
      groupContents(s)
      true
    }
  )

and eatCapturingGroup = s =>
  eat(s, '(') && {
    if s.ecmaVersion >= 9 {
      groupSpecifier(s)
    } else if isCurrent(s, '?') {
      raiseError(s, "Invalid group")
    }
    groupContents(s)
    s.capturingParens = s.capturingParens + 1
    true
  }

let pattern = s => {
  s.pos = 0
  s.lastIntValue = 0.
  s.lastStringValue = ""
  s.lastAssertionIsQuantifiable = false
  s.capturingParens = 0
  s.maxBackReference = 0.
  s.groupNames->Map.clear
  s.backReferences = []
  s.branch = None
  disjunction(s)
  if s.pos != String.length(s.source) {
    if eat(s, ')') {
      raiseError(s, "Unmatched ')'")
    }
    if eat(s, ']') || eat(s, '}') {
      raiseError(s, "Lone quantifier brackets")
    }
  }
  if s.maxBackReference > Int.toFloat(s.capturingParens) {
    raiseError(s, "Invalid escape")
  }
  if !(s.backReferences->Array.every(name => s.groupNames->Map.has(name))) {
    raiseError(s, "Invalid named capture referenced")
  }
}

let validateFlags = (~ecmaVersion, flags) => {
  let isValid = flag =>
    switch flag {
    | "g" | "i" | "m" => true
    | "u" | "y" => ecmaVersion >= 6
    | "s" => ecmaVersion >= 9
    | "d" => ecmaVersion >= 13
    | "v" => ecmaVersion >= 15
    | _ => false
    }
  let raiseInvalid = () => throw(Invalid("Invalid regular expression flag"))
  flags
  ->String.split("")
  ->Array.forEachWithIndex((flag, i) => {
    if !isValid(flag) {
      raiseInvalid()
    }
    if flags->String.includesFrom(flag, i + 1) {
      throw(Invalid("Duplicate regular expression flag"))
    }
  })
  if ecmaVersion >= 15 && flags->String.includes("u") && flags->String.includes("v") {
    raiseInvalid()
  }
}

let validate = (~ecmaVersion, source, flags) => {
  validateFlags(~ecmaVersion, flags)
  let s = create(~ecmaVersion, source, flags)
  pattern(s)

  // A named group turns `\k` into a reference everywhere in the pattern.
  if !s.switchN && ecmaVersion >= 9 && s.groupNames->Map.size > 0 {
    s.switchN = true
    pattern(s)
  }
}
