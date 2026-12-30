// The regular expression validator: its state, disjunctions, terms and quantifiers.

package main

import (
	"strings"
	"unicode/utf16"
)

type regExpError string

// A branch is an alternative of a disjunction. Groups of the same name must be in alternatives that
// exclude each other.
type branch struct {
	parent *branch
	// mark is the last branch that isSeparatedFrom was asked about below this one.
	mark *branch
}

// isSeparatedFrom tells if the branches are different alternatives of one disjunction, or inside such.
func (b *branch) isSeparatedFrom(other *branch) bool {
	for up := b; up != nil; up = up.parent {
		up.mark = b
	}
	for up := other; up != nil; up = up.parent {
		if up.mark == b {
			return up != other && up != b
		}
	}
	return other != b
}

type regExpValidator struct {
	// The pattern and the flags of the literal, and the pattern as the UTF-16 units it is matched by.
	pattern, flags string
	source         []uint16
	ecmaVersion    int

	switchV bool // The v flag.
	switchU bool // Whether the pattern is a sequence of code points, not of UTF-16 units.
	switchN bool // Whether \k is always a reference to a named group.

	pos                         int
	lastIntValue                float64
	lastStringValue             string
	lastAssertionIsQuantifiable bool
	numCapturingParens          int
	maxBackReference            float64
	groupNames                  map[string][]*branch
	backReferenceNames          []string
	branch                      *branch
}

// validateRegExp returns the message of the error in the literal, or an empty string.
func validateRegExp(pattern, flags string, ecmaVersion int) (message string) {
	defer func() {
		if thrown := recover(); thrown != nil {
			err, ok := thrown.(regExpError)
			if !ok {
				panic(thrown)
			}
			message = string(err)
		}
	}()
	hasU, hasV := strings.Contains(flags, "u"), strings.Contains(flags, "v")
	v := &regExpValidator{
		pattern:     pattern,
		flags:       flags,
		source:      utf16Units(pattern),
		ecmaVersion: ecmaVersion,
		switchV:     hasV && ecmaVersion >= 15,
	}
	v.switchU = v.switchV || hasU && ecmaVersion >= 6
	v.switchN = v.switchV || hasU && ecmaVersion >= 9
	v.validateFlags()
	v.validatePattern()
	// A named group turns \k into a reference everywhere in the pattern.
	if !v.switchN && ecmaVersion >= 9 && len(v.groupNames) > 0 {
		v.switchN = true
		v.validatePattern()
	}
	return ""
}

func (v *regExpValidator) validateFlags() {
	valid := "gim"
	for _, added := range []struct {
		ecmaVersion int
		flags       string
	}{{6, "uy"}, {9, "s"}, {13, "d"}, {15, "v"}} {
		if v.ecmaVersion >= added.ecmaVersion {
			valid += added.flags
		}
	}
	for i, flag := range v.flags {
		if !strings.ContainsRune(valid, flag) {
			panic(regExpError("Invalid regular expression flag"))
		}
		if strings.ContainsRune(v.flags[i+1:], flag) {
			panic(regExpError("Duplicate regular expression flag"))
		}
	}
	if v.ecmaVersion >= 15 && strings.Contains(v.flags, "u") && strings.Contains(v.flags, "v") {
		panic(regExpError("Invalid regular expression flag"))
	}
}

func (v *regExpValidator) raise(message string) {
	panic(regExpError("Invalid regular expression: /" + v.pattern + "/: " + message))
}

// Characters. forceU reads code points even without the u flag.

func (v *regExpValidator) at(i int, forceU bool) rune {
	if i >= len(v.source) {
		return eof
	}
	char := rune(v.source[i])
	if !forceU && !v.switchU || !isLeadSurrogate(char) || i+1 >= len(v.source) {
		return char
	}
	if trail := rune(v.source[i+1]); isTrailSurrogate(trail) {
		return utf16.DecodeRune(char, trail)
	}
	return char
}

func (v *regExpValidator) nextIndex(i int, forceU bool) int {
	switch char := v.at(i, forceU); {
	case char == eof:
		return len(v.source)
	case char > 0xffff:
		return i + 2
	}
	return i + 1
}

func (v *regExpValidator) current() rune   { return v.at(v.pos, false) }
func (v *regExpValidator) lookahead() rune { return v.at(v.nextIndex(v.pos, false), false) }
func (v *regExpValidator) advance()        { v.pos = v.nextIndex(v.pos, false) }

func (v *regExpValidator) eat(char rune) bool {
	if v.current() != char {
		return false
	}
	v.advance()
	return true
}

// eatPair eats two characters or none.
func (v *regExpValidator) eatPair(first, second rune) bool {
	if v.current() != first || v.lookahead() != second {
		return false
	}
	v.advance()
	v.advance()
	return true
}

// Pattern

func (v *regExpValidator) validatePattern() {
	v.pos = 0
	v.lastIntValue = 0
	v.lastStringValue = ""
	v.lastAssertionIsQuantifiable = false
	v.numCapturingParens = 0
	v.maxBackReference = 0
	v.groupNames = make(map[string][]*branch)
	v.backReferenceNames = nil
	v.branch = nil

	v.disjunction()

	if v.pos != len(v.source) {
		if v.eat(')') {
			v.raise("Unmatched ')'")
		}
		if v.eat(']') || v.eat('}') {
			v.raise("Lone quantifier brackets")
		}
	}
	if v.maxBackReference > float64(v.numCapturingParens) {
		v.raise("Invalid escape")
	}
	for _, name := range v.backReferenceNames {
		if v.groupNames[name] == nil {
			v.raise("Invalid named capture referenced")
		}
	}
}

func (v *regExpValidator) disjunction() {
	parent := v.branch
	v.alternative(parent)
	for v.eat('|') {
		v.alternative(parent)
	}
	v.branch = parent
	if v.eatQuantifier(true) {
		v.raise("Nothing to repeat")
	}
	if v.eat('{') {
		v.raise("Lone quantifier brackets")
	}
}

func (v *regExpValidator) alternative(parent *branch) {
	if v.ecmaVersion >= 16 {
		v.branch = &branch{parent: parent}
	}
	for v.pos < len(v.source) && v.eatTerm() {
		// Each term moves the position.
	}
}

func (v *regExpValidator) eatTerm() bool {
	if v.eatAssertion() {
		if v.lastAssertionIsQuantifiable && v.eatQuantifier(false) && v.switchU {
			v.raise("Invalid quantifier")
		}
		return true
	}
	if v.switchU && v.eatAtom() || !v.switchU && v.eatExtendedAtom() {
		v.eatQuantifier(false)
		return true
	}
	return false
}

func (v *regExpValidator) eatAssertion() bool {
	start := v.pos
	v.lastAssertionIsQuantifiable = false
	if v.eat('^') || v.eat('$') {
		return true
	}
	if v.eat('\\') {
		if v.eat('B') || v.eat('b') {
			return true
		}
		v.pos = start
	}
	if v.eat('(') && v.eat('?') {
		lookbehind := v.ecmaVersion >= 9 && v.eat('<')
		if v.eat('=') || v.eat('!') {
			v.disjunction()
			if !v.eat(')') {
				v.raise("Unterminated group")
			}
			v.lastAssertionIsQuantifiable = !lookbehind
			return true
		}
	}
	v.pos = start
	return false
}

// Quantifiers

func (v *regExpValidator) eatQuantifier(noError bool) bool {
	if !v.eat('*') && !v.eat('+') && !v.eat('?') && !v.eatBracedQuantifier(noError) {
		return false
	}
	v.eat('?')
	return true
}

func (v *regExpValidator) eatBracedQuantifier(noError bool) bool {
	start := v.pos
	if !v.eat('{') {
		return false
	}
	if v.eatDigits(10) {
		low, high := v.lastIntValue, -1.0
		if v.eat(',') && v.eatDigits(10) {
			high = v.lastIntValue
		}
		if v.eat('}') {
			if high != -1 && high < low && !noError {
				v.raise("numbers out of order in {} quantifier")
			}
			return true
		}
	}
	if v.switchU && !noError {
		v.raise("Incomplete quantifier")
	}
	v.pos = start
	return false
}

// Atoms

func (v *regExpValidator) eatAtom() bool {
	return v.eatPatternCharacters() || v.eat('.') || v.eatAtomEscapeAfterBackslash() || v.eatCharacterClass() ||
		v.eatUncapturingGroup() || v.eatCapturingGroup()
}

func (v *regExpValidator) eatExtendedAtom() bool {
	return v.eat('.') || v.eatAtomEscapeAfterBackslash() || v.eatCharacterClass() || v.eatUncapturingGroup() ||
		v.eatCapturingGroup() || v.eatInvalidBracedQuantifier() || v.eatExtendedPatternCharacter()
}

func (v *regExpValidator) eatInvalidBracedQuantifier() bool {
	if v.eatBracedQuantifier(true) {
		v.raise("Nothing to repeat")
	}
	return false
}

func isSyntaxCharacter(char rune) bool { return strings.ContainsRune(`$()*+.?[\]^{|}`, char) }

func (v *regExpValidator) eatPatternCharacters() bool {
	start := v.pos
	for v.current() != eof && !isSyntaxCharacter(v.current()) {
		v.advance()
	}
	return v.pos != start
}

func (v *regExpValidator) eatExtendedPatternCharacter() bool {
	char := v.current()
	if char == eof || strings.ContainsRune("$()*+.?[^|", char) {
		return false
	}
	v.advance()
	return true
}
