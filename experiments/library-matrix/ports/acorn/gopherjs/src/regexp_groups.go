// The regular expression validator: groups, their modifiers and names.

package main

import "strings"

func (v *regExpValidator) eatUncapturingGroup() bool {
	start := v.pos
	if v.eat('(') {
		if v.eat('?') {
			if v.ecmaVersion >= 16 {
				v.modifiers()
			}
			if v.eat(':') {
				v.disjunction()
				if !v.eat(')') {
					v.raise("Unterminated group")
				}
				return true
			}
		}
		v.pos = start
	}
	return false
}

func (v *regExpValidator) modifiers() {
	added := v.eatModifiers()
	hasHyphen := v.eat('-')
	if hasDuplicate(added) {
		v.raise("Duplicate regular expression modifiers")
	}
	if !hasHyphen {
		return
	}
	removed := v.eatModifiers()
	if added == "" && removed == "" && v.current() == ':' {
		v.raise("Invalid regular expression modifiers")
	}
	if hasDuplicate(removed) || strings.ContainsAny(added, removed) {
		v.raise("Duplicate regular expression modifiers")
	}
}

func hasDuplicate(modifiers string) bool {
	for i, modifier := range modifiers {
		if strings.ContainsRune(modifiers[i+1:], modifier) {
			return true
		}
	}
	return false
}

func (v *regExpValidator) eatModifiers() string {
	modifiers := ""
	for char := v.current(); char == 'i' || char == 'm' || char == 's'; char = v.current() {
		modifiers += string(char)
		v.advance()
	}
	return modifiers
}

func (v *regExpValidator) eatCapturingGroup() bool {
	if !v.eat('(') {
		return false
	}
	if v.ecmaVersion >= 9 {
		v.groupSpecifier()
	} else if v.current() == '?' {
		v.raise("Invalid group")
	}
	v.disjunction()
	if !v.eat(')') {
		v.raise("Unterminated group")
	}
	v.numCapturingParens++
	return true
}

func (v *regExpValidator) groupSpecifier() {
	if !v.eat('?') {
		return
	}
	if !v.eatGroupName() {
		v.raise("Invalid group")
	}
	name := v.lastStringValue
	for _, other := range v.groupNames[name] {
		// Before ES2025 there are no branches, and a name may not be used twice.
		if v.branch == nil || !other.isSeparatedFrom(v.branch) {
			v.raise("Duplicate capture group name")
		}
	}
	v.groupNames[name] = append(v.groupNames[name], v.branch)
}

// eatGroupName eats `<name>` into lastStringValue.
func (v *regExpValidator) eatGroupName() bool {
	v.lastStringValue = ""
	if !v.eat('<') {
		return false
	}
	if !v.eatIdentifierName() || !v.eat('>') {
		v.raise("Invalid capture group name")
	}
	return true
}

func (v *regExpValidator) eatIdentifierName() bool {
	v.lastStringValue = ""
	if !v.eatIdentifierCharacter(true) {
		return false
	}
	v.lastStringValue += encode(rune(v.lastIntValue))
	for v.eatIdentifierCharacter(false) {
		v.lastStringValue += encode(rune(v.lastIntValue))
	}
	return true
}

// eatIdentifierCharacter eats the first or a later character of a name. Names take whole characters
// even without the u flag, since ES2020.
func (v *regExpValidator) eatIdentifierCharacter(isFirst bool) bool {
	start := v.pos
	forceU := v.ecmaVersion >= 11
	char := v.at(v.pos, forceU)
	v.pos = v.nextIndex(v.pos, forceU)
	if char == '\\' && v.eatUnicodeEscape(forceU) {
		char = rune(v.lastIntValue)
	}
	if isFirst && isIdentifierStart(char, true) ||
		!isFirst && (isIdentifierChar(char, true) || char == 0x200c || char == 0x200d) {
		v.lastIntValue = float64(char)
		return true
	}
	v.pos = start
	return false
}
