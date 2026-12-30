// Character classes, and the regular expressions that acorn looks ahead with.

package main

import (
	"regexp"
	"unicode"
)

// JavaScript's \s and . as classes, because Go's differ: \s is ASCII only and . stops at \n only.
const (
	space = `[\t-\r \x{a0}\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}\x{feff}]`
	dot   = `[^\n\r\x{2028}\x{2029}]`
)

var (
	skipWhiteSpace = regexp.MustCompile(`^(?:[\n\r\x{2028}\x{2029}]` + space + `*(?::?-->` + dot + `*)?|` + space +
		`|//` + dot + `*|<!--` + dot + `*|/\*(?s:.*?)\*/)*`)
	skipWhiteSpaceModule = regexp.MustCompile(`^(?:` + space + `|//` + dot + `*|/\*(?s:.*?)\*/)*`)
	lineBreak            = regexp.MustCompile(`\r\n?|[\n\x{2028}\x{2029}]`)
	stringLiteral        = regexp.MustCompile(`^(?:'(?:\\(?s:.)|[^'\\])*?'|"(?:\\(?s:.)|[^"\\])*?")`)
)

func isNewLine(char rune) bool {
	return char == '\n' || char == '\r' || char == 0x2028 || char == 0x2029
}

// isWhiteSpace tells if \s in a JavaScript regular expression matches the character.
func isWhiteSpace(char rune) bool {
	switch {
	case '\t' <= char && char <= '\r', char == ' ':
		return true
	case char < 0xa0:
		return false
	case 0x2000 <= char && char <= 0x200a:
		return true
	}
	switch char {
	case 0xa0, 0x1680, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000, 0xfeff:
		return true
	}
	return false
}

// isInAstralSet is linear in the character, like acorn's: astral identifiers are assumed to be rare.
func isInAstralSet(char rune, set []rune) bool {
	pos := rune(0x10000)
	for i := 0; i < len(set); i += 2 {
		pos += set[i]
		if pos > char {
			return false
		}
		pos += set[i+1]
		if pos >= char {
			return true
		}
	}
	return false
}

// ES5 has no astral identifiers.
func isIdentifierStart(char rune, astral bool) bool {
	switch {
	case 'a' <= char && char <= 'z', 'A' <= char && char <= 'Z', char == '$', char == '_':
		return true
	case char < 0xaa:
		return false
	case char <= 0xffff:
		return unicode.Is(identifierStart, char)
	}
	return astral && isInAstralSet(char, astralIdentifierStartCodes)
}

func isIdentifierChar(char rune, astral bool) bool {
	switch {
	case 'a' <= char && char <= 'z', 'A' <= char && char <= 'Z', '0' <= char && char <= '9', char == '$', char == '_':
		return true
	case char < 0xaa:
		return false
	case char <= 0xffff:
		return unicode.Is(identifierPart, char)
	}
	return astral && (isInAstralSet(char, astralIdentifierStartCodes) || isInAstralSet(char, astralIdentifierCodes))
}

// nextLineBreak returns the offset after the first line break between the offsets, or -1. CRLF is one
// break.
func nextLineBreak(text string, from, end int) int {
	for i := from; i < end; {
		char := charAt(text, i)
		i += width(char)
		if isNewLine(char) {
			if char == '\r' && i < end && text[i] == '\n' {
				i++
			}
			return i
		}
	}
	return -1
}

func hasLineBreak(text string, from, end int) bool { return lineBreak.MatchString(text[from:end]) }

func lineEnd(text string, index int) int {
	for {
		char := charAt(text, index)
		if char == eof || isNewLine(char) {
			return index
		}
		index += width(char)
	}
}

// spaceEnd returns the end of the white space and comments at the index. HTML-like comments exist
// only in scripts.
func spaceEnd(text string, index int, inModule bool) int {
	skip := skipWhiteSpace
	if inModule {
		skip = skipWhiteSpaceModule
	}
	return index + skip.FindStringIndex(text[index:])[1]
}

// stringLiteralEnd returns the end of the string literal at the index, or -1.
func stringLiteralEnd(text string, index int) int {
	if match := stringLiteral.FindStringIndex(text[index:]); match != nil {
		return index + match[1]
	}
	return -1
}
