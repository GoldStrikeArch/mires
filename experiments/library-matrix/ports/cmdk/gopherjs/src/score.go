package main

import (
	"math"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf16"
)

// command-score: how well a typed text matches a command.
const (
	scoreContinueMatch    = 1.0
	scoreSpaceWordJump    = 0.9
	scoreNonSpaceWordJump = 0.8
	scoreCharacterJump    = 0.17
	scoreTransposition    = 0.1
	penaltySkipped        = 0.999
	penaltyCaseMismatch   = 0.9999
	penaltyNotComplete    = 0.99
)

// noUnit stands for a place outside a text. It is no UTF-16 unit.
const noUnit = -1

// isBlank tells whether a character is white space in JavaScript's sense, or a hyphen.
func isBlank(character rune) bool {
	return character == '-' || character == '\ufeff' || unicode.IsSpace(character) && character != '\u0085'
}

func formatInput(text string) string {
	return strings.Map(func(character rune) rune {
		if isBlank(character) {
			return ' '
		}
		return character
	}, toLower(text))
}

func isGap(unit int) bool {
	return unit != noUnit && strings.ContainsRune(`\/_+.#"@[({&`, rune(unit))
}

func isSpace(unit int) bool { return unit != noUnit && isBlank(rune(unit)) }

// units is a text in UTF-16, whose places the scores count.
type units []uint16

func unitsOf(text string) units { return utf16.Encode([]rune(text)) }

func (u units) at(index int) int {
	if index < 0 || index >= len(u) {
		return noUnit
	}
	return int(u[index])
}

func (u units) indexFrom(wanted, from int) int {
	for index := from; index < len(u); index++ {
		if int(u[index]) == wanted {
			return index
		}
	}
	return -1
}

func (u units) count(from, to int, test func(unit int) bool) int {
	count := 0
	for index := from; index < to; index++ {
		if test(u.at(index)) {
			count++
		}
	}
	return count
}

type matcher struct {
	text, query, lowerText, lowerQuery units
	results                            map[string]float64
}

func commandScore(text, query string, aliases []string) float64 {
	if len(aliases) > 0 {
		text += " " + strings.Join(aliases, " ")
	}
	m := &matcher{
		text:       unitsOf(text),
		query:      unitsOf(query),
		lowerText:  unitsOf(formatInput(text)),
		lowerQuery: unitsOf(formatInput(query)),
		results:    map[string]float64{},
	}
	return m.score(0, 0)
}

func penalty(from, count int) float64 {
	if from > 0 {
		return math.Pow(penaltySkipped, float64(count))
	}
	return 1
}

// jump rates a match at index after a jump from another place.
func (m *matcher) jump(score float64, from, index int) float64 {
	before := m.text.at(index - 1)
	switch {
	case index == from:
		return score * scoreContinueMatch
	case isGap(before):
		return score * scoreNonSpaceWordJump * penalty(from, m.text.count(from, index-1, isGap))
	case isSpace(before):
		return score * scoreSpaceWordJump * penalty(from, m.text.count(from, index-1, isSpace))
	default:
		return score * scoreCharacterJump * penalty(from, index-from)
	}
}

func (m *matcher) score(from, at int) float64 {
	if at == len(m.query) {
		if from == len(m.text) {
			return scoreContinueMatch
		}
		return penaltyNotComplete
	}
	key := strconv.Itoa(from) + "," + strconv.Itoa(at)
	if known, ok := m.results[key]; ok {
		return known
	}

	wanted, after := m.lowerQuery.at(at), m.lowerQuery.at(at+1)
	if wanted == noUnit {
		return 0
	}
	highScore := 0.0
	for index := m.lowerText.indexFrom(wanted, from); index >= 0; index = m.lowerText.indexFrom(wanted, index+1) {
		score := m.score(index+1, at+1)
		if score > highScore {
			score = m.jump(score, from, index)
			if m.text.at(index) != m.query.at(at) {
				score *= penaltyCaseMismatch
			}
		}
		before := m.lowerText.at(index - 1)
		if (score < scoreTransposition && before == after) || (after == wanted && before != wanted) {
			score = math.Max(score, m.score(index+1, at+2)*scoreTransposition)
		}
		highScore = math.Max(score, highScore)
	}
	m.results[key] = highScore
	return highScore
}
