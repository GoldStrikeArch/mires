package main

import (
	"math"
	"strconv"
	"unicode"
	"unicode/utf8"
)

type cellKind uint8

const (
	undefinedCell cellKind = iota
	textCell
	numberCell
)

// Cell is the value of a cell. Cells never change, so rows and caches share them; a nil *Cell is a
// cache slot that has not been filled yet.
type Cell struct {
	kind   cellKind
	text   string
	number float64
}

var undefined = &Cell{}

func text(value string) *Cell    { return &Cell{kind: textCell, text: value} }
func number(value float64) *Cell { return &Cell{kind: numberCell, number: value} }

// String is `String(value)`.
func (c *Cell) String() string {
	switch c.kind {
	case textCell:
		return c.text
	case numberCell:
		return strconv.FormatFloat(c.number, 'f', -1, 64)
	}
	return "undefined"
}

// toNumber is `Number(value)`, NaN for a value that is not a number.
func (c *Cell) toNumber() float64 {
	switch c.kind {
	case numberCell:
		return c.number
	case textCell:
		if value, err := strconv.ParseFloat(c.text, 64); err == nil {
			return value
		}
	}
	return math.NaN()
}

// toLower is strings.ToLower with direct calls. The original passes unicode.ToLower as a func value,
// for which GopherJS turns every caller, up to getValue, into a resumable state machine.
func toLower(text string) string {
	first := 0
	for ; first < len(text); first++ {
		if code := text[first]; code >= utf8.RuneSelf || 'A' <= code && code <= 'Z' {
			break
		}
	}
	if first == len(text) {
		return text
	}
	lower := make([]byte, 0, len(text))
	for i, char := range text {
		if char < utf8.RuneSelf {
			code := text[i]
			if 'A' <= code && code <= 'Z' {
				code += 'a' - 'A'
			}
			lower = append(lower, code)
		} else {
			lower = utf8.AppendRune(lower, unicode.ToLower(char))
		}
	}
	return string(lower)
}
