package parser

import (
	"math"
	"slices"
)

// maxParams is the number of parameters and sub-parameters kept per sequence; more are ignored.
const maxParams = 32

// Params are the numeric parameters of a sequence; -1 stands for an empty sub-parameter.
type Params struct {
	params    []int
	length    int
	subParams []int
	subLength int
	// Start and end of the sub-parameters of each parameter.
	subStart, subEnd              []int
	rejectDigits, rejectSubDigits bool
	digitIsSub                    bool
}

func newParams() *Params {
	return &Params{
		params:    make([]int, maxParams),
		subParams: make([]int, maxParams),
		subStart:  make([]int, maxParams),
		subEnd:    make([]int, maxParams),
	}
}

func (p *Params) clone() *Params {
	c := *p
	c.params = slices.Clone(p.params)
	c.subParams = slices.Clone(p.subParams)
	c.subStart = slices.Clone(p.subStart)
	c.subEnd = slices.Clone(p.subEnd)
	return &c
}

// Len returns the number of parameters, at least 1.
func (p *Params) Len() int { return p.length }

// At returns a parameter; missing ones up to the maximum may be left over from another sequence.
func (p *Params) At(index int) int { return p.params[index] }

// Count returns the first parameter, with 0 read as 1.
func (p *Params) Count() int { return max(p.params[0], 1) }

// HasSubParams reports whether a parameter has sub-parameters.
func (p *Params) HasSubParams(index int) bool { return p.subEnd[index] > p.subStart[index] }

// SubParams returns the sub-parameters of a parameter until the next sequence.
func (p *Params) SubParams(index int) []int {
	return p.subParams[p.subStart[index]:p.subEnd[index]]
}

// reset starts with a first parameter that is 0 until digits arrive.
func (p *Params) reset() {
	p.length = 0
	p.subLength = 0
	p.rejectDigits = false
	p.rejectSubDigits = false
	p.addParam(0)
}

func (p *Params) addParam(value int) {
	p.digitIsSub = false
	if p.length >= maxParams {
		p.rejectDigits = true
		return
	}
	p.subStart[p.length] = p.subLength
	p.subEnd[p.length] = p.subLength
	p.params[p.length] = value
	p.length++
}

func (p *Params) addSubParam(value int) {
	p.digitIsSub = true
	if p.length == 0 {
		return
	}
	if p.rejectDigits || p.subLength >= maxParams {
		p.rejectSubDigits = true
		return
	}
	p.subParams[p.subLength] = value
	p.subLength++
	p.subEnd[p.length-1]++
}

func (p *Params) addDigit(digit int) {
	values, last := p.params, p.length-1
	if p.digitIsSub {
		values, last = p.subParams, p.subLength-1
	}
	if p.rejectDigits || last < 0 || p.digitIsSub && p.rejectSubDigits {
		return
	}
	if values[last] == -1 {
		values[last] = digit
	} else {
		values[last] = appendDigit(values[last], digit)
	}
}

// appendDigit appends a decimal digit, up to the largest number the original keeps.
func appendDigit(value, digit int) int {
	if value > (math.MaxInt32-digit)/10 {
		return math.MaxInt32
	}
	return value*10 + digit
}
