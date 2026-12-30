// Zod's checks: refinements that run on a value after its schema accepted the type. A check is only attached to
// schemas whose values it accepts, so values of other types never arrive.

package main

import (
	"math"

	"github.com/gopherjs/gopherjs/js"
)

var (
	highSurrogate = newRegExp(`[\uD800-\uDBFF]`, "")
	lineBreaks    = newRegExp(`[\t\n\r]`, "g")
)

type check interface {
	run(p *payload)
}

func (c *params) push(p *payload, d details) {
	p.fail(&issue{details: d, input: p.value, inst: c, resume: resumeUnless(c.abort)})
}

type lessThan struct {
	*params
	limit     float64
	inclusive bool
}

func (c lessThan) run(p *payload) {
	if number := p.value.Float(); !(number < c.limit || c.inclusive && number == c.limit) {
		c.push(p, tooBig{bound{origin: "number", limit: c.limit, inclusive: c.inclusive}})
	}
}

type greaterThan struct {
	*params
	limit     float64
	inclusive bool
}

func (c greaterThan) run(p *payload) {
	if number := p.value.Float(); !(number > c.limit || c.inclusive && number == c.limit) {
		c.push(p, tooSmall{bound{origin: "number", limit: c.limit, inclusive: c.inclusive}})
	}
}

type multipleOf struct {
	*params
	divisor float64
}

func (c multipleOf) run(p *payload) {
	if floatSafeRemainder(p.value.Float(), c.divisor) != 0 {
		c.push(p, notMultipleOf{c.divisor})
	}
}

func floatSafeRemainder(value, step float64) float64 {
	const epsilon = 2.220446049250313e-16
	ratio := value / step
	rounded := jsRound(ratio)
	if math.Abs(ratio-rounded) < 4*epsilon*math.Max(math.Abs(ratio), 1) {
		return 0
	}
	return ratio - rounded
}

const maxSafeInteger = 9007199254740991

type safeInteger struct{ *params }

func (c safeInteger) run(p *payload) {
	number := p.value.Float()
	limits := bound{origin: "int", inclusive: true, note: "Integers must be within the safe integer range."}
	switch {
	case math.IsInf(number, 0) || math.Floor(number) != number:
		p.fail(&issue{details: invalidType{expected: "int", format: "safeint"}, input: p.value, inst: c.params, resume: stops})
	case number > maxSafeInteger:
		limits.limit = maxSafeInteger
		c.push(p, tooBig{limits})
	case number < -maxSafeInteger:
		limits.limit = -maxSafeInteger
		c.push(p, tooSmall{limits})
	}
}

// lengthCheck covers the three length checks, which run even after an issue, on any value that has a length.
type lengthCheck struct {
	*params
	limit float64
	// atLeast and atMost tell which side of the limit is allowed; an exact length has both.
	atLeast, atMost bool
}

func (c lengthCheck) applies(p *payload) bool { return lengthOf(p.value) != js.Undefined }

func (c lengthCheck) run(p *payload) {
	origin := "unknown"
	units := lengthOf(p.value)
	length := numberOf(units)
	if isArray(p.value) {
		origin = "array"
	} else if isString(p.value) {
		origin = "string"
		if c.mustCount(length) {
			length = float64(codePointLength(p.value))
		}
	}
	limits := bound{origin: origin, limit: c.limit, inclusive: true, exact: c.atLeast && c.atMost}
	switch {
	case limits.exact && length == c.limit && isNumber(units):
	case limits.exact && length > c.limit, !c.atLeast && !(length <= c.limit):
		c.push(p, tooBig{limits})
	case limits.exact, !c.atMost && !(length >= c.limit):
		c.push(p, tooSmall{limits})
	}
}

// mustCount tells if the code points of a text with this many UTF-16 units have to be counted.
func (c lengthCheck) mustCount(units float64) bool {
	switch {
	case !c.atLeast:
		return units > c.limit
	case !c.atMost:
		return units >= c.limit && units < c.limit*2
	}
	return units >= c.limit && units <= c.limit*2
}

// codePointLength is Zod's codePointLength: UTF-16 units, with each surrogate pair counted once.
func codePointLength(text *js.Object) int {
	count := text.Length()
	if !highSurrogate.Call("test", text).Bool() {
		return count
	}
	last := text.Length() - 1
	for i := 0; i < last; i++ {
		if codeUnit(text, i)&0xfc00 == 0xd800 && codeUnit(text, i+1)&0xfc00 == 0xdc00 {
			count--
			i++
		}
	}
	return count
}

func codeUnit(text *js.Object, i int) int32 { return int32(text.Call("charCodeAt", i).Int()) }

// patternCheck covers the formats that are a pattern, and regex.
type patternCheck struct {
	*params
	pattern *js.Object
	failure invalidFormat
}

func (c patternCheck) run(p *payload) {
	if !matches(c.pattern, p.value) {
		c.push(p, c.failure)
	}
}

type urlCheck struct{ *params }

func (c urlCheck) run(p *payload) {
	trimmed := p.value.Call("trim")
	if js.Global.Get("URL").Call("canParse", trimmed).Bool() {
		p.value = trimmed.Call("replace", lineBreaks, "")
	} else {
		c.push(p, namedFormat("url", "URL", ""))
	}
}

// partCheck covers includes, startsWith and endsWith.
type partCheck struct {
	*params
	method  string
	part    string
	failure invalidFormat
}

func (c partCheck) run(p *payload) {
	if !p.value.Call(c.method, c.part).Bool() {
		c.push(p, c.failure)
	}
}

func newPartCheck(checkName, part string, c *params) partCheck {
	switch checkName {
	case "includes":
		return partCheck{c, checkName, part, stringFormat("includes", `include "`+part+`"`, "includes", part)}
	case "startsWith":
		return partCheck{c, checkName, part, stringFormat("starts_with", `start with "`+part+`"`, "prefix", part)}
	}
	return partCheck{c, checkName, part, stringFormat("ends_with", `end with "`+part+`"`, "suffix", part)}
}

// overwrite replaces the text with the result of a method of JavaScript strings.
type overwrite struct{ method string }

func (c overwrite) run(p *payload) { p.value = p.value.Call(c.method) }

type refine struct {
	*params
	holds func(value *js.Object) bool
	path  []pathKey
}

func (c refine) run(p *payload) {
	if !c.holds(p.value) {
		p.fail(&issue{details: custom{}, input: p.value, inst: c.params, path: c.path, resume: resumeUnless(c.abort)})
	}
}

type superRefine struct {
	refinement func(value *js.Object, addIssue func(key pathKey, message string))
}

func (c superRefine) run(p *payload) {
	c.refinement(p.value, func(key pathKey, message string) {
		p.fail(&issue{details: custom{}, input: p.value, path: []pathKey{key}, message: &message, resume: resumes})
	})
}
