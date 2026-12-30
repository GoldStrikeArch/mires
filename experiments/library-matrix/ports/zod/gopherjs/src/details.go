// What an issue says besides its path: its code, Zod's English message and its fields in the output.

package main

import (
	"strings"

	"github.com/gopherjs/gopherjs/js"
)

type details interface {
	code() string
	message(input *js.Object) string
	// show sets the fields in the order of libraries/zod/program.mjs.
	show(shown *js.Object)
}

type invalidType struct{ expected, received, format string }

func (d invalidType) code() string { return "invalid_type" }

func (d invalidType) message(input *js.Object) string {
	return "Invalid input: expected " + d.expected + ", received " + typeName(input)
}

func (d invalidType) show(shown *js.Object) {
	shown.Set("expected", d.expected)
	if d.received != "" {
		shown.Set("received", d.received)
	}
	if d.format != "" {
		shown.Set("format", d.format)
	}
}

type invalidValue struct{ values []literal }

func (d invalidValue) code() string { return "invalid_value" }

func (d invalidValue) message(*js.Object) string {
	if len(d.values) == 1 {
		return "Invalid input: expected " + quoted(d.values[0])
	}
	return "Invalid option: expected one of " + join(d.values, "|", quoted)
}

func (d invalidValue) show(shown *js.Object) { shown.Set("values", literalArray(d.values)) }

type bound struct {
	origin    string
	limit     float64
	inclusive bool
	exact     bool
	note      string
}

func (b bound) describe(sign string) string {
	switch {
	case b.exact:
		sign = "exactly "
	case b.inclusive:
		sign += "="
	}
	amount := sign + numberText(b.limit)
	switch b.origin {
	case "string":
		return "string to have " + amount + " characters"
	case "array":
		return "array to have " + amount + " items"
	}
	return b.origin + " to be " + amount
}

func (b bound) show(shown *js.Object, limitKey string) {
	shown.Set("origin", b.origin)
	shown.Set(limitKey, b.limit)
	shown.Set("inclusive", b.inclusive)
	if b.exact {
		shown.Set("exact", true)
	}
	if b.note != "" {
		shown.Set("note", b.note)
	}
}

type tooBig struct{ bound }

func (d tooBig) code() string              { return "too_big" }
func (d tooBig) message(*js.Object) string { return "Too big: expected " + d.describe("<") }
func (d tooBig) show(shown *js.Object)     { d.bound.show(shown, "maximum") }

type tooSmall struct{ bound }

func (d tooSmall) code() string              { return "too_small" }
func (d tooSmall) message(*js.Object) string { return "Too small: expected " + d.describe(">") }
func (d tooSmall) show(shown *js.Object)     { d.bound.show(shown, "minimum") }

// invalidFormat has the detail (a pattern, a prefix) under its own key. `url` has none.
type invalidFormat struct{ format, text, key, detail string }

func namedFormat(format, label, pattern string) invalidFormat {
	return invalidFormat{format: format, text: "Invalid " + label, key: "pattern", detail: pattern}
}

func stringFormat(format, text, key, detail string) invalidFormat {
	return invalidFormat{format: format, text: "Invalid string: must " + text, key: key, detail: detail}
}

func (d invalidFormat) code() string              { return "invalid_format" }
func (d invalidFormat) message(*js.Object) string { return d.text }

func (d invalidFormat) show(shown *js.Object) {
	shown.Set("format", d.format)
	if d.format != "url" {
		shown.Set("origin", "string")
		shown.Set(d.key, d.detail)
	}
}

type notMultipleOf struct{ divisor float64 }

func (d notMultipleOf) code() string { return "not_multiple_of" }

func (d notMultipleOf) message(*js.Object) string {
	return "Invalid number: must be a multiple of " + numberText(d.divisor)
}

func (d notMultipleOf) show(shown *js.Object) {
	shown.Set("origin", "number")
	shown.Set("divisor", d.divisor)
}

type unrecognizedKeys struct{ keys []string }

func (d unrecognizedKeys) code() string { return "unrecognized_keys" }

func (d unrecognizedKeys) message(*js.Object) string {
	plural := ""
	if len(d.keys) > 1 {
		plural = "s"
	}
	return "Unrecognized key" + plural + ": " + join(d.keys, ", ", func(key string) string { return `"` + key + `"` })
}

func (d unrecognizedKeys) show(shown *js.Object) { shown.Set("keys", d.keys) }

type invalidKey struct{ issues []zodIssue }

func (d invalidKey) code() string              { return "invalid_key" }
func (d invalidKey) message(*js.Object) string { return "Invalid key in record" }

func (d invalidKey) show(shown *js.Object) {
	shown.Set("origin", "record")
	shown.Set("issues", showIssues(d.issues))
}

type invalidUnion struct{ errors [][]zodIssue }

func (d invalidUnion) code() string              { return "invalid_union" }
func (d invalidUnion) message(*js.Object) string { return "Invalid input" }
func (d invalidUnion) show(shown *js.Object)     { shown.Set("errors", toArray(d.errors, showIssues)) }

type noMatchingDiscriminator struct {
	discriminator string
	options       []literal
}

func (d noMatchingDiscriminator) code() string { return "invalid_union" }

func (d noMatchingDiscriminator) message(*js.Object) string {
	if len(d.options) == 0 {
		return "Invalid input"
	}
	return "Invalid discriminator value. Expected " +
		join(d.options, " | ", func(option literal) string { return "'" + textOf(literalValue(option)) + "'" })
}

func (d noMatchingDiscriminator) show(shown *js.Object) {
	shown.Set("discriminator", d.discriminator)
	shown.Set("options", literalArray(d.options))
	shown.Set("note", "No matching discriminator")
	shown.Set("errors", newArray())
}

type custom struct{}

func (d custom) code() string              { return "custom" }
func (d custom) message(*js.Object) string { return "Invalid input" }
func (d custom) show(*js.Object)           {}

// quoted is Zod's stringifyPrimitive.
func quoted(value literal) string {
	if text, ok := value.(string); ok {
		return `"` + text + `"`
	}
	return textOf(literalValue(value))
}

func join[T any](values []T, separator string, show func(T) string) string {
	texts := make([]string, len(values))
	for i, value := range values {
		texts[i] = show(value)
	}
	return strings.Join(texts, separator)
}
