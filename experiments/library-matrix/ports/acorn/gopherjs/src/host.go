// The JavaScript built-ins the port uses, and its strings.

package main

import (
	"strings"

	"github.com/gopherjs/gopherjs/js"
)

func newObject() *js.Object { return js.Global.Get("Object").New() }

// fromJSString converts a string. GopherJS's own conversion garbles lone surrogates.
func fromJSString(text *js.Object) string {
	if text.Call("isWellFormed").Bool() {
		return text.String()
	}
	var out strings.Builder
	for i := 0; i < text.Length(); {
		char := rune(text.Call("codePointAt", i).Int())
		out.WriteString(encode(char))
		if char >= 0x10000 {
			i++
		}
		i++
	}
	return out.String()
}

func toJSString(text string) *js.Object {
	if !hasLoneSurrogate(text) {
		return js.Global.Call("String", text)
	}
	out := js.Global.Get("Array").New()
	for _, unit := range utf16Units(text) {
		out.Call("push", js.Global.Get("String").Call("fromCharCode", unit))
	}
	return out.Call("join", "")
}

// isHostRegExp tells if the host accepts a literal that the validator accepted: it may know fewer flags
// and properties.
func isHostRegExp(pattern, flags string) (ok bool) {
	defer func() {
		if recover() != nil {
			ok = false
		}
	}()
	js.Global.Get("RegExp").New(toJSString(pattern), flags)
	return true
}

// bigIntDigits returns the decimal digits of a BigInt literal without its suffix.
func bigIntDigits(literal string) string {
	return js.Global.Call("BigInt", literal).Call("toString").String()
}

func parseOctal(text string) float64 { return js.Global.Call("parseInt", text, 8).Float() }

func numberToString(value float64) string { return js.Global.Call("String", value).String() }
