// The user-written functions of libraries/zod/functions.mjs.

package main

import (
	"fmt"
	"math"

	"github.com/gopherjs/gopherjs/js"
)

var transforms = map[string]func(value *js.Object, p *payload) *js.Object{
	"size":  func(value *js.Object, _ *payload) *js.Object { return value.Get("length") },
	"cents": func(value *js.Object, _ *payload) *js.Object { return jsNumber(jsRound(value.Float() * 100)) },
	"upper": func(value *js.Object, _ *payload) *js.Object { return value.Call("toUpperCase") },
	"split": func(value *js.Object, _ *payload) *js.Object { return value.Call("split", ",") },
	"wrap": func(value *js.Object, _ *payload) *js.Object {
		wrapped := newObject()
		wrapped.Set("value", value)
		return wrapped
	},
	"fullName": func(value *js.Object, _ *payload) *js.Object {
		return jsText(value.Get("first")).Call("concat", " ", jsText(value.Get("last")))
	},
	"toNumber": func(value *js.Object, p *payload) *js.Object {
		number := numberOf(value)
		if math.IsNaN(number) {
			message := "Not a number"
			p.fail(&issue{details: custom{}, input: value, message: &message})
			return js.Undefined
		}
		return jsNumber(number)
	},
}

var refinements = map[string]func(value *js.Object) bool{
	"even":           func(value *js.Object) bool { return math.Mod(value.Float(), 2) == 0 },
	"noSpaces":       func(value *js.Object) bool { return value.Call("indexOf", " ").Int() < 0 },
	"passwordsMatch": func(value *js.Object) bool { return value.Get("password") == value.Get("confirm") },
	"endAfterStart":  func(value *js.Object) bool { return numberOf(value.Get("end")) >= numberOf(value.Get("start")) },
	"notEmpty":       func(value *js.Object) bool { return len(keysOf(value)) > 0 },
}

var superRefinements = map[string]func(value *js.Object, addIssue func(key pathKey, message string)){
	"uniqueItems": func(value *js.Object, addIssue func(key pathKey, message string)) {
		for i := 0; i < value.Length(); i++ {
			if value.Call("indexOf", value.Index(i)).Int() < i {
				addIssue(index(i), fmt.Sprint("Duplicate item at ", i))
			}
		}
	},
	"totalMatches": func(value *js.Object, addIssue func(key pathKey, message string)) {
		items := value.Get("items")
		sum := 0.0
		for i := 0; i < items.Length(); i++ {
			sum += numberOf(items.Index(i).Get("qty")) * numberOf(items.Index(i).Get("price"))
		}
		if math.Abs(sum-numberOf(value.Get("total"))) > 0.005 {
			addIssue(name("total"), "Total does not match the items")
		}
	},
}

func named[T any](functions map[string]T, d *js.Object) T {
	function, ok := functions[d.Get("name").String()]
	if !ok {
		panic("unknown function " + d.Get("name").String())
	}
	return function
}
