// The untyped JavaScript values Zod reads and builds, and the host functions it calls on them.
//
// Text that comes from the values stays a JavaScript string, because GopherJS's conversion garbles lone surrogates.

package main

import "github.com/gopherjs/gopherjs/js"

var (
	jsObject             = js.Global.Get("Object")
	jsArray              = js.Global.Get("Array")
	jsReflect            = js.Global.Get("Reflect")
	hasOwnProperty       = jsObject.Get("prototype").Get("hasOwnProperty")
	propertyIsEnumerable = jsObject.Get("prototype").Get("propertyIsEnumerable")
)

func newObject() *js.Object               { return jsObject.New() }
func newArray() *js.Object                { return jsArray.New() }
func arrayOfLength(length int) *js.Object { return jsArray.New(length) }

// The results of typeOf. They stay JavaScript strings, so that comparing them needs no conversion.
var (
	typeUndefined = js.InternalObject("undefined")
	typeBoolean   = js.InternalObject("boolean")
	typeNumber    = js.InternalObject("number")
	typeString    = js.InternalObject("string")
	typeFunction  = js.InternalObject("function")
	typeObject    = js.InternalObject("object")
)

// typeOf is the typeof operator, as the GopherJS prelude has it.
func typeOf(value *js.Object) *js.Object { return js.Global.Call("$typeOf", value) }

func isString(value *js.Object) bool { return typeOf(value) == typeString }
func isNumber(value *js.Object) bool { return typeOf(value) == typeNumber }
func isArray(value *js.Object) bool  { return jsArray.Call("isArray", value).Bool() }

// isReference tells if the value has an identity: an object or an array.
func isReference(value *js.Object) bool { return value != nil && typeOf(value) == typeObject }

// isObject is Zod's isObject: an object that is neither null nor an array.
func isObject(value *js.Object) bool { return isReference(value) && !isArray(value) }

// lengthOf returns `length` of any value that has one, which need not be a number, or else undefined.
func lengthOf(value *js.Object) *js.Object {
	if value == nil || value == js.Undefined {
		return js.Undefined
	}
	return value.Get("length")
}

func hasKey(object *js.Object, key string) bool { return jsReflect.Call("has", object, key).Bool() }
func hasOwn(object *js.Object, key string) bool {
	return hasOwnProperty.Call("call", object, key).Bool()
}

func isEnumerable(object *js.Object, key string) bool {
	return propertyIsEnumerable.Call("call", object, key).Bool()
}

func stringsOf(array *js.Object) []string {
	texts := make([]string, array.Length())
	for i := range texts {
		texts[i] = array.Index(i).String()
	}
	return texts
}

func keysOf(object *js.Object) []string    { return stringsOf(jsObject.Call("keys", object)) }
func ownKeysOf(object *js.Object) []string { return stringsOf(jsReflect.Call("ownKeys", object)) }

// jsText is String(value), which also makes a JavaScript string of a Go one.
func jsText(value interface{}) *js.Object { return js.Global.Call("String", value) }

func textOf(value *js.Object) string     { return jsText(value).String() }
func numberText(number float64) string   { return jsText(number).String() }
func numberOf(value *js.Object) float64  { return js.Global.Call("Number", value).Float() }
func jsNumber(number float64) *js.Object { return js.InternalObject(number) }

func jsRound(number float64) float64 { return js.Global.Get("Math").Call("round", number).Float() }

func constructorOf(object *js.Object) *js.Object {
	if constructor := object.Get("constructor"); typeOf(constructor) == typeFunction {
		return constructor
	}
	return js.Undefined
}

// isPlain is Zod's isPlainObject for an object: it is not an instance of a class.
func isPlain(object *js.Object) bool {
	constructor := constructorOf(object)
	if constructor == js.Undefined {
		return true
	}
	prototype := constructor.Get("prototype")
	return isObject(prototype) && hasOwn(prototype, "isPrototypeOf")
}

// typeName is Zod's parsedType, with the names of the English locale and of classes.
func typeName(value *js.Object) string {
	kind := typeOf(value)
	switch {
	case kind == typeNumber && !js.Global.Call("isFinite", value).Bool():
		return textOf(value)
	case kind != typeObject:
		return kind.String()
	case value == nil:
		return "null"
	case isArray(value):
		return "array"
	}
	constructor := constructorOf(value)
	if jsObject.Call("getPrototypeOf", value) == jsObject.Get("prototype") || constructor == js.Undefined {
		return kind.String()
	}
	return textOf(constructor.Get("name"))
}

// shallowClone is Zod's shallowClone, for the values a default can have here.
func shallowClone(value *js.Object) *js.Object {
	switch {
	case isObject(value) && isPlain(value):
		return jsObject.Call("assign", newObject(), value)
	case isArray(value):
		return value.Call("slice")
	}
	return value
}

func newRegExp(source, flags string) *js.Object { return js.Global.Get("RegExp").New(source, flags) }

func matches(pattern, text *js.Object) bool {
	pattern.Set("lastIndex", 0)
	return pattern.Call("test", text).Bool()
}
