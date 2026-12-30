// The full results for `detail`.

package main

import "github.com/gopherjs/gopherjs/js"

func toArray[T any](values []T, convert func(T) *js.Object) *js.Object {
	array := newArray()
	for _, value := range values {
		array.Call("push", convert(value))
	}
	return array
}

func literalArray(values []literal) *js.Object { return toArray(values, literalValue) }

func showSuccess(value *js.Object) *js.Object {
	result := newObject()
	result.Set("success", true)
	result.Set("data", value)
	return result
}

func showFailure(issues []zodIssue) *js.Object {
	result := newObject()
	result.Set("success", false)
	result.Set("issues", showIssues(issues))
	result.Set("flat", flattenError(issues))
	return result
}

func showIssues(issues []zodIssue) *js.Object { return toArray(issues, showIssue) }

func showIssue(i zodIssue) *js.Object {
	shown := newObject()
	shown.Set("code", i.details.code())
	i.details.show(shown)
	shown.Set("path", toArray(i.path, pathKey.value))
	shown.Set("message", i.message)
	return shown
}

// flattenError is Zod's flattenError.
func flattenError(issues []zodIssue) *js.Object {
	formErrors, fieldErrors := newArray(), newObject()
	for _, i := range issues {
		messages := formErrors
		if len(i.path) > 0 {
			key := textOf(i.path[0].value())
			if !hasOwn(fieldErrors, key) {
				fieldErrors.Set(key, newArray())
			}
			messages = fieldErrors.Get(key)
		}
		messages.Call("push", i.message)
	}
	flat := newObject()
	flat.Set("formErrors", formErrors)
	flat.Set("fieldErrors", fieldErrors)
	return flat
}
