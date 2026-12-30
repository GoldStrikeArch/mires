// Zod 4.6.7's core parsing. run does what libraries/zod/program.mjs does.

package main

import "github.com/gopherjs/gopherjs/js"

func optionalInt(input *js.Object, key string, fallback int) int {
	if value := input.Get(key); value != js.Undefined {
		return value.Int()
	}
	return fallback
}

func run(input *js.Object) *js.Object {
	s := newBuilder(input.Get("defs")).build(input.Get("schema"))
	detail := input.Get("detail").Bool()
	values := input.Get("values")
	results := newArray()
	valid, invalid, issueCount := 0, 0, 0
	data := mix(-2128831035, int32(optionalInt(input, "salt", 0)))
	errors := data
	for round := optionalInt(input, "repeat", 1); round > 0; round-- {
		for i := 0; i < values.Length(); i++ {
			result := s.safeParse(values.Index(i))
			if !result.failed() {
				valid++
				data = mixValue(data, result.value)
				if detail {
					results.Call("push", showSuccess(result.value))
				}
				continue
			}
			issues := result.finish()
			invalid++
			issueCount += len(issues)
			errors = mixIssues(errors, issues)
			if detail {
				results.Call("push", showFailure(issues))
			}
		}
	}
	summary := newObject()
	summary.Set("valid", valid)
	summary.Set("invalid", invalid)
	summary.Set("issues", issueCount)
	summary.Set("data", data)
	summary.Set("errors", errors)
	if detail {
		summary.Set("results", results)
	}
	return summary
}

func main() {
	js.Module.Get("exports").Set("run", run)
}
