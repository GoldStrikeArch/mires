// What `TypedArray` lacks for typed arrays of integers.

// Unlike `TypedArray.get` without an option; the index must be in range.
@get_index external get: (TypedArray.t<int>, int) => int = ""

@send external setAll: (TypedArray.t<int>, TypedArray.t<int>) => unit = "set"

@send external setAllAt: (TypedArray.t<int>, TypedArray.t<int>, int) => unit = "set"
