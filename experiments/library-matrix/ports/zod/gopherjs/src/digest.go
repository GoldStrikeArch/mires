// The hashes of the output.

package main

import (
	"math"

	"github.com/gopherjs/gopherjs/js"
)

func mix(hash, word int32) int32 { return (hash ^ word) * 16777619 }

func mixText(hash int32, text *js.Object) int32 {
	length := text.Length()
	hash = mix(hash, int32(length))
	if length == 0 {
		return hash
	}
	hash = mix(hash, codeUnit(text, 0))
	hash = mix(hash, codeUnit(text, length>>1))
	return mix(hash, codeUnit(text, length-1))
}

// mixNumber mixes a finite double as two words: the integer part modulo 2^31, and the first ten fraction bits.
func mixNumber(hash int32, number float64) int32 {
	low := number - math.Floor(number/2147483648)*2147483648
	whole := math.Floor(low)
	return mix(mix(hash, int32(whole)), int32((low-whole)*1024))
}

func (i index) mix(hash int32) int32 { return mix(hash, int32(i)) }
func (n name) mix(hash int32) int32  { return mixText(hash, jsText(string(n))) }

func mixValue(hash int32, value *js.Object) int32 {
	switch typeOf(value) {
	case typeUndefined:
		return mix(hash, 1)
	case typeBoolean:
		if value.Bool() {
			return mix(hash, 4)
		}
		return mix(hash, 3)
	case typeNumber:
		return mixNumber(mix(hash, 5), value.Float())
	case typeString:
		return mixText(mix(hash, 6), value)
	}
	if value == nil {
		return mix(hash, 2)
	}
	if isArray(value) {
		length := value.Length()
		hash = mix(mix(hash, 7), int32(length))
		for i := 0; i < length; i++ {
			hash = mixValue(hash, value.Index(i))
		}
		return hash
	}
	keys := keysOf(value)
	hash = mix(mix(hash, 8), int32(len(keys)))
	for _, key := range keys {
		hash = mixValue(name(key).mix(hash), value.Get(key))
	}
	return hash
}

func mixIssues(hash int32, issues []zodIssue) int32 {
	hash = mix(hash, int32(len(issues)))
	for _, i := range issues {
		hash = mix(mixText(hash, jsText(i.details.code())), int32(len(i.path)))
		for _, key := range i.path {
			hash = key.mix(hash)
		}
		hash = mixText(hash, jsText(i.message))
		switch d := i.details.(type) {
		case invalidUnion:
			for _, branch := range d.errors {
				hash = mixIssues(hash, branch)
			}
		case invalidKey:
			hash = mixIssues(hash, d.issues)
		}
	}
	return hash
}
