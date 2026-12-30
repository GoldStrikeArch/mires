package main

import "unicode/utf16"

// A random is a mulberry32 generator.
type random struct{ state uint32 }

// below returns a number from 0 until max.
func (r *random) below(max int) int {
	r.state += 0x6d2b79f5
	t := (r.state ^ r.state>>15) * (1 | r.state)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return int(float64(t^t>>14) / 4294967296 * float64(max))
}

// hashText continues hash with the UTF-16 code units of text.
func hashText(hash int32, text string) int32 {
	units := make([]uint16, 0, 2)
	for _, char := range text {
		for _, unit := range utf16.AppendRune(units, char) {
			hash = hash*31 + int32(unit)
		}
	}
	return hash
}
