package main

// random is the generator mulberry32 of program.mjs. It holds the state.
type random uint32

func newRandom(seed int) *random {
	r := random(seed)
	return &r
}

// below returns a whole number from 0 to count - 1.
func (r *random) below(count int) int {
	*r += 0x6d2b79f5
	s := uint32(*r)
	t := (s ^ s>>15) * (1 | s)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return int(float64(t^t>>14) / 4294967296 * float64(count))
}

func mix(hash int32, value int) int32 { return hash*31 + int32(value) }

func hashString(hash int32, text string) int32 {
	for _, unit := range unitsOf(text) {
		hash = mix(hash, int(unit))
	}
	return hash
}
