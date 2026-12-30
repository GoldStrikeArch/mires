package program

// mulberry32 is a seeded generator of numbers in [0, 1).
type mulberry32 struct{ state uint32 }

func newRandom(seed int) *mulberry32 { return &mulberry32{uint32(seed)} }

func (r *mulberry32) next() float64 {
	r.state += 0x6d2b79f5
	s := r.state
	t := (s ^ s>>15) * (1 | s)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return float64(t^t>>14) / 4294967296
}

func (r *mulberry32) below(count int) int    { return int(r.next() * float64(count)) }
func (r *mulberry32) isOneIn(count int) bool { return r.below(count) == 0 }

func pick[T any](r *mulberry32, choices []T) T { return choices[r.below(len(choices))] }
