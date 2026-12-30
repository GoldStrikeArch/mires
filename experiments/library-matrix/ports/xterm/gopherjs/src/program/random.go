package program

// random is the mulberry32 generator.
type random struct{ state uint32 }

func (r *random) next() float64 {
	r.state += 0x6d2b79f5
	t := (r.state ^ r.state>>15) * (1 | r.state)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return float64(t^t>>14) / (1 << 32)
}

func (r *random) below(limit int) int { return int(r.next() * float64(limit)) }

func pick[T any](r *random, items []T) T { return items[r.below(len(items))] }
