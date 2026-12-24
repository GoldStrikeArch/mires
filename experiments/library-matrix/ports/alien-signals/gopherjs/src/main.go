package main

import "github.com/gopherjs/gopherjs/js"

type input struct {
	seed, salt                                           int32
	width, layers, scopes, effects, steps, writes, churn int
	detail                                               bool
}

type random struct{ state uint32 }

func (r *random) next() float64 {
	r.state += 0x6d2b79f5
	t := (r.state ^ r.state>>15) * (1 | r.state)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return float64(t^t>>14) / 4294967296
}

func (r *random) int(n int) int { return int(r.next() * float64(n)) }

func mix(hash, value int32) int32 { return hash*31 + value }

// program is the seeded program of `libraries/alien-signals/reference.mjs`.
func program(in input) [][]int32 {
	reset()
	rng := &random{uint32(in.seed)}
	value := func() int32 { return int32(rng.int(1000)) + 16*in.salt }
	width := in.width
	var computes, runs, cleanups, sink int32

	sources := make([]*signal, width)
	for i := range sources {
		sources[i] = newSignal(value())
	}
	write := func() {
		source := sources[rng.int(width)]
		source.write(value())
	}
	layer := make([]func() int32, width)
	for i, source := range sources {
		layer[i] = source.read
	}
	for depth := 0; depth < in.layers; depth++ {
		below := layer
		layer = make([]func() int32, width)
		for i := range layer {
			a := below[i]
			b := below[rng.int(width)]
			c := below[rng.int(width)]
			kind := rng.int(4)
			layer[i] = computed(func() int32 {
				computes++
				x := a()
				switch kind {
				case 0:
					if x&1 == 1 {
						return x + b()
					}
					return x - c()
				case 1:
					x += b()
					return x + c()
				case 2:
					return x & 15
				default:
					return x + 1
				}
			})
		}
	}
	top := layer

	watch := func(nested bool) {
		a := top[rng.int(width)]
		b := top[rng.int(width)]
		c := sources[rng.int(width)].read
		effect(func() func() {
			runs++
			x := a()
			x += b()
			sink = mix(sink, x)
			if nested {
				effect(func() func() {
					runs++
					x := c()
					sink = mix(sink, x)
					return nil
				})
			}
			return func() { cleanups++ }
		})
	}
	group := func() func() {
		return effectScope(func() {
			for i := 0; i < in.effects; i++ {
				watch(i%4 == 3)
			}
		})
	}

	scopes := make([]func(), in.scopes)
	for i := range scopes {
		scopes[i] = group()
	}
	var out [][]int32
	for step := 0; step < in.steps; step++ {
		startBatch()
		for i := 0; i < in.writes; i++ {
			write()
		}
		endBatch()
		write()
		if in.churn > 0 && len(scopes) > 0 && step%in.churn == in.churn-1 {
			index := rng.int(len(scopes))
			scopes[index]()
			scopes[index] = group()
		}
		if in.detail {
			out = append(out, []int32{sink, computes, runs, cleanups})
		}
	}
	var values int32
	for _, read := range top {
		v := read()
		values = mix(values, v)
	}
	for _, dispose := range scopes {
		dispose()
	}
	sources[0].write(value())
	return append(out, []int32{sink, computes, runs, cleanups, values})
}

func run(in *js.Object) *js.Object {
	rows := program(input{
		seed:    int32(in.Get("seed").Int()),
		salt:    int32(in.Get("salt").Int()),
		width:   in.Get("width").Int(),
		layers:  in.Get("layers").Int(),
		scopes:  in.Get("scopes").Int(),
		effects: in.Get("effects").Int(),
		steps:   in.Get("steps").Int(),
		writes:  in.Get("writes").Int(),
		churn:   in.Get("churn").Int(),
		detail:  in.Get("detail").Bool(),
	})
	array := js.Global.Get("Array")
	out := array.New(len(rows))
	for i, row := range rows {
		values := array.New(len(row))
		for j, value := range row {
			values.SetIndex(j, value)
		}
		out.SetIndex(i, values)
	}
	return out
}

func main() { js.Module.Get("exports").Set("run", run) }
