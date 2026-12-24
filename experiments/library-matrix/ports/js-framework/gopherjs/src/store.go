package main

import "math"

// The generator, the word lists, the rows and the reducer of js-framework-benchmark's keyed
// `react-hooks` entry (libraries/js-framework/reference.mjs).

type mulberry32 struct{ state int32 }

func (g *mulberry32) next() float64 {
	g.state += 0x6d2b79f5
	s := uint32(g.state)
	t := int32(s^s>>15) * int32(1|s)
	t = (t + int32(uint32(t)^uint32(t)>>7)*(61|t)) ^ t
	return float64(uint32(t)^uint32(t)>>14) / 4294967296
}

var (
	generator = &mulberry32{}
	nextID    = 1
	rows      = 1000
)

func reset(seed int32, firstID, count int) {
	generator = &mulberry32{seed}
	nextID = firstID
	rows = count
}

// random rounds halves up, like Math.round.
func random(max int) int { return int(math.Floor(generator.next()*1000+0.5)) % max }

var adjectives = []string{"pretty", "large", "big", "small", "tall", "short", "long", "handsome", "plain", "quaint",
	"clean", "elegant", "easy", "angry", "crazy", "helpful", "mushy", "odd", "unsightly", "adorable", "important",
	"inexpensive", "cheap", "expensive", "fancy"}
var colours = []string{"red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black", "orange"}
var nouns = []string{"table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger", "pizza",
	"mouse", "keyboard"}

type rowData struct {
	id    int
	label string
}

type tableState struct {
	data     []*rowData
	selected int
}

type actionKind int

const (
	actionRun actionKind = iota
	actionRunLots
	actionAdd
	actionUpdate
	actionClear
	actionSwapRows
	actionRemove
	actionSelect
)

type tableAction struct {
	kind actionKind
	id   int
}

func buildData(count int) []*rowData {
	data := make([]*rowData, count)
	for i := range data {
		id := nextID
		nextID++
		adjective := adjectives[random(len(adjectives))]
		colour := colours[random(len(colours))]
		noun := nouns[random(len(nouns))]
		data[i] = &rowData{id, adjective + " " + colour + " " + noun}
	}
	return data
}

func concat(a, b []*rowData) []*rowData {
	out := make([]*rowData, len(a)+len(b))
	copy(out, a)
	copy(out[len(a):], b)
	return out
}

func reduce(state *tableState, action *tableAction) *tableState {
	data, selected := state.data, state.selected
	switch action.kind {
	case actionRun:
		return &tableState{buildData(rows), 0}
	case actionRunLots:
		return &tableState{buildData(rows * 10), 0}
	case actionAdd:
		return &tableState{concat(data, buildData(rows)), selected}
	case actionUpdate:
		next := concat(data, nil)
		for i := 0; i < len(next); i += 10 {
			r := next[i]
			next[i] = &rowData{r.id, r.label + " !!!"}
		}
		return &tableState{next, selected}
	case actionClear:
		return &tableState{nil, 0}
	case actionSwapRows:
		next := concat(data, nil)
		if len(data) > rows-2 {
			next[1], next[rows-2] = next[rows-2], next[1]
		}
		return &tableState{next, selected}
	case actionRemove:
		index := 0
		for data[index].id != action.id {
			index++
		}
		return &tableState{concat(data[:index], data[index+1:]), selected}
	case actionSelect:
		return &tableState{data, action.id}
	}
	return state
}
