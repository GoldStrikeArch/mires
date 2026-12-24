// Entry of the GopherJS port: the seeded program of libraries/yjs/reference.mjs. The input is read
// through *js.Object; the rows are slices that GopherJS converts to JS arrays.

package main

import (
	"math"
	"slices"
	"strconv"

	"github.com/gopherjs/gopherjs/js"
)

// mulberry32 is a seeded generator of [0, 1).
type mulberry32 struct {
	state uint32
}

func (g *mulberry32) next() float64 {
	g.state += 0x6d2b79f5
	s := g.state
	t := (s ^ s>>15) * (1 | s)
	t = (t + (t^t>>7)*(61|t)) ^ t
	return float64(t^t>>14) / 4294967296
}

func (g *mulberry32) below(n int) int { return int(math.Floor(g.next() * float64(n))) }

func hashBytes(h int32, bytes []byte) int32 {
	for _, b := range bytes {
		h = h*31 + int32(b)
	}
	return h
}

// hashString hashes the UTF-16 units of s.
func hashString(h int32, s string) int32 {
	for _, r := range s {
		if r >= 0x10000 {
			h = h*31 + (0xd800 + (r-0x10000)>>10)
			r = 0xdc00 + (r-0x10000)&0x3ff
		}
		h = h*31 + r
	}
	return h
}

const letters = "etaoinshrdlucmfwypvbgkjqxz      ETAOIN.,;0123456789\n"

type peer struct {
	doc             *Doc
	text, dict, seq *Type
	cursor, seen    int
}

type program struct {
	random, content *mulberry32
	keys            int
	log             *updateLog
}

func (g *program) word(length int) string {
	s := ""
	for i := 0; i < length; i++ {
		at := g.content.below(len(letters))
		s += letters[at : at+1]
	}
	return s
}

func (g *program) value() *Value {
	switch g.random.below(6) {
	case 0:
		return numberValue(float64(g.content.below(200) - 100))
	case 1:
		return numberValue(float64(g.content.below(1000000) * 1000))
	case 2:
		return numberValue(float64(g.content.below(64))/8 + 0.125)
	case 3:
		return numberValue(float64(g.content.below(1000))/7 + 0.1)
	case 4:
		return boolValue(g.content.below(2) == 1)
	}
	return stringValue(g.word(3 + g.random.below(6)))
}

func (g *program) open(clientID int) *peer {
	doc := newDoc(clientID)
	doc.on("update", &listener{clientID, g.log})
	return &peer{doc: doc, text: doc.get("text", yText), dict: doc.get("map", yMap), seq: doc.get("list", yArray)}
}

func (g *program) sync(p *peer) {
	for p.seen < len(g.log.entries) {
		e := g.log.entries[p.seen]
		if e.from != p.doc.clientID {
			applyUpdate(p.doc, e.update, remote)
		}
		p.seen++
	}
}

func (g *program) edit(p *peer) {
	random, content := g.random, g.content
	op := random.below(100)
	if op < 50 {
		// Typing at a cursor that sometimes jumps.
		if random.below(12) == 0 || p.cursor > p.text.length {
			p.cursor = random.below(p.text.length + 1)
		}
		limit := 3
		if random.below(10) == 0 {
			limit = 40
		}
		typed := g.word(1 + random.below(limit))
		p.text.textInsert(p.cursor, typed)
		p.cursor += utf16Len(typed)
	} else if op < 62 {
		limit := 3
		if random.below(8) == 0 {
			limit = 30
		}
		length := min(p.text.length, 1+random.below(limit))
		if length > 0 {
			at := random.below(p.text.length - length + 1)
			p.text.textDelete(at, length)
			p.cursor = at
		}
	} else if op < 72 {
		key := "key" + strconv.Itoa(random.below(g.keys))
		p.dict.mapSet(key, g.value())
	} else if op < 75 {
		p.dict.mapDelete("key" + strconv.Itoa(random.below(g.keys)))
	} else if op < 85 {
		initialCall := p.doc.begin("", true)
		item := newType(yMap)
		p.seq.arrayInsert(random.below(p.seq.length+1), []*Value{typeValue(item)})
		item.mapSet("title", stringValue(g.word(4+random.below(12))))
		item.mapSet("done", boolValue(false))
		first := numberValue(float64(content.below(10)))
		second := stringValue(g.word(3))
		rank := numberValue(float64(content.below(5)))
		pinned := boolValue(content.below(2) == 1)
		third := &Value{kind: kindObject, keys: []string{"rank", "pinned"}, items: []*Value{rank, pinned}}
		item.mapSet("tags", arrayValue(first, second, third))
		p.doc.end(initialCall)
	} else if op < 95 {
		if p.seq.length > 0 {
			item := p.seq.listGet(random.below(p.seq.length)).typ
			if random.below(2) == 0 {
				done := item.mapGet("done")
				item.mapSet("done", boolValue(done == nil || !done.boolean))
			} else {
				item.mapSet("title", stringValue(g.word(4+random.below(12))))
			}
		}
	} else if p.seq.length > 0 {
		p.seq.arrayDelete(random.below(p.seq.length), 1)
	}
}

// contents is what the program reads from a document.
type contents struct {
	text    string
	keys    []string
	values  []*Value
	list    [][]*Value
	structs int
}

func read(p *peer) *contents {
	c := &contents{text: p.text.textString(), keys: p.dict.mapKeys()}
	for _, e := range p.doc.store.clients.entries {
		c.structs += len(e.value.structs)
	}
	slices.Sort(c.keys)
	for _, key := range c.keys {
		c.values = append(c.values, p.dict.mapGet(key))
	}
	for n := p.seq.start; n != nil; n = n.right {
		if n.countable() && !n.deleted() {
			for i := 0; i < n.length; i++ {
				item := n.content.at(i).typ
				c.list = append(c.list, []*Value{item.mapGet("title"), item.mapGet("done"), item.mapGet("tags")})
			}
		}
	}
	return c
}

func (c *contents) detail() []interface{} {
	entries := []interface{}{}
	for i, key := range c.keys {
		entries = append(entries, []interface{}{key, toJS(c.values[i])})
	}
	list := []interface{}{}
	for _, row := range c.list {
		list = append(list, toJSArray(row))
	}
	return []interface{}{c.text, entries, list}
}

func toJSArray(values []*Value) []interface{} {
	items := []interface{}{}
	for _, value := range values {
		items = append(items, toJS(value))
	}
	return items
}

func toJS(value *Value) interface{} {
	if value == nil {
		return js.Undefined
	}
	switch value.kind {
	case kindNull:
		return nil
	case kindBool:
		return value.boolean
	case kindNumber:
		return value.number
	case kindString:
		return value.str
	case kindArray:
		return toJSArray(value.items)
	case kindObject:
		object := js.Global.Get("Object").New()
		for i, key := range value.keys {
			object.Set(key, toJS(value.items[i]))
		}
		return object
	}
	return js.Undefined
}

func run(input *js.Object) interface{} {
	seed := input.Get("seed").Int()
	g := &program{
		random:  &mulberry32{uint32(seed)},
		content: &mulberry32{uint32(seed + input.Get("salt").Int())},
		keys:    input.Get("keys").Int(),
		log:     &updateLog{},
	}
	peers := make([]*peer, input.Get("peers").Int())
	for i := range peers {
		peers[i] = g.open(1000 + i*77)
	}
	edits, syncEvery := input.Get("edits").Int(), input.Get("syncEvery").Int()
	for i := 0; i < edits; i++ {
		g.edit(peers[g.random.below(len(peers))])
		if g.random.below(syncEvery) == 0 {
			g.sync(peers[g.random.below(len(peers))])
		}
	}
	for _, p := range peers {
		g.sync(p)
	}

	var hash int32
	bytes := 0
	for _, e := range g.log.entries {
		bytes += len(e.update)
		hash = hashBytes(hash, e.update)
	}
	out := []interface{}{[]interface{}{len(g.log.entries), bytes, hash}}
	reader := g.open(1)
	applyUpdate(reader.doc, encodeState(peers[0].doc), remote)
	for _, p := range append(slices.Clone(peers), reader) {
		c := read(p)
		state := encodeState(p.doc)
		out = append(out, []interface{}{
			utf16Len(c.text), hashString(0, c.text), len(c.keys), len(c.list), c.structs,
			len(state), hashBytes(0, state), hashBytes(0, encodeStateVector(p.doc)),
		})
		if input.Get("detail").Bool() {
			out = append(out, c.detail())
		}
	}
	// What a reconnecting peer with an old copy is sent.
	late := g.open(2)
	for _, e := range g.log.entries[:len(g.log.entries)>>1] {
		applyUpdate(late.doc, e.update, remote)
	}
	missing := encodeStateAsUpdate(peers[0].doc, encodeStateVector(late.doc))
	applyUpdate(late.doc, missing, remote)
	return append(out, []interface{}{len(missing), hashBytes(0, missing), hashBytes(0, encodeState(late.doc))})
}

func main() {
	js.Module.Get("exports").Set("run", run)
}
