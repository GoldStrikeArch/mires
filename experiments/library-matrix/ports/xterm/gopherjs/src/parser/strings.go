package parser

// Handlers for the two kinds of sequences that carry a string: OSC and DCS.

// payloadLimit is the number of characters after which a string is dropped.
const payloadLimit = 10_000_000

// OSCHandler and the other handlers return whether they handled the sequence; if not, the one
// registered before is asked.
type OSCHandler func(data string) bool

// DCSHandler also gets the parameters before the string.
type DCSHandler func(data string, params *Params) bool

// payload collects the string for one handler.
type payload[H any] struct {
	handler  H
	data     []rune
	hitLimit bool
}

func (p *payload[H]) start() {
	p.data = nil
	p.hitLimit = false
}

func (p *payload[H]) put(data []rune) {
	if p.hitLimit {
		return
	}
	p.data = append(p.data, data...)
	if len(p.data) > payloadLimit {
		p.data = nil
		p.hitLimit = true
	}
}

// payloads are those of the handlers of one sequence, in the order of their registration.
type payloads[H any] []*payload[H]

func (ps payloads[H]) start() {
	for _, p := range ps {
		p.start()
	}
}

func (ps payloads[H]) put(data []rune) {
	for i := len(ps) - 1; i >= 0; i-- {
		ps[i].put(data)
	}
}

// end runs the handlers if the string ended well, the newest first, until one handles it.
func (ps payloads[H]) end(success bool, run func(handler H, data string) bool) {
	for i := len(ps) - 1; i >= 0; i-- {
		p := ps[i]
		if success && !p.hitLimit && run(p.handler, string(p.data)) {
			success = false
		}
		p.start()
	}
}

type oscState int

const (
	oscStart oscState = iota
	oscID
	oscPayload
	oscAbort
)

// oscParser reads `OSC id ; payload ST`.
type oscParser struct {
	handlers map[int]payloads[OSCHandler]
	state    oscState
	id       int
}

func (o *oscParser) register(id int, handler OSCHandler) {
	o.handlers[id] = append(o.handlers[id], &payload[OSCHandler]{handler: handler})
}

func (o *oscParser) reset() {
	if o.state == oscPayload {
		o.handlers[o.id].start()
	}
	o.id = -1
	o.state = oscStart
}

func (o *oscParser) start() {
	o.reset()
	o.state = oscID
}

func (o *oscParser) put(data []rune) {
	if o.state == oscID {
		i := 0
		for ; i < len(data) && data[i] >= '0' && data[i] <= '9'; i++ {
			o.id = appendDigit(max(o.id, 0), int(data[i]-'0'))
		}
		if i == len(data) {
			return
		}
		if data[i] != ';' {
			o.state = oscAbort
			return
		}
		o.state = oscPayload
		o.handlers[o.id].start()
		data = data[i+1:]
	}
	if o.state == oscPayload && len(data) > 0 {
		o.handlers[o.id].put(data)
	}
}

func (o *oscParser) end(success bool) {
	if o.state == oscID {
		o.handlers[o.id].start()
	}
	if o.state == oscID || o.state == oscPayload {
		o.handlers[o.id].end(success, func(handler OSCHandler, data string) bool { return handler(data) })
	}
	o.id = -1
	o.state = oscStart
}

// dcsParser reads `DCS params intermediates final payload ST`.
type dcsParser struct {
	handlers map[int]payloads[DCSHandler]
	active   payloads[DCSHandler]
	params   *Params
}

func (d *dcsParser) register(identifier int, handler DCSHandler) {
	d.handlers[identifier] = append(d.handlers[identifier], &payload[DCSHandler]{handler: handler})
}

func (d *dcsParser) reset() {
	d.active.start()
	d.active = nil
}

func (d *dcsParser) hook(identifier int, params *Params) {
	d.reset()
	d.active = d.handlers[identifier]
	if len(d.active) > 0 {
		d.params = params.clone()
		d.active.start()
	}
}

func (d *dcsParser) put(data []rune) { d.active.put(data) }

func (d *dcsParser) unhook(success bool) {
	d.active.end(success, func(handler DCSHandler, data string) bool { return handler(data, d.params) })
	d.active = nil
}
