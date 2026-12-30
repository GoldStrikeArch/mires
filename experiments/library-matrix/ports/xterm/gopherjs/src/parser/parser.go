// Package parser recognizes escape sequences and runs the handlers registered for them.
package parser

import "matrix/xterm/src/width"

// CSIHandler returns whether it handled the sequence; if not, the one registered before is asked.
type CSIHandler func(params *Params) bool

const (
	can = 0x18
	sub = 0x1a
	esc = 0x1b
)

// Parser is the state machine for escape sequences.
type Parser struct {
	// Preceding is the character that a combining character would join, if one was just printed.
	Preceding width.Properties

	print   func(data []rune)
	execute map[rune]func()
	csi     map[int][]CSIHandler
	esc     map[int]func()
	osc     oscParser
	dcs     dcsParser

	state   state
	params  *Params
	collect int
}

// New returns a parser that hands runs of printable characters to print.
func New(print func(data []rune)) *Parser {
	p := &Parser{
		print:   print,
		execute: map[rune]func(){},
		csi:     map[int][]CSIHandler{},
		esc:     map[int]func(){},
		osc:     oscParser{handlers: map[int]payloads[OSCHandler]{}, id: -1},
		dcs:     dcsParser{handlers: map[int]payloads[DCSHandler]{}},
		params:  newParams(),
	}
	p.params.reset()
	return p
}

// identifier packs prefix, intermediates and final byte of a sequence, one byte each.
func identifier(id string) int {
	identifier := 0
	for i := 0; i < len(id); i++ {
		identifier = identifier<<8 | int(id[i])
	}
	return identifier
}

// OnCSI registers a handler for a control sequence.
func (p *Parser) OnCSI(id string, handler CSIHandler) {
	p.csi[identifier(id)] = append(p.csi[identifier(id)], handler)
}

// OnESC registers the handler for an escape sequence.
func (p *Parser) OnESC(id string, handler func()) { p.esc[identifier(id)] = handler }

// OnExecute registers the handler for a control character.
func (p *Parser) OnExecute(code rune, handler func()) { p.execute[code] = handler }

// OnOSC registers a handler for an operating system command.
func (p *Parser) OnOSC(id int, handler OSCHandler) { p.osc.register(id, handler) }

// OnDCS registers a handler for a device control string.
func (p *Parser) OnDCS(id string, handler DCSHandler) { p.dcs.register(identifier(id), handler) }

// Reset forgets a sequence that has begun.
func (p *Parser) Reset() {
	p.state = stateGround
	p.osc.reset()
	p.dcs.reset()
	p.clear()
	p.Preceding = 0
}

func (p *Parser) clear() {
	p.params.reset()
	p.collect = 0
}

// dispatchCSI runs the handlers of a control sequence. Unknown sequences are ignored.
func (p *Parser) dispatchCSI(code rune) {
	handlers := p.csi[p.collect<<8|int(code)]
	for i := len(handlers) - 1; i >= 0; i-- {
		if handlers[i](p.params) {
			return
		}
	}
}

// readParams reads the parameter characters at the start of data and returns how many there are.
func (p *Parser) readParams(data []rune) int {
	for i, code := range data {
		switch {
		case code == ';':
			p.params.addParam(0)
		case code == ':':
			p.params.addSubParam(-1)
		case code >= '0' && code <= '9':
			p.params.addDigit(int(code - '0'))
		default:
			return i
		}
	}
	return len(data)
}

// Parse runs the handlers of everything in data.
func (p *Parser) Parse(data []rune) {
	for i := 0; i < len(data); {
		code := data[i]
		action, next := vt500Transitions.lookup(p.state, code)
		end := i + 1
		switch action {
		case actionPrint:
			// Printable characters are handed over in runs.
			for end < len(data) && isPrintable(data[end]) {
				end++
			}
			p.print(data[i:end])
		case actionExecute:
			if handler := p.execute[code]; handler != nil {
				handler()
			}
			p.Preceding = 0
		case actionIgnore, actionError:
		case actionCSIDispatch:
			p.dispatchCSI(code)
			p.Preceding = 0
		case actionParam:
			end = i + p.readParams(data[i:])
		case actionCollect:
			p.collect = p.collect<<8 | int(code)
		case actionESCDispatch:
			if handler := p.esc[p.collect<<8|int(code)]; handler != nil {
				handler()
			}
			p.Preceding = 0
		case actionClear:
			p.clear()
		case actionDCSHook:
			p.dcs.hook(p.collect<<8|int(code), p.params)
		case actionDCSPut:
			for end < len(data) && !endsDCSRun(data[end]) {
				end++
			}
			p.dcs.put(data[i:end])
		case actionDCSUnhook:
			p.dcs.unhook(code != can && code != sub)
			if code == esc {
				next = stateEscape
			}
			p.clear()
			p.Preceding = 0
		case actionOSCStart:
			p.osc.start()
		case actionOSCPut:
			for end < len(data) && !endsOSCRun(data[end]) {
				end++
			}
			p.osc.put(data[i:end])
		case actionOSCEnd:
			p.osc.end(code != can && code != sub)
			if code == esc {
				next = stateEscape
			}
			p.clear()
			p.Preceding = 0
		}
		p.state = next
		i = end
	}
}

func isC1(code rune) bool { return code >= 0x80 && code < nonASCIIPrintable }

func isPrintable(code rune) bool { return code >= 0x20 && code != 0x7f && !isC1(code) }

func endsDCSRun(code rune) bool { return code == can || code == sub || code == esc || isC1(code) }

func endsOSCRun(code rune) bool { return code < 0x20 || isC1(code) }
