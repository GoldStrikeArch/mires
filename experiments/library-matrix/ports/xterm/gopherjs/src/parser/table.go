package parser

type state uint8

const (
	stateGround state = iota
	stateEscape
	stateEscapeIntermediate
	stateCSIEntry
	stateCSIParam
	stateCSIIntermediate
	stateCSIIgnore
	stateSosPmApcString
	stateOSCString
	stateDCSEntry
	stateDCSParam
	stateDCSIgnore
	stateDCSIntermediate
	stateDCSPassthrough
)

type action uint8

const (
	actionIgnore action = iota
	actionError
	actionPrint
	actionExecute
	actionOSCStart
	actionOSCPut
	actionOSCEnd
	actionCSIDispatch
	actionParam
	actionCollect
	actionESCDispatch
	actionClear
	actionDCSHook
	actionDCSPut
	actionDCSUnhook
)

// nonASCIIPrintable stands for every printable character outside of ASCII.
const nonASCIIPrintable = 0xa0

// transitionTable has one entry per state and character: the action in the upper four bits, the
// next state below.
type transitionTable [4095]uint8

func (t *transitionTable) add(code int, current state, do action, next state) {
	t[int(current)<<8|code] = uint8(do)<<4 | uint8(next)
}

// addRange includes the last character.
func (t *transitionTable) addRange(first, last int, current state, do action, next state) {
	for code := first; code <= last; code++ {
		t.add(code, current, do, next)
	}
}

// addExecutables adds the C0 controls that no state cancels on.
func (t *transitionTable) addExecutables(current state, do action, next state) {
	t.addRange(0x00, 0x17, current, do, next)
	t.add(0x19, current, do, next)
	t.addRange(0x1c, 0x1f, current, do, next)
}

func (t *transitionTable) lookup(current state, code rune) (do action, next state) {
	entry := t[int(current)<<8|int(min(code, nonASCIIPrintable))]
	return action(entry >> 4), state(entry & 15)
}

// vt500Transitions follows https://vt100.net/emu/dec_ansi_parser
var vt500Transitions = newVT500Transitions()

func newVT500Transitions() *transitionTable {
	t := &transitionTable{}
	for i := range t {
		t[i] = uint8(actionError)<<4 | uint8(stateGround)
	}
	t.addRange(0x20, 0x7e, stateGround, actionPrint, stateGround)
	for state := stateGround; state <= stateDCSPassthrough; state++ {
		t.add(0x18, state, actionExecute, stateGround)
		t.add(0x1a, state, actionExecute, stateGround)
		t.add(0x99, state, actionExecute, stateGround)
		t.add(0x9a, state, actionExecute, stateGround)
		t.addRange(0x80, 0x8f, state, actionExecute, stateGround)
		t.addRange(0x90, 0x97, state, actionExecute, stateGround)
		t.add(0x9c, state, actionIgnore, stateGround)
		t.add(0x1b, state, actionClear, stateEscape)
		t.add(0x9d, state, actionOSCStart, stateOSCString)
		t.add(0x98, state, actionIgnore, stateSosPmApcString)
		t.add(0x9e, state, actionIgnore, stateSosPmApcString)
		t.add(0x9f, state, actionIgnore, stateSosPmApcString)
		t.add(0x9b, state, actionClear, stateCSIEntry)
		t.add(0x90, state, actionClear, stateDCSEntry)
	}
	// Executables and DEL.
	t.addExecutables(stateGround, actionExecute, stateGround)
	t.addExecutables(stateEscape, actionExecute, stateEscape)
	t.add(0x7f, stateEscape, actionIgnore, stateEscape)
	t.addExecutables(stateOSCString, actionIgnore, stateOSCString)
	t.addExecutables(stateCSIEntry, actionExecute, stateCSIEntry)
	t.add(0x7f, stateCSIEntry, actionIgnore, stateCSIEntry)
	t.addExecutables(stateCSIParam, actionExecute, stateCSIParam)
	t.add(0x7f, stateCSIParam, actionIgnore, stateCSIParam)
	t.addExecutables(stateCSIIgnore, actionExecute, stateCSIIgnore)
	t.addExecutables(stateCSIIntermediate, actionExecute, stateCSIIntermediate)
	t.add(0x7f, stateCSIIntermediate, actionIgnore, stateCSIIntermediate)
	t.addExecutables(stateEscapeIntermediate, actionExecute, stateEscapeIntermediate)
	t.add(0x7f, stateEscapeIntermediate, actionIgnore, stateEscapeIntermediate)
	// OSC.
	t.add(0x5d, stateEscape, actionOSCStart, stateOSCString)
	t.addRange(0x20, 0x7e, stateOSCString, actionOSCPut, stateOSCString)
	t.add(0x7f, stateOSCString, actionOSCPut, stateOSCString)
	t.add(0x9c, stateOSCString, actionOSCEnd, stateGround)
	t.add(0x1b, stateOSCString, actionOSCEnd, stateGround)
	t.add(0x18, stateOSCString, actionOSCEnd, stateGround)
	t.add(0x1a, stateOSCString, actionOSCEnd, stateGround)
	t.add(0x07, stateOSCString, actionOSCEnd, stateGround)
	t.addRange(0x1c, 0x1f, stateOSCString, actionIgnore, stateOSCString)
	// SOS, PM and APC do nothing.
	t.add(0x58, stateEscape, actionIgnore, stateSosPmApcString)
	t.add(0x5e, stateEscape, actionIgnore, stateSosPmApcString)
	t.add(0x5f, stateEscape, actionIgnore, stateSosPmApcString)
	t.addRange(0x20, 0x7e, stateSosPmApcString, actionIgnore, stateSosPmApcString)
	t.addExecutables(stateSosPmApcString, actionIgnore, stateSosPmApcString)
	t.add(0x9c, stateSosPmApcString, actionIgnore, stateGround)
	t.add(0x7f, stateSosPmApcString, actionIgnore, stateSosPmApcString)
	// CSI.
	t.add(0x5b, stateEscape, actionClear, stateCSIEntry)
	t.addRange(0x40, 0x7e, stateCSIEntry, actionCSIDispatch, stateGround)
	t.addRange(0x30, 0x3b, stateCSIEntry, actionParam, stateCSIParam)
	t.addRange(0x3c, 0x3f, stateCSIEntry, actionCollect, stateCSIParam)
	t.addRange(0x30, 0x3b, stateCSIParam, actionParam, stateCSIParam)
	t.addRange(0x40, 0x7e, stateCSIParam, actionCSIDispatch, stateGround)
	t.addRange(0x3c, 0x3f, stateCSIParam, actionIgnore, stateCSIIgnore)
	t.addRange(0x20, 0x3f, stateCSIIgnore, actionIgnore, stateCSIIgnore)
	t.add(0x7f, stateCSIIgnore, actionIgnore, stateCSIIgnore)
	t.addRange(0x40, 0x7e, stateCSIIgnore, actionIgnore, stateGround)
	t.addRange(0x20, 0x2f, stateCSIEntry, actionCollect, stateCSIIntermediate)
	t.addRange(0x20, 0x2f, stateCSIIntermediate, actionCollect, stateCSIIntermediate)
	t.addRange(0x30, 0x3f, stateCSIIntermediate, actionIgnore, stateCSIIgnore)
	t.addRange(0x40, 0x7e, stateCSIIntermediate, actionCSIDispatch, stateGround)
	t.addRange(0x20, 0x2f, stateCSIParam, actionCollect, stateCSIIntermediate)
	// ESC.
	t.addRange(0x20, 0x2f, stateEscape, actionCollect, stateEscapeIntermediate)
	t.addRange(0x20, 0x2f, stateEscapeIntermediate, actionCollect, stateEscapeIntermediate)
	t.addRange(0x30, 0x7e, stateEscapeIntermediate, actionESCDispatch, stateGround)
	t.addRange(0x30, 0x4f, stateEscape, actionESCDispatch, stateGround)
	t.addRange(0x51, 0x57, stateEscape, actionESCDispatch, stateGround)
	t.add(0x59, stateEscape, actionESCDispatch, stateGround)
	t.add(0x5a, stateEscape, actionESCDispatch, stateGround)
	t.add(0x5c, stateEscape, actionESCDispatch, stateGround)
	t.addRange(0x60, 0x7e, stateEscape, actionESCDispatch, stateGround)
	// DCS.
	t.add(0x50, stateEscape, actionClear, stateDCSEntry)
	t.addExecutables(stateDCSEntry, actionIgnore, stateDCSEntry)
	t.add(0x7f, stateDCSEntry, actionIgnore, stateDCSEntry)
	t.addRange(0x1c, 0x1f, stateDCSEntry, actionIgnore, stateDCSEntry)
	t.addRange(0x20, 0x2f, stateDCSEntry, actionCollect, stateDCSIntermediate)
	t.addRange(0x30, 0x3b, stateDCSEntry, actionParam, stateDCSParam)
	t.addRange(0x3c, 0x3f, stateDCSEntry, actionCollect, stateDCSParam)
	t.addExecutables(stateDCSIgnore, actionIgnore, stateDCSIgnore)
	t.addRange(0x20, 0x7f, stateDCSIgnore, actionIgnore, stateDCSIgnore)
	t.addRange(0x1c, 0x1f, stateDCSIgnore, actionIgnore, stateDCSIgnore)
	t.addExecutables(stateDCSParam, actionIgnore, stateDCSParam)
	t.add(0x7f, stateDCSParam, actionIgnore, stateDCSParam)
	t.addRange(0x1c, 0x1f, stateDCSParam, actionIgnore, stateDCSParam)
	t.addRange(0x30, 0x3b, stateDCSParam, actionParam, stateDCSParam)
	t.addRange(0x3c, 0x3f, stateDCSParam, actionIgnore, stateDCSIgnore)
	t.addRange(0x20, 0x2f, stateDCSParam, actionCollect, stateDCSIntermediate)
	t.addExecutables(stateDCSIntermediate, actionIgnore, stateDCSIntermediate)
	t.add(0x7f, stateDCSIntermediate, actionIgnore, stateDCSIntermediate)
	t.addRange(0x1c, 0x1f, stateDCSIntermediate, actionIgnore, stateDCSIntermediate)
	t.addRange(0x20, 0x2f, stateDCSIntermediate, actionCollect, stateDCSIntermediate)
	t.addRange(0x30, 0x3f, stateDCSIntermediate, actionIgnore, stateDCSIgnore)
	t.addRange(0x40, 0x7e, stateDCSIntermediate, actionDCSHook, stateDCSPassthrough)
	t.addRange(0x40, 0x7e, stateDCSParam, actionDCSHook, stateDCSPassthrough)
	t.addRange(0x40, 0x7e, stateDCSEntry, actionDCSHook, stateDCSPassthrough)
	t.addExecutables(stateDCSPassthrough, actionDCSPut, stateDCSPassthrough)
	t.addRange(0x20, 0x7e, stateDCSPassthrough, actionDCSPut, stateDCSPassthrough)
	t.add(0x7f, stateDCSPassthrough, actionIgnore, stateDCSPassthrough)
	t.add(0x1b, stateDCSPassthrough, actionDCSUnhook, stateGround)
	t.add(0x9c, stateDCSPassthrough, actionDCSUnhook, stateGround)
	t.add(0x18, stateDCSPassthrough, actionDCSUnhook, stateGround)
	t.add(0x1a, stateDCSPassthrough, actionDCSUnhook, stateGround)
	// Printable characters outside of ASCII.
	t.add(nonASCIIPrintable, stateGround, actionPrint, stateGround)
	t.add(nonASCIIPrintable, stateOSCString, actionOSCPut, stateOSCString)
	t.add(nonASCIIPrintable, stateCSIIgnore, actionIgnore, stateCSIIgnore)
	t.add(nonASCIIPrintable, stateDCSIgnore, actionIgnore, stateDCSIgnore)
	t.add(nonASCIIPrintable, stateDCSPassthrough, actionDCSPut, stateDCSPassthrough)
	return t
}
