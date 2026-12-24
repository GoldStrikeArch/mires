// The parts of lib0/encoding and lib0/decoding that update format V1 uses, and the format's own
// fields (UpdateEncoderV1, UpdateDecoderV1) on the same objects.

package main

import (
	"encoding/binary"
	"math"
)

type Encoder struct {
	cpos int
	cbuf []byte
	bufs [][]byte
}

func newEncoder() *Encoder { return &Encoder{cbuf: make([]byte, 100)} }

func (e *Encoder) toBytes() []byte {
	length := e.cpos
	for _, buf := range e.bufs {
		length += len(buf)
	}
	bytes := make([]byte, length)
	position := 0
	for _, buf := range e.bufs {
		position += copy(bytes[position:], buf)
	}
	copy(bytes[position:], e.cbuf[:e.cpos])
	return bytes
}

// reserve makes room for length contiguous bytes and returns them (verifyLen, writeOnDataView).
func (e *Encoder) reserve(length int) []byte {
	if len(e.cbuf)-e.cpos < length {
		e.bufs = append(e.bufs, e.cbuf[:e.cpos])
		e.cbuf = make([]byte, max(len(e.cbuf), length)*2)
		e.cpos = 0
	}
	start := e.cpos
	e.cpos += length
	return e.cbuf[start:e.cpos]
}

func (e *Encoder) write(b byte) {
	if e.cpos == len(e.cbuf) {
		e.bufs = append(e.bufs, e.cbuf)
		e.cbuf = make([]byte, len(e.cbuf)*2)
		e.cpos = 0
	}
	e.cbuf[e.cpos] = b
	e.cpos++
}

func (e *Encoder) writeVarUint(number int) {
	for number > 0x7f {
		e.write(byte(0x80 | 0x7f&number))
		number >>= 7
	}
	e.write(byte(0x7f & number))
}

// writeVarInt writes an integer of at most 31 bits, or negative zero, whose sign is kept.
func (e *Encoder) writeVarInt(value float64) {
	number := int(math.Abs(value))
	first := 0x3f & number
	if number > 0x3f {
		first |= 0x80
	}
	if math.Signbit(value) {
		first |= 0x40
	}
	e.write(byte(first))
	number >>= 6
	for number > 0 {
		next := 0x7f & number
		if number > 0x7f {
			next |= 0x80
		}
		e.write(byte(next))
		number >>= 7
	}
}

// writeVarString copies the bytes of a Go string, which is UTF-8 already.
func (e *Encoder) writeVarString(s string) {
	e.writeVarUint(len(s))
	if len(s) < 10000 {
		for i := 0; i < len(s); i++ {
			e.write(s[i])
		}
		return
	}
	left := copy(e.cbuf[e.cpos:], s)
	e.cpos += left
	if left < len(s) {
		e.bufs = append(e.bufs, e.cbuf)
		e.cbuf = make([]byte, max(len(e.cbuf)*2, len(s)-left))
		e.cpos = copy(e.cbuf, s[left:])
	}
}

func (e *Encoder) writeAny(data *Value) {
	switch data.kind {
	case kindString:
		e.write(119)
		e.writeVarString(data.str)
	case kindNumber:
		number := data.number
		if math.Abs(number) <= 0x7fffffff && math.Floor(number) == number {
			e.write(125)
			e.writeVarInt(number)
		} else if float64(float32(number)) == number {
			e.write(124)
			binary.BigEndian.PutUint32(e.reserve(4), math.Float32bits(float32(number)))
		} else {
			e.write(123)
			binary.BigEndian.PutUint64(e.reserve(8), math.Float64bits(number))
		}
	case kindNull:
		e.write(126)
	case kindArray:
		e.write(117)
		e.writeVarUint(len(data.items))
		for _, item := range data.items {
			e.writeAny(item)
		}
	case kindObject:
		e.write(118)
		e.writeVarUint(len(data.keys))
		for i, key := range data.keys {
			e.writeVarString(key)
			e.writeAny(data.items[i])
		}
	case kindBool:
		if data.boolean {
			e.write(120)
		} else {
			e.write(121)
		}
	case kindUndefined:
		e.write(127)
	default:
		panic("a shared type is not plain data")
	}
}

func (e *Encoder) writeID(id *ID) {
	e.writeVarUint(id.client)
	e.writeVarUint(id.clock)
}

func (e *Encoder) writeParentInfo(isRootKey bool) {
	if isRootKey {
		e.writeVarUint(1)
	} else {
		e.writeVarUint(0)
	}
}

// Decoder reads an update; reading past the end panics.
type Decoder struct {
	bytes    []byte
	position int
}

func (d *Decoder) readUint8() int {
	b := d.bytes[d.position]
	d.position++
	return int(b)
}

// readVarUint reads a number, which is below 2^31 everywhere in the format here.
func (d *Decoder) readVarUint() int {
	r := d.readUint8()
	number := r & 0x7f
	for shift := uint(7); r >= 0x80; shift += 7 {
		r = d.readUint8()
		number |= (r & 0x7f) << shift
	}
	return number
}

func (d *Decoder) readVarInt() float64 {
	r := d.readUint8()
	number := r & 0x3f
	sign := 1.0
	if r&0x40 > 0 {
		sign = -1
	}
	for shift := uint(6); r >= 0x80; shift += 7 {
		r = d.readUint8()
		number |= (r & 0x7f) << shift
	}
	return sign * float64(number)
}

func (d *Decoder) read(length int) []byte {
	start := d.position
	d.position += length
	return d.bytes[start:d.position]
}

func (d *Decoder) readVarString() string { return string(d.read(d.readVarUint())) }

func (d *Decoder) readAny() *Value {
	switch d.readUint8() {
	case 127:
		return undefinedValue
	case 126:
		return &Value{kind: kindNull}
	case 125:
		return numberValue(d.readVarInt())
	case 124:
		return numberValue(float64(math.Float32frombits(binary.BigEndian.Uint32(d.read(4)))))
	case 123:
		return numberValue(math.Float64frombits(binary.BigEndian.Uint64(d.read(8))))
	case 121:
		return boolValue(false)
	case 120:
		return boolValue(true)
	case 119:
		return stringValue(d.readVarString())
	case 118:
		length := d.readVarUint()
		value := &Value{kind: kindObject}
		for i := 0; i < length; i++ {
			value.keys = append(value.keys, d.readVarString())
			value.items = append(value.items, d.readAny())
		}
		return value
	case 117:
		length := d.readVarUint()
		value := &Value{kind: kindArray}
		for i := 0; i < length; i++ {
			value.items = append(value.items, d.readAny())
		}
		return value
	}
	panic("Unexpected type of value")
}

func (d *Decoder) readID() *ID {
	client := d.readVarUint()
	return &ID{client, d.readVarUint()}
}

func (d *Decoder) readParentInfo() bool { return d.readVarUint() == 1 }
