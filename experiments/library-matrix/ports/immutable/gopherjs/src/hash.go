package main

// hashKey is what the map needs of a key: `hash`, `hashCollisionKey` and `is` (Go's ==) of
// Immutable.js 5.2.1. GopherJS compiles generic code once per key type, with direct calls.
type hashKey interface {
	comparable
	hash() int32
	// hashCollision is the secondary hash that indexes a large collision node.
	hashCollision() int32
}

// smi copies the sign bit into bit 30, so every hash is a 31-bit small integer.
func smi(i32 int32) int32 {
	return int32(uint32(i32)>>1)&0x40000000 | i32&^0x40000000
}

func polynomial(base int32, text string) int32 {
	hashed := int32(0)
	for i := 0; i < len(text); i++ {
		hashed = base*hashed + int32(text[i])
	}
	return hashed
}

type textKey string

// hash is `hashString`, the JVM's string hash.
func (k textKey) hash() int32 { return smi(polynomial(31, string(k))) }

// Immutable draws an odd base at random per process. This is the fallback of its formula.
func (k textKey) hashCollision() int32 { return polynomial(0x9e37, string(k)) }

type numberKey int32

// hash is `hashNumber` of an int32.
func (k numberKey) hash() int32          { return smi(int32(k)) }
func (k numberKey) hashCollision() int32 { return smi(int32(k)) }
