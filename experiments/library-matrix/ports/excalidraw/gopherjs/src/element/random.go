package element

const randomRange = 1 << 31

// seededRandom is the random generator of roughjs, which the package also takes its nonces from. A seed
// is never 0, where roughjs would fall back to Math.random.
type seededRandom struct{ seed int32 }

func (r *seededRandom) next() float64 {
	r.seed *= 48271
	return float64(r.seed&0x7fffffff) / randomRange
}

var nonces = seededRandom{1}

func ReseedNonces(seed int) { nonces.seed = int32(seed) }

// NextNonce is randomInteger of @excalidraw/common: a new seed or version nonce.
func NextNonce() int { return int(nonces.next() * randomRange) }
