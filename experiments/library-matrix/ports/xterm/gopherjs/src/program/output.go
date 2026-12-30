package program

// output holds the bytes generated so far, as a pty would. It writes by index, because every append
// allocates a slice header in GopherJS.
type output struct {
	buffer []byte
	length int
}

func newOutput() output { return output{buffer: make([]byte, 65536)} }

func (o *output) reserve(count int) {
	if o.length+count <= len(o.buffer) {
		return
	}
	grown := make([]byte, len(o.buffer)*2)
	copy(grown, o.buffer)
	o.buffer = grown
}

func (o *output) byte(value byte) {
	o.reserve(1)
	o.buffer[o.length] = value
	o.length++
}

func (o *output) word(word []byte) {
	o.reserve(len(word))
	for i, value := range word {
		o.buffer[o.length+i] = value
	}
	o.length += len(word)
}

func (o *output) ascii(text string) {
	o.reserve(len(text))
	for i := 0; i < len(text); i++ {
		o.buffer[o.length+i] = text[i]
	}
	o.length += len(text)
}

func (o *output) number(value int) {
	if value >= 10 {
		o.number(value / 10)
	}
	o.byte('0' + byte(value%10))
}

// csi writes CSI with a number and whatever follows it.
func (o *output) csi(value int, end string) {
	o.ascii("\x1b[")
	o.number(value)
	o.ascii(end)
}

// csi2 writes CSI with two numbers.
func (o *output) csi2(first, second int, end string) {
	o.ascii("\x1b[")
	o.number(first)
	o.byte(';')
	o.number(second)
	o.ascii(end)
}

func (o *output) drop(count int) {
	o.length = copy(o.buffer, o.buffer[count:o.length])
}
