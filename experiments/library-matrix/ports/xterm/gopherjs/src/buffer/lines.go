package buffer

// Lines is a circular list with a maximum length: it drops lines at the start when it overflows.
// Every change that moves lines to other indexes moves the markers along.
type Lines struct {
	slots   []*Line
	start   int
	length  int
	markers *Markers
}

func newLines(maxLen int, markers *Markers) *Lines {
	return &Lines{slots: make([]*Line, maxLen), markers: markers}
}

// Len returns the number of lines.
func (l *Lines) Len() int { return l.length }

func (l *Lines) maxLen() int { return len(l.slots) }

func (l *Lines) isFull() bool { return l.length == len(l.slots) }

func (l *Lines) setMaxLen(maxLen int) {
	if maxLen == len(l.slots) {
		return
	}
	slots := make([]*Line, maxLen)
	for i := 0; i < min(maxLen, l.length); i++ {
		slots[i] = l.At(i)
	}
	l.slots = slots
	l.start = 0
}

func (l *Lines) slot(index int) int { return (l.start + index) % len(l.slots) }

// At returns a line. Past the end, a slot may be nil or still hold a line that was popped or moved
// away.
func (l *Lines) At(index int) *Line { return l.slots[l.slot(index)] }

// Set replaces a line.
func (l *Lines) Set(index int, line *Line) { l.slots[l.slot(index)] = line }

// setUnchecked sets a slot by an index that may lie before the first line. As in the original,
// which has no bounds check, such a line lands on the end of the ring once the ring has turned.
func (l *Lines) setUnchecked(index int, line *Line) {
	if slot := l.slot(index); slot >= 0 {
		l.slots[slot] = line
	}
}

func (l *Lines) push(line *Line) {
	l.Set(l.length, line)
	if l.isFull() {
		l.start = (l.start + 1) % len(l.slots)
		l.markers.onTrim(1)
	} else {
		l.length++
	}
}

// recycle drops the first line of a full list and returns it, now the last, for reuse.
func (l *Lines) recycle() *Line {
	l.start = (l.start + 1) % len(l.slots)
	l.markers.onTrim(1)
	return l.At(l.length - 1)
}

func (l *Lines) pop() { l.length-- }

// Remove takes one line out.
func (l *Lines) Remove(index int) {
	for i := index; i < l.length-1; i++ {
		l.Set(i, l.At(i+1))
	}
	l.length--
	l.markers.onDelete(index, 1)
}

// Insert puts one line in.
func (l *Lines) Insert(index int, line *Line) {
	for i := l.length - 1; i >= index; i-- {
		l.Set(i+1, l.At(i))
	}
	l.Set(index, line)
	l.markers.onInsert(index, 1)
	if l.isFull() {
		l.start++
		l.markers.onTrim(1)
	} else {
		l.length++
	}
}

// TrimStart drops lines at the start.
func (l *Lines) TrimStart(count int) {
	count = min(count, l.length)
	l.start += count
	l.length -= count
	l.markers.onTrim(count)
}

// shiftDown moves count lines by one index, over the line before them.
func (l *Lines) shiftDown(first, count int) {
	for i := first; i < first+count; i++ {
		l.Set(i-1, l.At(i))
	}
}

// ShiftUp moves count lines by one index, over the line after them.
func (l *Lines) ShiftUp(first, count int) {
	for i := first + count - 1; i >= first; i-- {
		l.Set(i+1, l.At(i))
	}
}
