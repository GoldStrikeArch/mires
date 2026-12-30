package model

// DiffStart returns the first position where two fragments differ, or -1.
func (f *Fragment) DiffStart(other *Fragment, pos int) int {
	for i := 0; ; i++ {
		if i == len(f.Children) || i == len(other.Children) {
			if len(f.Children) == len(other.Children) {
				return -1
			}
			return pos
		}
		a, b := f.Children[i], other.Children[i]
		if a == b {
			pos += a.Size()
			continue
		}
		if !a.SameMarkup(b) {
			return pos
		}
		if a.IsText() && !a.Text.Equal(b.Text) {
			return pos + commonStart(a.Text, b.Text)
		}
		if a.Content.Size > 0 || b.Content.Size > 0 {
			if inner := a.Content.DiffStart(b.Content, pos+1); inner >= 0 {
				return inner
			}
		}
		pos += a.Size()
	}
}

// DiffEnd returns the last position where two fragments differ, in each of them, or -1.
func (f *Fragment) DiffEnd(other *Fragment, posA, posB int) (int, int) {
	for i, j := len(f.Children), len(other.Children); ; {
		if i == 0 || j == 0 {
			if i == j {
				return -1, -1
			}
			return posA, posB
		}
		i--
		j--
		a, b := f.Children[i], other.Children[j]
		size := a.Size()
		if a == b {
			posA -= size
			posB -= size
			continue
		}
		if !a.SameMarkup(b) {
			return posA, posB
		}
		if a.IsText() && !a.Text.Equal(b.Text) {
			same := commonEnd(a.Text, b.Text)
			return posA - same, posB - same
		}
		if a.Content.Size > 0 || b.Content.Size > 0 {
			if innerA, innerB := a.Content.DiffEnd(b.Content, posA-1, posB-1); innerA >= 0 {
				return innerA, innerB
			}
		}
		posA -= size
		posB -= size
	}
}
