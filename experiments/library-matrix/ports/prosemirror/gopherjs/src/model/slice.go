package model

import "strconv"

// Slice is a piece cut out of a document. The nodes on its edges are open to the given depths.
type Slice struct {
	Content            *Fragment
	OpenStart, OpenEnd int
}

var EmptySlice = &Slice{Content: EmptyFragment}

// ClosedSlice returns a slice without open nodes.
func ClosedSlice(content *Fragment) *Slice { return &Slice{Content: content} }

// MaxOpenSlice returns a slice of a fragment that is as open as possible on both sides.
func MaxOpenSlice(content *Fragment) *Slice {
	slice := &Slice{Content: content}
	for n := content.FirstChild(); n != nil && !n.IsLeaf(); n = n.Content.FirstChild() {
		slice.OpenStart++
	}
	for n := content.LastChild(); n != nil && !n.IsLeaf(); n = n.Content.LastChild() {
		slice.OpenEnd++
	}
	return slice
}

// Size counts the positions that the slice adds to a document.
func (s *Slice) Size() int { return s.Content.Size - s.OpenStart - s.OpenEnd }

func (s *Slice) Equal(other *Slice) bool {
	return s.Content.Equal(other.Content) && s.OpenStart == other.OpenStart && s.OpenEnd == other.OpenEnd
}

// Describe describes the slice for people.
func (s *Slice) Describe() Text {
	return s.Content.Text().concat(NewText("(" + strconv.Itoa(s.OpenStart) + "," + strconv.Itoa(s.OpenEnd) + ")"))
}

// InsertAt returns nil when the fragment does not fit there.
func (s *Slice) InsertAt(pos int, fragment *Fragment) (*Slice, error) {
	content, err := insertInto(s.Content, pos+s.OpenStart, fragment, s.OpenStart+1, s.OpenEnd+1, nil)
	if content == nil || err != nil {
		return nil, err
	}
	return &Slice{content, s.OpenStart, s.OpenEnd}, nil
}

func insertInto(content *Fragment, distance int, insert *Fragment, openStart, openEnd int, parent *Node) (*Fragment, error) {
	index, offset, err := content.findIndex(distance)
	if err != nil {
		return nil, err
	}
	child := content.MaybeChild(index)
	if offset == distance || child.IsText() {
		if parent != nil && openStart <= 0 && openEnd <= 0 && !parent.CanReplace(index, index, insert) {
			return nil, nil
		}
		return content.Cut(0, distance).Append(insert).Append(content.Cut(distance, content.Size)), nil
	}
	innerStart, innerEnd := 0, 0
	if index == 0 {
		innerStart = openStart - 1
	}
	if index == len(content.Children)-1 {
		innerEnd = openEnd - 1
	}
	inner, err := insertInto(child.Content, distance-offset-1, insert, innerStart, innerEnd, child)
	if inner == nil || err != nil {
		return nil, err
	}
	return content.ReplaceChild(index, child.Copy(inner)), nil
}

// RemoveBetween removes a flat range.
func (s *Slice) RemoveBetween(from, to int) (*Slice, error) {
	content, err := removeRange(s.Content, from+s.OpenStart, to+s.OpenStart)
	if err != nil {
		return nil, err
	}
	return &Slice{content, s.OpenStart, s.OpenEnd}, nil
}

func removeRange(content *Fragment, from, to int) (*Fragment, error) {
	index, offset, err := content.findIndex(from)
	if err != nil {
		return nil, err
	}
	indexTo, offsetTo, err := content.findIndex(to)
	if err != nil {
		return nil, err
	}
	child := content.MaybeChild(index)
	if offset == from || child.IsText() {
		if offsetTo != to && !content.Child(indexTo).IsText() {
			return nil, NewRangeError("Removing non-flat range")
		}
		return content.Cut(0, from).Append(content.Cut(to, content.Size)), nil
	}
	if index != indexTo {
		return nil, NewRangeError("Removing non-flat range")
	}
	inner, err := removeRange(child.Content, from-offset-1, to-offset-1)
	if err != nil {
		return nil, err
	}
	return content.ReplaceChild(index, child.Copy(inner)), nil
}
