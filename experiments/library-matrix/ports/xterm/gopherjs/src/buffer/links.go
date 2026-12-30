package buffer

import (
	"slices"
)

// Marker is a row that is tracked while the list around it changes.
type Marker struct {
	Line int
	link *Link
}

type linkKey struct{ id, uri string }

// Link is an OSC 8 link and the rows it is on.
type Link struct {
	ID    int
	URI   string
	Lines []*Marker
	// key is nil for links that do not name an id.
	key *linkKey
}

// Markers are the markers of one buffer.
type Markers struct {
	markers []*Marker
	links   *Links
}

// Len returns the number of markers.
func (m *Markers) Len() int { return len(m.markers) }

func (m *Markers) add(line int, link *Link) *Marker {
	marker := &Marker{line, link}
	m.markers = append(m.markers, marker)
	return marker
}

// ClearLine disposes the markers of one row.
func (m *Markers) ClearLine(line int) {
	m.disposeIf(func(marker *Marker) bool { return marker.Line == line })
}

func (m *Markers) clear() {
	m.disposeIf(func(*Marker) bool { return true })
}

func (m *Markers) onTrim(amount int) {
	m.disposeIf(func(marker *Marker) bool {
		marker.Line -= amount
		return marker.Line < 0
	})
}

func (m *Markers) onInsert(index, amount int) {
	for _, marker := range m.markers {
		if marker.Line >= index {
			marker.Line += amount
		}
	}
}

func (m *Markers) onDelete(index, amount int) {
	m.disposeIf(func(marker *Marker) bool {
		if marker.Line >= index && marker.Line < index+amount {
			return true
		}
		if marker.Line > index {
			marker.Line -= amount
		}
		return false
	})
}

func (m *Markers) disposeIf(test func(*Marker) bool) {
	if len(m.markers) == 0 {
		return
	}
	m.markers = slices.DeleteFunc(m.markers, func(marker *Marker) bool {
		if !test(marker) {
			return false
		}
		marker.Line = -1
		m.links.removeMarker(marker)
		return true
	})
}

// Links knows every link that is still on a row.
type Links struct {
	byKey  map[linkKey]*Link
	byID   map[int]*Link
	lastID int
}

// NewLinks returns an empty registry.
func NewLinks() *Links {
	return &Links{byKey: map[linkKey]*Link{}, byID: map[int]*Link{}}
}

// Len returns the number of links.
func (s *Links) Len() int { return len(s.byID) }

// All returns the links in the order of their registration.
func (s *Links) All() []*Link {
	links := make([]*Link, 0, len(s.byID))
	for _, link := range s.byID {
		links = append(links, link)
	}
	slices.SortFunc(links, func(a, b *Link) int { return a.ID - b.ID })
	return links
}

// Register adds a link on a row and returns its id. A link with a known id and URI is reused; an
// empty id is none.
func (s *Links) Register(markers *Markers, id, uri string, row int) int {
	key := linkKey{id, uri}
	if id != "" {
		if link, ok := s.byKey[key]; ok {
			s.AddLine(markers, link.ID, row)
			return link.ID
		}
	}
	s.lastID++
	link := &Link{ID: s.lastID, URI: uri}
	link.Lines = append(link.Lines, markers.add(row, link))
	if id != "" {
		link.key = &key
		s.byKey[key] = link
	}
	s.byID[link.ID] = link
	return link.ID
}

// AddLine marks a row as part of a link unless it already is.
func (s *Links) AddLine(markers *Markers, id, row int) {
	link, ok := s.byID[id]
	if !ok {
		return
	}
	for _, marker := range link.Lines {
		if marker.Line == row {
			return
		}
	}
	link.Lines = append(link.Lines, markers.add(row, link))
}

func (s *Links) removeMarker(marker *Marker) {
	link := marker.link
	if index := slices.Index(link.Lines, marker); index >= 0 {
		link.Lines = slices.Delete(link.Lines, index, index+1)
	}
	if len(link.Lines) > 0 {
		return
	}
	if link.key != nil {
		delete(s.byKey, *link.key)
	}
	delete(s.byID, link.ID)
}
