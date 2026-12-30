package buffer

// Service holds the size of the terminal and its screens: the normal one with scrollback and the
// alternate one without.
type Service struct {
	Cols, Rows        int
	Normal, Alternate *Buffer
	// Active is one of the two screens.
	Active *Buffer

	options Options
	links   *Links
	// blankLine is copied for every scrolled line while the erase colour stays the same.
	blankLine *Line
}

// NewService returns empty screens.
func NewService(options Options, links *Links, cols, rows int) *Service {
	s := &Service{Cols: cols, Rows: rows, options: options, links: links}
	s.Reset()
	return s
}

// Reset replaces both screens by empty ones.
func (s *Service) Reset() {
	s.Normal = newBuffer(true, s.options, s.links, s.Cols, s.Rows)
	s.Alternate = newBuffer(false, s.options, s.links, s.Cols, s.Rows)
	s.Normal.fillViewportRows(Attributes{})
	s.Active = s.Normal
}

// IsAlternate reports whether the alternate screen is active.
func (s *Service) IsAlternate() bool { return s.Active == s.Alternate }

// ActivateNormal switches to the normal screen and reports whether that is a change.
func (s *Service) ActivateNormal() bool {
	if !s.IsAlternate() {
		return false
	}
	s.Normal.X, s.Normal.Y = s.Alternate.X, s.Alternate.Y
	s.Alternate.Markers.clear()
	s.Alternate.clear()
	s.Active = s.Normal
	return true
}

// ActivateAlternate switches to the alternate screen and reports whether that is a change.
func (s *Service) ActivateAlternate(fill Attributes) bool {
	if s.IsAlternate() {
		return false
	}
	s.Alternate.fillViewportRows(fill)
	s.Alternate.X, s.Alternate.Y = s.Normal.X, s.Normal.Y
	s.Active = s.Alternate
	return true
}

// Resize changes the size of both screens.
func (s *Service) Resize(cols, rows int) {
	s.Cols, s.Rows = cols, rows
	for _, b := range []*Buffer{s.Normal, s.Alternate} {
		b.resize(cols, rows)
		b.extendTabStops(cols)
	}
}

// Scroll moves the scroll region up by one line. The top line goes to the scrollback if the region
// starts at the top of the screen.
func (s *Service) Scroll(erase Attributes, isWrapped bool) {
	b := s.Active
	lines := b.Lines
	blank := s.blankLine
	if blank == nil || blank.length != s.Cols || blank.word(0, fgWord) != erase.Fg || blank.word(0, bgWord) != erase.Bg {
		blank = b.BlankLine(erase, isWrapped)
		s.blankLine = blank
	}
	blank.IsWrapped = isWrapped

	top := b.YBase + b.ScrollTop
	bottom := b.YBase + b.ScrollBottom
	if b.ScrollTop == 0 {
		willTrim := lines.isFull()
		switch {
		case bottom != lines.Len()-1:
			lines.Insert(bottom+1, blank.clone())
		case willTrim:
			lines.recycle().copyFrom(blank)
		default:
			lines.push(blank.clone())
		}
		if !willTrim {
			b.YBase++
		}
	} else {
		lines.shiftDown(top+1, bottom-top)
		lines.Set(bottom, blank.clone())
	}
	b.YDisp = b.YBase
}
