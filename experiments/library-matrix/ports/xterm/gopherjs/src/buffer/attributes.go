// Package buffer holds the screen: cells packed into lines, lines in a ring with scrollback, and
// what happens to them on scrolling and resizing.
package buffer

// Bits of a cell's content word.
const (
	codepointMask = 0x1fffff
	isCombined    = 0x200000
	contentMask   = 0x3fffff
	widthMask     = 0xc00000
	widthShift    = 22
)

// Bits of a colour, the same in the foreground, background and underline words.
const (
	PaletteMask = 0xff
	RGBMask     = 0xffffff
	ModeMask    = 0x3000000
	ModeP16     = 0x1000000
	ModeP256    = 0x2000000
	ModeRGB     = 0x3000000
	ColorMask   = ModeMask | RGBMask
)

// Flags of the foreground word.
const (
	FgInverse       = 0x4000000
	FgBold          = 0x8000000
	FgUnderline     = 0x10000000
	FgBlink         = 0x20000000
	FgInvisible     = 0x40000000
	FgStrikethrough = 0x80000000
)

// Flags of the background word.
const (
	BgItalic      = 0x4000000
	BgDim         = 0x8000000
	bgHasExtended = 0x10000000
	BgProtected   = 0x20000000
	BgOverline    = 0x40000000
)

// UnderlineStyle is the shape of an underline.
type UnderlineStyle uint32

const (
	UnderlineNone UnderlineStyle = iota
	UnderlineSingle
	UnderlineDouble
	UnderlineCurly
	UnderlineDotted
	UnderlineDashed
)

const (
	underlineMask  = 0x1c000000
	underlineShift = 26
)

// ExtendedAttrs is the underline style, underline colour and link of a cell.
type ExtendedAttrs struct {
	bits  uint32
	URLID int
}

// Packed returns the word a renderer sees; a linked cell reports a dashed underline.
func (e ExtendedAttrs) Packed() uint32 {
	if e.URLID == 0 {
		return e.bits
	}
	return e.bits&^underlineMask | uint32(UnderlineDashed)<<underlineShift
}

// UnderlineColor returns the colour bits.
func (e ExtendedAttrs) UnderlineColor() uint32 { return e.bits & ColorMask }

func (e ExtendedAttrs) isEmpty() bool { return e.bits&underlineMask == 0 && e.URLID == 0 }

// WithUnderlineStyle returns a copy with another style.
func (e ExtendedAttrs) WithUnderlineStyle(style UnderlineStyle) ExtendedAttrs {
	return ExtendedAttrs{e.bits&^underlineMask | uint32(style)<<underlineShift, e.URLID}
}

// WithUnderlineColor returns a copy with another colour.
func (e ExtendedAttrs) WithUnderlineColor(color uint32) ExtendedAttrs {
	return ExtendedAttrs{e.bits&^ColorMask | color&ColorMask, e.URLID}
}

// WithURLID returns a copy with another link; 0 is none.
func (e ExtendedAttrs) WithURLID(id int) ExtendedAttrs {
	return ExtendedAttrs{e.bits, id}
}

// Attributes are the colours and flags of a cell. Extended only counts if the background says so.
type Attributes struct {
	Fg, Bg   uint32
	Extended ExtendedAttrs
}

// IsProtected reports whether selective erases leave the cell alone.
func (a *Attributes) IsProtected() bool { return a.Bg&BgProtected != 0 }

// HasExtended reports whether Extended counts.
func (a *Attributes) HasExtended() bool { return a.Bg&bgHasExtended != 0 }

// UpdateExtended replaces the extended attributes and keeps the flag that announces them in step.
func (a *Attributes) UpdateExtended(extended ExtendedAttrs) {
	a.Extended = extended
	if extended.isEmpty() {
		a.Bg &^= bgHasExtended
	} else {
		a.Bg |= bgHasExtended
	}
}

// Cell is a cell outside of a line.
type Cell struct {
	Attributes
	Content uint32
	// Combined is the text of a cell for which IsCombined holds.
	Combined string
}

// NewCell returns a cell of width 1; codepoint 0 makes an empty one.
func NewCell(codepoint rune, attributes Attributes) *Cell {
	return &Cell{Attributes: attributes, Content: uint32(codepoint) | 1<<widthShift}
}

// IsCombined reports whether the cell holds more than one code point.
func (c *Cell) IsCombined() bool { return c.Content&isCombined != 0 }
