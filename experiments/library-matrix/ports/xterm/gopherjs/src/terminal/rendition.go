package terminal

import (
	"matrix/xterm/src/buffer"
	"matrix/xterm/src/parser"
)

// SGR.

const paletteKeep = ^uint32(buffer.ModeMask | buffer.PaletteMask)

func palette16(word uint32, index int) uint32 {
	return word&paletteKeep | buffer.ModeP16 | uint32(index)
}

// updateColor takes 2 for truecolor and 5 for the palette; another mode leaves the colour alone.
func updateColor(word uint32, mode, c1, c2, c3 int) uint32 {
	switch mode {
	case 2:
		return (word|buffer.ModeRGB)&^buffer.RGBMask | uint32(c1&0xff)<<16 | uint32(c2&0xff)<<8 | uint32(c3&0xff)
	case 5:
		return word&paletteKeep | buffer.ModeP256 | uint32(c1&0xff)
	}
	return word
}

func (h *Handler) underline(style buffer.UnderlineStyle) {
	if style == buffer.UnderlineNone {
		h.Attributes.Fg &^= buffer.FgUnderline
	} else {
		h.Attributes.Fg |= buffer.FgUnderline
	}
	h.Attributes.UpdateExtended(h.Attributes.Extended.WithUnderlineStyle(style))
}

// extractColor reads a colour from 38, 48 or 58 on, in semicolon or colon form, and returns how
// many further parameters it took. The colours sit at 3 to 5; position 2 is the colour space, which
// only the colon form can have.
func (h *Handler) extractColor(p *parser.Params, position int) int {
	const length = 6
	// One longer, since a sub-parameter can land just past the end.
	accu := [length + 1]int{2: -1}
	colorSpace := 0
	advance := 0
	for {
		accu[advance+colorSpace] = p.At(position + advance)
		if p.HasSubParams(position + advance) {
			for i, value := range p.SubParams(position + advance) {
				if i > 0 && i+advance+1+colorSpace >= length {
					break
				}
				if accu[1] == 5 {
					colorSpace = 1
				}
				accu[advance+i+1+colorSpace] = value
			}
			break
		}
		if accu[1] == 5 && advance+colorSpace >= 2 || accu[1] == 2 && advance+colorSpace >= 5 {
			break
		}
		if accu[1] != 0 {
			colorSpace = 1
		}
		advance++
		if advance+position >= p.Len() || advance+colorSpace >= length {
			break
		}
	}

	a := &h.Attributes
	c1, c2, c3 := max(accu[3], 0), max(accu[4], 0), max(accu[5], 0)
	switch accu[0] {
	case 38:
		a.Fg = updateColor(a.Fg, accu[1], c1, c2, c3)
	case 48:
		a.Bg = updateColor(a.Bg, accu[1], c1, c2, c3)
	case 58:
		a.Extended = a.Extended.WithUnderlineColor(updateColor(a.Extended.UnderlineColor(), accu[1], c1, c2, c3))
	}
	return advance
}

func (h *Handler) charAttributes(p *parser.Params) {
	a := &h.Attributes
	for i := 0; i < p.Len(); i++ {
		switch value := p.At(i); {
		case value >= 30 && value <= 37:
			a.Fg = palette16(a.Fg, value-30)
		case value >= 40 && value <= 47:
			a.Bg = palette16(a.Bg, value-40)
		case value >= 90 && value <= 97:
			a.Fg = palette16(a.Fg, value-90|8)
		case value >= 100 && value <= 107:
			a.Bg = palette16(a.Bg, value-100|8)
		case value == 38 || value == 48 || value == 58:
			i += h.extractColor(p, i)
		case value == 4:
			style := buffer.UnderlineSingle
			if p.HasSubParams(i) {
				if value := p.SubParams(i)[0]; value >= 0 && value <= int(buffer.UnderlineDashed) {
					style = buffer.UnderlineStyle(value)
				}
			}
			h.underline(style)
		default:
			h.setAttribute(value)
		}
	}
}

// setAttribute applies the attributes without arguments.
func (h *Handler) setAttribute(value int) {
	a := &h.Attributes
	switch value {
	case 0:
		a.Fg, a.Bg = 0, 0
		a.UpdateExtended(a.Extended.WithUnderlineStyle(buffer.UnderlineNone).WithUnderlineColor(0))
	case 1:
		a.Fg |= buffer.FgBold
	case 2:
		a.Bg |= buffer.BgDim
	case 3:
		a.Bg |= buffer.BgItalic
	case 5:
		a.Fg |= buffer.FgBlink
	case 7:
		a.Fg |= buffer.FgInverse
	case 8:
		a.Fg |= buffer.FgInvisible
	case 9:
		a.Fg |= buffer.FgStrikethrough
	case 21:
		h.underline(buffer.UnderlineDouble)
	case 22:
		a.Fg &^= buffer.FgBold
		a.Bg &^= buffer.BgDim
	case 23:
		a.Bg &^= buffer.BgItalic
	case 24:
		h.underline(buffer.UnderlineNone)
	case 25:
		a.Fg &^= buffer.FgBlink
	case 27:
		a.Fg &^= buffer.FgInverse
	case 28:
		a.Fg &^= buffer.FgInvisible
	case 29:
		a.Fg &^= buffer.FgStrikethrough
	case 39:
		a.Fg &^= buffer.ColorMask
	case 49:
		a.Bg &^= buffer.ColorMask
	case 53:
		a.Bg |= buffer.BgOverline
	case 55:
		a.Bg &^= buffer.BgOverline
	case 59:
		a.UpdateExtended(a.Extended.WithUnderlineColor(buffer.ColorMask))
	}
}
