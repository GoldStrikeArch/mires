// The xterm.js 6.0.0 terminal core in Go, compiled to JavaScript by GopherJS. This package is the
// boundary: it reads the input object and builds the result.
package main

import (
	"github.com/gopherjs/gopherjs/js"

	"matrix/xterm/src/buffer"
	"matrix/xterm/src/program"
)

func main() {
	js.Module.Get("exports").Set("run", run)
}

func codeUnits(text *js.Object) []uint16 {
	units := make([]uint16, text.Length())
	for i := range units {
		units[i] = uint16(text.Call("charCodeAt", i).Int())
	}
	return units
}

func list[T any](array *js.Object, read func(item *js.Object) T) []T {
	items := make([]T, array.Length())
	for i := range items {
		items[i] = read(array.Index(i))
	}
	return items
}

func readConfig(input *js.Object) *program.Config {
	return &program.Config{
		Options: buffer.Options{
			Scrollback:       input.Get("scrollback").Int(),
			ReflowCursorLine: input.Get("reflowCursorLine").Bool(),
		},
		Size:    program.Size{Cols: input.Get("cols").Int(), Rows: input.Get("rows").Int()},
		Writes:  list(input.Get("writes"), codeUnits),
		IsUTF16: input.Get("encoding").String() == "utf16",
		Split:   input.Get("split").Int(),
		Repeat:  input.Get("repeat").Int(),
		Sizes: list(input.Get("sizes"), func(size *js.Object) program.Size {
			return program.Size{Cols: size.Index(0).Int(), Rows: size.Index(1).Int()}
		}),
		// A closure, because GopherJS miscompiles the method expression (*js.Object).String.
		Schedule:    list(input.Get("schedule"), func(name *js.Object) string { return name.String() }),
		Salt:        uint32(input.Get("salt").Int()),
		Bytes:       input.Get("bytes").Int(),
		Chunk:       input.Get("chunk").Int(),
		ResizeEvery: input.Get("resizeEvery").Int(),
		Detail:      input.Get("detail").Bool(),
	}
}

type field struct {
	name  string
	value any
}

// object keeps the order of the fields, unlike a Go map.
func object(fields ...field) *js.Object {
	o := js.Global.Get("Object").New()
	for _, f := range fields {
		o.Set(f.name, f.value)
	}
	return o
}

func run(input *js.Object) *js.Object {
	config := readConfig(input)
	session := program.Run(config)
	t := session.Terminal
	screens := t.Screens
	active := screens.Active
	screen := "normal"
	if screens.IsAlternate() {
		screen = "alt"
	}
	result := object(
		field{"writes", session.Writes},
		field{"bytes", session.Bytes},
		field{"resizes", session.Resizes},
		field{"cols", screens.Cols},
		field{"rows", screens.Rows},
		field{"screen", screen},
		field{"cursor", js.S{active.X, active.Y}},
		field{"base", active.YBase},
		field{"lines", js.S{screens.Normal.Lines.Len(), screens.Alternate.Lines.Len()}},
		field{"title", t.WindowTitle},
		field{"links", t.Links.Len()},
		field{"replies", session.ReplyCount},
		field{"hash", session.Hash},
	)
	if !config.Detail {
		return result
	}
	answers := js.S{}
	for _, reply := range session.Replies {
		answers = append(answers, reply)
	}
	text := js.S{}
	for y := 0; y < active.Lines.Len(); y++ {
		text = append(text, active.Lines.At(y).TrimmedText())
	}
	result.Set("icon", t.IconName)
	result.Set("answers", answers)
	result.Set("modes", object(
		field{"insert", t.Modes.Insert},
		field{"convertEol", t.ConvertEOL},
		field{"applicationCursor", t.Modes.ApplicationCursorKeys},
		field{"applicationKeypad", t.Modes.ApplicationKeypad},
		field{"bracketedPaste", t.Modes.BracketedPaste},
		field{"origin", t.Modes.Origin},
		field{"reverseWraparound", t.Modes.ReverseWraparound},
		field{"sendFocus", t.Modes.SendFocus},
		field{"synchronizedOutput", t.Modes.SynchronizedOutput},
		field{"wraparound", t.Modes.Wraparound},
		field{"cursorHidden", t.CursorHidden},
		field{"cursorBlink", t.CursorBlink},
		field{"cursorShape", t.Modes.CursorShape.String()},
		field{"cursorShapeBlink", t.Modes.CursorShapeBlink},
		field{"mouse", t.MouseProtocol.String()},
		field{"mouseEncoding", t.MouseEncoding.String()},
	))
	result.Set("text", text)
	return result
}
