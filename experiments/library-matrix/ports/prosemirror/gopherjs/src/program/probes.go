package program

import (
	"strconv"

	"matrix/prosemirror/src/model"
	"matrix/prosemirror/src/transform"
)

// describer is a value with a text for people.
type describer interface{ Describe() model.Text }

// messageOf returns the message of an error that the library reports. Any other error is a bug.
func messageOf(err error) model.Text {
	if e, ok := err.(*model.Error); ok {
		return e.Message
	}
	panic(err)
}

func outcome(value describer, err error) model.Text {
	if err != nil {
		return messageOf(err)
	}
	return value.Describe()
}

func number(value int, err error) model.Text {
	if err != nil {
		return messageOf(err)
	}
	return model.NewText(strconv.Itoa(value))
}

func position(pos *model.ResolvedPos, err error) model.Text {
	if err != nil {
		return messageOf(err)
	}
	return model.NewText(pos.String())
}

func object(kind, name string, fields ...model.Field) *model.Object {
	return model.NewObject(append([]model.Field{field(kind, model.Str(name))}, fields...)...)
}

func field(name string, value model.Value) model.Field { return model.Field{Name: name, Value: value} }

// transformed runs one operation on a new transform.
func transformed(doc *model.Node, run func(*transform.Transform) error) model.Text {
	tr := transform.NewTransform(doc)
	err := run(tr)
	return outcome(tr.Doc, err)
}

// probe tries invalid calls, slices and JSON, and returns the values or messages they end with.
func (c *content) probe(doc *model.Node) []model.Text {
	schema, size := c.schema, doc.Content.Size
	image := c.nodeType("image")
	p := c.node("paragraph", nil, c.text(model.NewText("a\"b\n😀"), nil))
	deep := &model.Slice{Content: model.NewFragment(c.node("blockquote", nil, p)), OpenStart: 2, OpenEnd: 2}
	marked := c.text(model.NewText("x"), []*model.Mark{c.mark("em")})
	unmarked := c.text(model.NewText("y"), nil)
	start := known(doc.Resolve(0))

	node := func(name string, attrs *model.Object, children ...*model.Node) model.Text {
		return outcome(schema.Node(name, attrs, model.NewFragment(children...)))
	}
	create := func(t *model.NodeType, attrs *model.Object) model.Text {
		return outcome(t.Create(attrs, model.EmptyFragment, nil))
	}
	replace := func(slice *model.Slice) model.Text { return outcome(doc.Replace(0, 0, slice)) }
	nodeJSON := func(json model.Value) model.Text { return outcome(schema.NodeFromJSON(json)) }
	stepJSON := func(json *model.Object) model.Text {
		_, err := transform.StepFromJSON(schema, json)
		return messageOf(err)
	}
	_, commentErr := schema.Mark("comment", model.NewObject())
	parsed := known(schema.SliceFromJSON(deep.JSON()))
	one, two := model.Number(1), model.Number(2)
	x := field("text", model.Str("x"))

	return []model.Text{
		node("nope", nil),
		outcome(schema.Text(model.NewText(""), nil)),
		create(c.nodeType("text"), nil),
		create(image, nil),
		create(image, model.NewObject(field("src", model.Number(5)))),
		create(image, model.NewObject(field("src", model.Str("/")), field("alt", model.Bool(false)))),
		messageOf(commentErr),
		node("paragraph", nil, p),
		node("code_block", nil, marked, unmarked),
		position(doc.Resolve(size + 1)),
		position(doc.Resolve(size)),
		number(start.Before(0)),
		number(start.After(0)),
		outcome(doc.NodeAt(size + 3)),
		replace(deep),
		replace(&model.Slice{Content: model.NewFragment(p), OpenEnd: 1}),
		deep.Describe(),
		model.NewText(strconv.FormatBool(deep.Equal(parsed))),
		model.MaxOpenSlice(deep.Content).Describe(),
		transformed(doc, func(tr *transform.Transform) error {
			return tr.SetBlockType(0, size, c.nodeType("blockquote"), nil)
		}),
		transformed(doc, func(tr *transform.Transform) error { return tr.SetNodeMarkup(0, c.nodeType("table"), nil) }),
		transformed(doc, func(tr *transform.Transform) error {
			return tr.Step(&transform.ReplaceStep{From: 0, To: size, Slice: model.EmptySlice})
		}),
		nodeJSON(model.Null{}),
		nodeJSON(object("type", "text")),
		nodeJSON(object("type", "nope")),
		nodeJSON(object("type", "paragraph", field("content", model.Str("x")))),
		nodeJSON(object("type", "paragraph", field("marks", model.Str("x")))),
		nodeJSON(object("type", "text", x, field("marks", model.Array{object("type", "nope")}))),
		nodeJSON(object("type", "heading", field("attrs", model.NewObject(field("level", model.Str("1")))))),
		nodeJSON(object("type", "heading", field("attrs", model.NewObject(field("level", model.Number(4)))),
			field("content", model.Array{object("type", "text", x)}))),
		stepJSON(model.NewObject()),
		stepJSON(object("stepType", "nope")),
		stepJSON(object("stepType", "replace", field("from", model.Str("1")), field("to", two))),
		stepJSON(object("stepType", "replaceAround", field("from", one), field("to", two))),
		stepJSON(object("stepType", "addMark", field("from", one))),
		stepJSON(object("stepType", "attr", field("pos", one))),
		stepJSON(object("stepType", "markSet", field("steps", model.Array{object("stepType", "attr")}))),
	}
}
