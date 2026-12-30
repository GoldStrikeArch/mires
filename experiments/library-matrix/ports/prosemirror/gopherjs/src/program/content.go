package program

import (
	"strconv"
	"strings"

	"matrix/prosemirror/src/model"
)

var (
	letters = []rune("etaoinshrdlucmfwypvbgkjqxzéßя語")
	astral  = []rune("😀🎉𝒳🦀")
)

// content makes the random content of the program: shape decides on its structure, and letters
// fills in the text.
type content struct {
	schema *model.Schema
	shape  *mulberry32
	letter *mulberry32
}

// known returns the result of an operation that is valid by construction.
func known[T any](value T, err error) T {
	if err != nil {
		panic(err)
	}
	return value
}

func (c *content) nodeType(name string) *model.NodeType { return known(c.schema.NodeType(name)) }

func (c *content) mark(name string) *model.Mark { return known(c.schema.Mark(name, nil)) }

func (c *content) link(n int) *model.Mark {
	href := model.Str("/" + strconv.Itoa(n%7))
	return known(c.schema.Mark("link", model.NewObject(model.Field{Name: "href", Value: href})))
}

func (c *content) comment(n int) *model.Mark {
	return known(c.schema.Mark("comment", numberAttrs("id", n%5)))
}

func numberAttrs(name string, value int) *model.Object {
	return model.NewObject(model.Field{Name: name, Value: model.Number(value)})
}

func (c *content) write(count int, lines bool) model.Text {
	var text strings.Builder
	for i := 0; i < count; i++ {
		switch {
		case i%6 == 5 && lines && i%4 == 1:
			text.WriteByte('\n')
		case i%6 == 5:
			text.WriteByte(' ')
		case (i+count)%17 == 3:
			text.WriteRune(astral[c.letter.below(len(astral))])
		default:
			text.WriteRune(letters[c.letter.below(len(letters))])
		}
	}
	return model.NewText(text.String())
}

func (c *content) someMarks(n int) []*model.Mark {
	switch n {
	case 0:
		return []*model.Mark{c.mark("em")}
	case 1:
		return []*model.Mark{c.mark("strong")}
	case 2:
		return []*model.Mark{c.mark("strong"), c.link(n)}
	case 3:
		return []*model.Mark{c.link(n)}
	case 4:
		return []*model.Mark{c.mark("code")}
	case 5:
		return []*model.Mark{c.comment(1), c.comment(2)}
	}
	return nil
}

func (c *content) text(text model.Text, marks []*model.Mark) *model.Node {
	return known(c.schema.Text(text, marks))
}

func (c *content) node(name string, attrs *model.Object, children ...*model.Node) *model.Node {
	return known(c.schema.Node(name, attrs, model.NewFragment(children...)))
}

func (c *content) image() *model.Node {
	attrs := model.NewObject(model.Field{Name: "src", Value: model.Str("/" + strconv.Itoa(c.shape.below(9)))})
	if c.shape.below(2) == 1 {
		attrs.Set("alt", model.String(c.write(4, false)))
	}
	return c.node("image", attrs)
}

func (c *content) inline(count int) []*model.Node {
	nodes := make([]*model.Node, count)
	for i := range nodes {
		switch c.shape.below(12) {
		case 0:
			nodes[i] = c.image()
		case 1:
			nodes[i] = c.node("hard_break", nil)
		default:
			text := c.write(2+c.shape.below(24), false)
			nodes[i] = c.text(text, c.someMarks(c.shape.below(16)))
		}
	}
	return nodes
}

func (c *content) paragraph() *model.Node {
	return c.node("paragraph", nil, c.inline(1+c.shape.below(4))...)
}

func (c *content) listItems(depth int) []*model.Node {
	items := make([]*model.Node, 1+c.shape.below(4))
	for i := range items {
		children := []*model.Node{c.paragraph()}
		if c.shape.below(4) == 0 {
			children = append(children, c.block(depth+1))
		}
		items[i] = c.node("list_item", nil, children...)
	}
	return items
}

func (c *content) blocks(count, depth int) []*model.Node {
	blocks := make([]*model.Node, count)
	for i := range blocks {
		blocks[i] = c.block(depth)
	}
	return blocks
}

func (c *content) tableRows() []*model.Node {
	rows := make([]*model.Node, 1+c.shape.below(2))
	for i := range rows {
		first := c.node("table_cell", nil, c.paragraph())
		second := c.node("table_cell", nil, c.paragraph())
		rows[i] = c.node("table_row", nil, first, second)
	}
	return rows
}

func (c *content) block(depth int) *model.Node {
	kinds := 12
	if depth >= 2 {
		kinds = 6
	}
	switch kind := c.shape.below(kinds); kind {
	case 0, 1, 2, 3:
		return c.paragraph()
	case 4:
		level := numberAttrs("level", 1+c.shape.below(3))
		return c.node("heading", level, c.text(c.write(3+c.shape.below(12), false), nil))
	case 5:
		return c.node("code_block", nil, c.text(c.write(8+c.shape.below(30), true), nil))
	case 6:
		return c.node("horizontal_rule", nil)
	case 7:
		return c.node("blockquote", nil, c.blocks(1+c.shape.below(2), depth+1)...)
	case 8, 9:
		return c.node("bullet_list", nil, c.listItems(depth)...)
	case 10:
		order := numberAttrs("order", 1+c.shape.below(9))
		return c.node("ordered_list", order, c.listItems(depth)...)
	}
	return c.node("table", nil, c.tableRows()...)
}

func (c *content) document(blocks int) *model.Node {
	if blocks == 0 {
		return c.nodeType("doc").CreateAndFill()
	}
	return c.node("doc", nil, c.blocks(blocks, 0)...)
}
