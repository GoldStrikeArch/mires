package program

import "matrix/prosemirror/src/model"

func numberAttr(name string, fallback model.Value) model.AttributeSpec {
	return model.AttributeSpec{Name: name, Default: fallback, Validate: "number"}
}

func requiredString(name string) model.AttributeSpec {
	return model.AttributeSpec{Name: name, Validate: "string"}
}

func optionalString(name string) model.AttributeSpec {
	return model.AttributeSpec{Name: name, Default: model.Null{}, Validate: "string|null"}
}

var nodeSpecs = []model.NodeSpec{
	{Name: "doc", Content: "block+", Attrs: []model.AttributeSpec{numberAttr("version", model.Number(0))}},
	{Name: "paragraph", Content: "inline*", Group: "block"},
	{Name: "blockquote", Content: "block+", Group: "block", Defining: true},
	{Name: "horizontal_rule", Group: "block"},
	{
		Name: "heading", Content: "(text | image)*", Group: "block",
		Attrs: []model.AttributeSpec{numberAttr("level", model.Number(1))}, Defining: true,
	},
	{Name: "code_block", Content: "text*", NoMarks: true, Group: "block", Code: true, Defining: true},
	{Name: "text", Group: "inline"},
	{
		Name: "image", Inline: true, Group: "inline",
		Attrs: []model.AttributeSpec{requiredString("src"), optionalString("alt")},
	},
	{Name: "hard_break", Inline: true, Group: "inline", LinebreakReplacement: true},
	{
		Name: "ordered_list", Content: "list_item+", Group: "block",
		Attrs: []model.AttributeSpec{numberAttr("order", model.Number(1))},
	},
	{Name: "bullet_list", Content: "list_item+", Group: "block"},
	{Name: "list_item", Content: "paragraph block*", Defining: true},
	{Name: "table", Content: "table_row+", Group: "block", Isolating: true},
	{Name: "table_row", Content: "table_cell{2,3}"},
	{Name: "table_cell", Content: "block+", Isolating: true},
}

var markSpecs = []model.MarkSpec{
	{Name: "link", Attrs: []model.AttributeSpec{requiredString("href"), optionalString("title")}, NotInclusive: true},
	{Name: "em", Group: "format"},
	{Name: "strong", Group: "format"},
	{Name: "code", Excludes: "code format"},
	{Name: "comment", Attrs: []model.AttributeSpec{numberAttr("id", nil)}, ExcludesNothing: true, NotInclusive: true},
}
