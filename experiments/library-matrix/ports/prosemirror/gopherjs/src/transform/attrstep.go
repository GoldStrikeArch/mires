package transform

import "matrix/prosemirror/src/model"

// AttrStep sets an attribute of the node after Pos.
type AttrStep struct {
	Pos   int
	Attr  string
	Value model.Value
}

func (s *AttrStep) ID() string { return "attr" }

func (s *AttrStep) Apply(doc *model.Node) (StepResult, error) {
	node, err := doc.NodeAt(s.Pos)
	if err != nil {
		return StepResult{}, err
	}
	if node == nil {
		return failed("No node at attribute step's position")
	}
	updated, err := withAttr(node, s.Attr, s.Value, model.EmptyFragment)
	if err != nil {
		return failedOn(model.ValidationError, nil, err)
	}
	return replaceNode(doc, s.Pos, updated)
}

func withAttr(node *model.Node, attr string, value model.Value, content *model.Fragment) (*model.Node, error) {
	return node.Type.Create(node.Attrs.With(attr, value), content, node.Marks)
}

func (s *AttrStep) StepMap() *StepMap { return EmptyMap }

func (s *AttrStep) Invert(doc *model.Node) (Step, error) {
	node, err := doc.NodeAt(s.Pos)
	if err != nil {
		return nil, err
	}
	return &AttrStep{s.Pos, s.Attr, node.Attrs.Get(s.Attr)}, nil
}

func (s *AttrStep) Map(mapping *Mapping) Step {
	if pos, ok := mapNodePos(mapping, s.Pos); ok {
		return &AttrStep{pos, s.Attr, s.Value}
	}
	return nil
}

func (s *AttrStep) Merge(Step) Step { return nil }

func (s *AttrStep) JSON() *model.Object {
	return stepJSON(s, numberField("pos", s.Pos),
		model.Field{Name: "attr", Value: model.Str(s.Attr)}, model.Field{Name: "value", Value: s.Value})
}

func attrStepFromJSON(_ *model.Schema, json *model.Object) (Step, error) {
	positions, okPos := numbers(json, "pos")
	attr, okAttr := json.Name("attr")
	if !okPos || !okAttr {
		return nil, invalidJSON("AttrStep")
	}
	return &AttrStep{positions[0], attr, valueField(json)}, nil
}

func valueField(json *model.Object) model.Value {
	if value := json.Get("value"); value != nil {
		return value
	}
	return model.Null{}
}

// DocAttrStep sets an attribute of the document node itself.
type DocAttrStep struct {
	Attr  string
	Value model.Value
}

func (s *DocAttrStep) ID() string { return "docAttr" }

func (s *DocAttrStep) Apply(doc *model.Node) (StepResult, error) {
	updated, err := withAttr(doc, s.Attr, s.Value, doc.Content)
	return failedOn(model.ValidationError, updated, err)
}

func (s *DocAttrStep) StepMap() *StepMap { return EmptyMap }

func (s *DocAttrStep) Invert(doc *model.Node) (Step, error) {
	return &DocAttrStep{s.Attr, doc.Attrs.Get(s.Attr)}, nil
}

func (s *DocAttrStep) Map(*Mapping) Step { return s }
func (s *DocAttrStep) Merge(Step) Step   { return nil }

func (s *DocAttrStep) JSON() *model.Object {
	return stepJSON(s, model.Field{Name: "attr", Value: model.Str(s.Attr)}, model.Field{Name: "value", Value: s.Value})
}

func docAttrStepFromJSON(_ *model.Schema, json *model.Object) (Step, error) {
	attr, ok := json.Name("attr")
	if !ok {
		return nil, invalidJSON("DocAttrStep")
	}
	return &DocAttrStep{attr, valueField(json)}, nil
}
