package model

// JSON returns the serialized form of the mark.
func (m *Mark) JSON() Value {
	json := NewObject(Field{"type", Str(m.Type.Name)})
	if len(m.Attrs.names) > 0 {
		json.Set("attrs", m.Attrs)
	}
	return json
}

func (f *Fragment) JSON() Value {
	if len(f.Children) == 0 {
		return Null{}
	}
	nodes := make(Array, len(f.Children))
	for i, child := range f.Children {
		nodes[i] = child.JSON()
	}
	return nodes
}

func (n *Node) JSON() Value {
	json := NewObject(Field{"type", Str(n.Type.Name)})
	if len(n.Attrs.names) > 0 {
		json.Set("attrs", n.Attrs)
	}
	if n.Content.Size > 0 {
		json.Set("content", n.Content.JSON())
	}
	if len(n.Marks) > 0 {
		marks := make(Array, len(n.Marks))
		for i, mark := range n.Marks {
			marks[i] = mark.JSON()
		}
		json.Set("marks", marks)
	}
	if n.IsText() {
		json.Set("text", String(n.Text))
	}
	return json
}

func (s *Slice) JSON() Value {
	if s.Content.Size == 0 {
		return Null{}
	}
	json := NewObject(Field{"content", s.Content.JSON()})
	if s.OpenStart > 0 {
		json.Set("openStart", Number(s.OpenStart))
	}
	if s.OpenEnd > 0 {
		json.Set("openEnd", Number(s.OpenEnd))
	}
	return json
}

// typeField returns the type that a serialized node or mark names.
func typeField(json *Object) string {
	if name, ok := json.Name("type"); ok {
		return name
	}
	return "undefined"
}

// attrsField returns nil when there are no attributes, for the defaults.
func attrsField(json *Object) *Object {
	attrs, _ := json.Get("attrs").(*Object)
	return attrs
}

func (s *Schema) MarkFromJSON(value Value) (*Mark, error) {
	json, ok := value.(*Object)
	if !ok {
		return nil, NewRangeError("Invalid input for Mark.fromJSON")
	}
	return s.Mark(typeField(json), attrsField(json))
}

func (s *Schema) marksFromJSON(value Value) ([]*Mark, error) {
	switch value := value.(type) {
	case nil, Null:
		return nil, nil
	case Array:
		marks := make([]*Mark, len(value))
		for i, item := range value {
			mark, err := s.MarkFromJSON(item)
			if err != nil {
				return nil, err
			}
			marks[i] = mark
		}
		return marks, nil
	}
	return nil, NewRangeError("Invalid mark data for Node.fromJSON")
}

func (s *Schema) NodeFromJSON(value Value) (*Node, error) {
	json, ok := value.(*Object)
	if !ok {
		return nil, NewRangeError("Invalid input for Node.fromJSON")
	}
	marks, err := s.marksFromJSON(json.Get("marks"))
	if err != nil {
		return nil, err
	}
	if typeField(json) == "text" {
		text, ok := json.Get("text").(String)
		if !ok {
			return nil, NewRangeError("Invalid text node in JSON")
		}
		return s.Text(Text(text), marks)
	}
	content, err := s.fragmentFromJSON(json.Get("content"))
	if err != nil {
		return nil, err
	}
	t, err := s.NodeType(typeField(json))
	if err != nil {
		return nil, err
	}
	return t.Create(attrsField(json), content, marks)
}

func (s *Schema) fragmentFromJSON(value Value) (*Fragment, error) {
	switch value := value.(type) {
	case nil, Null:
		return EmptyFragment, nil
	case Array:
		nodes := make([]*Node, len(value))
		for i, item := range value {
			node, err := s.NodeFromJSON(item)
			if err != nil {
				return nil, err
			}
			nodes[i] = node
		}
		return NewFragment(nodes...), nil
	}
	return nil, NewRangeError("Invalid input for Fragment.fromJSON")
}

func (s *Schema) SliceFromJSON(value Value) (*Slice, error) {
	switch value := value.(type) {
	case nil, Null:
		return EmptySlice, nil
	case *Object:
		openStart, okStart := depthField(value, "openStart")
		openEnd, okEnd := depthField(value, "openEnd")
		if okStart && okEnd {
			content, err := s.fragmentFromJSON(value.Get("content"))
			return &Slice{content, openStart, openEnd}, err
		}
	}
	return nil, NewRangeError("Invalid input for Slice.fromJSON")
}

// depthField returns zero for a field that is not there.
func depthField(json *Object, name string) (depth int, ok bool) {
	value := json.Get(name)
	if value == nil {
		return 0, true
	}
	number, ok := value.(Number)
	return int(number), ok
}
