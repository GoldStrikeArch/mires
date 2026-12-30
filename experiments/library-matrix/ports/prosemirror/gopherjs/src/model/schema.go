package model

import "strings"

// Schema holds the node and mark types by name, and the names in the order of their specs.
type Schema struct {
	nodes     map[string]*NodeType
	marks     map[string]*MarkType
	nodeNames []string
	markNames []string
	// LinebreakReplacement is the inline leaf that stands for a line break in nodes that do not keep
	// newlines, or nil.
	LinebreakReplacement *NodeType
}

func NewSchema(nodes []NodeSpec, marks []MarkSpec) (*Schema, error) {
	s := &Schema{nodes: map[string]*NodeType{}, marks: map[string]*MarkType{}}
	for _, spec := range nodes {
		t := newNodeType(s, spec)
		s.nodes[spec.Name] = t
		s.nodeNames = append(s.nodeNames, spec.Name)
		if spec.LinebreakReplacement {
			s.LinebreakReplacement = t
		}
	}
	for i, spec := range marks {
		s.marks[spec.Name] = newMarkType(i, spec)
		s.markNames = append(s.markNames, spec.Name)
	}
	// Types with the same content expression share its automaton.
	matches := map[string]*ContentMatch{}
	for _, name := range s.nodeNames {
		t := s.nodes[name]
		match := matches[t.Spec.Content]
		if match == nil {
			parsed, err := ParseContentExpression(t.Spec.Content, s)
			if err != nil {
				return nil, err
			}
			match = parsed
			matches[t.Spec.Content] = match
		}
		t.ContentMatch = match
		t.InlineContent = match.hasInlineContent()
		if err := s.setAllowedMarks(t); err != nil {
			return nil, err
		}
	}
	return s, s.setExcludedMarks()
}

func (s *Schema) setAllowedMarks(t *NodeType) (err error) {
	switch {
	case t.Spec.NoMarks:
	case t.Spec.Marks == "":
		t.allowsAll = t.InlineContent
	case t.Spec.Marks == "_":
		t.allowsAll = true
	default:
		t.allowedMarks, err = s.gatherMarks(t.Spec.Marks)
	}
	return err
}

func (s *Schema) setExcludedMarks() (err error) {
	for _, name := range s.markNames {
		t := s.marks[name]
		switch {
		case t.Spec.ExcludesNothing:
		case t.Spec.Excludes == "":
			t.excluded = []*MarkType{t}
		default:
			if t.excluded, err = s.gatherMarks(t.Spec.Excludes); err != nil {
				return err
			}
		}
	}
	return nil
}

// gatherMarks resolves the names of marks and groups, or "_" for all.
func (s *Schema) gatherMarks(names string) ([]*MarkType, error) {
	var found []*MarkType
	for _, name := range strings.Split(names, " ") {
		if t := s.marks[name]; t != nil {
			found = append(found, t)
			continue
		}
		count := len(found)
		for _, markName := range s.markNames {
			t := s.marks[markName]
			if name == "_" || containsString(strings.Split(t.Spec.Group, " "), name) {
				found = append(found, t)
			}
		}
		if len(found) == count {
			return nil, NewRangeError("Unknown mark type: '", name, "'")
		}
	}
	return found, nil
}

func containsString(list []string, value string) bool {
	for _, other := range list {
		if other == value {
			return true
		}
	}
	return false
}

// TextType is the type of all text nodes.
func (s *Schema) TextType() *NodeType { return s.nodes["text"] }

func (s *Schema) NodeType(name string) (*NodeType, error) {
	if t := s.nodes[name]; t != nil {
		return t, nil
	}
	return nil, NewRangeError("Unknown node type: ", name)
}

// Mark makes a mark. Without attributes it gets the defaults.
func (s *Schema) Mark(name string, attrs *Object) (*Mark, error) {
	t := s.marks[name]
	if t == nil {
		return nil, NewRangeError("There is no mark type ", name, " in this schema")
	}
	return t.Create(attrs)
}

// Node makes a node with valid content.
func (s *Schema) Node(name string, attrs *Object, content *Fragment) (*Node, error) {
	t, err := s.NodeType(name)
	if err != nil {
		return nil, err
	}
	return t.createChecked(attrs, content)
}

func (s *Schema) Text(text Text, marks []*Mark) (*Node, error) {
	if text.Len() == 0 {
		return nil, NewRangeError("Empty text nodes are not allowed")
	}
	t := s.TextType()
	return &Node{Type: t, Attrs: t.defaultAttrs, Marks: markSet(marks), Content: EmptyFragment, Text: text}, nil
}
