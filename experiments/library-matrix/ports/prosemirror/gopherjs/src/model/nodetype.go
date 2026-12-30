package model

import "strings"

type NodeType struct {
	Name         string
	Spec         NodeSpec
	Schema       *Schema
	IsText       bool
	IsBlock      bool
	attributes   *attributes
	defaultAttrs *Object // nil when an attribute is required.
	groups       []string

	// The schema fills these in when all types exist.
	ContentMatch  *ContentMatch
	InlineContent bool
	allowedMarks  []*MarkType
	allowsAll     bool
}

func newNodeType(schema *Schema, spec NodeSpec) *NodeType {
	isText := spec.Name == "text"
	t := &NodeType{
		Name:       spec.Name,
		Spec:       spec,
		Schema:     schema,
		IsText:     isText,
		IsBlock:    !(spec.Inline || isText),
		attributes: newAttributes(spec.Attrs),
		groups:     strings.Split(spec.Group, " "),
	}
	t.defaultAttrs = t.attributes.defaults()
	return t
}

func (t *NodeType) IsInline() bool    { return !t.IsBlock }
func (t *NodeType) IsTextblock() bool { return t.IsBlock && t.InlineContent }
func (t *NodeType) IsLeaf() bool      { return t.ContentMatch == emptyMatch }
func (t *NodeType) IsAtom() bool      { return t.IsLeaf() || t.Spec.Atom }

func (t *NodeType) isInGroup(name string) bool {
	for _, group := range t.groups {
		if group == name {
			return true
		}
	}
	return false
}

// isGeneratable reports whether a node of this type can be made up to fill required content.
func (t *NodeType) isGeneratable() bool { return !t.IsText && !t.attributes.hasRequired() }

// KeepsWhitespace reports whether line breaks are content.
func (t *NodeType) KeepsWhitespace() bool {
	return t.Spec.Whitespace == Pre || t.Spec.Whitespace == DefaultWhitespace && t.Spec.Code
}

// CompatibleContent reports whether some content fits in both types.
func (t *NodeType) CompatibleContent(other *NodeType) bool {
	return t == other || t.ContentMatch.compatible(other.ContentMatch)
}

func (t *NodeType) computeAttrs(attrs *Object) (*Object, error) {
	if attrs == nil && t.defaultAttrs != nil {
		return t.defaultAttrs, nil
	}
	return t.attributes.compute(t.Name, attrs)
}

// Create makes a node without a check of its content. Without attributes it gets the defaults.
func (t *NodeType) Create(attrs *Object, content *Fragment, marks []*Mark) (*Node, error) {
	if t.IsText {
		return nil, NewRangeError("NodeType.create can't construct text nodes")
	}
	computed, err := t.computeAttrs(attrs)
	if err != nil {
		return nil, err
	}
	return &Node{Type: t, Attrs: computed, Marks: markSet(marks), Content: content}, nil
}

// createChecked is Create for content that has to be valid.
func (t *NodeType) createChecked(attrs *Object, content *Fragment) (*Node, error) {
	if err := t.CheckContent(content); err != nil {
		return nil, err
	}
	computed, err := t.computeAttrs(attrs)
	if err != nil {
		return nil, err
	}
	return &Node{Type: t, Attrs: computed, Content: content}, nil
}

// CreateAndFill makes a node with the content that its type requires, or returns nil if that is
// impossible. The type must not have required attributes.
func (t *NodeType) CreateAndFill() *Node {
	content := t.ContentMatch.FillBefore(EmptyFragment, true, 0)
	if content == nil {
		return nil
	}
	return &Node{Type: t, Attrs: t.defaultAttrs, Content: content}
}

func (t *NodeType) ValidContent(content *Fragment) bool {
	match := t.ContentMatch.MatchFragment(content, 0, len(content.Children))
	return match != nil && match.ValidEnd && t.allowsContentMarks(content)
}

func (t *NodeType) CheckContent(content *Fragment) error {
	if t.ValidContent(content) {
		return nil
	}
	message := NewText("Invalid content for node " + t.Name + ": ")
	return &Error{RangeError, message.concat(content.Text().head(50))}
}

func (t *NodeType) AllowsMarkType(mark *MarkType) bool {
	return t.allowsAll || containsMarkType(t.allowedMarks, mark)
}

// AllowsMarks reports whether all marks are allowed.
func (t *NodeType) AllowsMarks(marks []*Mark) bool {
	if t.allowsAll {
		return true
	}
	for _, mark := range marks {
		if !t.AllowsMarkType(mark.Type) {
			return false
		}
	}
	return true
}

func (t *NodeType) allowsContentMarks(content *Fragment) bool {
	for _, child := range content.Children {
		if !t.AllowsMarks(child.Marks) {
			return false
		}
	}
	return true
}

// AllowedMarks returns the marks that are allowed.
func (t *NodeType) AllowedMarks(marks []*Mark) []*Mark {
	if t.AllowsMarks(marks) {
		return marks
	}
	var allowed []*Mark
	for _, mark := range marks {
		if t.AllowsMarkType(mark.Type) {
			allowed = append(allowed, mark)
		}
	}
	return allowed
}
