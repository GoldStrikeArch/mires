package model

// Mark is a piece of information, such as emphasis or a link, that is attached to a node.
type Mark struct {
	Type  *MarkType
	Attrs *Object
}

type MarkType struct {
	Name       string
	Spec       MarkSpec
	rank       int
	attributes *attributes
	instance   *Mark // Shared by all marks without attributes of their own.
	excluded   []*MarkType
}

func newMarkType(rank int, spec MarkSpec) *MarkType {
	t := &MarkType{Name: spec.Name, Spec: spec, rank: rank, attributes: newAttributes(spec.Attrs)}
	if defaults := t.attributes.defaults(); defaults != nil {
		t.instance = &Mark{t, defaults}
	}
	return t
}

// Create makes a mark. Without attributes it gets the defaults.
func (t *MarkType) Create(attrs *Object) (*Mark, error) {
	if attrs == nil && t.instance != nil {
		return t.instance, nil
	}
	computed, err := t.attributes.compute(t.Name, attrs)
	if err != nil {
		return nil, err
	}
	return &Mark{t, computed}, nil
}

func (t *MarkType) excludes(other *MarkType) bool { return containsMarkType(t.excluded, other) }

func containsMarkType(types []*MarkType, t *MarkType) bool {
	for _, other := range types {
		if other == t {
			return true
		}
	}
	return false
}

// IsInSet reports whether a mark of this type is in the set.
func (t *MarkType) IsInSet(set []*Mark) bool {
	for _, mark := range set {
		if mark.Type == t {
			return true
		}
	}
	return false
}

func (m *Mark) Equal(other *Mark) bool {
	return m == other || m.Type == other.Type && m.Attrs.Equal(other.Attrs)
}

func (m *Mark) IsInSet(set []*Mark) bool {
	for _, other := range set {
		if m.Equal(other) {
			return true
		}
	}
	return false
}

// AddToSet returns the set with the mark added, in the order of the schema and without the marks
// that it excludes.
func (m *Mark) AddToSet(set []*Mark) []*Mark {
	added := make([]*Mark, 0, len(set)+1)
	placed := false
	for _, other := range set {
		if m.Equal(other) {
			return set
		}
		if m.Type.excludes(other.Type) {
			continue
		}
		if other.Type.excludes(m.Type) {
			return set
		}
		if !placed && other.Type.rank > m.Type.rank {
			added = append(added, m)
			placed = true
		}
		added = append(added, other)
	}
	if !placed {
		added = append(added, m)
	}
	return added
}

// RemoveFromSet returns the set itself when the mark is not in it.
func (m *Mark) RemoveFromSet(set []*Mark) []*Mark {
	for i, other := range set {
		if m.Equal(other) {
			return append(append([]*Mark{}, set[:i]...), set[i+1:]...)
		}
	}
	return set
}

// SameMarkSet reports whether two sets hold equal marks in the same order.
func SameMarkSet(a, b []*Mark) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !a[i].Equal(b[i]) {
			return false
		}
	}
	return true
}

// markSet sorts marks by the order of the schema.
func markSet(marks []*Mark) []*Mark {
	if len(marks) < 2 {
		return marks
	}
	set := append([]*Mark{}, marks...)
	for i := 1; i < len(set); i++ {
		for j := i; j > 0 && set[j-1].Type.rank > set[j].Type.rank; j-- {
			set[j-1], set[j] = set[j], set[j-1]
		}
	}
	return set
}
