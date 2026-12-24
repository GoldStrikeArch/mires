package main

// changes/{index,apply,utils}.ts of @xyflow/system.

type changeKind string

const (
	changeAdd      changeKind = "add"
	changePosition changeKind = "position"
	changeSelect   changeKind = "select"
	changeData     changeKind = "data"
	changeRemove   changeKind = "remove"
)

// change is one change of an element; its kind tells which of the later fields are set.
type change[E any] struct {
	id       string
	kind     changeKind
	item     E
	position *xyPosition
	dragging bool
	selected bool
	data     *nodeData
}

// element is a node or an edge.
type element[E any] interface {
	ident() string
	isSelected() flag
	clone() E
	apply(c *change[E])
}

func (n *flowNode) ident() string    { return n.id }
func (n *flowNode) isSelected() flag { return n.selected }
func (n *flowNode) clone() *flowNode { copied := *n; return &copied }
func (n *flowNode) apply(c *change[*flowNode]) {
	switch c.kind {
	case changeSelect:
		n.selected = flagOf(c.selected)
	case changePosition:
		n.position = c.position
		n.dragging = c.dragging
	case changeData:
		n.data = newNodeData(c.data.label)
	}
}

func (e *flowEdge) ident() string    { return e.id }
func (e *flowEdge) isSelected() flag { return e.selected }
func (e *flowEdge) clone() *flowEdge { copied := *e; return &copied }
func (e *flowEdge) apply(c *change[*flowEdge]) {
	if c.kind == changeSelect {
		e.selected = flagOf(c.selected)
	}
}

type changeset[E element[E]] struct {
	changeTypes map[changeKind]bool
	changeMap   map[string][]*change[E]
	addChanges  *orderedMap[*change[E]]
}

func newChangeset[E element[E]](changes []*change[E]) *changeset[E] {
	set := &changeset[E]{map[changeKind]bool{}, map[string][]*change[E]{}, newOrderedMap[*change[E]]()}
	set.add(changes)
	return set
}

func (s *changeset[E]) add(changes []*change[E]) {
	for _, c := range changes {
		s.changeTypes[c.kind] = true
		if c.kind == changeAdd {
			s.addChanges.set(c.id, c)
			continue
		}
		s.changeMap[c.id] = append(s.changeMap[c.id], c)
	}
}

func (s *changeset[E]) forElement(id string) []*change[E] { return s.changeMap[id] }

func (s *changeset[E]) newElements() []E {
	var elements []E
	for e := s.addChanges.first; e != nil; e = e.next {
		elements = append(elements, e.value.item)
	}
	return elements
}

func (s *changeset[E]) applyTo(previous []E) []E {
	var elements []E
	added := s.newElements()
	addedIDs := make(stringSet, len(added))
	for _, element := range added {
		addedIDs[element.ident()] = true
	}
	for _, element := range previous {
		elements = s.applyToElement(element, elements, addedIDs)
	}
	for _, element := range added {
		if addedIDs[element.ident()] {
			elements = s.applyToElement(element, elements, addedIDs)
		}
	}
	return elements
}

// applyToElement appends the element with its changes, or nothing if it is removed.
func (s *changeset[E]) applyToElement(element E, elements []E, addedIDs stringSet) []E {
	id := element.ident()
	delete(addedIDs, id)
	changes := s.forElement(id)
	if len(changes) == 0 {
		return append(elements, element)
	}
	updated := element.clone()
	for _, c := range changes {
		if c.kind == changeRemove {
			return elements
		}
		updated.apply(c)
	}
	return append(elements, updated)
}

func selectionChanges[E element[E]](items *orderedMap[E], selected stringSet) []*change[E] {
	var changes []*change[E]
	for e := items.first; e != nil; e = e.next {
		willBeSelected := selected[e.value.ident()]
		was := e.value.isSelected()
		if !(was == unset && !willBeSelected) && was != flagOf(willBeSelected) {
			changes = append(changes, &change[E]{id: e.value.ident(), kind: changeSelect, selected: willBeSelected})
		}
	}
	return changes
}
