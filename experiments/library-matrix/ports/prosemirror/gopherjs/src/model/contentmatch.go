package model

import (
	"strconv"
	"strings"
)

// ContentMatch is a state of the automaton that a content expression compiles to.
type ContentMatch struct {
	ValidEnd  bool
	edges     []matchEdge
	wrappings []cachedWrapping
}

type matchEdge struct {
	nodeType *NodeType
	next     *ContentMatch
}

// cachedWrapping holds a result of FindWrapping.
type cachedWrapping struct {
	target *NodeType
	types  []*NodeType
	ok     bool
}

// emptyMatch is the match of all types without content: they are leaves.
var emptyMatch = &ContentMatch{ValidEnd: true}

// ParseContentExpression compiles an expression over the types of a schema.
func ParseContentExpression(source string, schema *Schema) (*ContentMatch, error) {
	parsed, err := parseExpression(source, schema)
	if err != nil {
		return nil, err
	}
	if parsed == nil {
		return emptyMatch, nil
	}
	match := compileDFA(compileNFA(parsed))
	return match, match.checkForDeadEnds(source)
}

// MatchType returns the state after a node of the given type, or nil.
func (m *ContentMatch) MatchType(t *NodeType) *ContentMatch {
	for i := range m.edges {
		if m.edges[i].nodeType == t {
			return m.edges[i].next
		}
	}
	return nil
}

// MatchFragment returns the state after the children between two indices, or nil.
func (m *ContentMatch) MatchFragment(fragment *Fragment, start, end int) *ContentMatch {
	for i := start; m != nil && i < end; i++ {
		m = m.MatchType(fragment.Children[i].Type)
	}
	return m
}

func (m *ContentMatch) hasInlineContent() bool {
	return len(m.edges) > 0 && m.edges[0].nodeType.IsInline()
}

// compatible reports whether there is a type that both accept next.
func (m *ContentMatch) compatible(other *ContentMatch) bool {
	for _, edge := range m.edges {
		if other.MatchType(edge.nodeType) != nil {
			return true
		}
	}
	return false
}

// filler searches for nodes that make content match.
type filler struct {
	after *Fragment
	toEnd bool
	start int
	seen  []*ContentMatch
}

// FillBefore returns the nodes to insert before the children of after from start on so that they
// match here, and with toEnd up to a valid end. It returns nil when there are none.
func (m *ContentMatch) FillBefore(after *Fragment, toEnd bool, start int) *Fragment {
	f := &filler{after, toEnd, start, []*ContentMatch{m}}
	return f.search(m, nil)
}

func (f *filler) search(match *ContentMatch, types []*NodeType) *Fragment {
	finished := match.MatchFragment(f.after, f.start, len(f.after.Children))
	if finished != nil && (!f.toEnd || finished.ValidEnd) {
		nodes := make([]*Node, len(types))
		for i, t := range types {
			nodes[i] = t.CreateAndFill()
		}
		return NewFragment(nodes...)
	}
	for _, edge := range match.edges {
		if edge.nodeType.isGeneratable() && !containsMatch(f.seen, edge.next) {
			f.seen = append(f.seen, edge.next)
			if found := f.search(edge.next, append(types[:len(types):len(types)], edge.nodeType)); found != nil {
				return found
			}
		}
	}
	return nil
}

func containsMatch(list []*ContentMatch, match *ContentMatch) bool {
	return indexOfMatch(list, match) >= 0
}

func indexOfMatch(list []*ContentMatch, match *ContentMatch) int {
	for i, other := range list {
		if other == match {
			return i
		}
	}
	return -1
}

// FindWrapping returns the shortest list of types that target can be wrapped in to fit here. It is
// empty when target fits directly.
func (m *ContentMatch) FindWrapping(target *NodeType) (types []*NodeType, ok bool) {
	for i := range m.wrappings {
		if m.wrappings[i].target == target {
			return m.wrappings[i].types, m.wrappings[i].ok
		}
	}
	types, ok = m.computeWrapping(target)
	m.wrappings = append(m.wrappings, cachedWrapping{target, types, ok})
	return types, ok
}

// wrapper is a state that the search for a wrapping has reached inside of a node of type nodeType.
type wrapper struct {
	match    *ContentMatch
	nodeType *NodeType
	outer    *wrapper
}

func (m *ContentMatch) computeWrapping(target *NodeType) ([]*NodeType, bool) {
	seen := map[string]bool{}
	active := []*wrapper{{match: m}}
	for len(active) > 0 {
		current := active[0]
		active = active[1:]
		if current.match.MatchType(target) != nil {
			var types []*NodeType
			for w := current; w.nodeType != nil; w = w.outer {
				types = append([]*NodeType{w.nodeType}, types...)
			}
			return types, true
		}
		for _, edge := range current.match.edges {
			t := edge.nodeType
			if !t.IsLeaf() && !t.attributes.hasRequired() && !seen[t.Name] && (current.nodeType == nil || edge.next.ValidEnd) {
				active = append(active, &wrapper{t.ContentMatch, t, current})
				seen[t.Name] = true
			}
		}
	}
	return nil, false
}

// String lists the states and their edges.
func (m *ContentMatch) String() string {
	states := m.collect(nil)
	lines := make([]string, len(states))
	for i, state := range states {
		end := " "
		if state.ValidEnd {
			end = "*"
		}
		edges := make([]string, len(state.edges))
		for j, edge := range state.edges {
			edges[j] = edge.nodeType.Name + "->" + strconv.Itoa(indexOfMatch(states, edge.next))
		}
		lines[i] = strconv.Itoa(i) + end + " " + strings.Join(edges, ", ")
	}
	return strings.Join(lines, "\n")
}

func (m *ContentMatch) collect(seen []*ContentMatch) []*ContentMatch {
	seen = append(seen, m)
	for _, edge := range m.edges {
		if !containsMatch(seen, edge.next) {
			seen = edge.next.collect(seen)
		}
	}
	return seen
}

func (m *ContentMatch) checkForDeadEnds(source string) error {
	work := []*ContentMatch{m}
	for i := 0; i < len(work); i++ {
		dead := !work[i].ValidEnd
		var names []string
		for _, edge := range work[i].edges {
			names = append(names, edge.nodeType.Name)
			if edge.nodeType.isGeneratable() {
				dead = false
			}
			if !containsMatch(work, edge.next) {
				work = append(work, edge.next)
			}
		}
		if dead {
			return expressionError(source, "Only non-generatable nodes (", strings.Join(names, ", "),
				") in a required position (see https://prosemirror.net/docs/guide/#generatable)")
		}
	}
	return nil
}
