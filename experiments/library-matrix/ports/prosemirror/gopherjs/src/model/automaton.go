package model

import (
	"strconv"
	"strings"
)

// nfaEdge is an edge to another state. It consumes nothing when nodeType is nil.
type nfaEdge struct {
	nodeType *NodeType
	to       int
}

// nfa is the nondeterministic automaton of a content expression. The first state is the entry, and
// the last the success state. The order of the edges is significant: it decides which content is
// generated to fill a node.
type nfa struct{ states [][]*nfaEdge }

func compileNFA(e expression) *nfa {
	n := &nfa{}
	entry := n.addState()
	edges := n.compile(e, entry)
	connect(edges, n.addState())
	return n
}

func (n *nfa) addState() int {
	n.states = append(n.states, nil)
	return len(n.states) - 1
}

func (n *nfa) addEdge(from, to int, t *NodeType) *nfaEdge {
	edge := &nfaEdge{t, to}
	n.states[from] = append(n.states[from], edge)
	return edge
}

// addOpenEdge adds an empty edge that is connected later.
func (n *nfa) addOpenEdge(from int) *nfaEdge { return n.addEdge(from, 0, nil) }

func connect(edges []*nfaEdge, to int) {
	for _, edge := range edges {
		edge.to = to
	}
}

// compile returns the edges that leave the compiled expression, for the caller to connect.
func (n *nfa) compile(e expression, from int) []*nfaEdge {
	switch e := e.(type) {
	case choice:
		var edges []*nfaEdge
		for _, option := range e {
			edges = append(edges, n.compile(option, from)...)
		}
		return edges
	case sequence:
		var edges []*nfaEdge
		for i, part := range e {
			if i > 0 {
				from = n.addState()
				connect(edges, from)
			}
			edges = n.compile(part, from)
		}
		return edges
	case star:
		loop := n.addState()
		n.addEdge(from, loop, nil)
		connect(n.compile(e.inner, loop), loop)
		return []*nfaEdge{n.addOpenEdge(loop)}
	case plus:
		loop := n.addState()
		connect(n.compile(e.inner, from), loop)
		connect(n.compile(e.inner, loop), loop)
		return []*nfaEdge{n.addOpenEdge(loop)}
	case optional:
		skip := n.addOpenEdge(from)
		return append([]*nfaEdge{skip}, n.compile(e.inner, from)...)
	case repeated:
		return []*nfaEdge{n.addOpenEdge(n.compileRepeated(e, from))}
	case *NodeType:
		return []*nfaEdge{n.addEdge(from, 0, e)}
	}
	panic("prosemirror: unknown expression")
}

func (n *nfa) compileRepeated(e repeated, from int) int {
	for i := 0; i < e.min; i++ {
		next := n.addState()
		connect(n.compile(e.inner, from), next)
		from = next
	}
	if e.max == unbounded {
		connect(n.compile(e.inner, from), from)
	}
	for i := e.min; i < e.max; i++ {
		next := n.addState()
		n.addEdge(from, next, nil)
		connect(n.compile(e.inner, from), next)
		from = next
	}
	return from
}

// reachable returns the states that a state reaches through empty edges, in descending order.
// States with a single empty edge are left out, as they would only lead to duplicated states.
func (n *nfa) reachable(state int) []int { return descending(n.scan(state, nil)) }

func (n *nfa) scan(state int, found []int) []int {
	edges := n.states[state]
	if len(edges) == 1 && edges[0].nodeType == nil {
		return n.scan(edges[0].to, found)
	}
	found = append(found, state)
	for _, edge := range edges {
		if edge.nodeType == nil && !containsInt(found, edge.to) {
			found = n.scan(edge.to, found)
		}
	}
	return found
}

func containsInt(list []int, value int) bool {
	for _, other := range list {
		if other == value {
			return true
		}
	}
	return false
}

// descending sorts in place.
func descending(states []int) []int {
	for i := 1; i < len(states); i++ {
		for j := i; j > 0 && states[j-1] < states[j]; j-- {
			states[j-1], states[j] = states[j], states[j-1]
		}
	}
	return states
}

// dfaCompiler makes the deterministic automaton: each of its states stands for a set of states of
// the nondeterministic one.
type dfaCompiler struct {
	nfa     *nfa
	labeled map[string]*ContentMatch
}

func compileDFA(n *nfa) *ContentMatch {
	compiler := &dfaCompiler{n, map[string]*ContentMatch{}}
	return compiler.explore(n.reachable(0))
}

// transition holds the states that a type leads to.
type transition struct {
	nodeType *NodeType
	states   []int
}

func label(states []int) string {
	parts := make([]string, len(states))
	for i, state := range states {
		parts[i] = strconv.Itoa(state)
	}
	return strings.Join(parts, ",")
}

func (c *dfaCompiler) explore(states []int) *ContentMatch {
	match := &ContentMatch{ValidEnd: containsInt(states, len(c.nfa.states)-1)}
	c.labeled[label(states)] = match
	for _, out := range c.transitions(states) {
		targets := descending(out.states)
		next := c.labeled[label(targets)]
		if next == nil {
			next = c.explore(targets)
		}
		match.edges = append(match.edges, matchEdge{out.nodeType, next})
	}
	return match
}

func (c *dfaCompiler) transitions(states []int) []*transition {
	var out []*transition
	for _, state := range states {
		for _, edge := range c.nfa.states[state] {
			if edge.nodeType == nil {
				continue
			}
			var known *transition
			for _, other := range out {
				if other.nodeType == edge.nodeType {
					known = other
				}
			}
			if known == nil {
				known = &transition{nodeType: edge.nodeType}
				out = append(out, known)
			}
			for _, target := range c.nfa.reachable(edge.to) {
				if !containsInt(known.states, target) {
					known.states = append(known.states, target)
				}
			}
		}
	}
	return out
}
