//! Compiles content expressions to deterministic automata.

use std::cell::RefCell;
use std::rc::Rc;

use mires::collections::HashMap;

use super::content_match::MatchId;
use super::expression::{self, Expression};
use super::{NodeTypeId, NodeTypes, Result};

/// Wrappings that were looked up at a state: a target type, and the types to wrap it in if it fits.
pub type WrapCache = RefCell<Vec<(NodeTypeId, Option<Rc<[NodeTypeId]>>)>>;

/// A point in the content of a node: whether it can end here, and what can follow.
pub struct State {
    pub valid_end: bool,
    pub next: Vec<(NodeTypeId, MatchId)>,
    pub wrap_cache: WrapCache,
}

impl State {
    pub fn new(valid_end: bool) -> Self {
        State {
            valid_end,
            next: Vec::new(),
            wrap_cache: RefCell::default(),
        }
    }
}

/// The states of an expression, the start first. `None` for an empty expression.
pub fn compile(source: &str, types: &NodeTypes) -> Result<Option<Vec<State>>> {
    let Some(expression) = expression::parse(source, types)? else {
        return Ok(None);
    };
    let mut dfa = Dfa {
        nfa: Nfa::new(&expression),
        states: Vec::new(),
        labeled: HashMap::new(),
    };
    dfa.explore(dfa.nfa.reachable(0));
    check_for_dead_ends(source, &dfa.states, types)?;
    Ok(Some(dfa.states))
}

/// Moves the states of one expression to the end of `states`, and returns the start.
pub fn append(states: &mut Vec<State>, mut part: Vec<State>) -> MatchId {
    let start = states.len();
    for (_, next) in part.iter_mut().flat_map(|state| &mut state.next) {
        next.0 += start;
    }
    states.append(&mut part);
    MatchId(start)
}

/// Lists the states. They were made depth first from the start, which is the order they are shown in.
pub fn describe(states: &[State], types: &NodeTypes) -> String {
    let describe_state = |(index, state): (usize, &State)| {
        let edge = |(ty, next): &(NodeTypeId, MatchId)| format!("{}->{}", types[*ty].name, next.0);
        let edges: Vec<String> = state.next.iter().map(edge).collect();
        let end = if state.valid_end { '*' } else { ' ' };
        format!("{index}{end} {}", edges.join(", "))
    };
    let lines: Vec<String> = states.iter().enumerate().map(describe_state).collect();
    lines.join("\n")
}

fn check_for_dead_ends(source: &str, states: &[State], types: &NodeTypes) -> Result<()> {
    // Breadth first, as the first dead end is the one that is reported.
    let mut work = vec![0];
    let mut index = 0;
    while let Some(state) = work.get(index).map(|&id: &usize| &states[id]) {
        let mut dead = !state.valid_end;
        for (ty, next) in &state.next {
            dead = dead && !types[*ty].is_generatable();
            if !work.contains(&next.0) {
                work.push(next.0);
            }
        }
        if dead {
            let names: Vec<&str> = state.next.iter().map(|(ty, _)| &*types[*ty].name).collect();
            let message = format!(
                "Only non-generatable nodes ({}) in a required position (see https://prosemirror.net/docs/guide/#generatable)",
                names.join(", ")
            );
            return Err(expression::error(source, &message));
        }
        index += 1;
    }
    Ok(())
}

/// An edge without a term consumes nothing.
#[derive(Clone, Copy)]
struct Edge {
    term: Option<NodeTypeId>,
    to: usize,
}

/// An edge whose target is not known yet, by its state and its index there.
type Open = (usize, usize);

/// The first state is the entry, the last one the success state. The order of the edges is
/// significant: it decides which content is generated to fill a node.
struct Nfa {
    states: Vec<Vec<Edge>>,
}

impl Nfa {
    fn new(expression: &Expression) -> Self {
        let mut nfa = Nfa {
            states: vec![Vec::new()],
        };
        let open = nfa.compile(expression, 0);
        let end = nfa.node();
        nfa.connect(&open, end);
        nfa
    }

    fn node(&mut self) -> usize {
        self.states.push(Vec::new());
        self.states.len() - 1
    }

    fn open_edge(&mut self, from: usize, term: Option<NodeTypeId>) -> Open {
        self.states[from].push(Edge {
            term,
            to: usize::MAX,
        });
        (from, self.states[from].len() - 1)
    }

    fn edge(&mut self, from: usize, to: usize) {
        self.states[from].push(Edge { term: None, to });
    }

    fn connect(&mut self, open: &[Open], to: usize) {
        for &(state, index) in open {
            self.states[state][index].to = to;
        }
    }

    fn compile_to(&mut self, expression: &Expression, from: usize, to: usize) {
        let open = self.compile(expression, from);
        self.connect(&open, to);
    }

    /// Adds an expression after `from`, and returns the edges that leave it.
    fn compile(&mut self, expression: &Expression, from: usize) -> Vec<Open> {
        match expression {
            Expression::Choice(options) => options
                .iter()
                .flat_map(|option| self.compile(option, from))
                .collect(),
            Expression::Sequence(parts) => {
                let mut open = Vec::new();
                let mut from = from;
                for (index, part) in parts.iter().enumerate() {
                    if index > 0 {
                        from = self.node();
                        self.connect(&open, from);
                    }
                    open = self.compile(part, from);
                }
                open
            }
            Expression::Star(inner) => {
                let repeat = self.node();
                self.edge(from, repeat);
                self.compile_to(inner, repeat, repeat);
                vec![self.open_edge(repeat, None)]
            }
            Expression::Plus(inner) => {
                let repeat = self.node();
                self.compile_to(inner, from, repeat);
                self.compile_to(inner, repeat, repeat);
                vec![self.open_edge(repeat, None)]
            }
            Expression::Optional(inner) => {
                let mut open = vec![self.open_edge(from, None)];
                open.extend(self.compile(inner, from));
                open
            }
            Expression::Range { min, max, inner } => {
                let mut current = from;
                for _ in 0..*min {
                    let next = self.node();
                    self.compile_to(inner, current, next);
                    current = next;
                }
                match max {
                    None => self.compile_to(inner, current, current),
                    Some(max) => {
                        for _ in *min..*max {
                            let next = self.node();
                            self.edge(current, next);
                            self.compile_to(inner, current, next);
                            current = next;
                        }
                    }
                }
                vec![self.open_edge(current, None)]
            }
            Expression::Name(ty) => vec![self.open_edge(from, Some(*ty))],
        }
    }

    /// The states that `state` reaches through empty edges, in descending order. States with a single
    /// empty edge are left out, as they would only lead to duplicated states.
    fn reachable(&self, state: usize) -> Vec<usize> {
        let mut result = Vec::new();
        self.scan(state, &mut result);
        result.sort_unstable_by(|a, b| b.cmp(a));
        result
    }

    fn scan(&self, state: usize, result: &mut Vec<usize>) {
        let edges = &self.states[state];
        if let [Edge { term: None, to }] = edges[..] {
            return self.scan(to, result);
        }
        result.push(state);
        for edge in edges {
            if edge.term.is_none() && !result.contains(&edge.to) {
                self.scan(edge.to, result);
            }
        }
    }
}

struct Dfa {
    nfa: Nfa,
    states: Vec<State>,
    labeled: HashMap<String, MatchId>,
}

/// The key of a set of states.
fn label(states: &[usize]) -> String {
    let states: Vec<String> = states.iter().map(usize::to_string).collect();
    states.join(",")
}

impl Dfa {
    fn explore(&mut self, states: Vec<usize>) -> MatchId {
        let mut out: Vec<(NodeTypeId, Vec<usize>)> = Vec::new();
        for edge in states.iter().flat_map(|&state| &self.nfa.states[state]) {
            let Some(term) = edge.term else { continue };
            let known = out.iter().position(|(ty, _)| *ty == term);
            let index = known.unwrap_or_else(|| {
                out.push((term, Vec::new()));
                out.len() - 1
            });
            let targets = &mut out[index].1;
            for state in self.nfa.reachable(edge.to) {
                if !targets.contains(&state) {
                    targets.push(state);
                }
            }
        }
        let id = MatchId(self.states.len());
        let success = self.nfa.states.len() - 1;
        self.states.push(State::new(states.contains(&success)));
        self.labeled.insert(label(&states), id);
        for (term, mut targets) in out {
            targets.sort_unstable_by(|a, b| b.cmp(a));
            let next = match self.labeled.get(&label(&targets)) {
                Some(&known) => known,
                None => self.explore(targets),
            };
            self.states[id.0].next.push((term, next));
        }
        id
    }
}
