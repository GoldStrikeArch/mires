use std::rc::Rc;

use mires::collections::HashSet;

use super::automaton::State;
use super::{Fragment, Node, NodeTypeId, Schema};

/// The index of a state in the schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatchId(pub(super) usize);

impl MatchId {
    /// The content of leaf nodes.
    pub const EMPTY: MatchId = MatchId(0);
}

/// A point in the content of a node.
#[derive(Clone, Copy)]
pub struct ContentMatch<'a> {
    schema: &'a Rc<Schema>,
    pub id: MatchId,
}

/// A step of the search for a wrapping: a type, and the step that led to it.
struct Active {
    id: MatchId,
    via: Option<(NodeTypeId, Rc<Active>)>,
}

impl<'a> ContentMatch<'a> {
    pub(super) fn new(schema: &'a Rc<Schema>, id: MatchId) -> Self {
        ContentMatch { schema, id }
    }

    fn state(self) -> &'a State {
        self.schema.state(self.id)
    }

    pub fn valid_end(self) -> bool {
        self.state().valid_end
    }

    pub fn match_type(self, ty: NodeTypeId) -> Option<Self> {
        let edge = self.state().next.iter().find(|(other, _)| *other == ty);
        edge.map(|(_, next)| ContentMatch::new(self.schema, *next))
    }

    pub fn match_nodes(self, nodes: &[Node]) -> Option<Self> {
        nodes
            .iter()
            .try_fold(self, |current, node| current.match_type(node.type_id()))
    }

    pub fn compatible(self, other: Self) -> bool {
        let follows = |ty| other.state().next.iter().any(|(other, _)| *other == ty);
        self.state().next.iter().any(|(ty, _)| follows(*ty))
    }

    /// The nodes to insert here so that the children of `after` from `start` on match, and with
    /// `to_end` also reach a valid end.
    pub fn fill_before(self, after: &Fragment, to_end: bool, start: usize) -> Option<Fragment> {
        let rest = &after.nodes()[start..];
        self.search_fill(rest, to_end, &mut vec![self.id], &mut Vec::new())
    }

    /// The nodes that are missing up to a valid end.
    pub fn fill_to_end(self) -> Option<Fragment> {
        self.search_fill(&[], true, &mut vec![self.id], &mut Vec::new())
    }

    fn search_fill(
        self,
        rest: &[Node],
        to_end: bool,
        seen: &mut Vec<MatchId>,
        types: &mut Vec<NodeTypeId>,
    ) -> Option<Fragment> {
        let finished = self.match_nodes(rest);
        if finished.is_some_and(|end| !to_end || end.valid_end()) {
            let fill = |ty: &NodeTypeId| {
                let filled = self.schema.create_and_fill(*ty, None, Fragment::default());
                let node = filled.expect("the type has no required attributes");
                node.expect("the schema has no dead ends")
            };
            return Some(Fragment::from_nodes(types.iter().map(fill).collect()));
        }
        for &(ty, next) in &self.state().next {
            if self.schema.node_type(ty).is_generatable() && !seen.contains(&next) {
                seen.push(next);
                types.push(ty);
                let next = ContentMatch::new(self.schema, next);
                let found = next.search_fill(rest, to_end, seen, types);
                if found.is_some() {
                    return found;
                }
                types.pop();
            }
        }
        None
    }

    /// The shortest list of node types that `target` can be wrapped in to fit here.
    pub fn find_wrapping(self, target: NodeTypeId) -> Option<Rc<[NodeTypeId]>> {
        let cache = &self.state().wrap_cache;
        let known = cache.borrow().iter().find(|(ty, _)| *ty == target).cloned();
        if let Some((_, wrapping)) = known {
            return wrapping;
        }
        let computed = self.compute_wrapping(target);
        cache.borrow_mut().push((target, computed.clone()));
        computed
    }

    fn compute_wrapping(self, target: NodeTypeId) -> Option<Rc<[NodeTypeId]>> {
        let mut seen: HashSet<&str> = HashSet::new();
        let start = Active {
            id: self.id,
            via: None,
        };
        let mut active = vec![Rc::new(start)];
        while !active.is_empty() {
            let current = active.remove(0);
            let content_match = ContentMatch::new(self.schema, current.id);
            let mut types = Vec::new();
            if content_match.match_type(target).is_some() {
                let mut step = &current;
                while let Some((ty, previous)) = &step.via {
                    types.push(*ty);
                    step = previous;
                }
                types.reverse();
                return Some(types.into());
            }
            for &(ty, next) in &content_match.state().next {
                let node_type = self.schema.node_type(ty);
                let next = ContentMatch::new(self.schema, next);
                if !node_type.is_leaf()
                    && !node_type.has_required_attrs()
                    && !seen.contains(&node_type.name)
                    && (current.via.is_none() || next.valid_end())
                {
                    active.push(Rc::new(Active {
                        id: self.schema.content_match(ty).id,
                        via: Some((ty, current.clone())),
                    }));
                    seen.insert(&node_type.name);
                }
            }
        }
        None
    }
}
