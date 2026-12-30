use std::rc::Rc;

use super::{ReplaceAroundStep, ReplaceStep, Step};
use crate::model::{
    Attrs, Fragment, MatchId, Node, NodeTypeId, ResolvedPos, Result, Schema, Slice,
};

/// The step that replaces a range by the parts of `slice` that fit there, or `None` if nothing changes.
pub fn replace_step(doc: &Node, from: usize, to: usize, slice: &Slice) -> Result<Option<Step>> {
    if from == to && slice.size() == 0 {
        return Ok(None);
    }
    let start = doc.resolve(from)?;
    let end = doc.resolve(to)?;
    if fits_trivially(&start, &end, slice) {
        return Ok(Some(Step::Replace(ReplaceStep {
            from,
            to,
            slice: slice.clone(),
            structure: false,
        })));
    }
    Fitter::new(start, end, slice.clone()).fit()
}

pub fn fits_trivially(from: &ResolvedPos, to: &ResolvedPos, slice: &Slice) -> bool {
    slice.open_start == 0
        && slice.open_end == 0
        && from.start(from.depth()) == to.start(to.depth())
        && from
            .parent()
            .can_replace(from.parent_index(), to.parent_index(), &slice.content)
}

/// An open node on the edge that content is placed at, and what it accepts next.
struct FrontierNode {
    ty: NodeTypeId,
    state: MatchId,
}

/// What makes the content fit in a frontier node.
enum Adjustment {
    Inject(Fragment),
    Wrap(Rc<[NodeTypeId]>),
}

/// A place in the frontier for the content at `slice_depth` of the slice.
struct Fittable {
    slice_depth: usize,
    frontier_depth: usize,
    parent: Option<Node>,
    adjustment: Option<Adjustment>,
}

struct CloseLevel {
    depth: usize,
    fit: Fragment,
    to: ResolvedPos,
}

/// Places the content of a slice into the gap between two positions. The content of each node that is
/// open on the left can be placed on its own: `frontier` holds the open nodes at the end of what has
/// been `placed`, starting with the ancestors of `from`, and is at last joined to `to`. What does not
/// fit yet stays in `unplaced`; there, more nodes are opened, or dropped if that does not help.
struct Fitter {
    schema: Rc<Schema>,
    from: ResolvedPos,
    to: ResolvedPos,
    unplaced: Slice,
    placed: Fragment,
    frontier: Vec<FrontierNode>,
}

impl Fitter {
    fn new(from: ResolvedPos, to: ResolvedPos, unplaced: Slice) -> Self {
        let frontier = (0..=from.depth())
            .map(|depth| {
                let node = from.node(depth);
                FrontierNode {
                    ty: node.type_id(),
                    state: node.content_match_at(from.index_after(depth)).id,
                }
            })
            .collect();
        let placed = (1..=from.depth())
            .rev()
            .fold(Fragment::default(), |inner, depth| {
                Fragment::from_node(from.node(depth).copy(inner))
            });
        Fitter {
            schema: from.doc().schema().clone(),
            from,
            to,
            unplaced,
            placed,
            frontier,
        }
    }

    fn depth(&self) -> usize {
        self.frontier.len() - 1
    }

    fn fit(mut self) -> Result<Option<Step>> {
        while self.unplaced.size() > 0 {
            match self.find_fittable() {
                Some(fit) => self.place_nodes(fit)?,
                None => {
                    if !self.open_more() {
                        self.drop_node();
                    }
                }
            }
        }
        // Inline content after both the frontier and `to` has to move into the frontier's textblock. The
        // step is then a `ReplaceAroundStep`, and the fitting goes on to the end of the textblock.
        let move_inline = self.must_move_inline()?;
        let placed_size = self.placed.size() - self.depth() - self.from.depth();
        let to = match move_inline {
            Some(pos) => self.from.doc().resolve(pos)?,
            None => self.to.clone(),
        };
        let Some(end) = self.close(to)? else {
            return Ok(None);
        };

        let mut content = self.placed;
        let (mut open_start, mut open_end) = (self.from.depth(), end.depth());
        while open_start > 0 && open_end > 0 {
            let [only] = content.nodes() else { break };
            content = only.content().clone();
            open_start -= 1;
            open_end -= 1;
        }
        let slice = Slice::new(content, open_start, open_end);
        let from = self.from.pos();
        Ok(match move_inline {
            Some(to) => Some(Step::ReplaceAround(ReplaceAroundStep {
                from,
                to,
                gap_from: self.to.pos(),
                gap_to: self.to.end(self.to.depth()),
                slice,
                insert: placed_size,
                structure: false,
            })),
            None if slice.size() > 0 || from != self.to.pos() => Some(Step::Replace(ReplaceStep {
                from,
                to: end.pos(),
                slice,
                structure: false,
            })),
            None => None,
        })
    }

    fn find_fittable(&self) -> Option<Fittable> {
        let mut start_depth = self.unplaced.open_start;
        let mut current = &self.unplaced.content;
        let mut open_end = self.unplaced.open_end;
        for depth in 0..start_depth {
            let Some(node) = current.first_child() else {
                break;
            };
            if current.child_count() > 1 {
                open_end = 0;
            }
            if node.ty().spec.isolating && open_end <= depth {
                start_depth = depth;
                break;
            }
            current = node.content();
        }
        // Wrapping is only tried when there is no place without it.
        self.find_place(start_depth, false)
            .or_else(|| self.find_place(self.unplaced.open_start, true))
    }

    fn find_place(&self, start_depth: usize, wrap: bool) -> Option<Fittable> {
        for slice_depth in (0..=start_depth).rev() {
            let parent = slice_depth
                .checked_sub(1)
                .and_then(|depth| content_at(&self.unplaced.content, depth).first_child());
            let fragment = parent.map_or(&self.unplaced.content, |parent| parent.content());
            let first = fragment.first_child();
            for (frontier_depth, open) in self.frontier.iter().enumerate().rev() {
                let state = self.schema.content_match_at(open.state);
                let found = |adjustment| {
                    Some(Fittable {
                        slice_depth,
                        frontier_depth,
                        parent: parent.cloned(),
                        adjustment,
                    })
                };
                match (first, parent) {
                    (Some(first), _) if wrap => {
                        if let Some(types) = state.find_wrapping(first.type_id()) {
                            return found(Some(Adjustment::Wrap(types)));
                        }
                    }
                    (Some(first), _) => {
                        if state.match_type(first.type_id()).is_some() {
                            return found(None);
                        }
                        let first = Fragment::from_node(first.clone());
                        if let Some(inject) = state.fill_before(&first, false, 0) {
                            return found(Some(Adjustment::Inject(inject)));
                        }
                    }
                    (None, Some(parent)) if !wrap => {
                        if self.schema.compatible_content(open.ty, parent.type_id()) {
                            return found(None);
                        }
                    }
                    (None, _) => {}
                }
                // The parent itself would fit here, so its content does not belong further up.
                if parent.is_some_and(|parent| state.match_type(parent.type_id()).is_some()) {
                    break;
                }
            }
        }
        None
    }

    fn open_more(&mut self) -> bool {
        let Slice {
            content,
            open_start,
            open_end,
        } = &self.unplaced;
        if open_depth(content, Fragment::first_child) <= *open_start {
            return false;
        }
        let opens =
            self.unplaced.size() > 1 && open_depth(content, Fragment::last_child) > *open_end;
        let open_end = open_end + usize::from(opens);
        self.unplaced = Slice::new(content.clone(), open_start + 1, open_end);
        true
    }

    fn drop_node(&mut self) {
        let Slice {
            content,
            open_start,
            open_end,
        } = &self.unplaced;
        let (open_start, open_end) = (*open_start, *open_end);
        let inner = content_at(content, open_start);
        self.unplaced = if inner.child_count() <= 1 && open_start > 0 {
            let open_at_end = content.size() - open_start <= open_start + inner.size();
            let depth = open_start - 1;
            let content = drop_from_fragment(content, depth, 1);
            Slice::new(content, depth, if open_at_end { depth } else { open_end })
        } else {
            Slice::new(
                drop_from_fragment(content, open_start, 1),
                open_start,
                open_end,
            )
        };
    }

    fn place_nodes(&mut self, fit: Fittable) -> Result<()> {
        let Fittable {
            slice_depth,
            frontier_depth,
            parent,
            adjustment,
        } = fit;
        while self.depth() > frontier_depth {
            self.close_frontier_node();
        }
        if let Some(Adjustment::Wrap(types)) = &adjustment {
            for ty in types.iter() {
                self.open_frontier_node(*ty, None, Fragment::default())?;
            }
        }

        let schema = self.schema.clone();
        let slice = std::mem::take(&mut self.unplaced);
        let fragment = parent
            .as_ref()
            .map_or(&slice.content, |parent| parent.content());
        let open_start = slice.open_start - slice_depth;
        let mut taken = 0;
        let mut added = Vec::new();
        let target = &self.frontier[frontier_depth];
        let ty = schema.node_type(target.ty);
        let mut state = schema.content_match_at(target.state);
        if let Some(Adjustment::Inject(inject)) = &adjustment {
            added.extend_from_slice(inject.nodes());
            state = state
                .match_nodes(inject.nodes())
                .expect("it was made to match");
        }
        // How many nodes stay open at the end: zero for the parent only, less for nothing.
        let mut open_end_count = (fragment.size() + slice_depth + slice.open_end) as isize
            - slice.content.size() as isize;
        while let Some(next) = fragment.nodes().get(taken) {
            let Some(matches) = state.match_type(next.type_id()) else {
                break;
            };
            taken += 1;
            // Drop empty open nodes.
            if taken > 1 || open_start == 0 || next.content().size() > 0 {
                state = matches;
                added.push(close_node_start(
                    &next.mark(ty.allowed_marks(next.marks())),
                    if taken == 1 { open_start } else { 0 },
                    if taken == fragment.child_count() {
                        open_end_count
                    } else {
                        -1
                    },
                ));
            }
        }
        let to_end = taken == fragment.child_count();
        if !to_end {
            open_end_count = -1;
        }
        let state = state.id;
        let last = added.last().cloned();
        self.placed = add_to_fragment(&self.placed, frontier_depth, &Fragment::from_nodes(added));
        self.frontier[frontier_depth].state = state;

        // A node that was moved as a whole and is not open closes its frontier node.
        let top = self.frontier[self.depth()].ty;
        let same_parent = parent
            .as_ref()
            .is_some_and(|parent| parent.type_id() == top);
        if to_end && open_end_count < 0 && same_parent && self.frontier.len() > 1 {
            self.close_frontier_node();
        }
        let mut current = last.as_ref();
        for _ in 0..open_end_count {
            let Some(node) = current else { break };
            self.frontier.push(FrontierNode {
                ty: node.type_id(),
                state: node.content_match_at(node.child_count()).id,
            });
            current = node.content().last_child();
        }

        self.unplaced = if !to_end {
            let content = drop_from_fragment(&slice.content, slice_depth, taken);
            Slice::new(content, slice_depth, slice.open_end)
        } else if slice_depth == 0 {
            Slice::default()
        } else {
            let depth = slice_depth - 1;
            let content = drop_from_fragment(&slice.content, depth, 1);
            Slice::new(
                content,
                depth,
                if open_end_count < 0 {
                    slice.open_end
                } else {
                    depth
                },
            )
        };
        Ok(())
    }

    /// Where the inline content after `to` ends, if it has to move into the frontier's textblock.
    fn must_move_inline(&self) -> Result<Option<usize>> {
        let to = &self.to;
        if !to.parent().ty().is_textblock() {
            return Ok(None);
        }
        let top = &self.frontier[self.depth()];
        if !self.schema.node_type(top.ty).is_textblock()
            || self
                .content_after_fits(to, to.depth(), top, false)
                .is_none()
        {
            return Ok(None);
        }
        if to.depth() == self.depth() {
            let level = self.find_close_level(to)?;
            if level.is_some_and(|level| level.depth == self.depth()) {
                return Ok(None);
            }
        }
        let mut depth = to.depth();
        let mut after = to.after(depth)?;
        while depth > 1 {
            depth -= 1;
            if after != to.end(depth) {
                break;
            }
            after += 1;
        }
        Ok(Some(after))
    }

    fn find_close_level(&self, to: &ResolvedPos) -> Result<Option<CloseLevel>> {
        for depth in (0..=self.depth().min(to.depth())).rev() {
            let drop_inner =
                depth < to.depth() && to.end(depth + 1) == to.pos() + (to.depth() - (depth + 1));
            let open = &self.frontier[depth];
            let Some(fit) = self.content_after_fits(to, depth, open, drop_inner) else {
                continue;
            };
            let closes = (0..depth).rev().all(|depth| {
                let open = &self.frontier[depth];
                let fit = self.content_after_fits(to, depth, open, true);
                fit.is_some_and(|fit| fit.child_count() == 0)
            });
            if closes {
                let to = if drop_inner {
                    to.doc().resolve(to.after(depth + 1)?)?
                } else {
                    to.clone()
                };
                return Ok(Some(CloseLevel { depth, fit, to }));
            }
        }
        Ok(None)
    }

    fn close(&mut self, to: ResolvedPos) -> Result<Option<ResolvedPos>> {
        let Some(CloseLevel { depth, fit, to }) = self.find_close_level(&to)? else {
            return Ok(None);
        };
        while self.depth() > depth {
            self.close_frontier_node();
        }
        if fit.child_count() > 0 {
            self.placed = add_to_fragment(&self.placed, depth, &fit);
        }
        for depth in depth + 1..=to.depth() {
            let node = to.node(depth);
            let start = node.schema().content_match(node.type_id());
            let added = start.fill_before(node.content(), true, to.index(depth));
            let added = added.expect("the content was valid from this index");
            self.open_frontier_node(node.type_id(), Some(node.attrs()), added)?;
        }
        Ok(Some(to))
    }

    fn open_frontier_node(
        &mut self,
        ty: NodeTypeId,
        attrs: Option<&Attrs>,
        content: Fragment,
    ) -> Result<()> {
        let depth = self.depth();
        let top = &mut self.frontier[depth];
        // While closing there may be no match, as the fitted content was not counted; nothing reads it
        // then.
        if let Some(next) = self.schema.content_match_at(top.state).match_type(ty) {
            top.state = next.id;
        }
        let node = self.schema.create(ty, attrs, content, &[])?;
        self.placed = add_to_fragment(&self.placed, depth, &Fragment::from_node(node));
        let state = self.schema.content_match(ty).id;
        self.frontier.push(FrontierNode { ty, state });
        Ok(())
    }

    fn close_frontier_node(&mut self) {
        let open = self
            .frontier
            .pop()
            .expect("the frontier starts at the document");
        let added = self.schema.content_match_at(open.state).fill_to_end();
        let added = added.expect("content can be completed");
        if added.child_count() > 0 {
            self.placed = add_to_fragment(&self.placed, self.frontier.len(), &added);
        }
    }

    /// What to add to an open node so that the content after `to` can follow at `depth`.
    fn content_after_fits(
        &self,
        to: &ResolvedPos,
        depth: usize,
        open: &FrontierNode,
        after: bool,
    ) -> Option<Fragment> {
        let node = to.node(depth);
        let index = if after {
            to.index_after(depth)
        } else {
            to.index(depth)
        };
        if index == node.child_count() && !self.schema.compatible_content(open.ty, node.type_id()) {
            return None;
        }
        let state = self.schema.content_match_at(open.state);
        let fit = state.fill_before(node.content(), true, index)?;
        let ty = self.schema.node_type(open.ty);
        let rest = &node.content().nodes()[index..];
        rest.iter()
            .all(|node| ty.allows_marks(node.marks()))
            .then_some(fit)
    }
}

fn first_child(fragment: &Fragment) -> &Node {
    fragment.first_child().expect("the slice is open here")
}

fn drop_from_fragment(fragment: &Fragment, depth: usize, count: usize) -> Fragment {
    if depth == 0 {
        return fragment.cut_by_index(count, fragment.child_count());
    }
    let first = first_child(fragment);
    let inner = drop_from_fragment(first.content(), depth - 1, count);
    fragment.replace_child(0, first.copy(inner))
}

fn add_to_fragment(fragment: &Fragment, depth: usize, content: &Fragment) -> Fragment {
    if depth == 0 {
        return fragment.append(content);
    }
    let last = fragment.last_child().expect("the frontier is open here");
    let inner = add_to_fragment(last.content(), depth - 1, content);
    fragment.replace_child(fragment.child_count() - 1, last.copy(inner))
}

fn content_at(fragment: &Fragment, depth: usize) -> &Fragment {
    (0..depth).fold(fragment, |inner, _| first_child(inner).content())
}

/// Fills in what is missing before the content of the nodes that are open at the start.
fn close_node_start(node: &Node, open_start: usize, open_end: isize) -> Node {
    if open_start == 0 {
        return node.clone();
    }
    let mut content = node.content().clone();
    if open_start > 1 {
        let open_end = if content.child_count() == 1 {
            open_end - 1
        } else {
            0
        };
        let inner = close_node_start(first_child(&content), open_start - 1, open_end);
        content = content.replace_child(0, inner);
    }
    let start = node.schema().content_match(node.type_id());
    let before = start.fill_before(&content, false, 0);
    content = before.expect("content can be completed").append(&content);
    if open_end <= 0 {
        let end = start.match_nodes(content.nodes());
        let after = end.and_then(|end| end.fill_to_end());
        content = content.append(&after.expect("content can be completed"));
    }
    node.copy(content)
}

/// How many nodes can be opened along one side of a fragment.
fn open_depth(fragment: &Fragment, side: fn(&Fragment) -> Option<&Node>) -> usize {
    let mut current = fragment;
    let mut depth = 0;
    while let Some(child) = side(current).filter(|child| !child.ty().is_atom()) {
        current = child.content();
        depth += 1;
    }
    depth
}
